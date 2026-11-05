from __future__ import annotations

"""Render opaque static PLY, GLB and OBJ meshes without added lighting."""

import json
import math
import shlex
import struct
from pathlib import Path

import numpy as np
import pyrender
import torch
import trimesh
from equilib import cube2equi

from runner_wrapper.renderer.panorama import _canonical_cube_viewmats


def _validate_glb(path: Path) -> None:
    with path.open("rb") as source:
        magic, version, _ = struct.unpack("<4sII", source.read(12))
        if magic != b"glTF" or version != 2:
            raise ValueError("mesh GLB must use glTF 2.0")
        length, kind = struct.unpack("<I4s", source.read(8))
        if kind != b"JSON":
            raise ValueError("mesh GLB is missing its JSON chunk")
        header = json.loads(source.read(length))
    if header.get("animations") or header.get("skins"):
        raise ValueError("mesh rendering supports static GLB meshes only")
    unsupported = set(header.get("extensionsRequired", [])) - {"KHR_materials_unlit"}
    if unsupported:
        raise ValueError(f"unsupported required GLB extensions: {sorted(unsupported)}")
    for resource in header.get("buffers", []) + header.get("images", []):
        if "uri" in resource and not resource["uri"].startswith("data:"):
            raise ValueError("mesh GLB must embed its buffers and textures")
    for mesh in header.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if primitive.get("targets") or primitive.get("mode", 4) != 4:
                raise ValueError("mesh GLB must contain static triangle primitives")
    for material in header.get("materials", []):
        if material.get("alphaMode", "OPAQUE") != "OPAQUE":
            raise ValueError("mesh rendering supports opaque materials only")
        base = material.get("pbrMetallicRoughness", {}).get("baseColorTexture", {})
        if base.get("texCoord", 0) != 0 or base.get("extensions"):
            raise ValueError("mesh GLB supports base-color textures with TEXCOORD_0 only")


def _validate_obj_files(path: Path) -> None:
    # Trimesh otherwise logs missing MTL/images and can return a gray mesh.
    for line in path.read_text().splitlines():
        if not line.lstrip().startswith("mtllib"):
            continue
        fields = shlex.split(line, comments=True)
        if not fields or fields[0] != "mtllib":
            continue
        for name in fields[1:]:
            material_path = path.parent / name
            for material_line in material_path.read_text().splitlines():
                fields = shlex.split(material_line, comments=True)
                if fields and fields[0].lower() == "map_kd":
                    if len(fields) != 2 or fields[1].startswith("-"):
                        raise ValueError("OBJ map_Kd must name one texture without options")
                    texture_path = material_path.parent / fields[1]
                    if not texture_path.is_file():
                        raise FileNotFoundError(f"OBJ texture not found: {texture_path}")
                if fields and fields[0].lower() in {"d", "tr"}:
                    opaque = 1.0 if fields[0].lower() == "d" else 0.0
                    if len(fields) != 2 or float(fields[1]) != opaque:
                        raise ValueError("mesh rendering supports opaque materials only")
                if fields and fields[0].lower() == "map_d":
                    raise ValueError("mesh rendering does not support OBJ opacity maps")


def load_mesh_scene(path: Path) -> trimesh.Scene:
    suffix = path.suffix.lower()
    if suffix not in {".ply", ".glb", ".obj"}:
        raise ValueError("mesh format must be .ply, .glb or .obj")
    if suffix == ".glb":
        _validate_glb(path)
    elif suffix == ".obj":
        _validate_obj_files(path)
    scene = trimesh.load_scene(path, process=False)
    if not scene.geometry:
        raise ValueError("mesh contains no geometry")
    for mesh in scene.geometry.values():
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError("mesh input must contain triangle faces, not points or Gaussians")
        if not np.isfinite(mesh.vertices).all():
            raise ValueError("mesh contains non-finite vertices")
        if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
            raise ValueError("mesh contains invalid vertex indices")
        if suffix != ".glb" and mesh.visual.kind in {"vertex", "face"}:
            colors = getattr(mesh.visual, f"{mesh.visual.kind}_colors")
            if colors.shape[1] == 4 and np.any(colors[:, 3] != 255):
                raise ValueError("mesh rendering supports opaque colors only")
    return scene


class MeshRenderer:
    def __init__(self, path: Path, device: torch.device):
        loaded = load_mesh_scene(path)
        self.device = device
        self.scene = pyrender.Scene(bg_color=[0, 0, 0, 0])
        meshes = {}
        for name, mesh in loaded.geometry.items():
            rendered = pyrender.Mesh.from_trimesh(mesh, smooth=mesh.visual.kind != "face")
            for primitive in rendered.primitives:
                if mesh.visual.kind == "texture" and "color" in mesh.visual.vertex_attributes:
                    # Trimesh keeps glTF COLOR_0 beside UVs; Pyrender omits it.
                    primitive.color_0 = mesh.visual.vertex_attributes["color"]
                # Pyrender marks vertex-color meshes BLEND even when all alpha is 1.
                primitive.material.alphaMode = "OPAQUE"
                primitive.material.doubleSided = True
                texture = primitive.material.baseColorTexture
                if path.suffix.lower() != ".glb" and texture is not None and texture.source is not None:
                    pixels = np.asarray(texture.source)
                    if pixels.ndim == 3 and pixels.shape[2] == 4 and np.any(pixels[..., 3] != 255):
                        raise ValueError("mesh rendering supports opaque textures only")
            meshes[name] = rendered
        triangle_count = 0
        for name in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[name]
            if not np.isfinite(transform).all():
                raise ValueError("mesh contains a non-finite object transform")
            self.scene.add(meshes[geometry_name], pose=transform)
            triangle_count += len(loaded.geometry[geometry_name].faces)
        self.statistics = {"triangle_count": triangle_count}
        self.camera = self.scene.add(pyrender.PerspectiveCamera(
            yfov=math.pi / 2, aspectRatio=1.0, znear=0.001, zfar=None,
        ))
        self.renderer = None

    @torch.inference_mode()
    def render(
        self, width: int, height: int, world_to_camera: torch.Tensor,
        *, include_depth: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if width != height * 2 or width % 8 or height % 8:
            raise ValueError("reference panorama must be 2:1 with dimensions divisible by 8")
        transform = world_to_camera.detach().cpu().numpy()
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("world_to_camera must be a finite 4x4 matrix")
        size = width // 4
        if self.renderer is None:
            self.renderer = pyrender.OffscreenRenderer(size, size)
        self.renderer.viewport_width = self.renderer.viewport_height = size
        rgb_faces, depth_faces, alpha_faces = [], [], []
        coordinates = (np.arange(size, dtype=np.float32) + 0.5 - size / 2) / (size / 2)
        x, y = np.meshgrid(coordinates, coordinates)
        radial_factor = np.sqrt(1 + x * x + y * y)
        # Existing cube matrices use +Z forward, +Y down. OpenGL uses -Z, +Y up.
        camera_axes = np.diag([1.0, -1.0, -1.0, 1.0])
        flags = (
            pyrender.RenderFlags.FLAT | pyrender.RenderFlags.RGBA
            | pyrender.RenderFlags.SKIP_CULL_FACES
        )
        for face in _canonical_cube_viewmats(torch.device("cpu")):
            pose = np.linalg.inv(camera_axes @ face.numpy() @ transform)
            self.scene.set_pose(self.camera, pose)
            color, depth = self.renderer.render(self.scene, flags=flags)
            rgb = torch.from_numpy(color[..., :3].copy()).permute(2, 0, 1)
            rgb_faces.append(rgb.to(device=self.device, dtype=torch.float32) / 255)
            if include_depth:
                depth_faces.append(torch.from_numpy(depth * radial_factor).to(self.device).unsqueeze(0))
                alpha_faces.append(torch.from_numpy((depth > 0).astype(np.float32)).to(self.device).unsqueeze(0))
        image = cube2equi(
            cubemap=rgb_faces, cube_format="list", height=height, width=width, mode="bilinear",
        ).clamp(0, 1)
        if not include_depth:
            return image, None, None
        # Nearest sampling keeps missing geometry out of neighboring depth pixels.
        depth = cube2equi(
            cubemap=depth_faces, cube_format="list", height=height, width=width, mode="nearest",
        )[0]
        alpha = cube2equi(
            cubemap=alpha_faces, cube_format="list", height=height, width=width, mode="nearest",
        )[0]
        return image, depth, alpha

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.delete()
            self.renderer = None
