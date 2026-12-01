from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("RUNNER_RENDER_TESTS") == "1", "requires the runner image and a local GPU")
class MeshRenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global np, torch, trimesh, Image, MeshRenderer, load_mesh_scene
        import numpy as np
        import torch
        import trimesh
        from PIL import Image
        from runner_wrapper.renderer.mesh import MeshRenderer, load_mesh_scene

        import pyrender
        from OpenGL.GL import GL_VENDOR, glGetString
        renderer = pyrender.OffscreenRenderer(16, 16)
        try:
            vendor = glGetString(GL_VENDOR).decode()
            if "NVIDIA" not in vendor:
                raise RuntimeError(f"GPU render tests require NVIDIA EGL, got {vendor}")
        finally:
            renderer.delete()
        cls.device = torch.device("cuda")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def room(self, suffix="ply", *, transform=None):
        mesh = trimesh.creation.box(extents=[8, 10, 12])
        colors = np.zeros((len(mesh.faces), 4), dtype=np.uint8)
        for index, normal in enumerate(mesh.face_normals):
            axis = int(np.argmax(np.abs(normal)))
            colors[index, axis] = 240 if normal[axis] > 0 else 80
            colors[index, 3] = 255
        mesh.visual.face_colors = colors
        # GLB stores vertex colors. Split shared vertices to retain each wall's color.
        mesh.unmerge_vertices()
        path = self.root / f"room.{suffix}"
        if transform is not None:
            scene = trimesh.Scene()
            scene.add_geometry(mesh, transform=transform)
            scene.export(path)
        else:
            mesh.export(path)
        return path

    def render(self, path, transform=None):
        renderer = MeshRenderer(path, self.device)
        try:
            return tuple(value.cpu().numpy() for value in renderer.render(
                256, 128, torch.eye(4) if transform is None else transform, include_depth=True,
            ))
        finally:
            renderer.close()

    def test_cube_axes_colors_depth_and_two_sided_surfaces(self):
        image, depth, alpha = self.render(self.room())
        # Panorama center is +X, right is +Z, and its upper pole is +Y.
        for row, column, color, distance in [
            (64, 128, [240, 0, 0], 4), (64, 192, [0, 0, 240], 6),
            (64, 64, [0, 0, 80], 6), (64, 0, [80, 0, 0], 4),
            (1, 128, [0, 240, 0], 5), (126, 128, [0, 80, 0], 5),
        ]:
            np.testing.assert_allclose(image[:, row, column] * 255, color, atol=2)
            self.assertAlmostEqual(float(depth[row, column]), distance, delta=0.03)
        np.testing.assert_array_equal(alpha, 1)
        # A cubemap seam still intersects the same wall at an oblique angle.
        self.assertAlmostEqual(float(depth[64, 160]), 4 * np.sqrt(2), delta=0.2)

    def test_glb_scene_transform_and_material_colors_are_preserved(self):
        reference = self.render(self.room())
        translation = np.eye(4)
        translation[:3, 3] = [2, 1, -3]
        pose = torch.tensor(np.linalg.inv(translation), dtype=torch.float32)
        actual = self.render(self.room("glb", transform=translation), pose)
        for expected, rendered in zip(reference, actual):
            np.testing.assert_allclose(rendered, expected, atol=1e-4)

    def test_obj_and_glb_base_color_texture_and_missing_coverage(self):
        mesh = trimesh.Trimesh(
            vertices=[[4, -2, -2], [4, -2, 2], [4, 2, 2], [4, 2, -2]],
            faces=[[0, 1, 2], [0, 2, 3]], process=False,
        )
        from trimesh.visual.material import SimpleMaterial
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
            material=SimpleMaterial(image=Image.new("RGB", (8, 8), (80, 120, 200)), diffuse=[255]*4),
        )
        for extension in ("obj", "glb"):
            with self.subTest(extension=extension):
                path = self.root / f"plane.{extension}"
                mesh.export(path)
                image, depth, alpha = self.render(path)
                np.testing.assert_allclose(image[:, 64, 128] * 255, [80, 120, 200], atol=2)
                self.assertAlmostEqual(float(depth[64, 128]), 4, delta=0.03)
                self.assertEqual(float(alpha[64, 0]), 0)
                self.assertEqual(float(depth[64, 0]), 0)
                np.testing.assert_array_equal(image[:, 64, 0], 0)
        # glTF OPAQUE materials ignore the texture alpha channel.
        mesh.visual.material.image = Image.new("RGBA", (8, 8), (80, 120, 200, 0))
        path = self.root / "opaque-rgba.glb"
        mesh.export(path)
        image, _, alpha = self.render(path)
        np.testing.assert_allclose(image[:, 64, 128] * 255, [80, 120, 200], atol=2)
        self.assertEqual(float(alpha[64, 128]), 1)
        mesh.visual.vertex_attributes["color"] = np.tile([128, 255, 255, 255], (4, 1)).astype(np.uint8)
        path = self.root / "tinted-texture.glb"
        mesh.export(path)
        image, _, _ = self.render(path)
        np.testing.assert_allclose(image[:, 64, 128] * 255, [40, 120, 200], atol=2)

    def test_invalid_assets_fail_instead_of_rendering_substitutes(self):
        cloud = self.root / "points.ply"
        trimesh.points.PointCloud([[0, 0, 0], [1, 1, 1]]).export(cloud)
        with self.assertRaisesRegex(ValueError, "triangle faces"):
            load_mesh_scene(cloud)
        with self.assertRaisesRegex(ValueError, "format must"):
            load_mesh_scene(self.root / "room.fbx")
        obj = self.root / "missing.obj"
        obj.write_text("mtllib missing.mtl\nv 0 0 0\n")
        with self.assertRaises(FileNotFoundError):
            load_mesh_scene(obj)

    def test_mesh_render_adapter_saves_images_metrics_and_failures(self):
        from runner_wrapper.adapter.render import run_mesh_job
        path = self.room()
        image, _, _ = self.render(path)
        reference = self.root / "reference.png"
        Image.fromarray((image.transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(reference)
        request = self.request(path, "render")
        request["inputs"]["data"]["primary"]["image"] = str(reference)
        request["job"]["parameters"] = {"metrics": ["ssim"], "output_images": True}
        result = run_mesh_job(request)
        self.assertEqual(result["status"], "completed", result.get("failure"))
        score = next(metric["value"] for metric in result["metrics"] if metric["name"] == "ssim")
        self.assertGreater(score, 0.999)
        workspace = Path(request["runtime"]["workspace_dir"])
        self.assertTrue((workspace / result["output_files"]["primary"]["image"]).is_file())
        request["inputs"]["candidate"]["primary"] = {"3dgs": str(path)}
        result = run_mesh_job(request)
        self.assertEqual(result["failure"]["code"], "MESH_RENDER_IQA_FAILED")

    def request(self, mesh_path, name):
        return {
            "job": {
                "job_id": name, "primary_sample": "primary",
                "primary_output_metadata": {"scene_scale": 1, "scene_coordinate_system": "FUR"},
                "primary_sample_metadata": {
                    "depth": {"encoding": "float32", "representation": "ray_distance"},
                },
            },
            "inputs": {"data": {"primary": {}}, "candidate": {"primary": {"mesh": str(mesh_path)}}},
            "runtime": {"workspace_dir": str(self.root / name)},
        }

    def test_calibration_recovers_known_scale_in_each_comparison_mode(self):
        from runner_wrapper.adapter.scale_calibration import run_mesh_job
        path = self.room()
        renderer = MeshRenderer(path, self.device)
        request = self.request(path, "calibration")
        expected_scale = 2.0
        try:
            for name, x in [("primary", 0), ("nearby", 0.5)]:
                transform = torch.eye(4)
                transform[0, 3] = -x * expected_scale
                image, depth, _ = renderer.render(256, 128, transform, include_depth=True)
                depth_path = self.root / f"{name}.npy"
                np.save(depth_path, depth.cpu().numpy() / expected_scale)
                sample = {"depth": str(depth_path), "camera_pose": {"position": [x, 0, 0]}}
                if name == "nearby":
                    image_path = self.root / "nearby.png"
                    pixels = (image.cpu().numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
                    Image.fromarray(pixels).save(image_path)
                    sample["image"] = str(image_path)
                role = "data" if name == "primary" else "references"
                request["inputs"].setdefault(role, {})[name] = sample
        finally:
            renderer.close()
        for mode in ("depth", "image", "hybrid"):
            with self.subTest(mode=mode):
                request["runtime"]["workspace_dir"] = str(self.root / mode)
                request["job"]["parameters"] = {
                    "comparison_mode": mode, "metric": "ssim", "search_points_per_round": 5,
                    "max_search_rounds": 8, "target_accuracy": 0.03,
                    "save_renders": {"scales": "best", "types": "all"},
                }
                result = run_mesh_job(request)
                self.assertEqual(result["status"], "completed", result.get("failure"))
                metrics = {metric["name"]: metric["value"] for metric in result["metrics"]}
                self.assertEqual(result["best_scene_scale"], metrics["best_scene_scale"])
                self.assertAlmostEqual(metrics["best_scene_scale"], expected_scale, delta=0.04)
                self.assertTrue(metrics["converged"])
                for filename in result["output_files"]["primary"].values():
                    self.assertTrue((Path(request["runtime"]["workspace_dir"]) / filename).is_file())

    def test_gaussian_renderer_wrapper_matches_existing_rendering(self):
        from plyfile import PlyData, PlyElement
        from runner_wrapper.renderer import load_scene_renderer
        from runner_wrapper.renderer.gaussian import load_graphdeco_ply, render_panorama_outputs
        fields = ["x", "y", "z", "opacity"] + [f"scale_{i}" for i in range(3)]
        fields += [f"rot_{i}" for i in range(4)] + [f"f_dc_{i}" for i in range(3)]
        vertices = np.zeros(1, dtype=[(name, "f4") for name in fields])
        vertices["x"] = 3
        vertices["opacity"] = 5
        vertices["rot_0"] = 1
        path = self.root / "gaussian.ply"
        PlyData([PlyElement.describe(vertices, "vertex")]).write(path)
        renderer = load_scene_renderer(path, "3dgs", self.device)
        try:
            actual = renderer.render(128, 64, torch.eye(4), include_depth=True)
            expected = render_panorama_outputs(
                load_graphdeco_ply(path, self.device), 128, 64, self.device, torch.eye(4), include_depth=True,
            )
            for first, second in zip(actual, expected):
                torch.testing.assert_close(first, second, rtol=0, atol=0)
        finally:
            renderer.close()


if __name__ == "__main__":
    unittest.main()
