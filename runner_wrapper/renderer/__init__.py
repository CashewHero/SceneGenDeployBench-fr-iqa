from __future__ import annotations

"""Select a renderer using the candidate's semantic data type."""

from pathlib import Path
from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from runner_wrapper.renderer.gaussian import GaussianRenderer
    from runner_wrapper.renderer.mesh import MeshRenderer


def load_scene_renderer(
    path: Path, data_type: str, device: torch.device,
) -> GaussianRenderer | MeshRenderer:
    if data_type == "3dgs":
        from runner_wrapper.renderer.gaussian import GaussianRenderer

        return GaussianRenderer(path, device)
    if data_type == "mesh":
        from runner_wrapper.renderer.mesh import MeshRenderer

        return MeshRenderer(path, device)
    raise ValueError(f"unsupported scene data type: {data_type}")
