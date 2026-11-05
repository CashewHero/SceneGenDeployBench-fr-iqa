from __future__ import annotations

"""Shared cubemap camera orientations for equirectangular rendering."""

import math

import torch


def _rotation_x(degrees: float, device: torch.device) -> torch.Tensor:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return torch.tensor(
        [[1, 0, 0, 0], [0, cosine, -sine, 0], [0, sine, cosine, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
        device=device,
    )


def _rotation_y(degrees: float, device: torch.device) -> torch.Tensor:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return torch.tensor(
        [[cosine, 0, sine, 0], [0, 1, 0, 0], [-sine, 0, cosine, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
        device=device,
    )


def _canonical_cube_viewmats(device: torch.device) -> list[torch.Tensor]:
    # Render cubemap faces in canonical panorama order using Graphdeco camera axes.
    cube_views = [
        # Equilib order: front, right, back, left, up, down.
        _rotation_y(270, device),
        torch.eye(4, dtype=torch.float32, device=device),
        _rotation_y(90, device),
        _rotation_y(180, device),
        _rotation_x(90, device) @ _rotation_y(270, device),
        _rotation_x(-90, device) @ _rotation_y(270, device),
    ]
    graphdeco_camera_axes = torch.diag(
        torch.tensor([-1, -1, 1, 1], dtype=torch.float32, device=device)
    )
    return [graphdeco_camera_axes @ view for view in cube_views]
