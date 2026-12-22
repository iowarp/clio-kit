"""A camera that can draw nothing is refused: the camera check needs no ParaView."""

from __future__ import annotations

import pytest

from paraview_mcp.node.camera import _check_camera
from paraview_mcp.node.errors import CommandError


def test_a_camera_that_draws_nothing_is_refused() -> None:
    with pytest.raises(CommandError):
        _check_camera(
            {"position": [1, 1, 1], "focal_point": [1, 1, 1], "view_up": [0, 1, 0]}
        )
    with pytest.raises(CommandError):
        _check_camera(
            {"position": [0, 0, 5], "focal_point": [0, 0, 0], "view_up": [0, 0, 1]}
        )
    _check_camera(
        {"position": [0, 0, 5], "focal_point": [0, 0, 0], "view_up": [0, 1, 0]}
    )
