"""A pvserver's own node slot is kept, and frames that show nothing are counted."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from paraview_mcp.node import drawn
from paraview_mcp.node.main import prune_slots


def test_prune_keeps_a_pvservers_own_slot(tmp_path: Path) -> None:
    for name in ("node-123", "node-w9", "node-pv0a1b2c3d"):
        (tmp_path / f"{name}.lock").write_text("")
        (tmp_path / f"{name}.log").write_text("x")
        os.utime(tmp_path / f"{name}.lock", (0, 0))
    removed = prune_slots(tmp_path, "node")
    assert sorted(removed) == ["node-123", "node-w9"]
    assert (tmp_path / "node-pv0a1b2c3d.log").exists()


def test_compare_counts_differing_pixels() -> None:
    background = bytes([10, 20, 30] * 100)
    same = drawn.compare(background, background, 3)
    assert same == 0.0
    painted = bytearray(background)
    for i in range(0, 30 * 3, 3):
        painted[i] = 250
    assert drawn.compare(bytes(painted), background, 3) == pytest.approx(0.3)
    # A faint difference (antialiasing noise) is not drawing.
    faint = bytes(v + 5 for v in background)
    assert drawn.compare(faint, background, 3) == 0.0


def test_count_sees_a_one_pixel_line_in_a_large_frame() -> None:
    width, height = 1280, 800
    background = bytes([82, 87, 110]) * (width * height)
    outline = bytearray(background)
    column = 377
    for row in range(137, 662):
        outline[(row * width + column) * 3] = 255
    assert drawn.count(bytes(outline), background, 3) == 662 - 137
    assert drawn.count(background, background, 3) == 0
