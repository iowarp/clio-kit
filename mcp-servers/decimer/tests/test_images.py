"""Cropping real images, no model needed."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from decimer_mcp import images


def test_crop_in_pixels(caffeine_png: Path, artifacts: Path) -> None:
    data = images.crop_image(str(caffeine_png), [10, 20, 210, 220])
    out = Path(data["image"]["path"])
    assert out.is_file() and out.is_relative_to(artifacts / "chemistry" / "decimer")
    assert data["box_pixels"] == [10, 20, 210, 220]
    with Image.open(out) as image:
        assert image.size == (200, 200)


def test_crop_in_fractions_with_output_dir(caffeine_png: Path, tmp_path: Path) -> None:
    data = images.crop_image(str(caffeine_png), [0, 0, 0.5, 0.25], "fraction", str(tmp_path))
    assert data["box_pixels"] == [0, 0, 200, 100]
    assert Path(data["image"]["path"]).is_relative_to(tmp_path / "chemistry" / "decimer")
