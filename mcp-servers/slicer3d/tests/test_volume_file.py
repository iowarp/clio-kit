"""The label volume file: what the steps after segmentation read."""

from __future__ import annotations

import json
from pathlib import Path

import nrrd
import numpy as np

from slicer3d_mcp.engine import memory, volume_file


def test_a_label_volume_reads_back_in_x_y_z_with_names(tmp_path: Path) -> None:
    labels = np.zeros((4, 5, 6), dtype=np.uint8)
    labels[1, 2, 3] = 1
    labels[3, 4, 5] = 2
    target = tmp_path / "out" / "labels.nrrd"
    volume_file.write_label_volume(
        str(target),
        labels,
        spacing_directions=[[0.02, 0, 0], [0, 0.03, 0], [0, 0, 0.04]],
        origin=[1.0, 2.0, 3.0],
        segments={1: "void", 2: "crack"},
    )
    read, header = nrrd.read(str(target))
    assert read.dtype == np.uint8 and np.array_equal(read, labels)
    assert np.allclose(header["space directions"], np.diag([0.02, 0.03, 0.04]))
    assert np.allclose(header["space origin"], [1.0, 2.0, 3.0])
    assert json.loads(header["segments"]) == {"1": "void", "2": "crack"}
    assert header["space units"] == ["mm", "mm", "mm"]


def test_expected_bytes_reads_a_header_without_the_data(tmp_path: Path) -> None:
    header = tmp_path / "v.nhdr"
    header.write_text(
        "NRRD0004\ntype: uint16\ndimension: 3\nsizes: 10 20 30\nencoding: raw\ndata file: v.raw\n"
    )
    size, basis = volume_file.expected_bytes(header)
    assert size == 10 * 20 * 30 * 2
    assert "header" in basis


def test_expected_bytes_falls_back_to_the_file_size(tmp_path: Path) -> None:
    other = tmp_path / "v.mha"
    other.write_bytes(b"x" * 1000)
    size, _ = volume_file.expected_bytes(other)
    assert size >= 1000


def test_sizes_are_worded_in_gigabytes() -> None:
    assert memory.gib(3 * 1024**3) == "3.0 GB"
    assert memory.free_bytes() is None or memory.free_bytes() > 0
