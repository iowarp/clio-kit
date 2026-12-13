"""Looking at a source on a shared file system: every disk operation first lists
the folders on the way to its path, so a path another machine made is seen at
once. No ParaView needed."""

from __future__ import annotations

import os
from pathlib import Path

from paraview_mcp.node import disk


def _run(tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "shared" / "run"
    out = run / "output"
    out.mkdir(parents=True)
    (out / "part.0").write_bytes(b"")
    return run, out


def test_refresh_lists_the_folders_on_the_way_to_a_path(tmp_path: Path) -> None:
    run, out = _run(tmp_path)
    assert disk.refresh(str(out)) == [str(run.parent), str(run), str(out)]
    assert disk.refresh(str(out / "part.0")) == [str(run), str(out)]
    assert disk.refresh(str(run / "rerun" / "output")) == [str(run)]
    (run / "data").mkdir()
    pattern = str(run / "data" / "snapshot-*.xdmf")
    assert disk.refresh(pattern) == [str(run.parent), str(run), str(run / "data")]


def test_a_remade_output_is_seen_again(tmp_path: Path) -> None:
    """A rerun removes its output and writes it again; each look finds what is
    there now."""
    _, out = _run(tmp_path)
    before = disk.dispatch("disk_key", {"path": str(out)})
    for name in os.listdir(out):
        os.remove(out / name)
    out.rmdir()
    assert disk.dispatch("files", {"path": str(out)}) is None
    out.mkdir()
    (out / "part.0").write_bytes(b"x" * 64)
    assert disk.dispatch("files", {"path": str(out)}) == str(out)
    assert disk.dispatch("disk_key", {"path": str(out)}) != before
