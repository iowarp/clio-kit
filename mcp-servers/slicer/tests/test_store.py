"""Home-folder resolution precedence for saved slices and slicer datadirs."""

from __future__ import annotations

from pathlib import Path

import platformdirs
import pytest

from slicer_mcp import store


def test_home_explicit_override_beats_kit_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "explicit-slicer"
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("SLICER_MCP_HOME", str(explicit))
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))

    assert store.home() == explicit
    assert store.datadir("prusa") == explicit / "datadir" / "prusa"


@pytest.mark.parametrize("home_val", [None, "", "   "])
def test_home_uses_clio_kit_cache_dir_when_override_absent_or_blank(
    home_val: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if home_val is None:
        monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    else:
        monkeypatch.setenv("SLICER_MCP_HOME", home_val)
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", f"  {kit_cache}  ")

    expected = kit_cache / "slicer"
    assert store.home() == expected

    data = store.datadir("prusa")
    assert data == expected / "datadir" / "prusa"
    assert data.is_dir()

    sid = store.new_slice_id()
    store.save_record({"slice_id": sid, "layers": []})
    assert (expected / "slices" / sid / "record.json").is_file()
    assert store.load_record(sid)["slice_id"] == sid


@pytest.mark.parametrize("kit_val", [None, "", "   "])
def test_home_falls_back_to_platformdirs_when_both_absent_or_blank(
    kit_val: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    if kit_val is None:
        monkeypatch.delenv("CLIO_KIT_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("CLIO_KIT_CACHE_DIR", kit_val)

    assert store.home() == Path(platformdirs.user_data_dir("clio-kit", appauthor=False)) / "slicer"


def test_home_expands_tilde(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", "~/clio-cache")
    assert store.home() == Path("~/clio-cache").expanduser() / "slicer"

    monkeypatch.setenv("SLICER_MCP_HOME", "  ~/slicer-override  ")
    assert store.home() == Path("~/slicer-override").expanduser()
