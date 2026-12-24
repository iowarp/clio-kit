"""Durable home-folder precedence and backward-compatible lookup for saved slices."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import platformdirs
import pytest
from fastmcp import Client

from slicer_mcp import slicing, store
from slicer_mcp.errors import SlicerError
from slicer_mcp.server import mcp

from .conftest import GCODE, make_record


def test_home_explicit_override_beats_kit_data_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "explicit-slicer"
    kit_data = tmp_path / "kit-data"
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("SLICER_MCP_HOME", f"  {explicit}  ")
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(kit_data))
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))

    assert store.home() == explicit
    assert store.datadir("prusa") == explicit / "datadir" / "prusa"


@pytest.mark.parametrize("home_val", [None, "", "   "])
def test_home_uses_clio_kit_data_dir_and_ignores_cache_dir(
    home_val: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if home_val is None:
        monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    else:
        monkeypatch.setenv("SLICER_MCP_HOME", home_val)
    kit_data = tmp_path / "kit-data"
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", f"  {kit_data}  ")
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))

    expected = kit_data / "slicer"
    assert store.home() == expected

    data = store.datadir("prusa")
    assert data == expected / "datadir" / "prusa"
    assert data.is_dir()

    sid = store.new_slice_id()
    store.save_record({"slice_id": sid, "layers": []})
    assert (expected / "slices" / sid / "record.json").is_file()
    assert store.load_record(sid)["slice_id"] == sid
    assert not kit_cache.exists()


@pytest.mark.parametrize("data_val", [None, "", "   "])
def test_home_falls_back_to_platformdirs_and_ignores_cache_dir(
    data_val: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    if data_val is None:
        monkeypatch.delenv("CLIO_KIT_DATA_DIR", raising=False)
    else:
        monkeypatch.setenv("CLIO_KIT_DATA_DIR", data_val)
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(tmp_path / "kit-cache"))

    assert store.home() == Path(platformdirs.user_data_dir("clio-kit", appauthor=False)) / "slicer"


def test_home_expands_tilde(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", "~/clio-data")
    assert store.home() == Path("~/clio-data").expanduser() / "slicer"

    monkeypatch.setenv("SLICER_MCP_HOME", "  ~/slicer-override  ")
    assert store.home() == Path("~/slicer-override").expanduser()


async def test_preexisting_legacy_slice_reads_files_without_copy_and_survives_cache_wipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_home = tmp_path / "legacy-user-data" / "slicer"
    kit_data = tmp_path / "kit-data"
    kit_cache = tmp_path / "kit-cache"
    kit_cache.mkdir()

    # Seed a pre-existing slice in the standalone default folder.
    monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    monkeypatch.delenv("CLIO_KIT_DATA_DIR", raising=False)
    monkeypatch.setattr(store, "_default_home", lambda: legacy_home)
    seeded = make_record(legacy_home)
    sid = seeded["slice_id"]
    legacy_slice = legacy_home / "slices" / sid
    assert (legacy_slice / "record.json").is_file()
    assert (legacy_slice / "layers.bin").is_file()
    assert (legacy_slice / "slice.gcode").is_file()

    # Switch to CLIO_KIT_DATA_DIR + CLIO_KIT_CACHE_DIR.
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(kit_data))
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))

    # Reading by ID accesses legacy record, layers.bin and slice.gcode without copying.
    loaded = store.load_record(sid)
    assert loaded["slice_id"] == sid
    assert not (kit_data / "slicer" / "slices" / sid).exists()

    async with Client(mcp) as client:
        layers = await client.call_tool("slice_layers", {"slice_id": sid, "first": 0, "last": 2})
        assert len(layers.structured_content["layers"]) == 3

        # Remembering view writes updated record.json to CLIO_KIT_DATA_DIR without copying
        # layers.bin or slice.gcode across homes, and legacy record.json stays unmodified.
        await client.call_tool(
            "remember_slice_view",
            {"slice_id": sid, "layer": 2, "visible_features": ["external_perimeter"]},
        )

    new_slice = kit_data / "slicer" / "slices" / sid
    assert (new_slice / "record.json").is_file()
    assert not (new_slice / "layers.bin").exists()
    assert not (new_slice / "slice.gcode").exists()
    assert json.loads((legacy_slice / "record.json").read_text(encoding="utf-8"))["view"] == {}

    # Wipe CLIO_KIT_CACHE_DIR completely; saved view state, layers.bin and export still work.
    shutil.rmtree(kit_cache)
    assert store.load_record(sid)["view"]["layer"] == 2
    async with Client(mcp) as client:
        layers_after = await client.call_tool(
            "slice_layers", {"slice_id": sid, "first": 0, "last": 1}
        )
        assert len(layers_after.structured_content["layers"]) == 2

    out_gcode = tmp_path / "exported.gcode"
    slicing.export(sid, "gcode", str(out_gcode))
    assert out_gcode.read_bytes() == GCODE.read_bytes()

    # Even if recorded gcode path is absent/stale, export resolves legacy slice.gcode by ID.
    updated_record = store.load_record(sid)
    updated_record["gcode"] = str(tmp_path / "moved-away" / "slice.gcode")
    store.save_record(updated_record)
    out_gcode_fallback = tmp_path / "exported-fallback.gcode"
    slicing.export(sid, "gcode", str(out_gcode_fallback))
    assert out_gcode_fallback.read_bytes() == GCODE.read_bytes()


def test_explicit_override_does_not_read_legacy_default_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_home = tmp_path / "legacy-user-data" / "slicer"
    explicit = tmp_path / "explicit-slicer"
    explicit.mkdir()

    monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    monkeypatch.delenv("CLIO_KIT_DATA_DIR", raising=False)
    monkeypatch.setattr(store, "_default_home", lambda: legacy_home)
    seeded = make_record(legacy_home)

    monkeypatch.setenv("SLICER_MCP_HOME", str(explicit))
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(tmp_path / "kit-data"))
    with pytest.raises(SlicerError) as exc:
        store.load_record(seeded["slice_id"])
    assert exc.value.reason == "slice_not_found"


def test_inaccessible_legacy_dir_returns_slice_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_home = tmp_path / "denied" / "slicer"
    orig_is_file = Path.is_file

    def _guarded_is_file(self: Path) -> bool:
        if legacy_home in self.parents or self == legacy_home:
            raise PermissionError("access denied")
        return orig_is_file(self)

    monkeypatch.delenv("SLICER_MCP_HOME", raising=False)
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(tmp_path / "kit-data"))
    monkeypatch.setattr(store, "_default_home", lambda: legacy_home)
    monkeypatch.setattr(Path, "is_file", _guarded_is_file)

    with pytest.raises(SlicerError) as exc:
        store.load_record("s0000000001")
    assert exc.value.reason == "slice_not_found"
