"""Durable storage precedence and backward-compatible lookup for globe views."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import platformdirs
import pytest
from fastmcp import Client

from geo_mcp.implementation import globe_store
from geo_mcp.server import mcp


def test_store_dir_explicit_override_wins_over_kit_data_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "explicit-globe"
    kit_data = tmp_path / "kit-data"
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("GEO_MCP_GLOBE_DIR", f"  {explicit}  ")
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(kit_data))
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))

    assert globe_store.store_dir() == explicit


@pytest.mark.parametrize("override", [None, "", "   "])
def test_store_dir_uses_clio_kit_data_dir_and_ignores_cache_dir(
    override: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if override is None:
        monkeypatch.delenv("GEO_MCP_GLOBE_DIR", raising=False)
    else:
        monkeypatch.setenv("GEO_MCP_GLOBE_DIR", override)
    kit_data = tmp_path / "kit-data"
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", f"  {kit_data}  ")
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))

    assert globe_store.store_dir() == kit_data / "geo" / "globe"


@pytest.mark.parametrize("data_val", [None, "", "   "])
def test_store_dir_standalone_default_ignores_cache_dir(
    data_val: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEO_MCP_GLOBE_DIR", raising=False)
    if data_val is None:
        monkeypatch.delenv("CLIO_KIT_DATA_DIR", raising=False)
    else:
        monkeypatch.setenv("CLIO_KIT_DATA_DIR", data_val)
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(tmp_path / "kit-cache"))

    expected = Path(platformdirs.user_data_dir("clio-kit", appauthor=False)) / "geo" / "globe"
    assert globe_store.store_dir() == expected


@pytest.mark.parametrize("fallback", [None, "", "0", "false"])
def test_isolated_clio_kit_data_dir_cannot_see_legacy_views(
    fallback: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_root = tmp_path / "legacy-user-data" / "geo" / "globe"
    legacy_root.mkdir(parents=True)
    kit_data = tmp_path / "isolated-kit-data"

    view_id = "g1122334455"
    (legacy_root / f"{view_id}.json").write_text(
        json.dumps({"id": view_id, "layers": []}), encoding="utf-8"
    )

    monkeypatch.delenv("GEO_MCP_GLOBE_DIR", raising=False)
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(kit_data))
    if fallback is None:
        monkeypatch.delenv("CLIO_KIT_LEGACY_DATA_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("CLIO_KIT_LEGACY_DATA_FALLBACK", fallback)
    monkeypatch.setattr(globe_store, "_default_store_dir", lambda: legacy_root)

    with pytest.raises(globe_store.GlobeStoreError) as exc:
        globe_store.load_view(view_id)
    assert exc.value.reason == "view_not_found"


async def test_preexisting_legacy_view_reopens_without_copy_and_survives_cache_wipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_root = tmp_path / "legacy-user-data" / "geo" / "globe"
    legacy_root.mkdir(parents=True)
    kit_data = tmp_path / "kit-data"
    kit_cache = tmp_path / "kit-cache"
    kit_cache.mkdir()

    geojson_file = tmp_path / "stations.geojson"
    geojson_file.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": "S1"},
                        "geometry": {"type": "Point", "coordinates": [-121.0, 46.0]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    view_id = "g0123456789"
    legacy_file = legacy_root / f"{view_id}.json"
    legacy_record = {
        "id": view_id,
        "title": "Pre-existing globe",
        "layers": [{"name": "stations", "geojson": str(geojson_file.resolve())}],
    }
    legacy_file.write_text(json.dumps(legacy_record), encoding="utf-8")

    monkeypatch.delenv("GEO_MCP_GLOBE_DIR", raising=False)
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(kit_data))
    monkeypatch.setenv("CLIO_KIT_LEGACY_DATA_FALLBACK", "1")
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))
    monkeypatch.setattr(globe_store, "_default_store_dir", lambda: legacy_root)

    # Reopening a pre-existing view reads from legacy without copying into kit_data,
    # including when reopened with its unchanged saved title (as REOPEN_META does).
    async with Client(mcp) as client:
        reopened = await client.call_tool("show_on_globe", {"view": view_id})
        assert reopened.structured_content["view"] == view_id
        assert reopened.structured_content["layers"][0]["features"] == 1
        assert not (kit_data / "geo" / "globe" / f"{view_id}.json").exists()

        reopened_with_title = await client.call_tool(
            "show_on_globe", {"view": view_id, "title": "Pre-existing globe"}
        )
        assert reopened_with_title.structured_content["view"] == view_id
        assert not (kit_data / "geo" / "globe" / f"{view_id}.json").exists()

        # Editing writes the updated record to CLIO_KIT_DATA_DIR while leaving legacy untouched.
        extra = {
            "name": "track",
            "geojson": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
        }
        await client.call_tool(
            "edit_globe_view", {"view": view_id, "action": "add", "layer": extra}
        )

    assert (kit_data / "geo" / "globe" / f"{view_id}.json").is_file()
    assert len(json.loads(legacy_file.read_text(encoding="utf-8"))["layers"]) == 1

    # Wiping CLIO_KIT_CACHE_DIR leaves the saved view intact and reopenable.
    shutil.rmtree(kit_cache)
    async with Client(mcp) as client:
        after_wipe = await client.call_tool("show_on_globe", {"view": view_id})
        assert [layer["name"] for layer in after_wipe.structured_content["layers"]] == [
            "stations",
            "track",
        ]


def test_explicit_override_does_not_read_legacy_default_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_root = tmp_path / "legacy-user-data" / "geo" / "globe"
    legacy_root.mkdir(parents=True)
    explicit = tmp_path / "explicit-globe"
    explicit.mkdir()

    view_id = "gabcdef1234"
    (legacy_root / f"{view_id}.json").write_text(
        json.dumps({"id": view_id, "layers": []}), encoding="utf-8"
    )

    monkeypatch.setenv("GEO_MCP_GLOBE_DIR", str(explicit))
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(tmp_path / "kit-data"))
    monkeypatch.setenv("CLIO_KIT_LEGACY_DATA_FALLBACK", "1")
    monkeypatch.setattr(globe_store, "_default_store_dir", lambda: legacy_root)

    with pytest.raises(globe_store.GlobeStoreError) as exc:
        globe_store.load_view(view_id)
    assert exc.value.reason == "view_not_found"


def test_inaccessible_legacy_dir_returns_view_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_root = tmp_path / "denied" / "geo" / "globe"
    orig_is_file = Path.is_file

    def _guarded_is_file(self: Path) -> bool:
        if legacy_root in self.parents or self == legacy_root:
            raise PermissionError("access denied")
        return orig_is_file(self)

    monkeypatch.delenv("GEO_MCP_GLOBE_DIR", raising=False)
    monkeypatch.setenv("CLIO_KIT_DATA_DIR", str(tmp_path / "kit-data"))
    monkeypatch.setenv("CLIO_KIT_LEGACY_DATA_FALLBACK", "1")
    monkeypatch.setattr(globe_store, "_default_store_dir", lambda: legacy_root)
    monkeypatch.setattr(Path, "is_file", _guarded_is_file)

    with pytest.raises(globe_store.GlobeStoreError) as exc:
        globe_store.load_view("g0000000001")
    assert exc.value.reason == "view_not_found"
