"""Dataset tools driven through MCP on real HDF5 files with exact expected values."""

import asyncio
import json

import h5py
import numpy as np
import pytest
from fastmcp import Client

from hdf5_mcp import resources
from hdf5_mcp.server import mcp


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as file:
        file.attrs["version"] = 3
        file.attrs["title"] = "acceptance"
        file.create_dataset("temp", data=np.arange(120, dtype="f8").reshape(10, 12))
        file.create_dataset("ints", data=np.arange(1500, dtype="i4"))
        file.create_dataset("vec", data=np.array([1.0, np.nan, 4.0]))
        file.create_dataset("scalar", data=42.5)
    return path


def run(source, exercise):
    async def session():
        async with Client(mcp) as client:
            if source is not None:
                await client.call_tool("open_file", {"path": str(source)})
            try:
                return await exercise(client)
            finally:
                await client.call_tool("close_file", {}, raise_on_error=False)

    return asyncio.run(session())


async def text(client, tool, arguments, error=False):
    result = await client.call_tool(tool, arguments, raise_on_error=False)
    assert result.is_error is error, result
    return result.content[0].text


def test_reads_return_exact_values_within_bounds(source):
    async def exercise(client):
        full = await text(client, "read_full_dataset", {"path": "/temp"})
        assert "shape (10, 12)" in full and "118.0, 119.0]]" in full
        assert "42.5" in await text(client, "read_full_dataset", {"path": "/scalar"})
        big = await text(client, "read_full_dataset", {"path": "/ints"})
        assert "998, 999]" in big and "1000]" not in big
        part = await text(
            client,
            "read_partial_dataset",
            {"path": "/temp", "start": "2,3", "count": "2,4"},
        )
        assert "[[27.0, 28.0, 29.0, 30.0], [39.0, 40.0, 41.0, 42.0]]" in part
        await text(
            client,
            "read_partial_dataset",
            {"path": "/temp", "start": "10,0"},
            error=True,
        )

    run(source, exercise)


def test_numpy_export_writes_file_and_json_nan_is_null(source, tmp_path):
    npy, vec = tmp_path / "temp.npy", tmp_path / "vec.json"

    async def exercise(client):
        await text(
            client,
            "export_dataset",
            {"path": "/temp", "output_path": str(npy), "export_format": "numpy"},
        )
        await text(
            client,
            "export_dataset",
            {"path": "/vec", "output_path": str(vec), "export_format": "json"},
        )

    run(source, exercise)
    np.testing.assert_array_equal(np.load(npy), np.arange(120.0).reshape(10, 12))
    assert json.loads(vec.read_text(), parse_constant=pytest.fail)["data"] == [
        1.0,
        None,
        4.0,
    ]


def test_metadata_resource_serializes_integer_attributes(source, monkeypatch):
    monkeypatch.chdir(source.parent)

    async def exercise(client):
        contents = await client.read_resource(f"hdf5://{source.name}/metadata")
        return json.loads(contents[0].text)["attrs"]

    assert run(None, exercise) == {"version": 3, "title": "acceptance"}


def test_axis_profile_reports_per_index_stats_and_peak(tmp_path):
    path = tmp_path / "profile.h5"
    data = np.full((6, 4, 5), 10.0)
    data[4, 1, 2] = 99.0
    with h5py.File(path, "w") as file:
        file.create_dataset("field", data=data, chunks=(1, 4, 5))

    async def exercise(client):
        profile = await text(
            client,
            "hdf5_aggregate_stats",
            {"paths": "field", "stats": "max,mean", "axis": 0},
        )
        rows = [line.split() for line in profile.splitlines() if line[:7].strip()]
        assert ["4", "99", f"{(10.0 * 19 + 99.0) / 20:.6g}"] in rows
        assert ["0", "10", "10"] in rows

    run(path, exercise)


def test_visit_and_chunks_describe_storage(tmp_path):
    path = tmp_path / "storage.h5"
    with h5py.File(path, "w") as file:
        group = file.create_group("run")
        group.attrs["dt"] = 0.5
        dataset = group.create_dataset(
            "temperature",
            data=np.zeros((4, 8), dtype="f4"),
            chunks=(1, 8),
            compression="gzip",
        )
        dataset.attrs["units"] = "K"
        dataset.attrs["big"] = np.arange(100)

    async def exercise(client):
        nodes = {
            node["name"]: node for node in json.loads(await text(client, "visit", {}))
        }
        assert nodes["run"]["attrs"] == {"dt": 0.5}
        field = nodes["run/temperature"]
        assert field["shape"] == [4, 8]
        assert field["dtype"] == "float32"
        assert field["chunks"] == [1, 8]
        assert field["compression"] == "gzip"
        assert field["attrs"]["units"] == "K"
        assert field["attrs"]["big"].startswith("<array shape=(100,)")
        scoped = json.loads(await text(client, "visit", {"path": "/run"}))
        assert [node["name"] for node in scoped] == ["run/temperature"]

    run(path, exercise)


def test_discovery_finds_nested_files_once(tmp_path):
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    expected = []
    for name in ("one.h5", "two.hdf5", "three.he5"):
        with h5py.File(nested / name, "w") as file:
            file.create_dataset("data", data=[1])
        expected.append(nested / name)
    (tmp_path / "notes.txt").write_text("not hdf5")

    discovered = resources.discover_hdf5_files_in_roots([tmp_path, tmp_path])

    assert sorted(discovered) == sorted(expected)


def test_resource_manager_default_writes_nothing(tmp_path, monkeypatch):
    """Without a data_dir, state stays in memory: no data/ litter in the cwd."""
    monkeypatch.chdir(tmp_path)
    rm = resources.ResourceManager()
    rm.cache_dataset("f.h5", "/d", [1])
    asyncio.run(rm.shutdown())
    assert list(tmp_path.iterdir()) == []
