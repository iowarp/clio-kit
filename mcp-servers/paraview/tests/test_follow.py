"""The view descriptor model follows CLIO's vendored schema, and a growing source
is seen to grow on disk. No ParaView needed."""

from __future__ import annotations

from pathlib import Path

from paraview_mcp.node.disk import disk_key


def test_the_descriptor_model_takes_every_field_of_the_vendored_schema() -> None:
    """The model follows CLIO's view descriptor v1: each property of the vendored
    schema is a field, and the schema's own examples load and keep their parts."""
    from paraview_mcp.descriptor import SCHEMA_ID, ViewDescriptor, schema

    vendored = schema()
    assert vendored["properties"]["schema"]["const"] == SCHEMA_ID
    fields = {
        field.alias or name for name, field in ViewDescriptor.model_fields.items()
    }
    assert set(vendored["properties"]) <= fields
    for part in ("follow", "time", "display", "producer"):
        nested = vendored["properties"][part].get("properties") or {}
        model = ViewDescriptor.model_fields[part].annotation
        part_fields = next(
            a for a in getattr(model, "__args__", (model,)) if a is not type(None)
        ).model_fields
        assert set(nested) <= set(part_fields), part
    from paraview_mcp.descriptor import Geometry

    item = vendored["properties"]["geometry"]["items"]["properties"]
    assert set(item) <= set(Geometry.model_fields)
    for example in vendored.get("examples") or []:
        view = ViewDescriptor.model_validate(example)
        assert view.path == example["path"]
        assert view.schema_ == SCHEMA_ID
        extras = view.extras() or {}
        if "follow" in example:
            assert extras["follow"] == example["follow"]
        if "display" in example:
            assert extras["display"] == example["display"]
        for kept, given in zip(extras.get("geometry", []), example.get("geometry", [])):
            assert kept == {"visible": True, **given}
    assert any("geometry" in e for e in vendored.get("examples") or [])
    # Only the path is required, so a host that knows nothing else can open data.
    assert ViewDescriptor.model_validate({"path": "/x.vti"}).extras() is None


def test_a_growing_folder_or_pattern_is_seen_to_grow(tmp_path: Path) -> None:
    """An ADIOS2 BP output is a folder: an entry added or grown is a change. A
    pattern changes when a file is added."""
    folder = tmp_path / "out.bp"
    folder.mkdir()
    (folder / "data.0").write_bytes(b"x")
    before = disk_key(str(folder))
    (folder / "md.idx").write_bytes(b"y")
    grown = disk_key(str(folder))
    assert grown != before
    (folder / "data.0").write_bytes(b"xx")
    assert disk_key(str(folder)) != grown
    (tmp_path / "s_0.vti").write_text("a")
    pattern = str(tmp_path / "s_*.vti")
    one = disk_key(pattern)
    (tmp_path / "s_1.vti").write_text("b")
    assert len(disk_key(pattern)) == 2 and disk_key(pattern) != one
