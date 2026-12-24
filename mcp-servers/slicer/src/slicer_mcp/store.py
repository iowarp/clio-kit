"""Saved slices: each slice keeps its G-code, toolpaths and a record, by slice id.

A slice id is ``s`` and ten hex digits. Its folder holds ``record.json`` (what was
sliced, with which presets, the slicer's estimates, warnings and the per-layer index),
``slice.gcode`` (the slicer's output, plain text), ``layers.bin`` (the toolpaths the
view draws, see :mod:`.gcode.parser`), ``settings.ini`` (the flattened presets the
slicer loaded) and ``slicer.log``. The view's last layer and visible types are saved in
the record, so reopening the view shows what the person last saw.

Folders live under ``SLICER_MCP_HOME`` when set, else ``$CLIO_KIT_DATA_DIR/slicer``
when the host supplies a nonblank durable Kit data directory, else clio-kit's data
folder (``platformdirs.user_data_dir("clio-kit")``, under ``slicer``). Saved slices are
durable user data and never use ``CLIO_KIT_CACHE_DIR``. Under ``CLIO_KIT_DATA_DIR``,
lookups stay isolated to that directory unless ``CLIO_KIT_LEGACY_DATA_FALLBACK=1`` opts
into read-only lookup of pre-existing slices by id in the standalone default folder
without copying files across homes. Each slice is resolved as an atomic unit via its
``record.json`` so a primary slice never reads ``layers.bin`` or ``slice.gcode`` from a
different same-id legacy slice. Nothing here expires.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any

from .errors import SlicerError

SLICE_ID = re.compile(r"^s[0-9a-f]{10}$")
ENV_HOME = "SLICER_MCP_HOME"
KIT_DATA_DIR_VAR = "CLIO_KIT_DATA_DIR"
KIT_LEGACY_DATA_FALLBACK_VAR = "CLIO_KIT_LEGACY_DATA_FALLBACK"
RECORD = "record.json"
VIEW_OVERLAY = "view.json"


def _default_home() -> Path:
    import platformdirs

    return Path(platformdirs.user_data_dir("clio-kit", appauthor=False)) / "slicer"


def _same_path(first: Path, second: Path) -> bool:
    try:
        return first.resolve() == second.resolve()
    except OSError:
        return os.path.normcase(os.path.abspath(str(first))) == os.path.normcase(
            os.path.abspath(str(second))
        )


def _legacy_fallback_enabled() -> bool:
    return os.environ.get(KIT_LEGACY_DATA_FALLBACK_VAR, "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def home() -> Path:
    """The server's own durable folder: saved slices and the slicer's pinned settings folder.

    Precedence: explicit ``SLICER_MCP_HOME``, then ``CLIO_KIT_DATA_DIR/slicer``
    when the host supplies a nonblank durable Kit data directory, then the
    platform user data directory (``<user data>/clio-kit/slicer``).
    """
    configured = os.environ.get(ENV_HOME, "").strip()
    if configured:
        return Path(configured).expanduser()
    kit_data = os.environ.get(KIT_DATA_DIR_VAR, "").strip()
    if kit_data:
        return Path(kit_data).expanduser() / "slicer"
    return _default_home()


def _read_homes() -> list[Path]:
    primary = home()
    if os.environ.get(ENV_HOME, "").strip():
        return [primary]
    if os.environ.get(KIT_DATA_DIR_VAR, "").strip() and _legacy_fallback_enabled():
        legacy = _default_home()
        if not _same_path(primary, legacy):
            return [primary, legacy]
    return [primary]


def datadir(kind: str) -> Path:
    """The settings folder the slicer runs with, so the person's own is never touched."""
    path = home() / "datadir" / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_slice_id() -> str:
    return "s" + secrets.token_hex(5)


def _validate_slice_id(slice_id: str) -> str:
    if not SLICE_ID.match(slice_id or ""):
        raise SlicerError(
            "slice_id_invalid", f"{slice_id!r} is not a slice id (it looks like s0123456789)."
        )
    return slice_id


def slice_dir(slice_id: str) -> Path:
    return home() / "slices" / _validate_slice_id(slice_id)


def _find_slice_dir(slice_id: str) -> Path | None:
    """Locate the atomic slice folder owning ``record.json`` for ``slice_id``."""
    valid_id = _validate_slice_id(slice_id)
    for root in _read_homes():
        folder = root / "slices" / valid_id
        try:
            if (folder / RECORD).is_file():
                return folder
        except OSError:
            continue
    return None


def slice_file(slice_id: str, filename: str) -> Path:
    """Locate a saved file inside the slice's resolved unit folder.

    Resolves the slice as a single unit via ``record.json`` so a primary record
    lacking ``layers.bin`` or ``slice.gcode`` never borrows those files from a
    different same-id legacy slice.
    """
    valid_id = _validate_slice_id(slice_id)
    owner = _find_slice_dir(valid_id)
    if owner is not None:
        return owner / filename
    return home() / "slices" / valid_id / filename


def _write_json_atomic(folder: Path, filename: str, payload: dict[str, Any], prefix: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=prefix, suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(tmp, folder / filename)


def _load_view_overlay(primary_folder: Path) -> dict[str, Any] | None:
    overlay = primary_folder / VIEW_OVERLAY
    try:
        if not overlay.is_file():
            return None
        data = json.loads(overlay.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def save_record(record: dict[str, Any]) -> None:
    """Write a slice record atomically.

    Raises:
        SlicerError: ``slice_not_saved`` when the folder cannot be written.
    """
    folder = slice_dir(str(record.get("slice_id")))
    record = {**record, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        _write_json_atomic(folder, RECORD, record, ".record-")
        overlay = folder / VIEW_OVERLAY
        if overlay.exists():
            overlay.unlink()
    except OSError as exc:
        raise SlicerError(
            "slice_not_saved", f"The slice could not be saved in {folder}: {exc}"
        ) from exc


def load_record(slice_id: str) -> dict[str, Any]:
    """Read a slice record.

    Raises:
        SlicerError: ``slice_id_invalid``, ``slice_not_found`` or ``slice_unreadable``.
    """
    valid_id = _validate_slice_id(slice_id)
    owner = _find_slice_dir(valid_id)
    if owner is None:
        raise SlicerError(
            "slice_not_found",
            f"No saved slice {slice_id}. Slice the model again with slice.",
        )
    path = owner / RECORD
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SlicerError(
            "slice_unreadable", f"The saved slice {slice_id} cannot be read: {exc}"
        ) from exc
    if not isinstance(record, dict) or not isinstance(record.get("layers"), list):
        raise SlicerError("slice_unreadable", f"The saved slice {slice_id} is malformed.")
    primary = slice_dir(valid_id)
    if not _same_path(owner, primary):
        overlay = _load_view_overlay(primary)
        if overlay is not None:
            record["view"] = {**(record.get("view") or {}), **overlay}
    return record


def remember_view(slice_id: str, view: dict[str, Any]) -> dict[str, Any]:
    """Save the view's layer and visible types in the record; returns the record."""
    valid_id = _validate_slice_id(slice_id)
    owner = _find_slice_dir(valid_id)
    record = load_record(valid_id)
    merged_view = {**(record.get("view") or {}), **view}
    record["view"] = merged_view
    primary = slice_dir(valid_id)
    if owner is not None and not _same_path(owner, primary):
        try:
            _write_json_atomic(primary, VIEW_OVERLAY, merged_view, ".view-")
        except OSError as exc:
            raise SlicerError(
                "slice_not_saved", f"The slice view could not be saved in {primary}: {exc}"
            ) from exc
    else:
        save_record(record)
    return record


__all__ = [
    "ENV_HOME",
    "KIT_DATA_DIR_VAR",
    "KIT_LEGACY_DATA_FALLBACK_VAR",
    "SLICE_ID",
    "datadir",
    "home",
    "load_record",
    "new_slice_id",
    "remember_view",
    "save_record",
    "slice_dir",
    "slice_file",
]
