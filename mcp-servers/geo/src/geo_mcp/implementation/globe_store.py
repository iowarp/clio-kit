"""Saved globe views, so a view reopens with the layers it showed.

Each ``show_on_globe`` call saves its view as one small JSON record, named by a view id
(``g`` and ten hex digits). A layer read from a file is saved as its path, so reopening
reads the file again; inline GeoJSON is saved as given. Edits a person or the agent
makes in the view (add, remove, restyle a layer) update the record.

Records live under ``GEO_MCP_GLOBE_DIR`` when set, else
``$CLIO_KIT_DATA_DIR/geo/globe`` when the host supplies a nonblank durable Kit data
directory, else clio-kit's own data folder (``platformdirs.user_data_dir("clio-kit")``,
under ``geo/globe``). They are durable user data and never use ``CLIO_KIT_CACHE_DIR``.
When ``CLIO_KIT_DATA_DIR`` is active without ``GEO_MCP_GLOBE_DIR``, ``load_view`` stays
isolated to ``CLIO_KIT_DATA_DIR`` unless ``CLIO_KIT_LEGACY_DATA_FALLBACK=1`` opts into
read-only lookup of pre-existing view records by ID in the standalone default folder
without copying files across homes.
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

VIEW_ID = re.compile(r"^g[0-9a-f]{10}$")
ENV_GLOBE_DIR = "GEO_MCP_GLOBE_DIR"
KIT_DATA_DIR_VAR = "CLIO_KIT_DATA_DIR"
KIT_LEGACY_DATA_FALLBACK_VAR = "CLIO_KIT_LEGACY_DATA_FALLBACK"


class GlobeStoreError(ValueError):
    """A view record cannot be read or written; ``reason`` is a stable code."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _default_store_dir() -> Path:
    import platformdirs

    return Path(platformdirs.user_data_dir("clio-kit", appauthor=False)) / "geo" / "globe"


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


def store_dir() -> Path:
    """Where view records are written.

    Precedence: explicit ``GEO_MCP_GLOBE_DIR``, then ``CLIO_KIT_DATA_DIR/geo/globe``
    when the host supplies a nonblank durable Kit data directory, then the standalone
    platform user data folder (``<user data>/clio-kit/geo/globe``).
    """
    configured = os.environ.get(ENV_GLOBE_DIR, "").strip()
    if configured:
        return Path(configured).expanduser()
    kit_data = os.environ.get(KIT_DATA_DIR_VAR, "").strip()
    if kit_data:
        return Path(kit_data).expanduser() / "geo" / "globe"
    return _default_store_dir()


def _read_store_dirs() -> list[Path]:
    primary = store_dir()
    if os.environ.get(ENV_GLOBE_DIR, "").strip():
        return [primary]
    if os.environ.get(KIT_DATA_DIR_VAR, "").strip() and _legacy_fallback_enabled():
        legacy = _default_store_dir()
        if not _same_path(primary, legacy):
            return [primary, legacy]
    return [primary]


def new_view_id() -> str:
    return "g" + secrets.token_hex(5)


def _validate_view_id(view_id: str) -> str:
    if not VIEW_ID.match(view_id or ""):
        raise GlobeStoreError(
            "view_id_invalid",
            f"{view_id!r} is not a globe view id (it looks like g0123456789).",
        )
    return view_id


def _path(view_id: str) -> Path:
    return store_dir() / f"{_validate_view_id(view_id)}.json"


def _find_view_path(view_id: str) -> Path | None:
    valid_id = _validate_view_id(view_id)
    for directory in _read_store_dirs():
        candidate = directory / f"{valid_id}.json"
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def save_view(record: dict[str, Any]) -> None:
    """Write a view record atomically.

    Raises:
        GlobeStoreError: ``view_not_saved`` when the folder cannot be written.
    """
    target = _path(str(record.get("id")))
    record = {**record, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".view-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        os.replace(tmp, target)
    except OSError as exc:
        raise GlobeStoreError(
            "view_not_saved", f"The globe view could not be saved in {target.parent}: {exc}"
        ) from exc


def load_view(view_id: str) -> dict[str, Any]:
    """Read a view record.

    Raises:
        GlobeStoreError: ``view_id_invalid``, ``view_not_found`` or ``view_unreadable``.
    """
    target = _find_view_path(view_id)
    if target is None:
        raise GlobeStoreError(
            "view_not_found",
            f"No saved globe view {view_id}. Show the layers again with show_on_globe.",
        )
    try:
        record = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GlobeStoreError(
            "view_unreadable", f"The saved globe view {view_id} cannot be read: {exc}"
        ) from exc
    if not isinstance(record, dict) or not isinstance(record.get("layers"), list):
        raise GlobeStoreError("view_unreadable", f"The saved globe view {view_id} is malformed.")
    return record


__all__ = [
    "ENV_GLOBE_DIR",
    "KIT_DATA_DIR_VAR",
    "KIT_LEGACY_DATA_FALLBACK_VAR",
    "VIEW_ID",
    "GlobeStoreError",
    "load_view",
    "new_view_id",
    "save_view",
    "store_dir",
]
