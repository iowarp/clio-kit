"""What the server pins and where it keeps things."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path

SERVER_VERSION = "1.0.0"
#: The engine's packages. The application is used as these versions ship it.
ENGINE_PACKAGES = ("trame-slicer[standalone]==2.1.1", "slicer-core==5.11.0.6")
#: The Python the engine's environment is made with (slicer-core: 3.10 to 3.13).
ENGINE_PYTHON = "3.12"
#: About how much the environment takes on disk, for the progress text.
ENGINE_SIZE_MB = 1000
#: Systems slicer-core has wheels for.
SUPPORTED = {
    ("linux", "x86_64"): "Linux x86-64",
    ("win32", "amd64"): "Windows x64",
    ("darwin", "arm64"): "macOS on Apple silicon",
}
#: A file naming a running engine to attach to: {"address": "127.0.0.1:PORT",
#: "token": "..."} (a service's ready record has the same two facts).
ENDPOINT_ENV = "SLICER3D_ENGINE_ENDPOINT"


def system_key() -> tuple[str, str]:
    machine = platform.machine().lower()
    return sys.platform, {"aarch64": "arm64", "x64": "amd64"}.get(machine, machine)


def supported_system() -> str | None:
    """This system's name when the engine has wheels for it, else None."""
    return SUPPORTED.get(system_key())


def _base(kind: str) -> Path:
    import platformdirs

    chooser = {
        "cache": platformdirs.user_cache_dir,
        "state": platformdirs.user_state_dir,
    }[kind]
    return Path(chooser("clio-kit", appauthor=False)) / "slicer3d"


def engine_folder() -> Path:
    """Where the engine's environment lives: under the host's cache folder when it
    names one, else clio-kit's own cache. One folder per set of pinned packages."""
    pins = hashlib.sha256("\n".join((*ENGINE_PACKAGES, ENGINE_PYTHON)).encode()).hexdigest()[:12]
    configured = os.environ.get("CLIO_KIT_CACHE_DIR", "").strip()
    root = Path(configured).expanduser() / "slicer3d-engine" if configured else _base("cache")
    return root / f"engine-{pins}"


def state_folder() -> Path:
    """Where scenes, logs and the endpoint record are kept.

    ``SLICER3D_STATE_DIR`` when set. Else, under a host that names its cache
    folder, a folder beside the engine's: a host that confines this server lets
    it write there and nowhere else under the home folder. Else clio-kit's own
    state folder.
    """
    configured = os.environ.get("SLICER3D_STATE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    granted = os.environ.get("CLIO_KIT_CACHE_DIR", "").strip()
    if granted:
        return Path(granted).expanduser() / "slicer3d-state"
    return _base("state")


def endpoint_file() -> Path:
    configured = os.environ.get(ENDPOINT_ENV, "").strip()
    return Path(configured).expanduser() if configured else state_folder() / "endpoint.json"


def attached_record() -> Path:
    """This server's own copy of the endpoint record a caller named (see ``open_view``)."""
    return state_folder() / "attached" / "endpoint.json"


def attached_name() -> str | None:
    """The path the caller named that record by, kept so a later call can name it again."""
    try:
        return attached_record().with_name("named.txt").read_text(encoding="utf-8")
    except OSError:
        return None


def attached_address() -> str | None:
    """The engine's address on this machine a caller gave after the record was written.

    A forward that was started again may listen on another port than the one the
    record names; what forwards the port reports the current one, and it is kept
    beside the record. It holds no secret.
    """
    try:
        text = attached_record().with_name("address.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def scene_folder(volume: str, stamp: str) -> Path:
    """A folder for one opening of one volume's scene."""
    key = hashlib.sha256(str(Path(volume)).encode()).hexdigest()[:16]
    return state_folder() / "scenes" / key / stamp


def earlier_scene(volume: str) -> Path | None:
    """The newest saved scene of this volume, if one was kept."""
    key = hashlib.sha256(str(Path(volume)).encode()).hexdigest()[:16]
    found = sorted((state_folder() / "scenes" / key).glob("*/scene.mrb"))
    return found[-1] if found else None
