"""The engine's environment, made on first use."""

from __future__ import annotations

import ctypes.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import config


class EnvironmentError_(Exception):
    """Why the engine's environment is not usable, with a code."""

    def __init__(self, code: str, text: str) -> None:
        super().__init__(text)
        self.code = code
        self.text = text


Progress = Callable[[float, float, str], None]


def python_in(folder: Path) -> Path:
    env = folder / "env"
    return env / "Scripts" / "python.exe" if sys.platform == "win32" else env / "bin" / "python"


def is_ready(folder: Path) -> bool:
    return (folder / "ready.json").is_file() and python_in(folder).exists()


def check_system() -> None:
    """Refuse on a fact that makes starting impossible: no wheels, or no renderer."""
    if config.supported_system() is None:
        names = ", ".join(sorted(config.SUPPORTED.values()))
        mine = " ".join(config.system_key())
        raise EnvironmentError_(
            "unsupported_system",
            f"3D Slicer's core has no packages for this system ({mine}). "
            f"The supported systems are {names}. A remote node can run it instead.",
        )
    if config.system_key()[0].startswith("linux") and not (
        ctypes.util.find_library("EGL") or ctypes.util.find_library("OSMesa")
    ):
        raise EnvironmentError_(
            "no_renderer",
            "Drawing with no display needs the system's EGL or OSMesa library, and "
            "neither is installed. On Debian or Ubuntu: apt install libegl1 "
            "libgl1-mesa-dri (or libosmesa6). On Fedora or RHEL: dnf install "
            "mesa-libEGL mesa-dri-drivers.",
        )


def _folder_mb(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total // 2**20


def _run(command: list[str], log: Path, note: Callable[[], None]) -> None:
    """Run one step, its output to the log; ``note`` is called while it runs."""
    with open(log, "ab") as out:
        out.write(("\n$ " + " ".join(command) + "\n").encode())
        out.flush()
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT
        )
        while process.poll() is None:
            note()
            time.sleep(1.0)
    if process.returncode != 0:
        tail = log.read_text("utf-8", "replace")[-800:]
        raise EnvironmentError_(
            "engine_install_failed",
            f"Making the engine's environment failed at `{command[0]} {command[1]}` "
            f"(exit {process.returncode}). The log is {log}. Its end:\n{tail}",
        )


_building = threading.Lock()


def ensure(progress: Progress | None = None) -> Path:
    """The engine's folder with its environment in it, building it once.

    Installing is the heavy step (about a gigabyte), so it is reported as
    progress: the step, and how much is on disk so far.
    """
    check_system()
    folder = config.engine_folder()
    if is_ready(folder):
        return folder
    report = progress or (lambda *_: None)
    with _building:
        if is_ready(folder):
            return folder
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "install.log"
        env = folder / "env"
        if env.exists():
            shutil.rmtree(env)  # a build that did not finish
        python = python_in(folder)
        uv = shutil.which("uv")
        report(0, 100, "Making the environment for 3D Slicer's core (first use only).")
        if uv:
            make = [uv, "venv", "--python", config.ENGINE_PYTHON, str(env)]
            install = [
                uv,
                "pip",
                "install",
                "--python",
                str(python),
                "--only-binary",
                ":all:",
            ]
        else:
            make = [sys.executable, "-m", "venv", str(env)]
            install = [str(python), "-m", "pip", "install", "--only-binary", ":all:"]
        _run(make, log, lambda: None)

        def installing() -> None:
            done = _folder_mb(env)
            share = min(95.0, 5 + 90 * done / config.ENGINE_SIZE_MB)
            report(share, 100, f"Installing 3D Slicer's core: {done} MB of about "
                   f"{config.ENGINE_SIZE_MB} MB on disk.")  # fmt: skip

        _run([*install, *config.ENGINE_PACKAGES], log, installing)
        report(96, 100, "Checking the installed engine.")
        _run([str(python), "-c", "import slicer, trame_slicer"], log, lambda: None)
        size = _folder_mb(env)
        (folder / "ready.json").write_text(
            json.dumps(
                {
                    "packages": config.ENGINE_PACKAGES,
                    "size_mb": size,
                    "made": time.time(),
                }
            )
        )
        report(100, 100, f"The engine's environment is ready ({size} MB).")
    return folder
