"""Self-healing of half-built cached MCP environments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


from clio_kit.environment_build import (
    discard_partial_environment,
    environment_interpreter,
)
from clio_kit.environment_locks import EnvironmentBuildLock, _FileLock, locks_dir


def _poison(environment: Path) -> None:
    """Recreate what an interrupted first ``uv sync`` left on a Windows host."""
    (environment / "Scripts").mkdir(parents=True)
    (environment / ".gitignore").write_text("*\n", encoding="utf-8")
    (environment / "CACHEDIR.TAG").write_text("Signature\n", encoding="utf-8")


def _complete(environment: Path) -> None:
    interpreter = environment_interpreter(environment)
    interpreter.parent.mkdir(parents=True, exist_ok=True)
    interpreter.write_bytes(b"")
    (environment / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")


def _environment(cache_root: Path) -> Path:
    return cache_root / "mcp-environments" / f"web-{'a' * 24}"


def test_discard_removes_environment_without_interpreter(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _poison(environment)
    events: list[dict[str, Any]] = []

    assert discard_partial_environment(
        tmp_path, environment, server="web", emit=lambda e: events.append(dict(e))
    )

    assert not environment.exists()
    assert not list(environment.parent.glob("*.tmp"))
    assert events[0]["event"] == "partial_environment_discarded"


def test_discard_keeps_complete_and_empty_environments(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    environment.mkdir(parents=True)
    assert not discard_partial_environment(
        tmp_path, environment, server="web", emit=lambda _e: None
    )
    _complete(environment)
    assert not discard_partial_environment(
        tmp_path, environment, server="web", emit=lambda _e: None
    )
    assert environment_interpreter(environment).is_file()


def test_discard_keeps_environment_another_launcher_holds(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _poison(environment)
    lock_dir = locks_dir(tmp_path, environment.name)
    lock_dir.mkdir(parents=True)
    other = _FileLock(lock_dir / f"{os.getpid() + 1}.lock")
    other.acquire()
    try:
        assert not discard_partial_environment(
            tmp_path, environment, server="web", emit=lambda _e: None
        )
    finally:
        other.release()
    assert (environment / "CACHEDIR.TAG").exists()


def test_build_lock_is_exclusive_and_times_out(tmp_path: Path) -> None:
    with EnvironmentBuildLock(tmp_path, "web-x") as first:
        assert first
        with EnvironmentBuildLock(tmp_path, "web-x", timeout=0) as second:
            assert not second
    with EnvironmentBuildLock(tmp_path, "web-x", timeout=0) as again:
        assert again
