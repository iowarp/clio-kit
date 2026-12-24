"""Self-healing of half-built cached MCP environments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


from clio_kit.environment_build import (
    discard_partial_environment,
    environment_bin_dir,
    environment_entry_executable,
    environment_interpreter,
    is_prepared_python_environment,
    python_environment_marker,
    write_python_environment_marker,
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


def _install_entry(environment: Path, entry: str) -> Path:
    bin_dir = environment_bin_dir(environment)
    bin_dir.mkdir(parents=True, exist_ok=True)
    executable = bin_dir / (f"{entry}.exe" if os.name == "nt" else entry)
    executable.write_bytes(b"#!/bin/sh\n")
    if os.name != "nt":
        executable.chmod(0o755)
    return executable


def test_prepared_python_environment_marker_validates_and_invalidates(
    tmp_path: Path,
) -> None:
    environment = _environment(tmp_path)
    _complete(environment)
    entry = _install_entry(environment, "web-mcp")
    sha = "a" * 64

    assert not is_prepared_python_environment(
        environment, project_sha256=sha, entry="web-mcp"
    )
    write_python_environment_marker(environment, project_sha256=sha)
    assert python_environment_marker(environment).is_file()
    assert is_prepared_python_environment(
        environment, project_sha256=sha, entry="web-mcp"
    )
    assert environment_entry_executable(environment, "web-mcp") == entry

    assert not is_prepared_python_environment(
        environment, project_sha256="b" * 64, entry="web-mcp"
    )
    assert not is_prepared_python_environment(
        environment, project_sha256=sha, entry="other-mcp"
    )
    entry.unlink()
    assert not is_prepared_python_environment(
        environment, project_sha256=sha, entry="web-mcp"
    )

    environment_interpreter(environment).unlink()
    assert discard_partial_environment(
        tmp_path, environment, server="web", emit=lambda _e: None
    )
    assert not python_environment_marker(environment).exists()


def test_warm_python_launch_skips_sync_prune_and_uv_run(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import clio_kit

    server_path = tmp_path / "servers" / "web"
    server_path.mkdir(parents=True)
    (server_path / "pyproject.toml").write_text(
        "[project]\nname = 'web-mcp'\nversion = '1.0.0'\n", encoding="utf-8"
    )
    (server_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(cache_root))

    builds: list[str] = []
    prunes: list[str] = []
    launched: list[tuple[list[str], dict[str, str]]] = []
    expected_env = clio_kit.locked_server_environment(server_path)

    def fake_build(
        runtime: str,
        runtime_project: Path,
        entry_command: str,
        child_environment: dict[str, str],
    ) -> bool:
        builds.append(entry_command)
        _complete(expected_env)
        _install_entry(expected_env, entry_command)
        return True

    monkeypatch.setattr(clio_kit, "_build_locked_environment", fake_build)
    monkeypatch.setattr(
        clio_kit,
        "_maintain_cache_after_build",
        lambda runtime, uv: prunes.append(runtime.server),
    )
    monkeypatch.setattr(
        clio_kit,
        "_run_child_command",
        lambda cmd, entry, env: launched.append((list(cmd), dict(env))),
    )
    monkeypatch.setattr(
        clio_kit.environment_build,
        "create_environment_atomically",
        lambda *args, **kwargs: False,
    )

    clio_kit._run_locked_local_server(
        server_path, "web-mcp", ("--flag",), {"PATH": "orig"}
    )
    assert builds == ["web-mcp"]
    assert prunes == ["web"]
    assert python_environment_marker(expected_env).is_file()

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("warm launch must not rebuild or prune")

    monkeypatch.setattr(clio_kit, "_build_locked_environment", fail_if_called)
    monkeypatch.setattr(clio_kit, "_maintain_cache_after_build", fail_if_called)
    monkeypatch.setattr(clio_kit, "_locked_environment_build", fail_if_called)

    clio_kit._run_locked_local_server(
        server_path, "web-mcp", ("--warm",), {"PATH": "orig"}
    )
    assert len(launched) == 2
    warm_cmd, warm_env = launched[1]
    assert warm_cmd == [
        str(environment_entry_executable(expected_env, "web-mcp")),
        "--warm",
    ]
    assert warm_env["VIRTUAL_ENV"] == str(expected_env)
    assert warm_env["PATH"].startswith(
        f"{environment_bin_dir(expected_env)}{os.pathsep}"
    )
