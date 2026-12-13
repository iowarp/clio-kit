"""Tests for the bounded MCP runtime cache lifecycle (issue #334)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from clio_kit.env_cache import (
    CacheInUseError,
    CachePolicy,
    EnvironmentInUseMarker,
    collect_cache_gc,
    evict_superseded_environments,
    load_cache_policy,
    maintain_after_build,
    measure_cache_budget,
)

# A deterministic pool of 64-hex-char project hashes. Only the first 24 chars
# name the environment directory, so the fixtures keep distinct prefixes.
_HASHES = [f"{index:02x}" + "a" * 62 for index in range(1, 10)]


def _policy(**overrides: Any) -> CachePolicy:
    base = {
        "keep_per_server": 1,
        "eviction_enabled": True,
        "prune_enabled": True,
        "max_cache_bytes": None,
    }
    base.update(overrides)
    return CachePolicy(**base)  # type: ignore[arg-type]


def _seed_spec(
    cache_root: Path,
    server: str,
    full_hash: str,
    *,
    mtime: float,
    env_bytes: int = 4096,
) -> tuple[Path, Path]:
    """Create the environment and project directories for one server spec."""
    env_dir = cache_root / "mcp-environments" / f"{server}-{full_hash[:24]}"
    project_dir = cache_root / "mcp-projects" / server / full_hash
    (env_dir / "bin").mkdir(parents=True, exist_ok=True)
    project_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "bin" / "python").write_bytes(b"x" * env_bytes)
    (project_dir / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    for target in (env_dir, project_dir):
        os.utime(target, (mtime, mtime))
    return env_dir, project_dir


def _events_collector() -> tuple[list[dict[str, Any]], Any]:
    events: list[dict[str, Any]] = []

    def emit(event: Any) -> None:
        events.append(dict(event))

    return events, emit


def test_build_next_spec_evicts_previous_keeping_newest(tmp_path: Path) -> None:
    """Building spec N+1 must evict spec N when keep-per-server is 1."""
    events, emit = _events_collector()
    old_env, old_project = _seed_spec(tmp_path, "spack", _HASHES[0], mtime=1_000.0)
    new_env, new_project = _seed_spec(tmp_path, "spack", _HASHES[1], mtime=2_000.0)

    report = evict_superseded_environments(
        tmp_path,
        "spack",
        keep_current=_HASHES[1],
        policy=_policy(keep_per_server=1),
        emit=emit,
    )

    assert not old_env.exists()
    assert not old_project.exists()
    assert new_env.exists()
    assert new_project.exists()
    assert [entry.hash_prefix for entry in report.evicted] == [_HASHES[0][:24]]
    assert report.bytes_freed > 0
    assert any(
        event["event"] == "env_evicted" and event["reason"] == "superseded"
        for event in events
    )


def test_keep_n_knob_retains_that_many_specs(tmp_path: Path) -> None:
    """A keep-per-server of 2 must retain the current build plus one newest spec."""
    old_env, _ = _seed_spec(tmp_path, "jarvis", _HASHES[0], mtime=1_000.0)
    mid_env, _ = _seed_spec(tmp_path, "jarvis", _HASHES[1], mtime=2_000.0)
    new_env, _ = _seed_spec(tmp_path, "jarvis", _HASHES[2], mtime=3_000.0)

    report = evict_superseded_environments(
        tmp_path,
        "jarvis",
        keep_current=_HASHES[2],
        policy=_policy(keep_per_server=2),
        emit=lambda _event: None,
    )

    assert new_env.exists()  # current build
    assert mid_env.exists()  # newest of the remainder
    assert not old_env.exists()  # oldest evicted
    assert [entry.hash_prefix for entry in report.evicted] == [_HASHES[0][:24]]


def test_disabled_eviction_retains_all_specs(tmp_path: Path) -> None:
    """The sabotage twin: disabling eviction must leave every stale spec on disk.

    This proves the keep-newest tests are load-bearing — if eviction silently
    became a no-op, ``test_build_next_spec_evicts_previous`` would fail while this
    test would pass, so the pair pins the real behavior in both directions.
    """
    old_env, old_project = _seed_spec(tmp_path, "spack", _HASHES[0], mtime=1_000.0)
    _seed_spec(tmp_path, "spack", _HASHES[1], mtime=2_000.0)

    report = evict_superseded_environments(
        tmp_path,
        "spack",
        keep_current=_HASHES[1],
        policy=_policy(eviction_enabled=False),
        emit=lambda _event: None,
    )

    assert old_env.exists()
    assert old_project.exists()
    assert report.evicted == ()


def test_in_use_environment_is_skipped_with_typed_reason(tmp_path: Path) -> None:
    """An environment held by a live launcher must be skipped, not deleted."""
    events, emit = _events_collector()
    old_env, old_project = _seed_spec(tmp_path, "slurm", _HASHES[0], mtime=1_000.0)
    _seed_spec(tmp_path, "slurm", _HASHES[1], mtime=2_000.0)

    with EnvironmentInUseMarker(tmp_path, old_env.name):
        report = evict_superseded_environments(
            tmp_path,
            "slurm",
            keep_current=_HASHES[1],
            policy=_policy(keep_per_server=1),
            emit=emit,
        )

    assert old_env.exists()
    assert old_project.exists()
    assert report.evicted == ()
    assert [entry.reason for entry in report.skipped_in_use] == ["in_use"]
    assert any(
        event["event"] == "env_evict_skipped" and event["reason"] == "in_use"
        for event in events
    )


def test_released_marker_no_longer_blocks_eviction(tmp_path: Path) -> None:
    """Once a holder exits, its environment becomes a normal eviction candidate."""
    old_env, _ = _seed_spec(tmp_path, "slurm", _HASHES[0], mtime=1_000.0)
    _seed_spec(tmp_path, "slurm", _HASHES[1], mtime=2_000.0)

    with EnvironmentInUseMarker(tmp_path, old_env.name):
        pass  # acquire then release

    report = evict_superseded_environments(
        tmp_path,
        "slurm",
        keep_current=_HASHES[1],
        policy=_policy(keep_per_server=1),
        emit=lambda _event: None,
    )

    assert not old_env.exists()
    assert [entry.hash_prefix for entry in report.evicted] == [_HASHES[0][:24]]


def test_gc_refuses_when_any_environment_is_in_use(tmp_path: Path) -> None:
    """Bulk gc must refuse entirely while any environment is held, deleting none."""
    events, emit = _events_collector()
    held_env, _ = _seed_spec(tmp_path, "spack", _HASHES[0], mtime=1_000.0)
    other_env, _ = _seed_spec(tmp_path, "spack", _HASHES[1], mtime=2_000.0)

    with EnvironmentInUseMarker(tmp_path, held_env.name):
        with pytest.raises(CacheInUseError):
            collect_cache_gc(
                tmp_path,
                policy=_policy(keep_per_server=1),
                uv_executable="uv",
                emit=emit,
            )

    assert held_env.exists()
    assert other_env.exists()
    assert any(event["event"] == "cache_gc_refused" for event in events)


def test_gc_collapses_every_server_to_keep_n(tmp_path: Path) -> None:
    """With nothing in use, gc must collapse each server to its newest N specs."""
    spack_old, _ = _seed_spec(tmp_path, "spack", _HASHES[0], mtime=1_000.0)
    spack_new, _ = _seed_spec(tmp_path, "spack", _HASHES[1], mtime=2_000.0)
    jarvis_old, _ = _seed_spec(tmp_path, "jarvis", _HASHES[2], mtime=1_500.0)
    jarvis_new, _ = _seed_spec(tmp_path, "jarvis", _HASHES[3], mtime=2_500.0)
    (tmp_path / "uv-cache").mkdir(parents=True)

    eviction, prune = collect_cache_gc(
        tmp_path,
        policy=_policy(keep_per_server=1),
        uv_executable="uv",
        emit=lambda _event: None,
        dry_run=False,
    )

    assert spack_new.exists() and jarvis_new.exists()
    assert not spack_old.exists() and not jarvis_old.exists()
    assert {entry.server for entry in eviction.evicted} == {"spack", "jarvis"}
    # prune is attempted against the real uv; tolerate whatever the box reports.
    assert prune.ran or prune.reason in {"cache_absent", "prune_disabled"}


def test_gc_dry_run_reports_without_deleting(tmp_path: Path) -> None:
    """A dry-run gc must enumerate eviction candidates but delete nothing."""
    old_env, _ = _seed_spec(tmp_path, "spack", _HASHES[0], mtime=1_000.0)
    _seed_spec(tmp_path, "spack", _HASHES[1], mtime=2_000.0)

    eviction, prune = collect_cache_gc(
        tmp_path,
        policy=_policy(keep_per_server=1),
        uv_executable="uv",
        emit=lambda _event: None,
        dry_run=True,
    )

    assert old_env.exists()  # nothing removed
    assert [entry.hash_prefix for entry in eviction.evicted] == [_HASHES[0][:24]]
    assert not prune.ran and prune.reason == "dry_run"


def test_load_cache_policy_reads_configuration(tmp_path: Path) -> None:
    """Configuration knobs must be honored from the process environment."""
    policy = load_cache_policy(
        {
            "CLIO_KIT_ENV_KEEP": "3",
            "CLIO_KIT_ENV_EVICTION": "0",
            "CLIO_KIT_UV_CACHE_PRUNE": "off",
            "CLIO_KIT_CACHE_MAX_BYTES": "1048576",
        },
        emit=lambda _event: None,
    )

    assert policy.keep_per_server == 3
    assert policy.eviction_enabled is False
    assert policy.prune_enabled is False
    assert policy.max_cache_bytes == 1_048_576


def test_measure_cache_budget_flags_over_budget(tmp_path: Path) -> None:
    """The advisory budget must emit a typed over-budget event when exceeded."""
    events, emit = _events_collector()
    _seed_spec(tmp_path, "spack", _HASHES[0], mtime=1_000.0, env_bytes=8192)

    report = measure_cache_budget(
        tmp_path, policy=_policy(max_cache_bytes=1), emit=emit
    )

    assert report.over_budget
    assert report.measured is True
    assert report.total_bytes >= 8192
    assert any(event["event"] == "cache_over_budget" for event in events)


def test_maintain_after_build_measures_configured_budget(tmp_path: Path) -> None:
    """A configured launch budget must measure and report the cache footprint."""
    events, emit = _events_collector()
    current = _HASHES[0]
    _seed_spec(tmp_path, "geo", current, mtime=1_000.0, env_bytes=8192)

    _eviction, _prune, budget = maintain_after_build(
        tmp_path,
        "geo",
        project_sha256=current,
        uv_executable="uv",
        policy=_policy(
            eviction_enabled=False,
            prune_enabled=False,
            max_cache_bytes=1,
        ),
        emit=emit,
    )

    assert budget.measured is True
    assert budget.total_bytes is not None
    assert budget.total_bytes >= 8192
    assert budget.max_bytes == 1
    assert budget.over_budget is True
    assert any(event.get("event") == "cache_over_budget" for event in events)
