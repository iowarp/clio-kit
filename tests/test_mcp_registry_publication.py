"""Tests for MCP Registry reconciliation, publication, and verification."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import ModuleType
from typing import Any
import urllib.parse

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _load_script(module_name: str, filename: str) -> ModuleType:
    script = REPOSITORY_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load script: {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


VERIFIER = _load_script(
    "clio_kit_verify_mcp_registry_release",
    "verify_mcp_registry_release.py",
)
PUBLISHER = _load_script(
    "clio_kit_publish_mcp_registry",
    "publish_mcp_registry.py",
)


def _manifest(
    server: str,
    *,
    version: str,
    pypi_version: str = "2.15.0",
    description: str | None = None,
    packages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "$schema": "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json",
        "name": f"io.github.iowarp/{server}-mcp",
        "title": f"CLIO {server.replace('-', ' ').title()}",
        "description": description or f"{server} scientific MCP server",
        "version": version,
        "repository": {"url": "https://github.com/iowarp/clio-kit", "source": "github"},
        "packages": packages
        or [
            {
                "registryType": "pypi",
                "identifier": "clio-kit",
                "version": pypi_version,
                "transport": {"type": "stdio"},
                "packageArguments": [
                    {"type": "positional", "value": "mcp-server"},
                    {"type": "positional", "value": server},
                ],
            }
        ],
        "tools": [{"name": "ping", "description": "Check server"}],
        "tags": ["scientific-computing"],
        "scope": "scientific",
    }


def _registry_record(
    manifest: dict[str, Any],
    *,
    status: str = "active",
) -> dict[str, Any]:
    projected = VERIFIER._registry_manifest_projection(manifest)
    return {
        "server": projected,
        "_meta": {
            "io.modelcontextprotocol.registry/official": {
                "status": status,
                "isLatest": True,
            }
        },
    }


def _write_catalog(
    root: Path,
    *,
    versions: dict[str, str],
    publish: list[str],
    manifests: dict[str, dict[str, Any]],
) -> None:
    lines = [
        "schema-version = 1",
        "",
        "[mcp-registry-release]",
        f"publish = {json.dumps(publish)}",
        "",
        "[servers]",
    ]
    for name in sorted(versions):
        lines.append(f'{name} = "{versions[name]}"')
    root.mkdir(parents=True, exist_ok=True)
    (root / "mcp-server-versions.toml").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    for name, manifest in manifests.items():
        server_dir = root / "mcp-servers" / name
        server_dir.mkdir(parents=True, exist_ok=True)
        (server_dir / "server.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


@contextmanager
def _fake_registry(
    responses: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]],
) -> Iterator[tuple[str, list[tuple[str, str]]]]:
    """Run a local HTTP MCP Registry stub over 127.0.0.1."""
    requests_seen: list[tuple[str, str]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parts = self.path.strip("/").split("/")
            if (
                len(parts) != 5
                or parts[:2] != ["v0.1", "servers"]
                or parts[3] != "versions"
            ):
                self.send_response(404)
                self.end_headers()
                return
            name = urllib.parse.unquote(parts[2])
            version = urllib.parse.unquote(parts[4])
            key = (name, version)
            with lock:
                requests_seen.append(key)
                queue = responses.get(key)
                if not queue:
                    status_code, payload = 404, {"title": "Not Found", "status": 404}
                elif len(queue) == 1:
                    status_code, payload = queue[0]
                else:
                    status_code, payload = queue.pop(0)
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}", requests_seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_changed_only_catalog_and_missing_prior_entries_publish_only_absent_versions(
    tmp_path: Path,
) -> None:
    """Full catalog reconciles against live registry: skips earlier releases, publishes 404s."""
    manifests = {
        "adios": _manifest("adios", version="2.3.3", pypi_version="2.15.0"),
        "hdf5": _manifest("hdf5", version="2.3.3", pypi_version="2.15.0"),
        "scientific-catalog": _manifest(
            "scientific-catalog", version="1.1.7", pypi_version="2.15.0"
        ),
        "slicer3d": _manifest("slicer3d", version="1.0.0", pypi_version="2.15.0"),
    }
    _write_catalog(
        tmp_path,
        versions={
            "adios": "2.3.3",
            "hdf5": "2.3.3",
            "scientific-catalog": "1.1.7",
            "slicer3d": "1.0.0",
        },
        publish=["adios", "hdf5", "scientific-catalog", "slicer3d"],
        manifests=manifests,
    )
    responses: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {
        ("io.github.iowarp/adios-mcp", "2.3.3"): [
            (
                200,
                _registry_record(
                    _manifest("adios", version="2.3.3", pypi_version="2.14.0")
                ),
            )
        ],
        ("io.github.iowarp/scientific-catalog-mcp", "1.1.7"): [
            (
                200,
                _registry_record(
                    _manifest(
                        "scientific-catalog", version="1.1.7", pypi_version="2.12.7"
                    )
                ),
            )
        ],
    }
    commands: list[tuple[str, str]] = []

    def runner(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1:] == ["login", "github-oidc"]:
            commands.append(("login", cwd.name))
            return subprocess.CompletedProcess(cmd, 0, "Successfully logged in\n", "")
        assert cmd[1:] == ["publish"]
        server_name = cwd.name
        commands.append(("publish", server_name))
        local = manifests[server_name]
        responses[(local["name"], local["version"])] = [(200, _registry_record(local))]
        return subprocess.CompletedProcess(cmd, 0, "Published\n", "")

    with _fake_registry(responses) as (base_url, _):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            preflight_attempts=2,
            preflight_retry_delay=0.0,
            verify_attempts=3,
            verify_retry_delay=0.0,
            runner=runner,
            sleep_fn=lambda _: None,
        )

    assert report.ok
    assert report.already_published == {
        "adios": ("2.14.0", "2.15.0"),
        "scientific-catalog": ("2.12.7", "2.15.0"),
    }
    assert report.missing == ["hdf5", "slicer3d"]
    assert report.published == ["hdf5", "slicer3d"]
    assert report.exact == []
    assert commands == [
        ("login", tmp_path.name),
        ("publish", "hdf5"),
        ("publish", "slicer3d"),
    ]


def test_zero_change_catalog_skips_oidc_login_and_publish(tmp_path: Path) -> None:
    """When every server is already registered, neither OIDC login nor publish runs."""
    manifests = {
        "adios": _manifest("adios", version="2.3.3", pypi_version="2.15.0"),
        "arxiv": _manifest("arxiv", version="2.2.9", pypi_version="2.15.0"),
    }
    _write_catalog(
        tmp_path,
        versions={"adios": "2.3.3", "arxiv": "2.2.9"},
        publish=["adios", "arxiv"],
        manifests=manifests,
    )
    responses = {
        ("io.github.iowarp/adios-mcp", "2.3.3"): [
            (
                200,
                _registry_record(
                    _manifest("adios", version="2.3.3", pypi_version="2.14.0")
                ),
            )
        ],
        ("io.github.iowarp/arxiv-mcp", "2.2.9"): [
            (
                200,
                _registry_record(
                    _manifest("arxiv", version="2.2.9", pypi_version="2.15.0")
                ),
            )
        ],
    }

    def fail_if_called(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    with _fake_registry(responses) as (base_url, _):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            runner=fail_if_called,
            sleep_fn=lambda _: None,
        )

    assert report.ok
    assert report.already_published == {"adios": ("2.14.0", "2.15.0")}
    assert report.exact == ["arxiv"]
    assert report.missing == []
    assert report.published == []


@pytest.mark.parametrize(
    ("case_name", "local_manifest", "registered_record", "expected_error"),
    [
        (
            "description-drift",
            _manifest(
                "adios",
                version="2.3.3",
                pypi_version="2.15.0",
                description="Updated text",
            ),
            _registry_record(
                _manifest(
                    "adios",
                    version="2.3.3",
                    pypi_version="2.14.0",
                    description="Old text",
                )
            ),
            "differs",
        ),
        (
            "newer-registered-launcher",
            _manifest("adios", version="2.3.3", pypi_version="2.15.0"),
            _registry_record(
                _manifest("adios", version="2.3.3", pypi_version="2.16.0")
            ),
            "coordinates differ",
        ),
        (
            "non-stable-registered-launcher",
            _manifest("adios", version="2.3.3", pypi_version="2.15.0"),
            _registry_record(
                _manifest("adios", version="2.3.3", pypi_version="2.14.0.dev1")
            ),
            "coordinates differ",
        ),
        (
            "non-clio-kit-package-drift",
            _manifest(
                "custom",
                version="1.0.0",
                packages=[
                    {
                        "registryType": "npm",
                        "identifier": "@example/custom-mcp",
                        "version": "2.0.0",
                        "transport": {"type": "stdio"},
                    }
                ],
            ),
            _registry_record(
                _manifest(
                    "custom",
                    version="1.0.0",
                    packages=[
                        {
                            "registryType": "npm",
                            "identifier": "@example/custom-mcp",
                            "version": "1.9.0",
                            "transport": {"type": "stdio"},
                        }
                    ],
                )
            ),
            "coordinates differ",
        ),
        (
            "inactive-status",
            _manifest("adios", version="2.3.3", pypi_version="2.15.0"),
            _registry_record(
                _manifest("adios", version="2.3.3", pypi_version="2.14.0"),
                status="deprecated",
            ),
            "not active",
        ),
        (
            "package-args-drift",
            _manifest("adios", version="2.3.3", pypi_version="2.15.0"),
            _registry_record(
                _manifest(
                    "adios",
                    version="2.3.3",
                    pypi_version="2.14.0",
                    packages=[
                        {
                            "registryType": "pypi",
                            "identifier": "clio-kit",
                            "version": "2.14.0",
                            "transport": {"type": "stdio"},
                            "packageArguments": [
                                {"type": "positional", "value": "mcp-server"},
                                {"type": "positional", "value": "other"},
                            ],
                        }
                    ],
                )
            ),
            "differs",
        ),
    ],
)
def test_true_mismatches_abort_preflight_before_publishing(
    tmp_path: Path,
    case_name: str,
    local_manifest: dict[str, Any],
    registered_record: dict[str, Any],
    expected_error: str,
) -> None:
    """Every true mismatch fails preflight loudly without running mcp-publisher."""
    server_name = "custom" if case_name == "non-clio-kit-package-drift" else "adios"
    missing_manifest = _manifest("hdf5", version="2.3.3", pypi_version="2.15.0")
    _write_catalog(
        tmp_path,
        versions={server_name: local_manifest["version"], "hdf5": "2.3.3"},
        publish=sorted([server_name, "hdf5"]),
        manifests={server_name: local_manifest, "hdf5": missing_manifest},
    )
    responses = {
        (local_manifest["name"], local_manifest["version"]): [(200, registered_record)]
    }

    def fail_if_called(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"publish must not run after preflight mismatch: {cmd}")

    with _fake_registry(responses) as (base_url, _):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            runner=fail_if_called,
            sleep_fn=lambda _: None,
        )

    assert not report.ok
    assert server_name in report.preflight_failures
    assert expected_error in report.preflight_failures[server_name]
    assert report.published == []


def test_phased_execution_and_oidc_freshness_through_slow_verification(
    tmp_path: Path,
) -> None:
    """All publishes run before slow verify; TTL and 401 refresh OIDC safely."""
    manifests = {
        "hdf5": _manifest("hdf5", version="2.3.3", pypi_version="2.15.0"),
        "paraview": _manifest("paraview", version="3.3.21", pypi_version="2.15.0"),
        "slicer3d": _manifest("slicer3d", version="1.0.0", pypi_version="2.15.0"),
    }
    _write_catalog(
        tmp_path,
        versions={"hdf5": "2.3.3", "paraview": "3.3.21", "slicer3d": "1.0.0"},
        publish=["hdf5", "paraview", "slicer3d"],
        manifests=manifests,
    )
    responses: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    events: list[str] = []
    clock_state = {"now": 100.0}
    paraview_attempts = {"count": 0}

    def clock() -> float:
        return clock_state["now"]

    def runner(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1:] == ["login", "github-oidc"]:
            events.append(f"login@{int(clock_state['now'])}")
            return subprocess.CompletedProcess(cmd, 0, "Logged in\n", "")
        assert cmd[1:] == ["publish"]
        server_name = cwd.name
        events.append(f"publish:{server_name}")
        if server_name == "hdf5":
            # Simulate a slow upload pushing elapsed time beyond login_ttl_seconds.
            clock_state["now"] += 130.0
            local = manifests[server_name]
            # Slow read-after-write propagation: 2x 404 before 200 OK.
            responses[(local["name"], local["version"])] = [
                (404, {"title": "Not Found"}),
                (404, {"title": "Not Found"}),
                (200, _registry_record(local)),
            ]
            return subprocess.CompletedProcess(cmd, 0, "Published\n", "")
        if server_name == "paraview":
            paraview_attempts["count"] += 1
            if paraview_attempts["count"] == 1:
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    "",
                    'Error: publish failed: server returned status 401: {"code":"token_expired"}\n',
                )
            local = manifests[server_name]
            responses[(local["name"], local["version"])] = [
                (200, _registry_record(local))
            ]
            return subprocess.CompletedProcess(cmd, 0, "Published\n", "")
        local = manifests[server_name]
        responses[(local["name"], local["version"])] = [(200, _registry_record(local))]
        return subprocess.CompletedProcess(cmd, 0, "Published\n", "")

    def tracked_verify(manifest_path: Path, **kwargs: Any) -> Any:
        server_name = manifest_path.parent.name
        events.append(f"verify:{server_name}")
        return VERIFIER.verify_registry_version_with_retries(
            manifest_path,
            sleep_fn=lambda _: None,
            **kwargs,
        )

    with _fake_registry(responses) as (base_url, _):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            verify_attempts=4,
            verify_retry_delay=0.0,
            login_ttl_seconds=120.0,
            runner=runner,
            verify_fn=tracked_verify,
            clock=clock,
            sleep_fn=lambda _: None,
        )

    assert report.ok
    assert report.published == ["hdf5", "paraview", "slicer3d"]
    # Initial login -> hdf5 -> TTL refresh -> paraview 401 -> forced refresh -> paraview retry -> slicer3d -> all verifies AFTER all publishes.
    assert events == [
        "login@100",
        "publish:hdf5",
        "login@230",
        "publish:paraview",
        "login@230",
        "publish:paraview",
        "publish:slicer3d",
        "verify:hdf5",
        "verify:paraview",
        "verify:slicer3d",
    ]


def test_rerun_and_duplicate_race_verify_exact_manifest(tmp_path: Path) -> None:
    """Reruns skip exact prior attempts; raced duplicates must still match strictly."""
    manifests = {
        "hdf5": _manifest("hdf5", version="2.3.3", pypi_version="2.15.0"),
        "paraview": _manifest("paraview", version="3.3.21", pypi_version="2.15.0"),
        "slurm": _manifest("slurm", version="3.1.3", pypi_version="2.15.0"),
    }
    _write_catalog(
        tmp_path,
        versions={"hdf5": "2.3.3", "paraview": "3.3.21", "slurm": "3.1.3"},
        publish=["hdf5", "paraview", "slurm"],
        manifests=manifests,
    )
    # hdf5 already exact from attempt 1; paraview & slurm 404 on preflight, then race as duplicates.
    # paraview lands with exact 2.15.0; slurm lands with wrong 2.14.0 -> MUST fail strict post-publish check!
    responses: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {
        ("io.github.iowarp/hdf5-mcp", "2.3.3"): [
            (200, _registry_record(manifests["hdf5"]))
        ]
    }

    def runner(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1:] == ["login", "github-oidc"]:
            return subprocess.CompletedProcess(cmd, 0, "Logged in\n", "")
        server_name = cwd.name
        if server_name == "paraview":
            responses[("io.github.iowarp/paraview-mcp", "3.3.21")] = [
                (200, _registry_record(manifests["paraview"]))
            ]
        else:
            responses[("io.github.iowarp/slurm-mcp", "3.1.3")] = [
                (
                    200,
                    _registry_record(
                        _manifest("slurm", version="3.1.3", pypi_version="2.14.0")
                    ),
                )
            ]
        return subprocess.CompletedProcess(
            cmd,
            1,
            "",
            'Error: publish failed: server returned status 400: {"code":"version_already_exists"}\n',
        )

    with _fake_registry(responses) as (base_url, _):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            verify_attempts=3,
            verify_retry_delay=0.0,
            runner=runner,
            sleep_fn=lambda _: None,
        )

    assert not report.ok
    assert report.exact == ["hdf5"]
    assert report.raced_duplicates == ["paraview"]
    assert "slurm" in report.verify_failures
    assert "coordinates differ" in report.verify_failures["slurm"]


def test_real_failures_are_preserved_across_preflight_auth_publish_and_verify(
    tmp_path: Path,
) -> None:
    """500 transport errors, version drift, auth failures, and 422 publish errors all fail loudly."""
    # 1. Non-404 preflight 500 is NEVER treated as 404/missing.
    manifests = {"hdf5": _manifest("hdf5", version="2.3.3", pypi_version="2.15.0")}
    _write_catalog(
        tmp_path,
        versions={"hdf5": "2.3.3"},
        publish=["hdf5"],
        manifests=manifests,
    )
    responses = {
        ("io.github.iowarp/hdf5-mcp", "2.3.3"): [
            (500, {"title": "Internal Server Error"})
        ]
    }
    sleeps: list[float] = []
    with _fake_registry(responses) as (base_url, seen):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            preflight_attempts=3,
            preflight_retry_delay=0.5,
            sleep_fn=sleeps.append,
        )
    assert not report.ok
    assert "hdf5" in report.preflight_failures
    assert "500" in report.preflight_failures["hdf5"]
    assert len(seen) == 3
    assert sleeps == [0.5, 0.5]

    # 2. Persistent 401 after refresh and non-duplicate 422 errors fail cleanly.
    root2 = tmp_path / "case2"
    manifests2 = {
        "hdf5": _manifest("hdf5", version="2.3.3", pypi_version="2.15.0"),
        "slurm": _manifest("slurm", version="3.1.3", pypi_version="2.15.0"),
    }
    _write_catalog(
        root2,
        versions={"hdf5": "2.3.3", "slurm": "3.1.3"},
        publish=["hdf5", "slurm"],
        manifests=manifests2,
    )
    calls: list[tuple[str, str]] = []

    def failing_runner(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1:] == ["login", "github-oidc"]:
            calls.append(("login", cwd.name))
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
        calls.append(("publish", cwd.name))
        if cwd.name == "hdf5":
            return subprocess.CompletedProcess(
                cmd, 1, "", 'status 401: {"code":"token_expired"}\n'
            )
        return subprocess.CompletedProcess(
            cmd, 1, "", "status 422: schema validation rejected\n"
        )

    with _fake_registry({}) as (base_url, _):
        report2 = PUBLISHER.publish_registry_catalog(
            repo_root=root2,
            publisher_bin=root2 / "mcp-publisher",
            registry_base_url=base_url,
            runner=failing_runner,
            sleep_fn=lambda _: None,
        )
    assert not report2.ok
    assert "token_expired" in report2.publish_failures["hdf5"]
    assert "422" in report2.publish_failures["slurm"]
    # Retried hdf5 exactly once after forced re-login, never looped.
    assert calls.count(("publish", "hdf5")) == 2
    assert calls.count(("publish", "slurm")) == 1

    # 3. Local server.json version mismatch with mcp-server-versions.toml fails before HTTP.
    root3 = tmp_path / "case3"
    _write_catalog(
        root3,
        versions={"hdf5": "2.3.4"},
        publish=["hdf5"],
        manifests={"hdf5": _manifest("hdf5", version="2.3.3", pypi_version="2.15.0")},
    )
    with _fake_registry({}) as (base_url, seen3):
        report3 = PUBLISHER.publish_registry_catalog(
            repo_root=root3,
            publisher_bin=root3 / "mcp-publisher",
            registry_base_url=base_url,
            sleep_fn=lambda _: None,
        )
    assert not report3.ok
    assert "differs from mcp-server-versions.toml" in report3.preflight_failures["hdf5"]
    assert seen3 == []


def test_verifier_fails_fast_on_immutable_mismatch_without_sleeping(
    tmp_path: Path,
) -> None:
    """Deterministic manifest mismatches fail on attempt 1 without sleeping."""
    manifest_path = tmp_path / "server.json"
    local = _manifest("adios", version="2.3.3", pypi_version="2.15.0")
    manifest_path.write_text(json.dumps(local), encoding="utf-8")
    registered = _manifest("adios", version="2.3.3", pypi_version="2.14.0")
    responses = {
        ("io.github.iowarp/adios-mcp", "2.3.3"): [(200, _registry_record(registered))]
    }
    sleeps: list[float] = []

    with _fake_registry(responses) as (base_url, seen):
        with pytest.raises(VERIFIER.RegistryMismatchError, match="coordinates differ"):
            VERIFIER.verify_registry_version_with_retries(
                manifest_path,
                registry_base_url=base_url,
                attempts=12,
                retry_delay=5.0,
                allow_prior_launcher_version=False,
                sleep_fn=sleeps.append,
            )

    assert len(seen) == 1
    assert sleeps == []
