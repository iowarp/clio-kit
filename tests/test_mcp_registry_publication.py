"""Release-contract tests for MCP Registry reconciliation and publication."""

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
import time
from types import ModuleType
from typing import Any
import urllib.parse

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    script = REPOSITORY_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load script: {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


VERIFIER = _load_script("verify_mcp_registry_release")
PUBLISHER = _load_script("publish_mcp_registry")


def _manifest(
    server: str,
    *,
    version: str,
    pypi_version: str = "2.15.0",
    description: str | None = None,
    arg_server: str | None = None,
    npm_version: str | None = None,
) -> dict[str, Any]:
    package: dict[str, Any]
    if npm_version is not None:
        package = {
            "registryType": "npm",
            "identifier": "@example/custom-mcp",
            "version": npm_version,
            "transport": {"type": "stdio"},
        }
    else:
        package = {
            "registryType": "pypi",
            "identifier": "clio-kit",
            "version": pypi_version,
            "transport": {"type": "stdio"},
            "packageArguments": [
                {"type": "positional", "value": "mcp-server"},
                {"type": "positional", "value": arg_server or server},
            ],
        }
    return {
        "$schema": "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json",
        "name": f"io.github.iowarp/{server}-mcp",
        "title": f"CLIO {server.title()}",
        "description": description or f"{server} MCP server",
        "version": version,
        "repository": {"url": "https://github.com/iowarp/clio-kit", "source": "github"},
        "packages": [package],
        "scope": "scientific",
    }


def _record(manifest: dict[str, Any], *, status: str = "active") -> dict[str, Any]:
    return {
        "server": VERIFIER._registry_manifest_projection(manifest),
        "_meta": {"io.modelcontextprotocol.registry/official": {"status": status}},
    }


def _write_catalog(
    root: Path,
    *,
    versions: dict[str, str],
    publish: list[str],
    manifests: dict[str, dict[str, Any]],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lines = [
        "schema-version = 1",
        "",
        "[mcp-registry-release]",
        f"publish = {json.dumps(sorted(publish))}",
        "",
        "[servers]",
        *(f'{name} = "{versions[name]}"' for name in sorted(versions)),
    ]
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
    seen: list[tuple[str, str]] = []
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
            key = (urllib.parse.unquote(parts[2]), urllib.parse.unquote(parts[4]))
            with lock:
                seen.append(key)
                queue = responses.get(key)
                if not queue:
                    code, payload = 404, {"title": "Not Found"}
                elif len(queue) == 1:
                    code, payload = queue[0]
                else:
                    code, payload = queue.pop(0)
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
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
        yield f"http://{host}:{port}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_reconciles_changed_and_missed_entries_with_plan_only_and_zero_change_skip(
    tmp_path: Path,
) -> None:
    """Catalog reconciliation skips prior-wheel entries, plans read-only, and skips auth when unchanged."""
    manifests = {
        "adios": _manifest("adios", version="2.3.3"),
        "hdf5": _manifest("hdf5", version="2.3.3"),
        "scientific-catalog": _manifest("scientific-catalog", version="1.1.7"),
        "slicer3d": _manifest("slicer3d", version="1.0.0"),
    }
    _write_catalog(
        tmp_path,
        versions={k: v["version"] for k, v in manifests.items()},
        publish=list(manifests),
        manifests=manifests,
    )
    responses = {
        ("io.github.iowarp/adios-mcp", "2.3.3"): [
            (200, _record(_manifest("adios", version="2.3.3", pypi_version="2.14.0")))
        ],
        ("io.github.iowarp/scientific-catalog-mcp", "1.1.7"): [
            (
                200,
                _record(
                    _manifest(
                        "scientific-catalog", version="1.1.7", pypi_version="2.12.7"
                    )
                ),
            )
        ],
    }
    calls: list[tuple[str, str]] = []

    def runner(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1:] == ["login", "github-oidc"]:
            calls.append(("login", cwd.name))
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
        calls.append(("publish", cwd.name))
        local = manifests[cwd.name]
        responses[(local["name"], local["version"])] = [(200, _record(local))]
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

    with _fake_registry(responses) as (base_url, _):
        plan = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            registry_base_url=base_url,
            plan_only=True,
            runner=runner,
        )
        assert plan.ok and plan.missing == ["hdf5", "slicer3d"] and calls == []

        first = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            verify_retry_delay=0.0,
            runner=runner,
        )
        assert first.ok
        assert first.already_published == {
            "adios": ("2.14.0", "2.15.0"),
            "scientific-catalog": ("2.12.7", "2.15.0"),
        }
        assert first.published == ["hdf5", "slicer3d"]
        assert calls == [
            ("login", tmp_path.name),
            ("publish", "hdf5"),
            ("publish", "slicer3d"),
        ]

        # Rerun after publication: every entry matches (prior or exact), so OIDC login is skipped.
        calls.clear()
        rerun = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            runner=runner,
        )
        assert rerun.ok and rerun.exact == ["hdf5", "slicer3d"] and calls == []


@pytest.mark.parametrize(
    ("manifest", "response", "toml_version", "expected_error"),
    [
        (
            _manifest("adios", version="2.3.3", description="Updated"),
            (
                200,
                _record(
                    _manifest(
                        "adios",
                        version="2.3.3",
                        pypi_version="2.14.0",
                        description="Old",
                    )
                ),
            ),
            "2.3.3",
            "server.description",
        ),
        (
            _manifest("adios", version="2.3.3"),
            (
                200,
                _record(
                    _manifest(
                        "adios",
                        version="2.3.3",
                        pypi_version="2.14.0",
                        arg_server="other",
                    )
                ),
            ),
            "2.3.3",
            "packageArguments",
        ),
        (
            _manifest("adios", version="2.3.3"),
            (200, _record(_manifest("adios", version="2.3.3", pypi_version="2.16.0"))),
            "2.3.3",
            "coordinates differ",
        ),
        (
            _manifest("adios", version="2.3.3", npm_version="2.0.0"),
            (200, _record(_manifest("adios", version="2.3.3", npm_version="1.9.0"))),
            "2.3.3",
            "coordinates differ",
        ),
        (
            _manifest("adios", version="2.3.3"),
            (
                200,
                _record(
                    _manifest("adios", version="2.3.3", pypi_version="2.14.0"),
                    status="deprecated",
                ),
            ),
            "2.3.3",
            "not active",
        ),
        (
            _manifest("adios", version="2.3.3"),
            (500, {"title": "Internal Server Error"}),
            "2.3.3",
            "500",
        ),
        (
            _manifest("adios", version="2.3.3"),
            (404, {"title": "Not Found"}),
            "2.3.4",
            "differs from mcp-server-versions.toml",
        ),
    ],
)
def test_preflight_failures_abort_before_any_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest: dict[str, Any],
    response: tuple[int, dict[str, Any]],
    toml_version: str,
    expected_error: str,
) -> None:
    """True drift, inactive records, version mismatches, and 500s prevent partial writes."""
    monkeypatch.setattr(time, "sleep", lambda _: None)
    _write_catalog(
        tmp_path,
        versions={"adios": toml_version, "hdf5": "2.3.3"},
        publish=["adios", "hdf5"],
        manifests={"adios": manifest, "hdf5": _manifest("hdf5", version="2.3.3")},
    )
    responses = {(manifest["name"], manifest["version"]): [response]}

    def fail_if_called(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"publish must not run after preflight failure: {cmd}")

    with _fake_registry(responses) as (base_url, _):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            runner=fail_if_called,
        )

    assert not report.ok
    assert expected_error in report.preflight_failures["adios"]
    assert report.published == []


def test_phased_publish_oidc_freshness_and_real_failure_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publishes finish before slow verify, refresh OIDC on TTL/401, and preserve real failures."""
    now = {"t": 100.0}
    monkeypatch.setattr(time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(time, "sleep", lambda _: None)

    manifests = {
        "hdf5": _manifest("hdf5", version="2.3.3"),
        "paraview": _manifest("paraview", version="3.3.21"),
        "slicer3d": _manifest("slicer3d", version="1.0.0"),
        "slurm": _manifest("slurm", version="3.1.3"),
    }
    _write_catalog(
        tmp_path,
        versions={k: v["version"] for k, v in manifests.items()},
        publish=list(manifests),
        manifests=manifests,
    )
    responses: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    events: list[str] = []
    attempts = {"paraview": 0}

    def runner(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1:] == ["login", "github-oidc"]:
            events.append(f"login@{int(now['t'])}")
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
        name = cwd.name
        events.append(f"publish:{name}")
        if name == "hdf5":
            now["t"] += 130.0  # Exceeds login_ttl_seconds=120 before next server.
            local = manifests[name]
            responses[(local["name"], local["version"])] = [
                (404, {"title": "Not Found"}),
                (200, _record(local)),
            ]
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
        if name == "paraview":
            attempts["paraview"] += 1
            if attempts["paraview"] == 1:
                return subprocess.CompletedProcess(
                    cmd, 1, "", 'status 401: {"code":"token_expired"}\n'
                )
            local = manifests[name]
            responses[(local["name"], local["version"])] = [(200, _record(local))]
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
        if name == "slicer3d":
            return subprocess.CompletedProcess(
                cmd, 1, "", 'status 401: {"code":"token_expired"}\n'
            )
        return subprocess.CompletedProcess(cmd, 1, "", "status 422: schema rejected\n")

    orig_verify = PUBLISHER.verify_registry_version

    def tracked_verify(manifest_path: Path, **kwargs: Any) -> Any:
        events.append(f"verify:{manifest_path.parent.name}")
        return orig_verify(manifest_path, **kwargs)

    monkeypatch.setattr(PUBLISHER, "verify_registry_version", tracked_verify)

    with _fake_registry(responses) as (base_url, _):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            verify_attempts=3,
            verify_retry_delay=0.0,
            runner=runner,
        )

    assert not report.ok
    assert report.published == ["hdf5", "paraview"]
    assert "token_expired" in report.publish_failures["slicer3d"]
    assert "422" in report.publish_failures["slurm"]
    # Initial login -> hdf5 -> TTL refresh -> paraview 401 -> refresh -> paraview -> slicer3d 401 -> refresh -> slicer3d (1 retry max) -> slurm -> verifies AFTER all publishes.
    assert events == [
        "login@100",
        "publish:hdf5",
        "login@230",
        "publish:paraview",
        "login@230",
        "publish:paraview",
        "publish:slicer3d",
        "login@230",
        "publish:slicer3d",
        "publish:slurm",
        "verify:hdf5",
        "verify:paraview",
    ]


def test_raced_duplicate_and_verifier_enforce_fail_fast_exact_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raced duplicates require exact post-publish match; immutable mismatches fail without sleeping."""
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    manifests = {
        "paraview": _manifest("paraview", version="3.3.21"),
        "slurm": _manifest("slurm", version="3.1.3"),
    }
    _write_catalog(
        tmp_path,
        versions={k: v["version"] for k, v in manifests.items()},
        publish=list(manifests),
        manifests=manifests,
    )
    responses: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}

    def runner(
        cmd: list[str], cwd: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1:] == ["login", "github-oidc"]:
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
        if cwd.name == "paraview":
            responses[("io.github.iowarp/paraview-mcp", "3.3.21")] = [
                (200, _record(manifests["paraview"]))
            ]
        else:
            responses[("io.github.iowarp/slurm-mcp", "3.1.3")] = [
                (
                    200,
                    _record(_manifest("slurm", version="3.1.3", pypi_version="2.14.0")),
                )
            ]
        return subprocess.CompletedProcess(
            cmd, 1, "", 'status 400: {"code":"version_already_exists"}\n'
        )

    with _fake_registry(responses) as (base_url, seen):
        report = PUBLISHER.publish_registry_catalog(
            repo_root=tmp_path,
            publisher_bin=tmp_path / "mcp-publisher",
            registry_base_url=base_url,
            verify_attempts=12,
            verify_retry_delay=5.0,
            runner=runner,
        )

    assert not report.ok
    assert report.raced_duplicates == ["paraview"]
    assert "coordinates differ" in report.verify_failures["slurm"]
    # Preflight (1) + Phase 3 strict verify (1) for slurm — never slept or retried mismatch.
    assert seen.count(("io.github.iowarp/slurm-mcp", "3.1.3")) == 2
    assert sleeps == []
