"""Reconcile, publish, and verify CLIO Kit MCP Registry server versions.

This script runs in three distinct phases so changed-only catalog releases,
recovery of missing entries from earlier partial publications, reruns, and
slow verification all remain safe and deterministic:

  1. Read-only preflight against the live MCP Registry:
     - Active exact matches -> skip (rerun idempotency).
     - Active already-published entries whose only difference is an earlier
       stable `clio-kit` PyPI launcher version -> skip (unchanged server).
     - HTTP 404 Not Found -> queue for publication (changed/new/previously
       missed server).
     - Any true manifest/package mismatch, inactive status, or non-404
       transport failure -> fail loudly before mutating the registry.
  2. Batched publication with fresh GitHub OIDC authorization:
     - Authenticates only when at least one server needs publishing.
     - Proactively refreshes OIDC before the Registry JWT expires and retries
       once after a fresh login on HTTP 401 / `token_expired`.
     - Runs every publish before any slow post-publish verification so
       verification waits cannot expire the Registry JWT.
  3. Post-publish exact verification:
     - Polls the live registry for every server published (or raced as
       duplicate) in Phase 2 and requires exact manifest and package-coordinate
       equality with `server.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Callable, Sequence, cast

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[import-not-found,no-redef]

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from verify_mcp_registry_release import (  # noqa: E402
    DEFAULT_REGISTRY_BASE_URL,
    RegistryInspectionResult,
    RegistryTransportError,
    RegistryVerificationError,
    _load_json_object,
    _registry_manifest_projection,
    inspect_registry_version,
    verify_registry_version_with_retries,
)

DEFAULT_VERSIONS_FILE = "mcp-server-versions.toml"
DEFAULT_SERVERS_DIR = "mcp-servers"
DEFAULT_PREFLIGHT_TIMEOUT = 20.0
DEFAULT_PREFLIGHT_ATTEMPTS = 3
DEFAULT_PREFLIGHT_RETRY_DELAY = 2.0
DEFAULT_VERIFY_TIMEOUT = 60.0
DEFAULT_VERIFY_ATTEMPTS = 12
DEFAULT_VERIFY_RETRY_DELAY = 5.0
DEFAULT_LOGIN_TTL_SECONDS = 120.0
DEFAULT_COMMAND_TIMEOUT = 120.0

AUTH_EXPIRED_PATTERN = re.compile(
    r"token_expired|status 401|invalid or expired registry jwt|401 unauthorized",
    re.IGNORECASE,
)
DUPLICATE_VERSION_PATTERN = re.compile(
    r"version_already_exists|duplicate version|already published|already exists",
    re.IGNORECASE,
)

CommandRunner = Callable[
    [Sequence[str], Path, float],
    subprocess.CompletedProcess[str],
]
InspectFunc = Callable[..., RegistryInspectionResult]
VerifyFunc = Callable[..., RegistryInspectionResult]


class PublisherAuthError(RuntimeError):
    """Raised when `mcp-publisher login github-oidc` fails."""


@dataclass(frozen=True)
class CatalogConfig:
    """Validated MCP Registry catalog selection from mcp-server-versions.toml."""

    server_versions: dict[str, str]
    publish_servers: tuple[str, ...]


@dataclass
class PublicationReport:
    """Structured outcome across preflight, publication, and verification."""

    exact: list[str] = field(default_factory=list)
    already_published: dict[str, tuple[str, str]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    published: list[str] = field(default_factory=list)
    raced_duplicates: list[str] = field(default_factory=list)
    preflight_failures: dict[str, str] = field(default_factory=dict)
    publish_failures: dict[str, str] = field(default_factory=dict)
    verify_failures: dict[str, str] = field(default_factory=dict)

    @property
    def total_failures(self) -> int:
        return (
            len(self.preflight_failures)
            + len(self.publish_failures)
            + len(self.verify_failures)
        )

    @property
    def ok(self) -> bool:
        return self.total_failures == 0


def read_catalog_config(versions_path: Path) -> CatalogConfig:
    """Read and validate [servers] and [mcp-registry-release].publish."""
    with open(versions_path, "rb") as handle:
        data = tomllib.load(handle)

    if data.get("schema-version") != 1:
        raise ValueError(f"{versions_path} must use schema-version = 1")

    raw_servers = data.get("servers")
    if not isinstance(raw_servers, dict) or not raw_servers:
        raise ValueError(f"{versions_path} must define a nonempty [servers] table")
    server_versions: dict[str, str] = {}
    for name, version in raw_servers.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{versions_path} contains an invalid server name")
        if not isinstance(version, str) or not version:
            raise ValueError(f"{versions_path} has an invalid version for {name!r}")
        server_versions[name] = version

    release = data.get("mcp-registry-release")
    raw_publish = release.get("publish") if isinstance(release, dict) else None
    if not isinstance(raw_publish, list):
        raise ValueError(
            f"{versions_path} must define mcp-registry-release.publish as a list"
        )
    if not all(isinstance(server, str) and server for server in raw_publish):
        raise ValueError(f"{versions_path} has an invalid publish server")
    publish_servers = tuple(cast(str, server) for server in raw_publish)
    if len(set(publish_servers)) != len(publish_servers):
        raise ValueError(f"{versions_path} has duplicate publish servers")
    if publish_servers != tuple(sorted(publish_servers)):
        raise ValueError(f"{versions_path} publish inventory must be sorted")
    unknown = sorted(set(publish_servers) - set(server_versions))
    if unknown:
        raise ValueError(
            f"{versions_path} publish inventory contains unknown servers: {unknown}"
        )
    return CatalogConfig(
        server_versions=server_versions,
        publish_servers=publish_servers,
    )


def _run_command(
    command: Sequence[str],
    cwd: Path,
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Execute one subprocess command, capturing combined diagnostics cleanly."""
    try:
        return subprocess.run(
            list(command),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        detail = f"command timed out after {timeout:.0f}s: {' '.join(command)}"
        combined_err = f"{stderr}\n{detail}".strip()
        return subprocess.CompletedProcess(
            args=list(command),
            returncode=124,
            stdout=stdout,
            stderr=combined_err,
        )
    except OSError as exc:
        return subprocess.CompletedProcess(
            args=list(command),
            returncode=127,
            stdout="",
            stderr=f"failed to run {' '.join(command)}: {exc}",
        )


def _combined_output(result: subprocess.CompletedProcess[str]) -> str:
    """Return stripped stdout + stderr from a CompletedProcess."""
    parts = [part.strip() for part in (result.stdout, result.stderr) if part.strip()]
    return "\n".join(parts)


def is_token_expired_output(output: str) -> bool:
    """Return True when mcp-publisher failed due to an expired Registry JWT."""
    return AUTH_EXPIRED_PATTERN.search(output) is not None


def is_duplicate_version_output(output: str) -> bool:
    """Return True when mcp-publisher rejected a version as already existing."""
    return DUPLICATE_VERSION_PATTERN.search(output) is not None


class _OidcSession:
    """Manage fresh GitHub OIDC authentication for mcp-publisher."""

    def __init__(
        self,
        *,
        publisher_bin: Path,
        repo_root: Path,
        login_ttl_seconds: float,
        command_timeout: float,
        runner: CommandRunner,
        clock: Callable[[], float],
    ) -> None:
        self._publisher_bin = publisher_bin
        self._repo_root = repo_root
        self._login_ttl_seconds = login_ttl_seconds
        self._command_timeout = command_timeout
        self._runner = runner
        self._clock = clock
        self._last_login_at: float | None = None

    def ensure_fresh(self, *, force: bool = False) -> None:
        """Authenticate or refresh the Registry JWT when missing or stale."""
        now = self._clock()
        if (
            not force
            and self._last_login_at is not None
            and (now - self._last_login_at) < self._login_ttl_seconds
        ):
            return
        reason = (
            "forced refresh"
            if force and self._last_login_at is not None
            else ("initial login" if self._last_login_at is None else "TTL refresh")
        )
        print(f"Authenticating with MCP Registry via GitHub OIDC ({reason})...")
        result = self._runner(
            [str(self._publisher_bin), "login", "github-oidc"],
            self._repo_root,
            self._command_timeout,
        )
        output = _combined_output(result)
        if result.returncode != 0:
            raise PublisherAuthError(
                f"mcp-publisher login github-oidc failed (exit {result.returncode}): "
                f"{output or 'no output'}"
            )
        self._last_login_at = self._clock()


def _preflight_one(
    manifest_path: Path,
    *,
    registry_base_url: str,
    timeout: float,
    attempts: int,
    retry_delay: float,
    inspect_fn: InspectFunc,
    sleep_fn: Callable[[float], None],
) -> RegistryInspectionResult:
    """Inspect one manifest against the live registry with bounded transport retries.

    HTTP 404 returns status="missing" immediately. Structural mismatches fail
    immediately. Only non-404 transport errors are retried.
    """
    last_error: RegistryTransportError | None = None
    for attempt in range(1, attempts + 1):
        try:
            return inspect_fn(
                manifest_path,
                registry_base_url=registry_base_url,
                timeout=timeout,
                allow_prior_launcher_version=True,
            )
        except RegistryTransportError as exc:
            last_error = exc
            if attempt < attempts:
                sleep_fn(retry_delay)
    assert last_error is not None
    raise last_error


def publish_registry_catalog(
    *,
    repo_root: Path,
    versions_file: Path | None = None,
    servers_dir: Path | None = None,
    publisher_bin: Path | None = None,
    registry_base_url: str = DEFAULT_REGISTRY_BASE_URL,
    preflight_timeout: float = DEFAULT_PREFLIGHT_TIMEOUT,
    preflight_attempts: int = DEFAULT_PREFLIGHT_ATTEMPTS,
    preflight_retry_delay: float = DEFAULT_PREFLIGHT_RETRY_DELAY,
    verify_timeout: float = DEFAULT_VERIFY_TIMEOUT,
    verify_attempts: int = DEFAULT_VERIFY_ATTEMPTS,
    verify_retry_delay: float = DEFAULT_VERIFY_RETRY_DELAY,
    login_ttl_seconds: float = DEFAULT_LOGIN_TTL_SECONDS,
    command_timeout: float = DEFAULT_COMMAND_TIMEOUT,
    plan_only: bool = False,
    runner: CommandRunner = _run_command,
    inspect_fn: InspectFunc = inspect_registry_version,
    verify_fn: VerifyFunc = verify_registry_version_with_retries,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> PublicationReport:
    """Reconcile, publish missing versions, and verify exact registry state."""
    if preflight_attempts < 1 or verify_attempts < 1:
        raise ValueError("preflight_attempts and verify_attempts must be positive")
    if preflight_retry_delay < 0 or verify_retry_delay < 0 or login_ttl_seconds < 0:
        raise ValueError("retry delays and login TTL cannot be negative")
    if preflight_timeout <= 0 or verify_timeout <= 0 or command_timeout <= 0:
        raise ValueError("timeouts must be positive")

    resolved_root = repo_root.resolve()
    resolved_versions = (
        versions_file.resolve()
        if versions_file is not None
        else resolved_root / DEFAULT_VERSIONS_FILE
    )
    resolved_servers_dir = (
        servers_dir.resolve()
        if servers_dir is not None
        else resolved_root / DEFAULT_SERVERS_DIR
    )

    config = read_catalog_config(resolved_versions)
    report = PublicationReport()

    if not config.publish_servers:
        print(
            "MCP Registry: nothing to publish (mcp-registry-release.publish is empty)"
        )
        return report

    # Phase 1: Validate local manifests and reconcile every catalog entry
    # against the live registry (read-only; no OIDC login yet).
    manifest_paths: dict[str, Path] = {}
    for server_name in config.publish_servers:
        manifest_path = resolved_servers_dir / server_name / "server.json"
        if not manifest_path.is_file():
            report.preflight_failures[server_name] = (
                f"missing server manifest: {manifest_path}"
            )
            continue
        try:
            manifest = _load_json_object(manifest_path)
            projected = _registry_manifest_projection(manifest)
        except RegistryVerificationError as exc:
            report.preflight_failures[server_name] = str(exc)
            continue
        expected_version = config.server_versions[server_name]
        if projected["version"] != expected_version:
            report.preflight_failures[server_name] = (
                f"server.json version {projected['version']!r} differs from "
                f"{resolved_versions.name} [servers].{server_name} = {expected_version!r}"
            )
            continue
        manifest_paths[server_name] = manifest_path

    for server_name, manifest_path in manifest_paths.items():
        try:
            result = _preflight_one(
                manifest_path,
                registry_base_url=registry_base_url,
                timeout=preflight_timeout,
                attempts=preflight_attempts,
                retry_delay=preflight_retry_delay,
                inspect_fn=inspect_fn,
                sleep_fn=sleep_fn,
            )
        except RegistryVerificationError as exc:
            report.preflight_failures[server_name] = str(exc)
            print(f"::error::MCP Registry preflight failed for {server_name}: {exc}")
            continue

        if result.status == "exact":
            report.exact.append(server_name)
            print(
                f"Preflight {server_name} ({result.version}): "
                "exact match already active in registry"
            )
        elif result.status == "already_published":
            reg_ver = result.registered_launcher_version or "unknown"
            exp_ver = result.expected_launcher_version or "unknown"
            report.already_published[server_name] = (reg_ver, exp_ver)
            print(
                f"Preflight {server_name} ({result.version}): "
                f"already published (clio-kit {reg_ver}; local {exp_ver})"
            )
        else:
            report.missing.append(server_name)
            print(
                f"Preflight {server_name} ({result.version}): "
                "missing from registry (scheduled for publish)"
            )

    if report.preflight_failures:
        print(
            "::error::Aborting MCP Registry publish before mutation: "
            f"{len(report.preflight_failures)} server(s) failed preflight"
        )
        return report

    if plan_only:
        print(
            "MCP Registry plan (read-only): "
            f"{len(report.missing)} to publish ({', '.join(report.missing) or 'none'}), "
            f"{len(report.exact)} exact, "
            f"{len(report.already_published)} already published under earlier clio-kit"
        )
        return report

    if not report.missing:
        print(
            "MCP Registry: 0 published, "
            f"{len(report.exact)} exact, "
            f"{len(report.already_published)} already published under earlier clio-kit, "
            "0 failed"
        )
        return report

    if publisher_bin is None:
        raise ValueError("--publisher-bin is required unless --plan-only is set")
    resolved_publisher = publisher_bin.resolve()

    # Phase 2: Publish every missing server back-to-back with fresh OIDC auth
    # BEFORE running any slow post-publish verification.
    oidc = _OidcSession(
        publisher_bin=resolved_publisher,
        repo_root=resolved_root,
        login_ttl_seconds=login_ttl_seconds,
        command_timeout=command_timeout,
        runner=runner,
        clock=clock,
    )

    published_pending_verify: list[str] = []
    raced_duplicates_pending_verify: list[str] = []

    for index, server_name in enumerate(report.missing):
        server_dir = resolved_servers_dir / server_name
        try:
            oidc.ensure_fresh()
        except PublisherAuthError as exc:
            print(f"::error::{exc}")
            for remaining in report.missing[index:]:
                report.publish_failures[remaining] = str(exc)
            break

        print(f"Publishing {server_name} to MCP Registry...")
        cmd_result = runner(
            [str(resolved_publisher), "publish"],
            server_dir,
            command_timeout,
        )
        output = _combined_output(cmd_result)

        if cmd_result.returncode != 0 and is_token_expired_output(output):
            print(
                f"Registry JWT expired while publishing {server_name}; "
                "re-authenticating via GitHub OIDC and retrying once..."
            )
            try:
                oidc.ensure_fresh(force=True)
            except PublisherAuthError as exc:
                print(f"::error::{exc}")
                for remaining in report.missing[index:]:
                    report.publish_failures[remaining] = str(exc)
                break
            cmd_result = runner(
                [str(resolved_publisher), "publish"],
                server_dir,
                command_timeout,
            )
            output = _combined_output(cmd_result)

        if cmd_result.returncode == 0:
            print(f"Published {server_name}; queued for exact verification")
            published_pending_verify.append(server_name)
        elif is_duplicate_version_output(output):
            print(
                f"Publish raced with existing version for {server_name}; "
                "queued for exact verification"
            )
            raced_duplicates_pending_verify.append(server_name)
        else:
            detail = output or f"mcp-publisher exited with code {cmd_result.returncode}"
            print(f"::error::Failed to publish {server_name} to MCP Registry")
            print(detail)
            report.publish_failures[server_name] = detail

    # Phase 3: Verify exact registry state for every server published or raced
    # in Phase 2. Slow polling here can never expire the Registry JWT for any
    # publish because Phase 2 is already complete.
    for server_name in published_pending_verify:
        manifest_path = manifest_paths[server_name]
        try:
            verify_fn(
                manifest_path,
                registry_base_url=registry_base_url,
                timeout=verify_timeout,
                attempts=verify_attempts,
                retry_delay=verify_retry_delay,
                allow_prior_launcher_version=False,
            )
        except RegistryVerificationError as exc:
            print(f"::error::Post-publish verification failed for {server_name}: {exc}")
            report.verify_failures[server_name] = str(exc)
        else:
            print(f"Verified exact MCP Registry version for {server_name}")
            report.published.append(server_name)

    for server_name in raced_duplicates_pending_verify:
        manifest_path = manifest_paths[server_name]
        try:
            verify_fn(
                manifest_path,
                registry_base_url=registry_base_url,
                timeout=verify_timeout,
                attempts=verify_attempts,
                retry_delay=verify_retry_delay,
                allow_prior_launcher_version=False,
            )
        except RegistryVerificationError as exc:
            print(
                f"::error::Raced duplicate verification failed for {server_name}: {exc}"
            )
            report.verify_failures[server_name] = str(exc)
        else:
            print(
                f"Verified exact MCP Registry version for raced duplicate {server_name}"
            )
            report.raced_duplicates.append(server_name)

    print(
        f"MCP Registry: {len(report.published)} published, "
        f"{len(report.exact)} exact, "
        f"{len(report.already_published)} already published under earlier clio-kit, "
        f"{len(report.raced_duplicates)} raced duplicates verified, "
        f"{report.total_failures} failed"
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--versions-file", type=Path, default=None)
    parser.add_argument("--servers-dir", type=Path, default=None)
    parser.add_argument("--publisher-bin", type=Path, default=None)
    parser.add_argument(
        "--registry-base-url",
        default=DEFAULT_REGISTRY_BASE_URL,
    )
    parser.add_argument(
        "--preflight-timeout",
        type=float,
        default=DEFAULT_PREFLIGHT_TIMEOUT,
    )
    parser.add_argument(
        "--preflight-attempts",
        type=int,
        default=DEFAULT_PREFLIGHT_ATTEMPTS,
    )
    parser.add_argument(
        "--preflight-retry-delay",
        type=float,
        default=DEFAULT_PREFLIGHT_RETRY_DELAY,
    )
    parser.add_argument(
        "--verify-timeout",
        type=float,
        default=DEFAULT_VERIFY_TIMEOUT,
    )
    parser.add_argument(
        "--verify-attempts",
        type=int,
        default=DEFAULT_VERIFY_ATTEMPTS,
    )
    parser.add_argument(
        "--verify-retry-delay",
        type=float,
        default=DEFAULT_VERIFY_RETRY_DELAY,
    )
    parser.add_argument(
        "--login-ttl-seconds",
        type=float,
        default=DEFAULT_LOGIN_TTL_SECONDS,
    )
    parser.add_argument(
        "--command-timeout",
        type=float,
        default=DEFAULT_COMMAND_TIMEOUT,
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Run read-only live registry preflight without authenticating or publishing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for MCP Registry reconciliation and publication."""
    args = _parser().parse_args(argv)
    if not args.plan_only and args.publisher_bin is None:
        raise SystemExit("--publisher-bin is required unless --plan-only is set")
    try:
        report = publish_registry_catalog(
            repo_root=args.repo_root,
            versions_file=args.versions_file,
            servers_dir=args.servers_dir,
            publisher_bin=args.publisher_bin,
            registry_base_url=args.registry_base_url,
            preflight_timeout=args.preflight_timeout,
            preflight_attempts=args.preflight_attempts,
            preflight_retry_delay=args.preflight_retry_delay,
            verify_timeout=args.verify_timeout,
            verify_attempts=args.verify_attempts,
            verify_retry_delay=args.verify_retry_delay,
            login_ttl_seconds=args.login_ttl_seconds,
            command_timeout=args.command_timeout,
            plan_only=args.plan_only,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not report.ok:
        print(
            f"::error::{report.total_failures} server(s) failed MCP Registry "
            "reconciliation/publication"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
