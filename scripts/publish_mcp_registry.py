"""Reconcile, publish, and verify CLIO Kit MCP Registry server versions.

Three phases keep changed-only catalog releases, partial-publication recovery,
reruns, and slow verification safe and deterministic:
  1. Read-only preflight across the registry catalog (skips exact matches and
     active entries differing only by an earlier stable `clio-kit` wheel;
     queues 404s; aborts before any mutation on mismatches, inactive entries,
     or non-404 transport errors).
  2. Batched publish with fresh GitHub OIDC auth (only when >=1 server is
     missing; proactively refreshes before JWT expiry and retries once on
     HTTP 401 / `token_expired`; finishes all publishes before slow verify).
  3. Post-publish exact verification against local `server.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Callable, Sequence

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from verify_mcp_registry_release import (  # noqa: E402
    DEFAULT_REGISTRY_BASE_URL,
    SERVER_VERSIONS_FILE,
    RegistryVerificationError,
    _load_json_object,
    _registry_manifest_projection,
    inspect_registry_version,
    read_registry_publish_servers,
    read_server_versions,
    verify_registry_version,
)

PREFLIGHT_TIMEOUT = 20.0
PREFLIGHT_ATTEMPTS = 3
PREFLIGHT_RETRY_DELAY = 2.0
VERIFY_TIMEOUT = 60.0
DEFAULT_VERIFY_ATTEMPTS = 12
DEFAULT_VERIFY_RETRY_DELAY = 5.0
DEFAULT_LOGIN_TTL_SECONDS = 120.0
COMMAND_TIMEOUT = 120.0

AUTH_EXPIRED_PATTERN = re.compile(
    r"token_expired|status 401|invalid or expired registry jwt|401 unauthorized",
    re.IGNORECASE,
)
DUPLICATE_VERSION_PATTERN = re.compile(
    r"version_already_exists|duplicate version|already published|already exists",
    re.IGNORECASE,
)

CommandRunner = Callable[[Sequence[str], Path, float], subprocess.CompletedProcess[str]]


class PublisherAuthError(RuntimeError):
    """Raised when `mcp-publisher login github-oidc` fails."""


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


def _run_command(
    command: Sequence[str], cwd: Path, timeout: float
) -> subprocess.CompletedProcess[str]:
    """Execute one subprocess command, returning a CompletedProcess on timeout/OSError."""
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
        return subprocess.CompletedProcess(
            list(command), 124, stdout, f"{stderr}\n{detail}".strip()
        )
    except OSError as exc:
        return subprocess.CompletedProcess(
            list(command), 127, "", f"failed to run {' '.join(command)}: {exc}"
        )


def _combined_output(result: subprocess.CompletedProcess[str]) -> str:
    return "\n".join(
        part.strip() for part in (result.stdout, result.stderr) if part.strip()
    )


class _OidcSession:
    """Keep GitHub OIDC auth fresh across batched `mcp-publisher` runs."""

    def __init__(
        self,
        publisher_bin: Path,
        repo_root: Path,
        login_ttl_seconds: float,
        runner: CommandRunner,
    ) -> None:
        self._publisher_bin = publisher_bin
        self._repo_root = repo_root
        self._login_ttl_seconds = login_ttl_seconds
        self._runner = runner
        self._last_login_at: float | None = None

    def ensure_fresh(self, *, force: bool = False) -> None:
        now = time.monotonic()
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
            COMMAND_TIMEOUT,
        )
        if result.returncode != 0:
            detail = _combined_output(result) or "no output"
            raise PublisherAuthError(
                f"mcp-publisher login github-oidc failed (exit {result.returncode}): {detail}"
            )
        self._last_login_at = time.monotonic()


def publish_registry_catalog(
    *,
    repo_root: Path,
    publisher_bin: Path | None = None,
    registry_base_url: str = DEFAULT_REGISTRY_BASE_URL,
    plan_only: bool = False,
    login_ttl_seconds: float = DEFAULT_LOGIN_TTL_SECONDS,
    verify_attempts: int = DEFAULT_VERIFY_ATTEMPTS,
    verify_retry_delay: float = DEFAULT_VERIFY_RETRY_DELAY,
    runner: CommandRunner = _run_command,
) -> PublicationReport:
    """Reconcile, publish missing versions, and verify exact registry state."""
    if verify_attempts < 1 or verify_retry_delay < 0 or login_ttl_seconds < 0:
        raise ValueError(
            "verify_attempts must be positive; retry delay and login TTL cannot be negative"
        )

    resolved_root = repo_root.resolve()
    server_versions = read_server_versions(resolved_root)
    publish_servers = read_registry_publish_servers(resolved_root)
    unknown = sorted(set(publish_servers) - set(server_versions))
    if unknown:
        raise ValueError(
            f"{SERVER_VERSIONS_FILE} publish inventory contains unknown servers: {unknown}"
        )

    report = PublicationReport()
    if not publish_servers:
        print(
            "MCP Registry: nothing to publish (mcp-registry-release.publish is empty)"
        )
        return report

    servers_dir = resolved_root / "mcp-servers"
    manifest_paths: dict[str, Path] = {}

    # Phase 1: Validate local manifests and preflight every catalog entry read-only.
    for server_name in publish_servers:
        manifest_path = servers_dir / server_name / "server.json"
        if not manifest_path.is_file():
            report.preflight_failures[server_name] = (
                f"missing server manifest: {manifest_path}"
            )
            continue
        try:
            projected = _registry_manifest_projection(_load_json_object(manifest_path))
        except RegistryVerificationError as exc:
            report.preflight_failures[server_name] = str(exc)
            continue
        expected_version = server_versions[server_name]
        if projected["version"] != expected_version:
            report.preflight_failures[server_name] = (
                f"server.json version {projected['version']!r} differs from "
                f"{SERVER_VERSIONS_FILE} [servers].{server_name} = {expected_version!r}"
            )
            continue
        manifest_paths[server_name] = manifest_path

    for server_name, manifest_path in manifest_paths.items():
        try:
            result = inspect_registry_version(
                manifest_path,
                registry_base_url=registry_base_url,
                timeout=PREFLIGHT_TIMEOUT,
                attempts=PREFLIGHT_ATTEMPTS,
                retry_delay=PREFLIGHT_RETRY_DELAY,
                allow_prior_launcher_version=True,
            )
        except RegistryVerificationError as exc:
            report.preflight_failures[server_name] = str(exc)
            print(f"::error::MCP Registry preflight failed for {server_name}: {exc}")
            continue

        if result.status == "exact":
            report.exact.append(server_name)
            print(
                f"Preflight {server_name} ({result.version}): exact match already active"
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

    if plan_only or not report.missing:
        label = "MCP Registry plan (read-only)" if plan_only else "MCP Registry"
        scheduled = (
            f"{len(report.missing)} to publish ({', '.join(report.missing) or 'none'})"
            if plan_only
            else "0 published"
        )
        print(
            f"{label}: {scheduled}, {len(report.exact)} exact, "
            f"{len(report.already_published)} already published under earlier clio-kit"
        )
        return report

    if publisher_bin is None:
        raise ValueError("--publisher-bin is required unless --plan-only is set")
    resolved_publisher = publisher_bin.resolve()

    # Phase 2: Publish every missing server back-to-back with fresh OIDC auth.
    oidc = _OidcSession(resolved_publisher, resolved_root, login_ttl_seconds, runner)
    pending_verify: list[tuple[str, bool]] = []

    for index, server_name in enumerate(report.missing):
        server_dir = servers_dir / server_name
        try:
            oidc.ensure_fresh()
        except PublisherAuthError as exc:
            print(f"::error::{exc}")
            for remaining in report.missing[index:]:
                report.publish_failures[remaining] = str(exc)
            break

        print(f"Publishing {server_name} to MCP Registry...")
        cmd_result = runner(
            [str(resolved_publisher), "publish"], server_dir, COMMAND_TIMEOUT
        )
        output = _combined_output(cmd_result)

        if cmd_result.returncode != 0 and AUTH_EXPIRED_PATTERN.search(output):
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
                [str(resolved_publisher), "publish"], server_dir, COMMAND_TIMEOUT
            )
            output = _combined_output(cmd_result)

        if cmd_result.returncode == 0:
            print(f"Published {server_name}; queued for exact verification")
            pending_verify.append((server_name, False))
        elif DUPLICATE_VERSION_PATTERN.search(output):
            print(
                f"Publish raced with existing version for {server_name}; "
                "queued for exact verification"
            )
            pending_verify.append((server_name, True))
        else:
            detail = output or f"mcp-publisher exited with code {cmd_result.returncode}"
            print(f"::error::Failed to publish {server_name} to MCP Registry\n{detail}")
            report.publish_failures[server_name] = detail

    # Phase 3: Strictly verify every server published or raced in Phase 2.
    for server_name, raced in pending_verify:
        try:
            verify_registry_version(
                manifest_paths[server_name],
                registry_base_url=registry_base_url,
                timeout=VERIFY_TIMEOUT,
                attempts=verify_attempts,
                retry_delay=verify_retry_delay,
                allow_prior_launcher_version=False,
            )
        except RegistryVerificationError as exc:
            kind = "Raced duplicate" if raced else "Post-publish"
            print(f"::error::{kind} verification failed for {server_name}: {exc}")
            report.verify_failures[server_name] = str(exc)
        else:
            target = report.raced_duplicates if raced else report.published
            target.append(server_name)
            print(f"Verified exact MCP Registry version for {server_name}")

    print(
        f"MCP Registry: {len(report.published)} published, {len(report.exact)} exact, "
        f"{len(report.already_published)} already published under earlier clio-kit, "
        f"{len(report.raced_duplicates)} raced duplicates verified, "
        f"{report.total_failures} failed"
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--publisher-bin", type=Path, default=None)
    parser.add_argument("--registry-base-url", default=DEFAULT_REGISTRY_BASE_URL)
    parser.add_argument(
        "--login-ttl-seconds", type=float, default=DEFAULT_LOGIN_TTL_SECONDS
    )
    parser.add_argument("--verify-attempts", type=int, default=DEFAULT_VERIFY_ATTEMPTS)
    parser.add_argument(
        "--verify-retry-delay", type=float, default=DEFAULT_VERIFY_RETRY_DELAY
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
            publisher_bin=args.publisher_bin,
            registry_base_url=args.registry_base_url,
            plan_only=args.plan_only,
            login_ttl_seconds=args.login_ttl_seconds,
            verify_attempts=args.verify_attempts,
            verify_retry_delay=args.verify_retry_delay,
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
