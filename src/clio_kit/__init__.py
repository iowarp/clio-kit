#!/usr/bin/env python3
import contextlib
import dataclasses
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import shutil
import sys
import subprocess
import sysconfig
from collections.abc import Callable
from pathlib import Path
import click

from clio_kit.cache_cli import CACHE_GROUP, clio_cache_root
from clio_kit.staging import (
    create_staging_directory,
    restore_windows_inherited_dacl,
)
from clio_kit.discovery import (
    discover_servers_in,
    is_servers_root,
    read_server_descriptor,
)
from clio_kit.runtimes import (
    UnsupportedRuntime,
    build_command,
    build_runs_in_project,
    generated_directories,
    lock_file_name,
    required_project_files,
    runtime_executable,
    start_command,
)
from clio_kit.prompts_cli import PROMPT_COMMANDS
from clio_kit.env_cache import (
    EnvironmentInUseMarker,
    default_event_emitter,
    maintain_after_build,
)
from clio_kit.environment_build import (
    clear_python_environment_marker,
    environment_bin_dir,
    environment_entry_executable,
    is_prepared_python_environment,
    locked_environment_build,
    write_python_environment_marker,
)
from clio_kit.plugins import PLUGIN_COMMANDS
from clio_kit.runtime_build import cached_build
from clio_kit.retired_servers import unknown_server_lines
from clio_kit.server_scope import SERVER_SCOPE_ORDER, format_server_listing
from clio_kit.mcp_contracts import (
    load_mcp_user_contract,
    load_mcp_user_contract_index,
)

# Determine if we're running from development or installed package
MODULE_DIR = Path(__file__).parent
LOCKED_SERVER_LAUNCH_SCHEMA = "clio-kit.locked-server.v4"
_LOCKED_SERVER_RUNTIME_POLICY = "uv-run:materialized:frozen:no-editable:no-dev:v4"
LOCKED_SERVER_SCHEMA_ENV = "CLIO_KIT_LOCKED_SERVER_SCHEMA"
LOCKED_SERVER_PROJECT_SHA_ENV = "CLIO_KIT_LOCKED_SERVER_PROJECT_SHA256"
LOCKED_SERVER_LOCK_SHA_ENV = "CLIO_KIT_LOCKED_SERVER_LOCK_SHA256"
_RUNTIME_PROJECT_EXCLUDED_NAMES = frozenset(
    {
        ".git",
        ".coverage",
        ".DS_Store",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        ".virtualenv-app-data",
        "__pycache__",
        # `dist` is deliberately absent: it is Python build output but a node
        # server's executed artifact. It is excluded per-runtime instead, via
        # RUNTIME_GENERATED_DIRECTORIES.
        "coverage.xml",
        "htmlcov",
        "junit.xml",
        "tests",
    }
)
_MAX_RUNTIME_PROJECT_FILES = 20_000
_MAX_RUNTIME_PROJECT_BYTES = 512 * 1024 * 1024


def get_servers_path() -> Path:
    """Return server data owned by the active clio-kit installation."""
    shared_name = "mcp-servers"
    dev_path = MODULE_DIR.parent.parent / shared_name
    candidates = [
        # In an editable source checkout, the repository copy is authoritative.
        # The active environment may still contain shared data from an older
        # wheel build, so consulting distribution records first can silently
        # launch stale server code during contract generation and development.
        dev_path,
        *_distribution_shared_data_roots(shared_name),
        Path(sysconfig.get_path("data")) / shared_name,
        MODULE_DIR.parent / shared_name,
        MODULE_DIR / shared_name,
        Path(sys.prefix) / "share" / "clio-kit" / shared_name,
        Path(sys.executable).parent.parent / shared_name,
        Path(sys.executable).parent.parent / "share" / shared_name,
        Path(sys.executable).parent.parent / "purelib" / shared_name,
        Path(sys.executable).parent.parent / "data" / shared_name,
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if _is_servers_root(resolved):
            return resolved
    # A mutable user-home compatibility directory is deliberately not a
    # fallback. Installed wheels must not be shadowed by legacy data.
    return dev_path


def _distribution_shared_data_roots(shared_name: str) -> list[Path]:
    """Locate shared data recorded by the active clio-kit distribution."""
    try:
        distribution = importlib_metadata.distribution("clio-kit")
    except importlib_metadata.PackageNotFoundError:
        return []
    for record in distribution.files or ():
        record_path = Path(str(record))
        if shared_name not in record_path.parts:
            continue
        try:
            located = Path(str(distribution.locate_file(record))).resolve(strict=True)
        except OSError:
            continue
        for parent in (located, *located.parents):
            if parent.name == shared_name and _is_servers_root(parent):
                return [parent]
    return []


def _is_servers_root(path: Path) -> bool:
    """Return whether a directory contains at least one embedded server project."""
    return is_servers_root(path)


def auto_discover_mcps():
    """Auto-discover MCP servers from the mcp-servers directory."""
    from clio_kit.component_store import INDEX_FILE, catalogue

    if not INDEX_FILE.is_file():
        return discover_servers_in(get_servers_path())
    servers = catalogue()["servers"]
    return (
        {name: record["entry"] for name, record in servers.items()},
        {name: record["directory"] for name, record in servers.items()},
    )


def list_available_servers():
    """List all available servers"""
    server_command_map, _ = auto_discover_mcps()
    return sorted(server_command_map.keys())


def subprocess_env_with_github_https_rewrite() -> dict[str, str]:
    """Return an environment that lets uv install GitHub deps without SSH keys."""
    env = os.environ.copy()
    # FastMCP's start-up banner and its update check (a network call) are noise
    # on a launched server's stderr. An explicit user setting still wins.
    env.setdefault("FASTMCP_SHOW_SERVER_BANNER", "false")
    env.setdefault("FASTMCP_CHECK_FOR_UPDATES", "off")
    if "GIT_CONFIG_COUNT" in env:
        return env
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "url.https://github.com/.insteadOf"
    env["GIT_CONFIG_VALUE_0"] = "git@github.com:"
    return env


def uvx_command() -> str:
    """Return a usable uvx executable path for interactive and batch shells."""
    found = shutil.which("uvx")
    if found is not None:
        return found
    local_uvx = Path.home() / ".local" / "bin" / "uvx"
    if local_uvx.exists():
        return str(local_uvx)
    return "uvx"


def uv_command() -> str:
    """Return a usable uv executable path for locked embedded projects."""
    found = shutil.which("uv")
    if found is not None:
        return found
    local_uv = Path.home() / ".local" / "bin" / "uv"
    if local_uv.exists():
        return str(local_uv)
    return "uv"


def locked_server_command(
    server_path: Path, entry_command: str, runtime: str = "python"
) -> list[str]:
    """Build a command that executes an embedded server from its exact lock."""
    lock_path = server_path / lock_file_name(runtime)
    if not lock_path.is_file():
        raise click.ClickException(
            f"Embedded MCP server '{server_path.name}' has no "
            f"{lock_file_name(runtime)}; refusing an unpinned runtime "
            "dependency resolution."
        )
    return start_command(
        runtime,
        server_path,
        entry_command,
        executable=runtime_executable(runtime),
    )


def locked_server_environment(server_path: Path) -> Path:
    """Return a reusable environment path keyed by locked server source bytes."""
    identity = locked_server_project_identity(server_path)
    return _locked_server_environment_path(
        server_path,
        project_sha256=identity["project_sha256"],
    )


def _runtime_project_files(server_path: Path, runtime: str = "python") -> list[Path]:
    """Return bounded regular files that define one embedded server runtime."""
    # A runtime's own build output (node_modules, bin) must never be hashed:
    # it changes on every build, so the identity would never repeat and the
    # environment cache would never hit.
    excluded = _RUNTIME_PROJECT_EXCLUDED_NAMES | generated_directories(runtime)
    try:
        root = server_path.resolve(strict=True)
    except OSError as exc:
        raise click.ClickException(
            f"Embedded MCP server path is unavailable: {server_path}"
        ) from exc
    is_junction = getattr(server_path, "is_junction", lambda: False)
    if not root.is_dir() or server_path.is_symlink() or is_junction():
        raise click.ClickException(
            f"Embedded MCP server '{server_path.name}' is not a real directory."
        )

    def _raise_walk_error(error: OSError) -> None:
        raise error

    inputs: list[Path] = []
    total_bytes = 0
    for current_root, directory_names, file_names in os.walk(
        root,
        topdown=True,
        onerror=_raise_walk_error,
        followlinks=False,
    ):
        current = Path(current_root)
        retained_directories: list[str] = []
        for directory_name in sorted(directory_names):
            if directory_name in excluded:
                continue
            directory = current / directory_name
            directory_is_junction = getattr(directory, "is_junction", lambda: False)
            if directory.is_symlink() or directory_is_junction():
                raise click.ClickException(
                    f"Embedded MCP server '{server_path.name}' contains a linked path: "
                    f"{directory.relative_to(root)}"
                )
            retained_directories.append(directory_name)
        directory_names[:] = retained_directories
        for file_name in sorted(file_names):
            if file_name in excluded:
                continue
            path = current / file_name
            file_is_junction = getattr(path, "is_junction", lambda: False)
            if path.is_symlink() or file_is_junction() or not path.is_file():
                raise click.ClickException(
                    f"Embedded MCP server '{server_path.name}' contains a non-regular "
                    f"runtime file: {path.relative_to(root)}"
                )
            inputs.append(path)
            total_bytes += path.stat().st_size
            if (
                len(inputs) > _MAX_RUNTIME_PROJECT_FILES
                or total_bytes > _MAX_RUNTIME_PROJECT_BYTES
            ):
                raise click.ClickException(
                    f"Embedded MCP server '{server_path.name}' exceeds the runtime "
                    "materialization bound."
                )
    for required_name in required_project_files(runtime):
        if root / required_name not in inputs:
            raise click.ClickException(
                f"Embedded MCP server '{server_path.name}' is incomplete: "
                f"missing {required_name}."
            )
    return inputs


def locked_server_project_identity(
    server_path: Path, runtime: str = "python"
) -> dict[str, str]:
    """Hash the embedded server source and lock that define its child runtime."""
    root = server_path.resolve(strict=True)
    digest = hashlib.sha256()
    # The runtime is part of the policy: the same bytes built by a different
    # toolchain are a different environment.
    policy = f"{_LOCKED_SERVER_RUNTIME_POLICY}:{runtime}".encode("utf-8")
    digest.update(len(policy).to_bytes(8, "big"))
    digest.update(policy)
    inputs = _runtime_project_files(root, runtime)
    ordered_inputs = sorted(inputs, key=lambda item: item.relative_to(root).as_posix())
    digest.update(len(ordered_inputs).to_bytes(8, "big"))
    for path in ordered_inputs:
        relative_path = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative_path).to_bytes(8, "big"))
        digest.update(relative_path)
        content_digest = hashlib.sha256()
        content_length = 0
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                content_length += len(chunk)
                content_digest.update(chunk)
        digest.update(content_length.to_bytes(8, "big"))
        digest.update(content_digest.digest())
    lock_sha256 = hashlib.sha256(
        (root / lock_file_name(runtime)).read_bytes()
    ).hexdigest()
    return {
        "schema_version": LOCKED_SERVER_LAUNCH_SCHEMA,
        "server_name": server_path.name,
        "project_sha256": digest.hexdigest(),
        "lock_sha256": lock_sha256,
    }


def materialize_locked_server_project(
    server_path: Path,
    *,
    identity: dict[str, str] | None = None,
    runtime: str = "python",
) -> Path:
    """Atomically copy a wheel-embedded project outside uv's archive cache."""
    expected = identity or locked_server_project_identity(server_path, runtime)
    project_sha256 = expected["project_sha256"]
    target = (
        clio_cache_root() / "mcp-projects" / server_path.name / project_sha256
    ).resolve()

    def verify_materialized(path: Path) -> None:
        actual = locked_server_project_identity(path, runtime)
        if (
            actual["schema_version"] != expected["schema_version"]
            or actual["project_sha256"] != project_sha256
            or actual["lock_sha256"] != expected["lock_sha256"]
        ):
            raise click.ClickException(
                f"Cached MCP server project failed identity verification: {path}"
            )

    if target.exists():
        verify_materialized(target)
        restore_windows_inherited_dacl(target)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = create_staging_directory(
        target.parent,
        prefix=f".{project_sha256}.",
        suffix=".tmp",
    )
    source_root = server_path.resolve(strict=True)
    try:
        for source in _runtime_project_files(source_root, runtime):
            destination = temporary / source.relative_to(source_root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        verify_materialized(temporary)
        try:
            os.replace(temporary, target)
        except OSError:
            if not target.is_dir():
                raise
        verify_materialized(target)
        restore_windows_inherited_dacl(target)
        return target
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _locked_server_environment_path(
    server_path: Path,
    *,
    project_sha256: str,
) -> Path:
    """Resolve one source-addressed child environment without mutating it."""
    return (
        clio_cache_root()
        / "mcp-environments"
        / f"{server_path.name}-{project_sha256[:24]}"
    ).resolve()


@click.group(invoke_without_command=True)
@click.version_option(package_name="clio-kit", prog_name="clio-kit")
@click.pass_context
def main(ctx):
    """clio-kit: launcher for scientific MCP servers, skills and plugins"""
    if ctx.invoked_subcommand is None:
        click.echo("clio-kit: launcher for scientific MCP servers, skills and plugins")
        click.echo("\nAvailable commands:")
        click.echo("  mcp-servers  List all available MCP servers")
        click.echo("  mcp-server   Run an MCP server")
        click.echo("  skill        List, validate and install portable skills")
        click.echo("  plugin       Author, install, check and submit plugins")
        click.echo("  doctor       Check launcher and server prerequisites")
        click.echo("\nUsage:")
        click.echo("  clio-kit mcp-server <server-name>")
        click.echo("  clio-kit skill install --bundle <bundle> --target <directory>")
        click.echo("\nFor every command: clio-kit --help")


@main.command(
    "mcp-server",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
@click.argument("server", required=False)
@click.option("-b", "--branch", help="Git branch to use (for development)")
@click.option(
    "--prepare",
    is_flag=True,
    help=(
        "Build or sync the server's environment (the first-run build), then "
        "exit 0 without starting the server. Safe to repeat. Prints one JSON "
        "result line on stdout; failures exit 10 build_failed, 11 access_denied, "
        "12 path_too_long, 13 network, 14 uv_missing, 1 unknown server."
    ),
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def mcp_server(server, branch, prepare, args):
    """Run an MCP server. List all if no server specified."""

    if prepare:
        from clio_kit.server_prepare import prepare_server

        prepare_server(server, branch)
        return

    server_command_map, dir_name_map = auto_discover_mcps()

    if not server:
        click.echo("Available MCP servers:")
        for s in sorted(server_command_map.keys()):
            click.echo(f"  - {s}")
        click.echo("\nUsage: clio-kit mcp-server <server-name>")
        return

    # Normalize server name to lowercase
    server_lower = server.lower()

    if server_lower not in server_command_map:
        click.echo("\n".join(unknown_server_lines(server, server_command_map)))
        sys.exit(1)

    # Get the entry point command and directory name
    entry_command = server_command_map[server_lower]
    actual_dir = dir_name_map[server_lower]

    child_environment = subprocess_env_with_github_https_rewrite()
    # OpenBLAS commits a 32 MB buffer per worker thread when numpy loads, one
    # per extra logical CPU. These servers' array work is small enough for one.
    child_environment.setdefault("OPENBLAS_NUM_THREADS", "1")

    if branch:
        # Run from a git branch: uvx owns its own ephemeral environment, so the
        # bounded local runtime cache does not apply.
        cmd = [
            uvx_command(),
            "--from",
            f"git+https://github.com/iowarp/clio-kit.git@{branch}#subdirectory=mcp-servers/{actual_dir}",
            entry_command,
        ]
        cmd.extend(args)
        _run_child_command(cmd, entry_command, child_environment)
        return

    from clio_kit.component_store import server_project

    try:
        server_path = server_project(actual_dir, get_servers_path())
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    _run_locked_local_server(server_path, entry_command, args, child_environment)


@dataclasses.dataclass(frozen=True)
class _LockedServerRuntime:
    """One embedded server's materialized project and its source-keyed environment."""

    server: str
    runtime: str
    project: Path
    environment: Path
    cache_root: Path
    project_sha256: str


def _locked_server_runtime(
    server_path: Path,
    child_environment: dict[str, str],
) -> _LockedServerRuntime:
    """Materialize the server project and point ``child_environment`` at its env."""
    # The descriptor names the runtime; a tree generated before descriptors
    # existed has none, and every server in such a tree is Python.
    descriptor = read_server_descriptor(server_path)
    runtime = descriptor["runtime"] if descriptor else "python"
    runtime_identity = locked_server_project_identity(server_path, runtime)
    runtime_project = materialize_locked_server_project(
        server_path,
        identity=runtime_identity,
        runtime=runtime,
    )
    project_sha256 = runtime_identity["project_sha256"]
    cache_root = clio_cache_root()
    environment_path = _locked_server_environment_path(
        server_path,
        project_sha256=project_sha256,
    )
    child_environment[LOCKED_SERVER_SCHEMA_ENV] = runtime_identity["schema_version"]
    child_environment[LOCKED_SERVER_PROJECT_SHA_ENV] = project_sha256
    child_environment[LOCKED_SERVER_LOCK_SHA_ENV] = runtime_identity["lock_sha256"]
    if runtime == "python":
        # uv places its environment where it is told and caches where it is
        # told. Other runtimes install into the materialized project itself,
        # which is already content-addressed, so these would mean nothing.
        child_environment["UV_PROJECT_ENVIRONMENT"] = str(environment_path)
        child_environment["UV_CACHE_DIR"] = str((cache_root / "uv-cache").resolve())
        child_environment["UV_PRERELEASE"] = "allow"
        child_environment.pop("VIRTUAL_ENV", None)
        # The server's own requires-python (and .python-version) choose its
        # interpreter. A caller's UV_PYTHON, such as the one setup-uv exports,
        # names the launcher's Python and would refuse a server pinned below it.
        child_environment.pop("UV_PYTHON", None)
    return _LockedServerRuntime(
        server=server_path.name,
        runtime=runtime,
        project=runtime_project,
        environment=environment_path,
        cache_root=cache_root,
        project_sha256=project_sha256,
    )


def _maintain_cache_after_build(runtime: _LockedServerRuntime, uv: str) -> None:
    """Evict superseded specs and prune the uv cache; never blocks a launch."""
    try:
        maintain_after_build(
            runtime.cache_root,
            runtime.server,
            project_sha256=runtime.project_sha256,
            uv_executable=uv,
        )
    except Exception as exc:  # noqa: BLE001 - launch must never be blocked
        default_event_emitter(
            {
                "event": "cache_maintenance_failed",
                "server": runtime.server,
                "reason": repr(exc),
            }
        )


def _locked_environment_build(
    runtime: _LockedServerRuntime, uv: str, child_environment: dict[str, str]
) -> contextlib.AbstractContextManager[None]:
    """Serialize a Python environment's build and heal a half-built one first.

    Node and Go install into the content-addressed materialized project, and
    ``cached_build`` already serializes them, so they only need the directory.
    """
    if runtime.runtime != "python":
        try:
            runtime.environment.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return contextlib.nullcontext()
    return locked_environment_build(
        runtime.cache_root,
        runtime.environment,
        server=runtime.server,
        uv=uv,
        project=runtime.project,
        child_environment=child_environment,
        emit=default_event_emitter,
    )


def _ensure_locked_environment_built(
    runtime: _LockedServerRuntime,
    entry_command: str,
    uv: str,
    child_environment: dict[str, str],
    held: contextlib.ExitStack,
    build_fn: Callable[[], bool],
) -> tuple[bool, bool]:
    """Ensure ``runtime.environment`` is built and hold its in-use marker.

    Returns ``(ok, rebuilt)``. A prepared Python environment is verified while
    holding the in-use marker so warm launches skip ``uv sync`` and never open
    ``uv-cache/.lock``. On a miss the temporary marker is released before taking
    the build lock so partial-environment healing never sees a waiter as live.
    """
    if runtime.runtime == "python":
        with contextlib.ExitStack() as probe:
            probe.enter_context(
                EnvironmentInUseMarker(runtime.cache_root, runtime.environment.name)
            )
            if is_prepared_python_environment(
                runtime.environment,
                project_sha256=runtime.project_sha256,
                entry=entry_command,
            ):
                held.push(probe.pop_all())
                return True, False
        with _locked_environment_build(runtime, uv, child_environment):
            held.enter_context(
                EnvironmentInUseMarker(runtime.cache_root, runtime.environment.name)
            )
            if is_prepared_python_environment(
                runtime.environment,
                project_sha256=runtime.project_sha256,
                entry=entry_command,
            ):
                return True, False
            clear_python_environment_marker(runtime.environment)
            built = build_fn()
            if built:
                write_python_environment_marker(
                    runtime.environment, project_sha256=runtime.project_sha256
                )
            return built, built

    ran_build = False

    def tracked_build() -> bool:
        nonlocal ran_build
        ran_build = True
        return build_fn()

    with _locked_environment_build(runtime, uv, child_environment):
        held.enter_context(
            EnvironmentInUseMarker(runtime.cache_root, runtime.environment.name)
        )
        built = cached_build(runtime.runtime, runtime.project, tracked_build)
    return built, bool(built and ran_build)


def _python_direct_launch(
    runtime: _LockedServerRuntime,
    entry_command: str,
    args: tuple[str, ...],
    child_environment: dict[str, str],
) -> list[str] | None:
    """Launch a prepared Python server directly from its venv when possible.

    Running the installed console entry avoids spawning ``uv run`` on warm
    starts, which still opens ``uv-cache/.lock`` for write even with
    ``--no-sync``.
    """
    if runtime.runtime != "python":
        return None
    executable = environment_entry_executable(runtime.environment, entry_command)
    if executable is None:
        return None
    bin_dir = str(environment_bin_dir(runtime.environment))
    path_key = (
        next((key for key in child_environment if key.upper() == "PATH"), "PATH")
        if os.name == "nt"
        else "PATH"
    )
    existing_path = child_environment.get(path_key, "")
    child_environment[path_key] = (
        f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else bin_dir
    )
    child_environment["VIRTUAL_ENV"] = str(runtime.environment)
    child_environment.pop("PYTHONHOME", None)
    return [str(executable), *args]


def _run_locked_local_server(
    server_path: Path,
    entry_command: str,
    args: tuple[str, ...],
    child_environment: dict[str, str],
) -> None:
    """Build, evict, and launch one embedded server from its source-locked cache.

    Selected artifacts supply each server project and lock. The child runs
    from an immutable, source-and-lock-keyed environment so the outer wheel binds
    the child dependency closure exactly. After the environment for the current
    spec is confirmed built, older specs of this server are evicted and the
    private uv cache is pruned, keeping steady-state disk bounded to the newest
    spec. The in-use marker is held across the whole launch so a concurrent
    launch or ``cache gc`` never evicts the environment this process is using.
    """
    runtime = _locked_server_runtime(server_path, child_environment)

    uv = uv_command()
    with contextlib.ExitStack() as held:
        built, rebuilt = _ensure_locked_environment_built(
            runtime,
            entry_command,
            uv,
            child_environment,
            held,
            lambda: _build_locked_environment(
                runtime.runtime, runtime.project, entry_command, child_environment
            ),
        )
        if rebuilt:
            _maintain_cache_after_build(runtime, uv)
        elif not built:
            default_event_emitter(
                {
                    "event": "cache_maintenance_skipped",
                    "server": runtime.server,
                    "reason": "environment_build_failed",
                }
            )
            raise click.ClickException(
                f"Failed to build locked {runtime.runtime} server {runtime.server}"
            )
        cmd = _python_direct_launch(runtime, entry_command, args, child_environment)
        if cmd is None:
            cmd = locked_server_command(runtime.project, entry_command, runtime.runtime)
            cmd.extend(args)
        _run_child_command(cmd, entry_command, child_environment)


def _build_locked_environment(
    runtime: str,
    runtime_project: Path,
    entry_command: str,
    child_environment: dict[str, str],
) -> bool:
    """Materialize the child environment for the current spec from its lock.

    A discrete, frozen build gives a verifiable "environment built" signal
    before eviction removes any older spec, so a failed upgrade never destroys
    the previously working environment. Its output is confined to stderr
    because the child server's stdout is the JSON-RPC channel.

    Every runtime's command here installs or compiles from the lock alone and
    refuses to resolve, which is what makes the result a function of the hashed
    inputs rather than of when it happened to run.
    """
    try:
        completed = _run_locked_build(
            runtime, runtime_project, entry_command, child_environment
        )
    except UnsupportedRuntime as exc:
        sys.stderr.write(f"{exc}\n")
        return False
    except OSError:
        return False
    return completed.returncode == 0


def _run_locked_build(
    runtime: str,
    runtime_project: Path,
    entry_command: str,
    child_environment: dict[str, str],
) -> subprocess.CompletedProcess[bytes]:
    """Run one runtime's lock-only build, echoing its output to stderr.

    Raises ``UnsupportedRuntime`` when the toolchain is missing and ``OSError``
    when the build cannot be spawned. stdin is never read.
    """
    command = build_command(
        runtime,
        runtime_project,
        entry_command,
        executable=runtime_executable(runtime),
    )
    completed = subprocess.run(
        command,
        env=child_environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        cwd=str(runtime_project) if build_runs_in_project(runtime) else None,
    )
    for stream in (completed.stdout, completed.stderr):
        if stream:
            sys.stderr.write(stream.decode("utf-8", errors="replace"))
    sys.stderr.flush()
    return completed


def _run_child_command(
    cmd: list[str],
    entry_command: str,
    child_environment: dict[str, str],
) -> None:
    """Execute a child command, translating spawn failures to launcher errors."""
    try:
        subprocess.run(cmd, check=True, env=child_environment)
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
    except FileNotFoundError:
        if cmd[0] == "uvx":
            click.echo(
                "Error: uvx not found. Please install uv: https://github.com/astral-sh/uv"
            )
        else:
            click.echo(
                f"Error: {entry_command} not found. Please install the server package."
            )
        sys.exit(1)


@main.command("mcp-servers")
@click.option("--scope", type=click.Choice(SERVER_SCOPE_ORDER), default=None)
def list_mcp_servers(scope):
    """List available MCP servers, grouped by published scope."""
    _, dir_name_map = auto_discover_mcps()
    for line in format_server_listing(get_servers_path(), dir_name_map, scope):
        click.echo(line)


@main.command("mcp-contracts")
def list_mcp_contracts() -> None:
    """List shipped locked-server user contracts and their canonical digests."""
    index = load_mcp_user_contract_index()
    for entry in index["contracts"]:
        click.echo(f"{entry['contract_id']} {entry['contract_sha256']}")


@main.command("mcp-contract")
@click.argument("contract_id")
def show_mcp_contract(contract_id: str) -> None:
    """Print one verified locked-server user contract as machine-readable JSON."""
    try:
        artifact = load_mcp_user_contract(contract_id)
    except ValueError as exc:
        known = [e["contract_id"] for e in load_mcp_user_contract_index()["contracts"]]
        hint = f"; valid ids: {', '.join(known)}" if contract_id not in known else ""
        raise click.ClickException(f"{exc}{hint}") from exc
    click.echo(json.dumps(artifact, separators=(",", ":"), sort_keys=True))


# Registered rather than defined here: the launcher is held at a fixed size
# by the ratchet, so command surfaces live in their own modules.
main.add_command(CACHE_GROUP)
for _prompt_command in PROMPT_COMMANDS:
    main.add_command(_prompt_command)
for _plugin_command in PLUGIN_COMMANDS:
    main.add_command(_plugin_command)


def cli():
    """Entry point for the CLI"""
    main()


from clio_kit import server_identity as _server_identity  # noqa: E402,F401 (registers the command)

if __name__ == "__main__":
    main()
