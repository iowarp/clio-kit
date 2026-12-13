#!/usr/bin/env python3
"""Install the built clio-kit wheel and make one real call to each MCP server.

For every selected server this starts ``clio-kit mcp-server <name>`` from the
installed wheel over stdio, initializes, checks that ``tools/list`` names the
tools recorded in the server's committed server.json, and makes the calls in
``tests/smoke/<name>.toml``. In-repository servers are exercised in both
protocol eras; a server that runs an upstream release as published negotiates
its own era with the placeholder configuration it declares. Cross-server chains
in ``tests/smoke/chains`` share one working directory, and the locked user
contracts shipped in the wheel are compared with what their servers list.

Run with the root ``verification`` extra. Needs no credentials. Every failure is
collected and reported; the exit status is non-zero if any check failed.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import shutil
import subprocess
import sys
import tomllib
import traceback
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests" / "smoke"
ERAS = ("2026-07-28", "legacy")
# The first launch of a server builds its locked environment.
SESSION_TIMEOUT = 900
CONTRACT_PROFILES = {
    "jarvis": "JARVIS_MCP_PROFILE",
    "slurm": "SLURM_MCP_PROFILE",
    "spack": "SPACK_MCP_PROFILE",
    "scientific-catalog": "SCIENTIFIC_CATALOG_PROFILE",
}


def shipped_servers() -> list[str]:
    return sorted(
        path.name
        for path in (ROOT / "mcp-servers").iterdir()
        if (path / "clio-server.toml").is_file()
    )


def upstream_servers() -> dict[str, dict[str, Any]]:
    with (ROOT / "mcp-server-versions.toml").open("rb") as handle:
        rows = tomllib.load(handle).get("upstream", {})
    return {name: row for name, row in rows.items() if isinstance(row, dict)}


def expand(value: Any, work: Path) -> Any:
    """Replace ``{work}`` in every string of a case value."""
    if isinstance(value, str):
        return value.replace("{work}", work.as_posix())
    if isinstance(value, list):
        return [expand(item, work) for item in value]
    if isinstance(value, dict):
        return {key: expand(item, work) for key, item in value.items()}
    return value


def haystack(result: dict[str, Any]) -> str:
    """Return the text a call's expectations are matched against."""
    parts = [
        item.get("text", "")
        for item in result.get("content") or []
        if item.get("type") == "text"
    ]
    structured = result.get("structuredContent")
    if structured is not None:
        parts.append(json.dumps(structured, separators=(",", ":"), sort_keys=True))
    return "\n".join(parts)


class Smoke:
    def __init__(self, output: Path, launcher: Path, environment: dict[str, str]):
        self.output = output
        self.launcher = launcher
        self.environment = environment
        self.upstream = upstream_servers()
        self.records: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def save(self) -> None:
        (self.output / "results.json").write_text(
            json.dumps(self.records, indent=2) + "\n", encoding="utf-8"
        )

    def workspace(self, label: str, fixtures: str) -> Path:
        work = self.output / "work" / label
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        source = CASES / "fixtures" / fixtures
        if source.is_dir():
            shutil.copytree(source, work, dirs_exist_ok=True)
        return work.resolve()

    def server_environment(self, server: str, extra: dict[str, str]) -> dict[str, str]:
        probe = self.upstream.get(server, {}).get("probe-environment", {})
        return {
            **self.environment,
            **{str(key): str(value) for key, value in probe.items()},
            **extra,
        }

    async def session(
        self,
        label: str,
        server: str,
        *,
        mode: str,
        environment: dict[str, str],
        calls: list[dict[str, Any]],
        work: Path,
    ) -> dict[str, Any]:
        """List a server's tools and make ``calls``; return the evidence."""

        async def exchange() -> dict[str, Any]:
            with (self.output / f"{label}.stderr").open("w") as errors:
                async with Client(
                    stdio_client(
                        StdioServerParameters(
                            command=str(self.launcher),
                            args=["mcp-server", server],
                            env=environment,
                        ),
                        errlog=errors,
                    ),
                    mode=mode,
                ) as client:
                    tools: list[dict[str, Any]] = []
                    cursor = None
                    while True:
                        page = await client.list_tools(cursor=cursor)
                        tools.extend(
                            tool.model_dump(mode="json", by_alias=True)
                            for tool in page.tools
                        )
                        cursor = page.next_cursor
                        if not cursor:
                            break
                    replies = []
                    for call in calls:
                        arguments = expand(call.get("arguments", {}), work)
                        result = await client.call_tool(call["tool"], arguments)
                        dumped = result.model_dump(mode="json", by_alias=True)
                        text = haystack(dumped)
                        replies.append(dumped)
                        expected_error = bool(call.get("error", False))
                        if result.is_error != expected_error:
                            raise AssertionError(
                                f"{call['tool']}: isError={result.is_error}, "
                                f"expected {expected_error}: {text[:2000]}"
                            )
                        missing = [
                            token
                            for token in expand(call.get("expect", []), work)
                            if token not in text
                        ]
                        if missing:
                            raise AssertionError(
                                f"{call['tool']}: missing {missing} in {text[:2000]}"
                            )
                    return {
                        "protocol_version": client.protocol_version,
                        "tools": tools,
                        "calls": replies,
                    }

        return await asyncio.wait_for(exchange(), timeout=SESSION_TIMEOUT)

    async def check(self, label: str, run: Any) -> None:
        try:
            detail = await run()
        except BaseException as exc:  # noqa: BLE001 - every failure is reported
            if isinstance(exc, KeyboardInterrupt):
                raise
            # Report the cause, not the TaskGroup wrapper around it.
            while len(getattr(exc, "exceptions", ())) == 1:
                exc = exc.exceptions[0]  # type: ignore[attr-defined]
            message = "".join(traceback.format_exception_only(exc)).strip()
            self.failures.append(f"{label}: {message}")
            self.records.append({"name": label, "passed": False, "error": message})
            print(f"FAIL {label}: {message}", flush=True)
        else:
            self.records.append({"name": label, "passed": True, **(detail or {})})
            print(f"PASS {label}", flush=True)
        self.save()

    async def server(self, server: str, modes: list[str] | None) -> None:
        case_path = CASES / f"{server}.toml"
        if not case_path.is_file():
            self.failures.append(f"{server}: no smoke case at {case_path}")
            print(f"FAIL {server}: no smoke case", flush=True)
            return
        case = tomllib.loads(case_path.read_text(encoding="utf-8"))
        calls = case.get("call", [])
        recorded = json.loads(
            (ROOT / "mcp-servers" / server / "server.json").read_text(encoding="utf-8")
        )
        expected_tools = {tool["name"] for tool in recorded.get("tools", [])}
        eras = modes or (["auto"] if server in self.upstream else list(ERAS))
        for mode in eras:
            label = f"{server}-{mode}"

            async def run(label: str = label, mode: str = mode) -> dict[str, Any]:
                work = self.workspace(label, server)
                environment = self.server_environment(
                    server, expand(case.get("env", {}), work)
                )
                evidence = await self.session(
                    label,
                    server,
                    mode=mode,
                    environment=environment,
                    calls=calls,
                    work=work,
                )
                listed = {tool["name"] for tool in evidence["tools"]}
                if listed != expected_tools:
                    raise AssertionError(
                        "tools/list differs from server.json: "
                        f"unlisted={sorted(expected_tools - listed)}, "
                        f"unrecorded={sorted(listed - expected_tools)}"
                    )
                return {
                    "protocol_version": evidence["protocol_version"],
                    "tools": sorted(listed),
                    "calls": evidence["calls"],
                }

            await self.check(label, run)

    async def chain(self, path: Path) -> None:
        case = tomllib.loads(path.read_text(encoding="utf-8"))
        label = f"chain-{path.stem}"

        async def run() -> dict[str, Any]:
            work = self.workspace(label, path.stem)
            replies = []
            # Consecutive calls to one server share a session (hdf5 keeps the file it
            # opened); servers hand data to each other only through files in ``work``.
            steps = itertools.groupby(case.get("call", []), key=lambda c: c["server"])
            for index, (server, calls) in enumerate(steps):
                evidence = await self.session(
                    f"{label}-{index}-{server}",
                    server,
                    mode="auto",
                    environment=self.server_environment(
                        server, expand(case.get("env", {}), work)
                    ),
                    calls=list(calls),
                    work=work,
                )
                replies.extend(evidence["calls"])
            return {"calls": replies}

        await self.check(label, run)

    def launcher_output(self, *args: str) -> str:
        return subprocess.run(
            [str(self.launcher), *args],
            env=self.environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        ).stdout

    async def contracts(self, servers: set[str]) -> None:
        """Compare the shipped user contracts with what their servers list."""
        index = json.loads(
            (ROOT / "src" / "clio_kit" / "_mcp_contracts" / "index.json").read_text(
                encoding="utf-8"
            )
        )
        entries = index["contracts"]

        async def listing() -> dict[str, Any]:
            listed = {
                line.split()[0]
                for line in self.launcher_output("mcp-contracts").splitlines()
                if line.strip()
            }
            committed = {entry["contract_id"] for entry in entries}
            if listed != committed:
                raise AssertionError(f"mcp-contracts lists {sorted(listed)}")
            for contract_id in sorted(committed):
                artifact = json.loads(self.launcher_output("mcp-contract", contract_id))
                if artifact.get("contract_id") != contract_id or not artifact.get(
                    "tools"
                ):
                    raise AssertionError(f"mcp-contract {contract_id} is malformed")
            return {"contracts": sorted(committed)}

        await self.check("contracts-shipped", listing)
        # The first entry for each server is its current contract.
        current: dict[str, str] = {}
        for entry in entries:
            current.setdefault(entry["server_name"], entry["contract_id"])
        for server, contract_id in sorted(current.items()):
            if server not in servers:
                continue

            async def run(server: str = server, contract_id: str = contract_id):
                artifact = json.loads(self.launcher_output("mcp-contract", contract_id))
                work = self.workspace(f"contract-{server}", server)
                case_path = CASES / f"{server}.toml"
                case_env = (
                    tomllib.loads(case_path.read_text(encoding="utf-8")).get("env", {})
                    if case_path.is_file()
                    else {}
                )
                environment = self.server_environment(
                    server,
                    {**expand(case_env, work), CONTRACT_PROFILES[server]: "user"},
                )
                evidence = await self.session(
                    f"contract-{server}",
                    server,
                    mode="auto",
                    environment=environment,
                    calls=[],
                    work=work,
                )
                live = {tool["name"]: tool["inputSchema"] for tool in evidence["tools"]}
                pinned = {
                    tool["name"]: tool["inputSchema"] for tool in artifact["tools"]
                }
                if set(live) != set(pinned):
                    raise AssertionError(
                        f"{contract_id} tools {sorted(pinned)} != live {sorted(live)}"
                    )
                drifted = sorted(name for name in live if live[name] != pinned[name])
                if drifted:
                    raise AssertionError(f"{contract_id} schemas drifted: {drifted}")
                return {"contract": contract_id, "tools": sorted(live)}

            await self.check(f"contract-{contract_id}", run)


def install(output: Path, dist: Path, python: str) -> tuple[Path, dict[str, str]]:
    """Install the built wheel into a fresh environment; return its launcher."""
    wheels = sorted(dist.glob("clio_kit-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one clio-kit wheel in {dist}, found {wheels}")
    venv = output / "installed"
    subprocess.run(["uv", "venv", "--python", python, str(venv)], check=True)
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    interpreter = scripts / ("python.exe" if os.name == "nt" else "python")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(interpreter), str(wheels[0])],
        check=True,
    )
    launcher = scripts / ("clio-kit.exe" if os.name == "nt" else "clio-kit")
    environment = dict(os.environ)
    environment.update(
        CLIO_KIT_CACHE_DIR=str((output / "cache").resolve()),
        CLIO_KIT_COMPONENT_BASE_URL=(dist / "components").resolve().as_uri(),
        PATH=str(scripts) + os.pathsep + environment.get("PATH", ""),
    )
    environment.pop("VIRTUAL_ENV", None)
    return launcher, environment


async def main_async(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    launcher, environment = install(output, args.dist.resolve(), args.python)
    smoke = Smoke(output, launcher, environment)
    available = shipped_servers()
    stray = sorted(
        path.stem for path in CASES.glob("*.toml") if path.stem not in available
    )
    if stray:
        smoke.failures.append(f"smoke cases for unknown servers: {stray}")
    if args.servers in ("all", ""):
        selected = available
    else:
        selected = [name for name in args.servers.split(",") if name]
        unknown = sorted(set(selected) - set(available))
        if unknown:
            raise SystemExit(f"unknown servers: {unknown}")
    modes = args.modes.split(",") if args.modes else None
    limit = asyncio.Semaphore(args.jobs)

    async def bounded(job: Any) -> None:
        async with limit:
            await job

    await asyncio.gather(*(bounded(smoke.server(name, modes)) for name in selected))
    if not args.no_chains:
        for path in sorted((CASES / "chains").glob("*.toml")):
            chain_servers = {
                call["server"]
                for call in tomllib.loads(path.read_text(encoding="utf-8")).get(
                    "call", []
                )
            }
            if chain_servers & set(selected):
                await smoke.chain(path)
    if not args.no_contracts:
        await smoke.contracts(set(selected))
    print(f"Evidence: {output}")
    if smoke.failures:
        print(f"\n{len(smoke.failures)} smoke check(s) failed:", file=sys.stderr)
        for failure in smoke.failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print(f"Smoke passed for {len(selected)} server(s).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--servers", default="all", help="Comma-separated names, or 'all'"
    )
    parser.add_argument(
        "--python", default=sys.executable, help="Interpreter for the launcher"
    )
    parser.add_argument(
        "--modes", default="", help="Comma-separated protocol eras for every server"
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--no-chains", action="store_true")
    parser.add_argument("--no-contracts", action="store_true")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
