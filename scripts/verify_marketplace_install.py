#!/usr/bin/env python3
"""Build, install, and exercise real marketplace components in isolated directories.

Run with the verification extra installed. No model credentials are needed.
The output directory retains commands, MCP replies, generated data and results.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


class Acceptance:
    def __init__(self, output: Path, protocol_mode: str = "auto") -> None:
        self.output = output
        self.protocol_mode = protocol_mode
        output.mkdir(parents=True, exist_ok=True)
        self.environment = dict(os.environ)
        self.environment.update(
            CLAUDE_CONFIG_DIR=str(output / "claude"),
            CLIO_KIT_CACHE_DIR=str(output / "cache"),
            # The file servers open paths only under allowed folders; the
            # acceptance data lives in the output folder.
            PANDAS_MCP_ALLOWED_ROOTS=str(output.resolve()),
            PARALLEL_SORT_MCP_ALLOWED_ROOTS=str(output.resolve()),
        )
        self.records: list[dict] = []
        self.launcher = output / "installed" / "bin" / "clio-kit"

    def command(self, name: str, args: list[str], *, cwd: Path = ROOT) -> str:
        result = subprocess.run(
            args,
            cwd=cwd,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=600,
        )
        (self.output / f"{name}.log").write_text(result.stdout + result.stderr)
        self.records.append({"name": name, "command": args, "exit": result.returncode})
        self.save()
        if result.returncode:
            raise RuntimeError(f"{name} failed; see {self.output / (name + '.log')}")
        print(f"PASS {name}", flush=True)
        return result.stdout

    def save(self) -> None:
        (self.output / "results.json").write_text(
            json.dumps(self.records, indent=2) + "\n"
        )

    async def session(
        self,
        name: str,
        args: list[str],
        calls: list[tuple[str, dict]] | None = None,
        *,
        mode: str | None = None,
        environment: dict[str, str] | None = None,
    ) -> list[dict]:
        """Connect to a launched server, list its tools and make ``calls``.

        ``mode`` overrides the selected protocol era for this session and
        ``environment`` adds variables to the server's environment.
        """
        if mode is None:
            # Runtime fixtures exercise language-neutral negotiation;
            # shipped Python servers must support the selected era.
            mode = "auto" if args[0] == "server" else self.protocol_mode
        env = {**self.environment, **(environment or {})}

        async def exchange() -> list[dict]:
            with (self.output / f"{name}.stderr").open("w") as errors:
                async with Client(
                    stdio_client(
                        StdioServerParameters(
                            command=str(self.launcher), args=args, env=env
                        ),
                        errlog=errors,
                    ),
                    mode=mode,
                ) as client:
                    tools = []
                    cursor = None
                    seen = set()
                    while True:
                        page = await client.list_tools(cursor=cursor)
                        tools.extend(tool.name for tool in page.tools)
                        cursor = page.next_cursor
                        if not cursor:
                            break
                        assert cursor not in seen, f"{name}: repeated pagination cursor"
                        seen.add(cursor)
                    assert tools, f"{name}: no tools"
                    responses = []
                    for tool, arguments in calls or []:
                        result = await client.call_tool(tool, arguments)
                        assert not result.is_error, result
                        dumped = result.model_dump(mode="json", by_alias=True)
                        responses.append(dumped)
                    record = {
                        "name": name,
                        "connected": True,
                        "server": client.server_info.model_dump()
                        if client.server_info is not None
                        else {},
                        "protocol_version": client.protocol_version,
                        "tools": tools,
                        "calls": responses,
                    }
                    self.records.append(record)
                    self.save()
                    print(
                        f"PASS {name}: {len(tools)} tools, {len(responses)} calls "
                        f"({client.protocol_version})",
                        flush=True,
                    )
                    return responses

        return await asyncio.wait_for(exchange(), timeout=300)

    def install(self) -> None:
        self.command(
            "build-sdist-and-wheel",
            ["uv", "build", "--out-dir", str(self.output / "dist")],
        )
        self.environment["CLIO_KIT_COMPONENT_BASE_URL"] = (
            (self.output / "dist/components").resolve().as_uri()
        )
        wheel = next((self.output / "dist").glob("*.whl"))
        self.command(
            "create-environment",
            ["uv", "venv", "--python", sys.executable, str(self.output / "installed")],
        )
        self.command(
            "install-wheel",
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(self.launcher.parent / "python"),
                str(wheel),
            ],
        )
        self.environment["PATH"] = (
            str(self.launcher.parent) + os.pathsep + self.environment["PATH"]
        )
        self.command(
            "installed-inventory", [str(self.launcher), "mcp-servers"], cwd=self.output
        )

    def plugins(self) -> None:
        self.command(
            "strict-marketplace",
            ["claude", "plugin", "validate", str(ROOT), "--strict"],
        )
        self.command(
            "add-marketplace", ["claude", "plugin", "marketplace", "add", str(ROOT)]
        )
        names = [
            "clio-hpc",
            "clio-performance",
            "clio-scientific-io",
            "clio-analysis",
            "clio-geoscience",
            "clio-fabrication",
            "clio-imaging",
            "clio-electronics",
            "clio-home",
            "clio-research",
            "clio-skills",
            "clio-agents",
        ]
        for name in names:
            self.command(
                f"install-{name}", ["claude", "plugin", "install", name + "@clio-kit"]
            )
        details = self.command(
            "agent-details", ["claude", "plugin", "details", "clio-agents@clio-kit"]
        )
        assert (
            "scientific-workflow-planner" in details
            and "scientific-evidence-reviewer" in details
        ), details
        self.command(
            "refresh-client", ["claude", "plugin", "marketplace", "update", "clio-kit"]
        )
        self.command(
            "uninstall-agents",
            ["claude", "plugin", "uninstall", "clio-agents@clio-kit"],
        )
        self.command(
            "reinstall-agents",
            ["claude", "plugin", "install", "clio-agents@clio-kit"],
        )

    def portable_skills(self) -> Path:
        project = self.output / "project"
        target = project / ".agents" / "skills"
        self.command(
            "install-portable-skills",
            [str(self.launcher), "skill", "install", "--target", str(target)],
            cwd=self.output,
        )
        inventory = json.loads(
            self.command(
                "installed-skill-inventory",
                [str(self.launcher), "skill", "list", "--json"],
                cwd=self.output,
            )
        )
        expected = {
            path.parent.name
            for folder in ("skills", "plugins", "agents", "hooks")
            for path in (ROOT / folder).glob("*/skills/*/SKILL.md")
        }
        assert {skill["name"] for skill in inventory} == expected, inventory
        assert {path.parent.name for path in target.glob("*/SKILL.md")} == {
            skill["name"] for skill in inventory
        }
        return project

    async def codex_skills(self, project: Path) -> None:
        """Ask a real Codex client to discover skills, without a model request."""
        target = project / ".agents" / "skills"
        with (self.output / "codex-skills.stderr").open("w") as errors:
            process = await asyncio.create_subprocess_exec(
                "codex",
                "app-server",
                "--stdio",
                cwd=project,
                env=self.environment,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=errors,
            )
            assert process.stdin is not None and process.stdout is not None

            async def send(message: dict) -> None:
                process.stdin.write((json.dumps(message) + "\n").encode())
                await process.stdin.drain()

            async def request(identifier: int, method: str, params: dict) -> dict:
                await send({"id": identifier, "method": method, "params": params})
                while raw := await process.stdout.readline():
                    reply = json.loads(raw)
                    if reply.get("id") == identifier:
                        if "error" in reply:
                            raise RuntimeError(str(reply["error"]))
                        return reply["result"]
                raise RuntimeError("Codex exited before responding")

            async def discover() -> list[dict]:
                await request(
                    1,
                    "initialize",
                    {"clientInfo": {"name": "clio_acceptance", "version": "1.0.0"}},
                )
                await send({"method": "initialized"})
                result = await request(
                    2,
                    "skills/list",
                    {
                        "cwds": [str(project)],
                        "forceReload": True,
                    },
                )
                records = []
                for row in result["data"]:
                    # Retain only test-project data, never unrelated user skills.
                    records.extend(
                        skill
                        for skill in row["skills"]
                        if Path(skill["path"]).is_relative_to(target)
                    )
                    assert not [
                        error
                        for error in row.get("errors", [])
                        if Path(error["path"]).is_relative_to(target)
                    ]
                return records

            try:
                records = await asyncio.wait_for(discover(), timeout=60)
            finally:
                if process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=5)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.wait()
        expected = {path.parent.name for path in target.glob("*/SKILL.md")}
        assert len(records) == len(expected), records
        assert {skill["name"] for skill in records} == expected, records
        assert all(skill["enabled"] for skill in records), records
        (self.output / "codex-skills.json").write_text(json.dumps(records, indent=2))
        self.records.append({"name": "codex-skill-discovery", "enabled": len(records)})
        self.save()
        print(f"PASS Codex discovers and enables {len(records)} skills", flush=True)

    async def web_plain_client(self) -> None:
        """Fetch known HTTP content with the base MCP client, without task support."""
        body = b"<html><title>CLIO acceptance</title><body><p>Known fetched content.</p></body></html>"

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        previous = self.environment.get("WEB_ALLOW_PRIVATE_HOSTS")
        self.environment["WEB_ALLOW_PRIVATE_HOSTS"] = "true"
        try:
            replies = await self.session(
                "web-plain-client-fetch",
                ["mcp-server", "web"],
                [("fetch", {"target": f"http://127.0.0.1:{server.server_port}/page"})],
            )
            result = replies[0].get("structuredContent") or json.loads(
                replies[0]["content"][0]["text"]
            )
            assert result["ok"] and result["title"] == "CLIO acceptance", result
            assert "Known fetched content." in result["content"], result
        finally:
            if previous is None:
                self.environment.pop("WEB_ALLOW_PRIVATE_HOSTS", None)
            else:
                self.environment["WEB_ALLOW_PRIVATE_HOSTS"] = previous
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)

    async def concurrent_python_launches(self, source: Path) -> None:
        """Overlapping clients must not reinstall a live server's package."""
        for state in ("cold", "warm"):
            labels = [f"pandas-concurrent-{state}-{number}" for number in range(4)]
            batches = await asyncio.gather(
                *[
                    self.session(
                        label,
                        ["mcp-server", "pandas"],
                        [
                            (
                                "statistical_summary",
                                {"file_path": str(source), "columns": ["runtime"]},
                            )
                        ]
                        * 3,
                    )
                    for label in labels
                ]
            )
            for label, replies in zip(labels, batches):
                for reply in replies:
                    payload = reply.get("structuredContent") or json.loads(
                        reply["content"][0]["text"]
                    )
                    assert payload["basic_statistics"]["runtime"]["mean"] == 7.5, (
                        payload
                    )
                assert (
                    "Uninstalled " not in (self.output / f"{label}.stderr").read_text()
                ), label

    async def workflows(self) -> None:
        for runtime in ("typescript", "go"):
            for state in ("cold", "warm"):
                replies = await self.session(
                    f"{runtime}-{state}",
                    [
                        "server",
                        "run",
                        str(ROOT / "tests/fixtures/mcp-servers" / runtime),
                    ],
                    [("multiply", {"a": 6, "b": 7})],
                )
                payload = replies[0].get("structuredContent") or json.loads(
                    replies[0]["content"][0]["text"]
                )
                assert payload["product"] == 42, payload
        data = self.output / "data"
        data.mkdir(exist_ok=True)
        expected = b"CLIO real round trip\n" * 100
        archive = data / "sample.txt.gz"
        archive.write_bytes(gzip.compress(expected))
        await self.session(
            "compression-roundtrip",
            ["mcp-server", "compression"],
            [("decompress_file_tool", {"file_path": str(archive)})],
        )
        assert archive.with_suffix("").read_bytes() == expected
        source = data / "runs.csv"
        source.write_text("machine,runtime\nalpha,2\nalpha,4\nbeta,10\nbeta,14\n")
        await self.concurrent_python_launches(source)
        response = await self.session(
            "pandas-aggregate",
            ["mcp-server", "pandas"],
            [
                (
                    "groupby_operations",
                    {
                        "file_path": str(source),
                        "group_by": ["machine"],
                        "operations": {"runtime": "mean"},
                    },
                )
            ],
        )
        grouped = response[0].get("structuredContent") or json.loads(
            response[0]["content"][0]["text"]
        )
        transformed = Path(grouped["output_file"])
        with transformed.open() as handle:
            means = {
                row["machine"]: float(row["runtime"]) for row in csv.DictReader(handle)
            }
        assert means == {"alpha": 3.0, "beta": 12.0}, means
        image = data / "means.png"
        await self.session(
            "plot-transformed-data",
            ["mcp-server", "plot"],
            [
                (
                    "line_plot",
                    {
                        "file_path": str(transformed),
                        "x_column": "machine",
                        "y_column": "runtime",
                        "output_path": str(image),
                    },
                )
            ],
        )
        assert (
            image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            and image.stat().st_size > 1000
        )
        await self.web_plain_client()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--protocol-mode",
        choices=["auto", "legacy", "2026-07-28"],
        default="auto",
        help="Require a protocol era for shipped servers; runtime fixtures negotiate automatically",
    )
    parser.add_argument(
        "--codex", action="store_true", help="Verify real Codex skill discovery"
    )
    parser.add_argument(
        "--skip-client",
        action="store_true",
        help="Only for systems without Claude Code installed",
    )
    args = parser.parse_args()
    output = (
        args.output or Path(tempfile.mkdtemp(prefix="clio-acceptance-"))
    ).resolve()
    suite = Acceptance(output, args.protocol_mode)
    suite.install()
    project = suite.portable_skills()
    if args.codex:
        asyncio.run(suite.codex_skills(project))
    if not args.skip_client:
        suite.plugins()
    asyncio.run(suite.workflows())
    print(f"Acceptance passed. Evidence: {output}")


if __name__ == "__main__":
    main()
