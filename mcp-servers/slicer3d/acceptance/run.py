"""Acceptance run: scenarios XQ1 to XQ12 against a real engine and a browser.

It starts the front over stdio as an MCP host would, and mounts the view in the
stand-in host (``standin.mjs``) in headless Chromium. Each scenario prints one
line and the whole run writes ``report.json`` and screenshots to ``--out``.

    uv run python acceptance/run.py --out /tmp/slicer3d-acceptance [--fresh]

``--fresh`` puts the engine's environment in a new folder under ``--out``, so
the first open_view installs it as on a clean machine (about a gigabyte).
``--only XQ5,XQ6`` runs a subset (XQ2 always runs: the rest need the view).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import nrrd
import numpy as np
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SERVER / "src"))

import make_block

from slicer3d_mcp.engine import memory

SERVICE_META = "ai.iowarp.clio/service"
REOPEN_META = "ai.iowarp.clio/reopen"

THRESHOLD_SCRIPT = """
from trame_slicer.segmentation import SegmentationEffectThreshold
segment = editor.add_empty_segment(segment_name="void")
effect = editor.set_active_effect_type(SegmentationEffectThreshold)
effect.set_threshold_min_max_values((0, {threshold}))
effect.apply()
editor.deactivate_effect()
result = int(np.count_nonzero(editor.get_segment_labelmap(segment, as_numpy_array=True)))
"""
COUNT_SCRIPT = """
result = {name: int(np.count_nonzero(editor.get_segment_labelmap(sid, as_numpy_array=True)))
          for sid, name in zip(editor.get_segment_ids(), editor.get_segment_names())}
"""


class Failed(Exception):
    pass


def check(condition: Any, text: str) -> None:
    if not condition:
        raise Failed(text)


class Standin:
    """The stand-in host process and its control port."""

    def __init__(self, out: Path) -> None:
        self.process = subprocess.Popen(
            ["node", str(HERE / "standin.mjs"), "--out", str(out)],
            stdout=subprocess.PIPE,
            stderr=open(out / "standin.err", "wb"),  # noqa: SIM115
        )
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            raise Failed(f"the stand-in host did not start; see {out / 'standin.err'}")
        self.port = json.loads(line)["control"]

    def post(self, path: str, document: dict[str, Any], timeout: float = 300) -> Any:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=json.dumps(document).encode()
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())

    def step(self, do: str, **more: Any) -> dict[str, Any]:
        answer = self.post("/control", {"do": do, **more})
        if "error" in answer:
            raise Failed(f"stand-in step {do} failed: {answer['error']}")
        return dict(answer)

    def close(self) -> None:
        try:
            self.post("/control", {"do": "quit"}, timeout=20)
        except Exception:  # noqa: BLE001
            self.process.kill()
        self.process.wait(timeout=20)


class Run:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out: Path = args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.env = {
            **os.environ,
            "SLICER3D_STATE_DIR": str(self.out / "state"),
            "PYTHONPATH": str(SERVER / "src"),
        }
        if args.fresh:
            self.env["CLIO_KIT_CACHE_DIR"] = str(self.out / "cache")
        self.block = self.out / "block"
        self.truth: dict[str, Any] = {}
        self.client: Client | None = None
        self.standin: Standin | None = None
        self.view_html = ""
        self.opened: dict[str, Any] = {}
        self.results: list[dict[str, Any]] = []
        self.measures: dict[str, Any] = {}
        self._pump: threading.Thread | None = None
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None

    # -- the front ---------------------------------------------------------

    async def connect(self) -> Client:
        transport = StdioTransport(
            command=sys.executable,
            args=["-m", "slicer3d_mcp.server"],
            env=self.env,
            cwd=str(self.out),
            keep_alive=False,
        )
        client = Client(transport)
        await client.__aenter__()
        self.client = client
        return client

    async def disconnect(self) -> None:
        if self.client is not None:
            await self.client.__aexit__(None, None, None)
            self.client = None

    async def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """A tool call's raw result: content, structuredContent, meta, isError."""
        assert self.client is not None
        return await self.client.call_tool_mcp(name, arguments or {})

    async def script(self, code: str) -> Any:
        result = await self.call("run_slicer_script", {"code": code})
        check(not result.is_error, f"script failed: {_text(result)}")
        return result.structured_content["result"]

    # -- the view ----------------------------------------------------------

    def _serve_view_calls(self) -> None:
        """Answer the view's own tool calls on the real front, as a host does."""
        assert self.standin is not None and self._loop is not None
        while not self._stop.is_set():
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.standin.port}/tool-calls", timeout=30
                ) as response:
                    calls = json.loads(response.read())
            except Exception:  # noqa: BLE001
                if self._stop.is_set():
                    return
                time.sleep(0.5)
                continue
            for call in calls:
                threading.Thread(target=self._answer, args=(call,), daemon=True).start()

    def _answer(self, call: dict[str, Any]) -> None:
        assert self.standin is not None and self._loop is not None
        params = call["params"]
        try:
            future = asyncio.run_coroutine_threadsafe(
                self.call(params["name"], params.get("arguments") or {}), self._loop
            )
            result = future.result(timeout=120)
            shown = {
                "content": [c.model_dump(mode="json") for c in result.content],
                "structuredContent": result.structured_content,
                "isError": bool(result.is_error),
            }
        except Exception as exc:  # noqa: BLE001
            shown = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        try:
            self.standin.post("/tool-result", {"id": call["id"], "result": shown})
        except Exception:  # noqa: BLE001, S110
            pass

    def mount(self, result: Any, expect_views: int = 4) -> dict[str, Any]:
        assert self.standin is not None
        service = (result.meta or {}).get(SERVICE_META) or {}
        shown = {
            "content": [c.model_dump(mode="json") for c in result.content],
            "structuredContent": result.structured_content,
            "isError": bool(result.is_error),
        }
        return self.standin.step(
            "mount",
            config={
                "view_html": self.view_html,
                "port": service.get("port", 0),
                "token": service.get("token", ""),
                "result": shown,
            },
            expect_views=expect_views,
        )

    def shot(self, label: str) -> str:
        assert self.standin is not None
        return str(self.standin.step("shot", label=label)["file"])

    # -- scenarios ---------------------------------------------------------

    async def xq1(self) -> str:
        """Enable the connector on a clean machine."""
        started = time.time()
        client = await self.connect()
        tools = sorted(t.name for t in await client.list_tools())
        seconds = round(time.time() - started, 2)
        expected = ["capture", "export_label_volume", "open_view", "run_slicer_script",
                    "save_scene", "view_status"]  # fmt: skip
        check(tools == expected, f"tools are {tools}")
        cache = Path(self.env.get("CLIO_KIT_CACHE_DIR", ""))
        heavy = cache.is_dir() and any(cache.rglob("ready.json")) if self.args.fresh else False
        check(not heavy, "listing the tools installed the engine")
        resource = await client.read_resource("ui://slicer3d/view")
        self.view_html = resource[0].text
        check("<iframe" in self.view_html and "trame" not in self.view_html.lower(),
              "the view page is not the plain wrapper")  # fmt: skip
        self.measures["list_tools_seconds"] = seconds
        return f"ready in {seconds} s with {len(tools)} tools; nothing heavy installed"

    async def xq2(self) -> str:
        """First open_view: the environment with progress, an engine with no window."""
        assert self.client is not None
        started = time.time()
        messages: list[str] = []

        async def note(_done: float, _total: float | None, message: str | None) -> None:
            if message and (not messages or messages[-1] != message):
                messages.append(message)

        # A plain call that reports progress: a host takes the view and its
        # service from this call's own result, which a task's receipt is not.
        first = await self.client.call_tool(
            "open_view",
            {"path": str(self.block / "block.nrrd")},
            progress_handler=note,
            raise_on_error=False,
        )
        check(not first.is_error, f"the first open_view failed: {first.content}")
        seconds = round(time.time() - started, 2)
        # Ask once more: it shows the volume again without loading it.
        result = await self.call("open_view", {"path": str(self.block / "block.nrrd")})
        check(not result.is_error, f"open_view failed: {_text(result)}")
        service = (result.meta or {}).get(SERVICE_META) or {}
        check(isinstance(service.get("port"), int) and service.get("token"),
              "the result carries no service key")  # fmt: skip
        shown = result.structured_content
        check(
            shown["dimensions"] == [self.truth["size"]] * 3,
            f"dimensions {shown['dimensions']}",
        )
        check(
            shown["already_open"] is True,
            "the second open_view loaded the volume again",
        )
        check("DISPLAY" not in self._engine_environment(), "the engine has a DISPLAY")
        self.opened = {"result": result, "service": service}
        if self.args.fresh:
            check(any("Installing" in m or "environment" in m for m in messages),
                  f"no install progress was reported: {messages}")  # fmt: skip
        self.measures["first_open_seconds"] = seconds
        self.measures["open_progress"] = messages[-4:]
        ready = list(Path(self.env.get("CLIO_KIT_CACHE_DIR", self.out)).rglob("ready.json"))
        if ready:
            self.measures["engine_install_mb"] = json.loads(ready[0].read_text())["size_mb"]
        return f"opened in {seconds} s; {len(messages)} progress messages; service key present"

    def _engine_pid(self) -> int:
        records = sorted((self.out / "state" / "run").glob("*/engine.json"))
        return int(json.loads(records[-1].read_text())["pid"])

    def _engine_environment(self) -> str:
        try:
            raw = Path(f"/proc/{self._engine_pid()}/environ").read_bytes()
        except OSError:
            return ""  # not Linux: the front removes DISPLAY the same way
        return " ".join(part.split(b"=")[0].decode() for part in raw.split(b"\0") if part)

    async def xq3(self) -> str:
        """Request the service without the token."""
        assert self.standin is not None
        self.standin.step("mount", config={"view_html": "", "port": self.opened["service"]["port"], "token": ""},
                          expect_views=0, settle_ms=0)  # fmt: skip
        seen = {}
        for path in ("/index.html", "/clio/health", "/ws"):
            seen[path] = self.standin.step("probe", path=path)["status"]
        wrong = self.standin.step("probe", path="/clio/health", token="not-the-token")["status"]
        good = self.standin.step(
            "probe", path="/clio/health", token=self.opened["service"]["token"]
        )["status"]
        check(
            all(code == 401 for code in seen.values()) and wrong == 401,
            f"without the token: {seen}, wrong token {wrong}",
        )
        check(good == 200, f"with the token: {good}")
        return f"401 on {', '.join(seen)} without the token and with a wrong one; 200 with it"

    async def xq4(self) -> str:
        """Connect a browser through the service route."""
        assert self.standin is not None
        started = time.time()
        mounted = self.mount(self.opened["result"])
        self.measures["first_frame_seconds"] = round(time.time() - started, 2)
        check(mounted["framed"], "the view never framed the service")
        check(mounted["views"] >= 4, f"only {mounted['views']} views drew")
        self.shot("xq04-four-views")
        before = self.standin.step("frames")
        scrolled = self.standin.step("scroll", view=0)
        after = self.standin.step("frames", since=scrolled["start"])
        check(after["count"] >= 5, f"a slice scroll streamed {after['count']} frames")
        self.shot("xq04-after-scroll")
        seen = self.standin.step("context")
        check("fullscreen" in seen["modes"], "the view did not ask for fullscreen")
        self.measures["frames_before_scroll"] = before["count"]
        return f"{mounted['views']} views drew; a slice scroll streamed {after['count']} frames ({after['bytes']} bytes)"

    async def xq5(self) -> str:
        """run_slicer_script thresholds the block."""
        assert self.standin is not None
        count = await self.script(THRESHOLD_SCRIPT.format(threshold=self.truth["threshold"]))
        check(
            count == self.truth["void_voxels"],
            f"{count} voxels; the mask has {self.truth['void_voxels']}",
        )
        await asyncio.sleep(2.5)
        text = self.standin.step("text")["text"]
        check("void" in text, "the open page does not list the segment")
        self.shot("xq05-thresholded")
        reported = self._last_context()
        check(reported and reported["segments"] == [{"name": "void", "voxels": count}],
              f"the view reported {reported}")  # fmt: skip
        return f"{count} voxels, equal to the mask; the page lists the segment and reported it as context"

    def _last_context(self) -> dict[str, Any] | None:
        assert self.standin is not None
        seen = self.standin.step("context")["context"]
        return seen[-1]["params"]["structuredContent"] if seen else None

    async def xq6(self) -> str:
        """Paint in the page, then read from a script."""
        assert self.standin is not None
        before = (await self.script(COUNT_SCRIPT))["void"]
        self.standin.step("click", selector=self.args.paint_selector)
        self.standin.step("drag", view=0, path=[0.35, 0.35, 0.65, 0.65])
        self.shot("xq06-painted")
        after = (await self.script(COUNT_SCRIPT))["void"]
        check(
            after > before,
            f"the script read {after} voxels after painting, {before} before",
        )
        self.measures["painted_voxels"] = after - before
        return f"the next script read {after - before} painted voxels"

    async def xq7(self) -> str:
        """Undo once after a script."""
        assert self.standin is not None
        before = await self.script(COUNT_SCRIPT)
        added = await self.script(
            THRESHOLD_SCRIPT.format(threshold=self.truth["threshold"]).replace('"void"', '"second"')
            + "\nextra = editor.add_empty_segment(segment_name='third')\n"
        )
        middle = await self.script(COUNT_SCRIPT)
        check(
            set(middle) == {*before, "second", "third"} and added > 0,
            f"the script made {middle}",
        )
        self.standin.step("click", selector=self.args.undo_selector)
        await asyncio.sleep(1.5)
        after = await self.script(COUNT_SCRIPT)
        check(
            after == before,
            f"after one undo the segments are {after}; before the script {before}",
        )
        self.shot("xq07-undone")
        return "one undo in the page removed both segments the script made"

    async def xq8(self) -> str:
        """A script that raises."""
        before = await self.script(COUNT_SCRIPT)
        result = await self.call(
            "run_slicer_script",
            {"code": "editor.add_empty_segment(segment_name='doomed')\n"
                     "def inner():\n    raise ValueError('boom')\ninner()\n"},
        )  # fmt: skip
        text = _text(result)
        check(result.is_error and "[script_error]" in text, f"not a script_error: {text}")
        check(
            "ValueError: boom" in text and "inner" in text,
            f"the last frames are missing: {text}",
        )
        after = await self.script(COUNT_SCRIPT)
        check(after == before, f"the scene changed: {before} -> {after}")
        return "script_error with the last frames; the scene is as before"

    async def xq9(self) -> str:
        """Kill the engine."""
        pid = self._engine_pid()
        # Windows has no SIGKILL; there os.kill ends the process outright for any signal.
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        await asyncio.sleep(1.0)
        first = await self.call("run_slicer_script", {"code": "result = 1"})
        text = _text(first)
        check(first.is_error and "[engine_gone]" in text, f"not engine_gone: {text}")
        check("exit" in text, f"no exit code: {text}")
        again = await self.call("open_view", {"path": str(self.block / "block.nrrd")})
        check(not again.is_error, f"no fresh engine: {_text(again)}")
        check(self._engine_pid() != pid, "the same engine answered")
        self.opened = {"result": again, "service": (again.meta or {})[SERVICE_META]}
        return f"engine_gone ({text.split('.')[0]}); the next call started a fresh engine"

    async def xq10(self) -> str:
        """Open a volume whose peak exceeds free memory."""
        free = memory.free_bytes()
        check(free, "free memory cannot be read here")
        # The smallest cube whose expected peak passes what is free: it still loads.
        side = int(((free * 1.08) / memory.PEAK_FACTOR) ** (1 / 3)) + 1
        big = self.out / "big"
        big.mkdir(exist_ok=True)
        path = big / "big.nhdr"
        with open(big / "big.raw", "wb") as raw:  # noqa: ASYNC230
            raw.truncate(side**3)  # sparse: zeros that take no disk
        path.write_text(
            "NRRD0004\ntype: uint8\ndimension: 3\nspace dimension: 3\n"
            f"sizes: {side} {side} {side}\nspace directions: (1,0,0) (0,1,0) (0,0,1)\n"
            "kinds: domain domain domain\nencoding: raw\nspace origin: (0,0,0)\ndata file: big.raw\n"
        )
        refused = await self.call("open_view", {"path": str(path)})
        shown = refused.structured_content
        text = _text(refused)
        check(
            shown["loaded"] is False and shown["needs"] == "confirm_memory",
            f"it loaded: {text}",
        )
        check(
            shown["expected_peak_bytes"] > shown["free_bytes"],
            "the numbers do not show the gap",
        )
        for word in (
            "remote node",
            "cropped",
            "downsampled",
            memory.gib(shown["expected_peak_bytes"]),
        ):
            check(word in text, f"the result does not mention {word!r}: {text}")
        confirmed = await self.call("open_view", {"path": str(path), "confirm_memory": True})
        check(
            not confirmed.is_error and confirmed.structured_content["loaded"],
            f"it did not load: {_text(confirmed)}",
        )
        check(
            confirmed.structured_content["dimensions"] == [side] * 3,
            "the wrong volume loaded",
        )
        os.remove(big / "big.raw")
        back = await self.call("open_view", {"path": str(self.block / "block.nrrd")})
        check(not back.is_error, _text(back))
        self.opened = {"result": back, "service": (back.meta or {})[SERVICE_META]}
        return (f"a {side}^3 volume: peak {memory.gib(shown['expected_peak_bytes'])} against "
                f"{memory.gib(shown['free_bytes'])} free, with the alternatives; loaded with confirm_memory")  # fmt: skip

    async def xq11(self) -> str:
        """Close the tab and reopen it; restart the server and replay the call."""
        assert self.standin is not None
        await self.script(
            THRESHOLD_SCRIPT.format(threshold=self.truth["threshold"]).replace(
                '"void"', '"pores kept"'
            )
        )
        mounted = self.mount(self.opened["result"])
        check(mounted["views"] >= 4, "the view did not draw")
        self.standin.step("close")
        result = await self.call("open_view", {"path": str(self.block / "block.nrrd")})
        mounted = self.mount(result)
        text = self.standin.step("text")["text"]
        check("pores kept" in text, "the reopened tab does not show the segment")
        self.shot("xq11-tab-reopened")
        replay = (result.meta or {})[REOPEN_META]["arguments"]
        saved = await self.call("save_scene")
        check(not saved.is_error and saved.structured_content["path"] == replay["scene"],
              f"the scene was saved to {saved.structured_content}, the replay names {replay['scene']}")  # fmt: skip
        self.standin.step("close")
        # The host restarts: the server ends (its engine with it) and a new one
        # replays the opening call as it was recorded.
        await self.disconnect()
        await asyncio.sleep(1.0)
        await self.connect()
        result = await self.call("open_view", replay)
        check(not result.is_error, f"the replay failed: {_text(result)}")
        names = [s["name"] for s in result.structured_content["segments"]]
        counts = await self.script(COUNT_SCRIPT)
        check(names == ["pores kept"] and counts["pores kept"] == self.truth["void_voxels"],
              f"after the restart the segments are {names} {counts}")  # fmt: skip
        self.opened = {"result": result, "service": (result.meta or {})[SERVICE_META]}
        mounted = self.mount(result)
        text = self.standin.step("text")["text"]
        check(
            mounted["views"] >= 4 and "pores kept" in text,
            "the view after the restart lacks the segment",
        )
        self.shot("xq11-after-restart")
        return "the segment came back with its name in the reopened tab and after a restart"

    async def xq12(self) -> str:
        """export_label_volume, then read it with pynrrd."""
        target = self.out / "export" / "labels.nrrd"
        result = await self.call("export_label_volume", {"path": str(target)})
        check(not result.is_error, _text(result))
        labels, header = nrrd.read(str(target))
        mask, mask_header = nrrd.read(str(self.block / "mask.nrrd"))
        check(
            labels.shape == mask.shape and np.array_equal(labels, mask),
            "the labels differ from the mask",
        )
        check(
            np.allclose(header["space directions"], mask_header["space directions"]),
            "the spacing differs",
        )
        check(
            np.allclose(header["space origin"], mask_header["space origin"]),
            "the origin differs",
        )
        names = json.loads(header["segments"])
        check(len(names) == 1 and set(names) == {"1"}, f"segments field is {names}")
        return (f"equal voxel for voxel to the mask in x, y, z; spacing "
                f"{header['space directions'][0][0]} mm; segments {names}")  # fmt: skip

    # -- the run -----------------------------------------------------------

    async def run(self) -> int:
        self._loop = asyncio.get_running_loop()
        self.truth = make_block.write(self.block, self.args.size, self.args.seed)
        self.standin = Standin(self.out)
        self._pump = threading.Thread(target=self._serve_view_calls, daemon=True)
        self._pump.start()
        wanted = {w.strip().upper() for w in self.args.only.split(",")} if self.args.only else None
        failed = 0
        try:
            for number in range(1, 13):
                name = f"XQ{number}"
                scenario = getattr(self, name.lower())
                if wanted and name not in wanted and number > 2:
                    continue
                started = time.time()
                try:
                    detail = await scenario()
                    passed = True
                except Failed as exc:
                    detail, passed = str(exc), False
                except Exception as exc:  # noqa: BLE001
                    detail, passed = f"{type(exc).__name__}: {exc}", False
                failed += not passed
                self.results.append({"id": name, "scenario": (scenario.__doc__ or "").strip(),
                                     "passed": passed, "detail": detail,
                                     "seconds": round(time.time() - started, 1)})  # fmt: skip
                print(f"{'PASS' if passed else 'FAIL'} {name}: {detail}", flush=True)
        finally:
            self._stop.set()
            browser = {}
            try:
                browser = self.standin.step("report")
            except Exception:  # noqa: BLE001, S110
                pass
            self.standin.close()
            await self.disconnect()
        token = (self.opened.get("service") or {}).get("token", "")
        report = {
            "passed": failed == 0,
            "system": sys.platform,
            "results": self.results,
            "measures": self.measures,
            "console_errors": browser.get("consoleErrors", []),
            "token_in_browser": bool(browser.get("tokenInBrowser")),
        }
        text = json.dumps(report, indent=1)
        check(not token or token not in text, "the token is in the report")
        (self.out / "report.json").write_text(text)
        print(f"{'PASSED' if failed == 0 else 'FAILED'}: {len(self.results) - failed} of "
              f"{len(self.results)}; report at {self.out / 'report.json'}")  # fmt: skip
        return 1 if failed else 0


def _text(result: Any) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--only", default="")
    parser.add_argument("--paint-selector", default=".v-navigation-drawer button:has(.mdi-brush)")
    parser.add_argument("--undo-selector", default="button:has(.mdi-undo)")
    return asyncio.run(Run(parser.parse_args()).run())


if __name__ == "__main__":
    sys.exit(main())
