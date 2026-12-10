"""The engine: 3D Slicer's core and its web segmentation application on one
loopback port, every route behind one token, with the routes the front uses.

Run by path in the engine's own environment. The token is the first line of
stdin, never an argument. Nothing but the ready line is written to stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

#: How long a revision request waits for a change before it answers anyway.
MAX_WAIT = 25.0


def token_from(request: Any) -> str | None:
    """The token a request presents: a bearer header, or the service header."""
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("X-Clio-Service-Token")


def _until_closed(loop: asyncio.AbstractEventLoop, stop: Any) -> None:
    """Wait for stdin to close, then stop: an engine does not outlive its starter."""
    with contextlib.suppress(Exception):
        while sys.stdin.read(4096):
            pass
    with contextlib.suppress(RuntimeError):  # the loop has already ended
        loop.call_soon_threadsafe(stop)


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, help="Where the ready record is written.")
    parser.add_argument("--scene-dir", required=True, help="Where the scene is saved.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--autosave-seconds", type=float, default=30.0)
    parser.add_argument(
        "--follow-stdin",
        action="store_true",
        help="Stop, saving the scene, when stdin closes: the starter has gone.",
    )
    return parser.parse_args(argv)


def write_record(path: str, document: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with open(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as handle:
        json.dump(document, handle)
    os.replace(partial, target)


def main(argv: list[str] | None = None) -> int:
    started = time.time()
    args = parse(argv)
    token = sys.stdin.readline().strip()
    if not token:
        print("clio-slicer3d: no token on stdin", file=sys.stderr)
        return 2
    os.environ.pop("DISPLAY", None)

    from aiohttp import web
    from scene import SceneError, SceneHost
    from trame_slicer.app.segmentation_app import SegmentationApp

    app = SegmentationApp()
    server = app.server
    host = SceneHost(app, args.scene_dir, args.autosave_seconds)

    @web.middleware
    async def guard(request: Any, handler: Any) -> Any:
        presented = token_from(request)
        if presented is None or not hmac.compare_digest(presented, token):
            return web.Response(status=401, text="A valid token is required.")
        return await handler(request)

    def reply(document: dict[str, Any]) -> Any:
        return web.json_response(document, dumps=lambda o: json.dumps(o, default=str))

    async def health(_request: Any) -> Any:
        return reply({"pid": os.getpid(), "loaded": host.loaded, "revision": host.revision})

    async def command(request: Any) -> Any:
        body = await request.json()
        op = body.get("op")
        try:
            if op == "open":
                loaded = host.open_volume(body["path"], body.get("scene"), body.get("scene_dir"))
                result: dict[str, Any] = {**host.describe(), "already_open": not loaded}
            elif op == "script":
                result = host.run_script(body["code"])
            elif op == "export":
                result = host.export_label_volume(body["path"])
            elif op == "save":
                result = {"path": host.save()}
            elif op == "capture":
                picture = host.capture_begin(body.get("view", "3d"))
                await asyncio.sleep(0.25)  # the slice redraws on the loop's next turn
                result = host.capture_end(picture)
            elif op == "probe":
                result = host.probe(body["path"])
            elif op == "status":
                result = host.status()
            else:
                raise SceneError("unknown_op", f"Unknown operation {op!r}.")
        except SceneError as refusal:
            return reply({"ok": False, "code": refusal.code, "error": refusal.text})
        except Exception as exc:  # the front shows it; the engine keeps serving  # noqa: BLE001
            return reply(
                {
                    "ok": False,
                    "code": "engine_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        return reply({"ok": True, "revision": host.revision, **result})

    async def revision(request: Any) -> Any:
        try:
            since = int(request.query.get("since", "-1"))
            wait = min(MAX_WAIT, float(request.query.get("wait", "0")))
        except ValueError:
            return web.Response(status=400, text="since and wait are numbers.")
        if host.revision <= since and wait > 0:
            changed = asyncio.Event()
            host.add_waiter(changed)
            try:
                await asyncio.wait_for(changed.wait(), timeout=wait)
            except asyncio.TimeoutError:
                pass
            finally:
                host.remove_waiter(changed)
        return reply(host.status())

    async def no_launcher(_request: Any) -> Any:
        # The page's client asks for a launcher first; null means there is none.
        return web.json_response(None)

    def bind(wslink_server: Any) -> None:
        web_app = wslink_server.app
        web_app.middlewares.append(guard)
        web_app.router.add_get("/clio/health", health)
        web_app.router.add_post("/clio/command", command)
        web_app.router.add_get("/clio/revision", revision)
        web_app.router.add_post("/paraview/", no_launcher)

    stopping: list[bool] = []

    def stop(*_: Any) -> None:
        # Save what changed, then end: the scene outlives the engine.
        if stopping:
            return
        stopping.append(True)
        if host.loaded and host.saved_revision != host.revision:
            try:
                host.save()
            except Exception as exc:  # noqa: BLE001
                print(f"clio-slicer3d: scene not saved on stop: {exc}", file=sys.stderr)
        write_record(
            args.record + ".stop",
            {"pid": os.getpid(), "scene_file": host.saved_path, "stopped": time.time()},
        )
        asyncio.get_running_loop().create_task(server.stop())
        # The scene is saved and the record written; a server that will not
        # wind down (a page still connected) must not keep the process.
        last = threading.Timer(5.0, os._exit, args=(0,))
        last.daemon = True
        last.start()

    def ready(**_: Any) -> None:
        loop = asyncio.get_running_loop()
        for number in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(number, stop)
            except (NotImplementedError, RuntimeError):  # Windows has no loop signals
                signal.signal(number, lambda *_: loop.call_soon_threadsafe(stop))
        if args.follow_stdin:
            threading.Thread(target=_until_closed, args=(loop, stop), daemon=True).start()
        write_record(
            args.record,
            {
                "pid": os.getpid(),
                "port": server.port,
                "host": args.host,
                "seconds_to_ready": round(time.time() - started, 2),
            },
        )
        print(f"clio-slicer3d ready port={server.port}", flush=True)

    server.controller.on_server_bind.add(bind)
    server.controller.on_server_ready.add(ready)
    server.start(
        host=args.host,
        port=args.port,
        open_browser=False,
        show_connection_info=False,
        timeout=0,
        exec_mode="main",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
