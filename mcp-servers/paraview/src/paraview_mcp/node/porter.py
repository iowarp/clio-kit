"""A process in front of the node half's views that keeps each viewer's link open
while ParaView holds the node's loop.

Every ParaView call holds Python's lock until it returns: a pvserver's reader
update, a render over the link, a capture. No thread of the node half runs
meanwhile, so no thread can answer for it either. Over a slow pvserver those
calls take seconds, and several in a row held the loop for 15 to 25 s. A
viewer's link needs a heartbeat answered within seconds, so the node closed
the link of a page that was still there, and its view never drew.

This child owns the ports the pages and the front reach. It never imports
ParaView, so its loop is always free: it answers each page's heartbeat and passes
every request and message on to the view's own port on the node half, whose
link to it needs no heartbeat (the child is on the same machine, and a child
that ends closes its sockets). What the node half sends while it is held waits
here, and goes out once the call returns.

The node half asks for a port on standard input, one JSON line per view, and
the child answers on standard output. It ends when the node half closes its
input, which the node half's end does too.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

#: Seconds the node half waits for the child to start and give a port.
ANSWER = 30.0
#: Headers that belong to one hop, not to the request passed on.
HOP = frozenset(
    {
        "connection",
        "content-length",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)


def heart_beat() -> int:
    """The heartbeat a viewer's link would have had on the node half itself."""
    try:
        return int(os.environ.get("TRAME_WS_HEART_BEAT") or 30)
    except ValueError:
        return 30


class Porter:
    """The node half's end of the child: asks it for the port of each view."""

    def __init__(self, child: subprocess.Popen[bytes]) -> None:
        self.child = child
        self._answers: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    @classmethod
    def start(cls, site: Path | None) -> Porter | None:
        """Start the child, or say why not and leave each view on its own port.

        It runs on this interpreter (pvpython's ``sys.executable`` on Windows,
        macOS and Linux alike), never a plain Python beside it as the watchdog
        may: it loads the aiohttp built for this Python.
        """
        command = [sys.executable, str(Path(__file__).resolve())]
        command += ["--heart-beat", str(heart_beat())]
        if site is not None:
            command += ["--site", str(site)]
        try:
            child = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, ValueError) as exc:
            print(f"the viewers' port keeper did not start: {exc}", flush=True)
            return None
        return cls(child)

    def _read(self) -> None:
        assert self.child.stdout is not None
        for raw in self.child.stdout:
            try:
                answer = json.loads(raw)
            except ValueError:
                continue
            with self._lock:
                future = self._answers.pop(int(answer.get("to", 0)), None)
                loop = self._loop
            if future is not None and loop is not None:
                loop.call_soon_threadsafe(_settle, future, answer)
        with self._lock:
            waiting, self._answers = self._answers, {}
            loop = self._loop
        for future in waiting.values():
            if loop is not None:
                loop.call_soon_threadsafe(_settle, future, {"error": "it ended"})

    async def front(self, to: int, wanted: int = 0) -> int:
        """The port viewers reach the view on ``to`` by: ``wanted`` when it is free.

        When the child cannot give one, the view's own port, with the reason.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        with self._lock:
            self._loop = loop
            self._answers[int(to)] = future
        line = json.dumps({"to": int(to), "port": int(wanted or 0)}) + "\n"
        try:
            if self.child.poll() is not None:
                raise OSError(f"ended with code {self.child.returncode}")
            assert self.child.stdin is not None
            self.child.stdin.write(line.encode())
            self.child.stdin.flush()
            answer = await asyncio.wait_for(future, ANSWER)
        except (OSError, ValueError, asyncio.TimeoutError) as exc:
            answer = {"error": f"{type(exc).__name__}: {exc}"}
        if answer.get("port"):
            return int(answer["port"])
        print(
            f"the view on port {to} is reached directly, without a heartbeat kept "
            f"while ParaView works: the port keeper {answer.get('error')}",
            flush=True,
        )
        return int(to)


def _settle(future: asyncio.Future[dict[str, Any]], answer: dict[str, Any]) -> None:
    if not future.done():
        future.set_result(answer)


# -- the child ------------------------------------------------------------------
def _bind(wanted: int) -> socket.socket:
    for port in (wanted, 0) if wanted else (0,):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform == "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            sock.close()
            if port == 0:
                raise
            continue
        sock.listen(128)
        sock.setblocking(False)
        return sock
    raise OSError("no port")


def _passed(headers: Any) -> Any:
    from multidict import CIMultiDict

    return CIMultiDict(
        (k, v)
        for k, v in headers.items()
        if k.lower() not in HOP and not k.lower().startswith("sec-websocket")
    )


async def _serve(to: int, sock: socket.socket, beat: int | None, client: Any) -> Any:
    import aiohttp
    from aiohttp import web
    from yarl import URL

    base = f"http://127.0.0.1:{to}"

    async def link(request: Any) -> Any:
        target = URL(base + request.raw_path, encoded=True)
        protocols = [
            p.strip()
            for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
            if p.strip()
        ]
        try:
            upstream = await client.ws_connect(
                target,
                headers=_passed(request.headers),
                protocols=protocols,
                heartbeat=None,
                autoping=True,
                max_msg_size=0,
                compress=0,
            )
        except aiohttp.WSServerHandshakeError as exc:
            return web.Response(status=exc.status, text=exc.message or "refused")
        except aiohttp.ClientError as exc:
            return web.Response(status=502, text=f"the view did not answer: {exc}")
        page = web.WebSocketResponse(
            heartbeat=beat,
            max_msg_size=0,
            protocols=[upstream.protocol] if upstream.protocol else (),
        )
        try:
            await page.prepare(request)
        except Exception:
            await upstream.close()
            raise

        async def carry(source: Any, sink: Any) -> None:
            async for message in source:
                if message.type == aiohttp.WSMsgType.TEXT:
                    await sink.send_str(message.data)
                elif message.type == aiohttp.WSMsgType.BINARY:
                    await sink.send_bytes(message.data)
                else:
                    break

        both = {
            asyncio.ensure_future(carry(page, upstream)),
            asyncio.ensure_future(carry(upstream, page)),
        }
        try:
            await asyncio.wait(both, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in both:
                task.cancel()
            await upstream.close()
            await page.close()
        return page

    async def handle(request: Any) -> Any:
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return await link(request)
        body = await request.read()
        try:
            async with client.request(
                request.method,
                URL(base + request.raw_path, encoded=True),
                headers=_passed(request.headers),
                data=body or None,
                allow_redirects=False,
            ) as answer:
                payload = await answer.read()
                return web.Response(
                    status=answer.status,
                    reason=answer.reason,
                    headers=_passed(answer.headers),
                    body=payload,
                )
        except aiohttp.ClientError as exc:
            return web.Response(status=502, text=f"the view did not answer: {exc}")

    app = web.Application(client_max_size=0)
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app, handle_signals=False, access_log=None)
    await runner.setup()
    await web.SockSite(runner, sock).start()
    return runner


async def _keep(beat: int | None) -> None:
    import aiohttp

    loop = asyncio.get_running_loop()
    lines: asyncio.Queue[bytes] = asyncio.Queue()

    def read() -> None:
        # pvpython replaces sys.stdin, so the requests are read from the descriptor.
        with open(0, "rb", closefd=False) as given:
            for raw in given:
                loop.call_soon_threadsafe(lines.put_nowait, raw)
        loop.call_soon_threadsafe(lines.put_nowait, b"")

    threading.Thread(target=read, daemon=True).start()
    client = aiohttp.ClientSession(
        auto_decompress=False,
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
    )
    runners = []
    try:
        while True:
            raw = await lines.get()
            if not raw:
                return  # the node half ended
            answer: dict[str, Any] = {"to": 0}
            try:
                asked = json.loads(raw)
                answer["to"] = to = int(asked["to"])
                sock = _bind(int(asked.get("port") or 0))
                runners.append(await _serve(to, sock, beat, client))
                answer["port"] = sock.getsockname()[1]
            except Exception as exc:  # noqa: BLE001 - said to the node half
                answer["error"] = f"gave no port: {type(exc).__name__}: {exc}"
            os.write(1, (json.dumps(answer) + "\n").encode())
    finally:
        for runner in runners:
            await runner.cleanup()
        await client.close()


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="clio-paraview-porter")
    parser.add_argument("--heart-beat", type=int, default=30)
    parser.add_argument("--site", type=Path, default=None)
    args = parser.parse_args(argv)
    # pvpython holds print output back; the node half's log is on descriptor 2.
    try:
        sys.stdout = open(2, "w", buffering=1, closefd=False)  # noqa: SIM115
    except OSError:
        pass
    if args.site is not None and args.site.is_dir():
        # ParaView's own packages (aiohttp) stay first on the path, as on the node.
        sys.path.append(str(args.site))
    beat = args.heart_beat if args.heart_beat >= 1 else None
    asyncio.run(_keep(beat))


if __name__ == "__main__":
    main()
