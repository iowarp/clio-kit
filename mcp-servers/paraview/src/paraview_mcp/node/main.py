"""Start the node half: one loopback port, one token, detached from the link.

Run by the front as::

    pvpython --dr --force-offscreen-rendering <folder>/code/run_node.py --root <folder>

It writes ``<folder>/node.json`` (mode 0600) with its pid, port and token once
the port is listening, keeps its scene when the link drops, and shuts down
after ``--idle-seconds`` with no link, writing the scene manifest first.
``--name`` picks another record and lock name, for a second node half in a
network namespace that cannot reach the first one. Each start removes the
``node-<ns>`` slots of node halves that have gone.

A front that cannot signal it, such as one confined in another sandbox, asks it
to stop by writing ``<name>.stop`` in the folder; it then saves its scene and
lets go of its lock.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import socket
import sys
import time
from pathlib import Path
from typing import Any


def _pvserver_listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


#: Said after a failed join while the address still takes connections; the front
#: reads it (``starting.LINK_WAITING``).
LINK_WAITING = (
    "the address still takes connections but nothing answers behind it, "
    "so ParaView is waiting for the link to the pvserver"
)


def _takes_connections(host: str, port: int) -> bool:
    """Whether ``host:port`` accepts a connection. Asked only after a join failed,
    so no pvserver client is taken from a join."""
    try:
        with socket.create_connection((host, port), timeout=5):
            return True
    except OSError:
        return False


def write_private(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` as JSON readable only by this user."""
    temporary = path.with_suffix(".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(payload, handle)
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def network_namespace() -> str:
    """This process's network namespace id on Linux, else empty."""
    try:
        link = os.readlink("/proc/self/ns/net")
    except OSError:
        return ""
    return "".join(ch for ch in link if ch.isdigit())


def _app_container() -> str:
    """This process's AppContainer SID on Windows, else empty.

    A host may start each server it launches in a new AppContainer. Its loopback
    is its own: a connection to a port another AppContainer listens on is dropped.
    """
    if sys.platform != "win32":
        return ""
    import ctypes
    from ctypes import wintypes

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    advapi.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.LPWSTR),
    ]
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    token_query, is_app_container, app_container_sid = 0x0008, 29, 31
    token = wintypes.HANDLE()
    if not advapi.OpenProcessToken(
        kernel.GetCurrentProcess(), token_query, ctypes.byref(token)
    ):
        return ""
    try:
        flag, size = wintypes.DWORD(), wintypes.DWORD()
        if not advapi.GetTokenInformation(
            token, is_app_container, ctypes.byref(flag), 4, ctypes.byref(size)
        ):
            return ""
        if not flag.value:
            return ""
        advapi.GetTokenInformation(
            token, app_container_sid, None, 0, ctypes.byref(size)
        )
        buffer = ctypes.create_string_buffer(max(size.value, 16))
        if not advapi.GetTokenInformation(
            token, app_container_sid, buffer, size.value, ctypes.byref(size)
        ):
            return ""
        # TOKEN_APPCONTAINER_INFORMATION holds one pointer: the SID.
        sid = ctypes.c_void_p.from_buffer(buffer).value
        text = wintypes.LPWSTR()
        if not sid or not advapi.ConvertSidToStringSidW(sid, ctypes.byref(text)):
            return ""
        try:
            return str(text.value or "")
        finally:
            kernel.LocalFree(text)
    finally:
        kernel.CloseHandle(token)


def fence() -> str:
    """What bounds this process's loopback: ``net:<id>`` for a Linux network
    namespace, ``ac:<SID>`` for a Windows AppContainer, else empty, as on macOS,
    where every process shares the host's loopback.

    A node half is shared only by fronts behind the same fence: one behind
    another cannot reach its port.
    """
    net = network_namespace()
    if net:
        return f"net:{net}"
    try:
        sid = _app_container()
    except (OSError, AttributeError, ValueError):
        return ""
    return f"ac:{sid}" if sid else ""


def _try_lock(handle: Any) -> bool:
    """Take ``handle``'s lock without waiting; False when another process holds it."""
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _lock(root: Path, name: str = "node") -> Any:
    handle = open(root / f"{name}.lock", "a")  # noqa: SIM115 - held for the process life
    if not _try_lock(handle):
        print("another node half is running in this folder", flush=True)
        sys.exit(3)
    return handle


def prune_slots(root: Path, own: str, min_age: float = 60.0) -> list[str]:
    """Remove ``<base>-<ns>`` slots whose node half has gone, so they do not pile up.

    A slot is gone when nobody holds its lock. Slots touched in the last
    ``min_age`` seconds are left alone, since their node may still be starting.
    A pvserver's own slot (``node-pv<hash>``) is kept: its log and lost note say
    why its node half went.
    """
    import re

    removed = []
    for lock_path in sorted(root.glob("node-*.lock")):
        name = lock_path.stem
        if name == own or not re.search(r"-(\d+|w\d+)$", name):
            continue
        try:
            if time.time() - lock_path.stat().st_mtime < min_age:
                continue
            handle = open(lock_path, "a")  # noqa: SIM115 - closed below
        except OSError:
            continue
        if not _try_lock(handle):
            handle.close()
            continue
        # A held lock blocks removing its file on Windows; let it go first.
        handle.close()
        for suffix in (".json", ".log", ".prev.log", ".lost.json", ".stop", ".lock"):
            try:
                (root / f"{name}{suffix}").unlink()
            except OSError:
                pass
        removed.append(name)
    return removed


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="clio-paraview-node")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--name", default="node")
    parser.add_argument("--idle-seconds", type=float, default=1800.0)
    parser.add_argument("--threshold-mb", type=float, default=None)
    parser.add_argument("--pvserver-port", type=int, default=11111)
    parser.add_argument(
        "--pvserver",
        default="",
        help="host:port of a pvserver to join; the data is read on its machine",
    )
    parser.add_argument(
        "--join-once",
        action="store_true",
        help="try the pvserver once rather than retrying a refusal for 60 s",
    )
    parser.add_argument("--code-hash", default="")
    parser.add_argument("--growth-interval", type=float, default=2.0)
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="the port to listen on when it is free (a node half started again "
        "keeps the one it had); 0 picks any",
    )
    return parser.parse_args(argv)


#: Where a front starting a gone node half again passes the token it had, so the
#: views a host already serves keep their access. Never on the command line.
TOKEN_ENV = "CLIO_PARAVIEW_NODE_TOKEN"


def node_token() -> str:
    """The token handed over in the environment, else a new one."""
    given = os.environ.pop(TOKEN_ENV, "").strip()
    if 32 <= len(given) <= 256 and all(ch.isalnum() or ch in "-_" for ch in given):
        return given
    return secrets.token_urlsafe(32)


def write_through() -> None:
    """Send ``print`` straight to the log, a line at a time.

    Some pvpython builds (ParaView 5.13) hold Python's output until a normal exit,
    ignoring flush, so a node half that ends with ``os._exit`` would leave an empty
    log and a hung start would show nothing of what it waits for.
    """
    for fd, name in ((1, "stdout"), (2, "stderr")):
        try:
            stream = open(  # noqa: SIM115 - lives as long as the process
                fd, "w", buffering=1, encoding="utf-8", errors="replace", closefd=False
            )
        except OSError:
            continue
        setattr(sys, name, stream)


def plain_text() -> str:
    """Draw every title and label as written, with FreeType.

    By default VTK hands any text with a ``|`` or a ``$...$`` to matplotlib, which
    reads each ``|`` as a table column border: 'Native |E| (V/m)' came out as
    'Native E (V/m)' in another font, and where matplotlib's parser could not
    start, each render logged "MaskParser is not initialized!" before falling back.
    The node half draws its views' text (scalar bars, annotations) in every mode.
    """
    try:
        from vtkmodules.vtkRenderingCore import vtkTextRenderer

        renderer = vtkTextRenderer.GetInstance()
        if renderer is None:
            return "no text renderer"
        renderer.SetDefaultBackend(vtkTextRenderer.FreeType)
    except Exception as exc:  # noqa: BLE001 - the views still draw, as VTK picks
        return f"left to VTK: {type(exc).__name__}: {exc}"
    return "as written (FreeType)"


def main(argv: list[str] | None = None) -> None:
    write_through()
    args = parse(argv)
    root: Path = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        os.chmod(root, 0o700)
    lock = _lock(root, args.name)
    stop_path = root / f"{args.name}.stop"
    # A request left for a node half that had already gone is not for this one.
    stop_path.unlink(missing_ok=True)
    pruned = prune_slots(root, args.name)
    if pruned:
        print(f"removed slots of node halves that have gone: {pruned}", flush=True)
    site = root / "site"
    if site.is_dir():
        # ParaView's own packages (wslink, aiohttp) stay first on the path.
        sys.path.append(str(site))
        from . import vtkjs_patch

        # Logged every start, so a bundle a fix does not fit is visible, not silent.
        print(f"vtk.js fixes: {vtkjs_patch.apply(site)}", flush=True)
    from .porter import Porter

    porter = Porter.start(site if site.is_dir() else None)
    if porter is not None:
        # The porter keeps the viewers' heartbeats; the views' links to it need
        # none, and a loop ParaView holds could not answer one in time.
        os.environ["TRAME_WS_HEART_BEAT"] = "0"

    from paraview import simple

    print(f"text: {plain_text()}", flush=True)

    from . import liveness

    session = None
    if args.pvserver:
        host, _, port = args.pvserver.rpartition(":")
        # Said first, so a join that hangs shows what it is waiting for.
        print(f"joining pvserver at {args.pvserver}", flush=True)
        # A pvserver serves one client, so it is joined without a probe first.
        # ParaView retries a refused join for 60 s. That window lets a join again
        # see a rebuilt forward come back; a first join to an address nothing
        # listens on (a saved one whose forward moved) fails at once instead.
        try:
            joined = simple.Connect(
                host or "localhost", int(port), timeout=0 if args.join_once else 60
            )
            if (
                not joined
                and args.join_once
                and _takes_connections(host or "localhost", int(port))
            ):
                # Something actively forwards this address (e.g., a relay serve's
                # stcp/xtcp/ssh link still completing its handshake); wait for the
                # pvserver to answer instead of giving up on the first attempt.
                print(
                    f"pvserver forward at {args.pvserver} is listening; waiting for pvserver",
                    flush=True,
                )
                joined = simple.Connect(host or "localhost", int(port), timeout=60)
        except Exception as exc:  # noqa: BLE001 - reported to the front
            joined, reason = None, f"{type(exc).__name__}: {exc}"
        else:
            reason = "it did not answer, or its ParaView version is not this one"
        if not joined:
            if _takes_connections(host or "localhost", int(port)):
                # Something still forwards the address (a relay serve's link), so
                # the pvserver is not known to have ended: the front joins again.
                reason += f"; {LINK_WAITING}"
            print(f"pvserver join failed: {args.pvserver}: {reason}", flush=True)
            sys.exit(4)
        session = args.pvserver
        print(f"joined pvserver at {args.pvserver}", flush=True)
    elif _pvserver_listening(args.pvserver_port):
        simple.Connect("localhost", args.pvserver_port)
        session = f"localhost:{args.pvserver_port}"
    watched = liveness.pvserver_socket() if session else None
    if watched is not None and not liveness.watchable(watched):
        watched = None
    if watched is not None and session:
        from . import watchdog

        global _watchdog
        _watchdog = watchdog.start(watched, session, root / f"{args.name}.json")
    threshold = args.threshold_mb
    if threshold is None:
        settings = simple.GetSettingsProxy("RenderViewSettings")
        threshold = float(settings.RemoteRenderThreshold)

    from .app import NodeApp
    from .delivery import coalesce_pushes, give_way
    from .engine import Engine, RendererError
    from .held import watch_held
    from .stage import Stage

    coalesce_pushes()

    def make_engine(disk: Any = None, readers: Any = None) -> Engine:
        return Engine(
            root,
            threshold_mb=threshold,
            session=session,
            data_on_server=bool(args.pvserver),
            disk=disk,
            readers=readers,
        )

    try:
        engine = make_engine()
    except RendererError as exc:
        print(f"no usable offscreen OpenGL renderer: {exc}", flush=True)
        if porter is not None and porter.child.stdin is not None:
            try:
                porter.child.stdin.close()
            except OSError:
                pass
        if _watchdog is not None:
            _watchdog.terminate()
        lock.close()
        sys.exit(5)
    token = node_token()
    node = NodeApp(engine, token)
    give_way(node.shared)
    if watched is not None and session:
        node.watched = watched
        node.pvserver = session
    stage = Stage(
        node,
        lambda: make_engine(engine.disk, engine.readers),
        growth_interval=args.growth_interval,
    )
    stage.porter = porter
    server = node.server
    record_path = root / f"{args.name}.json"
    from .stage import usable_port

    async def publish() -> None:
        """Write the record once the port viewers and the front reach is known."""
        port = int(server.port)
        if porter is not None:
            port = await porter.front(port, usable_port(args.port) if args.port else 0)
        node.port = port
        write_private(
            record_path,
            {
                "pid": os.getpid(),
                "port": port,
                "token": token,
                "code_hash": args.code_hash,
                "session": session,
                "threshold_mb": threshold,
                "idle_seconds": args.idle_seconds,
                "net": network_namespace(),
                "fence": fence(),
                "started": time.time(),
            },
        )
        inner = "" if port == int(server.port) else f" (its view on {server.port})"
        print(f"node half listening on 127.0.0.1:{port}{inner}", flush=True)

    def ready(**_kwargs: Any) -> None:
        loop = asyncio.get_event_loop()
        loop.create_task(publish())
        loop.create_task(watch_loop())
        loop.create_task(watch_held())
        loop.create_task(node.watch_growth(args.growth_interval))
        loop.create_task(idle(stage, args.idle_seconds, record_path, lock))
        loop.create_task(watch_stop(stage, stop_path, record_path, lock))
        if watched is not None and session:
            print(f"watching the pvserver connection to {session}", flush=True)
            loop.create_task(watch_pvserver(stage, watched, session, record_path, lock))

    server.controller.on_server_ready.add(ready)
    server.start(
        host="127.0.0.1",
        port=0 if porter is not None or not args.port else usable_port(args.port),
        open_browser=False,
        show_connection_info=False,
        disable_logging=True,
        timeout=0,
        exec_mode="main",
    )


def shut_down(
    node: Any, record_path: Path, lock: Any, why: str, render: bool = True
) -> None:
    """Save every open scene, drop the record and the lock, and exit.

    Without ``render`` (the pvserver has gone) the camera is not read back: the
    manifest keeps the camera of the last commit.
    """
    from . import manifest

    engines = node.engines() if hasattr(node, "engines") else [node.engine]
    for engine in engines:
        if engine.scene is None:
            continue
        try:
            if render:
                engine.scene["camera"] = engine.read_camera()
            manifest.write(engine.root, engine.scene)
        except Exception as exc:  # noqa: BLE001 - save the others; say why
            print(f"saving {engine.scene['scene']}: {exc}", flush=True)
    print(f"{why}: shutting down", flush=True)
    if _watchdog is not None and _watchdog.poll() is None:
        # It holds a share of the pvserver socket: the pvserver sees this client go
        # only once both have let go.
        _watchdog.kill()
    try:
        record_path.unlink()
    except FileNotFoundError:
        pass
    lock.close()
    os._exit(0)


#: Seconds between looks at the pvserver connection, and how long the view is
#: given to show that it went before the node half exits.
PVSERVER_LOOK = 2.0
LOST_NOTICE = 3.0
#: Seconds the loop may be held before the log shows where (and again as often).
STALL_REPORT = 60.0

#: The child that ends a node half held up by a pvserver that has gone.
_watchdog: Any = None


async def watch_loop(every: float = 5.0, stall: float = STALL_REPORT) -> None:
    """Make a held loop show where it waits, while it waits.

    Not a limit: nothing is stopped. Python's fault handler writes every thread's
    stack to the log each ``stall`` seconds the loop goes without coming back
    here, from a thread of its own that a blocked ParaView call does not hold up.
    """
    import faulthandler

    # pvpython puts its own object in sys.stderr; the fault handler needs the
    # descriptor under it, which the log is.
    try:
        out: Any = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        out = 2
    while True:
        faulthandler.dump_traceback_later(stall, repeat=True, file=out)
        await asyncio.sleep(every)


async def watch_pvserver(
    node: Any, fd: int, pvserver: str, record_path: Path, lock: Any
) -> None:
    """Stop drawing once the pvserver closes the connection, and say so.

    Rendering after it has gone yields blank frames or aborts the process, so
    the node half tells its view, leaves ``<name>.lost.json`` for the front, and
    exits.
    """
    from . import liveness

    while True:
        await asyncio.sleep(PVSERVER_LOOK)
        if not liveness.closed(fd):
            continue
        # Plain words for the view; the endpoint stays in the log and the note.
        reason = "its server closed the connection"
        print(f"the pvserver at {pvserver} closed the connection", flush=True)
        scene = node.engine.scene
        write_private(
            record_path.with_name(record_path.stem + ".lost.json"),
            {
                "reason": reason,
                "pvserver": pvserver,
                "scene": scene["scene"] if scene else None,
                "time": time.time(),
            },
        )
        node.pvserver_lost(reason)
        await asyncio.sleep(LOST_NOTICE)
        shut_down(node, record_path, lock, reason, render=False)


async def idle(node: Any, limit: float, record_path: Path, lock: Any) -> None:
    """Shut down after ``limit`` seconds with no link, saving the scene first."""
    step = max(0.5, min(30.0, limit / 4))
    while True:
        await asyncio.sleep(step)
        if node.idle_for() >= limit:
            shut_down(node, record_path, lock, f"no link for {limit:g} s")


async def watch_stop(node: Any, stop_path: Path, record_path: Path, lock: Any) -> None:
    """Shut down when a front asks by writing ``stop_path``."""
    while True:
        await asyncio.sleep(0.5)
        if stop_path.exists():
            stop_path.unlink(missing_ok=True)
            shut_down(node, record_path, lock, "a front asked this node half to stop")


if __name__ == "__main__":
    main()
