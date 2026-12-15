"""The front's hold on its one engine: start it here, or attach to a running one."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import config, engine_env
from .engine_env import EnvironmentError_, Progress

#: How long a started engine may take to answer before the start is called failed.
START_SECONDS = 180


def _loopback_address(text: str) -> str:
    """Return ``host:port`` for a loopback address, or refuse it typed."""
    cleaned = text.strip()
    for prefix in ("http://", "https://"):
        cleaned = cleaned.removeprefix(prefix)
    cleaned = cleaned.split("/", 1)[0]
    host, _, port = cleaned.rpartition(":")
    if host not in ("127.0.0.1", "localhost") or not port.isdigit() or not 0 < int(port) < 65536:
        raise EngineError(
            "endpoint_not_loopback",
            f"{text!r} is not an address on this machine's loopback. engine_address is "
            "127.0.0.1:PORT, the port a forward to the engine listens on here.",
        )
    return f"127.0.0.1:{int(port)}"


class EngineError(Exception):
    """A refusal with a code, shown to the caller as it is."""

    def __init__(self, code: str, text: str) -> None:
        super().__init__(text)
        self.code = code
        self.text = text


class Engine:
    """One engine and one scene for the life of this server."""

    def __init__(self) -> None:
        self.process: subprocess.Popen[bytes] | None = None
        self.port: int | None = None
        self.token: str | None = None
        #: "this machine" for an engine started here, else what the endpoint said.
        self.where = ""
        self.attached = False
        self.folder: Path | None = None
        self.seconds_to_ready: float | None = None
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def running(self) -> bool:
        if self.attached:
            return self.port is not None
        return self.process is not None and self.process.poll() is None

    def ensure(self, progress: Progress | None = None) -> None:
        """Have an engine: the first that applies of attach to the one an endpoint
        record names, or start one on this machine. A started engine that has
        gone is reported once (engine_gone); the call after starts a new one."""
        with self._lock:
            if self.running():
                return
            if self.process is not None:
                code = self.process.returncode
                self.process = None
                self.port = None
                raise EngineError("engine_gone", _gone_text(code))
            if self._attach():
                return
            self._start(progress)

    def attach_to(self, named: str, address: str | None = None) -> None:
        """Attach through the endpoint record a caller named.

        ``address`` is the engine's address on this machine as the forward reports it
        now, for a forward that moved to another port after the record was written. It
        is kept beside the record; a new record without one drops it.

        The record holds the engine's secret, so it is taken into this server's
        own folder (mode 0600) and the named file is removed: the secret is then
        in one place only. The attachment is kept until another record replaces
        it: naming the same path again, or this server's copy, keeps it, also
        after this server restarts. An engine this server started is stopped
        first (it saves its scene): a server has one engine.
        """
        if address is not None:
            address = _loopback_address(address)
        with self._lock:
            kept = config.attached_record()
            source = Path(named).expanduser()
            arrives = source.is_file() and source.resolve() != kept.resolve()
            moved = address is not None and address != config.attached_address()
            if not arrives:
                same_file = kept.is_file() and source.resolve() == kept.resolve()
                if not (same_file or (kept.is_file() and named == config.attached_name())):
                    raise EngineError(
                        "endpoint_missing",
                        f"There is no engine endpoint record at {named}. An engine served on "
                        "a site writes slicer3d-endpoint.json in its state folder there: "
                        "download that file to this path, then call again.",
                    )
                if self.attached and self.port is not None and not moved:
                    return
            else:
                try:
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    data = source.read_bytes()
                    partial = kept.with_name(kept.name + ".part")
                    with open(
                        os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb"
                    ) as out:
                        out.write(data)
                    os.replace(partial, kept)
                    kept.with_name("named.txt").write_text(named, encoding="utf-8")
                except OSError as exc:
                    raise EngineError(
                        "state_not_writable",
                        f"The endpoint record {named} could not be taken into this server's "
                        f"folder {kept.parent} ({exc}).",
                    ) from exc
                with contextlib.suppress(OSError):
                    source.unlink()
            note = kept.with_name("address.txt")
            try:
                if address is not None:
                    note.write_text(address, encoding="utf-8")
                elif arrives:
                    note.unlink(missing_ok=True)
            except OSError as exc:
                raise EngineError(
                    "state_not_writable",
                    f"The engine's address could not be kept in {kept.parent} ({exc}).",
                ) from exc
            if self.process is not None and self.process.poll() is None:
                self.close()
            self.process = None
            self.attached = False
            self.port = self.token = None
            self._attach()

    def detach(self) -> str:
        """Forget the engine a caller named, and say where it was. The next call starts
        an engine on this machine."""
        with self._lock:
            was = self.where
            for path in (
                config.attached_record(),
                config.attached_record().with_name("named.txt"),
                config.attached_record().with_name("address.txt"),
            ):
                with contextlib.suppress(OSError):
                    path.unlink()
            self.attached = False
            self.port = self.token = None
            self.where = ""
            return was

    def _attach(self) -> bool:
        # A record a caller named is kept until another replaces it; else the server's own.
        record = config.attached_record()
        given = config.attached_address() if record.is_file() else None
        if not record.is_file():
            record = config.endpoint_file()
        if not record.is_file():
            return False
        try:
            found = json.loads(record.read_text("utf-8"))
            if given:
                # The forward's current address, which outranks the one written at start.
                found["address"] = given
            host, _, port = str(found["address"]).rpartition(":")
            token = str(found["token"])
            number = int(port)
        except (OSError, ValueError, KeyError) as exc:
            raise EngineError(
                "endpoint_unreadable",
                f"The engine endpoint record {record} could not be read ({exc}). "
                'It holds {"address": "127.0.0.1:PORT", "token": "..."}.',
            ) from exc
        if host not in ("127.0.0.1", "localhost"):
            raise EngineError(
                "endpoint_not_loopback",
                f"The engine endpoint {found['address']} is not on this machine's "
                "loopback. A remote engine is reached through a forwarded port.",
            )
        self.port, self.token = number, token
        try:
            self._get("/clio/health", timeout=10)
        except EngineError as exc:
            self.port = self.token = None
            raise EngineError(
                "endpoint_not_answering",
                f"The engine endpoint {found['address']} named in {record} does not "
                f"answer ({exc.text}). Check that its service is still running and its "
                "port is still forwarded to this machine. A forward that was started "
                "again may listen on another port: read the port's current address on "
                "this machine from what forwards it and pass it as engine_address, "
                "with the same engine. A service that was started again has a new "
                "endpoint record: download it and name it as engine. To run the engine "
                "on this machine, remove the record.",
            ) from exc
        self.attached = True
        self.where = str(found.get("where") or f"a running engine at {found['address']}")
        return True

    def _start(self, progress: Progress | None) -> None:
        try:
            env_folder = engine_env.ensure(progress)
        except EnvironmentError_ as exc:
            raise EngineError(exc.code, exc.text) from exc
        run = config.state_folder() / "run" / f"{os.getpid()}-{int(time.time())}"
        try:
            run.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise EngineError(
                "state_not_writable",
                f"This server cannot write its state folder {config.state_folder()} ({exc}). "
                "Set SLICER3D_STATE_DIR to a folder it may write; a host that confines "
                "it grants CLIO_KIT_CACHE_DIR, which is used when that is set.",
            ) from exc
        record = run / "engine.json"
        token = secrets.token_urlsafe(32)
        environment = {k: v for k, v in os.environ.items() if k != "DISPLAY"}
        main = Path(__file__).with_name("engine") / "main.py"
        started = time.time()
        with (
            open(run / "engine.out", "wb") as out,
            open(run / "engine.err", "wb") as err,
        ):
            process = subprocess.Popen(
                [
                    str(engine_env.python_in(env_folder)),
                    str(main),
                    "--record",
                    str(record),
                    "--scene-dir",
                    str(run / "scene"),
                    "--follow-stdin",
                ],
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=err,
                env=environment,
                **_detached(),
            )
        assert process.stdin is not None
        # The pipe stays open: when this server ends, however it ends, the engine
        # sees it close, saves its scene and stops.
        process.stdin.write((token + "\n").encode())
        process.stdin.flush()
        if progress:
            progress(0, 0, "Starting 3D Slicer's core.")
        while not record.exists():
            if process.poll() is not None:
                tail = (run / "engine.err").read_text("utf-8", "replace")[-600:]
                raise EngineError(
                    "engine_start_failed",
                    f"3D Slicer's core stopped while starting (exit {process.returncode}). "
                    f"Its log is {run / 'engine.err'}. Its end:\n{tail}",
                )
            if time.time() - started > START_SECONDS:
                process.kill()
                raise EngineError(
                    "engine_start_failed",
                    f"3D Slicer's core did not answer in {START_SECONDS} s. "
                    f"Its log is {run / 'engine.err'}.",
                )
            time.sleep(0.05)
        self.port = int(json.loads(record.read_text("utf-8"))["port"])
        self.token = token
        self.process = process
        self.folder = run
        self.where = "this machine"
        self.seconds_to_ready = round(time.time() - started, 2)

    def close(self) -> None:
        """End an engine this server started; it saves its scene on the way out."""
        process = self.process
        if process is None or process.poll() is not None:
            return
        with contextlib.suppress(OSError):
            process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()

    # -- requests ----------------------------------------------------------

    def _request(
        self,
        path: str,
        body: dict[str, Any] | None,
        timeout: float | None,
        tell: bool = True,
    ) -> Any:
        """One request. ``tell`` false is the view's own polling: it learns the
        engine has gone without using up the one report the next tool call gets."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with _LOOPBACK.open(request, timeout=timeout) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if self.process is not None and self.process.poll() is not None:
                code = self.process.returncode
                if tell:
                    self.process = None
                    self.port = None
                raise EngineError("engine_gone", _gone_text(code)) from exc
            if self.attached and tell:
                self.attached = False
                self.port = None
                raise EngineError(
                    "engine_gone",
                    f"The engine this server was attached to ({self.where}) no longer "
                    "answers. The next call attaches again or starts one here.",
                ) from exc
            raise EngineError("engine_unreachable", f"The engine did not answer: {exc}") from exc

    def _get(self, path: str, timeout: float | None = 60) -> Any:
        return self._request(path, None, timeout)

    def command(self, op: str, **arguments: Any) -> dict[str, Any]:
        """One operation on the scene. No time limit: a script may run long."""
        self.ensure()
        answer = self._request("/clio/command", {"op": op, **arguments}, None)
        if not answer.get("ok"):
            raise EngineError(str(answer.get("code") or "engine_error"), str(answer.get("error")))
        return dict(answer)

    def revision(self, since: int, wait: float) -> dict[str, Any]:
        """The scene's status once its revision passes ``since``, or after ``wait``."""
        path = f"/clio/revision?since={since}&wait={wait}"
        return dict(self._request(path, None, wait + 30, tell=False))


#: The engine is on this machine's loopback: a proxy named in the environment
#: (a host that confines the server sets one) must not be asked for it.
_LOOPBACK = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _detached() -> dict[str, Any]:
    """Keep the engine out of this server's terminal signals and console."""
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        return {"creationflags": flags}
    return {"start_new_session": True}


def _gone_text(code: int | None) -> str:
    killed = code in (-9, 137)
    return (
        f"3D Slicer's core stopped (exit {code}). "
        + ("It was killed, which usually means the machine ran out of memory. " if killed else "")
        + "The next call starts a new one; open the view again to load the last "
        "saved scene. Changes since the last save are lost."
    )
