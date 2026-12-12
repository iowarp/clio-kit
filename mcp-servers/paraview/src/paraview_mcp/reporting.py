"""What the attacher says about its node half without waiting on it: whether it
runs, is busy, is being started again or went, and where it is attached."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from . import client
from .errors import ParaViewError
from .link import Link, LinkError
from .preparing import NodePreparing
from .starting import gone_error

#: Why a node half went that has it started again with its scenes.
_RELAUNCHED = ("node_lost", "pvserver_lost")

#: How often a call waiting on another that holds ParaView says so.
_HOLD_TELL = 2.0


class NodeReporting(NodePreparing):
    """Mixed into the attacher: its status and description, and how a call waits
    behind another that holds ParaView."""

    link: Link | None
    lock: threading.RLock
    had_link: bool
    ended: ParaViewError | None
    reopen: dict[str, str]
    relaunch: dict[str, Any] | None

    # Provided by the attacher.
    _relaunchable: Callable[[], bool]
    _kick: Callable[..., dict[str, Any]]

    def status(self, scene: str | None = None) -> dict[str, Any]:
        """Whether the linked node half runs, without waiting on it.

        For a live view that cannot reach ParaView: ``running`` (it answers),
        ``busy`` (it holds its loop, or a start or check is under way),
        ``relaunching`` (it went while its pvserver runs, and is being started
        again), ``lost`` (it went, with why) or ``closed`` (no node half was
        linked). A ``scene`` whose view did not come back as it was is ``lost``
        with what to do.
        """
        relaunch = self.relaunch
        if relaunch is not None:
            return self._relaunching(relaunch)
        if not self.lock.acquire(blocking=False):
            return {"state": "busy", "text": "ParaView is starting or busy."}
        try:
            link = self.link
            if link is None:
                if self.ended is not None:
                    return _lost(self.ended)
                if self.had_link:
                    return {
                        "state": "lost",
                        "code": "node_lost",
                        "text": "ParaView's node half went and was not started again "
                        "(its pvserver has likely ended with its job). The scenes are "
                        "saved: open_view on a running pvserver opens them again.",
                        "reason": {"kind": "node_stopped"},
                    }
                return {"state": "closed", "text": "No ParaView node half is open."}
            try:
                health = link.client.health()
                if health.get("lost"):
                    gone = gone_error(
                        json.dumps({"reason": health["lost"]}),
                        "",
                        link.transport.where,
                        self.scene,
                    )
                    if self._relaunchable():
                        return self._relaunching(self._kick(gone.message, rejoin=True))
                    return _lost(gone)
                if scene and scene in self.reopen:
                    return {
                        "state": "lost",
                        "code": "view_moved",
                        "text": self.reopen[scene],
                        "reason": {"kind": "view_moved"},
                    }
                return {"state": "running", "text": "ParaView answers."}
            except LinkError as exc:
                if exc.busy:
                    return {
                        "state": "busy",
                        "text": "ParaView is busy with a long step, such as a "
                        "render or a measurement.",
                    }
            if link.transport.alive():
                try:
                    gone = self._gone(link.transport, link.folder, link.slot)
                except ParaViewError as exc:
                    gone = exc
            else:
                gone = gone_error("", "", link.transport.where, self.scene)
            if gone.code in _RELAUNCHED and self._relaunchable():
                rejoin = gone.code == "pvserver_lost"
                return self._relaunching(self._kick(gone.message, rejoin=rejoin))
            return _lost(gone)
        finally:
            self.lock.release()

    def _hold(
        self,
        stop: threading.Event | None,
        progress: Callable[[str], None] | None,
    ) -> None:
        """Take the lock for a call once no relaunch runs, saying while it waits.

        A start, a join again with the scenes or a long step holds ParaView for as
        long as it lasts; a call behind it waits as long (a join again that gets
        through serves the call too), but never silently: each wait is told to
        ``progress``, and ``stop`` (or the attacher's cancel) ends it.
        """
        began = time.monotonic()
        while True:
            if self.relaunch is None:
                if self.lock.acquire(timeout=_HOLD_TELL):
                    if self.relaunch is None:
                        return
                    self.lock.release()
            else:
                self.cancel.wait(_HOLD_TELL)
            if self.cancel.is_set() or (stop is not None and stop.is_set()):
                raise ParaViewError(
                    "cancelled",
                    "The call was cancelled while it waited for ParaView; nothing "
                    "was done.",
                )
            tell = progress or self.progress
            if tell is None:
                continue
            waited = f"Waiting {time.monotonic() - began:.0f} s for ParaView: "
            relaunch = self.relaunch
            if relaunch is not None:
                tell(waited + self._relaunching(relaunch)["text"])
            else:
                tell(
                    waited + "another call holds it (a start, a join or a long "
                    "step) and this one goes on once it lets go."
                )

    def describe(self) -> dict[str, Any]:
        target = self.settings.target
        link = self.link
        out: dict[str, Any] = {
            "where": (
                f"on the ParaView server at {self.settings.pvserver}, through "
                f"a client {target.describe()}"
                if self.settings.pvserver
                else target.describe()
            ),
            "address": target.address,
            "via": target.via,
            "prepare": target.prepare,
            "pvserver": self.settings.pvserver,
            "attached": link is not None,
        }
        if self.settings.version:
            out["paraview_version"] = self.settings.version
            fetched = client.installed_of(self.settings.version)
            out["paraview_client"] = fetched[1] if fetched else None
        if link is not None:
            out.update(
                folder=link.folder,
                pvpython=link.pvpython,
                paraview=link.paraview,
                node_pid=link.node.get("pid"),
                pvserver_session=link.node.get("session"),
                environment_built_from=link.built_from,
                built_this_attach=link.built_now,
                code_copied_this_attach=link.uploaded_now,
                attach_seconds=link.timings,
            )
        return out

    def _relaunching(self, relaunch: dict[str, Any]) -> dict[str, Any]:
        tries = int(relaunch.get("tries") or 0)
        if relaunch.get("waiting_link"):
            next_s = relaunch.get("next_s")
            text = (
                "ParaView is waiting for the link to its pvserver: the pvserver's "
                "address still takes connections, but nothing answers behind it. It "
                "joins again on its own, with the same scenes, until the link is back "
                "or the address closes (the serve ended)"
                + (f" (try {tries}" if tries else "")
                + (f", next in {next_s:g} s" if tries and next_s else "")
                + (")" if tries else "")
                + "."
            )
        else:
            next_s = relaunch.get("next_s")
            text = (
                (
                    "ParaView's connection to its pvserver closed, so it is joining the "
                    "pvserver again with the same scenes"
                    if relaunch.get("rejoin")
                    else "ParaView's node half stopped while its pvserver still runs, so "
                    "it is being started again with the same scenes"
                )
                + (f" (try {tries}" if tries else "")
                + (f", next in {next_s:g} s" if tries and next_s else "")
                + (")" if tries else "")
                + "."
            )
        if relaunch.get("last"):
            text += f" Last: {relaunch['last']}"
        # The person sees what is under way and the try, not the agent's detail.
        kind = (
            "waiting_link"
            if relaunch.get("waiting_link")
            else "rejoining"
            if relaunch.get("rejoin")
            else "restarting"
        )
        return {
            "state": "relaunching",
            "tries": tries,
            "since": relaunch.get("since"),
            "text": text,
            "reason": {"kind": kind, "tries": tries},
        }


def _lost(exc: ParaViewError) -> dict[str, Any]:
    """The status of a view that ended with ``exc``: its message for the agent, and
    its reason for the person (a plain end when it gave none)."""
    return {
        "state": "lost",
        "code": exc.code,
        "text": exc.message,
        "reason": exc.reason or {"kind": "stopped"},
    }
