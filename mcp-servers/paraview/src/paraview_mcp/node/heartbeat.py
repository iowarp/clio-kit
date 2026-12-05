"""Keep a viewer's link open across a held loop.

wslink serves the page's link with aiohttp's websocket heartbeat: a ping after
trame's ``ws_heart_beat`` seconds (``TRAME_WS_HEART_BEAT``, 30) without data from the
page, and the link is closed when no pong
is read ``heartbeat / 2`` seconds (15) later. Renders, scene scripts and reads of a
large step hold the node half's loop for that long and more over a slow pvserver
link. The pong then sits unread while the deadline passes, and the deadline is
handled as soon as the loop is free, before the pong is read: aiohttp closed a live
viewer's link after each long hold. A page whose first picture was still being
rendered never drew, and the view's viewer count fell to 0.

The fix: a pong deadline handled late, because the loop was held, or with data read
but not yet counted, waits another ``heartbeat / 2`` from now instead of closing. A
peer that is really gone still misses that deadline on a free loop and is closed as
before. aiohttp's private names are checked first; a version without them is
reported, never patched blindly.
"""

from __future__ import annotations

from typing import Any

# A deadline handled this much past its time was held up by the loop, not missed by
# the peer: a free loop handles its timers within milliseconds.
LATE = 1.0
NAMES = ("_pong_response_cb", "_pong_heartbeat", "_loop", "_pong_not_received")


def apply() -> str:
    """Patch aiohttp's websocket pong deadline; say what was done."""
    try:
        import aiohttp
        from aiohttp import web_ws
    except ImportError as exc:
        return f"not applied: aiohttp is not importable ({exc})"
    response = web_ws.WebSocketResponse
    version = getattr(aiohttp, "__version__", "?")
    if getattr(response, "_clio_held_loop", False):
        return f"already applied to aiohttp {version}"
    # The ping arms the deadline: every name the patch reads is in its code.
    send = getattr(response, "_send_heartbeat", None)
    used = set(getattr(getattr(send, "__code__", None), "co_names", ()))
    missing = [name for name in NAMES if name not in used]
    if not callable(getattr(response, "_pong_not_received", None)) or missing:
        return (
            f"not applied: aiohttp {version} lacks {missing or ['_pong_not_received']}"
        )
    original = response._pong_not_received

    def _pong_not_received(self: Any) -> None:
        loop = self._loop
        handle = self._pong_response_cb
        if loop is not None and self._pong_heartbeat:
            pending = getattr(self, "_need_heartbeat_reset", False)
            late = handle is not None and loop.time() - handle.when() > LATE
            if pending or late:
                self._pong_response_cb = loop.call_at(
                    loop.time() + self._pong_heartbeat, self._pong_not_received
                )
                return
        original(self)

    response._pong_not_received = _pong_not_received
    response._clio_held_loop = True
    return f"pong deadlines past a held loop wait again (aiohttp {version})"
