"""The image stream a remote view's pages share: its pictures drawn the newest
first, and put right for a page that has no picture yet.

trame-vtk keeps one image stream per view for all its pages: the size images are
drawn at, their quality, whether a drag is under way, and the time of the last
image sent. A page that goes without saying goodbye (the host remounted the app,
the frame was dropped mid-drag) leaves that state as it was, and the next page can
get no picture at all: a drag that never ended holds back every still image, and
an image the stream thinks it already sent is not sent again."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from .turns import STAGE_BREAK

if TYPE_CHECKING:
    from .turns import Shared

PUSH = "viewport.image.push"

#: The picture asked for that is not drawn yet, by stream and view: the stream, and
#: whether to draw it during a drag and how many stale images came before it.
_asked: dict[tuple[int, str], tuple[Any, bool, int]] = {}
_drawing: asyncio.Task[None] | None = None
_push: Any = None
_shared: Shared | None = None


def give_way(shared: Shared) -> None:
    """Draw a page's picture only once the commands that came in have started, in
    turn with background work (``Shared.picture_turn``), and note each picture so
    background work leaves the loop free after it."""
    global _shared
    _shared = shared


def coalesce_pushes() -> None:
    """Draw the pictures asked for once the loop has turned, one per view.

    A page asks for a picture when it mounts, resizes or a drag ends, the view asks
    when the app updates, and a stale image asks again; the asks come faster than a
    picture over a slow link draws (a render on the pvserver and the image back,
    seconds each). The node reads a page's messages one after another, and one
    already in is read without the loop going round, so a queue of asks drew picture
    after picture, each for a size or a camera a later one had replaced, and held
    the loop for a minute: health, commands and the follow waited behind them. An
    ask now only notes that the view wants a picture; one task draws each view's
    once commands that came in have started, the loop free between pictures, and
    background work leaves the loop free after each. Every
    ask goes through ``push_render``, which draws from the stream's current state,
    so the picture drawn is the one the latest ask wanted."""
    global _push
    from trame_vtk.modules.paraview.protocols.publish_image_delivery import (
        ParaViewWebPublishImageDelivery as Delivery,
    )

    push = Delivery.push_render
    if getattr(push, "_clio_coalesced", False):
        return
    _push = push

    def push_render(
        self: Any, v_id: Any, ignore_animation: bool = False, stale_count: int = 0
    ) -> None:
        key = (id(self), str(v_id))
        if key in _asked:
            ignore_animation = ignore_animation or _asked.pop(key)[1]
        _asked[key] = (self, ignore_animation, stale_count)
        _draw_soon()

    push_render._clio_coalesced = True  # type: ignore[attr-defined]
    push_render.__doc__ = push.__doc__
    Delivery.push_render = push_render


def _draw_soon() -> None:
    global _drawing
    if _drawing is not None and not _drawing.done():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # no loop yet: draw now, as trame would
        _draw_asked()
        return
    _drawing = loop.create_task(_draw())


async def _draw() -> None:
    while _asked:
        # The asks a page has already sent are noted first, and commands that came
        # in start, before the picture holds the loop.
        await asyncio.sleep(STAGE_BREAK)
        if _shared is None:
            _draw_one()
            continue
        # Commands that came in go first; background work and pictures then take
        # turns in the order they asked, so pictures asked back to back (a drag)
        # cannot keep the follow from its turn, nor views following a growing
        # source keep a page from its picture.
        shared = _shared
        place = await shared.picture_turn()
        began = time.monotonic()
        try:
            _draw_one()
        finally:
            shared.pictured(place, began)


def _draw_asked() -> None:
    while _asked:
        _draw_one()


def _draw_one() -> None:
    if not _asked:
        return
    key = next(iter(_asked))
    delivery, ignore_animation, stale_count = _asked.pop(key)
    try:
        _push(delivery, key[1], ignore_animation, stale_count)
    except Exception as exc:  # noqa: BLE001 - a view that went; the next ask draws
        print(
            f"a picture a page asked for was not drawn: {type(exc).__name__}: {exc}",
            flush=True,
        )


def _delivery(server: Any) -> Any:
    protocol = getattr(server, "protocol", None)
    if protocol is None:
        return None
    pair = protocol.getRPCMethod(PUSH)
    return pair[0] if pair else None


def fresh_stream(server: Any, view: Any, width: int, height: int) -> bool:
    """Size the view's stream to the asking page and clear what a page that went
    left behind, so the next push sends a full still image. True if it did."""
    delivery = _delivery(server)
    if delivery is None:
        return False
    view_id = view.GetGlobalIDAsString()
    tracking = getattr(delivery, "tracking_views", {}).get(view_id)
    if tracking is None:
        return False
    animating = getattr(delivery, "views_in_animations", None)
    if isinstance(animating, list):
        animating[:] = [v for v in animating if v != view_id]
    if width >= 10 and height >= 10:
        tracking["originalSize"] = (int(width), int(height))
    tracking["ratio"] = 1
    tracking["quality"] = 100
    tracking["mtime"] = 0
    tracking["enabled"] = True
    return True
