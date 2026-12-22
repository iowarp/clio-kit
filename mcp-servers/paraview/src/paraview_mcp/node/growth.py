"""A view's background work: following a growing source."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from .held import LEDGER
from .turns import GROWTH_TICK, PAGE_HOLD, PAGE_QUIET, STAGE_BREAK, TURN_POLL, Shared

if TYPE_CHECKING:
    from .engine import Engine


class GrowthWork:
    """The follow of a view (``NodeApp``)."""

    engine: Engine
    server: Any
    shared: Shared
    name: str
    lost: str
    waiting: int
    sockets: int
    growth_busy: bool

    # -- background work ---------------------------------------------------------
    async def watch_growth(self, interval: float = 2.0) -> None:
        """Re-read growing sources; report new steps to the view."""
        spent = 0.0
        while True:
            # ParaView's calls block this loop, which also serves the view's page and
            # its link; over a slow link a check takes seconds, so the loop stays free
            # at least as long as the last check took. A view whose shared reader
            # another view just re-read moves at once.
            wait = max(interval, spent)
            waited = 0.0
            while waited < wait and not self._behind():
                await asyncio.sleep(GROWTH_TICK)
                waited += GROWTH_TICK
            await self.shared.turn()
            if self.lost:
                return
            if self.waiting or self._loading() or self.engine.opening:
                spent = 0.0
                continue
            spent = await self._grow_staged()

    async def _grow_staged(self) -> float:
        """One growth check a stage at a time (``growth_stages``). A step's disk
        look, re-read, update, colour ranges and picture took 8 to 10 s together
        over a slow link and held every view's loop that long; between stages the
        other views take their turns and commands get in, and each stage is a span
        of its own in the held-loop log. Commands on this view wait for the last
        stage. Returns the seconds of work, waits left out."""
        spent = 0.0
        self.growth_busy = True
        try:
            with self.server.state:
                stages = self.engine.growth_stages()
            try:
                while not self.lost:
                    began = time.monotonic()
                    ended = False
                    try:
                        with LEDGER.span(f"{self.name} growth"), self.server.state:
                            try:
                                next(stages)
                            except StopIteration:
                                ended = True
                    except Exception as exc:  # noqa: BLE001 - keep watching; say why
                        print(f"growth check failed: {exc}", flush=True)
                        ended = True
                    spent += self.shared.worked(began)
                    if ended:
                        break
                    if self.shared.queue:
                        await self.shared.turn()
                    else:
                        # A page's picture drawn between two stages leaves its
                        # gap before the next.
                        gap = self.shared.drawn_at - time.monotonic()
                        await asyncio.sleep(max(STAGE_BREAK, gap))
            finally:
                with self.server.state:
                    stages.close()
        finally:
            self.growth_busy = False
        return spent

    async def _after_growth(self) -> None:
        """A growth check part way through its stages finishes before this view's
        scene changes again."""
        while self.growth_busy and not self.lost:
            await asyncio.sleep(TURN_POLL)

    def _behind(self) -> bool:
        try:
            return bool(self.engine.behind())
        except Exception:  # noqa: BLE001 - a scene mid-change is looked at next tick
            return False

    def _loading(self) -> bool:
        """Whether a view's page is loading: one connected and has not drawn yet
        (PAGE_DUE at most), or one fetched a file in the last PAGE_QUIET seconds, in
        a stretch of fetches under PAGE_HOLD seconds long. Pages that reload over and
        over do not hold background work for good."""
        now = time.monotonic()
        shared = self.shared
        if shared.page_loading():
            return True
        return (
            now - shared.last_fetch < PAGE_QUIET
            and now - shared.fetch_began < PAGE_HOLD
        )
