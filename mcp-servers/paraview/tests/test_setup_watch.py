"""A setup step (a probe, the rendering check, an install) is stopped after printing
nothing for the stall window, and stops when the person cancels."""

from __future__ import annotations

import sys
import threading
import time

import pytest

from paraview_mcp.errors import ParaViewError
from paraview_mcp.transport import Watch, watched


def _python(code: str) -> list[str]:
    return [sys.executable, "-u", "-c", code]


def test_a_step_that_prints_nothing_for_the_stall_window_is_stopped() -> None:
    began = time.monotonic()
    with pytest.raises(ParaViewError) as caught:
        watched(
            _python("print('started', flush=True)\nimport time\ntime.sleep(60)"),
            Watch(stall=1.5),
            "A rendering check",
        )
    assert caught.value.code == "setup_stalled"
    assert time.monotonic() - began < 20


def test_a_cancel_stops_a_step_at_once() -> None:
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()
    began = time.monotonic()
    with pytest.raises(ParaViewError) as caught:
        watched(
            _python(
                "import time\nwhile True:\n    print('x', flush=True)\n"
                "    time.sleep(0.2)"
            ),
            Watch(stall=60, cancelled=stop.is_set),
            "A build",
        )
    assert caught.value.code == "cancelled"
    assert time.monotonic() - began < 10
