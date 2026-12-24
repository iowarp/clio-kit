"""A pvserver's own node slot is kept, and frames that show nothing are counted."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from paraview_mcp import native
from paraview_mcp.errors import ParaViewError
from paraview_mcp.node import drawn
from paraview_mcp.node.engine import renderer_problem
from paraview_mcp.node.main import prune_slots
from paraview_mcp.preparing import NodePreparing
from paraview_mcp.starting import start_failure
from paraview_mcp.transport import Completed, Watch


def test_prune_keeps_a_pvservers_own_slot(tmp_path: Path) -> None:
    for name in ("node-123", "node-w9", "node-pv0a1b2c3d"):
        (tmp_path / f"{name}.lock").write_text("")
        (tmp_path / f"{name}.log").write_text("x")
        os.utime(tmp_path / f"{name}.lock", (0, 0))
    removed = prune_slots(tmp_path, "node")
    assert sorted(removed) == ["node-123", "node-w9"]
    assert (tmp_path / "node-pv0a1b2c3d.log").exists()


def test_compare_counts_differing_pixels() -> None:
    background = bytes([10, 20, 30] * 100)
    same = drawn.compare(background, background, 3)
    assert same == 0.0
    painted = bytearray(background)
    for i in range(0, 30 * 3, 3):
        painted[i] = 250
    assert drawn.compare(bytes(painted), background, 3) == pytest.approx(0.3)
    # A faint difference (antialiasing noise) is not drawing.
    faint = bytes(v + 5 for v in background)
    assert drawn.compare(faint, background, 3) == 0.0


def test_count_sees_a_one_pixel_line_in_a_large_frame() -> None:
    width, height = 1280, 800
    background = bytes([82, 87, 110]) * (width * height)
    outline = bytearray(background)
    column = 377
    for row in range(137, 662):
        outline[(row * width + column) * 3] = 255
    assert drawn.count(bytes(outline), background, 3) == 662 - 137
    assert drawn.count(background, background, 3) == 0


class _FakeWindow:
    def __init__(self, cls: str, supports: int) -> None:
        self._cls = cls
        self._supports = supports

    def GetClassName(self) -> str:
        return self._cls

    def SupportsOpenGL(self) -> int:
        return self._supports


class _FakeView:
    def __init__(self, window: Any) -> None:
        self._window = window

    def GetRenderWindow(self) -> Any:
        return self._window


class _FakeTransport:
    def __init__(self, result: Completed | Exception) -> None:
        self.where = "on remote-host"
        self.watch: Watch | None = Watch(stall=600.0)
        self._result = result
        self.seen_stall: float | None = None

    def run(self, _script: str, **_kwargs: Any) -> Completed:
        self.seen_stall = self.watch.stall if self.watch else None
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def test_renderer_problem_catches_osmesa_fallback_when_supports_opengl_lies() -> None:
    broken = _FakeView(_FakeWindow("vtkOSOpenGLRenderWindow", 1))
    said = [
        "vtkWin32OpenGLRenderWindow: failed to get wglChoosePixelFormatARB",
        "vtkOpenGLRenderWindow: Failed to initialize OpenGL functions!",
        "vtkOSOpenGLRenderWindow: osmesa.dll not found. OSMesa is not installed.",
    ]
    problem = renderer_problem(broken, said)
    assert problem is not None
    assert "osmesa.dll not found" in problem

    working = _FakeView(_FakeWindow("vtkWin32OpenGLRenderWindow", 1))
    assert renderer_problem(working, []) is None

    unsupported = _FakeView(_FakeWindow("vtkWin32OpenGLRenderWindow", 0))
    assert renderer_problem(unsupported, []) is not None


def test_gl_args_windows_probe_reports_no_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prep = NodePreparing()
    prep._native = True
    transport = _FakeTransport(Completed(0, "", ""))
    transport.where = "on this machine"

    monkeypatch.setattr(
        native,
        "gl_probe",
        lambda _pv, _probe, _watch=None: Completed(
            0,
            "CLIO_GL=no\n",
            "vtkWin32OpenGLRenderWindow: failed to get valid pixel format.\n"
            "vtkOSOpenGLRenderWindow: osmesa.dll not found.\n",
        ),
    )
    with pytest.raises(ParaViewError) as exc:
        prep._gl_args(transport, "pvpython.exe")  # type: ignore[arg-type]
    assert exc.value.code == "no_renderer"
    assert "osmesa.dll not found" in exc.value.message

    monkeypatch.setattr(
        native,
        "gl_probe",
        lambda _pv, _probe, _watch=None: Completed(0, "CLIO_GL=ok\n", ""),
    )
    assert prep._gl_args(transport, "pvpython.exe") == []  # type: ignore[arg-type]


def test_gl_args_posix_handles_native_mesa_none_and_bounded_stall() -> None:
    prep = NodePreparing()
    prep._native = False

    t_native = _FakeTransport(Completed(0, "CLIO_GLMODE=native\n", ""))
    assert prep._gl_args(t_native, "/opt/pvpython") == []  # type: ignore[arg-type]
    assert t_native.seen_stall == native.GL_PROBE_STALL
    assert t_native.watch is not None and t_native.watch.stall == 600.0

    t_mesa = _FakeTransport(Completed(0, "CLIO_GLMODE=mesa\n", ""))
    assert prep._gl_args(t_mesa, "/opt/pvpython") == ["--mesa"]  # type: ignore[arg-type]

    t_none = _FakeTransport(
        Completed(
            0,
            "CLIO_GLMODE=none\n",
            "Trying offscreen rendering\nvtkOpenGLRenderWindow: Failed to initialize OpenGL functions!\n",
        )
    )
    with pytest.raises(ParaViewError) as exc:
        prep._gl_args(t_none, "/opt/pvpython")  # type: ignore[arg-type]
    assert exc.value.code == "no_renderer"
    assert "Failed to initialize OpenGL functions!" in exc.value.message

    t_stalled = _FakeTransport(ParaViewError("setup_stalled", "probe timed out"))
    with pytest.raises(ParaViewError) as stalled:
        prep._gl_args(t_stalled, "/opt/pvpython")  # type: ignore[arg-type]
    assert stalled.value.code == "no_renderer"
    assert "probe timed out" in stalled.value.message


def test_start_failure_and_native_started_recognize_no_renderer(tmp_path: Path) -> None:
    (tmp_path / "node.log").write_text(
        "text: as written (FreeType)\n"
        "vtkWin32OpenGLRenderWindow: failed to get wglChoosePixelFormatARB\n"
        "no usable offscreen OpenGL renderer: vtkOSOpenGLRenderWindow: osmesa.dll not found\n",
        encoding="utf-8",
    )
    record, failed = native.started(str(tmp_path), "node")
    assert record is None
    assert failed is not None
    err = start_failure("on this machine", failed)
    assert err.code == "no_renderer"
    assert "osmesa.dll not found" in err.message
