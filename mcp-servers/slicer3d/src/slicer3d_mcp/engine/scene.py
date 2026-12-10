"""The one scene an engine holds, and what the front asks of it."""

from __future__ import annotations

import base64
import contextlib
import io
import time
import traceback
from pathlib import Path
from typing import Any

import memory
import numpy as np
import volume_file

VIEWS = ("axial", "coronal", "sagittal", "3d")


class SceneError(Exception):
    """A refusal the front shows as it is, with its code."""

    def __init__(self, code: str, text: str) -> None:
        super().__init__(text)
        self.code = code
        self.text = text


class SceneHost:
    """Holds the application's scene: loads, runs scripts, saves, reports."""

    def __init__(self, app: Any, scene_dir: str, autosave_seconds: float) -> None:
        self.app = app
        self.slicer = app._slicer_app
        self.server = app.server
        self.editor = self.slicer.segmentation_editor
        self.scene = self.slicer.scene
        self.scene_dir = Path(scene_dir)
        self.autosave_seconds = autosave_seconds
        self.loaded: str | None = None
        self.revision = 0
        self.saved_revision = 0
        self.saved_path: str | None = None
        self._counts: tuple[int, list[dict[str, Any]]] | None = None
        self._waiters: list[Any] = []
        self._autosave: Any = None
        self.editor.segmentation_modified.connect(self._modified)

    def _follow_resizes(self) -> None:
        """Keep each slice's field of view in step with its view's size.

        A page sizes a view through ``update_size``. With no window on screen
        that raises no resize event, so the slice kept drawing at its old size
        and a resized view showed it in one corner.
        """
        for shown in self.slicer.view_manager.get_slice_views():
            if getattr(shown, "_clio_follows", False):
                continue
            plain = shown.update_size

            def sized(width: Any, height: Any, shown: Any = shown, plain: Any = plain) -> None:
                plain(width, height)
                shown._logic.ResizeSliceNode(int(width), int(height))
                shown._view_node.Modified()

            shown.update_size = sized
            shown._clio_follows = True

    # -- change tracking ---------------------------------------------------

    def _modified(self, *_: Any) -> None:
        self.revision += 1
        for waiter in self._waiters:
            waiter.set()
        self._schedule_autosave()

    def _schedule_autosave(self) -> None:
        import asyncio

        if self.autosave_seconds <= 0:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._autosave is not None:
            self._autosave.cancel()
        self._autosave = loop.call_later(self.autosave_seconds, self._autosave_now)

    def _autosave_now(self) -> None:
        self._autosave = None
        if self.loaded and self.saved_revision != self.revision:
            with contextlib.suppress(Exception):
                self.save()

    def add_waiter(self, waiter: Any) -> None:
        self._waiters.append(waiter)

    def remove_waiter(self, waiter: Any) -> None:
        with contextlib.suppress(ValueError):
            self._waiters.remove(waiter)

    # -- loading -----------------------------------------------------------

    @property
    def volume_node(self) -> Any:
        return self.editor.active_volume_node

    def open_volume(
        self, path: str, scene: str | None = None, scene_dir: str | None = None
    ) -> bool:
        """Clear the scene, then load: the application's own order. A saved scene
        that exists is loaded in place of the volume, so segments come back named.

        A volume that is already the open one is left as it is (its undo steps and
        unsaved strokes stay); what was open before is saved first. Returns whether
        anything was loaded.
        """
        mine = (None, self.saved_path, str(self.scene_dir / "scene.mrb"))
        if self.loaded == path and self.volume_node is not None and scene in mine:
            return False
        if self.loaded and self.saved_revision != self.revision:
            with contextlib.suppress(Exception):
                self.save()
        loader = self.app._logic._load_files_logic
        with self.server.state:
            self.scene.Clear()
            if scene and Path(scene).is_file():
                loader._on_load_scene(scene)
            else:
                scene = None
                if not Path(path).exists():
                    raise SceneError("no_such_file", f"There is no file at {path}.")
                loader._on_load_volume_files([path])
        if self.volume_node is None:
            self.loaded = None
            raise SceneError("not_a_volume", f"{scene or path} did not load as a volume.")
        if scene_dir:
            self.scene_dir = Path(scene_dir)
        elif scene:
            self.scene_dir = Path(scene).parent
        self._follow_resizes()
        self.saved_path = scene
        self.loaded = path
        self.revision += 1
        self.saved_revision = self.revision
        self._counts = None
        return True

    def describe(self) -> dict[str, Any]:
        node = self.volume_node
        if node is None:
            return {"loaded": None}
        image = node.GetImageData()
        return {
            "loaded": self.loaded,
            "dimensions": list(image.GetDimensions()),
            "spacing": [float(v) for v in node.GetSpacing()],
            "scalar_type": image.GetScalarTypeAsString(),
            "bytes": int(image.GetActualMemorySize()) * 1024,
            # Where this scene is saved: what a host replays to continue it.
            "scene_target": str(self.scene_dir / "scene.mrb"),
        }

    # -- scripts -----------------------------------------------------------

    def run_script(self, code: str) -> dict[str, Any]:
        """Run Python on the scene as one undo step, inside the state context so an
        open page learns of the change. A script that raises is undone."""
        names: dict[str, Any] = {
            "app": self.slicer,
            "editor": self.editor,
            "scene": self.scene,
            "np": np,
            "open_volume": self.open_volume,
        }
        printed = io.StringIO()
        started = time.time()
        group = _ScriptGroup(self.editor.undo_stack)
        try:
            compiled = compile(code, "<script>", "exec")
            with self.server.state, contextlib.redirect_stdout(printed):
                exec(compiled, names)  # noqa: S102 - this tool is a script runner
        except BaseException as exc:
            with self.server.state:
                undone = group.discard()
            if not isinstance(exc, Exception):
                raise
            raise SceneError(
                "script_error",
                "The script raised, and "
                + ("its changes were undone" if undone else "it had changed nothing")
                + ":\n"
                + "".join(traceback.format_exception(exc, limit=-3)).rstrip(),
            ) from None
        with self.server.state:  # the page's undo button follows the stack
            group.keep()
        return {
            "result": _plain(names.get("result")),
            "printed": printed.getvalue(),
            "seconds": round(time.time() - started, 2),
        }

    # -- reading -----------------------------------------------------------

    def segments(self) -> list[dict[str, Any]]:
        """Each segment's id, name and voxel count, counted once per revision."""
        if self._counts is not None and self._counts[0] == self.revision:
            return self._counts[1]
        found = []
        if self.editor.active_segmentation is not None:
            names = self.editor.get_segment_names()
            for segment_id, name in zip(self.editor.get_segment_ids(), names):
                array = self.editor.get_segment_labelmap(segment_id, as_numpy_array=True)
                found.append(
                    {
                        "id": segment_id,
                        "name": name,
                        "voxels": int(np.count_nonzero(array)),
                    }
                )
        self._counts = (self.revision, found)
        return found

    def status(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "volume": self.describe(),
            "segments": self.segments() if self.loaded else [],
            "saved": self.saved_revision == self.revision,
            "scene_file": self.saved_path,
        }

    # -- writing -----------------------------------------------------------

    def save(self) -> str:
        """Write the whole scene as one file, which keeps segment names."""
        if not self.loaded:
            raise SceneError("nothing_open", "No volume is open, so there is no scene to save.")
        target = self.scene_dir / "scene.mrb"
        if not self.slicer.io_manager.save_scene(target):
            raise SceneError("save_failed", f"The scene could not be written to {target}.")
        self.saved_revision = self.revision
        self.saved_path = str(target)
        return self.saved_path

    def export_label_volume(self, path: str) -> dict[str, Any]:
        """Write every segment into one label volume indexed x, y, z."""
        node = self.volume_node
        if node is None or self.editor.active_segmentation is None:
            raise SceneError("nothing_open", "No volume is open, so there are no segments.")
        ids = self.editor.get_segment_ids()
        if not ids:
            raise SceneError("no_segments", "The scene has no segments to export.")
        names = self.editor.get_segment_names()
        kind = np.uint8 if len(ids) <= 255 else np.uint16
        merged: Any = None
        counts: dict[str, int] = {}
        for value, (segment_id, name) in enumerate(zip(ids, names), start=1):
            mask = self.editor.get_segment_labelmap(segment_id, as_numpy_array=True) != 0
            if merged is None:
                merged = np.zeros(mask.shape, dtype=kind)
            merged[mask] = value
        for value, name in enumerate(names, start=1):
            counts[name] = int(np.count_nonzero(merged == value))
        directions, origin = self._lps_geometry(node)
        volume_file.write_label_volume(
            path,
            merged.transpose(2, 1, 0),  # k, j, i as held here; x, y, z in the file
            spacing_directions=directions,
            origin=origin,
            segments=dict(enumerate(names, start=1)),
        )
        return {
            "path": path,
            "dimensions": list(reversed(merged.shape)),
            "spacing": [float(v) for v in node.GetSpacing()],
            "segments": counts,
        }

    @staticmethod
    def _lps_geometry(node: Any) -> tuple[list[list[float]], list[float]]:
        """The volume's axes and origin as an NRRD file states them (LPS), from the
        scene's RAS: the first two world axes change sign."""
        from vtkmodules.vtkCommonMath import vtkMatrix4x4

        matrix = vtkMatrix4x4()
        node.GetIJKToRASMatrix(matrix)
        sign = (-1.0, -1.0, 1.0)
        directions = [
            [sign[row] * matrix.GetElement(row, axis) + 0.0 for row in range(3)]
            for axis in range(3)
        ]
        origin = [sign[row] * matrix.GetElement(row, 3) + 0.0 for row in range(3)]
        return directions, origin

    def capture_begin(self, view: str) -> dict[str, Any]:
        """Get one view ready to be pictured; ``capture_end`` takes the picture.

        A view no page has sized, or a narrow one, is drawn large enough to read.
        The slice redraws on the loop's next turn, so the caller waits between
        the two calls.
        """
        if view not in VIEWS:
            raise SceneError("no_such_view", f"The views are {', '.join(VIEWS)}; not {view!r}.")
        self._follow_resizes()
        manager = self.slicer.view_manager
        if view == "3d":
            views = manager.get_threed_views()
        else:
            views = [v for v in manager.get_slice_views() if v.get_orientation().lower() == view]
        if not views:
            raise SceneError("view_not_shown", f"The {view} view is not in the current layout.")
        shown = views[0]
        state: dict[str, Any] = {"view": view, "shown": shown, "before": None, "framing": None}
        before = tuple(shown.render_window().GetSize())
        if min(before) < 400:
            node = getattr(shown, "_view_node", None)
            state["before"] = before
            if view != "3d" and node is not None:
                state["framing"] = (node, tuple(node.GetFieldOfView()), node.GetSliceOffset())
            shown.update_size(800, 800)
            if state["framing"]:
                # Fitted to the size asked for: the window takes it at its next render.
                shown._logic.FitSliceToBackground(800, 800)
                state["framing"][0].SetSliceOffset(state["framing"][2])
            else:
                shown.fit_view_to_content()
        shown.render()
        return state

    def capture_end(self, state: dict[str, Any]) -> dict[str, Any]:
        """A PNG of the view ``capture_begin`` prepared, then the view as it was."""
        from vtkmodules.vtkIOImage import vtkPNGWriter
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

        shown = state["shown"]
        shown.render()
        grab = vtkWindowToImageFilter()
        grab.SetInput(shown.render_window())
        grab.ReadFrontBufferOff()
        grab.Update()
        writer = vtkPNGWriter()
        writer.SetWriteToMemory(True)
        writer.SetInputConnection(grab.GetOutputPort())
        writer.Write()
        data = bytes(memoryview(writer.GetResult()))
        width, height = shown.render_window().GetSize()
        if state["before"]:
            shown.update_size(*state["before"])
            if state["framing"]:
                node, field, offset = state["framing"]
                node.SetFieldOfView(*field)
                node.SetSliceOffset(offset)
            shown.render()
        return {
            "view": state["view"],
            "png": base64.b64encode(data).decode("ascii"),
            "width": width,
            "height": height,
        }

    def probe(self, path: str) -> dict[str, Any]:
        """What loading ``path`` here would need against what is free here."""
        size, basis = volume_file.expected_bytes(path)
        return {
            "bytes": size,
            "basis": basis,
            "peak": int(size * memory.PEAK_FACTOR),
            "free": memory.free_bytes(),
        }


class _ScriptGroup:
    """One undo step for everything a script does.

    The undo stack's own grouping context does not close when its body raises
    (it would leave every later change inside a group nobody pushes), so the
    group is opened and closed here, on both paths.
    """

    def __init__(self, stack: Any) -> None:
        self.stack = stack
        self.group: Any = None
        if stack is None:
            return
        from undo_stack.undo_command import UndoCommandGroup

        self.group = UndoCommandGroup("script")
        self.previous = stack._undo_command_group
        stack._undo_command_group = self.group

    def keep(self) -> None:
        if self.group is None:
            return
        self.stack._undo_command_group = self.previous
        self.stack.push(self.group)

    def discard(self) -> bool:
        """Undo what the group holds; whether there was anything."""
        if self.group is None:
            return False
        self.stack._undo_command_group = self.previous
        changed = not self.group.is_obsolete()
        self.group.undo()
        return changed


def _plain(value: Any) -> Any:
    """A script's result as JSON can carry it."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.size <= 4096:
            return value.tolist()
        return f"<array {value.shape} {value.dtype}; too large to return: reduce it in the script>"
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    return str(value)
