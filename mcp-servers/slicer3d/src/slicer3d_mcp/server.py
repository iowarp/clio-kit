"""3D Slicer MCP server: the front.

The front is plain Python and speaks MCP over stdio. It lists its tools with
nothing heavy installed. The first tool that needs an engine attaches to a
running one or starts one on this machine: one process running 3D Slicer's core
with its web segmentation application, which holds the scene, renders it and
serves the page the view frames.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import posixpath
import time
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

from fastmcp import Context, FastMCP
from fastmcp.apps import AppConfig
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import ImageContent, TextContent
from pydantic import Field

from . import config
from .engine import memory, volume_file
from .engine_link import Engine, EngineError

VIEW_URI = "ui://slicer3d/view"
SERVICE_META = "ai.iowarp.clio/service"
#: What a host replays to reopen the view: the volume and its saved scene.
REOPEN_META = "ai.iowarp.clio/reopen"
PATHS_META = "ai.iowarp.clio/paths"
#: What the view reports in ui/update-model-context.
STATE_META = "ai.iowarp.clio/state"
VIEW_STATE = [
    {"key": "segments", "description": "Each segment's name and voxel count."},
    {"key": "volume", "description": "The open volume: its path, size and spacing."},
    {
        "key": "revision",
        "description": "A count that rises with every change to the scene.",
    },
]
VIEWS = ("axial", "coronal", "sagittal", "3d")

mcp: FastMCP = FastMCP(
    "slicer3d",
    version="1.0.0",  # keep equal to mcp-server-versions.toml and SERVER_VERSION
    instructions=(
        "Segment CT and other volumes in 3D Slicer, shown to the person in a live "
        "view of the same scene you work on. open_view loads a volume file and "
        "opens the view. Building or changing the segmentation is a script: "
        "run_slicer_script runs Python on the open scene, and each script is one "
        "undo step for the person. What the person paints or erases in the view is "
        "in the scene your next script reads. export_label_volume writes the "
        "segments as one label volume for the steps that follow, save_scene keeps "
        "the scene with its segment names, and capture returns a picture of one "
        "view. Segmenting peaks at about 3.5 times the volume's size in memory: "
        "open_view compares that with what is free and says both before it loads "
        "a volume that may not fit."
    ),
)
_engine = Engine()
atexit.register(_engine.close)


def _hints(*, read_only: bool, destructive: bool, idempotent: bool) -> dict[str, bool]:
    return {
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
    }


def _text(text: str) -> TextContent:
    return TextContent(type="text", text=text)


def _fail(exc: EngineError) -> ToolError:
    return ToolError(f"{exc.text} [{exc.code}]")


#: The argument that names a running engine's endpoint record. A call that sets it
#: works on the engine's machine, so its paths are that machine's.
ENGINE_ARG = "engine"
ENGINE_FIELD = Field(
    description="The endpoint record of a running engine to work on, as a file on this "
    "machine: the slicer3d-endpoint.json its service wrote on the site, downloaded "
    "here. The paths of the call are then paths on the engine's machine. The record "
    "holds the engine's secret: never read or print it. This server takes it into its "
    "own folder and removes the file; keep naming the same path on every later call "
    "that has a path. The engine stays the one in use until another record is named. "
    "Download the record into the conversation's scratch folder, never the workspace: "
    "a file in the workspace is kept as an output, and this one is a secret."
)
ENGINE_ADDRESS_FIELD = Field(
    description="The engine's address on this machine as its forward reports it now "
    "(127.0.0.1:PORT), given with engine. Needed only when the engine does not answer "
    "at the address in its record: a forward that was started again may listen on "
    "another port. It is kept until another record is named. Never edit the record."
)


def _paths(**access: str) -> dict[str, Any]:
    """Which arguments are paths, and on which machine: this one, the one a call's
    ``engine`` record reaches, or the one a running engine named in the server's own
    endpoint record is on."""
    where: dict[str, str] = {"machine": "local", "remote_when_set": ENGINE_ARG}
    record = config.endpoint_file()
    if record.is_file():
        try:
            found = json.loads(record.read_text("utf-8"))
            where = {
                "machine": "remote",
                "host": str(found.get("where") or found["address"]),
            }
        except (OSError, ValueError, KeyError):
            pass
    return {PATHS_META: {arg: {**where, "access": use} for arg, use in access.items()}}


async def _command(op: str, **arguments: Any) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(_engine.command, op, **arguments)
    except EngineError as exc:
        raise _fail(exc) from exc


#: Slice images 3D Slicer's core has no reader for (it reads NRRD, NIfTI, MetaImage, DICOM).
SLICE_IMAGES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def _refuse_slice_image(path: str) -> None:
    """A slice image is refused before any engine is asked: no engine can load it."""
    suffix = posixpath.splitext(path.replace("\\", "/"))[1].lower()
    if suffix in SLICE_IMAGES:
        raise ToolError(
            f"{path} is one slice image, and 3D Slicer's core reads volumes as NRRD, NIfTI, "
            "MetaImage or DICOM, not as a folder of slice images. Convert the folder to one "
            "NRRD volume with its voxel spacing, on the machine that holds it, then open "
            "that file. [slice_images_not_read]"
        )


def _memory_text(found: dict[str, Any], where: str) -> str:
    return (
        f"Segmenting this volume is expected to peak at about {memory.gib(found['peak'])} "
        f"({memory.PEAK_FACTOR} times its {memory.gib(found['bytes'])} in memory, read from "
        f"{found['basis']}), and {memory.gib(found['free'])} is free on {where}. It may not "
        "fit: the engine would be killed part way and unsaved work lost. The alternatives "
        "are to run 3D Slicer on a remote node with more memory, to open a cropped copy, "
        "or to open a downsampled copy. To load it here anyway, call open_view again with "
        "confirm_memory=true."
    )


@mcp.tool(
    app=AppConfig(resource_uri=VIEW_URI),
    annotations={
        "title": "Open a volume in 3D Slicer",
        **_hints(read_only=False, destructive=False, idempotent=True),
    },
    meta={**_paths(path="read", scene="read"), STATE_META: VIEW_STATE},
    tags={"slicer3d", "view"},
)
async def open_view(
    ctx: Context,
    path: Annotated[
        str,
        Field(
            description="The volume file to segment, on the machine where the engine "
            "runs: NRRD, NIfTI, MetaImage, or one file of a DICOM series. A folder of "
            "slice images (TIFF, PNG) is not read: convert it to one NRRD volume first."
        ),
    ],
    scene: Annotated[
        str | None,
        Field(
            description="A scene file save_scene wrote for this volume, to continue "
            "it with its segments and their names. Default: start from the volume."
        ),
    ] = None,
    confirm_memory: Annotated[
        bool,
        Field(
            description="Load even though the expected peak memory is above what is "
            "free. Set it only after telling the person both numbers."
        ),
    ] = False,
    engine: Annotated[str | None, ENGINE_FIELD] = None,
    engine_address: Annotated[str | None, ENGINE_ADDRESS_FIELD] = None,
) -> ToolResult:
    """Load a volume and show it in a live 3D Slicer view: three slice views and a
    3D view, with the segment editor the person paints in.

    The first call on a machine makes the engine's environment (about a gigabyte,
    reported as progress) and starts the engine with no window. A volume that is
    already the open one is shown again as it is. Before loading, the volume's
    expected peak memory is compared with what is free; when it may not fit, the
    result says both numbers and the alternatives, and nothing is loaded until the
    call is repeated with confirm_memory.
    """
    loop = asyncio.get_running_loop()

    def progress(done: float, total: float, message: str) -> None:
        asyncio.run_coroutine_threadsafe(ctx.report_progress(done, total or None, message), loop)

    if engine:
        try:
            await asyncio.to_thread(_engine.attach_to, engine, engine_address)
        except EngineError as exc:
            raise _fail(exc) from exc
    _refuse_slice_image(path)
    detached = ""
    if not engine and config.attached_record().is_file() and Path(path).expanduser().exists():
        # A file of this machine, and no engine named: when the engine a caller named
        # earlier no longer answers, the person is back to working here.
        try:
            await asyncio.to_thread(_engine.ensure)
        except EngineError as exc:
            if exc.code not in ("endpoint_not_answering", "engine_gone"):
                raise _fail(exc) from exc
            detached = await asyncio.to_thread(_engine.detach)
    attaching = (
        config.attached_record().is_file() or config.endpoint_file().is_file() or _engine.attached
    )
    if not attaching:
        path = str(Path(path).expanduser().resolve())
        if scene:
            scene = str(Path(scene).expanduser().resolve())
    try:
        if attaching or _engine.running():
            await asyncio.to_thread(_engine.ensure, progress)
            status = await asyncio.to_thread(_engine.revision, -1, 0)
            is_open = (status.get("volume") or {}).get("loaded") == path
            found = (
                None if is_open else await asyncio.to_thread(_engine.command, "probe", path=path)
            )
        else:
            if not Path(path).exists():
                raise EngineError("no_such_file", f"There is no file at {path}.")
            size, basis = volume_file.expected_bytes(path)
            found = {
                "bytes": size,
                "basis": basis,
                "peak": int(size * memory.PEAK_FACTOR),
                "free": memory.free_bytes(),
            }
        where = _engine.where or "this machine"
        if (
            found
            and found["free"] is not None
            and found["peak"] > found["free"]
            and not confirm_memory
        ):
            text = _memory_text(found, where)
            return ToolResult(
                content=[_text(text)],
                structured_content={
                    "loaded": False,
                    "needs": "confirm_memory",
                    "expected_peak_bytes": found["peak"],
                    "volume_bytes": found["bytes"],
                    "free_bytes": found["free"],
                    "text": text,
                },
            )
        await asyncio.to_thread(_engine.ensure, progress)
        scene_dir: str | None
        if attaching:
            # The engine's machine keeps the scene: beside the one named, else where
            # its service keeps scenes. This machine's folders mean nothing there.
            scene_dir = posixpath.dirname(scene) if scene else None
        elif scene:
            scene_dir = str(Path(scene).parent)
        else:
            scene_dir = str(config.scene_folder(path, time.strftime("%Y%m%d-%H%M%S")))
        opened = await asyncio.to_thread(
            _engine.command, "open", path=path, scene=scene, scene_dir=scene_dir
        )
        status = await asyncio.to_thread(_engine.revision, -1, 0)
    except EngineError as exc:
        raise _fail(exc) from exc
    dims = opened["dimensions"]
    spacing = opened["spacing"]
    segments = status.get("segments") or []
    kept = opened.get("scene_target") or (
        str(Path(scene_dir) / "scene.mrb") if scene_dir else scene
    )
    text = (
        f"{'Showing' if opened.get('already_open') else 'Opened'} {path} in 3D Slicer on "
        f"{_engine.where}: {dims[0]} x {dims[1]} x {dims[2]} voxels, spacing "
        f"{spacing[0]:g} x {spacing[1]:g} x {spacing[2]:g} mm, {opened['scalar_type']}, "
        f"{memory.gib(opened['bytes'])} in memory."
    )
    if detached:
        text += (
            f" The engine named earlier ({detached or 'on another machine'}) no longer "
            "answers, so this one runs on this machine."
        )
    if segments:
        text += (
            " Segments: " + ", ".join(f"{s['name']} ({s['voxels']} voxels)" for s in segments) + "."
        )
    else:
        text += " It has no segments yet."
    if not scene and not opened.get("already_open") and not attaching:
        earlier = config.earlier_scene(path)
        if earlier is not None and str(earlier) != kept:
            text += f" An earlier saved scene of this volume is at {earlier}; pass it as scene to continue it."
    if found and found["free"] is not None:
        text += (
            f" Expected peak while segmenting: about {memory.gib(found['peak'])}; "
            f"{memory.gib(found['free'])} was free."
        )
    return ToolResult(
        content=[_text(text)],
        structured_content={
            "loaded": True,
            "already_open": bool(opened.get("already_open")),
            "path": path,
            "dimensions": dims,
            "spacing": spacing,
            "segments": segments,
            "engine": _engine.where,
            "revision": status.get("revision", 0),
        },
        meta={
            SERVICE_META: {"port": _engine.port, "token": _engine.token},
            REOPEN_META: {"arguments": _reopen(path, kept)},
        },
    )


def _reopen(path: str, scene: str | None) -> dict[str, Any]:
    """What a host replays to open this view again. An engine attached through a named
    record is named by this server's own copy of it, which outlives the named file."""
    arguments: dict[str, Any] = {"path": path}
    if scene:
        arguments["scene"] = scene
    if _engine.attached and config.attached_record().is_file():
        arguments[ENGINE_ARG] = str(config.attached_record())
    return arguments


@mcp.tool(
    annotations={
        "title": "Run a script on the Slicer scene",
        # Any Python on the scene: it can remove segments or write files.
        **_hints(read_only=False, destructive=True, idempotent=False),
        "openWorldHint": True,
    },
    tags={"slicer3d", "script"},
)
async def run_slicer_script(
    code: Annotated[
        str,
        Field(
            description="Python run inside the engine on the open scene. It sees `app` "
            "(the Slicer application object), `editor` (the segment editor: segments, "
            "effects, the undo stack, reading a segment as an array), `scene` (the MRML "
            "scene), `np` (NumPy) and `open_volume(path)`. Set `result` to return a "
            "value; what it prints is returned too."
        ),
    ],
) -> ToolResult:
    """Run Python on the open scene, as one undo step.

    The person's open view shows the change at once, and one undo there takes the
    whole script back. A script that raises is undone and returns script_error with
    its last frames. It also runs with no view open.
    """
    answer = await _command("script", code=code)
    shown = {k: answer[k] for k in ("result", "printed", "seconds")}
    return ToolResult(
        content=[_text(json.dumps(shown, default=str))],
        structured_content={**shown, "revision": answer.get("revision")},
    )


@mcp.tool(
    annotations={
        "title": "Export the segments as a label volume",
        **_hints(read_only=False, destructive=False, idempotent=True),
    },
    meta=_paths(path="write"),
    tags={"slicer3d", "export"},
)
async def export_label_volume(
    path: Annotated[
        str,
        Field(description="Where to write the label volume (.nrrd), on the engine's machine."),
    ],
    engine: Annotated[str | None, ENGINE_FIELD] = None,
    engine_address: Annotated[str | None, ENGINE_ADDRESS_FIELD] = None,
) -> ToolResult:
    """Write every segment into one label volume: an NRRD file of integer labels in
    x, y, z order, with the voxel spacing and origin in its header and the segment
    names in its `segments` field (label value to name; 0 is background). It is the
    file every later step reads."""
    if engine:
        try:
            await asyncio.to_thread(_engine.attach_to, engine, engine_address)
        except EngineError as exc:
            raise _fail(exc) from exc
    if not _engine.attached:
        path = str(Path(path).expanduser().resolve())
    answer = await _command("export", path=path)
    counts = ", ".join(f"{name}: {count} voxels" for name, count in answer["segments"].items())
    return ToolResult(
        content=[_text(f"Wrote the label volume to {answer['path']} ({counts}).")],
        structured_content={k: answer[k] for k in ("path", "dimensions", "spacing", "segments")},
    )


@mcp.tool(
    app=AppConfig(visibility=["model", "app"]),
    annotations={
        "title": "Save the Slicer scene",
        **_hints(read_only=False, destructive=False, idempotent=True),
    },
    tags={"slicer3d", "scene"},
)
async def save_scene() -> ToolResult:
    """Save the whole scene (the volume, the segments and their names) as one file,
    and return its path. The scene is also saved by itself 30 seconds after the last
    change and when the engine stops; open_view(scene=path) continues it."""
    answer = await _command("save")
    return ToolResult(
        content=[_text(f"Saved the scene to {answer['path']}.")],
        structured_content={"path": answer["path"]},
    )


@mcp.tool(
    annotations={
        "title": "Capture a Slicer view",
        **_hints(read_only=True, destructive=False, idempotent=True),
    },
    tags={"slicer3d", "view"},
)
async def capture(
    view: Annotated[
        str,
        Field(description="Which view: axial, coronal, sagittal or 3d."),
    ] = "3d",
) -> ToolResult:
    """A picture of one of the four views as it is now, with its segments."""
    answer = await _command("capture", view=view)
    return ToolResult(
        content=[
            _text(f"The {answer['view']} view, {answer['width']} x {answer['height']}."),
            ImageContent(type="image", data=answer["png"], mime_type="image/png"),
        ],
        structured_content={k: answer[k] for k in ("view", "width", "height")},
    )


@mcp.tool(
    app=AppConfig(visibility=["app"]),
    annotations={
        "title": "Wait for the Slicer scene to change",
        **_hints(read_only=True, destructive=False, idempotent=True),
    },
    tags={"slicer3d", "view"},
)
async def view_status(
    since: Annotated[
        int,
        Field(description="The revision the view last saw; -1 to answer at once."),
    ] = -1,
) -> ToolResult:
    """For the live view: returns once the scene's revision passes `since` (or after
    a short wait), with the segment names and voxel counts, the open volume and
    where the engine runs. When the engine has gone it says so, with the reason."""
    if not _engine.running():
        code = _engine.process.returncode if _engine.process is not None else None
        text = (
            "3D Slicer's core is not running"
            + (f" (it stopped with exit {code})" if code is not None else "")
            + ". Opening the view again starts it with the last saved scene."
        )
        return ToolResult(content=[_text(text)], structured_content={"state": "gone", "text": text})
    try:
        status = await asyncio.to_thread(_engine.revision, since, 20.0 if since >= 0 else 0.0)
    except EngineError as exc:
        text = f"{exc.text} [{exc.code}]"
        return ToolResult(content=[_text(text)], structured_content={"state": "gone", "text": text})
    segments = status.get("segments") or []
    volume = status.get("volume") or {}
    text = (
        f"Revision {status['revision']}; "
        + (", ".join(f"{s['name']}: {s['voxels']} voxels" for s in segments) or "no segments")
        + f"; engine on {_engine.where}."
    )
    return ToolResult(
        content=[_text(text)],
        structured_content={
            "state": "running",
            "revision": status["revision"],
            "segments": [{"name": s["name"], "voxels": s["voxels"]} for s in segments],
            "volume": volume,
            "saved": status.get("saved"),
            "engine": _engine.where,
        },
    )


@mcp.resource(
    VIEW_URI,
    name="slicer3d_view",
    description="The live 3D Slicer view: its web application, framed through the host's service route.",
    mime_type="text/html;profile=mcp-app",
    app=AppConfig(prefers_border=False),
)
def view_resource() -> str:
    """The view page."""
    return resources.files("slicer3d_mcp").joinpath("view.html").read_text("utf-8")


def main() -> None:
    """Run the server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
