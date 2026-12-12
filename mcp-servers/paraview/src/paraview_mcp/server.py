"""ParaView MCP server: the front.

The front is plain Python and speaks MCP over stdio. It lists its tools with
no ParaView installed. The first scene tool attaches to a node half that runs
in ParaView's own Python, on this machine or over one SSH connection, and
every scene tool is passed to it as one command.
"""

from __future__ import annotations

import asyncio
import atexit
import threading
from collections.abc import Callable
from importlib import resources
from typing import Annotated, Any

from fastmcp import Context, FastMCP
from fastmcp.apps import AppConfig
from fastmcp.exceptions import ToolError
from fastmcp.prompts import Message
from fastmcp.tools import ToolResult
from fastmcp_tasks import TasksExtension
from mcp.types import TextContent
from pydantic import Field

from . import present
from .attach import Attacher
from .config import Target, from_environment
from .descriptor import ViewDescriptor
from .errors import ParaViewError
from .link import LinkError
from .node.manifest import SCENE_ID

VIEW_URI = "ui://paraview/view"
SERVICE_META = "ai.iowarp.clio/service"
# What a host replays to reopen the view: the scene, never the call. A call with
# new=true started an empty scene; replaying it would wipe what was built since.
REOPEN_META = "ai.iowarp.clio/reopen"
PATHS_META = "ai.iowarp.clio/paths"
#: Set by the host on a call a view or a person made, not the agent ("view").
ORIGIN_META = "ai.iowarp.clio/origin"
#: What the view reports in ui/update-model-context, for a host linking it to a dashboard.
STATE_META = "ai.iowarp.clio/state"
VIEW_STATE = [
    {"key": "time", "tool": "set_timestep", "description": "The shown time value."},
    {"key": "time_index", "description": "The shown step, from 0."},
    {"key": "time_steps", "description": "How many steps the data has."},
    {"key": "latest_time", "description": "The newest time value written."},
    {
        "key": "follow_latest",
        "description": "Whether the view follows the newest step.",
    },
    {"key": "newer_steps", "description": "Steps newer than the shown one."},
    {"key": "rows", "description": "A table's rows, when its chart is shown."},
    {
        "key": "catching_up",
        "description": "Whether a source opened late is playing from its first step "
        "to the latest before following it.",
    },
    {"key": "growing", "description": "Whether the source is still being written."},
    {
        "key": "selection",
        "description": "The point the person picked, with its values.",
    },
    {"key": "scene", "description": "The scene id."},
    {"key": "dataset", "description": "The open dataset."},
    {"key": "active_object", "description": "The object the panel shows."},
    {"key": "view_mode", "description": "Local or remote rendering."},
    {"key": "link_state", "description": "Live, waiting, reconnecting or stopped."},
    {
        "key": "drawn",
        "description": "Whether the person's view shows a picture: only a picture "
        "drawn there counts, not a capture or other render.",
    },
]

mcp: FastMCP = FastMCP(
    "paraview",
    version="3.3.17",  # keep equal to mcp-server-versions.toml and SERVER_VERSION
    instructions=(
        "Open, look at and measure 3D scientific data in ParaView, on this machine "
        "or on another one over SSH, and show it to the person in a live view. "
        "open_view opens a dataset (paths are on the machine where ParaView runs, "
        "or, with open_view's pvserver, on the machine that pvserver runs on) "
        "and returns a scene id; keep it in later open_view calls to reopen the "
        "same scene. Read numbers with measure_field and inspect_selection, and "
        "look with capture, before making a claim. For a source still being written "
        "(a running simulation), pass growing in open_view's view descriptor; the view "
        "follows the newest step, and watch_steps reports each new step as it is "
        "written. A table (a CSV or log a run appends rows to, such as a value "
        "over time) is shown as a line chart that redraws as rows arrive; open_view's "
        "x and y choose its columns. Each scene (a dataset, or one variable of it) has a view of its "
        "own; the other tools act on the view opened last, and open_view(scene=id) "
        "switches back to an open one. Where ParaView runs is the connector's "
        "setting, not a tool. When a run has a body or surface made as real "
        "geometry (an STL the person made, say), its descriptor's geometry draws "
        "that surface in the scene; a contour of a mask or indicator field shows "
        "only what the grid resolved, stair-stepped, and suits checking the mask "
        "against the surface. For a live view, choose what the run changes: a fixed "
        "plane through a region that settles soon looks still, while an isosurface "
        "of a vortex measure the run writes (vorticity, Q) or a plane across the "
        "wake downstream tends to show the run evolving. measure_over_time on the "
        "shown object says whether it still changes over recent steps."
    ),
)
# Background tasks (the MCP tasks extension) for watch_steps; a client that does not
# negotiate them calls every tool directly, as before.
mcp.add_extension(TasksExtension())

_attachers: dict[str, Attacher] = {}
#: The attacher the last open_view used; scene tools act on its view.
_current = ""
#: Which attacher each opened scene lives on.
_scene_keys: dict[str, str] = {}
#: The last picture each scene's view handed over (view_status), as a PNG data URL.
_view_pictures: dict[str, str] = {}
PVSERVER_ADDRESS = r"^[A-Za-z0-9.\-\[\]]+:\d{1,5}$"


def _key(pvserver: str | None) -> str:
    """The attacher key for a pvserver: empty for the connector's own setting."""
    if not pvserver or pvserver == (from_environment().pvserver or ""):
        return ""
    return pvserver


def attacher(key: str | None = None) -> Attacher:
    """The attacher for one pvserver (default: the current view's), built from the
    connector's environment. Each pvserver has its own node half, so a view opened
    on another pvserver stays beside the first one."""
    from dataclasses import replace

    key = _current if key is None else key
    found = _attachers.get(key)
    if found is None:
        settings = from_environment()
        if key:
            settings = replace(settings, pvserver=key)
        found = _attachers[key] = Attacher(settings)
        atexit.register(found.close)
    return found


def _hints(*, read_only: bool, destructive: bool, idempotent: bool) -> dict[str, bool]:
    """The three behaviour hints every tool declares, in MCP's spelling."""
    return {
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
    }


def _fail(exc: ParaViewError) -> ToolError:
    return ToolError(f"{exc.message} [{exc.code}]")


def actor() -> str:
    """Who asked for this call: ``person`` when the host marks it as a view's, else ``agent``.

    CLIO marks a call a view makes (the person's click, a dashboard's linked chart) with
    ``_meta["ai.iowarp.clio/origin"] = "view"``; every other call is the agent's.
    """
    from fastmcp.server.dependencies import fastmcp_request_ctx

    request = fastmcp_request_ctx.get()
    meta = getattr(request, "meta", None) if request is not None else None
    origin = meta.get(ORIGIN_META) if isinstance(meta, dict) else None
    return "person" if origin in ("view", "person") else "agent"


def command(
    name: str,
    args: dict[str, Any],
    opening: bool = False,
    key: str | None = None,
    stop: threading.Event | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[Any, Any]:
    """Run one scene command on the node half; return (result, link).

    Only ``opening`` (open_view) starts a node half where none runs. Any other
    command on a view whose node half has gone says why, instead of starting a
    fresh one that shows nothing. A command takes as long as its work: ``progress``
    hears how it goes, and ``stop`` cancels it.
    """
    clean = {k: v for k, v in args.items() if v is not None}

    def waiting(note: str) -> None:
        if progress is not None:
            progress({"note": note})

    try:
        link = attacher(key).ensure(opening=opening, stop=stop, progress=waiting)
        try:
            result = link.client.command(
                name, clean, by=actor(), stop=stop, progress=progress
            )
        except ParaViewError as exc:
            if exc.code != "pvserver_lost":
                raise
            # The pvserver connection closed under the call; the pvserver may run on
            # behind a rebuilt forward. Join it again with the same scenes and go on.
            link = attacher(key).rejoin(exc, stop=stop, progress=waiting)
            result = link.client.command(
                name, clean, by=actor(), stop=stop, progress=progress
            )
        return result, link
    except ParaViewError as exc:
        raise _fail(exc) from exc
    except LinkError as exc:
        if not exc.busy:
            # A node half ended under the call (its watchdog does, once its pvserver
            # has gone): say why, rather than asking for a retry.
            state = attacher(key).status()
            if state.get("state") == "lost":
                raise ToolError(f"{state['text']} [{state['code']}]") from exc
        raise ToolError(
            "The link to ParaView dropped during this call; the scene is kept on "
            "the node. Call scene_state to see whether the change applied, then "
            f"retry. ({exc}) [link_lost]"
        ) from exc


async def run(
    ctx: Context,
    name: str,
    args: dict[str, Any],
    opening: bool = False,
    key: str | None = None,
) -> tuple[Any, Any]:
    """``command`` for a tool: it lasts as long as the work does, each step or wait
    is reported as MCP progress (steps done of all of them where the command counts
    them, else the seconds so far), and cancelling the tool call cancels it."""
    loop = asyncio.get_running_loop()
    stop = threading.Event()
    began = loop.time()
    last = [0.0]
    #: Whether the command counts its steps; its progress is then those counts.
    counting = [False]

    def tell(value: float, total: float | None, message: str | None) -> None:
        # Progress must grow; a note that does not move it is left out.
        if value <= last[0]:
            return
        last[0] = value
        asyncio.run_coroutine_threadsafe(
            ctx.report_progress(value, total, message), loop
        )

    def progress(note: dict[str, Any]) -> None:
        done, total = note.get("done"), note.get("total")
        if isinstance(done, int) and isinstance(total, int) and total > 0:
            counting[0] = True
            tell(float(done), float(total), note.get("note"))
        elif not counting[0]:
            tell(round(loop.time() - began, 1), None, note.get("note"))

    chosen = attacher(key)
    if opening:
        chosen.cancel.clear()
        chosen.progress = lambda message: progress({"note": message})
    try:
        return await asyncio.to_thread(
            command, name, args, opening, key, stop, progress
        )
    except asyncio.CancelledError:
        stop.set()
        if opening:
            chosen.cancel.set()
        raise
    finally:
        if opening:
            chosen.progress = None


def path_arguments(
    target: Target,
    *,
    pvserver: str | None = None,
    remote_when_set: str | None = None,
    **access: str,
) -> dict[str, Any]:
    """Declare which arguments are paths, for the tool definition's ``_meta``.

    A path is on the machine that reads or writes it: CLIO's own machine or the SSH
    host where the node half runs, or, for a path the joined ``pvserver`` reads, the
    machine that pvserver runs on. ``remote_when_set`` names the argument that, when
    a call sets it, puts the path on the remote machine it reaches instead (CLIO's
    ``remote_when_set``). CLIO restarts the server when the connector's values change,
    so the declaration listed with the tools always names the current ones.
    """
    where: dict[str, str]
    if pvserver:
        where = {"machine": "remote", "host": pvserver}
    elif target.remote:
        where = {"machine": "remote", "host": target.address or ""}
    else:
        where = {"machine": "local"}
    if remote_when_set:
        where["remote_when_set"] = remote_when_set
    return {PATHS_META: {arg: {**where, "access": use} for arg, use in access.items()}}


def _paths(**access: str) -> dict[str, Any]:
    """Paths the node half reads or writes itself: where the connector points."""
    return path_arguments(from_environment().target, **access)


def _data_paths(**access: str) -> dict[str, Any]:
    """Paths the data is read from: the connector's pvserver's machine when it names
    one, and the machine a call's own ``pvserver`` reaches when the call sets it."""
    settings = from_environment()
    return path_arguments(
        settings.target,
        pvserver=settings.pvserver,
        remote_when_set="pvserver",
        **access,
    )


def _where() -> str:
    return _where_for(_current)


def _where_for(key: str) -> str:
    settings = attacher(key).settings
    if settings.pvserver:
        return f"on the ParaView server at {settings.pvserver}"
    return settings.target.describe()


def _text(text: str) -> TextContent:
    return TextContent(type="text", text=text)


def open_arguments(
    path: str | None,
    scene: str | None,
    growing: bool,
    new: bool,
    view: ViewDescriptor | None,
    x: str | None = None,
    y: list[str] | None = None,
) -> dict[str, Any]:
    """The node's open_view arguments, from the plain arguments and a view descriptor."""
    args: dict[str, Any] = {
        "path": path,
        "scene": scene,
        "growing": growing,
        "new": new,
    }
    if x is not None:
        args["x"] = x
    if y is not None:
        args["y"] = list(y)
    if view is None:
        return args
    if path is not None and path != view.path:
        raise ToolError(
            f"open_view got path {path} and a view descriptor for {view.path}; give "
            "one of them. [bad_arguments]"
        )
    args.update(
        path=view.path,
        growing=growing or view.growing,
        format=view.format,
        reader=view.reader,
        reader_properties=view.reader_properties or None,
        descriptor=view.extras(),
    )
    return args


@mcp.tool(
    app=AppConfig(resource_uri=VIEW_URI),
    annotations={
        "title": "Open a ParaView view",
        # new=true starts an empty scene that replaces the saved one for that path.
        **_hints(read_only=False, destructive=True, idempotent=True),
        "openWorldHint": True,
    },
    meta={
        **_data_paths(**{"path": "read", "view.path": "read"}),
        STATE_META: VIEW_STATE,
    },
    tags={"paraview", "scene", "view"},
)
async def open_view(
    ctx: Context,
    path: Annotated[
        str | None,
        Field(
            description="Dataset path on the machine where ParaView runs, or, with "
            "pvserver, on the machine that pvserver runs on. A glob such as "
            "/data/run/step_*.vti opens a file series."
        ),
    ] = None,
    scene: Annotated[
        str | None,
        Field(
            description="A scene id: letters, digits, '.', '_' and '-', e.g. wrf-t2. "
            "One from an earlier open_view restores that "
            "scene, or, while its view is open, makes it the view later tools act "
            "on. A new id opens a scene of its own, e.g. one per variable.",
            pattern=SCENE_ID,
        ),
    ] = None,
    growing: Annotated[
        bool, Field(description="The source is still being written; follow it.")
    ] = False,
    new: Annotated[
        bool, Field(description="Start a fresh scene even if one is saved.")
    ] = False,
    view: Annotated[
        ViewDescriptor | None,
        Field(
            description="A view descriptor: the path or pattern, the format, the "
            "ParaView reader and its properties, and whether the source is still "
            "being written. Use it instead of path when a run reported one."
        ),
    ] = None,
    pvserver: Annotated[
        str | None,
        Field(
            pattern=PVSERVER_ADDRESS,
            description="host:port of a running pvserver to draw this view on, as a "
            "run reported it; the path is then read on that pvserver's machine. "
            "Pass it on each open_view call that joins a pvserver, a scene's "
            "reopen included: a call without it opens where the connector points. "
            "A view on another pvserver opens beside the ones already open; they "
            "stay open.",
        ),
    ] = None,
    x: Annotated[
        str | None,
        Field(
            description="For a table (a CSV a run appends rows to, say), which is "
            "shown as a line chart: the column along the horizontal axis. Default: "
            "its first column."
        ),
    ] = None,
    y: Annotated[
        list[str] | None,
        Field(
            description="For a table's chart: the columns drawn as lines. Default: "
            "every column but x."
        ),
    ] = None,
) -> ToolResult:
    """Open a dataset or restore a saved scene, and show it in a live ParaView view.

    With neither path nor scene, it shows the ParaView session already running
    where ParaView is, or the current scene, or else an empty scene that
    run_scene_script can fill with sources. A growing source is followed: the view
    moves to each new step unless the person has parked it on one. A growing source
    that cannot be read yet (not there yet, or no file of its pattern written whole)
    is waited for while it changes on disk, so open it as soon as the
    run starts. Starting ParaView is reported as progress and can be cancelled; it
    fails only when its start stops making progress. The result says how much of
    a test frame the view really draws.

    Each scene has a view of its own beside the others: another dataset, or the same
    one coloured by another variable (the descriptor's display array), opens a new
    view and leaves the open ones as they are, each at its own step. The other tools
    act on the view opened last; open_view(scene=id) of an open scene makes its view
    the one they act on again. A view is open once: opening a scene that is already
    open opens nothing new, brings its view forward and says already_open. To read a
    view's step or state, call scene_state(scene=id), never open_view.
    """
    global _current
    # Where the path is read follows from this call's own arguments, as the tool's
    # declared paths say: its pvserver, else where the connector points.
    key = _key(pvserver)
    held = _scene_keys.get(scene or "")
    if held is not None and held != key:
        # A scene stays with the node half that shows it. Once that node half has
        # ended (its pvserver's forward moved, say), the scene opens where this call
        # says, and is restored there from its saved state.
        found = _attachers.get(held)
        if found is not None and not await asyncio.to_thread(found.let_go, scene or ""):
            where = f"pvserver={held}" if held else "no pvserver"
            raise ToolError(
                f"Scene {scene} is open {_where_for(held)}, and ParaView there still "
                f"shows it; call open_view with {where} "
                "to show it again, since a call opens where its own pvserver says. "
                "[scene_elsewhere]"
            )
        _scene_keys.pop(scene or "", None)
    chosen = attacher(key)
    summary, link = await run(
        ctx,
        "open_view",
        open_arguments(path, scene, growing, new, view, x, y),
        opening=True,
        key=key,
    )
    _current = key
    _scene_keys[summary["scene"]] = key
    chosen.scene = summary["scene"]
    text = present.scene_text(summary, _where()) + present.drawn_text(
        summary.get("drawn"), summary.get("shown")
    )
    if summary.get("already_open"):
        axes = present.chart_axes(summary) if (x or y) else None
        shown = f"shown again, now as a {axes}," if axes else "shown again"
        text = (
            f"Scene {summary['scene']} is already open in its view; that view is "
            f"{shown} and no new view was opened. Use scene_state(scene=...) to "
            "read a view without opening it.\n" + text
        )
    views = present.views_lines(summary.get("views") or [])
    if len(views) > 2:
        text += "\n" + "\n".join(views)
    reopen: dict[str, Any] = {"scene": summary["scene"]}
    if key:
        reopen["pvserver"] = key
    # Each open scene has a port of its own on the node half, so views of different
    # scenes stay open side by side.
    try:
        port = await asyncio.to_thread(
            link.port_for, (summary.get("service") or {}).get("port")
        )
    except ParaViewError as exc:
        raise _fail(exc) from exc
    chosen.remember(summary["scene"], (summary.get("service") or {}).get("port"), port)
    return ToolResult(
        content=[_text(text)],
        structured_content={
            "scene": summary["scene"],
            "already_open": bool(summary.get("already_open")),
            "summary": summary,
            # A view drawn where the connector pointed hands this back to view_status,
            # so a connector changed since then ends the view with that reason.
            **({} if key else {"connector_pvserver": chosen.settings.pvserver or ""}),
        },
        meta={
            SERVICE_META: {"port": port, "token": link.token},
            REOPEN_META: {"arguments": reopen},
        },
    )


@mcp.tool(
    annotations={
        "title": "Build the ParaView scene",
        # Any paraview.simple code: it can delete objects or write files.
        **_hints(read_only=False, destructive=True, idempotent=False),
    },
    tags={"paraview", "scene", "script"},
)
async def run_scene_script(
    ctx: Context,
    code: Annotated[
        str,
        Field(
            description="Python using paraview.simple, run inside the open scene. It sees "
            "`simple` (and its names, e.g. Contour, OpenDataFile, Show, ColorBy), `view` "
            "(the scene's render view: show things in it, never make another), "
            "`objects` (the scene's objects by id or label, e.g. objects['o1']) and "
            "`folder` (the scene's folder, for files it writes)."
        ),
    ],
    label: Annotated[
        str | None, Field(description="A short name for this step, e.g. 'isobars'.")
    ] = None,
) -> str:
    """Build or change the scene with a ParaView script: readers (a second dataset too),
    filters, colours, anything paraview.simple can do. It runs in the scene the person
    sees, so the live view, captures and the saved scene include what it makes. It applies
    whole or not at all; a failing script leaves nothing behind. The step is saved with the
    scene and replayed when the scene is restored. Names are those of the ParaView that
    runs it: ParaView 6 colour presets drop " (matplotlib)" (either form works), and a
    scalar bar's range labels are AddRangeLabels. A field's colour range defaults to the
    2nd to 98th percentile of the values shown, so extremes do not wash out the rest; a
    range the script sets (RescaleTransferFunction, e.g. from measure_field) is kept.

    A body's real surface reads better than a contour of its mask: the mask shows what
    the grid resolved, in steps of one cell. When the run made the body as geometry (an
    STL, say), open that file here, or pass it in open_view's descriptor geometry, and
    keep a mask contour for checking the mask against it. For a view that shows a run
    evolving, a contour of a vortex measure the run writes (vorticity, Q) or a slice
    across the wake downstream usually changes more than a fixed plane through a region
    that settles; measure_over_time on the shown object says whether it still does."""
    result, _ = await run(ctx, "run_scene_script", {"code": code, "label": label})
    return present.script_text(result, _where())


# The tools that move through time and the camera, then those that read the scene
# and write out what it shows; importing them here registers them in this place in
# the tool list.
from . import controls, outputs  # noqa: F401


@mcp.tool(
    app=AppConfig(visibility=["app"]),
    annotations={
        "title": "Check the live view's ParaView",
        **_hints(read_only=True, destructive=False, idempotent=True),
    },
    tags={"paraview", "view"},
)
def view_status(
    scene: Annotated[
        str | None, Field(description="The scene id the view shows.")
    ] = None,
    connector_pvserver: Annotated[
        str | None,
        Field(
            description="For a view drawn where the connector pointed: the pvserver "
            "the connector named when the view opened ('' for none), as open_view "
            "returned it."
        ),
    ] = None,
    page_status: Annotated[
        int | None,
        Field(
            description="The HTTP status the host answered for ParaView's page when "
            "it did not serve it, so the view left it out."
        ),
    ] = None,
    picture: Annotated[
        str | None,
        Field(
            description="The last picture the view showed (a PNG data URL), handed "
            "over once when its link closed."
        ),
    ] = None,
    shows_picture: Annotated[
        bool,
        Field(description="Whether the view already shows a picture."),
    ] = False,
) -> ToolResult:
    """For the live view: whether the ParaView behind it still runs, and if it went,
    why. A view whose page cannot reach ParaView asks this, so it shows the reason
    instead of drawing nothing. A node half that went while its pvserver runs is
    started again with its scenes; this says each try. Its text is for the agent;
    its reason (a kind and its facts) is what the view words for the person.

    The last picture a view handed over is kept here for its scene and given back
    while ParaView rejoins or once it went, so the view, loaded again then, still
    shows what the scene last showed."""
    held = scene or ""
    if isinstance(picture, str) and picture.startswith("data:image/png;base64,"):
        _view_pictures[held] = picture
    key = _scene_keys.get(scene or "", _current)
    if key in _attachers:
        status = _attachers[key].status(scene)
    else:
        status = _connector_moved(connector_pvserver) or {
            "state": "closed",
            "text": "No ParaView node half is open.",
        }
    if page_status:
        status = dict(status)
        status["text"] += (
            f" The view's page from ParaView's node half did not load: the host "
            f"answered HTTP {page_status} for it"
            + (
                ", though the node half answers here, so the host's path to it is down."
                if status["state"] in ("running", "busy")
                else "."
            )
        )
    if (
        status["state"] in ("relaunching", "lost")
        and not shows_picture
        and held in _view_pictures
    ):
        status = dict(status, picture=_view_pictures[held])
    return ToolResult(content=[_text(status["text"])], structured_content=status)


def _connector_moved(shown: str | None) -> dict[str, Any] | None:
    """Why a view drawn where the connector pointed has ended, when the connector
    names another pvserver now (``shown`` is the one it named then), else None.

    The host starts these tools again on a changed connector value, so the view's
    node half went with the tools that had it, and nothing joins ``shown`` again.
    """
    if shown is None:
        return None
    now = from_environment().pvserver or ""
    if now == shown:
        return None
    was = f"the pvserver at {shown}" if shown else "no pvserver"
    if now:
        change = f"now names the pvserver at {now}, not {was} this view showed"
        reason = {"kind": "connector_moved", "pvserver": now}
    else:
        change = f"no longer names a pvserver (its value was cleared; it named {was})"
        reason = {"kind": "connector_cleared"}
    return {
        "state": "lost",
        "code": "connector_changed",
        "text": f"The paraview connector {change}, so ParaView for this view was "
        "closed with that change and this view has ended. The scenes are saved: "
        "open_view on a running pvserver opens them again.",
        "reason": reason,
    }


@mcp.tool(
    app=AppConfig(visibility=["app"]),
    annotations={
        "title": "Stop reconnecting the live view",
        **_hints(read_only=False, destructive=False, idempotent=True),
    },
    tags={"paraview", "view"},
)
def stop_view_relaunch(
    scene: Annotated[
        str | None, Field(description="The scene id the view shows.")
    ] = None,
) -> ToolResult:
    """For the live view: stop starting ParaView's gone node half again. The scenes
    stay saved; open_view(scene=id) starts it and opens one again."""
    key = _scene_keys.get(scene or "", _current)
    found = _attachers.get(key)
    going = found.stop_relaunch() if found is not None else False
    text = (
        "Stopped starting ParaView again. The scene is saved; opening the view "
        "again starts it."
        if going
        else "ParaView was not being started again."
    )
    return ToolResult(
        content=[_text(text)], structured_content={"stopped": going, "text": text}
    )


@mcp.resource(
    VIEW_URI,
    name="paraview_view",
    description="The live ParaView view: trame, framed through the host's service route.",
    mime_type="text/html;profile=mcp-app",
    app=AppConfig(prefers_border=False),
)
def view_resource() -> str:
    """The view page."""
    return resources.files("paraview_mcp").joinpath("view.html").read_text("utf-8")


@mcp.prompt(tags={"paraview", "workflow"})
def explore_dataset(path: str) -> list[Message]:
    """Open a dataset in a live ParaView view, measure it, and show what it holds."""
    return [
        Message(
            f"Open {path} in ParaView with open_view (the path is on the machine where "
            "ParaView runs, or on a joined pvserver's machine) and call scene_state to see its fields, time steps and "
            "bounds. For the main fields, read exact numbers with measure_field before "
            "describing them, colour the scene by the most informative one with "
            "run_scene_script, and capture the view to check what it shows. Report the "
            "scene id so the scene can be reopened, and keep every claim to what the "
            "measurements and the capture support."
        )
    ]


def _warm_client() -> None:
    """Start fetching the ParaView this machine lacks (the version a joined server
    needs, or with none named the one the attach will choose), so the first attach
    waits less."""
    import shutil

    from . import client, native
    from .errors import ParaViewError

    settings = from_environment()
    if settings.target.remote:
        return
    found = shutil.which("pvpython")
    want = settings.version
    if not want:
        want = None if found or settings.pvserver else client.choose()
        if not want:
            return
    if found and client.series(native.version_of(found)) == client.series(want):
        return
    # The newest build of the series: an older one fetched here keeps serving
    # until it is in, and later attaches move to it.
    want = client.newest_of(want)
    if client.installed(want):
        return
    try:
        client.start(want)
    except ParaViewError:
        pass  # the attach reports it


def main() -> None:
    import threading

    threading.Thread(target=_warm_client, daemon=True).start()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
