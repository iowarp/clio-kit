"""Plain-text summaries of node half results, for the agent to read."""

from __future__ import annotations

from typing import Any


def _num(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _range(values: list[float] | None) -> str:
    if not values:
        return "?"
    return f"[{_num(values[0])}, {_num(values[1])}]"


def object_line(item: dict[str, Any]) -> str:
    display = item.get("display") or {}
    data = item.get("data") or {}
    parts = [f"{item['id']} {item.get('label') or item.get('type')}"]
    detail = [str(item.get("type") or item.get("kind"))]
    if item.get("kind") == "geometry":
        detail.append(f"geometry from {item.get('path')}, in the data's coordinates")
    if item.get("input"):
        detail.append(f"from {item['input']}")
    if item.get("by"):
        detail.append(f"made by script {item['by']}")
    if not display.get("visible", True):
        detail.append("hidden")
    elif display.get("representation") == "Line":
        detail.append(chart_line(display))
    else:
        detail.append(str(display.get("representation", "?")))
        color = display.get("color_by")
        if color:
            component = display.get("color_component")
            which = "" if component is None else f" component {component}"
            colormap = f" ({display['colormap']})" if display.get("colormap") else ""
            detail.append(f"coloured by {color[1]}{which}{colormap}")
            if display.get("color_range"):
                low, high = display["color_range"]
                detail.append(f"colour range {_num(low)} to {_num(high)} set by hand")
            elif display.get("auto_range"):
                low, high = display["auto_range"]
                text = f"colour range {_num(low)} to {_num(high)}, the 2nd to 98th "
                text += "percentile of the values shown"
                if display.get("data_range"):
                    whole = display["data_range"]
                    text += f" (they run {_num(whole[0])} to {_num(whole[1])})"
                detail.append(text)
            elif display.get("range_mode") == "data":
                detail.append("colour range the data's full range")
            if display.get("scalar_bar"):
                detail.append("colour legend shown")
        elif display.get("solid_color"):
            detail.append("solid colour " + _hex(display["solid_color"]))
        if display.get("opacity", 1.0) < 1.0:
            detail.append(f"opacity {_num(float(display['opacity']))}")
    if "rows" in data:
        detail.append(f"a table of {data['rows']} rows")
    elif data:
        detail.append(f"{data.get('points', 0)} points, {data.get('cells', 0)} cells")
    parts.append(f"({', '.join(detail)})")
    arrays = data.get("arrays") or []
    if arrays:
        parts.append(
            "fields: "
            + "; ".join(
                f"{a['name']} {a['association'].lower()}"
                + (f" {a['components']}-component" if a["components"] > 1 else "")
                + f" range {_range(a['range'])}"
                for a in arrays
            )
        )
    return " ".join(parts)


def chart_line(display: dict[str, Any]) -> str:
    x = display.get("x") or "the row index"
    y = ", ".join(display.get("y") or []) or "no columns"
    return f"line chart of {y} against {x}"


def chart_axes(summary: dict[str, Any]) -> str | None:
    """The scene's chart line, if it is drawn as a chart."""
    for item in summary.get("objects") or []:
        display = item.get("display") or {}
        if display.get("representation") == "Line":
            return chart_line(display)
    return None


def time_line(time_state: dict[str, Any]) -> str:
    if time_state.get("chart"):
        rows = int(time_state.get("rows") or 0)
        if time_state.get("follow_latest", True):
            return f"Rows: {rows}, the chart following the newest row."
        return (
            f"Rows: {rows}, the chart parked on x {_range(time_state.get('x_range'))}; "
            f"{time_state.get('newer_rows', 0)} newer row(s)."
        )
    steps = int(time_state.get("steps") or 0)
    if steps <= 1:
        return "Time: one step." if steps == 1 else "Time: the data has no time steps."
    line = (
        f"Time: step {time_state['index'] + 1} of {steps} "
        f"(time {_num(time_state['time'])})"
    )
    if time_state.get("catching_up"):
        return line + ", catching up from the first step, then following the latest."
    if time_state.get("follow_latest"):
        return line + ", following the latest step."
    return (
        line
        + f", parked; {time_state.get('newer_steps', 0)} newer step(s), latest time "
        f"{_num(time_state.get('latest_time'))}."
    )


def view_line(view: dict[str, Any]) -> str:
    mode = view.get("mode", "local")
    size = view.get("geometry_mb")
    threshold = view.get("threshold_mb")
    how = (
        "drawn in the browser (local rendering)"
        if mode == "local"
        else "drawn by ParaView and sent as images (remote rendering)"
    )
    extra = ""
    if view.get("reason") == "chart":
        return f"View: a line chart, drawn by ParaView and sent as images{frame_note(view)}."
    if size is not None and threshold is not None:
        extra = f"; geometry {size:.2f} MB, remote render threshold {threshold:g} MB"
    if mode == "remote" and view.get("reason") == "volume" and not view.get("pinned"):
        extra += "; a volume is shown, which only ParaView draws"
    if mode == "remote" and view.get("reason") == "slice" and not view.get("pinned"):
        extra += "; an image slice is shown, which only ParaView draws"
    if mode == "remote" and view.get("reason") == "growing" and not view.get("pinned"):
        extra += "; the source is growing, so each new step arrives as one image"
    if view.get("pinned"):
        extra += "; chosen by hand in the view"
    return f"View: {how}{extra}{frame_note(view)}."


#: A frame slower than this is reported, with what makes it slow when that is known.
SLOW_FRAME_SECONDS = 2.0


def frame_note(view: dict[str, Any]) -> str:
    """How long the last frame took, when slow; and why, when a volume's grid explains it."""

    seconds = view.get("frame_seconds")
    if seconds is None or seconds < SLOW_FRAME_SECONDS:
        return ""
    note = f"; its frames take up to {seconds:g} s each to draw"
    grids = [g for g in view.get("volume_grids") or [] if g != "vtkImageData"]
    if grids and view.get("mode") == "remote":
        note += (
            f", because ParaView draws a volume of a {grids[0]} far more slowly than one "
            "of an image grid: a ResampleToImage of it draws the same volume much faster"
        )
    return note


def scene_text(summary: dict[str, Any], where: str) -> str:
    """The agent-facing description of a scene."""
    lines = []
    restored = " (restored from its saved manifest)" if summary.get("restored") else ""
    dataset = summary.get("dataset") or {}
    source = dataset.get("path") or (
        f"the ParaView session at {dataset['session']}"
        if dataset.get("session")
        else ""
    )
    lines.append(f"Scene {summary['scene']} {where}{restored}: {source}.")
    if not source:
        lines[-1] = (
            f"Scene {summary['scene']} {where}{restored}: an empty scene; "
            "add sources with run_scene_script."
        )
    if dataset.get("growing"):
        grows = "rows" if (summary.get("time") or {}).get("chart") else "steps"
        lines.append(
            f"The source is marked as still growing; new {grows} are picked up."
        )
    for note in ("reader_note", "display_note", "geometry_note"):
        if dataset.get(note):
            lines.append(dataset[note])
    lines.append("Objects:")
    for item in summary.get("objects") or []:
        lines.append(f"- {object_line(item)}")
    for step in summary.get("scripts") or []:
        made = ", ".join(step.get("made") or []) or "nothing kept"
        lines.append(
            f"Script {step['id']} {step.get('label')} ({step.get('lines')} lines) made {made}; "
            "it is replayed when the scene is restored."
        )
    lines.append(time_line(summary.get("time") or {}))
    lines.append(view_line(summary.get("view") or {}))
    selection = summary.get("selection")
    if selection:
        lines.append(selection_line(selection))
    lines.append(
        f"Pass scene={summary['scene']!r} to open_view to reopen exactly this scene."
    )
    return "\n".join(lines)


def selection_line(selection: dict[str, Any] | None) -> str:
    if not selection:
        return "Nothing is picked."
    values = ", ".join(
        f"{k}={_num(v) if not isinstance(v, list) else [_num(x) for x in v]}"
        for k, v in (selection.get("point_values") or {}).items()
    )
    position = ", ".join(_num(c) for c in selection.get("point") or [])
    return (
        f"Picked: point {selection.get('point_id')} of {selection.get('object')} "
        f"({selection.get('label')}) at ({position}); values: {values or 'none'}."
    )


def measure_text(result: dict[str, Any]) -> str:
    head = (
        f"{result['field']} ({result['association'].lower()}, "
        f"{result['component']}) on {result['object']} {result.get('label') or ''}"
    ).strip()
    if "min" not in result:
        return f"{head}: {result.get('message', 'no values')}"
    hist = result["histogram"]
    bins = ", ".join(
        f"[{_num(lo)}, {_num(hi)}): {count}"
        for lo, hi, count in zip(hist["edges"][:-1], hist["edges"][1:], hist["counts"])
    )
    if result.get("median") is not None:
        median = f"median {_num(result['median'])}"
    elif result.get("median_between"):
        low, high = result["median_between"]
        median = (
            f"median in [{_num(low)}, {_num(high)}) ({result.get('median_note', '')})"
        )
    else:
        median = "median not known"
    return (
        f"{head}: {result['finite']} finite of {result['count']} values; "
        f"min {_num(result['min'])}, max {_num(result['max'])}, mean "
        f"{_num(result['mean'])}, {median}, std "
        f"{_num(result['std'])}.\nHistogram: {bins}."
    )


#: Lines of a series written out in text; the structured result has every step.
SERIES_LINES = 40


def series_text(result: dict[str, Any]) -> str:
    """A field's statistics at each time step."""
    series = result.get("series") or []
    head = (
        f"{result['field']} ({str(result.get('association') or '?').lower()}, "
        f"{result.get('component')}) on {result['object']} {result.get('label') or ''}"
    ).strip()
    if not series:
        return f"{head}: no step was measured."
    lines = [f"{head}, over {len(series)} of {result.get('steps', 0)} step(s):"]
    every = max(1, -(-len(series) // SERIES_LINES))
    shown = series[::every]
    for row in shown:
        where = f"step {row['index'] + 1}" + (
            f" (time {_num(row['time'])})" if row.get("time") is not None else ""
        )
        if "min" not in row:
            lines.append(f"- {where}: {row.get('message', 'no values')}")
            continue
        lines.append(
            f"- {where}: min {_num(row['min'])}, max {_num(row['max'])}, mean "
            f"{_num(row['mean'])}, std {_num(row['std'])}"
        )
    if every > 1:
        lines.append(
            f"Every {every}th step is written here; the structured result has all of them."
        )
    return "\n".join(lines)


def views_lines(views: list[dict[str, Any]]) -> list[str]:
    """Every open view, its scene and step: one view per scene, read without reopening."""
    if not views:
        return []
    lines = [f"Open views ({len(views)}), one per scene:"]
    for view in views:
        colour = ", ".join(str(c) for c in view.get("color_by") or [])
        time_state = view.get("time") or {}
        lines.append(
            f"- {view['scene']}"
            + (" (the current view)" if view.get("current") else "")
            + (f", coloured by {colour}" if colour else "")
            + (f", {view['view_mode']} rendering" if view.get("view_mode") else "")
            + ". "
            + (time_line(time_state) if time_state else "Time: not drawn yet.")
        )
    return lines


def changes_lines(changes: list[dict[str, Any]]) -> list[str]:
    """The newest scene changes, and whether the person or the agent made them."""
    if not changes:
        return []
    return ["Recent changes, oldest first:"] + [
        f"- {c.get('at', '')} by the {c.get('by', 'agent')}: {c.get('text', '')}"
        for c in changes
    ]


def camera_text(camera: dict[str, Any]) -> str:
    projection = " Parallel projection." if camera.get("parallel_projection") else ""
    return (
        "Camera: position ("
        + ", ".join(_num(v) for v in camera["position"])
        + "), focal point ("
        + ", ".join(_num(v) for v in camera["focal_point"])
        + "), view up ("
        + ", ".join(_num(v) for v in camera["view_up"])
        + ")."
        + projection
    )


def chart_text(chart: dict[str, Any]) -> str:
    """What a capture of a table's chart shows."""
    return (
        "Chart: "
        + chart_line({"x": chart.get("x"), "y": chart.get("y")})
        + ". "
        + time_line(chart)
    )


def capture_note(seconds: float | None, view: dict[str, Any]) -> str:
    """How long a capture took to draw, when slow; and why, as for the view."""

    if seconds is None or seconds < SLOW_FRAME_SECONDS:
        return ""
    cause = frame_note({**view, "frame_seconds": seconds}).partition(", because")[2]
    return f" It took {seconds:g} s to draw" + (f", because{cause}." if cause else ".")


def blank_warning(drawn: dict[str, Any] | None) -> str:
    """A lead line when a rendered frame shows nothing but the background."""
    if not drawn or drawn.get("blank") is not True:
        return ""
    why = drawn.get("note") or "the pipeline draws no pixel in it"
    if drawn.get("chart"):
        return (
            f"This chart is blank: {why}. Do not describe a picture; check the "
            "table's columns and rows (scene_state).\n"
        )
    return (
        f"This frame is blank: {why}. Do not describe a picture; check the camera "
        "(fit_camera), what is visible (scene_state) and whether ParaView is still "
        "running.\n"
    )


#: The node's account of the person's view (app.py ``shown``) a result passes on.
SHOWN_KEYS = ("viewers", "frames_shown", "last_frame_age", "lost")


def drawn_text(drawn: dict[str, Any] | None, shown: dict[str, Any] | None) -> str:
    """What a test frame drew, and what the live view's viewers really saw."""
    parts = []
    if drawn:
        fraction = drawn.get("fraction")
        if fraction is None:
            parts.append(
                "Whether the view draws anything is unknown: "
                + str(drawn.get("note") or "the test frame failed")
                + "."
            )
        elif drawn.get("blank"):
            parts.append(
                "A test frame came out blank"
                + (f" ({drawn['note']})" if drawn.get("note") else "")
                + ": nothing shows yet. Do not tell the person a picture is there."
            )
        elif drawn.get("sparse"):
            pixels = drawn.get("pixels")
            parts.append(
                "A test frame draws only thin lines or a few points"
                + (f" ({pixels} pixels)" if pixels else "")
                + ", such as an outline: the data's own cells may not show. Check what "
                "is visible (scene_state) before describing it."
            )
        else:
            parts.append(
                f"A test frame draws data over {fraction * 100:.0f}% of the view."
            )
    if shown:
        if shown.get("lost"):
            parts.append(f"The view stopped: {shown['lost']}.")
        viewers = int(shown.get("viewers") or 0)
        frames = int(shown.get("frames_shown") or 0)
        if frames:
            age = shown.get("last_frame_age")
            parts.append(
                f"{viewers} viewer(s) connected; {frames} picture(s) shown"
                + (f", the last {age:g} s ago" if age is not None else "")
                + "."
            )
        else:
            parts.append(
                f"{viewers} viewer(s) connected; no picture has been shown in the "
                "person's view yet. This capture and any other render made here do "
                "not show that the person sees one."
            )
        if not viewers:
            parts.append(
                "The viewer count is read live: a page that shows this view (the view "
                "on screen in a CLIO window, or one reconnecting after a reload) counts "
                "as soon as it connects, so read scene_state again before concluding "
                "nobody sees it."
            )
    return (" " + " ".join(parts)) if parts else ""


def _hex(rgb: list[float]) -> str:
    return "#" + "".join(f"{round(float(v) * 255):02x}" for v in rgb)


def script_text(result: dict[str, Any], where: str) -> str:
    """What a scene script built, then the scene as it now stands."""
    step = result.get("step") or {}
    added = result.get("added") or []
    head = (
        f"Ran script {step.get('id')} {step.get('label')} ({step.get('lines')} lines) in the "
        f"scene: added {len(added)} object(s)."
    )
    lines = [head] + [f"+ {object_line(item)}" for item in added]
    if not added:
        lines.append("It added no objects (it may have changed existing ones).")
    lines.append(scene_text(result.get("scene") or {}, where))
    return "\n".join(lines)


def _base(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def _file_clause(entry: dict[str, Any]) -> str:
    """Which file of one reader a picture shows, and whether newer ones came."""
    label = f"{entry.get('label')} ({entry.get('object')})"
    name = entry.get("file") or "a file ParaView did not name"
    if "frame" in entry:
        frame, frames = int(entry["frame"]), int(entry["frames"])
        clause = f"{label} frame {frame} of {frames}, {name}"
        notes = [
            "the newest frame read"
            if frame == frames
            else f"{frames - frame} newer frame(s) read"
        ]
    elif "step" in entry:
        clause = f"{label} step {entry['step']} of {entry['file_steps']} in {name}"
        notes = []
    else:
        clause = f"{label} {name}, one of its {entry.get('frames')} files"
        notes = []
    if "unread" in entry:
        age = f"{float(entry.get('looked_ago') or 0):g} s ago"
        unread = int(entry["unread"])
        notes.append(
            f"the follow looked {age} and found {unread} file(s) on disk not read "
            "yet: " + ", ".join(_base(n) for n in entry.get("unread_files") or [])
            if unread
            else f"the follow looked {age} and found no newer file"
        )
    return clause + (f" ({'; '.join(notes)})" if notes else "")


def frame_clauses(frame: dict[str, Any] | None) -> list[str]:
    """What a rendered picture shows, in the data's own terms: the shown time and
    step, and per file series which file. Data without time gives none."""
    if not frame or frame.get("chart"):
        return []
    clauses = []
    steps = int(frame.get("steps") or 0)
    if steps:
        line = f"time {_num(frame['time'])} (step {int(frame['index']) + 1} of {steps}"
        newer = int(frame.get("newer_steps") or 0)
        if steps == 1:
            line += ")"
        elif not newer:
            line += ", the newest step read)"
        else:
            line += (
                f"; {newer} newer step(s) read, the latest at time "
                f"{_num(frame.get('latest_time'))}"
                + (
                    ", the view catching up from the first step"
                    if frame.get("catching_up")
                    else ""
                    if frame.get("follow_latest")
                    else ", the view parked on this step"
                )
                + ")"
            )
        clauses.append(line)
    clauses.extend(_file_clause(entry) for entry in frame.get("files") or [])
    return clauses


def frame_text(frame: dict[str, Any] | None, lead: str = "It shows") -> str:
    clauses = frame_clauses(frame)
    return f" {lead} " + "; ".join(clauses) + "." if clauses else ""


def animation_text(result: dict[str, Any]) -> str:
    """What an exported animation holds, and where it is."""
    first, last = result.get("steps") or [0, 0]
    size = float(result.get("size_bytes") or 0) / 1e6
    return (
        f"Wrote {result.get('path')} on the ParaView machine: {result.get('format')} by "
        f"{result.get('encoder')}, {result.get('frames')} frames (time steps {first + 1} to "
        f"{last + 1}) at {_num(result.get('fps'))} per second, {_num(result.get('seconds'))} s, "
        f"{result.get('width')}x{result.get('height')}, {size:.1f} MB. Frames are rendered in "
        "the scene's own view, as the live view shows them."
        + frame_text(result.get("first_frame"), "Its first frame shows")
        + frame_text(result.get("last_frame"), "Its last frame shows")
    )
