"""A table's scene: a line chart of its columns, redrawn as rows arrive.

A reader whose output is a table (a CSV a run appends rows to, a log of values
over time) has no geometry to draw, so its scene is shown in a chart view rather
than the render view: one column along x, the others as lines. Any reader that
makes a table is shown this way; nothing here knows a file format.

A growing table grows by rows, not time steps. A chart following it takes in each
new row; a parked chart keeps the x range it had and counts the rows since.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .errors import CommandError
from .frames import FrameClock

TABLE = "vtkTable"


def is_table(proxy: Any) -> bool:
    """Whether ``proxy``'s output is a table."""
    proxy.UpdatePipeline()
    info = proxy.GetDataInformation()
    return str(info.GetDataSetTypeAsString()) == TABLE


def rows(proxy: Any) -> int:
    proxy.UpdatePipeline()
    return int(proxy.GetDataInformation().GetNumberOfRows())


def columns(proxy: Any) -> list[str]:
    """The table's columns in its own order (a CSV's, left to right). ParaView's data
    information lists them sorted, so the table itself is read for the order; its
    sorted list is the fallback."""
    try:
        from paraview import servermanager

        table = servermanager.Fetch(proxy)
        found = [str(table.GetColumnName(i)) for i in range(table.GetNumberOfColumns())]
        if found:
            return found
    except Exception as exc:  # noqa: BLE001 - the sorted names still serve
        print(f"table columns: {exc}", flush=True)
    rows_info = proxy.GetDataInformation().GetRowDataInformation()
    return [
        str(rows_info.GetArrayInformation(i).GetName())
        for i in range(rows_info.GetNumberOfArrays())
    ]


def column_range(proxy: Any, name: str | None) -> list[float] | None:
    """The values ``name`` runs over, or the row indices with no x column."""
    if not name:
        count = rows(proxy)
        return [0.0, float(max(0, count - 1))] if count else None
    rows_info = proxy.GetDataInformation().GetRowDataInformation()
    for i in range(rows_info.GetNumberOfArrays()):
        array = rows_info.GetArrayInformation(i)
        if str(array.GetName()) == name:
            low, high = array.GetComponentRange(0)
            return [float(low), float(high)]
    return None


def make_view(simple: Any) -> Any:
    """A line chart view the time keeper leaves alone, as the render view is."""
    view = simple.CreateView("XYChartView")
    keeper = simple.GetTimeKeeper()
    try:
        keeper.Views = [v for v in keeper.Views if v != view]
    except Exception as exc:  # noqa: BLE001 - an older keeper only slows a view
        print(f"time keeper: {exc}", flush=True)
    names = view.ListProperties()
    if "ShowLegend" in names:
        view.ShowLegend = 1
    return view


class SceneChart:
    """Mixed into the engine: the chart view a table's scene is shown in."""

    simple: Any
    view: Any
    scene: dict[str, Any] | None
    proxies: dict[str, Any]
    frames: Any
    _render_view: Any
    _render_frames: Any
    _chart_view: Any
    _chart_frames: Any

    # Provided by the engine.
    require_scene: Callable[[], dict[str, Any]]

    def charting(self) -> bool:
        """Whether the scene is shown as a chart."""
        return self._chart_view is not None and self.view is self._chart_view

    def use_view(self, kind: str) -> None:
        """Show the scene in the render view (``render``) or the chart view
        (``chart``). The app gives the browser the view the engine draws in."""
        if kind == "chart":
            if self._chart_view is None:
                self._chart_view = make_view(self.simple)
                self._chart_frames = FrameClock(self._chart_view)
            view, frames = self._chart_view, self._chart_frames
        else:
            view, frames = self._render_view, self._render_frames
        if self.view is not view:
            self.view, self.frames = view, frames
            self.simple.SetActiveView(view)
        if self.scene is not None:
            self.scene["view"]["kind"] = kind

    def table_rows(self) -> int:
        """The rows of the table the chart is drawn from."""
        root = manifest_root(self.scene) if self.scene is not None else None
        proxy = self.proxies.get(root["id"]) if root else None
        return rows(proxy) if proxy is not None else 0

    def _chart_columns(self, proxy: Any) -> list[str]:
        return columns(proxy)

    def show_chart(self, item: dict[str, Any], proxy: Any, apply: bool) -> None:
        """Show one table as lines: column ``x`` along the axis (the first column by
        default; none means the row index) and the ``y`` columns (default: the rest)."""
        display = item.setdefault("display", {})
        rep = self.simple.Show(proxy, self.view)
        if not apply:
            display.clear()
            display.update(visible=True, representation="Line")
        if not display.get("y"):
            names = self._chart_columns(proxy)
            if names:
                if not display.get("x"):
                    display["x"] = names[0]
                display["y"] = [n for n in names if n != display["x"]]
        x = display.get("x")
        rep.UseIndexForXAxis = 0 if x else 1
        if x:
            rep.XArrayName = x
        if display.get("y") is not None:
            rep.SeriesVisibility = list(display["y"])
        y = list(display.get("y") or [])
        self.view.BottomAxisTitle = x or "row"
        # Several lines share the left axis; the legend names them instead.
        self.view.LeftAxisTitle = y[0] if len(y) == 1 else ""
        if not display.get("visible", True):
            self.simple.Hide(proxy, self.view)

    def choose_axes(self, x: str | None, y: list[str] | None) -> None:
        """open_view's x and y: the columns of the scene's chart."""
        if x is None and y is None:
            return
        root = manifest_root(self.require_scene()) if self.charting() else None
        if root is None:
            raise CommandError(
                "not_a_chart",
                "x and y choose a chart's columns; this scene is drawn in a render "
                "view, as its data is not a table.",
            )
        self.set_axes(root, x, y)
        self.show_chart(root, self.proxies[root["id"]], apply=True)

    def set_axes(
        self, item: dict[str, Any], x: str | None, y: list[str] | None
    ) -> None:
        """Choose the chart's columns, checked against the table's."""
        if not self.charting():
            raise CommandError(
                "not_a_chart",
                "x and y choose a chart's columns; this scene is drawn in a render "
                "view, as its data is not a table.",
            )
        names = self._chart_columns(self.proxies[item["id"]])
        wanted = ([x] if x else []) + list(y or [])
        unknown = [n for n in wanted if n not in names]
        if unknown:
            raise CommandError(
                "unknown_column",
                f"The table has no column {', '.join(map(repr, unknown))}. Its "
                f"columns: {', '.join(names) or 'none yet'}.",
            )
        display = item.setdefault("display", {})
        if x is not None:
            display["x"] = x
        if y is not None:
            display["y"] = list(y)
        elif x is not None:
            display["y"] = [n for n in names if n != x]

    def chart_time(self, scene: dict[str, Any]) -> None:
        """A followed chart takes in every row; a parked one keeps its x range."""
        time_state = scene["time"]
        time_state["index"] = 0
        view = self.view
        span = time_state.get("x_range")
        if time_state.get("follow_latest", True) or not span:
            view.BottomAxisUseCustomRange = 0
            return
        view.BottomAxisUseCustomRange = 1
        view.BottomAxisRangeMinimum = float(span[0])
        view.BottomAxisRangeMaximum = float(span[1])

    def chart_summary(self) -> dict[str, Any]:
        scene = self.require_scene()
        time_state = scene["time"]
        count = self.table_rows()
        follow = bool(time_state.get("follow_latest", True))
        return {
            "steps": 0,
            "chart": True,
            "rows": count,
            "follow_latest": follow,
            "newer_rows": 0
            if follow
            else max(0, count - int(time_state.get("rows_at") or 0)),
            "x_range": None if follow else time_state.get("x_range"),
        }

    def chart_follow(self, latest: bool | None) -> None:
        """set_timestep on a chart: follow the newest rows, or park where it is."""
        scene = self.require_scene()
        time_state = scene["time"]
        if latest is None:
            raise CommandError(
                "chart_rows",
                "A table has rows, not time steps: give latest=true to follow the "
                "newest rows, or latest=false to keep the chart where it is.",
            )
        if latest:
            time_state.update(follow_latest=True, x_range=None, rows_at=None)
            return
        root = manifest_root(scene)
        proxy = self.proxies.get(root["id"]) if root else None
        x = (root.get("display") or {}).get("x") if root else None
        span = column_range(proxy, x) if proxy is not None else None
        time_state.update(follow_latest=False, x_range=span, rows_at=self.table_rows())

    def chart_state(self) -> dict[str, Any]:
        """What the chart draws: its columns and rows, for the agent's text."""
        scene = self.require_scene()
        root = manifest_root(scene) or {}
        display = root.get("display") or {}
        return {
            "x": display.get("x"),
            "y": list(display.get("y") or []),
            **self.chart_summary(),
        }


def manifest_root(scene: dict[str, Any]) -> dict[str, Any] | None:
    """The scene's first object, the table its chart is drawn from."""
    objects = [o for o in scene.get("objects") or [] if o.get("kind") != "script"]
    return objects[0] if objects else None
