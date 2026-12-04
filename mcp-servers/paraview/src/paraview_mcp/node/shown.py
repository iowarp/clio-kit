"""What a picture just rendered shows, in the data's own terms.

A capture, a figure or an animation's frame is drawn at the view's time. On a file
series that time is one of its files, and on a growing series newer files may have
come since. ``frame_shown`` says which: the shown time and its step, and for each
reader of the scene that has time, which of its files (frame ``j`` of ``m``) it read
for this picture, with how many newer files the follow has found on disk and not yet
read. Data without time says nothing of time.

The file is ParaView's own answer: a file series reader's ``FileNameInfo`` is the file
its last read used, and the picture's render just read it at the view's time. A reader
without that property (one file with its own steps, a PVD collection) is placed by its
own time steps instead. Over a joined pvserver the answer is one round trip per reader.
"""

from __future__ import annotations

import bisect
import time
from typing import Any

from .disk import is_pattern


def _names(proxy: Any) -> list[str]:
    names = proxy.ListProperties()
    key = "FileNames" if "FileNames" in names else "FileName"
    if key not in names:
        return []
    prop = proxy.GetProperty(key)
    try:
        return [str(prop[i]) for i in range(len(prop))]
    except TypeError:
        value = prop.GetData()
        return [str(value)] if value else []


def _values(proxy: Any) -> list[float]:
    try:
        values = proxy.TimestepValues
    except AttributeError:
        return []
    if values is None:
        return []
    if isinstance(values, (int, float)):
        return [float(values)]
    return [float(v) for v in values]


def _step(values: list[float], when: float) -> int:
    """The step a reader shows at time ``when``: the last at or before it, as
    ParaView's readers choose (the first before their first step)."""
    return max(0, bisect.bisect_right(values, when) - 1)


def _same(a: str, b: str) -> bool:
    return a == b or a.replace("\\", "/") == b.replace("\\", "/")


class SceneShown:
    """Mixed into the engine: what the picture just rendered shows."""

    view: Any
    proxies: dict[str, Any]
    readers: Any
    scene: dict[str, Any] | None
    checked_at: float
    _disk_seen: dict[str, Any]
    _growth: dict[str, Any]
    _replay: int | None

    # Provided by the engine.
    def timesteps(self) -> list[float]:
        raise NotImplementedError

    def charting(self) -> bool:
        raise NotImplementedError

    def chart_summary(self) -> dict[str, Any]:
        raise NotImplementedError

    def frame_shown(self) -> dict[str, Any]:
        """What the view's last render shows: call it right after the render."""
        scene = self.scene
        if scene is None:
            return {"steps": 0}
        if self.charting():
            return {**self.chart_summary(), "chart": True}
        steps = self.timesteps()
        shown: dict[str, Any] = {"steps": len(steps)}
        when = float(self.view.ViewTime) if steps else 0.0
        if steps:
            index = _step(steps, when)
            shown.update(
                index=index,
                time=steps[index],
                latest_time=steps[-1],
                newer_steps=len(steps) - 1 - index,
                follow_latest=bool(scene["time"].get("follow_latest", True)),
                catching_up=self._replay is not None,
            )
        growing = bool((scene.get("dataset") or {}).get("growing"))
        files = []
        for item in scene.get("objects", []):
            proxy = self.proxies.get(item["id"])
            if proxy is None or item.get("kind") not in ("reader", "geometry"):
                continue
            entry = self._reader_frame(item, proxy, when, growing)
            if entry:
                files.append(entry)
        if files:
            shown["files"] = files
        return shown

    def _reader_frame(
        self, item: dict[str, Any], proxy: Any, when: float, growing: bool
    ) -> dict[str, Any] | None:
        names = _names(proxy)
        values = _values(proxy)
        series = growing and is_pattern(str(item.get("path") or ""))
        if not names or (len(names) < 2 and len(values) < 2 and not series):
            # One file without time: a picture of it has no frame to name.
            return None
        entry: dict[str, Any] = {
            "object": item["id"],
            "label": item.get("label") or item.get("type") or item["id"],
        }
        current = self._current_file(proxy)
        at = next(
            (i for i, n in enumerate(names) if current and _same(n, current)), None
        )
        if len(names) > 1 or series:
            if at is None and len(values) == len(names) and values:
                at = _step(values, when)
            if at is None:
                entry.update(file=current or None, frames=len(names))
            else:
                entry.update(file=names[at], frame=at + 1, frames=len(names))
        else:
            # One file holding its own steps.
            entry["file"] = names[0]
            if values:
                entry.update(step=_step(values, when) + 1, file_steps=len(values))
        if series:
            entry.update(self._unread(item, proxy))
        return entry

    @staticmethod
    def _current_file(proxy: Any) -> str:
        if "FileNameInfo" not in proxy.ListProperties():
            return ""
        proxy.UpdatePropertyInformation()
        value = proxy.GetProperty("FileNameInfo").GetData()
        return str(value or "")

    def _unread(self, item: dict[str, Any], proxy: Any) -> dict[str, Any]:
        """Newer files of a growing pattern the follow found on disk and has not
        read yet (still being written, or read at its next re-read), from its last
        look: no extra look at the disk."""
        source = self.readers.of(proxy)
        if source is not None:
            seen = source.state.get("_disk_seen")
            read = source.state.get("_growth")
            looked = source.checked_at
        else:
            seen = self._disk_seen.get(item["id"])
            read = self._growth.get(item["id"])
            looked = self.checked_at
        if not isinstance(seen, (tuple, list)) or not looked:
            return {}
        have = {entry[0] for entry in read or () if isinstance(entry, (tuple, list))}
        unread = [entry[0] for entry in seen if entry[0] not in have]
        return {
            "unread": len(unread),
            "unread_files": unread[-3:],
            "looked_ago": round(max(0.0, time.monotonic() - looked), 1),
        }
