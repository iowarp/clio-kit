"""What is on disk where the data is, read with the standard library alone.

The node half reads a dataset's files to follow a source that is still being
written: what a path or pattern matches, and each file's size and time. In a
built-in session the data is on the node half's machine and these run there. When the node half joins a
pvserver the data is on the server's machine, so the same functions run in the
server's Python (see ``datafs``). Nothing here imports ParaView or another node
module, so this file's source runs on its own.

Shared file systems: a machine that looked a path up before another machine
made it can be told it is not there for a minute or more (NFS caches the miss).
Listing the folder that holds it brings the path in at once. So every operation
run through ``dispatch`` first lists the folders above its path and the path's
own folder (``refresh``), and a pvserver's other ranks list them too, since each
rank's reader opens the files. A rerun that removes and remakes its output is
the usual case. Listing costs little on a local disk. A lookup that still finds
nothing (the path was made between the listing and the look) lists the folder
holding it once more and tries again (``_there``, ``_open``).

A file's size and time can be as old (``os.stat`` answers from the cache, which
some clusters keep for minutes), while opening a file checks it with the server.
So sizes and times are read through an open file (``_fresh``): otherwise a
growing source looks unchanged for minutes.
"""

from __future__ import annotations

import glob
import hashlib
import os
import time
from typing import Any

#: Seconds since its last change before a file a growing pattern matches is read.
#: A writer can take many seconds over one file (a NetCDF history gathered from
#: every rank, a large VTK piece), and a reader that opens it part way fails or
#: reads it short. ``PARAVIEW_FILE_SETTLE`` sets it; 0 reads every file at once.
FILE_SETTLE = float(os.environ.get("PARAVIEW_FILE_SETTLE") or 5.0)


def expand(path: str) -> str:
    """``path`` with ``~`` and variables expanded, made absolute, on this machine."""
    return os.path.abspath(os.path.expanduser(os.path.expandvars(path)))


def is_pattern(path: str) -> bool:
    return any(ch in path for ch in "*?[")


def refresh(path: str, depth: int = 2) -> list[str]:
    """List the ``depth`` folders above ``path``, top down, then ``path`` itself when
    it is a folder, so this machine sees what another machine has made there since
    it last looked. For a pattern, ``path`` is the folder before its first pattern
    part. Returns the folders listed; one that cannot be listed is passed over."""
    if is_pattern(path):
        while is_pattern(path) and os.path.dirname(path) != path:
            path = os.path.dirname(path)
        path = path or os.curdir
    path = os.path.abspath(path)
    folders = []
    above = os.path.dirname(path)
    for _ in range(depth):
        folders.append(above)
        if os.path.dirname(above) == above:
            break
        above = os.path.dirname(above)
    folders.reverse()
    listed = []
    for folder in [*folders, path]:
        if folder == path and not os.path.isdir(path):
            continue
        try:
            os.listdir(folder)
        except OSError:
            continue
        listed.append(folder)
    return listed


def refresh_for(op: str, args: dict[str, Any]) -> list[str]:
    """``refresh`` the path an operation is about to look at, if it has one."""
    path = args.get("path")
    if op == "expand" or not isinstance(path, str) or not path:
        return []
    listed = refresh(path)
    if op == "bp_view":
        # Each rank's reader opens the view, not the output.
        listed += refresh(_view_dir(path), depth=0)
    return listed


def _relist(path: str) -> None:
    """List the folder holding ``path``, so a machine that cached ``path`` as missing
    looks it up again."""
    try:
        os.listdir(os.path.dirname(os.path.abspath(path)))
    except OSError:
        pass


def _there(path: str, test: Any = None) -> bool:
    """``test(path)`` (``os.path.exists`` by default); when it says no, asked once
    more after listing the folder that holds ``path``."""
    test = test or os.path.exists
    if test(path):
        return True
    _relist(path)
    return bool(test(path))


def _open(path: str, flags: int = os.O_RDONLY) -> int:
    """``os.open``; on "no such file", once more after listing the folder that holds
    ``path``."""
    try:
        return os.open(path, flags)
    except FileNotFoundError:
        _relist(path)
        return os.open(path, flags)


def _fresh(path: str) -> os.stat_result:
    """``path``'s size and times as they are now: read through an open handle, which
    a shared file system checks with the server, where ``os.stat`` may answer from
    what this machine saw a while ago. A path that cannot be opened (a folder on
    some systems, no read permission) falls back to ``os.stat``."""
    try:
        handle = _open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise
    except OSError:
        return os.stat(path)
    try:
        return os.fstat(handle)
    finally:
        os.close(handle)


def _stat(path: str) -> tuple[int, int] | None:
    try:
        stat = _fresh(path)
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns)


def disk_key(path: str) -> Any:
    """What is on disk for ``path``, to tell when a source has grown: each matched
    file (or each entry of a folder) with its size and modification time."""
    if is_pattern(path):
        return tuple((name, _stat(name)) for name in sorted(glob.glob(path)))
    if os.path.isdir(path):
        try:
            names = sorted(os.listdir(path))
        except OSError:
            return None
        return tuple((name, _stat(os.path.join(path, name))) for name in names)
    return _stat(path)


def series(path: str) -> dict[str, Any]:
    """A pattern's ``disk_key`` and this machine's clock (nanoseconds), so the
    caller can tell which files changed in the last moments (``fresh_files``)."""
    return {"key": disk_key(path), "now": time.time_ns()}


def fresh_files(key: Any, now: int, settle: float = FILE_SETTLE) -> set[str]:
    """The files of a pattern's ``disk_key`` that changed less than ``settle``
    seconds before ``now``, by the clock of the machine that looked: a writer may
    be part way through them. A time further ahead of that clock than ``settle``
    says nothing (the clocks disagree) and holds no file."""
    fresh = set()
    for name, stat in key or ():
        if stat is not None and -settle < (now - stat[1]) / 1e9 < settle:
            fresh.add(name)
    return fresh


#: BP5's index (``md.idx``): a 64-byte header, then records of a one-byte kind, a
#: little-endian u64 length and that many bytes. A writer map ("w") gives each
#: writer rank's subfile (``data.N``); a step ("s") gives the step's metadata
#: extent in ``md.0`` and, per writer, its flushed data chunks (start, size) and
#: the start of its last chunk, whose size only ``md.0`` holds.
BP5_HEADER = 64
BP5_WRITER_MAP = ord("w")
BP5_STEP = ord("s")
#: Where the views of growing BP5 outputs are kept on the data's machine; the
#: reader opens a view, never the output itself (see ``bp_view``).
VIEW_ROOT = os.environ.get("PARAVIEW_VIEW_DIR") or os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
    "clio-paraview",
    "views",
)
#: Files and when this machine first saw them as they are, to tell a file still
#: being written from one at rest (this module stays loaded in a pvserver).
_QUIET: dict[str, tuple[Any, float]] = {}


def _quiet_for(path: str, stat: Any) -> float:
    """Seconds this machine has seen ``path`` unchanged (``stat`` is its look now)."""
    now = time.monotonic()
    seen = _QUIET.get(path)
    if seen is None or seen[0] != stat:
        _QUIET[path] = (stat, now)
        return 0.0
    return now - seen[1]


def bp5_records(index: bytes) -> list[dict[str, Any]] | None:
    """The step records of a BP5 ``md.idx``, each with where it ends in the index;
    None when this is not a little-endian BP5 index this reading understands. A
    record cut short at the end (the writer is part way through it) is left out."""
    if len(index) < BP5_HEADER or index[37] != 5 or index[36] != 0:
        return None
    position = BP5_HEADER
    subfiles: list[int] = []
    steps: list[dict[str, Any]] = []
    while position + 9 <= len(index):
        kind = index[position]
        length = int.from_bytes(index[position + 1 : position + 9], "little")
        body = position + 9
        if body + length > len(index):
            break
        words = [
            int.from_bytes(index[i : i + 8], "little")
            for i in range(body, body + length, 8)
        ]
        if kind == BP5_WRITER_MAP:
            if len(words) < 3 or len(words) != 3 + words[0]:
                return None
            subfiles = words[3:]
        elif kind == BP5_STEP:
            if len(words) < 3:
                return None
            writers = len(subfiles) or 1
            flushes = words[2]
            if len(words) != 3 + (2 * flushes + 1) * writers:
                return None
            chunks: list[tuple[int, int, int | None]] = []
            at = 3
            for writer in range(writers):
                subfile = subfiles[writer] if subfiles else 0
                for _ in range(flushes):
                    chunks.append((subfile, words[at], words[at + 1]))
                    at += 2
                chunks.append((subfile, words[at], None))
                at += 1
            steps.append(
                {
                    "end": body + length,
                    "metadata": words[0] + words[1],
                    "chunks": chunks,
                }
            )
        else:
            return None
        position = body + length
    return steps


def _complete_steps(
    folder: str, steps: list[dict[str, Any]], settle: float, closed: bool = False
) -> tuple[int, str | None]:
    """How many of ``steps``, in order, this machine can read whole, and why the next
    one is held. A step is whole once ``md.0`` holds its metadata and each subfile
    holds its data. A chunk whose size the index lacks ends where the next chunk of
    that subfile starts; the last one written is taken as whole once its subfile has
    rested ``settle`` seconds, or at once when the writer has ``closed``."""
    if closed:
        settle = 0.0
    sizes: dict[str, int | None] = {}

    def size(name: str) -> int | None:
        if name not in sizes:
            stat = _stat(os.path.join(folder, name))
            sizes[name] = None if stat is None else stat[0]
            if stat is not None:
                quiet = _quiet_for(os.path.join(folder, name), stat)
                sizes[name + "#quiet"] = int(quiet * 1000)
        return sizes[name]

    starts: dict[int, list[int]] = {}
    for step in steps:
        for subfile, start, _size in step["chunks"]:
            starts.setdefault(subfile, []).append(start)
    for values in starts.values():
        values.sort()
    # Every file is looked at now, so each one's rest is timed from this look.
    for subfile in starts:
        size(f"data.{subfile}")
    metadata = size("md.0")
    meta_types = size("mmd.0")
    if meta_types is not None and (sizes.get("mmd.0#quiet") or 0) < settle * 1000:
        return 0, "its first step's types are still being written"
    for count, step in enumerate(steps):
        if metadata is None or metadata < step["metadata"]:
            return count, f"step {count + 1}'s metadata is not all here yet"
        for subfile, start, length in step["chunks"]:
            name = f"data.{subfile}"
            have = size(name)
            if length is not None:
                end, rests = start + length, False
            else:
                later = [s for s in starts[subfile] if s > start]
                end, rests = (later[0], False) if later else (start, True)
            if have is None or have < end:
                return count, f"step {count + 1}'s data is not all here yet"
            if rests and (sizes.get(name + "#quiet") or 0) < settle * 1000:
                return count, f"step {count + 1}'s data is still being written"
    return len(steps), None


def _link(target: str, link: str) -> None:
    """``link`` names ``target``: a symbolic link, or a hard link where a symbolic
    one needs a privilege (Windows)."""
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        os.link(target, link)


def _linked(target: str, link: str) -> bool:
    if os.path.islink(link):
        return os.readlink(link) == target
    try:
        return os.path.samefile(target, link)
    except OSError:
        return False


def _view_dir(path: str) -> str:
    """Where ``bp_view`` keeps the view of the BP output at ``path``: under
    ``VIEW_ROOT``, in a folder named as the output so a reader picked by name
    still fits. ``VIEW_ROOT`` must be a folder every pvserver rank sees (home)."""
    real = os.path.realpath(path)
    name = os.path.basename(real.rstrip(os.sep)) or "data"
    digest = hashlib.sha256(real.encode("utf-8")).hexdigest()[:16]
    return os.path.join(VIEW_ROOT, digest, name)


def bp_view(path: str, settle: float = FILE_SETTLE) -> dict[str, Any] | None:
    """A growing ADIOS2 BP5 output as a reader can open it while it is written.

    A BP5 reader opens a folder by its index: each step the index names, it reads
    from ``md.0`` and the data files. A writer on another node adds a step to the
    index before this machine sees all that step's bytes (shared file systems
    write files back in no set order), and a reader that opens the folder then
    waits a few seconds and fails, which takes ParaView down with it. So the
    reader opens a view instead: a folder of links to the output's files and an
    index of its own that names only the steps this machine can read whole
    (``_complete_steps``). The view moves on as each step lands.

    None when ``path`` is not a BP5 folder. Otherwise the view's ``path`` (None
    when no view can be kept here, with ``why``), how many ``steps`` it shows of
    the ``written`` steps, why the next is ``held``, and a ``key`` that changes
    whenever the view does. A BP output whose index is not there yet, or cannot
    be read yet, has no step to show: a reader that opens it then fails, and some
    take ParaView down with them."""
    index_path = os.path.join(path, "md.idx")
    if not os.path.isdir(path):
        return None
    if not _there(index_path, os.path.isfile):
        if _bp_folder(path):
            return {"path": None, "steps": 0, "held": "its index is not written yet"}
        return None
    try:
        handle = _open(index_path)
        try:
            chunks = []
            while True:
                chunk = os.read(handle, 1 << 20)
                if not chunk:
                    break
                chunks.append(chunk)
        finally:
            os.close(handle)
    except OSError as exc:
        return {
            "path": None,
            "steps": 0,
            "held": f"its index cannot be read yet: {exc}",
        }
    index = b"".join(chunks)
    if len(index) >= 38 and index[37] != 5:
        return None
    if len(index) < BP5_HEADER:
        return {"path": None, "steps": 0, "held": "its index is still being started"}
    steps = bp5_records(index)
    if steps is None:
        return {"path": None, "why": "its index is not one this view can read"}
    # Byte 39: the writer still has the output open.
    closed = len(index) >= 40 and index[39] == 0
    count, held = _complete_steps(path, steps, settle, closed)
    if not steps:
        held = "no step is written yet"
    real = os.path.realpath(path)
    view = _view_dir(path)
    mine = os.path.join(view, "md.idx")
    try:
        with open(mine, "rb") as stream:
            shown = stream.read()
    except OSError:
        shown = b""
    # A step the view showed stays shown while the same run writes on (its index
    # goes on from what the view holds), even when a later look holds it back.
    if len(shown) > BP5_HEADER and index[BP5_HEADER:].startswith(shown[BP5_HEADER:]):
        count = max(count, sum(1 for step in steps if step["end"] <= len(shown)))
    cut = index[: steps[count - 1]["end"]] if count else index[:BP5_HEADER]
    try:
        os.makedirs(view, exist_ok=True)
        entries = set(os.listdir(path))
        for entry in os.listdir(view):
            if (
                entry != "md.idx"
                and entry not in entries
                and not entry.startswith("md.idx.")
            ):
                os.remove(os.path.join(view, entry))
        for entry in entries:
            target = os.path.join(real, entry)
            link = os.path.join(view, entry)
            if entry == "md.idx" or not os.path.isfile(target) or _linked(target, link):
                continue
            if os.path.lexists(link):
                os.remove(link)
            _link(target, link)
        if shown != cut:
            temporary = f"{mine}.{os.getpid()}.{time.monotonic_ns()}"
            with open(temporary, "wb") as stream:
                stream.write(cut)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, mine)
    except OSError as exc:
        # Read as it is, but still only once a step is whole.
        return {
            "path": None,
            "steps": count,
            "written": len(steps),
            "held": held,
            "why": f"no view can be kept in {VIEW_ROOT}: {exc}",
        }
    return {
        "path": view,
        "steps": count,
        "written": len(steps),
        "held": held,
        "key": [count, len(cut)],
    }


def files(path: str) -> list[str] | str | None:
    """The file (or folder) ``path`` names, or the sorted files its pattern matches;
    None when there is none."""
    if not is_pattern(path):
        return path if _there(path) else None
    return sorted(glob.glob(path)) or None


def source_readiness(
    path: str, pattern: bool, settle: float = FILE_SETTLE
) -> tuple[str | None, Any]:
    """For a growing source about to be opened: why it cannot be read yet (or None),
    and what is on disk. A pattern can be read once one file it matches has stopped
    changing (``FILE_SETTLE``)."""
    if pattern:
        key = disk_key(path)
        if not key:
            # Nothing matches yet: what the run writes beside it says it goes on.
            return "no file matches it yet", ("absent", _beside(path))
        if len(fresh_files(key, time.time_ns(), settle)) == len(key):
            return "its first file is still being written", key
        return None, key
    if not _there(path):
        return "it is not there yet", ("absent", _beside(path))
    # Keyed once _there has looked again: before that, a cached miss can make a
    # folder look like a file.
    key = disk_key(path)
    view = bp_view(path, settle)
    if view is not None:
        if not view.get("steps") and view.get("held"):
            return view["held"], key
        if view.get("path") or view.get("steps"):
            return None, key
    return _in_place_reason(path, key, settle), key


def _bp_folder(path: str) -> bool:
    """Whether the folder at ``path`` is an ADIOS2 BP output: named so, or holding
    a BP output's metadata or first data file."""
    if os.path.basename(path.rstrip("/\\")).lower().endswith((".bp", ".bp4", ".bp5")):
        return True
    try:
        names = set(os.listdir(path))
    except OSError:
        return False
    return bool(names & {"md.0", "mmd.0", "data.0"})


def _in_place_reason(path: str, key: Any, settle: float) -> str | None:
    """Why a file or folder written in place (not a BP5 output read through its
    view) cannot be read yet, or None. It needs something in it (a BP4 index needs
    a step) and must have rested ``settle`` seconds, since a reader that opens it
    part way fails or reads it short."""
    if os.path.isdir(path):
        if not key:
            return "it holds no file yet"
        index = _stat(os.path.join(path, "md.idx"))
        if index is not None and index[0] <= BP5_HEADER:
            return "no step is written yet"
        stats = [stat for _name, stat in key if stat is not None]
    elif key is None:
        return "it is not there yet"
    elif key[0] == 0:
        return "it is still empty"
    else:
        stats = [key]
    if settle <= 0:
        return None
    newest = max((stat[1] for stat in stats), default=0)
    if (time.time_ns() - newest) / 1e9 >= settle or _quiet_for(path, key) >= settle:
        return None
    return "it is still being written"


def _beside(path: str) -> Any:
    """What is in the folder a source that is not there yet will be in."""
    parent = os.path.dirname(path.rstrip("/"))
    while is_pattern(parent):
        parent = os.path.dirname(parent)
    return disk_key(parent) if parent and os.path.isdir(parent) else None


def dispatch(op: str, args: dict[str, Any]) -> Any:
    """Run one of these functions by name, with a JSON-friendly result, after
    listing the folders on the way to its path (see ``refresh``)."""
    if op == "refresh":
        return refresh(args["path"])
    refresh_for(op, args)
    if op == "expand":
        return expand(args["path"])
    if op == "disk_key":
        return disk_key(args["path"])
    if op == "files":
        return files(args["path"])
    if op == "series":
        return series(args["path"])
    if op == "bp_view":
        return bp_view(args["path"], float(args.get("settle", FILE_SETTLE)))
    if op == "source_readiness":
        return list(
            source_readiness(
                args["path"],
                args["pattern"],
                float(args.get("settle", FILE_SETTLE)),
            )
        )
    raise ValueError(f"no disk operation {op!r}")
