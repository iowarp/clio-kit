"""What a reader says while it reads, and which other readers could read its file.

A reader that cannot read part of a file often only says so on the process's
standard error: Xdmf3 prints "Skipping unrecognized array type" and leaves the
array out, while the fields it did read look complete. ``said`` keeps those
lines for the open's reply; they reach the log as before.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

#: How many distinct lines a reader's messages keep, and how long each may be.
KEEP_LINES = 4
LINE_CHARS = 240

#: Lines the node half itself writes, such as the fault handler's stacks.
_OWN = ("Thread 0x", "Current thread", "Timeout (", "Fatal Python error")
#: VTK's log prefix: "(   0.816s) [paraview        ]  vtkPDALReader.cxx:87  ERR| ".
_PREFIX = re.compile(r"^\(\s*[\d.]+s\)\s*\[[^\]]*\]\s*\S+:\d+\s+\w+\|\s*")


@contextmanager
def said(into: list[str]) -> Iterator[None]:
    """Collect what is written to standard error inside the block into ``into``.

    The block must not give the loop back: another view's output would be taken
    as this reader's.
    """
    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (AttributeError, OSError, ValueError):
        yield
        return
    with tempfile.TemporaryFile() as caught:
        os.dup2(caught.fileno(), 2)
        try:
            yield
        finally:
            try:
                sys.stderr.flush()
            except (AttributeError, OSError, ValueError):
                pass
            os.dup2(saved, 2)
            os.close(saved)
            caught.seek(0)
            raw = caught.read()
            if raw:
                os.write(2, raw)
            into.extend(_lines(raw.decode("utf-8", errors="replace")))


def _lines(text: str) -> list[str]:
    kept: list[str] = []
    for raw in text.splitlines():
        if not raw.strip() or raw[:1].isspace():
            continue
        line = _PREFIX.sub("", raw.strip())
        if line.startswith(_OWN) or line.startswith('File "'):
            continue
        line = line[:LINE_CHARS]
        if line not in kept:
            kept.append(line)
    return kept


def note(lines: list[str], reader: str, others: list[str]) -> str | None:
    """The open's reader note: what the reader said, and the readers it could
    have been, when ParaView chose it."""
    parts: list[str] = []
    unique: list[str] = []
    for line in lines:
        if line not in unique:
            unique.append(line)
    if unique:
        more = len(unique) - KEEP_LINES
        shown = "; ".join(unique[:KEEP_LINES]) + (
            f"; and {more} more" if more > 0 else ""
        )
        parts.append(
            f"{reader} wrote while reading: {shown}. What it could not read is "
            "missing from the arrays listed below."
        )
    if unique and others:
        parts.append(
            f"ParaView chose {reader} for this file; "
            + ", ".join(others)
            + " can read it too. Name one in the view descriptor's reader to use it."
        )
    return " ".join(parts) or None


def other_readers(path: str, chosen: str) -> list[str]:
    """The paraview.simple names of the other readers ParaView offers for ``path``."""
    try:
        from paraview import servermanager

        pxm = servermanager.vtkSMProxyManager.GetProxyManager()
        found = pxm.GetReaderFactory().GetPossibleReaders(
            path, servermanager.ActiveConnection.Session
        )
        defs = servermanager.ProxyManager().SMProxyManager.GetProxyDefinitionManager()
    except Exception:  # noqa: BLE001 - the note is a hint; the open stands without it
        return []
    if found is None:
        return []
    base = os.path.basename(path.rstrip("/\\")).lower()
    names: list[str] = []
    for i in range(0, found.GetNumberOfStrings() - 1, 3):
        group, xml = found.GetString(i), found.GetString(i + 1)
        definition = defs.GetProxyDefinition(group, xml)
        if definition is None or not _declares(definition, base):
            continue
        name = _simple_name(servermanager, definition, xml)
        if name and name != chosen and xml != chosen and name not in names:
            names.append(name)
    return names


def _declares(definition: Any, base: str) -> bool:
    """Whether a reader's definition names this file's extension: readers that name
    none are offered for any file, and are no choice for this one."""
    hints = definition.FindNestedElementByName("Hints")
    factory = hints.FindNestedElementByName("ReaderFactory") if hints else None
    if factory is None:
        return False
    extensions = (factory.GetAttribute("extensions") or "").lower().split()
    return any(base.endswith("." + ext) for ext in extensions)


def _simple_name(servermanager: Any, definition: Any, xml: str) -> str:
    label = definition.GetAttribute("label")
    valid = getattr(servermanager, "_make_name_valid", None)
    if label and valid is not None:
        return str(valid(label))
    return xml
