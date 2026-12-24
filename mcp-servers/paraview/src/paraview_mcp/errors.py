"""Typed failures the front reports to the agent in plain words."""

from __future__ import annotations

from typing import Any


class ParaViewError(Exception):
    """A failure with a stable code and a message that says what to do.

    ``reason`` is what the person is shown when it ends a live view: a ``kind``
    and its facts (``pvserver``, ``seconds``), which the view words in the
    person's language. The message is for the agent and says what to do next.
    """

    def __init__(
        self, code: str, message: str, reason: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.reason = reason

    def __str__(self) -> str:
        return f"{self.message} [{self.code}]"


#: How to point the connector at a ParaView on another machine.
ELSEWHERE = (
    "to use a ParaView on another machine, set `address` ('Where ParaView runs') to "
    "its SSH host name, and `via` ('Jump host') if it is reached through another host"
)

#: How to put an installed pvpython on the PATH of the machine looked on.
PREPARE = (
    "to use one installed {where}, set `prepare` ('Command to run first') to a line "
    "that puts pvpython on the PATH, for example 'module load paraview' or "
    "'export PATH=/opt/paraview/bin:$PATH'"
)

#: Added to SSH failures when the connector also names a pvserver.
PREFER_FORWARD = (
    " The connector names a pvserver: if its port is already forwarded to this "
    "machine, set `pvserver` to that local host:port and clear `address` and `via`, "
    "so ParaView joins it here instead of over a second SSH connection."
)


def no_paraview(where: str, detail: str = "", remote: bool = False) -> ParaViewError:
    """No pvpython was found where the connector looked, and none can be fetched
    there: another machine is never fetched to, and this one only when Kitware has
    a build pinned for it."""
    extra = f" {detail}" if detail else ""
    if remote:
        why = "clio-kit fetches ParaView only to the machine it runs on"
        options = (
            f"{PREPARE.format(where=where)}; or, {ELSEWHERE}; or clear `address` and "
            "`via` so ParaView runs on this machine, which clio-kit fetches it to."
        )
    else:
        why = "clio-kit has no Kitware build pinned for this machine to fetch"
        options = f"{PREPARE.format(where=where)}; or, {ELSEWHERE}."
    return ParaViewError(
        "no_paraview",
        f"No ParaView was found {where}: pvpython is not on the PATH, and {why}."
        f"{extra} The ParaView connector's values, which the person or the agent can "
        f"set, say where it is found: {options}",
    )


def no_renderer(where: str, detail: str = "", *, native: bool = False) -> ParaViewError:
    """Offscreen OpenGL/OSMesa rendering is not usable where ParaView runs."""
    if native:
        guidance = (
            "Install or enable a graphics driver supporting OpenGL 3.2+, provide a "
            "Windows OpenGL or OSMesa library (such as Mesa opengl32.dll beside "
            "pvpython.exe or osmesa.dll on PATH), or "
            f"{ELSEWHERE}."
        )
    else:
        guidance = (
            f"Install EGL, OSMesa, or OpenGL libraries {where}, set `prepare` to load "
            f"them, or {ELSEWHERE}."
        )
    trimmed = detail.strip()
    native_block = f"\nNative diagnostics:\n{trimmed}" if trimmed else ""
    return ParaViewError(
        "no_renderer",
        f"ParaView cannot render offscreen {where}: no usable OpenGL or OSMesa "
        f"renderer was found. {guidance}{native_block}",
    )
