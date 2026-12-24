"""Same-filesystem staging directories that preserve inherited parent ACLs on Windows.

Starting in Python 3.13, ``tempfile.mkdtemp`` and ``tempfile.TemporaryDirectory``
pass ``mode=0o700`` to ``os.mkdir``, which on Windows sets a protected,
non-inheriting owner-only NTFS DACL. Moving a staged subtree out of that
directory with a same-volume rename preserves the protected DACL instead of
inheriting ``parent``'s ACL, locking out other authorized accounts such as
Windows sandbox users granted access to the cache root.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import sys
import tempfile

_SE_FILE_OBJECT = 1
_DACL_SECURITY_INFORMATION = 0x00000004
_UNPROTECTED_DACL_SECURITY_INFORMATION = 0x20000000
_SE_DACL_PROTECTED = 0x1000
_SDDL_REVISION_1 = 1
_ACL_REVISION = 2
_SDDL_DACL_RE = re.compile(r"^D:([A-Z]*)((\([^)]+\))+)$")
_ACE_RE = re.compile(r"\([^)]+\)")
# Exact DACL set by CPython 3.13+ os.mkdir(path, 0o700) on Windows (gh-112202).
_PYTHON_PRIVATE_DIR_ACES = frozenset(
    {
        "(A;OICI;FA;;;SY)",
        "(A;OICI;FA;;;BA)",
        "(A;OICI;FA;;;OW)",
    }
)


def _is_junction(path: Path) -> bool:
    check = getattr(path, "is_junction", None)
    return bool(check()) if callable(check) else False


def _is_python_private_dacl_sddl(sddl: str) -> bool:
    """Return True only for CPython 3.13+'s mode=0o700 protected owner-only DACL."""
    match = _SDDL_DACL_RE.fullmatch(sddl)
    if match is None or "P" not in match.group(1):
        return False
    aces = [
        ace.replace(";0x1f01ff;;;", ";FA;;;") for ace in _ACE_RE.findall(match.group(2))
    ]
    return (
        len(aces) == len(_PYTHON_PRIVATE_DIR_ACES)
        and frozenset(aces) == _PYTHON_PRIVATE_DIR_ACES
    )


def restore_windows_inherited_dacl(directory: Path) -> bool:
    """Restore parent NTFS DACL inheritance on a verified cache tree from 2.15.0.

    Only acts on Windows when ``directory`` is a real directory carrying CPython
    3.13+'s exact ``0o700`` protected DACL (``D:P`` with ``SY``, ``BA``, ``OW``
    only). Replaces that protected DACL with an empty explicit DACL and
    ``UNPROTECTED_DACL_SECURITY_INFORMATION`` so NTFS propagates
    ``directory.parent``'s existing inherited ACL across the subtree in place
    without modifying files or broadening permissions beyond the parent.
    """
    if sys.platform != "win32":
        return False
    if directory.is_symlink() or _is_junction(directory) or not directory.is_dir():
        return False

    import ctypes.wintypes as wt

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    get_info = advapi32.GetNamedSecurityInfoW
    get_info.argtypes = [
        wt.LPWSTR,
        wt.DWORD,
        wt.DWORD,
        ctypes.POINTER(wt.LPVOID),
        ctypes.POINTER(wt.LPVOID),
        ctypes.POINTER(wt.LPVOID),
        ctypes.POINTER(wt.LPVOID),
        ctypes.POINTER(wt.LPVOID),
    ]
    get_info.restype = wt.DWORD

    get_control = advapi32.GetSecurityDescriptorControl
    get_control.argtypes = [
        wt.LPVOID,
        ctypes.POINTER(wt.WORD),
        ctypes.POINTER(wt.DWORD),
    ]
    get_control.restype = wt.BOOL

    to_sddl = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
    to_sddl.argtypes = [
        wt.LPVOID,
        wt.DWORD,
        wt.DWORD,
        ctypes.POINTER(wt.LPWSTR),
        ctypes.POINTER(wt.DWORD),
    ]
    to_sddl.restype = wt.BOOL

    init_acl = advapi32.InitializeAcl
    init_acl.argtypes = [wt.LPVOID, wt.DWORD, wt.DWORD]
    init_acl.restype = wt.BOOL

    set_info = advapi32.SetNamedSecurityInfoW
    set_info.argtypes = [
        wt.LPWSTR,
        wt.DWORD,
        wt.DWORD,
        wt.LPVOID,
        wt.LPVOID,
        wt.LPVOID,
        wt.LPVOID,
    ]
    set_info.restype = wt.DWORD

    local_free = kernel32.LocalFree
    local_free.argtypes = [wt.HLOCAL]
    local_free.restype = wt.HLOCAL

    sd = wt.LPVOID()
    if (
        get_info(
            str(directory),
            _SE_FILE_OBJECT,
            _DACL_SECURITY_INFORMATION,
            None,
            None,
            None,
            None,
            ctypes.byref(sd),
        )
        != 0
    ):
        return False
    try:
        control = wt.WORD()
        revision = wt.DWORD()
        if not get_control(sd, ctypes.byref(control), ctypes.byref(revision)):
            return False
        if not (control.value & _SE_DACL_PROTECTED):
            return False

        sddl_ptr = wt.LPWSTR()
        if not to_sddl(
            sd,
            _SDDL_REVISION_1,
            _DACL_SECURITY_INFORMATION,
            ctypes.byref(sddl_ptr),
            None,
        ):
            return False
        try:
            sddl = sddl_ptr.value or ""
        finally:
            local_free(sddl_ptr)
    finally:
        local_free(sd)

    if not _is_python_private_dacl_sddl(sddl):
        return False

    empty_acl = (ctypes.c_byte * 8)()
    if not init_acl(empty_acl, ctypes.sizeof(empty_acl), _ACL_REVISION):
        return False
    return (
        set_info(
            str(directory),
            _SE_FILE_OBJECT,
            _DACL_SECURITY_INFORMATION | _UNPROTECTED_DACL_SECURITY_INFORMATION,
            None,
            None,
            empty_acl,
            None,
        )
        == 0
    )


def _rmtree(directory: Path) -> None:
    def _clear_and_retry(
        func: Callable[[str], object], path: str, exc: BaseException
    ) -> None:
        if isinstance(exc, PermissionError):
            try:
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass
            func(path)
            return
        raise exc

    if sys.version_info >= (3, 12):
        shutil.rmtree(directory, onexc=_clear_and_retry)
    else:

        def _legacy_onerror(
            func: Callable[[str], object],
            path: str,
            exc_info: tuple[type[BaseException], BaseException, object],
        ) -> None:
            _clear_and_retry(func, path, exc_info[1])

        shutil.rmtree(directory, onerror=_legacy_onerror)


def create_staging_directory(parent: Path, *, prefix: str, suffix: str = "") -> Path:
    """Create a unique staging directory inside ``parent``.

    POSIX keeps ``tempfile.mkdtemp`` (mode 0o700). Windows uses ``os.mkdir``
    with default security attributes so the staging tree and any subtree renamed
    into ``parent`` inherit ``parent``'s NTFS DACL without widening permissions.
    """
    if os.name != "nt":
        return Path(tempfile.mkdtemp(dir=parent, prefix=prefix, suffix=suffix))
    for _ in range(128):
        candidate = parent / f"{prefix}{secrets.token_hex(8)}{suffix}"
        try:
            os.mkdir(candidate)
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not create unique staging directory in {parent}")


@contextmanager
def staging_directory(parent: Path, *, prefix: str, suffix: str = "") -> Iterator[Path]:
    """Create and clean up a same-filesystem staging directory inside ``parent``."""
    directory = create_staging_directory(parent, prefix=prefix, suffix=suffix)
    try:
        yield directory
    finally:
        if directory.exists():
            _rmtree(directory)
