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
import os
from pathlib import Path
import secrets
import shutil
import stat
import sys
import tempfile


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
