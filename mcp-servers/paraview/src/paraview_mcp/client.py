"""A ParaView for this machine, fetched when none is installed.

When this machine has no pvpython, or not the version the connector names (to
join a pvserver, the ParaView here must be the server's version), the front
fetches Kitware's official build once, checks its SHA-256 against the pinned
value, and keeps it in clio-kit's cache folder: ``CLIO_KIT_CACHE_DIR`` when the
host sets one, else clio-kit's user cache. It is
``<cache>/paraview-client/<version>/``. With no version named, it takes the
newest build pinned for this machine and keeps that choice in
``<cache>/paraview-client/chosen``, so later attaches use the same one.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import ParaViewError

if TYPE_CHECKING:
    from .transport import Watch


@dataclass(frozen=True)
class Build:
    url: str
    sha256: str
    size: int

    @property
    def kind(self) -> str:
        """How the archive unpacks: ``zip``, ``tgz`` or ``dmg``."""
        if self.url.endswith(".tar.gz"):
            return "tgz"
        return self.url.rsplit(".", 1)[-1]


#: Kitware's builds, by version and machine. Kitware publishes no checksums, so
#: each is pinned from its download. Kitware has no 5.13 build for linux-aarch64.
#: 5.13.3 is the newest of the 5.13 series and the one fetched; 5.13.1 stays
#: pinned for machines that already hold it.
BUILDS: dict[tuple[str, str], Build] = {
    ("5.13.3", "windows-x86_64"): Build(
        "https://www.paraview.org/files/v5.13/"
        "ParaView-5.13.3-Windows-Python3.10-msvc2017-AMD64.zip",
        "96ebae741f19dfb2b6c23053f388ae747474181ae42715110904e3ddd1267688",
        1132784033,
    ),
    ("5.13.3", "linux-x86_64"): Build(
        "https://www.paraview.org/files/v5.13/"
        "ParaView-5.13.3-MPI-Linux-Python3.10-x86_64.tar.gz",
        "2fd7cb3e1155576e3ed56a4a238bdf1b523b7e85611b90f4437c66fb2908ddc8",
        688574225,
    ),
    ("5.13.3", "darwin-aarch64"): Build(
        "https://www.paraview.org/files/v5.13/"
        "ParaView-5.13.3-MPI-OSX11.0-Python3.10-arm64.dmg",
        "d37e9d7e83733b8881d63a260b2252800afff167cd37f7297c3f0c06e06b94cb",
        419597965,
    ),
    ("5.13.3", "darwin-x86_64"): Build(
        "https://www.paraview.org/files/v5.13/"
        "ParaView-5.13.3-MPI-OSX10.15-Python3.10-x86_64.dmg",
        "edb08077d8032a106cc32ad7ef6e1fb3440a9be93c39c212975b3d44fae1bd72",
        471635449,
    ),
    ("5.13.1", "windows-x86_64"): Build(
        "https://www.paraview.org/files/v5.13/"
        "ParaView-5.13.1-Windows-Python3.10-msvc2017-AMD64.zip",
        "047720086bde6db7a63a236ed7bd19c6f41dc1ba5b557bfd24e256018350d890",
        1139829394,
    ),
    ("5.13.1", "linux-x86_64"): Build(
        "https://www.paraview.org/files/v5.13/"
        "ParaView-5.13.1-MPI-Linux-Python3.10-x86_64.tar.gz",
        "bb6edf410b8e5e464fa526d0ed6583cbb8ec5720ef68f3db6f86b8796362de20",
        701314752,
    ),
    ("5.13.1", "darwin-aarch64"): Build(
        "https://www.paraview.org/files/v5.13/"
        "ParaView-5.13.1-MPI-OSX11.0-Python3.10-arm64.dmg",
        "228438f7feb582a0b0baf519a037b291ca2bb2eb503a99458e3c5ac42713bf1a",
        427922150,
    ),
    ("5.13.1", "darwin-x86_64"): Build(
        "https://www.paraview.org/files/v5.13/"
        "ParaView-5.13.1-MPI-OSX10.15-Python3.10-x86_64.dmg",
        "9912623a5fc1b7607f1fac88cb280017ee87587e42c4f32050005cebca4f8218",
        476997341,
    ),
}

_lock = threading.Lock()

#: How often the fetching front touches its lock, and how long an untouched lock
#: lasts before another front takes the fetch over.
BEAT_S = 5.0
STALE_S = 60.0


def machine() -> str:
    system = platform.system().lower()
    arch = platform.machine().lower()
    arch = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(arch, arch)
    return f"{system}-{arch}"


def cache_root() -> Path:
    configured = os.environ.get("CLIO_KIT_CACHE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser() / "paraview-client"
    import platformdirs

    base = platformdirs.user_cache_dir("clio-kit", appauthor=False)
    return Path(base) / "paraview-client"


def _long(path: Path) -> Path:
    """``path`` in Windows' extended-length form, which has no 260-character limit.

    ParaView's Windows archive nests files more than 160 characters deep, so
    unpacking under a cache folder of ordinary length goes past ``MAX_PATH``.
    """
    if os.name != "nt":
        return path
    text = str(path.resolve())
    if text.startswith("\\\\?\\"):
        return path
    if text.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)


def _pvpython_in(folder: Path) -> Path | None:
    name = "pvpython.exe" if os.name == "nt" else "pvpython"
    found = (
        sorted(folder.glob(f"*/bin/{name}"))
        or sorted(folder.glob(f"bin/{name}"))
        or sorted(folder.glob(f"*.app/Contents/bin/{name}"))
    )
    return found[0] if found else None


def installed(version: str) -> str | None:
    """The fetched pvpython of ``version``, if it is here."""
    folder = cache_root() / version
    if not (folder / "READY").is_file():
        return None
    found = _pvpython_in(folder)
    return str(found) if found else None


def series(version: str) -> str:
    """The ParaView series of ``version``: ``5.13`` for ``5.13.1``. A client joins
    a pvserver of its own series: ParaView's handshake names only major.minor."""
    return ".".join(version.split(".")[:2])


def _fetched() -> list[str]:
    """The versions fetched here, newest first."""
    try:
        names = [d.name for d in cache_root().iterdir() if (d / "READY").is_file()]
    except OSError:
        return []
    return sorted(names, key=_order, reverse=True)


def installed_of(version: str) -> tuple[str, str] | None:
    """The newest fetched ParaView of ``version``'s series here, as (version,
    pvpython); None when none is."""
    for have in _fetched():
        if series(have) == series(version):
            found = installed(have)
            if found:
                return have, found
    return None


def newest_of(version: str) -> str:
    """The newest build of ``version``'s series clio-kit fetches for this machine,
    else ``version`` itself."""
    return next((v for v in fetchable() if series(v) == series(version)), version)


class Fetch:
    """One fetch of a ParaView build, run in the background.

    A build is a gigabyte or more, longer than a tool call should wait, so the
    first attach starts the fetch and says how far it has got; a later attach
    finds it done.

    A connector change restarts the front, so a fetch outlives the process that
    started it: the bytes land in a ``.part`` file that the next front resumes
    with an HTTP range, and a lock file the fetching front keeps fresh lets one
    front fetch while the others follow its progress. A lock nobody has touched
    for :data:`STALE_S` seconds belongs to a front that is gone, so another
    takes it over.
    """

    def __init__(self, version: str, build: Build) -> None:
        self.version = version
        self.build = build
        self.done_bytes = 0
        self.phase = "downloading"
        self.error: ParaViewError | None = None
        self.pvpython: str | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self._beat = 0.0

    def describe(self) -> str:
        if self.phase == "downloading":
            return (
                f"downloading ParaView {self.version}: {self.done_bytes >> 20} of "
                f"{self.build.size >> 20} MB"
            )
        return f"unpacking ParaView {self.version}"

    # -- the lock one front holds while it fetches -------------------------------
    def _lock(self) -> Path:
        return cache_root() / f"{self.version}.lock"

    def _take(self) -> bool:
        lock = self._lock()
        for _ in range(2):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    age = time.time() - lock.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age < STALE_S:
                    return False
                lock.unlink(missing_ok=True)  # its front is gone
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                out.write(str(os.getpid()))
            self._beat = time.monotonic()
            return True
        return False

    def _heartbeat(self) -> None:
        now = time.monotonic()
        if now - self._beat >= BEAT_S:
            self._beat = now
            try:
                os.utime(self._lock())
            except OSError:
                pass

    def _follow(self) -> bool:
        """Follow another front's fetch until it ends; True when its build is here."""
        part = cache_root() / f"{self.version}.part"
        while True:
            if installed(self.version):
                return True
            try:
                self.done_bytes = part.stat().st_size
            except FileNotFoundError:
                pass
            try:
                age = time.time() - self._lock().stat().st_mtime
            except FileNotFoundError:
                return bool(installed(self.version))
            if age >= STALE_S:
                return False
            time.sleep(1.0)

    # -- fetching ----------------------------------------------------------------
    def _download(self, target: Path) -> None:
        build = self.build
        digest = hashlib.sha256()
        part = target.with_suffix(".part")
        have = 0
        if part.is_file():
            # Resume what an earlier front fetched; its bytes count toward the check.
            with open(part, "rb") as earlier:
                while chunk := earlier.read(1 << 20):
                    digest.update(chunk)
                    have += len(chunk)
                    self._heartbeat()
            if have > build.size:
                part.unlink()
                digest, have = hashlib.sha256(), 0
        self.done_bytes = have
        if have < build.size:
            headers = {"User-Agent": "clio-kit"}
            if have:
                headers["Range"] = f"bytes={have}-"
            request = urllib.request.Request(build.url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as reply:
                if have and reply.status != 206:
                    # The server sent the whole build: start the file over.
                    digest, have = hashlib.sha256(), 0
                    self.done_bytes = 0
                with open(part, "ab" if have else "wb") as out:
                    while chunk := reply.read(1 << 20):
                        digest.update(chunk)
                        out.write(chunk)
                        self.done_bytes += len(chunk)
                        self._heartbeat()
        if digest.hexdigest() != build.sha256:
            part.unlink(missing_ok=True)
            raise ParaViewError(
                "client_checksum",
                f"The ParaView download from {build.url} did not match its pinned "
                "SHA-256, so it was not used.",
            )
        part.replace(target)

    def _run(self) -> None:
        root = cache_root()
        try:
            while not self._take():
                if self._follow():
                    self.pvpython = installed(self.version)
                    return
            try:
                self._fetch(root)
            finally:
                self._lock().unlink(missing_ok=True)
        finally:
            self.phase = "done"

    # -- unpacking ---------------------------------------------------------------
    def _unpack(self, archive: Path, building: Path) -> None:
        kind = self.build.kind
        if kind == "zip":
            with zipfile.ZipFile(archive) as unpacked:
                for member in unpacked.infolist():
                    unpacked.extract(member, building)
                    self._heartbeat()
        elif kind == "tgz":
            self._unpack_tgz(archive, building)
        elif kind == "dmg":
            self._unpack_dmg(archive, building)
        else:
            raise ParaViewError(
                "client_fetch_failed", f"clio-kit cannot unpack {self.build.url}."
            )

    def _unpack_tgz(self, archive: Path, building: Path) -> None:
        with tarfile.open(archive, "r:gz") as tar:

            def members() -> Iterator[tarfile.TarInfo]:
                for member in tar:
                    self._heartbeat()
                    yield member

            # The data filter keeps links and modes inside the folder, where Python
            # has it; Kitware's archive passes it whole.
            if hasattr(tarfile, "data_filter"):
                tar.extractall(building, members=members(), filter="data")
            else:
                tar.extractall(building, members=members())

    def _unpack_dmg(self, archive: Path, building: Path) -> None:
        """Mount the disk image with macOS's own hdiutil and copy its app out."""
        mount = building.with_name(f"{self.version}.mount")
        hdiutil = "/usr/bin/hdiutil"

        def detach() -> None:
            for extra in ([], ["-force"]):
                if not os.path.ismount(mount):
                    return
                subprocess.run(
                    [hdiutil, "detach", *extra, str(mount)],
                    capture_output=True,
                    check=False,
                )

        detach()  # a mount left by a front that stopped while copying
        mount.mkdir(parents=True, exist_ok=True)
        attach = [hdiutil, "attach", "-nobrowse", "-readonly", "-noverify"]
        try:
            subprocess.run(
                [*attach, "-noautoopen", "-mountpoint", str(mount), str(archive)],
                input=b"Y\n",  # accepts a licence prompt, should an image carry one
                capture_output=True,
                check=True,
            )
            apps = sorted(mount.glob("*.app"))
            if not apps:
                raise ParaViewError(
                    "client_fetch_failed",
                    f"The ParaView {self.version} disk image from {self.build.url} "
                    "holds no app.",
                )
            building.mkdir(parents=True, exist_ok=True)

            def copy(source: str, target: str) -> object:
                self._heartbeat()
                return shutil.copy2(source, target)

            for app in apps:
                shutil.copytree(
                    app, building / app.name, symlinks=True, copy_function=copy
                )
        finally:
            detach()
            try:
                mount.rmdir()
            except OSError:
                pass

    def _fetch(self, root: Path) -> None:
        archive = root / f"{self.version}.{self.build.kind}"
        building = _long(root / f"{self.version}.extracting")
        if installed(self.version):
            self.pvpython = installed(self.version)
            return
        if archive.is_file():
            # An earlier front stopped while unpacking: check the archive again.
            archive.replace(archive.with_suffix(".part"))
        try:
            self._download(archive)
            self.phase = "unpacking"
            shutil.rmtree(building, ignore_errors=True)
            self._unpack(archive, building)
            folder = _long(root / self.version)
            shutil.rmtree(folder, ignore_errors=True)
            building.rename(folder)
            (folder / "READY").write_text(self.build.sha256, "utf-8")
            archive.unlink(missing_ok=True)
            self.pvpython = installed(self.version)
            if not self.pvpython:
                raise ParaViewError(
                    "client_fetch_failed",
                    f"The ParaView {self.version} fetched into {folder} has no pvpython.",
                )
        except ParaViewError as exc:
            self.error = exc
        except (zipfile.BadZipFile, tarfile.TarError) as exc:
            archive.unlink(missing_ok=True)
            self.error = ParaViewError(
                "client_fetch_failed",
                f"The ParaView {self.version} archive from {self.build.url} would not "
                f"unpack: {exc}",
            )
        except subprocess.CalledProcessError as exc:
            said = (exc.stderr or b"").decode("utf-8", "replace").strip()
            self.error = ParaViewError(
                "client_fetch_failed",
                f"macOS's hdiutil would not mount the ParaView {self.version} disk "
                f"image {archive}: {said[-300:] or exc}",
            )
        except OSError as exc:
            # The bytes so far stay in the .part file, and the next attempt resumes.
            self.error = ParaViewError(
                "client_fetch_failed",
                f"Could not fetch ParaView {self.version} from {self.build.url} into "
                f"{root}: {type(exc).__name__}: {exc}. Fetched so far: "
                f"{self.done_bytes >> 20} of {self.build.size >> 20} MB, kept for the "
                "next try.",
            )
        finally:
            shutil.rmtree(building, ignore_errors=True)


_fetches: dict[str, Fetch] = {}


def _build_for(version: str) -> Build:
    build = BUILDS.get((version, machine()))
    if build is None:
        known = ", ".join(f"{v} ({m})" for v, m in sorted(BUILDS)) or "none"
        raise ParaViewError(
            "client_unavailable",
            f"This machine has no ParaView {version}, and clio-kit has no ParaView "
            f"{version} build to fetch for {machine()} (it has {known}). Install "
            f"ParaView {version} here and put its pvpython on PATH.",
        )
    return build


def start(version: str) -> Fetch | None:
    """Start fetching ParaView ``version`` unless it is here or on its way."""
    with _lock:
        if installed(version):
            return None
        fetch = _fetches.get(version)
        if fetch is not None and fetch.phase != "done":
            return fetch
        build = _build_for(version)
        root = cache_root()
        root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
        if free < 3 * build.size:
            raise ParaViewError(
                "client_no_space",
                f"Fetching ParaView {version} needs about {(3 * build.size) >> 30} GB "
                f"free in {root}, and it has {free >> 30} GB.",
            )
        fetch = Fetch(version, build)
        _fetches[version] = fetch
        fetch.thread.start()
        return fetch


def wait(version: str, watch: Watch, why: str) -> str:
    """pvpython of ``version`` for this machine, fetched first when it is not here.

    The fetch is waited for as long as it goes on, and each few seconds
    ``watch.progress`` hears how far it has got, after ``why`` (why it is fetched).
    A cancel ends the wait, not the fetch: the next attach finds it further on or
    done. A fetch that stops getting bytes fails on its own read timeout.
    """
    began = time.monotonic()
    told = 0.0
    while True:
        found = installed(version)
        if found:
            return found
        with _lock:
            fetch = _fetches.get(version)
            if fetch is not None and fetch.phase == "done":
                del _fetches[version]
                if fetch.error is not None:
                    raise fetch.error
                if fetch.pvpython:
                    return fetch.pvpython
                fetch = None
        if fetch is None:
            fetch = start(version)
            if fetch is None:
                continue
        now = time.monotonic()
        if watch.cancelled():
            raise ParaViewError(
                "cancelled",
                f"Waiting for ParaView {version} was cancelled after "
                f"{now - began:.0f} s. Its fetch goes on, and the next open_view "
                "picks it up where it is.",
            )
        if watch.progress is not None and (not told or now - told >= 5.0):
            told = now
            watch.progress(
                f"{why} clio-kit is fetching Kitware's ParaView {version} into "
                f"{cache_root()}: {fetch.describe()}"
            )
        time.sleep(1.0)


def _order(version: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else 0 for p in version.split("."))


def fetchable() -> list[str]:
    """The versions clio-kit can fetch for this machine, newest first."""
    here = machine()
    return sorted({v for v, m in BUILDS if m == here}, key=_order, reverse=True)


def _chosen_file() -> Path:
    return cache_root() / "chosen"


def chosen() -> str | None:
    """The version an earlier attach chose for this machine when none was set, while
    its series can still be had: later attaches keep the series rather than change
    ParaView. Within it they take the newest build fetched here, else the newest
    clio-kit fetches, so a machine moves to a newer build of its series once that
    is here (the front fetches it in the background) without waiting for it."""
    try:
        version = _chosen_file().read_text("utf-8").strip()
    except OSError:
        return None
    if not version:
        return None
    have = installed_of(version)
    if have:
        return have[0]
    newest = newest_of(version)
    return newest if (newest, machine()) in BUILDS else None


def choose() -> str | None:
    """The version to fetch for this machine when none is set: the one chosen
    before, else the newest clio-kit can fetch; None when it can fetch none."""
    return chosen() or next(iter(fetchable()), None)


def remember(version: str) -> None:
    """Keep ``version`` as this machine's chosen ParaView."""
    try:
        cache_root().mkdir(parents=True, exist_ok=True)
        _chosen_file().write_text(version, "utf-8")
    except OSError:
        pass  # the next attach chooses again, the same way
