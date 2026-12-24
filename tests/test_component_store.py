"""Partial payload selection, integrity, offline reuse and safe unpacking."""

import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tarfile

import pytest

from clio_kit import component_store as store
from clio_kit.client_install import install_for_client
from clio_kit.release_components import fetch_native_package
from clio_kit.staging import (
    _is_python_private_dacl_sddl,
    create_staging_directory,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD = runpy.run_path(str(ROOT / "scripts/package_components.py"))["build_components"]


@pytest.fixture
def published(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text('[project]\nversion="1.0.0"\n')
    package = source / "plugins/lab"
    (package / ".claude-plugin").mkdir(parents=True)
    (package / ".claude-plugin/plugin.json").write_text(
        json.dumps(
            {"name": "lab", "description": "Laboratory workflow", "version": "1.0.0"}
        )
    )
    (package / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "lab": {"command": "clio-kit", "args": ["mcp-server", "hdf5"]}
                }
            }
        )
    )
    for name in ("reading-lab-data", "unrelated-skill"):
        skill = package / "skills" / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f'---\nname: {name}\ndescription: Use when reading lab data. Triggers on "lab". Not for running experiments.\n---\nInspect the data.\n'
        )
        (skill / "evals.md").write_text(
            "## Case\nInspect input.\nExpected: report fields.\n"
        )
    server = source / "mcp-servers/hdf5"
    server.mkdir(parents=True)
    (server / "clio-server.toml").write_text(
        'name="hdf5"\nruntime="python"\nentry="hdf5-mcp"\n'
    )
    (server / "uv.lock").write_text("version = 1\n")
    output = tmp_path / "assets"
    index = BUILD(source, output)
    monkeypatch.setattr(store, "INDEX_FILE", output / "index.json")
    monkeypatch.setenv("CLIO_KIT_COMPONENT_BASE_URL", output.as_uri())
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CLIO_KIT_OFFLINE", raising=False)
    return index, output, source


def test_selected_skill_fetches_one_artifact_and_reuses_offline(published, monkeypatch):
    index, output, _ = published
    key = "skill/reading-lab-data"
    target = store.fetch(key)
    assert (target / "SKILL.md").is_file()
    assert not store.artifact_path("server/hdf5").exists()
    assert not store.artifact_path("skill/unrelated-skill").exists()
    monkeypatch.setenv("CLIO_KIT_OFFLINE", "1")
    (output / index["artifacts"][key]["file"]).unlink()
    assert store.fetch(key) == target
    with pytest.raises(ValueError, match="offline"):
        store.fetch("skill/unrelated-skill")
    (target / "SKILL.md").write_text("changed")
    with pytest.raises(ValueError, match="offline"):
        store.fetch(key)


def test_checksum_rejection_leaves_no_install(published):
    index, output, _ = published
    key = "server/hdf5"
    path = output / index["artifacts"][key]["file"]
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="checksum"):
        store.fetch(key)
    assert not store.artifact_path(key).exists()


def test_plugin_dry_run_needs_no_payload_then_installs_selected_skills(
    published, tmp_path
):
    project = tmp_path / "project"
    plan = install_for_client(None, "lab", "codex", project, dry_run=True)
    assert plan["servers"] == ["lab"]
    assert not project.exists()
    assert not (tmp_path / "cache").exists()
    install_for_client(None, "lab", "codex", project)
    assert (project / ".codex/config.toml").is_file()
    assert len(list((project / ".agents/skills").glob("*/SKILL.md"))) == 2
    assert not store.artifact_path("server/hdf5").exists()
    assert not store.artifact_path("package/lab").exists()


def test_native_selection_retains_payload_without_server_download(published, tmp_path):
    destination = tmp_path / "native"
    result = fetch_native_package("lab", destination)
    assert result["packages"] == ["lab"]
    assert (destination / "plugins/lab/.mcp.json").is_file()
    assert (destination / "plugins/lab/skills/reading-lab-data/SKILL.md").is_file()
    assert not store.artifact_path("server/hdf5").exists()
    with pytest.raises(ValueError, match="already exists"):
        fetch_native_package("lab", destination)


@pytest.mark.parametrize(
    "name,kind",
    [
        ("../escape", "file"),
        ("C:/escape", "file"),
        ("/escape", "file"),
        ("linked", "link"),
        ("duplicate", "duplicate"),
    ],
)
def test_rejects_unsafe_archives_even_with_matching_archive_hash(
    published, tmp_path, name, kind
):
    index, output, _ = published
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        member = tarfile.TarInfo(name)
        member.size = 1
        if kind == "link":
            member.type = tarfile.SYMTYPE
            member.linkname = "../escape"
        tar.addfile(member, io.BytesIO(b"x"))
        if kind == "duplicate":
            tar.addfile(member, io.BytesIO(b"x"))
    content = buffer.getvalue()
    record = index["artifacts"]["server/hdf5"]
    record.update(
        size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        files={
            name: {"size": 1, "sha256": hashlib.sha256(b"x").hexdigest(), "mode": 0o644}
        },
    )
    (output / record["file"]).write_bytes(content)
    with pytest.raises(ValueError, match="Unsafe|duplicate"):
        store.fetch("server/hdf5", index)
    assert not (tmp_path / "escape").exists()


def test_version_update_preserves_reusable_unchanged_components(published, tmp_path):
    first, _, source = published
    (source / "pyproject.toml").write_text('[project]\nversion="1.1.0"\n')
    second = BUILD(source, tmp_path / "second")
    assert first["artifacts"] == second["artifacts"]
    changed = source / "plugins/lab/skills/reading-lab-data/SKILL.md"
    changed.write_text(changed.read_text() + "\nNew guidance.\n")
    third = BUILD(source, tmp_path / "third")
    assert (
        third["artifacts"]["skill/reading-lab-data"]
        != second["artifacts"]["skill/reading-lab-data"]
    )
    assert third["artifacts"]["server/hdf5"] == second["artifacts"]["server/hdf5"]


def test_concurrent_requests_share_one_completed_download(published, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    original = store._download
    requests = []

    def record(*args):
        requests.append(args[0]["file"])
        return original(*args)

    monkeypatch.setattr(store, "_download", record)
    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = list(executor.map(lambda _: store.fetch("server/hdf5"), range(4)))
    assert len(set(paths)) == 1
    assert len(requests) == 1


def test_release_and_checkout_resolve_same_skill_and_server_selection(published):
    from clio_kit.client_install import collect_components
    from clio_kit.release_components import release_components

    _, _, source = published
    (source / ".claude-plugin").mkdir()
    (source / ".claude-plugin/marketplace.json").write_text(
        json.dumps({"plugins": [{"name": "lab", "source": "./plugins/lab"}]})
    )
    checkout = collect_components(source, "lab")
    released = release_components("lab")
    assert checkout["skills"].keys() == released["skills"].keys()
    assert checkout["servers"] == released["servers"]
    assert checkout["unsupported"] == released["unsupported"]


def test_failed_install_rolls_back_project_pins_with_client_files(
    published, tmp_path, monkeypatch
):
    from clio_kit.component_cache import root_path

    _, output, source = published
    config = source / "plugins/lab/.mcp.json"
    config.write_text(
        json.dumps(
            {"lab": {"command": "python", "args": ["${CLAUDE_PLUGIN_ROOT}/server.py"]}}
        )
    )
    (config.parent / "server.py").write_text("# fixture\n")
    BUILD(source, output)
    project = tmp_path / "project"
    original_replace = Path.replace

    def fail_config(path, target):
        if Path(target) == project / ".codex/config.toml":
            raise OSError("injected config failure")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_config)
    with pytest.raises(OSError, match="injected"):
        install_for_client(None, "lab", "codex", project)
    assert not list((root_path() / ".references").glob("*.json"))
    assert not list(project.rglob("SKILL.md"))
    assert not (project / ".codex/config.toml").exists()


@pytest.mark.parametrize("reference", ["absolute", "parent", "linked"])
def test_release_build_rejects_mcp_configuration_outside_package(
    published, tmp_path, reference
):
    _, _, source = published
    package = source / "plugins/lab"
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"outside": {"command": "private-tool"}}))
    manifest_path = package / ".claude-plugin/plugin.json"
    manifest = json.loads(manifest_path.read_text())
    if reference == "absolute":
        manifest["mcpServers"] = str(outside)
    elif reference == "parent":
        manifest["mcpServers"] = "../../../outside.json"
    else:
        (package / "linked.json").symlink_to(outside)
        manifest["mcpServers"] = "./linked.json"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="inside|Linked|linked"):
        BUILD(source, tmp_path / "invalid-build")


def test_cached_prompt_content_is_verified_on_every_use(
    published, tmp_path, monkeypatch
):
    from click.testing import CliRunner
    from clio_kit import prompts_cli

    _, output, source = published
    (source / "prompts").mkdir()
    (source / "prompts/review.md").write_text("Reviewed instructions")
    BUILD(source, output)
    monkeypatch.setattr(prompts_cli, "get_prompts_path", lambda: tmp_path / "absent")
    runner = CliRunner()
    assert runner.invoke(prompts_cli.prompt, ["review"]).exit_code == 0
    (store.artifact_path("prompt/review") / "review.md").write_text("Unreviewed change")
    result = runner.invoke(prompts_cli.prompt, ["review"])
    assert result.exit_code != 0 and "damaged" in result.output
    assert "Unreviewed change" not in result.output


def _windows_dacl_protected(path: Path) -> bool:
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32.GetNamedSecurityInfoW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = ctypes.c_uint32
    advapi32.GetSecurityDescriptorControl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    advapi32.GetSecurityDescriptorControl.restype = ctypes.c_int
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    sd = ctypes.c_void_p()
    error = advapi32.GetNamedSecurityInfoW(
        str(path),
        1,  # SE_FILE_OBJECT
        4,  # DACL_SECURITY_INFORMATION
        None,
        None,
        None,
        None,
        ctypes.byref(sd),
    )
    assert error == 0, f"GetNamedSecurityInfoW failed with error {error}"
    try:
        control = ctypes.c_uint16()
        revision = ctypes.c_uint32()
        ok = advapi32.GetSecurityDescriptorControl(
            sd, ctypes.byref(control), ctypes.byref(revision)
        )
        assert ok, "GetSecurityDescriptorControl failed"
        return bool(control.value & 0x1000)  # SE_DACL_PROTECTED
    finally:
        kernel32.LocalFree(sd)


def test_fetch_propagates_permission_error_and_rejects_unexpected_files(
    published, monkeypatch
):
    target = store.fetch("server/hdf5")
    real_scandir = os.scandir

    def deny_target(path="."):
        if Path(path) == target:
            raise PermissionError(13, "Access is denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", deny_target)
    with pytest.raises(PermissionError):
        store.fetch("server/hdf5")

    monkeypatch.setattr(os, "scandir", real_scandir)
    (target / "unexpected.txt").write_text("extra")
    with pytest.raises(ValueError, match="Cached component is damaged"):
        store.fetch("server/hdf5")


def test_staging_and_fetch_preserve_platform_permissions(published, tmp_path):
    target = store.fetch("server/hdf5")
    if sys.platform == "win32":
        assert _windows_dacl_protected(target) == _windows_dacl_protected(target.parent)
        assert not _windows_dacl_protected(target)
    else:
        staging = create_staging_directory(tmp_path, prefix=".perm-")
        try:
            assert staging.stat().st_mode & 0o777 == 0o700
        finally:
            staging.rmdir()


def test_python_private_dacl_sddl_matcher_is_strict():
    assert _is_python_private_dacl_sddl(
        "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"
    )
    assert _is_python_private_dacl_sddl(
        "D:PAI(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
    )
    assert not _is_python_private_dacl_sddl(
        "D:(A;ID;FA;;;SY)(A;ID;FA;;;BA)(A;ID;FA;;;OW)"
    )
    assert not _is_python_private_dacl_sddl(
        "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)(D;OICI;FA;;;BU)"
    )
    assert not _is_python_private_dacl_sddl(
        "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;S-1-5-21-1-2-3)"
    )


def _windows_effective_rights_for_sid(path: Path, sid_str: str) -> int:
    class TrusteeW(ctypes.Structure):
        _fields_ = [
            ("pMultipleTrustee", ctypes.c_void_p),
            ("MultipleTrusteeOperation", ctypes.c_uint32),
            ("TrusteeForm", ctypes.c_uint32),
            ("TrusteeType", ctypes.c_uint32),
            ("ptstrName", ctypes.c_void_p),
        ]

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32.ConvertStringSidToSidW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.ConvertStringSidToSidW.restype = ctypes.c_int
    advapi32.GetNamedSecurityInfoW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = ctypes.c_uint32
    advapi32.GetEffectiveRightsFromAclW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(TrusteeW),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    advapi32.GetEffectiveRightsFromAclW.restype = ctypes.c_uint32
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    sid = ctypes.c_void_p()
    assert advapi32.ConvertStringSidToSidW(sid_str, ctypes.byref(sid))
    try:
        dacl = ctypes.c_void_p()
        sd = ctypes.c_void_p()
        assert (
            advapi32.GetNamedSecurityInfoW(
                str(path), 1, 4, None, None, ctypes.byref(dacl), None, ctypes.byref(sd)
            )
            == 0
        )
        try:
            trustee = TrusteeW(None, 0, 0, 2, sid)
            mask = ctypes.c_uint32()
            assert (
                advapi32.GetEffectiveRightsFromAclW(
                    dacl, ctypes.byref(trustee), ctypes.byref(mask)
                )
                == 0
            )
            return int(mask.value)
        finally:
            kernel32.LocalFree(sd)
    finally:
        kernel32.LocalFree(sid)


def test_fetch_repairs_legacy_windows_private_cache_in_place(published, monkeypatch):
    import shutil
    import subprocess
    import tempfile

    from clio_kit.staging import restore_windows_inherited_dacl

    target = store.fetch("server/hdf5")
    child_file = target / "clio-server.toml"
    original = child_file.read_bytes()
    file_generic_read = 0x00120089
    builtin_users_sid = "S-1-5-32-545"

    if sys.platform == "win32" and sys.version_info >= (3, 13):
        subprocess.run(
            ["icacls", str(target.parent), "/grant", "BUILTIN\\Users:(OI)(CI)(RX)"],
            check=True,
            capture_output=True,
        )

    # Reproduce a 2.15.0 cache entry moved out of tempfile.TemporaryDirectory (0o700).
    legacy_stage = Path(tempfile.mkdtemp(prefix=".legacy-", dir=target.parent))
    try:
        moved = legacy_stage / target.name
        shutil.copytree(target, moved)
        shutil.rmtree(target)
        moved.rename(target)
    finally:
        if legacy_stage.exists():
            shutil.rmtree(legacy_stage)

    if sys.platform == "win32" and sys.version_info >= (3, 13):
        assert _windows_dacl_protected(target)
        before_mask = _windows_effective_rights_for_sid(child_file, builtin_users_sid)
        assert (before_mask & file_generic_read) == 0
    else:
        assert restore_windows_inherited_dacl(target) is False

    monkeypatch.setenv("CLIO_KIT_OFFLINE", "1")
    reused = store.fetch("server/hdf5")
    assert reused == target
    if sys.platform == "win32" and sys.version_info >= (3, 13):
        assert not _windows_dacl_protected(target)
        assert not _windows_dacl_protected(child_file)
        after_mask = _windows_effective_rights_for_sid(child_file, builtin_users_sid)
        assert (after_mask & file_generic_read) == file_generic_read

        # Intentional nonmatching protected ACL must be preserved untouched.
        custom = target.parent / "custom-acl"
        custom.mkdir()
        (custom / "secret.txt").write_text("secret\n")
        try:
            subprocess.run(
                ["icacls", str(custom), "/inheritance:d"],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["icacls", str(custom), "/remove:g", "BUILTIN\\Users"],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["icacls", str(custom), "/deny", "*S-1-5-32-546:(OI)(CI)(RX)"],
                check=True,
                capture_output=True,
            )
            assert restore_windows_inherited_dacl(custom) is False
            assert _windows_dacl_protected(custom)
            assert (
                _windows_effective_rights_for_sid(
                    custom / "secret.txt", builtin_users_sid
                )
                & file_generic_read
            ) == 0
        finally:
            subprocess.run(
                ["icacls", str(custom), "/reset", "/T", "/Q"],
                check=False,
                capture_output=True,
            )

        # Native Win32 repair failure must raise with operation, path, and code.
        failed_stage = Path(tempfile.mkdtemp(prefix=".fail-", dir=target.parent))
        try:
            real_windll = ctypes.WinDLL

            class FailingAdvapi32:
                def __init__(self, wrapped):
                    self._wrapped = wrapped

                def __getattr__(self, name):
                    if name == "SetNamedSecurityInfoW":

                        class FailingSetInfo:
                            argtypes = None
                            restype = None

                            def __call__(self, *_args):
                                return 5  # ERROR_ACCESS_DENIED

                        return FailingSetInfo()
                    return getattr(self._wrapped, name)

            def fake_windll(name, *args, **kwargs):
                dll = real_windll(name, *args, **kwargs)
                return FailingAdvapi32(dll) if name == "advapi32" else dll

            monkeypatch.setattr(ctypes, "WinDLL", fake_windll)
            with pytest.raises(PermissionError) as exc_info:
                restore_windows_inherited_dacl(failed_stage)
            assert "SetNamedSecurityInfoW" in str(exc_info.value)
            assert str(failed_stage) in str(exc_info.value)
            assert "5" in str(exc_info.value)
        finally:
            monkeypatch.undo()
            shutil.rmtree(failed_stage, ignore_errors=True)
    assert child_file.read_bytes() == original
