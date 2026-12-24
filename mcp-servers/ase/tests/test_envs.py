"""Cache-root resolution precedence for ASE worker environments."""

from __future__ import annotations

from pathlib import Path

import pytest
from platformdirs import user_cache_dir

from ase_mcp import envs


def test_cache_root_explicit_override_beats_kit_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "explicit-ase"
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("ASE_MCP_ENV_DIR", str(explicit))
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))

    assert envs.cache_root() == explicit
    assert envs.env_dir("mace").parent == explicit / "envs"


@pytest.mark.parametrize("ase_val", [None, "", "   "])
def test_cache_root_uses_clio_kit_cache_dir_when_override_absent_or_blank(
    ase_val: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if ase_val is None:
        monkeypatch.delenv("ASE_MCP_ENV_DIR", raising=False)
    else:
        monkeypatch.setenv("ASE_MCP_ENV_DIR", ase_val)
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", f"  {kit_cache}  ")

    expected = kit_cache / "ase-mcp"
    assert envs.cache_root() == expected
    assert envs.env_dir("mace").parent == expected / "envs"
    assert Path(envs.status("mace")["path"]).parent == envs.env_dir("mace")

    code = envs.code_dir()
    assert code.parent == expected / "code"
    assert (code / "ase_mcp" / "worker.py").is_file()


@pytest.mark.parametrize("kit_val", [None, "", "   "])
def test_cache_root_falls_back_to_platformdirs_when_both_absent_or_blank(
    kit_val: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ASE_MCP_ENV_DIR", raising=False)
    if kit_val is None:
        monkeypatch.delenv("CLIO_KIT_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("CLIO_KIT_CACHE_DIR", kit_val)

    assert envs.cache_root() == Path(user_cache_dir("clio-kit")) / "ase-mcp"


def test_cache_root_expands_tilde(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASE_MCP_ENV_DIR", raising=False)
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", "~/clio-cache")
    assert envs.cache_root() == Path("~/clio-cache").expanduser() / "ase-mcp"

    monkeypatch.setenv("ASE_MCP_ENV_DIR", "  ~/ase-override  ")
    assert envs.cache_root() == Path("~/ase-override").expanduser()
