"""Bounds on Spack install requests and their on-disk build logs."""

from __future__ import annotations

from pathlib import Path

import pytest

from spack_mcp import backend, provisioning


def test_install_validates_timeout_bounds() -> None:
    for timeout in (0, provisioning._MAX_INSTALL_TIMEOUT_SECONDS + 1):
        with pytest.raises(backend.SpackBackendError) as error:
            provisioning.install_spec("demo", timeout_seconds=timeout)
        assert error.value.code == "invalid_timeout"


def test_read_tail_truncates_large_logs(tmp_path: Path) -> None:
    log_path = tmp_path / "big.log"
    log_path.write_bytes(b"a" * 20_000 + b"TAIL")

    tail = provisioning._read_tail(log_path, max_bytes=100)

    assert tail.startswith("[log truncated]")
    assert tail.endswith("TAIL")


def test_log_path_stays_in_the_log_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SPACK_MCP_INSTALL_LOG_DIR", str(tmp_path / "logs"))

    path = provisioning._new_log_path("../../py-numpy@1.2 +mpi ^mpich/x")

    assert path.parent == tmp_path / "logs"
    assert "/" not in path.name and "\\" not in path.name and " " not in path.name
