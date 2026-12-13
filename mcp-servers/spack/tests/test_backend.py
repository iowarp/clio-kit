"""Input, output, process and credential bounds of the Spack backend."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from spack_mcp import backend


def _result(stdout: str, *, truncated: bool = False) -> backend._CommandResult:
    return backend._CommandResult(
        argv=("spack", "find"),
        returncode=0,
        stdout=stdout,
        stderr="",
        duration_seconds=0.25,
        stdout_truncated=truncated,
    )


def test_control_characters_are_rejected() -> None:
    with pytest.raises(backend.SpackBackendError) as error:
        backend.find_installed("lammps\nrm -rf /tmp/example")

    assert error.value.code == "invalid_spec"


@pytest.mark.parametrize("spec", ["--help", "-C", "  --config-scope=user"])
def test_option_like_specs_are_rejected(spec: str) -> None:
    with pytest.raises(backend.SpackBackendError) as error:
        backend.find_installed(spec)

    assert error.value.code == "invalid_spec"


@pytest.mark.parametrize("spec", ["", "x" * 1025])
def test_specs_reject_empty_and_overlong_values(spec: str) -> None:
    with pytest.raises(backend.SpackBackendError) as invalid:
        backend._validated_spec(spec)
    assert invalid.value.code == "invalid_spec"


def test_find_rejects_excessive_and_malformed_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(backend.SpackBackendError) as truncated:
        backend._decode_find_records(_result("[]", truncated=True))
    assert truncated.value.code == "response_too_large"

    with pytest.raises(backend.SpackBackendError) as invalid_json:
        backend._decode_find_records(_result("{"))
    assert invalid_json.value.code == "invalid_json"

    for payload in ('{"specs": {}}', '["not-an-object"]'):
        with pytest.raises(backend.SpackBackendError) as invalid_shape:
            backend._decode_find_records(_result(payload))
        assert invalid_shape.value.code == "invalid_json_shape"

    monkeypatch.setattr(backend, "_MAX_PACKAGE_RECORDS", 1)
    with pytest.raises(backend.SpackBackendError) as error:
        backend._decode_find_records(_result('[{"name":"a"},{"name":"b"}]'))
    assert error.value.code == "response_too_large"


def test_environment_filter_removes_unchanged_and_secret_values() -> None:
    raw = b"PATH=/spack/bin\0API_TOKEN=secret\0UNCHANGED=same\0SPACK_ROOT=/spack\0"

    result = backend._filtered_environment_delta({"UNCHANGED": "same"}, raw)

    assert result == {"PATH": "/spack/bin", "SPACK_ROOT": "/spack"}


def test_environment_delta_rejects_invalid_encoding_and_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPACK_MCP_ENV_ALLOWLIST", "NAME,ONE,TWO")
    with pytest.raises(backend.SpackBackendError) as invalid_utf8:
        backend._filtered_environment_delta({}, b"NAME=\xff\0")
    assert invalid_utf8.value.code == "invalid_environment"

    monkeypatch.setattr(backend, "_MAX_ENVIRONMENT_VALUE_BYTES", 1)
    with pytest.raises(backend.SpackBackendError) as value_too_large:
        backend._filtered_environment_delta({}, b"NAME=xx\0")
    assert value_too_large.value.code == "environment_value_too_large"

    monkeypatch.setattr(backend, "_MAX_ENVIRONMENT_VALUE_BYTES", 10)
    monkeypatch.setattr(backend, "_MAX_ENVIRONMENT_VARIABLES", 1)
    with pytest.raises(backend.SpackBackendError) as too_many:
        backend._filtered_environment_delta({}, b"ONE=1\0TWO=2\0")
    assert too_many.value.code == "environment_too_large"


def test_secret_environment_names_are_never_exported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert backend._safe_environment_name("INVALID-NAME") is False
    assert backend._safe_environment_name("BASH_FUNC_demo") is False
    assert backend._safe_environment_name("ACCESS_TOKEN") is False
    assert backend._safe_environment_name("AWS_ACCESS_KEY_ID") is False
    assert backend._safe_environment_name("GITHUB_PAT") is False
    assert backend._safe_environment_name("DATABASE_URL") is False
    assert backend._safe_environment_name("SPACK_ROOT") is True

    monkeypatch.setenv(
        "SPACK_MCP_ENV_ALLOWLIST",
        "AWS_ACCESS_KEY_ID,GITHUB_PAT,DATABASE_URL,API_TOKEN",
    )
    with pytest.raises(backend.SpackBackendError) as unsafe_allowlist:
        backend._runtime_environment_allowlist()
    assert unsafe_allowlist.value.code == "invalid_allowlist"

    monkeypatch.setenv("SPACK_MCP_ENV_ALLOWLIST", "HDF5_ROOT")
    assert backend._safe_environment_name("HDF5_ROOT") is True

    monkeypatch.setattr(backend, "_MAX_DIAGNOSTIC_BYTES", 4)
    assert backend._bounded_diagnostic("abcdef") == "[tail truncated]\ncdef"


def test_bounded_command_drains_streams_and_retains_only_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend, "_MAX_CAPTURE_BYTES", 64)

    result = backend._run_bounded_command(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(b'a' * 4096 + b'TAIL'); "
            "sys.stderr.buffer.write(b'b' * 4096 + b'ERR')",
        ],
        env=os.environ.copy(),
        timeout_seconds=10,
    )

    assert result.stdout_truncated is True
    assert result.stderr_truncated is True
    assert result.stdout_bytes is not None
    assert result.stderr_bytes is not None
    assert len(result.stdout_bytes) == 64
    assert len(result.stderr_bytes) == 64
    assert result.stdout_bytes.endswith(b"TAIL")
    assert result.stderr_bytes.endswith(b"ERR")


def test_bounded_command_accepts_stdin_and_rejects_excessive_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = backend._run_bounded_command(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())",
        ],
        env=os.environ.copy(),
        timeout_seconds=10,
        stdin_payload=b"payload",
    )
    assert result.stdout_bytes == b"payload"

    monkeypatch.setattr(backend, "_MAX_CAPTURE_BYTES", 1)
    with pytest.raises(ValueError, match="input exceeded"):
        backend._run_bounded_command(
            ["unused"],
            env={},
            timeout_seconds=1,
            stdin_payload=b"x" * 66,
        )


def test_bounded_command_timeout_terminates_child() -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        backend._run_bounded_command(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=os.environ.copy(),
            timeout_seconds=1,
        )
