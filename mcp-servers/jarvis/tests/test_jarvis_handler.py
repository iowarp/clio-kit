"""Real-input and security-boundary tests for the JARVIS handler."""

from __future__ import annotations

import asyncio
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jarvis_mcp.capabilities import jarvis_handler as handler


def _hold_pipeline_lock_process(
    lock_dir: str,
    ready: Any,
    release: Any,
) -> None:
    """Hold one real cross-process pipeline lock until the parent releases it."""
    os.environ["JARVIS_MCP_LOCK_DIR"] = lock_dir

    async def hold() -> None:
        async with handler._pipeline_operation_lock("Shared-Pipeline"):
            ready.set()
            while not release.is_set():
                await asyncio.sleep(0.02)

    asyncio.run(hold())


def test_jsonable_and_config_arg_helpers() -> None:
    """Structured config args use deterministic, standards-compliant JSON."""
    assert handler._jsonable({"path": Path("/tmp/x"), "items": (Path("/tmp/y"),)}) == {
        "path": repr(Path("/tmp/x")),
        "items": [repr(Path("/tmp/y"))],
    }
    assert handler._kwargs_to_config_args(
        {
            "enabled": True,
            "disabled": False,
            "skip": None,
            "count": 2,
            "options": {"z": [1, True, None], "a": "value"},
            "members": ["first", 2],
        }
    ) == [
        "enabled=true",
        "disabled=false",
        "count=2",
        'options={"a":"value","z":[1,true,null]}',
        'members=["first",2]',
    ]

    with pytest.raises(ValueError, match="JSON-compatible"):
        handler._kwargs_to_config_args({"options": {"bad": float("nan")}})


def test_catalog_descriptor_config_is_valid_jarvis_json() -> None:
    """A catalog descriptor object survives the JARVIS package-argument bridge."""
    from jarvis_cd.service_runtime.schema import DatasetDescriptor

    intrinsic = {
        "schema_version": "jarvis.dataset-descriptor.v1",
        "dataset_id": "asteroid-first-five",
        "kind": "temporal-volume",
        "format": "vti",
        "members": [
            {
                "index": 0,
                "location": "/datasets/asteroid/frame-0000.vti",
                "timestep": 0.0,
            },
            {
                "index": 1,
                "location": "/datasets/asteroid/frame-0001.vti",
                "timestep": 1.0,
            },
        ],
        "arrays": [{"name": "prs", "association": "point", "components": 1}],
        "bounds": [-1.0, 1.0, -2.0, 2.0, -3.0, 3.0],
        "source_artifact": None,
    }
    digest = hashlib.sha256(
        json.dumps(
            intrinsic,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    descriptor = {
        **intrinsic,
        "fingerprint": {"algorithm": "sha256", "digest": digest},
    }

    [argument] = handler._kwargs_to_config_args({"dataset_descriptor": descriptor})
    key, payload = argument.split("=", 1)
    parsed = DatasetDescriptor.from_json(payload)

    assert key == "dataset_descriptor"
    assert json.loads(payload) == descriptor
    assert parsed.dataset_id == descriptor["dataset_id"]
    assert parsed.fingerprint == digest


def test_spack_specs_reject_option_injection() -> None:
    """Spack specs cannot be reinterpreted as Spack command options."""
    with pytest.raises(ValueError, match="cannot begin"):
        handler._validate_spack_specs(["--help"])


@pytest.mark.parametrize("specs", [[], ["demo"] * 33])
def test_spack_spec_collection_size_is_bounded(specs: list[str]) -> None:
    with pytest.raises(ValueError, match="between 1 and"):
        handler._validate_spack_specs(specs)


@pytest.mark.parametrize("spec", ["", "x" * 1025, "demo\ninvalid"])
def test_each_spack_spec_is_strictly_validated(spec: str) -> None:
    with pytest.raises(ValueError):
        handler._validate_spack_specs([spec])


def test_spack_capture_is_bounded_while_draining_both_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large child output retains a bounded tail without a pipe deadlock."""
    monkeypatch.setattr(handler, "_MAX_SPACK_CAPTURE_BYTES", 64)
    result = handler._run_bounded_process(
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
    assert len(result.stdout) == 64
    assert len(result.stderr) == 64
    assert result.stdout.endswith(b"TAIL")
    assert result.stderr.endswith(b"ERR")


def test_spack_capture_timeout_terminates_child() -> None:
    """A timed-out environment child is explicitly terminated."""
    with pytest.raises(subprocess.TimeoutExpired):
        handler._run_bounded_process(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=os.environ.copy(),
            timeout_seconds=1,
        )


def test_bounded_process_accepts_stdin_and_rejects_large_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = handler._run_bounded_process(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())",
        ],
        env=os.environ.copy(),
        timeout_seconds=10,
        stdin_payload=b"payload",
    )
    assert result.stdout == b"payload"

    monkeypatch.setattr(handler, "_MAX_SPACK_CAPTURE_BYTES", 1)
    with pytest.raises(ValueError, match="input exceeded"):
        handler._run_bounded_process(
            ["unused"], env={}, timeout_seconds=1, stdin_payload=b"x" * 66
        )


@pytest.mark.parametrize(
    "pipeline_id",
    [
        "",
        ".",
        "..",
        "name.",
        "CON",
        "con.txt",
        "LPT9.pipeline",
        "../escape",
        "/absolute",
        "name/child",
        "a" * 129,
    ],
)
def test_pipeline_identifiers_are_bounded_and_root_safe(pipeline_id: str) -> None:
    """Agent-controlled names cannot escape JARVIS pipeline roots."""
    with pytest.raises(ValueError, match="pipeline_id"):
        handler._validate_pipeline_id(pipeline_id)
    assert handler._validate_pipeline_id("valid-pipeline_1.0") == "valid-pipeline_1.0"


def test_pipeline_lock_keys_serialize_case_aliases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Case aliases map to one lock even on a case-sensitive filesystem."""
    monkeypatch.setenv("JARVIS_MCP_LOCK_DIR", str(tmp_path / "locks"))
    assert handler._pipeline_lock_path("Pipeline") == handler._pipeline_lock_path(
        "pipeline"
    )


@pytest.mark.asyncio
async def test_pipeline_lock_serializes_across_processes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A second process cannot enter even through a case alias."""
    lock_dir = tmp_path / "locks"
    monkeypatch.setenv("JARVIS_MCP_LOCK_DIR", str(lock_dir))
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    process = context.Process(
        target=_hold_pipeline_lock_process,
        args=(str(lock_dir), ready, release),
    )
    process.start()
    try:
        assert await asyncio.to_thread(ready.wait, 10)
        monkeypatch.setattr(handler, "_PIPELINE_LOCK_TIMEOUT_SECONDS", 0.2)
        with pytest.raises(RuntimeError, match="pipeline is busy"):
            async with handler._pipeline_operation_lock("shared-pipeline"):
                pytest.fail("second process acquired a held pipeline lock")
    finally:
        release.set()
        await asyncio.to_thread(process.join, 10)
        if process.is_alive():
            process.terminate()
            process.join(5)
    assert process.exitcode == 0


def test_runtime_environment_requires_explicit_nonsecret_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Credential-shaped and arbitrary variables are never persisted by default."""
    for name in ("AWS_ACCESS_KEY_ID", "GITHUB_PAT", "DATABASE_URL", "API_TOKEN"):
        assert handler._safe_runtime_environment_name(name) is False
    monkeypatch.setenv(
        "JARVIS_MCP_SPACK_ENV_ALLOWLIST",
        "AWS_ACCESS_KEY_ID,GITHUB_PAT,DATABASE_URL,API_TOKEN",
    )
    with pytest.raises(RuntimeError, match="invalid Spack environment allowlist"):
        handler._runtime_environment_allowlist()
    monkeypatch.delenv("JARVIS_MCP_SPACK_ENV_ALLOWLIST")
    assert handler._safe_runtime_environment_name("PATH") is True
    monkeypatch.setenv("JARVIS_MCP_SPACK_ENV_ALLOWLIST", "HDF5_ROOT")
    assert handler._safe_runtime_environment_name("HDF5_ROOT") is True


def test_runtime_environment_name_filters_invalid_and_transient_names() -> None:
    assert handler._safe_runtime_environment_name("INVALID-NAME") is False
    assert handler._safe_runtime_environment_name("BASH_FUNC_demo") is False
    assert handler._safe_runtime_environment_name("ACCESS_TOKEN") is False
    assert handler._safe_runtime_environment_name("SPACK_ROOT") is True


def test_no_spack_request_returns_explicit_provenance(tmp_path: Path) -> None:
    """Absence of a request and sidecar is machine-readable, never null."""
    pipeline = SimpleNamespace(
        env={},
        env_path=tmp_path / "environment.yaml",
        last_loaded_file=None,
    )

    metadata = handler._apply_spack_environment(pipeline, [])

    assert metadata == {
        "specs": [],
        "variable_names": [],
        "variable_count": 0,
        "environment_sha256": None,
        "persisted": False,
        "scheduler_reload": "execution_snapshot",
        "transaction_id": None,
        "disposition": "not_requested",
    }


def test_no_spec_reuse_rejects_stale_pipeline_yaml_environment(tmp_path: Path) -> None:
    """A committed sidecar cannot bless YAML state with a different digest."""
    pipeline = SimpleNamespace(
        env={"PATH": "/stale/bin"},
        env_path=tmp_path / "environment.yaml",
        last_loaded_file=None,
    )
    serialized = json.dumps(
        {"PATH": "/committed/bin"}, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    handler._write_spack_environment_state(
        pipeline,
        specs=["demo"],
        variable_names=["PATH"],
        previous_values={"PATH": None},
        environment_sha256=hashlib.sha256(serialized).hexdigest(),
        transaction_id="a" * 32,
    )

    with pytest.raises(RuntimeError, match="does not match pipeline YAML"):
        handler._apply_spack_environment(pipeline, [])


def test_secure_sidecars_reject_links_fifos_and_replacement(tmp_path: Path) -> None:
    """Sidecar readers never follow links or block on non-regular files."""
    pipeline = SimpleNamespace(env_path=tmp_path / "environment.yaml")
    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    if os.name != "nt":
        target.chmod(0o600)
    state_path = handler._spack_environment_state_path(pipeline)
    try:
        state_path.symlink_to(target)
    except OSError:
        assert os.name == "nt"
    else:
        with pytest.raises(RuntimeError, match="could not open|regular file"):
            handler._read_spack_environment_state_document(pipeline)
        state_path.unlink()

    if hasattr(os, "mkfifo"):
        os.mkfifo(state_path)
        with pytest.raises(RuntimeError, match="regular file"):
            handler._read_spack_environment_state_document(pipeline)
        state_path.unlink()
    else:
        assert os.name == "nt"

    transaction_id = "e" * 32
    handler._write_spack_environment_transaction(
        pipeline,
        transaction_id=transaction_id,
        rollback_values={"PATH": "/site/bin"},
        prior_source=None,
        environment_sha256="f" * 64,
    )
    pinned = handler._read_spack_environment_transaction_document(pipeline)
    assert pinned is not None
    replacement = tmp_path / "replacement.json"
    replacement.write_text(json.dumps(pinned.payload), encoding="utf-8")
    if os.name != "nt":
        replacement.chmod(0o600)
    os.replace(replacement, handler._spack_environment_transaction_path(pipeline))
    with pytest.raises(RuntimeError, match="changed before removal"):
        handler._clear_spack_environment_transaction(pipeline, expected=pinned)
    assert handler._spack_environment_transaction_path(pipeline).is_file()


def test_read_spack_state_rejects_size_parse_schema_and_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / handler._SPACK_ENVIRONMENT_STATE_FILENAME
    pipeline = SimpleNamespace(env_path=tmp_path / "environment.yaml")
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o600)
    monkeypatch.setattr(handler, "_MAX_SPACK_CAPTURE_BYTES", 1)
    with pytest.raises(RuntimeError, match="too large"):
        handler._read_spack_environment_state(pipeline)

    monkeypatch.setattr(handler, "_MAX_SPACK_CAPTURE_BYTES", 1024)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(RuntimeError, match="could not read"):
        handler._read_spack_environment_state(pipeline)

    path.write_text('{"schema_version":"wrong"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="unsupported schema"):
        handler._read_spack_environment_state(pipeline)

    path.write_text(
        '{"schema_version":"jarvis.mcp.spack-environment.v1",'
        '"specs":["demo"],"environment_sha256":"'
        + "a"
        * 64
        + '","variable_names":["API_TOKEN"],'
        '"previous_values":{"API_TOKEN":null}}',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="invalid variable names"):
        handler._read_spack_environment_state(pipeline)


def test_bash_executable_override_is_validated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An operator Bash override must resolve to a real executable file."""
    command = tmp_path / ("bash.exe" if os.name == "nt" else "bash")
    command.write_text("", encoding="utf-8")
    command.chmod(0o755)
    monkeypatch.setenv("JARVIS_MCP_BASH_COMMAND", str(command))

    assert handler._bash_executable() == str(command.resolve())

    monkeypatch.setenv("JARVIS_MCP_BASH_COMMAND", str(tmp_path / "missing-bash"))
    with pytest.raises(RuntimeError, match="does not exist"):
        handler._bash_executable()


def _submission(**overrides: object) -> dict[str, object]:
    document: dict[str, object] = {
        "schema_version": "jarvis.scheduler.submission.v1",
        "execution_id": "jarvis_expected",
        "provider": "slurm",
        "script_path": "/tmp/job.sh",
        "scheduler_job_id": "42",
        "scheduler_cluster": "ares",
        "submitted": True,
        "identity_source": "scheduler_submit_api",
        "state": "submitted",
        "wait": False,
        "terminal": False,
    }
    document.update(overrides)
    return document


def _handle(**overrides: object) -> dict[str, object]:
    document: dict[str, object] = {
        "schema_version": "jarvis.execution.handle.v1",
        "execution_id": "jarvis_expected",
        "pipeline_id": "pipeline",
        "mode": "scheduler",
        "scheduler_provider": "slurm",
        "scheduler_native_id": "42",
        "cluster": "ares",
    }
    document.update(overrides)
    return document


def _record(**overrides: object) -> dict[str, object]:
    handle = _handle()
    document: dict[str, object] = {
        "schema_version": "jarvis.execution.record.v1",
        "execution_id": handle["execution_id"],
        "pipeline_id": handle["pipeline_id"],
        "pipeline_name": handle["pipeline_id"],
        "mode": handle["mode"],
        "scheduler_provider": handle["scheduler_provider"],
        "scheduler_native_id": handle["scheduler_native_id"],
        "cluster": handle["cluster"],
        "state": "submitted",
        "submitted": True,
        "terminal": False,
        "created_at": "2026-07-12T12:00:00Z",
        "updated_at": "2026-07-12T12:00:01Z",
        "return_code": None,
        "error": None,
        "metadata": {"script_path": "/tmp/job.sh", "submission": _submission()},
    }
    document.update(overrides)
    return document


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (None, "omitted submission provenance"),
        (_submission(schema_version="wrong"), "schema is unsupported"),
        (_submission(execution_id="other"), "execution did not match"),
        (_submission(provider="pbs"), "provider did not match"),
        (_submission(scheduler_job_id="43"), "native identity did not match"),
        (_submission(scheduler_cluster="other"), "cluster did not match"),
        (_submission(submitted=False), "identity provenance is invalid"),
    ],
)
def test_scheduler_record_submission_rejects_forged_provenance(
    value: object | None, message: str
) -> None:
    record = _record(metadata={"script_path": "/tmp/job.sh", "submission": value})
    with pytest.raises(RuntimeError, match=message):
        handler._scheduler_submission_from_record(
            record,
            handle_document=_handle(),
        )


def test_execution_documents_reject_cross_identity_records() -> None:
    class Document:
        def __init__(self, value: dict[str, object]) -> None:
            self.value = value

        def to_dict(self) -> dict[str, object]:
            return self.value

    with pytest.raises(RuntimeError, match="schema or identity"):
        handler._execution_handle_document(
            Document(_handle(execution_id="forged")),
            expected_execution_id="jarvis_expected",
            expected_pipeline_id="pipeline",
        )
    with pytest.raises(RuntimeError, match="schema or identity"):
        handler._execution_record_document(
            Document(_record(pipeline_name="other")),
            expected_execution_id="jarvis_expected",
            expected_pipeline_id="pipeline",
        )
