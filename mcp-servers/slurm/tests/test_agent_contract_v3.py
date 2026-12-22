"""Contract schemas and the input, path and process bounds of the Slurm server."""

from __future__ import annotations

import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest
from fastmcp.exceptions import ToolError

from slurm_mcp import agent_contract
from slurm_mcp.agent_contract import (
    SlurmCancellation,
    SlurmClusterSnapshot,
    SlurmJobDescription,
    SlurmJobList,
    SlurmSubmission,
    contract_schemas,
    describe_job,
    request_cancellation,
    submit,
)
from slurm_mcp import server
from slurm_mcp.implementation.array_jobs import submit_array_job
from slurm_mcp.implementation.job_output import _read_output
from slurm_mcp.implementation.job_submission import _create_sbatch_script
from slurm_mcp.implementation.node_allocation import _expand_node_list
from slurm_mcp.implementation.utils import (
    read_regular_job_script,
    run_slurm_command,
)


EXPECTED_USER_TOOLS = (
    "slurm_submit",
    "slurm_list",
    "slurm_describe",
    "slurm_cluster",
    "slurm_cancel",
)


def _assert_every_object_schema_is_closed(schema: Any) -> None:
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            assert schema.get("additionalProperties") is False, schema
        for value in schema.values():
            _assert_every_object_schema_is_closed(value)
    elif isinstance(schema, list):
        for value in schema:
            _assert_every_object_schema_is_closed(value)


def test_user_contract_schemas_are_closed() -> None:
    """Every user-profile tool rejects undeclared arguments and result fields."""
    tools = {tool.name: tool for tool in server._registered_tools()}
    assert set(EXPECTED_USER_TOOLS) <= tools.keys()
    for name in EXPECTED_USER_TOOLS:
        tool = tools[name]
        _assert_every_object_schema_is_closed(tool.parameters)
        _assert_every_object_schema_is_closed(tool.output_schema)

    cancel = tools["slurm_cancel"]
    assert cancel.annotations.destructive_hint is True
    assert set(cancel.parameters["required"]) == {"job_id", "confirm_job_id"}


def test_result_contracts_are_closed() -> None:
    """Every public result model rejects additional fields recursively."""
    assert contract_schemas() == (
        SlurmSubmission,
        SlurmJobList,
        SlurmJobDescription,
        SlurmClusterSnapshot,
        SlurmCancellation,
    )
    for model in contract_schemas():
        _assert_every_object_schema_is_closed(model.model_json_schema())


def test_unknown_profile_fails_closed() -> None:
    """An unknown profile never silently exposes the full tool surface."""
    with pytest.raises(ValueError):
        server.apply_tool_profile("operator")


def test_submit_rejects_directive_injection_before_backend() -> None:
    """Array and resource values cannot inject additional SBATCH directives."""
    with patch.object(agent_contract, "submit_array_job") as backend:
        with pytest.raises(ToolError, match="array must be"):
            submit("job.sh", array="0-1\n#SBATCH --account=other")
    backend.assert_not_called()

    with patch.object(agent_contract, "submit_slurm_job") as backend:
        with pytest.raises(ToolError, match="partition contains unsupported"):
            submit("job.sh", partition="gpu; touch /tmp/bad")
    backend.assert_not_called()


def test_legacy_submission_rejects_sbatch_directive_injection(tmp_path: Any) -> None:
    """Admin and legacy names enforce injection checks at the backend boundary."""
    script = tmp_path / "job.sh"
    script.write_text("echo ok\n", encoding="utf-8")
    with pytest.raises(ValueError, match="job_name contains unsupported"):
        _create_sbatch_script(
            str(script),
            1,
            job_name="safe\nid > /tmp/injected",
        )
    with pytest.raises(ValueError, match="array_range must be"):
        submit_array_job(
            str(script),
            "0-1\n#SBATCH --account=other",
        )


def test_describe_rejects_non_native_job_id_without_queries() -> None:
    """Job lookups accept Slurm native IDs, not shell text or relay IDs."""
    with patch.object(agent_contract, "get_job_status") as backend:
        with pytest.raises(ToolError, match="scheduler-native Slurm ID"):
            describe_job("execution-abc; scancel 1")
    backend.assert_not_called()


def test_cancellation_requires_exact_confirmation_before_scancel() -> None:
    """A mismatch never reaches the destructive scheduler operation."""
    with patch.object(agent_contract, "cancel_slurm_job") as backend:
        with pytest.raises(ToolError, match="confirm_job_id must exactly match"):
            request_cancellation("123", confirm_job_id="124")
    backend.assert_not_called()


def test_output_reader_uses_a_bounded_tail(tmp_path: Any) -> None:
    """The v3 output path does not load an unbounded scheduler log into memory."""
    output = tmp_path / "job.out"
    output.write_text("prefix-" + ("x" * 100) + "-tail", encoding="utf-8")
    content, truncated = _read_output(str(output), max_chars=10)
    assert content == "xxxxx-tail"
    assert truncated is True


def test_job_scripts_are_regular_bounded_utf8_files(tmp_path: Any) -> None:
    """Submission reads through validated descriptors with an explicit byte cap."""
    script = tmp_path / "job.sh"
    script.write_bytes(b"echo ok\n")
    assert read_regular_job_script(str(script), max_bytes=64) == "echo ok\n"
    with pytest.raises(ValueError, match="exceeds"):
        read_regular_job_script(str(script), max_bytes=4)
    with pytest.raises(ValueError, match="not a regular file"):
        read_regular_job_script(str(tmp_path), max_bytes=64)


def test_real_command_runner_caps_output_and_times_out() -> None:
    """Production Popen execution bounds noisy and unresponsive Slurm commands."""
    result = run_slurm_command(
        [sys.executable, "-c", "import sys; sys.stdout.write('x' * 100000)"],
        max_stdout_bytes=128,
        max_stderr_bytes=128,
    )
    assert len(result.stdout.encode("utf-8")) == 128
    assert result.stdout_truncated is True

    with pytest.raises(subprocess.TimeoutExpired):
        run_slurm_command(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout=0.05,
            max_stdout_bytes=128,
            max_stderr_bytes=128,
        )


def test_node_list_ranges_expand_with_their_padding() -> None:
    assert _expand_node_list("node[01-03]") == ["node01", "node02", "node03"]
    assert _expand_node_list("gpu[001-003]") == ["gpu001", "gpu002", "gpu003"]
    assert _expand_node_list("node01") == ["node01"]
