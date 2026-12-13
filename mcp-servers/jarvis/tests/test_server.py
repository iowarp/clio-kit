"""Real-input and boundary tests for the JARVIS MCP server layer."""

import hashlib
import json
from copy import deepcopy

import pytest
from fastmcp.exceptions import ToolError


def test_service_runtime_response_model_is_closed_and_fingerprint_bound() -> None:
    """The MCP response preserves JARVIS's exact service and dataset identity."""
    from jarvis_mcp.capabilities.jarvis_handler import (
        _service_runtime_snapshot_document,
    )
    from jarvis_mcp.server import JarvisServiceRuntimeSnapshotDocument

    intrinsic = {
        "schema_version": "jarvis.dataset-descriptor.v1",
        "dataset_id": "asteroid-subset",
        "kind": "temporal-volume-series",
        "format": "vtk-image-data",
        "members": [
            {
                "index": 0,
                "location": "/datasets/asteroid/frame-0000.vti",
                "timestep": 0.0,
            }
        ],
        "arrays": [
            {
                "name": "pressure",
                "association": "point",
                "components": 1,
            }
        ],
        "bounds": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        "source_artifact": None,
    }
    fingerprint = hashlib.sha256(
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
        "fingerprint": {"algorithm": "sha256", "digest": fingerprint},
    }
    snapshot = {
        "schema_version": "jarvis.execution.service-runtimes.v1",
        "execution_id": "execution-1",
        "pipeline_id": "pipeline",
        "execution_state": "running",
        "terminal": False,
        "service_runtimes": [
            {
                "schema_version": "jarvis.service-runtime.v1",
                "execution_id": "execution-1",
                "package_name": "builtin.paraview",
                "package_id": "viewer",
                "service_instance_id": "service-1",
                "revision": 1,
                "lifecycle": "ready",
                "host": "127.0.0.1",
                "port": 21000,
                "protocol": "http",
                "health_path": "/healthz",
                "live_data_path": "/live-data",
                "events_path": "/events",
                "state_path": "/state",
                "command_path": "/commands",
                "delivery_mode": "push",
                "dataset_descriptor": descriptor,
                "message": None,
                "observed_at_epoch": 1.0,
            }
        ],
    }

    parsed = JarvisServiceRuntimeSnapshotDocument.model_validate(snapshot)
    assert (
        parsed.service_runtimes[0].dataset_descriptor.fingerprint.digest == fingerprint
    )

    token_sha256 = "a" * 64
    authenticated = deepcopy(snapshot)
    authenticated_runtime = authenticated["service_runtimes"][0]
    authenticated_runtime["schema_version"] = "jarvis.service-runtime.v2"
    authenticated_runtime["authorization"] = {
        "scheme": "bearer",
        "token_sha256": token_sha256,
    }
    authenticated_parsed = JarvisServiceRuntimeSnapshotDocument.model_validate(
        authenticated
    )
    assert authenticated_parsed.service_runtimes[0].schema_version == (
        "jarvis.service-runtime.v2"
    )
    assert authenticated_parsed.model_dump(mode="json")["service_runtimes"][0][
        "authorization"
    ] == {"scheme": "bearer", "token_sha256": token_sha256}

    v1_with_authorization = deepcopy(authenticated)
    v1_with_authorization["service_runtimes"][0]["schema_version"] = (
        "jarvis.service-runtime.v1"
    )
    with pytest.raises(ValueError, match="Extra inputs"):
        JarvisServiceRuntimeSnapshotDocument.model_validate(v1_with_authorization)

    v2_without_authorization = deepcopy(authenticated)
    v2_without_authorization["service_runtimes"][0].pop("authorization")
    with pytest.raises(ValueError, match="Field required"):
        JarvisServiceRuntimeSnapshotDocument.model_validate(v2_without_authorization)

    invalid_fingerprint = "NOT-A-LOWERCASE-SHA256"
    invalid_authorization = deepcopy(authenticated)
    invalid_authorization["service_runtimes"][0]["authorization"]["token_sha256"] = (
        invalid_fingerprint
    )
    with pytest.raises(ValueError) as invalid_error:
        JarvisServiceRuntimeSnapshotDocument.model_validate(invalid_authorization)
    assert invalid_fingerprint not in str(invalid_error.value)
    with pytest.raises(ValueError) as normalized_error:
        _service_runtime_snapshot_document(
            invalid_authorization,
            expected_execution_id="execution-1",
            expected_pipeline_id="pipeline",
        )
    assert invalid_fingerprint not in str(normalized_error.value)

    raw_token = "b" * 64
    raw_authorization = deepcopy(authenticated)
    raw_authorization["service_runtimes"][0]["authorization"] = {
        "scheme": "bearer",
        "token": raw_token,
    }
    with pytest.raises(ValueError) as raw_model_error:
        JarvisServiceRuntimeSnapshotDocument.model_validate(raw_authorization)
    assert raw_token not in str(raw_model_error.value)
    with pytest.raises(ValueError) as raw_handler_error:
        _service_runtime_snapshot_document(
            raw_authorization,
            expected_execution_id="execution-1",
            expected_pipeline_id="pipeline",
        )
    assert raw_token not in str(raw_handler_error.value)

    changed = deepcopy(snapshot)
    changed["service_runtimes"][0]["dataset_descriptor"]["dataset_id"] = "changed"
    with pytest.raises(ValueError, match="fingerprint"):
        JarvisServiceRuntimeSnapshotDocument.model_validate(changed)

    extended = deepcopy(snapshot)
    extended["service_runtimes"][0]["unversioned"] = True
    with pytest.raises(ValueError, match="Extra inputs"):
        JarvisServiceRuntimeSnapshotDocument.model_validate(extended)


def test_progress_response_models_are_closed_and_identity_checked():
    """Public progress models expose the exact stable JARVIS package schema."""
    from jarvis_mcp.server import (
        JarvisPackageProgressDocument,
        JarvisProgressEventDocument,
        JarvisProgressSnapshotDocument,
    )

    event = {
        "schema_version": "jarvis.progress.v1",
        "package_name": "builtin.gray_scott",
        "package_id": "simulation",
        "execution_id": "execution-1",
        "label": "timestep",
        "state": "running",
        "current": 4.0,
        "total": 10.0,
        "unit": "step",
        "message": "advanced simulation",
        "sequence": 3,
        "observed_at_epoch": 1.0,
        "determinate": True,
        "metadata": {"output": "gray-scott.bp"},
    }
    document = {
        "schema_version": "jarvis.execution.progress.v1",
        "execution_id": "execution-1",
        "pipeline_id": "pipeline-1",
        "execution_state": "running",
        "terminal": False,
        "packages": [
            {
                "package_id": "simulation",
                "package_name": "builtin.gray_scott",
                "event_count": 4,
                "latest": event,
            }
        ],
    }

    snapshot = JarvisProgressSnapshotDocument.model_validate(document)

    assert isinstance(snapshot.packages[0], JarvisPackageProgressDocument)
    assert isinstance(snapshot.packages[0].latest, JarvisProgressEventDocument)
    assert snapshot.packages[0].latest.current == 4.0

    extended = deepcopy(document)
    extended["packages"][0]["untrusted"] = True
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        JarvisProgressSnapshotDocument.model_validate(extended)

    forged = deepcopy(document)
    forged["packages"][0]["latest"]["execution_id"] = "other-execution"
    with pytest.raises(ValueError, match="execution identity did not match"):
        JarvisProgressSnapshotDocument.model_validate(forged)

    inconsistent = deepcopy(document)
    inconsistent["packages"][0]["latest"]["determinate"] = False
    with pytest.raises(ValueError, match="determinate must match"):
        JarvisProgressSnapshotDocument.model_validate(inconsistent)


@pytest.mark.asyncio
async def test_jarvis_edit_step_enforces_conditional_config():
    """Edit requires config and remove rejects it."""
    from jarvis_mcp.server import jarvis_edit_step_tool

    with pytest.raises(ToolError, match="config is required"):
        await jarvis_edit_step_tool("test", "step", operation="edit")
    with pytest.raises(ToolError, match="config is not accepted"):
        await jarvis_edit_step_tool("test", "step", {"nodes": 2}, operation="remove")


def test_execution_intent_local_and_direct_disable_scheduler():
    """Local and direct modes select single-node execution without a scheduler."""
    from jarvis_mcp.server import _execution_intent_to_pipeline_config

    assert _execution_intent_to_pipeline_config({"mode": "local"}) == {
        "scheduler": None,
        "hostfile": None,
    }
    assert _execution_intent_to_pipeline_config({"mode": "direct"}) == {
        "scheduler": None,
        "hostfile": None,
    }


def test_execution_intent_hostfile_path():
    """A hostfile path is passed through as a native JARVIS hostfile config."""
    from jarvis_mcp.server import _execution_intent_to_pipeline_config

    assert _execution_intent_to_pipeline_config(
        {"mode": "hostfile", "hostfile": "/tmp/hosts"}
    ) == {"scheduler": None, "hostfile": "/tmp/hosts"}


def test_execution_intent_hostfile_requires_target():
    """Hostfile mode needs either a hostfile path or explicit host names."""
    from jarvis_mcp.server import _execution_intent_to_pipeline_config

    with pytest.raises(ToolError, match="exactly one of hostfile or hosts"):
        _execution_intent_to_pipeline_config({"mode": "hostfile"})


def test_execution_intent_rejects_unknown_mode():
    """Unknown execution modes fail before they reach JARVIS."""
    from jarvis_mcp.server import _execution_intent_to_pipeline_config

    with pytest.raises(ToolError, match="execution.mode must be one of"):
        _execution_intent_to_pipeline_config({"mode": "magic"})


def test_execution_intent_rejects_unknown_and_incompatible_fields():
    """Typos and fields that a selected backend cannot honor fail closed."""
    from jarvis_mcp.server import _execution_intent_to_pipeline_config

    with pytest.raises(ToolError, match="Extra inputs are not permitted"):
        _execution_intent_to_pipeline_config({"mode": "cluster", "nodez": 2})
    with pytest.raises(ToolError, match="does not accept fields: nodes"):
        _execution_intent_to_pipeline_config({"mode": "local", "nodes": 2})
    with pytest.raises(ToolError, match="exactly one of hostfile or hosts"):
        _execution_intent_to_pipeline_config(
            {
                "mode": "hostfile",
                "hostfile": "/tmp/hosts",
                "hosts": ["n1"],
            }
        )


def test_execution_intent_rejects_nonpositive_resources():
    """Invalid resource counts fail before scheduler configuration is persisted."""
    from jarvis_mcp.server import _execution_intent_to_pipeline_config

    with pytest.raises(ToolError, match="greater than 0"):
        _execution_intent_to_pipeline_config({"mode": "cluster", "nodes": 0})


@pytest.mark.parametrize(
    "execution",
    [
        {"mode": "cluster", "job_name": "safe\n#SBATCH --exclusive"},
        {"mode": "cluster", "output": "out.log\nrm -rf /"},
        {"mode": "hostfile", "hostfile": "/tmp/hosts\nmalicious"},
        {"mode": "hostfile", "hosts": ["node-a\nattacker"]},
        {"mode": "hostfile", "hosts": ["--malicious"]},
    ],
)
def test_execution_intent_rejects_scheduler_and_host_injection(
    execution: dict[str, object],
) -> None:
    """Controls and option-shaped hosts fail before files or YAML are written."""
    from jarvis_mcp.server import _execution_intent_to_pipeline_config

    with pytest.raises(ToolError):
        _execution_intent_to_pipeline_config(execution)


def test_execution_intent_hostfile_entries():
    """Hostfile mode can materialize explicit host entries."""
    from jarvis_mcp.server import _execution_intent_to_pipeline_config

    assert _execution_intent_to_pipeline_config(
        {"mode": "hostfile", "hosts": ["n1", "n2"]}
    ) == {"scheduler": None, "hostfile_entries": ["n1", "n2"]}


def test_apply_tool_profile_rejects_unknown_profile():
    """Unknown profile names fail explicitly."""
    from jarvis_mcp.server import apply_tool_profile

    with pytest.raises(ValueError, match="profile must be one of"):
        apply_tool_profile("operator")
