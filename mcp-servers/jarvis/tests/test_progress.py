"""Production invariants for forwarding JARVIS-owned progress snapshots."""

from __future__ import annotations

import time
from copy import deepcopy
from typing import Any

import pytest

from jarvis_mcp.progress import progress_snapshot_document


def _snapshot(*, latest: dict[str, Any] | None = None) -> dict[str, Any]:
    event_count = 0 if latest is None else int(latest["sequence"]) + 1
    return {
        "schema_version": "jarvis.execution.progress.v1",
        "execution_id": "execution-a",
        "pipeline_id": "pipeline-a",
        "execution_state": "running",
        "terminal": False,
        "packages": [
            {
                "package_id": "render",
                "package_name": "builtin.paraview",
                "event_count": event_count,
                "latest": latest,
            }
        ],
    }


def _event(
    *,
    sequence: int,
    current: float | None = None,
    total: float | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "schema_version": "jarvis.progress.v1",
        "package_name": "builtin.paraview",
        "package_id": "render",
        "execution_id": "execution-a",
        "label": "frame",
        "state": "running",
        "message": "rendered a real frame",
        "sequence": sequence,
        "observed_at_epoch": time.time(),
        "determinate": current is not None and total is not None,
        "metadata": {"output": "frame.png"},
    }
    if current is not None:
        event["current"] = current
    if total is not None:
        event["total"] = total
    return event


def test_progress_snapshot_rejects_cross_execution_and_duplicate_packages() -> None:
    wrong = _snapshot(latest=_event(sequence=0))
    wrong["packages"].append(deepcopy(wrong["packages"][0]))
    with pytest.raises(RuntimeError, match="identity is invalid"):
        progress_snapshot_document(
            wrong,
            expected_execution_id="execution-a",
            expected_pipeline_id="pipeline-a",
        )

    wrong = _snapshot(latest=_event(sequence=0))
    wrong["packages"][0]["latest"]["execution_id"] = "execution-forged"
    with pytest.raises(RuntimeError, match="event identity did not match"):
        progress_snapshot_document(
            wrong,
            expected_execution_id="execution-a",
            expected_pipeline_id="pipeline-a",
        )


def test_progress_snapshot_rejects_fabricated_determinate_flag() -> None:
    wrong = _snapshot(latest=_event(sequence=0, current=1, total=2))
    wrong["packages"][0]["latest"]["determinate"] = False
    with pytest.raises(RuntimeError, match="determination did not match"):
        progress_snapshot_document(
            wrong,
            expected_execution_id="execution-a",
            expected_pipeline_id="pipeline-a",
        )


def test_progress_snapshot_rejects_extended_event_schema() -> None:
    """Unknown provider fields cannot silently extend the frozen JARVIS event."""
    wrong = _snapshot(latest=_event(sequence=0))
    wrong["packages"][0]["latest"]["untrusted"] = True
    with pytest.raises(RuntimeError, match="event fields are invalid"):
        progress_snapshot_document(
            wrong,
            expected_execution_id="execution-a",
            expected_pipeline_id="pipeline-a",
        )
