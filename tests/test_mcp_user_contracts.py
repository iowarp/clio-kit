"""Shipped MCP user contracts: loadable, served by the CLI, and true to the wire."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, cast

import pytest
from click.testing import CliRunner

from clio_kit import main, mcp_contracts
from clio_kit.mcp_contracts import (
    HISTORICAL_USER_CONTRACT_ARTIFACTS,
    USER_CONTRACT_SPECS,
    canonical_json_bytes,
    generate_user_contract_artifacts,
    load_mcp_user_contract,
    load_mcp_user_contract_index,
    mcp_user_contract_digest,
)

JSON = dict[str, Any]
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_DIRECTORY = REPOSITORY_ROOT / "src" / "clio_kit" / "_mcp_contracts"


def _index_entries() -> list[JSON]:
    return cast(list[JSON], load_mcp_user_contract_index()["contracts"])


def test_every_current_and_historical_contract_loads_well_formed() -> None:
    """Every shipped artifact is indexed, verifies, and describes real tools."""
    entries = _index_entries()
    by_artifact = {entry["artifact"]: entry for entry in entries}
    shipped = {path.name for path in CONTRACT_DIRECTORY.glob("*.json")} - {"index.json"}
    expected = set(HISTORICAL_USER_CONTRACT_ARTIFACTS) | {
        spec.artifact_name for spec in USER_CONTRACT_SPECS
    }

    assert set(by_artifact) == shipped == expected
    for spec in USER_CONTRACT_SPECS:
        assert by_artifact[spec.artifact_name]["contract_id"] == spec.contract_id

    for entry in entries:
        contract_id = entry["contract_id"]
        artifact = load_mcp_user_contract(contract_id)
        tools = cast(list[JSON], artifact["tools"])

        assert artifact["contract_id"] == contract_id
        assert artifact["server_name"] == entry["server_name"]
        assert artifact["profile"] == "user"
        assert tools, contract_id
        names = [tool["name"] for tool in tools]
        assert all(isinstance(name, str) and name for name in names), contract_id
        assert len(set(names)) == len(names), contract_id
        assert artifact["tool_names"] == names
        assert all(isinstance(tool["inputSchema"], dict) for tool in tools)
        assert artifact["contract_sha256"] == mcp_user_contract_digest(tools)
        assert (
            artifact["wire_sha256"]
            == hashlib.sha256(canonical_json_bytes({"tools": tools})).hexdigest()
        )


def test_cli_lists_and_serves_every_contract() -> None:
    """`clio-kit mcp-contracts` lists all contracts; `mcp-contract` serves each."""
    runner = CliRunner()
    entries = _index_entries()

    listed = runner.invoke(main, ["mcp-contracts"])

    assert listed.exit_code == 0, listed.output
    assert sorted(line.split() for line in listed.output.splitlines()) == sorted(
        [entry["contract_id"], entry["contract_sha256"]] for entry in entries
    )
    for entry in entries:
        shown = runner.invoke(main, ["mcp-contract", entry["contract_id"]])
        assert shown.exit_code == 0, shown.output
        assert json.loads(shown.output) == load_mcp_user_contract(entry["contract_id"])


def test_committed_contracts_match_real_locked_stdio_tools_list() -> None:
    """The `--check` gate: committed artifacts match live locked stdio servers."""
    observed = generate_user_contract_artifacts(REPOSITORY_ROOT, check=True)

    assert [artifact["contract_id"] for artifact in observed] == [
        spec.contract_id for spec in USER_CONTRACT_SPECS
    ]


def test_unknown_traversal_and_tampered_contracts_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only exact indexed ids with untouched bytes are ever served."""
    runner = CliRunner()
    for contract_id in ("clio-kit-unknown-user-v1", "../index", "index.json"):
        with pytest.raises(ValueError, match="unknown MCP user contract"):
            load_mcp_user_contract(contract_id)
        assert runner.invoke(main, ["mcp-contract", contract_id]).exit_code != 0

    copy = tmp_path / "_mcp_contracts"
    shutil.copytree(CONTRACT_DIRECTORY, copy)
    monkeypatch.setattr(mcp_contracts, "_contract_data_directory", lambda: copy)
    historical = HISTORICAL_USER_CONTRACT_ARTIFACTS[0]
    entry = next(e for e in _index_entries() if e["artifact"] == historical)
    artifact = json.loads((copy / historical).read_text(encoding="utf-8"))
    artifact["tools"][0]["description"] = "Silently widened behaviour."
    (copy / historical).write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid MCP user contract identity"):
        load_mcp_user_contract(entry["contract_id"])

    index = json.loads((copy / "index.json").read_text(encoding="utf-8"))
    index["contracts"][0]["artifact"] = "../escape.json"
    (copy / "index.json").write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid MCP user contract index entry"):
        load_mcp_user_contract_index()
