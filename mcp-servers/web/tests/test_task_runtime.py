"""Credential and TLS handling when discovering the remote task backend.

The remote CLIO Web Search service is served with pytest-httpx; credential encoding,
certificate persistence and the TLS requirement are the server's own code.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp.exceptions import ToolError
from pytest_httpx import HTTPXMock

from web_mcp.config import Settings
from web_mcp.task_runtime import resolve_task_runtime

_REMOTE = "https://clio-web.test:8089"


def _add_discovery_responses(httpx_mock: HTTPXMock, session: object) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{_REMOTE}/v1/capabilities",
        json={"task_backend": {"enabled": True}},
    )
    httpx_mock.add_response(
        method="POST",
        url=f"{_REMOTE}/v1/task-backend/session",
        json=session,
    )


def test_secure_remote_runtime_persists_discovered_ca(
    httpx_mock: HTTPXMock, tmp_path: Path
) -> None:
    """A rediss session persists its CA, requires verification and escapes credentials."""
    ca_pem = "-----BEGIN CERTIFICATE-----\ntest-ca\n-----END CERTIFICATE-----"
    _add_discovery_responses(
        httpx_mock,
        {
            "scheme": "rediss",
            "host": "valkey.internal",
            "port": 6380,
            "database": 3,
            "username": "agent user",
            "password": "p@ss word",
            "queue_name": "secure-fetches",
            "ca_pem": ca_pem,
        },
    )

    runtime = resolve_task_runtime(
        Settings(
            remote_url=_REMOTE,
            remote_token="deployment-token",  # noqa: S106 - test-only credential
            state_dir=str(tmp_path),
        )
    )

    assert runtime.url.startswith("rediss://agent%20user:p%40ss%20word@valkey.internal:6380/3?")
    assert "ssl_cert_reqs=required" in runtime.url
    assert (tmp_path / "valkey-ca.pem").read_text(encoding="utf-8") == ca_pem
    session_request = httpx_mock.get_requests()[1]
    assert session_request.headers["Authorization"] == "Bearer deployment-token"


def test_remote_runtime_rejects_tls_session_without_ca(
    httpx_mock: HTTPXMock, tmp_path: Path
) -> None:
    """A rediss session without a usable CA fails before Docket can connect unverified."""
    _add_discovery_responses(
        httpx_mock,
        {
            "scheme": "rediss",
            "host": "valkey.internal",
            "port": 6380,
            "queue_name": "fetches",
        },
    )

    with pytest.raises(ToolError, match="CA certificate"):
        resolve_task_runtime(Settings(remote_url=_REMOTE, state_dir=str(tmp_path)))
    assert not (tmp_path / "valkey-ca.pem").exists()
