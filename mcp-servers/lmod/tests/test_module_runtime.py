"""Exercise the real Bash boundary and the collection-name guard of the Lmod server."""

import asyncio
import os

import pytest
from lmod_mcp.capabilities import module_runtime, lmod_handler


@pytest.mark.asyncio
async def test_environment_survives_calls_and_arguments_are_not_shell_code(
    tmp_path, monkeypatch
):
    backend = tmp_path / "lmod"
    backend.write_text("""#!/bin/bash
if [[ "$2" == "restore" ]]; then
    printf 'export CLIO_MODULE_VALUE=%q\\n' "$3"
else
    printf '%s\\n' "$CLIO_MODULE_VALUE" >&2
fi
""")
    backend.chmod(0o755)
    monkeypatch.setenv("LMOD_CMD", str(backend))
    monkeypatch.setattr(module_runtime, "_changes", {})
    monkeypatch.setattr(module_runtime, "_removed", set())
    monkeypatch.setattr(module_runtime, "_lock", asyncio.Lock())
    marker = tmp_path / "unexpected"
    value = f"$(touch {marker})"
    assert (await lmod_handler._run_module_command(["restore", value], True))[2] == 0
    _, stderr, status = await lmod_handler._run_module_command(["list"], True)
    assert status == 0 and stderr.strip() == value
    assert not marker.exists()
    assert "CLIO_MODULE_VALUE" not in os.environ


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["../escape", "a/b", "..", "-f", ""])
async def test_collection_names_cannot_escape_the_collection_directory(
    name, monkeypatch
):
    """Lmod treats a name with separators as a path outside ~/.lmod.d."""

    async def never_run(*args, **kwargs):
        raise AssertionError(f"Lmod was invoked for {name!r}")

    monkeypatch.setattr(lmod_handler, "_run_module_command", never_run)
    saved = await lmod_handler.save_module_collection(name)
    restored = await lmod_handler.restore_module_collection(name)

    assert saved["success"] is False and restored["success"] is False
