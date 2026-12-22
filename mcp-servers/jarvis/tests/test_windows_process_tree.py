"""Real Windows Job Object process-tree containment tests."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jarvis_mcp import windows_job
from jarvis_mcp.capabilities import jarvis_handler as handler

pytestmark = pytest.mark.windows


def test_job_rejects_and_kills_a_real_retained_descendant(tmp_path: Path) -> None:
    """A completed broker cannot silently leave a descendant running."""
    pid_path = tmp_path / "descendant.pid"
    descendant_code = "import time; time.sleep(60)"
    parent_code = (
        "import pathlib,subprocess,sys;"
        f"child=subprocess.Popen([sys.executable,'-c',{descendant_code!r}],"
        "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,"
        "stderr=subprocess.DEVNULL);"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(child.pid),encoding='ascii')"
    )
    process, job = windows_job.spawn_windows_job_process(
        [sys.executable, "-c", parent_code],
        shell=False,
        stdin_payload=None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert process.wait(timeout=15) == 0
        descendant_pid = int(pid_path.read_text(encoding="ascii"))
        assert windows_job.process_start_identity(descendant_pid) is not None
        with pytest.raises(
            RuntimeError,
            match=r"left [1-9][0-9]* Windows Job Object descendants",
        ):
            job.ensure_empty(process, timeout_seconds=5)
        assert job.terminated_for_capture is True
        assert windows_job.process_start_identity(descendant_pid) is None
    finally:
        job.close(process, timeout_seconds=5)
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()


def test_windows_job_cleans_pipe_holder_after_parent_exit(tmp_path: Path) -> None:
    """A child retaining capture pipes is owned after its parent exits."""
    pid_path = tmp_path / "pipe-holder.pid"
    child_code = "import time; time.sleep(60)"
    parent_code = (
        "import subprocess,sys; "
        "kwargs={'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP}; "
        f"child=subprocess.Popen([sys.executable,'-c',{child_code!r}],**kwargs); "
        f"open({str(pid_path)!r},'w',encoding='ascii').write(str(child.pid))"
    )
    started = time.monotonic()

    result = handler._run_bounded_process(
        [sys.executable, "-c", parent_code],
        env=os.environ.copy(),
        timeout_seconds=20,
    )

    assert result.returncode == 0
    assert time.monotonic() - started < 12
    child_pid = int(pid_path.read_text(encoding="ascii"))
    assert windows_job.process_start_identity(child_pid) is None
