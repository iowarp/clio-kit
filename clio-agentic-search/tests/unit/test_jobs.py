"""Tests for the async job queue's cancellation semantics."""

from __future__ import annotations

from clio_agentic_search.jobs import JobQueue, JobStatus


def test_cancel_pending_job() -> None:
    queue = JobQueue()
    job = queue.submit("local_fs")
    assert queue.cancel(job.job_id)
    assert job.status == JobStatus.CANCELLED
    assert job.cancellation_token.is_cancelled


def test_mark_completed_does_not_override_cancelled() -> None:
    queue = JobQueue()
    job = queue.submit("local_fs")
    queue.cancel(job.job_id)
    queue.mark_completed(job.job_id, {"indexed_files": 1})
    assert job.status == JobStatus.CANCELLED
    assert job.result is None
