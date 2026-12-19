"""Inline previews are bounded independently of optional file output."""

from parallel_sort_mcp.mcp_handlers import (
    PREVIEW_BYTES,
    PREVIEW_LINES,
    _finish,
    filter_level_handler,
    parallel_sort_handler,
    sort_log_handler,
)


def test_inline_preview_and_complete_saved_result(tmp_path):
    lines = [f"event {i}" for i in range(5000)]
    for output in (None, str(tmp_path / "all.log")):
        result = _finish({"filtered_lines": lines}, "filtered_lines", output)
        assert result["filtered_lines"] == lines[:PREVIEW_LINES]
        assert result["truncated"] and result["total_result_lines"] == 5000
        if output:
            assert (tmp_path / "all.log").read_text().splitlines() == lines
            assert result["lines_written"] == 5000
        else:
            assert "lines_written" not in result


def test_one_large_unicode_line_is_bounded():
    result = _finish({"sorted_lines": ["\U0001f642" * PREVIEW_BYTES]}, "sorted_lines")
    assert result["truncated"]
    assert len(result["sorted_lines"][0].encode("utf-8")) <= PREVIEW_BYTES


async def test_output_file_gets_everything_and_reply_is_a_bounded_preview(tmp_path):
    source = tmp_path / "big.log"
    lines = [
        f"2026-01-01 {m // 60:02d}:{m % 60:02d}:00 INFO event {m}" for m in range(250)
    ]
    source.write_text("\n".join(reversed(lines)) + "\n")
    for handler, key, args in (
        (parallel_sort_handler, "sorted_lines", ()),
        (sort_log_handler, "sorted_lines", ()),
        (filter_level_handler, "filtered_lines", (["INFO"],)),
    ):
        out = tmp_path / f"{handler.__name__}.log"
        result = await handler(str(source), *args, str(out))
        assert (
            out.read_text().splitlines()
            == sorted(lines)[:: 1 if key == "sorted_lines" else -1]
        )
        assert result[key] == out.read_text().splitlines()[:PREVIEW_LINES]
        assert result["truncated"] is True
        assert (result["lines_returned"], result["lines_written"]) == (100, 250)
    result = await sort_log_handler(str(source))
    assert result["sorted_lines"] == lines[:PREVIEW_LINES] and result["truncated"]
    assert "lines_written" not in result
