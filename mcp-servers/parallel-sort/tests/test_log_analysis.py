"""Sorting, statistics, filtering, patterns and exports on real log files."""

from parallel_sort_mcp.implementation.export_handler import export_to_csv
from parallel_sort_mcp.implementation.filter_handler import (
    apply_filter_preset,
    filter_by_keyword,
    filter_by_time_range,
    filter_logs,
)
from parallel_sort_mcp.implementation.pattern_detection import (
    detect_patterns,
    normalize_message_for_pattern,
)
from parallel_sort_mcp.implementation.sort_handler import sort_log_by_timestamp
from parallel_sort_mcp.implementation.statistics_handler import (
    analyze_log_statistics,
)
from parallel_sort_mcp.mcp_handlers import (
    detect_patterns_handler,
    export_csv_handler,
    filter_keyword_handler,
    sort_log_handler,
    summary_report_handler,
)


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


async def test_sort_orders_valid_lines_and_sets_aside_invalid_ones(tmp_path):
    log = write(
        tmp_path,
        "mixed.log",
        "2024-01-02 10:00:00 INFO Valid entry\n"
        "Invalid line without timestamp\n"
        "2024-01-01 08:30:00 DEBUG Another valid entry\n"
        "2024/01/03 14:45:00 ERROR Wrong timestamp format\n"
        "2024-01-01 09:15:00 WARN Valid entry again",
    )
    result = await sort_log_by_timestamp(log)
    assert (result["total_lines"], result["valid_lines"], result["invalid_lines"]) == (
        5,
        3,
        2,
    )
    assert len(result["invalid_entries"]) == 2
    assert result["sorted_lines"] == [
        "2024-01-01 08:30:00 DEBUG Another valid entry",
        "2024-01-01 09:15:00 WARN Valid entry again",
        "2024-01-02 10:00:00 INFO Valid entry",
    ]


async def test_statistics_on_real_logs(tmp_path):
    mixed = write(
        tmp_path,
        "mixed.log",
        "2024-01-01 08:30:00 DEBUG System initialized\n"
        "2024-01-01 09:15:00 WARN Memory usage high\n"
        "2024-01-01 10:00:00 INFO Application started\n"
        "2024-01-01 11:30:00 ERROR Connection failed\n"
        "Invalid line without timestamp",
    )
    stats = (await analyze_log_statistics(mixed))["statistics"]
    basic = stats["basic_statistics"]
    assert (basic["total_lines"], basic["valid_entries"]) == (5, 4)
    assert basic["success_rate"] == 80.0
    assert stats["quality_metrics"]["completeness_score"] == 80.0

    levels = write(
        tmp_path,
        "levels.log",
        "2024-01-01 08:30:00 ERROR First error\n"
        "2024-01-01 09:15:00 ERROR Second error\n"
        "2024-01-01 10:00:00 WARN Warning message\n"
        "2024-01-01 18:30:00 INFO Info message",
    )
    stats = (await analyze_log_statistics(levels))["statistics"]
    distribution = stats["log_level_analysis"]["level_distribution"]
    assert distribution["ERROR"] == {"count": 2, "percentage": 50.0}
    assert distribution["WARN"]["percentage"] == 25.0
    assert stats["log_level_analysis"]["error_rate"] == 50.0
    assert stats["temporal_analysis"]["duration_seconds"] == 36000.0
    assert stats["temporal_analysis"]["total_events"] == 4


async def test_filters_select_the_expected_lines(tmp_path):
    log = write(
        tmp_path,
        "app.log",
        "2024-01-01 08:30:00 DEBUG User authentication started\n"
        "2024-01-01 09:15:00 ERROR User authentication failed\n"
        "2024-01-01 09:45:00 INFO Database connection successful\n"
        "2024-01-01 10:30:00 ERROR Database connection timeout\n"
        "2024-01-01 11:00:00 FATAL Login database authentication failed\n"
        "2024-01-01 12:00:00 WARN Disk space low",
    )
    both = await filter_logs(
        log,
        [
            {"field": "level", "operator": "equals", "value": "ERROR"},
            {"field": "message", "operator": "contains", "value": "authentication"},
        ],
        "and",
    )
    assert both["filtered_lines"] == [
        "2024-01-01 09:15:00 ERROR User authentication failed"
    ]
    either = await filter_logs(
        log,
        [
            {"field": "level", "operator": "in", "value": ["WARN", "FATAL"]},
            {"field": "message", "operator": "regex", "value": r"timeout$"},
        ],
        "or",
    )
    assert either["matched_lines"] == 3
    keywords = await filter_by_keyword(
        log, ["login", "database"], case_sensitive=False, match_all=True
    )
    assert keywords["filtered_lines"] == [
        "2024-01-01 11:00:00 FATAL Login database authentication failed"
    ]
    window = await filter_by_time_range(
        log, "2024-01-01 09:00:00", "2024-01-01 10:00:00"
    )
    assert [line[11:19] for line in window["filtered_lines"]] == [
        "09:15:00",
        "09:45:00",
    ]
    preset = await apply_filter_preset(log, "warnings_and_errors")
    assert preset["matched_lines"] == 4


async def test_keyword_filter_honours_case_sensitivity(tmp_path):
    log = write(
        tmp_path,
        "app.log",
        "2026-01-01 10:20:00 ERROR Disk FULL on node7\n"
        "2026-01-01 10:00:00 [ERROR] disk full on node3\n",
    )
    assert (await filter_keyword_handler(log, ["FULL"]))["matched_lines"] == 2
    sensitive = await filter_keyword_handler(log, ["FULL"], True)
    assert sensitive["filtered_lines"] == [
        "2026-01-01 10:20:00 ERROR Disk FULL on node7"
    ]


async def test_error_clusters_and_message_normalisation(tmp_path):
    log = write(
        tmp_path,
        "burst.log",
        "2024-01-01 08:30:00 ERROR Database connection failed\n"
        "2024-01-01 08:30:30 ERROR Query timeout\n"
        "2024-01-01 08:31:00 ERROR Connection lost\n"
        "2024-01-01 10:00:00 INFO System recovered\n"
        "2024-01-01 12:00:00 ERROR Single error",
    )
    clusters = (await detect_patterns(log))["patterns"]["error_clusters"]["clusters"]
    assert clusters[0]["error_count"] == 3
    for original, expected in [
        ("User 123 logged in", "User NUMBER logged in"),
        ("Connection to 192.168.1.1 failed", "Connection to IP_ADDRESS failed"),
        ("File /var/log/app.log opened", "File FILE_PATH opened"),
        ("Request to https://api.example.com/users", "Request to URL"),
    ]:
        assert normalize_message_for_pattern(original) == expected


async def test_unsorted_bracketed_log_through_the_handlers(tmp_path):
    log = write(
        tmp_path,
        "app.log",
        "2026-01-01 10:20:00 ERROR Disk FULL on node7\n"
        "2026-01-01 10:00:00 [ERROR] disk full on node3\n"
        "2026-01-01 10:01:00 INFO request served\n"
        "2026-01-01 10:02:00 [ERROR] timeout\n",
    )
    data = await sort_log_handler(log)
    report = await summary_report_handler(data)
    assert report["structured_data"]["log_level_distribution"] == {
        "ERROR": 3,
        "INFO": 1,
    }
    assert report["structured_data"]["time_analysis"]["time_span_seconds"] == 1200.0
    csv_rows = (await export_csv_handler(data))["content"].splitlines()
    assert csv_rows[1].startswith("1,2026-01-01 10:00:00,ERROR,disk full on node3,")

    result = await detect_patterns_handler(log, ["error_clusters"])
    assert list(result["patterns"]) == ["error_clusters"]
    (cluster,) = result["patterns"]["error_clusters"]["clusters"]
    assert cluster["start_time"] == "2026-01-01T10:00:00"
    assert cluster["duration_seconds"] == 120.0 and cluster["error_count"] == 2


async def test_csv_export_columns(tmp_path):
    result = await export_to_csv(
        {
            "sorted_lines": [
                "2024-01-01 08:30:00 INFO Application started",
                "2024-01-01 09:15:00 ERROR Connection failed",
            ]
        },
        include_headers=True,
    )
    header, first, second = result["content"].splitlines()[:3]
    assert header.split(",")[:4] == ["line_number", "timestamp", "level", "message"]
    assert first.startswith("1,2024-01-01 08:30:00,INFO,Application started")
    assert second.startswith("2,2024-01-01 09:15:00,ERROR,Connection failed")
    assert result["rows_exported"] == 2
