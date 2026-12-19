"""Parsing real Darshan 3.5 ``darshan-parser --base`` output."""

from darshan_mcp.capabilities.native_text import parse_native_text

TRACE = """# darshan log version: 3.41
# uid: 1000
# jobid: 360
# start_time: 1789096172
# end_time: 1789096172
# run time: 0.0033
# nprocs: 2
# POSIX module: 125 bytes (compressed), ver=4
# MPI-IO module: 120 bytes (compressed), ver=3
POSIX\t0\t123\tPOSIX_READS\t4\t/data/a.bin\t/\text4
POSIX\t1\t123\tPOSIX_READS\t4\t/data/a.bin\t/\text4
POSIX\t0\t123\tPOSIX_BYTES_READ\t16384\t/data/a.bin\t/\text4
POSIX\t1\t123\tPOSIX_BYTES_READ\t16384\t/data/a.bin\t/\text4
MPI-IO\t-1\t123\tMPIIO_BYTES_READ\t32768\t/data/a.bin\t/\text4
"""

TIMESTAMPS = "\n".join(
    [
        "# darshan log version: 3.41",
        "# start_time: 1790951189",
        "# end_time: 1790951199",
        "# run time: 10.0",
        "POSIX\t0\t1\tPOSIX_F_WRITE_START_TIMESTAMP\t8.5\t/f\t/\text4",
        "POSIX\t0\t1\tPOSIX_F_WRITE_END_TIMESTAMP\t9.5\t/f\t/\text4",
        "POSIX\t0\t1\tPOSIX_F_READ_START_TIMESTAMP\t0.000000\t/f\t/\text4",
    ]
)


def test_native_counters_preserve_integers_and_do_not_double_count_layers():
    parsed = parse_native_text(TRACE)
    assert parsed["job"]["runtime"] == 0.0033
    assert parsed["job"]["job_id"] == 360
    file = parsed["files"]["/data/a.bin"]
    assert file["bytes_read"] == 32768
    assert file["read_ops"] == 8
    assert isinstance(file["read_ops"], int)
    assert file["counter_layer"] == "POSIX"


def test_activity_windows_ignore_unset_timestamps():
    parsed = parse_native_text(TIMESTAMPS)
    assert parsed["activity_windows"] == {
        "POSIX": {"write": {"first": 8.5, "last": 9.5}}
    }
