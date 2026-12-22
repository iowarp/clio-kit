"""Fail CI when a pytest JUnit report contains skipped tests.

Every kept test must run. A test that only applies to one platform is selected
with a marker (``-m "not windows"``) rather than skipped, so a skip here is
always unexpected: each one is printed with its reason.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path


def skipped_tests(report: Path) -> list[str]:
    """Return ``id: reason`` for every skipped test case in a JUnit report."""
    try:
        root = ET.parse(report).getroot()
    except (OSError, ET.ParseError) as exc:
        raise SystemExit(f"error: cannot read JUnit report {report}: {exc}") from exc
    skipped = []
    for case in root.iter("testcase"):
        for child in case:
            if child.tag == "skipped":
                test = f"{case.get('classname', '')}::{case.get('name', '')}"
                skipped.append(f"{test}: {child.get('message', '').strip()}")
    return skipped


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="pytest JUnit XML")
    args = parser.parse_args(argv)
    skipped = [item for report in args.reports for item in skipped_tests(report)]
    for item in skipped:
        print(f"::error::Unexpected skip: {item}")
    if skipped:
        print(f"error: {len(skipped)} skipped test(s); skips fail CI", file=sys.stderr)
        return 1
    print("PASS: no skipped tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
