"""A growing source opened with steps already written shows its latest step at once.

    pvpython latest_check.py OUT_DIR

Writes a three-step wavelet series, opens it growing and prints ``LATEST=<json>``
with the shown index and whether the view follows: on opening, on an earlier step
chosen through the time controls, and on the latest step chosen again.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from paraview import simple

from paraview_mcp.node.engine import Engine


def write(path: Path, scale: float) -> None:
    calc = simple.Calculator(Input=simple.Wavelet(), ResultArrayName="RTData")
    calc.Function = f"RTData*{scale}"
    simple.SaveData(str(path), proxy=calc)


def shown(engine: Engine) -> list[Any]:
    summary = engine.time_summary()
    return [summary["index"], summary["follow_latest"], "catching_up" in summary]


def main(out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        write(out / f"r_{i}.vti", 1.0 + i)
    engine = Engine(out / "latest-folder")
    engine.run(
        "open_view", {"path": str(out / "r_*.vti"), "new": True, "growing": True}
    )
    report: dict[str, Any] = {"opened": shown(engine)}
    engine.run("set_timestep", {"index": 0})
    report["earlier"] = shown(engine)
    engine.run("set_timestep", {"latest": True})
    report["latest"] = shown(engine)
    return report


if __name__ == "__main__":
    print("LATEST=" + json.dumps(main(Path(sys.argv[1]))), flush=True)
