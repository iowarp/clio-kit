"""The real engine, when its environment is already on this machine.

These do not install it (about a gigabyte): without it each is skipped and says
so. ``acceptance/run.py`` installs it and runs the whole set with a browser.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import nrrd
import numpy as np
import pytest

from slicer3d_mcp import config, engine_env
from slicer3d_mcp.engine_link import Engine, EngineError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acceptance"))
import make_block

pytestmark = pytest.mark.engine

THRESHOLD = """
from trame_slicer.segmentation import SegmentationEffectThreshold
segment = editor.add_empty_segment(segment_name="void")
effect = editor.set_active_effect_type(SegmentationEffectThreshold)
effect.set_threshold_min_max_values((0, {threshold}))
effect.apply()
editor.deactivate_effect()
result = int(np.count_nonzero(editor.get_segment_labelmap(segment, as_numpy_array=True)))
"""


@pytest.fixture(scope="module")
def engine(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[Engine, Path, dict]]:
    if not engine_env.is_ready(config.engine_folder()):
        pytest.skip(
            f"engine_not_installed: no engine environment under {config.engine_folder()}; "
            "the first open_view or acceptance/run.py installs it"
        )
    folder = tmp_path_factory.mktemp("engine")
    patch = pytest.MonkeyPatch()
    patch.setenv("SLICER3D_STATE_DIR", str(folder / "state"))
    patch.delenv(config.ENDPOINT_ENV, raising=False)
    truth = make_block.write(folder / "block", 64, 7)
    link = Engine()
    try:
        link.ensure()
        yield link, folder, truth
    finally:
        link.close()
        patch.undo()


def test_a_script_thresholds_to_the_known_mask(
    engine: tuple[Engine, Path, dict],
) -> None:
    link, folder, truth = engine
    opened = link.command("open", path=str(folder / "block" / "block.nrrd"))
    assert opened["dimensions"] == [64, 64, 64]
    answer = link.command("script", code=THRESHOLD.format(threshold=truth["threshold"]))
    assert answer["result"] == truth["void_voxels"]


def test_a_script_that_raises_changes_nothing(
    engine: tuple[Engine, Path, dict],
) -> None:
    link, _, _ = engine
    before = link.revision(-1, 0)["segments"]
    with pytest.raises(EngineError) as caught:
        link.command(
            "script",
            code="editor.add_empty_segment(segment_name='x')\nraise ValueError('boom')",
        )
    assert caught.value.code == "script_error" and "ValueError: boom" in caught.value.text
    assert link.revision(-1, 0)["segments"] == before


def test_the_label_volume_equals_the_mask(engine: tuple[Engine, Path, dict]) -> None:
    link, folder, _ = engine
    target = folder / "labels.nrrd"
    link.command("export", path=str(target))
    labels, header = nrrd.read(str(target))
    mask, mask_header = nrrd.read(str(folder / "block" / "mask.nrrd"))
    assert np.array_equal(labels, mask)
    assert np.allclose(header["space directions"], mask_header["space directions"])
    assert json.loads(header["segments"]) == {"1": "void"}


def test_a_capture_leaves_the_view_as_it_was(engine: tuple[Engine, Path, dict]) -> None:
    link, _folder, _truth = engine
    probe = (
        "view = [v for v in app.view_manager.get_slice_views()"
        " if v.get_orientation().lower() == 'axial'][0]\n"
        "view.update_size(137, 700)\n"
        "node = view._view_node\n"
        "result = [list(view.render_window().GetSize()), list(node.GetFieldOfView())]"
    )
    read = probe.replace("view.update_size(137, 700)\n", "")
    before = link.command("script", code=probe)["result"]
    picture = link.command("capture", view="axial")
    after = link.command("script", code=read)["result"]
    assert (picture["width"], picture["height"]) == (800, 800)
    assert after == before
    (width, height), field = after
    assert abs(field[0] / field[1] - width / height) < 0.02  # the slice follows its view


def test_requests_without_the_token_are_refused(
    engine: tuple[Engine, Path, dict],
) -> None:
    import urllib.error
    import urllib.request

    link, _, _ = engine
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(f"http://127.0.0.1:{link.port}/clio/health", timeout=10)
    assert caught.value.code == 401


def test_a_proxy_in_the_environment_is_not_asked_for_the_engine(
    engine: tuple[Engine, Path, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    link, _, _ = engine
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    assert link.revision(-1, 0)["revision"] >= 0
