"""P3 a priori K1 calibration and late checks on fixed real images. No devices."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from ppo.policy_io import tool_xyz
from v5_dual.route import turn
from v5_dual.servo import clip_step
from v10_dual_p2.replay import replay as old_replay
from v10_dual_p12 import controller
from v10_dual_p12.archive import read_survey
from v10_dual_p12.gui import session
from v10_dual_p12.gui.window import Window
from v10_dual_p12.pick_optics import APPROACH, PickOptics
from v10_dual_p12.policy import Policy
from v10_dual_p12.replay import replay
from v10_dual_p12.tests.test_p2 import RUN, recorded_dispatch

LATEST = Path(
    "output/ppo/v10_dual_p2/20261227_181458_382908_v10_gui/20261227_181529_681571_AF4_BE3_pick"
)
P0 = Path(
    "output/ppo/v10_dual_p0/20261227_165442_313481_v10_gui/20261227_165515_224735_AF4_BE4_pick"
)


@pytest.fixture(scope="module")
def net():
    return Policy()


@pytest.fixture(scope="module")
def traces(net):
    return old_replay(LATEST, net)["predictions"], replay(LATEST, net)["predictions"]


def implied(k1, k2):
    a, b = (tool_xyz(r["flange_pose_m_rad"])[:2] for r in (k1, k2))
    return k2["control_mm"][:2] + turn("AF4")[:2, :2].T @ (1000 * (b - a))


def test_no_current_run_or_grasp_labels_in_k1(net):
    keys = APPROACH["references"]
    assert len(keys) == 4 and {k["order"] for k in keys} == {RUN.name, P0.name}
    assert LATEST.name not in json.dumps(APPROACH)
    found = []
    for order, dst in ((RUN, "BE3"), (P0, "BE4")):
        optic = PickOptics(read_survey(order, ("AF4", dst), net))
        rows = old_replay(order, net)["predictions"]
        for i in (2, 4):
            k1, k2 = rows[i : i + 2]
            labels = [k1["label"], k2["label"]]
            r = next(k for k in keys if k["order"] == order.name and k["frames"] == labels)
            assert r["live_sha256"] == hashlib.sha256((order / "live.jsonl").read_bytes()).hexdigest()
            for name, sha in zip(labels, r["hashes"], strict=True):
                assert hashlib.sha256((order / (name + "_wrist.png")).read_bytes()).hexdigest() == sha
            z = 1000 * k1["flange_pose_m_rad"][2]
            mouth = optic.intersect(k1["pick_rim"]["rim_uv"], z)
            value = optic.pixel(mouth - implied(k1, k2), z)
            np.testing.assert_allclose(r["uv"], value, atol=1e-5, rtol=0)
            found.append(value)
    np.testing.assert_allclose(optic.approach_uv, np.mean(found, axis=0), atol=1e-5, rtol=0)


def test_only_k1_horizontal_command_changes(traces):
    old, new = traces
    assert [x["k"] for x in new] == [0, 0, 1, 2, 1, 2]
    for x, y in zip(old, new, strict=True):
        for field in ("memory", "recurrent_mm", "hidden_norm", "raw_mm", "height_mm"):
            np.testing.assert_array_equal(x[field], y[field])
        for field in ("rim_uv", "hint_uv", "search_axis_uv", "p0_xy_mm"):
            np.testing.assert_array_equal(x["pick_rim"][field], y["pick_rim"][field])
        np.testing.assert_array_equal(x["control_mm"][2], y["control_mm"][2])
        np.testing.assert_array_equal(y["bounded_mm"], clip_step(y["k"], y["control_mm"]))
        if y["k"] == 1:
            assert y["pick_rim"]["reference"] == "approach_uv"
            assert not np.allclose(x["bounded_mm"][:2], y["bounded_mm"][:2])
        else:
            np.testing.assert_array_equal(x["control_mm"], y["control_mm"])


def test_actual_af4_direction_and_projection(traces):
    old, new = traces
    for i in (2, 4):
        guide = implied(old[i], old[i + 1])
        before, after = (t[i]["bounded_mm"][:2] for t in (old, new))
        assert np.linalg.norm(guide - after) < np.linalg.norm(guide - before)
    rotation = turn("AF4")[:2, :2]
    np.testing.assert_allclose(rotation @ old[2]["bounded_mm"][:2], [-0.19954, 0.43656], atol=1e-5)
    np.testing.assert_allclose(rotation @ new[2]["bounded_mm"][:2], [0.44341, 0.10226], atol=1e-5)


def test_preserve_latest_two_refusals(traces):
    for trace in traces:
        for index, value in ((3, 0.514956), (5, 0.4266)):
            k = trace[index]
            assert not k["frame_confirmation_only"]
            assert np.linalg.norm(k["control_mm"][:2]) == pytest.approx(value, abs=0.0001)
            assert abs(k["control_mm"][2]) < 0.30 and abs(k["confirmation_height_mm"]) < 0.32


@pytest.mark.parametrize("folder, expected", [(RUN, "pick_entry"), (LATEST, "new_stills_required")])
def test_fixed_image_dispatch_is_not_a_physical_result(net, folder, expected):
    result = recorded_dispatch(controller, net, folder, replay(folder, net)["predictions"])
    assert result["branch"] == expected
    assert result["steps"].count("retry") == 1
    assert result["grip_result"] is None and not result["hardware_operated"]
    assert result["checks"] == [False, folder == RUN]


def test_panel_separates_reference_command_and_jaw_request(traces):
    snap = traces[1][2]
    log = object.__new__(session.PanelIO)
    log.rig = Mock()
    ui = Mock(stopping=False)
    with (
        patch.object(session.Station, "record"),
        patch.object(session, "snapshots", return_value={}),
        patch.object(session, "emit") as send,
    ):
        log.record("v10_rgb", pose=snap["flange_pose_m_rad"],
                   after_inference_pose=snap["flange_pose_m_rad"], **snap)
        xy = turn("AF4")[:2, :2] @ snap["bounded_mm"][:2]
        log.record("correction", stage=0, k=1, base_xy_mm=xy)
        for call in send.call_args_list:
            data = dict(kind=call.args[0], **call.kwargs)
            json.dumps(data, allow_nan=False)
            Window.receive(ui, data)
        texts = [call.args[0] for call in ui.note.call_args_list]
        assert any("341.96" in s and "364.02" in s for s in texts)
        assert any("+0.443" in s and "+0.102" in s for s in texts)
        assert all("已请求抓取闭爪" not in s for s in texts)
        Window.receive(ui, dict(kind="jaw", phase="clamp", width=5.1))
        assert "已请求抓取闭爪" in ui.note.call_args.args[0]
