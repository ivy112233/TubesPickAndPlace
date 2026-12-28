"""Offline archive regression tests. Do not create drivers, camera objects or synthetic feedback."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
from ppo import live, vision
from ppo.approach import live_views
from ppo.calibration import rgb as station_rgb
from ppo.policy_io import Reading
from ppo.vision import read
from tube_sorting.common.workflow import central_insert as insert
from tube_sorting.common.workflow.types import RobotSnapshot
from v5_dual import placement
from v5_dual.policy import station_rgb as camera_transport
from v5_dual.route import turn
from v5_dual.station import inventory_result

from v10_dual.__main__ import parse
from v10_dual.archive import events, inspect_survey, observation, read_start, read_survey, rgb
from v10_dual.bridge import Handoff, bind_survey
from v10_dual.frames import Planes
from v10_dual.policy import YAW, History, Policy, slots
from v10_dual.press import assess
from v10_dual.replay import replay

ARCHIVE = Path("output/ppo")
V = ARCHIVE / "v5_dual/20261225_235621_888252_v5_dual_AF5_BE4_run"
PAIR = ("AF5", "BE4")


@pytest.fixture(scope="session")
def net():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    return Policy()


@pytest.fixture(scope="session")
def station(net):
    cfg, _, profile = live.settings()
    return Handoff.prepare(cfg, read_survey(V, PAIR, net), read_start(V), profile)


def test_real_weights(net):
    assert len(net.hashes) == 6
    assert len(YAW) == 128
    assert all(not module.training for module in (net.survey, *net.actors.values(), *net.detail))


def test_no_device_parser():
    for command in ("run", "dry", "inventory", "single", "pick", "observe"):
        with pytest.raises(SystemExit):
            parse([command])
    assert parse(["plan", "af5", "be4", "--record", str(V)]).source == "AF5"


@pytest.mark.parametrize(
    "pair", [("BF5", "AE4"), ("AF5", "AE4"), ("AJ1", "BE4"), ("AF5", "BI4"), ("AF5", "BJ10")]
)
def test_reject_wrong_order(pair):
    with pytest.raises(ValueError):
        slots(*pair)


def test_vision_without_marker_or_reference_inventory(net, monkeypatch, tmp_path):
    blocked = Mock(side_effect=AssertionError("marker or prior stock used for inference"))
    monkeypatch.setattr(station_rgb, "tag_center", blocked)
    monkeypatch.setattr(vision, "side_marks", blocked)
    monkeypatch.setattr(vision, "detect_marker_corners", blocked)
    monkeypatch.setattr(vision, "solve_placement_poses", blocked)
    for name in (
        "observation/frame.json",
        "observation/camera_intrinsics.json",
        "observation/wrist_original.png",
        "survey_side_original.png",
    ):
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((V / name).read_bytes())
    rec = inspect_survey(tmp_path, PAIR, net)
    assert rec["ready_for_planning"]
    np.testing.assert_allclose(rec["logits"], [7.121515, -2.131287], atol=2e-5)
    assert rec["inventory"]["B"]["J2"] is True  # recorded mismatch, never overridden
    assert rec["slot_base_mm"].shape == (2, 3)
    blocked.assert_not_called()


@pytest.mark.parametrize(
    "pair,reason",
    [(("AB2", "BE4"), "predicted_empty_source"), (("AF5", "BD5"), "predicted_occupied_destination")],
)
def test_negative_visual_request(net, pair, reason):
    s = read_survey(V, pair, net)
    before = read(V / "inventory.json")
    assert [s.inventory[x[0]][x[1:]] for x in pair] == [before[x[0]][x[1:]] for x in pair]
    with pytest.raises(ValueError, match=reason):
        History(net, s.order)


def test_camera_to_scene_and_recheck(net):
    from ppo.calibration.settings import GRID

    d = GRID["side"]
    side = {
        "serial": d["serial"],
        "matrix": d["K"],
        "distortion": d["distortion"],
        "width": d["size"][0],
        "height": d["size"][1],
    }
    obs = V / "observation"
    first = vision.Survey(PAIR, read(obs / "camera_intrinsics.json"), side)
    lease = SimpleNamespace(obs3_first=True, pair=PAIR, survey=first)
    adapted = bind_survey(lease, net)
    sample = observation(V)
    mat = read(obs / "frame.json")["T_base_flange"]
    adapted.register(*sample, mat, None)
    original = adapted.inventory
    adapted.register(*sample, mat, None)
    assert original is not adapted.inventory
    result = inventory_result(PAIR, original, adapted.inventory)
    assert not result["pair_matches"] and not result["seating_verified"]
    _, views = live_views(adapted)
    assert [len(x) for x in views] == [54, 18]
    assert adapted.marks.shift.shape == (2,)


def test_different_camera_rejected(net):
    camera = read(V / "observation/camera_intrinsics.json")
    camera["matrix"][0][0] += 1
    with pytest.raises(ValueError, match="Calibration changed"):
        vision.check_camera(camera, False)


def test_station_transport_equivalence(station):
    x = station.plan.order
    wrist, side = [rgb(V / f"pick_00_K0_{tag}.png") for tag in ("wrist", "side")]
    w2, s2 = camera_transport(cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR), side)
    memory = x.memory(0, 0, np.array([0.0, 0.0, 0.0]))
    a = History(station.survey.policy, x).step(wrist, side, 0, memory)
    b = History(station.survey.policy, x).step(w2, s2, 0, memory)
    np.testing.assert_array_equal(a.raw_mm, b.raw_mm)
    assert a.hidden_norm == b.hidden_norm


def test_order_context_and_gru(station):
    obj = station.plan.order
    memory = obj.memory(0, 1, np.array([0.1, 0.2, 0.3]))
    assert memory.shape == (18,)
    np.testing.assert_array_equal(memory[4:9], [1, 0, 0, 1, 0])
    row, col = divmod(obj.ids[0], 10)
    board = torch.tensor(obj.scene.logits[0]).sigmoid().numpy().reshape(10, 10)
    np.testing.assert_array_equal(memory[9:], board[row - 1 : row + 2, col - 1 : col + 2].ravel())
    images = [rgb(V / f"pick_02_K1_{tag}.png") for tag in ("wrist", "side")]
    actor = History(station.survey.policy, obj)
    first = actor.step(*images, 1, memory)
    assert actor.hidden is not None and first.fine == "join419"
    assert first.raw_mm[2] == first.recurrent_mm[2]
    actor.handoff()
    assert actor.hidden is None and actor.key == "place"
    with pytest.raises(ValueError, match="Duplicate"):
        actor.handoff()
    actor.reset()
    assert actor.part == 0 and actor.hidden is None
    np.testing.assert_array_equal(first.raw_mm, actor.step(*images, 1, memory).raw_mm)
    low = History(station.survey.policy, obj, low=True)
    low.handoff()
    assert low.key == "low" and low.hidden is None


def test_stationary_archive_decisions(station):
    # Connect file observations only. This object has NO command / gripper / device members.
    p = station.plan
    io = SimpleNamespace(
        profile=p.profile,
        reg=p.reg,
        rig=SimpleNamespace(survey=station.survey),
        dry=False,
        pick_only=False,
        press=True,
        check=Mock(),
        record=Mock(),
        stationary=lambda state: state,
    )

    def photo(label, current):
        return tuple(rgb(V / f"{label}_{tag}.png") for tag in ("wrist", "side"))

    io.photo = photo
    cycle = station.controller(io, station.start)
    io.check.assert_called_once()
    recorded = [r for r in events(V) if r["kind"] == "v5_rgb"]
    expected = replay(V, station.survey.policy)
    assert expected["counts"] == [6, 0] and expected["closed_loop_outcome"] is None
    for row, prediction in zip(recorded, expected["predictions"], strict=True):
        cycle.current = Reading(np.asarray(row["pose"]), np.asarray(row["q"]), station.start.width, 0.0)
        np.testing.assert_array_equal(cycle.observe(0, row["k"]), prediction["raw_mm"])
        assert io.record.call_args.args[0] == "v10_rgb"
        assert io.record.call_args.kwargs["label"] == row["label"]
    assert cycle.counts == [6, 0] and io.record.call_count == 6
    assert [d["frame_confirmation_only"] for d in expected["predictions"] if d["k"] == 2] == [
        True,
        False,
    ]
    assert not any(expected["source_io"].values())
    with pytest.raises(ValueError, match="策略交接"):
        cycle.observe(1, 0)


def test_station_movement_during_check_rejected(station):
    row = next(r for r in events(V) if r["kind"] == "v5_rgb")
    moved = replace(station.start, pose=np.asarray(row["pose"]), q=np.asarray(row["q"]))
    io = SimpleNamespace(
        profile=station.plan.profile,
        reg=station.plan.reg,
        rig=SimpleNamespace(survey=station.survey),
        dry=False,
        pick_only=False,
        press=True,
        check=Mock(),
    )
    with pytest.raises(ValueError, match="Moved while checking path"):
        station.controller(io, moved)
    io.check.assert_not_called()


def test_press_event_and_actual_endpoint():
    item = assess(ARCHIVE / "20261225_233919_555528_AF4_BD3_single")
    assert item["old_ppo_xy_ok_at_event"] == {"release": True, "withdrawn": False}
    assert item["release_clearance_ok"] and item["lift_target_ok"]
    assert not item["press_executed"] and not item["seating_verified"]
    assert item["axis_error_mm"]["withdrawn"] == pytest.approx(1.0071371884)
    prior = assess(ARCHIVE / "20261225_222720_917379_AG4_BD4_single")
    assert prior["phases"] == ["close_for_press", "press_down"]
    assert not prior["press_executed"] and not prior["seating_verified"]


def test_heights_and_observation_planes(station):
    rec = station.preview
    assert rec["pair"] == PAIR
    assert rec["j4_trim_margin_mm"] > 0 and not rec["low_approach"]
    np.testing.assert_allclose(
        rec["camera_planes_m"] * 1000, [[240.32, 231.32, 220.32], [279.0, 263.4, 257.0]]
    )
    np.testing.assert_allclose(rec["network_levels_mm"], [[20.0, 11.0, 0.0], [59.0, 37.0, 30.6]])
    np.testing.assert_allclose(rec["no_slip_depth_reference_mm"], [5.86153556, 6.86153556])
    np.testing.assert_allclose(rec["no_slip_depth_nominal_mm"], [6.18153556, 7.18153556])
    assert rec["reference_close_z_mm"] == pytest.approx(220.0)
    assert rec["nominal_close_z_mm"] == pytest.approx(220.32)
    assert not rec["hardware_operated"] and not rec["collision_certified"]
    assert not rec["seating_verified"]
    assert rec["jaw_commands_m"] == {
        "alignment": 0.010,
        "grip": 0.0051,
        "release": 0.012,
        "reclose": 0.0,
    }
    low = Planes.station(station.plan.reg, station.plan.profile, low=True)
    np.testing.assert_allclose(low.flange_m[1] * 1000, [273.0, 263.4, 257.0])
    np.testing.assert_allclose(low.levels_mm[1], [53.0, 37.0, 30.6])


def test_preserved_yaw_and_axis(station):
    np.testing.assert_allclose(turn("AF5") @ [1.0, 2.0, 3.0], [2.0, -1.0, 3.0])
    np.testing.assert_allclose(turn("BD3") @ [1.0, 2.0, 3.0], [-1.0, -2.0, 3.0])
    plan = station.plan
    for part in (0, 1):
        slot = plan.order.pair[part]
        pose = np.r_[plan.reg.centres[part], plan.planes.flange_m[part, 1], plan.reg.down]
        p = plan.planes.correction(part, 1, pose, np.array([0.1, -0.2, 0.11]), turn(slot))
        np.testing.assert_allclose(p["base_xy_mm"], [-0.2, -0.1])
        assert p["target_z_m"] == pytest.approx(plan.planes.flange_m[part, 2] + 0.00011)
        assert plan.planes.error_mm(part, 1, pose) == 0.0


def test_press_xy_is_fixed_after_release(station):
    rec = station.preview
    phases = [r["name"] for r in rec["segments"]]
    assert phases.index("back") < phases.index("leave") < phases.index("place_K1")
    assert phases[-2:] == ["rise_empty", "return_empty"]
    legs = rec["press"]
    assert [x["name"] for x in legs] == ["lift_after_release", "press_down", "retreat"]
    assert rec["sequence"][1:5] == ["release", "lift_after_release", "close_for_press", "press_down"]
    assert rec["release_m"][2] == pytest.approx(0.243)
    np.testing.assert_allclose([x["end_pose"][2] for x in legs], [0.260, 0.236, 0.260])
    for x in legs:
        assert x["max_command_xy_change_mm"] == 0
        np.testing.assert_array_equal(x["end_pose"][:2], rec["release_m"][:2])


def test_old_drop_must_not_start_shallow_press():
    folder = ARCHIVE / "20261225_233919_555528_AF4_BD3_single"
    e = next(r for r in events(folder) if r["kind"] == "event" and r["name"] == "release")
    assert not insert._release_z_ok(e["pose"][2])


def test_grip_frame_rejected_for_insertion(station):
    event = next(r for r in events(V) if r["kind"] == "v5_rgb" and r["k"] == 2)
    row = RobotSnapshot(np.asarray(event["q"]), np.asarray(event["pose"]), station.start.width, 0.0)
    with pytest.raises(ValueError, match="工位实测净空"):
        placement.prepare(station.cfg, station.plan.profile, row, station.plan.reg.centres[1])


def test_interlock_stop_propagates(station):
    def stop():
        raise ValueError("Operator stop")

    io = SimpleNamespace(
        profile=station.plan.profile,
        reg=station.plan.reg,
        rig=SimpleNamespace(survey=station.survey),
        dry=False,
        pick_only=False,
        press=True,
        check=stop,
    )
    with pytest.raises(ValueError, match="Operator stop"):
        station.controller(io, station.start)
