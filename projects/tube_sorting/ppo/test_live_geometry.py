"""Offline regression of the physical data flow. Never instantiate devices."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import approach, cycle as cycle_module, deploy, hardware, live, vision
from .cycle import Cycle
from .motion import StationaryMotion
from .policy_io import PAIR, Reading, Registration, ga, tool_xyz
from .sensing import InconsistentWristMeasurements
from .test_pick_survey import side_calibration
from tube_sorting.common.workflow.errors import TaskError


def test_projected_mouth_uses_neighbor_shift_without_moving_the_setpoint(monkeypatch):
    camera = np.eye(4)
    scene = np.eye(4)
    scene[:3, 3] = [.01, 0., .2]
    optics = dict(matrix=[[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]], distortion=np.zeros(5))
    grid = np.indices((3, 3)).reshape(2, -1).T - 1
    mouths = np.c_[grid * live.CELL_PITCH_M, np.zeros(9)]
    occupied = np.ones(9, dtype=bool)
    aim = np.array([346., 330.])
    tip = np.array([.009, 0., .21])
    pitch = live.CELL_PITCH_M * 600 / .2
    args = (None, camera, scene, optics, mouths, occupied, 4, tip, aim, pitch)
    monkeypatch.setattr(live, "rim_contours", lambda *_: np.empty((0, 2)))
    predicted, n = live._mouth_hint(*args)
    assert n == 0
    np.testing.assert_allclose(predicted, aim + [3., 0.])
    rims = predicted + grid * pitch + [-12., 4.]
    rims[4] = predicted + [15., 0.]  # A false target cannot vote for itself.
    monkeypatch.setattr(live, "rim_contours", lambda *_: rims)
    hint, n = live._mouth_hint(*args)
    assert n == 8 and occupied.all()
    np.testing.assert_allclose(hint, predicted + [-12., 4.])
    np.testing.assert_array_equal(aim, [346., 330.])


@pytest.mark.parametrize("event,attempt,fault", [
    ("source_verified", 5, "movement"), ("dest_verified", 0, "movement"),
    ("source_verified", 5, "disagreement"), ("dest_verified", 0, "disagreement"),
    ("source_view", 0, "missing"), ("source_verified", 0, "missing"),
    ("source_verified", 5, "missing"),
])
def test_retake_discards_both_frames_and_uses_new_stop(tmp_path, monkeypatch, event, attempt, fault):
    cfg, opts, _ = live.settings()
    assert opts["detector"]["minimum_edge_support_fraction"] == .55
    pose = np.r_[.28, .118, .240 if event.startswith("source") else .257, ga.DOWN]
    start = Reading(pose, np.zeros(6), .010, 1.)
    shifted = pose.copy()
    if fault == "movement":
        shifted[1] += .000330238
    io = hardware.Live.__new__(hardware.Live)
    io.rig = SimpleNamespace(config=cfg, out=tmp_path, survey=None)
    io.reg = SimpleNamespace(live=True, pair=PAIR, valid_slot=lambda j, p: True,
                             down=ga.DOWN, align_m=.257, axis=np.tile(tool_xyz(pose)[:2], (2, 1)))
    io.opts, io.tracker, io.report = opts, None, {"source_checks": []}
    io.clock, io.tracking = hardware.Clock(), hardware.Tracking()
    io.dry, io.evidence, io.dev = False, None, SimpleNamespace(moving=False)
    io.check = io.watch_contact = lambda: None
    frames, feedback, logs = [], [], []
    io.record = lambda kind, **row: logs.append((kind, row))
    io.old_stamps = {"tcp": 1.}

    def read():
        stamp = io.old_stamps["tcp"] + .02
        io.old_stamps["tcp"] = stamp
        return Reading(shifted if len(frames) >= 2 else pose, start.q, start.width, stamp)

    def status():
        return SimpleNamespace(msg=SimpleNamespace(motion_status=0), timestamp=io.old_stamps["tcp"])

    def pair(label, *, after_s):
        frames.append((label, after_s))
        return SimpleNamespace(color=np.zeros((32, 32, 3), np.uint8)), None

    def measure(frame, current, *args, **kwargs):
        xy = current[:2].copy()
        if fault == "missing" and len(frames) == 2:
            raise TaskError("recognition", "mouth_rim_missing", "No supported inner-mouth ellipse")
        if fault == "disagreement" and len(frames) == 2:
            xy[1] += .00634 if attempt else .0015
        return dict(detector="pale_rim_ransac", xy_m=xy, pixel_uv=[16., 16.], error_m=0.,
                    residual_px=5. if len(frames) == 1 else 1.)

    io.read, io.pair = read, pair
    io.driver = SimpleNamespace(robot=SimpleNamespace(get_arm_status=status))
    monkeypatch.setattr(hardware, "wrist_measurement", measure)
    motion = SimpleNamespace(command=pose, last_q=start.q, feedback=feedback.append)
    cycle = SimpleNamespace(motion=motion, io=io, reg=io.reg, capture_timeout=15.)
    stop, result = Cycle._capture(cycle, event, SimpleNamespace(k=48), start, attempt=attempt)
    assert len(feedback) == 4 and stop is feedback[-1]
    assert len(frames) == len(set(label for label, _ in frames)) == 4
    assert [t for _, t in frames] == [1., 1., stop.stamp, stop.stamp]
    assert [r["attempt"] for kind, r in logs if kind == "wrist_retake"] == [attempt]
    if event == "source_view":
        np.testing.assert_allclose(result, shifted[:2])
    elif event == "source_verified":
        assert result.aligned and io.report["source_checks"][0]["residuals_px"] == [1., 1.]
        np.testing.assert_allclose(result.xy_m, shifted[:2])
    else:
        assert result.aligned and not io.report.get("destination_verified")
        np.testing.assert_allclose(result.xy_m, shifted[:2])


@pytest.mark.parametrize("error", [StationaryMotion, InconsistentWristMeasurements,
                                   lambda msg: TaskError("recognition", "mouth_rim_missing", msg)])
def test_repeated_retakes_share_deadline_and_camera_errors_propagate(monkeypatch, error):
    now, deadlines = [0.], []
    monkeypatch.setattr(cycle_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    state = SimpleNamespace(pose=np.r_[.28, .118, .240, ga.DOWN])
    reg = SimpleNamespace(down=ga.DOWN, axis=[tool_xyz(state.pose)[:2]])

    def unstable(*args, **kwargs):
        raise error("unstable")

    def settle(*args, deadline):
        deadlines.append(deadline)
        now[0] += 5.
        return state

    io = SimpleNamespace(event=unstable, settle=settle, record=lambda *a, **kw: None)
    motion = SimpleNamespace(command=state.pose, last_q=np.zeros(6), feedback=None)
    cycle = SimpleNamespace(motion=motion, io=io, reg=reg, capture_timeout=15.)
    with pytest.raises(TimeoutError, match="15 秒"):
        Cycle._capture(cycle, "source_view", SimpleNamespace(k=46), state)
    assert deadlines == [15.] * 3

    def bad_frame(*args):
        raise ValueError("Old paired camera image")

    io.event = bad_frame
    with pytest.raises(ValueError, match="Old paired camera image"):
        Cycle._capture(cycle, "source_view", SimpleNamespace(k=46), state)
    def invalid_calibration(*args):
        raise TaskError("recognition", "rim_scale_invalid", "Invalid pitch")

    io.event = invalid_calibration
    with pytest.raises(TaskError, match="Invalid pitch"):
        Cycle._capture(cycle, "source_view", SimpleNamespace(k=46), state)
    assert len(deadlines) == 3


def test_large_mouth_offset_reaches_ppo_but_descent_needs_both_frames(tmp_path, monkeypatch):
    _, opts, _ = live.settings()
    state = SimpleNamespace(pose=np.zeros(6), stamp=0.)
    frame = SimpleNamespace(color=np.zeros((32, 32, 3), np.uint8))
    xy = np.array([.28118, .11912])
    reg = SimpleNamespace(live=True, pair=PAIR, valid_slot=lambda j, p: True)
    io = SimpleNamespace(
        tracker=None, reg=reg, opts=opts, rig=SimpleNamespace(out=tmp_path, survey=None),
        stationary=lambda s: s, pair=lambda *a, **kw: (frame, None),
        record=lambda *a, **kw: None, report={"source_checks": []})
    errors = iter([14.548, 14.5, 13., 13.1, 1.9, 2.01, 2., 1.9])

    def measurement(*args, **kwargs):
        return dict(detector="pale_rim_ransac", xy_m=xy, pixel_uv=[16., 16.],
                    residual_px=next(errors))

    monkeypatch.setattr(hardware, "wrist_measurement", measurement)
    check = hardware.Live.image_check
    np.testing.assert_allclose(check(io, "source_view", state), xy)
    assert not check(io, "source_verified", state).aligned
    assert not check(io, "source_verified", state, 1).aligned
    assert check(io, "source_verified", state, 2).aligned


def test_destination_alignment_requires_every_frame_within_one_mm(tmp_path, monkeypatch):
    _, opts, _ = live.settings()
    state = SimpleNamespace(pose=np.r_[.315, -.073, .257, ga.DOWN], stamp=0.)
    frame = SimpleNamespace(color=np.zeros((32, 32, 3), np.uint8))
    reg = SimpleNamespace(live=True, pair=PAIR, valid_slot=lambda j, p: True)
    io = SimpleNamespace(tracker=None, reg=reg, opts=opts, rig=SimpleNamespace(out=tmp_path, survey=None),
                         stationary=lambda s: s, pair=lambda *a, **kw: (frame, None),
                         record=lambda *a, **kw: None, report={})
    gaps = iter([.002003, .0021, .0008, .001001, .001, .0009])

    def measurement(*args, **kwargs):
        gap = next(gaps)
        return dict(xy_m=tool_xyz(state.pose)[:2] + [gap, 0.], pixel_uv=[16., 16.], error_m=gap)

    monkeypatch.setattr(hardware, "wrist_measurement", measurement)
    check = hardware.Live.image_check
    assert check(io, "dest_view", state)[0] - state.pose[0] > .002
    assert not check(io, "dest_verified", state).aligned
    assert check(io, "dest_verified", state, 1).aligned
    assert not io.report.get("destination_verified")


def test_no_recording_reads_and_measured_clearance(monkeypatch):
    original = Path.open
    root = deploy.ROOT
    forbidden = [root / name for name in ("runs", "reference", "validation", "calibration/registration.json")]
    forbidden += [root.parent / name for name in ("output", "experiments", "datasets")]

    def checked(path, *args, **kwargs):
        assert not any(path.resolve().is_relative_to(p) for p in forbidden), path
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked)
    setup = deploy.live_setup()
    cam = dict(side_calibration(), serial=vision.SERIAL[0], matrix=live.GRID["wrist"]["K"])
    survey = deploy.PickSurvey(PAIR, cam, side_calibration())
    survey.inventory = {"A": {"G4": True}, "B": {"E4": False}}
    survey.marks = SimpleNamespace(pair=PAIR, uv=np.zeros((2, 2)))
    for rack, box in zip("AB", ("1", "2")):
        slots = survey.geometry["racks"][box]["slots_m"]
        survey.slots[rack] = np.array([slots[n] for n in vision.wrist.NAMES])
        pose = survey.poses[rack] = np.diag([-1., -1., 1., 1.])
        pose[:3, 3] = [.36, .16, .116]
        survey.present[rack] = np.array([survey.inventory[rack].get(n, False) for n in vision.wrist.NAMES])
    before, profile = live.geometry(survey, setup.profile)
    assert profile["entry_z_m"] == pytest.approx(.220 + .046 - .015)
    assert profile["release_entry_lower_m"] == pytest.approx(.220 + .045 - .015)
    assert profile["rack_batch"]["crossing_z_m"] == pytest.approx(.220 + .046)
    _, rims = approach.live_views(survey)
    assert [len(r) for r in rims] == [1, 0]
    for pose in survey.poses.values():
        pose[:2, 3] += [.008, -.004]
    survey.poses["B"][2, 3] += .002
    after, changed = live.geometry(survey, setup.profile)
    reg = Registration(survey, after, np.asarray(setup.cfg["survey_seed"]["tcp_pose"]))
    shifted = reg.centres[1] + [.002055, 0.]
    assert reg.valid_slot(1, shifted) and not reg.valid_slot(1, shifted, moving=True)
    assert not reg.valid_slot(1, reg.centres[1] + [live.CELL_PITCH_M / 2, 0.])
    np.testing.assert_allclose(reg.centres, before["live_cells_m"][:, :2] + [.008, -.004])
    assert changed["entry_z_m"] == pytest.approx(profile["entry_z_m"] + .002)
    assert changed["rack_batch"]["crossing_z_m"] == pytest.approx(.268)
    survey.inventory["B"]["E4"] = None
    with pytest.raises(ValueError, match="空的目标孔"):
        live.geometry(survey, setup.profile)


@pytest.mark.parametrize("name,pair", [
    ("20261220T155002846289Z_single", PAIR),
    ("20261219T104553110985Z_single", ("AF5", "BF3")),
])
def test_close_views_with_current_inventory_and_camera_pose(tmp_path, name, pair):
    # Recorded exposures and their actual flange poses are independent test
    # inputs. The station never reads their measured centres or grasp results.
    folder = deploy.ROOT / "runs" / name
    if not folder.is_dir():
        pytest.skip("缺少近景测试画面")
    obs = folder / "observation"
    survey = deploy.PickSurvey(pair, ga.read(obs / "camera_intrinsics.json"), side_calibration())
    survey.inventory_only = survey.station = survey.allow_center_refit = True
    wrist, side = (cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                   for path in (obs / "wrist_original.png", folder / "survey_side_original.png"))
    survey.register(wrist, side, ga.read(obs / "frame.json")["T_base_flange"], tmp_path)
    _, opts, _ = live.settings()
    pitches, gaps = [], []
    for line in (folder / "live.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["kind"] != "measurement":
            continue
        frame = SimpleNamespace(color=cv2.imread(str(folder / (row["label"] + "_wrist.png"))),
                                source_frame_number=1, timestamp=0.)
        source = row["label"].startswith("source")
        result = live.wrist_measurement(frame, np.asarray(row["pose"]), survey, opts,
                                        source=source, verify=row["verify"])
        if source:
            assert result["detector"] == "pale_rim_ransac"
            np.testing.assert_allclose(result["error_px"],
                                       result["pixel_uv"] - live.GRID["grasp"]["desired_uv"])
            pitches.append(result["pitch_px"])
        elif row["verify"]:
            gaps.append(result["error_m"])
    assert min(pitches) > 0
    assert len(gaps) == 2 and max(gaps) <= .001
