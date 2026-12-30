"""Exercise the actual OpenCV detector, AX=ZB solve and operator workflow offline."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from piperx_capture import live
from piperx_capture.calibration_ui import Calibration
from piperx_capture.__main__ import parser
from piperx_capture.board import Corners, Target
from piperx_capture.calibration import (board_pose, cross_view_error, hand_eye, solve, validation_error,
                                       wrist_sample, WristSample)
from piperx_capture.demo import synthetic_config
from piperx_capture.mask import base_flange, optics, Mask
from piperx_capture.signals import CAMERAS, IDS, SERIALS, STATUS, TOP, WRIST, Sample, decode


class Scene:
    def __init__(self):
        cfg = synthetic_config()
        self.profiles = {TOP: cfg["camera"], WRIST: dict(cfg["camera"], serial=SERIALS[WRIST],
                         intrinsics=[595., 596., 324., 238.])}
        self.lenses = {k: optics(p, k) for k, p in self.profiles.items()}
        self.top_base = np.array(cfg["T_camera_base"])
        self.top_board = np.eye(4)
        self.top_board[:3, 3] = [-.125,-.175,1.05]
        self.base_board = np.linalg.inv(self.top_base) @ self.top_board
        self.home = np.array([0, .7, -.7, 0, 0, 0])
        wrist_board = np.eye(4)
        wrist_board[:3, :3] = Rotation.from_euler("xy", [.10, -.08]).as_matrix()
        wrist_board[:3, 3] = [-.125, -.175, .63]
        self.wrist_flange = wrist_board @ np.linalg.inv(self.base_board) @ base_flange(self.home)
        self.q = self.home + np.random.default_rng(23).uniform(-1, 1, (18, 6))*[.08,.06,.07,.18,.17,.25]
        self.pattern = Target()
        board = self.pattern.board
        self.sheet = board.draw((800,1120)) if hasattr(board, "draw") else board.generateImage((800,1120))

    def pixels(self, key, joints, xyz):
        pose = self.top_board if key == TOP else (
            self.wrist_flange @ np.linalg.inv(base_flange(joints)) @ self.base_board)
        # Independent pinhole projection for ground truth (no distortion here).
        points = xyz @ pose[:3,:3].T + pose[:3,3]
        image = points @ self.lenses[key][0].T
        return image[:,:2] / image[:,2:3]

    def image(self, key, joints):
        xy = np.array([[0,0],[.25,0],[.25,.35],[0,.35]])
        dst = self.pixels(key, joints, np.column_stack([xy, np.zeros(4)]))
        src = xy * 3200 - .5
        # Area sampling avoids aliased hard edges in the simulated RGB exposure.
        target = (dst + .5)*3 - .5
        warp = cv2.getPerspectiveTransform(src.astype("f4"), target.astype("f4"))
        high = cv2.warpPerspective(self.sheet, warp, (1920,1440), borderValue=255)
        mono = cv2.resize(high, (640,480), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(mono, cv2.COLOR_GRAY2RGB)

    def ideal(self, key, joints):
        ids = np.arange(24)
        xyz = np.array([[(i+1)*.05,(j+1)*.05,0.] for j in range(6) for i in range(4)])
        return Corners(ids, self.pixels(key, joints, xyz))

    def observations(self):
        for i, q in enumerate(self.q[:15]):
            yield wrist_sample(SimpleNamespace(joints=q, number=i),
                               self.ideal(WRIST, q), self.lenses[WRIST])


def test_exact_hand_eye_and_held_out_pixel_projection():
    s = Scene()
    config = solve(s.profiles, s.ideal(TOP, s.home), list(s.observations()))
    np.testing.assert_allclose(config["T_camera_base"], s.top_base, atol=1e-6)
    np.testing.assert_allclose(config["T_base_board"], s.base_board, atol=1e-6)
    np.testing.assert_allclose(config["T_wrist_flange"], s.wrist_flange, atol=1e-6)
    for q in s.q[15:]:
        for k in (TOP, WRIST):
            assert validation_error(config, k, q, s.ideal(k, q)) < 1e-4
    shifted = s.ideal(WRIST, s.home)
    shifted.uv[:, 0] += 8.
    assert validation_error(config, WRIST, s.home, shifted) == pytest.approx(8., abs=1e-4)


def test_detector_orientation_and_partial_views():
    s = Scene()
    # On older OpenCV the physical top left has raw id 20; public ids stay canonical.
    for k in (TOP, WRIST):
        rgb = s.image(k, s.home)
        detected = s.pattern.detect(rgb, s.lenses[k])
        assert len(detected.ids) == 24
        np.testing.assert_array_equal(detected.ids, np.arange(24))
        np.testing.assert_allclose(detected.uv, s.ideal(k, s.home).uv, atol=1.)
        rgb[:220] = 255
        partial = s.pattern.detect(rgb, s.lenses[k])
        assert 4 <= len(partial.ids) < 24
        np.testing.assert_allclose(partial.uv, s.ideal(k, s.home).uv[partial.ids], atol=1.)
    assert s.pattern.detect(np.zeros_like(rgb)) is None


def test_unobservable_motion_and_bad_corners():
    s = Scene()
    samples = list(s.observations())
    with pytest.raises(ValueError, match="3 个姿态"):
        hand_eye(samples[:2], s.lenses[WRIST])
    for rotations in ([0.,0.,0.], [0.,.2,.5]):
        poses = []
        for i, theta in enumerate(rotations):
            b = np.eye(4)
            b[0, 3] = i*.06
            b[:3,:3] = Rotation.from_euler("z", theta).as_matrix()
            poses.append(WristSample(samples[i].points, samples[i].wrist_board, b, i))
        with pytest.raises(ValueError, match="旋转方向不足"):
            hand_eye(poses, s.lenses[WRIST])
    with pytest.raises(ValueError, match="同一直线"):
        board_pose(Corners(np.arange(4), np.zeros((4,2))), s.lenses[TOP])
    with pytest.raises(ValueError, match="未识别"):
        board_pose(None, s.lenses[TOP])
    with pytest.raises(ValueError, match="D455"):
        solve(s.profiles, None, [])
    with pytest.raises(ValueError, match="D435i"):
        wrist_sample(SimpleNamespace(joints=None), None, s.lenses[WRIST])
    with pytest.raises(ValueError, match="标定必须对应"):
        optics(s.profiles[TOP], WRIST)


def test_wizard_uses_wrist_frame_pose_and_guards_save(tmp_path, monkeypatch, click, set_wrist):
    s = Scene()
    path = tmp_path/"fresh.json"
    rig = live.Rig((TOP, WRIST), calibration=True)
    rig.optics = s.profiles
    top = s.image(TOP, s.home)
    blank = np.full_like(top, 255)
    ui = Calibration(rig, path)
    ui.show()

    def show(i, clear=False):
        q = s.q[i]
        # The top and wrist frames need not be simultaneous. Top may be occluded.
        rig.frames[TOP] = live.Frame(0, 10+i, top if clear else blank, s.home, None)
        rig.frames[WRIST] = live.Frame(1, 30+i, s.image(WRIST, q), tuple(q), None)
        ui.refresh()
        assert ui.error is None

    show(0, clear=True)
    assert not ui.actions["t"].isEnabled() and "CAN" in ui.info.text()
    # Run the full calibration wizard in standby with real readiness checks.
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic_ns=lambda: 1))
    rig.latest = {k: Sample(1, decode(k, bytes(8))) for k in IDS}
    ui.refresh()
    assert not ui.actions[" "].isEnabled() and not ui.actions["m"].isEnabled()
    assert "s" not in ui.actions and "z" not in ui.actions
    click(ui, "t")
    assert "已锁定" in ui.detail[0].text()
    click(ui, " ")
    click(ui, " ")
    assert len(ui.samples) == 1 and "重复" in ui.info.text()
    assert not ui.actions["t"].isEnabled() and not ui.actions["p"].isEnabled()
    click(ui, "u")
    assert not ui.samples
    for i in range(15):
        show(i)
        click(ui, " ")
    assert ui.progress.value() == 15 and not path.exists()
    click(ui, "p")
    assert "求解完成" in ui.info.text()
    show(15, clear=True)
    click(ui, "v")
    assert ui.verified and "跨相机" in ui.info.text()
    click(ui, "m")
    set_wrist(ui, .4)
    click(ui, "f")
    for key in "r1ka":
        click(ui, key)
    click(ui, "b")
    click(ui, "v")
    click(ui, "m")
    assert ui.editor.samples[0] is not None
    for key, j1 in zip("gh", (0., -.4)):
        set_wrist(ui, j1)
        click(ui, key)
        click(ui, "a")
    assert not path.exists()
    click(ui, "s")
    result = json.loads(path.read_text())
    assert result["mask_method"] == "palm_forearm_v2"
    assert np.array([s["palm_m"] for s in result["arm_samples"]]).shape == (3, 4, 3)
    assert result["wrist_pose_count"] == 15 and result["top_corner_count"] == 24
    assert result["closed_m"] == 0.0 and not result["sim"]
    assert result["wrist_rms_px"] < 1.
    np.testing.assert_allclose(result["T_camera_base"], s.top_base, atol=.015)
    assert Mask(result, s.profiles[TOP]).stencil(s.home).any()


def test_calibration_needs_no_body_measurements():
    assert set(vars(parser().parse_args(["calibrate"]))) == {"command", "config"}
    with pytest.raises(SystemExit):
        parser().parse_args("calibrate --colors blue green".split())


def test_device_selection_is_specific_to_mode(monkeypatch):
    s = Scene()
    opened = []

    def fake_camera(stack, key):
        opened.append(key)
        return object(), s.profiles.get(key, {})

    def check_can_control(rig):
        rig.latest = {k: Sample(1, decode(k, bytes(8))) for k in IDS}
        rig.latest[STATUS] = Sample(1, decode(STATUS, bytes.fromhex("0100010000000000")))

        def next_frame(timeout):
            rig.stop.set()
            frame = SimpleNamespace(get_frame_number=lambda: 1,
                                    get_data=lambda: np.zeros((8, 8, 3), dtype=np.uint8))
            return SimpleNamespace(get_color_frame=lambda: frame)

        # Pass one frame through each camera loop, including CAN pairing.
        for key in rig.keys:
            rig.stop.clear()
            rig.camera(key, SimpleNamespace(wait_for_frames=next_frame))
        return rig.snapshot()[2]

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic_ns=lambda: 1))
    monkeypatch.setattr(live, "lease", nullcontext)
    monkeypatch.setattr(live, "resolve", lambda: None)
    monkeypatch.setattr(live, "start_camera", fake_camera)
    monkeypatch.setattr(live, "receiver", lambda stack: None)
    monkeypatch.setattr(live.Rig, "launch", lambda *args: None)
    with live.open_rig(None) as rig:
        assert opened == [TOP, WRIST]
        assert rig.optics == s.profiles and rig.mask is None
        assert not check_can_control(rig)
        with pytest.raises(RuntimeError, match="标定窗口"):
            rig.attach(object())
    opened.clear()
    with live.open_rig(None, top_only=True) as rig:
        assert opened == [TOP] and rig.mask is None
        assert not check_can_control(rig)
    opened.clear()
    config = solve(s.profiles, s.ideal(TOP, s.home), list(s.observations()))
    with live.open_rig(config) as rig:
        assert tuple(opened) == CAMERAS
        assert rig.mask.stencil(s.home).any()
        assert "示教记录" in check_can_control(rig)
        with pytest.raises(ValueError, match="示教记录"):
            rig.attach(object())


def test_canonical_corner_mapping_for_both_opencv_origins():
    # Feed pixel locations associated to each native id order, preserving marker 0.
    s = Scene()
    im = s.image(TOP, s.home)
    bottom = s.pattern.bottom_up
    native_ids = np.arange(24)
    flipped = (5 - native_ids // 4)*4 + native_ids % 4
    actual = s.pattern.detect(im)
    s.pattern.bottom_up = not bottom
    opposite = s.pattern.detect(im)
    np.testing.assert_array_equal(actual.uv, opposite.uv[flipped])
    np.testing.assert_allclose(actual.xyz[[0,3,20,23],:2],
                               [[.05,.05],[.20,.05],[.05,.30],[.20,.30]])


def test_cross_view_uses_fresh_wrist_observation_and_current_joints():
    s = Scene()
    config = solve(s.profiles, s.ideal(TOP, s.home), list(s.observations()))
    q = s.q[-1]
    top = s.ideal(TOP, q)
    wrist = s.ideal(WRIST, q)
    # Use disjoint parts of the board. The check must not depend on T_base_board.
    del config["T_base_board"]
    top = Corners(top.ids[:12], top.uv[:12])
    wrist = Corners(wrist.ids[12:], wrist.uv[12:])
    assert cross_view_error(config, q, wrist, top) < 1e-4
    assert cross_view_error(config, s.home, wrist, top) > 1.
    top.uv[:, 1] += 6.
    assert cross_view_error(config, q, wrist, top) == pytest.approx(6., abs=1e-4)
    with pytest.raises(ValueError, match="同时看清"):
        cross_view_error(config, q, wrist, None)
