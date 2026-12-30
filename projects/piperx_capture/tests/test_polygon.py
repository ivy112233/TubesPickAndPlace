"""Exercise the base-aligned projection and actual editor event path without hardware."""
from contextlib import nullcontext
from dataclasses import replace
import json

import cv2
import numpy as np
import pytest

from piperx_capture import desktop, live, panel
from piperx_capture.__main__ import load_config, parser
from piperx_capture.demo import synthetic_config
from piperx_capture.editor import PolygonEditor
from piperx_capture.mask import SPLIT, Mask, base_flange, masked
from piperx_capture.signals import TOP, WIDTH, HEIGHT

Q = (0., .7, -.7, 0., 0., 0.)


def sample(joints=Q):
    return live.Frame(1, 7, np.full((HEIGHT, WIDTH, 3), (30, 100, 143), np.uint8), joints, None)


def create_editor():
    cfg = synthetic_config()
    return PolygonEditor(cfg, cfg["camera"], simulated=True)


def drag(editor, origin, delta):
    x, y = origin
    editor.mouse(cv2.EVENT_LBUTTONDOWN, x, y)
    for f in (.5, 1):
        editor.mouse(cv2.EVENT_MOUSEMOVE, x+int(delta[0]*f), y+int(delta[1]*f))
        if 0 <= x < WIDTH:
            assert editor.drag is not None
    editor.mouse(cv2.EVENT_LBUTTONUP, x+delta[0], y+delta[1])


def test_link6_position_only_and_reference_projection():
    cfg = synthetic_config()
    m = Mask(cfg, simulated=True)
    # Independent pinhole reference. Changing J6 rotates the tool in place.
    wrist = base_flange(Q)[:3, 3]
    xyz = np.array(cfg["wrist_polygon_m"]) + wrist
    camera = xyz @ np.asarray(cfg["T_camera_base"])[:3, :3].T + [0., .22, 1.1]
    uv = camera[:, :2] * 415 / camera[:, 2:] + [320., 240.]
    np.testing.assert_allclose(m.project(wrist), uv)
    np.testing.assert_array_equal(m.stencil(Q), m.stencil((*Q[:-1], 1.3)))
    assert not np.array_equal(m.stencil(Q), m.stencil((.45, *Q[1:])))
    expected = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillConvexPoly(expected, np.rint(uv).astype(np.int32), 255)
    np.testing.assert_array_equal(m.stencil(Q), expected)


def test_inverse_projection_mount_angle_and_distortion():
    cfg = synthetic_config()
    cfg["camera"]["coefficients"] = [.04, -.01, .0005, .001, .0001]
    t = np.asarray(cfg["T_camera_base"])
    t[:3, :3] = cv2.Rodrigues(np.array([.12, -.15, .11]))[0] @ t[:3, :3]
    cfg["T_camera_base"] = t.tolist()
    m = Mask(cfg, simulated=True)
    for wrist in (np.array([.25, -.1, .15]), np.array([.02, .32, .51])):
        for pixel, corner in zip(m.project(wrist), m.corners):
            np.testing.assert_allclose(m.plane_xy(pixel, wrist), corner[:2], atol=1e-7)


def test_editor_pointer_nudge_history_and_output_match():
    e = create_editor()
    frame = sample()
    original = e.mask.corners.copy()
    left, right = e.panes(frame)
    assert e.can_save and left.shape == right.shape == frame.rgb.shape
    actual = masked(frame.rgb, e.mask.stencil(Q))
    np.testing.assert_array_equal(right, actual[:, :, ::-1])
    drag(e, e.uv[0], (-16, 16))
    assert e.selected == 1 and not e.can_save
    assert len(e.history) == 1
    np.testing.assert_array_equal(e.mask.corners[1:], original[1:])
    before = e.uv.copy()
    e.panes(frame)
    np.testing.assert_allclose(e.uv[0]-before[0], [-16, 16], atol=.001)
    e.key("u")
    np.testing.assert_array_equal(e.mask.corners, original)
    e.panes(frame)
    drag(e, e.uv.mean(axis=0), (26, -13))
    assert e.selected == 0
    delta = e.mask.corners - original
    np.testing.assert_allclose(delta, np.tile(delta[0], (4, 1)), atol=1e-8)
    assert np.linalg.norm(delta) > 0
    e.panes(frame)
    e.key("2")
    old = e.uv.copy()
    e.key("l")
    e.panes(frame)
    np.testing.assert_allclose(e.uv[1]-old[1], [3, 0], atol=1e-6)
    np.testing.assert_allclose(e.uv[[0, 2, 3]], old[[0, 2, 3]])
    saved = json.loads(json.dumps(e.result()))
    reloaded = Mask(saved, simulated=True)
    for q in [Q, (.2, .6, -.7, .2, .3, .6)]:
        np.testing.assert_array_equal(reloaded.stencil(q), e.mask.stencil(q))
    e.key("d")
    np.testing.assert_array_equal(e.mask.corners, original)


def test_rotation_scale_height_invalid_drag_and_wait():
    e = create_editor()
    original = e.mask.corners.copy()
    frame = sample()
    e.panes(frame)
    e.key("r")
    np.testing.assert_array_equal(e.mask.corners[:, 0], -original[:, 1])
    e.key("+")
    assert np.ptp(e.mask.corners[:, 0]) > np.ptp(original[:, 1])
    e.key("-")
    e.key("]")
    np.testing.assert_allclose(e.mask.corners[:, 2], original[:, 2]+.01)
    e.key("[")
    e.key("d")
    e.panes(frame)
    drag(e, e.uv.mean(axis=0) + [WIDTH, 0], (-26, 13))
    np.testing.assert_array_equal(e.mask.corners, original)
    e.mouse(cv2.EVENT_LBUTTONDOWN, *e.uv[0])
    e.mouse(cv2.EVENT_MOUSEMOVE, *e.uv[2])
    np.testing.assert_array_equal(e.mask.corners, original)
    assert e.notice
    e.panes(frame, waiting=True)
    e.key("r")
    assert not e.can_save and e.drag is None
    np.testing.assert_array_equal(e.mask.corners, original)
    e.panes(replace(frame, joints=None))
    assert not e.can_save


@pytest.mark.parametrize("kind", ["nan", "crossing", "repeated", "height", "behind", "full", "empty"])
def test_malformed_or_unusable_shapes(kind):
    cfg = synthetic_config()
    p = np.asarray(cfg["wrist_polygon_m"])
    if kind == "nan":
        p[1, 0] = np.nan
    if kind == "crossing":
        p[[1, 2]] = p[[2, 1]]
    if kind == "repeated":
        p[0] = p[1]
    if kind == "height":
        p[3, 2] += .01
    if kind == "behind":
        p[:, 2] = 1.5
    if kind == "full":
        p[:, :2] *= 20
    if kind == "empty":
        p[:, 0] += 3
    with pytest.raises(ValueError):
        Mask(dict(cfg, wrist_polygon_m=p.tolist()), simulated=True).stencil(Q)


def test_partial_polygon_clips_without_moving_corners():
    cfg = synthetic_config()
    corners = np.array(cfg["wrist_polygon_m"])
    corners[2:, 1] -= .5
    m = Mask(dict(cfg, wrist_polygon_m=corners.tolist()), simulated=True)
    stencil = m.stencil(Q)
    assert stencil[:, -1].any() and not stencil[:, 0].any()
    np.testing.assert_array_equal(m.corners, corners)


def test_legacy_config_only_reused_in_tuner(tmp_path, monkeypatch, click, three_positions):
    old = synthetic_config()
    del old["wrist_polygon_m"]
    old.update(sim=False, closed_m=.001, mask_method="d455_rgbd_caps_v1", mask_colors=["blue","green"],
               palm_flange_m=[0,0,0], elbow_base_m=[0,0,0], radii_m=[.1, .1], mask_pose_count=15)
    with pytest.raises(ValueError, match="tune-mask"):
        Mask(old)
    target = tmp_path/"revised.json"
    rig = live.Rig((TOP,))
    rig.optics = {TOP: old["camera"]}
    rig.frames = {TOP: sample()}
    monkeypatch.setattr(rig, "_ready", lambda: None)

    def open_top(config, *, top_only):
        assert config is None and top_only
        return nullcontext(rig)
    monkeypatch.setattr(desktop, "open_rig", open_top)
    original = tmp_path/"old.json"
    original.write_text(json.dumps(old))

    def drive(ui):
        ui.timer.stop()
        ui.show()
        monkeypatch.setattr(rig, "snapshot", lambda: (rig.frames, {}, "等待反馈"))
        ui.refresh()
        assert not ui.actions["s"].isEnabled() and not target.exists()
        assert "b" not in ui.actions
        monkeypatch.setattr(rig, "snapshot", lambda: (rig.frames, {}, ""))
        ui.refresh()
        three_positions(ui)
        click(ui, "s")

    monkeypatch.setattr(desktop.Calibration, "exec_", drive)
    assert desktop.session("tune-mask", original, target, load_config) == target
    assert json.loads(original.read_text()) == old
    with pytest.raises(FileExistsError):
        desktop.session("tune-mask", original, target, load_config)
    result = json.loads(target.read_text())
    assert result["mask_method"] == SPLIT
    assert "mask_colors" not in result and "palm_flange_m" not in result
    assert result["T_camera_base"] == old["T_camera_base"]
    assert result["closed_m"] == 0.0 and old["closed_m"] == .001
    assert "wrist_polygon_m" not in old
    assert Mask(result).stencil(Q).any()
    assert parser().parse_args(["tune-mask", "--output", str(target)]).output == target


def test_gtk_missing_visible_property_does_not_exit(monkeypatch):
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: -1.)
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda name: (0, 0, 640, 480))
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: ord("m"))
    assert panel.keypress(None) == "m"
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda name: (-1, -1, -1, -1))
    assert panel.keypress(None) == "q"
