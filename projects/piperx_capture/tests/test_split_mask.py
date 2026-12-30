"""Exercise segmentation, GUI registration and the same mask after JSON reload."""
from copy import deepcopy
import json

import cv2
import numpy as np
import pytest
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QMessageBox

from piperx_capture import desktop, live
from piperx_capture.demo import synthetic_config, synthetic_split
from piperx_capture.editor import ArmEditor
from piperx_capture.mask import EDGES, SPLIT, Mask, endpoints, masked
from piperx_capture.signals import HEIGHT, TOP, WIDTH


def frame(j1, value=170):
    return live.Frame(1, 2, np.full((HEIGHT, WIDTH, 3), value, np.uint8),
                      (j1, .7, -.7, 0., 0., 0.), None)


def test_interpolation_order_clamping_and_pitch():
    config = synthetic_split()
    samples = config["arm_samples"]
    samples[1]["palm_m"] = (np.array(samples[1]["palm_m"]) + [.01,.02,.01]).tolist()
    profile = Mask(config, simulated=True).profile
    for x, i in [(10,0), (270,0), (320,1), (370,2), (530,2)]:
        p, span = profile.interpolate(x)
        np.testing.assert_allclose(p, samples[i]["palm_m"])
        np.testing.assert_allclose(span, samples[i]["entry_px"])
    for x, i in [(295,0), (345,1)]:
        p, span = profile.interpolate(x)
        np.testing.assert_allclose(p, np.mean([s["palm_m"] for s in samples[i:i+2]], axis=0))
        np.testing.assert_allclose(span, np.mean([s["entry_px"] for s in samples[i:i+2]], axis=0))


@pytest.mark.parametrize("bad", ["missing","near","reversed","nan","edge","entry","flip","height","margin"])
def test_invalid_split_configuration(bad):
    c = synthetic_split()
    s = c["arm_samples"]
    if bad == "missing":
        s.pop()
    if bad == "near":
        s[0]["wrist_x_px"] = 319
    if bad == "reversed":
        s.reverse()
    if bad == "nan":
        s[1]["entry_px"][0] = float("nan")
    if bad == "edge":
        c["entry_edge"] = "diagonal"
    if bad == "entry":
        s[0]["entry_px"] = [100, 480]
    if bad == "flip":
        # Both endpoint polygons are valid, the halfway interpolation collapses.
        s[1]["palm_m"] = (-np.array(s[0]["palm_m"])).tolist()
    if bad == "height":
        s[2]["palm_m"][1][2] += .01
    if bad == "margin":
        c["forearm_margin_px"] = -1
    with pytest.raises(ValueError):
        Mask(c, simulated=True)


@pytest.mark.parametrize("edge", EDGES)
def test_edges_connected_and_preview_matches_deployment(edge):
    cfg = dict(synthetic_split(), entry_edge=edge)
    mask = Mask(cfg, simulated=True)
    editor = ArmEditor(cfg, cfg["camera"], simulated=True)
    for j in np.linspace(-.7, .7, 11):
        f = frame(j)
        _, preview = editor.panes(f)
        encoded = mask.stencil(f.joints)
        assert editor.ready
        np.testing.assert_array_equal(preview, masked(f.rgb, encoded)[:,:,::-1])
        assert cv2.connectedComponents(encoded)[0] == 2
        for u, v in np.rint(endpoints(edge, editor.span)).astype(int):
            assert encoded[v, u] == 255
        assert not encoded[0,0]
    editor.key(">")
    f = frame(0.)
    editor.panes(f)
    extra = Mask(editor.result(), simulated=True).stencil(f.joints)
    assert extra.sum() > mask.stencil(f.joints).sum()


def test_three_slots_freeze_cancel_undo_and_migration():
    cfg = synthetic_config()
    original = deepcopy(cfg)
    e = ArmEditor(cfg, cfg["camera"], simulated=True)
    for i,j in enumerate([.5, 0., -.5]):
        f = frame(j)
        e.freeze(i, f)
        e.panes(frame(-j, 240))
        assert e.frozen is f
        assert e.x == pytest.approx(e.mask.wrist_x(e.wrist))
        with pytest.raises(ValueError):
            e.result()
        e.key("l")
        e.panes(f)
        old_span = e.span.copy()
        x,y = endpoints(e.edge, e.span, 17)[0]
        e.mouse(cv2.EVENT_LBUTTONDOWN, x, y)
        e.mouse(cv2.EVENT_LBUTTONUP, x, y+8)
        assert e.span[0] == old_span[0]+8
        e.key("u")
        np.testing.assert_array_equal(e.span, old_span)
        e.panes(f)
        e.confirm()
        if i == 0:
            with pytest.raises(ValueError, match="过近"):
                e.freeze(1, f)
    e.panes(frame(.15))
    data = json.loads(json.dumps(e.result()))
    assert cfg == original and data["T_camera_base"] == original["T_camera_base"]
    assert data["mask_method"] == SPLIT and "wrist_polygon_m" not in data
    e.freeze(1, frame(0.))
    e.panes(frame(.5))
    e.key("r")
    e.cancel()
    e.panes(frame(.2))
    assert e.result() == data


def test_drag_entry_in_letterboxed_image(tmp_path, click, qt_app, set_wrist, monkeypatch):
    cfg = dict(synthetic_config(), sim=False)
    rig = live.Rig((TOP,), calibration=True)
    rig._ready = lambda: None
    rig.optics = {TOP: cfg["camera"]}
    rig.frames[TOP] = frame(.4)
    ui = desktop.Calibration(rig, tmp_path/"new.json", cfg)
    ui.resize(1120,620)
    ui.show()
    ui.refresh()
    ui.edge.setCurrentIndex(1)
    assert ui.editor.edge == "bottom"
    click(ui, "f")
    qt_app.processEvents()
    assert not ui.actions["s"].isEnabled()
    frozen = ui.editor.frozen
    set_wrist(ui, 0.)
    assert ui.editor.frozen is frozen
    pane = ui.panes[0]
    rect = pane.viewport()
    x,y = endpoints(ui.editor.edge, ui.editor.span, 17)[0]
    start = rect.topLeft()+QPoint(round((x+.5)*rect.width()/WIDTH-.5),
                                  round((y+.5)*rect.height()/HEIGHT-.5))
    QTest.mousePress(pane, Qt.LeftButton, pos=start)
    assert not ui.actions["a"].isEnabled()
    QTest.mouseRelease(pane, Qt.LeftButton, pos=start+QPoint(-18,0))
    assert ui.editor.span[0] < x-10
    click(ui,"a")
    assert not ui.edge.isEnabled()
    click(ui,"g")
    click(ui,"a")
    set_wrist(ui, -.4)
    click(ui,"h")
    click(ui,"a")
    assert ui.editor.ready and ui.actions["s"].isEnabled()
    assert ui.editor.samples[0]["wrist_x_px"] < ui.editor.samples[1]["wrist_x_px"]
    click(ui,">")
    assert ui.editor.margin == 14
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    click(ui,"x")
    assert not ui.actions["s"].isEnabled() and ui.edge.isEnabled()
    monkeypatch.setattr(ui, "confirm_exit", lambda detail: True)
    ui.reject()


def test_robot_core_is_inside_mask_and_preview_matches_export():
    cfg = synthetic_split()
    original = Mask(cfg, simulated=True)
    protected = dict(cfg, preserve_robot=True)
    editor = ArmEditor(protected, cfg["camera"], simulated=True)
    changed = []
    for j in (-.5, 0., .5):
        f = frame(j)
        _, preview = editor.panes(f)
        saved = json.loads(json.dumps(editor.result()))
        assert saved["preserve_robot"] is True
        after = Mask(saved, simulated=True).stencil(f.joints)
        before = original.stencil(f.joints)
        assert np.all(after <= before) and after.any()
        changed.append(cv2.countNonZero(before - after))
        np.testing.assert_array_equal(preview, masked(f.rgb, after)[:, :, ::-1])
    assert max(changed) > 0


def test_robot_core_tracks_the_fk_and_separates_gripper_rotation():
    from piperx_capture.mask import base_flange
    from piperx_capture.robot_core import centers
    q = [.2, .7, -.7, .3, -.4, .25]
    core = centers(q)
    flange = base_flange(q)
    # The last point is on the stock gripper base, in link 6 coordinates.
    np.testing.assert_allclose(core[-1], (flange @ [0., -.053, .055, 1.])[:3], atol=1e-8)
    rotated = centers([*q[:-1], 1.2])
    np.testing.assert_allclose(core[:-5], rotated[:-5])
    assert not np.allclose(core[-1], rotated[-1])
