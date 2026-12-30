"""No hardware. Exercise the actual encoder, frame pairing and interactive reviewer."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtTest import QTest

from piperx_capture import desktop, live
from piperx_capture.demo import synthetic_config
from piperx_capture.mask import Mask, SPLIT
from piperx_capture.mask_video import ClipWriter, Replay, apply_labels, read_clip, suggest, write_json
from piperx_capture.mask_video_ui import ClipWindow, ClipReview
from piperx_capture.signals import HEIGHT, TOP, WIDTH


@pytest.fixture
def cfg():
    return dict(synthetic_config(), sim=False)


def frame(i):
    rgb = np.full((HEIGHT, WIDTH, 3), (40+i*80, 120, 235-i*60), np.uint8)
    q = ((.55, 0., -.55)[i], .7, -.7, 0., 0., 0.)
    return live.Frame(1+i*33333333, 100+i, rgb, q, None)


@pytest.fixture
def clip(tmp_path, cfg):
    writer = ClipWriter(tmp_path, cfg, cfg["camera"])
    writer.enqueue(replace(frame(0), joints=None))
    for i in range(3):
        writer.enqueue(frame(i))
    return writer.finish()


def annotations(rows):
    samples = []
    for i, row in enumerate(rows):
        x = row["wrist_x_px"]
        samples.append(dict(index=i, palm_px=[[x-24, 225], [x+26, 225], [x+26, 295], [x-24, 295]],
                            entry_px=[230+i*10, 365+i*10]))
    return dict(entry_edge="right", forearm_margin_px=12, samples=samples)


def test_seek_preserves_rgb_and_joints(clip):
    meta = json.loads((clip/"manifest.json").read_text())
    assert meta["frames"] == 3 and meta["skipped_feedback"] == 1
    assert meta["suggested_indices"] == [0, 1, 2]
    r = Replay(clip)
    try:
        assert not r.annotated
        assert suggest([r.rows[0]]*10) == []
        for i in (2, 0, 1, 1, 0, 2):
            r.index = i
            f = r.snapshot()[0][TOP]
            expect = frame(i)
            assert (f.stamp, f.number, f.joints) == (expect.stamp, expect.number, expect.joints)
            np.testing.assert_allclose(f.rgb[250, 310], expect.rgb[250, 310], atol=4)
    finally:
        r.close()


def test_incomplete_video(tmp_path, cfg, clip):
    writer = ClipWriter(tmp_path, cfg, cfg["camera"])
    writer.enqueue(replace(frame(1), joints=None))
    with pytest.raises(ValueError, match="配对"):
        writer.finish()
    assert not (writer.folder/"manifest.json").exists()
    path = clip/"frames.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[::-1]))
    with pytest.raises(ValueError, match="索引"):
        Replay(clip)
    path.write_text(lines[0])
    with pytest.raises(ValueError, match="不完整"):
        Replay(clip)


def test_invalid_annotations(clip):
    cfg, rows = read_clip(clip)
    labels = annotations(rows)
    labels["samples"][1]["index"] = 3
    with pytest.raises(ValueError, match="索引"):
        apply_labels(cfg, rows, labels)
    labels["samples"][1]["index"] = 0
    with pytest.raises(ValueError, match="横坐标"):
        apply_labels(cfg, rows, labels)


def test_recording_bypasses_qt_refresh(click, cfg, tmp_path, monkeypatch):
    rig = live.Rig((TOP,), calibration=True)
    rig.optics = {TOP: cfg["camera"]}
    rig.frames[TOP] = frame(0)
    monkeypatch.setattr(rig, "_ready", lambda: None)
    ui = ClipWindow(rig, cfg, tmp_path)
    ui.show()
    ui.refresh()
    click(ui, "r")
    samples = iter(frame(i) for i in range(3))

    def wait(timeout):
        f = next(samples)
        if f.number == 102:
            rig.stop.set()
        rig.latest["q"] = f.joints
        camera = SimpleNamespace(get_frame_number=lambda: f.number, get_data=lambda: f.rgb)
        return SimpleNamespace(get_color_frame=lambda: camera)

    monkeypatch.setattr(live, "validate", lambda *a, **kw: None)
    monkeypatch.setattr(live, "joints_at_frame", lambda latest: latest["q"])
    rig.camera(TOP, SimpleNamespace(wait_for_frames=wait))
    click(ui, "r")
    assert ui.saved and rig.clip is None
    _, rows = read_clip(ui.saved)
    assert [row["joints_rad"] for row in rows] == [list(frame(i).joints) for i in range(3)]
    assert not list(tmp_path.rglob("*.hdf5"))


def test_offline_playback_and_saving(click, clip, tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(desktop, "open_rig", lambda *a, **kw: pytest.fail("unexpected device access"))
    _, rows = read_clip(clip)
    write_json(clip/"labels.json", annotations(rows))
    output = tmp_path/"new.json"

    def exercise(ui):
        ui.show()
        ui.refresh()
        assert ui.rig.annotated and ui.editor.ready and not ui.editor.problem
        ui.navigation[-1].click()
        assert ui.frames[TOP].number == 102
        ui.navigation[1].click()
        assert ui.frames[TOP].number == 101
        ui.slider.setValue(0)
        assert ui.frames[TOP].number == 100
        ui.play.click()
        QTest.qWait(110)
        ui.refresh()
        assert ui.frames[TOP].number > 100
        ui.jump(0)
        assert ui.stack.isHidden() and ui.actions["s"].isVisible()
        ui.adjust.click()
        click(ui, "f")
        assert not ui.slider.isEnabled() and not ui.adjust.isEnabled()
        click(ui, "c")
        ui.adjust.click()
        click(ui, "s")
        return True

    monkeypatch.setattr(ClipReview, "run", exercise)
    assert desktop.session("review-mask", clip, output, None) == output
    result = json.loads(output.read_text())
    assert result["mask_method"] == SPLIT and result["T_camera_base"] == cfg["T_camera_base"]
    assert json.loads((clip/"calibration.json").read_text()) == cfg
    for row in rows:
        mask = Mask(result).stencil(row["joints_rad"])
        assert mask[245, round(row["wrist_x_px"])] and mask[300, -1]
    with pytest.raises(FileExistsError):
        desktop.session("review-mask", clip, output, None)


def test_review_before_labels_has_no_fake_preview(qt_app, clip, tmp_path):
    replay = Replay(clip)
    try:
        ui = ClipReview(replay, tmp_path/"new.json")
        ui.show()
        ui.refresh()
        assert not ui.actions["s"].isEnabled()
        assert not ui.panes[1].isVisible()
        assert "还没有标注" in ui.info.text()
        ui.adjust.click()
        assert ui.actions["f"].isVisible() and ui.panes[1].isVisible()
        ui.reject()
    finally:
        replay.close()


def test_launcher_paths_and_short_travel(qt_app, tmp_path, cfg, monkeypatch, clip):
    config = tmp_path/"calibration.json"
    write_json(config, cfg)
    launcher = desktop.Launcher(tmp_path, lambda path: json.loads(path.read_text()))
    calls = []

    def fake_session(command, path, output, load_config):
        calls.append((command, path, output))
        return clip if command == "mask-video" else None

    monkeypatch.setattr(desktop, "session", fake_session)
    launcher.buttons["mask-video"].click()
    assert launcher.last_clip == clip
    assert "遮罩视频已录好" in launcher.state.text()
    assert calls[-1] == ("mask-video", config, tmp_path/"sessions")
    monkeypatch.setattr(desktop.QFileDialog, "getOpenFileName", lambda *a: (str(clip/"d455.avi"), ""))
    launcher.buttons["review-mask"].click()
    assert calls[-1][:2] == ("review-mask", clip)
    assert launcher.path.text() == str(config)
    manifest = clip/"manifest.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), suggested_indices=[])))
    launcher.buttons["mask-video"].click()
    assert "补录" in launcher.state.text()
    launcher.reject()


def test_robot_core_annotation_is_optional_and_persistent(clip):
    config, rows = read_clip(clip)
    labels = annotations(rows)
    legacy = apply_labels(config, rows, labels)
    assert "preserve_robot" not in legacy
    with pytest.raises(ValueError, match="preserve_robot"):
        apply_labels(config, rows, dict(labels, preserve_robot="false"))
    write_json(clip/"labels.json", dict(labels, preserve_robot=True))
    replay = Replay(clip)
    try:
        assert replay.config["preserve_robot"] is True
        assert "preserve_robot" not in config
        disabled = apply_labels(replay.config, rows, dict(labels, preserve_robot=False))
        for row in rows:
            q = row["joints_rad"]
            np.testing.assert_array_equal(Mask(disabled).stencil(q), Mask(legacy).stencil(q))
    finally:
        replay.close()
