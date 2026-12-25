import json
from pathlib import Path
import sys
import time
import tkinter as tk

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from tube_box_transfer.placement_session import PlacementPanel, numeric_config, read_progress

TRIALS = json.loads((PROJECT / "config/placement_50.json").read_text())
BOUNDS = ((138., 411.3), (70., 223.))


def save_attempt(directory, name, trial, outcome="success", home="complete", capture=True):
    folder = directory / name
    folder.mkdir()
    episode = dict(collection_trial=trial, parameters={"side": "right"}, mass_g=250)
    result = dict(outcome=outcome, box_color=trial["color"], home={"status": home})
    for filename, value in (("episode", episode), ("result", result), ("capture", {"complete": capture})):
        (folder / f"{filename}.json").write_text(json.dumps(value))
    (folder / "placement_mark").mkdir()
    (folder / "placement_mark/bbox.json").write_text("{}")


def test_saved_data_survives_stopped_home_and_failed_retries(tmp_path):
    save_attempt(tmp_path, "01", TRIALS[0], home="stopped")
    save_attempt(tmp_path, "02", TRIALS[0], outcome="interrupted")
    save_attempt(tmp_path, "03", TRIALS[1], outcome="color_mismatch")
    save_attempt(tmp_path, "04", TRIALS[2], capture=False)
    save_attempt(tmp_path, "05", TRIALS[3])
    (tmp_path/"05/placement_mark/bbox.json").unlink()
    progress = read_progress(tmp_path)
    assert [n for n, a in progress.items() if a.complete] == [1]
    assert progress[1].status == "已采 · 回零未确认"
    assert progress[2].status == "待重采 · 颜色不符"


@pytest.mark.parametrize("x,push,mass", [("NaN","75",""), ("200","inf",""), ("200","69",""),
                                         ("200","70","-1"), ("200","70","nan")])
def test_invalid_edits_cannot_start(x, push, mass):
    with pytest.raises(ValueError):
        numeric_config(x, push, mass, BOUNDS)


def test_panel_waits_after_each_trial_and_stop(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    calls = []
    def collect(trial, side, mass, control, notify):
        calls.append((trial, side, mass))
        if len(calls) == 1:
            save_attempt(tmp_path, "01", trial)
            return "success"
        assert control.requested.wait(3)
        control.check()

    homes = []
    def home(control):
        homes.append(control)
        assert control.requested.wait(3)
        control.check()

    panel = PlacementPanel(root, TRIALS, tmp_path, 1, "right", None, BOUNDS, collect, home)
    def until_idle():
        deadline = time.monotonic() + 3
        while panel.worker is not None and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert panel.worker is None
    try:
        root.update()
        assert len(panel.tree.get_children()) == 50 and not calls
        panel.tree.selection_set("7")
        root.update()
        assert panel.selected == 7
        panel.x.set("274")
        panel.mass.set("250")
        monkeypatch.setattr("tkinter.messagebox.askokcancel", lambda *a, **kw: False)
        panel.home_button.invoke()
        assert panel.worker is None and not homes
        monkeypatch.setattr("tkinter.messagebox.askokcancel", lambda *a, **kw: True)
        panel.home_button.invoke()
        assert panel.start_button.instate(["disabled"])
        panel.start()
        panel.stop()
        until_idle()
        assert len(homes) == 1 and not calls and not list(tmp_path.iterdir())
        assert panel.selected == 7 and panel.mass.get() == "250"
        assert "回零已停止" in panel.status.get()
        panel.start_button.invoke()
        until_idle()
        assert len(calls) == 1
        assert calls[0] == (dict(TRIALS[6], x_mm=274), "right", 250)
        assert panel.selected == 1 and panel.tree.set("7", "状态") == "已采"
        panel.tree.selection_set("7")
        root.update()
        assert panel.start_button.instate(["disabled"])
        panel.tree.selection_set("1")
        root.update()
        panel.start_button.invoke()
        panel.stop()
        until_idle()
        assert len(calls) == 2 and panel.selected == 1
        assert "已停止" in panel.status.get()
    finally:
        if panel.worker is not None:
            panel.stop()
            panel.worker.join(3)
        root.destroy()
