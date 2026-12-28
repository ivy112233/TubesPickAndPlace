"""Run routing and recording, without a connected arm."""
import json
import sys

import pytest

from common.diagnostics.run_record import record_run, run_path
from tube_sorting.common.recording.paths import output_directory, recording_root
from tube_sorting.common.workflow.config import Config
from . import deploy


def test_output_routing(monkeypatch, tmp_path):
    monkeypatch.setattr(deploy, "RUNS", tmp_path / "output/ppo")
    monkeypatch.setattr(deploy, "EXPERIMENTS", tmp_path / "experiments/ppo")
    for mode in ("check", "bench", "model"):
        assert deploy.new_run(mode).parent == deploy.EXPERIMENTS
    for mode in ("single", "pick", "dry"):
        folder = deploy.new_run(mode, ("AG4", "BE4"))
        assert folder.parent == deploy.RUNS and folder.name.endswith("_AG4_BE4_" + mode)
    for mode in ("observe", "inventory"):
        assert deploy.new_run(mode).parent == deploy.RUNS

    live = output_directory("runs", "episodes", root=tmp_path, label="AG4_BE4")
    assert live.parent == tmp_path / "output/visual_servo"
    demo = output_directory("tests", "episode_demo", root=tmp_path)
    assert demo.parent == tmp_path / "experiments/tests/episode_demo"
    with pytest.raises(ValueError):
        run_path(tmp_path, "../old")


def test_console_and_existing_evidence(tmp_path, capsys):
    with record_run(tmp_path, task="ppo", config={}):
        print("GRID02_READY run", flush=True)
        print("\033[31mstop\033[0m", file=sys.stderr)
        (tmp_path / "result.json").write_text('{"outcome":"interrupted"}')
    output = capsys.readouterr()
    assert output.out == "GRID02_READY run\n"
    assert output.err == "\033[31mstop\033[0m\n"
    assert (tmp_path / "console.log").read_text() == "GRID02_READY run\nstop\n"
    with pytest.raises(FileExistsError):
        with record_run(tmp_path, task="ppo", config={}):
            pytest.fail("reused run")
    assert json.loads((tmp_path / "result.json").read_text()) == {"outcome": "interrupted"}


def test_full_cycle_keeps_explicit_paths(tmp_path):
    config = Config.load()
    config.root = tmp_path
    assert recording_root(config, "physical") == tmp_path / "output/visual_servo/full_cycle"
    assert recording_root(config, "simulation") == tmp_path / "experiments/tests/simulation"
    assert config["recording"]["root"] == "output/runs/full_cycle"
    config.values["recording"]["root"] = "custom"
    assert recording_root(config, "physical") == recording_root(config, "simulation") == tmp_path / "custom"


def test_prepare_outputs_leaves_old_runs_untouched(tmp_path):
    from tube_sorting.scripts.organize_outputs import prepare_outputs

    old = tmp_path / "results/slot_approach/previous_execute"
    old.mkdir(parents=True)
    marker = old / "run_report.json"
    marker.write_text("original")
    before = marker.stat()
    assert set(prepare_outputs(tmp_path)) == {
        "output/ppo", "output/visual_servo", "experiments/ppo", "experiments/tests"}
    assert prepare_outputs(tmp_path) == []
    assert all(not p.is_symlink() for p in tmp_path.rglob("*"))
    assert marker.read_text() == "original"
    assert marker.stat().st_ino == before.st_ino and marker.stat().st_mtime_ns == before.st_mtime_ns
