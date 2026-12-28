"""Grid02 offline-only deployment regression checks."""
import json
import os

import pytest
import torch

from . import deploy, grid_station, gui, replay, weights


def test_single_actor_install_and_integrity(tmp_path):
    model = tmp_path / "actor.pt"
    assert weights.install(weights.MODEL, model) == weights.identity()
    report = weights.preview(model)
    assert report["steps"] == 886
    if report["actor"] == report["baseline"]:
        assert report["max_error"] <= 1e-9
    bad = tmp_path / "bad.pt"
    torch.jit.trace(torch.nn.Identity(), torch.zeros(1, 42)).save(str(bad))
    with pytest.raises(ValueError, match="Grid02"):
        weights.install(bad, model)
    assert weights.identity(model) == weights.identity()
    model.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="校验"):
        weights.load(model)


def test_model_only_is_never_trajectory_approval(monkeypatch, tmp_path):
    monkeypatch.setattr(deploy, "RUNS", tmp_path / "output/ppo")
    monkeypatch.setattr(deploy, "EXPERIMENTS", tmp_path / "experiments/ppo")
    monkeypatch.setattr(deploy, "offline", lambda *a, **kw: pytest.fail("trajectory"))
    deploy.main(["model"])
    out, = deploy.EXPERIMENTS.iterdir()
    assert not deploy.RUNS.exists()
    assert (out / "console.log").read_text().splitlines()[0] == str(out)
    assert json.loads((out / "result.json").read_text())["status"] == "model_checked"
    assert json.loads((out / "config_snapshot.json").read_text())["model"]["sha256"] == weights.identity()
    result = json.loads((out / "complete.json").read_text())
    assert result["status"] == "model_checked" and result["hardware_opened"] is False
    assert "未验证轨迹" in gui.result_text(out, "check", replay.PAIR)
    with pytest.raises(ValueError):
        gui.result_text(out, "single", replay.PAIR)


@pytest.mark.parametrize("mode", ["station", "check", "inventory", "pick", "single", "observe", "dry"])
def test_only_archive_check_requires_original_recording(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "A", tmp_path / "missing")
    monkeypatch.setattr(deploy, "RUNS", tmp_path / "output/ppo")
    monkeypatch.setattr(deploy, "EXPERIMENTS", tmp_path / "experiments/ppo")

    def forbidden(*args, **kwargs):
        pytest.fail("device or connection requested")

    monkeypatch.setattr(deploy, "PickDevices", forbidden)
    monkeypatch.setattr(deploy, "binding", forbidden)
    if mode == "check":
        monkeypatch.setattr(deploy, "manual", forbidden)
        with pytest.raises(ValueError, match="缺少 Grid02"):
            deploy.main([mode])
        return

    class Ready(Exception):
        pass

    def prepared(*args, **kwargs):
        if mode != "station":
            setup = args[2]
            assert isinstance(setup, deploy.LiveSetup) and setup.actor is not None
        raise Ready

    monkeypatch.setattr(deploy, "Rig", prepared)
    monkeypatch.setattr(deploy, "manual", prepared)
    with pytest.raises(Ready):
        if mode == "station":
            grid_station.run(os.getppid())
        else:
            deploy.main([mode])
