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
    monkeypatch.setattr(deploy, "RUNS", tmp_path)
    monkeypatch.setattr(deploy, "offline", lambda *a, **kw: pytest.fail("trajectory"))
    deploy.main(["model"])
    out, = tmp_path.iterdir()
    result = json.loads((out / "complete.json").read_text())
    assert result["status"] == "model_checked" and result["hardware_opened"] is False
    assert "未验证轨迹" in gui.result_text(out, "check", replay.PAIR)
    with pytest.raises(ValueError):
        gui.result_text(out, "single", replay.PAIR)


@pytest.mark.parametrize("mode", ["station", "check", "inventory", "pick", "single", "observe", "dry"])
def test_missing_reference_stops_before_devices(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "A", tmp_path / "missing")
    monkeypatch.setattr(deploy, "RUNS", tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("device or connection requested")

    for name in ("binding", "Rig", "PickDevices", "manual"):
        monkeypatch.setattr(deploy, name, forbidden)
    with pytest.raises(ValueError, match="缺少 Grid02"):
        if mode == "station":
            grid_station.run(os.getppid())
        else:
            deploy.main([mode])
