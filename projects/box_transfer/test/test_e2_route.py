"""Offline Roll-JEPA release routing. No camera, robot or CUDA process."""
import hashlib
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
for root in (PROJECT / "src", PROJECT / "training", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(root))

from tube_box_transfer.policy import roll_jepa as roll

ROUTES = [
    ("place", "e0", "roll-jepa"), ("pick", "e0", "pick-roll-jepa"),
    ("place", "e2", "roll-jepa-e2"), ("pick", "e2", "pick-roll-jepa-e2"),
    ("place", "e3-c", "roll-jepa-e3-c"), ("pick", "e3-c", "pick-roll-jepa-e3-c"),
]
FOLDERS = {
    "e0": "output/roll_jepa/20261227_white_table",
    "e2": "experiments/roll_jepa/e2_events_20261228/models",
    "e3-c": "experiments/roll_jepa/e3_history_20261228/models/E3-C",
}


@pytest.mark.parametrize("task,version,kind", ROUTES)
def test_release_paths_and_exclusive_checksum(task, version, kind, tmp_path, monkeypatch):
    folder = FOLDERS[version]
    assert roll.worker_kind(task, version) == kind
    assert roll.ROUTES[kind] == (task, version)
    assert roll.TASKS[kind] == task
    assert roll.checkpoint(tmp_path, task, version) == tmp_path / folder / task / "full50_42/policy.pt"
    assert roll.checkpoint(tmp_path, task) == roll.checkpoint(tmp_path, task, "e0")
    weights = tmp_path / "policy.pt"
    weights.write_bytes(kind.encode())
    hashes = roll.RELEASES[version][2]
    monkeypatch.setitem(hashes, task, hashlib.sha256(weights.read_bytes()).hexdigest())
    roll.verify_checkpoint(weights, task, version)
    if version == "e0":
        roll.verify_checkpoint(weights, task)
    else:
        with pytest.raises(ValueError):
            roll.verify_checkpoint(weights, task)
    for t, v, other in ROUTES:
        if other != kind:
            with pytest.raises(ValueError):
                roll.verify_checkpoint(weights, t, v)
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        roll.verify_checkpoint(weights, task, version)


@pytest.mark.parametrize("task,version", [("pick", "e1"), ("unknown", "e2"), ("place", "e3-b")])
def test_unknown_release_fails_before_file_access(task, version):
    with pytest.raises(ValueError):
        roll.checkpoint(PROJECT, task, version)
    with pytest.raises(ValueError):
        roll.verify_checkpoint(None, task, version)


@pytest.mark.skipif(sys.version_info < (3, 10), reason="Validation client requires Python 3.10")
@pytest.mark.parametrize("task,version,kind", ROUTES)
def test_validation_client_handles_only_16_step_roll_history(monkeypatch, task, version, kind):
    from tube_box_transfer.policy import live

    path = roll.checkpoint(PROJECT, task, version)
    horizon = 16

    def start(command, *, env, pass_fds):
        assert command[-2:] == [kind, path]
        with Connection(os.dup(pass_fds[0])) as child:
            child.send((horizon, .001, True, None))
        return Mock()

    monkeypatch.setattr(live.subprocess, "Popen", start)
    with live.policy_process(PROJECT, kind, path) as (link, steps):
        assert steps == 16 and isinstance(link.roll_history, roll.FeedbackHistory)
        assert link.pick_inputs == (task == "pick")
        assert link.pick_ensemble_steps == (16 if task == "pick" else None)
        assert not link.pick_phase_filter
    horizon = 50
    with pytest.raises(ValueError, match="规格"):
        with live.policy_process(PROJECT, kind, path):
            pytest.fail("Invalid handshake accepted")


@pytest.mark.parametrize("task,version,kind", ROUTES)
def test_worker_checks_release_before_warmup(task, version, kind, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("h5py")
    import placement_inference_worker as worker
    from roll_jepa import inference

    path = tmp_path / "policy.pt"
    path.write_bytes(kind.encode())
    hashes = roll.RELEASES[version][2]
    monkeypatch.setitem(hashes, task, hashlib.sha256(path.read_bytes()).hexdigest())
    config = dict(task=task, seed=42, variant="full50", train_trials=list(range(1, 51)),
                  validation_trials=[], horizon=16, lags=[4, 16])
    if version == "e2":
        config.update(experiment="E2", e0_sha256=roll.CHECKSUMS[task])
    elif version == "e3-c":
        config.update(experiment="E3-C", e2_sha256=roll.E2_CHECKSUMS[task])
    model = Mock(config=config, stats={"state_mean": torch.zeros(32)})
    model.predict.return_value = np.zeros((16, 7), dtype=np.float32)
    factory = Mock(return_value=model)
    monkeypatch.setattr(inference, "ReplayPolicy", factory)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    link = Mock()
    link.recv.side_effect = EOFError
    worker.serve(link, kind, path)
    factory.assert_called_once_with(path, task, "cuda")
    assert link.send.call_args.args[0][0] == 16
    assert model.predict.call_count == 6
    if version in ("e2", "e3-c"):
        baseline = "e0_sha256" if version == "e2" else "e2_sha256"
        saved = config[baseline]
        config[baseline] = "0" * 64
        with pytest.raises(ValueError, match="基线"):
            worker.serve(link, kind, path)
        assert model.predict.call_count == 6
        config[baseline] = saved
    config["experiment"] = "E2" if version == "e0" else "E0"
    with pytest.raises(ValueError, match="版本"):
        worker.serve(link, kind, path)
    assert model.predict.call_count == 6
