"""CPU-only synthetic pairs. No database, controller or cameras."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for folder in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(folder))

from roll_jepa.e2 import live


def models():
    data = dict(variant="full50", seed=42, steps=4000, validation_trials=[],
                train_trials=list(range(1, 51)), manifest_sha256="data")
    params = {"E0": data, "E1": dict(data, experiment="E1", e0_sha256="a"),
              "E2": dict(data, experiment="E2", e0_sha256="a", e1_sha256="b", design_sha256="c")}
    return {k: SimpleNamespace(config=cfg, stats={"center": torch.zeros(3)},
                               backbone=torch.nn.Linear(2, 2)) for k, cfg in params.items()}


def test_full_model_protocol_and_feature_identity():
    policies = models()
    for model in policies.values():
        model.backbone.load_state_dict(policies["E0"].backbone.state_dict())
    hashes = dict(E0_sha256="a", E1_sha256="b")
    live.validate(policies, hashes, "c")
    with pytest.raises(ValueError, match="protocol"):
        live.validate(policies, hashes, "other")
    with pytest.raises(ValueError, match="different E1"):
        live.validate(policies, dict(hashes, E1_sha256="other"), "c")
    policies["E2"].stats["center"][1] = 1.
    with pytest.raises(ValueError, match="normalization"):
        live.validate(policies, hashes, "c")
    policies["E2"].config["validation_trials"] = [1]
    with pytest.raises(ValueError, match="full50"):
        live.validate(policies, hashes, "c")


def test_trace_is_anchored_in_absolute_space_and_reported_in_mm():
    xyz = np.zeros((32, 3))
    xyz[:, 1] = .001 * np.arange(32)
    chunks = np.zeros((32, 16, 7))
    chunks[:, :, 1] = .005
    chunks[:, :, 2] = -.002
    chunks[:, :, 6] = .089
    rows = list(live.trace_rows("pick", "E2", xyz, chunks))
    row = dict(zip(live.FIELDS, rows[20]))
    assert len(live.FIELDS) == len(rows[0])
    assert row["feedback_y_mm"] == pytest.approx(20)
    assert row["first_y_mm"] == pytest.approx(5)
    age = np.arange(16)
    assert row["ensemble_dy_mm"] == pytest.approx(np.average(5 - age, weights=np.exp(.01 * age)))
    assert row["ensemble_dz_mm"] == pytest.approx(-2)
    assert row["width_mm"] == pytest.approx(89)


def test_missing_reversal_and_all_three_models_are_visible():
    report = {}
    for task, (_, length) in live.fixed.RECORDS.items():
        chunks = np.zeros((length, 16, 7))
        chunks[:, :, 1] = .002
        record = live.fixed.diagnose(task, np.zeros((length, 3)), chunks)
        report[task] = dict.fromkeys(live.MODELS, record)
    md = live.markdown(report)
    for label in live.MODELS:
        assert f"| {label} | +2.000 | 35/35 | 未出现 |" in md
    assert md.count("423/423") == 6
