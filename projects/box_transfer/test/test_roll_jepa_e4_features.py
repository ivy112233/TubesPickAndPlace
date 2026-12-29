"""Causality and modality isolation for the E4 action policy."""
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("h5py")
PROJECT = Path(__file__).resolve().parents[1]
for root in (PROJECT/"training", PROJECT/"src", PROJECT.parent, PROJECT.parents[1]/"pyAgxArm"):
    sys.path.insert(0, str(root))

from roll_jepa.e4 import features
from roll_jepa.e4.data import expand
from roll_jepa.e4.features import ACTIVE, Startup, encode, geometry, place_prompt, target_box
from roll_jepa.e4.policy import Stream
from roll_jepa.model import Policy, Predictor


PROMPT = (120, 150, 218, 243)


def test_startup_has_no_future_padding_and_restarts_on_ambiguity(monkeypatch):
    one = [("red", PROMPT)]
    monkeypatch.setattr(features, "boxes", lambda img: one.copy())
    image = np.zeros((480,640,3), np.uint8)
    state = Startup()
    for t in range(15):
        assert state.step(t*33000000, image) is None
    assert state.step(15*33000000, image) == PROMPT
    one.append(("yellow", (100,160,192,252)))
    assert state.step(16*33000000, image) is None
    one.pop()
    assert state.step(17*33000000, image) is None


@pytest.mark.parametrize("task", ["place", "pick"])
def test_signed_motion_and_prefix_equivalence(task):
    assert place_prompt((169,196)) == PROMPT
    goal = target_box(task, PROMPT)
    if task == "pick":
        assert tuple(goal) == (190,150.5,292,248.5)
    seq = np.tile(np.r_[goal, 1., 0.], (19,1))
    gap = np.arange(8,-11,-1)
    seq[:,[0,2]] += (gap if task=="place" else -gap)[:,None]
    seq[5,4:] = [0.,1.]
    g = geometry(task, PROMPT, seq)
    assert g["remaining"][0] == 8 and g["remaining"][-1] == -10
    assert g["speed"][4] == g["speed"][-1] == 1
    assert not g["speed"][5:10].any()
    for label, width in ACTIVE.items():
        out = encode(g, label)
        assert not out[:,width:].any()
        assert not out[5,4:12].any()
        for t in range(len(seq)):
            past = geometry(task, PROMPT, seq[max(0,t-4):t+1])
            np.testing.assert_array_equal(out[t], encode(past, label)[-1])


def test_group_input_isolation_and_no_imputation():
    a = np.tile([120.,150.,218.,243.,.8,0.], (9,1))
    b = a.copy()
    b[:,[0,2]] += 9.
    for label in ACTIVE:
        diff = encode(geometry("place", PROMPT, a), label) - encode(geometry("place", PROMPT, b), label)
        assert diff.any() == (label in ("E4-B","E4-C"))
    b[:,4] = 0
    out = encode(geometry("place", PROMPT, b), "E4-C")
    assert not out[:,4:].any()


def test_training_starts_with_matched_base_and_zero_extra():
    torch.manual_seed(43)
    old, p1 = Policy(), Predictor()
    torch.manual_seed(43)
    new, p2 = expand(Policy()), Predictor()
    for k,v in old.state_dict().items():
        right = new.state_dict()[k]
        if k == "state.0.weight":
            assert not right[:,32:].count_nonzero()
            right = right[:,:32]
        assert torch.equal(v, right)
    assert all(torch.equal(v,p2.state_dict()[k]) for k,v in p1.state_dict().items())


def test_raw_and_marked_have_same_prompt_but_different_edge_visibility():
    raw = np.full((480,640,3), 240, np.uint8)
    raw[150:243,118:216] = (0,0,204)
    a = Stream("place", PROMPT).observe(raw, np.zeros(7))
    b = Stream("place", PROMPT, clean=True).observe(raw, np.zeros(7))
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1]["remaining"][0] == 0
    assert b[1]["remaining"][0] == -2
    assert raw[150,120,1] == 0
