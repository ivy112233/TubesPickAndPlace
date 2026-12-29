from pathlib import Path
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from roll_jepa.e4.tracker import Tracker


PROMPT = (110, 160, 210, 254)


def frame(left=None, hue=(0, 0, 210), clip=None):
    im = np.full((480, 640, 3), 230, np.uint8)
    # Parked same-colour box off the transfer lane.
    im[160:254, 460:560] = hue
    if left is not None:
        im[160:254, left:left+100] = hue
    if clip is not None:
        im[:, slice(*clip)] = 32
    return cv2.rectangle(im, PROMPT[:2], (209, 253), (0, 255, 0), 3)


@pytest.mark.parametrize("hue", [(0, 0, 220), (0, 180, 0), (0, 200, 220)])
def test_place_prompt_is_not_a_measurement_and_overshoot_remains_visible(hue):
    track = Tracker("place", PROMPT)
    np.testing.assert_array_equal(track.step(frame()), np.zeros(6))
    for x in range(190, 93, -1):
        im = frame(x, hue)
        copy = im.copy()
        z = track.step(im)
        np.testing.assert_array_equal(im, copy)
        assert z.dtype == np.float32 and z.shape == (6,)
        # Five painted columns and a 3-pixel opening leave a blind interval:
        # even a 2-pixel protrusion outside the line cannot survive filtering.
        if 106 <= x <= 113:
            assert z[0] == PROMPT[0] and z[4] <= .81
        else:
            assert z[0] == x
        assert 0 < z[4] <= 1 and z[5] == 0
    assert z[0] < PROMPT[0]


def test_pick_partial_leading_edge_loss_and_reset():
    track = Tracker("pick", PROMPT)
    np.testing.assert_array_equal(track.step(frame(215)), np.zeros(6))
    np.testing.assert_array_equal(track.step(frame(110))[:4], PROMPT)
    for x in range(118, 191, 8):
        z = track.step(frame(x, clip=(x, x+38)))
        assert abs(z[2]-(x+100)) <= 3 and z[4] > 0
    for age in range(1, 31):
        held = track.step(frame())
        np.testing.assert_array_equal(held, [*z[:4], 0, age])
    reset = track.step(frame(110))
    np.testing.assert_array_equal(reset[:4], PROMPT)
    assert reset[4] > 0 and reset[5] == 0


def test_place_recovers_width_from_visible_left_edge():
    track = Tracker("place", PROMPT)
    track.step(frame(190))
    z = track.step(frame(180, clip=(225, 280)))
    assert z[0] == 180 and z[2] == 280 and 0 < z[4] < 1
    with pytest.raises(ValueError):
        track.step(frame()[:400])
