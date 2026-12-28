"""Coordinate J1/J6 between settled source views without adding travel."""

from __future__ import annotations

import numpy as np
from ppo.motion import JOINT_RATE, LOCAL_SPEED
from ppo.policy_io import require
from ppo.spline import PERIOD, Spline

PAIR = [0, 5]


def paired_path(
    previous: np.ndarray, measured: np.ndarray, knots: np.ndarray, *, lead: int | None = None
) -> tuple:
    """Keep the IK endpoint, cubic timing, and every other joint's knots.

    Anchor the two motor references as close to the last transmitted
    pair as permitted by the existing first-sample slew from feedback.
    With N linear knots the initial cubic sample advances 1/(6*N).
    """
    count = len(knots) if lead is None else lead
    step = JOINT_RATE[LOCAL_SPEED] * PERIOD
    drift = previous[PAIR] - measured[PAIR]
    goal = knots[-1, PAIR]
    alpha = 1.0 / (6 * count)
    first_delta = alpha * (goal - measured[PAIR])
    keep = 1.0
    for error, delta in zip(drift, first_delta):
        if error:
            keep = min(keep, (np.copysign(step, error) - delta) / ((1 - alpha) * error))
    require(keep >= 0, "J1/J6 initial joint slew limit")
    origin = measured.copy()
    origin[PAIR] += keep * drift
    paired = knots.copy()
    paired[:count, PAIR] = np.linspace(origin[PAIR], goal, count + 1)[1:]
    paired[count:, PAIR] = goal
    predictor = Spline(origin)
    path = np.array(
        [predictor.sample(q) for q in paired] + [predictor.finish(), predictor.finish()]
    )
    # Motion.send still checks each joint against the measured anchor.
    # Check the real command seam as well, including both settling samples.
    change = np.diff(np.vstack([measured, path]), axis=0)
    seam = path[0, PAIR] - previous[PAIR]
    require(
        max(abs(change).max(), abs(seam).max()) / PERIOD <= JOINT_RATE[LOCAL_SPEED] + 1e-7,
        "J1/J6 joint slew limit",
    )
    return origin, paired, path
