"""Join stopped command segments under the station’s original joint rates."""

from __future__ import annotations

import numpy as np
from ppo.motion import JOINT_RATE, LOCAL_SPEED
from ppo.policy_io import require
from ppo.spline import PERIOD, Spline

PAIR = [0, 5]


def joined_start(previous, measured, goal, count, *, smooth=False):
    """Closest start along the measured-to-issued line allowed by the first sample."""
    step = JOINT_RATE[LOCAL_SPEED] * PERIOD
    drift = previous - measured
    alpha = 1.0 / (6 * count)
    if smooth:  # Original V5 trim uses the cubic ease rather than a linear knot.
        u = 1.0 / count
        alpha = u * u * (3.0 - 2.0 * u) / 6
    first_delta = alpha * (goal - measured)
    keep = 1.0
    for error, delta in zip(drift, first_delta):
        if error:
            keep = min(keep, (np.copysign(step, error) - delta) / ((1 - alpha) * error))
    require(keep >= 0, "Initial joint slew limit")
    return measured + keep * drift


def paired_path(
    previous: np.ndarray, measured: np.ndarray, knots: np.ndarray, *, lead: int | None = None
) -> tuple:
    """Keep the IK endpoint, cubic timing, and every other joint's knots.

    Anchor the two motor references as close to the last transmitted
    pair as permitted by the existing first-sample slew from feedback.
    With N linear knots the initial cubic sample advances 1/(6*N).
    """
    count = len(knots) if lead is None else lead
    goal = knots[-1, PAIR]
    origin = measured.copy()
    origin[PAIR] = joined_start(previous[PAIR], measured[PAIR], goal, count)
    paired = knots.copy()
    paired[:count, PAIR] = np.linspace(origin[PAIR], goal, count + 1)[1:]
    paired[count:, PAIR] = goal
    return origin, paired, checked_samples(previous, measured, origin, paired, PAIR)


def checked_samples(previous, measured, origin, knots, axes):
    """Check both sides of the command boundary, including the two settling samples."""
    predictor = Spline(origin)
    path = np.array(
        [predictor.sample(q) for q in knots] + [predictor.finish(), predictor.finish()]
    )
    # Motion.send still checks each joint against the measured anchor.
    # Check the real command seam as well, including both settling samples.
    change = np.diff(np.vstack([measured, path]), axis=0)
    seam = path[0, axes] - previous[axes]
    require(
        max(abs(change).max(), abs(seam).max()) / PERIOD <= JOINT_RATE[LOCAL_SPEED] + 1e-7,
        "Joint slew limit at command boundary",
    )
    return path
