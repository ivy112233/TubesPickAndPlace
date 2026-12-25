"""Counterfactual Y aggregation for one push → withdrawal per episode, offline only."""
import numpy as np


def first_run(signal, count=1):
    """Return the confirmation tick, never backdate a transition."""
    streak = 0
    for tick, hit in enumerate(signal):
        streak = streak + 1 if hit else 0
        if streak == count:
            return tick
    return None


def transitions(push, clear, enabled):
    """Latch just once after seeing push, even if phase labels flicker."""
    seen = np.logical_or.accumulate(push)
    ready = seen & clear
    return dict(keep=None, first=first_run(ready), stable3=first_run(ready, 3),
                gated=first_run(ready & enabled))


def reset_ensemble(chunks, cut=None, fade=1):
    """Average aligned absolute Y targets or errors, oldest origin first.

    Only the horizon-1 ticks starting at cut contain pre-transition proposals.
    fade > 1 blends the original and reset averages over the first fade ticks.
    """
    n, horizon = chunks.shape
    if fade < 1 or (cut is not None and not 0 <= cut < n):
        raise ValueError("Invalid blend duration or transition tick")
    tick = np.arange(n)[:, None]
    age = np.arange(horizon-1, -1, -1)
    origin = tick - age
    values = chunks[origin.clip(min=0), age]
    # Shift the exponent to start at zero for the oldest available plan.
    def average(start):
        valid = origin >= start
        index = origin - np.maximum(start, tick-horizon+1)
        weights = np.exp(-.01*np.maximum(index, 0))*valid
        return (values*weights).sum(axis=1)/weights.sum(axis=1)

    old = average(0)
    if cut is None:
        return old
    new = average(np.where(tick >= cut, cut, 0))
    if fade == 1:
        return new
    alpha = np.clip((tick[:, 0]-cut+1)/fade, 0., 1.)
    return old + alpha*(new-old)
