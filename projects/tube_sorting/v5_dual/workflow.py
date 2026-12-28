"""V5 Guided.align + P1, shared by archived inputs and live execution.

The controller exposes the measured height in the V5 reference frame. A step
of the recurrent network means one decision, never one servo tick.
"""
from __future__ import annotations

import numpy as np

from .servo import clip_step, confirm_close, confirm_insert

HEIGHT_MM = np.array([[24., 11., 0.], [56.672, 37., 30.6]])


def align(arm, stage: int) -> None:
    def observe(k):
        raw = arm.observe(stage, k)
        return raw, clip_step(3 * stage + k, raw)

    raw, action = observe(0)
    if np.linalg.norm(raw[:2]) > .10 or abs(raw[2]) > .19:
        arm.trim(stage, action)
        _, action = observe(0)
    arm.correct(stage, 0, action)
    for attempt in range(2):
        _, previous = observe(1)
        arm.correct(stage, 1, previous)
        raw, action = observe(2)
        height = arm.height_mm(stage, 2)
        confirm = confirm_insert if stage else confirm_close
        if confirm(raw, height):
            if stage:
                arm.correct(1, 2, action)
            elif np.dot(previous[:2], action[:2]) > 0:
                # P1: exactly one extra correction after the original confirmation.
                arm.correct(0, 2, action)
                raw, _ = observe(2)
                if not confirm_close(raw, arm.height_mm(0, 2)):
                    raise ValueError("close_not_confirmed")
            return
        if attempt:
            raise ValueError("insert_not_confirmed" if stage else "close_not_confirmed")
        arm.retry(stage)


def run_cycle(arm) -> dict:
    arm.actor.reset()
    arm.approach()
    align(arm, 0)
    arm.close_and_lift()
    arm.return_loaded()
    arm.actor.handoff()
    arm.leave_observation()
    align(arm, 1)
    arm.insert_release_press()
    return arm.check_result()
