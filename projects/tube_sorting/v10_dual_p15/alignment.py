"""The unchanged V5 point sequence and the repeated-view pick decision."""

from __future__ import annotations

import numpy as np
from v5_dual.servo import clip_step, confirm_close
from v5_dual.workflow import align as align_v5


def align(arm, stage):
    if stage:
        return align_v5(arm, stage)

    # Match v5_dual.workflow.align through the last K2. Never catch a safety exception.
    def observe(k):
        raw = arm.observe(0, k)
        return raw, clip_step(k, raw)

    raw, action = observe(0)
    if np.linalg.norm(raw[:2]) > 0.10 or abs(raw[2]) > 0.19:
        arm.trim(0, action)
        _, action = observe(0)
    arm.correct(0, 0, action)
    for attempt in range(2):
        _, previous = observe(1)
        arm.correct(0, 1, previous)
        raw, action = observe(2)
        if confirm_close(raw, arm.height_mm(0, 2)):
            if np.dot(previous[:2], action[:2]) > 0:
                arm.correct(0, 2, action)
                raw, _ = observe(2)
                if not confirm_close(raw, arm.height_mm(0, 2)):
                    # P11: this corrected stop is final. Only two new pairs
                    # can authorize a pick, never the passing pre-move frame.
                    if arm.review_due is True and arm.review_at_rest() is True:
                        return
                    raise ValueError("close_not_confirmed")
            return
        if attempt or arm.review_due is True:
            # The selected stop is final. Never withdraw or try a different
            # reference path after a failed stationary review.
            if (attempt and arm.capture_confirmed is True) or arm.review_at_rest() is True:
                return
            raise ValueError("close_not_confirmed")
        arm.retry(0)
