"""Causal tabletop lid measurements for this fixed 640×480 D455 view."""
import cv2
import numpy as np


_OPEN = np.ones((3, 3), np.uint8)
_BRIDGE = np.ones((7, 7), np.uint8)


class Tracker:
    """One instance per episode. No timestamps, colour labels or stage inputs.

    The arm obscures the trailing edge. Anchor the estimated rectangle to the
    visible leading edge, using the prompt size when necessary. Only the table
    corridor is tracked, not the rack or the entire airborne transfer.
    """

    def __init__(self, task, prompt):
        if task not in ("pick", "place"):
            raise ValueError("Expected pick or place")
        x, y, r, b = map(int, prompt)
        if not (0 <= x < r <= 640 and 0 <= y < b <= 480):
            raise ValueError("Invalid D455 prompt")
        self.pick = task == "pick"
        self.prompt = x, y, r, b
        self.w, self.h = r - x, b - y
        self.roi = max(0, x-42), max(0, y-54), min(640, max(355, r+110)), min(480, b+54)
        self.last = None
        self.age = 0

    def _contours(self, image):
        # Union of the station's lid hues. Reject white surfaces, dark hardware
        # and the orange-brown table rails independently of the lid identity.
        l, t, right, bottom = self.roi
        hsv = cv2.cvtColor(image[t:bottom, l:right], cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (20, 65, 65), (88, 255, 255))
        m |= cv2.inRange(hsv, (170, 75, 55), (179, 255, 255))
        m |= cv2.inRange(hsv, (0, 85, 80), (6, 255, 255))
        x, y, r, b = self.prompt
        # Remove precisely the five painted pixels of cv2.rectangle(..., 3).
        cv2.rectangle(m, (x-l, y-t), (r-l-1, b-t-1), 0, 3)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _OPEN)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _BRIDGE)
        return cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                offset=(l, t))[0]

    def _candidate(self, contour):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if not (22 <= w <= 1.38*self.w and 20 <= h <= 1.38*self.h
                and area > max(550, .31*w*h)):
            return None
        a, t, c, b = self.prompt
        r, bottom = x+w, y+h
        # When a contour terminates exactly against the occluding prompt,
        # use its mid-line, not the inner edge, and discount that observation.
        covered = False
        for u in (a, c-1):
            if x == u+3:
                x = u
                covered = True
            if r == u-2:
                r = u+1
                covered = True
        for v in (t, b-1):
            if y == v+3:
                y = v
            if bottom == v-2:
                bottom = v+1
        edge = r if self.pick else x
        ref = self.prompt if self.last is None else self.last
        dx = abs(edge-ref[2 if self.pick else 0])
        support = min(1., area/(self.w*self.h*.83))
        if self.last is None:
            # A pick must appear at the source. A placement enters the table
            # from the right. Ignore parked boxes outside this transfer lane.
            if (support < .42 or abs(y+bottom-t-b) > 60 or
                    (dx > 14 if self.pick else not a-22 <= x <= max(a+30, 245))):
                return None
        elif dx > 14 + min(self.age*3, 105):
            return None
        # During approach the arm can obscure the entire leading side and
        # leave just the trailing fragment. A well-supported lid can move
        # either way, including back to the source after a reset.
        elif self.pick and support < .62 and (r < c-8 or r < ref[2]-5):
            return None
        if support < .42 and (dx > 12 or self.age > 7):
            return None
        # During partial occlusion avoid replacing a full lid by a fragment.
        if r-x < .93*self.w:
            if self.pick:
                x = max(0, r-self.w)
            else:
                r = min(640, x+self.w)
        if bottom-y < .9*self.h:
            y, bottom = ref[1], ref[3]
        if abs(y+bottom-t-b) > 76:
            return None
        score = support - .004*abs(y+bottom-t-b) - .003*dx
        return score, (x, y, r, bottom), support*(.8 if covered else 1.)

    def step(self, bgr):
        """Return float32 [x0,y0,x1,y1,support,age] in half-open pixels.

        Support is heuristic, not a calibrated probability. Missing observations
        keep the last rectangle with zero support and increment age in calls.
        Before the first observation all six values are zero.
        """
        if bgr.shape != (480, 640, 3) or bgr.dtype != np.uint8:
            raise ValueError("Expected 640×480 uint8 BGR")
        candidates = [p for c in self._contours(bgr) if (p := self._candidate(c))]
        if candidates:
            _, self.last, confidence = max(candidates)
            self.age = 0
        elif self.last is None:
            return np.zeros(6, np.float32)
        else:
            self.age += 1
            confidence = 0.
        return np.array((*self.last, confidence, self.age), dtype=np.float32)
