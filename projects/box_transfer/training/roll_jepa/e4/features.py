"""D455 task instructions and causal box geometry shared by training and replay."""
from collections import deque

import cv2
import numpy as np

from tube_box_transfer.placement_vision import boxes, inside

DIM = 13
ACTIVE = {"E4-0": 0, "E4-A": 4, "E4-B": 9, "E4-C": DIM}
ROI = (.12, .04, .42, .95)


def place_prompt(center):
    x, y = map(int, np.rint(center))
    rect = (x-49, y-46, x+49, y+47)
    if not inside(rect, ROI, (480, 640, 3)) or x < 49 or y < 46 or x > 591 or y > 433:
        raise ValueError("Invalid fixed station goal")
    return rect


class Startup:
    """Median of the last 16 valid pre-query detections. Does not authorize motion."""
    def __init__(self):
        self.frames = deque(maxlen=16)
        self.locked = None

    def step(self, stamp_ns, bgr):
        candidates = [(c, b) for c, b in boxes(bgr) if inside(b, ROI, bgr.shape)]
        if len(candidates) != 1:
            self.frames.clear()
            self.locked = None
            return None
        color, rect = candidates[0]
        x, y, r, b = rect
        if not (86 <= r-x <= 109 and 82 <= b-y <= 105):
            self.frames.clear()
            self.locked = None
            return None
        if self.frames and (color != self.frames[-1][1] or
                            not 0 < stamp_ns - self.frames[-1][0] <= 150000000):
            self.frames.clear()
            self.locked = None
        self.locked = None
        self.frames.append((stamp_ns, color, rect))
        while len(self.frames) > 1 and stamp_ns-self.frames[1][0] >= 10**9:
            self.frames.popleft()
        if len(self.frames) == 16:
            edges = np.array([s[2] for s in self.frames])
            median = np.rint(np.median(edges, axis=0)).astype(int)
            centers = (edges[:, :2] + edges[:, 2:])/2
            if np.max(np.abs(edges-median)) <= 4 and np.max(np.ptp(centers, axis=0)) <= 3:
                self.locked = tuple(map(int, median))
        return self.locked


def mark(bgr, prompt):
    x, y, r, b = map(int, prompt)
    if bgr.shape != (480, 640, 3) or not (0 <= x < r <= 640 and 0 <= y < b <= 480):
        raise ValueError("Expected a 640x480 D455 frame and half-open box")
    return cv2.rectangle(bgr.copy(), (x, y), (r-1, b-1), (0, 255, 0), 3)


def global_rgb(task, marked):
    if task == "place":
        marked = cv2.resize(marked, (320, 240), interpolation=cv2.INTER_AREA)
    return cv2.resize(marked, (160, 120), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()


def target_box(task, prompt):
    if task == "place":
        x, y, r, b = prompt
        if (r-x, b-y) != (98, 93):
            raise ValueError("Expected a fixed 98x93 placement prompt")
        return np.asarray(prompt, np.float32)
    if task == "pick":
        v = (prompt[1]+prompt[3])/2.
        return np.array([190., v-46., 292., v+52.], np.float32)
    raise ValueError(task)


def geometry(task, prompt, tracks):
    """Compute signed image-plane distances and backward speeds in pixels per 30 Hz tick."""
    a = np.asarray(tracks, np.float32)
    if a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all():
        raise ValueError("Invalid D455 tracks")
    goal = np.broadcast_to(target_box(task, prompt), (len(a), 4))
    current, conf, age = a[:, :4], a[:, 4], a[:, 5]
    ok = conf > 0
    left = task == "place"
    gap = (current[:, 0]-goal[:, 0]) if left else (goal[:, 2]-current[:, 2])
    speed = np.zeros(len(a), np.float32)
    if len(a) > 4:
        good = np.lib.stride_tricks.sliding_window_view(ok, 5).all(1)
        speed[4:] = np.where(good, (gap[:-4]-gap[4:])/4, 0)
    return dict(target=goal, current=current, confidence=conf, age=age,
                remaining=np.where(ok, gap, 0.), speed=speed)


def encode(geo, label):
    """Fixed pixel scales, zero missing coordinates and inactive ablation columns."""
    ok = geo["confidence"] > 0
    def box(xyxy):
        return (xyxy - np.array([140, 150, 240, 245], np.float32)) / 64.
    features = np.column_stack((
        box(geo["target"]), np.where(ok[:, None], box(geo["current"]), 0.), ok,
        np.tanh(geo["remaining"]/12.), np.clip(geo["speed"], -3, 3),
        geo["confidence"], np.minimum(geo["age"]/15., 1.)
    )).astype(np.float32)
    features[:, ACTIVE[label]:] = 0.
    if features.shape != (len(ok), DIM) or not np.isfinite(features).all():
        raise ValueError("Non-finite box features")
    return features
