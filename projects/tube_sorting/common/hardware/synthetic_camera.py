"""Synthetic images tied to simulated TCP, for offline workflow tests only."""

import time

import cv2
import numpy as np

from ..workflow.types import Frame


class SyntheticCameras:
    def __init__(self, config, hardware, source_pose, on_frame=None):
        self.config, self.hardware = config, hardware
        self.source_pose = np.asarray(source_pose)
        self.on_frame = on_frame
        self.number = 0
        self.closed = False

    def start(self):
        self.closed = False

    def get(self, role="wrist", *, after=None, timeout_s=2.):
        if self.closed:
            raise RuntimeError("Synthetic camera closed")
        self.number += 1
        image = np.full((480, 640, 3), 55, np.uint8)
        current = self.hardware.snapshot().tcp_pose
        delta = current[:2] - self.source_pose[:2]
        point = np.asarray(self.config["grasp"]["setpoint_px"]) + np.asarray(self.config["grasp"]["jacobian_px_per_m"]) @ delta
        # Observation-view synthetic framing is deliberate, not a camera model.
        if current[2] > .24:
            point = np.asarray(self.config["grasp"]["setpoint_px"]) + [8., -6.]
        point = np.round(point).astype(int)
        cv2.circle(image, tuple(point), 12, (0, 0, 230), 3)
        frame = Frame(role, f"SYNTHETIC-{role}", self.number, time.monotonic(), image)
        if self.on_frame:
            self.on_frame(frame)
        return frame

    def close(self):
        self.closed = True


class SyntheticObservation:
    def __init__(self, cameras, estimator):
        self.cameras, self.estimator = cameras, estimator

    def locate(self, box, slot):
        frame = self.cameras.get()
        center = self.estimator.estimate(frame, [339, 336], 96)
        return frame, center, {slot: center.center_px}
