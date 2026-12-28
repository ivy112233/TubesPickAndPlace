"""P2 wrist refinement in the camera attached to the vertical fingers.

The frozen actor locates the requested tube. Fit its inner rim in the same
raw frame. Keep the P0 search seed independent of the calibrated aim. No camera
access, scene pose lookup, extra marker, or motor instruction.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from ppo import live
from ppo.calibration import wrist
from ppo.sensing import measure_mouth

ROOT = Path(__file__).resolve().parent
REFERENCE = json.loads((ROOT / "pick_reference.json").read_bytes())


class PickOptics:
    def __init__(self, survey, references=REFERENCE["anchors"]):
        self.matrix = np.asarray(survey.camera["matrix"], dtype=float)
        self.rotation = survey.hand[:3, :3]
        self.origin = survey.hand[:3, 3] * 1000
        self.datum = 1000 * survey.calibration["plane"]["datum_m"]
        self.serial = survey.camera["serial"]
        self.options = live.settings()[1]
        teach = live.GRID["grasp"]
        hover = self.intersect(teach["desired_uv"], 1000 * teach["flange_z_m"])
        self.close_uv = np.mean([r["uv"] for r in references], axis=0)
        close = self.intersect(self.close_uv, np.mean([r["z_mm"] for r in references]))
        # Preserve the deployed search hint so recalibration cannot move the measured rim.
        self.offsets = np.array([hover, close])
        self.hover_z_mm = 1000 * teach["flange_z_m"]
        # Least squares through the taught hover point in the hand-eye frame.
        # Use each pre-close image at its own measured Z, never at nominal Z.
        dz = np.array([r["z_mm"] - self.hover_z_mm for r in references])
        offsets = np.array([self.intersect(r["uv"], r["z_mm"]) for r in references])
        self.slope = dz @ (offsets - hover) / (dz @ dz)

    def axis_at(self, flange_mm: float) -> np.ndarray:
        return self.offsets[0] + self.slope * (flange_mm - self.hover_z_mm)

    def intersect(self, uv, flange_mm: float) -> np.ndarray:
        ray = self.rotation @ np.linalg.solve(self.matrix, np.r_[uv, 1.0])
        scale = (flange_mm - self.datum - self.origin[2]) / ray[2]
        return (self.origin + scale * ray)[:2] * [1.0, -1.0]

    def pixel(self, local_mm: np.ndarray, flange_mm: float) -> np.ndarray:
        xyz = np.r_[local_mm * [1.0, -1.0], flange_mm - self.datum]
        uv = self.matrix @ self.rotation.T @ (xyz - self.origin)
        return uv[:2] / uv[2]

    def measure(
        self, rgb: np.ndarray, flange_mm: float, fraction: float, prior_mm: np.ndarray
    ) -> dict:
        hover, close = self.offsets
        search = (
            self.intersect(self.close_uv, flange_mm)
            if fraction == 0
            else close + fraction * (hover - close)
        )
        seed = search + prior_mm
        hint = self.pixel(seed, flange_mm)
        axes = np.eye(2) * (wrist.PITCH * 500.0)
        pitch = np.mean(
            [
                np.linalg.norm(self.pixel(seed + a, flange_mm) - self.pixel(seed - a, flange_mm))
                for a in axes
            ]
        )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if fraction == 1:
            # The near finger can occlude one side at the first view.
            # Use the workcell's partial-rim fit on this already captured image.
            rim = measure_mouth(
                bgr, self.options, pitch, self.serial, 0, 0.0, verify=False, hint_px=hint
            )
        else:
            rim = wrist.find_mouth(bgr, hint, pitch)
        uv = rim["pixel_uv"]
        # K0 uses the taught hover. K1 retains the height-dependent approach.
        # K2 compares the mouth with the measured pre-grip image reference.
        # Project both rays on the same plane at the actual flange height.
        if fraction == 0:
            axis = search
            reference = "pre_grip_uv"
        elif fraction == 1:
            axis = hover
            reference = "taught_hover"
        else:
            axis = self.axis_at(flange_mm)
            reference = "approach"

        return {
            "reference": reference,
            "hint_uv": hint,
            "axis_uv": self.pixel(axis, flange_mm),
            "search_axis_uv": self.pixel(search, flange_mm),
            "p0_xy_mm": self.intersect(uv, flange_mm) - search,
            "rim_uv": uv,
            "pitch_px": pitch,
            "confidence": rim["confidence"],
            "xy_mm": self.intersect(uv, flange_mm) - axis,
        }
