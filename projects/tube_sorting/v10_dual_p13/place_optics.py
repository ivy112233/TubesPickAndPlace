"""Keep OBS3 geometry, wrist-specific approach and fresh high-view checks distinct."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from ppo import live, motion
from ppo.policy_io import Registration, require, tool_xyz
from tube_sorting.common.workflow.central_heights import XY_ALIGN_Z_M
from v5_dual.route import turn

from .policy import YAW

# Same XY limit as v5_dual.servo.confirm_insert. Tested against the installed gate.
INSERT_XY_MM = 0.34
REFERENCE = json.loads(Path(__file__).with_name("place_reference.json").read_bytes())


class PlaceOptics:
    def __init__(self, survey, grid: Registration):
        self.grid = grid
        self.slot = grid.pair[1]
        self.rotation = turn(self.slot)[:2, :2]
        # Do not retain the camera owner, policy, or any previous images.
        self.view = SimpleNamespace(
            pair=grid.pair, hand=survey.hand, camera=survey.camera, geometry=survey.geometry,
            slots=survey.slots, poses=survey.poses, present=survey.present,
        )

    def register(self, survey, start, profile):
        # Transfer a calibrated tool aim, never a previous slot or scene pose.
        # The raw rack transform remains intact for the close-up and depth calculation.
        yaw = YAW[self.slot]
        turned = REFERENCE["turned_high"]
        if yaw == 0:
            local_mm = np.mean([r["local_bias"] for r in REFERENCE["samples"]], axis=0)
        elif yaw == turned["yaw_deg"] and self.slot in turned["support"]:
            local_mm = np.mean(list(turned["local_bias_mm"].values()), axis=0)
        else:
            return self.grid
        offset = 0.001 * self.view.poses["B"][:2, :2] @ local_mm
        ref, _ = live.geometry(survey, profile)
        ref["live_cells_m"] = np.array(ref["live_cells_m"], copy=True)
        ref["live_cells_m"][1, :2] += offset
        require(self.grid.valid_slot(1, ref["live_cells_m"][1, :2]),
                f"{self.slot} 工具参考越出原选孔")
        reg = Registration(survey, ref, start.pose)
        if yaw:
            # A tool aim must not expand the OBS3 workspace at the rack edge.
            reg.xy_min, reg.xy_max = self.grid.xy_min.copy(), self.grid.xy_max.copy()
        return reg

    @staticmethod
    def high_plane(planes, reg, batch):
        # LOW uses the already checked lower first-view plane in the J4-limited region.
        z = min(planes.flange_m[1, 0], XY_ALIGN_Z_M + reg.extra_m)
        require(z > batch["crossing_z_m"], "放置复核面没有跨管净空")
        planes.flange_m[1, 1] = z

    def measure(self, rgb, pose, reg):
        # Re-use the paired RGB already captured. Placement does not use grasp options.
        frame = SimpleNamespace(color=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        row = live.wrist_measurement(frame, pose, self.view, {}, source=False, verify=True)
        target = np.asarray(row["xy_m"])
        return dict(
            row, slot=self.slot, xy_mm=1000 * (self.rotation.T @ row["delta_m"]),
            grid_xy_m=self.grid.centres[1], approach_xy_m=reg.centres[1],
            in_cell=self.grid.valid_slot(1, target) and reg.valid_slot(1, target),
        )

    def check_identity(self, row):
        require(row["in_cell"], f"{self.slot} 近景孔心超出原选孔，禁止继续")

    def check_high(self, row, pose, crossing_m, *, final):
        """A command is not alignment. Compare the observed aim at the stopped pose."""
        self.check_identity(row)
        require(pose[2] > crossing_m, f"{self.slot} 未在管口上方，禁止水平纠偏或下降")
        error = np.linalg.norm(np.asarray(row["xy_m"]) - tool_xyz(pose)[:2]) * 1000
        limit = INSERT_XY_MM if final else motion.ARRIVAL_M * 1000
        require(error <= limit, f"{self.slot} 高位未对准 {error:.3f} mm > {limit:g} mm，禁止下降")
        return float(error)
