"""Stream pick registration on the synchronized OBS3 camera pair."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .policy_io import ga, require
from . import vision
from .vision import rgb
from tube_sorting.common.calibration.camera.rack_pose import UnresolvedPlacementPose
from tube_sorting.common.recording.storage import atomic_json


def confirm_rim(side: np.ndarray, marks: rgb.Instruction, out: Path) -> rgb.Instruction:
    """Resolve half-pixel peak ambiguity without accepting an interpolated rim."""
    if marks.direct_rim:
        return marks

    # In the absence of a direct peak V5 returns the local median offset.
    # Recompute only the requested mouth, using the original V5 annulus model.
    name = marks.pair[0]
    grid = rgb.lattice(rgb.RIM)
    centre = grid[rgb.NAMES.index(name)]
    nominal = rgb.project(centre)
    angles = np.arange(24) * np.pi / 12
    unit = np.c_[np.cos(angles), np.sin(angles), np.zeros(24)]
    radii = np.array([.0012, .0024, .0035, .0040, .00445, .0054, .00565])
    rings = rgb.project(centre + unit[None, :, :] * radii[:, None, None])
    step = .5
    axis = np.arange(-4., 4.01, step)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    tag = marks.tag_offset
    offsets += np.sign(tag) * np.maximum(0., np.round(abs(tag)) - 2.)
    points = rings.reshape(1, -1, 2) + offsets[:, None, :]
    signal = np.minimum(side[:, :, 1], side[:, :, 2]).astype(np.float32)
    pixels = cv2.remap(signal, points.astype(np.float32), None, cv2.INTER_LINEAR)
    bands = pixels.reshape(len(offsets), len(radii), -1)
    scores = (bands[:, 2:5].mean(1) - .5 * (bands[:, :2].mean(1) + bands[:, 5:].mean(1))).mean(1)

    inverse = np.linalg.inv(rgb.project(centre + np.eye(3)[:2] * .001) - nominal)
    tag_mm = np.linalg.norm((offsets - tag) @ inverse, axis=1)
    local_mm = np.linalg.norm((offsets - marks.shift) @ inverse, axis=1)
    peak = int(scores.argmax())
    strong = (scores > 14.) & (tag_mm < .48 * rgb.PITCH * 1000)
    # Stay on the same peak: at most one sampling step, never another slot.
    adjacent = np.linalg.norm(offsets - offsets[peak], axis=1) <= step
    valid = strong[peak] & strong & adjacent & (local_mm < .24 * rgb.PITCH * 1000)
    chosen = int(np.where(valid, scores, -np.inf).argmax()) if valid.any() else None

    def report(i):
        return dict(offset_px=offsets[i], contrast=float(scores[i]),
                    tag_error_mm=tag_mm[i], local_error_mm=local_mm[i])

    ga.save(out / "source_rim.json", dict(slot=name, peak=report(peak),
            local_offset_px=marks.shift, limit_mm=.24 * rgb.PITCH * 1000,
            selected=None if chosen is None else report(chosen)))
    require(chosen is not None,
            f"D415 未确认 {name} 管口。请检查有管、插入深度及遮挡，详见 source_rim.json")
    uv = marks.uv.copy()
    uv[0] = nominal + offsets[chosen]
    require(rgb.selected_pixel(uv[0], grid, np.zeros((len(grid), 2))) == name,
            "D415 source identity mismatch after rim refinement")
    return replace(marks, uv=uv, shift=offsets[chosen], direct_rim=True)


class PickSurvey(ga.Survey):
    """Use live side evidence and independently verify both slots on the wrist."""

    inventory_only = False
    station = False
    fixed_marker_center = False
    max_reprojection_px = 1.
    allow_center_refit = False
    reference_only = False
    validation_only = False
    report_pose_differences = False

    def register(self, image: np.ndarray, side: np.ndarray, flange: np.ndarray, out: Path) -> dict:
        vision.check_frame(image)
        vision.check_frame(side)
        vision.save_rgb(out / "survey_side_original.png", side)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        target, _ = vision.rack_marker(self.geometry["racks"]["1"])
        corners = vision.detect_marker_corners(bgr, target, roi=(280, 180, 120, 120))
        source, destination = self.pair
        if self.reference_only:
            require(self.pair == ga.PAIR and not self.inventory_only, "Expected AG4 and reference BE4")
        try:
            _, pose = vision.solve_placement_poses(
                bgr, self.camera, self.geometry, {"4": corners}, 4, max_reprojection_px=self.max_reprojection_px,
                target_slot=None if self.inventory_only else destination[1:],
                source_slot=None if self.inventory_only else source[1:],
                allow_center_refit=self.allow_center_refit, reference_only=self.reference_only,
                validation_only=self.validation_only, report_pose_differences=self.report_pose_differences)
        except UnresolvedPlacementPose as exc:
            if self.allow_center_refit:
                ga.save(out / "ippe_resolution.json", exc.decision)
            raise
        if self.allow_center_refit and "ippe_resolution" in pose:
            decision = pose["ippe_resolution"]
            ga.save(out / "ippe_resolution.json", decision)
            if decision.get("selection_method") in ("agreement_then_lower_validation_rms", "lower_validation_rms"):
                errors = [c["validation"]["after_rms_px"] for c in decision["candidates"]]
                print(f"中央码双解验证 RMS {errors[0]:.3f} / {errors[1]:.3f} px，"
                      f"选用候选 {decision['selected_candidate']}", flush=True)
            elif decision.get("selection_method") == "single_visual_fit":
                selected = decision["selected_candidate"]
                rms = decision["candidates"][selected - 1]["marker_rms_px"]
                print(f"中央码仅候选 {selected} 通过双盒精定位，重投影 RMS {rms:.3f} px，"
                      f"选用候选 {selected}", flush=True)
        fit = pose["refinement"]
        self.fixed_marker_center = fit.get("fixed_marker_center", False)
        require(fit["status"] == "refined" and set(fit["supported_boxes"]) == {"1", "2"},
                f"Wrist survey lacks both visual fits ({fit.get('reason', fit['status'])}, "
                f"supported boxes {fit.get('supported_boxes', [])})")
        transform = vision.rigid(pose["T_camera_rack"])
        inventory, targets = {}, {}
        for rack, box in zip("AB", ("1", "2")):
            name = source if source[0] == rack else destination
            geometry = self.geometry["racks"][box]
            self.poses[rack] = vision.rigid(flange) @ self.hand @ transform
            slots = self.slots[rack] = np.array([geometry["slots_m"][n] for n in vision.wrist.NAMES])
            uv = vision._project(slots + [0., 0., geometry["tube_mouth_height_m"]], transform, self.camera)
            pitch = vision.cKDTree(uv).query(uv, k=2)[0][:, 1]
            _, records = vision.estimate_occupancy(bgr, vision.wrist.NAMES, uv, pitch)
            states = inventory[rack] = {
                r["slot"]: None if r["review_reasons"] else r["occupied"] for r in records
            }
            self.present[rack] = np.array([states[n] is True for n in vision.wrist.NAMES])
            if not self.inventory_only:
                i = vision.wrist.NAMES.index(name[1:])
                p = uv[i] if name == source else vision._project(slots, transform, self.camera)[i]
                targets[name] = dict(pixel_uv=p, occupied=states[name[1:]])

        # Publish the full frame even if the requested pair fails the later checks.
        self.inventory = inventory
        atomic_json(out / "inventory.json", inventory)
        if self.inventory_only:
            if self.station:
                self.side_fields = vision.side_fields(side)
            vision.save_rgb(out / "survey_wrist.png", image)
            vision.save_rgb(out / "survey_side.png", side)
            return dict(refinement=fit)

        initial = vision.side_marks(side, self.pair)
        signal = vision.destination_signal(side, initial)
        require(not signal["destination_rim_direct"], f"D415 saw a rim at the destination {self.pair[1]}，请核实目标孔为空")
        self.marks = confirm_rim(side, initial, out)

        overlay = image.copy()
        for name, record in targets.items():
            occupied = name == source
            require(record["occupied"] is occupied,
                    f"腕部相机未确认 {name} {'有管' if occupied else '为空'}，停止抓取")
            p = record["pixel_uv"]
            pos = tuple(np.rint(p).astype(int))
            col = rgb.PICK if occupied else rgb.PLACE
            cv2.drawMarker(overlay, pos, col, cv2.MARKER_CROSS if occupied else cv2.MARKER_DIAMOND, 17, 2)
            cv2.putText(overlay, name, (pos[0]+10, pos[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .6, col, 2)
        vision.save_rgb(out / "survey_wrist.png", overlay)
        vision.save_rgb(out / "survey_side.png", self.marks.mark(side, True))
        return dict(wrist=targets, refinement=fit, side=dict(self.marks.record(), **signal,
                    rim_refined=not initial.direct_rim))
