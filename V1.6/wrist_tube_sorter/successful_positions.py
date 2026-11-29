"""Verified position history and bounded XY priors for coarse rack targets."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .adaptive_learning import model_path
from .perception import ROW_LABELS
from .kinematics import rotation_error_rad


def position_contract(config, phase, box_id, height_m, rpy):
    """Invalidate position priors when the camera, rack or pose contract changes."""
    side = config.get("side_camera", {})
    camera = config.get("camera", {})
    grasp = config.get("grasp", {})
    geometry = side.get("servo", {}).get("entry_geometry", {})
    reference_path = geometry.get("reference_path")
    reference_digest = None
    if reference_path and model_path(reference_path).exists():
        reference_digest = sha256(model_path(reference_path).read_bytes()).hexdigest()
    return {
        "geometry_version": 2,
        "phase": phase,
        "box": int(box_id),
        "height_m": round(float(height_m), 4),
        "rpy": np.round(rpy, 4).tolist(),
        "camera": {k: camera.get(k) for k in (
            "serial", "width", "height", "fps", "auto_exposure", "exposure", "gain",
        )},
        "side_camera": {k: side.get(k) for k in (
            "serial", "width", "height", "fps", "grid_centers_px",
            "auto_exposure", "exposure", "gain",
        )},
        "rack": config.get("rack_teaching", {}).get("boxes", {}).get(str(box_id)),
        "observation": config.get("survey_seed"),
        "teach": grasp.get("teach_by_showing"),
        "entry_projection": side.get("servo", {}).get("entry_projection"),
        "entry_geometry": geometry,
        "entry_reference_sha256": reference_digest,
        "entry_verification_required": phase == "place"
        and bool(grasp.get("_position_side_place_servo", False))
        and bool(side.get("servo", {}).get("entry_projection", {}).get("enabled", False)),
        "arm": {k: config.get("arm", {}).get(k) for k in (
            "model", "firmware", "payload", "joint_limits_rad",
        )},
        "grasp_geometry": {k: grasp.get(k) for k in (
            "grip_width_m", "approach_gripper_width_m", "place_fixed_rpy_rad",
        )},
        "effective_gripper": grasp.get("_position_gripper_geometry"),
        "servo_height_m": grasp.get("_position_servo_z_m") if phase == "place" else None,
        "grasp_setpoint": {
            k: grasp.get("approach_servo", {}).get(k) for k in (
                "fixed_gripper_center_px", "fixed_gripper_center_image_size_px",
                "setpoint_px", "center_bias_px",
            )
        } if phase == "grasp" else None,
    }


class SuccessfulPositionMemory:
    """Persist actual feedback after verified success; learn bounded XY only."""

    def __init__(self, path, settings=None):
        self.path = Path(path)
        self.settings = dict(settings or {})
        self.minimum_samples = int(self.settings.get("minimum_samples", 3))
        self.maximum_correction_m = float(self.settings.get("maximum_correction_m", 0.004))
        self.maximum_sample_offset_m = float(
            self.settings.get("maximum_sample_offset_m", 0.012)
        )
        self.maximum_update_m = float(self.settings.get("maximum_update_m", 0.001))
        self.maximum_spread_m = float(self.settings.get("maximum_spread_m", 0.0012))
        self.history_limit = int(self.settings.get("history_per_slot", 30))
        if not (
            2 <= self.minimum_samples <= 20
            and 0 < self.maximum_update_m <= self.maximum_correction_m <= 0.005
            and self.maximum_correction_m <= self.maximum_sample_offset_m <= 0.02
            and 0 < self.maximum_spread_m <= 0.002
            and self.minimum_samples <= self.history_limit <= 100
        ):
            raise ValueError("invalid successful-position learning bounds")

    @staticmethod
    def _key(contract):
        encoded = json.dumps(contract, sort_keys=True, allow_nan=False).encode()
        return sha256(encoded).hexdigest()[:24]

    def _load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("version") == 1:
                if isinstance(data.get("contracts"), dict):
                    # Invalid entries cannot become hardware targets. Keep
                    # the remaining valid banks usable after a partial edit.
                    cleaned = {"version": 1, "contracts": {}}
                    for key, bank in data["contracts"].items():
                        if (not isinstance(bank, dict)
                                or not isinstance(bank.get("contract"), dict)
                                or not isinstance(bank.get("slots"), dict)):
                            continue
                        contract = bank["contract"]
                        try:
                            if key != self._key(contract):
                                continue
                        except (TypeError, ValueError):
                            continue
                        slots = {}
                        for slot, item in bank["slots"].items():
                            if (not self._valid_slot(slot) or not isinstance(item, dict)
                                    or not isinstance(item.get("records"), list)):
                                continue
                            slots[slot] = {
                                "records": self._valid_records(item["records"], contract, slot),
                                "prior_xy_m": self._prior(item).tolist(),
                            }
                        cleaned["contracts"][key] = {"contract": contract, "slots": slots}
                    return cleaned
        except (OSError, ValueError, TypeError):
            pass
        return {"version": 1, "contracts": {}}

    @staticmethod
    def _valid_slot(slot):
        return (
            isinstance(slot, str) and len(slot) >= 2
            and slot[0] in ROW_LABELS and slot[1:].isdigit()
            and 1 <= int(slot[1:]) <= 10 and slot == f"{slot[0]}{int(slot[1:])}"
        )

    @staticmethod
    def _gates(phase):
        if phase == "grasp":
            return ("target_identity_verified", "contact_verified", "lift_verified")
        if phase == "place":
            return (
                "destination_was_empty", "release_verified",
                "destination_occupied_verified",
            )
        return ()

    def _valid_records(self, records, contract, slot):
        valid, seen = [], set()
        gates = self._gates(contract.get("phase"))
        if contract.get("entry_verification_required"):
            gates += ("entry_descent_verified",)
        if not gates:
            return valid
        for record in records:
            if not isinstance(record, dict) or record.get("slot") != slot:
                continue
            evidence = record.get("evidence")
            run_id = record.get("run_id")
            if (not isinstance(evidence, dict) or not isinstance(run_id, str)
                    or not run_id or run_id in seen
                    or not all(evidence.get(g) is True for g in gates)):
                continue
            try:
                # A corrupt diagnostic field in another slot must not poison
                # every future atomic save, even when its TCP itself is valid.
                json.dumps(record, allow_nan=False)
                offset = np.asarray(record.get("offset_xy_m"), dtype=float)
                tcp = np.asarray(record.get("tcp_pose"), dtype=float)
                nominal = np.asarray(record.get("nominal_xy_m"), dtype=float)
                joints = np.asarray(record.get("joint_rad"), dtype=float)
                if (offset.shape != (2,) or tcp.shape != (6,)
                        or nominal.shape != (2,) or joints.shape != (6,)
                        or not all(np.isfinite(v).all() for v in (
                            offset, tcp, nominal, joints,
                        ))
                        or np.linalg.norm(offset) > self.maximum_sample_offset_m
                        or not np.allclose(offset, tcp[:2] - nominal, atol=1e-8)
                        or abs(tcp[2] - float(contract["height_m"])) > 0.002
                        or rotation_error_rad(tcp[3:], contract["rpy"]) > 0.02):
                    continue
            except (ValueError, TypeError, KeyError):
                continue
            seen.add(run_id)
            valid.append(record)
        return valid[-self.history_limit:]

    def _prior(self, item):
        try:
            value = np.asarray(item.get("prior_xy_m", [0, 0]), dtype=float)
            if (value.shape == (2,) and np.isfinite(value).all()
                    and np.linalg.norm(value) <= self.maximum_correction_m + 1e-9):
                return value
        except (ValueError, TypeError):
            pass
        return np.zeros(2)

    def _estimate(self, records):
        if len(records) < self.minimum_samples:
            return None
        values = np.asarray([item["offset_xy_m"] for item in records], dtype=float)
        median = np.median(values, axis=0)
        if not np.isfinite(values).all():
            return None
        inliers = np.linalg.norm(values - median, axis=1) <= self.maximum_spread_m
        if inliers.sum() < self.minimum_samples or inliers.mean() < 0.75:
            return None
        estimate = np.median(values[inliers], axis=0)
        norm = float(np.linalg.norm(estimate))
        if norm > self.maximum_correction_m:
            estimate *= self.maximum_correction_m / norm
        return estimate

    def record(self, contract, slot, nominal_xy, tcp_pose, joint_rad, run_id, evidence):
        """Record one independent success and cautiously update its slot prior."""
        gates = self._gates(contract.get("phase"))
        if contract.get("entry_verification_required"):
            gates += ("entry_descent_verified",)
        if not gates or not all(evidence.get(gate) is True for gate in gates):
            return False
        if not self._valid_slot(slot):
            raise ValueError("invalid successful-position slot")
        row, column = slot[0], int(slot[1:])
        tcp = np.asarray(tcp_pose, dtype=float)
        joints = np.asarray(joint_rad, dtype=float)
        nominal = np.asarray(nominal_xy, dtype=float)
        if tcp.shape != (6,) or joints.shape != (6,) or nominal.shape != (2,):
            return False
        if not all(np.isfinite(value).all() for value in (tcp, joints, nominal)):
            return False
        offset = tcp[:2] - nominal
        if np.linalg.norm(offset) > self.maximum_sample_offset_m:
            return False
        # A stale or unrelated height must never label a coarse XY target.
        if (abs(tcp[2] - float(contract["height_m"])) > 0.002
                or rotation_error_rad(tcp[3:], contract["rpy"]) > 0.02
                or not str(run_id)):
            return False
        record = {
            "slot": slot, "row": row, "column": column, "run_id": str(run_id),
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "nominal_xy_m": nominal.tolist(), "offset_xy_m": offset.tolist(),
            "tcp_pose": tcp.tolist(), "joint_rad": joints.tolist(),
            "evidence": evidence,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self._load()
            bank = data["contracts"].setdefault(self._key(contract), {
                "contract": contract, "slots": {},
            })
            item = bank["slots"].setdefault(slot, {"records": []})
            records = self._valid_records(item["records"], contract, slot)
            item["records"] = records
            if any(old.get("run_id") == str(run_id) for old in records):
                return False
            records.append(record)
            del records[:-self.history_limit]
            estimate = self._estimate(records)
            if estimate is not None:
                previous = self._prior(item)
                delta = estimate - previous
                norm = float(np.linalg.norm(delta))
                if norm > self.maximum_update_m:
                    delta *= self.maximum_update_m / norm
                item["prior_xy_m"] = (previous + delta).tolist()
                item["accepted_samples"] = len(records)
            fd, temporary = tempfile.mkstemp(prefix=".success_positions_", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(data, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                os.replace(temporary, self.path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return True

    def correction(self, contract, slot, row_axis, column_axis):
        """Use a slot prior or supported row/column components for an unseen slot."""
        bank = self._load()["contracts"].get(self._key(contract), {})
        items = bank.get("slots", {})
        item = items.get(slot, {})
        if self._estimate(self._valid_records(
            item.get("records", []), contract, slot,
        )) is not None:
            prior = self._prior(item)
            source = "slot"
        else:
            prior = np.zeros(2)
            source = "row-column"
            axes = np.asarray([row_axis, column_axis], dtype=float)
            if axes.shape != (2, 2) or not np.isfinite(axes).all():
                return prior, "unavailable"
            norms = np.linalg.norm(axes, axis=1)
            if np.any(norms < 1e-9):
                return prior, "unavailable"
            basis = (axes / norms[:, None]).T
            if np.linalg.cond(basis) > 5:
                return prior, "unavailable"
            for index in (0, 1):
                values = []
                for name, value in items.items():
                    if not (name[0] == slot[0] if index == 0 else name[1:] == slot[1:]):
                        continue
                    if self._estimate(self._valid_records(
                        value["records"], contract, name,
                    )) is not None:
                        values.append(np.linalg.solve(basis, self._prior(value))[index])
                # Share only after each of two distinct slots has enough
                # independent successes. Orthogonal-axis variation is ignored.
                if len(values) < 2:
                    continue
                median = float(np.median(values))
                inliers = np.abs(np.asarray(values) - median) <= self.maximum_spread_m
                if inliers.sum() >= 2 and inliers.mean() >= 0.75:
                    prior += float(np.median(np.asarray(values)[inliers])) * basis[:, index]
        if prior.shape != (2,) or not np.isfinite(prior).all():
            return np.zeros(2), "unavailable"
        norm = float(np.linalg.norm(prior))
        if norm > self.maximum_correction_m:
            prior *= self.maximum_correction_m / norm
        return prior, source


def position_memory_from_config(config):
    settings = config.get("learning", {}).get("successful_positions", {})
    if not settings.get("enabled", False):
        return None
    return SuccessfulPositionMemory(model_path(settings.get(
        "model_path", "learning_models/successful_positions.json"
    )), settings)
