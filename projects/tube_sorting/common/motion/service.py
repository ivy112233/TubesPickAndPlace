"""Phase endpoint EAIK+MoveJ execution and retained legacy IK utilities."""

import json
from pathlib import Path

import numpy as np

from tube_sorting.common.kinematics.kinematics import solve_inverse_kinematics, numerical_jacobian_condition, rotation_error_rad
from tube_sorting.common.kinematics.eaik_servo import EaikIK
from ..recording.storage import fingerprint, locked_json, json_value
from ..workflow.errors import TaskError
from ..workflow.types import finite_vector, slot_indices


def linear_samples(start, target, step_m):
    start = finite_vector(start, 6, "start")
    target = finite_vector(target, 6, "target")
    angle = (target[3:] - start[3:] + np.pi) % (2*np.pi) - np.pi
    n = max(1, int(np.ceil(np.linalg.norm(target[:3]-start[:3])/step_m)),
            int(np.ceil(np.linalg.norm(angle)/.05)))
    for f in np.linspace(1/n, 1, n):
        yield np.r_[start[:3] + f*(target[:3]-start[:3]), start[3:] + f*angle]


class MultiSeedIK:
    def __init__(self, fk, limits, config):
        self.fk = fk
        self.limits = np.asarray(limits, dtype=float)
        self.config = config
        self.last_diagnostics = []

    def solve(self, target, seeds, *, continuity_seed=None, select_best=False):
        target = finite_vector(target, 6, "IK target")
        self.last_diagnostics = []
        seeds = [finite_vector(seed, 6, "IK seed") for seed in seeds]
        if not seeds:
            raise ValueError("At least one IK seed is required")
        candidates = list(seeds)
        for sign in [-1, 1]:
            for axis in [1, 2, 3]:
                q = seeds[0].copy()
                q[axis] += sign * .15
                candidates.append(q)
        seen = set()
        solutions = []
        for seed in candidates[:self.config["max_seeds"]]:
            seed = np.clip(seed, self.limits[:, 0]+1e-6, self.limits[:, 1]-1e-6)
            key = tuple(np.round(seed, 6))
            if key in seen:
                continue
            seen.add(key)
            try:
                q = solve_inverse_kinematics(
                    target, seed, self.fk, self.limits,
                    characteristic_length_m=self.config["ik_characteristic_length_m"],
                    position_tolerance_m=self.config["ik_position_tolerance_m"],
                    orientation_tolerance_rad=self.config["ik_orientation_tolerance_rad"],
                )
                condition = numerical_jacobian_condition(
                    q, self.fk,
                    characteristic_length_m=self.config["ik_characteristic_length_m"],
                )
                if not np.isfinite(condition) or condition > self.config["ik_condition_max"]:
                    raise ValueError(f"Jacobian condition {condition:.3f} exceeds configured bound")
                reference = seeds[0] if continuity_seed is None else continuity_seed
                delta = float(np.max(np.abs(q-reference)))
                if continuity_seed is not None and delta > .35:
                    raise ValueError(f"IK branch discontinuity: maximum joint step {delta:.4f} rad")
                margin = float(np.min(np.minimum(q-self.limits[:, 0], self.limits[:, 1]-q)))
                cost = float(np.linalg.norm(q-reference)) + .001/(margin+.001) + .001*condition
                self.last_diagnostics.append({"seed": seed.tolist(), "solution": q.tolist(), "condition": condition})
                if not select_best:
                    return q
                solutions.append((cost, q))
            except (RuntimeError, ValueError) as error:
                self.last_diagnostics.append({"seed": seed.tolist(), "error": str(error)})
        if solutions:
            return min(solutions, key=lambda pair: pair[0])[1]
        raise TaskError("motion", "ik_no_solution", "No acceptable IK solution found; this does not prove geometric unreachability", target=target.tolist(), attempts=self.last_diagnostics)

    def path(self, start, target, seed, *, step_m=None, extra_seeds=()):
        poses, joints = [], []
        q = finite_vector(seed, 6, "path seed")
        for pose in linear_samples(start, target, step_m or self.config["path_step_m"]):
            following = self.solve(pose, [q, *extra_seeds], continuity_seed=q)
            poses.append(pose)
            joints.append(following)
            q = following
        return poses, joints


class RouteStore:
    def __init__(self, path):
        self.path = Path(path)

    @staticmethod
    def key(record, profile, *, backend, config_hash):
        return fingerprint({"record": record, "profile": profile, "config_hash": config_hash, "backend": backend})

    def save(self, record, profile, segments, *, backend, config_hash):
        key = self.key(record, profile, backend=backend, config_hash=config_hash)
        route = {"route_id": key, "record_id": record["record_id"], "profile": profile,
                 "box_id":record.get("box_id"), "slot_id":record.get("slot_id"),
                 "backend": backend, "config_hash": config_hash, "segments": segments}
        with locked_json(self.path, {"schema_version": 4, "routes": {}}) as data:
            data["routes"][key] = json_value(route)
        return json_value(route)

    def get(self, record, profile, *, backend, config_hash):
        key = self.key(record, profile, backend=backend, config_hash=config_hash)
        data = json.loads(self.path.read_text()) if self.path.exists() else {"routes": {}}
        if key not in data["routes"]:
            raise TaskError("motion", "route_missing", "Prepare a route for this slot/tool/configuration", record_id=record["record_id"])
        return data["routes"][key]

    def availability(self, records, profile, *, backend, config_hash):
        """List latest taught slots against this exact tool and motion profile."""
        rows = []
        routes = json.loads(self.path.read_text())["routes"] if self.path.exists() else {}
        for history in records["records"].values():
            current = [r for r in history if r["backend"] == backend]
            if not current:
                continue
            record = current[-1]
            row = {"box_id":record["box_id"], "slot_id":record["slot_id"],
                   "record_id":record["record_id"], "ready":False}
            key = self.key(record, profile, backend=backend, config_hash=config_hash)
            if key in routes:
                route = routes[key]
                row.update(ready=True, route_id=route["route_id"], segments=len(route["segments"]))
            else:
                row["reason"] = "route_missing"
            rows.append(row)
        return rows


class Transport:
    def __init__(self, hardware, config, context=None):
        self.hardware, self.config, self.context = hardware, config, context
        if hardware.backend == "simulation":
            from ..hardware.simulation import SimulatedIK
            self.ik = SimulatedIK(hardware, config)
        else:
            self.ik = EaikIK(config, hardware.fk)

    def slot_pose(self, box, slot):
        row, col = slot_indices(slot)
        corners = self.config["rack_teaching"]["boxes"][str(box)]["corners"]
        r, c = row/9, col/9
        a, b, d, e = (np.asarray(corners[k]["tcp_pose"]) for k in ["A1", "A10", "K1", "K10"])
        xyz = (1-r)*((1-c)*a[:3]+c*b[:3])+r*((1-c)*d[:3]+c*e[:3])
        return np.r_[xyz, a[3:]]

    def _record(self, command, target, snapshot):
        if self.context:
            self.context.recorder.telemetry(self.context.phase, command, target, snapshot)

    def move_linear(self, target, speed_percent, *, step_m=None, tolerance_m=None):
        """Legacy method name: execute only the endpoint with EAIK+MoveJ."""
        if self.context:
            self.context.check_cancelled()
        before = self.hardware.snapshot()
        tcp, joints = self.ik.path(before.tcp_pose, target, before.joint_rad, step_m=step_m)
        return self.execute_prepared({"start_tcp": before.tcp_pose, "tcp_path": tcp, "joint_path": joints},
                                     speed_percent, tolerance_m=tolerance_m)

    def plan_approach(self, current, target, *, extra_seeds=()):
        """Compute the entire approach before any command, using bounded heights.

        Above the configured clearance plane it is legal to descend vertically
        from the survey pose before translating. Staying at survey Z everywhere
        can make otherwise reachable far slots fail.
        """
        target = finite_vector(target, 6, "approach target")
        cfg = self.config["transport"]
        baseline = cfg["clearance_z_m"]
        heights = list(dict.fromkeys([baseline,
                                     max(baseline, current.tcp_pose[2], target[2]),
                                     baseline+cfg["transit_above_m"]]))
        waypoints = [finite_vector(p, 6, "high waypoint") for p in cfg.get("high_waypoints_tcp", [])]
        if any(p[2] < baseline for p in waypoints):
            raise ValueError("Transport waypoints must stay above the configured clearance plane")
        failures = []
        for height in heights:
            for via in ([[], waypoints] if waypoints else [[]]):
                lifted = current.tcp_pose.copy(); lifted[2] = height
                high = target.copy(); high[2] = height
                last, q = current.tcp_pose, current.joint_rad
                segments = []
                try:
                    for index, end in enumerate([lifted, *via, high, target]):
                        if self.context:
                            self.context.check_cancelled()
                        tcp, joints = self.ik.path(last, end, q, extra_seeds=extra_seeds)
                        segments.append({"start_tcp": last, "tcp_path": tcp, "joint_path": joints})
                        last, q = end, joints[-1]
                    return segments
                except TaskError as error:
                    if error.category != "motion":
                        raise
                    failures.append({"height_m": height, "via_waypoints": bool(via),
                                     "segment": index, "cause": error.details})
        raise TaskError("motion", "approach_route_unavailable", "No continuous approach found at configured heights", attempts=failures)

    def approach(self, target, *, extra_seeds=(), speed_percent=None):
        """Execute a planned high route; never jump straight to a low slot q."""
        current = self.hardware.snapshot()
        segments = self.plan_approach(current, target, extra_seeds=extra_seeds)
        if self.context:
            self.context.recorder.event("approach_path", segments=segments)
        for i, segment in enumerate(segments):
            speed = speed_percent or self.config["transport"]["approach_speed_percent" if i == len(segments)-1 else "speed_percent"]
            self.execute_prepared(segment, speed, timeout_s=self.config["arm"]["joint_timeout_s"])

    def execute_vertical(self, target_z, speed_percent, step_m):
        before = self.hardware.snapshot()
        target = before.tcp_pose.copy()
        target[2] = target_z
        return self.move_linear(target, speed_percent)

    def execute_prepared(self, segment, speed_percent, *, timeout_s=None, tolerance_m=None,
                         progress_callback=None):
        """Send one endpoint command; designated vertical descents use MoveL."""
        if self.context:
            self.context.check_cancelled()
        target = finite_vector(segment["tcp_path"][-1], 6, "prepared endpoint")
        timeout = timeout_s or self.config["arm"]["motion_timeout_s"]
        if self.context:
            timeout = self.context.command_timeout(timeout)
        options = {"keep_vertical": True} if segment.get("keep_vertical") else {}
        if progress_callback is not None:
            options["progress_callback"] = progress_callback
        if segment.get("keep_vertical"):
            from tube_sorting.common.kinematics.kinematics import vertical_pose
            target = vertical_pose(target)
        linear = segment.get("motion") == "movel"
        result = self.hardware.move_tcp(target, speed_percent, linear=linear,
                                        tolerance_m=tolerance_m, timeout_s=timeout, **options)
        self._record("movel" if linear else "movej", target, result)
        return result
