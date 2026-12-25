"""Piper-X analytical IK for all Cartesian goals and checked MoveJ paths."""

from functools import lru_cache
from importlib.metadata import version
import time
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from ..diagnostics import TaskError
from ..geometry import euler_xyz, finite_vector, from_pose, pose_distance, vertical_tilt_rad


@lru_cache(maxsize=1)
def piper_x_model():
    """Embed SDK modified-DH zero offsets in EAIK's joint-frame model."""
    try:
        from eaik.IK_Homogeneous import HomogeneousRobot
        from pyAgxArm.utiles.mdh_kinematics import get_mdh
    except ImportError as error:
        raise TaskError("motion", "eaik_dependency_missing",
                        "Motion requires EAIK==1.2.2 and pyAgxArm; no numerical IK fallback") from error
    # DhRobot accepts STANDARD DH. The SDK uses MODIFIED DH, so use zero
    # joint frames instead. This also preserves SDK joint directions/offsets.
    transform = np.eye(4)
    frames = []
    mdh = get_mdh("piper_x")
    for d, a, alpha, offset in mdh:
        c, s = np.cos(alpha), np.sin(alpha)
        ct, st = np.cos(offset), np.sin(offset)
        fixed = np.array([[1., 0., 0., a], [0., c, -s, 0.],
                          [0., s, c, 0.], [0., 0., 0., 1.]])
        joint = np.array([[ct, -st, 0., 0.], [st, ct, 0., 0.],
                          [0., 0., 1., d], [0., 0., 0., 1.]])
        transform = transform @ fixed @ joint
        frames.append(transform.copy())
    model = HomogeneousRobot(np.stack([*frames, transform.copy()]))
    model.sdk_mdh = mdh
    if not model.hasKnownDecomposition():
        raise TaskError("motion", "eaik_model_unsupported", "EAIK cannot decompose this Piper-X model")
    return model


@lru_cache(maxsize=1)
def piper_x_flange_fk():
    """Build independent modified-DH FK with stable orientation at pitch ±90°."""
    from pyAgxArm.utiles.mdh_kinematics import get_mdh

    fixed = []
    for d, a, alpha, offset in get_mdh("piper_x"):
        twist = Rotation.from_rotvec([alpha, 0.0, 0.0])
        translation = np.array([a, 0.0, 0.0]) + twist.apply([0.0, 0.0, d])
        fixed.append((translation, twist, offset))

    def flange_fk(joints):
        xyz = np.zeros(3)
        orientation = Rotation.identity()
        for angle, (translation, twist, offset) in zip(joints, fixed):
            xyz += orientation.apply(translation)
            orientation = orientation * twist * Rotation.from_rotvec([0.0, 0.0, angle + offset])
        return [*xyz.tolist(), *euler_xyz(orientation)]

    return flange_fk


def nearest_equivalent(joints: np.ndarray, seed: np.ndarray, limits: np.ndarray):
    """Choose legal 2*pi equivalents closest to the actual joint positions."""
    lower = np.ceil((limits[:, 0] - joints) / (2 * np.pi))
    upper = np.floor((limits[:, 1] - joints) / (2 * np.pi))
    if np.any(lower > upper):
        return None
    turns = np.clip(np.rint((seed - joints) / (2 * np.pi)), lower, upper)
    return joints + 2 * np.pi * turns


def preflight() -> dict:
    """Load the analytical backend before opening cameras or robot devices."""
    model = piper_x_model()
    result = {"backend": "eaik_movej", "eaik_version": version("EAIK"),
              "family": model.getKinematicFamily(), "model_mdh": model.sdk_mdh}
    return result


class EaikIK:
    """Select a nearby exact solution; never use TRF or approximate LS IK."""

    def __init__(self, config, forward_kinematics: Callable):
        self.config, self.fk = config, forward_kinematics
        self.model = piper_x_model()
        self.limits = np.asarray(config["arm"]["joint_limits_rad"], float)
        self.last_diagnostics = {}

    def solve(self, goal, seeds, *, continuity_seed=None, select_best=False):
        """Select the closest legal exact solution without numerical retries."""
        started = time.perf_counter()
        if not seeds:
            raise ValueError("At least one actual/reference joint seed is required")
        seed = finite_vector(seeds[0] if continuity_seed is None else continuity_seed, 6, "IK seed")
        goal = finite_vector(goal, 6, "flange target")
        cfg = self.config["transport"]
        if np.any(seed < self.limits[:, 0]) or np.any(seed > self.limits[:, 1]):
            raise TaskError("motion", "joint_limit", "Actual servo joints are outside configured limits")
        sdk_start = from_pose(self.fk(seed))
        model_error = pose_distance(self.model.fwdKin(seed), sdk_start)
        if (model_error[0] > cfg["ik_position_tolerance_m"]
                or model_error[1] > cfg["ik_orientation_tolerance_rad"]):
            raise TaskError("motion", "eaik_model_mismatch", "EAIK and SDK flange models disagree",
                            position_error_m=model_error[0], orientation_error_rad=model_error[1])
        desired = from_pose(goal)
        result = self.model.IK(desired)
        candidates = []
        for q, approximate in zip(result.Q, result.is_LS):
            q = np.asarray(q, float)
            if approximate or q.shape != (6,) or not np.isfinite(q).all():
                continue
            q = nearest_equivalent(q, seed, self.limits)
            if q is None:
                continue
            error = pose_distance(from_pose(self.fk(q)), desired)
            if (error[0] <= cfg["ik_position_tolerance_m"]
                    and error[1] <= cfg["ik_orientation_tolerance_rad"]):
                candidates.append((float(np.linalg.norm(q - seed)), q, error))
        if not candidates:
            raise TaskError("motion", "eaik_no_solution", "No legal exact EAIK solution; no TRF fallback",
                            candidates=len(result.Q), family=self.model.getKinematicFamily())
        _, target, error = min(candidates, key=lambda item: item[0])
        delta = float(np.max(np.abs(target - seed)))
        # Retain the existing MultiSeedIK.path continuity bound.
        if continuity_seed is not None and delta > .35:
            raise TaskError("motion", "eaik_branch_jump", "EAIK path changes joint branch",
                            maximum_joint_delta_rad=delta)
        solved_s = time.perf_counter() - started
        self.last_diagnostics = {
            "backend": "eaik_movej", "eaik_version": version("EAIK"),
            "model": "pyAgxArm:piper_x:modified_dh", "model_mdh": self.model.sdk_mdh,
            "family": self.model.getKinematicFamily(), "candidate_count": len(result.Q),
            "legal_exact_candidates": len(candidates), "joint_start_rad": seed,
            "joint_target_rad": target, "flange_target_m_rad": goal,
            "position_residual_m": error[0], "orientation_residual_rad": error[1],
            "maximum_joint_delta_rad": delta, "ik_elapsed_s": solved_s,
        }
        return target

    def path(self, start, goal, seed, *, step_m=None, extra_seeds=()):
        """Keep the plan schema, solving only the phase endpoint for one MoveJ."""
        q = finite_vector(seed, 6, "path seed")
        goal = finite_vector(goal, 6, "phase endpoint")
        return [goal], [self.solve(goal, [q])]

    def check_vertical_movej(self, seed, target) -> dict:
        """Inspect nominal joint interpolation; samples never become motion commands."""
        seed = finite_vector(seed, 6, "vertical start joints")
        target = finite_vector(target, 6, "vertical target joints")
        count = max(2, int(np.ceil(np.max(np.abs(target - seed)) / .05)))
        maximum = max(vertical_tilt_rad(self.fk(seed + f * (target - seed)))
                      for f in np.linspace(0., 1., count + 1))
        tolerance = self.config["arm"]["motion_orientation_tolerance_rad"]
        if maximum > tolerance:
            raise TaskError("motion", "movej_not_vertical",
                            "Nominal MoveJ tilts the tool; no descent command sent",
                            maximum_tilt_rad=maximum, tolerance_rad=tolerance)
        return {"maximum_nominal_tilt_rad": maximum, "tolerance_rad": tolerance,
                "inspection_samples": count + 1, "intermediate_commands": 0}


class EaikServoIK(EaikIK):
    """Check a local MoveJ before sending a nonblocking image-servo command."""

    def prepare(self, current, goal, *, xy_height_tolerance_m: float | None = None) -> dict:
        started = time.perf_counter()
        seed = finite_vector(current.joint_rad, 6, "actual servo joints")
        start = finite_vector(current.tcp_pose, 6, "actual servo flange")
        goal = finite_vector(goal, 6, "servo flange target")
        start_transform, desired = from_pose(start), from_pose(goal)
        if xy_height_tolerance_m is not None:
            if not np.isfinite(xy_height_tolerance_m) or xy_height_tolerance_m <= 0:
                raise ValueError("XY path height tolerance must be positive and finite")
            if (abs(goal[2] - start[2]) > 1e-9
                    or pose_distance(start_transform, desired)[1] > 1e-9):
                raise ValueError("XY MoveJ must preserve the actual starting height and orientation")
        target = self.solve(goal, [seed], continuity_seed=seed)
        delta = self.last_diagnostics["maximum_joint_delta_rad"]
        # Check the actual MoveJ interpolation, not a Cartesian MoveL path.
        # Always include a midpoint, even for a very small joint command.
        samples = max(2, int(np.ceil(delta / .05)))
        rotation = Rotation.from_matrix(start_transform[:3, :3].T @ desired[:3, :3]).as_rotvec()
        max_distance = max_angle = max_height_error = 0.
        for fraction in np.linspace(0., 1., samples + 1):
            q = seed + fraction * (target - seed)
            expected = np.eye(4)
            expected[:3, 3] = start[:3] + fraction * (goal[:3] - start[:3])
            expected[:3, :3] = start_transform[:3, :3] @ Rotation.from_rotvec(fraction * rotation).as_matrix()
            nominal = from_pose(self.fk(q))
            distance, angle = pose_distance(nominal, expected)
            max_distance, max_angle = max(max_distance, distance), max(max_angle, angle)
            if (distance > self.config["arm"]["motion_position_tolerance_m"]
                    or angle > self.config["arm"]["motion_orientation_tolerance_rad"]):
                raise TaskError("motion", "eaik_joint_path_deviation",
                                "Sampled MoveJ path leaves the configured Cartesian pose tolerance",
                                fraction=float(fraction), position_error_m=distance, orientation_error_rad=angle)
            if xy_height_tolerance_m is not None:
                height_error = abs(float(nominal[2, 3]) - start[2])
                max_height_error = max(max_height_error, height_error)
                if height_error > xy_height_tolerance_m:
                    raise TaskError("motion", "eaik_xy_height_deviation",
                                    "Sampled XY MoveJ leaves the suspended height plane; no command sent",
                                    fraction=float(fraction), height_error_m=height_error,
                                    height_tolerance_m=xy_height_tolerance_m)
        self.last_diagnostics.update({
            "joint_path_samples": samples + 1,
            "maximum_path_position_deviation_m": max_distance,
            "maximum_path_orientation_deviation_rad": max_angle,
            "prepare_elapsed_s": time.perf_counter() - started,
        })
        if xy_height_tolerance_m is not None:
            self.last_diagnostics.update(xy_plane_z_m=float(start[2]),
                                         xy_height_tolerance_m=float(xy_height_tolerance_m),
                                         maximum_path_height_deviation_m=max_height_error)
        return self.last_diagnostics
