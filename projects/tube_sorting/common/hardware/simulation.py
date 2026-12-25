"""Explicit nonphysical backend; never imports CAN or RealSense SDKs."""

import time
import threading

import numpy as np

from ..workflow.errors import ExecutionCancelled
from ..workflow.types import RobotSnapshot, finite_vector
from tube_sorting.common.kinematics.eaik_servo import EaikIK
from ..workflow.errors import TaskError


class SimulatedIK(EaikIK):
    """Exact inverse of the deliberately affine simulator, without robot SDK IO."""

    def __init__(self, hardware, config):
        self.hardware, self.config, self.fk = hardware, config, hardware.fk
        self.limits = np.asarray(config["arm"]["joint_limits_rad"])
        self.last_diagnostics = {}

    def solve(self, goal, seeds, *, continuity_seed=None, select_best=False):
        p = finite_vector(goal, 6, "simulated goal")
        roll = (p[3] - np.pi + np.pi) % (2*np.pi) - np.pi
        q = np.array([(p[0]-.3)/.1, (.2-p[1])/.12, (p[2]-.5)/.12, roll, p[4], p[5]])
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            raise TaskError("motion", "simulation_no_solution", "Simulated goal exceeds joint limits")
        return q


class SimulatedHardware:
    backend = "simulation"

    def __init__(self, config, cancel=None):
        self.config = config
        self.cancel = cancel or threading.Event()
        self.joints = np.array([.4, 1., -1.8, 0., 0., -np.pi/2])
        self.width = .03
        self.commands = []
        self.connected = False
        self.fail_at = None

    def connect(self):
        self.connected = True

    def close(self):
        self.connected = False

    def fk(self, joints):
        q = finite_vector(joints, 6, "joints")
        return np.array([.3 + .1*q[0], .2 - .12*q[1], .5 + .12*q[2],
                         np.pi + q[3], q[4], q[5]])

    def snapshot(self):
        return RobotSnapshot(self.joints.copy(), self.fk(self.joints), self.width,
                             time.monotonic(), {"simulation": len(self.commands)}, 0.)

    def _command(self, kind, target, **kwargs):
        if self.cancel.is_set():
            raise ExecutionCancelled()
        if not self.connected:
            raise RuntimeError("Simulation backend is not connected")
        if self.fail_at is not None and len(self.commands) == self.fail_at:
            raise RuntimeError("Injected simulation command failure")
        self.commands.append({"kind": kind, "target": list(target) if isinstance(target, np.ndarray) else target, **kwargs})

    def move_joint(self, joints, speed_percent):
        q = finite_vector(joints, 6, "joints")
        limits = np.array(self.config["arm"]["joint_limits_rad"])
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError("Joint command is outside configured limits")
        self._command("joint", q, speed=speed_percent)
        self.joints = q
        return self.snapshot()

    def move_tcp(self, target, speed_percent, *, linear=False, tolerance_m=None, timeout_s=None,
                 keep_vertical=False):
        pose = finite_vector(target, 6, "TCP")
        roll_delta = (pose[3] - np.pi + np.pi) % (2*np.pi) - np.pi
        q = np.array([(pose[0]-.3)/.1, (.2-pose[1])/.12, (pose[2]-.5)/.12,
                      roll_delta, pose[4], pose[5]])
        limits = np.array(self.config["arm"]["joint_limits_rad"])
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError("Simulated TCP is outside joint limits")
        self._command("tcp", pose, speed=speed_percent, linear=linear)
        self.joints = q
        return self.snapshot()

    def move_gripper(self, width_m, force_n, *, tolerance_m=.004, grasp=False, timeout_s=10.):
        if not np.isfinite(width_m) or not 0 <= width_m <= .07:
            raise ValueError("Gripper command outside [0, .07] m")
        self._command("gripper", float(width_m), force_n=force_n, grasp=grasp)
        self.width = float(width_m)
        return self.snapshot()

    def hold(self):
        """Record a hold without moving toward a recovery pose."""
        self.commands.append({"kind": "hold", "target": self.joints.tolist()})
