"""Six-DOF PiPER-X gravity and compliant hold. SI units. No I/O to hardware."""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from math import cos, sin
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
URDF = ROOT / "piper_x.urdf"
G = 9.80665
# These are research starting values, not factory limits. Joint 6 follows the narrower URDF.
TAU_MAX = np.array([3.0, 14.5, 10.0, 3.5, 2.3, 1.7])
HOLD_KP = np.array([28.0, 47.0, 35.0, 9.0, 7.0, 4.5])
HOLD_KD = np.array([2.9, 4.0, 3.2, 0.70, 0.48, 0.28])
DRAG_KD = np.array([0.68, 1.1, 0.8, 0.18, 0.14, 0.09]) * 0.68
SPRING_CAP = np.array([0.24, 0.42, 0.32, 0.075, 0.06, 0.035]) * 0.47
TRIGGER = np.deg2rad([1.25, 1.35, 1.35, 1.7, 1.8, 2.0]) * 0.58
MAX_SPEED = np.array([0.65, 0.6, 0.65, 0.88, 0.88, 1.0])
BIAS_MAX = np.array([0.05, 0.33, 0.23, 0.08, 0.06, 0.035])


class Guard(RuntimeError):
    pass


def require(condition, msg):
    if not condition:
        raise Guard(msg)


def vector(x, length=6):
    arr = np.asarray(x, dtype=float)
    require(arr.shape == (length,) and np.all(np.isfinite(arr)), "invalid vector")
    return arr


def rz(a):
    c, s = cos(a), sin(a)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def rot(r, p, y):
    return (
        rz(y)
        @ np.array(((cos(p), 0.0, sin(p)), (0.0, 1.0, 0.0), (-sin(p), 0.0, cos(p))))
        @ np.array(((1.0, 0.0, 0.0), (0.0, cos(r), -sin(r)), (0.0, sin(r), cos(r))))
    )


def xyz(element, key="xyz"):
    return vector(element.get(key, "0 0 0").split(), 3)


def origin(j):
    node = j.find("origin")
    return xyz(node), rot(*xyz(node, "rpy"))


class Model:
    """Compute dU/dq about the URDF joint axes. Gripper and flange counted exactly once."""

    def __init__(
        self, mass_g, factors=(1.0,) * 6, camera_g=0.0, camera_mm=(0.0, 0.0, 0.0), tcp_z_m=0.113
    ):
        require(np.isfinite(mass_g) and 0 <= mass_g <= 280, "accessory mass outside model")
        require(tcp_z_m in (0.113, 0.1325), "unknown station TCP offset")
        self.tcp_z_m = float(tcp_z_m)
        self.mass = mass_g * 0.001
        self.camera_pos = vector(camera_mm, 3) * 0.001
        self.camera_mass = camera_g * 0.001
        require(
            np.isfinite(camera_g) and 0 <= camera_g <= 280 and mass_g + camera_g <= 450,
            "combined accessory mass exceeds model range",
        )
        require(
            np.linalg.norm(self.camera_pos) < 0.22 and (not camera_g or self.camera_pos[0] > 0.005),
            "check wrist mount center in gripper_base (mm, +X up, +Y photo left, +Z tips)",
        )
        self.factor = vector(factors)
        require(np.all(abs(self.factor - 1.0) <= 0.120001), "gravity trim exceeds 12%")
        self.table = np.asarray(
            json.loads((ROOT / "payload.json").read_text(encoding="utf8"))["gap_and_com_mm"]
        )
        require(
            self.table.shape == (21, 4)
            and np.isfinite(self.table).all()
            and np.all(self.table[:, 0] == np.arange(0, 101, 5))
            and abs(self.table[:, 1:]).max() < 160,
            "bad CoM table",
        )
        self.robot = robot = ET.parse(URDF).getroot()
        joints = {j.get("name"): j for j in robot.findall("joint")}
        links = {j.get("name"): j for j in robot.findall("link")}

        def inertial(name):
            i = links[name].find("inertial")
            return float(i.find("mass").get("value")), xyz(i.find("origin"))

        self.chain = []
        limits = []
        masses = []
        for k in range(1, 7):
            j = joints[f"joint{k}"]
            require(np.array_equal(xyz(j.find("axis")), [0, 0, 1]), "unexpected joint axis")
            self.chain.append((*origin(j), *inertial(f"link{k}")))
            masses.append(self.chain[-1][2])
            limits.append([float(j.find("limit").get(a)) for a in ("lower", "upper")])
        self.limits = np.array(limits)
        # Use the same inclusive URDF bounds as the recording exporter.
        self.lo, self.hi = self.limits.T
        self.gpos, self.grot = origin(joints["gripper_base_joint"])
        # Fixed and moving branches are expressed in link6.
        self.tools = []
        for name, jname in [
            ("flange_link", "flange_joint"),
            ("gripper_base", "gripper_base_joint"),
        ]:
            t, R = origin(joints[jname])
            m, p = inertial(name)
            self.tools.append((m, t + R @ p, np.zeros(3)))
        for k, sign in [(1, 1), (2, -1)]:
            j = joints[f"gripper_joint{k}"]
            t, R = origin(j)
            m, p = inertial(f"gripper_link{k}")
            self.tools.append(
                (
                    m,
                    self.gpos + self.grot @ (t + R @ p),
                    self.grot @ R @ xyz(j.find("axis")) * sign * 0.5,
                )
            )
        if self.camera_mass:
            self.tools.append(
                (self.camera_mass, self.gpos + self.grot @ self.camera_pos, np.zeros(3))
            )
        masses[-1] += sum(t[0] for t in self.tools) + self.mass
        self.remaining = np.cumsum(masses[::-1])[::-1, None]

    def com(self, gap_m):
        require(np.isfinite(gap_m) and -0.0005 <= gap_m <= 0.1005, "bad jaw width in m")
        f = np.clip(gap_m * 200.0, 0.0, 20.0)
        i = min(19, int(f))
        return (self.table[i, 1:] * (i + 1 - f) + self.table[i + 1, 1:] * (f - i)) * 0.001

    def gravity(self, q, gap_m, details=False):
        q = vector(q)
        accessory = self.com(gap_m)
        R = np.eye(3)
        t = np.zeros(3)
        axes = np.empty((6, 3))
        anchors = np.empty((6, 3))
        moments = np.empty((6, 3))
        for i, (offset, static, m, com) in enumerate(self.chain):
            t = t + R @ offset
            R = R @ static @ rz(q[i])
            anchors[i] = t
            axes[i] = R[:, 2]
            moments[i] = m * (t + R @ com)
        for m, base, rate in self.tools:
            moments[-1] += m * (t + R @ (base + gap_m * rate))
        moments[-1] += self.mass * (t + R @ (self.gpos + self.grot @ accessory))
        arm = np.cumsum(moments[::-1], axis=0)[::-1] - self.remaining * anchors
        tau = G * (axes[:, 0] * arm[:, 1] - axes[:, 1] * arm[:, 0]) * self.factor
        if details:
            # Each station has its own calibrated flange-to-tool translation.
            return tau, t + R[:, 2] * self.tcp_z_m, G * moments[:, 2].sum()
        return tau

    def tcp(self, q):
        """FK on measured joint coordinates, station-specific TCP used only for FK."""
        R = np.eye(3)
        t = np.zeros(3)
        for qi, (offset, static, *_) in zip(vector(q), self.chain):
            t = t + R @ offset
            R = R @ static @ rz(qi)
        # Fixed-axis roll/pitch/yaw expressed as Rz(yaw) @ Ry(pitch) @ Rx(roll).
        cp = np.hypot(R[0, 0], R[1, 0])
        pitch = np.arctan2(-R[2, 0], cp)
        if cp > 1e-8:
            roll = np.arctan2(R[2, 1], R[2, 2])
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            roll = 0.0
            yaw = np.arctan2(-R[0, 1], R[1, 1])
        return np.array([*(t + R[:, 2] * self.tcp_z_m), roll, pitch, yaw])

    def validate(self, q, gap):
        q = vector(q)
        outside = (q < self.lo) | (q > self.hi)
        if np.any(outside):
            details = "，".join(
                f"J{i + 1} {np.rad2deg(q[i]):.3f}°"
                f"（允许 {np.rad2deg(self.lo[i]):.3f}° 至 {np.rad2deg(self.hi[i]):.3f}°）"
                for i in np.flatnonzero(outside)
            )
            raise Guard(f"关节反馈超出 URDF 范围，{details}")
        tau = self.gravity(q, gap)
        require(np.all(np.abs(tau) < TAU_MAX - BIAS_MAX), "gravity exceeds allowed torque budget")
        return tau


@dataclass(frozen=True)
class Command:
    ref: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    ff: np.ndarray
    mode: str


class Guide:
    """Start latched. In AUTO a deliberate push enables drag, quiet motion captures position.
    The optional lock forbids push-through. No gripper actuation or trajectory replay.
    """

    def __init__(self, model):
        self.model = model
        self.last = None
        self.ref = None
        self.dq = np.zeros(6)
        self.bias = np.zeros(6)
        self.mode = "LOCK"
        self.quiet = self.pushed = self.age = 0.0

    def capture(self, q, mode):
        self.mode = mode
        self.ref = q.copy()
        self.pushed = self.age = self.quiet = 0.0

    def step(self, q, gap, dt, key=""):
        q = vector(q)
        require(0.0005 <= dt <= 0.030, f"control deadline missed: {dt * 1000:.2f} ms")
        grav = self.model.validate(q, gap)
        if self.last is None:
            self.capture(q, "LOCK")
            self.last = q.copy()
        diff = q - self.last
        require(np.max(abs(diff)) <= 0.0262, "feedback step > 1.5 deg")
        self.dq += (1.0 - np.exp(-dt / 0.022)) * (diff / dt - self.dq)
        self.last = q.copy()
        speed = np.max(abs(self.dq))
        require(np.all(abs(self.dq) < MAX_SPEED), "motion too fast")
        if key == "a" and self.mode == "LOCK":
            # Enabling push-to-drag does not redefine the held position.
            self.capture(self.ref, "HOLD")
        elif key in (" ", "g"):
            self.capture(q, {" ": "LOCK", "g": "DRAG"}[key])
        self.age += dt
        if self.mode == "HOLD":
            err = q - self.ref
            # When several joints share a translation, none may exceed both
            # thresholds at once. Require outward motion, not just a bias.
            single = np.any((abs(err) > TRIGGER) & (err * self.dq > 0) & (abs(self.dq) > 0.045))
            direction = err / TRIGGER
            radius = np.linalg.norm(direction)
            shared = radius > 1.12 and direction @ self.dq > 0.045 * radius
            push = single or shared
            self.pushed = self.pushed + dt if push else 0.0
            if self.pushed >= 0.025 and self.age > 0.16:
                self.capture(q, "DRAG")
        if self.mode == "DRAG":
            # A bounded joint spring also acts during drag. A pure float can
            # drift forever under payload error and never meet a speed test.
            halfwidth = SPRING_CAP / HOLD_KP
            self.ref = np.clip(self.ref, q - halfwidth, q + halfwidth)
            # Capture on the maximum axis speed. Requiring the sum of
            # velocities to settle first can delay capture under payload error.
            self.quiet = self.quiet + dt if speed < 0.047 else 0.0
            if self.quiet >= 0.055 and self.age > 0.12:
                self.capture(q, "HOLD")
        if self.mode == "DRAG":
            self.bias *= np.exp(-dt / 0.30)
        else:
            require(np.all(abs(q - self.ref) < np.deg2rad(4.0)), "holding error too large")
            if speed < 0.035 and self.age > 0.22:
                self.bias = np.clip(
                    self.bias + dt * 0.95 * HOLD_KP * (self.ref - q), -BIAS_MAX, BIAS_MAX
                )
        kp = HOLD_KP.copy()
        kd = (
            DRAG_KD + (HOLD_KD - DRAG_KD) * np.clip((0.11 - speed) / 0.08, 0.0, 1.0)
            if self.mode == "DRAG"
            else HOLD_KD
        )
        ff = grav + self.bias
        # The actual PD term runs on the drive. This check uses observed velocity only.
        est = ff + kp * (self.ref - q) - kd * self.dq
        require(np.all(abs(ff) < TAU_MAX) and np.all(abs(est) < TAU_MAX), "torque budget exceeded")
        return Command(self.ref.copy(), kp, kd, ff, self.mode)
