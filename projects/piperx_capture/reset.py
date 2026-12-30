"""Plan and verify the pose requested by a single P5 reset. Pure geometry, no device I/O."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from . import p5

OPEN_MIN, OPEN_MAX = 50, 90
LOAD_MIN = 60
GRASP = 55  # Target in mm for supported loading on trials 19–54.
GRASP_FORCE_THRESHOLD_N = 0.18  # Closing force feedback is negative. Motor command stays at 1 N.
BOX_TRANSFER_GRASP = 50  # Independent station baseline for white-table pickup.
MAX_MM, MAX_DEG = 1.5, .3
RATE, SPEED = 50, .25  # Hz, maximum joint reference speed in rad/s
LEAD = .01
NO_TRIM = (0., 0., 0.)
TRIM_STEP, TRIM_MAX = .5, 1.5
XYZ_LIMIT_MM = (4., 4., 3.)  # Absolute offsets from standard P5, including the planned translation.
XYZ_STEPS_MM = (.5, 1., 2.)


def within_tolerance(distance, angle):
    return 0 <= distance <= MAX_MM and 0 <= angle <= MAX_DEG


def tolerance_text():
    return f"位置 ≤ {MAX_MM:g} mm · 姿态 ≤ {MAX_DEG:g}°"


@dataclass
class Goal:
    number: int
    xyz: np.ndarray
    rotation: Rotation

    def measure(self, joints):
        """Signed TCP residual in base axes and pose errors relative to this trial."""
        delta, vector = p5.deviation(joints)
        actual = Rotation.from_rotvec(vector, degrees=True) * p5.P5_ROT
        xyz = p5.P5_XYZ_MM + delta - self.xyz
        return xyz, float(np.linalg.norm(xyz)), math.degrees((self.rotation.inv() * actual).magnitude())

    def error(self, joints):
        return self.measure(joints)[1:]

    def check(self, joints):
        distance, angle = self.error(joints)
        if not within_tolerance(distance, angle):
            raise ValueError(f"未保持本条目标位姿，误差 {distance:.3f} mm、{angle:.3f}°。要求{tolerance_text()}")
        return distance, angle


def position_mm(values):
    """Validate the TOTAL offset from standard P5 in fixed base axes."""
    if (not isinstance(values, (list, tuple)) or len(values) != 3 or
            any(type(v) not in (int, float) or not -limit <= v <= limit or v % XYZ_STEPS_MM[0] != 0
                for v, limit in zip(values, XYZ_LIMIT_MM))):
        raise ValueError("ΔXYZ 须为 0.5 mm 的整数倍，相对标准 P5 的 X、Y 各限 ±4 mm，Z 限 ±3 mm")
    return tuple(float(v) for v in values)


def planned_position(number):
    if type(number) is not int or number not in range(19, 55):
        raise ValueError("仅第 19–54 条可自动复位")
    row = p5.TRIALS[number]
    return position_mm([row[k] for k in ("dx_mm", "dy_mm", "dz_mm")])


def goal(number):
    delta = planned_position(number)
    row = p5.TRIALS[number]
    angle, axis = row["angle_deg"], row["axis"]
    if (row["pickup"] != "否" or not abs(angle) <= 1.5
            or axis not in ("无","X","Y","Z") or (axis == "无") != (angle == 0)):
        raise ValueError("清单的复位偏差无效")
    vec = np.zeros(3)
    if axis != "无":
        vec["XYZ".index(axis)] = angle
    # Rotation about a fixed BASE axis at the TCP. Do not rotate the XYZ offset.
    return Goal(number, p5.P5_XYZ_MM + delta, Rotation.from_rotvec(vec, degrees=True)*p5.P5_ROT)


def trim_angles(values):
    """Absolute additional angles from this row's target, never increments from feedback."""
    if (not isinstance(values, (list, tuple)) or len(values) != 3 or
            any(type(v) not in (float, int) or not -TRIM_MAX <= v <= TRIM_MAX
                or v % TRIM_STEP != 0 for v in values)):
        raise ValueError("基座微调须为 X、Y、Z 三个角度，每轴 ±1.5° 以内且为 0.5° 的整数倍")
    return tuple(float(v) for v in values)


def trimmed_goal(number, angles, position=None):
    base = goal(number)
    # Translation is absolute from standard P5. Angle trim is relative to the planned attitude.
    # Apply fixed-axis rotations at the new TCP, never to the translation vector.
    xyz = base.xyz if position is None else p5.P5_XYZ_MM + position_mm(position)
    delta = Rotation.from_euler("xyz", trim_angles(angles), degrees=True)
    return Goal(number, xyz, delta * base.rotation)


def position_text(values):
    return "ΔXYZ (" + ", ".join(f"{v:+.1f}" for v in position_mm(values)) + ") mm"


def trim_text(values):
    return "　".join(f"{axis} {v:+.1f}°" for axis, v in zip("XYZ", trim_angles(values)))


def trim_command(sequence, values, position=None):
    angles = trim_angles(values)
    if position is None:
        return f"TRIM {sequence} " + " ".join(f"{v:g}" for v in angles)
    return f"POSE {sequence} " + " ".join(f"{v:g}" for v in (*position_mm(position), *angles))


def reference(start, end):
    """Quintic timing along the exact joint segment checked by screen()."""
    delta = end - start
    count = math.ceil(RATE * max(1., 1.875*np.max(np.abs(delta))/SPEED))
    u = np.arange(1, count+1)[:, None] / count
    return start + (u**3 * (10 - 15*u + 6*u**2)) * delta


class Planner:
    def __init__(self, vp):
        self.vp = vp
        task = vp.load_task("place_on_table")
        path = vp.PROJECT/task["trajectory"]
        right = vp.plan_pick(path)
        self.seats = [np.asarray(vp.plan_pick(path, side=k).insert.xyz_m) for k in ("left", "right")]
        limits = vp.offline_joint_limits()
        self.bounds = np.array(list(limits.values())).T
        self.solver = vp.fixture_ik(limits)
        self.seed = vp.solve_waypoint(self.solver, right.handover, right.overhead_joints_rad)
        if (not np.allclose(np.asarray(right.handover.xyz_m)*1000, p5.P5_XYZ_MM, atol=.001, rtol=0)
                or abs(np.dot(right.handover.quat_xyzw, p5.P5_ROT.as_quat())) < .999999):
            raise ValueError("P5 基准与工位盒座配置不一致")
        config = vp.read(vp.box_cycle.CONFIG)
        if (config["open_width_mm"], config["grasp_command_mm"]) != (OPEN_MAX, BOX_TRANSFER_GRASP):
            raise ValueError("工位夹爪开度配置已变化")
        self.box_half_height = config["box_height_mm"]/2000
        self.outside = vp.box_cycle.point_record(config, 1)[0].xyz_m[1]-vp.TABLE_RETREAT_M
        self.table_z = vp.read(vp.PROJECT/"config/expert_table.json")["push_geometry"]["table_z_mm"]/1000
        self.model, self.hulls = vp.box_cycle.collision_model()

    def bounded(self, q):
        q = np.asarray(q, dtype=float)
        lo, hi = self.bounds
        if q.shape != (6,) or not np.all((lo <= q) & (q <= hi)):
            raise ValueError("关节反馈或逆解超出六轴限位")
        return q

    def solve(self, target):
        point = self.vp.Point("P5", tuple(target.xyz*.001), tuple(target.rotation.as_quat()))
        end = self.bounded(self.vp.solve_waypoint(self.solver, point, self.seed))
        if np.max(np.abs(end-self.seed)) > .15:
            raise ValueError("P5 逆解发生分支跳变")
        target.check(end)
        return end

    def envelope(self, q, gap):
        # Conservative fixed-seat exclusion around both taught box centres.
        # The model does not include people, camera mounts, tools or loose objects.
        frames = self.model.transforms([*q, gap*.001])
        for name in self.hulls:
            if name in ("base_link", "link1"):
                continue
            vertices = self.vp.box_cycle.world_vertices(name, frames, self.hulls)
            lo, hi = vertices.min(0), vertices.max(0)
            if not np.isfinite(vertices).all() or lo[2] < .010:
                raise ValueError(f"{name} 底面净空不足或几何无效")
            for seat in self.seats:
                if (lo[2] <= seat[2]+self.box_half_height+.010 and
                        np.all(hi[:2] >= seat[:2]-.065) and np.all(lo[:2] <= seat[:2]+.065)):
                    raise ValueError(f"{name} 进入盒座预留区域，请先按工位规程将空爪退清")

    def screen(self, start, end, gap):
        start, end = self.bounded(start), self.bounded(end)
        if not 0 <= gap <= OPEN_MAX+2:
            raise ValueError("起始开度无效")
        if np.max(np.abs(end-start)) > 2.0:
            raise ValueError("起始关节与 P5 分支相距过远，请先检查空爪位置")
        self.vp.check_joint_sweep(start, end, gap*.001, self.outside, self.table_z,
                                  stay_outside=False, label="空爪复位")
        for q in np.linspace(start, end, 2+math.ceil(np.max(np.abs(end-start))/.01)):
            self.envelope(q, gap)
        self.check_width(end, gap, OPEN_MAX)
        self.check_width(end, OPEN_MIN, OPEN_MAX)

    def check_width(self, q, start, end):
        for width in np.linspace(start, end, 2+math.ceil(abs(start-end)/5)):
            self.vp.check_joint_sweep(q, q, width*.001, self.outside, self.table_z,
                                      stay_outside=False, label="P5 调爪")
            self.envelope(q, width)


def check_arrival(target, arrival):
    xyz, distance, angle = target.measure(arrival["joints_rad"])
    if (not within_tolerance(distance, angle)
            or not np.allclose([*xyz, distance, angle],
                               [*arrival["delta_xyz_mm"], arrival["error_mm"], arrival["error_deg"]],
                               atol=1e-8, rtol=0)):
        raise ValueError("空爪到位记录与目标或实测关节不符")


def validate_handover(data, number, request, *, expected_trim=None, expected_position=None):
    original = goal(number)
    if (not request or data["request"] != request or data["trial"] != number
            or data["kind"] != "reset" or data["hold_confirmed"] is not True
            or data["plan_id"] != p5.PLAN_ID or data["can_port"] != "can1"
            or data["loaded"] is not True or not 51 <= data["gap_mm"] <= 57.5
            or data["grasp_command_mm"] != GRASP
            or not LOAD_MIN <= data["loading_width_mm"] <= OPEN_MAX):
        raise ValueError("复位交接与当前清单或夹持反馈不符")
    if "arrival" in data:
        check_arrival(original, data["arrival"])
    angles = trim_angles(data.get("trim_deg", NO_TRIM))
    if expected_trim is not None and angles != trim_angles(expected_trim):
        raise ValueError("交接微调量与界面确认值不符")
    # Older angle-only recordings used the planned position for every trim.
    planned = planned_position(number)
    position = position_mm(data.get("offset_xyz_mm", planned))
    if expected_position is not None and position != position_mm(expected_position):
        raise ValueError("交接位置与界面确认值不符")
    target = trimmed_goal(number, angles, position)
    distance, angle = target.check(data["held_joints_rad"])
    if "trim_deg" in data or "trim_history" in data or "offset_xyz_mm" in data:
        history = data.get("trim_history")
        if not isinstance(history, list) or not history or "arrival" not in data or "trim_deg" not in data:
            raise ValueError("微调到位记录不完整")
        previous = (planned, NO_TRIM)
        for sequence, entry in enumerate(history, start=1):
            if entry.get("sequence") != sequence:
                raise ValueError("微调记录顺序不符")
            if ("offset_xyz_mm" in data) != ("offset_xyz_mm" in entry):
                raise ValueError("微调位置记录不完整")
            xyz = position_mm(entry.get("offset_xyz_mm", planned))
            values = trim_angles(entry["trim_deg"])
            if (xyz, values) == previous:
                raise ValueError("重复微调记录")
            check_arrival(trimmed_goal(number, values, xyz), entry)
            previous = (xyz, values)
        actual = [*data["target_xyz_mm"], *data["target_quat_xyzw"], data["error_mm"], data["error_deg"]]
        expected = [*target.xyz, *target.rotation.as_quat(), distance, angle]
        if previous != (position, angles) or not np.allclose(actual, expected, atol=1e-8, rtol=0):
            raise ValueError("微调目标或交接误差与最终到位记录不符")
    return data
