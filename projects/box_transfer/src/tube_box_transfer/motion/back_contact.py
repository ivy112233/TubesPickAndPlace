"""Parallel two-finger reverse push at the taught box edge, in base_link."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..joint_replay import Model
from .fixture_kinematics import POSITION_TOLERANCE_M, TCP_OFFSET
from .table_timing import PLACEMENT_RATE_HZ, waypoint_clock

FINGERS = ("gripper_link1", "gripper_link2")
BACK_STAGES = ("back_above", "back_contact", "push_out", "push_clear", "grasp_above")


class ClearanceError(ValueError):
    pass


@lru_cache(maxsize=1)
def collision_model():
    """Load the installed Piper X binary collision STLs once. Convex envelopes are conservative."""
    model = Model()
    hulls = {}
    for link, (path, origin) in model.links.items():
        triangles = np.fromfile(path, offset=84, dtype=[
            ("normal","<f4",3), ("vertices","<f4",(3,3)), ("attribute","<u2")])
        vertices = np.unique(triangles["vertices"].reshape(-1,3), axis=0)
        hull = ConvexHull(vertices)
        vertices = vertices[hull.vertices] @ origin[:3,:3].T + origin[:3,3]
        edges = None
        if link in FINGERS:
            faces = ConvexHull(vertices).simplices
            edges = np.unique(np.sort(np.vstack((faces[:, :2], faces[:, 1:], faces[:, ::2])),axis=1),axis=0)
        hulls[link] = vertices, edges
    return model, hulls


def world_vertices(link, transforms, hulls):
    t = transforms[link]
    return hulls[link][0] @ t[:3,:3].T + t[:3,3]


def lowest_y_below(vertices, edges, height):
    """Minimum Y of the finger hull clipped at the lid plane, including edge crossings."""
    below = vertices[:,2] <= height
    if not below.any():
        return np.inf
    minimum = vertices[below,1].min()
    cross = edges[below[edges[:,0]] != below[edges[:,1]]]
    if len(cross):
        a, b = vertices[cross[:,0]], vertices[cross[:,1]]
        u = (height-a[:,2]) / (b[:,2]-a[:,2])
        minimum = min(minimum, np.min(a[:,1] + u*(b[:,1]-a[:,1])))
    return minimum


# The table edge runs along base X. Tilt only about this axis, so neither
# pitch nor yaw can move one finger ahead of (or higher than) the other.
REVERSE_TILT_DEG = 42.
CONTACT_DEPTH_M = .002
MAX_PLAN_SKEW_M = .0001


def parallel_contact(point, joints, width_m, lid_z):
    """Keep the taught Y datum and place both fingertip hulls just below the lid."""
    model, hulls = collision_model()
    frames = model.transforms([*joints, width_m])
    fingers = [world_vertices(k, frames, hulls) for k in FINGERS]
    if min(v[:, 2].min() for v in fingers) > lid_z + POSITION_TOLERANCE_M:
        raise ClearanceError("点5的模型指尖高于盒盖，需复核示教接触点")
    rear = min(lowest_y_below(v, hulls[k][1], lid_z + POSITION_TOLERANCE_M)
               for k, v in zip(FINGERS, fingers))
    # Express the actual meshes in the TCP frame before changing the wrist tilt.
    flange = frames["flange_link"]
    rotation = Rotation.from_euler("x", REVERSE_TILT_DEG - 180., degrees=True)
    local = (np.vstack(fingers) - flange[:3, 3]) @ flange[:3, :3] - TCP_OFFSET[:3]
    contact_z = lid_z - CONTACT_DEPTH_M - rotation.apply(local)[:, 2].min()
    return tuple(rotation.as_quat()), float(contact_z), float(rear - point.xyz_m[1])


def finger_alignment(frames, hulls, lid_z):
    """Check FK and both contact surfaces, not just the commanded quaternion."""
    a, b = (frames[k][:3, 3] for k in FINGERS)
    axis = a - b
    yaw = abs(np.degrees(np.arctan2(axis[1], axis[0])))
    tips = [world_vertices(k, frames, hulls) for k in FINGERS]
    heights = [v[:, 2].min() for v in tips]
    ys = [lowest_y_below(v, hulls[k][1], lid_z) for k, v in zip(FINGERS, tips)]
    if not np.isfinite([*ys, *heights, yaw]).all():
        raise ClearanceError("反推时两指未同时到达盒盖下方")
    dy, dz = abs(ys[0] - ys[1]), abs(heights[0] - heights[1])
    if yaw > .1 or max(dy, dz) > MAX_PLAN_SKEW_M:
        raise ClearanceError(f"反推双指未对齐，偏角 {yaw:.3f}°，前后差 {dy*1000:.3f} mm，高差 {dz*1000:.3f} mm")
    return yaw, dy * 1000, dz * 1000, (lid_z - max(heights)) * 1000


def check_pickup_setup(paths, width_m, front_y, table_z, lid_z):
    """Screen the unrecorded lift and transfer before any contact with the box."""
    model, hulls = collision_model()
    for stage, rows in paths.items():
        previous = np.array(rows[0][9:15])
        for row in rows:
            q = np.array(row[9:15])
            for joints in ((previous + q) / 2, q):
                frames = model.transforms([*joints, width_m])
                for link in hulls:
                    v = world_vertices(link, frames, hulls)
                    low = v[:, 2].min()
                    if link in (*FINGERS, "gripper_base") and low <= table_z + POSITION_TOLERANCE_M:
                        raise ClearanceError(f"{stage} · {link} 过于接近桌面")
                    if v[:, 1].max() >= front_y - POSITION_TOLERANCE_M and low <= lid_z + POSITION_TOLERANCE_M:
                        raise ClearanceError(f"{stage} · {link} 未通过录制前盒盖净空检查")
            previous = q


def reverse_samples(rows):
    """Sample the same joint interpolant as follow(), including each original waypoint."""
    values = np.asarray([row[1:15] for row in rows], dtype=float)
    if len(rows) == 1:
        yield values[0, 8:], values[0, 2]
        return
    stage = rows[0][0]
    joints = values[:, 8:]
    clock, _ = waypoint_clock(stage, values[:, 0], values[:, 1:4],
                              Rotation.from_quat(values[:, 4:8]), joints=joints)
    times = [clock, (clock[:-1] + clock[1:]) / 2]
    if stage == "push_out":
        # Ramps only slow the path clock, so this covers the cruise rate too.
        times.append(np.arange(0., clock[-1], 1. / PLACEMENT_RATE_HZ))
    samples = np.unique(np.concatenate(times))
    q = PchipInterpolator(clock, joints, axis=0, extrapolate=False)(samples)
    yield from zip(q, np.interp(samples, clock, values[:, 2]))


def check_back_path(paths, poses, width_m, front_y, rear_offset, table_z, lid_z):
    """Check the interpolated path. Near/far in Y are conservatively unbounded in X."""
    model, hulls = collision_model()
    start_y = poses["back_contact"].xyz_m[1]
    end_y = poses["push_out"].xyz_m[1]
    min_palm = np.inf
    alignment = []
    for stage in BACK_STAGES:
        for joints, tcp_y in reverse_samples(paths[stage]):
            box_y = tcp_y if stage == "push_out" else (
                end_y if stage in ("push_clear","grasp_above") else start_y)
            near = front_y + box_y - start_y - POSITION_TOLERANCE_M
            frames = model.transforms([*joints,width_m])
            if stage == "push_out":
                alignment.append(finger_alignment(frames, hulls, lid_z))
            for link in hulls:
                v = world_vertices(link,frames,hulls)
                if v[:,1].max() < near:
                    continue
                low = v[:,2].min()
                if link not in FINGERS:
                    if link == "gripper_base":
                        min_palm = min(min_palm,low-lid_z)
                    if low <= lid_z+POSITION_TOLERANCE_M:
                        raise ClearanceError(f"{stage} · {link} 模型未通过盒盖净空检查")
                elif low <= table_z+POSITION_TOLERANCE_M:
                    raise ClearanceError(f"{stage} · 夹指模型过于接近桌面")
                elif low <= lid_z+POSITION_TOLERANCE_M:
                    rear = box_y + rear_offset
                    if lowest_y_below(v,hulls[link][1],lid_z+POSITION_TOLERANCE_M) < rear-POSITION_TOLERANCE_M:
                        raise ClearanceError(f"{stage} · 低于盒盖的指部侵入示教接触面")
    yaw, dy, dz, depth = zip(*alignment)
    return dict(modeled_palm_clearance_mm=float(min_palm*1000) if np.isfinite(min_palm) else None,
                max_yaw_deg=float(max(yaw)), max_contact_dy_mm=float(max(dy)),
                max_tip_dz_mm=float(max(dz)), min_tip_depth_mm=float(min(depth)))
