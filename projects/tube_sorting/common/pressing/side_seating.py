"""Calibrated D415 height review and one bounded horizontal-tool press."""

import json
from pathlib import Path
import time

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.transforms import rigid
from tube_sorting.common.kinematics.kinematics import _rotation_matrix
from tube_sorting.common.motion.service import Transport
from ..recording.storage import atomic_json
from ..workflow.types import slot_indices

PROFILE_PATH = "data/calibration/pressing/side_press.json"


def load_profile(config):
    path = config.path(PROFILE_PATH)
    if not path.exists():
        raise ValueError("D415按压待标定：缺少 " + str(path))
    p = json.loads(path.read_text())
    if p.get("schema_version") != 1 or p.get("operator_verified") is not True:
        raise ValueError("D415按压档案尚未完成实测确认")
    if str(p["camera_serial"]) != str(config["side_camera"]["serial"]):
        raise ValueError("D415序列号与按压标定不匹配")
    rigid(p["T_base_side_camera"])
    rpy = np.asarray(p["horizontal_flange_rpy_rad"], float)
    offset = np.asarray(p["contact_offset_flange_m"], float)
    if rpy.shape != (3,) or offset.shape != (3,) or not np.isfinite(np.r_[rpy, offset]).all():
        raise ValueError("水平姿态/接触偏移必须是实测有限三维量")
    if abs((_rotation_matrix(rpy) @ [0., 0., 1.])[2]) > .25:
        raise ValueError("按压档案中的夹爪轴并非水平")
    for name in ("height_threshold_m", "clearance_m", "precontact_gap_m", "maximum_depth_spread_m"):
        if not np.isfinite(p[name]) or p[name] <= 0:
            raise ValueError("Invalid press parameter: " + name)
    if not .0001 <= p["height_threshold_m"] <= .01:
        raise ValueError("Invalid measured height threshold")
    if not .01 <= p["clearance_m"] <= .15 or p["precontact_gap_m"] > .01:
        raise ValueError("Invalid press clearances")
    if not p.get("slots"):
        raise ValueError("按压档案未标定目标槽位")
    for slot, row in p["slots"].items():
        slot_indices(slot)
        if not np.isfinite(row["seated_top_z_m"]):
            raise ValueError("缺少正常落座参考高度")
        roi = row["roi_px"]
        if len(roi) != 4 or any(type(v) is not int for v in roi):
            raise ValueError("D415目标ROI无效")
        if not 0 <= roi[0] < roi[2] <= config["side_camera"]["width"] or not 0 <= roi[1] < roi[3] <= config["side_camera"]["height"]:
            raise ValueError("D415目标ROI越界")
    return p


def measure_height(color, depth, camera, profile, slot):
    """Deproject red target pixels; unknown/invalid depth never means seated."""
    if slot not in profile["slots"]:
        return {"state": "unknown", "reason": "slot_not_calibrated"}
    roi = profile["slots"][slot]["roi_px"]
    x0, y0, x1, y1 = roi
    hsv = cv2.cvtColor(color[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    red = (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168))
           & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 40))
    local = depth[y0:y1, x0:x1]
    selected = red & np.isfinite(local) & (local > .1) & (local < 2.)
    yy, xx = np.nonzero(selected)
    if len(xx) < 20:
        return {"state": "unknown", "reason": "insufficient_target_depth", "valid_pixels": len(xx)}
    uv = np.column_stack((xx + x0, yy + y0)).astype(np.float64)
    ray = cv2.undistortPoints(uv[:, None], np.asarray(camera["matrix"]),
                             np.asarray(camera["distortion"])).reshape(-1, 2)
    xyz = np.column_stack((ray, np.ones(len(ray)))) * local[selected, None]
    transform = rigid(profile["T_base_side_camera"])
    base = xyz @ transform[:3, :3].T + transform[:3, 3]
    height = float(np.percentile(base[:, 2], 90))
    spread = float(np.percentile(base[:, 2], 95) - np.percentile(base[:, 2], 5))
    if spread > profile["maximum_depth_spread_m"]:
        return {"state": "unknown", "reason": "depth_height_spread", "spread_m": spread}
    reference = profile["slots"][slot]["seated_top_z_m"]
    if height - reference < -2 * profile["height_threshold_m"]:
        return {"state": "unknown", "reason": "below_expected_target_height", "top_z_m": height}
    return {"state": "raised" if height - reference > profile["height_threshold_m"] else "seated",
            "top_z_m": height, "seated_top_z_m": reference, "excess_m": height - reference,
            "valid_pixels": len(xx), "spread_m": spread, "roi_px": roi}


def capture_review(config, profile, slot, output, *, camera_factory=None, check=lambda: None, on_image=lambda image: None):
    from ..hardware.realsense_driver import WristCamera
    from tube_sorting.common.vision.observation.capture import color_intrinsics
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    c = config["side_camera"]
    args = {k: c[k] for k in ("serial", "width", "height", "fps", "warmup_frames",
                              "start_attempts", "frame_timeout_ms", "start_retry_delay_s")}
    camera = (camera_factory or WristCamera)(**args, expected_model="D415", role="side", with_depth=True)
    try:
        camera.start()
        results = []
        for index in range(3):
            check()
            sample = camera.capture()
            if time.monotonic() - sample.timestamp > .25:
                raise ValueError("D415图像已过期")
            intrinsics = color_intrinsics(camera, sample, c)
            row = measure_height(sample.color, sample.depth_m, intrinsics, profile, slot)
            overlay = sample.color.copy()
            roi = profile["slots"].get(slot, {}).get("roi_px")
            if roi:
                cv2.rectangle(overlay, tuple(roi[:2]), tuple(roi[2:]), (0, 255, 255), 2)
            cv2.putText(overlay, "D415: " + row["state"], (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        .7, (0, 255, 255), 2)
            cv2.imwrite(str(output / f"overlay_{index:02d}.png"), overlay)
            on_image(overlay)
            cv2.imwrite(str(output / f"frame_{index:02d}.png"), sample.color)
            np.save(output / f"depth_{index:02d}.npy", sample.depth_m)
            atomic_json(output / f"camera_{index:02d}.json", intrinsics)
            results.append(row)
        states = [r["state"] for r in results]
        state = states[0] if len(set(states)) == 1 else "unknown"
        if state != "unknown" and np.ptp([r["top_z_m"] for r in results]) > profile["maximum_depth_spread_m"]:
            state = "unknown"
        result = {"state": state, "frames": results, "target_slot": slot,
                  "top_z_m": float(np.median([r["top_z_m"] for r in results])) if state != "unknown" else None}
        atomic_json(output / "review.json", result)
        return result
    finally:
        camera.stop()


def press_plan(config, profile, saved, current, review):
    """Precompute fixed horizontal contact geometry; never infer tool length."""
    if review["state"] != "raised":
        raise ValueError("Press requires consistently observed raised tube")
    seated = profile["slots"][saved["slot"]]["seated_top_z_m"]
    stroke = review["top_z_m"] - seated
    if not 0 < stroke <= config["pressing"]["max_travel_m"]:
        raise ValueError("观察到的高出量超过单次按压行程；需人工处理")
    rpy = np.asarray(profile["horizontal_flange_rpy_rad"])
    offset = _rotation_matrix(rpy) @ profile["contact_offset_flange_m"]
    # The recorded placement XY is the intended contact axis. Account for
    # the measured horizontal tool-face offset, not an invented tool length.
    xy = np.asarray(saved["flange_pose_m_rad"])[:2] - offset[:2]
    clear_z = max(float(current[2]), review["top_z_m"] + profile["clearance_m"] - offset[2])
    poses = []
    lift = np.asarray(current).copy()
    lift[2] = clear_z
    poses.append(("lift_clear", lift))
    high = np.r_[xy, clear_z, rpy]
    poses.append(("horizontal_clear", high))
    for name, z in (("precontact", review["top_z_m"] + profile["precontact_gap_m"]),
                    ("contact", review["top_z_m"]), ("press_end", seated)):
        poses.append((name, np.r_[xy, z - offset[2], rpy]))
    poses.append(("retreat", high.copy()))
    return poses


def run_post_place(config, settings, devices, saved, output):
    """Called only after release, lifting and observation-1 occupancy review."""
    output = Path(output) / "side_press"
    output.mkdir(parents=True, exist_ok=False)
    if not settings["cycle"].get("side_press_enabled", False):
        result = {"status": "disabled", "press_executed": False}
        atomic_json(output / "result.json", result)
        return result
    profile = load_profile(config)
    atomic_json(output / "profile_snapshot.json", profile)
    def on_image(image):
        callback = getattr(devices, "on_status", None)
        if callback:
            callback(phase="D415落座高度复核", side_frame=image)
    review = capture_review(config, profile, saved["slot"], output / "before", check=devices.check, on_image=on_image)
    result = {"status": "reviewed", "before": review, "press_executed": False}
    atomic_json(output / "result.json", result)
    if review["state"] != "raised":
        result["status"] = "seated" if review["state"] == "seated" else "needs_review"
        atomic_json(output / "result.json", result)
        return result
    current = devices.snapshot()
    poses = press_plan(config, profile, saved, current.tcp_pose, review)
    transport = Transport(devices.arm, config)
    segments = []
    start, seed = current.tcp_pose, current.joint_rad
    for name, target in poses:
        path, joints = transport.ik.path(
            start, target, seed, step_m=config["pressing"]["step_m"]
            if name in ("contact", "press_end") else None)
        segments.append((name, {"start_tcp": start, "tcp_path": path, "joint_path": joints}))
        start, seed = target, joints[-1]
    atomic_json(output / "plan.json", {"poses": poses, "segments": segments})
    for name, segment in segments:
        devices.check()
        if name == "horizontal_clear":
            devices.arm.move_gripper(0., settings["gripper_force_n"], tolerance_m=.001)
        if name == "contact":
            result.update(status="press_started", press_started=True)
            atomic_json(output / "result.json", result)
        transport.execute_prepared(segment, config["pressing"]["speed_percent"],
                                   stepped=name in ("contact", "press_end"))
        if name == "press_end":
            result["press_executed"] = True
    devices.move_to_observation()
    result["after"] = capture_review(config, profile, saved["slot"], output / "after", check=devices.check, on_image=on_image)
    result["status"] = "seated" if result["after"]["state"] == "seated" else "needs_review"
    atomic_json(output / "result.json", result)
    return result
