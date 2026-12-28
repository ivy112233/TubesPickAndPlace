"""Dual-camera measurements and V4 clearance checks. No IK or motor commands."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .policy_io import (DOWN, wrap, CELL_PITCH_M, PAIR, RELEASE_WIDTH_M, RELEASE_Z_M,
                        Registration, ga, require, tool_xyz)
from .slots import locations
from .grid_adapter import A, read, wrist
from .pick_plan import shaft, validate_profile, verify_recording
from tube_sorting.common.calibration.camera.transforms import from_pose, inverse, rigid
from tube_sorting.common.vision.grasp.inner_rim import InnerRimCenter
from tube_sorting.common.workflow import central_auto, central_batch, loaded_alignment
from tube_sorting.common.workflow.central_insert import LIFT_CLEARANCE_M, _release_z_ok
from tube_sorting.common.workflow.types import Frame


# Measured V4 AG4/BE4 data, frozen before commissioning. An unrelated capture
# must never silently become the calibration for a live deployment.
REFERENCES = {
    "hover/pick/source/source_prior.json": "08f36342b29d30982dc2127bb042fc3b88db781c17fe48360451bb574174d9b2",
    "hover/destination/target_prior.json": "10fc7a424356e9a7695475f950866d9016e2df8e6acf5b29646f172d7438d678",
    "hover/pick/vision/fine_aligned/measurement.json": "7f3df9aaa85355b32e14a8fa6636f42609003181195f38d42d7e6657ec96aa6e",
    "hover/pick/aligned_grasp_pose.json": "8ac03fb57486d18a9619120e8329c527703c9f7be3bdc8985e9b78025d167844",
    "hover/destination/aligned_pose.json": "ff78c11ceed10d4cf0076a6ce3277dc2ab5a0d21bc844190f447f0a7ce490693",
    "hover/destination/observation/frame.json": "e16ec9dd883de33f519fa64c470ce885ad0bac383119120e3ee80413d2d53d4c",
}

PLACEMENT_REFERENCES = {
    "upright/upright_view/refined/refinement.json": "7821090ae4a9f03b593d01b5a31bd79ed112962bb1e44848ec352a29da632ed6",
    "upright/upright_view/current/frame.json": "d56fbd86e2ead78df22e9c21685c7e35b8820e96ef09e74e52deccd3c57145ad",
}

REPLAY_EVIDENCE = {
    "insert/pick_evidence/feedback.jsonl": "7ed1f5b893ec1d2fc02c02a865f2b0a89a174e0b1192664a23c9984dc3c8f730",
    "insert/pick_evidence/before_release.png": "93cbf5dba5b3c9e02738165a06fa5f2591a654b230f448cde37b58ef711730f6",
    "insert/pick_evidence/before_release.json": "51d1b1fa8d0162b31580952748f707d94850c9a45b8e57b18b890c8a062862c1",
    "hover/pick/pick_evidence/feedback.jsonl": "1e914ccc6c501bc4587cce4d59802104653230e255c40f240de71e77400a78a0",
}


def _verify_files(files: dict[str, str]) -> None:
    for name, expected in files.items():
        require(ga.digest(A / name) == expected, "V4 reference has changed " + name)


def validate_references(opts: dict, *, pick_only: bool = False) -> float:
    """Read the pitch from the signed-off measurement, independently of past outcomes."""
    validate_profile(opts)
    require(PAIR == ("AG4", "BE4"), "Unexpected calibration recording")
    _verify_files(REFERENCES)
    if not pick_only:
        _verify_files(PLACEMENT_REFERENCES)
    require(ga.digest(ga.ROOT / "calibration/registration.json")
            == "c8b378c2e36e64e045c6921ba4244f177bb15234e220ffebfa1ae356a871697a",
            "Changed station registration")
    measurement = read(A / "hover/pick/vision/fine_aligned/measurement.json")
    return float(measurement["pitch_px"])


def clearance(profile: dict, reg: Registration, survey, *, report_drift_only: bool = False) -> dict:
    """Keep the two calibrated camera biases while updating rack displacement.

    Both deltas use the same observation-3 optics. The original V4 close-up
    source pose and observation-3 target have different registration biases.
    The V4 batch checker evaluates absolute Z, relative slopes and entry depth.
    """
    pair = reg.pair
    require(pair == survey.pair and profile["slot"] == pair[1][1:]
            and profile["rack_batch"]["source"] == pair[0][1:], "Wrong clearance profile")
    checked = copy.deepcopy(profile)
    src = read(A / "hover/pick/source/source_prior.json")
    dst = read(A / "hover/destination/target_prior.json")
    for j, (data, key) in enumerate(((src, "tube_top_base_xyz_m"), (dst, "base_xyz_m"))):
        # Add only today's drift to the transform. Slot spacing lives in rack coordinates.
        local = "rack_xyz_m" if j else "tube_top_rack_xyz_m"
        slot = pair[j][1:]
        point = survey.slots[pair[j][0]][wrist.NAMES.index(slot)].copy()
        if not j:
            point[2] += survey.geometry["racks"]["1"]["tube_mouth_height_m"]
        require(data["slot"] == PAIR[j][1:], "Wrong camera calibration anchor")
        data.update(slot=slot)
        data[local] = point
        data[key] = np.asarray(data[key]) + reg.offset_m[j] + reg.delta[j]
        transform = rigid(data["T_base_rack"]).copy()
        transform[:3, 3] += reg.delta[j]
        transform[:3, :3] = survey.poses[pair[j][0]][:3, :3]
        data["T_base_rack"] = transform
    dest = dict(slot=pair[1][1:], tilt_enabled=False, prior=dst, flange_pose_m_rad=reg.centres[1])
    central_batch.check_live_rack(checked, src, dest, report_drift_only=report_drift_only)
    require(checked["release_z_m"] == RELEASE_Z_M == .243 and
            checked["rack_batch"]["live_checked"] and
            checked.get("clearance_lift_m", 0.) == reg.extra_m and
            checked["entry_limit_m"] < reg.align_m and checked["entry_z_m"] < reg.align_m and
            locations(survey, pair)[0, 2] < .220 - ga.TIP[2] - central_auto.VERTICAL_Z_TOL_M,
            "Invalid rack clearance or release profile")
    return checked


class InconsistentWristMeasurements(ValueError):
    """Fresh frames disagree on the position of the same slot."""


@dataclass(frozen=True)
class Alignment:
    xy_m: np.ndarray
    aligned: bool
    peak_px: float | None = None
    peak_m: float | None = None


def measure_mouth(bgr: np.ndarray, opts: dict, pitch: float, serial: str, number: int,
                  stamp: float, *, verify: bool, hint_px: np.ndarray | None = None) -> dict:
    g = opts["grasp"]
    frame = Frame("wrist", serial, number, stamp, bgr)
    aim = np.array(g["setpoint_px"])
    # The hint guides ellipse fitting only. PPO always aligns to the taught pixel.
    result = InnerRimCenter(opts["detector"]).estimate(frame, aim if hint_px is None else hint_px, pitch)
    error = np.array(result.center_px) - aim
    return dict(error_px=error, pixel_uv=result.center_px,
                pitch_px=pitch, frame=number, verify=verify, detector=result.source,
                residual_px=float(np.linalg.norm(error)), confidence=float(result.confidence))


def detect_mouth(bgr: np.ndarray, pose: np.ndarray, opts: dict, pitch: float,
                 serial: str, number: int, stamp: float, *, verify: bool) -> dict:
    row = measure_mouth(bgr, opts, pitch, serial, number, stamp, verify=verify)
    g, error = opts["grasp"], row["error_px"]
    # Pixel pitch at the taught inspection height converts the measured error
    # to the actor's slot observation. No proportional motor command is sent.
    delta = (CELL_PITCH_M / pitch) * (np.asarray(g["pixel_to_base_axes"]) @ error)
    # The taught image axes rotate with the hand camera.
    angle = wrap(pose[5] - DOWN[2])
    c, s = np.cos(angle), np.sin(angle)
    delta = np.array([[c, -s], [s, c]]) @ delta
    return dict(row, xy_m=pose[:2] + delta)


def check_mouth(row: dict, g: dict, *, strict: bool) -> None:
    require(row["detector"] == "pale_rim_ransac", f"Unexpected mouth detector {row['detector']}")
    if strict:
        tol = g["tolerance_px"]
        require(row["residual_px"] <= tol,
                f"Source mouth residual {row['residual_px']:.3f} px, limit {tol} px")


def mouth(bgr: np.ndarray, pose: np.ndarray, opts: dict, pitch: float,
          serial: str, number: int, stamp: float, *, verify: bool) -> dict:
    row = detect_mouth(bgr, pose, opts, pitch, serial, number, stamp, verify=verify)
    check_mouth(row, opts["grasp"], strict=verify)
    return row


def loaded_reference(survey, slot: str, *, live=False) -> dict:
    """Project the requested slot in the archived view and check rim support."""
    ref = read(A / "upright/upright_view/refined/refinement.json")
    require(ref["status"] == "refined" and ref["box_id"] == 2 and ref["slot"] == "E4",
            "Missing loaded V4 reference")
    if slot != ref["slot"]:
        i = wrist.NAMES.index(slot)
        uv = wrist._project(survey.slots["B"][i:i+1], rigid(ref["T_camera_rack"]), survey.camera)[0]
        ref = dict(ref, pixel_uv=uv.tolist())
        rims = [pt for label, pt in ref["rim_pixels"].items() if label != slot
                and (not live or survey.present["B"][wrist.NAMES.index(label)])]
        ref["shared_view"] = len(rims) >= 4 and cv2.pointPolygonTest(
            cv2.convexHull(np.asarray(rims, np.float32)), tuple(ref["pixel_uv"]), False) >= 0
        if live:
            require(survey.present["B"].sum() >= 4, "目标架可见管口不足，无法复核")
    return ref


def aperture(bgr: np.ndarray, pose: np.ndarray, survey, reg: Registration,
             *, verify: bool) -> dict:
    """Estimate an occluded target from the matched surrounding rim lattice."""
    folder = A / "upright/upright_view"
    frame = read(folder / "current/frame.json")
    require(frame["quality"]["stationary"], "Unstable loaded V4 reference")
    slot = reg.pair[1][1:]
    i = wrist.NAMES.index(slot)
    require(survey.pair == reg.pair, "Wrong loaded survey")
    ref = loaded_reference(survey, slot, live=True)
    cam0 = rigid(frame["T_base_flange"]) @ survey.hand
    plane = cam0 @ rigid(ref["T_camera_rack"])
    cam1 = from_pose(pose) @ survey.hand
    local = bool(reg.yaw_rad) or not ref.get("shared_view", True)
    grid = survey.slots["B"]
    anchor = grid[wrist.NAMES.index("E4")]
    if local:
        # Retain the loaded E4 anchor, using today's rack axes for spacing.
        # The old close-up may not show this part of the rack at all.
        axes = survey.poses["B"][:3, :3]
        plane[:3, 3] += (plane[:3, :3] - axes) @ anchor
        plane[:3, :3] = axes
    guess = plane.copy()
    guess[:3, 3] += reg.delta[1]
    measured = wrist.refine_close_rack(bgr, survey.camera, survey.slots["B"],
                                       survey.present["B"], i, inverse(cam1) @ guess)
    require(measured["status"] == "refined" and measured["slot_index"] == i, "Unknown destination")
    if local:
        # V5 fits occupied lips and divider intersections, checks the hull,
        # occupancy pattern and held-out correspondences in the *current* view.
        fitted = cam1 @ rigid(measured["T_camera_rack"])
        point = np.r_[grid[i], 1.]
        shift = ((fitted - plane) @ point)[:2]
        estimated = reg.taught[1] + shift
        gap = np.linalg.norm(estimated - tool_xyz(pose)[:2])
        require(measured["rim_matches"] >= 4 and measured["validation"]["matches"] > 0
                and np.linalg.norm(shift - reg.delta[1, :2]) <= .002
                and gap <= (.001 if verify else .002), "Unverified V5 destination centre")
        return dict(xy_m=estimated, pixel_uv=measured["pixel_uv"], inliers=measured["rim_matches"],
                    method="v5_close_rack", delta_m=shift, error_m=gap, verify=verify)
    rims = measured["rim_pixels"]
    labels = [j for j in rims if wrist.NAMES[int(j)] in ref["rim_pixels"]]
    require(len(labels) >= 4, "No shared rims enclosing destination")
    uv0 = np.array([ref["rim_pixels"][wrist.NAMES[int(j)]] for j in labels])
    uv1 = np.array([rims[j] for j in labels])
    k = survey.camera["matrix"]
    delta = (loaded_alignment._rims(uv1, cam1, k, plane) -
             loaded_alignment._rims(uv0, cam0, k, plane))
    good = np.linalg.norm(delta-np.median(delta, axis=0), axis=1) <= loaded_alignment.RIM_INLIER_M
    require(good.sum() >= 4 and 2 * good.sum() > len(labels), "Inconsistent loaded rim shift")
    for uv, view in ((uv0, ref), (uv1, measured)):
        hull = cv2.convexHull(uv[good].astype(np.float32))
        require(cv2.contourArea(hull) > 0 and
                cv2.pointPolygonTest(hull, tuple(view["pixel_uv"]), False) >= 0,
                "Rims do not enclose destination")
    shift = np.median(delta[good], axis=0)
    # Independently transport the taught E4 centre on the loaded camera plane.
    spacing = survey.slots["B"][i] - survey.slots["B"][wrist.NAMES.index("E4")]
    loaded_xy = np.asarray(ga.archive_calibration()["events"]["at_upright"]["flange_m"][:2])
    estimated = loaded_xy + (plane[:3, :3] @ spacing)[:2] + shift
    gap = np.linalg.norm(estimated - tool_xyz(pose)[:2])
    require(np.linalg.norm(shift - reg.delta[1, :2]) <= .002
            and gap <= (.001 if verify else .002), "Unverified destination centre")
    return dict(xy_m=estimated, pixel_uv=measured["pixel_uv"], inliers=int(good.sum()),
                common=len(labels), delta_m=shift, error_m=gap, verify=verify)


def check_recording(out: Path, opts: dict, profile: dict, reg: Registration) -> float:
    """Run actual perception and V4 force/entry checks on the retained recording."""
    _verify_files(REPLAY_EVIDENCE)
    out.mkdir()
    pitch, survey = verify_recording(opts, out)
    frame = read(A / "hover/pick/vision/fine_aligned/measurement.json")
    image = cv2.imread(str(A / "hover/pick/vision/fine_aligned/raw.png"))
    pose = np.asarray(read(A / "hover/pick/aligned_grasp_pose.json")["tcp_pose"])
    initial = mouth(image, pose, opts, pitch, frame["camera_serial"],
                    frame["frame_number"], frame["captured_at"], verify=True)
    # Decide transfer eligibility strictly from the history available before
    # transfer. The subsequent hover must independently confirm retention.
    trace = [json.loads(row) for row in
             (A / "hover/pick/pick_evidence/feedback.jsonl").read_text().splitlines()]
    i = max(i for i, r in enumerate(trace) if r["phase"] == "before_transfer")
    contact = SimpleNamespace(samples=trace[:i+1], target_m=profile["grip_width_m"])
    held = central_auto.confirm_pick(contact, profile)
    central_auto.check_station(trace, "at_hover", profile)
    before = A / "upright/upright_view/current"
    f = read(before / "frame.json")
    require(ga.digest(before / "wrist_original.png") == f["image"]["sha256"], "Wrong destination frame")
    upright = aperture(cv2.imread(str(before / "wrist_original.png")),
                       np.array(f["feedback"][0]["flange_pose_m_rad"]), survey, reg, verify=True)
    release = A / "insert/pick_evidence"
    z = read(release / "before_release.json")
    p = np.asarray(z["feedback_near_image"]["flange_pose"])
    require(_release_z_ok(p[2]), "Recorded depth inconsistent with V4")
    last = aperture(cv2.imread(str(release / "before_release.png")), p, survey, reg, verify=True)
    samples = [json.loads(row) for row in (release / "feedback.jsonl").read_text().splitlines()]
    for name, width in (("before_insert", None), ("before_release", None), ("after_release", RELEASE_WIDTH_M)):
        central_auto.check_station([r for r in samples if r["phase"] == name], name, profile, open_width_m=width)
    retreat = [r for r in samples if r["phase"] == "lift_after_release"]
    dz = retreat[-1]["flange_pose"][2] - p[2]
    require(dz >= LIFT_CLEARANCE_M and all(abs(r["width_m"] - RELEASE_WIDTH_M)
                                           <= profile["width_tol_m"] for r in retreat),
            "Recorded withdrawal incomplete")
    ga.save(out / "placement.json", dict(source=initial, destination=upright, before_open=last,
                                        pick=held["outcome"], estimated_entry_z_m=held["estimated_entry_z_m"],
                                        release_z_m=p[2], retreat_m=dz, seating_verified=False))
    return pitch


def lift_sample(marks, rgb: np.ndarray, *, points=None) -> tuple[np.ndarray, float]:
    """Use the same V5 cap pixels for red excess and brightness."""
    profile = shaft.sample(marks, rgb, points=points)
    # V5 exposes only max(R - (G+B)/2, 0) at the cap. Mapping RGB to
    # (mean RGB, 0, 0) samples brightness without duplicating its projection.
    light = cv2.transform(rgb, np.array([[1/3]*3, [0]*3, [0]*3], np.float32))
    cap_light = float(shaft.sample(marks, light, points=points)[:, 1, 5].mean())
    return profile, cap_light


def lift_evidence(before: tuple[np.ndarray, float], after: tuple[np.ndarray, float]) -> dict:
    """Shadow and frame-difference candidates require a fresh second exposure."""
    proof = shaft.confirm(before[0], after[0])
    proof["raw_detected"] = proof["detected"]
    for key, (profile, cap_light) in (("before", before), ("after", after)):
        # Same seven rows adjacent to the cap as in shaft.summary. Attenuate
        # only the brighter body, never amplify the shaded cap or a black ROI.
        body_red, body_light = profile[-7:, 1, :2].mean(axis=0)
        scale = min(1., cap_light / body_light) if body_light > 0 else 1.
        row = proof[key]
        row.update(cap_light=cap_light, body_light=float(body_light),
                   matched_seam=float(row["cap_red"] - body_red * scale))
    last = proof["after"]
    gain = last["matched_seam"] - proof["before"]["matched_seam"]
    # Retain V5 bilateral continuity and its 20-level contrast / gain criterion.
    contrast = 20.
    proof["matched_gain"] = gain
    shaded_cap = (last["body_light"] - last["cap_light"] > contrast
                  and last["matched_seam"] > contrast and gain > contrast)
    proof["shadow_candidate"] = bool(
        not proof["cap_pass"] and proof["red_pass"] and proof["cap_gain"] > contrast and shaded_cap)

    # Subtract the same projected RGB strips before comparing the centre
    # to both flanks. Common lighting changes cancel out of each row.
    delta = after[0][:, :, 2:5] - before[0][:, :, 2:5]
    edges = (delta[:, [0, 2]] - delta[:, 1:2]).max(axis=2)
    fraction = float((edges.min(axis=1) > contrast).mean())
    proof.update(difference_edges=edges.mean(axis=0), difference_fraction=fraction)
    # Reuse the V5 colour-edge and silhouette criteria without assuming a
    # neutral shaft. A tube reflecting the red rack can itself look red.
    proof["difference_candidate"] = bool(
        not proof["raw_detected"] and fraction >= .65 and edges.mean() > 30
        and last["silhouette"].min() > 25 and last["silhouette_fraction"] >= .65
        and proof["cap_gain"] > contrast and (proof["cap_pass"] or shaded_cap))
    return proof
