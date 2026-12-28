"""Grid02 reference checks."""
import json

import cv2
import numpy as np

from . import grid_adapter as ga
from .grid_adapter import PAIR, require, save, read, digest
from .control import GRIP, CARRY, SERVO_Z_M, LOCAL_SPEED
from .replay import A, DATA, schedule, table, times, frames, pair_frames
from .calibration import shaft
from tube_sorting.common.vision.grasp.inner_rim import InnerRimCenter
from tube_sorting.common.workflow import central_auto
from tube_sorting.common.workflow.types import Frame
from tube_sorting.common.workflow.grasp_settings import validate_settings
from tube_sorting.common.recording.central_pick import assess_pick

OPEN = central_auto.OPEN_WIDTH_M
def validate_profile(opts):
    validate_settings(opts)
    g = opts["grasp"]
    require(PAIR == ("AG4", "BE4") and opts["target_flange_z_m"] == SERVO_Z_M == .240
            and opts["grip_flange_z_m"] == GRIP == .220 and CARRY == .279
            and opts["gripper_width_m"] == .030 and g["align_width_m"] == OPEN == .010
            and opts["grip_force_n"] == .3 and opts["grip_min_width_m"] == .0045
            and g["grip_width_m"] == .0051 and opts["gripper_force_n"] == 1.
            and g["consecutive_aligned"] >= 2 and g["tolerance_px"] <= 2.
            and LOCAL_SPEED == g["descent_speed_percent"] == g["lift_speed_percent"] == 10,
            "Unrecognised V4 grip profile")

def verify_recording(opts, out):
    """Check the V4 taught close view, force trace and two actual D415 frames."""
    folder = A / "hover/pick/vision/fine_aligned"
    m = read(folder / "measurement.json")
    require(digest(folder / "raw.png") == m["raw_image"]["sha256"]
            and m["center_semantics"] == "inner_mouth_rim_ellipse", "Changed wrist recording")
    frame = Frame("wrist", m["camera_serial"], m["frame_number"], m["captured_at"],
                  cv2.imread(str(folder / "raw.png")))
    g = opts["grasp"]
    pitch = float(m["pitch_px"])
    measured = InnerRimCenter(opts["detector"]).estimate(frame, np.array(g["setpoint_px"]), pitch)
    err = np.linalg.norm(measured.center_px - g["setpoint_px"])
    require(measured.source == "pale_rim_ransac" and err <= g["tolerance_px"], "Recorded AG4 rim mismatch")
    w, s, states = map(table, ("wrist_d435.frames", "side_d415.frames", "arm_state"))
    require(digest(DATA / "events.csv") == ga.archive_calibration()["hashes"]["events.csv"], "Events changed")
    ticks = schedule(states, times(w), times(s))["pick"]
    indices = [ticks[39], ticks[68]]
    pairs = pair_frames(indices, w, s, states)
    ids = [pairs[i]["side_index"] for i in indices]
    side = frames("side_d415", set(ids))
    survey = ga.Survey(PAIR, read(A / "wrist_d435.intrinsics.json"), read(A / "side_d415.intrinsics.json"))
    obs = A / "hover/destination/observation"
    rgb = cv2.cvtColor(cv2.imread(str(obs / "wrist_original.png")), cv2.COLOR_BGR2RGB)
    idx = next(i for i, row in enumerate(w) if int(row["frame_number"]) == read(obs / "frame.json")["image_frame_number"])
    j = pair_frames([idx], w, s, states)[idx]["side_index"]
    survey.register(rgb, frames("side_d415", {j})[j], read(obs / "frame.json")["T_base_flange"], out)
    proof = shaft.confirm(*[shaft.sample(survey.marks, side[i]) for i in ids])
    require(proof["detected"], "Recorded D415 lift failed")
    samples = [json.loads(line) for line in (A / "hover/pick/pick_evidence/feedback.jsonl").read_text().splitlines()]
    review = assess_pick(samples, g["grip_width_m"])
    require(review["outcome"] == "likely_held", "V4 recorded contact not confirmed")
    save(out / "recorded_evidence.json", dict(error_px=err, side=proof, grip=review))
    return pitch, survey
