"""Placement training evidence from the existing CAN and camera owners."""

from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import csv
import queue
import threading
import time

import cv2
import numpy as np

from .motor_telemetry import (MOTOR_FIELDS, GRIPPER_MOTOR_FIELDS,
                              MOTOR_TELEMETRY_CONTRACT, unavailable_gripper_motor,
                              GRIPPER_STATUS_FIELDS, gripper_status_fields)
from .storage import atomic_json, dumps, json_value
from tube_sorting.common.kinematics.kinematics import rotation_error_rad
from ..terminal_logging import get_logger

logger = get_logger(__name__)


def recording_options(settings):
    options = {"enabled": False, "telemetry_hz": 50.}
    options.update(settings["cycle"].get("placement_recording", {}))
    if (type(options["enabled"]) is not bool or not np.isfinite(options["telemetry_hz"])
            or isinstance(options["telemetry_hz"], bool) or not 0 < options["telemetry_hz"] <= 100):
        raise ValueError("Invalid placement recording enabled/telemetry_hz (0, 100]")
    return options


class PlacementRecorder:
    """Log asynchronous source stamps; never treat endpoint error as tracking error."""

    def __init__(self, config, devices, output, *, window, source_slot, target_slot, hz=50., barcode=None,
                 run_settings=None, keyframe_phases=(), group_metadata=None):
        self.config, self.devices, self.output = config, devices, Path(output)
        self.driver, self.camera = devices.arm.driver, devices.camera
        self.hz = hz
        self.run_settings = run_settings
        self.group_metadata = group_metadata
        self.events = None
        self.last_frame_number = None
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.images = queue.Queue(maxsize=64)
        self.keyframe_phases = frozenset(keyframe_phases)
        self.keyframe_started = False
        self.pending_keyframe = None
        self.error = None
        self.created = self.hooks_attached = self.subscribed = False
        self.threads = []
        self.telemetry = self.image_index = self.motor_stream = None
        self.motor_writer = None
        self.sequence = self.image_count = self.invalid_samples = self.dropped_images = 0
        self.frame_numbers = set()
        self.first_sample_at = self.last_sample_at = None
        self.previous_stamps, self.recent = {}, deque(maxlen=200)
        self.state = {"phase": window, "phase_reference_z_m": None, "target": None}
        self.manifest = {"schema_version": 2, "motor_telemetry_contract": MOTOR_TELEMETRY_CONTRACT,
                         "kind": "placement_training_evidence", "window": window,
                         "source_slot": source_slot, "target_slot": target_slot, "barcode": barcode,
                         "backend": getattr(devices.arm, "backend", "unknown"),
                         "joint_order": [f"joint{i}" for i in range(1, 7)],
                         "arm": {k: config["arm"][k] for k in ("model", "firmware", "channel")},
                         "camera_serial": str(config["camera"]["serial"]), "requested_telemetry_hz": hz,
                         "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "recording",
                         "config_fingerprint": config.fingerprint,
                         "torque_meaning": "SDK motor-current estimate; not external contact wrench",
                         "error_meaning": "Command endpoint minus actual; no internal trajectory reference",
                         "depth_meaning": "Phase start flange Z minus actual flange Z; not verified insertion depth",
                         "clock_contract": "camera host-monotonic; CAN Unix stamps converted per-row using host offset",
                         "image_pairing": "Nearest telemetry available at enqueue, not guaranteed nearest offline; retain delta",
                         "label": "unlabeled", "physical_success": None}
        if group_metadata is not None:
            self.manifest.update(group_metadata)
        if self.keyframe_phases:
            self.manifest["keyframe_image_policy"] = {"phases": sorted(self.keyframe_phases), "frames": "first_and_last"}

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"Placement recording failed: {self.error}") from self.error
        if getattr(self.camera, "error", None) is not None:
            raise RuntimeError(f"Placement wrist camera failed: {self.camera.error}")

    def event(self, kind, detail=None):
        if self.events is not None:
            with self.lock:
                self.events.write(dumps({"kind": kind, "detail": detail,
                    "host_monotonic_s": time.monotonic(), "host_unix_s": time.time(),
                    "phase": self.state["phase"]}) + "\n")
                self.events.flush()

    def phase(self, name, reference_z_m=None):
        self.check()
        with self.lock:
            if name != self.state["phase"]:
                self._finish_keyframe_phase()
            self.state.update(phase=name, phase_reference_z_m=reference_z_m, target=None)
            self.event("phase", {"name": name, "reference_z_m": reference_z_m})

    def target(self, kind, value):
        self.check()
        with self.lock:
            if kind == "resolved_joint_endpoint":
                if self.state["target"] is not None:
                    self.state["target"]["joint_endpoint_rad"] = json_value(value)
                    self.event("resolved_joint_endpoint", self.state["target"])
                return
            self.state["target"] = {"kind": kind, "value": json_value(value),
                                    "issued_monotonic_s": time.monotonic()}
            if kind == "joint_endpoint":
                self.state["target"]["flange_endpoint_m_rad"] = self.driver.robot.fk(list(value))
            self.event("arm_command", self.state["target"])

    def _message(self, message, name, offset, now):
        if message is None:
            return {"value": None, "source_unix_s": None, "fresh": False, "advanced": False, "regressed": False}
        stamp = float(message.timestamp)
        value = message.msg.to_dict() if hasattr(message.msg, "to_dict") else message.msg
        previous = self.previous_stamps.get(name)
        self.previous_stamps[name] = stamp
        return {"value": json_value(value), "source_unix_s": stamp,
                "source_monotonic_s": stamp - offset, "age_s": now - stamp,
                "fresh": -.02 <= now - stamp <= .25,
                "advanced": previous is None or stamp > previous,
                "regressed": previous is not None and stamp < previous}

    def sample(self):
        begin = time.monotonic()
        now = time.time()
        offset = now - begin
        robot = self.driver.robot
        with self.lock:
            state = json_value(self.state)
        sources = {"joints": self._message(robot.get_joint_angles(), "joints", offset, now),
                   "flange": self._message(robot.get_flange_pose(), "flange", offset, now)}
        motors = [self._message(robot.get_motor_states(i), f"motor_{i}", offset, now)
                  for i in range(1, 7)]
        gripper = getattr(self.driver, "gripper", None)
        grip = (self._message(gripper.get_gripper_status(), "gripper", offset, now)
                if gripper is not None else None)
        q, pose = sources["joints"]["value"], sources["flange"]["value"]
        valid = all(s["fresh"] and not s["regressed"] for s in [*sources.values(), *motors])
        if grip is not None:
            sources["gripper"] = grip
            valid = valid and grip["fresh"] and not grip["regressed"]
        self.invalid_samples += int(not valid)
        target = state["target"]
        xyz_error = joint_error = angle_error = None
        if target is not None:
            if target["kind"] == "tcp_endpoint" and pose is not None:
                xyz_error = np.asarray(target["value"])[:3] - np.asarray(pose)[:3]
                angle_error = rotation_error_rad(np.asarray(target["value"])[3:], np.asarray(pose)[3:])
            elif target["kind"] == "joint_endpoint" and q is not None:
                joint_error = np.asarray(target["value"]) - np.asarray(q)
                if pose is not None:
                    xyz_error = np.asarray(target["flange_endpoint_m_rad"])[:3] - np.asarray(pose)[:3]
            if target.get("joint_endpoint_rad") is not None and q is not None:
                joint_error = np.asarray(target["joint_endpoint_rad"]) - np.asarray(q)
        depth = (None if pose is None or state["phase_reference_z_m"] is None
                 else state["phase_reference_z_m"] - pose[2])
        row = {"sequence": self.sequence, "host_monotonic_s": begin, "host_unix_s": now,
               "read_end_monotonic_s": time.monotonic(), "host_clock_offset_s": offset,
               **state, "valid_sources": valid, "actual_joint_rad": q, "actual_flange_pose_m_rad": pose,
               "current_a": [None if m["value"] is None else m["value"]["current"] for m in motors],
               "estimated_torque_nm": [None if m["value"] is None else m["value"]["torque"] for m in motors],
               "motor_position_rad": [None if m["value"] is None else m["value"].get("position") for m in motors],
               **unavailable_gripper_motor(),
               "motor_velocity_rad_s": [None if m["value"] is None else m["value"]["velocity"] for m in motors],
               "gripper_state": None if grip is None else grip["value"],
               **gripper_status_fields(None if grip is None else grip["value"]),
               "endpoint_error_xyz_m": xyz_error, "endpoint_error_joint_rad": joint_error,
               "endpoint_orientation_error_rad": angle_error, "phase_descent_m": depth,
               "sources": sources, "motor_sources": motors}
        self.telemetry.write(dumps(row) + "\n")
        self.telemetry.flush()
        if self.motor_writer is not None:
            flat = {key: row[key] for key in ("sequence", "host_unix_s", "host_monotonic_s", "phase", "valid_sources")}
            flat.update(unavailable_gripper_motor())
            for i, motor in enumerate(motors, 1):
                value = motor["value"] or {}
                prefix = f"joint{i}_"
                flat.update({prefix + "source_unix_s": motor["source_unix_s"],
                             prefix + "new_feedback": int(motor["advanced"]),
                             prefix + "motor_position_rad": value.get("position"),
                             prefix + "velocity_rad_s": value.get("velocity"),
                             prefix + "current_a": value.get("current"),
                             prefix + "torque_nm": value.get("torque")})
            value = {} if grip is None else (grip["value"] or {})
            flat.update(gripper_status_fields(value))
            flat.update(gripper_source_unix_s=None if grip is None else grip["source_unix_s"],
                        gripper_new_feedback=None if grip is None else int(grip["advanced"]),
                        gripper_mode=value.get("mode"), gripper_force_n=value.get("force"),
                        gripper_width_m=value.get("value") if value.get("mode") == "width" else None)
            self.motor_writer.writerow(flat)
            self.motor_stream.flush()
        with self.lock:
            self.recent.append((begin, self.sequence))
            if self.first_sample_at is None:
                self.first_sample_at = begin
            self.last_sample_at = begin
            self.sequence += 1
        return row

    def _sample_loop(self):
        try:
            deadline = time.monotonic()
            while not self.stop.is_set():
                self.sample()
                deadline += 1. / self.hz
                now = time.monotonic()
                if deadline < now:
                    deadline = now  # No fake catch-up samples.
                self.stop.wait(max(0., deadline - now))
        except Exception as error:
            self.error = error

    def _enqueue_image(self, image):
        try:
            self.images.put_nowait(image)
        except queue.Full:
            self.dropped_images += 1
            self.error = self.error or RuntimeError("Wrist image queue full; frame dropped")
            return
        frame_number = image[1]["source_frame_number"]
        if frame_number is not None:
            self.frame_numbers.add(frame_number)

    def _finish_keyframe_phase(self):
        if self.pending_keyframe is not None:
            self._enqueue_image(self.pending_keyframe)
            self.pending_keyframe = None
        self.keyframe_started = False

    def image(self, frame):
        try:
            with self.lock:
                if self.stop.is_set():
                    return
                state = json_value(self.state)
                nearest = min(self.recent, key=lambda item: abs(item[0] - frame.timestamp)) if self.recent else None
                item = {"host_monotonic_s": frame.timestamp, "source_frame_number": getattr(frame, "source_frame_number", None),
                        "source_timestamp_ms": getattr(frame, "source_timestamp_ms", None),
                        "phase": state["phase"], "target": state["target"],
                        "nearest_available_telemetry_sequence": None if nearest is None else nearest[1],
                        "telemetry_delta_s": None if nearest is None else nearest[0] - frame.timestamp}
                number = item["source_frame_number"]
                depth = None
                if self.group_metadata is not None:
                    previous = self.last_frame_number
                    item.update(camera_metadata=getattr(frame, "metadata", {}),
                                device_frame_gap=(None if previous is None or number is None or number < previous
                                                  else max(0, number - previous - 1)),
                                device_frame_repeated=(number is not None and number == previous))
                    self.last_frame_number = number
                    if getattr(self.camera, "with_depth", False) and frame.depth_m is not None:
                        depth = frame.depth_m.copy()
                image = (frame.color.copy(), item, depth)
                if item["phase"] in self.keyframe_phases:
                    if self.keyframe_started:
                        # The latest frame represents the end of the wait. Keep it in RAM.
                        self.pending_keyframe = image
                        return
                    self.keyframe_started = True
                self._enqueue_image(image)
        except Exception as error:
            self.dropped_images += 1
            self.error = self.error or error

    def _image_loop(self):
        try:
            while not self.stop.is_set() or not self.images.empty():
                try:
                    pixels, row, depth = self.images.get(timeout=.05)
                except queue.Empty:
                    continue
                name = f"images/{self.image_count:07d}.png"
                if not cv2.imwrite(str(self.output / name), pixels):
                    raise OSError("Wrist PNG write failed")
                if depth is not None:
                    depth_path = f"images/{self.image_count:07d}.depth.npy"
                    np.save(self.output / depth_path, depth, allow_pickle=False)
                    row["aligned_depth"] = {"path": depth_path, "units": "metres",
                                            "valid_pixels": int(np.count_nonzero(np.isfinite(depth) & (depth > 0)))}
                self.image_index.write(dumps({**row, "frame_id": self.image_count, "path": name}) + "\n")
                self.image_index.flush()
                self.image_count += 1
        except Exception as error:
            self.error = error

    def _start(self):
        if not callable(getattr(self.camera, "subscribe", None)):
            raise RuntimeError("Placement recording requires the existing LiveCamera owner")
        self.output.mkdir(parents=True, exist_ok=False)
        self.created = True
        (self.output / "images").mkdir()
        atomic_json(self.output / "manifest.json", self.manifest)
        atomic_json(self.output / "config_snapshot.json", {"profile": self.config.values,
                    "run_settings": self.run_settings,
                    "joint_torque_conversion": {key: self.driver.robot.get_config().get(key)
                                                for key in ("joint_torque_k", "joint_torque_b")}})
        atomic_json(self.output / "labels.json", {"physical_success": None, "segments": [],
                    "note": "Annotate observed contact states and corrections; workflow status is not a label"})
        if self.group_metadata is not None:
            self.events = (self.output / "events.jsonl").open("x", encoding="utf-8")
        self.telemetry = (self.output / "telemetry.jsonl").open("x", encoding="utf-8")
        self.motor_stream = (self.output / "motors.csv").open("x", encoding="utf-8", newline="")
        self.motor_writer = csv.DictWriter(self.motor_stream, fieldnames=[
            "sequence", "host_unix_s", "host_monotonic_s", "phase", "valid_sources",
            *MOTOR_FIELDS, *GRIPPER_MOTOR_FIELDS, *GRIPPER_STATUS_FIELDS, "gripper_source_unix_s",
            "gripper_new_feedback", "gripper_mode", "gripper_width_m", "gripper_force_n"])
        self.motor_writer.writeheader()
        self.image_index = (self.output / "images.jsonl").open("x", encoding="utf-8")
        self.saved_check = getattr(self.driver, "_recording_check", None)
        self.saved_target = getattr(self.driver, "_recording_target", None)
        self.driver._recording_check, self.driver._recording_target = self.check, self.target
        self.hooks_attached = True
        self.subscribed = True
        self.camera.subscribe(self.image)
        self.threads = [threading.Thread(target=self._sample_loop, name="placement-telemetry", daemon=True),
                        threading.Thread(target=self._image_loop, name="placement-images", daemon=True)]
        for thread in self.threads:
            thread.start()
        return self

    def __enter__(self):
        try:
            return self._start()
        except BaseException as error:
            self._shutdown()
            if self.created:
                try:
                    atomic_json(self.output / "manifest.json", {**self.manifest, "status": "incomplete",
                                "data_complete": False, "recording_error": str(error)})
                except Exception:
                    logger.exception("放置记录初始化失败，无法保存异常报告")
            raise

    def _shutdown(self):
        with self.lock:
            self._finish_keyframe_phase()
            self.stop.set()
        if self.subscribed:
            try:
                self.camera.unsubscribe(self.image)
            except Exception as error:
                self.error = self.error or error
        for thread in self.threads:
            if thread.ident is None:
                continue
            thread.join(timeout=5.)
            if thread.is_alive():
                self.error = RuntimeError(f"{thread.name} did not stop")
        if self.hooks_attached:
            self.driver._recording_check, self.driver._recording_target = self.saved_check, self.saved_target
        for stream in (self.telemetry, self.image_index, self.motor_stream, self.events):
            if stream is not None:
                try:
                    stream.close()
                except Exception as error:
                    self.error = self.error or error

    def __exit__(self, error_type, error, traceback):
        self._shutdown()
        complete = self.error is None and self.sequence > 0 and self.image_count > 0 and self.invalid_samples == 0
        self.manifest.update(status="closed" if complete else "incomplete", telemetry_samples=self.sequence,
                             image_frames=self.image_count, invalid_samples=self.invalid_samples,
                             dropped_images=self.dropped_images, data_complete=complete,
                             workflow_error=None if error is None else f"{type(error).__name__}: {error}",
                             recording_error=None if self.error is None else str(self.error),
                             first_sample_monotonic_s=self.first_sample_at, last_sample_monotonic_s=self.last_sample_at,
                             observed_telemetry_hz=(None if self.sequence < 2 else
                                 (self.sequence - 1) / max(1e-9, self.last_sample_at - self.first_sample_at)),
                             unique_image_frame_numbers=len(self.frame_numbers),
                             ended_at_utc=datetime.now(timezone.utc).isoformat())
        try:
            atomic_json(self.output / "manifest.json", self.manifest)
        except Exception:
            if error is None:
                raise
            logger.exception("放置记录结束报告写入失败；保留原始工作流异常")
        if error is None:
            self.check()
            if not complete and (self.group_metadata is None or not self.sequence or not self.image_count):
                raise RuntimeError(f"Incomplete placement recording: {self.output}")


@contextmanager
def record_placement(config, settings, devices, output, **metadata):
    options = recording_options(settings)
    if not options["enabled"]:
        yield None
        return
    with PlacementRecorder(config, devices, output, hz=options["telemetry_hz"],
                           run_settings=settings, **metadata) as recorder:
        yield recorder


def placement_phase(devices, name, reference_z_m=None):
    recorder = getattr(devices, "placement_recorder", None)
    if recorder is not None:
        recorder.phase(name, reference_z_m)
