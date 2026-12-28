"""Grid02 station access, motion guards and source identity."""
from __future__ import annotations

import hashlib
import json
import sys
import time

import cv2
import numpy as np

from .grid_adapter import (ROOT, HAND_EYE, LOCAL_SPEED, distance, read, require, H, wrap, guard_pose,
                          save, verify_start, digest)
from .weights import identity
from tube_sorting.common.source_tree import source_files
from .station import Rig, binding
from tube_sorting.common.hardware.slot_approach import SlotApproachDevices
from . import observation
from tube_sorting.common.hardware.piper import PiperAdapter
from tube_sorting.common.hardware.slot_approach import (camera_contract, color_intrinsics,
                                                    validate_calibration)


class DryRig(Rig):
    def is_set(self):
        if (ROOT / "STOP").exists():
            self.set()
        return super().is_set()


class DryDevices(SlotApproachDevices):
    """Validate the current start and the associated first route before enabling."""
    moving = False

    def connect_at_rest(self, rig, link, *, parked=False):
        cfg = self.config
        require((cfg["arm"]["model"], cfg["arm"]["firmware"]) == ("piper_x", "v189"),
                "Unexpected arm profile")
        rig.check()
        require(rig.config is cfg and rig.wrist.serial == cfg["camera"]["serial"],
                "Wrong leased camera")
        self.camera, self.borrowed_wrist = rig.wrist, True
        intrinsics = color_intrinsics(self.camera, self.camera.capture(), cfg["camera"])
        validate_calibration(read(HAND_EYE), camera_contract(cfg, intrinsics), require_same_target=False)
        rig.check()
        self.arm = PiperAdapter(cfg, cancel=rig)
        driver = self.arm.driver
        require(driver.can_transport == link, "Unexpected tube CAN")
        # PiperAdapter.connect would enable immediately. Only open the V4
        # feedback connection here. Do not reset or issue any target.
        driver.connect()
        driver.wait_for_joints_still()
        if parked:
            return read_state(rig, self)
        return start_sample(rig, self, cfg)

    def enable_at_rest(self, rig, link, initial, *, parked=False, resume=None):
        cfg = self.config
        driver = self.arm.driver
        if parked:
            current = read_state(rig, self)
            observation.check_departure(cfg, observation.PiperModel(cfg), *current, resume)
        else:
            current = start_sample(rig, self, cfg)
        unchanged(initial, current)
        require(binding() == link, "Tube CAN changed")
        rig.check()
        driver.prepare_gripper(speed_percent=LOCAL_SPEED, payload_level=cfg["arm"]["payload"],
                               reset_controller=False)
        driver._recording_check = rig.check


def unchanged(initial, current, *, check_width: bool = True) -> None:
    d, r = distance(initial[0], current[0])
    require(d < .001 and r < .006 and np.max(np.abs(initial[1] - current[1])) < .005
            and (not check_width or abs(current[2] - initial[2]) < .0015), "Moved while checking path")


def versions():
    result = {p.name: digest(p) for p in sorted(ROOT.glob("*.py"))
              if not p.name.startswith("test_") and p.name != "conftest.py"}
    station = {str(p.relative_to(ROOT.parent)): digest(p)
               for p in source_files()}
    result["station"] = hashlib.sha256(json.dumps(station, sort_keys=True).encode()).hexdigest()
    for name, directory, patterns in (
        ("calibration", ROOT / "calibration", ("*.py", "*.json")),
        ("config", ROOT.parent / "config", ("*.yaml", "*.json")),
    ):
        paths = {str(p.relative_to(directory)): digest(p)
                 for pat in patterns for p in directory.rglob(pat) if p.name != "registration.json"}
        require(paths, "Missing " + name)
        result[name] = hashlib.sha256(json.dumps(paths, sort_keys=True).encode()).hexdigest()
    from .vision import GEOMETRY
    result["optics"] = [digest(HAND_EYE), digest(GEOMETRY)]
    return dict(source=result, actor=identity())


def compare_paths(reference, current):
    delta = current - reference
    require(delta.shape == (H, 6) and np.max(np.linalg.norm(delta[:, :3], axis=1)) < .004
            and np.max(np.linalg.norm(wrap(delta[:, 3:]), axis=1)) < .02,
            "Live targets diverge from recorded path")


def prompt(phrase):
    import termios
    require(sys.stdin.isatty() and sys.stdout.isatty(), "须在现场交互终端确认")
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    message = f"输入 {phrase} 继续" if phrase else "现场核实后按回车启动机械臂"
    require(input(f"{message}，其他输入取消 > ") == phrase, "已取消")


def joint_guard(cfg, q):
    limits = np.asarray(cfg["arm"]["joint_limits_rad"])
    require(q.shape == (6,) and np.isfinite(q).all()
            and np.minimum(q - limits[:, 0], limits[:, 1] - q).min() > .008, "Joint limit")


def read_state(rig, device):
    rig.check()
    if device.guard is not None:
        device.guard.raise_if_failed()
    snap = device.snapshot()
    now = time.time()
    require(all(-.02 <= now - float(snap.source_stamps[k]) <= .25 for k in ("joint", "tcp", "gripper")),
            "Stale arm or jaw feedback")
    return snap.tcp_pose.copy(), snap.joint_rad.copy(), snap.gripper_m


def start_sample(rig, device, cfg):
    p, q, w = read_state(rig, device)
    verify_start(cfg, p, q, w)
    guard_pose(p, True)
    joint_guard(cfg, q)
    return p, q, w


def register(rig, device, out):
    path = out / "observation"
    device.capture(path)
    f = read(path / "frame.json")
    require(f["quality"]["stationary"], "Observation must be stationary")
    side = rig.closest(f["image_host_monotonic_s"], f["image_device_timestamp_ms"])
    rgb = cv2.cvtColor(cv2.imread(str(path / "wrist_original.png")), cv2.COLOR_BGR2RGB)
    marks = rig.survey.register(rgb, cv2.cvtColor(side.color, cv2.COLOR_BGR2RGB), f["T_base_flange"], out)
    save(out / "survey.json", marks)
