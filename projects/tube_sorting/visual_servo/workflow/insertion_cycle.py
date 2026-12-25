"""Insertion-teaching handoff and rack selection for the continuous cycle."""

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.hardware.insertion_teaching import check_live_feedback
from tube_sorting.common.recording.insertion_capture import record_group
from tube_sorting.common.recording.storage import atomic_json, dumps, json_value
from tube_sorting.common.kinematics.kinematics import vertical_pose
from . import insertion_teaching as teaching
from tube_sorting.common.workflow.errors import ExecutionCancelled, TaskError
from .insertion_batch import collect_batch
from tube_sorting.common.workflow.types import ROW_LABELS, slot_indices


def rack_states(directory: Path, box: int) -> dict[str, bool | None]:
    data = json.loads((directory / f"box{box}" / "occupancy.json").read_text())
    return {row["slot"]: row.get("occupied") if not row.get("review_reasons") else None
            for row in data["slots"]}


def isolated_empty(slot: str, rack: dict[str, bool | None]) -> bool:
    row, col = slot_indices(slot)
    return all(rack.get(f"{ROW_LABELS[r]}{c+1}") is False
               for r, c in ((row, col), (row-1, col), (row+1, col), (row, col-1), (row, col+1))
               if 0 <= r < len(ROW_LABELS) and 0 <= c < 10)


def eligible_target(slot: str, rack: dict[str, bool | None]) -> bool:
    return slot_indices(slot)[0] > 0 and isolated_empty(slot, rack)


def choose_pair(directory: Path, *, target_slot: str | None = None) -> tuple[str, str] | None:
    source, target = rack_states(directory, 1), rack_states(directory, 2)
    occupied = [slot for slot, present in source.items() if present is True]
    available = [slot for slot in target if (target_slot is None or slot == target_slot)
                 and eligible_target(slot, target)]
    if occupied and available:
        return random.choice(occupied), random.choice(available)
    return None


def verify_pair(directory: Path, source: str, target: str) -> None:
    if rack_states(directory, 1).get(source) is not True or not eligible_target(target, rack_states(directory, 2)):
        raise TaskError("recognition", "random_pair_occupancy_changed",
                        "最新观察中抓取槽或放置槽的占用条件已改变")


def latest_training_episode(root: Path) -> Path | None:
    if not root.exists():
        return None
    episodes = [path for path in root.iterdir()
                if path.is_dir() and not path.is_symlink() and path.name.startswith("episode")
                and path.name[7:].isascii() and path.name[7:].isdigit()]
    return max(episodes, key=lambda path: int(path.name[7:]), default=None)


def reserve_training_episode(root: Path) -> Path:
    """Reserve the next output episode even when another GUI process is running."""
    root.mkdir(parents=True, exist_ok=True)
    latest = latest_training_episode(root)
    number = int(latest.name[7:]) + 1 if latest is not None else 1
    while True:
        episode = root / f"episode{number}"
        try:
            episode.mkdir()
            return episode
        except FileExistsError:
            number += 1


def discard_training_episode(root: Path, runs_root: Path, expected: Path) -> None:
    """Trash the confirmed latest episode and any associated failed round."""
    episode = latest_training_episode(root)
    if episode is None or episode != expected:
        raise ValueError("最新连续纠偏记录已变化，请重新确认")
    targets = []
    status = episode / "run_status.json"
    if status.is_file():
        raw = Path(json.loads(status.read_text())["raw_output"]).resolve()
        run = raw.parent
        if (run.parent != runs_root.resolve() or not run.name.endswith("_continuous_insertion")
                or not raw.name.startswith("round_") or not raw.name[6:].isdigit()):
            raise ValueError("原始记录路径不属于连续纠偏任务")
        if raw.is_dir():
            manifest = run / "run_report.json"
            records = json.loads(manifest.read_text())["rounds"]
            if not any(row.get("training_episode") == str(episode) and row.get("output") == str(raw)
                       for row in records):
                raise ValueError("原始记录与所选轮次不匹配")
            targets.append(run if set(run.iterdir()) == {raw, manifest} else raw)
    targets.append(episode)
    for path in targets:
        result = subprocess.run(["gio", "trash", "--", str(path)], capture_output=True, text=True)
        if result.returncode:
            raise OSError(result.stderr.strip() or f"无法移到回收站：{path}")


def publish_training_episode(episode: Path, exported: Path) -> Path:
    """Keep the original export intact until the persistent copy is published."""
    with TemporaryDirectory(dir=episode) as staging:
        saved = Path(staging) / "training"
        shutil.copytree(exported, saved)
        destination = episode / "training"
        manifest = json.loads((saved / "manifest.json").read_text())
        atomic_json(saved / "manifest.json", {**manifest, "output": str(destination)})
        saved.rename(destination)
        return destination


def prepare(config, settings: dict) -> tuple[dict, dict, dict]:
    profile = config.path(settings["cycle"].get("insertion_teaching_path", "config/insertion_teaching.yaml"))
    teaching_settings, options = teaching.load_settings(config, profile)
    if not options["batch"]["enabled"]:
        raise ValueError("连续纠偏需要启用插入示教的批量偏移/恢复流程")
    origin = settings["cycle"].get("insertion_capture_mode", "induced_offset")
    if origin not in {"routine", "induced_offset"}:
        raise ValueError("insertion_capture_mode must be routine or induced_offset")
    # Each automatic loading deposits one tube after its insertion attempts.
    options["batch"] = {**options["batch"], "rounds": 1}
    options.update(grip_width_m=settings["grasp"]["grip_width_m"],
                   transit_speed_percent=settings["speed_percent"], terminal_keyboard=False,
                   auto_seat=True, visual_seed_first=True, compact_training=True, trial_origin=origin,
                   training_adjustment_plane=True,
                   training_plane_tolerance_m=config["arm"]["motion_position_tolerance_m"])
    return teaching_settings, options, teaching.preflight(config, teaching_settings, options)


def capture_group(config, settings, devices, output, calibration, profile, source_slot, target_slot):
    options = profile[1]
    return record_group(config, settings, devices, output / "raw_capture", calibration,
                        source_slot=source_slot, target_slot=target_slot, hz=options["telemetry_hz"],
                        origin=options.get("trial_origin", "induced_offset"))


def correct(config, devices, saved: dict, output: Path, prepared: tuple, operator, *,
            source_slot: str):
    """Run the existing paired collector with the already-grasped tube."""
    settings, profile_options, preflight = prepared
    options = profile_options.copy()
    session = output / "insertion_teaching"
    session.mkdir()
    center = vertical_pose(saved["flange_pose_m_rad"])
    center[2] = options["safe_flange_z_m"]
    alignment = file_reference(output / "destination/aligned_pose.json")
    report = {"schema_version": 3, "program": "insertion_teaching",
              "collection_mode": "batch_noise_recovery", "training_objective": "xy_offset_regression",
              "slot": saved["slot"], "source_slot": source_slot, "output": str(session),
              "status": "running", "attempts": [], "options": options, "preflight": preflight,
              "aligned_pose": alignment, "reused_alignment": alignment, "hardware_operated": True,
              "physical_success": None, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "commanded_grip_width_m": profile_options["grip_width_m"],
              "raw_recording": "../raw_capture"}
    atomic_json(session / "center_reference.json", {"center_flange_pose_m_rad": center,
                                                    "alignment_record": alignment})
    recorder = getattr(devices, "placement_recorder", None)
    if recorder is None:
        report.pop("raw_recording")
    else:
        report.update(group_id=recorder.manifest["group_id"], session_id=recorder.manifest["session_id"])
    previous_check = devices.vision_check
    previous_stale_s = devices.guard.stale_s
    devices.vision_check = lambda: check_live_feedback(devices)
    devices.guard.stale_s = .25
    try:
        with (session / "events.jsonl").open("x", encoding="utf-8") as stream:
            def emit(kind, detail=None):
                stream.write(dumps({"kind": kind, "detail": detail, "host_monotonic_s": time.monotonic(),
                                    "host_unix_s": time.time(),
                                    "attempt_index": len(report["attempts"]) or None}) + "\n")
                stream.flush()
                if getattr(devices, "placement_recorder", None) is not None:
                    devices.placement_recorder.event(kind, {"attempt_index": len(report["attempts"]) or None,
                                                            "detail": detail})

            check_live_feedback(devices)
            devices.check()
            held = devices.snapshot()
            if not np.isfinite(held.gripper_m) or not 0 < held.gripper_m <= .07:
                raise TaskError("placement", "insertion_grip_width_invalid", "抓取后的实测夹爪开度无效")
            # Grasp mode may stop against the tube above the requested width.
            options["grip_width_m"] = float(held.gripper_m)
            report["initial_held_feedback"] = json_value(held)
            report["trial_origin"] = options.get("trial_origin", "induced_offset")
            teaching.set_phase(devices, emit, "loaded_transfer_high")
            if not options.get("visual_seed_first"):
                teaching.transfer_high(devices, config, options, center, session)
            endpoint = collect_batch(config, settings, options, devices, saved["slot"], session,
                                     report, emit, center, operator=operator, handoff=True)
            if endpoint is None:
                if report["status"] == "interrupted":
                    raise ExecutionCancelled(report["end_reason"])
                raise TaskError("placement", "insertion_not_confirmed", report.get("end_reason", "试插未确认落座"))
            return endpoint
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="interrupted" if teaching.interrupted(error) else "failed",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        devices.vision_check = previous_check
        devices.guard.stale_s = previous_stale_s
        report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(session / "session.json", report)


def review_wrist(devices, output: Path, slot: str, stage: str, operator) -> dict:
    """Save a stationary wrist pair and an independently observed verdict."""
    from tube_sorting.common.vision.observation.target_projection import project_target
    from tube_sorting.common.recording.placement import placement_phase

    directory = output / "placement_press" / stage
    placement_phase(devices, stage)
    frame = Path(devices.capture_projection_pair(directory))
    frame_record = json.loads(frame.read_text())
    prior = json.loads((output / "destination/target_prior.json").read_text())
    if prior["slot"] != slot:
        raise ValueError("Wrist review target differs from placement target")
    projection = project_target(prior, frame, directory / "projection")
    position = devices.snapshot().tcp_pose
    record = {"stage": stage, "target_slot": slot, "verdict": "unknown",
              "frame": str(frame.relative_to(output)), "image": str((directory / "wrist_original.png").relative_to(output)),
              "host_monotonic_s": frame_record["image_host_monotonic_s"],
              "source_frame_number": frame_record.get("image_frame_number"),
              "T_base_flange": projection["T_base_flange"], "target_pixel_uv": projection["pixel_uv"],
              "projection_state": projection["status"], "tube_top_relative_height_m": None,
              "upright_in_target_cell": None}
    atomic_json(directory / "observation.json", record)
    if projection["status"] == "in_frame":
        if devices.on_status:
            devices.on_status(phase=f"腕部复核 盒2 {slot}",
                              wrist_review_overlay=str(directory / "projection/target_overlay.png"))
        answer = operator(stage, lambda: devices.verify_pose(position))
        if stage == "pre_press" and answer in {"correct", "wrong", "unknown"}:
            record["verdict"] = answer
        elif stage == "final_inspection" and answer in {"seated", "high", "misplaced", "unknown"}:
            record["verdict"] = answer
            record["upright_in_target_cell"] = (None if answer == "unknown" else answer in {"seated", "high"})
        record["verdict_monotonic_s"] = time.monotonic()
        record["verdict_source"] = "operator_wrist_observation"
    atomic_json(directory / "observation.json", record)
    recorder = getattr(devices, "placement_recorder", None)
    if recorder is not None:
        recorder.event("wrist_inspection", record)
    return record


def export_training(session: Path, cycle: dict) -> dict:
    """Export each loading separately after the cycle has closed its devices."""
    from tube_sorting.common.recording.insertion_dataset import export_session

    path = session / "session.json"
    report = json.loads(path.read_text())
    press_path = session.parent / "placement_press/result.json"
    press = json.loads(press_path.read_text()) if press_path.exists() else {}
    report["placement_handoff"] = json_value({
        "correct_cell": press.get("correct_cell", "unknown"),
        "press_execution": press.get("press_execution", "skipped"),
        "final_seating": press.get("final_seating", "unknown"),
        "pre_press_observation": press.get("pre_press_observation"),
        "final_inspection": press.get("final_inspection"),
        "press_result_path": str(press_path) if press else None,
        "context": {key: str(session.parent / relative) for key, relative in {
            "rack_prior": "destination/target_prior.json",
            "pre_insertion_occupancy": "destination/occupancy",
            "wrist_overview": "destination/observation_1",
            "alignment": "destination/aligned_pose.json",
        }.items() if (session.parent / relative).exists()},
        "cycle_status": cycle["status"], "release_command_started": cycle["release_command_started"],
        "placement_executed": cycle["placement_executed"], "placement_state": cycle.get("placement_state"),
    })
    atomic_json(path, report)
    try:
        report["dataset_export"] = export_session(session, session / "training")
    except Exception as error:
        report["dataset_export"] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    atomic_json(path, report)
    return report["dataset_export"]
