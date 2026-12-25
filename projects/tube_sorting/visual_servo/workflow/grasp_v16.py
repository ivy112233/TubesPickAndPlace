"""Run the private V1.6 source-grasp sequence without any placement stage."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import threading

from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.hardware.ownership import DeviceLease
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.config import DEFAULT_ROOT

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


DEFAULT_SETTINGS = DEFAULT_ROOT / "config/grasp_v16.yaml"


def make_arguments(slot: str, path: Path, *, observe_only: bool = False,
                   align_only: bool = False, show: bool = True,
                   speed_percent: int | None = None) -> argparse.Namespace:
    """Map the V4 operator syntax to disabled-placement V1.6 arguments."""
    from tube_sorting.common.vision.grasp.v16 import grasp_interpolated

    defaults = Path(grasp_interpolated.__file__).with_name("argument_defaults.json")
    values = json.loads(defaults.read_text())
    values.update(config=str(Path(path).resolve()), box=1, slot=slot.upper(),
                  observation_only=observe_only, approach_servo_only=align_only,
                  high_only=False, high_descend_only_mm=None, descend_servo_only_mm=None,
                  place_only=False, place_box=None, place_slot=None, place_servo_only=False,
                  side_place_servo=False, no_place_servo=False, fake=False,
                  auto_retry=False, max_retries=0, verbose_terminal=True, show=show,
                  grasp_travel_speed_percent=speed_percent,
                  grasp_approach_speed_percent=speed_percent)
    if speed_percent is not None and (type(speed_percent) is not int or not 1 <= speed_percent <= 30):
        raise ValueError("V1.6 grasp approach speed must be an integer in 1..30")
    return argparse.Namespace(**values)


def run(config, slot: str, output: Path, *, settings_path: Path = DEFAULT_SETTINGS,
        observe_only: bool = False, align_only: bool = False, show: bool = True,
        speed_percent: int | None = None) -> dict:
    """Own one device lease; freeze legacy inputs and preserve hold-only exits."""
    from tube_sorting.common.vision.grasp.v16 import grasp_interpolated as legacy
    from tube_sorting.common.vision.grasp.v16.configuration import load_config
    from tube_sorting.common.vision.grasp.v16.execution_hooks import ExecutionHooks, installed_execution_hooks

    if observe_only and align_only:
        raise ValueError("Observation and alignment modes are mutually exclusive")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Run output already exists: {output}")
    args = make_arguments(slot, settings_path, observe_only=observe_only,
                          align_only=align_only, show=show, speed_percent=speed_percent)
    report = {"kind": "grasp_only_run", "schema_version": 1,
              "pipeline": "v1_6_grasp", "mode": "execute", "slot": slot.upper(),
              "operation": "observe_only" if observe_only else "align_only" if align_only else "grasp_only",
              "output": str(output), "phase": "preflight", "status": "running",
              "hardware_operated": False, "physical_outcome": "unverified",
              "placement_executed": False, "cleanup": []}
    lease = None

    def stage(name):
        report["phase"] = name
        atomic_json(output / "run_report.json", report)

    def hardware(device):
        if device is not None:
            report["hardware_operated"] = True
            if getattr(device, "can_transport", None):
                report["can_transport"] = device.can_transport

    try:
        settings = load_config(args.config)
        if (settings["camera"]["serial"] != config["camera"]["serial"]
                or settings["arm"]["channel"] != config["arm"]["channel"]
                or settings["arm"].get("model") != "piper_x"
                or str(settings["arm"].get("firmware", "")).lower() != "v189"):
            raise ValueError("Legacy grasp camera/CAN/model must match the active Piper X/v189 profile")
        if settings["arm"].get("startup_reset", False):
            raise ValueError("Grasp startup must not reset the controller")
        report["settings_source"] = file_reference(settings_path)
        report["settings"] = deepcopy(settings)
        g = settings["grasp"]
        logger.debug(f"[grasp-mode] V1.6 source grasp; tracking={g['target_follow']['tracking_method']}; "
              "high-view verification -> multi-frame mouth -> Jacobian XY servo -> "
              + ("stop before pick" if align_only else "contact-verified pick and high retract"))
        logger.debug(f"[grasp-speed] V1.6 high={speed_percent or g['live_motion_speed_percent']}% "
              f"approach={speed_percent or g['target_follow']['continuous_descent_speed_percent']}% "
              f"XY servo={g['approach_servo']['motion_speed_percent']}%")
        # The original runner creates a new run directory after its preflight.
        lease = DeviceLease(config)
        hooks = ExecutionHooks(on_stage=stage, on_hardware=hardware,
                               cancel_event=threading.Event())
        with installed_execution_hooks(hooks):
            exit_code = legacy._run_impl(args, run_directory=output)
        result = json.loads((output / "result.json").read_text())
        report["legacy_result"] = file_reference(output / "result.json")
        report["cleanup"].extend(result.get("cleanup", []))
        for key in ("failure_hold", "final_hold"):
            if key in result:
                report[key] = result[key]
        if exit_code == 0 and result["outcome"] == "PASS":
            report.update(status="cleanup_failed" if report["cleanup"] else "completed", phase="finished")
        else:
            report["status"] = "interrupted" if result.get("interrupted") else "failed"
            report["error"] = {"category": "operator" if result.get("interrupted") else "grasp",
                               "code": "v1_6_grasp_failed", "phase": report["phase"],
                               "message": result.get("reason", "Legacy grasp failed")}
    except (Exception, KeyboardInterrupt) as error:
        logger.error("%s: %s", type(error).__name__, error)
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = {"category": "grasp", "code": "v1_6_startup_failed",
                           "phase": report["phase"], "message": str(error)}
    finally:
        if lease is not None:
            try:
                lease.close()
            except Exception as error:
                logger.error("%s: %s", type(error).__name__, error)
                report["cleanup"].append({"resource": "device_lease", "error": str(error)})
                if report["status"] == "completed":
                    report["status"] = "cleanup_failed"
        # Preflight failures also get a new, reviewable report.
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "run_report.json", report)
    return report
