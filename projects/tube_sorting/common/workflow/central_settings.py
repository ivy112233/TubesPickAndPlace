"""Read central-marker station settings without importing an operator script."""
import json

import yaml

from tube_sorting.common.calibration.camera.records import checked_reference
from .central_heights import BASE_RISE_MM, GRASP_VIEW_X_SHIFT_MM, GRIP_Z_MM, SERVO_Z_M
from .central_hover import loaded_transfer_speed_percent, transfer_height_m
from .config import Config, DEFAULT_ROOT
from .cycle_settings import load_settings
from .grasp_settings import validate_settings


def central_config(args):
    options = yaml.safe_load((DEFAULT_ROOT / "config/central_grasp.yaml").read_text())
    options.update(servo_flange_z_m=SERVO_Z_M, base_rise_mm=BASE_RISE_MM)
    if getattr(args, "base_forward_75mm", False):
        options["observation_x_shift_mm"] = GRASP_VIEW_X_SHIFT_MM
    # Historical runs supply the observation pose, never the current image region.
    default_roi = options.pop("center_marker_roi")
    roi = args.center_marker_roi if args.center_marker_roi is not None else default_roi
    if getattr(args, "select_roi", False):
        roi = None
    if args.observation_run:
        root = args.observation_run.resolve()
        report = json.loads((root / "run_report.json").read_text())
        recorded_shift = report["settings"].get("observation_x_shift_mm", 0)
        if recorded_shift != options.get("observation_x_shift_mm", 0):
            raise ValueError("观察记录与本次底座前移设置不一致")
        if (report["status"] != "completed" or report["phase"] != "observed_only_no_approach"
                or report["coarse_target"]["source_pose_method"] != "central_aruco"):
            raise ValueError("请指定成功的中央码 --observe-only 目录")
        options["refine_rack"] = report["settings"].get("refine_rack", False)
        pose_path = checked_reference(report["observation_2"], root)
        if recorded_shift and (
                pose_path != (DEFAULT_ROOT / "data/grasp_observation_2.json").resolve()
                or report["settings"].get("base_rise_mm") != BASE_RISE_MM
                or not options["refine_rack"]
                or report["coarse_target"].get("refinement", {}).get("status") != "refined"):
            raise ValueError("前移后必须使用已通过精定位的内置观察位 2 记录")
        options["observation_2_path"] = str(pose_path)
    elif args.observation_2:
        options["observation_2_path"] = str(args.observation_2.resolve())
    if roi is None and not args.observe_only:
        raise ValueError("手动框选仅用于 --observe-only")
    options["roi"] = roi
    options["refine_rack"] = args.refine_rack or options.get("refine_rack", False)
    if args.grip_z_mm is not None:
        options["grip_flange_z_m"] = args.grip_z_mm / 1000
    if args.grasp_only:
        if args.grip_force_n in (1., 1.5):
            # Explicit fixed-width diagnostics only. Never selected by the transfer CLI.
            options["grip_force_n"] = args.grip_force_n
        else:
            from tube_sorting.common.workflow.central_grip import force_settings
            options.update(force_settings(options))
        if args.grip_width_mm is not None:
            options["grip_width_m"] = round(args.grip_width_mm / 1000, 6)
    z = options["servo_flange_z_m"]
    grip_z = options["grip_flange_z_m"]
    if args.grasp_only and (grip_z is None or not 0 < grip_z < z):
        raise ValueError("需用 --grip-z-mm 指定已核实的闭爪法兰高度（毫米），应低于伺服位")
    if not args.grasp_only:
        options["grip_flange_z_m"] = None
    config = Config.load(overrides={
        "observation": {"rack_geometry_path": "data/geometry/central_aruco/rack_geometry_m.json"},
        "central_grasp": options,
    })
    if roi is not None:
        x, y, w, h = roi
        if (min(x, y) < 0 or min(w, h) <= 0 or x + w > config["camera"]["width"]
                or y + h > config["camera"]["height"]):
            raise ValueError("中央码区域必须在腕部原图内")
    return config


def grasp_settings(args, config_loader=central_config, cycle_loader=load_settings,
                   validate=validate_settings) -> tuple:
    args.observe_only = False
    args.grasp_only = args.refine_rack = True
    args.grip_z_mm, args.grip_force_n, args.grip_width_mm = GRIP_Z_MM, None, None
    config = config_loader(args)
    print(f"持管高位转运速度 {loaded_transfer_speed_percent(config)}%")
    settings = cycle_loader(config, config.path("config/observation2_cycle.yaml"))
    print(f"抓取初始开度 {settings['grasp']['grip_width_m'] * 1000:g} mm，"
          f"反馈目标 {settings['grip_force_n']:g} N，最小指令 {settings['grip_min_width_m'] * 1000:g} mm。")
    settings["refine_rack"] = True
    if args.base_forward_75mm:
        settings["observation_x_shift_mm"] = config["central_grasp"]["observation_x_shift_mm"]
    height = transfer_height_m(config)
    settings["grasp"]["lift_m"] = height - settings["grip_flange_z_m"]
    validate(settings)
    if "profile" not in settings["grasp_reference"]:
        raise ValueError(f"请先用 run_central_grasp.py --teach 在法兰 Z={settings['target_flange_z_m'] * 1000:g} mm 重新示教管口中心")
    return config, settings, height
