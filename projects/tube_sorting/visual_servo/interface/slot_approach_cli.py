"""Offline replay or physical approach followed by lower-boundary detection."""

import argparse
import json
from pathlib import Path
import signal

from tube_sorting.common.workflow.central_heights import ALIGN_Z_M, BASE_RISE_MM, SURVEY_X_SHIFT_MM, observation_target
from tube_sorting.common.workflow.config import Config, DEFAULT_ROOT
from ..workflow.slot_approach import load_settings, run
from tube_sorting.common.workflow.types import slot_indices
from tube_sorting.common.recording.paths import output_directory

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def show_target(path, *, projection_only=False):
    """Show the saved snapshot after camera/CAN cleanup; no device access."""
    import tkinter as tk

    window = tk.Tk()
    try:
        window.title("V4 槽面Z=0中心投影— Esc/Q 关闭" if projection_only else "V4 放置伺服结果— Esc/Q 关闭")
        image = tk.PhotoImage(file=str(path))
        tk.Label(window, image=image).pack()
        tk.Label(window, text=("黄色十字=所选槽位在架体Z=0平面的中心预测；不是管口顶部，也不是边界检测点"
                               if projection_only else
                               "绿=检测下边界中点；黄=夹爪中心；红=示教期望点；以报告对准状态为准")).pack()
        for key in ("<Escape>", "q", "Q"):
            window.bind(key, lambda event: window.destroy())
        window.mainloop()
    finally:
        try:
            window.destroy()
        except tk.TclError:
            pass


def main(argv=None, *, auto_source: str | None = None):
    parser = argparse.ArgumentParser(description="双码双盒观察、目标槽 TCP 粗接近与到位下边界中点检测")
    parser.add_argument("target_slot", nargs="?", help="目标槽，例如 F3；单参数模式会实际运动并显示检测图")
    parser.add_argument("--slot", help="盒 2 空槽号，例如 F3")
    parser.add_argument("--central-placement", action="store_true",
                        help="中央码空爪放置检查，观察位3重新定位后到盒2空槽上方检查边界，不插管")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--teach", action="store_true", help="中央码空爪 WASD 示教，自动检测下边界")
    parser.add_argument("--with-tube", action="store_true",
                        help="仅配合 --teach，在目标上方按 G 夹住支托的空管，按 O 原位张爪，再空爪采图")
    action.add_argument("--align-only", action="store_true", help="中央码空爪 XY 视觉伺服，保存对准位姿后停止")
    parser.add_argument("--reference", type=Path, help="--align-only 使用的 placement_reference.json")
    parser.add_argument("--step-mm", type=float, help="--teach 单步毫米，默认 0.5")
    parser.add_argument("--config", type=Path, help="V4 run_profile.yaml")
    parser.add_argument("--settings", type=Path, default=DEFAULT_ROOT / "config/slot_approach.yaml")
    parser.add_argument("--output", type=Path, help="新结果目录；省略时按北京时间自动命名")
    parser.add_argument("--observe-only", action="store_true",
                        help="移动到观察位后只采图、双码 PnP、输出两层投影点；保持观察位")
    parser.add_argument("--center-marker-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="中央码初定位和试管架视觉精定位，指定原图中仅包含中间码的区域")
    parser.add_argument("--observation-pose", type=Path,
                        help="中央单码实机观察使用的新示教记录（--save-observation 生成）")
    parser.add_argument("--observation-position", choices=("1", "3"),
                        help="中央码全局观察位，使用 GUI 保存的关节目标，速度 10%%")
    parser.add_argument("--base-forward-75mm", action="store_true",
                        help="底座沿 +X 前移 75 mm 后的观察位 3，支持全局观察和中央码空爪对准")
    parser.add_argument("--check-occupancy", action="store_true",
                        help="中央码观察时闭合空爪，采图后检查两盒占用，不接近槽位")
    parser.add_argument("--coarse-only", action="store_true",
                        help="到指定槽的粗位置后，只采图投影槽面Z=0中心；跳过检测、伺服、人工装配流程")
    parser.add_argument("--show-target", action="store_true", help="结束并释放设备后弹窗显示到位标记图")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="连接设备并执行实际运动")
    mode.add_argument("--replay-observation", type=Path,
                      help="离线处理已有观察目录并检查路径，不连接相机或 CAN")
    mode.add_argument("--replay-placement", type=Path,
                      help="离线复核中央码空爪检查目录的观察图和到位近景，不连接设备")
    args = parser.parse_args(argv)
    if args.base_forward_75mm and not (args.execute and (
            (args.observe_only and args.observation_position == "3")
            or (args.central_placement and args.align_only))):
        parser.error("--base-forward-75mm 仅用于实机观察位 3 或中央码空爪对准")
    if args.with_tube and not args.teach:
        parser.error("--with-tube 只允许用于 --teach")
    if (args.teach or args.align_only) and not (args.central_placement and args.execute):
        parser.error("--teach 和 --align-only 需要 --central-placement --execute")
    if args.align_only != (args.reference is not None):
        parser.error("--align-only 和 --reference 必须一起使用")
    if args.step_mm is not None and (not args.teach or not .1 <= args.step_mm <= 5.):
        parser.error("--step-mm 仅用于 --teach，范围 0.1 至 5 毫米")
    if args.replay_placement is not None:
        if not args.central_placement:
            parser.error("--replay-placement 只用于 --central-placement")
        args.replay_observation = args.replay_placement / "observation"
    if args.central_placement:
        if (not args.slot or args.target_slot or args.observe_only or args.check_occupancy
                or args.coarse_only or args.observation_pose or args.observation_position == "1"
                or args.show_target):
            parser.error("--central-placement 需 --slot 槽号，独立执行空爪检查，仅支持观察位3")
        args.observation_position = "3"
        args.center_marker_roi = args.center_marker_roi or [280, 180, 120, 120]
    elif args.observation_position or args.check_occupancy:
        if not args.observe_only or args.center_marker_roi is None or args.observation_pose:
            parser.error("全局双盒检查需 --observe-only 和 --center-marker-roi，不能指定自定义示教位")
        if args.execute and not args.observation_position:
            parser.error("实机全局检查请指定 --observation-position 1 或 3")
    if args.target_slot is not None:
        if args.slot is not None or args.observe_only or args.replay_observation is not None:
            parser.error("位置槽号只用于实机接近；不要与 --slot、--observe-only 或回放混用")
        args.slot, args.execute, args.show_target = args.target_slot, True, True
    if not args.execute and args.replay_observation is None:
        parser.error("请提供目标槽号（实机运行），或显式选择 --execute / --replay-observation")
    if args.coarse_only and (args.observe_only or args.replay_observation is not None):
        parser.error("--coarse-only 需要实机目标槽接近，不能与 --observe-only 或回放混用")
    settings = load_settings(args.settings)
    if auto_source:
        settings["auto_source"] = auto_source
    if args.center_marker_roi is not None:
        if not args.central_placement and (not args.observe_only or args.slot is not None or args.coarse_only):
            parser.error("--center-marker-roi 仅用于 --observe-only 或 --central-placement")
        if args.execute and args.observation_pose is None and not args.observation_position:
            parser.error("请通过 --observation-pose 或 --observation-position 指定观察位")
        config = Config.load(args.config, overrides={"observation": {
            "rack_geometry_path": "data/geometry/central_aruco/rack_geometry_m.json"}})
        x, y, w, h = args.center_marker_roi
        if (min(x, y) < 0 or min(w, h) <= 0 or x + w > config["camera"]["width"]
                or y + h > config["camera"]["height"]):
            parser.error("--center-marker-roi 必须位于腕部原始图像范围内")
        settings["center_marker_roi"] = args.center_marker_roi
        slot_criteria = settings.pop("slot_projection_pose", {})
        settings["center_marker_max_reprojection_px"] = slot_criteria.get("max_reprojection_px", 1.0)
        settings.pop("rack_pose", None)
        settings.pop("observation_gripper_width_m", None)
        if args.observation_position:
            config = config.with_observation(args.observation_position)
            # Replay the original coordinate frame. Old archives predate the pedestal.
            rise = BASE_RISE_MM
            shift = SURVEY_X_SHIFT_MM if args.base_forward_75mm else 0
            if args.replay_observation:
                history = args.replay_observation.parent / "run_report.json"
                archived = json.loads(history.read_text()) if history.exists() else {}
                rise = archived.get("settings", {}).get("base_rise_mm", 0)
                shift = archived.get("settings", {}).get("observation_x_shift_mm", 0)
                if shift and (shift != SURVEY_X_SHIFT_MM or args.observation_position != "3" or not rise):
                    parser.error("回放记录的观察位偏移不匹配")
                if rise not in (0, BASE_RISE_MM):
                    parser.error("与当前或历史基座高度均不匹配")
            settings["base_rise_mm"] = rise
            settings["observation_x_shift_mm"] = shift
            if rise:
                config.values["survey_seed"] = observation_target(
                    config, config["survey_seed"], "tcp_pose", x_shift_mm=shift)
            settings["speed_percent"] = 10
            settings["observation_position"] = args.observation_position
            xyz = config["survey_seed"]["tcp_pose"][:3]
            print(f"全局观察位 {args.observation_position}，目标法兰 XYZ (mm) "
                  f"{[round(v * 1000, 2) for v in xyz]}")
        if args.central_placement:
            align_z = ALIGN_Z_M if settings["base_rise_mm"] else .270
            settings.pop("teaching_grip", None)
            settings.update(central_placement=True, central_action="inspection",
                            observation_gripper_width_m=0., gripper_width_m=.040,
                            coarse_speed_percent=10, target_flange_z_m=align_z, transit_flange_z_m=align_z,
                            placement_demo={"enabled": False})
            settings["servo"].update(enabled=False, live_preview=False)
            description = "检查槽边界"
            if args.teach:
                settings.update(central_action="teach", teaching_step_m=(args.step_mm or .5) / 1000.)
                description = "WASD 示教"
                if args.with_tube:
                    settings["teaching_grip"] = {"width_m": .0055, "force_n": 1.5}
                    description = "G 夹管、T 确认夹稳、WASD 对准、O 张爪、移除试管后空格采图"
            elif args.align_only:
                settings["central_action"] = "align"
                if args.base_forward_75mm:
                    # The short window captured residual motion during fine XY
                    # corrections. Restore acquire_settled_pair's full window.
                    settings["servo"].update(capture_window_s=.8, capture_joint_span_rad=.002,
                                             confirmation_window_s=.2, reuse_arrival_view=True,
                                             rolling_stationary=True, consistent_recheck=True,
                                             near_target_min_step_m=settings["servo"].get(
                                                 "central_near_min_step_m", settings["servo"]["minimum_step_m"]),
                                             geometric_reserve_px=settings["servo"]["tolerance_px"]
                                             + settings["servo"]["alignment_stability_px"])
                # Apply the central acceptance radius after computing the original coarse reserve.
                servo = settings["servo"]
                servo["tolerance_px"] = servo.get("central_tolerance_px", servo["tolerance_px"])
                # Use the configured XY speed, independently of the 10% coarse approach.
                settings["servo"].update(enabled=True, reference_path=str(args.reference),
                                         reuse_reference_at_changed_width=False)
                description = f"以 {settings['servo']['speed_percent']}% 速度自动 XY 伺服并保存位姿"
            print(f"盒2 {args.slot.upper()} 空爪检查，闭爪接近，法兰 Z={align_z*1000:g} mm，"
                  f"到位张爪至 40 mm，{description}后停止，不插管")
        # Even projection-only surveys compare occupancy when resolving two poses.
        # The old dual-marker offsets were measured in a different layout.
        settings["occupancy"] = {box: dict(opts, offset_x_px=0., offset_y_px=0.)
                                 for box, opts in settings["occupancy"].items()}
        if args.observation_pose is not None:
            from ..workflow.grasp_observation_test import validate_observation_pose
            from tube_sorting.common.calibration.camera.records import file_reference
            record = validate_observation_pose(config, json.loads(args.observation_pose.read_text()))
            config.values["survey_seed"] = {"joint_rad": record["joint_rad"],
                                            "tcp_pose": record["flange_pose_m_rad"],
                                            "gripper_width_m": record["gripper_width_m"]}
            settings["observation_pose"] = file_reference(args.observation_pose.resolve())
    else:
        if args.observation_pose is not None:
            parser.error("--observation-pose 需搭配 --center-marker-roi")
        config = Config.load(args.config)
    if args.slot is None and not args.observe_only:
        parser.error("接近目标时需要 --slot；仅观察请使用 --observe-only")
    slot = args.slot.upper() if args.slot is not None else None
    if slot is not None:
        slot_indices(slot)
    mode_name = "execute" if args.execute else "replay"
    operation = "observation" if args.observe_only else f"box2_{slot}"
    if args.coarse_only:
        operation += "_coarse_projection"
    output = args.output or output_directory(
        "runs" if args.execute else "tests", "slot_approach", root=config.root,
        label=f"{operation}_{mode_name}")

    def interrupted(signum, frame):
        del signum, frame
        raise KeyboardInterrupt("terminated by operator")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.check_occupancy:
            from ..workflow.observation_refresh import refresh_occupancy
            result = refresh_occupancy(config, settings, output, replay_observation=args.replay_observation)
        elif args.execute and settings.get("servo", {}).get("live_preview", False):
            from .servo_preview import run_with_preview
            kwargs = {"observe_only": args.observe_only}
            if args.coarse_only:
                kwargs["coarse_only"] = True
            result = run_with_preview(run, config, settings, slot, output, **kwargs)
        else:
            kwargs = {"replay_observation": args.replay_observation, "observe_only": args.observe_only}
            if args.coarse_only:
                kwargs["coarse_only"] = True
            if args.replay_placement is not None:
                kwargs["replay_close_view"] = True
            result = run(config, settings, slot, output, **kwargs)
    finally:
        signal.signal(signal.SIGTERM, previous)
    summary = {key: result[key] for key in ("status", "mode", "slot", "output", "phase")}
    if args.check_occupancy or args.central_placement:
        summary["occupancy"] = result.get("occupancy")
    if "refinement" in result:
        summary["refinement"] = result["refinement"]
    if "close_refinement" in result:
        summary["close_refinement"] = result["close_refinement"]
    for key in ("teaching_reference", "alignment", "operation", "projection", "projection_overlays", "projection_only", "rack_pose", "target", "error", "arrival", "target_projection", "target_overlay", "target_boundary", "servo_reference", "servo_report", "aligned_pose", "placement_demo", "failure_hold", "cleanup"):
        if key in result:
            summary[key] = result[key]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.show_target and "target_overlay" in result:
        try:
            if args.coarse_only:
                show_target(Path(result["target_overlay"]["path"]), projection_only=True)
            else:
                show_target(Path(result["target_overlay"]["path"]))
        except Exception as error:
            logger.error(f"无法打开图像窗口：{error}；标记图已保存在 {result['target_overlay']['path']}")
    return (0 if result["status"] in ("completed", "replay_completed")
            else 130 if result["status"] == "interrupted" else 2)
