"""CLI for feedback-only capture, offline hand-eye solving and coarse targets."""

import json
from pathlib import Path


def add_commands(sub):
    capture = sub.add_parser("handeye-capture", help="Read one stationary wrist/flange pair; never command motion")
    capture.add_argument("output", type=Path, help="New pose directory, e.g. data/handeye/session01/pose_01")
    capture.add_argument("--target-config", type=Path, help="Independent board YAML; default config/handeye_target.yaml")
    preview = sub.add_parser("handeye-capture-gui", help="Live wrist RGB/circle-board axes; Space captures, R retakes")
    preview.add_argument("session", type=Path, help="Session directory; resume numbering if it exists")
    preview.add_argument("--target-config", type=Path, help="Independent board YAML; default config/handeye_target.yaml")
    observation = sub.add_parser("capture-rack-observation", help="Pair unchanged rack ArUco with flange feedback for slot positioning")
    observation.add_argument("output", type=Path, help="New observation directory")
    marker_mode = observation.add_mutually_exclusive_group()
    marker_mode.add_argument("--marker-id", type=int, default=4)
    marker_mode.add_argument("--joint", action="store_true", help="Read-only joint ID 4 + ID 3 capture")
    solve = sub.add_parser("handeye-solve", help="Offline eye-in-hand solve with every fifth pose withheld")
    solve.add_argument("session", type=Path)
    solve.add_argument("--method", choices=["park", "tsai", "horaud"], default="park")
    solve.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("handeye-check", help="Check at least five NEW poses without refitting")
    check.add_argument("session", type=Path)
    check.add_argument("--handeye", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    locate = sub.add_parser("locate-empty-slots",
                            help="Box-2 empty grid centres; optional calibrated base coordinates")
    locate.add_argument("--occupancy", type=Path, required=True)
    pose = locate.add_mutually_exclusive_group()
    pose.add_argument("--observation", type=Path, help="sample.json paired with the exact occupancy image")
    pose.add_argument("--saved-observation-pose", type=Path,
                      help="Saved flange-pose record explicitly assigned to this image; offline estimate")
    locate.add_argument("--handeye", type=Path, help="Accepted eye-in-hand calibration JSON")
    locate.add_argument("--slot", help="Explicit empty slot; default is physical row/column order")
    locate.add_argument("--output", type=Path, required=True)


def run_command(args, config):
    """Return None for other commands; failed calibration reports exit with 2."""
    if args.command == "handeye-capture-gui":
        from .handeye_gui import launch_handeye
        launch_handeye(config, args.session, target_config=args.target_config)
        return 0
    if args.command == "handeye-capture":
        from tube_sorting.common.hardware.handeye_capture import capture_handeye
        result = capture_handeye(config, args.output, target_config=args.target_config)
    elif args.command == "capture-rack-observation":
        from tube_sorting.common.hardware.handeye_capture import capture_joint_rack_observation, capture_rack_observation
        result = (capture_joint_rack_observation(config, args.output) if args.joint
                  else capture_rack_observation(config, args.output, marker_id=args.marker_id))
    elif args.command == "handeye-solve":
        from tube_sorting.common.calibration.camera.handeye import solve_session
        result = solve_session(args.session, args.output, method=args.method)
        result = {key: result[key] for key in ("accepted", "method", "excitation", "residuals")}
        result["output"] = str(args.output)
    elif args.command == "handeye-check":
        from tube_sorting.common.calibration.camera.handeye import check_session
        from tube_sorting.common.calibration.camera.records import file_reference
        from tube_sorting.common.recording.storage import atomic_json
        if args.output.exists():
            raise FileExistsError(f"Use a new validation output: {args.output}")
        result = check_session(json.loads(args.handeye.read_text()), args.session)
        result["handeye"] = file_reference(args.handeye)
        atomic_json(args.output, result)
    elif args.command == "locate-empty-slots":
        from tube_sorting.common.vision.observation.empty_slots import locate_empty_slots
        result = locate_empty_slots(args.occupancy, args.output, observation=args.observation,
                                    handeye=args.handeye, slot=args.slot,
                                    saved_observation_pose=args.saved_observation_pose)
    else:
        return None
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("accepted", True) else 2
