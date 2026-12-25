"""V4 CLI: explicit simulation, configuration, offline replay and preparation."""

import argparse
import json
import math
from pathlib import Path
import threading

from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.types import TaskRequest
from tube_sorting.common.recording.storage import atomic_json


def simulation_config(config):
    copied = Config(config.values, config.root, config.sources)
    if copied.values["recording"]["root"] == "output/runs/full_cycle":
        copied.values["recording"]["root"] = "output/tests/simulation"
    copied.values["inventory"]["path"] = "data/simulation/inventory.json"
    copied.values["transport"]["routes_path"] = "data/simulation/motion_routes.json"
    copied.values["teaching"]["records_path"] = "data/simulation/slot_teaching.json"
    copied.values["pressing"].update(tool_profile_path="data/simulation/tool_profiles.json", tool_profile_id="synthetic")
    # The nonphysical FK has Z <= 0.5 m. A new real observation pose must not
    # make simulation fail or be represented as a physically measured point.
    copied.values["survey_seed"] = {
        "joint_rad": [0., 1., -5. / 3., 0., 0., -math.pi / 2],
        "tcp_pose": [.3, .08, .3, math.pi, 0., -math.pi / 2],
        "gripper_width_m": .03,
    }
    return copied


def simulation_run(config, request, cancel=None, on_frame=None, on_phase=None):
    config = simulation_config(config)
    from tube_sorting.common.hardware.simulation import SimulatedHardware
    from tube_sorting.common.hardware.synthetic_camera import SyntheticCameras, SyntheticObservation
    from tube_sorting.common.vision.grasp.center import SyntheticCenter
    from tube_sorting.common.vision.grasp.service import SyntheticTracker
    from ..slot_teaching.service import SlotStore
    from tube_sorting.common.motion.service import Transport
    from tube_sorting.common.motion.preparation import prepare_route
    from ..workflow.runner import TaskRunner
    hardware = SimulatedHardware(config, cancel)
    hardware.connect()
    transport = Transport(hardware, config)
    source = transport.slot_pose(1, request.source_slot)
    target = transport.slot_pose(2, request.target_slot)
    target[2] = config["teaching"]["z_m"]
    hardware.move_tcp(target, 10)
    store = SlotStore(config.path("data/simulation/slot_teaching.json"))
    record = store.save(2, request.target_slot, hardware.snapshot(), width_m=.02,
                        backend="simulation", rack_id="synthetic-rack", tool_id="synthetic-tool")
    # Explicit fixture values are stored only below data/simulation.
    profile = {"profile_id": "synthetic", "tool_id": "synthetic-tool", "rack_id": "synthetic-rack",
               "contact_offset_tool_m": [0, 0, .04], "tube_top_z_m": .19,
               "obstacle_top_z_m": .19, "close_clearance_m": .01,
               "precontact_gap_m": .002, "end_contact_z_m": .188}
    atomic_json(config.path(config["pressing"]["tool_profile_path"]), {"schema_version":4, "profiles":{"synthetic":profile}})
    prepare_route(hardware, config, record, profile)
    survey = list(source); survey[2] = .30
    hardware.move_tcp(survey, 40)
    center = SyntheticCenter()
    cameras = SyntheticCameras(config, hardware, source)
    cameras.start()
    runner = TaskRunner(config, hardware, cameras, SyntheticObservation(cameras, center), center, SyntheticTracker())
    runner.frame_callback = on_frame
    runner.phase_callback = on_phase
    try:
        return runner.run(request, record, profile)
    finally:
        cameras.close()
        hardware.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="V4 recorded-slot tube handling")
    parser.add_argument("--config", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    from .calibration_cli import add_commands, run_command
    add_commands(sub)
    sub.add_parser("show-config")
    for name in ["simulate", "run"]:
        run = sub.add_parser(name)
        run.add_argument("--source", default="E3")
        run.add_argument("--target", default="C4")
        run.add_argument("--record-id")
        run.add_argument("--results", type=Path)
        if name == "run":
            run.add_argument("--backend", choices=["simulation", "physical"], default="simulation")
    index = sub.add_parser("rebuild-index")
    index.add_argument("root", type=Path)
    recover = sub.add_parser("recover-results", help="Mark abandoned runs interrupted; do not move hardware")
    recover.add_argument("root", type=Path)
    label = sub.add_parser("label-result", help="Add an explicit human observation; no automatic success inference")
    label.add_argument("task", type=Path)
    label.add_argument("--outcome", choices=["success", "failed"], required=True)
    label.add_argument("--note", required=True)
    label.add_argument("--category")
    label.add_argument("--code")
    diagnose = sub.add_parser("diagnose-reachability", help="Pure MDH source route diagnostics; no CAN")
    diagnose.add_argument("--source", default="E3")
    diagnose.add_argument("--output", type=Path, required=True)
    replay = sub.add_parser("replay", help="Inspect saved results without connecting hardware")
    replay.add_argument("task", type=Path)
    replay.add_argument("--model", type=Path)
    replay.add_argument("--output", type=Path)
    merge = sub.add_parser("merge-datasets")
    merge.add_argument("manifests", type=Path, nargs="+")
    merge.add_argument("--output", type=Path, required=True)
    annotate = sub.add_parser("annotate")
    annotate.add_argument("manifest", type=Path)
    dataset = sub.add_parser("init-dataset")
    dataset.add_argument("images", type=Path)
    dataset.add_argument("output", type=Path)
    dataset.add_argument("--session-id", required=True)
    dataset.add_argument("--split", choices=["train", "validation", "test"], required=True)
    dataset.add_argument("--keypoints", nargs="+", default=["mouth_center"])
    corpus = sub.add_parser("prepare-review-corpus", help="Select original V1.6 wrist images; all labels remain unreviewed")
    corpus.add_argument("results", type=Path)
    corpus.add_argument("output", type=Path)
    corpus.add_argument("--serial", default="801212071416")
    corpus.add_argument("--per-attempt", type=int, default=6)
    corpus.add_argument("--max-per-session", type=int, default=80)
    corpus.add_argument("--split-map", type=Path)
    observe = sub.add_parser("observe", help="Project rack geometry in a saved wrist image")
    observe.add_argument("image", type=Path)
    observe.add_argument("--box", type=int, choices=[1,2], default=1)
    observe.add_argument("--camera", type=Path, help="Color intrinsics for this saved image")
    observe.add_argument("--plane", choices=["grid", "mouth"], default="grid",
                         help="Grid surface (default) or measured tube mouth height")
    observe.add_argument("--overlay", type=Path, help="Write a labeled slot projection image")
    observe.add_argument("--output", type=Path, help="Write projected slot coordinates as JSON")
    project = sub.add_parser("project-boxes", help="Export both boxes at grid and tube-top heights")
    project.add_argument("image", type=Path, help="Original wrist RGB, without drawn points")
    project.add_argument("--camera", type=Path, required=True)
    project.add_argument("--output", type=Path, required=True, help="Observation directory for four output files")
    project.add_argument("--overwrite", action="store_true", help="Replace this command's existing projections")
    occupancy = sub.add_parser("detect-occupancy", help="Detect per-slot occupancy using local red HSV thresholds")
    occupancy.add_argument("image", type=Path, help="Original wrist RGB, without drawn points")
    occupancy.add_argument("--points", type=Path, required=True, help="Tube-top JSON from project-boxes or observe --plane mouth")
    occupancy.add_argument("--box", type=int, choices=[1, 2], help="Required when using a dual-box projection table")
    occupancy.add_argument("--output", type=Path, required=True, help="New output directory")
    occupancy.add_argument("--settings", type=Path, help="Threshold/ROI settings; optional image and point hashes")
    occupancy.add_argument("--slots", nargs="+", help="Optional subset; still supply the full point table")
    for flag in ["hue-low-max", "hue-high-min", "saturation-min", "value-min"]:
        occupancy.add_argument(f"--{flag}", type=int)
    for flag in ["radius-pitch-fraction", "red-fraction-threshold", "offset-x-px", "offset-y-px"]:
        occupancy.add_argument(f"--{flag}", type=float)
    capture = sub.add_parser("capture-observation", help="Save wrist RGB and color intrinsics; no CAN or arm motion")
    capture.add_argument("output", type=Path, help="New output directory")
    for name in ["import-rack", "import-tool"]:
        p = sub.add_parser(name)
        p.add_argument("file", type=Path)
        if name == "import-rack":
            p.add_argument("--box", type=int, choices=[1, 2])
            p.add_argument("--camera", type=Path, help="Measured wrist color intrinsics JSON")
    prepare = sub.add_parser("prepare-routes", help="Compute routes from saved records; never connect CAN")
    prepare.add_argument("--target", required=True)
    prepare.add_argument("--backend", choices=["simulation", "physical"], default="physical")
    learn = sub.add_parser("train-center", help="Offline reviewed keypoint training and ONNX export")
    learn.add_argument("manifest", type=Path)
    learn.add_argument("output", type=Path)
    learn.add_argument("--epochs", type=int, default=60)
    learn.add_argument("--size", type=int, default=192)
    learn.add_argument("--device", default="cpu")
    gui = sub.add_parser("gui")
    gui.add_argument("--backend", choices=["simulation", "physical"], default="simulation")
    teach = sub.add_parser("teach-slot")
    teach.add_argument("--target", default="C4")
    teach.add_argument("--backend", choices=["simulation", "physical"], default="simulation")
    args = parser.parse_args(argv)
    if args.command == "detect-occupancy":
        from tube_sorting.common.vision.observation.red_occupancy import detect_saved_image
        overrides = {name: getattr(args, name) for name in [
            "hue_low_max", "hue_high_min", "saturation_min", "value_min",
            "radius_pitch_fraction", "red_fraction_threshold", "offset_x_px", "offset_y_px",
        ]}
        print(json.dumps(detect_saved_image(
            args.image, args.points, args.output,
            settings=args.settings, overrides=overrides, slots=args.slots, box_id=args.box,
        ), ensure_ascii=False, indent=2))
        return 0
    if args.command == "rebuild-index":
        from tube_sorting.common.recording.service import rebuild_index
        rebuild_index(args.root)
        return 0
    if args.command == "recover-results":
        from tube_sorting.common.recording.service import recover_interrupted
        print(json.dumps({"recovered": recover_interrupted(args.root)}))
        return 0
    if args.command == "label-result":
        from tube_sorting.common.recording.annotations import label_result
        print(json.dumps(label_result(args.task, args.outcome, note=args.note,
                                     category=args.category, code=args.code), ensure_ascii=False))
        return 0
    if args.command == "replay":
        from .replay import replay_task
        print(json.dumps(replay_task(args.task, model=args.model, output=args.output), ensure_ascii=False, indent=2))
        return 0
    if args.command == "merge-datasets":
        from .annotation import merge_manifests
        merge_manifests(args.manifests, args.output)
        return 0
    if args.command == "annotate":
        from .annotation import launch_annotation
        launch_annotation(args.manifest)
        return 0
    if args.command == "init-dataset":
        from .annotation import create_manifest
        create_manifest(args.images, args.output, session_id=args.session_id, split=args.split, keypoints=args.keypoints)
        print(str(args.output.resolve()))
        return 0
    if args.command == "prepare-review-corpus":
        from tube_sorting.common.vision.grasp.review_corpus import build_review_corpus
        mapping = json.loads(args.split_map.read_text()) if args.split_map else None
        print(json.dumps(build_review_corpus(args.results, args.output, expected_serial=args.serial,
                                            per_attempt=args.per_attempt, max_per_session=args.max_per_session,
                                            session_splits=mapping), ensure_ascii=False, indent=2))
        return 0
    overrides = {"recording": {"root": str(args.results.resolve())}} if hasattr(args, "results") and args.results else None
    config = Config.load(args.config, overrides)
    calibration_result = run_command(args, config)
    if calibration_result is not None:
        return calibration_result
    if args.command == "diagnose-reachability":
        from tube_sorting.common.motion.diagnostics import diagnose_source
        report = diagnose_source(config, args.source, args.output)
        print(json.dumps({k:v for k,v in report.items() if k != "segments"}, ensure_ascii=False))
        return 0 if report["result"] == "model_path_found" else 1
    if args.command == "show-config":
        print(json.dumps({"values": config.values, "sources": config.sources, "hash": config.fingerprint}, ensure_ascii=False, indent=2))
        return 0
    if args.command in {"simulate", "run"}:
        request = TaskRequest(args.source, args.target, record_id=args.record_id)
        if args.command == "run" and args.backend == "physical":
            from .runtime import physical_run
            path = physical_run(config, request)
        else:
            path = simulation_run(config, request)
        summary = json.loads((path / "summary.json").read_text())
        print(json.dumps({"result": str(path), "status": summary["execution_status"], "physical_outcome": summary["physical_outcome"]}, ensure_ascii=False))
        return 0 if summary["execution_status"] == "completed" else 1
    if args.command == "import-rack":
        from tube_sorting.common.vision.observation.geometry import RackGeometry
        from tube_sorting.common.vision.observation.inputs import normalize_camera, normalize_rack
        from tube_sorting.common.recording.storage import locked_json
        import hashlib
        data = normalize_rack(json.loads(args.file.read_text()), box_id=args.box)
        data["source_geometry"] = {
            "path": str(args.file.resolve()),
            "sha256": hashlib.sha256(args.file.read_bytes()).hexdigest(),
        }
        if args.camera:
            data["camera"] = normalize_camera(
                json.loads(args.camera.read_text()), serial=config["camera"]["serial"],
                image_size=(config["camera"]["width"], config["camera"]["height"]),
            )
            data["camera"]["source_path"] = str(args.camera.resolve())
        rack = RackGeometry(data)
        with locked_json(config.path(config["observation"]["rack_geometry_path"]), {"schema_version": 4, "racks": {}}) as store:
            store["racks"][str(rack.box_id)] = data
        print(f"Imported rack {rack.rack_id} for box {rack.box_id}: {len(rack.slots)} slots")
        return 0
    if args.command == "import-tool":
        from tube_sorting.common.pressing.service import validate_profile
        from tube_sorting.common.recording.storage import locked_json
        data = json.loads(args.file.read_text())
        validate_profile(data, config)
        with locked_json(config.path(config["pressing"]["tool_profile_path"]), {"schema_version": 4, "profiles": {}}) as store:
            store["profiles"][data["profile_id"]] = data
        print(f"Imported tool profile {data['profile_id']}; select it in run_profile.yaml")
        return 0
    if args.command == "prepare-routes":
        from .runtime import teaching_hardware
        from ..slot_teaching.service import SlotStore
        from tube_sorting.common.pressing.service import load_profile
        from tube_sorting.common.motion.preparation import prepare_route
        if args.backend == "simulation":
            config = simulation_config(config)
        record = SlotStore(config.path(config["teaching"]["records_path"])).get(2, args.target, backend=args.backend)
        profile = load_profile(config)
        if args.backend == "physical":
            from tube_sorting.common.kinematics.model import PiperModel
            hardware = PiperModel(config)
        else:
            from tube_sorting.common.hardware.simulation import SimulatedHardware
            hardware = SimulatedHardware(config)
        # A pure FK model: no SDK object, CAN connect, enable or movement.
        route = prepare_route(hardware, config, record, profile)
        print(json.dumps({"route_id": route["route_id"], "segments": len(route["segments"])}, ensure_ascii=False))
        return 0
    if args.command == "capture-observation":
        from tube_sorting.common.vision.observation.capture import capture_observation
        print(json.dumps(capture_observation(config, args.output), ensure_ascii=False))
        return 0
    if args.command == "project-boxes":
        from tube_sorting.common.vision.observation.projection_export import export_projections
        print(json.dumps(export_projections(
            config, args.image, args.camera, args.output, overwrite=args.overwrite,
        ), ensure_ascii=False, indent=2))
        return 0
    if args.command == "observe":
        import cv2
        from tube_sorting.common.vision.observation.geometry import RackGeometry
        from tube_sorting.common.vision.observation.inputs import normalize_camera
        from tube_sorting.common.vision.observation.service import make_locator
        from tube_sorting.common.workflow.types import Frame
        data = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
        rack = RackGeometry(data["racks"][str(args.box)])
        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError("Unreadable wrist image")
        destinations = [p.resolve() for p in [args.overlay, args.output] if p is not None]
        if args.image.resolve() in destinations or len(set(destinations)) != len(destinations):
            raise ValueError("Projection outputs must be distinct from each other and the original image")
        frame = Frame("wrist", "offline", 0, 0., image)
        locator = make_locator(config)
        obj, img = locator.correspondences(frame, rack)
        camera = json.loads(args.camera.read_text()) if args.camera else rack.data.get("camera", {})
        if camera:
            camera = normalize_camera(
                camera, serial=config["camera"]["serial"] if "serial" in camera else None,
                image_size=(image.shape[1], image.shape[0]) if "width" in camera else None,
            )
        points = rack.project(obj, img, intrinsics=camera.get("matrix"),
                              distortion=camera.get("distortion"), plane=args.plane)
        projected = {s: p.tolist() for s, p in points.items()}
        if args.output:
            atomic_json(args.output, projected)
        if args.overlay:
            color = (0, 255, 0) if args.plane == "grid" else (255, 255, 0)
            for slot, point in points.items():
                if not 0 <= point[0] < image.shape[1] or not 0 <= point[1] < image.shape[0]:
                    continue
                pixel = tuple(int(round(v)) for v in point)
                cv2.circle(image, pixel, 2, color, -1)
                cv2.putText(image, slot, (pixel[0]+3, pixel[1]-3),
                            cv2.FONT_HERSHEY_SIMPLEX, .3, color, 1, cv2.LINE_AA)
            height_mm = 0. if args.plane == "grid" else rack.mouth_height_m * 1000
            title = f"{args.plane.upper()} projection | height above grid: {height_mm:g} mm"
            cv2.rectangle(image, (0, 0), (image.shape[1], 25), (0, 0, 0), -1)
            cv2.putText(image, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, color, 1, cv2.LINE_AA)
            args.overlay.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.overlay), image):
                raise OSError("Could not save rack projection overlay")
        print(json.dumps(projected, ensure_ascii=False))
        return 0
    if args.command == "train-center":
        from tube_sorting.common.vision.grasp.learning import train
        print(json.dumps(train(args.manifest, args.output, epochs=args.epochs, size=args.size, device=args.device)))
        return 0
    if args.command in {"gui", "teach-slot"}:
        from .gui import launch
        launch(config, teach_slot=getattr(args, "target", None), backend=getattr(args, "backend", "simulation"))
        return 0
    return 2
