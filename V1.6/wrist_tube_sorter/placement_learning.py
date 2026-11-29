"""Offline CLI for few-label annotation, training, export and placement replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.request

import cv2
import numpy as np

from .placement_dataset import (
    annotate_dataset,
    load_manifest,
    prepare_dataset,
    propagate_dataset,
    sha256_file,
    validate_geometry_annotations,
)
from .placement_perception import add_placement_perception_arguments


MODEL_URLS = {
    "sam2.1_hiera_tiny.pt": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
    "deeplsd_md.tar": "https://cvg-data.inf.ethz.ch/DeepLSD/deeplsd_md.tar",
}


def build_parser():
    """Build commands that never construct a hardware or camera object."""
    parser = argparse.ArgumentParser(
        description="V1.6 offline learned placement tools (no CAN/camera)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser(
        "download-models", help="download official teacher/line weights"
    )
    download.add_argument("--output", default="learning_models/pretrained")
    prepare = commands.add_parser(
        "prepare", help="create run-separated raw-image manifest"
    )
    prepare.add_argument("--results-root", default="results")
    prepare.add_argument("--output", default="learning_data/placement")
    prepare.add_argument("--seed", type=int, default=7)
    prepare.add_argument("--keyframes-per-camera", type=int, default=30)
    annotate = commands.add_parser(
        "annotate", help="click SAM prompts and review masks offline"
    )
    annotate.add_argument("--manifest", required=True)
    annotate.add_argument("--camera", choices=("wrist", "side"), required=True)
    annotate.add_argument("--split", choices=("train", "val", "test"), default="train")
    annotate.add_argument("--limit", type=int, default=30)
    annotate.add_argument(
        "--record-id", action="append", metavar="ID",
        help="review only this manifest record; repeat for multiple records",
    )
    annotate.add_argument(
        "--manual", action="store_true", help="brush labels without SAM"
    )
    annotate.add_argument(
        "--geometry-only",
        action="store_true",
        help="independent test tip and boundary clicks",
    )
    annotate.add_argument(
        "--allow-empty",
        action="store_true",
        help="explicitly review a negative/no-tube image",
    )
    annotate.add_argument(
        "--all-frames",
        action="store_true",
        help="also review propagated/non-keyframe proposals",
    )
    annotate.add_argument(
        "--include-reviewed",
        action="store_true",
        help="reopen saved annotations for corrections; only s commits changes",
    )
    annotate.add_argument("--brush-radius", type=int, default=3)
    propagate = commands.add_parser(
        "propagate", help="SAM propagation within explicit continuous train sequence"
    )
    propagate.add_argument("--manifest", required=True)
    propagate.add_argument("--sequence-json", required=True)
    for command in (annotate, propagate):
        command.add_argument(
            "--sam-checkpoint",
            default="learning_models/pretrained/sam2.1_hiera_tiny.pt",
        )
        command.add_argument(
            "--sam-config", default="configs/sam2.1/sam2.1_hiera_t.yaml"
        )
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    training = commands.add_parser("train", help="train a camera-specific small U-Net")
    training.add_argument("--manifest", required=True)
    training.add_argument("--camera", choices=("wrist", "side"), required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--epochs", type=int, default=80)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--learning-rate", type=float, default=0.001)
    training.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=[160, 160],
    )
    training.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    training.add_argument("--seed", type=int, default=7)
    training.add_argument(
        "--allow-pseudo",
        action="store_true",
        help="use train-only SAM proposals with 0.25 weight",
    )
    export = commands.add_parser(
        "export", help="export ONNX and verify parity with PyTorch"
    )
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    replay = commands.add_parser(
        "replay", help="run original placement geometry on saved source RGB"
    )
    source = replay.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--image")
    replay.add_argument("--camera", choices=("wrist", "side"), default=None)
    replay.add_argument("--config", default="config/wrist_only.yaml")
    replay.add_argument("--split", choices=("train", "val", "test"), default="test")
    replay.add_argument("--box", type=int, choices=(1, 2), default=2)
    replay.add_argument("--slot", default="C4")
    replay.add_argument(
        "--force-target",
        action="store_true",
        help="override per-run target metadata explicitly",
    )
    replay.add_argument("--limit", type=int, default=50)
    replay.add_argument("--output", required=True)
    add_placement_perception_arguments(replay)
    replay.set_defaults(side_place_servo=True, d415_grid_mode=None)
    return parser


def download_models(output):
    """Download public weights atomically, recording their origin and hash."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, url in MODEL_URLS.items():
        destination = output / name
        if not destination.exists():
            temporary = destination.with_suffix(destination.suffix + ".part")
            print(f"Downloading {name} from {url}", flush=True)
            try:
                urllib.request.urlretrieve(url, temporary)
                if temporary.stat().st_size < 1024 * 1024:
                    raise RuntimeError(f"download is unexpectedly small: {name}")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        sources[name] = {
            "url": url,
            "sha256": sha256_file(destination),
            "bytes": destination.stat().st_size,
        }
    (output / "sources.json").write_text(
        json.dumps(sources, indent=2) + "\n", encoding="utf-8"
    )
    return sources


def geometry_errors(observation, role, geometry):
    """Compare predictions with independent clicks, not pseudo-mask metrics."""
    validate_geometry_annotations(geometry)
    errors = {}
    if geometry.get("tip_center") is not None:
        errors["tip_error_px"] = float(
            np.linalg.norm(np.asarray(observation.tube_center) - geometry["tip_center"])
        )
    lines = [geometry.get(name) for name in ("slot_left_line", "slot_right_line")]
    if all(line is not None and len(line) == 2 for line in lines):
        y = (
            observation.target_reference_y
            if role == "wrist"
            else observation.tube_center[1]
        )
        truth = []
        for start, end in lines:
            start, end = np.asarray(start, float), np.asarray(end, float)
            truth.append(
                float(
                    start[0]
                    + (y - start[1]) * (end[0] - start[0]) / (end[1] - start[1])
                )
            )
        predicted = (
            [observation.left_boundary_x, observation.right_boundary_x]
            if role == "wrist"
            else [np.polyval(line, y) for line in observation.slot_divider_lines]
        )
        errors["boundary_max_error_px"] = float(
            np.max(np.abs(np.asarray(predicted) - truth))
        )
        if geometry.get("tip_center") is not None:
            truth_error = 0.5 * sum(truth) - geometry["tip_center"][0]
            predicted_error = 0.5 * sum(predicted) - observation.tube_center[0]
            errors["relative_alignment_error_px"] = float(
                abs(predicted_error - truth_error)
            )
    return errors


def replay_placement(arguments):
    """Report acceptance, rejection, geometry error and inference cost offline."""
    from .configuration import load_config
    from .placement_perception import apply_placement_perception_overrides
    from .side_place_servo import (
        _observe_side_tip_box,
        _wrist_column_detection_config,
        detect_wrist_column,
        project_side_row_band,
        project_side_slot,
    )
    from .cli_arguments import slot_name
    from .fixed_side_grid import prepare_fixed_grid

    slot = slot_name(arguments.slot)
    config = load_config(arguments.config)
    apply_placement_perception_overrides(config, arguments)
    if arguments.manifest:
        manifest = load_manifest(arguments.manifest)
        records = [
            record
            for record in manifest["records"]
            if record["split"] == arguments.split
            and (arguments.camera is None or record["camera_role"] == arguments.camera)
        ]
    else:
        if arguments.camera is None:
            raise ValueError("--image replay requires --camera wrist or side")
        records = [
            {
                "image": str(Path(arguments.image).resolve()),
                "camera_role": arguments.camera,
                "run_id": "single_image",
                "id": "image",
            }
        ]
    output = Path(arguments.output).resolve()
    if (output / "report.json").exists():
        raise ValueError("replay report already exists; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for record in records[: arguments.limit]:
        role, diagnostics = record["camera_role"], {}
        target_box = (
            arguments.box
            if arguments.force_target
            else record.get("target_box") or arguments.box
        )
        target_slot = (
            slot
            if arguments.force_target
            else slot_name(record.get("target_slot") or slot)
        )
        image = cv2.imread(record["image"])
        if image is None:
            raise ValueError(f"cannot decode {record['image']}")
        if (
            record.get("image_sha256")
            and sha256_file(record["image"]) != record["image_sha256"]
        ):
            raise ValueError("replay image changed after split preparation")
        result = {
            "image": record["image"],
            "camera_role": role,
            "run_id": record["run_id"],
            "target_box": target_box,
            "target_slot": target_slot,
            "status": "rejected",
            "diagnostics": diagnostics,
            "geometry_reviewed": bool(record.get("geometry_reviewed")),
        }
        geometry = record.get("geometry") or {}
        try:
            validate_geometry_annotations(geometry)
        except ValueError as error:
            result["geometry_error"] = str(error)
        canvas = image.copy()
        try:
            if role == "wrist":
                effective = _wrist_column_detection_config(
                    {**config["perception"], **config["servo"]},
                    config["grasp"]["placement_servo"],
                )
                observation = detect_wrist_column(
                    image,
                    effective,
                    diagnostics=diagnostics,
                    target_column=int(target_slot[1:]),
                )
                for x in (observation.left_boundary_x, observation.right_boundary_x):
                    cv2.line(
                        canvas,
                        (round(x), 70),
                        (round(x), image.shape[0] - 1),
                        (0, 255, 255),
                        1,
                    )
            else:
                prepare_fixed_grid(config, target_box)
                target, axis = project_side_slot(config, target_box, target_slot)
                band = project_side_row_band(config, target_box, target_slot[0])
                rack = tuple(
                    project_side_row_band(config, target_box, row) for row in ("K", "A")
                )
                servo = dict(
                    config["side_camera"]["servo"], _placement_diagnostics=diagnostics
                )
                if record.get("servo_z_m") is not None:
                    servo["_placement_servo_z_m"] = float(record["servo_z_m"])
                observation = _observe_side_tip_box(
                    image,
                    target,
                    axis,
                    band,
                    rack,
                    "ABCDEFGHJK".index(target_slot[0]),
                    servo,
                )
                for slope, intercept in observation.slot_divider_lines:
                    ys = [
                        max(0, round(observation.tube_center[1] - 100)),
                        image.shape[0] - 1,
                    ]
                    cv2.line(
                        canvas,
                        (round(slope * ys[0] + intercept), ys[0]),
                        (round(slope * ys[1] + intercept), ys[1]),
                        (0, 255, 255),
                        1,
                    )
            cv2.circle(
                canvas,
                tuple(np.rint(observation.tube_center).astype(int)),
                4,
                (0, 255, 0),
                -1,
            )
            result.update(
                status="accepted",
                observation=asdict(observation),
            )
        except (RuntimeError, ValueError) as error:
            result["reason"] = str(error)
        if result["status"] == "accepted" and "geometry_error" not in result:
            try:
                result["errors"] = geometry_errors(observation, role, geometry)
            except ValueError as error:
                result["geometry_error"] = str(error)
        learned = diagnostics.get("learned_perception", {})
        if (learned.get("candidate_observation") is not None and geometry
                and "geometry_error" not in result):
            try:
                result["candidate_errors"] = geometry_errors(
                    SimpleNamespace(**learned["candidate_observation"]), role, geometry,
                )
            except ValueError as error:
                result["candidate_geometry_error"] = str(error)
        for start, end in learned.get("visible_grid_segments_px", []):
            cv2.line(
                canvas,
                tuple(np.rint(start).astype(int)),
                tuple(np.rint(end).astype(int)),
                (255, 160, 0),
                1,
            )
        for key in ("red_mask", "canny_edges"):
            diagnostics.pop(key, None)
        cv2.putText(
            canvas,
            f"{role} {result['status']}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0) if result["status"] == "accepted" else (0, 0, 255),
            1,
        )
        cv2.imwrite(str(output / f"{record['id']}_{role}.png"), canvas)
        reports.append(result)
    errors = defaultdict_list_errors(reports)
    candidate_errors = defaultdict_list_errors(reports, "candidate_errors")
    report = {
        "mode": config.get("placement_perception", {}).get("mode", "traditional"),
        "config": str(Path(arguments.config).resolve()),
        "box": arguments.box,
        "slot": slot,
        "hardware_connected": False,
        "frames": len(reports),
        "accepted": sum(item["status"] == "accepted" for item in reports),
        "geometry_reviewed_frames": sum(
            item["geometry_reviewed"] for item in reports
        ),
        "geometry_invalid_frames": sum(
            "geometry_error" in item for item in reports
        ),
        "accepted_with_geometry": sum(bool(item.get("errors")) for item in reports),
        "error_metrics": {
            key: {
                "count": len(values),
                "median_px": float(np.median(values)),
                "p95_px": float(np.quantile(values, 0.95)),
            }
            for key, values in errors.items()
        },
        "candidate_accepted": sum(
            item["diagnostics"].get("learned_perception", {}).get("status")
            == "accepted"
            for item in reports
        ),
        "candidate_error_metrics": {
            key: {
                "count": len(values),
                "median_px": float(np.median(values)),
                "p95_px": float(np.quantile(values, 0.95)),
            }
            for key, values in candidate_errors.items()
        },
        "results": reports,
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def defaultdict_list_errors(reports, field="errors"):
    """Pool only independently labeled errors; failures stay in rejection counts."""
    values = {}
    for report in reports:
        for key, value in report.get(field, {}).items():
            values.setdefault(key, []).append(value)
    return values


def main():
    """Dispatch offline work without importing hardware libraries."""
    arguments = build_parser().parse_args()
    try:
        if arguments.command == "prepare":
            result = prepare_dataset(
                arguments.results_root,
                arguments.output,
                seed=arguments.seed,
                keyframes_per_camera=arguments.keyframes_per_camera,
            )
        elif arguments.command == "download-models":
            result = download_models(arguments.output)
        elif arguments.command == "annotate":
            result = annotate_dataset(arguments)
        elif arguments.command == "propagate":
            propagate_dataset(arguments)
            result = "train-only SAM proposals saved; review difficult frames before using --allow-pseudo"
        elif arguments.command == "train":
            from .placement_segmentation import train_segmenter

            result = train_segmenter(arguments)
        elif arguments.command == "export":
            from .placement_segmentation import export_segmenter

            result = export_segmenter(arguments.checkpoint, arguments.output)
        else:
            result = replay_placement(arguments)
            result = {key: value for key, value in result.items() if key != "results"}
        print(json.dumps(result, ensure_ascii=False, default=str, indent=2), flush=True)
        return 0
    except (ValueError, RuntimeError, ImportError, OSError) as error:
        print(f"FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
