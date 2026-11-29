"""Annotate D415 inner corners from an image or camera; never connect the arm."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wrist_tube_sorter.configuration import load_config
from wrist_tube_sorter.entry_geometry import validate_polygon
from wrist_tube_sorter.perception import ROW_LABELS
from wrist_tube_sorter.result_directories import new_run_directory
from wrist_tube_sorter.wrist_camera import WristCamera


def capture_reference(config):
    """Save one serial-bound D415 frame and release the camera immediately."""
    side = config["side_camera"]
    camera = WristCamera(
        serial=str(side["serial"]), width=int(side["width"]),
        height=int(side["height"]), fps=int(side["fps"]),
        warmup_frames=int(side.get("warmup_frames", 20)),
        expected_model="D415", role="entry reference camera", with_depth=False,
        start_attempts=int(side.get("start_attempts", 3)),
        frame_timeout_ms=int(side.get("frame_timeout_ms", 2000)),
    )
    try:
        camera.start()
        image = camera.capture().color
    finally:
        camera.stop()
    if image.shape[:2] != (side["height"], side["width"]):
        raise ValueError("captured D415 image does not match its configured profile")
    directory = new_run_directory(config["results_root"])
    path = directory / "d415_reference_raw.png"
    if not cv2.imwrite(str(path), image):
        raise OSError("could not save D415 reference capture")
    (directory / "result.json").write_text(json.dumps({
        "mode": "d415_reference_capture", "serial": str(side["serial"]),
        "size": [side["width"], side["height"]], "image": str(path),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved D415 raw frame: {path}", flush=True)
    return path


def save_reference(image_path, output, config, box, annotations, uncertainty):
    """Persist explicit inner corners and the unchanged reference image."""
    image = cv2.imread(str(image_path))
    side = config["side_camera"]
    if image is None or image.shape[:2] != (side["height"], side["width"]):
        raise ValueError("image must match the configured D415 color profile")
    slots = {}
    for slot, corners in annotations.items():
        if (slot[0] not in ROW_LABELS or not slot[1:].isdigit()
                or not 1 <= int(slot[1:]) <= 10 or slot != f"{slot[0]}{int(slot[1:])}"):
            raise ValueError(f"invalid semantic slot {slot}")
        slots[slot] = validate_polygon(corners, [side["width"], side["height"]]).tolist()
    if not slots or not .5 <= uncertainty <= 3:
        raise ValueError("need measured slots and annotation uncertainty of 0.5..3 px")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    image_name = f"{output.stem}_{sha256(image.tobytes()).hexdigest()[:12]}.png"
    if not cv2.imwrite(str(output.parent/image_name), image):
        raise OSError("could not save D415 reference image")
    payload = {"version": 1, "serial": str(side["serial"]), "size": [side["width"], side["height"]],
               "box": int(box), "image": image_name, "slots": slots,
               "annotation_uncertainty_px": float(uncertainty),
               "image_sha256": sha256(image.tobytes()).hexdigest()}
    temporary = output.with_suffix(output.suffix+".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(output)


def click_corners(image, slots):
    """Operator marks far-left, far-right, near-right, near-left per slot."""
    result = {}
    window = "D415 entry inner corners (ESC cancel, BACKSPACE undo, ENTER accept)"
    for slot in slots:
        points = []
        def mouse(event, x, y, flags, parameter):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
                points.append([float(x), float(y)])
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, mouse)
        while True:
            overlay = image.copy()
            cv2.putText(overlay, f"{slot}: far-left, far-right, near-right, near-left",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255), 1)
            for index, point in enumerate(points):
                center = tuple(map(int, point))
                cv2.circle(overlay, center, 3, (0, 255, 0), -1)
                cv2.putText(overlay, str(index+1), center, cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 0), 1)
            cv2.imshow(window, overlay)
            key = cv2.waitKey(30) & 255
            if key == 27:
                cv2.destroyAllWindows()
                raise RuntimeError("annotation cancelled; reference was not saved")
            if key in (8, 127) and points:
                points.pop()
            if key in (10, 13) and len(points) == 4:
                validate_polygon(points, list(image.shape[1::-1]))
                result[slot] = points
                break
    cv2.destroyAllWindows()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="saved, unmodified D415 frame")
    source.add_argument("--capture", action="store_true",
                        help="capture only D415; close GUI first; no arm connection")
    parser.add_argument("--config", type=Path, default=Path(__file__).parents[1]/"config/wrist_only.yaml")
    parser.add_argument("--box", type=int, default=2)
    parser.add_argument("--slots", nargs="+", default=["D3", "E4", "G3", "G5"])
    parser.add_argument("--annotations", type=Path, help="JSON mapping slot to four measured inner corners")
    parser.add_argument("--uncertainty-px", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[1]/"learning_models/d415_entry_reference.json")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.capture:
        args.image = capture_reference(config)
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error("could not read --image")
    annotations = (json.loads(args.annotations.read_text(encoding="utf-8")) if args.annotations
                   else click_corners(image, args.slots))
    save_reference(args.image, args.output, config, args.box, annotations, args.uncertainty_px)
    print(f"Saved measured D415 inner corners: {args.output}")


if __name__ == "__main__":
    main()
