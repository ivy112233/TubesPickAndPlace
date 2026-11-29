"""Small-label placement datasets and optional SAM 2.1 annotation tools.

Only source RGB images are used. Splits belong to complete runs, including
both cameras and all attempts. SAM outputs are proposals until reviewed;
propagation is allowed only for explicitly timestamped continuous sequences.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import tempfile

import cv2
import numpy as np

from .placement_perception import CLASSES, DEFAULT_ROIS, scaled_roi


DATASET_SCHEMA = "piper-placement-dataset-v1"


def sha256_file(path):
    """Hash source images and model artifacts without loading them into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_manifest(path, manifest):
    """Persist annotation progress atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_manifest(path):
    """Reject leakage, duplicate images and unsupported camera contracts."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema") != DATASET_SCHEMA or manifest.get("classes") != CLASSES:
        raise ValueError("invalid placement dataset schema/classes")
    seen, groups, serials = set(), {}, {}
    for record in manifest["records"]:
        if record["camera_role"] not in DEFAULT_ROIS or record["split"] not in (
            "train",
            "val",
            "test",
        ):
            raise ValueError("invalid dataset camera or split")
        if record["image_sha256"] in seen:
            raise ValueError("duplicate image content in placement dataset")
        seen.add(record["image_sha256"])
        group = record["run_id"]
        if group in groups and groups[group] != record["split"]:
            raise ValueError(f"complete run crosses dataset splits: {group}")
        groups[group] = record["split"]
        serial = record.get("camera_serial")
        role = record["camera_role"]
        if serial is not None:
            if role in serials and serials[role] != str(serial):
                raise ValueError("one camera role contains multiple physical serials")
            serials[role] = str(serial)
        scaled_roi(record["roi_xyxy_640x480"], (480, 640))
        if record.get("status") == "pseudo" and record["split"] != "train":
            raise ValueError("pseudo labels must never enter validation/test splits")
    return manifest


def prepare_dataset(results_root, output, *, seed=7, keyframes_per_camera=30):
    """Select diverse keyframes and leave the rest available for propagation."""
    root, output = Path(results_root).resolve(), Path(output).resolve()
    if keyframes_per_camera < 1:
        raise ValueError("keyframes per camera must be positive")
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise ValueError("dataset already exists; annotations will not be overwritten")
    candidates, content = [], set()
    for path in sorted(root.rglob("*_raw.png")):
        name = path.name
        role = (
            "wrist"
            if name.startswith("wrist_column_")
            else "side" if name.startswith("side_servo_") else None
        )
        if role is None:
            continue
        parts = path.relative_to(root).parts
        if "attempts" in parts:
            run_id = "/".join(parts[: parts.index("attempts")])
        else:
            run_id = "/".join(parts[:-1])
        digest = sha256_file(path)
        if digest in content:
            continue
        content.add(digest)
        candidates.append((path, role, run_id, digest))
    runs = sorted({row[2] for row in candidates})
    if len(runs) < 3:
        raise ValueError("at least three complete runs are required for train/val/test")
    random.Random(seed).shuffle(runs)
    count = max(1, round(0.15 * len(runs)))
    splits = {
        run: ("test" if i < count else "val" if i < 2 * count else "train")
        for i, run in enumerate(runs)
    }
    records = []
    for path, role, run_id, digest in candidates:
        context = {}
        metadata = path.parent / "v1_manifest.json"
        if metadata.is_file():
            run = json.loads(metadata.read_text(encoding="utf-8"))
            arguments = run.get("arguments") or {}
            context = {
                "target_box": arguments.get("place_box"),
                "target_slot": arguments.get("place_slot"),
                "servo_z_m": arguments.get("side_place_servo_z"),
                "camera_serial": (run.get("camera_serials") or {}).get(role),
            }
        records.append(
            {
                "id": digest[:16],
                "image": str(path),
                "image_sha256": digest,
                "camera_role": role,
                "run_id": run_id,
                "split": splits[run_id],
                "roi_xyxy_640x480": DEFAULT_ROIS[role],
                "status": "unlabeled",
                "keyframe": False,
                "mask": None,
                **context,
            }
        )
    # Round-robin runs before selecting more images from one run. This avoids
    # filling the small human budget with near-identical stationary frames.
    for role in DEFAULT_ROIS:
        for split in ("train", "val", "test"):
            by_run = defaultdict(list)
            for record in records:
                if record["camera_role"] == role and record["split"] == split:
                    by_run[record["run_id"]].append(record)
            pools = list(by_run.values())
            random.Random(seed).shuffle(pools)
            for pool in pools:
                random.Random(seed).shuffle(pool)
            budget = keyframes_per_camera if split == "train" else 10
            selected = 0
            while selected < budget and any(pools):
                for pool in pools:
                    if pool and selected < budget:
                        pool.pop()["keyframe"] = True
                        selected += 1
    manifest = {
        "schema": DATASET_SCHEMA,
        "classes": CLASSES,
        "source_root": str(root),
        "split_seed": seed,
        "split_by": "complete_run_both_cameras",
        "records": records,
    }
    output.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest_path, manifest)
    load_manifest(manifest_path)
    return manifest_path


class SamMaskTeacher:
    """Lazy official SAM image predictor; output masks require review."""

    def __init__(self, checkpoint, model_config, device="cuda"):
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as error:
            raise RuntimeError(
                "install official SAM 2; see docs/learned_placement.md"
            ) from error
        if not Path(checkpoint).is_file():
            raise RuntimeError(f"SAM checkpoint is missing: {checkpoint}")
        self.predictor = SAM2ImagePredictor(
            build_sam2(model_config, str(checkpoint), device=device)
        )

    def set_image(self, image):
        """Compute the image embedding once for all annotation prompts."""
        self.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    def predict(self, points, labels, box):
        """Return the top scored visible mask, not a training acceptance."""
        if not points or not any(labels):
            raise ValueError(
                "add at least one positive point inside the selected object"
            )
        masks, scores, _ = self.predictor.predict(
            point_coords=np.asarray(points, np.float32),
            point_labels=np.asarray(labels, np.int32),
            box=np.asarray(box, np.float32),
            multimask_output=True,
        )
        index = int(np.argmax(scores))
        return masks[index].astype(bool), float(scores[index])


def read_record(record, manifest_path, *, require_mask=False):
    """Load source RGB and indexed labels, validating their shape and content."""
    path = Path(record["image"])
    if sha256_file(path) != record["image_sha256"]:
        raise ValueError(f"source image changed after dataset preparation: {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot decode source image: {path}")
    labels = np.zeros(image.shape[:2], np.uint8)
    if record.get("mask"):
        labels = cv2.imread(
            str(Path(manifest_path).parent / record["mask"]), cv2.IMREAD_UNCHANGED
        )
        if (
            labels is None
            or labels.shape != image.shape[:2]
            or labels.dtype != np.uint8
            or not set(np.unique(labels)).issubset({0, 1, 2, 255})
        ):
            raise ValueError(f"invalid indexed annotation for {path}")
    elif require_mask:
        raise ValueError(f"annotation is missing: {path}")
    return image, labels


def annotation_window_closed(window):
    """Check closure without treating unsupported GTK visibility as closed."""
    try:
        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
        if np.isfinite(visible) and visible >= 0:
            return visible == 0
        # OpenCV 4.5.4's GTK backend returns -1 for WND_PROP_VISIBLE even
        # while displaying an image. Its image rectangle is supported.
        _, _, width, height = cv2.getWindowImageRect(window)
        return width < 0 or height < 0
    except cv2.error:
        # Querying a window that the operator closed can raise instead.
        return True


def validate_geometry_annotations(geometry, *, require_tip=False):
    """Require finite clicks and enough vertical span for a divider fit."""
    tip = geometry.get("tip_center")
    if require_tip and tip is None:
        raise ValueError("Press t, then click the visible tube tip before saving")
    if tip is not None:
        values = np.asarray(tip, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError("Tube tip must be one finite image point; press t to redo")
    for name, side, key in (
        ("slot_left_line", "Left", "j"),
        ("slot_right_line", "Right", "k"),
    ):
        points = geometry.get(name)
        if points is None:
            continue
        values = np.asarray(points, dtype=float)
        if values.size == 0:
            continue  # A tip-only annotation is allowed when dividers are hidden.
        if values.shape != (2, 2) or not np.isfinite(values).all():
            raise ValueError(
                f"{side} slot line needs two finite points; press {key} to redo"
            )
        gap = abs(values[1, 1] - values[0, 1])
        if gap < 10:
            raise ValueError(
                f"{side} slot line: y gap {gap:g}px; need >=10px. "
                f"Press {key} to redo"
            )


def annotate_dataset(arguments):
    """Open an offline point/brush editor; never open cameras or CAN."""
    if arguments.limit < 1:
        raise ValueError("annotation limit must be positive")
    path = Path(arguments.manifest).resolve()
    manifest = load_manifest(path)
    selected_ids = set(getattr(arguments, "record_id", None) or [])
    available_ids = {
        record["id"] for record in manifest["records"]
        if record["camera_role"] == arguments.camera
        and record["split"] == arguments.split
    }
    if selected_ids - available_ids:
        raise ValueError(
            "annotation record ids do not belong to this camera/split: "
            + ", ".join(sorted(selected_ids - available_ids))
        )
    records = [
        record
        for record in manifest["records"]
        if record["camera_role"] == arguments.camera
        and record["split"] == arguments.split
        and (not selected_ids or record["id"] in selected_ids)
        and (
            getattr(arguments, "include_reviewed", False)
            or (
                (not record.get("geometry_reviewed"))
                if arguments.geometry_only
                else record.get("status") != "reviewed"
            )
        )
        and (
            record.get("keyframe") or arguments.all_frames
            or record["id"] in selected_ids
        )
    ]
    progress = {
        "camera": arguments.camera,
        "split": arguments.split,
        "shown": 0,
        "saved_masks": 0,
        "saved_geometry": 0,
        "skipped": 0,
    }

    def summary(reason):
        progress["exit_reason"] = reason
        progress["remaining"] = sum(
            not record.get("geometry_reviewed")
            if arguments.geometry_only
            else record.get("status") != "reviewed"
            for record in records
        )
        return progress

    if not records:
        return summary("no_pending_frames")
    teacher = (
        None
        if arguments.manual or arguments.geometry_only
        else SamMaskTeacher(
            arguments.sam_checkpoint, arguments.sam_config, arguments.device
        )
    )
    window = (
        "Placement geometry | t tip j left k right | s save n skip q quit"
        if arguments.geometry_only
        else "Placement labels | 1 tube 2 gripper p SAM b brush | t tip j/k slot lines | s save n skip q quit"
    )
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        for record in records[: arguments.limit]:
            image, labels = read_record(record, path)
            roi = scaled_roi(record["roi_xyxy_640x480"], image.shape)
            if teacher is not None:
                teacher.set_image(image)
            state = {"class": 1, "brush": teacher is None, "points": [], "labels": []}
            state["validation_error"] = None
            geometry = dict(record.get("geometry") or {})
            state["geometry_key"] = "tip_center" if arguments.geometry_only else None

            def mouse(event, x, y, flags, _):
                if state["geometry_key"] and event == cv2.EVENT_LBUTTONDOWN:
                    key = state["geometry_key"]
                    if key == "tip_center":
                        geometry[key] = [x, y]
                        state["geometry_key"] = None
                    else:
                        points = geometry.setdefault(key, [])
                        points.append([x, y])
                        if len(points) == 2:
                            state["geometry_key"] = None
                    return
                if arguments.geometry_only:
                    return
                if not (roi[0] <= x < roi[2] and roi[1] <= y < roi[3]):
                    return
                if state["brush"]:
                    if event == cv2.EVENT_LBUTTONDOWN or (
                        event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON
                    ):
                        cv2.circle(
                            labels, (x, y), arguments.brush_radius, state["class"], -1
                        )
                    if event == cv2.EVENT_RBUTTONDOWN or (
                        event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_RBUTTON
                    ):
                        cv2.circle(labels, (x, y), arguments.brush_radius, 0, -1)
                elif event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                    state["points"].append([x, y])
                    state["labels"].append(int(event == cv2.EVENT_LBUTTONDOWN))

            cv2.setMouseCallback(window, mouse)
            progress["shown"] += 1
            print(
                f"{record['camera_role']} {record['split']} {record['run_id']} "
                f"box={record.get('target_box', '?')} "
                f"slot={record.get('target_slot', '?')} {record['image']}",
                flush=True,
            )
            while True:
                overlay = image.copy()
                if not arguments.geometry_only:
                    for index, color in (
                        (1, (0, 210, 0)),
                        (2, (210, 70, 0)),
                        (255, (150, 150, 150)),
                    ):
                        selected = labels == index
                        overlay[selected] = (
                            0.55 * overlay[selected] + 0.45 * np.asarray(color)
                        ).astype(np.uint8)
                cv2.rectangle(overlay, roi[:2], roi[2:], (0, 255, 255), 1)
                if "tip_center" in geometry:
                    cv2.circle(
                        overlay, tuple(geometry["tip_center"]), 4, (255, 0, 255), -1
                    )
                for key in ("slot_left_line", "slot_right_line"):
                    points = geometry.get(key, [])
                    for point in points:
                        cv2.circle(overlay, tuple(point), 3, (255, 0, 255), -1)
                    if len(points) == 2:
                        cv2.line(
                            overlay,
                            tuple(points[0]),
                            tuple(points[1]),
                            (255, 0, 255),
                            1,
                        )
                for point, positive in zip(state["points"], state["labels"]):
                    cv2.circle(
                        overlay,
                        tuple(point),
                        4,
                        (0, 255, 0) if positive else (0, 0, 255),
                        -1,
                    )
                if arguments.geometry_only:
                    context = (
                        f"{record['camera_role']} {record['split']} "
                        f"box {record.get('target_box', '?')} "
                        f"slot {record.get('target_slot', '?')} "
                        f"{progress['shown']}/{min(arguments.limit, len(records))}"
                    )
                    pending = state["geometry_key"]
                    if pending == "tip_center":
                        instruction = "Next: LEFT-click tube tip center (1 point)"
                    elif pending in ("slot_left_line", "slot_right_line"):
                        side = "left" if pending == "slot_left_line" else "right"
                        count = len(geometry.get(pending, []))
                        instruction = (
                            f"Next: LEFT-click {side} slot line ({count}/2 points)"
                        )
                    else:
                        instruction = "Choose T/J/K to add or redo; S saves this frame"
                    for row, message in enumerate(
                        (
                            context,
                            instruction,
                            "T tip | J left (2) | K right (2) | S save | N skip | Q quit",
                            state["validation_error"] or
                            "J/K points: y gap >=10px; prefer 40-60px on the visible line",
                        )
                    ):
                        cv2.putText(
                            overlay, message, (8, 22 + row * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 0, 255) if row == 3 and state["validation_error"]
                            else (255, 255, 255), 1,
                        )
                else:
                    cv2.putText(
                        overlay,
                        f"class={state['class']} brush={state['brush']} {record['split']}",
                        (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )
                cv2.imshow(window, overlay)
                key = cv2.waitKey(30) & 255
                if key in (ord("q"), 27):
                    return summary("quit")
                if annotation_window_closed(window):
                    return summary("window_closed")
                if key == ord("n"):
                    progress["skipped"] += 1
                    break
                if key in (ord("t"), ord("j"), ord("k")):
                    target = {
                        ord("t"): "tip_center",
                        ord("j"): "slot_left_line",
                        ord("k"): "slot_right_line",
                    }[key]
                    geometry.pop(target, None)
                    state["geometry_key"] = target
                    state["validation_error"] = None
                elif key in (ord("0"), ord("1"), ord("2"), ord("i")):
                    state["class"] = 255 if key == ord("i") else key - ord("0")
                    state["points"], state["labels"] = [], []
                elif key == ord("b"):
                    state["brush"] = not state["brush"]
                elif key == ord("c"):
                    state["points"], state["labels"] = [], []
                elif (
                    key == ord("p") and teacher is not None and state["class"] in (1, 2)
                ):
                    try:
                        predicted, score = teacher.predict(
                            state["points"], state["labels"], roi
                        )
                        limited = np.zeros_like(predicted)
                        limited[roi[1] : roi[3], roi[0] : roi[2]] = predicted[
                            roi[1] : roi[3], roi[0] : roi[2]
                        ]
                        labels[labels == state["class"]] = 0
                        labels[limited] = state["class"]
                        print(
                            f"SAM proposal score={score:.3f}; review sides/end before saving",
                            flush=True,
                        )
                    except (ValueError, RuntimeError) as error:
                        print(error, flush=True)
                elif key == ord("s"):
                    if arguments.geometry_only:
                        try:
                            validate_geometry_annotations(geometry, require_tip=True)
                        except ValueError as error:
                            state["validation_error"] = str(error)
                            print(error, flush=True)
                            continue
                        record.update(geometry=geometry, geometry_reviewed=True)
                        save_manifest(path, manifest)
                        progress["saved_geometry"] += 1
                        break
                    if not np.any(labels == 1) and not arguments.allow_empty:
                        print(
                            "A reviewed frame requires a visible tube mask; n skips an unknown frame",
                            flush=True,
                        )
                        continue
                    destination = path.parent / "masks" / f"{record['id']}.png"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(destination), labels):
                        raise OSError(f"cannot save annotation mask: {destination}")
                    record.update(
                        mask=str(destination.relative_to(path.parent)),
                        status="reviewed",
                        geometry=geometry,
                        label_source=(
                            "human_reviewed_sam" if teacher else "human_manual"
                        ),
                    )
                    save_manifest(path, manifest)
                    progress["saved_masks"] += 1
                    break
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass
    return summary("batch_finished")


def validate_sequence(sequence_path, manifest):
    """Require actual continuous timestamps, one camera, one training run."""
    sequence = json.loads(Path(sequence_path).read_text(encoding="utf-8"))
    frames = sequence["frames"]
    if len(frames) < 2:
        raise ValueError("propagation requires at least two raw RGB frames")
    times = np.asarray([frame["timestamp_s"] for frame in frames], float)
    if (
        not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or np.max(np.diff(times)) > 0.2
    ):
        raise ValueError(
            "propagation requires increasing source timestamps with gaps <= 0.2 s"
        )
    lookup = {
        str(Path(record["image"]).resolve()): record for record in manifest["records"]
    }
    records = [lookup[str(Path(frame["image"]).resolve())] for frame in frames]
    if (
        len({record["run_id"] for record in records}) != 1
        or len({record["camera_role"] for record in records}) != 1
        or any(record["split"] != "train" for record in records)
    ):
        raise ValueError(
            "SAM propagation must stay inside one camera and one training run"
        )
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("propagation cannot contain duplicate frames")
    if records[0].get("status") != "reviewed":
        raise ValueError("review the first sequence frame before propagation")
    return records


def pseudo_mask_quality(labels, anchor, roi):
    """Queue obvious propagation drift for review instead of training on it."""
    current, reference = labels == 1, anchor == 1
    area, baseline = np.count_nonzero(current), np.count_nonzero(reference)
    if baseline == 0 or not 0.35 * baseline <= area <= 2.5 * baseline:
        return {"accepted": False, "reason": "tube_area_drift"}
    _, _, stats, _ = cv2.connectedComponentsWithStats(current.astype(np.uint8))
    if stats[1:, cv2.CC_STAT_AREA].max() < 0.9 * area:
        return {"accepted": False, "reason": "fragmented_tube_mask"}
    current_center = np.asarray(np.nonzero(current)).mean(axis=1)[::-1]
    reference_center = np.asarray(np.nonzero(reference)).mean(axis=1)[::-1]
    if np.linalg.norm(current_center - reference_center) > 0.2 * max(
        roi[2] - roi[0], roi[3] - roi[1]
    ):
        return {"accepted": False, "reason": "tube_center_drift"}
    return {"accepted": True, "reason": "proposal_only_not_human_reviewed"}


def propagate_dataset(arguments):
    """Use official SAM video mask propagation only on explicit raw sequences."""
    path = Path(arguments.manifest).resolve()
    manifest = load_manifest(path)
    records = validate_sequence(arguments.sequence_json, manifest)
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as error:
        raise RuntimeError("install official SAM 2 for propagation") from error
    predictor = build_sam2_video_predictor(
        arguments.sam_config, arguments.sam_checkpoint, device=arguments.device
    )
    first_image, first_labels = read_record(records[0], path, require_mask=True)
    objects = [index for index in (1, 2) if np.any(first_labels == index)]
    with tempfile.TemporaryDirectory(prefix="piper-sam-raw-") as directory:
        # The official loader accepts numbered JPEG frames. These temporary
        # inference inputs never replace original PNG training images.
        for index, record in enumerate(records):
            image, _ = read_record(record, path)
            if image.shape != first_image.shape:
                raise ValueError("sequence image shape changed")
            cv2.imwrite(
                str(Path(directory) / f"{index:06d}.jpg"),
                image,
                [cv2.IMWRITE_JPEG_QUALITY, 100],
            )
        state = predictor.init_state(video_path=directory)
        for index, record in enumerate(records):
            if record.get("status") == "reviewed":
                _, labels = read_record(record, path, require_mask=True)
                for object_id in objects:
                    if np.any(labels == object_id):
                        predictor.add_new_mask(
                            state,
                            frame_idx=index,
                            obj_id=object_id,
                            mask=labels == object_id,
                        )
        for index, ids, logits in predictor.propagate_in_video(
            state, start_frame_idx=0
        ):
            record = records[index]
            if record.get("status") == "reviewed":
                continue
            labels = np.zeros(first_labels.shape, np.uint8)
            for object_id, logit in zip(ids, logits):
                visible = logit.squeeze().detach().cpu().numpy() > 0
                labels[visible] = object_id
            roi = scaled_roi(record["roi_xyxy_640x480"], labels.shape)
            clipped = np.zeros_like(labels)
            clipped[roi[1] : roi[3], roi[0] : roi[2]] = labels[
                roi[1] : roi[3], roi[0] : roi[2]
            ]
            quality = pseudo_mask_quality(clipped, first_labels, roi)
            destination = path.parent / "masks" / f"{record['id']}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(destination), clipped)
            record.update(
                mask=str(destination.relative_to(path.parent)),
                status="pseudo" if quality["accepted"] else "needs_review",
                label_source="sam_video_proposal",
                keyframe=True,
                pseudo_quality=quality,
            )
        save_manifest(path, manifest)
