"""Export both boxes at grid and tube-top heights in original-image pixels."""

from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .geometry import RackGeometry
from .inputs import normalize_camera
from .service import make_locator
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.types import Frame


def input_reference(path, output):
    """Store relocatable paths relative to the projection JSON directory."""
    return {"path": os.path.relpath(path, output),
            "sha256": sha256(path.read_bytes()).hexdigest()}


def draw_projection(image, boxes, plane, height_mm, *, label_slots=True):
    """Keep the overlay at the original resolution and color boxes separately."""
    overlay = image.copy()
    colors = {"1": (100, 255, 100), "2": (255, 255, 0)}
    title = "SLOT TOP" if plane == "grid" else "TUBE TOP"
    cv2.rectangle(overlay, (0, 0), (image.shape[1] - 1, 29), (24, 24, 24), -1)
    cv2.putText(overlay, f"{title} | Z={height_mm:g} mm | BOX 1 + BOX 2",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1,
                cv2.LINE_AA)
    height, width = image.shape[:2]
    for box_id, box in boxes.items():
        color = colors[box_id]
        for slot, point in box["slots_px"].items():
            if not (0 <= point[0] < width and 0 <= point[1] < height):
                continue
            pixel = tuple(int(round(v)) for v in point)
            cv2.drawMarker(overlay, pixel, color, cv2.MARKER_CROSS, 4, 1)
            if not label_slots:
                continue
            size = cv2.getTextSize(slot, cv2.FONT_HERSHEY_SIMPLEX, .25, 1)[0]
            origin = (pixel[0] - size[0] // 2, pixel[1] - 4)
            cv2.putText(overlay, slot, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        .25, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(overlay, slot, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        .25, color, 1, cv2.LINE_AA)
        points = np.asarray(list(box["slots_px"].values()))
        origin = (int(np.clip(points[:, 0].min(), 0, max(0, width - 80))),
                  int(np.clip(points[:, 1].min() - 18, 45, height - 5)))
        cv2.putText(overlay, f"BOX {box_id}", origin, cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(overlay, f"BOX {box_id}", origin, cv2.FONT_HERSHEY_SIMPLEX,
                    .45, color, 1, cv2.LINE_AA)
    return overlay


def export_projections(config, image_path, camera_path, output, *, overwrite=False,
                       rack_pose_path=None, label_slots=True, planes=None):
    """Write two 200-point JSON tables and their matching annotated images."""
    image_path, camera_path, output = (
        Path(p).resolve() for p in (image_path, camera_path, output)
    )
    geometry_path = config.path(config["observation"]["rack_geometry_path"]).resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unreadable original wrist image: {image_path}")
    height, width = image.shape[:2]
    camera = normalize_camera(
        json.loads(camera_path.read_text()), serial=config["camera"]["serial"],
        image_size=(width, height),
    )
    source = json.loads(geometry_path.read_text())
    if not {"1", "2"} <= set(source["racks"]):
        raise ValueError("Import both box 1 and box 2 geometry before exporting")
    racks = {key: RackGeometry(source["racks"][key]) for key in ("1", "2")}
    grid_z_m = float(racks["1"].data.get("slot_plane_z_m", 0.))
    for key, rack in racks.items():
        if rack.box_id != int(key):
            raise ValueError("Rack key and stored box identity disagree")
        if (rack.data.get("slot_plane_z_m", 0.) != grid_z_m
                or not np.allclose([p[2] for p in rack.slots.values()], grid_z_m, atol=1e-9, rtol=0)):
            raise ValueError("Both boxes must use the declared grid plane")
        if rack.mouth_height_m is None or rack.mouth_height_m <= 0:
            raise ValueError("Import a positive measured tube mouth height for both boxes")
    if not np.isclose(racks["1"].mouth_height_m, racks["2"].mouth_height_m):
        raise ValueError("Both boxes must use the same tube-top height for this export")
    grid_z_mm = grid_z_m * 1000
    mouth_z_mm = (grid_z_m + racks["1"].mouth_height_m) * 1000
    available_planes = [("grid", grid_z_mm, f"boxes_slot_top_z{grid_z_mm:g}mm"),
                        ("mouth", mouth_z_mm, f"boxes_tube_top_z{mouth_z_mm:g}mm")]
    if planes is not None and (not planes or not set(planes) <= {"grid", "mouth"}):
        raise ValueError("Projection planes must select grid and/or mouth")
    planes = [p for p in available_planes if planes is None or p[0] in planes]
    destinations = [output / f"{stem}_{suffix}" for _, _, stem in planes
                    for suffix in ("pixels.json", "overlay.png")]
    inputs = {image_path, camera_path, geometry_path}
    if any(path.resolve() in inputs for path in destinations):
        raise ValueError("Projection outputs must not overwrite input files")
    if not overwrite and any(path.exists() for path in destinations):
        raise FileExistsError("Projection outputs already exist; use --overwrite to regenerate")
    shared_pose = None
    if rack_pose_path is not None:
        from tube_sorting.common.calibration.camera.rack_pose import load_pose_estimate
        shared_pose = load_pose_estimate(rack_pose_path, image=image_path, camera=camera_path,
                                         geometry=geometry_path)
    else:
        frame = Frame("wrist", camera["serial"], 0, 0., image)
        locator = make_locator(config)
        correspondences = {key: locator.correspondences(frame, rack)
                           for key, rack in racks.items()}
    prepared = []
    for plane, height_mm, stem in planes:
        boxes = {}
        for key, rack in racks.items():
            if shared_pose is None:
                obj, img = correspondences[key]
                projected = rack.project(obj, img, intrinsics=camera["matrix"],
                                         distortion=camera["distortion"], plane=plane)
            else:
                from tube_sorting.common.calibration.camera.transforms import transform_points
                transform = np.asarray(shared_pose["T_camera_rack"])
                all_points = np.array(list(rack.slots.values()))
                all_points[:, 2] = height_mm / 1000
                if np.any(transform_points(transform, all_points)[:, 2] <= 0):
                    raise ValueError("Joint rack pose places slots behind camera")
                pixels = cv2.projectPoints(all_points, cv2.Rodrigues(transform[:3, :3])[0],
                                           transform[:3, 3], np.asarray(camera["matrix"]),
                                           np.asarray(camera["distortion"]))[0].reshape(-1, 2)
                projected = dict(zip(rack.slots, pixels))
            points = np.asarray(list(projected.values()))
            inside = ((points[:, 0] >= 0) & (points[:, 0] < width)
                      & (points[:, 1] >= 0) & (points[:, 1] < height))
            boxes[key] = {
                "box_id": rack.box_id, "rack_id": rack.rack_id,
                "point_count": len(projected), "points_inside_image": int(inside.sum()),
                "slots_px": {name: point.tolist() for name, point in projected.items()},
            }
        payload = {
            "schema_version": 1, "kind": "dual_box_projection", "plane": plane,
            "height_above_grid_mm": height_mm - grid_z_mm, "rack_z_mm": height_mm,
            "annotation_style": "slot_labels" if label_slots else "points_only",
            "coordinate_system": "original_image_pixels", "point_format": ["u_px", "v_px"],
            "pixel_origin": "top_left; u increases right, v increases down",
            "image": dict(input_reference(image_path, output), width=width, height=height),
            "camera": input_reference(camera_path, output),
            "geometry": input_reference(geometry_path, output),
            "point_count": sum(box["point_count"] for box in boxes.values()),
            "boxes": boxes,
            "notes": [
                "Both boxes use measured geometry; no manual pixel shift is applied.",
                "Tube-top points are nominal slot-axis positions, including empty slots.",
                "These projections are not occupancy detections or robot-base coordinates.",
                "Independent physical projection accuracy remains unverified.",
            ],
        }
        if shared_pose is not None:
            payload["rack_pose"] = input_reference(Path(rack_pose_path).resolve(), output)
            if "refinement" in shared_pose:
                payload["refinement"] = shared_pose["refinement"]
            payload["marker_ids"] = shared_pose["marker_ids"]
            payload["T_camera_rack"] = shared_pose["T_camera_rack"]
        overlay = draw_projection(image, boxes, plane, height_mm, label_slots=label_slots)
        ok, encoded = cv2.imencode(".png", overlay)
        if not ok:
            raise OSError("Could not encode the projection overlay")
        prepared.append((stem, payload, encoded.tobytes()))
    output.mkdir(parents=True, exist_ok=True)
    for stem, payload, encoded in prepared:
        atomic_json(output / f"{stem}_pixels.json", payload)
        (output / f"{stem}_overlay.png").write_bytes(encoded)
    return {"output": str(output), "points_per_plane": 200,
            "heights_mm": [height for _, height, _ in planes],
            "files": [path.name for path in destinations]}
