"""Exact-frame TAPIR query points, confidence table and a magnified target view."""

import cv2
import numpy as np


def draw_queries(image, original, diagnostics):
    """Draw all available query IDs; never reuse positions from another frame."""
    jaw = diagnostics.get("jaw_switch")
    if jaw:
        height, width = image.shape[:2]
        cv2.rectangle(image, (0, height-24), (width-1, height-1), (15, 15, 15), -1)
        text = (f"JAW gear={jaw['gear']} width={jaw['width_m']*1000:.0f}mm "
                f"occluded={jaw['occluded_points']} switches={jaw['switches']} "
                f"{jaw.get('stage', jaw['mode'])}")
        cv2.putText(image, text, (8, height-7), cv2.FONT_HERSHEY_SIMPLEX, .4,
                    (0, 255, 255), 1, cv2.LINE_AA)
    data = diagnostics.get("query_points") or diagnostics.get("tracking", {}).get("query_points")
    if not data or not data.get("points_px"):
        return image
    points = np.asarray(data["points_px"], float).reshape(-1, 2)
    scores = data.get("scores")
    visible, inliers = data.get("visible_mask"), data.get("inlier_mask")
    seed = data.get("status") == "seed"

    def appearance(index):
        if seed:
            return (0, 255, 255), "S"
        if visible is not None and not visible[index]:
            return (0, 0, 255), "L"
        if inliers is not None and inliers[index]:
            return (0, 255, 0), "I"
        return (0, 165, 255), "V"

    def marks(canvas, origin=(0, 0), scale=1., labels=False):
        for index, point in enumerate(points):
            if not np.isfinite(point).all():
                continue
            u, v = np.rint((point - origin) * scale).astype(int)
            if not (0 <= u < canvas.shape[1] and 0 <= v < canvas.shape[0]):
                continue
            color, _ = appearance(index)
            cv2.circle(canvas, (u, v), 3 if labels else 2, color, -1, cv2.LINE_AA)
            if labels:
                cv2.putText(canvas, str(index), (u+4, v-3), cv2.FONT_HERSHEY_SIMPLEX,
                            .34, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(canvas, str(index), (u+4, v-3), cv2.FONT_HERSHEY_SIMPLEX,
                            .34, color, 1, cv2.LINE_AA)

    marks(image)
    reference = diagnostics.get("reference_projection_px")
    if reference is not None:
        ref = tuple(np.rint(reference).astype(int))
        cv2.circle(image, ref, 6, (255, 255, 0), 1, cv2.LINE_AA)
    valid = points[np.isfinite(points).all(axis=1)]
    if not len(valid):
        return image
    center = np.asarray(diagnostics.get("hint_px", np.median(valid, axis=0)), float)
    radius = float(np.percentile(np.linalg.norm(valid-center, axis=1), 90))
    height, width = original.shape[:2]
    side = min(height, width, max(32, min(160, int(np.ceil(2*radius+14)))))
    x0 = int(np.clip(round(center[0]-side/2), 0, width-side))
    y0 = int(np.clip(round(center[1]-side/2), 0, height-side))
    zoom_size = 200
    zoom = cv2.resize(original[y0:y0+side, x0:x0+side], (zoom_size, zoom_size),
                      interpolation=cv2.INTER_NEAREST)
    marks(zoom, np.asarray([x0, y0]), zoom_size/side, labels=True)
    # Comparison belongs only to the initial frame; it is not a tracked point.
    if reference is not None:
        ref = np.rint((np.asarray(reference)-[x0, y0])*zoom_size/side).astype(int)
        cv2.drawMarker(zoom, tuple(ref), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 15, 1)
    x = width-zoom_size-8 if center[0] < width/2 else 8
    y = 72
    rows = (len(points)+1)//2
    panel_height = 20 + zoom_size + 14*rows + 20
    panel = np.full((panel_height, zoom_size, 3), 18, np.uint8)
    panel[20:20+zoom_size] = zoom
    cv2.putText(panel, f"Queries 0..{len(points)-1} | {data.get('status', '')}", (4, 14),
                cv2.FONT_HERSHEY_SIMPLEX, .4, (240, 240, 240), 1, cv2.LINE_AA)
    for index in range(len(points)):
        color, state = appearance(index)
        score = "--" if scores is None else f"{scores[index]:.2f}"
        label = f"{index:02d} {score} {state}"
        cv2.putText(panel, label, (4+(index//rows)*100, 20+zoom_size+13+(index%rows)*14),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1, cv2.LINE_AA)
    cv2.putText(panel, "S seed I inlier V visible L low", (3, panel_height-5),
                cv2.FONT_HERSHEY_SIMPLEX, .31, (230, 230, 230), 1, cv2.LINE_AA)
    # Only the display copy is altered; raw sensor pixels stay unchanged.
    if y+panel_height <= height and x >= 0:
        image[y:y+panel_height, x:x+zoom_size] = panel
    legend = "Queries: green=inlier orange=visible red=low; #0=center query"
    if reference is not None:
        legend = "Yellow=ID4 seed/queries; cyan=ID4+ID3 projection (reference only)"
    elif seed and diagnostics.get("seed_pose_method") == "dual_aruco":
        legend = f"Yellow=ID4+ID3 joint PnP tube-top seed and {len(points)} TAPIR queries"
    cv2.rectangle(image, (0, 48), (width-1, 66), (15, 15, 15), -1)
    cv2.putText(image, legend, (8, 61),
                cv2.FONT_HERSHEY_SIMPLEX, .35, (230, 230, 230), 1, cv2.LINE_AA)
    return image
