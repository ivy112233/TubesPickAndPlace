"""CAD/measurement geometry assigns physical slot identity before projection."""

import cv2
import numpy as np

from tube_sorting.common.workflow.types import ROW_LABELS, slot_indices


def regular_slot_table(origin, row_vector, column_vector):
    """Build a metric table from measured pitch vectors, never jaw width."""
    origin, row_vector, column_vector = (np.asarray(v, float) for v in (origin, row_vector, column_vector))
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (origin, row_vector, column_vector)):
        raise ValueError("CAD vectors must contain finite x/y/z in metres")
    if np.linalg.norm(np.cross(row_vector, column_vector)) <= 1e-9:
        raise ValueError("Row and column vectors must span a plane")
    return {f"{label}{col+1}": (origin+row*row_vector+col*column_vector).tolist()
            for row, label in enumerate(ROW_LABELS) for col in range(10)}


class RackGeometry:
    def __init__(self, data):
        self.data = data
        self.rack_id = str(data["rack_id"])
        self.box_id = int(data["box_id"])
        if not self.rack_id or self.box_id not in {1, 2}:
            raise ValueError("Rack requires an identity and box 1 or 2")
        self.slots = {s: np.asarray(p, float) for s, p in data["slots_m"].items()}
        for slot, point in self.slots.items():
            slot_indices(slot)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError(f"Invalid metric slot point: {slot}")
        expected = {f"{r}{c}" for r in ROW_LABELS for c in range(1, 11)}
        if set(self.slots) != expected:
            raise ValueError("Rack geometry must explicitly describe all 100 slots")
        height = data.get("tube_mouth_height_m")
        self.mouth_height_m = None if height is None else float(height)
        if self.mouth_height_m is not None and (
            not np.isfinite(self.mouth_height_m) or self.mouth_height_m < 0
        ):
            raise ValueError("Tube mouth height must be finite and nonnegative in metres")

    def project(self, object_points, image_points, *, intrinsics=None, distortion=None,
                plane="grid"):
        """Project slot axes at the grid surface or measured mouth height.

        Mouths are nominal points above each slot along positive rack Z.
        Their projection seeds detection; it does not measure tube tilt.
        """
        if plane not in {"grid", "mouth"}:
            raise ValueError("Projection plane must be grid or mouth")
        if plane == "mouth" and self.mouth_height_m is None:
            raise ValueError("Mouth projection requires measured tube_mouth_height_m")
        object_points = np.asarray(object_points, dtype=float).reshape(-1, 3)
        image_points = np.asarray(image_points, dtype=float).reshape(-1, 2)
        if len(object_points) < 4 or len(object_points) != len(image_points):
            raise ValueError("At least four labeled point correspondences are required")
        if not np.isfinite(object_points).all() or not np.isfinite(image_points).all():
            raise ValueError("Point correspondences must be finite")
        all_slots = np.asarray(list(self.slots.values()))
        if plane == "mouth":
            all_slots[:, 2] += self.mouth_height_m
        coplanar = np.ptp(np.r_[object_points[:, 2], all_slots[:, 2]]) < 1e-7
        if intrinsics is not None:
            intrinsics = np.asarray(intrinsics, float).reshape(3, 3)
            if not np.isfinite(intrinsics).all() or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
                raise ValueError("Invalid camera intrinsics")
        if distortion is not None:
            distortion = np.asarray(distortion, dtype=float)
        if coplanar:
            if intrinsics is not None:
                image_points = cv2.undistortPoints(image_points[:, None, :], intrinsics, distortion, P=intrinsics).reshape(-1, 2)
            if np.linalg.matrix_rank(object_points[:, :2]-object_points[0, :2]) < 2:
                raise ValueError("CAD correspondences are collinear")
            h, _ = cv2.findHomography(object_points[:, :2], image_points, method=cv2.RANSAC, ransacReprojThreshold=3.)
            if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
                raise ValueError("Rack homography could not be estimated")
            projected = cv2.perspectiveTransform(all_slots[:, None, :2], h).reshape(-1, 2)
            # Return coordinates in the same raw image space consumed by models.
            if intrinsics is not None and distortion is not None:
                normalized = cv2.undistortPoints(projected[:, None, :], intrinsics, None).reshape(-1, 2)
                rays = np.c_[normalized, np.ones(len(normalized))]
                projected = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), intrinsics, distortion)[0].reshape(-1, 2)
        else:
            if intrinsics is None:
                raise ValueError("Noncoplanar tags/slots require measured camera intrinsics and 3-D tag coordinates")
            # One flat marker can be at a different height from the slots.
            # Use the planar initializer in that case; EPNP remains available
            # for four spatial points, where iterative DLT needs more points.
            planar_marker = np.linalg.matrix_rank(object_points - object_points[0]) == 2
            ok, rvec, tvec = cv2.solvePnP(object_points, image_points, intrinsics, distortion,
                                        flags=cv2.SOLVEPNP_ITERATIVE if planar_marker else cv2.SOLVEPNP_EPNP)
            if ok:
                rvec, tvec = cv2.solvePnPRefineLM(object_points, image_points, intrinsics, distortion, rvec, tvec)
            if not ok:
                raise ValueError("Rack PnP did not produce a pose")
            camera_points = all_slots @ cv2.Rodrigues(rvec)[0].T + tvec.reshape(3)
            if np.any(camera_points[:, 2] <= 0):
                raise ValueError("Rack PnP places slots behind the camera")
            projected = cv2.projectPoints(all_slots, rvec, tvec, intrinsics, distortion)[0].reshape(-1, 2)
        if not np.isfinite(projected).all():
            raise ValueError("Rack projection contains nonfinite points")
        return dict(zip(self.slots, projected))
