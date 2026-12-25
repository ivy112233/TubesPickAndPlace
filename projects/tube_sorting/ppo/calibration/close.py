"""Close-view vision adapted from wrist_tube_sorter. See reference.json.

These functions use BGR, in metres and native pixels. Changes are limited to
the surrounding API, vectorised transforms, configuration and slot indexing.
Only the caller may say that an order and its empty slot have been verified.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def red_support(image, center, axes, angle, *, hsv=None):
    """Look for red lip outside the pale ellipse in all four angular quadrants."""
    if hsv is None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    local = np.c_[np.cos(theta), np.sin(theta)][:, None, :] * axes
    local = local * np.linspace(1.05, 1.60, 9)[None, :, None]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.rint(local @ rotation.T + center).astype(int)
    inside = ((points[..., 0] >= 0) & (points[..., 0] < image.shape[1])
              & (points[..., 1] >= 0) & (points[..., 1] < image.shape[0]))
    pixels = hsv[np.clip(points[..., 1], 0, image.shape[0] - 1),
                 np.clip(points[..., 0], 0, image.shape[1] - 1)]
    red = (((pixels[..., 0] <= 12) | (pixels[..., 0] >= 168))
           & (pixels[..., 1] >= 80) & (pixels[..., 2] >= 40) & inside)
    rays = np.any(red[:, :-1] & red[:, 1:], axis=1)
    return float(rays.mean()), min(float(part.mean()) for part in np.array_split(rays, 4))


def red_mask(image):
    """Threshold both ends of the red hue interval, excluding gray and darkness."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an original uint8 BGR image")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    return (((hue <= 12) | (hue >= 168))
            & (saturation >= 80) & (value >= 40))


def _project(points, transform, camera):
    return cv2.projectPoints(
        points, cv2.Rodrigues(transform[:3, :3])[0], transform[:3, 3],
        np.asarray(camera["matrix"]), np.asarray(camera["distortion"]),
    )[0].reshape(-1, 2)


def _peaks(channel, template, mask, threshold, *, alternatives=()):
    """Find image features independently of the nearest projected slot."""
    channel = channel.astype(np.float32)
    half = len(template) // 2

    def correlate(pattern):
        scores = cv2.matchTemplate(channel, pattern.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        return np.pad(scores, half)

    response = correlate(template)
    for other in alternatives:
        mask = mask & (response > correlate(other))
    top = cv2.dilate(response, np.ones_like(template, dtype=np.uint8))
    y, x = np.where(mask & (response >= threshold) & (response == top))

    def offset(dx, dy):
        left = response[y - dy, x - dx]
        right = response[y + dy, x + dx]
        return .5 * (right - left) / np.maximum(2 * response[y, x] - left - right, 1e-7)

    return np.column_stack((x + offset(1, 0), y + offset(0, 1)))


def _features(image, pitch):
    red = red_mask(image)
    half = round(pitch / 2)
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    # In the global wrist view the bright rim radius is about 1/3 of the
    # pitch. On global_20261213_152616 ring NCC was .43-.77 vs <=.32 in gaps.
    radius = pitch / 3
    ring = np.exp(-.5 * ((np.hypot(x, y) - radius) / (pitch / 20)) ** 2)
    rims = _peaks(image[:, :, 2], ring, red, .38)
    # White separator junctions appear in all channels. On the same frame
    # NCC >= .50 retained seven exposed crossings on the partially empty box.
    # Reject box walls and lid edges better explained by a single line.
    arms = [np.exp(-.5 * (axis / (pitch / 20)) ** 2) for axis in (x, y)]
    grid = _peaks(image.min(axis=2), np.maximum(*arms), ~red, .50, alternatives=arms)
    return rims, grid


def _fit(points, pixels, initial, camera):
    rvec, tvec = cv2.solvePnPRefineLM(
        points, pixels, np.asarray(camera["matrix"]), np.asarray(camera["distortion"]),
        cv2.Rodrigues(initial[:3, :3])[0], initial[:3, 3].copy())
    fitted = np.eye(4)
    fitted[:3, :3] = cv2.Rodrigues(rvec)[0]
    fitted[:3, 3] = tvec.ravel()
    return fitted


def _valid_pose(fitted, model):
    return (np.isfinite(fitted).all() and ((model @ fitted[:3,:3].T + fitted[:3,3])[:, 2] > 0).all()
            and fitted[:3, 2] @ fitted[:3, 3] < 0)


def _rms(residual):
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def _match_rims(predicted, spacing, occupied, rims):
    """Vote over translations, not nearest slots at the uncorrected pose.

    Half nearest-neighbour spacing makes the acceptance disks disjoint.
    Rank hypotheses by distinct occupied slots first. A neighbouring column
    can have lower pixel residuals on a smaller, incorrect subset.
    """
    expected = predicted[occupied]
    offsets = (rims[:, None] - expected).reshape(-1, 2)
    distance, indices = cKDTree(rims).query(expected + offsets[:, None])
    valid = distance < spacing[occupied] / 2
    counts = valid.sum(axis=1)
    winners = np.flatnonzero(counts == counts.max())
    if counts.max() < 4:
        raise ValueError("Insufficient matching occupied slots")
    best = winners[np.argmin(np.sum(np.where(valid, distance ** 2, 0.), axis=1)[winners])]
    # A tie that relabels a rim is not evidence of a particular row/column.
    assignment = np.full(len(rims), -1, int)
    assignment[indices[best, valid[best]]] = np.flatnonzero(valid[best])
    alternatives = assignment[indices[winners]]
    conflict = (alternatives != np.arange(len(expected))) & (alternatives >= 0)
    if np.any(valid[winners] & conflict):
        raise ValueError("Ambiguous close-view rim correspondences")
    matched = np.flatnonzero(occupied)[valid[best]]
    return matched, rims[indices[best, valid[best]]], offsets[best]


def _unique_pattern(indices, occupied):
    """A periodic patch alone cannot establish absolute row and column."""
    rc = np.column_stack(np.unravel_index(indices, (10, 10)))
    for row, col in np.argwhere(occupied.reshape(10, 10)):
        delta = np.array([row, col]) - rc[0]
        shifted = rc + delta
        if not delta.any() or shifted.min() < 0 or shifted.max() >= 10:
            continue
        if occupied.reshape(10, 10)[tuple(shifted.T)].all():
            return False
    return True


def _spacing(points):
    return cKDTree(points).query(points, k=2)[0][:, 1]


def rim_contours(image,pitch,neutral=.285):
    """Inner holes bounded by pale lips. A source of *candidate* points only."""
    b,g,r=np.float32(image).transpose(2,0,1)
    mask=np.uint8((r>85.)&(np.minimum(b,g)>neutral*r)&(np.maximum(b,g)<.78*r))
    contours,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
    points=[]
    for i,c in enumerate(contours):
        if len(c)<16 or tree[0,i,3]<0:
            continue
        (u,v),(a,b),t=cv2.fitEllipseAMS(c)
        if not (.22*pitch<min(a,b) and .36*pitch<max(a,b)<.88*pitch):
            continue
        if min(a,b)<.48*max(a,b) or cv2.contourArea(c)<.59*a*b:
            continue
        points.append([u,v])
    return np.array(points,dtype=float).reshape(-1,2)


def refine_close_rack(image, camera, slots, occupied, index, initial, height=.015):
    """Run the recorded pose fit with two possible sets of visual measurements.

    Some small synthetic highlights have very little contrast in R. When a
    dense, independently validated set of closed lip contours is available,
    use them before template peaks. Keep all original disambiguation,
    convex-hull and independent-validation checks on both paths.
    """
    args=image,camera,slots,occupied,index,initial,height
    try:
        alt=_refine(*args,inner=True)
        if alt["rim_matches"]>=10 and alt["after_rms_px"]<.60:
            alt["features"]="closed_lip_contours"
            return alt
    except (ValueError,cv2.error,np.linalg.LinAlgError):
        pass
    original=_refine(*args,inner=False)
    original["features"]="real_rim_and_junction_templates"
    return original


def _refine(image, camera, slots, occupied, index, initial, height, *, inner):
    """Return a camera-only pose. Never change the surveyed robot target."""
    grid = np.asarray(slots, float).reshape(10, 10, 3)
    occupied = np.asarray(occupied, bool).reshape(100)
    if occupied[index]:
        raise ValueError("Target must be a visually verified empty slot")
    mouths = grid.reshape(-1, 3) + [0., 0., height]
    junctions = ((grid[1:, 1:] + grid[:-1, :-1]) / 2).reshape(-1, 3)
    model = np.vstack((mouths, junctions))
    seed = np.asarray(initial, dtype=float)
    if not _valid_pose(seed, model):
        raise ValueError("Invalid close-view seed pose")
    original = _project(model, seed, camera)
    # Estimate the rim diameter from horizontal pitch, avoiding row foreshortening.
    pitch = np.median(np.linalg.norm(np.diff(original[:100].reshape(10, 10, 2), axis=1), axis=2))
    if not 4 <= pitch < min(image.shape[:2]) - 1:
        raise ValueError("Unresolved close-view pitch")
    if inner:
        other=np.median(np.linalg.norm(np.diff(original[:100].reshape(10,10,2),axis=0),axis=2))
        pitch=max(pitch,other)
    rims, grid = _features(image, pitch)
    if inner:
        # Match the survey strategy for sensors with strong exposure variation.
        # Select one segmentation before matching, not the best pose afterward.
        levels=camera.get("lip_levels",(.285,))
        rims=max((rim_contours(image,pitch,level) for level in levels),key=len)
    if len(rims) < 4 or occupied.sum() < 4:
        raise ValueError("Insufficient visible occupied rims for close-view registration")
    ids, pixels, shift = _match_rims(original[:100], _spacing(original[:100]), occupied, rims)
    # The two feature types are on different planes. Keep matches fixed
    # while validating, so an incorrect pose cannot recruit another row.
    junctions = original[100:]
    if len(grid):
        dist, nearest = cKDTree(grid).query(junctions + shift)
        good = dist < _spacing(junctions) / 2
        ids = np.r_[ids, 100 + np.flatnonzero(good)]
        pixels = np.vstack((pixels, grid[nearest[good]]))

    def solve(selection, guess):
        points = model[ids[selection]]
        if len(points) < 4 or np.linalg.matrix_rank(points[:, :2] - points[:, :2].mean(0)) < 2:
            raise ValueError("Insufficient distributed close-view features")
        pose = _fit(points, pixels[selection], guess, camera)
        if not _valid_pose(pose, model):
            raise ValueError("Invalid close-view fitted pose")
        return pose

    # Use the same median/MAD outlier policy as global rack refinement.
    fitted = solve(slice(None), seed)
    projected = _project(model, fitted, camera)
    residual = np.linalg.norm(projected[ids] - pixels, axis=1)
    median = np.median(residual)
    limit = median + max(1., 3 * 1.4826 * np.median(abs(residual - median)))
    spacing = np.r_[_spacing(projected[:100]), _spacing(projected[100:])]
    keep = (residual <= limit) & (residual < spacing[ids] / 2)
    ids, pixels = ids[keep], pixels[keep]
    tubes = ids[ids < 100]
    if len(tubes) < 4 or not _unique_pattern(tubes, occupied):
        raise ValueError("Insufficient or ambiguous occupied pattern in close view")
    target = np.asarray(slots, float).reshape(-1, 3)[index]
    hull = cv2.convexHull(model[ids, :2].astype(np.float32))
    if cv2.pointPolygonTest(hull, tuple(target[:2]), False) < 0:
        raise ValueError("Target is outside close-view feature support")
    # Check the rim-derived pose against independent grid junctions. When
    # dividers are occluded, hold back alternating rim correspondences.
    check = ids >= 100
    if not check.any():
        check = (ids // 10 + ids % 10) % 2 == 1
    if not check.any():
        raise ValueError("No independent close-view validation points")
    trial = solve(~check, seed)
    test_error = _project(model[ids[check]], trial, camera) - pixels[check]
    if np.any(np.linalg.norm(test_error, axis=1) >= spacing[ids[check]] / 2):
        raise ValueError("Close-view validation crosses a slot boundary")
    fitted = solve(slice(None), trial)
    projected = _project(model, fitted, camera)
    residual = projected[ids] - pixels
    if np.any(np.linalg.norm(residual, axis=1) >= spacing[ids] / 2):
        raise ValueError("Inconsistent close-view correspondences")
    centre = _project(target[None], fitted, camera)[0]
    if not (0 <= centre[0] < image.shape[1] and 0 <= centre[1] < image.shape[0]):
        raise ValueError("Refined slot outside close view")
    return {
        "status": "refined", "slot_index": index, "pixel_uv": centre.tolist(),
        "T_camera_rack": fitted.tolist(), "initial_shift_px": shift.tolist(),
        "rim_candidates": len(rims), "grid_candidates": len(grid),
        "rim_matches": len(tubes), "grid_matches": len(ids) - len(tubes),
        "before_rms_px": _rms(original[ids] - pixels), "after_rms_px": _rms(residual),
        "validation": {"matches": int(check.sum()), "after_rms_px": _rms(test_error),
                       "before_rms_px": _rms(original[ids[check]] - pixels[check])},
        "rim_pixels": dict(zip(tubes.tolist(), pixels[ids < 100].tolist())),
        "grid_pixels": pixels[ids >= 100].tolist(),
    }
