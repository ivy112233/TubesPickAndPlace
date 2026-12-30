"""Shared D455 geometry for live preview, capture and autonomous inference."""
import cv2
import numpy as np

from common.geometry import finite_vector, from_pose, rigid
from common.kinematics import piper_x_flange_fk
from .signals import ADAPTER, HEIGHT, SERIALS, TOP, WIDTH


def base_flange(joints):
    return from_pose(piper_x_flange_fk()(finite_vector(joints, 6, "joints")))


def optics(camera, key=TOP):
    if camera["serial"] != SERIALS[key] or camera["size"] != [WIDTH, HEIGHT]:
        raise ValueError(f"标定必须对应本工位 {key} 的 640×480 彩色流")
    fx, fy, cx, cy = finite_vector(camera["intrinsics"], 4, "intrinsics")
    if min(fx, fy) <= 0:
        raise ValueError("焦距必须为正")
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return k, finite_vector(camera["coefficients"], 5, "distortion")


METHOD = "wrist_polygon_v1"
SPLIT = "palm_forearm_v2"
EDGES = {"right": "右边", "bottom": "下边", "left": "左边", "top": "上边"}
POSITIONS = ("左", "中", "右")
MIN_SPACING = 12  # D455 pixels between adjacent wrist projections
DEFAULT_MARGIN = 12
MAX_MARGIN = 40
# Editable starting shape in metres. Short edge near the grip, long edge
# towards the operator (-Y initially). These are not measured arm dimensions.
DEFAULT_CORNERS = ((-.080, .070, -.050), (.080, .070, -.050),
                   (.140, -.360, -.050), (-.140, -.360, -.050))


def initial_polygon(config):
    """Reuse camera geometry, including from a legacy config, never its body model."""
    obsolete = {"palm_flange_m", "elbow_base_m", "radii_m", "mask_colors", "mask_pose_count"}
    clean = {k: v for k, v in config.items() if k not in obsolete}
    return dict(clean, mask_method=METHOD, wrist_polygon_m=[list(p) for p in DEFAULT_CORNERS])


def validate_polygon(corners):
    p = np.array(corners, dtype=float)
    if p.shape != (4, 3) or not np.isfinite(p).all() or np.ptp(p[:, 2]) != 0:
        raise ValueError("四个角必须为有限 XYZ 坐标，且在同一基座水平面")
    edges = np.roll(p, -1, axis=0) - p
    turns = np.cross(edges, np.roll(edges, -1, axis=0))[:, 2]
    if not (np.all(turns > 0) or np.all(turns < 0)):
        raise ValueError("请按顺序围成凸四边形，避免重合、交叉或凹角")
    return p


def edge_limit(edge):
    if edge not in EDGES:
        raise ValueError("请选择小臂进入画面的一侧")
    return (HEIGHT if edge in ("left", "right") else WIDTH) - 1


def endpoints(edge, span, inset=0):
    """Two points on one fixed image border, ordered along the image axis."""
    limit = edge_limit(edge)
    lo, hi = span
    if not 0 <= lo < hi <= limit or hi - lo < 2 - 1e-6:
        raise ValueError("入口两点必须在画面边界内并分开")
    vertical = edge in ("left", "right")
    fixed = (WIDTH if vertical else HEIGHT) - 1 - inset if edge in ("right", "bottom") else inset
    return np.array([(fixed, s) if vertical else (s, fixed) for s in span], float)


def check_blend(a, b):
    # Each signed turn of a linearly interpolated quad is a quadratic.
    # Its extrema, not just its endpoints, must keep the same winding.
    def turns(p):
        edges = np.roll(p, -1, axis=0) - p
        return np.cross(edges, np.roll(edges, -1, axis=0))[:, 2]
    c = turns(a)
    end = turns(b)
    quad = 2 * (c + end - 2 * turns((a + b) / 2))
    linear = end - c - quad
    t = np.clip(np.divide(-linear, 2 * quad, out=np.zeros(4), where=quad != 0), 0, 1)
    if np.any(c * end <= 0) or np.any(c * (c + t * (linear + t * quad)) <= 0):
        raise ValueError("两位置间手掌轮廓会交叉，请保持四个点编号方向一致")


class ArmProfile:
    def __init__(self, config):
        self.edge = config.get("entry_edge")
        self.margin = config.get("forearm_margin_px")
        if type(self.margin) is not int or not 0 <= self.margin <= MAX_MARGIN:
            raise ValueError("小臂余量无效")
        samples = config.get("arm_samples")
        if not isinstance(samples, list) or len(samples) != 3 or not all(isinstance(s, dict) for s in samples):
            raise ValueError("需要左、中、右三个位置的遮罩标定")
        self.x = finite_vector([s.get("wrist_x_px") for s in samples], 3, "wrist_x_px")
        if np.any(np.diff(self.x) < MIN_SPACING):
            raise ValueError(f"按画面从左到右标定，相邻腕部横坐标至少相隔 {MIN_SPACING} px")
        self.palms = [validate_polygon(s.get("palm_m")) for s in samples]
        self.spans = [finite_vector(s.get("entry_px"), 2, "entry_px") for s in samples]
        for span in self.spans:
            endpoints(self.edge, span)
        for a, b in zip(self.palms, self.palms[1:]):
            check_blend(a, b)

    def interpolate(self, x):
        if x <= self.x[0]:
            return self.palms[0].copy(), self.spans[0].copy()
        if x >= self.x[-1]:
            return self.palms[-1].copy(), self.spans[-1].copy()
        i = int(x > self.x[1])
        t = (x - self.x[i]) / (self.x[i+1] - self.x[i])
        return tuple(v[i] + t*(v[i+1]-v[i]) for v in (self.palms, self.spans))


def segmented(uv, edge, span, margin):
    """Join the palm to the calibrated border interval. Pad only the forearm."""
    palm = Mask.rasterize(uv)
    entry = endpoints(edge, span)
    center = uv.mean(axis=0)
    dx, dy = entry.mean(axis=0) - center
    length = np.hypot(dx, dy)
    if length < 1:
        raise ValueError("握持点过于接近入口中心，请检查入画边")
    normal = np.array([-dy, dx]) / length
    radius = .4 * np.ptp(uv @ normal)
    near = center + np.array([-radius, radius])[:, None] * normal
    hull = cv2.convexHull(np.rint(np.vstack((near, entry))).astype(np.int32))
    if cv2.contourArea(hull) < 1:
        raise ValueError("小臂投影退化，请检查入口和手掌")
    arm = np.zeros_like(palm)
    cv2.fillConvexPoly(arm, hull, 255)
    if margin:
        cv2.polylines(arm, [hull], True, 255, 2 * margin)
    combined = cv2.bitwise_or(palm, arm)
    if combined.all() or not cv2.bitwise_and(arm, palm).any():
        raise ValueError("遮罩覆盖全图或手掌与小臂分离")
    return combined, arm


class Mask:
    """Identical projection for editing, capture and autonomous preprocessing."""

    def __init__(self, config, camera=None, *, simulated=False):
        if config.get("adapter") != ADAPTER or config.get("sim") is not simulated:
            raise ValueError("标定来源或 B 臂身份不匹配")
        if camera is not None and config["camera"] != camera:
            raise ValueError("D455 彩色流与标定不匹配，请重新标定")
        self.preserve_robot = config.get("preserve_robot", False)
        if not isinstance(self.preserve_robot, bool):
            raise ValueError("preserve_robot 必须为布尔值")
        self.profile = ArmProfile(config) if config.get("mask_method") == SPLIT else None
        if self.profile is None and (config.get("mask_method") != METHOD or "wrist_polygon_m" not in config):
            raise ValueError("缺少腕部四边形，请运行 tune-mask 复用外参并另存新配置")
        self.k, self.d = optics(config["camera"])
        self.transform = rigid(config["T_camera_base"])
        self.r = cv2.Rodrigues(self.transform[:3, :3])[0]
        self.t = self.transform[:3, 3].copy()
        self.corners = (self.profile.palms[1] if self.profile is not None
                        else validate_polygon(config["wrist_polygon_m"]))

    def wrist_x(self, wrist):
        return float(self.project(wrist, np.zeros((1, 3)))[0, 0])

    def project(self, wrist, corners=None):
        # Flash ALOHA uses link position only. Never rotate corners with joint 6.
        points = (self.corners if corners is None else corners) + wrist
        if np.min(points @ self.transform[2, :3] + self.t[2]) <= 0:
            raise ValueError("四边形位于相机后方，请检查外参与遮罩高度")
        uv = cv2.projectPoints(points, self.r, self.t, self.k, self.d)[0][:, 0]
        if not np.isfinite(uv).all() or np.max(np.abs(uv)) >= np.iinfo(np.int32).max:
            raise ValueError("四边形投影异常")
        return uv

    def plane_xy(self, pixel, wrist):
        """Intersect a D455 pixel ray with the current polygon plane in base space."""
        xy = cv2.undistortPoints(np.asarray(pixel, float).reshape(1, 1, 2),
                                 self.k, self.d).ravel()
        inv_r = self.transform[:3, :3].T
        center = -inv_r @ self.t
        ray = inv_r @ np.r_[xy, 1.]
        if abs(ray[2]) < np.finfo(float).eps:
            raise ValueError("拖动射线与遮罩平面平行")
        distance = (wrist[2] + self.corners[0, 2] - center[2]) / ray[2]
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("拖动点不在相机前方")
        return (center + distance * ray - wrist)[:2]

    @staticmethod
    def rasterize(uv):
        poly = np.rint(uv).astype(np.int32)
        if not cv2.isContourConvex(poly):
            raise ValueError("投影已退化，请调整角点或高度")
        stencil = np.zeros((HEIGHT, WIDTH), np.uint8)
        # OpenCV clips edges to the image. Do not clamp individual corners.
        cv2.fillConvexPoly(stencil, poly, 255)
        if not stencil.any() or stencil.all():
            raise ValueError("遮罩在画面外或覆盖全图，请调整位置和大小")
        return stencil

    def split_stencil(self, joints, uv, edge, span, margin):
        stencil, arm = segmented(uv, edge, span, margin)
        if self.preserve_robot:
            from .robot_core import protect
            protect(stencil, joints, self)
            if not stencil.any():
                raise ValueError("机械臂保留区覆盖整个遮罩，请检查标注")
            arm[stencil == 0] = 0
        return stencil, arm

    def stencil(self, joints):
        wrist = base_flange(joints)[:3, 3]
        if self.profile is None:
            return self.rasterize(self.project(wrist))
        palm, span = self.profile.interpolate(self.wrist_x(wrist))
        return self.split_stencil(joints, self.project(wrist, palm), self.profile.edge,
                                  span, self.profile.margin)[0]

    def apply(self, rgb, joints):
        return masked(rgb, self.stencil(joints))


def masked(rgb, stencil):
    if rgb.shape != (HEIGHT, WIDTH, 3) or stencil.shape != rgb.shape[:2]:
        raise ValueError("顶视帧或遮罩分辨率不匹配")
    result = rgb.copy()
    result[stencil != 0] = 0
    return result
