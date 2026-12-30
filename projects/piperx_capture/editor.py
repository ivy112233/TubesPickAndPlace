"""D455-only live editor. A screen-space drag edits metric wrist offsets."""
import cv2
import numpy as np

from .mask import (DEFAULT_MARGIN, MAX_MARGIN, MIN_SPACING, SPLIT,
                   ArmProfile, Mask, base_flange, check_blend, edge_limit, endpoints,
                   masked, validate_polygon)
from .signals import WIDTH, HEIGHT

NUDGE = {"i": (0, -3), "j": (-3, 0), "k": (0, 3), "l": (3, 0)}
TEAL, AMBER = (198, 218, 36), (45, 195, 255)
BG = (43, 39, 21)


class PolygonEditor:
    def __init__(self, config, camera, *, simulated=False):
        self.source = config
        self.mask = Mask(config, camera, simulated=simulated)
        self.start = self.mask.corners.copy()
        self.history = []
        self.selected = 0       # 0 moves the entire shape, 1..4 edit one vertex
        self.drag = None
        self.wrist = self.uv = None
        self.can_save = False
        self.notice = ""
        self.coverage = None

    def result(self):
        return dict(self.source, wrist_polygon_m=self.mask.corners.tolist())

    def remember(self):
        self.history.append(self.mask.corners)

    def replace(self, points, *, remember=True):
        proposed = validate_polygon(points)
        if self.wrist is not None:
            self.mask.rasterize(self.mask.project(self.wrist, proposed))
        if np.array_equal(self.mask.corners, proposed):
            return
        if remember:
            self.remember()
        self.mask.corners = proposed
        self.can_save = False  # first display the exact change in the right pane

    def key(self, key):
        if not key or self.drag is not None:
            return
        if key in "01234":
            self.selected = int(key)
            return
        if key == "u":
            if self.history:
                self.mask.corners = self.history.pop()
                self.can_save = False
            return
        if key == "d":
            self.remember()
            self.mask.corners = self.start.copy()
            self.can_save = False
            self.selected = 0
            return
        if self.wrist is None or self.uv is None:
            return
        p = self.mask.corners.copy()
        if key in NUDGE:
            pixel = self.uv[self.selected-1] if self.selected else self.uv.mean(axis=0)
            delta = (self.mask.plane_xy(pixel + NUDGE[key], self.wrist)
                     - self.mask.plane_xy(pixel, self.wrist))
            p[self.selected-1 if self.selected else slice(None), :2] += delta
        elif key in ("+", "=", "-", "_"):
            center = p[:, :2].mean(axis=0)
            p[:, :2] = center + (p[:, :2] - center) * (1.05 if key in "+=" else 1/1.05)
        elif key == "r":
            p[:, :2] = np.column_stack((-p[:, 1], p[:, 0]))
        elif key in ("[", "]"):
            p[:, 2] += .01 if key == "]" else -.01
        else:
            return
        self.replace(p)

    def mouse(self, event, x, y):
        """Use native image coordinates and the pose shown at the start of the drag."""
        if self.wrist is None or self.uv is None or not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            self.drag = None
            return
        pixel = np.array([x, y], dtype=float)
        try:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drag = None
                distance = np.linalg.norm(self.uv - pixel, axis=1)
                if distance.min() <= 17:
                    self.selected = int(distance.argmin()) + 1
                elif cv2.pointPolygonTest(self.uv.astype("f4"), tuple(pixel), False) >= 0:
                    self.selected = 0
                else:
                    return
                self.drag = (self.wrist, pixel, self.mask.corners, len(self.history))
            elif event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP) and self.drag is not None:
                wrist, start, original, n = self.drag
                delta = self.mask.plane_xy(pixel, wrist) - self.mask.plane_xy(start, wrist)
                p = original.copy()
                p[self.selected-1 if self.selected else slice(None), :2] += delta
                self.replace(p, remember=len(self.history) == n)
        except (ValueError, cv2.error):
            self.notice = "拖动超出有效范围，已保留上一个有效形状。"
        finally:
            if event == cv2.EVENT_LBUTTONUP:
                self.drag = None

    def panes(self, frame, waiting=False):
        """Render both D455 views from exactly the same frame, in native BGR."""
        self.wrist = self.uv = None
        self.can_save = False
        self.coverage = None
        left = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        right = np.zeros_like(left)
        if not waiting and frame.joints is not None:
            self.wrist = base_flange(frame.joints)[:3, 3]
            try:
                self.uv = self.mask.project(self.wrist)
                stencil = self.mask.rasterize(self.uv)
                right = cv2.cvtColor(masked(frame.rgb, stencil), cv2.COLOR_RGB2BGR)
                pixels = stencil != 0
                left[pixels] = (.72 * left[pixels] + .28 * np.array(TEAL)).astype('u1')
                self.can_save = True
                self.coverage = float(np.mean(pixels)*100)
            except (ValueError, cv2.error):
                self.drag = None
            if self.uv is not None:
                poly = np.rint(self.uv).astype(np.int32)
                cv2.polylines(left, [poly], True, TEAL, 2, cv2.LINE_AA)
                for i, (x, y) in enumerate(poly, 1):
                    if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                        cv2.circle(left, (x, y), 14, AMBER if i == self.selected else TEAL,
                                   -1, cv2.LINE_AA)
                        cv2.putText(left, str(i), (x-6, y+6), cv2.FONT_HERSHEY_SIMPLEX,
                                    .58, BG, 2, cv2.LINE_AA)
        else:
            self.drag = None
        return left, right


def palm_seed(corners):
    """Keep the edge closest to the grip and trim the long v1 forearm tail."""
    midpoints = (corners + np.roll(corners, -1, axis=0)) / 2
    i = np.argmin(np.linalg.norm(midpoints[:, :2], axis=1))
    p = np.roll(corners, -i, axis=0)
    length = np.linalg.norm(midpoints[i] - midpoints[(i+2) % 4])
    p[2:] = p[1::-1] + (p[2:] - p[1::-1]) * min(1., .12 / length)
    return p


class ArmEditor(PolygonEditor):
    """A slot freezes the displayed RGB/joint pair. Accepted slots drive live preview."""
    def __init__(self, config, camera, *, simulated=False):
        super().__init__(config, camera, simulated=simulated)
        profile = self.mask.profile
        self.seed = self.mask.corners.copy() if profile else palm_seed(self.mask.corners)
        self.edge = profile.edge if profile else "right"
        self.margin = profile.margin if profile else DEFAULT_MARGIN
        self.samples = list(config["arm_samples"]) if profile else [None]*3
        self.profile = profile
        self.frozen = self.slot = self.x = self.entry_drag = None
        self.dirty = False
        self.problem = ""
        self.span = self.default_span()

    def default_span(self):
        mid = edge_limit(self.edge) / 2
        return np.array([mid - 60, mid + 60])

    @property
    def busy(self):
        return self.drag is not None or self.entry_drag is not None

    @property
    def ready(self):
        return self.profile is not None and self.slot is None and self.can_save and not self.busy

    def config_for(self, samples):
        data = dict(self.source, mask_method=SPLIT, arm_samples=samples, entry_edge=self.edge,
                    forearm_margin_px=self.margin)
        data.pop("wrist_polygon_m", None)
        return data

    def result(self):
        if not self.ready:
            raise ValueError("请确认左、中、右三位并查看实时预览，再保存")
        return self.config_for(self.samples)

    def nearest(self, x):
        valid = [s for s in self.samples if s is not None]
        if not valid:
            return self.seed.copy(), self.default_span()
        sample = min(valid, key=lambda s: abs(s["wrist_x_px"]-x))
        return np.array(sample["palm_m"], float), np.array(sample["entry_px"], float)

    def freeze(self, slot, frame):
        if self.slot is not None or frame.joints is None:
            raise ValueError("请先确认或取消当前定格")
        x = self.mask.wrist_x(base_flange(frame.joints)[:3, 3])
        for i, sample in enumerate(self.samples):
            if sample is not None and i != slot:
                if (sample["wrist_x_px"] - x) * np.sign(i-slot) < MIN_SPACING * abs(i-slot):
                    raise ValueError(f"位置过近或左右颠倒，请按画面横坐标依次增大，相邻至少 {MIN_SPACING} px")
        old = self.samples[slot]
        if old is not None:
            self.start = np.array(old["palm_m"], float)
            self.start_span = np.array(old["entry_px"], float)
        else:
            self.start, self.start_span = self.nearest(x)
        self.mask.corners, self.span = self.start.copy(), self.start_span.copy()
        self.frozen, self.slot, self.x = frame, slot, x
        self.selected = 0
        self.can_save = False

    def cancel(self):
        self.frozen = self.slot = self.drag = self.entry_drag = None
        self.history.clear()
        self.can_save = False

    def confirm(self):
        if self.slot is None or self.busy or not self.can_save:
            raise ValueError("请松开鼠标，检查定格遮罩")
        candidate = self.samples.copy()
        candidate[self.slot] = dict(wrist_x_px=self.x, palm_m=self.mask.corners.tolist(),
                                    entry_px=self.span.tolist())
        profile = None
        if all(candidate):
            profile = ArmProfile(self.config_for(candidate))
        else:
            for a, b in zip(candidate, candidate[1:]):
                if a and b:
                    check_blend(np.array(a["palm_m"]), np.array(b["palm_m"]))
        self.samples, self.profile = candidate, profile
        self.dirty = True
        self.cancel()

    def remember(self):
        self.history.append((self.mask.corners, self.span))

    def key(self, key):
        if self.busy:
            return
        if key in ("<", ">"):
            self.margin = min(MAX_MARGIN, max(0, self.margin + (2 if key == ">" else -2)))
            self.dirty = True
        elif self.slot is None:
            return
        elif key == "u":
            if self.history:
                self.mask.corners, self.span = self.history.pop()
        elif key == "d":
            self.remember()
            self.mask.corners, self.span = self.start.copy(), self.start_span.copy()
            self.selected = 0
        else:
            super().key(key)
        self.can_save = False

    def mouse(self, event, x, y):
        if self.slot is None or self.wrist is None:
            return
        along = y if self.edge in ("left", "right") else x
        if event == cv2.EVENT_LBUTTONDOWN:
            handles = endpoints(self.edge, self.span, 17)
            distances = np.linalg.norm(handles - [x, y], axis=1)
            if min(distances) <= 21:
                index = int(np.argmin(distances))
                self.entry_drag = index, len(self.history), along, self.span[index]
                return
        if self.entry_drag is None:
            return super().mouse(event, x, y)
        index, n, start, initial = self.entry_drag
        value = initial + (along - start)
        lo, hi = (self.span[0]+2, edge_limit(self.edge)) if index else (0, self.span[1]-2)
        proposed = self.span.copy()
        proposed[index] = np.clip(value, lo, hi)
        if not np.array_equal(proposed, self.span):
            if n == len(self.history):
                self.remember()
            self.span = proposed
            self.can_save = False
        if event == cv2.EVENT_LBUTTONUP:
            self.entry_drag = None

    def panes(self, frame, waiting=False):
        frame = self.frozen if self.frozen is not None else frame
        left = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        right = np.zeros_like(left)
        self.problem = ""
        self.wrist = self.uv = self.x = self.coverage = None
        self.can_save = False
        if waiting or frame.joints is None:
            self.drag = self.entry_drag = None
            return left, right
        self.wrist = base_flange(frame.joints)[:3, 3]
        try:
            self.x = self.mask.wrist_x(self.wrist)
            if self.slot is None:
                palm, self.span = (self.profile.interpolate(self.x) if self.profile
                                   else self.nearest(self.x))
                self.mask.corners = palm
            self.uv = self.mask.project(self.wrist)
            stencil, arm = self.mask.split_stencil(frame.joints, self.uv, self.edge, self.span,
                                                   self.margin)
            right = cv2.cvtColor(masked(frame.rgb, stencil), cv2.COLOR_RGB2BGR)
            layer = left.copy()
            layer[arm != 0] = AMBER
            cv2.addWeighted(layer, .28, left, .72, 0, dst=left)
            poly = np.rint(self.uv).astype(np.int32)
            layer = left.copy()
            cv2.fillConvexPoly(layer, poly, TEAL)
            if self.mask.preserve_robot:
                layer[stencil == 0] = left[stencil == 0]
            cv2.addWeighted(layer, .4, left, .6, 0, dst=left)
            self.coverage = np.count_nonzero(stencil)*100/stencil.size
            self.can_save = True
        except (ValueError, cv2.error) as exc:
            self.problem = str(exc)
        if self.uv is not None:
            points = np.rint(self.uv).astype(np.int32)
            cv2.polylines(left, [points], True, TEAL, 2, cv2.LINE_AA)
            handles = np.rint(endpoints(self.edge, self.span, 17)).astype(np.int32)
            cv2.line(left, *handles, AMBER, 4, cv2.LINE_AA)
            if self.slot is not None:
                for i, (x, y) in enumerate(np.vstack((points, handles))):
                    color = AMBER if i >= 4 or self.selected == i+1 else TEAL
                    y = np.clip(y, 15, HEIGHT-16) if i >= 4 else y
                    x = np.clip(x, 15, WIDTH-16) if i >= 4 else x
                    cv2.circle(left, (x, y), 14, color, -1, cv2.LINE_AA)
                    cv2.putText(left, "1234AB"[i], (x-6, y+6), cv2.FONT_HERSHEY_SIMPLEX,
                                .58, BG, 2, cv2.LINE_AA)
        return left, right
