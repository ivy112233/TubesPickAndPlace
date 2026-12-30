"""OpenCV playback of saved episodes, including headless preview export."""
import os

import cv2
import h5py
import numpy as np

from .episode import aligned_views, read_rgb
from .mask import masked
from .recorded_mask import RecordedMasks
from .signals import FPS, SIDE, TOP, WRIST

WINDOW = "PiPER-X | B | can1"


def window_open():
    try:
        visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
        # Ubuntu OpenCV 4.5.4/GTK3 returns -1 when VISIBLE is unsupported.
        if visible < 0:
            _, _, width, height = cv2.getWindowImageRect(WINDOW)
            return width > 0 and height > 0
        return visible >= 1
    except cv2.error:
        return False


def keypress(screen, delay=12):
    cv2.imshow(WINDOW, screen)
    code = cv2.waitKey(delay)
    if code == 27 or not window_open():
        return "q"
    return chr(code & 255).lower() if code >= 0 else ""


def banner(image, line):
    cv2.rectangle(image, (0, 0), (image.shape[1], 30), (30, 46, 49), -1)
    cv2.putText(image, line, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (220, 255, 238), 1, cv2.LINE_AA)
    return image


def mosaic(rgb, stencil, line):
    top = rgb[TOP]
    fourth = masked(top, stencil) if stencil is not None else np.zeros_like(top)
    tiles = []
    for frame, name in zip((rgb[SIDE], rgb[WRIST], top, fourth),
                           ("D415 | side", "D435i | wrist", "D455 | raw", "D455 | masked")):
        tile = cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA)
        tiles.append(banner(cv2.cvtColor(tile, cv2.COLOR_RGB2BGR), name))
    grid = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
    return banner(cv2.copyMakeBorder(grid, 30, 0, 0, 0, cv2.BORDER_CONSTANT), line)


def view(raw, timeline, i, masks=None):
    rgb = {k: read_rgb(raw[k], idx[i]) for k, idx in timeline.items()}
    if raw.attrs.get("capture_kind") == "d455_reference":
        return banner(cv2.cvtColor(rgb[TOP], cv2.COLOR_RGB2BGR),
                      f"D455 reference | {i+1}/{len(timeline[TOP])} | SPACE pause | A/D step | Q quit")
    if masks is None:
        masks = RecordedMasks(raw)
    stencil = masks[timeline[TOP][i]]
    line = f"{raw.attrs['outcome']} | {i+1}/{len(timeline[TOP])}"
    if "alignment" in raw:
        row = raw["robot"][i]
        span_ms = raw["alignment/camera_span_ns"][i] * 1e-6
        line += f" | {row['gap_m']*1000:.1f} mm {row['gripper_force_n']:+.3f} N | RGB spread {span_ms:.1f} ms"
    return mosaic(rgb, stencil, line + " | SPACE pause | A/D step | Q quit")


def review(path, image=None):
    with h5py.File(path, "r") as raw:
        if "time_ns" not in raw:
            raise ValueError("该中断片段未完成配对，仅保留原始帧")
        timeline = dict(aligned_views(raw, raw["time_ns"][:]))
        masks = None if raw.attrs.get("capture_kind") == "d455_reference" else RecordedMasks(raw)
        n = len(timeline[TOP])
        if image is not None:
            ok, data = cv2.imencode(".jpg", view(raw, timeline, n//2, masks))
            if not ok:
                raise OSError("预览编码失败")
            with image.open("xb") as f:
                f.write(data.tobytes())
            return
        require_display()
        i, paused = 0, False
        while True:
            key = keypress(view(raw, timeline, i, masks), round(1000/FPS))
            if key == "q":
                return
            if key == " ":
                paused = not paused
            if key in ("a", "d"):
                paused = True
                i = (i + (1 if key == "d" else -1)) % n
            if not paused:
                i = (i + 1) % n


def require_display():
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("请在工位图形桌面运行此命令")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
