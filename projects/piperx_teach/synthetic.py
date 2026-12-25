"""Clearly labelled artificial data for offline verification, never sent to any device."""

from types import SimpleNamespace
from math import pi, sin, cos
import time, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from configuration import EXAMPLE, make_model
from streams import ROLES, Writer, W, H, FPS, save_json
from record import new_session, Journal, row
from guide import Guide


def draw(role, t):
    color = "#dc853c" if role == "wrist" else "#30aa97"
    im = Image.new("RGB", (W, H), "#1b3539")
    a = ImageDraw.Draw(im)
    for i in range(0, W, 40):
        a.line((i, 48, i, H - 46), "#254349")
    for i in range(48, H - 46, 40):
        a.line((0, i, W, i), "#254349")
    a.rectangle((0, 0, W, 47), fill="#132b2f")
    a.rectangle((0, H - 46, W, H), fill="#132b2f")
    try:
        font = ImageFont.load_default(size=19)
    except TypeError:
        font = ImageFont.load_default()
    a.text(
        (20, 11),
        "SYNTHETIC   /   " + role.upper() + "   +   " + f"{t:05.2f} s",
        fill="#e6f5f1",
        font=font,
    )
    gap = 50 - 50 * cos(pi * t / 2)
    if role == "wrist":
        a.rounded_rectangle((95, 80, 545, 125), radius=12, fill="#809396")
        p = gap * 1.62
        for x in [296 - p, 344 + p]:
            a.rounded_rectangle((x - 23, 98, x + 23, 303), radius=12, fill=color)
        a.line((320 - p, 347, 320 + p, 347), fill="#f6e9cd", width=3)
        for x in [320 - p, 320 + p]:
            a.line((x, 334, x, 360), fill="#f6e9cd", width=3)
        a.text((266, 375), f"{gap:05.1f} mm", fill="#f7e4bb", font=font)
    else:
        b = sin(1.4 * t)
        pts = [
            (116, 367),
            (176 + 55 * b, 163),
            (396 + 65 * b, 122 + 28 * b),
            (451 + 64 * b, 226 + 38 * b),
        ]
        a.rounded_rectangle((55, 360, 180, 388), radius=8, fill="#a0b4b6")
        a.line(pts, fill=color, width=36, joint="curve")
        for x, y in pts:
            a.ellipse((x - 24, y - 24, x + 24, y + 24), fill="#d6e6e1", outline="#709598", width=5)
        x, y = pts[-1]
        a.line((x - 67, y + 35, x + 67, y + 35), fill="#b7cccd", width=20)
        for side in [-1, 1]:
            xx = x + side * (8 + gap * 0.47)
            a.rounded_rectangle((xx - 7, y + 33, xx + 7, y + 91), radius=4, fill="#f7b26d")
    a.text((20, H - 35), "PiPER-X   /   R4      OFFLINE TEST PATTERN", font=font, fill="#b1cbca")
    return im


class FakePipeline:
    """Matches only APIs consumed by streams.read_rs. No pyrealsense2 imports."""

    def __init__(self, role):
        self.role = role
        self.number = 0
        self.tick = time.monotonic()

    def wait_for_frames(self, timeout):
        self.tick += 1 / FPS
        self.number += 1
        img = np.asarray(draw(self.role, self.number / FPS))
        time.sleep(max(0.0, self.tick - time.monotonic()))
        return SimpleNamespace(
            get_color_frame=lambda: SimpleNamespace(
                get_data=lambda: img,
                get_frame_number=lambda: self.number,
                get_timestamp=lambda: 1e3 * self.number / FPS,
                get_frame_timestamp_domain=lambda: "artificial",
            )
        )

    def stop(self):
        pass


def sample(t, host, wall, ctrl, step):
    q = np.array([0.1, 1.4, -1.5, 0.15, 0.22, 0.11])
    u = np.clip((t - 0.42) / 2.45, 0.0, 1.0)
    q += np.array([0.22, -0.21, 0.16, 0.17, 0.08, -0.07]) * (0.5 - 0.5 * cos(pi * u))
    width = (50 - 50 * cos(pi * t / 2)) * 0.001
    cmd = ctrl.step(q, width, 0.005, "a" if step == 20 else "")
    s = SimpleNamespace(
        q=q,
        gap=width,
        stamps=tuple((wall - x * 1e6) / 1e9 for x in (1.0, 1.3, 1.7)),
        grip_stamp=(wall - 2_000_000) / 1e9,
    )
    return row(host, wall, t, s, cmd, ctrl.dq)


def demo(folder, preview=True, info=None):
    from align import finish

    settings = {**EXAMPLE, **(info or {})}
    root = new_session(folder, "synthetic", settings)
    ctrl = Guide(make_model(settings))
    fake = SimpleNamespace(active=SimpleNamespace(value=0), verify=lambda: None)
    host0 = 10_000_000_000
    wall0 = 1_800_000_000_000_000_000
    with Journal(root, fake) as log:
        for i in range(841):
            t = i * 0.005
            ns = i * 5_000_000
            log.add(sample(t, host0 + ns, wall0 + ns, ctrl, i), "r" if i in (0, 840) else "")
    for j, role in enumerate(ROLES):
        save_json(root / (role + ".json"), dict(role=role, synthetic=True, dimensions=[W, H]))
        w = Writer(root, role)
        try:
            for i in range(126):
                t = i / FPS + 0.004 + 0.006 * j + 0.0003 * sin(i * 0.12 + j)
                w.add(
                    1,
                    host0 + round(t * 1e9),
                    i + 100,
                    1000 * (t + 10 * j),
                    "synthetic",
                    draw(role, t),
                )
        finally:
            w.close()
    result = finish(root, preview)
    assert len(result) == 1 and result[0]["alignment"] == "PASS", result
    return root
