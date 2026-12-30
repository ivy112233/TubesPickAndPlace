"""Deterministic, hardware-free packets and colour frames through the production writer."""
import struct

import cv2
import numpy as np

from .episode import DEFAULT_JPEG_QUALITY, Take, export, next_path
from .mask import DEFAULT_MARGIN, SPLIT, Mask, initial_polygon
from .signals import (ADAPTER, ANGLE, CAMERAS, FPS, GRIP, HEIGHT, J12, J34, J56, NS, RYRZ,
                      SERIALS, STATUS, TOP, WIDTH, XY, ZRX, Sample, decode, joints_at_frame)

EPOCH = 1_780_000_000_000_000_000


def synthetic_config():
    config = dict(sim=True, adapter=ADAPTER, closed_m=0.0,
                camera=dict(serial=SERIALS[TOP], size=[WIDTH, HEIGHT],
                            intrinsics=[415., 415., 320., 240.],
                            distortion="none", coefficients=[0.]*5),
                T_camera_base=[[0, -1, 0, 0], [-1, 0, 0, 0.22],
                               [0, 0, -1, 1.1], [0, 0, 0, 1]])
    return initial_polygon(config)


def synthetic_split():
    config = synthetic_config()
    config.pop("wrist_polygon_m")
    palm = [[-.07,.06,-.05],[.07,.06,-.05],[.08,-.07,-.05],[-.08,-.07,-.05]]
    samples = [dict(wrist_x_px=x, palm_m=[p[:] for p in palm], entry_px=span)
               for x, span in ((270,[235,333]), (320,[275,385]), (370,[300,431]))]
    return dict(config, mask_method=SPLIT, entry_edge="right",
                forearm_margin_px=DEFAULT_MARGIN, arm_samples=samples)


def simulate(take, frames, config=None):
    mask = Mask(config if config is not None else synthetic_config(), simulated=True)
    latest = {}
    for i in range(frames):
        x = i/(frames-1)
        q = np.rint(np.array([x-.5, .7, -.7, 0., 0., 0.])/ANGLE).astype(int)
        start = i * NS // FPS
        for j in range(4):
            t = start + j * NS // (4*FPS)
            payloads = {STATUS: bytes([2, 11, 0, 1, 0, 0, 0, 0]),
                        XY: struct.pack(">ii", 180000+i, -5000),
                        ZRX: struct.pack(">ii", 270000, -30000),
                        RYRZ: struct.pack(">ii", 0, 90000),
                        J12: struct.pack(">ii", *q[:2]), J34: struct.pack(">ii", *q[2:4]),
                        J56: struct.pack(">ii", *q[4:]),
                        GRIP: struct.pack(">ihBB", 31000-i*100, -200-i-j, 64, 0)}
            for n, (key, data) in enumerate(payloads.items()):
                latest[key] = Sample(t+n*10000, decode(key, data))
                take.feedback(key, latest[key])
            if j == 0:
                for k, camera in enumerate(CAMERAS):
                    rgb = np.full((HEIGHT, WIDTH, 3), (80+k*40, 130+i, 190-k*30), np.uint8)
                    cv2.circle(rgb, (int(180+260*x), 240), 24, (235, 142, 50), -1)
                    cv2.putText(rgb, f"SIM {camera} {i}", (30, 95),
                                cv2.FONT_HERSHEY_SIMPLEX, .95, (245, 245, 245), 2)
                    stencil = mask.stencil(joints_at_frame(latest)) if camera == TOP else None
                    take.frame(camera, start+1_000_000+k*500_000, i+1, rgb, stencil,
                               paired=latest)


def demo(session, frames=32, *, jpeg_quality=DEFAULT_JPEG_QUALITY):
    config = synthetic_split()
    take = Take(next_path(session, "raw"), config, simulated=True, epoch_offset=EPOCH,
                jpeg_quality=jpeg_quality)
    try:
        simulate(take, frames, config)
    except BaseException:
        take.finish("interrupted")
        raise
    path = take.finish("success")
    return path, export(path, next_path(session, "training"))
