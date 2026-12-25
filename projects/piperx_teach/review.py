"""Portable episode review. Full-rate RGBs and states remain in aligned.h5."""

from pathlib import Path
from PIL import Image
import base64, io, json, math, h5py
import numpy as np
from streams import ROLES


def make_review(d):
    d = Path(d)
    with h5py.File(d / "aligned.h5", "r") as f:
        n = len(f["timestamp"])
        take = max(2, math.ceil(n / 520))
        qa = json.loads(f.attrs["alignment_json"])
        frames = []
        for i in range(0, n, take):
            jpegs = []
            for r in ROLES:
                with Image.open(io.BytesIO(f["observation.images.camera_" + r][i].tobytes())) as im:
                    im.thumbnail((384, 288))
                    b = io.BytesIO()
                    im.save(b, "JPEG", quality=78)
                    jpegs.append(base64.b64encode(b.getvalue()).decode())
            a = f["observation.state"][i].astype(float)
            t = (int(f["host_ts_ns"][i]) - int(f.attrs["start_monotonic_ns"])) / 1e9
            frames.append(
                [
                    round(t, 2),
                    round(a[6] * 1000, 2),
                    np.rad2deg(a[:6]).round(1).tolist(),
                    f["mode"][i].decode(),
                    round(float(f["sync/skew_ns"][i]) * 1e-6, 2),
                    *jpegs,
                ]
            )
    name = "离线合成示例 · 非实拍" if qa["not_robot_data"] else "实机记录 · 主机时间对齐"
    html = Path(__file__).with_name("review.template").read_text(encoding="utf8")
    html = (
        html.replace("{{SOURCE}}", name)
        .replace("{{TOTAL}}", str(n))
        .replace("{{INTERVAL}}", str(take * 50))
    )
    html = html.replace("{{PAIR}}", str(qa["pair_skew_abs_ms"]["max"])).replace(
        "{{FRAMES}}", json.dumps(frames, separators=(",", ":"))
    )
    (d / "Review.html").write_text(html, encoding="utf8")
