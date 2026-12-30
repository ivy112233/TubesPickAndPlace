"""Offline SAM 2.1 masks indexed by original D455 frames. No SDK or model import at startup."""
import json
from pathlib import Path
import sys
import tempfile

import cv2
import h5py
import numpy as np

from .episode import read_rgb
from .recorded_mask import RecordedMasks, source_id
from .signals import HEIGHT, TOP, WIDTH

SAM_HOME = Path.home()/".cache"/"piperx_capture"/"sam2.1-small"
SCHEMA = "d455_sam2_v1"


def mark(source, dest, keys, protect=False):
    """One interactive prompt pass. Points are in full-resolution sensor coordinates."""
    from .panel import require_display
    require_display()
    title = "D455 | L positive | R negative | U undo | SPACE save | ESC cancel"
    with h5py.File(source) as raw:
        g, masks = raw[TOP], RecordedMasks(raw)
        frames = sorted(set(int(i) for i in keys.split(",")))
        if not frames or min(frames) < 0 or max(frames) >= len(g["time_ns"]):
            raise ValueError("关键帧索引越界，D455 索引从 0 开始")
        job = dict(recording_id=source_id(raw), points={})
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        try:
            for i in frames:
                img = cv2.cvtColor(read_rgb(g, i), cv2.COLOR_RGB2BGR)
                contours = cv2.findContours(masks[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
                cv2.drawContours(img, contours, -1, (210, 85, 210), 1)
                for label in (("hand","protect") if protect else ("hand",)):
                    pts = []
                    def click(event, x, y, flags, param):
                        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                            pts.append([x,y,int(event == cv2.EVENT_LBUTTONDOWN)])
                    cv2.setMouseCallback(title, click)
                    while True:
                        view = img.copy()
                        cv2.putText(view, f"{label}  #{i}", (10,30), 0,.75,(255,220,80),2)
                        for x,y,lbl in pts:
                            cv2.circle(view,(x,y),4,(40,230,80) if lbl else (40,40,255),-1)
                        cv2.imshow(title, view)
                        key = cv2.waitKey(30) & 255
                        if key == 27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE) == 0:
                            raise ValueError("已取消提示点标注")
                        if key == ord("u") and pts:
                            pts.pop()
                        if key == 32 and any(p[2] for p in pts):
                            job["points"].setdefault(label,{})[str(i)] = pts
                            break
        finally:
            cv2.destroyWindow(title)
        with Path(dest).open("x") as out:
            json.dump(job,out,indent=2)


def prompts(job, raw, lo, hi):
    if job.get("recording_id") != source_id(raw):
        raise ValueError("提示点与示教来源不一致")
    values = job["points"]
    if not values.get("hand") or set(values)-{"hand","protect"}:
        raise ValueError("需要 hand 提示点，可选 protect 保护点")
    tracks = {}
    for name, keys in values.items():
        tracks[name] = {}
        for key, pts in keys.items():
            idx = int(key)
            arr = np.asarray(pts, dtype=float)
            if (not lo <= idx < hi or arr.ndim != 2 or arr.shape[1] != 3
                    or not np.isfinite(arr).all() or np.any(arr[:,:2] < 0)
                    or np.any(arr[:,:2] >= [WIDTH,HEIGHT])
                    or not np.isin(arr[:,2], [0,1]).all() or not np.any(arr[:,2])):
                raise ValueError(f"提示点格式或坐标无效 {key}")
            tracks[name][idx-lo] = arr
        if not tracks[name]:
            raise ValueError("提示点为空")
    return tracks


def load_model(home=SAM_HOME, device="cuda"):
    home = Path(home).resolve()
    checkpoint = home/"sam2.1_hiera_small.pt"
    if not checkpoint.is_file():
        raise ValueError(f"缺少 SAM 2.1 权重 {checkpoint}")
    if (home/"sam2/__init__.py").is_file():
        sys.path.insert(0,str(home))
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_s.yaml",
                                      str(checkpoint),device=device,apply_postprocessing=False)


def segment(source, job, dest, *, lo=0, hi=None, device="cuda", home=SAM_HOME, model=None):
    import torch
    from contextlib import nullcontext
    with h5py.File(source) as raw, tempfile.TemporaryDirectory(prefix="d455-sam-") as folder:
        group = raw[TOP]
        n = len(group["time_ns"])
        hi = n if hi is None else hi
        if "capture_kind" in raw.attrs or not 0 <= lo < hi <= n:
            raise ValueError("需要有效的示教图像区间")
        tracks = prompts(job, raw, lo, hi)
        if model is None:
            model = load_model(home,device)
        for j in range(lo, hi):
            name = Path(folder)/f"{j-lo:07d}.jpg"
            if "rgb_jpeg" in group:
                name.write_bytes(group["rgb_jpeg"][j].tobytes())
            elif not cv2.imwrite(str(name), read_rgb(group,j)[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY,98]):
                raise OSError("SAM 2 临时图像写入失败")
        ctx = torch.autocast("cuda",dtype=torch.bfloat16) if device == "cuda" else nullcontext()
        with h5py.File(dest, "x") as out, torch.inference_mode(), ctx:
            out.attrs.update(format=SCHEMA, recording_id=source_id(raw), lo=lo,hi=hi,
                             prompts=json.dumps(job),complete=False)
            state = model.init_state(video_path=folder,offload_video_to_cpu=True,offload_state_to_cpu=True)
            for name, clicks in tracks.items():
                model.reset_state(state)
                ds = out.create_dataset(name,(hi-lo,HEIGHT,WIDTH),dtype="u1",
                                        chunks=(1,HEIGHT,WIDTH),compression="lzf")
                for i, pts in sorted(clicks.items()):
                    model.add_new_points_or_box(inference_state=state,frame_idx=i,obj_id=1,
                                               points=pts[:,:2].astype("f4"),labels=pts[:,2].astype("i4"))
                # Average forward/backward predictions in logit space. Keep only one byte per pixel.
                seen = np.zeros(hi-lo, bool)
                for reverse, start in ((False,min(clicks)), (True,max(clicks))):
                    if reverse and not start:
                        continue
                    for j,ids,logits in model.propagate_in_video(state,start_frame_idx=start,reverse=reverse):
                        x = logits[ids.index(1),0].float().cpu().numpy()
                        if seen[j]:
                            x = (x + (ds[j].astype("f4")-128)/8)*.5
                        ds[j] = np.clip(np.rint(x*8)+128,0,255).astype("u1")
                        seen[j] = True
                if not seen.all():
                    raise ValueError("SAM 2 传播未覆盖选定区间")
                for i in range(len(ds)):
                    ds[i] = np.where(ds[i]>128,255,0).astype("u1")
                if any(not ds[i].any() for i in clicks):
                    raise ValueError(f"{name} 关键帧分割为空，请核对提示点")
            out.attrs["complete"] = True
    return Path(dest)
