"""Review keypoint labels explicitly; imported images are never auto-reviewed."""

import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from tube_sorting.common.vision.grasp.learning import SCHEMA
from tube_sorting.common.recording.storage import atomic_json


def create_manifest(images, output, *, session_id, split, keypoints):
    import cv2
    import os
    if split not in {"train", "validation", "test"}:
        raise ValueError("Choose train, validation or test")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite annotations: {output}")
    records, image_size = [], None
    for image in sorted(Path(images).rglob("*")):
        if image.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        pixels = cv2.imread(str(image))
        if pixels is None:
            continue
        size = list(pixels.shape[:2][::-1])
        if image_size is not None and size != image_size:
            raise ValueError("One manifest requires a consistent image size")
        image_size = size
        records.append({"image": os.path.relpath(image.resolve(), output.parent),
                        "session_id": session_id, "split": split, "status": "needs_review",
                        "points_px": [[0,0] for _ in keypoints], "visible": [False for _ in keypoints],
                        "roi_xyxy": [0,0,*size]})
    if not records:
        raise ValueError("No readable images found")
    atomic_json(output, {"schema": SCHEMA, "image_size": image_size,
                         "keypoints": keypoints, "records": records})


class Annotator:
    def __init__(self, root, path):
        from PIL import Image, ImageTk
        self.Image, self.ImageTk = Image, ImageTk
        self.root, self.path = root, Path(path).resolve()
        self.data = json.loads(self.path.read_text())
        if self.data.get("schema") != SCHEMA:
            raise ValueError("Unsupported annotation manifest")
        self.index = self.point_index = 0
        for record in self.data["records"]:
            record.setdefault("reviewed_points", [record.get("status") == "reviewed"]*len(self.data["keypoints"]))
        self.index = next((i for i, r in enumerate(self.data["records"]) if r.get("status") != "reviewed"), 0)
        self.help = tk.StringVar()
        self.canvas = tk.Canvas(root, width=self.data["image_size"][0], height=self.data["image_size"][1])
        self.canvas.pack(); self.canvas.bind("<Button-1>", self.click)
        ttk.Label(root, textvariable=self.help).pack()
        ttk.Button(root, text="当前关键点不可见", command=self.invisible).pack(side="left")
        ttk.Button(root, text="保存为已复核并下一张", command=self.save_next).pack(side="left")
        ttk.Button(root, text="上一张", command=self.previous).pack(side="left")
        self.load()

    def load(self):
        record = self.data["records"][self.index]
        image = self.Image.open(self.path.parent/record["image"]).convert("RGB")
        self.photo = self.ImageTk.PhotoImage(image)
        self.canvas.delete("all"); self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        for (x,y), visible in zip(record["points_px"], record["visible"]):
            if visible:
                self.canvas.create_oval(x-3,y-3,x+3,y+3,outline="cyan",width=2)
        for x, y in record.get("proposal_px", []):
            self.canvas.create_line(x-7,y,x+7,y,fill="orange")
            self.canvas.create_line(x,y-7,x,y+7,fill="orange")
        names = self.data["keypoints"]
        hint = " · 橙色是旧算法提示，不是标签" if record.get("proposal_px") else ""
        self.help.set(f"{self.index+1}/{len(self.data['records'])} · {record.get('target_slot', '')} · "
                      f"点击 {names[self.point_index]} 或标为不可见{hint}")

    def click(self, event):
        record = self.data["records"][self.index]
        record["points_px"][self.point_index] = [event.x, event.y]
        record["visible"][self.point_index] = True
        record["reviewed_points"][self.point_index] = True
        self.point_index = (self.point_index+1)%len(self.data["keypoints"])
        self.load()

    def invisible(self):
        self.data["records"][self.index]["visible"][self.point_index] = False
        self.data["records"][self.index]["reviewed_points"][self.point_index] = True
        self.point_index = (self.point_index+1)%len(self.data["keypoints"])
        self.load()

    def save_next(self):
        record = self.data["records"][self.index]
        if not all(record["reviewed_points"]):
            self.help.set("请逐点点击中心或明确标为不可见，不能直接把未标注图像保存为真值")
            return
        if self.data["keypoints"] == ["mouth_center"] and record["visible"][0]:
            from tube_sorting.common.vision.grasp.center import roi_bounds
            width,height = self.data["image_size"]
            record["roi_xyxy"] = list(roi_bounds(record["points_px"][0], record.get("roi_size_px", 96), (height,width)))
        record["status"] = "reviewed"
        record["annotation_source"] = "operator_click"
        atomic_json(self.path, self.data)
        self.index = min(self.index+1, len(self.data["records"])-1)
        self.point_index = 0; self.load()

    def previous(self):
        self.index = max(0,self.index-1); self.point_index = 0; self.load()


def launch_annotation(path):
    root = tk.Tk(); root.title("V4 关键点标注")
    Annotator(root, path)
    root.mainloop()


def merge_manifests(paths, output):
    """Rebase image paths while preserving session identities and review flags."""
    import os
    from tube_sorting.common.vision.grasp.learning import load_dataset, validate_dataset
    output = Path(output).resolve()
    combined = None
    for path in map(lambda p:Path(p).resolve(), paths):
        data = load_dataset(path)
        if combined is None:
            combined = {k:v for k,v in data.items() if k != "records"}
            combined["records"] = []
        if data["keypoints"] != combined["keypoints"] or data["image_size"] != combined["image_size"]:
            raise ValueError("Manifest geometry or semantic keypoints differ")
        for old in data["records"]:
            record = dict(old)
            for key in ["image", "rim_mask"]:
                if record.get(key):
                    record[key] = os.path.relpath((path.parent/record[key]).resolve(), output.parent)
            combined["records"].append(record)
    if combined is None:
        raise ValueError("No manifests supplied")
    if output.exists():
        raise FileExistsError("Output already exists; preserve previous annotations")
    validate_dataset(combined, output.parent)
    atomic_json(output, combined)
