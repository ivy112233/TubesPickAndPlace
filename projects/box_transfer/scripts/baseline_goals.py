"""Select three common ACT test goals from the live D455, independently of demonstrations."""
import logging
import math
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tube_box_transfer.hardware.expert_recording import color_stream
from tube_box_transfer.policy.live import FRAME_SHAPE

logger = logging.getLogger("tube_box_transfer.baseline_goals")
WINDOW = "D455 | 3 shared goals"
COLORS = [(70, 255, 70), (255, 210, 30), (30, 180, 255)]


def random_boxes(rng, roi, make_box):
    # Sample top-left pixels uniformly without replacement. Fit the full box in the table ROI.
    h, w = FRAME_SHAPE[:2]
    left, top = math.ceil(roi[0]*w), math.ceil(roi[1]*h)
    right, bottom = math.floor(roi[2]*w), math.floor(roi[3]*h)
    x0, y0, x1, y1 = make_box((left+right)//2, (top+bottom)//2, roi)
    width, height = x1-x0, y1-y0
    nx, ny = right-left-width+1, bottom-top-height+1
    if min(nx, ny) < 1 or nx*ny < 3:
        raise ValueError("白桌区域不足以生成三个不同的目标框")
    return [make_box(left+i%nx+width//2, top+i//nx+height//2, roi)
            for i in rng.sample(range(nx*ny), 3)]


def select_goals(task, roi, make_box, seed, *, preview):
    rng = random.Random(seed)
    boxes = random_boxes(rng, roi, make_box)
    if not preview:
        return boxes
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 17, index=2)
    mode = "随机"
    message = ""

    def click(event, x, y, flags, param):
        nonlocal mode, message
        if event == cv2.EVENT_RBUTTONDOWN:
            if boxes:
                boxes.pop()
            mode, message = "手选", ""
        if event != cv2.EVENT_LBUTTONDOWN or y >= FRAME_SHAPE[0]:
            return
        try:
            box = make_box(x, y, roi)
        except ValueError:
            message = "无效位置，请点击白桌区域。"
            return
        if len(boxes) == 3:
            boxes.clear()
        if box in boxes:
            message = "请选不同的位置。"
            return
        boxes.append(box)
        mode, message = "手选", ""

    serial = task["selected_cameras"]["global_d455"]["serial"]
    logger.info("D455 选框 · R 重抽，或左键依次选 3 个中心，右键撤销。Enter 仅锁定目标。")
    with color_stream(serial, task["rgb_profile"]) as pipe:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        try:
            cv2.setMouseCallback(WINDOW, click)
            while True:
                frame = pipe.wait_for_frames(2000).get_color_frame()
                view = np.asanyarray(frame.get_data()).copy()
                for i, (x, y, r, b) in enumerate(boxes):
                    color = COLORS[i]
                    cv2.rectangle(view, (x,y), (r-1,b-1), color, 2)
                    center = ((x+r)//2, (y+b)//2)
                    cv2.drawMarker(view, center, color, markerSize=12, thickness=2)
                    cv2.putText(view, str(i+1), (x+5,y+20), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
                bar = Image.new("RGB", (640, 84), (26, 29, 33))
                draw = ImageDraw.Draw(bar)
                draw.text((10, 4), f"四策略共用目标 · {mode} {len(boxes)}/3    R 重抽    左键重选三个中心    右键撤销", font=font)
                draw.text((10, 30), "Enter 锁定位置（不启动机械臂）    Esc 取消", font=font)
                draw.text((10, 55), message or "  ".join(f"{i+1}  ({(x+r)//2}, {(y+b)//2})"
                          for i,(x,y,r,b) in enumerate(boxes)), font=font, fill="#ffd980")
                cv2.imshow(WINDOW, np.vstack((view, np.asarray(bar)[:,:,::-1])))
                key = cv2.waitKey(5) & 0xff
                if key in (27, ord('q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_AUTOSIZE) < 0:
                    return None
                if key in (ord('r'), ord('R')):
                    boxes[:] = random_boxes(rng, roi, make_box)
                    mode, message = "随机", ""
                if key in (10, 13) and len(boxes) == 3:
                    return boxes
        finally:
            cv2.destroyAllWindows()
