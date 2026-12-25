"""Offline D455 object overlays for inspection. Never used as policy inputs."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.ndimage import median_filter

from audit_placements import frame_count, require
from tube_box_transfer.placement_vision import boxes


def open_video(path):
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])


def detect(frame, color, region):
    x,y,r,b = region
    h,s,v = cv2.split(cv2.cvtColor(frame[y:b,x:r],cv2.COLOR_BGR2HSV))
    hue = {"red": (h < 9)|(h > 170), "green": (h >= 40)&(h <= 88),
           "yellow": (h >= 18)&(h <= 39)}[color]
    mask = (hue & (s >= 62) & (v >= 52)).astype(np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,_,stats,_ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    u,v0,width,height,area = stats[1:][stats[1:,4].argmax()]
    if area < 300:
        return None
    return np.array([x+u,y+v0,x+u+width,y+v0+height])


def track_box_data(folder, root, row):
    with h5py.File(root/"episodes"/row["hdf5"]) as f:
        indices = f["video_indices/global_d455"][:]
    push,clear,visible,grasp = [indices[row["stage_ticks"][s]] for s in
                                 ("push_out","push_clear","open_for_grasp","close_on_box")]
    video = folder/"global_d455.mp4"
    cap = open_video(video)
    n = row["raw_frames"]["global_d455"]
    color = row["color"]
    start = np.array(row["goal_xyxy"])
    cap.set(1,int(visible))
    candidates = [b for c,b in boxes(cap.read()[1]) if c==color]
    edge, = [np.array(b) for b in candidates if b[0] < 300]
    require(edge[2]>start[2] and edge[0]>start[0], row["trial"])
    fixed = any(b[0] > 440 for b in candidates)
    track = np.empty((n,4),dtype=int)
    track[:push] = start
    track[push:grasp] = edge
    # During the outward push the arm covers the trailing edge. Measure the
    # leading edge, interpolating only the hidden extent between visible views.
    cap.set(1,int(push))
    frac = 0.
    misses = []
    for i in range(push,clear):
        im = cap.read()[1]
        box = detect(im,color,(start[0]-15,start[1]-30,edge[2]+25,start[3]+30))
        if box is not None:
            frac = np.clip((box[2]-start[2])/(edge[2]-start[2]), frac, 1.)
        else:
            misses.append(i)
        track[i] = np.rint((1-frac)*start+frac*edge)
    cap.set(1,int(grasp))
    prev = edge
    for i in range(grasp,n):
        im = cap.read()[1]
        x,y,r,b = prev
        region = (max(0,x-18),max(0,y-18),min(640,r+18),min(480,b+18))
        box = detect(im,color,region)
        if box is None:
            misses.append(i)
        else:
            if fixed and box[0] > 311 and box[1] < 40:
                # A second lid of the same colour is parked beneath the moving box.
                box[2] = min(box[2],box[0]+round(np.interp(box[0], [312,360,405], [156,145,130])))
                box[3] = min(box[3],round(np.interp(box[0], [310,355,400,435], [152,110,78,55])))
            prev = box
        track[i] = prev
    cap.release()
    track = median_filter(track,size=(5,1),mode="nearest")
    return track, misses, (int(push),int(clear),int(grasp))


def render(job):
    root, row = job
    cv2.setNumThreads(1)
    folder = Path("datasets/pick_from_table")/row["source"]
    out = root/"tracked_d455"/f"trial_{row['trial']:02d}.mp4"
    track, misses, (push,clear,grasp) = track_box_data(folder,root,row)
    jump = np.abs(np.diff(track,axis=0)).max(axis=1)
    with out.with_suffix(".csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["video_index","x0","y0","x1_exclusive","y1_exclusive","mode"])
        for i,b in enumerate(track):
            mode = ("initial" if i<push else "leading_edge" if i<clear else
                    "table_edge" if i<grasp else "color")
            w.writerow([i,*b, "held" if i in misses else mode])
    cap = open_video(folder/"global_d455.mp4")
    encoder = subprocess.Popen(["ffmpeg","-v","error","-nostdin","-n","-f","rawvideo","-pix_fmt","bgr24",
            "-s","640x480","-r","30","-i","-","-pix_fmt","yuv420p","-c:v","libx264","-preset","veryfast",
            "-threads","2","-crf","18","-movflags","+faststart",str(out)],stdin=subprocess.PIPE)
    try:
        for x,y,r,b in track:
            ok, frame = cap.read()
            require(ok,folder)
            cv2.rectangle(frame,(x,y),(r-1,b-1),(0,255,0),3)
            encoder.stdin.write(memoryview(frame))
        require(not cap.grab(),folder)
    finally:
        cap.release()
        encoder.stdin.close()
        encoder.wait()
    require(encoder.returncode==0 and frame_count(out)==len(track),out)
    return dict(trial=row["trial"],frames=len(track),held=len(misses),max_edge_step=int(jump.max()),
                max_step_tick=int(jump.argmax()),final=track[-1].tolist())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    root=parser.parse_args().run
    rows=json.loads((root/"audit.json").read_text())["episodes"]
    (root/"tracked_d455").mkdir()
    results=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for row in pool.map(render,[(root,r) for r in rows]):
            print(row,flush=True)
            results.append(row)
    (root/"tracking.json").write_text(json.dumps(results,indent=2))
