"""Sequential replay of every prompt and box channel, including the unmarked ablation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from common.diagnostics import configure_logging
from ..prepare import SOURCES, manifest, sha256
from .cache import source, clock, plan
from .features import Startup, encode, geometry, place_prompt
from .policy import Stream


def check(job):
    run, task, row, root, coefficients = job
    cv2.setNumThreads(1)
    name = f"{row['trial']:02d}.npz"
    with np.load(run/"cache"/task/name) as d, np.load(run/"clean/tracks"/task/name) as other:
        prompt = d["prompt"]
        expected = [p["tracks"] for p in (d,other)]
    reference = [encode(geometry(task,prompt,a), "E4-C") for a in expected]
    video = source(task,row)/"global_d455.mp4"
    indices, delay, stamps = clock(task,root,row)
    with h5py.File(root/"episodes"/row["hdf5"]) as f:
        qpos = f["observations/qpos"][:]
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])
    try:
        lock = Startup()
        for i in range(indices[0]):
            ok, raw = cap.read()
            if not ok:
                raise ValueError("Missing startup frame")
            if task=="pick" and i in stamps:
                lock.step(stamps[i],raw)
        goal = lock.locked if task=="pick" else place_prompt(np.dot(plan(row),coefficients))
        if not np.array_equal(goal,prompt):
            raise ValueError(f"Wrong starting prompt: {task} {name}")
        streams = [Stream(task, goal, clean=k) for k in (False,True)]
        current = indices[0]-1
        for t, index in enumerate(indices):
            while current < index:
                ok, raw = cap.read()
                if not ok:
                    raise ValueError("Missing D455 frame")
                current += 1
            for i, s in enumerate(streams):
                rgb, g = s.observe(raw,qpos[t])
                if (not np.array_equal(s.recent[-1],expected[i][t])
                        or not np.array_equal(encode(g,"E4-C")[0],reference[i][t])):
                    raise ValueError(f"Causal mismatch: {task}/{name}/{i}/{t}")
                if i==0:
                    visual = rgb
                elif not np.array_equal(rgb, visual):
                    raise ValueError("Raw variant changed the marked input image")
    finally:
        cap.release()
    return dict(task=task,trial=row["trial"],frames=len(indices),prompt=goal,
                max_age_ms=delay.max().item()/1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer",color=False)
    run = args.run
    coef = json.loads((run/"cache/calibration.json").read_text())["coefficients"]
    jobs, results = [], []
    for task in SOURCES:
        root, rows, _ = manifest(task)
        jobs.extend((run,task,r,root,coef) for r in rows)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, rec in enumerate(pool.map(check,jobs),1):
            results.append(rec)
            if i%10==0:
                logger.info("双路因果复算 | %d/100",i)
    with (run/"verify/streams.json").open("x") as f:
        json.dump(dict(episodes=results,frames=sum(r["frames"] for r in results),
                       code_sha256=sha256(Path(__file__))),f,indent=2)


if __name__=="__main__":
    main()
