"""Validate the complete local E4 study against frozen reference and source digests."""
import argparse
import csv
import json
import logging
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from common.diagnostics import configure_logging
from ..e2.events import E0, schedule
from ..inference import ReplayPolicy
from ..prepare import PROJECT, SOURCES, manifest, sha256
from ..train import SEEDS, split
from .cache import DESIGN, E2, PLAN, calibration, clock, plan, source
from .data import index, manifest_path
from .features import place_prompt
from .policy import Replay, check_pair


def jsonfile(path):
    return json.loads(path.read_text())


def rows(run, name, n):
    with (run/(name+".csv")).open() as stream:
        records = list(csv.DictReader(stream))
    if len(records) != n:
        raise ValueError(f"Incomplete table: {name}")
    return records


def audit_inputs(run, task):
    root, episodes, _ = manifest(task)
    meta = index(run, task)
    cache = run/"cache"/task
    clean = jsonfile(run/"clean/tracks/manifest.json")
    cal = jsonfile(cache.parent/"calibration.json")
    fixed = calibration()
    fixed["training_rmse_px"] = fixed["training_rmse_px"].tolist()
    if fixed != cal:
        raise ValueError("Calibration mismatch")
    info = []
    for row, rec in zip(episodes,meta):
        t = row["trial"]
        npz = cache/f"{t:02d}.npz"
        original = source(task,row)
        if (rec["source"] != row["source"] or sha256(npz) != rec["tracks_sha256"]
                or sha256(npz.with_suffix(".pt")) != rec["visual_sha256"]
                or sha256(original/"global_d455.mp4") != rec["video_sha256"]
                or sha256(original/"global_d455.frames.csv") != rec["frames_sha256"]):
            raise ValueError("D455 source or cache changed")
        before, = [r for r in clean["episodes"] if r["task"]==task and r["trial"]==t]
        if (before["original_sha256"] != rec["tracks_sha256"] or before["prompt"] != rec["prompt"]
                or sha256(run/"clean/tracks"/task/npz.name) != before["tracks_sha256"]):
            raise ValueError("Different clean prompt or observations")
        ids, delay, _ = clock(task,root,row)
        with np.load(npz) as d:
            if (not np.array_equal(ids,d["indices"]) or not np.array_equal(delay,d["delay_ns"])
                    or np.any(delay < 0) or rec["frames"] != len(ids)):
                raise ValueError("Noncausal camera index")
        if task=="place" and list(place_prompt(plan(row) @ np.array(cal["coefficients"]))) != rec["prompt"]:
            raise ValueError("Unexpected placement instruction")
        # Historical annotations are diagnostic references only in this audit.
        old = np.array(row["goal_xyxy"]).reshape(2,2).mean(0)
        new = np.array(rec["prompt"]).reshape(2,2).mean(0)
        info.append(dict(trial=t, frames=len(ids), held=t in SOURCES[task][1],
                         offset_uv=(new-old).tolist(), max_camera_age_ms=delay.max().item()/1e6,
                         repeated=int((np.diff(ids)==0).sum())))
    return info


def audit(run):
    previous = (E2/"SHA256SUMS").read_text().splitlines()
    for line in previous:
        digest, path = line.split("  ",1)
        if sha256(E2/path) != digest:
            raise ValueError(f"E2 artifact changed: {path}")
    result = dict(design_sha256=sha256(DESIGN), e2_files=len(previous), inputs={}, checkpoints={},
                  cross_device_exceptions=[])
    if sha256(run/"design.json") != result["design_sha256"]:
        raise ValueError("Design mismatch")
    for task in SOURCES:
        result["inputs"][task] = audit_inputs(run, task)
        for full in (False,True):
            ids, held = split(task, full)
            for seed in SEEDS[:1] if full else SEEDS:
                name = f"full50_{seed}" if full else f"roll_{seed}"
                suffix = Path(task)/name
                path = E2/"models"/suffix/"policy.pt"
                base = ReplayPolicy(path, task)
                first = None
                for label in (PLAN["variants"][1:] if full else PLAN["variants"]+["clean"]):
                    folder = run/("clean/models" if label=="clean" else "models/"+label)/suffix
                    model = Replay(folder/"policy.pt", task)
                    cfg = model.config
                    check_pair(base,model)
                    lines = [json.loads(s) for s in (folder/"train.jsonl").read_text().splitlines()]
                    predictor = torch.load(folder/"predictor.pt", map_location="cpu",weights_only=True)
                    if (cfg["train_trials"] != ids or cfg["validation_trials"] != held
                            or cfg["experiment"] != ("E4-C" if label=="clean" else label)
                            or cfg["e2_sha256"] != sha256(path)
                            or cfg["manifest_sha256"] != sha256(E0/"cache"/task/"manifest.json")
                            or cfg["camera_sha256"] != sha256(manifest_path(run,task))
                            or cfg["events_sha256"] != sha256(schedule(E2,task,full))
                            or json.loads(json.dumps(cfg)) != jsonfile(folder/"protocol.json")
                            or [r["step"] for r in lines] != [1,100,*range(250,4001,250)]
                            or not predictor or any(not torch.isfinite(x).all() for m in
                                                     (model.policy.state_dict(),predictor) for x in m.values())):
                        raise ValueError(f"Invalid checkpoint: {folder}")
                    if label=="clean" and cfg["clean_sha256"] != sha256(run/"clean/tracks/manifest.json"):
                        raise ValueError("Unexpected raw tracking input")
                    loss = [lines[0][k] for k in ("l1_now","l1_next","mse_future","latent_std")]
                    if first is not None and not np.allclose(first,loss,rtol=1e-6,atol=1e-8):
                        raise ValueError("Initialization changed across E4 variants")
                    first = loss
                    if full:
                        for device in ("cpu","cuda"):
                            check = jsonfile(run/"verify"/(device+".json"))
                            versions = [sha256(Path(__file__).with_name("verify.py"))]
                            if (run/"logs/verify_initial.py").exists():
                                versions.append(sha256(run/"logs/verify_initial.py"))
                            entry = check[task][label]
                            if (check["code_sha256"] not in versions or entry["policy_sha256"] != model.digest
                                    or entry.get("same_device_queries",entry["matched_queries"]) != 272
                                    or entry.get("queries",272) != 272):
                                raise ValueError("Unverified same-device outputs")
                            if entry["matched_queries"] != 272:
                                logger = logging.getLogger("tube_box_transfer")
                                logger.warning("保留跨设备差异 | %s %s %s | %s",task,label,device,entry["violating_ticks"])
                                result["cross_device_exceptions"].append(dict(task=task, model=label, device=device,
                                    ticks=entry["violating_ticks"], counts=entry["violations"],
                                    max_abs_m_rad_m=entry["max_abs_m_rad_m"]))
                        if jsonfile(run/"live/summary.json")[task][label+"_sha256"] != model.digest:
                            raise ValueError("Wrong failure replay weights")
                    result["checkpoints"][f"{label}/{task}/{name}"] = model.digest
    def key(r):
        return tuple(r[k] for k in ("task","model","seed","trial"))
    scores = {key(r):r for r in rows(run,"eval/per_trial",150)}
    for r in rows(run,"probes/per_trial",270):
        b = scores[key(r)]
        if (r["base_prediction_sha256"] != b["prediction_sha256"]
                or r["policy_sha256"] != b["policy_sha256"]):
            raise ValueError("Perturbation base changed")
    for name, n in (("live/trace",13140), ("live/boxes",3285), ("quality/per_tick",600),
                    ("clean/per_tick",600), ("clean/predictions",30), ("eval/profiles",4500)):
        rows(run,name,n)
    streams = jsonfile(run/"verify/streams.json")
    expected = {(task,r["trial"]):r["frames"] for task in SOURCES for r in result["inputs"][task]}
    if (streams["code_sha256"] != sha256(Path(__file__).with_name("parity.py"))
            or {(r["task"],r["trial"]):r["frames"] for r in streams["episodes"]} != expected
            or streams["frames"] != sum(expected.values())):
        raise ValueError("Per-tick box parity missing")
    result["stream_frames"] = streams["frames"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    run = args.run
    torch.set_num_threads(3)
    logger = configure_logging("tube_box_transfer",color=False)
    result = audit(run)
    logger.info("E4 | %d 个模型、E2 的 %d 个文件及配对表复核通过",len(result["checkpoints"]),result["e2_files"])
    if args.seal:
        if not all((run/file).is_file() for file in ("README.md","live/viewer.html","comparison.png",
                                                   "live/response.json","live/extended.json")):
            raise ValueError("Incomplete report")
        files = [p for p in (PROJECT/"training/roll_jepa").rglob("*") if p.suffix in (".md",".py",".json")]
        files += list((PROJECT/"test").glob("test_roll_jepa*.py"))
        files += [PROJECT/p for p in ("training/train_placement.py","training/relative_tcp.py",
                 "training/export_placements.py","src/tube_box_transfer/placement_vision.py",
                 "src/tube_box_transfer/motion/relative_tcp.py")]
        with (run/"provenance.json").open("x") as f:
            f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
        with ZipFile(run/"source.zip","x",compression=ZIP_DEFLATED) as z:
            for p in sorted(files):
                z.write(p,p.relative_to(PROJECT))
        paths = sorted(p for p in run.rglob("*") if p.is_file())
        with (run/"SHA256SUMS").open("x") as f:
            for p in paths:
                f.write(f"{sha256(p)}  {p.relative_to(run)}\n")


if __name__ == "__main__":
    main()
