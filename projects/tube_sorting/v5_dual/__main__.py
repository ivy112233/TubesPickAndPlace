"""One local terminal entry point. With no arguments, offline checks only."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from common.diagnostics.run_record import record_run, run_path
from .policy import REFERENCE, ROOT, SEEDS, YAW, verify_assets


def parse(argv=None):
    parser = argparse.ArgumentParser(prog="python -m v5_dual", description="V5 原装直指双策略。默认仅离线自检。")
    sub = parser.add_subparsers(dest="mode")
    check = sub.add_parser("check", help="离线复算，不开相机、不连接机械臂")
    check.add_argument("--survey", type=Path, help="原工位 inventory 存档")
    check.add_argument("--record", type=Path, help="原工位 single 存档，只做图像诊断")
    run = sub.add_parser("run", help="现场确认后执行一单，含按压和库存复查")
    for cmd in (check, run):
        cmd.add_argument("--seed", type=int, choices=SEEDS, default=419)
        cmd.add_argument("source", type=str.upper, **({"nargs": "?", "default": "AF5"} if cmd == check else {}))
        cmd.add_argument("destination", type=str.upper, **({"nargs": "?", "default": "BE4"} if cmd == check else {}))
    args = parser.parse_args(argv)
    if not args.mode:
        return parser.parse_args(["check"])
    return args


def main(argv=None) -> None:
    args = parse(argv)
    args.pair = (args.source, args.destination)
    if any(key not in YAW or not key.startswith(rack) for key, rack in zip(args.pair, "AB")):
        raise SystemExit("仅支持 A 架到 B 架，行 BCDEFGHJ，列 2–9，例如 AF5 BE4")
    offline = args.mode == "check"
    parent = Path("experiments/tests") if offline else Path("output/ppo/v5_dual")
    out = run_path(parent, "_".join(("v5_dual", *args.pair, args.mode)))
    out.mkdir(parents=True)
    print("记录目录", out.resolve(), flush=True)
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(ROOT.glob("*.py"))}
    weights = {k: v for k, v in REFERENCE["hashes"].items() if k.startswith(f"models/a2/{args.seed}_")}
    config = dict(**vars(args), weights=weights, code_sha256=source, lock=REFERENCE["lock"])
    with record_run(out, task="v5_dual", config=config):
        verify_assets(samples=offline)
        if offline:
            from .offline import check
            result = check(out, args)
        else:
            from .execute import run
            result = run(out, args.pair, args.seed)
        from ppo.policy_io import ga
        ga.save(out / "complete.json", result)


if __name__ == "__main__":
    main()
