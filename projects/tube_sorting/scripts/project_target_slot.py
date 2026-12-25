#!/usr/bin/env python3
"""Project a selected surveyed slot into a paired current view, without motion."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tube_sorting.common.vision.observation.target_projection import (
    capture_current_frame, project_target, target_prior,
)
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.config import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--localization", required=True, type=Path,
                        help="Paired survey localization/box2_empty_slots.json; uses selected slot")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--config", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture-current", action="store_true", help="Read-only CAN + D435; no motion")
    mode.add_argument("--frame", type=Path, help="Replay saved frame.json; no devices")
    mode.add_argument("--prior-only", action="store_true", help="Save step 1 only; no devices")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    prior = target_prior(args.localization)
    if args.prior_only:
        args.output.mkdir(parents=True)
        atomic_json(args.output / "target_prior.json", prior)
        print(json.dumps(prior, ensure_ascii=False))
        return 0
    # Keep capture and projection in a single new run directory.
    args.output.mkdir(parents=True)
    atomic_json(args.output / "target_prior.json", prior)
    frame = (capture_current_frame(Config.load(args.config), args.output / "current")
             if args.capture_current else args.frame)
    result = project_target(prior, frame, args.output / "projection")
    print(json.dumps({"output": str(args.output.resolve()), **result}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
