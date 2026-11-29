"""Complete one rack rectangle from three measured high corner poses."""

from __future__ import annotations

import argparse

from .configuration import (
    DEFAULT_CONFIG,
    load_config,
    save_derived_rack_corner,
)
from .rack_teaching import CORNER_SLOTS, derive_missing_corner_pose


def build_parser() -> argparse.ArgumentParser:
    """Build the geometric fourth-corner CLI."""
    parser = argparse.ArgumentParser(
        description="Derive one rectangular rack corner from three measured corners"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--box", type=int, choices=(1, 2), required=True)
    parser.add_argument("--corner", choices=CORNER_SLOTS, default="K10")
    return parser


def run(arguments: argparse.Namespace) -> int:
    """Derive and save the requested missing rectangle corner."""
    config = load_config(arguments.config)
    boxes = config["rack_teaching"].get("boxes") or {}
    box = boxes.get(str(arguments.box))
    if not isinstance(box, dict):
        raise RuntimeError(f"box {arguments.box} has no rack teaching")
    pose = derive_missing_corner_pose(
        box.get("corners") or {},
        arguments.corner,
        box.get("diagonal_rpy"),
    )
    save_derived_rack_corner(
        arguments.config,
        config,
        arguments.box,
        arguments.corner,
        pose.tolist(),
    )
    print(
        f"Derived rack corner saved: box={arguments.box} "
        f"corner={arguments.corner}",
        flush=True,
    )
    print(f"tcp_pose={pose.tolist()}", flush=True)
    print("joint branch seed=nearest measured corner", flush=True)
    return 0


def main() -> int:
    """CLI entry point."""
    try:
        return run(build_parser().parse_args())
    except Exception as error:
        print(f"Rack corner derivation FAIL: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
