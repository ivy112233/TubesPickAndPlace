"""Capture/calibrate only the D415; this script never connects to the arm."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.annotate_d415_entry import capture_reference
from wrist_tube_sorter.configuration import DEFAULT_CONFIG, load_config
from wrist_tube_sorter.fixed_side_grid import save_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--image", type=Path,
                        help="reuse a saved empty-rack frame instead of capturing")
    parser.add_argument("--box", type=int, default=2)
    parser.add_argument("--output", default="config/d415_fixed_grid.json")
    args = parser.parse_args()
    config = load_config(args.config)
    path = args.image if args.image is not None else capture_reference(config)
    data, overlay = save_grid(path, args.output, config["side_camera"], args.box)
    print(f"Saved {len(data['boundaries'])} indexed A-K boundaries; "
          f"{len(data['visible_crossbars'])} visible crossbars: {args.output}")
    print(f"Segmentation overlay: {overlay}")


if __name__ == "__main__":
    main()
