"""Canonical V4 generated-output locations; inputs stay in data and datasets."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ..workflow.config import DEFAULT_ROOT


def output_directory(category, operation, *, root=DEFAULT_ROOT, label=None):
    """Return a fresh sortable Beijing-time path without creating it."""
    if category not in ("runs", "tests"):
        raise ValueError("Output category must be runs or tests")
    for value in (operation, label):
        if value is not None and (not value or Path(value).name != value or value in (".", "..")):
            raise ValueError("Output labels must be single path components")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    name = stamp if label is None else f"{stamp}_{label}"
    if category == "tests":
        return Path(root) / "experiments" / "tests" / operation / name
    base = Path(root) / "output/visual_servo"
    if operation in ("episodes", "observation2_cycle"):
        return base / name
    return base / operation / name


def recording_root(config, backend: str) -> Path:
    """Route the pinned run profile without changing its hash or explicit overrides."""
    root = config["recording"]["root"]
    if root == "output/runs/full_cycle":
        root = ("output/visual_servo/full_cycle" if backend == "physical"
                else "experiments/tests/simulation")
    return config.path(root)
