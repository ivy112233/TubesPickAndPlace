"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from datetime import datetime

from pathlib import Path

from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]


RESULT_TIMEZONE = ZoneInfo("Asia/Shanghai")


def new_run_directory(root: str | Path) -> Path:
    """Reserve results/YYYY-MM-DD/N using the Shanghai calendar date."""
    base = Path(root).expanduser()
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    date = datetime.now(RESULT_TIMEZONE).strftime("%Y-%m-%d")
    daily = base.resolve() / date
    daily.mkdir(parents=True, exist_ok=True)
    number = 1 + max(
        (int(path.name) for path in daily.iterdir() if path.name.isdecimal()),
        default=0,
    )
    while True:
        destination = daily / str(number)
        try:
            destination.mkdir(exist_ok=False)
        except FileExistsError:
            number += 1
        else:
            return destination


