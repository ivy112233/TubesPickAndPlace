"""Grid02 slot ordering and file identities."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .calibration import rgb

ROOT = Path(__file__).resolve().parent
STEPS = {"pick": 87, "place": 105}

def require(ok, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order(src: str, dst: str) -> tuple[str, str]:
    pair = (src.upper(), dst.upper())
    require(all(k in rgb.INTERIOR for k in pair), "Only BCDEFGHJ, columns 2..9")
    require(pair[0][0] != pair[1][0], "Cross-rack transfers only")
    return pair
