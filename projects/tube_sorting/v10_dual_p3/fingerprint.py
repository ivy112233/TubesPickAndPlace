"""Pin the V10 inputs and current operator station independently of Git."""

import hashlib
from pathlib import Path

from .policy import ROOT, verify_assets


def identity() -> dict:
    from ppo.dry import versions
    from v5_dual import policy as v5

    def sources(folder: Path, patterns: tuple) -> dict:
        return {
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for pat in patterns
            for p in sorted(folder.glob(pat))
            if p.is_file()
        }

    return {
        "station": versions()["source"],
        "v5": sources(v5.ROOT, ("*.py", "grid.csv", "assets/plant.json")),
        "v10": sources(ROOT, ("*.py", "*.json", "frozen/*.py", "frozen/*.json", "frozen/*.csv")),
        "weights": verify_assets(),
    }
