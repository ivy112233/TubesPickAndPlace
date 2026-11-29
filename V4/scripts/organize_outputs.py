#!/usr/bin/env python3
"""Move legacy outputs into canonical folders, preserving hashed bytes and old links."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wrist_tube_sorter.recording.storage import atomic_json
from wrist_tube_sorter.workflow.config import DEFAULT_ROOT


def relocate(source, destination):
    if source.is_symlink() or not source.exists():
        return None
    if destination.exists():
        raise FileExistsError(destination)
    hashes = {str(p.relative_to(source)): sha256(p.read_bytes()).hexdigest()
              for p in source.rglob("*") if p.is_file()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)
    source.symlink_to(os.path.relpath(destination, source.parent), target_is_directory=True)
    for name, digest in hashes.items():
        if sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Migration hash mismatch: {source / name}")
    return {"old": str(source.relative_to(DEFAULT_ROOT)),
            "new": str(destination.relative_to(DEFAULT_ROOT)),
            "verified_files": len(hashes), "sha256": hashes}


def main():
    root = DEFAULT_ROOT
    moves = []
    legacy = root / "results"
    if legacy.is_dir():
        for source in sorted(legacy.iterdir()):
            if not source.is_dir() or source.is_symlink():
                continue
            if source.name == "slot_approach":
                for run in sorted(source.iterdir()):
                    category = "runs" if run.name.endswith("_execute") else "tests"
                    moves.append(relocate(run, root / "output" / category / "slot_approach" / run.name))
            else:
                moves.append(relocate(source, root / "output/tests/legacy" / source.name))
    for source in sorted((root / "datasets").glob("*/experiments")):
        moves.append(relocate(source, root / "output/tests/slot_detection" / source.parent.name))
    moves.append(relocate(root / "output/pdf", root / "output/docs/pdf"))
    path = root / "output/migration_manifest.json"
    previous = json.loads(path.read_text()) if path.exists() else {"moves": []}
    previous["moves"].extend(move for move in moves if move is not None)
    atomic_json(path, previous)
    print(json.dumps({"moved": sum(m is not None for m in moves), "manifest": str(path)}))


if __name__ == "__main__":
    main()
