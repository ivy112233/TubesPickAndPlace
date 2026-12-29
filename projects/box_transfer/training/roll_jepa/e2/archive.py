"""Verify prior runs, record source versions and seal one completed offline E2 run."""
import argparse
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from common.diagnostics import configure_logging
from ..prepare import PROJECT, SOURCES, sha256
from ..train import SEEDS
from .events import DESIGN, E0, E1, schedule


def verify_history():
    """E0 recorded then-current sources as project-relative paths. Read those in its ZIP."""
    original = E0 / "white_table_roll_jepa_20261227.zip"
    index = E0 / "SHA256SUMS"
    embedded = []
    with ZipFile(original) as z:
        if z.read(str(index.relative_to(PROJECT))) != index.read_bytes() or z.testzip() is not None:
            raise ValueError("Corrupt E0 archive or conflicting manifest")
        e0_rows = index.read_text().splitlines()
        for line in e0_rows:
            digest, name = line.split("  ", 1)
            path = PROJECT / name
            if name.startswith(("training/", "test/")):
                if hash_bytes(z.read(name)).hexdigest() != digest:
                    raise ValueError(f"E0 archived source mismatch: {name}")
                if not path.is_file() or sha256(path) != digest:
                    embedded.append(name)
            elif sha256(path) != digest:
                raise ValueError(f"E0 artifact changed: {name}")
    e1_rows = (E1 / "SHA256SUMS").read_text().splitlines()
    for line in e1_rows:
        digest, name = line.split("  ", 1)
        if sha256(E1 / name) != digest:
            raise ValueError(f"E1 artifact changed: {name}")
    return dict(E0_checked=len(e0_rows), E0_sources_different_in_workspace=embedded,
                E0_original_zip_sha256=sha256(original), E1_checked=len(e1_rows))


def check_policies(run):
    checked = 0
    for task in SOURCES:
        for branch, label in (("models", "E2"), ("control", "random_window")):
            for name in [f"roll_{s}" for s in SEEDS] + (["full50_42"] if branch == "models" else []):
                root = run / branch / task / name
                cfg = json.loads((root / "protocol.json").read_text())
                end = json.loads((root / "complete.json").read_text())
                last = json.loads((root / "train.jsonl").read_text().splitlines()[-1])
                if (cfg["task"] != task or cfg["experiment"] != label or last["step"] != 4000
                        or cfg["events_sha256"] != sha256(schedule(run, task, name == "full50_42"))
                        or cfg["design_sha256"] != sha256(DESIGN)
                        or cfg["e0_sha256"] != sha256(E0 / task / name / "policy.pt")
                        or cfg["e1_sha256"] != sha256(E1 / task / name / "policy.pt")
                        or sha256(root / "policy.pt") != end["policy_sha256"]
                        or any(sha256(DESIGN.parents[1] / fn) != h for fn, h in cfg["code"].items())):
                    raise ValueError(f"Changed configuration, code or policy: {root}")
                checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    logger = configure_logging("tube_box_transfer", color=False)
    required = ["eval/summary.json", "eval/comparison.png", "live/summary.json",
                "models/report/verify_cpu.json", "models/report/verify_cuda.json"]
    if (sha256(DESIGN) != sha256(run / "design.json") or not all((run / p).is_file() for p in required)
            or (run / "SHA256SUMS").exists() or (run / "source.zip").exists()):
        parser.error("Expected completed, unarchived E2 run with original design")
    audit = verify_history()
    audit["E2_policies_checked"] = check_policies(run)
    files = list((PROJECT / "training/roll_jepa").glob("*.py"))
    files += list(DESIGN.parent.glob("*.py")) + [DESIGN, DESIGN.with_name("README.md")]
    files += list(DESIGN.parents[1].glob("*.md"))
    files += list((PROJECT / "test").glob("test_roll_jepa*.py"))
    files += [PROJECT / p for p in ("training/train_placement.py", "training/relative_tcp.py",
                                    "src/tube_box_transfer/motion/relative_tcp.py",
                                    "src/tube_box_transfer/policy/roll_jepa.py")]
    with ZipFile(run / "source.zip", "x", compression=ZIP_DEFLATED) as z:
        for path in sorted(files):
            z.write(path, path.relative_to(PROJECT))
    (run / "provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    paths = sorted(p for p in run.rglob("*") if p.is_file())
    with (run / "SHA256SUMS").open("x") as stream:
        for path in paths:
            stream.write(f"{sha256(path)}  {path.relative_to(run)}\n")
    logger.info("已核验 E0、E1 和 %d 份 E2 及对照权重，归档 %d 个文件", audit["E2_policies_checked"], len(paths))


if __name__ == "__main__":
    main()
