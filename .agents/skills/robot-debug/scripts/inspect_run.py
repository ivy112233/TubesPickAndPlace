"""Index one recorded run without importing robot code or opening a database."""
import argparse
from collections import Counter, deque
import csv
import json
from pathlib import Path
import sys


REPORTS = ("config_snapshot", "request", "operator", "result", "episode", "run_report", "capture",
           "summary", "complete", "io", "failure_hold", "mock", "batch")
FIELDS = """
task run_id git_commit backend hardware_operated hardware_opened virtual_plant mode
action pair source destination target slot target_slot survey inventory_run policy
checkpoint model_version fps ticks_saved goal_xyxy_px status execution_status
outcome physical_outcome phase error reason event primary_failure failure cleanup
requested sent confirmed meaning grip_attempted release_attempted release_verified
press_requested press_executed seating_verified operator_confirmed_seated
grasp_executed placement_executed jaw_requests
""".split()
EVENT_FIELDS = """
time t k tick number kind name event phase slot stage status directory
reason error confirmed accepted requested executed attempt
closest same_plane_closest reference_disagreement
""".split()


def select(data: dict, keys: list[str]) -> dict:
    """Keep false, zero and null distinct from a missing key. Limit nested data."""
    result = {}
    for key in keys:
        if key in data:
            value = data[key]
            text = json.dumps(value, ensure_ascii=False)
            result[key] = value if len(text) <= 420 else text[:420] + "…"
    return result


def report(path: Path) -> dict:
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError("报告大于 16 MiB，需单独读取")
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError("报告顶层不是对象")
    result = select(obj, FIELDS)
    for key, fields in (("hold", ["confirmed", "requested", "sent", "error", "reason"]),
                        ("model", ["checkpoint", "sha256"]), ("post_push_finish", ["events"])):
        if isinstance(obj.get(key), dict):
            result[key] = select(obj[key], fields)
    if isinstance(obj.get("jaw_requests"), list):
        result["jaw_request_count"] = len(obj["jaw_requests"])
    if isinstance(obj.get("events"), dict):
        result.update(select(obj, ["events"]))
    return result


def trace(path: Path) -> dict:
    kinds = Counter()
    first_error = first_rejection = None
    tail = deque(maxlen=8)
    malformed = []
    total = 0
    with path.open("rb") as stream:
        for total, raw in enumerate(stream, 1):
            try:
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError("invalid event")
            except (UnicodeError, ValueError):
                malformed.append(total)
                continue
            kind = str(row.get("kind") or row.get("event") or "other")
            kinds[kind] += 1
            if row.get("error") and first_error is None:
                first_error = dict(line=total, **select(row, EVENT_FIELDS))
            if first_rejection is None and (row.get("accepted") is False or row.get("confirmed") is False):
                first_rejection = dict(line=total, **select(row, EVENT_FIELDS))
            if row.get("error") or kind not in ("command", "policy", "rgb"):
                tail.append(dict(line=total, **select(row, EVENT_FIELDS)))
    return dict(lines=total, kinds=kinds, first_explicit_error=first_error,
                first_negative_flag=first_rejection, event_tail=list(tail),
                invalid_lines=malformed[:10], invalid_count=len(malformed))


def ticks(path: Path, tick: int | None) -> dict:
    result = {"rows": 0, "nonconsecutive": 0}
    nearby = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if "tick" not in (reader.fieldnames or []):
            raise ValueError("没有 tick 列")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"第 {reader.line_num} 行列数不符")
            step = int(row["tick"])
            if result["rows"] and step != result["last_tick"] + 1:
                result["nonconsecutive"] += 1
            result.setdefault("first_tick", step)
            result["last_tick"] = step
            result["rows"] += 1
            if row.get("error"):
                result.setdefault("first_error", dict(tick=step, line=reader.line_num, error=row["error"]))
            if tick is not None and abs(step - tick) <= 1 and len(nearby) < 6:
                nearby.append({"line": reader.line_num, **row})
    if tick is not None:
        result["nearby"] = nearby
    return result


def inspect_run(folder: Path, tick: int | None) -> dict:
    children, files, warnings = [], {}, []
    for item in sorted(folder.iterdir()):
        name = item.name
        if item.is_symlink():
            warnings.append(f"{name} 为链接，已跳过")
            continue
        if item.is_dir():
            children.append(name)
            continue
        if not item.is_file():
            continue
        try:
            if name.endswith(".json") and item.stem in REPORTS:
                files[name] = report(item)
            elif name in ("events.jsonl", "live.jsonl", "attempts.jsonl"):
                files[name] = trace(item)
                if files[name]["invalid_count"] or not files[name]["lines"]:
                    warnings.append(f"{name} 为空或有损坏行，核查原文")
            elif name in ("actions.csv", "timing.csv"):
                files[name] = ticks(item, tick)
                if not files[name]["rows"] or files[name]["nonconsecutive"]:
                    warnings.append(f"{name} 为空或 tick 不连续")
            elif name == "failure.txt":
                with item.open(encoding="utf-8", errors="replace") as stream:
                    files[name] = [line.rstrip()[:500] for line in deque(stream, maxlen=3)]
            elif name in ("console.log", "versions.json", "act_trace.sqlite3", "feedback.jsonl"):
                files[name] = {"bytes": item.stat().st_size}
        except (OSError, ValueError, csv.Error) as exc:
            warnings.append(f"{name} 读取失败 {exc}")
    if "timing.csv" in files and "actions.csv" in files:
        if any(files["timing.csv"].get(k) != files["actions.csv"].get(k)
               for k in ("first_tick", "last_tick", "rows")):
            warnings.append("计时和动作表的拍号范围或行数不一致，核对中止拍")
    if not files:
        warnings.append("没有识别到本层记录。请核对目录或选择具体子单")
    return dict(directory=str(folder), children=children, evidence=files, warnings=warnings)


def main() -> int:
    parser = argparse.ArgumentParser(description="只读列出本层记录线索，不判断动作成败")
    parser.add_argument("run", type=Path, help="本次运行、子单或尝试目录")
    parser.add_argument("--tick", type=int, help="额外显示 B 臂 CSV 指定拍及相邻两拍")
    args = parser.parse_args()
    if args.run.is_symlink() or not args.run.is_dir():
        parser.error("请指定真实的运行目录")
    try:
        result = inspect_run(args.run.absolute(), args.tick)
    except OSError as exc:
        parser.error(f"无法读取目录 {exc}")
    json.dump(result, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return 1 if result["warnings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
