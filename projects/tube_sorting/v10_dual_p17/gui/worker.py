"""A short-lived archive worker or a single, locally confirmed station session."""

from __future__ import annotations

import argparse
from math import hypot
import os
import sys
from pathlib import Path

from .protocol import ask, emit


def archive(folder: Path) -> None:
    from ppo.vision import read

    from ..archive import events, read_start, read_survey
    from ..policy import Policy
    from ..replay import replay
    from .planning import high_preview, overview, prepare_order

    # File reads only. A preview never imports the station session entry.
    config = folder / "config_snapshot.json"
    logged_pair = tuple(read(config).get("pair", ())) if config.exists() else ()
    has_frames = (folder / "live.jsonl").is_file() and any(
        row["kind"] in ("v5_rgb", "v10_rgb") for row in events(folder)
    )
    net = Policy()
    survey = read_survey(folder, ("AF5", "BE4"), net)
    start = read_start(folder)
    emit(
        "observation",
        **overview(survey, folder),
        record_pair=logged_pair,
        when=folder.name[:15],
        source="archive",
    )

    def check() -> None:
        if os.getppid() == 1:
            raise InterruptedError("窗口已关闭")

    while True:
        action, pair = ask("select", ("plan", "finish"), check)
        if action == "finish":
            return
        try:
            handoff, report = prepare_order(survey, pair, start)
            empty = high_preview(handoff)
        except (ValueError, RuntimeError) as exc:
            emit("rejected", message=str(exc))
            continue
        report["empty_ticks"] = empty["motion"]["ticks"]
        actions = ("edit", "finish")
        if pair == logged_pair and has_frames:
            actions += ("replay",)
        while True:
            action, _ = ask("planned", actions, check, pair=pair, plan=report)
            if action == "finish":
                return
            if action == "edit":
                break
            data = replay(folder, net)
            emit(
                "replay",
                rows=[
                    {
                        "label": r["label"],
                        "raw": r["control_mm"].tolist(),
                        "place": (dict(inliers=int(r["place_rim"]["inliers"]))
                                  if r["place_rim"] is not None else None),
                        "network_norm": hypot(*r["raw_mm"][:2]),
                        "control_norm": hypot(*r["control_mm"][:2]),
                        "height": float(r["flange_pose_m_rad"][2]) * 1000,
                        "confirm": r.get("frame_confirmation_only"),
                    }
                    for r in data["predictions"]
                ],
                counts=data["counts"],
                uncommitted_images=data["uncommitted_images"],
                source_error=data["source_error"],
                source_io=data["source_io"],
                insertion=data["insertion"],
                high_views=[dict(label=r["label"], error_mm=r["error_mm"])
                            for r in data["axis_checks"]],
                stopped_high=data["stopped_high"],
                alignment_wait_stop=data["alignment_wait_stop"],
                auto_place=data["auto_place"],
                paired_capture=data["paired_capture"],
                first_review=data["first_review"],
                correction_review=data["correction_review"],
                still_review=data["still_review"],
                legacy_place=data["legacy_place_history"],
            )


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--station-parent", type=int)
    args = parser.parse_args()
    if args.station_parent is not None and (
        sys.stdin.isatty()
        or args.station_parent <= 1
        or os.getppid() != args.station_parent
        or os.environ.pop("V10_STATION_PARENT", "") != str(args.station_parent)
    ):
        parser.error("请从 V10.2 现场窗口确认进入观察位")
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    try:
        if args.record is not None:
            archive(args.record)
        else:
            from .session import run

            run(args.station_parent)
    except BaseException as exc:
        emit("failed", message=f"{type(exc).__name__} · {exc}")
        raise
    emit("finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
