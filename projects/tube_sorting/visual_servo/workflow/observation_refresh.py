"""Close the empty gripper and observe both racks without selecting a destination."""

from copy import deepcopy
from pathlib import Path

import cv2

from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.errors import ExecutionCancelled
from .slot_approach import run as observe
from tube_sorting.common.vision.observation.red_occupancy import detect_saved_image
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.terminal_logging import get_logger, log_phase

logger = get_logger(__name__)


def refresh_occupancy(config: Config, settings: dict, output: Path, *,
                      devices_factory=None, cancel_event=None, replay_observation=None) -> dict:
    """Close jaws, MoveJ to observation 1, then classify both racks from a fresh image."""
    settings = deepcopy(settings)
    settings["observation_gripper_width_m"] = 0.0
    settings["placement_demo"] = {"enabled": False}
    output = Path(output)
    log_phase(logger, 1)
    report = observe(config, settings, None, output, observe_only=True,
                     devices_factory=devices_factory, replay_observation=replay_observation)
    report.update(operation="refresh_occupancy",
                  gripper_width_command_sent=(replay_observation is None and report["status"] == "completed"),
                  observation_gripper_width_m=0.0,
                  occupancy_updated=False)
    if report["status"] not in {"completed", "replay_completed"}:
        atomic_json(output / "run_report.json", report)
        return report

    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise ExecutionCancelled("占用更新已取消")

    try:
        check_cancelled()
        report.update(status="running", phase="classify_both_racks")
        atomic_json(output / "run_report.json", report)
        names = [name for name in report["projection"]["files"]
                 if name.startswith("boxes_tube_top_") and name.endswith("_pixels.json")]
        if len(names) != 1:
            raise ValueError("Expected one fresh mouth-plane projection for occupancy")
        observation = Path(replay_observation) if replay_observation is not None else output / "observation"
        summaries = {}
        for box in (1, 2):
            check_cancelled()
            summaries[str(box)] = detect_saved_image(
                observation / "wrist_original.png", output / "projection" / names[0],
                output / "occupancy" / f"box{box}", box_id=box,
                overrides=settings["occupancy"][str(box)])
        check_cancelled()
        atomic_json(output / "occupancy/summary.json", summaries)
        panels = [cv2.imread(str(output / f"occupancy/box{box}/overlay.png")) for box in (1, 2)]
        if any(panel is None for panel in panels):
            raise ValueError("Cannot read fresh occupancy overlays")
        if not cv2.imwrite(str(output / "occupancy_overlay.png"), cv2.hconcat(panels)):
            raise OSError("Could not save occupancy overlay")
        report.update(status="replay_completed" if replay_observation is not None else "completed",
                      phase="occupancy_updated", occupancy_updated=True, occupancy=summaries)
    except (Exception, KeyboardInterrupt) as error:
        logger.exception("占用更新失败：%s", error)
        report.update(status="interrupted" if isinstance(error, (ExecutionCancelled, KeyboardInterrupt)) else "failed",
                      error=f"{type(error).__name__}: {error}")
    atomic_json(output / "run_report.json", report)
    return report
