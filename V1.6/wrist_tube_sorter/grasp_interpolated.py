"""Four-corner interpolated, locally corrected D435 tube grasp."""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Mapping, Sequence

import cv2
import numpy as np

from .servo_runtime import (
    CachedResponseMismatch, DiagnosticImages, cache_geometry, load_response,
    save_response, response_guard, ResponseEvidence,
)
from .cli_arguments import slot_name
from .configuration import DEFAULT_CONFIG, load_config, placement_slot_joint_target
from .saved_placement import move_saved_placement
from .placement_perception import (
    add_placement_perception_arguments, apply_placement_perception_overrides,
)
from .high_view_geometry import relocalize_high_view_lattice
from .mouth_consensus import contour_groups, observation_groups
from .result_directories import new_run_directory
from .workflow import configure_workflow
from .perception import (
    WristSceneDetector,
    _tube_color_fraction,
    detect_dark_gripper_center,
    detect_identity_bounded_hough_circle,
    detect_current_rack_quadrilateral,
    detect_fixed_grid_destination,
    detect_local_tube_center,
    detect_partial_destination_slot_multiframe,
    detect_precise_tube_rim_center,
    detect_square_rack_destination,
    median_observation,
    order_quadrilateral,
    project_grid_centers,
    semantic_slot_pitch_px,
)
from .piper_hardware import (
    PiperHardware,
    XYMotionRejectedError,
    XYStoppedWithResidual,
)
from .kinematics import rotation_error_rad, solve_inverse_kinematics
from .models import (
    DestinationSlotObservation,
    GridObservation,
    LocalTubeObservation,
    PlacementServoObservation,
    SceneObservation,
)
from .learned_tracker import (
    DEFAULT_TAPIR_CHECKPOINT,
    LearnedPointTrack,
    TapirPointTracker,
    preload_tapir_tracker,
    tapir_preload_available,
)
from .overlay import draw_scene_occupancy_overlay, draw_tube_centers_overlay
from .rack_teaching import (
    interpolate_pregrasp_pose,
    nearest_corner_joint_target,
)
from .placement_feedback import guard_placement_feedback
from .pixel_placement import AxisSession, ROW_TOLERANCE_PX
from .side_place_servo import (
    align_side_row,
    align_wrist_column,
    project_side_slot,
    verify_split_axes_without_motion,
)
from .visual_servo import (
    OnlineImageJacobian,
    PlanarGridTrack,
    TargetTrack,
    track_planar_grid,
    track_target_center,
)
from .wrist_camera import WristCamera
from .v1_runtime import InventoryState, save_run_manifest
from .v1_registration import detect_registered_destination
from .v1_servo_model import fixed_setpoint_response
from .execution_hooks import (
    ExecutionCancelled,
    emit_preview,
    emit_stage,
    installed_execution_hooks,
    current_execution_hooks,
)
from .failure_context import (
    DEFAULT_FAILURE_CONTEXT_SECONDS,
    FailureContextRecorder,
)
from .failure_classification import classify_failure
from .placement_entry import (
    calibrate_entry_projection,
    capture_side_entry,
    entry_settings,
    guarded_entry_descent,
    move_vertical,
    require_clearance,
)
from .successful_positions import position_contract, position_memory_from_config
from .tracking_worker import (
    MotionTrackingSession,
    TrackingReanchorRequired,
    TrackingResult,
    TrackingShutdownError,
    on_tracking_thread,
    tracking_worker,
)


WRIST_PREVIEW_WINDOW = "D435 Wrist Camera"


def _create_run_camera(hooks, **settings):
    """Use the GUI's single camera owner or a standalone CLI pipeline."""
    factory = (
        WristCamera if hooks is None or hooks.camera_factory is None
        else hooks.camera_factory
    )
    return factory(**settings)


class _RunTerminal:
    """Keep a complete transcript while showing only Chinese run summaries."""

    _VISIBLE_PREFIXES = (
        "【阶段】",
        "【完成】",
        "【信息】",
        "【参数】",
        "【警告】",
        "【失败】",
        "【操作】",
    )

    def __init__(
        self,
        path: Path,
        verbose: bool = False,
        failure_recorder: FailureContextRecorder | None = None,
    ) -> None:
        self.terminal = sys.stdout
        self.path = Path(path)
        self.stream = self.path.open("w", encoding="utf-8", buffering=1)
        self.verbose = bool(verbose)
        self.failure_recorder = failure_recorder
        self.pending = ""

    def install(self) -> None:
        """Start intercepting Python stdout."""
        sys.stdout = self

    def write(self, value: str) -> int:
        """Write every byte to disk and selected complete lines to terminal."""
        text = str(value)
        self.stream.write(text)
        if self.verbose:
            self.terminal.write(text)
            return len(text)
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            rendered = line + "\n"
            if self.failure_recorder is not None:
                self.failure_recorder.record_log(line)
            if line.lstrip().startswith(self._VISIBLE_PREFIXES):
                self.terminal.write(rendered)
        return len(text)

    def flush(self) -> None:
        """Flush both transcript and physical terminal."""
        self.stream.flush()
        self.terminal.flush()

    def close(self) -> None:
        """Restore stdout and close the transcript without losing a tail."""
        if self.pending:
            self.stream.write(self.pending)
            if self.failure_recorder is not None:
                self.failure_recorder.record_log(self.pending)
            if self.verbose or self.pending.lstrip().startswith(
                self._VISIBLE_PREFIXES
            ):
                self.terminal.write(self.pending)
            self.pending = ""
        self.flush()
        if sys.stdout is self:
            sys.stdout = self.terminal
        self.stream.close()

    def __getattr__(self, name):
        return getattr(self.terminal, name)


def build_parser() -> argparse.ArgumentParser:
    """Build the interpolated grasp CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Lock a requested tube at the all-rack D435 observation pose, "
            "track it to the taught pregrasp, run low visual servo, then "
            "descend by the taught fixed geometry; --place-only instead "
            "starts from a manually loaded tube"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--box",
        type=int,
        choices=(1, 2),
        default=None,
        help="source rack; required unless --place-only is used",
    )
    parser.add_argument(
        "--slot",
        type=slot_name,
        default=None,
        help="source slot; required unless --place-only is used",
    )
    parser.add_argument("--results-root", default=None)
    parser.add_argument(
        "--auto-retry",
        action="store_true",
        help=(
            "after a safely recoverable grasp/placement failure, return the "
            "held tube to the recorded source grasp pose and let the GUI "
            "start another attempt"
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        metavar="N",
        help=(
            "maximum automatic retries requested by a caller; 0 means no "
            "limit (the GUI still stops on operator Esc)"
        ),
    )
    parser.add_argument(
        "--verbose-terminal",
        action="store_true",
        help=(
            "show the complete legacy diagnostic stream in the terminal; "
            "without this flag the terminal shows concise Chinese stages "
            "while the full stream is saved in the run directory"
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="show the current D435 frame with the locked target marker",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--observation-only",
        action="store_true",
        help="detect and display the requested semantic tube, then stop",
    )
    modes.add_argument(
        "--high-only",
        action="store_true",
        help="stop after identity-tracked motion to the high pose",
    )
    modes.add_argument(
        "--approach-servo-only",
        action="store_true",
        help=(
            "descend to the configured approach height, run low D435 "
            "alignment, then stop without final descent or gripping"
        ),
    )
    modes.add_argument(
        "--place-only",
        action="store_true",
        help=(
            "skip source detection and grasp; close around a tube manually "
            "positioned between the fingers, verify contact, then run the "
            "box-2 empty-slot check and complete placement flow"
        ),
    )
    parser.add_argument(
        "--high-descend-only-mm",
        type=float,
        default=None,
        metavar="MM",
        help=(
            "after reaching the theoretical high pose, descend vertically "
            "by MM while only tracking the locked target; stop without servo "
            "correction or gripping"
        ),
    )
    parser.add_argument(
        "--descend-servo-only-mm",
        type=float,
        default=None,
        metavar="MM",
        help=(
            "after reaching high, descend vertically by MM, set the gripper "
            "to the approach width, reacquire the locked tube/tool centers, "
            "run local D435 visual servo, then stop without gripping"
        ),
    )
    parser.add_argument(
        "--servo-z",
        type=float,
        default=None,
        metavar="M",
        help=(
            "override the low visual-servo TCP Z in metres; this takes "
            "precedence over teach-by-showing and the four-corner height"
        ),
    )
    parser.add_argument(
        "--servo-start-error-max-px",
        type=float,
        default=None,
        metavar="PX",
        help=(
            "override the approach visual-servo initial-error limit for "
            "this run only; intended for feasibility checks"
        ),
    )
    parser.add_argument(
        "--servo-max-steps",
        type=int,
        default=None,
        metavar="N",
        help=(
            "override the approach visual-servo step limit for this run "
            "only"
        ),
    )
    parser.add_argument(
        "--servo-tolerance-px",
        type=float,
        default=None,
        metavar="PX",
        help=(
            "override the final low visual-servo pixel tolerance; the same "
            "value is used for near-deadband verification"
        ),
    )
    parser.add_argument(
        "--servo-xy-step-mm",
        type=float,
        default=None,
        metavar="MM",
        help=(
            "override the maximum low visual-servo XY correction per step "
            "in millimetres"
        ),
    )
    parser.add_argument(
        "--speed-percent",
        type=int,
        default=None,
        metavar="PERCENT",
        help=(
            "V1 unified arm speed for observation, grasp travel/descent, "
            "visual servo, and placement; 1..30. The observation phase may "
            "also use --observation-speed-percent as a separate override; "
            "other phase-specific speed options cannot be combined"
        ),
    )
    parser.add_argument(
        "--servo-speed-percent",
        type=int,
        default=None,
        metavar="PERCENT",
        help=(
            "override only the low grasp visual-servo arm speed; range "
            "1..30; final verification still uses the full multi-frame gate"
        ),
    )
    parser.add_argument(
        "--pre-descent-gripper-width-mm",
        type=float,
        default=None,
        metavar="MM",
        help="gripper width after XY alignment, before verification and descent",
    )
    parser.add_argument(
        "--servo-gripper-width-mm",
        type=float,
        default=None,
        metavar="MM",
        help=(
            "override the gripper width used during low grasp visual servo, "
            "in millimetres"
        ),
    )
    parser.add_argument(
        "--observation-speed-percent",
        type=int,
        default=None,
        metavar="PERCENT",
        help=(
            "override only the startup motion to the all-rack observation "
            "pose; range 1..40; later tracking, servo, descent, and place "
            "motions retain their configured speeds"
        ),
    )
    parser.add_argument(
        "--grasp-travel-speed-percent",
        type=int,
        default=None,
        metavar="PERCENT",
        help=(
            "override the observation-to-grasp-high tracked travel speed; "
            "range 1..30; close-range servo and final descent retain their "
            "safe speeds"
        ),
    )
    parser.add_argument(
        "--grasp-approach-speed-percent",
        type=int,
        default=None,
        metavar="PERCENT",
        help=(
            "override only the tracked continuous descent from grasp high "
            "to low visual-servo height; range 1..30; final grasp descent "
            "keeps its configured speed"
        ),
    )
    parser.add_argument(
        "--tracking-method",
        choices=("optical-flow", "tapir"),
        default=None,
        help=(
            "select observation-to-grasp target tracking: optical-flow keeps "
            "the legacy rack-plane/LK tracker; tapir uses calibration-free "
            "causal BootsTAPIR and requires the optional CUDA environment"
        ),
    )
    parser.add_argument(
        "--tracking-model-path",
        default=None,
        metavar="PATH",
        help=(
            "override the causal BootsTAPIR checkpoint path; only valid with "
            "--tracking-method tapir"
        ),
    )
    parser.add_argument(
        "--tracking-min-fps",
        type=float,
        default=None,
        metavar="FPS",
        help=(
            "override the TAPIR startup real-time gate; the arm will not move "
            "if the measured CUDA inference rate is below this value"
        ),
    )
    parser.add_argument(
        "--grasp-descent-mm",
        type=float,
        default=16.0,
        metavar="MM",
        help=(
            "final vertical grasp descent after low visual alignment, in "
            "millimetres (default: 16); larger values move the gripper lower"
        ),
    )
    parser.add_argument(
        "--grasp-force-n",
        type=float,
        default=None,
        metavar="N",
        help=(
            "override only the grasp-closing effort limit for this run; "
            "range (0, 3]; opening and placement release keep the configured "
            "gripper force"
        ),
    )
    parser.add_argument(
        "--grasp-width-mm",
        type=float,
        default=None,
        metavar="MM",
        help=(
            "override the final grasp-closing width in millimetres for this "
            "run; this is independent of --servo-gripper-width-mm and must "
            "remain below the configured grasp contact-confirmation width"
        ),
    )
    parser.add_argument(
        "--place-box",
        type=int,
        choices=(1, 2),
        default=None,
        help=(
            "after a successful grasp, return to observation, verify the "
            "destination square is empty, then place into this taught rack"
        ),
    )
    parser.add_argument(
        "--place-slot",
        type=slot_name,
        default=None,
        help="destination slot used with --place-box",
    )
    parser.add_argument(
        "--place-descent-mm",
        type=float,
        default=None,
        metavar="MM",
        help=(
            "override the destination rack fixed placement descent in "
            "millimetres"
        ),
    )
    parser.add_argument(
        "--place-release-z",
        type=float,
        default=None,
        metavar="M",
        help=(
            "set the final placement release TCP Z in metres; must be below "
            "the approach Z and cannot be combined with --place-descent-mm"
        ),
    )
    parser.add_argument(
        "--place-high-z",
        type=float,
        default=None,
        metavar="M",
        help=(
            "override the high placement transit TCP Z in metres; the arm "
            "reaches this high pose and placement orientation before "
            "descending; also applies with --no-place-servo"
        ),
    )
    parser.add_argument(
        "--place-approach-z",
        type=float,
        default=None,
        metavar="M",
        help=(
            "override the placement approach TCP Z in metres; the final "
            "release Z remains this approach Z minus the placement descent"
        ),
    )
    parser.add_argument(
        "--servo-z-box-2",
        type=float,
        default=None,
        metavar="M",
        help=(
            "override the box-2 close-view placement visual-servo TCP Z "
            "in metres"
        ),
    )
    parser.add_argument(
        "--side-place-servo-z",
        type=float,
        default=None,
        metavar="M",
        help=(
            "TCP Z in metres for D415/D435 split-axis placement alignment; "
            "requires --side-place-servo and must stay above approach Z"
        ),
    )
    parser.add_argument(
        "--d415-grid-mode",
        choices=("fixed", "dynamic"), default=None,
        help="D415 placement dividers: saved empty-rack reference or live detection",
    )
    parser.add_argument(
        "--side-place-tolerance-px",
        type=float,
        default=None,
        metavar="PX",
        help=(
            "legacy option; continuous placement always uses D415 1.5 px; "
            "requires --side-place-servo"
        ),
    )
    parser.add_argument(
        "--side-place-xy-tolerance-mm",
        type=float,
        default=None,
        metavar="MM",
        help="legacy XY arrival option (ignored by continuous placement)",
    )
    parser.add_argument(
        "--side-place-z-tolerance-mm",
        type=float,
        default=None,
        metavar="MM",
        help="legacy Z following option (ignored by continuous placement)",
    )
    parser.add_argument(
        "--place-entry-projection",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "enable/disable the placement-entry height module (upward probe "
            "and guarded segmented descent); requires --side-place-servo; "
            "default from side_camera.servo.entry_projection.enabled"
        ),
    )
    parser.add_argument(
        "--place-speed-percent",
        type=int,
        default=None,
        metavar="PERCENT",
        help=(
            "override arm speed for placement transit, descent, and release; "
            "range 1..30; use --place-servo-speed-percent for axis correction; "
            "the all-rack observation move has its own "
            "--observation-speed-percent"
        ),
    )
    parser.add_argument(
        "--place-servo-speed-percent",
        type=int,
        default=None,
        metavar="PERCENT",
        help=(
            "override only the D415/D435 placement visual-servo speed; "
            "range 1..30; transit and release keep --place-speed-percent"
        ),
    )
    parser.add_argument(
        "--place-servo-only",
        action="store_true",
        help=(
            "complete the selected box-2 placement visual alignment, then "
            "stop at the aligned pose while continuing to hold the tube"
        ),
    )
    parser.add_argument(
        "--fake", action="store_true",
        help=(
            "best-effort placement: always try D415 then D435; use servo XY "
            "only if both succeed, otherwise use the saved destination joint target"
        ),
    )
    placement_modes = parser.add_mutually_exclusive_group()
    placement_modes.add_argument(
        "--side-place-servo",
        action="store_true",
        help=(
            "replace the D435 two-axis placement servo with split-axis "
            "alignment: D415 corrects A-K and D435 corrects 1-10; requires "
            "side-camera grid calibration"
        ),
    )
    placement_modes.add_argument(
        "--no-place-servo",
        action="store_true",
        help=(
            "disable box-2 close-view placement visual servo; use only the "
            "taught/interpolated destination pose before the normal descent "
            "and release"
        ),
    )
    add_placement_perception_arguments(parser)
    return parser


def _apply_servo_cli_overrides(config: dict, arguments) -> None:
    """Apply per-run visual-servo tuning without changing the YAML file."""
    if arguments.servo_start_error_max_px is not None:
        config["start_error_max_px"] = float(
            arguments.servo_start_error_max_px
        )
        print(
            "【参数】低位伺服初始误差上限：%.1f px"
            % config["start_error_max_px"],
            flush=True,
        )
    if arguments.servo_max_steps is not None:
        config["maximum_steps"] = int(arguments.servo_max_steps)
        print(
            "【参数】低位伺服最大步数：%d"
            % config["maximum_steps"],
            flush=True,
        )
    if arguments.servo_tolerance_px is not None:
        tolerance = float(arguments.servo_tolerance_px)
        config["alignment_tolerance_px"] = tolerance
        config["deadband_visual_tolerance_px"] = tolerance
        print(
            "【参数】视觉伺服收敛阈值：%.2f px" % tolerance,
            flush=True,
        )
    if arguments.servo_xy_step_mm is not None:
        maximum_step = 0.001 * float(arguments.servo_xy_step_mm)
        config["maximum_step_m"] = maximum_step
        config["minimum_effective_xy_step_m"] = min(
            float(config.get("minimum_effective_xy_step_m", maximum_step)),
            maximum_step,
        )
        print(
            "【参数】视觉伺服单步 XY 上限：%.2f mm"
            % float(arguments.servo_xy_step_mm),
            flush=True,
        )
    if arguments.servo_speed_percent is not None:
        config["motion_speed_percent"] = int(
            arguments.servo_speed_percent
        )
        print(
            "【参数】低位视觉伺服速度：%d%%"
            % config["motion_speed_percent"],
            flush=True,
        )


def _apply_v2_low_view_overrides(
    local_config: dict,
    grasp_config: Mapping[str, object],
) -> None:
    """Pass V2 low-view capture shortcuts into the local-servo profile.

    V2 stores its private fast-path switches at ``grasp`` level so the
    legacy YAML remains unchanged.  The local servo receives a merged
    ``local_servo``/``approach_servo`` dictionary, so copy only the private
    switches that the motion loop reads there.  V1 configs without these keys
    keep their historical capture behavior.
    """
    for key in (
        "_v2_flow_capture_frames",
        "_v2_adaptive_fast_redetect",
        "_v2_reuse_initial_identity_for_stability",
    ):
        if key in grasp_config:
            local_config[key] = grasp_config[key]


def _placement_targets(
    config,
    box_id: int,
    slot: str,
    descent_override_mm: float | None = None,
    high_z_override_m: float | None = None,
    approach_z_override_m: float | None = None,
    release_z_override_m: float | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return taught transit, approach and release poses for one destination."""
    teaching_config = config["rack_teaching"]
    boxes = teaching_config.get("boxes") or {}
    box_teaching = boxes.get(str(box_id))
    if not isinstance(box_teaching, dict):
        raise RuntimeError(
            f"place box {box_id} has no four-corner teaching; teach box "
            f"{box_id} before using --place-box"
        )
    approach = interpolate_pregrasp_pose(
        box_teaching,
        slot,
        float(teaching_config["orientation_tolerance_rad"]),
    )
    offset = _teach_xy_registration_offset(
        config,
        box_id,
        box_teaching,
        float(teaching_config["orientation_tolerance_rad"]),
    )
    if offset is not None:
        approach[:2] += offset
    taught_rpy = _teach_servo_rpy(config, box_id)
    if taught_rpy is not None:
        approach[3:] = taught_rpy
    fixed_place_rpy = config["grasp"].get("place_fixed_rpy_rad")
    if fixed_place_rpy is not None:
        fixed_place_rpy = np.asarray(fixed_place_rpy, dtype=np.float64)
        if fixed_place_rpy.shape != (3,) or not np.isfinite(
            fixed_place_rpy
        ).all():
            raise RuntimeError("grasp.place_fixed_rpy_rad must contain 3 numbers")
        approach[3:] = fixed_place_rpy
    if approach_z_override_m is not None:
        approach_z = float(approach_z_override_m)
        if not 0.05 < approach_z < 0.6:
            raise RuntimeError(
                "--place-approach-z must be between 0.05 and 0.6 m"
            )
        approach[2] = approach_z
    if release_z_override_m is not None and descent_override_mm is not None:
        raise RuntimeError(
            "--place-release-z cannot be combined with --place-descent-mm"
        )
    if release_z_override_m is not None:
        release_z = float(release_z_override_m)
        if not np.isfinite(release_z) or not 0.05 < release_z < 0.6:
            raise RuntimeError("--place-release-z must be between 0.05 and 0.6 m")
        descent_m = float(approach[2]) - release_z
    elif descent_override_mm is None:
        descent_value = box_teaching.get("fixed_descent_m")
        if descent_value is None:
            raise RuntimeError(
                f"place box {box_id} fixed placement height is missing"
            )
        descent_m = float(descent_value)
    else:
        descent_m = 0.001 * float(descent_override_mm)
    if not 0.0 < descent_m <= 0.070:
        raise RuntimeError(
            "placement descent must be between 0 and 70 mm; release Z must "
            "be below approach Z"
        )
    transit = approach.copy()
    transit[2] += float(config["grasp"].get("place_transit_above_m", 0.03))
    if high_z_override_m is not None:
        high_z = float(high_z_override_m)
        if not float(approach[2]) < high_z < 0.6:
            raise RuntimeError(
                "--place-high-z must be above the placement approach Z and "
                "below 0.6 m: "
                f"approach={approach[2]:.6f} m high={high_z:.6f} m"
            )
        transit[2] = high_z
    release = approach.copy()
    release[2] -= descent_m
    return box_teaching, transit, approach, release, descent_m


def _resolve_place_speed_percent(arguments, grasp_config) -> int:
    """Choose a bounded speed for the placement motion sequence."""
    speed = int(
        arguments.place_speed_percent
        if arguments.place_speed_percent is not None
        else grasp_config.get("place_motion_speed_percent", 5)
    )
    if not 1 <= speed <= 30:
        raise RuntimeError("--place-speed-percent must be between 1 and 30")
    return speed


def _resolve_place_servo_speed_percent(
    arguments, grasp_config, place_speed: int
) -> int:
    """Choose the arm speed used only while correcting placement axes."""
    configured = grasp_config.get(
        "place_servo_motion_speed_percent", place_speed
    )
    speed = int(
        arguments.place_servo_speed_percent
        if arguments.place_servo_speed_percent is not None
        else configured
    )
    if not 1 <= speed <= 30:
        raise RuntimeError("--place-servo-speed-percent must be between 1 and 30")
    return speed


def _apply_unified_speed(arguments, config) -> None:
    """Apply the unified speed while allowing an observation-only override.

    The GUI intentionally runs the initial rack survey at 40 percent while
    keeping grasp/place phases at the requested unified speed (usually 30
    percent).  Observation speed is therefore the one phase-specific
    override that is allowed alongside ``--speed-percent``; all other phase
    overrides remain mutually exclusive with the unified option.
    """
    if arguments.speed_percent is None:
        return
    speed = int(arguments.speed_percent)
    if not 1 <= speed <= 30:
        raise RuntimeError("--speed-percent must be between 1 and 30")
    conflicting = [
        name for name in (
            "grasp_travel_speed_percent",
            "grasp_approach_speed_percent",
            "servo_speed_percent",
            "place_speed_percent",
        ) if getattr(arguments, name, None) is not None
    ]
    if conflicting:
        raise RuntimeError(
            "--speed-percent cannot be combined with phase-specific speed "
            "options: " + ", ".join("--" + name.replace("_", "-")
                                   for name in conflicting)
        )
    config["arm"]["speed_percent"] = speed
    config["grasp"]["live_motion_speed_percent"] = speed
    config["grasp"]["place_motion_speed_percent"] = speed
    config["grasp"]["place_servo_motion_speed_percent"] = speed
    config["grasp"]["target_follow"]["continuous_descent_speed_percent"] = speed
    config["grasp"]["approach_servo"]["motion_speed_percent"] = speed
    config["servo"]["motion_speed_percent"] = speed


def _apply_side_place_motion_overrides(arguments, config) -> None:
    """Accept historical XY/Z CLI flags without adding arrival gates."""
    settings = (
        ("side_place_xy_tolerance_mm", "correction_motion_position_tolerance_m"),
        ("side_place_z_tolerance_mm", "correction_motion_z_tolerance_m"),
    )
    values = {}
    for name, key in settings:
        override = getattr(arguments, name, None)
        if override is None:
            continue
        flag = "--" + name.replace("_", "-")
        if not arguments.side_place_servo:
            raise RuntimeError(f"{flag} requires --side-place-servo")
        if not np.isfinite(override) or not 0.0 < override <= 0.6:
            raise RuntimeError(f"{flag} must be in (0, 0.6] mm")
        values[key] = float(override) / 1000.0
    if not values:
        return
    print(
        "【参数】旧 XY/Z 到位容差参数仅保留命令行兼容；连续放置纠偏使用像素误差。",
        flush=True,
    )


def _apply_place_entry_projection_override(arguments, config) -> None:
    """Select the complete height module without changing the YAML file."""
    override = getattr(arguments, "place_entry_projection", None)
    if override is None:
        return
    if not arguments.side_place_servo:
        raise RuntimeError(
            "--[no-]place-entry-projection requires --side-place-servo"
        )
    side = config.get("side_camera")
    if not isinstance(side, dict) or not isinstance(side.get("servo"), dict):
        raise RuntimeError(
            "--[no-]place-entry-projection requires side_camera.servo in the config"
        )
    servo = side["servo"]
    servo.setdefault("entry_projection", {})["enabled"] = bool(override)
    for key in (
        "_entry_projection", "_entry_slot_lines", "_entry_tube_center_x",
        "_entry_axis_tolerances_px", "_entry_descent_verified",
        "_entry_reference", "_entry_geometry_context",
    ):
        servo.pop(key, None)
    print(
        "【参数】放置入口高度模块："
        + ("开启；执行向上探测及分段下降检查。" if override
           else "关闭；使用常规分轴对中和下降释放。"),
        flush=True,
    )


def _apply_d415_grid_mode_override(arguments, config) -> None:
    """Resolve divider mode and validate its camera contract before motion."""
    from .fixed_side_grid import prepare_fixed_grid

    mode = getattr(arguments, "d415_grid_mode", None)
    if mode is not None:
        config["side_camera"]["servo"]["grid_line_mode"] = mode
    if arguments.side_place_servo:
        prepare_fixed_grid(config, getattr(arguments, "place_box", None))
        selected = config["side_camera"]["servo"].get("grid_line_mode", "dynamic")
        print("【参数】D415 分割线：" + (
            "固定空架分割。" if selected == "fixed" else "动态识别。"
        ), flush=True)


def _resolve_side_place_tolerance_px(arguments, config) -> float | None:
    """Validate the D415 A-K pixel tolerance before moving the arm."""
    override = arguments.side_place_tolerance_px
    if override is not None and not arguments.side_place_servo:
        raise RuntimeError(
            "--side-place-tolerance-px requires --side-place-servo"
        )
    if not arguments.side_place_servo:
        return None
    servo = (config.get("side_camera") or {}).get("servo") or {}
    tolerance = float(
        servo.get("tolerance_px", ROW_TOLERANCE_PX) if override is None else override
    )
    if not np.isfinite(tolerance) or not 0.0 < tolerance <= 10.0:
        raise RuntimeError(
            "--side-place-tolerance-px must be in (0, 10] px"
        )
    if tolerance != ROW_TOLERANCE_PX:
        print(f"【参数】D415 放置容差统一为 {ROW_TOLERANCE_PX:g} px。", flush=True)
    return ROW_TOLERANCE_PX


def _apply_side_place_servo_height(placement, arguments, grasp_config=None) -> float:
    """Set the split-axis alignment Z before solving transit IK."""
    if grasp_config is not None:
        grasp_config["_position_side_place_servo"] = bool(arguments.side_place_servo)
    configured = (grasp_config or {}).get("side_place_servo_z_m")
    if arguments.side_place_servo_z is None and (
        configured is None or arguments.place_high_z is not None
    ):
        if grasp_config is not None:
            grasp_config["_position_servo_z_m"] = float(placement[1][2])
        return float(placement[1][2])
    if not arguments.side_place_servo:
        raise RuntimeError(
            "--side-place-servo-z requires --side-place-servo"
        )
    if arguments.place_high_z is not None:
        raise RuntimeError(
            "--side-place-servo-z cannot be combined with --place-high-z"
        )
    height = float(configured if arguments.side_place_servo_z is None
                   else arguments.side_place_servo_z)
    approach_z = float(placement[2][2])
    if not np.isfinite(height) or not approach_z + 0.005 < height < 0.6:
        raise RuntimeError(
            "--side-place-servo-z must be at least 5 mm above the "
            f"approach Z ({approach_z:.6f} m) and below 0.6 m"
        )
    placement[1][2] = height
    if grasp_config is not None:
        grasp_config["_position_servo_z_m"] = height
    return height


def _resolve_grasp_descent_m(
    configured_descent_m,
    override_descent_mm: float | None,
    *,
    required: bool,
) -> float | None:
    """Resolve final grasp descent while allowing non-grasp test modes."""
    if override_descent_mm is not None:
        value = 0.001 * float(override_descent_mm)
    elif configured_descent_m is not None:
        value = float(configured_descent_m)
    elif not required:
        return None
    else:
        raise RuntimeError("fixed grasp height is missing")
    if not 0.0 < value <= 0.070:
        raise RuntimeError("fixed grasp descent must be in (0, 70] mm")
    return value


def _resolve_servo_gripper_width_m(
    configured_width_m,
    override_width_mm: float | None,
) -> float:
    """Resolve the gripper width held throughout low grasp visual servo."""
    value = (
        float(configured_width_m)
        if override_width_mm is None
        else 0.001 * float(override_width_mm)
    )
    if not 0.0 < value <= 0.070:
        raise RuntimeError("servo gripper width must be in (0, 70] mm")
    return value


def _resolve_grasp_contact_parameters(
    configured_width_m,
    override_width_mm: float | None,
    configured_contact_minimum_m: float,
) -> tuple[float, float]:
    """Resolve final width while preserving the calibrated contact margin."""
    configured_width = float(configured_width_m)
    configured_contact_minimum = float(configured_contact_minimum_m)
    contact_margin = configured_contact_minimum - configured_width
    if contact_margin <= 0.0:
        raise RuntimeError(
            "configured contact-confirmation minimum must exceed the final "
            "grasp width"
        )
    value = (
        configured_width
        if override_width_mm is None
        else 0.001 * float(override_width_mm)
    )
    if not 0.0 < value <= 0.070:
        raise RuntimeError("grasp width must be in (0, 70] mm")
    effective_contact_minimum = value + contact_margin
    if effective_contact_minimum > 0.070:
        raise RuntimeError(
            "grasp width plus the configured contact margin exceeds 70 mm"
        )
    return value, effective_contact_minimum


def _post_grasp_high_target(
    grasp_tcp,
    theoretical_high_z_m: float,
    minimum_lift_m: float,
) -> np.ndarray:
    """Return a vertical retract target at least as high as the grasp high pose."""
    target = np.asarray(grasp_tcp, dtype=np.float64).copy()
    if target.shape != (6,) or not np.isfinite(target).all():
        raise ValueError("grasp TCP pose must contain six finite values")
    target[2] = max(
        float(theoretical_high_z_m),
        float(target[2]) + float(minimum_lift_m),
    )
    if not np.isfinite(target[2]) or target[2] <= float(grasp_tcp[2]):
        raise RuntimeError("post-grasp high target must be above the grasp pose")
    return target


def _new_run_directory(root: str | Path) -> Path:
    return new_run_directory(root)


def _new_failure_context_recorder(
    run_directory: Path,
    config: dict,
) -> FailureContextRecorder:
    """Create the bounded pre-failure recorder for one run."""
    diagnostics = config.get("diagnostics") or {}
    window_s = diagnostics.get(
        "failure_context_seconds",
        config.get("failure_context_seconds", DEFAULT_FAILURE_CONTEXT_SECONDS),
    )
    return FailureContextRecorder(run_directory, float(window_s))


def _failure_status_callback(recorder, hooks):
    """Record hardware status while preserving the GUI status callback."""
    def callback(status):
        recorder.record_status(status)
        if hooks is not None:
            hooks.on_status(status)

    return callback


def _save_failure_context(
    recorder: FailureContextRecorder,
    error: Exception,
    result: dict,
    extra: dict | None = None,
    failure_monotonic_s: float | None = None,
) -> dict:
    """Persist diagnostics without masking the original run failure."""
    try:
        details = dict(extra or {})
        details.setdefault("exception_type", type(error).__name__)
        details.setdefault("traceback", traceback.format_exc())
        metadata = recorder.save_failure(
            str(error),
            result,
            extra=details,
            failure_monotonic_s=failure_monotonic_s,
        )
        print(
            "【信息】失败前诊断已保存：%s"
            % metadata.get("manifest", "failure_context"),
            flush=True,
        )
        return metadata
    except Exception as diagnostic_error:
        print(
            "【警告】失败前诊断保存失败：%s" % diagnostic_error,
            flush=True,
        )
        return {
            "directory": "failure_context",
            "save_error": str(diagnostic_error),
        }


def _failure_hardware_snapshot(hardware) -> dict:
    """Return best-effort joint/TCP feedback without commanding motion."""
    try:
        snapshot = hardware.snapshot()
        return {
            "joint_rad": np.asarray(snapshot.joint_rad).tolist(),
            "tcp_pose": np.asarray(snapshot.tcp_pose).tolist(),
        }
    except Exception as error:
        return {"error": str(error)}


def _write_recovery_state(run_directory: Path, state: dict) -> None:
    """Persist the latest recovery pose/state without masking a run failure."""
    try:
        path = run_directory / "recovery_state.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(state, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except Exception as error:
        print("【警告】恢复状态保存失败：%s" % error, flush=True)


def _perform_failure_recovery(
    *,
    enabled: bool,
    hardware,
    arm_config: Mapping[str, object],
    gripper_config: Mapping[str, object],
    inventory_state: InventoryState,
    recovery_state: dict,
    run_directory: Path,
) -> dict:
    """Safely reseat a confirmed held tube and return to observation.

    Recovery is deliberately narrow. A confirmed tube is opened only after
    the TCP has risen to the independent source recovery clearance, transferred
    horizontally above the source slot, and descended vertically to the
    recorded source release height while keeping the recorded vertical
    grasp orientation. A failure after a release command, an uncertain
    gripper state, or a missing vertical replay pose is never retried
    automatically. Recognition failures before grasping may return to the
    survey pose without touching the gripper.
    """
    outcome = {
        "enabled": bool(enabled),
        "attempted": False,
        "succeeded": False,
        "retry_eligible": False,
        "action": "none",
        "reason": None,
    }
    recovery_state["recovery_attempted"] = False
    recovery_state["recovery_succeeded"] = False
    recovery_state["retry_eligible"] = False
    if not enabled:
        outcome["reason"] = "auto-retry is disabled"
        recovery_state["recovery_reason"] = outcome["reason"]
        _write_recovery_state(run_directory, recovery_state)
        return outcome

    placement_fault = getattr(hardware, "_placement_fault", None)
    if placement_fault is not None:
        outcome["reason"] = f"placement stop is latched; automatic retry refused: {placement_fault}"
        recovery_state["recovery_reason"] = outcome["reason"]
        _write_recovery_state(run_directory, recovery_state)
        return outcome

    current_inventory_state = str(inventory_state.state)
    if (
        recovery_state.get("release_command_started")
        or recovery_state.get("recovery_release_command_started")
        or current_inventory_state in {"RELEASED_UNVERIFIED", "PLACED_VERIFIED"}
    ):
        outcome["reason"] = "release state is uncertain; automatic retry refused"
        recovery_state["recovery_reason"] = outcome["reason"]
        _write_recovery_state(run_directory, recovery_state)
        return outcome

    survey_joints = recovery_state.get("observation_joint_rad")
    grasp_joints = recovery_state.get("grasp_joint_rad")
    grasp_high_joints = recovery_state.get("grasp_high_joint_rad")
    contact_confirmed = bool(
        current_inventory_state == "IN_GRIPPER"
        or recovery_state.get("contact_confirmed")
    )
    grasp_started = bool(recovery_state.get("grasp_attempt_started"))
    if contact_confirmed and not grasp_joints:
        outcome["reason"] = "held tube was confirmed but grasp joint pose was not recorded"
        recovery_state["recovery_reason"] = outcome["reason"]
        _write_recovery_state(run_directory, recovery_state)
        return outcome
    if not contact_confirmed and grasp_started:
        outcome["reason"] = "grasp contact is uncertain; automatic gripper release refused"
        recovery_state["recovery_reason"] = outcome["reason"]
        _write_recovery_state(run_directory, recovery_state)
        return outcome
    if not survey_joints:
        outcome["reason"] = "observation joint pose was not recorded"
        recovery_state["recovery_reason"] = outcome["reason"]
        _write_recovery_state(run_directory, recovery_state)
        return outcome

    tolerance = float(arm_config["joint_tolerance_rad"])
    timeout = float(arm_config["joint_timeout_s"])
    outcome["attempted"] = True
    recovery_state["recovery_attempted"] = True
    try:
        # Fresh hardware status and advancing feedback are required before
        # the first recovery command and throughout reseating/retreat.
        factory = getattr(hardware, "placement_servo_guard", None)
        context = factory() if callable(factory) else nullcontext()
        with context:
            if contact_confirmed:
                source_recovery_z = recovery_state.get(
                    "source_recovery_clearance_z_m",
                    recovery_state.get("source_recovery_servo_z_m"),
                )
                source_release_z = recovery_state.get(
                    "source_recovery_release_z_m"
                )
                grasp_tcp_value = recovery_state.get("grasp_tcp_pose")
                if (
                    source_recovery_z is None
                    or source_release_z is None
                    or grasp_tcp_value is None
                    or not callable(getattr(hardware, "move_to_tcp_target", None))
                ):
                    outcome["reason"] = (
                        "vertical source recovery pose is unavailable; "
                        "automatic retry refused"
                    )
                    recovery_state["recovery_reason"] = outcome["reason"]
                    _write_recovery_state(run_directory, recovery_state)
                    return outcome
                source_grasp_tcp = np.asarray(
                    grasp_tcp_value, dtype=np.float64
                )
                try:
                    source_recovery_z = float(source_recovery_z)
                    source_release_z = float(source_release_z)
                    if (
                        source_grasp_tcp.shape != (6,)
                        or not np.isfinite(source_grasp_tcp).all()
                        or not np.isfinite(source_recovery_z)
                        or not np.isfinite(source_release_z)
                        or not 0.229 <= source_recovery_z < 0.6
                        or not 0.05 < source_release_z < 0.6
                        or source_release_z >= source_recovery_z - 0.005
                    ):
                        raise RuntimeError(
                            "recorded source recovery/release heights are not a "
                            "safe vertical descent"
                        )
                    emit_stage("安全放回源槽：到释放高度后开夹")
                    print(
                        "【自动恢复】先回到源槽安全平面 Z=%.6f m，再水平到源槽，"
                        "保持竖直姿态下降到释放高度 Z=%.6f m 后开夹。"
                        % (source_recovery_z, source_release_z),
                        flush=True,
                    )
                    current_tcp = np.asarray(
                        hardware.snapshot().tcp_pose, dtype=np.float64
                    )
                    if (current_tcp.shape != (6,) or not np.isfinite(current_tcp).all()
                            or not 0.05 < current_tcp[2] < 0.6):
                        raise RuntimeError(
                            "current TCP feedback is unavailable for vertical "
                            "source recovery"
                        )

                    motion_tolerance = float(
                        arm_config.get("motion_position_tolerance_m", 0.001)
                    )
                    motion_timeout = float(
                        arm_config.get("motion_timeout_s", timeout)
                    )
                    stable_delta = float(
                        arm_config.get("motion_stable_delta_m", 0.00015)
                    )
                    orientation_tolerance = float(
                        arm_config.get("motion_orientation_tolerance_rad", 0.02)
                    )
                    completion_fraction = float(
                        arm_config.get("motion_completion_fraction", 0.65)
                    )

                    def move_tcp(target, label):
                        hardware.move_to_tcp_target(
                            np.asarray(target, dtype=np.float64),
                            motion_tolerance,
                            motion_timeout,
                            stable_delta_m=stable_delta,
                            orientation_tolerance_rad=orientation_tolerance,
                            completion_fraction=completion_fraction,
                            label=label,
                            linear=True,
                        )

                    # Rise vertically before any horizontal return. If already
                    # above clearance, retain that height throughout transport.
                    source_recovery_z = max(source_recovery_z, float(current_tcp[2]))
                    safe_plane_tcp = current_tcp.copy()
                    safe_plane_tcp[2] = source_recovery_z
                    if abs(current_tcp[2] - source_recovery_z) > motion_tolerance:
                        move_tcp(
                            safe_plane_tcp,
                            "auto-recovery vertical lift to source clearance",
                        )

                    source_servo_tcp = source_grasp_tcp.copy()
                    source_servo_tcp[2] = source_recovery_z
                    source_release_tcp = source_grasp_tcp.copy()
                    source_release_tcp[2] = source_release_z
                    recovery_state["source_recovery_servo_tcp_pose"] = (
                        source_servo_tcp.tolist()
                    )
                    recovery_state["source_recovery_release_tcp_pose"] = (
                        source_release_tcp.tolist()
                    )
                    recovery_state["source_recovery_path"] = (
                        "clearance_height_to_release_height_vertical_descent"
                    )
                    recovery_state["source_recovery_transport_z_m"] = source_recovery_z
                    _write_recovery_state(run_directory, recovery_state)
                    move_tcp(
                        source_servo_tcp,
                        "auto-recovery horizontal transfer above source slot",
                    )
                    move_tcp(
                        source_release_tcp,
                        "auto-recovery vertical descent to source release height",
                    )
                    # Persist before sending even the first recovery open
                    # command: a partial release can never trigger a second
                    # reseating attempt or GUI retry.
                    recovery_open_m = float(
                        gripper_config.get("source_recovery_open_m", 0.013)
                    )
                    if (not np.isfinite(recovery_open_m)
                            or not 0 < recovery_open_m <= 0.013):
                        raise ValueError(
                            "source recovery gripper opening must be at most 13 mm"
                        )
                    recovery_state["recovery_release_command_started"] = True
                    recovery_state["source_recovery_open_m"] = recovery_open_m
                    _write_recovery_state(run_directory, recovery_state)
                    print(
                        "【自动恢复】源槽释放开度 %.1f mm。"
                        % (recovery_open_m * 1000), flush=True,
                    )
                    hardware.move_gripper(
                        recovery_open_m,
                        float(gripper_config["force_n"]),
                        min(float(gripper_config["open_tolerance_m"]), 0.001),
                    )
                    outcome["action"] = "reseat_source_tube_from_servo_height"
                    move_tcp(
                        source_servo_tcp,
                        "auto-recovery vertical retreat from source slot",
                    )
                    recovery_state["source_recovery_path"] = (
                        "clearance_height_to_release_height_vertical_descent_completed"
                    )
                    source_high_value = recovery_state.get("grasp_high_tcp_pose")
                    if source_high_value is not None:
                        source_high_tcp = np.asarray(
                            source_high_value, dtype=np.float64
                        )
                        if (
                            source_high_tcp.shape == (6,)
                            and np.isfinite(source_high_tcp).all()
                        ):
                            source_high_tcp[:2] = source_servo_tcp[:2]
                            source_high_tcp[3:] = source_servo_tcp[3:]
                            source_high_tcp[2] = max(
                                float(source_high_tcp[2]), source_recovery_z
                            )
                            if source_high_tcp[2] > source_recovery_z + motion_tolerance:
                                move_tcp(
                                    source_high_tcp,
                                    "auto-recovery vertical retreat to source high pose",
                                )
                    retreat_joints = grasp_high_joints or survey_joints
                    if not np.allclose(
                        np.asarray(retreat_joints, dtype=np.float64),
                        np.asarray(survey_joints, dtype=np.float64),
                        atol=tolerance,
                        rtol=0.0,
                    ):
                        hardware.move_to_joint_target(
                            np.asarray(retreat_joints, dtype=np.float64),
                            tolerance,
                            timeout,
                            label="auto-recovery retreat from source high pose",
                        )
                    hardware.move_to_joint_target(
                        np.asarray(survey_joints, dtype=np.float64),
                        tolerance,
                        timeout,
                        label="auto-recovery return to observation pose",
                    )
                    inventory_state.record(
                        "UNKNOWN",
                        "auto-recovery-released-tube-at-source-from-servo-height",
                        {
                            "grasp_tcp_pose": source_grasp_tcp.tolist(),
                            "source_recovery_servo_z_m": source_recovery_z,
                            "source_recovery_release_z_m": source_release_z,
                        },
                    )
                except (TypeError, ValueError):
                    outcome["reason"] = (
                        "vertical source recovery pose is invalid; "
                        "automatic retry refused"
                    )
                    recovery_state["recovery_reason"] = outcome["reason"]
                    _write_recovery_state(run_directory, recovery_state)
                    return outcome
            else:
                outcome["action"] = "return_observation_without_release"
                hardware.move_to_joint_target(
                    np.asarray(survey_joints, dtype=np.float64),
                    tolerance,
                    timeout,
                    label="auto-recovery return to observation pose",
                )
        outcome["succeeded"] = True
        outcome["retry_eligible"] = True
        outcome["reason"] = "safe recovery completed"
        recovery_state["recovery_succeeded"] = True
        recovery_state["retry_eligible"] = True
        recovery_state["recovery_reason"] = outcome["reason"]
        print("【自动恢复】已回到观察位，允许开始下一次尝试。", flush=True)
    except Exception as error:
        outcome["reason"] = str(error)
        recovery_state["recovery_reason"] = str(error)
        print("【警告】自动恢复失败，停止重试：%s" % error, flush=True)
    _write_recovery_state(run_directory, recovery_state)
    return outcome


def _capture_stable(camera: WristCamera, count: int = 3):
    return median_observation(camera.capture_sequence(max(3, int(count))))


def _capture_grid_batch(camera, count, config):
    """Capture one bounded fresh batch; keep raw edges for grid fusion."""
    temporal_enabled = (
        config.get("yellow_grid_temporal_enabled", False)
        or config.get("source_boundary_temporal_enabled", False)
    )
    if not temporal_enabled:
        return _capture_stable(camera, count), config
    size = int(config.get(
        "source_boundary_temporal_frames",
        config.get("yellow_grid_temporal_frames", 7),
    ))
    if not 5 <= size <= 7:
        raise ValueError("yellow_grid_temporal_frames must be 5..7")
    frames = camera.capture_sequence(size)
    stamps = [float(frame.timestamp) for frame in frames]
    if len(frames) != size or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise RuntimeError("yellow grid fusion requires distinct fresh frames")
    batch_config = dict(config)
    if config.get("yellow_grid_temporal_enabled", False):
        batch_config["_yellow_grid_frames"] = [f.color for f in frames]
    if config.get("source_boundary_temporal_enabled", False):
        batch_config["_source_boundary_frames"] = [f.color for f in frames]
    return median_observation(frames), batch_config


def _observation_occupancy_signature(scene: SceneObservation) -> tuple:
    """Return a deterministic occupancy-only signature for one scene."""
    return tuple(
        (
            int(box_id),
            tuple(
                sorted(
                    name
                    for name, slot in grid.slots.items()
                    if slot.occupied
                )
            ),
        )
        for box_id, grid in sorted(scene.grids.items())
    )


def _aggregate_observation_scenes(
    successful: list[tuple[object, SceneObservation, tuple]],
    minimum_votes: int,
    minimum_evidence_margin: float = 0.12,
) -> tuple[object, SceneObservation, tuple, int]:
    """Fuse small per-slot detector jitter using votes and red-ring evidence.

    The rack registration can move by a fraction of a cell between median
    frames.  Requiring one whole-scene signature to repeat therefore rejects
    otherwise valid scans when only a boundary slot changes classification.
    Tied two-frame slots are resolved only when their color evidence has a
    clear margin; weak ties remain an explicit failure.  The helper keeps the
    geometry from the most representative frame and changes only each slot's
    occupied bit according to the observations.
    """
    if len(successful) < 2:
        raise ValueError("at least two successful scenes are required")
    scenes = [item[1] for item in successful]
    if not all(isinstance(scene, SceneObservation) for scene in scenes):
        raise TypeError("per-slot aggregation requires SceneObservation values")

    # Use the first scene as the structural key.  Every successful detector
    # result is expected to contain the same registered 10x10 slot lattice.
    reference = scenes[0]
    votes: dict[tuple[int, str], list[bool]] = {}
    for box_id, grid in reference.grids.items():
        for name in grid.slots:
            values = []
            for scene in scenes:
                observed_grid = scene.grids.get(box_id)
                observed_slot = (
                    observed_grid.slots.get(name)
                    if observed_grid is not None
                    else None
                )
                if observed_slot is not None:
                    values.append(bool(observed_slot.occupied))
            if values:
                votes[(int(box_id), name)] = values

    required_votes = max(int(minimum_votes), len(scenes) // 2 + 1)
    occupancy: dict[tuple[int, str], bool] = {}
    ambiguous: list[str] = []
    for key, values in votes.items():
        occupied_votes = sum(values)
        if occupied_votes >= required_votes:
            occupancy[key] = True
            continue
        if len(values) - occupied_votes >= required_votes:
            occupancy[key] = False
            continue

        # Two valid median frames can disagree on a borderline red annulus
        # even when the rack itself did not move.  Resolve a tied vote with
        # the red-ring evidence, rather than comparing whole-scene signatures.
        # A weak tie remains unknown and forces another capture; it is never
        # silently converted into an occupied slot.
        evidence = []
        for scene in scenes:
            grid = scene.grids.get(key[0])
            slot = None if grid is None else grid.slots.get(key[1])
            if slot is None:
                continue
            color = float(np.clip(slot.tube_color_fraction, 0.0, 1.0))
            evidence.append((color, bool(slot.occupied)))
        occupied_score = sum(score for score, value in evidence if value)
        empty_score = sum(score for score, value in evidence if not value)
        margin = float(minimum_evidence_margin)
        if abs(occupied_score - empty_score) < margin:
            ambiguous.append(f"{key[0]:02d}:{key[1]}")
            continue
        occupancy[key] = occupied_score > empty_score

    if ambiguous:
        raise RuntimeError(
            "observation occupancy remains ambiguous for slots: "
            + ", ".join(ambiguous)
        )

    # Keep the image and geometry from the frame with the smallest Hamming
    # distance to the fused occupancy state.  Ties prefer the latest frame,
    # which is the freshest stable median.
    def agreement(item: tuple[object, SceneObservation, tuple]) -> int:
        scene = item[1]
        return sum(
            int(
                bool(slot.occupied)
                == occupancy.get((int(box_id), name), bool(slot.occupied))
            )
            for box_id, grid in scene.grids.items()
            for name, slot in grid.slots.items()
        )

    representative_item = max(
        enumerate(successful), key=lambda indexed: (agreement(indexed[1]), indexed[0])
    )[1]
    representative_frame, representative, _ = representative_item
    grids: dict[int, GridObservation] = {}
    changed_slots = 0
    for box_id, grid in representative.grids.items():
        slots = {}
        for name, slot in grid.slots.items():
            fused = occupancy.get((int(box_id), name), bool(slot.occupied))
            changed_slots += int(bool(slot.occupied) != fused)
            slots[name] = replace(slot, occupied=fused)
        grids[int(box_id)] = replace(grid, slots=slots)
    aggregate = replace(representative, grids=grids)
    signature = _observation_occupancy_signature(aggregate)
    return representative_frame, aggregate, signature, changed_slots


def _save_observation_diagnostics(
    frame,
    scene: SceneObservation,
    diagnostic_directory: Path | None,
    learning_candidates=None,
    registration_diagnostics=None,
) -> None:
    """Save the accepted scene, overlays, and compact registration evidence."""
    if diagnostic_directory is None:
        return
    cv2.imwrite(
        str(diagnostic_directory / "observation_raw.png"),
        frame.color,
    )
    for box_id in scene.grids:
        cv2.imwrite(
            str(diagnostic_directory / f"observation_box_{box_id}_centers.png"),
            draw_tube_centers_overlay(frame.color, scene, box_id),
        )
    cv2.imwrite(
        str(diagnostic_directory / "observation_all_boxes_overlay.png"),
        draw_scene_occupancy_overlay(frame.color, scene),
    )
    if registration_diagnostics:
        # Dense diagnostics also contain masks and candidate arrays. Persist
        # only the scalar/short-list evidence needed to audit which bounded
        # registration path was accepted; never turn a run directory into a
        # second raw-frame dump.
        keep = {
            "selected_strategy",
            "static_geometry_fallback",
            "static_support",
            "static_support_threshold",
            "target_static_geometry_fallback",
            "target_static_slot",
            "target_static_red_fraction",
            "target_static_confidence",
            "target_static_quad_shift_px",
            "target_static_quad_shift_limit_px",
            "inliers",
            "opening_support",
            "selected_lattice_size",
            "structural_confidence",
            "structural_corner_count",
            "structural_inlier_count",
            "yellow_grid",
            "source_instance_grid",
            "source_instance_error",
            "sparse_occupancy",
            "sparse_structure_error",
            "candidate_counts",
        }
        summary = {
            str(box_id): {
                key: value
                for key, value in dict(diagnostic).items()
                if key in keep
            }
            for box_id, diagnostic in registration_diagnostics.items()
            if isinstance(diagnostic, Mapping)
        }
        (diagnostic_directory / "observation_registration.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if learning_candidates:
        enriched = []
        run_id = str(diagnostic_directory.resolve())
        for candidate in learning_candidates:
            item = dict(candidate)
            item.setdefault("run_id", run_id)
            enriched.append(item)
        (diagnostic_directory / "learning_candidates.json").write_text(
            json.dumps(enriched, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _observation_detector_config(perception_config, hooks, target_box=None):
    """Keep inventory scans complete; normal tasks confirm their selected source."""
    if target_box is not None and perception_config.get("_target_observation_consensus", False):
        if int(target_box) not in (1, 2):
            raise ValueError("target observation box must be 1 or 2")
        print("【信息】源槽专项复核：保留网格定位，使用目标槽连续确认。", flush=True)
        return dict(
            perception_config, _observation_box_ids=[int(target_box)],
            observation_registered_recheck_median_frames=int(
                perception_config.get("_v2_source_fast_median_frames", 5)
            ),
        )
    if hooks is None or not perception_config.get("_observation_box_ids"):
        return perception_config
    # The GUI inventory reconciler requires a complete 01/02 matrix. The
    # source-only fast path is therefore reserved for the standalone V2
    # executor, where no inventory is silently cleared.
    detector_config = dict(perception_config)
    detector_config.pop("_observation_box_ids", None)
    print(
        "GUI inventory active: keeping the complete two-rack observation",
        flush=True,
    )
    return detector_config


def _capture_observation_scene(
    camera: WristCamera,
    detector: WristSceneDetector,
    median_frames: int,
    attempts: int,
    diagnostic_directory: Path | None = None,
    requested_box: int | None = None,
    requested_slot: str | None = None,
    requested_slot_expected_occupied: bool | None = None,
    raw_evidence: list[dict] | None = None,
):
    """Retry registration and fuse stable occupancy from independent medians.

    A source-only caller may provide one requested slot expected to be
    occupied. In that pre-grasp mode, two stable positive readings of
    that slot can finish the observation without waiting for unrelated
    inventory cells to have identical occupancy bits. Full inventory observations
    and post-place empty verification keep the complete-scene consensus below.
    """
    attempt_count = int(attempts)
    if attempt_count < 1:
        raise ValueError("observation detection attempts must be positive")
    confirmation_count = int(
        getattr(detector, "config", {}).get(
            "observation_occupancy_confirmations", 1
        )
    )
    if not 1 <= confirmation_count <= attempt_count:
        raise ValueError(
            "observation occupancy confirmations must be between 1 and "
            "observation detection attempts"
        )
    last_error = None
    successful: list[tuple[object, object, tuple]] = []
    registered_reference = None
    requested_box_value = None if requested_box is None else int(requested_box)
    requested_slot_value = (
        None if requested_slot is None else str(requested_slot).strip().upper()
    )
    requested_config = getattr(detector, "config", {})
    configured_source_boxes = (
        requested_config.get("_observation_box_ids", ())
        if isinstance(requested_config, Mapping)
        else ()
    )
    try:
        configured_source_boxes = tuple(
            int(value) for value in configured_source_boxes
        )
    except (TypeError, ValueError):
        configured_source_boxes = ()
    requested_fast = bool(
        requested_box_value in (1, 2)
        and requested_slot_value
        and requested_slot_expected_occupied is True
        and len(configured_source_boxes) == 1
        and requested_box_value in configured_source_boxes
    )
    # Pass the semantic target to the V2 detector without changing the public
    # V1 ``detect(frame)`` contract.  The detector uses this only when the
    # source-only global registration fails; all normal inventory and
    # post-place scans leave the context unset.
    if requested_fast:
        try:
            detector._v2_requested_slot_context = (
                requested_box_value,
                requested_slot_value,
            )
        except AttributeError:
            # Lightweight detector doubles used by archival tests need no
            # target-aware fallback and keep their original interface.
            pass
    else:
        try:
            detector._v2_requested_slot_context = None
        except AttributeError:
            pass
    # V2 source-only runs may use one short first batch because the requested
    # slot is known before the camera is opened.  This is an adaptive fast
    # path: one failed/weak batch disables it and forces the ordinary full
    # median and fresh registration.  Full V1/GUI scans and post-place empty
    # checks never enter this branch.
    requested_fast_frames = int(
        getattr(detector, "config", {}).get(
            "_v2_source_fast_median_frames", median_frames
        )
    )
    requested_fast_attempts = int(
        getattr(detector, "config", {}).get(
            "_v2_source_fast_attempts", 1
        )
    )
    requested_fast_min_confidence = float(
        getattr(detector, "config", {}).get(
            "_v2_source_fast_min_confidence", 0.45
        )
    )
    requested_fast_min_red_fraction = float(
        getattr(detector, "config", {}).get(
            "_v2_source_fast_min_red_fraction", 0.35
        )
    )
    requested_fast_strong_red_fraction = float(
        getattr(detector, "config", {}).get(
            "_v2_source_fast_strong_red_fraction", 0.80
        )
    )
    if requested_fast:
        if not 3 <= requested_fast_frames <= int(median_frames):
            raise ValueError(
                "_v2_source_fast_median_frames must be between 3 and "
                "the configured observation median frame count"
            )
        if not 1 <= requested_fast_attempts <= attempt_count:
            raise ValueError(
                "_v2_source_fast_attempts must be between 1 and attempts"
            )
        if not 0.0 <= requested_fast_min_confidence <= 1.0:
            raise ValueError("_v2_source_fast_min_confidence must be in 0..1")
        if not 0.0 <= requested_fast_min_red_fraction <= 1.0:
            raise ValueError("_v2_source_fast_min_red_fraction must be in 0..1")
        if not (
            requested_fast_min_red_fraction
            <= requested_fast_strong_red_fraction
            <= 1.0
        ):
            raise ValueError(
                "_v2_source_fast_strong_red_fraction must be between the "
                "minimum and 1"
            )
    source_fast_failed = False
    source_fast_batches = 0
    requested_expected = bool(requested_slot_expected_occupied)
    requested_matches = 0
    requested_reference_center = None

    for attempt in range(1, attempt_count + 1):
        capture_frames = int(median_frames)
        using_source_fast_batch = bool(
            requested_fast
            and not source_fast_failed
            and source_fast_batches < requested_fast_attempts
        )
        if using_source_fast_batch:
            capture_frames = requested_fast_frames
            source_fast_batches += 1
            if source_fast_batches == 1:
                print(
                    "Observation requested-slot fast batch: "
                    f"{capture_frames} frames; full registration remains "
                    "the automatic fallback",
                    flush=True,
                )
        elif requested_fast and source_fast_failed:
            # Do not reuse a geometry produced by the weak fast batch.  A
            # fresh full median is the recovery path for a low-quality or
            # unstable target read.
            registered_reference = None
        if registered_reference is not None and not source_fast_failed and bool(
            getattr(detector, "config", {}).get(
                "observation_registered_recheck_fast", False
            )
        ):
            configured_fast_frames = getattr(detector, "config", {}).get(
                "observation_registered_recheck_median_frames"
            )
            if configured_fast_frames is not None:
                capture_frames = max(
                    3,
                    min(capture_frames, int(configured_fast_frames)),
                )
        if requested_fast and source_fast_failed:
            capture_frames = int(median_frames)
        original_detector_config = getattr(detector, "config", {})
        frame, batch_config = _capture_grid_batch(camera, capture_frames, original_detector_config)
        if hasattr(detector, "config"):
            detector.config = batch_config
        try:
            # Once one fresh registration succeeds, subsequent medians are
            # checked against that stationary geometry.  This avoids rerunning
            # two dense 10x10 lattice fits while retaining a full fresh fit
            # whenever the bounded check rejects a frame.
            if (
                registered_reference is not None
                and hasattr(detector, "detect_registered")
            ):
                if attempt == 2:
                    print(
                        "Observation occupancy recheck: reusing the first "
                        "current-view rack geometry",
                        flush=True,
                    )
                try:
                    scene = detector.detect_registered(frame, registered_reference)
                except RuntimeError:
                    scene = detector.detect(frame)
            else:
                scene = detector.detect(frame)
            if isinstance(scene, SceneObservation):
                signature = _observation_occupancy_signature(scene)
            else:
                # Keep the helper usable by lightweight detector test doubles
                # that return an opaque scene object.
                signature = (repr(scene),)
            successful.append((frame, scene, signature))
            if raw_evidence is not None:
                # Keep the detector result before any whole-scene fusion.  A
                # later aggregate may repair a noisy occupancy bit, but it is
                # not strong enough to prove that a source slot was empty.
                raw_evidence.append(
                    {
                        "frame": frame,
                        "scene": scene,
                        "timestamp": getattr(frame, "timestamp", None),
                    }
                )
            if requested_fast and not isinstance(
                scene, SceneObservation
            ):
                source_fast_failed = True
                registered_reference = None
                requested_matches = 0
                requested_reference_center = None
                print(
                    "Observation requested-slot fast batch returned an "
                    "unstructured result; falling back to full median "
                    "registration",
                    flush=True,
                )
            if requested_fast and isinstance(scene, SceneObservation):
                requested_grid = scene.grids.get(requested_box_value)
                requested_observation = (
                    None
                    if requested_grid is None
                    else requested_grid.slots.get(requested_slot_value)
                )
                if requested_observation is not None:
                    observed_occupied = bool(requested_observation.occupied)
                    observation_confidence = float(
                        requested_observation.local_score
                    )
                    observation_red_fraction = float(
                        requested_observation.tube_color_fraction
                    )
                    target_quality = bool(
                        observed_occupied == requested_expected
                        and observation_red_fraction
                        >= requested_fast_min_red_fraction
                        and (
                            observation_confidence
                            >= requested_fast_min_confidence
                            or observation_red_fraction
                            >= requested_fast_strong_red_fraction
                        )
                    )
                    center = np.asarray(
                        requested_observation.tube_center
                        if observed_occupied
                        else requested_observation.grid_center,
                        dtype=np.float64,
                    )
                    centers = {
                        name: np.asarray(slot.grid_center, dtype=np.float64)
                        for name, slot in requested_grid.slots.items()
                    }
                    try:
                        pitch = semantic_slot_pitch_px(
                            centers, requested_slot_value
                        )
                    except (KeyError, RuntimeError, TypeError, ValueError):
                        pitch = 0.0
                    center_stable = bool(
                        requested_reference_center is None
                        or (
                            (
                                pitch > 0.0
                                and np.linalg.norm(
                                    center - requested_reference_center
                                )
                                <= 0.20 * pitch
                            )
                            or (
                                pitch <= 0.0
                                and np.linalg.norm(
                                    center - requested_reference_center
                                )
                                <= 1e-6
                            )
                        )
                    )
                    if (
                        target_quality
                        and center_stable
                    ):
                        requested_matches += 1
                        if not using_source_fast_batch:
                            # A full fallback batch has now re-established a
                            # trustworthy geometry anchor.  It may use the
                            # normal registered recheck on the next batch,
                            # but the short source-first batch is never tried
                            # again in this observation.
                            source_fast_failed = False
                    else:
                        requested_matches = 0
                        source_fast_failed = True
                        registered_reference = None
                        print(
                            "【信息】源槽短帧复核不稳定，回退完整中值帧重新定位："
                            f"occupied={observed_occupied}, "
                            f"confidence={observation_confidence:.3f}, "
                            f"red={observation_red_fraction:.3f}, "
                            f"center_stable={center_stable}",
                            flush=True,
                        )
                    requested_reference_center = center
                    if requested_matches >= confirmation_count:
                        print(
                            "Observation requested-slot consensus: "
                            f"{requested_box_value}:{requested_slot_value} "
                            f"state={'occupied' if requested_expected else 'empty'} "
                            f"after {attempt} batches",
                            flush=True,
                        )
                        _save_observation_diagnostics(
                            frame,
                            scene,
                            diagnostic_directory,
                            getattr(detector, "learning_candidates", None),
                            getattr(detector, "last_dense_diagnostics", None),
                        )
                        return frame, scene
                else:
                    source_fast_failed = True
                    registered_reference = None
                    requested_matches = 0
                    requested_reference_center = None
                    print(
                        "Observation requested-slot fast batch did not "
                        "return the requested slot; falling back to full "
                        "median registration",
                        flush=True,
                    )
            if isinstance(scene, SceneObservation) and not (
                requested_fast and source_fast_failed
            ):
                registered_reference = scene
            matching = [item for item in successful if item[2] == signature]
            if not requested_fast and len(matching) >= confirmation_count:
                frame, scene, _ = matching[-1]
                _save_observation_diagnostics(
                    frame,
                    scene,
                    diagnostic_directory,
                    getattr(detector, "learning_candidates", None),
                    getattr(detector, "last_dense_diagnostics", None),
                )
                return frame, scene

            # Two identical whole-scene scans remain the fastest path.  If
            # they disagree, retain the configured three-frame majority and
            # fuse individual slot votes instead of rejecting the inventory.
            # The optional two-frame mode is reserved for calibration runs;
            # normal grasp runs keep the conservative majority while using
            # the bounded registered recheck above for speed.
            fast_two_frame_vote = bool(
                getattr(detector, "config", {}).get(
                    "observation_occupancy_fast_two_frame", False
                )
            )
            minimum_scenes_for_vote = max(
                2 if fast_two_frame_vote else 3,
                confirmation_count,
            )
            structured_successful = [
                item
                for item in successful
                if isinstance(item[1], SceneObservation)
            ]
            if (
                not requested_fast
                and isinstance(scene, SceneObservation)
                and (
                    len(structured_successful) >= minimum_scenes_for_vote
                    or (
                        attempt == attempt_count
                        and len(structured_successful)
                        >= max(2, confirmation_count)
                    )
                )
            ):
                frame, scene, fused_signature, changed_slots = (
                    _aggregate_observation_scenes(
                        structured_successful,
                        confirmation_count,
                        float(
                            getattr(detector, "config", {}).get(
                                "observation_occupancy_min_evidence_margin",
                                0.12,
                            )
                        ),
                    )
                )
                print(
                    "Observation occupancy consensus: successful=%d, "
                    "required_votes=%d, changed_slots=%d, signature=%s"
                    % (
                        len(structured_successful),
                        max(
                            confirmation_count,
                            len(successful) // 2 + 1,
                        ),
                        changed_slots,
                        fused_signature,
                    ),
                    flush=True,
                )
                _save_observation_diagnostics(
                    frame,
                    scene,
                    diagnostic_directory,
                    getattr(detector, "learning_candidates", None),
                    getattr(detector, "last_dense_diagnostics", None),
                )
                return frame, scene

            if attempt < attempt_count:
                print(
                    "Observation occupancy confirmation %d/%d for attempt "
                    "%d/%d; capturing another median frame"
                    % (
                        len(matching),
                        confirmation_count,
                        attempt,
                        attempt_count,
                    ),
                    flush=True,
                )
                continue
        except RuntimeError as error:
            last_error = error
            if requested_fast:
                source_fast_failed = True
                registered_reference = None
                requested_matches = 0
                requested_reference_center = None
                print(
                    "Observation requested-slot fast batch failed; "
                    "falling back to full median registration: %s" % error,
                    flush=True,
                )
            if attempt < attempt_count:
                print(
                    "Observation rack registration attempt %d/%d rejected: "
                    "%s; capturing a fresh median frame"
                    % (attempt, attempt_count, error),
                    flush=True,
                )
        finally:
            if hasattr(detector, "config"):
                detector.config = original_detector_config
    if successful:
        # The last retry itself may fail registration.  In that case the
        # aggregation branch above is never entered, but two earlier valid
        # medians can still provide a confidence-weighted per-slot result.
        structured_successful = [
            item for item in successful if isinstance(item[1], SceneObservation)
        ]
        if not requested_fast and len(structured_successful) >= max(
            2, confirmation_count
        ):
            try:
                frame, scene, fused_signature, changed_slots = (
                    _aggregate_observation_scenes(
                        structured_successful,
                        confirmation_count,
                        float(
                            getattr(detector, "config", {}).get(
                                "observation_occupancy_min_evidence_margin",
                                0.12,
                            )
                        ),
                    )
                )
            except RuntimeError as error:
                last_error = error
            else:
                print(
                    "Observation occupancy consensus after final retry: "
                    "successful=%d changed_slots=%d signature=%s"
                    % (len(structured_successful), changed_slots, fused_signature),
                    flush=True,
                )
                _save_observation_diagnostics(
                    frame,
                    scene,
                    diagnostic_directory,
                    getattr(detector, "learning_candidates", None),
                    getattr(detector, "last_dense_diagnostics", None),
                )
                return frame, scene
        raise RuntimeError(
            "observation occupancy did not obtain stable per-slot consensus after "
            f"{attempt_count} median-frame attempts: "
            f"required_votes={confirmation_count}, successful={len(successful)}"
            + (f", last_error={last_error}" if last_error is not None else "")
        )
    raise RuntimeError(
        "observation rack registration failed after "
        f"{attempt_count} independent median-frame attempts: {last_error}"
    ) from last_error


def _try_destination_target_static_fallback(
    image: np.ndarray,
    configured_quad: np.ndarray,
    perception_config: Mapping[str, object],
    box_id: int,
    slot: str,
    image_side: str,
):
    """Recover one destination slot from a bounded current rack frame.

    The normal V2 destination path fits the complete 11x11 divider lattice.
    A held tube or a glare band can hide enough junctions to make that fit
    fail even though the colored rack frame is still visible.  In that case,
    project only the requested slot from the current frame's outer frame and
    run the independent red-ring/centre occupancy gate.  Both the rack centre
    shift and the requested cell shift are bounded against the configured
    grid, so a yellow background contour cannot silently become a target.
    """
    if not bool(
        perception_config.get(
            "_v2_destination_target_static_fallback_enabled", False
        )
    ):
        return None
    try:
        configured = order_quadrilateral(
            np.asarray(configured_quad, dtype=np.float32)
        )
        current = detect_current_rack_quadrilateral(
            image,
            image_side=str(image_side),
            config=perception_config,
        )
        if current is None:
            raise RuntimeError("current colored rack frame was not found")
        current = order_quadrilateral(np.asarray(current, dtype=np.float32))
        topology = {
            "rows_increase_toward": str(
                perception_config["rows_increase_toward"]
            ),
            "columns_increase_toward": str(
                perception_config["columns_increase_toward"]
            ),
        }
        configured_centers = project_grid_centers(configured, topology)
        current_centers = project_grid_centers(current, topology)
        pitch = float(
            semantic_slot_pitch_px(configured_centers, str(slot).upper())
        )
        current_pitch = float(
            semantic_slot_pitch_px(current_centers, str(slot).upper())
        )
        if not np.isfinite(pitch) or not np.isfinite(current_pitch) or pitch <= 4.0:
            raise RuntimeError("destination target static-grid pitch is invalid")
        center_shift = float(
            np.linalg.norm(current.mean(axis=0) - configured.mean(axis=0))
        )
        maximum_shift = float(
            perception_config.get(
                "_v2_destination_target_static_max_shift_pitch_fraction",
                1.25,
            )
        ) * pitch
        if center_shift > maximum_shift:
            raise RuntimeError(
                "rack-frame shift exceeds target static-grid gate: "
                f"{center_shift:.2f}px > {maximum_shift:.2f}px"
            )
        configured_area = abs(float(cv2.contourArea(configured)))
        current_area = abs(float(cv2.contourArea(current)))
        area_ratio = current_area / max(configured_area, 1.0)
        if not 0.55 <= area_ratio <= 1.65:
            raise RuntimeError(
                "current rack-frame area disagrees with configured target: "
                f"ratio={area_ratio:.3f}"
            )
        name = str(slot).strip().upper()
        target_shift = float(
            np.linalg.norm(
                np.asarray(current_centers[name], dtype=np.float64)
                - np.asarray(configured_centers[name], dtype=np.float64)
            )
        )
        target_limit = float(
            perception_config.get(
                "_v2_destination_target_static_max_slot_shift_pitch_fraction",
                1.50,
            )
        ) * min(pitch, current_pitch)
        if target_shift > target_limit:
            raise RuntimeError(
                "requested destination cell moved beyond target static-grid "
                f"gate: {target_shift:.2f}px > {target_limit:.2f}px"
            )
        observation = detect_fixed_grid_destination(
            image,
            current,
            perception_config,
            name,
            image_side=str(image_side),
        )
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        print(
            "Destination target static-grid fallback rejected for "
            f"{int(box_id)}:{str(slot).upper()}: {error}",
            flush=True,
        )
        return None
    print(
        "Destination target static-grid fallback accepted for "
        f"{int(box_id)}:{name}: rack_shift={center_shift:.2f}px "
        f"slot_shift={target_shift:.2f}px occupied={observation.occupied} "
        f"red={observation.tube_color_fraction:.3f}",
        flush=True,
    )
    return observation


def _capture_destination_observation(
    camera: WristCamera,
    perception_config,
    box_id: int,
    slot: str,
    median_frames: int,
    diagnostic_directory: Path,
):
    """Require repeated current-view agreement on one empty square cell."""
    grid_mode = str(
        perception_config.get("destination_grid_mode", "detected_11x11")
    )
    if grid_mode in {"fixed_homography", "registered_homography"}:
        quads = perception_config.get("destination_grid_corners_px") or {}
    elif grid_mode in {"detected_11x11", "current_view_lattice"}:
        quads = (
            perception_config.get("destination_detection_quadrilaterals_px")
            or perception_config.get("box_quadrilaterals_px")
            or {}
        )
    else:
        raise RuntimeError(f"unknown destination_grid_mode: {grid_mode}")
    configured_quad = quads.get(str(box_id), quads.get(int(box_id)))
    if configured_quad is None:
        if grid_mode in {"fixed_homography", "registered_homography"}:
            raise RuntimeError(
                f"place box {box_id} has no fixed 10x10 corner calibration; "
                "run wrist_tube_sorter.calibrate_destination_grid first"
            )
        raise RuntimeError(
            f"place box {box_id} has no configured destination image "
            "search quadrilateral"
        )
    attempt_count = int(
        perception_config.get("destination_detection_attempts", 3)
    )
    required_empty = int(
        perception_config.get("destination_empty_confirmations", 2)
    )
    if attempt_count < 1 or not 1 <= required_empty <= attempt_count:
        raise RuntimeError(
            "invalid destination observation retry configuration"
        )
    accepted = []
    last_error = None
    for attempt in range(1, attempt_count + 1):
        frame, batch_config = _capture_grid_batch(camera, median_frames, perception_config)
        cv2.imwrite(
            str(
                diagnostic_directory
                / f"destination_observation_attempt_{attempt}_raw.png"
            ),
            frame.color,
        )
        try:
            detector = (
                detect_registered_destination
                if grid_mode == "registered_homography"
                else detect_fixed_grid_destination
                if grid_mode == "fixed_homography"
                else detect_square_rack_destination
            )
            observation = detector(
                frame.color,
                np.asarray(configured_quad, dtype=np.float32),
                batch_config,
                slot,
                image_side=str(
                    perception_config[f"box_{int(box_id)}_image_side"]
                ),
            )
        except RuntimeError as error:
            last_error = error
            observation = None
            if grid_mode in {"detected_11x11", "current_view_lattice"}:
                observation = _try_destination_target_static_fallback(
                    frame.color,
                    np.asarray(configured_quad, dtype=np.float32),
                    perception_config,
                    int(box_id),
                    str(slot),
                    str(perception_config[f"box_{int(box_id)}_image_side"]),
                )
            if observation is None:
                print(
                    "Destination observation attempt %d/%d rejected: %s"
                    % (attempt, attempt_count, error),
                    flush=True,
                )
                continue
        overlay = _draw_destination_observation_overlay(
            frame.color,
            observation,
            int(box_id),
            str(slot),
            "CURRENT VIEW LATTICE"
            if grid_mode == "current_view_lattice"
            else "DESTINATION OBSERVATION",
        )
        cv2.imwrite(
            str(
                diagnostic_directory
                / f"destination_observation_attempt_{attempt}_overlay.png"
            ),
            overlay,
        )
        emit_preview(overlay)
        if grid_mode in {"fixed_homography", "registered_homography"}:
            print(
                "Destination fixed 10x10 homography %d:%s: center="
                "[%.2f, %.2f] px pitch=%.2f px occupied=%s red=%.3f; "
                "11x11 detection disabled"
                % (
                    int(box_id),
                    str(slot),
                    observation.center[0],
                    observation.center[1],
                    observation.pitch_px,
                    observation.occupied,
                    observation.tube_color_fraction,
                ),
                flush=True,
            )
        elif grid_mode == "current_view_lattice":
            print(
                "Destination current-view 11x11 lattice %d:%s: center="
                "[%.2f, %.2f] px pitch=%.2f px confidence=%.3f "
                "occupied=%s red=%.3f; reference image not used"
                % (
                    int(box_id),
                    str(slot),
                    observation.center[0],
                    observation.center[1],
                    observation.pitch_px,
                    observation.confidence,
                    observation.occupied,
                    observation.tube_color_fraction,
                ),
                flush=True,
            )
        if observation.occupied:
            return frame, observation
        accepted.append((frame, observation))
        if len(accepted) < required_empty:
            print(
                "Destination empty confirmation %d/%d accepted"
                % (len(accepted), required_empty),
                flush=True,
            )
            continue
        # Repetitive empty-rack lines can occasionally shift the fitted grid
        # phase by one complete cell. Search all accepted observations for a
        # stable consensus instead of requiring consecutive fits, so one such
        # outlier cannot mask two independent agreeing confirmations.
        best_spread = float("inf")
        best_limit = 0.0
        for consensus in combinations(accepted, required_empty):
            centers = np.asarray(
                [value.center for _, value in consensus],
                dtype=np.float64,
            )
            reference = np.median(centers, axis=0)
            maximum_spread = float(
                perception_config.get(
                    "destination_center_spread_max_pitch_fraction",
                    0.20,
                )
            ) * float(
                np.median([value.pitch_px for _, value in consensus])
            )
            spread = float(
                np.max(np.linalg.norm(centers - reference, axis=1))
            )
            if spread <= maximum_spread:
                return consensus[-1]
            if spread < best_spread:
                best_spread = spread
                best_limit = maximum_spread
        last_error = RuntimeError(
            "destination square center was not repeatable: "
            f"best_spread={best_spread:.2f}px > {best_limit:.2f}px"
        )
        print(str(last_error), flush=True)
    raise RuntimeError(
        "destination square observation failed after "
        f"{attempt_count} attempts: {last_error}"
    ) from last_error


def _draw_destination_observation_overlay(
    image: np.ndarray,
    observation,
    box_id: int,
    slot: str,
    mode_label: str,
) -> np.ndarray:
    """Render a compact, operator-readable destination observation card."""
    canvas = image.copy()
    rack = np.asarray(observation.rack_quadrilateral, dtype=np.int32)
    cell = np.asarray(observation.cell_quadrilateral, dtype=np.int32)
    cv2.polylines(canvas, [rack.reshape(-1, 1, 2)], True, (255, 210, 0), 2)
    cv2.polylines(canvas, [cell.reshape(-1, 1, 2)], True, (255, 0, 255), 3)
    center = tuple(np.rint(observation.center).astype(int))
    cv2.drawMarker(
        canvas, center, (255, 0, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA
    )
    color = (0, 80, 255) if observation.occupied else (0, 210, 80)
    status = "OCCUPIED" if observation.occupied else "EMPTY"
    cv2.circle(canvas, center, 7, color, -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (8, 8), (432, 62), (18, 25, 35), -1)
    cv2.putText(
        canvas,
        f"BOX {box_id}  SLOT {slot}  {status}",
        (18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 245, 250),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{mode_label} | conf {float(observation.confidence):.2f} "
        f"pitch {float(observation.pitch_px):.1f}px",
        (18, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (180, 220, 235),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _confirm_destination_occupied(
    camera: WristCamera,
    perception_config,
    box_id: int,
    slot: str,
    median_frames: int,
    diagnostic_directory: Path,
):
    """Confirm occupancy using the same fresh grid fusion as before placement."""
    grid_mode = str(
        perception_config.get("destination_grid_mode", "detected_11x11")
    )
    if grid_mode in {"fixed_homography", "registered_homography"}:
        quads = perception_config.get("destination_grid_corners_px") or {}
        detector = (detect_registered_destination if grid_mode == "registered_homography"
                    else detect_fixed_grid_destination)
    elif grid_mode in {"detected_11x11", "current_view_lattice"}:
        quads = (
            perception_config.get("destination_detection_quadrilaterals_px")
            or perception_config.get("box_quadrilaterals_px")
            or {}
        )
        detector = detect_square_rack_destination
    else:
        raise RuntimeError(f"unknown destination_grid_mode: {grid_mode}")
    configured_quad = quads.get(str(box_id), quads.get(int(box_id)))
    if configured_quad is None:
        raise RuntimeError(
            f"place box {box_id} has no destination grid calibration"
        )
    attempts = int(
        perception_config.get("destination_post_place_attempts", 3)
    )
    required = int(
        perception_config.get(
            "destination_post_place_occupied_confirmations", 2
        )
    )
    if attempts < 1 or not 1 <= required <= attempts:
        raise RuntimeError("invalid post-placement verification configuration")
    consecutive = 0
    previous_center = None
    latest_observation = None
    latest_error = None
    for attempt in range(1, attempts + 1):
        frame, batch_config = _capture_grid_batch(
            camera, median_frames, perception_config,
        )
        cv2.imwrite(
            str(
                diagnostic_directory
                / f"post_place_verification_attempt_{attempt}_raw.png"
            ),
            frame.color,
        )
        try:
            observation = detector(
                frame.color,
                np.asarray(configured_quad, dtype=np.float32),
                batch_config,
                slot,
                image_side=str(
                    perception_config[f"box_{int(box_id)}_image_side"]
                ),
            )
        except RuntimeError as error:
            latest_error = error
            observation = None
            if grid_mode in {"detected_11x11", "current_view_lattice"}:
                observation = _try_destination_target_static_fallback(
                    frame.color,
                    np.asarray(configured_quad, dtype=np.float32),
                    perception_config,
                    int(box_id),
                    str(slot),
                    str(perception_config[f"box_{int(box_id)}_image_side"]),
                )
            if observation is None:
                consecutive = 0
                previous_center = None
                continue
        # A complete current-view lattice can be geometrically valid while
        # the red opening classifier misses the tube under the divider.  On
        # the post-placement path only, cross-check an explicit empty result
        # with the bounded same-frame target fallback.  The fallback must
        # independently recover the coloured rack frame, target projection,
        # and occupied red-ring evidence before it can replace the result;
        # an empty/failed cross-check leaves the dynamic result unchanged.
        if (
            not observation.occupied
            and grid_mode in {"detected_11x11", "current_view_lattice"}
            and bool(
                perception_config.get(
                    "_v2_destination_target_static_recheck_empty_enabled",
                    False,
                )
            )
        ):
            static_observation = _try_destination_target_static_fallback(
                frame.color,
                np.asarray(configured_quad, dtype=np.float32),
                perception_config,
                int(box_id),
                str(slot),
                str(perception_config[f"box_{int(box_id)}_image_side"]),
            )
            if static_observation is not None and static_observation.occupied:
                print(
                    "Post-placement empty result recovered by target static "
                    "cross-check: box=%d slot=%s red=%.3f"
                    % (
                        int(box_id),
                        str(slot),
                        static_observation.tube_color_fraction,
                    ),
                    flush=True,
                )
                observation = static_observation
        latest_observation = observation
        print(
            "Post-placement verification %d/%d: box=%d slot=%s "
            "occupied=%s red=%.3f"
            % (
                attempt,
                attempts,
                int(box_id),
                str(slot),
                observation.occupied,
                observation.tube_color_fraction,
            ),
            flush=True,
        )
        current_center = np.asarray(observation.center, dtype=np.float64)
        center_stable = (
            previous_center is None
            or np.linalg.norm(current_center - previous_center)
            <= float(perception_config.get(
                "destination_center_spread_max_pitch_fraction", 0.2
            )) * float(observation.pitch_px)
        )
        consecutive = (
            consecutive + 1
            if observation.occupied and center_stable else
            1 if observation.occupied else 0
        )
        previous_center = current_center if observation.occupied else None
        if consecutive >= required:
            return frame, observation
    detail = (
        f"last detector error: {latest_error}"
        if latest_observation is None
        else "last red fraction=%.3f occupied=%s"
        % (
            latest_observation.tube_color_fraction,
            latest_observation.occupied,
        )
    )
    raise RuntimeError(
        "post-placement verification did not find a tube in destination "
        f"{box_id}:{slot} on {required} consecutive observations; {detail}. "
        "Inventory was not updated; inspect the physical racks."
    )


def _source_empty_raw_consensus(
    raw_evidence: Sequence[Mapping[str, object]],
    box_id: int,
    slot: str,
    perception_config: Mapping[str, object],
) -> dict:
    """Validate raw, timestamped empty-slot samples for the V2 fast path.

    Whole-scene occupancy fusion is useful for a normal observation, but it
    can hide a single occupied source frame.  This gate therefore only accepts
    the shortcut when every raw detector result is structured, empty, freshly
    timestamped, and registered to the same rack center.
    """
    confirmations = int(
        perception_config.get("observation_occupancy_confirmations", 1)
    )
    if confirmations < 2 or len(raw_evidence) < 2:
        return {"eligible": False, "reason": "insufficient_raw_consensus"}

    samples = []
    for item in raw_evidence:
        scene = item.get("scene")
        frame = item.get("frame")
        if not isinstance(scene, SceneObservation):
            return {"eligible": False, "reason": "unstructured_raw_scene"}
        grid = scene.grids.get(int(box_id))
        source = None if grid is None else grid.slots.get(str(slot).upper())
        if source is None:
            return {"eligible": False, "reason": "source_slot_missing"}
        if bool(source.occupied):
            return {"eligible": False, "reason": "raw_source_occupied"}
        timestamp = item.get("timestamp")
        try:
            timestamp = float(timestamp)
        except (TypeError, ValueError):
            return {"eligible": False, "reason": "missing_frame_timestamp"}
        if not np.isfinite(timestamp):
            return {"eligible": False, "reason": "invalid_frame_timestamp"}
        center = np.asarray(source.grid_center, dtype=np.float64)
        if center.shape != (2,) or not np.all(np.isfinite(center)):
            return {"eligible": False, "reason": "invalid_grid_center"}
        try:
            centers = {
                name: np.asarray(item_slot.grid_center, dtype=np.float64)
                for name, item_slot in grid.slots.items()
            }
            pitch = float(semantic_slot_pitch_px(centers, str(slot).upper()))
        except (KeyError, RuntimeError, TypeError, ValueError):
            return {"eligible": False, "reason": "invalid_grid_pitch"}
        if not np.isfinite(pitch) or pitch <= 0.0:
            return {"eligible": False, "reason": "invalid_grid_pitch"}
        samples.append(
            {
                "frame": frame,
                "timestamp": timestamp,
                "center": center,
                "pitch_px": pitch,
            }
        )

    timestamps = [sample["timestamp"] for sample in samples]
    if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        return {"eligible": False, "reason": "non_monotonic_frame_timestamps"}
    reference = samples[0]
    for sample in samples[1:]:
        tolerance = 0.20 * min(reference["pitch_px"], sample["pitch_px"])
        if np.linalg.norm(sample["center"] - reference["center"]) > tolerance:
            return {"eligible": False, "reason": "grid_center_drift"}
    return {
        "eligible": True,
        "samples": samples,
        "center": samples[-1]["center"],
        "raw_observations": len(samples),
    }


def _confirm_source_empty(
    camera: WristCamera,
    perception_config,
    box_id: int,
    slot: str,
    median_frames: int,
    diagnostic_directory: Path,
) -> dict:
    """Confirm a released source is empty while preserving the V1 fallback.

    V2 can reuse the inner two-frame scene consensus, but only after the raw
    detector samples pass the timestamp and registration gate above.  Any
    missing evidence falls back to the original second outer observation.
    """
    source_slot = str(slot).strip().upper()
    centers = []
    raw_reuse_requested = bool(
        perception_config.get("_v2_post_place_reuse_source_consensus", False)
    )
    output_index = 0
    reuse_reason = "reuse_disabled"
    for attempt in range(1, 3):
        raw_evidence: list[dict] = []
        frame, scene = _capture_observation_scene(
            camera,
            WristSceneDetector(perception_config),
            median_frames,
            int(
                perception_config.get(
                    "post_place_observation_detection_attempts",
                    perception_config.get("observation_detection_attempts", 5),
                )
            ),
            requested_box=int(box_id),
            requested_slot=source_slot,
            requested_slot_expected_occupied=False,
            raw_evidence=raw_evidence,
        )
        source = scene.grids[box_id].slots[source_slot]
        if source.occupied:
            raise RuntimeError(
                f"source {box_id}:{slot} still appears occupied after placement"
            )

        reuse = {"eligible": False, "reason": "reuse_disabled"}
        if raw_reuse_requested and attempt == 1:
            reuse = _source_empty_raw_consensus(
                raw_evidence, int(box_id), source_slot, perception_config
            )
            reuse_reason = str(reuse.get("reason", "unknown"))
        if reuse.get("eligible"):
            # Keep both independent raw images so a failed run can be audited
            # without mistaking the fused representative for a second sample.
            for sample in reuse["samples"][:2]:
                sample_frame = sample.get("frame")
                color = getattr(sample_frame, "color", None)
                if color is not None:
                    output_index += 1
                    cv2.imwrite(
                        str(
                            diagnostic_directory
                            / f"post_place_source_{output_index:02d}.png"
                        ),
                        color,
                    )
            center = np.asarray(reuse["center"], dtype=np.float64)
            return {
                "box": box_id,
                "slot": slot,
                "empty": True,
                "grid_center_px": center.tolist(),
                "observations": 2,
                "consensus_batches": 1,
                "reused_inner_consensus": True,
                "raw_observations": int(reuse["raw_observations"]),
                "timestamps": [
                    float(sample["timestamp"]) for sample in reuse["samples"]
                ],
            }

        output_index += 1
        cv2.imwrite(
            str(
                diagnostic_directory
                / f"post_place_source_{output_index:02d}.png"
            ),
            frame.color,
        )
        center = np.asarray(source.grid_center, dtype=np.float64)
        if centers:
            pitch = semantic_slot_pitch_px(
                {
                    name: np.asarray(item.grid_center, dtype=np.float64)
                    for name, item in scene.grids[box_id].slots.items()
                },
                source_slot,
            )
            if np.linalg.norm(center - centers[0]) > 0.2 * pitch:
                raise RuntimeError(
                    "source rack registration shifted during verification"
                )
        centers.append(center)
    return {
        "box": box_id,
        "slot": slot,
        "empty": True,
        "grid_center_px": centers[-1].tolist(),
        "observations": len(centers),
        "consensus_batches": 2,
        "reused_inner_consensus": False,
        "raw_observations": len(raw_evidence),
        "reuse_reason": reuse_reason,
    }


def _draw_local_overlay(
    image: np.ndarray,
    target: np.ndarray,
    gripper: np.ndarray,
    label: str,
    setpoint: np.ndarray | None = None,
    ellipse: LocalTubeObservation | None = None,
) -> np.ndarray:
    canvas = image.copy()
    target_point = tuple(np.round(target).astype(int))
    gripper_point = tuple(np.round(gripper).astype(int))
    if (
        ellipse is not None
        and ellipse.ellipse_axes_px is not None
        and ellipse.ellipse_angle_deg is not None
    ):
        axes = tuple(
            max(1, int(round(0.5 * value)))
            for value in ellipse.ellipse_axes_px
        )
        cv2.ellipse(
            canvas,
            tuple(np.round(ellipse.raw_center or ellipse.center).astype(int)),
            axes,
            float(ellipse.ellipse_angle_deg),
            0.0,
            360.0,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.drawMarker(canvas, target_point, (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.drawMarker(
        canvas, gripper_point, (0, 255, 255), cv2.MARKER_CROSS, 20, 2
    )
    if setpoint is not None:
        setpoint_point = tuple(np.round(setpoint).astype(int))
        cv2.drawMarker(
            canvas,
            setpoint_point,
            (0, 255, 0),
            cv2.MARKER_TILTED_CROSS,
            18,
            2,
        )
        cv2.putText(
            canvas,
            "TEACH SETPOINT",
            (setpoint_point[0] + 8, setpoint_point[1] + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    if setpoint is not None:
        cv2.arrowedLine(
            canvas, target_point, setpoint_point, (0, 255, 0), 2
        )
        error = float(np.linalg.norm(setpoint - target))
        error_label = "servo_error"
    else:
        cv2.arrowedLine(
            canvas, target_point, gripper_point, (255, 255, 0), 2
        )
        error = float(np.linalg.norm(gripper - target))
        error_label = "tool_error"
    cv2.putText(
        canvas,
        f"{label} {error_label}={error:.2f}px",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _draw_identity_overlay(
    image: np.ndarray,
    target: np.ndarray,
    label: str,
    radius_px: float | None = None,
    ellipse_axes_px: tuple[float, float] | None = None,
    ellipse_angle_deg: float | None = None,
) -> np.ndarray:
    """Draw one semantically locked rack target without a tool assumption."""
    canvas = image.copy()
    point = tuple(np.round(target).astype(int))
    radius = int(round(6.0 if radius_px is None else float(radius_px)))
    radius = int(np.clip(radius, 3, 30))
    cv2.drawMarker(
        canvas,
        point,
        (0, 0, 255),
        cv2.MARKER_CROSS,
        max(8, 2 * radius),
        2,
    )
    if (
        ellipse_axes_px is not None
        and ellipse_angle_deg is not None
        and np.isfinite(np.asarray(ellipse_axes_px, dtype=np.float64)).all()
    ):
        axes = tuple(
            max(3, int(round(0.5 * float(value))))
            for value in ellipse_axes_px
        )
        axes = tuple(int(np.clip(value, 3, 30)) for value in axes)
        cv2.ellipse(
            canvas,
            point,
            axes,
            float(ellipse_angle_deg),
            0.0,
            360.0,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.circle(canvas, point, radius, (255, 0, 255), 2)
    cv2.putText(
        canvas,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _draw_destination_overlay(
    image: np.ndarray,
    observation: DestinationSlotObservation,
    box_id: int,
    slot: str,
) -> np.ndarray:
    """Draw the current empty-rack fit and requested square cell."""
    canvas = image.copy()
    cv2.polylines(
        canvas,
        [np.round(observation.rack_quadrilateral).astype(np.int32)],
        True,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cell_color = (0, 0, 255) if observation.occupied else (255, 0, 255)
    cv2.polylines(
        canvas,
        [np.round(observation.cell_quadrilateral).astype(np.int32)],
        True,
        cell_color,
        2,
        cv2.LINE_AA,
    )
    center = tuple(np.round(observation.center).astype(int))
    cv2.drawMarker(
        canvas,
        center,
        cell_color,
        cv2.MARKER_CROSS,
        14,
        2,
        cv2.LINE_AA,
    )
    state = "OCCUPIED" if observation.occupied else "EMPTY VERIFIED"
    cv2.putText(
        canvas,
        f"PLACE TARGET {box_id}:{slot} {state}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _show_destination_preview(
    enabled: bool,
    image: np.ndarray,
    observation: DestinationSlotObservation,
    box_id: int,
    slot: str,
) -> None:
    """Show the destination observation without pausing the transport."""
    overlay = _draw_destination_overlay(image, observation, box_id, slot)
    emit_preview(overlay)
    if not enabled:
        return
    cv2.imshow(
        WRIST_PREVIEW_WINDOW,
        overlay,
    )
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        raise ExecutionCancelled("operator stopped at the destination preview")


def _draw_registered_grid_overlay(
    image: np.ndarray,
    centers,
    target_slot: str,
    gripper: np.ndarray,
    label: str,
) -> np.ndarray:
    """Show the fitted semantic lattice and emphasize its requested slot."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for center in centers.values():
        point = tuple(np.round(center).astype(int))
        if 0 <= point[0] < width and 0 <= point[1] < height:
            cv2.circle(canvas, point, 2, (0, 180, 0), -1)
    target = np.asarray(centers[target_slot], dtype=np.float64)
    canvas = _draw_local_overlay(canvas, target, gripper, label)
    target_point = tuple(np.round(target).astype(int))
    cv2.putText(
        canvas,
        target_slot,
        (target_point[0] + 8, target_point[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _show_identity_preview(
    enabled: bool,
    image: np.ndarray,
    target: np.ndarray,
    label: str,
    block: bool = False,
    radius_px: float | None = None,
    ellipse_axes_px: tuple[float, float] | None = None,
    ellipse_angle_deg: float | None = None,
    frame_timestamp: float | None = None,
    source_frame_number: int | None = None,
) -> None:
    """Update the optional target-tracking preview window."""
    if not enabled and current_execution_hooks() is None:
        return
    overlay = _draw_identity_overlay(
        image,
        target,
        label,
        radius_px=radius_px,
        ellipse_axes_px=ellipse_axes_px,
        ellipse_angle_deg=ellipse_angle_deg,
    )
    emit_preview(
        overlay, timestamp=frame_timestamp,
        source_frame_number=source_frame_number,
    )
    if not enabled:
        return
    cv2.imshow(
        WRIST_PREVIEW_WINDOW,
        overlay,
    )
    if block:
        print(
            "【操作】最终图像已显示，请在图像窗口按任意键继续。",
            flush=True,
        )
    key = cv2.waitKey(0 if block else 1) & 0xFF
    if not block and key in (27, ord("q")):
        raise ExecutionCancelled("operator stopped from the D435 preview window")


def _draw_lost_identity_overlay(image: np.ndarray, label: str) -> np.ndarray:
    """Label an unconfirmed frame without drawing stale target coordinates."""
    canvas = image.copy()
    cv2.putText(
        canvas,
        f"TRACKING LOST {label} - HOLD REQUESTED",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 165, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _show_local_preview(
    enabled: bool,
    image: np.ndarray,
    target: np.ndarray,
    gripper: np.ndarray,
    label: str,
    block: bool = False,
    setpoint: np.ndarray | None = None,
    ellipse: LocalTubeObservation | None = None,
) -> None:
    """Update the optional low-servo target/tool preview window."""
    overlay = _draw_local_overlay(image, target, gripper, label, setpoint, ellipse)
    emit_preview(overlay)
    if not enabled:
        return
    cv2.imshow(
        WRIST_PREVIEW_WINDOW,
        overlay,
    )
    if block:
        print(
            "【操作】最终图像已显示，请在图像窗口按任意键继续。",
            flush=True,
        )
    key = cv2.waitKey(0 if block else 1) & 0xFF
    if not block and key in (27, ord("q")):
        raise ExecutionCancelled("operator stopped from the D435 preview window")


def _detect_identity_bounded_hough_circle(
    image: np.ndarray,
    expected_center: np.ndarray,
    pitch_px: float,
    perception_config,
    follow_config,
) -> LocalTubeObservation:
    """Measure one high-view Hough circle without reaching an adjacent slot."""
    pitch = float(pitch_px)
    if not np.isfinite(pitch) or pitch <= 4.0:
        raise RuntimeError(f"invalid local tube pitch: {pitch}")
    search_fraction = float(
        follow_config.get("opening_search_max_pitch_fraction", 0.45)
    )
    identity_fraction = float(
        follow_config.get("opening_identity_max_pitch_fraction", 0.43)
    )
    if not 0.10 <= identity_fraction <= search_fraction < 0.50:
        raise RuntimeError("opening search fractions must remain below half a pitch")
    minimum_radius = max(
        2,
        int(
            round(
                float(follow_config.get("opening_min_radius_pitch_fraction", 0.16))
                * pitch
            )
        ),
    )
    maximum_radius = max(
        minimum_radius + 2,
        int(
            round(
                float(follow_config.get("opening_max_radius_pitch_fraction", 0.48))
                * pitch
            )
        ),
    )
    # The candidate center may sit at the edge of its identity gate.  Include
    # the complete outer circle in the cropped Hough image, then apply the
    # smaller identity gate to the detected center.  Previously the crop and
    # center gate were nearly the same size, so most tube rims were clipped.
    search_radius = max(
        7,
        int(np.ceil(search_fraction * pitch + maximum_radius + 4.0)),
    )
    observation = detect_identity_bounded_hough_circle(
        image,
        tuple(np.asarray(expected_center, dtype=np.float64)),
        search_radius,
        float(perception_config["tube_hough_param1"]),
        float(perception_config["tube_hough_param2"]),
        minimum_radius,
        maximum_radius,
        identity_radius_px=identity_fraction * pitch,
    )
    shift = float(
        np.linalg.norm(
            np.asarray(observation.center, dtype=np.float64)
            - np.asarray(expected_center, dtype=np.float64)
        )
    )
    maximum_shift = identity_fraction * pitch
    if shift > maximum_shift:
        raise RuntimeError(
            "tube-opening correction crossed the identity gate: "
            f"{shift:.2f} px > {maximum_shift:.2f} px"
        )
    minimum_confidence = float(
        follow_config.get("opening_minimum_confidence", 0.20)
    )
    if observation.confidence < minimum_confidence:
        raise RuntimeError(
            "tube-opening confidence is too low: "
            f"{observation.confidence:.3f} < {minimum_confidence:.3f}"
        )
    return observation


def _detect_identity_bounded_fused_opening(
    image: np.ndarray,
    expected_center: np.ndarray,
    pitch_px: float,
    perception_config,
    follow_config,
) -> LocalTubeObservation:
    """Fuse Hough, red annulus, and dark hole inside one semantic-slot ROI."""
    pitch = float(pitch_px)
    if not np.isfinite(pitch) or pitch <= 4.0:
        raise RuntimeError(f"invalid local tube pitch: {pitch}")
    identity_fraction = float(
        follow_config.get("opening_identity_max_pitch_fraction", 0.43)
    )
    minimum_radius = max(
        2,
        int(
            round(
                float(follow_config.get("opening_min_radius_pitch_fraction", 0.20))
                * pitch
            )
        ),
    )
    maximum_radius = max(
        minimum_radius + 2,
        int(
            round(
                float(follow_config.get("opening_max_radius_pitch_fraction", 0.62))
                * pitch
            )
        ),
    )
    identity_radius = identity_fraction * pitch
    search_radius = max(
        8,
        int(np.ceil(identity_radius + maximum_radius + 4.0)),
    )
    observation = detect_local_tube_center(
        image,
        tuple(np.asarray(expected_center, dtype=np.float64)),
        search_radius,
        perception_config["tube_hue_ranges"],
        int(perception_config["tube_min_saturation"]),
        float(perception_config["tube_hough_param1"]),
        float(perception_config["tube_hough_param2"]),
        minimum_radius,
        maximum_radius,
        identity_radius_px=identity_radius,
        use_bright_rim=False,
    )
    minimum_confidence = float(
        follow_config.get("opening_minimum_confidence", 0.20)
    )
    if observation.confidence < minimum_confidence:
        raise RuntimeError(
            "Hough/red-ring/dark-hole fusion confidence is too low: "
            f"{observation.confidence:.3f} < {minimum_confidence:.3f}"
        )
    return observation


def _detect_high_view_opening(
    image: np.ndarray,
    expected_center: np.ndarray,
    pitch_px: float,
    perception_config,
    follow_config,
) -> LocalTubeObservation:
    """Measure a high-view opening with an edge model before Hough fallback.

    In the oblique high view, the pale circular mouth is a more stable axis
    cue than the red outer wall. The optional Hough fallback supports older
    configurations; normal grasp runs require independent rim support.
    """
    pitch = float(pitch_px)
    if not np.isfinite(pitch) or pitch <= 4.0:
        raise RuntimeError("invalid high-view tube pitch")
    identity_fraction = float(
        follow_config.get("opening_identity_max_pitch_fraction", 0.43)
    )
    search_fraction = float(
        follow_config.get("opening_search_max_pitch_fraction", 0.45)
    )
    if not 0.10 <= identity_fraction <= search_fraction < 0.50:
        raise ValueError("invalid high-view tube identity/search gate")
    minimum_radius = max(
        2,
        int(round(
            float(follow_config.get("opening_min_radius_pitch_fraction", 0.16))
            * pitch
        )),
    )
    maximum_radius = max(
        minimum_radius + 2,
        int(round(
            float(follow_config.get("opening_max_radius_pitch_fraction", 0.48))
            * pitch
        )),
    )
    search_radius = max(
        7,
        int(np.ceil(search_fraction * pitch + maximum_radius + 4.0)),
    )
    try:
        precise = detect_precise_tube_rim_center(
            image,
            tuple(np.asarray(expected_center, dtype=np.float64)),
            search_radius,
            perception_config.get("tube_hue_ranges", ()),
            int(perception_config.get("tube_min_saturation", 100)),
            float(perception_config.get("tube_hough_param1", 70.0)),
            float(perception_config.get("tube_hough_param2", 7.0)),
            minimum_radius,
            maximum_radius,
            identity_radius_px=identity_fraction * pitch,
            pale_minimum_value=int(
                follow_config.get("opening_pale_minimum_value", 105)
            ),
            pale_neutral_ratio=float(
                follow_config.get("opening_pale_neutral_ratio", 0.42)
            ),
            minimum_inliers=int(
                follow_config.get("opening_rim_minimum_inliers", 14)
            ),
            minimum_arc_coverage_deg=float(
                follow_config.get("opening_rim_minimum_arc_deg", 135.0)
            ),
            center_gates=follow_config.get("_opening_center_gates", ()),
            minimum_confidence=float(
                follow_config.get("opening_minimum_confidence", 0.20)
            ),
            identity_neighbors=follow_config.get("_opening_identity_neighbors", ()),
            identity_margin_px=float(
                follow_config.get("_opening_identity_margin_px", 0.0)
            ),
            mouth_rim_only=bool(follow_config.get("opening_mouth_rim_only", False)),
            bilateral_rim_only=bool(follow_config.get("opening_bilateral_rim_only", False)),
        )
        if float(precise.confidence) >= float(
            follow_config.get("opening_minimum_confidence", 0.20)
        ):
            return precise
        raise RuntimeError("high-view rim confidence is below the minimum")
    except RuntimeError:
        if not bool(follow_config.get("opening_hough_fallback", True)):
            raise
    fallback = _detect_identity_bounded_hough_circle(
        image,
        expected_center,
        pitch,
        perception_config,
        follow_config,
    )
    # Hough is deliberately only a recovery path.  In an oblique view a red
    # rack wall can produce a circle with excellent geometry but no tube
    # evidence.  When V2 enables this guard, require configured tube-colour
    # support around the returned radius before the candidate enters the
    # existing multi-frame identity consensus.  A zero threshold preserves
    # the V1 compatibility behaviour.
    minimum_red_fraction = float(
        follow_config.get("opening_hough_min_red_fraction", 0.0)
    )
    if not np.isfinite(minimum_red_fraction) or not 0.0 <= minimum_red_fraction <= 1.0:
        raise RuntimeError("invalid high-view Hough tube-colour threshold")
    if minimum_red_fraction > 0.0:
        hue_ranges = perception_config.get("tube_hue_ranges", ())
        if not hue_ranges:
            raise RuntimeError(
                "high-view Hough tube-colour guard requires tube hue ranges"
            )
        radius = fallback.radius_px
        if radius is None or not np.isfinite(float(radius)):
            raise RuntimeError(
                "high-view Hough tube-colour guard requires a circle radius"
            )
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        red_fraction = _tube_color_fraction(
            hsv,
            fallback.center,
            max(2, int(round(float(radius)))),
            hue_ranges,
            int(perception_config.get("tube_min_saturation", 100)),
        )
        if red_fraction < minimum_red_fraction:
            raise RuntimeError(
                "high-view Hough candidate lacks tube-colour evidence: "
                f"{red_fraction:.3f} < {minimum_red_fraction:.3f}"
            )
    return fallback


def _detect_observation_slot_opening(
    image: np.ndarray,
    expected_center: np.ndarray,
    pitch_px: float,
    perception_config,
    follow_config,
) -> LocalTubeObservation:
    """Snap one semantic observation slot to its unique physical opening."""
    observation_config = dict(follow_config)
    observation_config["opening_identity_max_pitch_fraction"] = float(
        perception_config.get(
            "observation_opening_identity_max_pitch_fraction",
            0.72,
        )
    )
    observation_config["opening_minimum_confidence"] = float(
        perception_config.get(
            "observation_opening_minimum_confidence",
            0.35,
        )
    )
    observation = _detect_identity_bounded_fused_opening(
        image,
        expected_center,
        pitch_px,
        perception_config,
        observation_config,
    )
    if bool(
        perception_config.get(
            "observation_opening_require_single_candidate",
            True,
        )
    ) and int(observation.candidate_count) != 1:
        raise RuntimeError(
            "observation-slot refinement is ambiguous: retained "
            f"{observation.candidate_count} tube-opening candidates"
        )
    return observation


def _recover_requested_observation_slot(
    frame,
    scene: SceneObservation,
    box_id: int,
    slot: str,
    perception_config,
    follow_config,
    diagnostic_directory: Path | None = None,
) -> SceneObservation:
    """Recover only the requested source slot after a sparse false negative.

    The full observation detector remains authoritative for the inventory.  A
    V2 run may already know which source slot the operator requested, so an
    empty result for that one slot can be checked in the same median image
    with a small identity-bounded opening detector.  The recovery is accepted
    only for one scored physical opening (at most three duplicate proposals)
    with red-ring support; it never fills other cells or performs another
    camera capture.
    """
    if not bool(
        perception_config.get("_v2_requested_slot_recovery_enabled", False)
    ):
        return scene
    grid = scene.grids.get(int(box_id))
    selected = None if grid is None else grid.slots.get(str(slot))
    if grid is None or selected is None or bool(selected.occupied):
        return scene

    centers = {
        name: np.asarray(item.grid_center, dtype=np.float64)
        for name, item in grid.slots.items()
    }
    expected_center = np.asarray(selected.grid_center, dtype=np.float64)
    try:
        pitch = semantic_slot_pitch_px(centers, str(slot))
        identity_fraction = float(
            perception_config.get(
                "_v2_requested_slot_recovery_identity_max_pitch_fraction",
                0.30,
            )
        )
        minimum_confidence = float(
            perception_config.get(
                "_v2_requested_slot_recovery_min_confidence", 0.45
            )
        )
        minimum_red_fraction = float(
            perception_config.get(
                "_v2_requested_slot_recovery_min_red_fraction", 0.35
            )
        )
        if not 0.10 <= identity_fraction < 0.50:
            raise RuntimeError("requested-slot identity gate is invalid")
        if not 0.0 <= minimum_confidence <= 1.0:
            raise RuntimeError("requested-slot confidence gate is invalid")
        if not 0.0 <= minimum_red_fraction <= 1.0:
            raise RuntimeError("requested-slot red gate is invalid")

        recovery_perception = dict(perception_config)
        recovery_perception[
            "observation_opening_identity_max_pitch_fraction"
        ] = identity_fraction
        recovery_perception["observation_opening_minimum_confidence"] = (
            minimum_confidence
        )
        # Hough and red-contour proposals often describe the same physical
        # mouth with slightly different centres in an oblique rack view.  The
        # full inventory keeps the conservative single-candidate rule; this
        # requested-slot pass lets the fused scorer collapse those proposals
        # while retaining the tighter identity gate and colour guard below.
        recovery_perception["observation_opening_require_single_candidate"] = (
            False
        )
        opening = _detect_observation_slot_opening(
            frame.color,
            expected_center,
            float(pitch),
            recovery_perception,
            follow_config,
        )
        if not 1 <= int(opening.candidate_count) <= 3:
            raise RuntimeError(
                "requested-slot recovery retained too many opening candidates: "
                f"{opening.candidate_count}"
            )
        if float(opening.confidence) < minimum_confidence:
            raise RuntimeError("requested-slot recovery confidence is too low")
        radius = max(
            3,
            int(round(
                float(opening.radius_px)
                if opening.radius_px is not None
                else 0.30 * float(pitch)
            )),
        )
        hsv = cv2.cvtColor(frame.color, cv2.COLOR_BGR2HSV)
        red_fraction = _tube_color_fraction(
            hsv,
            opening.center,
            radius,
            perception_config["tube_hue_ranges"],
            int(perception_config["tube_min_saturation"]),
        )
        if red_fraction < minimum_red_fraction:
            raise RuntimeError(
                "requested-slot recovery lacks red evidence: "
                f"{red_fraction:.3f} < {minimum_red_fraction:.3f}"
            )
    except (RuntimeError, KeyError, TypeError, ValueError) as error:
        if diagnostic_directory is not None:
            try:
                (diagnostic_directory / "requested_slot_recovery.json").write_text(
                    json.dumps(
                        {
                            "status": "rejected",
                            "box": int(box_id),
                            "slot": str(slot),
                            "reason": str(error),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            except OSError:
                pass
        return scene

    recovered = replace(
        selected,
        tube_center=tuple(float(value) for value in opening.center),
        occupied=True,
        local_score=max(float(selected.local_score), float(opening.confidence)),
        tube_color_fraction=float(red_fraction),
    )
    slots = dict(grid.slots)
    slots[str(slot)] = recovered
    grids = dict(scene.grids)
    grids[int(box_id)] = replace(grid, slots=slots)
    recovered_scene = replace(scene, grids=grids)
    if diagnostic_directory is not None:
        try:
            (diagnostic_directory / "requested_slot_recovery.json").write_text(
                json.dumps(
                    {
                        "status": "accepted",
                        "box": int(box_id),
                        "slot": str(slot),
                        "grid_center": [float(value) for value in expected_center],
                        "opening_center": [
                            float(value) for value in opening.center
                        ],
                        "confidence": float(opening.confidence),
                        "red_fraction": float(red_fraction),
                        "pitch_px": float(pitch),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
    return recovered_scene


class _LiveIdentityTracker:
    """Track one observation-locked tube and re-fit its rim every frame."""

    def __init__(
        self,
        camera: WristCamera,
        frame,
        target_center,
        target_slot: str,
        follow_config,
        perception_config,
        show_preview: bool,
        label: str,
        rack_centers=None,
        rack_quadrilateral=None,
        initial_radius_px: float | None = None,
    ) -> None:
        self.camera = camera
        self.frame = frame
        self.target_slot = str(target_slot)
        self.target_center = np.asarray(target_center, dtype=np.float64).copy()
        self.config = follow_config
        self.perception_config = perception_config
        self.show_preview = bool(show_preview)
        self.label = str(label)
        self.rack_centers = (
            None
            if rack_centers is None
            else {
                str(name): np.asarray(center, dtype=np.float64).copy()
                for name, center in rack_centers.items()
            }
        )
        self.rack_quadrilateral = (
            None
            if rack_quadrilateral is None
            else np.asarray(rack_quadrilateral, dtype=np.float64).copy()
        )
        self.target_pitch_px = 16.0
        if self.rack_centers is not None and self.target_slot in self.rack_centers:
            self.target_pitch_px = semantic_slot_pitch_px(
                self.rack_centers,
                self.target_slot,
            )
        self.initial_target_pitch_px = float(self.target_pitch_px)
        initial_radius = (
            0.36 * self.target_pitch_px
            if initial_radius_px is None
            else float(initial_radius_px)
        )
        if not np.isfinite(initial_radius) or initial_radius <= 0.0:
            raise ValueError("initial target radius must be positive and finite")
        self.radius_pitch_ratio = float(
            np.clip(initial_radius / self.target_pitch_px, 0.18, 0.68)
        )
        self.target_radius_px = self.radius_pitch_ratio * self.target_pitch_px
        # The plane model carries the large image motion.  Fusion contributes
        # only this slowly varying local offset, so inner/outer-ring switches
        # cannot make the displayed E2 center jump from frame to frame.
        self.fusion_residual_px = np.zeros(2, dtype=np.float64)
        self.fusion_gate_rejections = 0
        self.updates = 0
        self.plane_updates = 0
        self.plane_misses = 0
        self.consecutive_plane_misses = 0
        self.flow_retries = 0
        self.opening_only_updates = 0
        self.opening_updates = 0
        self.opening_misses = 0
        self.local_identity_updates = 0
        self.local_identity_misses = 0
        self.consecutive_local_identity_misses = 0
        self.plane_local_disagreements = 0
        self.last_points = 0
        self.last_report = 0.0
        self.failure: RuntimeError | None = None

    def update(self) -> None:
        """Capture one frame and keep preview responsive after identity loss."""
        self.update_frame(self.camera.capture())

    def update_frame(self, next_frame) -> None:
        """Advance one supplied frame while preserving a responsive preview."""
        if self.failure is not None:
            self.frame = next_frame
            _show_identity_preview(
                self.show_preview,
                self.frame.color,
                self.target_center,
                f"TRACKING LOST {self.label} - motion finishing",
                radius_px=self.target_radius_px,
            )
            return
        try:
            self.last_points = self.advance(next_frame)
        except RuntimeError as error:
            # The joint command is already in flight and the hardware helper
            # cannot cancel it safely.  Remember the first identity failure,
            # but continue consuming frames so the operator preview does not
            # freeze while the commanded move finishes.  The caller raises
            # this saved error before using the target for any servo command.
            self.failure = error
            self.last_points = 0
            self.frame = next_frame
            print(f"live {self.label} tracking lost: {error}", flush=True)
            _show_identity_preview(
                self.show_preview,
                self.frame.color,
                self.target_center,
                f"TRACKING LOST {self.label} - motion finishing",
                radius_px=self.target_radius_px,
            )

    def raise_if_failed(self) -> None:
        """Refuse all downstream motion after uncertain target propagation."""
        if self.failure is not None:
            raise RuntimeError(str(self.failure)) from self.failure

    def validate_motion_identity(self) -> None:
        """Require enough independent local confirmations of the rack track."""
        self.raise_if_failed()
        if not bool(
            self.config.get("rack_track_require_local_consensus", False)
        ):
            return
        minimum_updates = int(
            self.config.get("rack_track_local_validation_min_updates", 5)
        )
        if self.updates < minimum_updates:
            raise RuntimeError(
                "live target received too few visual updates for identity "
                f"validation: {self.updates} < {minimum_updates}"
            )
        confirmation_fraction = self.local_identity_updates / max(
            self.updates, 1
        )
        minimum_fraction = float(
            self.config.get(
                "rack_track_min_local_confirmation_fraction",
                0.55,
            )
        )
        if confirmation_fraction < minimum_fraction:
            raise RuntimeError(
                f"locked {self.target_slot} local-flow confirmation was "
                f"{confirmation_fraction:.3f}; minimum is "
                f"{minimum_fraction:.3f}"
            )

    def advance(self, next_frame) -> int:
        """Propagate the semantic rack slot, then re-fit that tube rim."""
        previous_center = self.target_center.copy()
        previous_semantic_center = (
            previous_center.copy()
            if self.rack_centers is None
            or self.target_slot not in self.rack_centers
            else np.asarray(
                self.rack_centers[self.target_slot],
                dtype=np.float64,
            ).copy()
        )
        track = None
        flow_errors = []
        plane_track = None
        previous_filtered_pitch = float(self.target_pitch_px)
        allowed_frame_jump = float(
            self.config.get("target_frame_jump_max_px", 12.0)
        )
        if (
            self.rack_centers is not None
            and self.rack_quadrilateral is not None
            and self.target_slot in self.rack_centers
        ):
            try:
                previous_pitch = semantic_slot_pitch_px(
                    self.rack_centers,
                    self.target_slot,
                )
                plane_track = track_planar_grid(
                    self.frame.color,
                    next_frame.color,
                    self.rack_centers,
                    self.rack_quadrilateral,
                    int(self.config.get("rack_track_min_points", 20)),
                    float(self.config.get("rack_track_lk_error_max", 50.0)),
                    float(
                        self.config.get("rack_track_reprojection_error_px", 3.0)
                    ),
                )
                plane_center = np.asarray(
                    plane_track.centers[self.target_slot], dtype=np.float64
                )
                current_pitch = semantic_slot_pitch_px(
                    plane_track.centers,
                    self.target_slot,
                )
                frame_pitch_ratio = current_pitch / max(
                    previous_pitch, 1e-6
                )
                minimum_frame_ratio = float(
                    self.config.get("rack_track_pitch_ratio_min", 0.50)
                )
                maximum_frame_ratio = float(
                    self.config.get("rack_track_pitch_ratio_max", 2.00)
                )
                cumulative_pitch_ratio = (
                    current_pitch / self.initial_target_pitch_px
                )
                minimum_cumulative_ratio = float(
                    self.config.get(
                        "rack_track_cumulative_pitch_ratio_min", 0.35
                    )
                )
                maximum_cumulative_ratio = float(
                    self.config.get(
                        "rack_track_cumulative_pitch_ratio_max", 6.00
                    )
                )
                if not (
                    minimum_frame_ratio
                    <= frame_pitch_ratio
                    <= maximum_frame_ratio
                ):
                    raise RuntimeError(
                        "rack-plane pitch changed implausibly in one frame: "
                        f"ratio={frame_pitch_ratio:.3f}, allowed="
                        "[%.3f, %.3f]"
                        % (minimum_frame_ratio, maximum_frame_ratio)
                    )
                if not (
                    minimum_cumulative_ratio
                    <= cumulative_pitch_ratio
                    <= maximum_cumulative_ratio
                ):
                    raise RuntimeError(
                        "rack-plane cumulative pitch left the identity gate: "
                        f"initial={self.initial_target_pitch_px:.2f}px "
                        f"current={current_pitch:.2f}px "
                        f"ratio={cumulative_pitch_ratio:.3f}"
                    )
                allowed_frame_jump = max(
                    allowed_frame_jump,
                    float(
                        self.config.get(
                            "rack_track_max_pitch_fraction",
                            0.85,
                        )
                    )
                    * previous_pitch,
                )
                plane_jump = float(np.linalg.norm(plane_center - previous_center))
                if plane_jump > allowed_frame_jump:
                    raise RuntimeError(
                        "rack-plane target motion crossed the one-slot gate: "
                        f"{plane_jump:.2f} px > {allowed_frame_jump:.2f} px"
                    )
                track = TargetTrack(
                    center=plane_center,
                    delta=plane_center - previous_center,
                    points=int(plane_track.points),
                )
                self.plane_updates += 1
                self.consecutive_plane_misses = 0
                pitch_step_fraction = float(
                    self.config.get("fusion_pitch_step_max_fraction", 0.10)
                )
                pitch_step = pitch_step_fraction * self.target_pitch_px
                pitch_delta = float(
                    np.clip(
                        current_pitch - self.target_pitch_px,
                        -pitch_step,
                        pitch_step,
                    )
                )
                if abs(current_pitch - self.target_pitch_px) > pitch_step:
                    self.fusion_gate_rejections += 1
                pitch_alpha = float(
                    self.config.get("fusion_pitch_filter_alpha", 0.30)
                )
                self.target_pitch_px += pitch_alpha * pitch_delta
            except RuntimeError as error:
                plane_track = None
                self.plane_misses += 1
                self.consecutive_plane_misses += 1
                flow_errors.append(f"rack-plane: {error}")
                maximum_misses = int(
                    self.config.get("rack_track_max_consecutive_misses", 4)
                )
                if self.consecutive_plane_misses > maximum_misses:
                    raise RuntimeError(
                        f"rack-plane {self.target_slot} identity anchor was lost for "
                        f"{self.consecutive_plane_misses} consecutive frames; "
                        "refusing cumulative local-flow drift"
                    ) from error
        flow_attempts = (
            (
                "flow",
                int(self.config["target_flow_roi_radius_px"]),
                int(self.config["target_flow_min_points"]),
            ),
            (
                "flow-retry",
                int(
                    self.config.get(
                        "target_flow_retry_roi_radius_px",
                        self.config["target_flow_roi_radius_px"],
                    )
                ),
                int(
                    self.config.get(
                        "target_flow_retry_min_points",
                        self.config["target_flow_min_points"],
                    )
                ),
            ),
        )
        require_local_consensus = bool(
            self.config.get("rack_track_require_local_consensus", False)
        )
        local_track = None
        local_method = "flow"
        if track is None or require_local_consensus:
            for attempt, roi_radius, minimum_points in flow_attempts:
                try:
                    local_track = track_target_center(
                        self.frame.color,
                        next_frame.color,
                        self.target_center,
                        roi_radius,
                        minimum_points,
                        float(self.config["target_flow_max_jump_px"]),
                        float(self.config["target_flow_lk_error_max"]),
                        not require_local_consensus,
                    )
                    local_method = attempt
                    if attempt == "flow-retry":
                        self.flow_retries += 1
                    break
                except RuntimeError as error:
                    flow_errors.append(f"{attempt}: {error}")
        method = "rack-plane" if track is not None else local_method
        if plane_track is not None and require_local_consensus:
            if local_track is None:
                self.local_identity_misses += 1
                self.consecutive_local_identity_misses += 1
                maximum_local_misses = int(
                    self.config.get(
                        "rack_track_max_consecutive_local_misses",
                        4,
                    )
                )
                if (
                    self.consecutive_local_identity_misses
                    > maximum_local_misses
                ):
                    raise RuntimeError(
                        f"locked {self.target_slot} local identity flow was "
                        "lost for "
                        f"{self.consecutive_local_identity_misses} "
                        "consecutive frames"
                    )
                method = "rack-plane/local-missing"
            else:
                self.local_identity_updates += 1
                self.consecutive_local_identity_misses = 0
                plane_center = np.asarray(
                    plane_track.centers[self.target_slot],
                    dtype=np.float64,
                )
                local_center = np.asarray(
                    local_track.center,
                    dtype=np.float64,
                )
                local_semantic_center = (
                    previous_semantic_center
                    + np.asarray(local_track.delta, dtype=np.float64)
                )
                disagreement = float(
                    np.linalg.norm(plane_center - local_semantic_center)
                )
                disagreement_limit = float(
                    self.config.get(
                        "rack_track_local_consensus_max_pitch_fraction",
                        0.30,
                    )
                ) * previous_filtered_pitch
                if disagreement > disagreement_limit:
                    # The complete rack is repetitive and its homography can
                    # slip by one cell while remaining numerically plausible.
                    # The independently tracked target patch keeps the
                    # original semantic tube; translate the semantic lattice
                    # with that local motion instead of accepting the slip.
                    self.plane_updates -= 1
                    self.plane_misses += 1
                    self.plane_local_disagreements += 1
                    self.target_pitch_px = previous_filtered_pitch
                    plane_track = None
                    track = local_track
                    method = f"{local_method}/plane-rejected"
                else:
                    # Anchor the full semantic lattice to the independently
                    # tracked tube so small homography bias cannot accumulate
                    # over a fast multi-second move.
                    correction = local_semantic_center - plane_center
                    plane_track = PlanarGridTrack(
                        centers={
                            name: np.asarray(center, dtype=np.float64)
                            + correction
                            for name, center in plane_track.centers.items()
                        },
                        quadrilateral=(
                            np.asarray(
                                plane_track.quadrilateral,
                                dtype=np.float64,
                            )
                            + correction
                        ),
                        homography=plane_track.homography,
                        points=plane_track.points,
                    )
                    track = TargetTrack(
                        center=local_semantic_center,
                        delta=(
                            local_semantic_center - previous_semantic_center
                        ),
                        points=min(
                            int(plane_track.points),
                            int(local_track.points),
                        ),
                    )
                    method = f"rack-plane+{local_method}"
        elif track is None and local_track is not None:
            track = local_track
            self.local_identity_updates += 1
            self.consecutive_local_identity_misses = 0
        predicted_center = (
            previous_center
            if track is None
            else np.asarray(track.center, dtype=np.float64)
        )
        try:
            opening = _detect_identity_bounded_fused_opening(
                next_frame.color,
                predicted_center,
                self.target_pitch_px,
                self.perception_config,
                self.config,
            )
            opening_center = np.asarray(opening.center, dtype=np.float64)
            raw_residual = opening_center - predicted_center
            residual_limit = float(
                self.config.get("fusion_residual_max_pitch_fraction", 0.32)
            ) * self.target_pitch_px
            residual_step_limit = float(
                self.config.get("fusion_residual_step_pitch_fraction", 0.16)
            ) * self.target_pitch_px
            center_alpha = float(
                self.config.get("fusion_center_filter_alpha", 0.22)
            )
            if plane_track is not None:
                residual_delta = raw_residual - self.fusion_residual_px
                residual_delta_norm = float(np.linalg.norm(residual_delta))
                if residual_delta_norm > residual_step_limit:
                    residual_delta *= residual_step_limit / residual_delta_norm
                    self.fusion_gate_rejections += 1
                    method = f"{method}+fusion-clamped"
                else:
                    method = f"{method}+fusion"
                self.fusion_residual_px += center_alpha * residual_delta
                residual_norm = float(np.linalg.norm(self.fusion_residual_px))
                if residual_norm > residual_limit:
                    self.fusion_residual_px *= residual_limit / residual_norm
                    self.fusion_gate_rejections += 1
                filtered_center = predicted_center + self.fusion_residual_px
            else:
                # Local-flow fallback already carries the previous correction.
                # Blend only this frame's residual to avoid applying the
                # persistent plane-relative residual twice.
                residual_norm = float(np.linalg.norm(raw_residual))
                if residual_norm > residual_limit:
                    raw_residual *= residual_limit / residual_norm
                    self.fusion_gate_rejections += 1
                filtered_center = predicted_center + center_alpha * raw_residual
                if track is None:
                    self.opening_only_updates += 1
                    method = "fusion-only-filtered"
                else:
                    method = f"{method}+fusion-filtered"
            frame_jump = float(np.linalg.norm(filtered_center - previous_center))
            if frame_jump > allowed_frame_jump:
                raise RuntimeError(
                    "filtered fusion center crossed the frame displacement gate: "
                    f"{frame_jump:.2f} px > {allowed_frame_jump:.2f} px"
                )
            self.target_center = filtered_center
            self.opening_updates += 1

            if opening.radius_px is not None:
                measured_ratio = float(opening.radius_px) / self.target_pitch_px
                ratio_min = float(
                    self.config.get("fusion_radius_pitch_ratio_min", 0.18)
                )
                ratio_max = float(
                    self.config.get("fusion_radius_pitch_ratio_max", 0.68)
                )
                if ratio_min <= measured_ratio <= ratio_max:
                    radius_step = float(
                        self.config.get("fusion_radius_ratio_step_max", 0.10)
                    )
                    radius_delta = float(
                        np.clip(
                            measured_ratio - self.radius_pitch_ratio,
                            -radius_step,
                            radius_step,
                        )
                    )
                    if abs(measured_ratio - self.radius_pitch_ratio) > radius_step:
                        self.fusion_gate_rejections += 1
                    radius_alpha = float(
                        self.config.get("fusion_radius_filter_alpha", 0.15)
                    )
                    self.radius_pitch_ratio += radius_alpha * radius_delta
                else:
                    self.fusion_gate_rejections += 1
            self.target_radius_px = (
                self.radius_pitch_ratio * self.target_pitch_px
            )
        except RuntimeError as opening_error:
            # The rack-plane prediction preserves identity through a blurred
            # frame. A real opening measurement will snap the display and
            # servo centre back onto that same slot when it becomes visible.
            if track is None:
                details = "; ".join(flow_errors)
                raise RuntimeError(
                    f"locked {self.target_slot} could not be propagated: "
                    f"{details}; fusion-only: {opening_error}"
                ) from opening_error
            self.target_center = np.asarray(track.center, dtype=np.float64)
            if plane_track is not None:
                self.target_center += self.fusion_residual_px
            self.target_radius_px = (
                self.radius_pitch_ratio * self.target_pitch_px
            )
            self.opening_misses += 1
            method = f"{method}/fusion-held"
        height, width = next_frame.color.shape[:2]
        margin = int(self.config["image_margin_px"])
        if not (
            margin <= self.target_center[0] < width - margin
            and margin <= self.target_center[1] < height - margin
        ):
            raise RuntimeError(
                "observation-locked target left the usable D435 field at "
                f"{self.target_center.tolist()}"
            )
        if plane_track is not None:
            # Keep the semantic rack trajectory independent of the local
            # fusion measurement. Feeding the measured opening back into the
            # E2 grid point made a sequence of individually identity-safe
            # corrections accumulate until E2 walked into E3/E4.
            self.rack_centers = plane_track.centers
            self.rack_quadrilateral = plane_track.quadrilateral
        elif self.rack_centers is not None and self.rack_quadrilateral is not None:
            # Preserve approximate frame consistency through a rare planar
            # fallback. Use the motion-model delta, not the fusion residual,
            # so local circle fitting cannot change semantic slot identity.
            model_delta = (
                self.target_center - previous_center
                if track is None
                else np.asarray(track.delta, dtype=np.float64)
            )
            self.rack_centers = {
                name: np.asarray(center, dtype=np.float64) + model_delta
                for name, center in self.rack_centers.items()
            }
            self.rack_quadrilateral = self.rack_quadrilateral + model_delta
        self.frame = next_frame
        self.updates += 1
        _show_identity_preview(
            self.show_preview,
            self.frame.color,
            self.target_center,
            f"LIVE LOCK {self.label} frame={self.updates}",
            radius_px=self.target_radius_px,
        )
        now = time.monotonic()
        if now - self.last_report >= 1.0:
            print(
                "live target %s: center=[%.1f, %.1f] px points=%d frame=%d "
                "method=%s radius=%.1fpx pitch=%.1fpx plane_ok=%d "
                "plane_miss=%d retry=%d "
                "local_ok=%d local_miss=%d plane_disagree=%d "
                "fusion_only=%d fusion_ok=%d fusion_miss=%d "
                "residual=[%.2f,%.2f]px radius_ratio=%.3f gates=%d"
                % (
                    self.label,
                    self.target_center[0],
                    self.target_center[1],
                    0 if track is None else track.points,
                    self.updates,
                    method,
                    self.target_radius_px,
                    self.target_pitch_px,
                    self.plane_updates,
                    self.plane_misses,
                    self.flow_retries,
                    self.local_identity_updates,
                    self.local_identity_misses,
                    self.plane_local_disagreements,
                    self.opening_only_updates,
                    self.opening_updates,
                    self.opening_misses,
                    self.fusion_residual_px[0],
                    self.fusion_residual_px[1],
                    self.radius_pitch_ratio,
                    self.fusion_gate_rejections,
                ),
                flush=True,
            )
            self.last_report = now
        return 0 if track is None else int(track.points)


class _TapirIdentityTracker:
    """Track the observation-selected tube with causal learned point tracks."""

    def __init__(
        self,
        camera: WristCamera,
        frame,
        target_center,
        target_slot: str,
        follow_config,
        perception_config,
        show_preview: bool,
        label: str,
        rack_centers=None,
        rack_quadrilateral=None,
        initial_radius_px: float | None = None,
        checkpoint_path=None,
        preloaded_tracker: TapirPointTracker | None = None,
        worker=None,
    ) -> None:
        self.worker = worker
        self.camera = camera
        self.frame = frame
        self.target_slot = str(target_slot)
        self.target_center = np.asarray(target_center, dtype=np.float64).copy()
        self.config = follow_config
        self.perception_config = perception_config
        # OpenCV windows belong to the motion caller, never the CUDA worker.
        self.show_preview = bool(show_preview) and worker is None
        self.label = str(label)
        # TAPIR is excellent at short-term texture propagation, but a rack
        # contains many near-identical tube mouths.  Keep the registered rack
        # lattice as a second, semantic identity channel so a plausible TAPIR
        # constellation cannot silently switch to a neighbouring cell.
        self.rack_centers = (
            None
            if rack_centers is None
            else {
                str(name): np.asarray(center, dtype=np.float64).copy()
                for name, center in rack_centers.items()
            }
        )
        self.rack_quadrilateral = (
            None
            if rack_quadrilateral is None
            else np.asarray(rack_quadrilateral, dtype=np.float64).copy()
        )
        self.semantic_anchor_updates = 0
        self.semantic_anchor_misses = 0
        self.semantic_anchor_rejections = 0
        self.semantic_recoveries = 0
        self.consecutive_semantic_recoveries = 0
        self.semantic_anchor_error: str | None = None
        self.tracking_diagnostics: list[dict] = []
        self.tracking_diagnostic_frames: list[tuple[int, np.ndarray]] = []
        self.target_pitch_px = 16.0
        if rack_centers is not None and self.target_slot in rack_centers:
            self.target_pitch_px = semantic_slot_pitch_px(
                rack_centers,
                self.target_slot,
            )
        self.initial_target_pitch_px = float(self.target_pitch_px)
        initial_radius = (
            0.36 * self.target_pitch_px
            if initial_radius_px is None
            else float(initial_radius_px)
        )
        self.initial_target_radius_px = initial_radius
        self.target_radius_px = initial_radius
        self.target_ellipse_axes_px: tuple[float, float] | None = None
        self.target_ellipse_angle_deg: float | None = None
        self.updates = 0
        self.last_points = 0
        self.last_report = 0.0
        self.last_visible_fraction = 1.0
        self.last_confidence = 1.0
        self.last_inference_ms = 0.0
        self.last_scale = 1.0
        self.scale_grace_count = 0
        self.last_scale_grace_used = False
        self.anchor_epoch = 0
        self.updates_since_anchor = 0
        self.motion_processing = False
        self.pending_reanchor_reason: str | None = None
        self.last_motion_delta_px = np.zeros(2, dtype=np.float64)
        self.detector_recoveries = 0
        self.consecutive_detector_recoveries = 0
        self.consecutive_flow_recovery_holds = 0
        self.close_detector_mode = False
        self.close_detector_updates = 0
        self.close_detector_consecutive_misses = 0
        self.close_detector_handoff_pitch_px = 0.0
        self.close_detector_cumulative_refinement_px = np.zeros(
            2,
            dtype=np.float64,
        )
        self.close_detector_anchor_center_px = self.target_center.copy()
        self.close_detector_flow_anchor_center_px = self.target_center.copy()
        self.close_detector_high_confidence_frames = 0
        self.close_detector_confidence_window: list[bool] = []
        self.close_detector_last_expected_center_px = self.target_center.copy()
        self.close_detector_last_measured_center_px = self.target_center.copy()
        self.close_detector_last_flow_anchor_px = self.target_center.copy()
        self.close_detector_last_detection_accepted = False
        self.close_detector_last_frame_residual_px = 0.0
        self.consecutive_slow_frames = 0
        self.fusion_updates = 0
        self.fusion_misses = 0
        self.failure: RuntimeError | None = None
        tapir_config = dict(follow_config.get("tapir") or {})
        model_path = (
            checkpoint_path
            if checkpoint_path is not None
            else tapir_config.get("checkpoint_path", DEFAULT_TAPIR_CHECKPOINT)
        )
        self.tracker = preloaded_tracker
        if self.tracker is None:
            print(
                "Loading calibration-free causal TAPIR tracker on CUDA; arm "
                "motion remains disabled during model load and benchmark...",
                flush=True,
            )
            self.tracker = TapirPointTracker(model_path, tapir_config)
            run_benchmark = True
        else:
            print(
                "Binding the preloaded TAPIR model to the observation-locked "
                f"{self.label} target...",
                flush=True,
            )
            run_benchmark = False
        benchmark_fps = self.tracker.initialize(
            frame.color,
            self.target_center,
            initial_radius,
            run_benchmark=run_benchmark,
        )
        if not run_benchmark:
            benchmark_fps = float(self.tracker.last_benchmark_fps or 0.0)
        print(
            "TAPIR real-time preflight PASS: device=%s measured=%.2f FPS "
            "required=%.2f FPS peak_memory=%.1fMB queries=%d input=%dx%d"
            % (
                self.tracker.device_description,
                benchmark_fps,
                float(tapir_config.get("minimum_fps", 15.0)),
                float(self.tracker.last_peak_memory_mb or 0.0),
                len(self.tracker.initial_points),
                self.tracker.model_width,
                self.tracker.model_height,
            ),
            flush=True,
        )

    def _track_semantic_anchor(self, next_frame):
        """Confirm rack-plane propagation with independent local tube flow."""
        self.semantic_motion_diagnostics = {}
        rack_centers = getattr(self, "rack_centers", None)
        rack_quadrilateral = getattr(self, "rack_quadrilateral", None)
        if (
            rack_centers is None
            or rack_quadrilateral is None
            or self.target_slot not in rack_centers
        ):
            return None
        try:
            previous_pitch = semantic_slot_pitch_px(
                rack_centers,
                self.target_slot,
            )
            result = track_planar_grid(
                self.frame.color,
                next_frame.color,
                rack_centers,
                rack_quadrilateral,
                int(self.config.get("rack_track_min_points", 20)),
                float(self.config.get("rack_track_lk_error_max", 50.0)),
                float(
                    self.config.get("rack_track_reprojection_error_px", 3.0)
                ),
            )
            center = np.asarray(
                result.centers[self.target_slot], dtype=np.float64
            )
            current_pitch = semantic_slot_pitch_px(
                result.centers,
                self.target_slot,
            )
            ratio = current_pitch / max(previous_pitch, 1e-6)
            minimum_ratio = float(
                self.config.get("tapir_semantic_pitch_ratio_min", 0.80)
            )
            maximum_ratio = float(
                self.config.get("tapir_semantic_pitch_ratio_max", 1.25)
            )
            constraints_only = self._uses_identity_constraints()
            if not np.isfinite(current_pitch) or current_pitch <= 0:
                raise RuntimeError("semantic rack pitch is invalid")
            if not constraints_only and not minimum_ratio <= ratio <= maximum_ratio:
                raise RuntimeError(
                    "semantic rack pitch changed too much in one frame: "
                    f"ratio={ratio:.3f} allowed="
                    f"[{minimum_ratio:.3f}, {maximum_ratio:.3f}]"
                )
            maximum_jump = float(
                self.config.get("tapir_semantic_max_jump_pitch_fraction", 0.90)
            ) * previous_pitch
            if not constraints_only and float(
                np.linalg.norm(center - self.target_center)
            ) > max(
                12.0, maximum_jump
            ):
                raise RuntimeError(
                    "semantic rack slot crossed the one-frame identity gate"
                )
            residual = self.target_center - np.asarray(
                rack_centers[self.target_slot], dtype=np.float64
            )
            expected = center + residual
            limit = float(
                self.config.get("tapir_semantic_local_consensus_fraction", 0.25)
            ) * (
                min(previous_pitch, current_pitch)
                if constraints_only else current_pitch
            )
            local_options = {"refine_center": False}
            if constraints_only:
                # Project the physical mouth offset as well as the cell.
                # Compare estimates in this image, not across moving views.
                expected = cv2.perspectiveTransform(
                    self.target_center.reshape(1, 1, 2).astype(np.float64),
                    np.asarray(result.homography, dtype=np.float64),
                ).reshape(2)
                self.semantic_motion_diagnostics = {
                    "rack_motion_px": float(
                        np.linalg.norm(expected - self.target_center)
                    ),
                    "expected_center_px": expected.tolist(),
                    "relative_limit_px": limit,
                }
                local_options["expected_center_px"] = expected
            # Keep local flow independent of the rack prediction. A wrong
            # homography on repeated openings must fail this residual check.
            local = track_target_center(
                self.frame.color,
                next_frame.color,
                self.target_center,
                max(12, int(round(0.55 * previous_pitch))),
                int(self.config.get("tapir_semantic_local_min_points", 6)),
                limit if constraints_only else max(12.0, maximum_jump),
                float(self.config.get("target_flow_lk_error_max", 40.0)),
                **local_options,
            )
            local_center = np.asarray(local.center, dtype=np.float64)
            error = float(np.linalg.norm(local_center - expected))
            self.semantic_motion_diagnostics["relative_error_px"] = error
            if error > limit:
                raise RuntimeError(
                    "rack plane and local tube flow disagree: "
                    f"{error:.2f}/{limit:.2f}px"
                )
            self.semantic_anchor_updates += 1
            self.semantic_anchor_error = None
            return expected, float(current_pitch), result
        except (RuntimeError, KeyError, ValueError, TypeError) as error:
            self.semantic_anchor_misses += 1
            self.semantic_anchor_error = str(error)
            return None

    def _confirm_semantic_recovery(self, next_frame, anchor, error):
        """Require a visible same-slot mouth before repairing learned geometry."""
        if anchor is None:
            raise error
        tapir_config = dict(self.config.get("tapir") or {})
        constraints_only = self._uses_identity_constraints()
        if not constraints_only and not bool(
            tapir_config.get("tracking_detector_enabled", True)
        ):
            raise error
        maximum = int(tapir_config.get("semantic_recovery_max_consecutive", 2))
        if not constraints_only and self.consecutive_semantic_recoveries >= maximum:
            raise RuntimeError(
                "TAPIR repeatedly disagreed with the confirmed same-slot "
                "anchor; refusing further recovery: " + str(error)
            ) from error
        center, pitch, _ = anchor
        detector_config = dict(self.config)
        # A held tube mouth can be displaced from the rack-plane anchor by
        # the calibrated wrist offset during the raised-pose transition. Keep
        # the gate below half a pitch while allowing that bounded offset.
        detector_config["opening_identity_max_pitch_fraction"] = 0.35
        detector_config["opening_minimum_confidence"] = 0.55
        try:
            opening = _detect_identity_bounded_fused_opening(
                next_frame.color,
                center,
                pitch,
                self.perception_config,
                detector_config,
            )
            measured = np.asarray(opening.center, dtype=np.float64)
            shift = float(np.linalg.norm(measured - center))
            if (
                not np.isfinite(measured).all()
                or float(opening.confidence) < 0.55
                or shift > 0.35 * pitch
            ):
                raise RuntimeError("same-slot opening lacks bounded confidence")
        except RuntimeError as detector_error:
            raise RuntimeError(
                f"{error}; same-slot recovery not confirmed: {detector_error}"
            ) from detector_error
        return opening

    def _uses_identity_constraints(self) -> bool:
        """Keep legacy configurations while using slot evidence in V1.6."""
        return bool(
            (self.config.get("tapir") or {}).get("identity_constraints_only", False)
        )

    def _require_fresh_frame(self, frame, previous=None) -> None:
        """Reject old images and repeated captures, including while stopped."""
        maximum_age = float(
            (self.config.get("tapir") or {}).get("result_timeout_s", 0.25)
        )
        timestamp = float(getattr(frame, "timestamp", float("nan")))
        if (
            not np.isfinite(timestamp)
            or not 0 <= time.monotonic() - timestamp <= maximum_age
        ):
            raise RuntimeError("TAPIR tracking result has a stale camera frame")
        if previous is None:
            return
        previous_timestamp = float(getattr(previous, "timestamp", float("nan")))
        number = getattr(frame, "source_frame_number", None)
        previous_number = getattr(previous, "source_frame_number", None)
        if timestamp <= previous_timestamp or (
            number is not None and previous_number is not None
            and number <= previous_number
        ):
            raise RuntimeError("TAPIR tracking camera frame did not advance")

    def _commit_semantic_anchor(self, anchor, before_center, before_pitch):
        """Keep the plane lattice in the same frame as the current image."""
        if getattr(self, "rack_centers", None) is None:
            return
        if anchor is not None:
            result = anchor[2]
            self.rack_centers = {
                name: np.asarray(center, dtype=np.float64).copy()
                for name, center in result.centers.items()
            }
            self.rack_quadrilateral = np.asarray(
                result.quadrilateral, dtype=np.float64
            ).copy()
        else:
            # On a brief planar miss, align the lattice with the accepted
            # local motion; never retry LK using old-image coordinates.
            del before_pitch
            model_delta = self.target_center - before_center
            self.rack_centers = {
                name: np.asarray(center, dtype=np.float64) + model_delta
                for name, center in self.rack_centers.items()
            }
            self.rack_quadrilateral = self.rack_quadrilateral + model_delta

    @on_tracking_thread
    def update(self) -> None:
        """Capture and process one fresh camera frame."""
        self.update_frame(self.camera.capture())

    def motion_session(self) -> MotionTrackingSession:
        """Keep model work outside the motion feedback polling thread."""
        config = dict(self.config.get("tapir") or {})
        timeout = float(config.get("result_timeout_s", 0.25))
        return MotionTrackingSession(self.worker, self._motion_result, timeout)

    def _motion_result(self) -> TrackingResult:
        """Snapshot all fields together on the sole tracking owner thread."""
        started = time.monotonic()
        self.motion_processing = True
        try:
            self.update()
        finally:
            self.motion_processing = False
        self.raise_if_failed()
        debug = None
        if self.close_detector_mode:
            debug = {
                "expected": self.close_detector_last_expected_center_px.copy(),
                "measured": self.close_detector_last_measured_center_px.copy(),
                "anchor": self.close_detector_last_flow_anchor_px.copy(),
                "accepted": self.close_detector_last_detection_accepted,
                "residual": self.close_detector_last_frame_residual_px,
            }
        completed = time.monotonic()
        diagnostics = getattr(self, "tracking_diagnostics", [])
        if diagnostics:
            diagnostics[-1]["processing_ms"] = 1000.0 * (completed - started)
            diagnostics[-1]["camera_age_ms"] = 1000.0 * (
                completed - self.frame.timestamp
            )
        return TrackingResult(
            frame=self.frame,
            center=tuple(float(value) for value in self.target_center),
            radius_px=float(self.target_radius_px),
            points=self.last_points,
            completed_s=completed,
            processing_ms=1000.0 * (completed - started),
            inference_ms=self.last_inference_ms,
            close_debug=debug,
            reanchor_reason=getattr(self, "pending_reanchor_reason", None),
        )

    @on_tracking_thread
    def finish_motion_reanchor(self) -> None:
        """Rebind and check fresh frames only after a verified motion hold."""
        self.raise_if_failed()
        reason = self.pending_reanchor_reason
        if reason is None:
            return
        # Advance to the stopped view using the existing identity checks.
        # This may already perform the requested reanchor on that new frame.
        self.update()
        if self.pending_reanchor_reason is not None:
            self.reanchor_current_view(reason=reason)
        confirmed_center = self.target_center.copy()
        confirmation_limit = 0.25 * float(self.target_pitch_px)
        for _ in range(3):
            self.update()
            self.raise_if_failed()
            if self._uses_identity_constraints() and float(
                np.linalg.norm(self.target_center - confirmed_center)
            ) > confirmation_limit:
                raise RuntimeError("same-slot reanchor confirmation position drifted")
        self.validate_motion_identity()

    def _refresh_overlay_shape(self) -> None:
        """Refresh the displayed mouth ellipse at a bounded low rate."""
        tapir_config = dict(self.config.get("tapir") or {})
        if not bool(tapir_config.get("tracking_detector_enabled", True)):
            return
        interval = int(tapir_config.get("overlay_shape_refresh_interval", 5))
        if interval <= 0 or self.updates % interval:
            return
        pitch = float(self.target_pitch_px)
        if pitch < float(tapir_config.get("overlay_shape_min_pitch_px", 35.0)):
            return
        identity_fraction = float(
            self.config.get("opening_identity_max_pitch_fraction", 0.43)
        )
        minimum_radius = max(
            2,
            int(round(
                float(self.config.get("opening_min_radius_pitch_fraction", 0.16))
                * pitch
            )),
        )
        maximum_radius = max(
            minimum_radius + 2,
            int(round(
                float(self.config.get("opening_max_radius_pitch_fraction", 0.48))
                * pitch
            )),
        )
        search_radius = max(
            7,
            int(np.ceil(
                float(self.config.get("opening_search_max_pitch_fraction", 0.45))
                * pitch + maximum_radius + 4.0
            )),
        )
        try:
            opening = detect_precise_tube_rim_center(
                self.frame.color,
                tuple(self.target_center),
                search_radius,
                self.perception_config.get("tube_hue_ranges", ()),
                int(self.perception_config.get("tube_min_saturation", 100)),
                float(self.perception_config.get("tube_hough_param1", 70.0)),
                float(self.perception_config.get("tube_hough_param2", 7.0)),
                minimum_radius,
                maximum_radius,
                identity_radius_px=identity_fraction * pitch,
                minimum_inliers=int(
                    self.config.get("opening_rim_minimum_inliers", 14)
                ),
                minimum_arc_coverage_deg=float(
                    self.config.get("opening_rim_minimum_arc_deg", 135.0)
                ),
            )
        except (RuntimeError, KeyError, TypeError, ValueError):
            return
        if (
            opening.ellipse_axes_px is not None
            and float(opening.confidence)
            >= float(tapir_config.get("overlay_shape_min_confidence", 0.45))
        ):
            self.target_ellipse_axes_px = tuple(
                float(value) for value in opening.ellipse_axes_px
            )
            self.target_ellipse_angle_deg = (
                None
                if opening.ellipse_angle_deg is None
                else float(opening.ellipse_angle_deg)
            )

    @on_tracking_thread
    def update_frame(self, next_frame) -> None:
        """Propagate failure immediately to the hardware motion-hold callback."""
        if self.failure is not None:
            self.frame = next_frame
            self.raise_if_failed()
        self._latest_learned = None
        self._latest_semantic = None
        try:
            if self._uses_identity_constraints():
                self._require_fresh_frame(next_frame, self.frame)
            self.last_points = self.advance(next_frame)
            if self._uses_identity_constraints():
                self._require_fresh_frame(next_frame)
        except RuntimeError as error:
            self.failure = error
            self.last_points = 0
            self.frame = next_frame
            print(f"TAPIR {self.label} tracking lost: {error}", flush=True)
            overlay = _draw_lost_identity_overlay(next_frame.color, self.label)
            emit_preview(
                overlay, timestamp=getattr(next_frame, "timestamp", None),
                source_frame_number=getattr(next_frame, "source_frame_number", None),
            )
            if self.show_preview:
                cv2.imshow(WRIST_PREVIEW_WINDOW, overlay)
                cv2.waitKey(1)
            raise
        finally:
            self._record_tracking_diagnostic(next_frame)

    def _record_tracking_diagnostic(self, frame) -> None:
        """Buffer geometry and early frames without disk I/O during motion."""
        if not self.config.get("_diagnostic_directory") or not bool(
            self.config.get("save_tracking_debug_images", True)
        ):
            return
        index = len(self.tracking_diagnostics) + 1
        learned = getattr(self, "_latest_learned", None)
        anchor = getattr(self, "_latest_semantic", None)
        self.tracking_diagnostics.append({
            "frame": index,
            "source_frame_number": getattr(frame, "source_frame_number", None),
            "timestamp": getattr(frame, "timestamp", None),
            "accepted": self.failure is None,
            "last_accepted_center_px": self.target_center.tolist(),
            "pitch_px": float(self.target_pitch_px),
            "learned_center_px": None if learned is None else learned.center.tolist(),
            "learned_scale": None if learned is None else float(learned.scale),
            "scale_grace_used": bool(self.last_scale_grace_used),
            "learned_inliers": None if learned is None else int(learned.inlier_points),
            "semantic_center_px": None if anchor is None else anchor[0].tolist(),
            "semantic_pitch_px": None if anchor is None else float(anchor[1]),
            "semantic_error": self.semantic_anchor_error,
            "semantic_motion": getattr(self, "semantic_motion_diagnostics", {}),
            "inference_ms": getattr(learned, "inference_ms", None),
            "reanchor_requested": getattr(self, "pending_reanchor_reason", None),
            "reason": None if self.failure is None else str(self.failure),
        })
        interval = max(1, int(self.config.get("diagnostic_frame_interval", 5)))
        if (index <= 8 or index % interval == 0 or self.failure is not None):
            if len(self.tracking_diagnostic_frames) < 100:
                self.tracking_diagnostic_frames.append((index, frame.color.copy()))

    def save_tracking_diagnostics(self) -> None:
        """Flush the buffered tracking evidence after motion has stopped."""
        if not self.tracking_diagnostics:
            return
        directory = Path(self.config["_diagnostic_directory"]) / "tapir_tracking"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "tracking_trace.jsonl").open("w", encoding="utf-8") as stream:
            for row in self.tracking_diagnostics:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        for index, color in self.tracking_diagnostic_frames:
            cv2.imwrite(str(directory / f"frame_{index:05d}_raw.png"), color)

    def raise_if_failed(self) -> None:
        """Refuse downstream motion after a learned identity failure."""
        if self.failure is not None:
            raise RuntimeError(str(self.failure)) from self.failure

    def validate_motion_identity(self) -> None:
        """Require fresh confirmed slot evidence before downstream motion."""
        self.raise_if_failed()
        tapir_config = dict(self.config.get("tapir") or {})
        minimum_updates = int(tapir_config.get("minimum_validation_updates", 3))
        if self.updates < minimum_updates:
            raise RuntimeError(
                "TAPIR target received too few visual updates: "
                f"{self.updates} < {minimum_updates}"
            )
        if self._uses_identity_constraints():
            self._require_fresh_frame(self.frame)
            if getattr(self, "_latest_semantic", None) is None:
                raise RuntimeError("same-slot identity is not confirmed")
            if self.updates_since_anchor < minimum_updates:
                raise RuntimeError("same-slot reanchor needs three fresh confirmations")
            return
        minimum_fraction = float(
            tapir_config.get("minimum_visible_fraction", 0.40)
        )
        if self.last_visible_fraction < minimum_fraction:
            raise RuntimeError(
                "TAPIR target visibility is too low: %.3f < %.3f"
                % (self.last_visible_fraction, minimum_fraction)
            )

    @on_tracking_thread
    def reanchor_current_view(self, reason: str = "high-pose") -> np.ndarray:
        """Refresh learned queries on the locked target without reselecting."""
        self.raise_if_failed()
        self.validate_motion_identity()
        if getattr(self, "motion_processing", False):
            # Query extraction and causal priming are several GPU passes.
            # Keep publishing fresh tracks until the motion caller commands
            # a hold and verifies stationarity; never block live evidence
            # with a model reset while the original target is still active.
            if getattr(self, "pending_reanchor_reason", None) is None:
                self.pending_reanchor_reason = reason
            return self.target_center.copy()
        if reason == "high-pose" and self.close_detector_mode:
            print(
                "TAPIR high-pose handoff: preserving close-view detector "
                "%s at center=[%.1f, %.1f] px pitch=%.1fpx"
                % (
                    self.label,
                    self.target_center[0],
                    self.target_center[1],
                    self.target_pitch_px,
                ),
                flush=True,
            )
            return self.target_center.copy()
        tapir_config = dict(self.config.get("tapir") or {})
        center = self.target_center.copy()
        pitch = float(self.target_pitch_px)
        radius = float(self.target_radius_px)
        minimum_radius_fraction = float(
            tapir_config.get("reanchor_radius_min_pitch_fraction", 0.24)
        )
        maximum_radius_fraction = float(
            tapir_config.get("reanchor_radius_max_pitch_fraction", 0.46)
        )
        if not (
            0.10
            <= minimum_radius_fraction
            < maximum_radius_fraction
            <= 0.49
        ):
            raise RuntimeError(
                "invalid TAPIR high-pose reanchor radius limits"
            )
        radius = float(
            np.clip(
                radius,
                minimum_radius_fraction * pitch,
                maximum_radius_fraction * pitch,
            )
        )
        if self._uses_identity_constraints() and reason != "high-pose":
            # High-pose callers already measured the mouth independently.
            # Repair during travel needs that evidence at the stopped view.
            self._confirm_semantic_recovery(
                self.frame, self._latest_semantic,
                RuntimeError("stopped same-slot reanchor confirmation failed"),
            )
        self.tracker.initialize(
            self.frame.color,
            center,
            radius,
            run_benchmark=False,
        )
        # From this point onward scale is relative to the close/high view.
        # The semantic target is unchanged: no grid search or candidate
        # selection is performed here.
        self.initial_target_pitch_px = pitch
        self.initial_target_radius_px = radius
        self.target_radius_px = radius
        self.last_scale = 1.0
        self.last_visible_fraction = 1.0
        self.last_confidence = 1.0
        self.last_points = len(self.tracker.initial_points)
        self.consecutive_slow_frames = 0
        self.updates_since_anchor = 0
        self.anchor_epoch += 1
        self.pending_reanchor_reason = None
        print(
            "TAPIR %s reanchor: preserving %s at center=[%.1f, %.1f] "
            "px pitch=%.1fpx radius=%.1fpx queries=%d epoch=%d"
            % (
                reason,
                self.label,
                center[0],
                center[1],
                pitch,
                radius,
                len(self.tracker.initial_points),
                self.anchor_epoch,
            ),
            flush=True,
        )
        return center

    def reset_close_detector_segment(self, reason: str) -> None:
        """Start a new bounded close-view correction budget at a safe stop."""
        if not self.close_detector_mode:
            return
        self.close_detector_cumulative_refinement_px = np.zeros(
            2,
            dtype=np.float64,
        )
        self.close_detector_handoff_pitch_px = float(self.target_pitch_px)
        self.close_detector_consecutive_misses = 0
        self.close_detector_anchor_center_px = self.target_center.copy()
        self.close_detector_flow_anchor_center_px = self.target_center.copy()
        self.close_detector_high_confidence_frames = 0
        self.close_detector_confidence_window = []
        self.close_detector_last_expected_center_px = self.target_center.copy()
        self.close_detector_last_measured_center_px = self.target_center.copy()
        self.close_detector_last_flow_anchor_px = self.target_center.copy()
        self.close_detector_last_detection_accepted = False
        self.close_detector_last_frame_residual_px = 0.0
        print(
            "Close-view tracking segment reset: %s reason=%s center="
            "[%.1f, %.1f] px pitch=%.1fpx"
            % (
                self.label,
                reason,
                self.target_center[0],
                self.target_center[1],
                self.target_pitch_px,
            ),
            flush=True,
        )

    def _enable_close_detector_mode(
        self,
        opening: LocalTubeObservation,
        reason: str,
    ) -> None:
        """Hand the locked identity from TAPIR to the close-view detector."""
        if self.close_detector_mode:
            return
        tapir_config = dict(self.config.get("tapir") or {})
        if not bool(tapir_config.get("tracking_detector_enabled", True)):
            return
        if reason == "healthy-learned-track" and not bool(
            tapir_config.get(
                "close_detector_handoff_from_healthy_enabled",
                False,
            )
        ):
            return
        minimum_pitch = float(
            tapir_config.get("close_detector_switch_min_pitch_px", 42.0)
        )
        minimum_confidence = float(
            tapir_config.get("close_detector_switch_min_confidence", 0.45)
        )
        if (
            not bool(tapir_config.get("close_detector_handoff_enabled", True))
            or self.target_pitch_px < minimum_pitch
            or float(opening.confidence) < minimum_confidence
        ):
            return
        self.close_detector_mode = True
        self.close_detector_updates = 0
        self.close_detector_consecutive_misses = 0
        self.close_detector_handoff_pitch_px = float(self.target_pitch_px)
        self.close_detector_cumulative_refinement_px = np.zeros(
            2,
            dtype=np.float64,
        )
        self.close_detector_anchor_center_px = self.target_center.copy()
        self.close_detector_flow_anchor_center_px = self.target_center.copy()
        self.close_detector_high_confidence_frames = 0
        self.close_detector_confidence_window = []
        self.close_detector_last_expected_center_px = self.target_center.copy()
        self.close_detector_last_measured_center_px = self.target_center.copy()
        self.close_detector_last_flow_anchor_px = self.target_center.copy()
        self.close_detector_last_detection_accepted = False
        self.close_detector_last_frame_residual_px = 0.0
        self.last_visible_fraction = 1.0
        self.last_confidence = float(opening.confidence)
        print(
            "Close-view identity handoff PASS: %s TAPIR -> bounded tube "
            "detector reason=%s center=[%.1f, %.1f] px pitch=%.1fpx "
            "confidence=%.3f"
            % (
                self.label,
                reason,
                self.target_center[0],
                self.target_center[1],
                self.target_pitch_px,
                opening.confidence,
            ),
            flush=True,
        )

    def advance_close_detector(self, next_frame) -> int:
        """Track the same near-view opening after TAPIR becomes occluded."""
        tapir_config = dict(self.config.get("tapir") or {})
        pitch = float(self.target_pitch_px)
        flow_roi_fraction = float(
            tapir_config.get("close_detector_flow_roi_pitch_fraction", 0.50)
        )
        flow_jump_fraction = float(
            tapir_config.get("close_detector_flow_max_jump_pitch_fraction", 0.35)
        )
        identity_fraction = float(
            tapir_config.get("close_detector_identity_pitch_fraction", 0.18)
        )
        total_fraction = float(
            tapir_config.get("close_detector_total_pitch_fraction", 0.45)
        )
        minimum_confidence = float(
            tapir_config.get("close_detector_minimum_confidence", 0.45)
        )
        refinement_alpha = float(
            tapir_config.get("close_detector_refinement_alpha", 0.35)
        )
        frame_residual_fraction = float(
            tapir_config.get(
                "close_detector_frame_residual_pitch_fraction",
                0.24,
            )
        )
        anchor_fraction = float(
            tapir_config.get(
                "close_detector_anchor_consistency_pitch_fraction",
                0.36,
            )
        )
        neighbor_fraction = float(
            tapir_config.get(
                "close_detector_neighbor_guard_pitch_fraction",
                0.45,
            )
        )
        refinement_decay = float(
            tapir_config.get("close_detector_refinement_history_decay", 0.65)
        )
        history_fraction = float(
            tapir_config.get(
                "close_detector_refinement_history_pitch_fraction",
                tapir_config.get(
                    "close_detector_cumulative_refinement_pitch_fraction",
                    0.30,
                ),
            )
        )
        reset_confidence = float(
            tapir_config.get(
                "close_detector_high_confidence_reset_threshold",
                0.75,
            )
        )
        reset_frames = int(
            tapir_config.get("close_detector_high_confidence_reset_frames", 3)
        )
        confidence_window_frames = int(
            tapir_config.get(
                "close_detector_high_confidence_window_frames",
                max(5, reset_frames + 2),
            )
        )
        anchor_follow_alpha = float(
            tapir_config.get("close_detector_anchor_follow_alpha", 0.20)
        )
        anchor_follow_confidence = float(
            tapir_config.get(
                "close_detector_anchor_follow_minimum_confidence",
                0.60,
            )
        )
        anchor_follow_residual_fraction = float(
            tapir_config.get(
                "close_detector_anchor_follow_residual_pitch_fraction",
                0.20,
            )
        )
        maximum_misses = int(
            tapir_config.get("close_detector_max_consecutive_misses", 8)
        )
        if not (
            0.30 <= flow_roi_fraction <= 0.80
            and 0.10 <= flow_jump_fraction < 0.50
            and 0.10 <= identity_fraction < total_fraction < 0.50
            and 0.20 <= minimum_confidence <= 0.90
            and 0.0 < refinement_alpha <= 0.60
            and 0.10 <= frame_residual_fraction < 0.50
            and frame_residual_fraction <= anchor_fraction < 0.50
            and anchor_fraction <= neighbor_fraction < 0.50
            and 0.0 <= refinement_decay < 1.0
            and 0.05 <= history_fraction < 0.50
            and minimum_confidence <= reset_confidence <= 1.0
            and 2 <= reset_frames <= 20
            and reset_frames <= confidence_window_frames <= 30
            and 0.0 <= anchor_follow_alpha <= 0.50
            and minimum_confidence
            <= anchor_follow_confidence
            <= reset_confidence
            and 0.05
            <= anchor_follow_residual_fraction
            <= frame_residual_fraction
            and 0 <= maximum_misses <= 30
        ):
            raise RuntimeError("invalid close-view detector safety gates")
        previous_center = self.target_center.copy()
        flow_track = track_target_center(
            self.frame.color,
            next_frame.color,
            self.target_center,
            max(12, int(round(flow_roi_fraction * pitch))),
            int(tapir_config.get("close_detector_flow_minimum_points", 4)),
            flow_jump_fraction * pitch,
            float(tapir_config.get("close_detector_flow_lk_error_max", 40.0)),
        )
        expected_center = np.asarray(flow_track.center, dtype=np.float64)
        flow_delta = expected_center - previous_center
        flow_anchor_center = (
            np.asarray(
                self.close_detector_flow_anchor_center_px,
                dtype=np.float64,
            )
            + flow_delta
        )
        detector_config = dict(self.config)
        detector_config["opening_identity_max_pitch_fraction"] = (
            identity_fraction
        )
        detector_config["opening_minimum_confidence"] = max(
            float(self.config.get("opening_minimum_confidence", 0.20)),
            minimum_confidence,
        )
        opening = None
        hough_confirmation = False
        measured = expected_center.copy()
        refinement = np.zeros(2, dtype=np.float64)
        frame_residual = 0.0
        detector_error = None
        try:
            try:
                opening = _detect_identity_bounded_fused_opening(
                    next_frame.color,
                    expected_center,
                    pitch,
                    self.perception_config,
                    detector_config,
                )
            except RuntimeError:
                # A foreshortened four-finger view can yield fused candidates
                # just outside the narrow identity window.  A circle inside
                # that same window corroborates optical flow, but must not
                # pull the tracked center or refresh its scale on its own.
                opening = _detect_identity_bounded_hough_circle(
                    next_frame.color,
                    expected_center,
                    pitch,
                    self.perception_config,
                    detector_config,
                )
                if opening.radius_px is None:
                    raise RuntimeError(
                        "close-view Hough confirmation has no tube radius"
                    )
                red_fraction = _tube_color_fraction(
                    cv2.cvtColor(next_frame.color, cv2.COLOR_BGR2HSV),
                    opening.center,
                    max(2, int(round(opening.radius_px))),
                    self.perception_config["tube_hue_ranges"],
                    int(self.perception_config["tube_min_saturation"]),
                )
                minimum_red_fraction = float(
                    self.perception_config.get(
                        "dense_grid_hough_red_annulus_min_fraction",
                        0.35,
                    )
                )
                if red_fraction < minimum_red_fraction:
                    raise RuntimeError(
                        "close-view Hough circle lacks red tube-ring evidence: "
                        "%.2f < %.2f" % (red_fraction, minimum_red_fraction)
                    )
                hough_confirmation = True
            measured = np.asarray(opening.center, dtype=np.float64)
            frame_residual = float(
                np.linalg.norm(measured - expected_center)
            )
            maximum_frame_residual = frame_residual_fraction * pitch
            if frame_residual > maximum_frame_residual:
                detector_error = RuntimeError(
                    "近距检测当前帧与光流不一致：残差 %.2f px，上限 %.2f px"
                    % (frame_residual, maximum_frame_residual)
                )
                opening = None
            elif not hough_confirmation:
                refinement = refinement_alpha * (
                    measured - expected_center
                )
        except RuntimeError as error:
            detector_error = error
            opening = None

        if detector_error is None:
            self.close_detector_consecutive_misses = 0
        else:
            self.close_detector_consecutive_misses += 1
            if self.close_detector_consecutive_misses > maximum_misses:
                raise RuntimeError(
                    "close-view tube detector remained unavailable or "
                    "inconsistent for "
                    "%d frames while optical flow held the physical target; "
                    "last_error=%s"
                    % (
                        self.close_detector_consecutive_misses,
                        detector_error,
                    )
                ) from detector_error
            refinement = np.zeros(2, dtype=np.float64)
            print(
                "close detector temporarily unavailable or rejected; "
                "preserving %s with local optical flow (%d/%d): %s"
                % (
                    self.label,
                    self.close_detector_consecutive_misses,
                    maximum_misses,
                    detector_error,
                ),
                flush=True,
            )

        filtered_center = expected_center + refinement
        maximum_neighbor_distance = neighbor_fraction * pitch
        prior_neighbor_distance = float(
            np.linalg.norm(filtered_center - flow_anchor_center)
        )
        self.close_detector_last_expected_center_px = expected_center.copy()
        self.close_detector_last_measured_center_px = measured.copy()
        self.close_detector_last_flow_anchor_px = flow_anchor_center.copy()
        self.close_detector_last_detection_accepted = (
            opening is not None and not hough_confirmation
        )
        self.close_detector_last_frame_residual_px = frame_residual
        if prior_neighbor_distance > maximum_neighbor_distance:
            raise RuntimeError(
                "近距跟踪接近相邻孔位：滤波中心相对确认锚点 %.2f px，"
                "上限 %.2f px"
                % (
                    prior_neighbor_distance,
                    maximum_neighbor_distance,
                )
            )
        high_confidence = bool(
            opening is not None
            and not hough_confirmation
            and float(opening.confidence) >= reset_confidence
        )
        follow_confidence = bool(
            opening is not None
            and not hough_confirmation
            and float(opening.confidence) >= anchor_follow_confidence
        )
        confidence_window = list(
            getattr(self, "close_detector_confidence_window", [])
        )
        confidence_window.append(high_confidence)
        confidence_window = confidence_window[-confidence_window_frames:]
        self.close_detector_confidence_window = confidence_window
        self.close_detector_high_confidence_frames = int(
            np.count_nonzero(confidence_window)
        )
        anchor_reset = bool(
            self.close_detector_high_confidence_frames >= reset_frames
        )
        if anchor_reset:
            refinement_history = np.zeros(2, dtype=np.float64)
            flow_anchor_center = filtered_center.copy()
            self.close_detector_anchor_center_px = filtered_center.copy()
            self.close_detector_high_confidence_frames = 0
            self.close_detector_confidence_window = []
        else:
            refinement_history = (
                refinement_decay
                * self.close_detector_cumulative_refinement_px
                + refinement
            )
            if (
                follow_confidence
                and frame_residual
                <= anchor_follow_residual_fraction * pitch
            ):
                # The detector and current-frame optical flow agree on the
                # same physical opening. Let that evidence slowly refresh the
                # propagated anchor instead of comparing forever with the
                # handoff frame. A full rebase still requires the windowed
                # multi-frame gate above.
                flow_anchor_center = flow_anchor_center + (
                    anchor_follow_alpha
                    * (filtered_center - flow_anchor_center)
                )

        # Apply the long-term identity gates to the filtered center that will
        # actually become controller state, not to a raw detector proposal.
        # A proposal that disagrees with this frame's flow was already turned
        # into a bounded optical-flow hold above.
        neighbor_distance = float(
            np.linalg.norm(filtered_center - flow_anchor_center)
        )
        self.close_detector_last_flow_anchor_px = flow_anchor_center.copy()
        if neighbor_distance > maximum_neighbor_distance:
            raise RuntimeError(
                "近距跟踪接近相邻孔位：滤波中心相对确认锚点 %.2f px，"
                "上限 %.2f px"
                % (
                    neighbor_distance,
                    maximum_neighbor_distance,
                )
            )
        anchor_error = neighbor_distance
        maximum_anchor_error = anchor_fraction * pitch
        if anchor_error > maximum_anchor_error:
            raise RuntimeError(
                "近距检测失去光流锚点一致性：误差 %.2f px，上限 %.2f px"
                % (anchor_error, maximum_anchor_error)
            )
        maximum_history = (
            history_fraction * self.close_detector_handoff_pitch_px
        )
        if float(np.linalg.norm(refinement_history)) > maximum_history:
            raise RuntimeError(
                "近距检测的衰减修正历史异常：%.2f px，上限 %.2f px"
                % (np.linalg.norm(refinement_history), maximum_history)
            )
        total_shift = float(
            np.linalg.norm(filtered_center - self.target_center)
        )
        maximum_total_shift = total_fraction * pitch
        if total_shift > maximum_total_shift:
            raise RuntimeError(
                "close-view detector crossed the locked-slot gate: "
                "%.2f px > %.2f px" % (total_shift, maximum_total_shift)
            )
        previous_radius = float(self.target_radius_px)
        measured_radius = previous_radius
        if (
            opening is not None
            and not hough_confirmation
            and opening.radius_px is not None
        ):
            measured_radius = float(opening.radius_px)
        radius_ratio = measured_radius / max(previous_radius, 1e-6)
        radius_ratio = float(np.clip(radius_ratio, 0.85, 1.18))
        pitch_alpha = float(
            tapir_config.get("close_detector_pitch_filter_alpha", 0.35)
        )
        if not 0.0 <= pitch_alpha <= 0.6:
            raise RuntimeError(
                "close_detector_pitch_filter_alpha must be in [0, 0.6]"
            )
        self.target_pitch_px *= (
            (1.0 - pitch_alpha) + pitch_alpha * radius_ratio
        )
        self.target_radius_px = measured_radius
        self.target_center = filtered_center
        self.close_detector_cumulative_refinement_px = refinement_history
        self.close_detector_flow_anchor_center_px = flow_anchor_center
        measured_delta = filtered_center - previous_center
        motion_alpha = float(
            tapir_config.get("detector_recovery_motion_alpha", 0.55)
        )
        self.last_motion_delta_px = (
            (1.0 - motion_alpha) * self.last_motion_delta_px
            + motion_alpha * measured_delta
        )
        self.last_visible_fraction = 1.0
        if opening is not None:
            self.last_confidence = float(opening.confidence)
        self.last_points = int(flow_track.points)
        self.frame = next_frame
        self.updates += 1
        self.updates_since_anchor += 1
        self.close_detector_updates += 1
        self.fusion_updates += 1
        _show_identity_preview(
            self.show_preview,
            self.frame.color,
            self.target_center,
            f"CLOSE DETECTOR LOCK {self.label} frame={self.updates}",
            radius_px=self.target_radius_px,
            frame_timestamp=getattr(self.frame, "timestamp", None),
            source_frame_number=getattr(self.frame, "source_frame_number", None),
        )
        now = time.monotonic()
        if now - self.last_report >= 1.0:
            print(
                "【信息】近距目标 %s：中心 [%.1f, %.1f] px，单帧残差 "
                "%.2f px，锚点误差 %.2f px，衰减历史 %.2f px，"
                "置信度 %.3f，证据 %d/%d，检测 %s，帧 %d，锚点重置 %d"
                % (
                    self.label,
                    filtered_center[0],
                    filtered_center[1],
                    frame_residual,
                    anchor_error,
                    np.linalg.norm(refinement_history),
                    (
                        self.last_confidence
                        if opening is None
                        else opening.confidence
                    ),
                    self.close_detector_high_confidence_frames,
                    confidence_window_frames,
                    "接受" if opening is not None else "光流保持",
                    self.updates,
                    int(anchor_reset),
                ),
                flush=True,
            )
            self.last_report = now
        return int(self.last_points)

    def maybe_reanchor_during_travel(self, learned) -> bool:
        """Refresh a healthy expanding track before its features deteriorate."""
        tapir_config = dict(self.config.get("tapir") or {})
        if not bool(tapir_config.get("travel_reanchor_enabled", False)):
            return False
        if self._uses_identity_constraints():
            # This is maintenance, not permission to use an uncertain track.
            # Identity and position were checked on this frame by advance().
            if (
                self.updates_since_anchor < 3
                or learned.scale < float(
                    tapir_config.get("travel_reanchor_scale_threshold", 1.45)
                )
            ):
                return False
            self.reanchor_current_view(reason="travel-scale")
            return True
        scale_threshold = float(
            tapir_config.get("travel_reanchor_scale_threshold", 1.45)
        )
        minimum_frames = int(
            tapir_config.get("travel_reanchor_minimum_frames", 8)
        )
        minimum_inliers = int(
            tapir_config.get("travel_reanchor_minimum_inliers", 9)
        )
        minimum_confidence = float(
            tapir_config.get("travel_reanchor_minimum_confidence", 0.72)
        )
        quality_visible_fraction = float(
            tapir_config.get("travel_reanchor_quality_visible_fraction", 0.75)
        )
        quality_confidence = float(
            tapir_config.get("travel_reanchor_quality_confidence", 0.78)
        )
        quality_minimum_frames = int(
            tapir_config.get("travel_reanchor_quality_minimum_frames", 4)
        )
        if not 1.10 <= scale_threshold <= 3.0:
            raise RuntimeError(
                "TAPIR travel_reanchor_scale_threshold must be in [1.10, 3.0]"
            )
        if not 3 <= minimum_frames <= 120:
            raise RuntimeError(
                "TAPIR travel_reanchor_minimum_frames must be in 3..120"
            )
        if not 6 <= minimum_inliers <= len(self.tracker.initial_points):
            raise RuntimeError(
                "invalid TAPIR travel_reanchor_minimum_inliers"
            )
        if not 0.5 <= minimum_confidence <= 1.0:
            raise RuntimeError(
                "TAPIR travel_reanchor_minimum_confidence must be in [0.5, 1.0]"
            )
        if not 0.40 <= quality_visible_fraction <= 0.95:
            raise RuntimeError(
                "invalid TAPIR travel reanchor visible-fraction threshold"
            )
        if not minimum_confidence <= quality_confidence <= 0.95:
            raise RuntimeError(
                "invalid TAPIR travel reanchor quality-confidence threshold"
            )
        if not 2 <= quality_minimum_frames <= minimum_frames:
            raise RuntimeError(
                "invalid TAPIR travel reanchor quality frame interval"
            )
        strong_identity = (
            learned.inlier_points >= minimum_inliers
            and learned.mean_confidence >= minimum_confidence
        )
        scale_trigger = (
            learned.scale >= scale_threshold
            and self.updates_since_anchor >= minimum_frames
        )
        quality_trigger = (
            self.updates_since_anchor >= quality_minimum_frames
            and (
                learned.visible_fraction <= quality_visible_fraction
                or learned.mean_confidence <= quality_confidence
            )
        )
        if not strong_identity or not (scale_trigger or quality_trigger):
            return False
        self.reanchor_current_view(
            reason="travel-scale" if scale_trigger else "travel-quality"
        )
        return True

    def recover_with_identity_bounded_detector(
        self,
        next_frame,
        learned_error: RuntimeError,
    ) -> int:
        """Recover one transient learned miss inside the locked slot only."""
        message = str(learned_error)
        recoverable = any(
            marker in message
            for marker in (
                "visible target points",
                "RANSAC inliers",
                "constellation affine fit",
            )
        )
        tapir_config = dict(self.config.get("tapir") or {})
        if (
            not recoverable
            or not bool(tapir_config.get("tracking_detector_enabled", True))
            or not bool(tapir_config.get("detector_recovery_enabled", True))
        ):
            raise learned_error
        maximum_consecutive = int(
            tapir_config.get("detector_recovery_max_consecutive", 1)
        )
        if self.consecutive_detector_recoveries >= maximum_consecutive:
            raise RuntimeError(
                "TAPIR learned tracking failed again before a recovered "
                "frame was visually confirmed"
            ) from learned_error
        pitch = float(self.target_pitch_px)
        prediction_fraction = float(
            tapir_config.get("detector_recovery_prediction_pitch_fraction", 0.18)
        )
        identity_fraction = float(
            tapir_config.get("detector_recovery_identity_pitch_fraction", 0.32)
        )
        total_fraction = float(
            tapir_config.get("detector_recovery_total_pitch_fraction", 0.48)
        )
        minimum_confidence = float(
            tapir_config.get("detector_recovery_minimum_confidence", 0.45)
        )
        if not (
            0.0 <= prediction_fraction <= 0.25
            and 0.10 <= identity_fraction < total_fraction < 0.50
            and 0.20 <= minimum_confidence <= 0.90
        ):
            raise RuntimeError("invalid TAPIR detector-recovery safety gates")
        delta = self.last_motion_delta_px.copy()
        delta_norm = float(np.linalg.norm(delta))
        maximum_prediction = prediction_fraction * pitch
        if delta_norm > maximum_prediction > 0.0:
            delta *= maximum_prediction / delta_norm
        expected_center = self.target_center + delta
        recovery_config = dict(self.config)
        recovery_config["opening_identity_max_pitch_fraction"] = identity_fraction
        recovery_config["opening_minimum_confidence"] = max(
            float(self.config.get("opening_minimum_confidence", 0.20)),
            minimum_confidence,
        )
        try:
            opening = _detect_identity_bounded_fused_opening(
                next_frame.color,
                expected_center,
                pitch,
                self.perception_config,
                recovery_config,
            )
        except RuntimeError as detector_error:
            return self.recover_with_local_flow_hold(
                next_frame,
                expected_center,
                pitch,
                learned_error,
                detector_error,
            )
        recovered_center = np.asarray(opening.center, dtype=np.float64)
        total_shift = float(
            np.linalg.norm(recovered_center - self.target_center)
        )
        maximum_total_shift = total_fraction * pitch
        if total_shift > maximum_total_shift:
            raise RuntimeError(
                "TAPIR detector recovery crossed the locked-slot gate: "
                "%.2f px > %.2f px" % (total_shift, maximum_total_shift)
            ) from learned_error
        previous_center = self.target_center.copy()
        self.target_center = recovered_center
        if opening.radius_px is not None:
            self.target_radius_px = float(opening.radius_px)
        self.last_motion_delta_px = recovered_center - previous_center
        self.frame = next_frame
        self.updates += 1
        self.updates_since_anchor += 1
        self.fusion_updates += 1
        self.detector_recoveries += 1
        self.consecutive_detector_recoveries += 1
        self.consecutive_flow_recovery_holds = 0
        self._enable_close_detector_mode(opening, "detector-recovery")
        if not self.close_detector_mode:
            self.reanchor_current_view(reason="detector-recovery")
        print(
            "TAPIR detector recovery PASS: %s center=[%.1f, %.1f] px "
            "shift=%.2fpx confidence=%.3f; original_error=%s"
            % (
                self.label,
                recovered_center[0],
                recovered_center[1],
                total_shift,
                opening.confidence,
                message,
            ),
            flush=True,
        )
        return int(self.last_points)

    def recover_with_local_flow_hold(
        self,
        next_frame,
        expected_center: np.ndarray,
        pitch: float,
        learned_error: RuntimeError,
        detector_error: RuntimeError,
    ) -> int:
        """Hold one transient learned+detector miss with bounded local flow."""
        tapir_config = dict(self.config.get("tapir") or {})
        maximum_holds = int(
            tapir_config.get("detector_recovery_flow_max_consecutive", 1)
        )
        roi_fraction = float(
            tapir_config.get("detector_recovery_flow_roi_pitch_fraction", 0.50)
        )
        jump_fraction = float(
            tapir_config.get("detector_recovery_flow_max_jump_pitch_fraction", 0.25)
        )
        prediction_fraction = float(
            tapir_config.get(
                "detector_recovery_flow_prediction_pitch_fraction",
                0.20,
            )
        )
        minimum_points = int(
            tapir_config.get("detector_recovery_flow_minimum_points", 6)
        )
        if not (
            0 <= maximum_holds <= 2
            and 0.30 <= roi_fraction <= 0.80
            and 0.10 <= jump_fraction < 0.50
            and 0.10 <= prediction_fraction < 0.50
            and 4 <= minimum_points <= 50
        ):
            raise RuntimeError("invalid TAPIR flow-recovery safety gates")
        if self.consecutive_flow_recovery_holds >= maximum_holds:
            raise RuntimeError(
                "TAPIR和同槽检测连续失效，局部光流保持次数已用尽："
                f"{self.consecutive_flow_recovery_holds}/{maximum_holds}; "
                f"TAPIR={learned_error}; detector={detector_error}"
            ) from detector_error
        try:
            flow_track = track_target_center(
                self.frame.color,
                next_frame.color,
                self.target_center,
                max(12, int(round(roi_fraction * pitch))),
                minimum_points,
                jump_fraction * pitch,
                float(
                    tapir_config.get(
                        "detector_recovery_flow_lk_error_max",
                        40.0,
                    )
                ),
            )
        except RuntimeError as flow_error:
            raise RuntimeError(
                "TAPIR、同槽检测和局部光流均无法保持目标："
                f"TAPIR={learned_error}; detector={detector_error}; "
                f"flow={flow_error}"
            ) from flow_error
        recovered_center = np.asarray(flow_track.center, dtype=np.float64)
        prediction_error = float(
            np.linalg.norm(recovered_center - expected_center)
        )
        maximum_prediction_error = prediction_fraction * pitch
        if prediction_error > maximum_prediction_error:
            raise RuntimeError(
                "局部光流恢复与目标运动预测不一致：%.2f px > %.2f px"
                % (prediction_error, maximum_prediction_error)
            ) from detector_error
        previous_center = self.target_center.copy()
        self.target_center = recovered_center
        measured_delta = recovered_center - previous_center
        motion_alpha = float(
            tapir_config.get("detector_recovery_motion_alpha", 0.55)
        )
        self.last_motion_delta_px = (
            (1.0 - motion_alpha) * self.last_motion_delta_px
            + motion_alpha * measured_delta
        )
        self.last_points = int(flow_track.points)
        self.frame = next_frame
        self.updates += 1
        self.updates_since_anchor += 1
        self.fusion_misses += 1
        self.consecutive_flow_recovery_holds += 1
        print(
            "【警告】TAPIR与同槽检测瞬时失效，使用一次受限局部光流保持"
            "%s：中心 [%.1f, %.1f] px，点数 %d，预测误差 %.2f/%.2f px，"
            "保持 %d/%d"
            % (
                self.label,
                recovered_center[0],
                recovered_center[1],
                self.last_points,
                prediction_error,
                maximum_prediction_error,
                self.consecutive_flow_recovery_holds,
                maximum_holds,
            ),
            flush=True,
        )
        return self.last_points

    def _legacy_learned_geometry_error(self, learned, semantic_anchor):
        """Apply historical quality gates only to older configurations."""
        if self._uses_identity_constraints():
            return None
        tapir_config = dict(self.config.get("tapir") or {})
        frame_scale_ratio = learned.scale / max(self.last_scale, 1e-6)
        minimum_ratio = float(tapir_config.get("frame_scale_ratio_min", 0.78))
        maximum_ratio = float(tapir_config.get("frame_scale_ratio_max", 1.28))
        geometry_error = None
        scale_outlier = not minimum_ratio <= frame_scale_ratio <= maximum_ratio
        if scale_outlier:
            geometry_error = RuntimeError(
                "TAPIR target scale changed implausibly in one frame: "
                f"ratio={frame_scale_ratio:.3f} allowed="
                f"[{minimum_ratio:.3f}, {maximum_ratio:.3f}]"
            )
            soft_minimum = float(
                tapir_config.get("_v2_scale_grace_min_ratio", minimum_ratio)
            )
            soft_maximum = float(
                tapir_config.get("_v2_scale_grace_max_ratio", maximum_ratio)
            )
            grace_max_consecutive = int(
                tapir_config.get("_v2_scale_grace_max_consecutive", 1)
            )
            grace_quality = (
                bool(tapir_config.get("_v2_scale_grace_enabled", False))
                and semantic_anchor is None
                and soft_minimum <= frame_scale_ratio <= soft_maximum
                and float(learned.visible_fraction)
                >= float(
                    tapir_config.get(
                        "_v2_scale_grace_min_visible_fraction", 0.85
                    )
                )
                and int(learned.inlier_points)
                >= int(tapir_config.get("_v2_scale_grace_min_inliers", 12))
                and float(learned.mean_confidence)
                >= float(
                    tapir_config.get(
                        "_v2_scale_grace_min_confidence", 0.85
                    )
                )
                and getattr(self, "scale_grace_count", 0)
                < grace_max_consecutive
            )
            if grace_quality:
                self.scale_grace_count = getattr(self, "scale_grace_count", 0) + 1
                self.last_scale_grace_used = True
                geometry_error = None
                print(
                    "TAPIR one-frame scale grace accepted: ratio=%.3f "
                    "visible=%.3f inliers=%d confidence=%.3f; "
                    "same-slot gates remain active"
                    % (
                        frame_scale_ratio,
                        learned.visible_fraction,
                        learned.inlier_points,
                        learned.mean_confidence,
                    ),
                    flush=True,
                )
            else:
                self.scale_grace_count = 0
        else:
            self.scale_grace_count = 0
        minimum_scale = float(tapir_config.get("cumulative_scale_min", 0.35))
        maximum_scale = float(tapir_config.get("cumulative_scale_max", 5.0))
        if not minimum_scale <= learned.scale <= maximum_scale:
            geometry_error = RuntimeError(
                "TAPIR cumulative target scale left its safety gate: "
                f"{learned.scale:.3f}"
            )
        maximum_latency = float(
            tapir_config.get(
                "maximum_runtime_inference_ms",
                1000.0 / float(tapir_config.get("minimum_fps", 15.0)),
            )
        )
        if learned.inference_ms > maximum_latency:
            self.consecutive_slow_frames += 1
        else:
            self.consecutive_slow_frames = 0
        maximum_slow = int(tapir_config.get("maximum_consecutive_slow_frames", 3))
        if self.consecutive_slow_frames > maximum_slow:
            raise RuntimeError(
                "TAPIR runtime inference missed its real-time budget for "
                f"{self.consecutive_slow_frames} frames: "
                f"{learned.inference_ms:.1f} ms > {maximum_latency:.1f} ms"
            )
        return geometry_error

    def advance(self, next_frame) -> int:
        """Propagate one tube identity from learned multi-point trajectories."""
        if self.close_detector_mode:
            return self.advance_close_detector(next_frame)
        self.last_scale_grace_used = False
        tapir_config = dict(self.config.get("tapir") or {})
        previous_center = self.target_center.copy()
        previous_pitch = float(self.target_pitch_px)
        semantic_anchor = self._track_semantic_anchor(next_frame)
        self._latest_semantic = semantic_anchor
        constraints_only = self._uses_identity_constraints()
        if constraints_only and semantic_anchor is None:
            raise RuntimeError(
                "same-slot identity is not confirmed: "
                + str(getattr(self, "semantic_anchor_error", None))
            )
        learned_error = None
        try:
            learned = self.tracker.advance(next_frame.color)
        except RuntimeError as error:
            if not constraints_only:
                return self.recover_with_identity_bounded_detector(next_frame, error)
            if not any(marker in str(error) for marker in (
                "visible target points", "RANSAC inliers", "constellation affine fit",
            )):
                raise
            # The plane and independent local flow still identify this slot.
            # A visible mouth must confirm it below, before requesting a hold.
            learned_error = error
            learned = LearnedPointTrack(
                center=semantic_anchor[0].copy(), visible_points=0,
                total_points=len(self.tracker.initial_points), inlier_points=0,
                visible_fraction=0.0, mean_confidence=0.0,
                scale=semantic_anchor[1] / self.initial_target_pitch_px,
                inference_ms=0.0,
            )
        self._latest_learned = None if learned_error else learned
        minimum_visible_fraction = float(
            tapir_config.get("minimum_visible_fraction", 0.40)
        )
        if not constraints_only and (
            not np.isfinite(learned.visible_fraction)
            or learned.visible_fraction < minimum_visible_fraction
        ):
            # A six-of-seventeen constellation can still produce a position,
            # yet fail the motion-completion visibility gate.  Confirm the
            # same slot with the existing bounded detector before using it.
            return self.recover_with_identity_bounded_detector(
                next_frame,
                RuntimeError(
                    "TAPIR visible target points below motion gate: "
                    "visibility=%.3f < %.3f; inliers=%d/%d"
                    % (
                        learned.visible_fraction,
                        minimum_visible_fraction,
                        learned.inlier_points,
                        len(self.tracker.initial_points),
                    )
                ),
            )
        self.consecutive_detector_recoveries = 0
        self.consecutive_flow_recovery_holds = 0
        geometry_error = learned_error or self._legacy_learned_geometry_error(
            learned, semantic_anchor,
        )
        learned_pitch = self.initial_target_pitch_px * learned.scale
        predicted_center = learned.center.copy()
        if not np.isfinite(predicted_center).all():
            raise RuntimeError("TAPIR produced an invalid target centre")
        if semantic_anchor is not None:
            semantic_center, semantic_pitch, _ = semantic_anchor
            disagreement = float(
                np.linalg.norm(predicted_center - semantic_center)
            )
            maximum_disagreement = float(
                self.config.get(
                    "tapir_semantic_max_disagreement_pitch_fraction",
                    0.35,
                )
            ) * semantic_pitch
            if disagreement > maximum_disagreement:
                geometry_error = RuntimeError(
                    "TAPIR and confirmed rack/local-flow slot disagree: "
                    f"{disagreement:.2f}/{maximum_disagreement:.2f}px"
                )
            else:
                # Keep TAPIR's sub-pixel texture refinement, but make the
                # semantic location dominant so a repeated tube cannot pull
                # the track across a cell.
                alpha = float(
                    self.config.get("tapir_semantic_center_blend", 0.25)
                )
                alpha = float(np.clip(alpha, 0.0, 0.5))
                predicted_center = (
                    semantic_center + alpha * (predicted_center - semantic_center)
                )
            pitch = float(semantic_pitch)
        else:
            pitch = learned_pitch
        recovery_opening = None
        if geometry_error is not None:
            recovery_opening = self._confirm_semantic_recovery(
                next_frame, semantic_anchor, geometry_error
            )
            predicted_center = np.asarray(
                recovery_opening.center, dtype=np.float64
            ).copy()
            self.semantic_anchor_rejections += 1
        if not constraints_only and not (
            float(tapir_config.get("cumulative_scale_min", 0.35))
            <= pitch / self.initial_target_pitch_px
            <= float(tapir_config.get("cumulative_scale_max", 5.0))
        ):
            raise RuntimeError("confirmed rack scale left the target safety gate")
        radius_scale = pitch / max(self.initial_target_pitch_px, 1e-6)
        self.target_radius_px = self.initial_target_radius_px * radius_scale
        # All detector corrections remain inside the propagated slot gate.
        accepted_opening = None
        if bool(tapir_config.get("tracking_detector_enabled", True)):
            try:
                opening = recovery_opening or _detect_identity_bounded_fused_opening(
                    next_frame.color,
                    predicted_center,
                    pitch,
                    self.perception_config,
                    self.config,
                )
                measured = np.asarray(opening.center, dtype=np.float64)
                residual = measured - predicted_center
                maximum_residual = float(
                    tapir_config.get("detector_refinement_max_pitch_fraction", 0.22)
                ) * pitch
                residual_norm = float(np.linalg.norm(residual))
                if residual_norm <= maximum_residual:
                    alpha = float(tapir_config.get("detector_refinement_alpha", 0.30))
                    predicted_center += alpha * residual
                    self.fusion_updates += 1
                    accepted_opening = opening
                    if opening.radius_px is not None:
                        measured_radius = float(opening.radius_px)
                        predicted_radius = self.initial_target_radius_px * radius_scale
                        self.target_radius_px = (
                            (1.0 - alpha) * predicted_radius + alpha * measured_radius
                        )
                else:
                    self.fusion_misses += 1
            except RuntimeError:
                self.fusion_misses += 1
        height, width = next_frame.color.shape[:2]
        margin = int(self.config["image_margin_px"])
        if not (
            margin <= predicted_center[0] < width - margin
            and margin <= predicted_center[1] < height - margin
        ):
            raise RuntimeError(
                "TAPIR target left the usable D435 field at "
                f"{predicted_center.tolist()}"
            )
        self.target_center = predicted_center
        measured_delta = predicted_center - previous_center
        motion_alpha = float(
            tapir_config.get("detector_recovery_motion_alpha", 0.55)
        )
        if not 0.0 <= motion_alpha <= 1.0:
            raise RuntimeError(
                "TAPIR detector_recovery_motion_alpha must be in [0, 1]"
            )
        self.last_motion_delta_px = (
            (1.0 - motion_alpha) * self.last_motion_delta_px
            + motion_alpha * measured_delta
        )
        self.target_pitch_px = pitch
        self.last_scale = learned.scale
        self.last_visible_fraction = learned.visible_fraction
        self.last_confidence = learned.mean_confidence
        self.last_inference_ms = learned.inference_ms
        self.last_points = learned.inlier_points
        self.frame = next_frame
        self.updates += 1
        self.updates_since_anchor += 1
        if accepted_opening is not None:
            if accepted_opening.ellipse_axes_px is not None:
                self.target_ellipse_axes_px = tuple(
                    float(value) for value in accepted_opening.ellipse_axes_px
                )
                self.target_ellipse_angle_deg = (
                    None
                    if accepted_opening.ellipse_angle_deg is None
                    else float(accepted_opening.ellipse_angle_deg)
                )
            self._enable_close_detector_mode(
                accepted_opening,
                "healthy-learned-track",
            )
        self._commit_semantic_anchor(
            semantic_anchor, previous_center, previous_pitch
        )
        if recovery_opening is not None:
            # Reset causal queries only after independent plane, local flow
            # and the visible mouth all confirmed this physical slot. Model
            # weights remain preloaded; no benchmark or reload is needed.
            if getattr(self, "motion_processing", False):
                if getattr(self, "pending_reanchor_reason", None) is None:
                    self.pending_reanchor_reason = "semantic-recovery"
            elif constraints_only:
                self.reanchor_current_view(reason="semantic-recovery")
            else:
                self.tracker.initialize(
                    next_frame.color, self.target_center, self.target_radius_px,
                    run_benchmark=False,
                )
                self.initial_target_pitch_px = pitch
                self.initial_target_radius_px = self.target_radius_px
                self.last_scale = 1.0
                self.anchor_epoch += 1
                self.updates_since_anchor = 0
                self.pending_reanchor_reason = None
            self.semantic_recoveries += 1
            self.consecutive_semantic_recoveries += 1
            print(
                "【信息】TAPIR 同槽位恢复通过：网格、局部光流和管口一致；"
                "申请特征刷新，中心 [%.2f, %.2f] px；原始原因：%s"
                % (*self.target_center, geometry_error),
                flush=True,
            )
        else:
            self.consecutive_semantic_recoveries = 0
        if not self.close_detector_mode and recovery_opening is None:
            self.maybe_reanchor_during_travel(learned)
        self._refresh_overlay_shape()
        _show_identity_preview(
            self.show_preview,
            self.frame.color,
            self.target_center,
            f"TAPIR LOCK {self.label} frame={self.updates}",
            radius_px=self.target_radius_px,
            ellipse_axes_px=self.target_ellipse_axes_px,
            ellipse_angle_deg=self.target_ellipse_angle_deg,
            frame_timestamp=getattr(self.frame, "timestamp", None),
            source_frame_number=getattr(self.frame, "source_frame_number", None),
        )
        now = time.monotonic()
        if now - self.last_report >= 1.0:
            print(
                "【信息】目标跟踪 %s：中心 [%.1f, %.1f] px，可见点 %d/%d，"
                "内点 %d，置信度 %.3f，延迟 %.1f ms，帧 %d，"
                "网格锚定 %d/%d，恢复 %d"
                % (
                    self.label,
                    self.target_center[0],
                    self.target_center[1],
                    learned.visible_points,
                    learned.total_points,
                    learned.inlier_points,
                    learned.mean_confidence,
                    learned.inference_ms,
                    self.updates,
                    self.semantic_anchor_updates,
                    self.semantic_anchor_misses,
                    self.semantic_recoveries,
                ),
                flush=True,
            )
            self.last_report = now
        return learned.inlier_points


def _move_with_motion_tracking(
    hardware,
    tracker: _TapirIdentityTracker,
    move,
    timeout_s: float,
    on_result=None,
):
    """Hold, rebind and resume the same target within its original deadline.

    A reanchor request is distinct from a tracking failure. Only the direct
    cause emitted by the hardware's successful hold path is eligible for
    continuation. A hold failure, stale result, lost identity, cancellation,
    failed stationarity check or failed new-frame validation ends the move.
    """
    config = dict(tracker.config.get("tapir") or {})
    maximum_pauses = int(config.get("motion_reanchor_max_pauses", 4))
    if not 1 <= maximum_pauses <= 6:
        raise ValueError("TAPIR motion_reanchor_max_pauses must be in 1..6")
    deadline = time.monotonic() + float(timeout_s)
    pauses = 0

    def remaining_time() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("tracked motion exceeded its original timeout")
        hooks = current_execution_hooks()
        if hooks is not None:
            hooks.check_cancelled()
        return remaining

    while True:
        remaining_time()
        completed = False
        outcome = None
        with tracker.motion_session() as session:
            def poll_tracking():
                result = session.check_for_motion()
                if on_result is not None:
                    on_result(result)

            ready = session.check()
            reason = ready.reanchor_reason
            if reason is None:
                try:
                    outcome = move(poll_tracking, remaining_time())
                    completed = True
                except RuntimeError as error:
                    request = error.__cause__
                    if (not isinstance(request, TrackingReanchorRequired)
                            or request.session is not session):
                        raise
                    # PiperHardware propagates this cause only after its
                    # current-position hold command has succeeded.
                    reason = request.reason
                else:
                    reason = session.check().reanchor_reason
            if reason is not None:
                pauses += 1
                if pauses > maximum_pauses:
                    raise RuntimeError(
                        "TAPIR requested too many stationary reanchors during "
                        f"one move: {pauses}/{maximum_pauses}"
                    )
                print(
                    "【信息】TAPIR 请求重锚（%s）：保持当前位置，停稳后刷新特征；%d/%d。"
                    % (reason, pauses, maximum_pauses),
                    flush=True,
                )
                # Continue processing frames while the arm decelerates and
                # feedback establishes stationarity; retain a current lattice.
                hardware.wait_for_tcp_still(
                    timeout_s=min(5.0, remaining_time()),
                )
                session.check()
        # __exit__ joins and propagates any latched failure before query
        # rebuild. No model mutation races a live session or moving target.
        if completed:
            if getattr(tracker, "pending_reanchor_reason", None) is None:
                return outcome
            if reason is None:
                # The final in-flight frame may request maintenance during
                # join, after the goal has already been verified as reached.
                hardware.wait_for_tcp_still(
                    timeout_s=min(5.0, remaining_time()),
                )
        remaining_time()
        tracker.finish_motion_reanchor()
        remaining_time()
        if completed:
            return outcome


def _follow_tracked_target(
    hardware: PiperHardware,
    camera: WristCamera,
    frame,
    target_center: np.ndarray,
    target_tcp: np.ndarray,
    arm_config,
    follow_config,
    label: str,
    linear: bool = False,
    show_preview: bool = False,
    identity_tracker: _LiveIdentityTracker | _TapirIdentityTracker | None = None,
):
    """Execute a slow move while propagating the labelled rack identity."""
    current_frame = frame
    current_target = np.asarray(target_center, dtype=np.float64).copy()
    tracking_result = None
    margin = int(follow_config["image_margin_px"])
    updates = 0
    last_report = 0.0
    diagnostic_samples: list[
        tuple[int, np.ndarray, np.ndarray, float | None, dict | None]
    ] = []
    save_diagnostics = bool(
        follow_config.get("save_tracking_debug_images", True)
        and follow_config.get("_diagnostic_directory")
    )
    diagnostic_interval = max(
        1, int(follow_config.get("diagnostic_frame_interval", 5))
    )

    def save_diagnostic_samples() -> None:
        """Flush sampled travel frames after motion, outside the real-time loop."""
        if not diagnostic_samples:
            return
        directory = (
            Path(str(follow_config["_diagnostic_directory"]))
            / "debug_images"
        )
        directory.mkdir(parents=True, exist_ok=True)
        stem = "".join(
            character if character.isalnum() else "_"
            for character in label.lower()
        ).strip("_")
        for (
            frame_index,
            color,
            center,
            radius,
            close_debug,
        ) in diagnostic_samples:
            prefix = directory / f"travel_{stem}_{frame_index:05d}"
            cv2.imwrite(str(prefix) + "_raw.png", color)
            overlay = _draw_identity_overlay(
                color,
                center,
                f"{label.upper()} frame={frame_index}",
                radius_px=radius,
            )
            if close_debug is not None:
                for point, color_value, marker, text_value in (
                    (
                        close_debug["expected"],
                        (255, 255, 0),
                        cv2.MARKER_TILTED_CROSS,
                        "FLOW",
                    ),
                    (
                        close_debug["measured"],
                        (0, 255, 255),
                        cv2.MARKER_SQUARE,
                        "DETECT",
                    ),
                    (
                        close_debug["anchor"],
                        (255, 0, 0),
                        cv2.MARKER_DIAMOND,
                        "ANCHOR",
                    ),
                ):
                    pixel = tuple(np.round(point).astype(int))
                    cv2.drawMarker(
                        overlay,
                        pixel,
                        color_value,
                        marker,
                        14,
                        2,
                    )
                    cv2.putText(
                        overlay,
                        text_value,
                        (pixel[0] + 5, pixel[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.32,
                        color_value,
                        1,
                        cv2.LINE_AA,
                    )
                cv2.putText(
                    overlay,
                    "DETECT %s residual=%.2fpx"
                    % (
                        "ACCEPT" if close_debug["accepted"] else "HOLD",
                        close_debug["residual"],
                    ),
                    (12, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 255, 0)
                    if close_debug["accepted"]
                    else (0, 165, 255),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imwrite(
                str(prefix) + "_overlay.png",
                overlay,
            )

    def close_tracking_debug():
        if tracking_result is not None:
            return tracking_result.close_debug
        if not isinstance(identity_tracker, _TapirIdentityTracker):
            return None
        if not identity_tracker.close_detector_mode:
            return None
        return {
            "expected": np.asarray(
                identity_tracker.close_detector_last_expected_center_px,
                dtype=np.float64,
            ).copy(),
            "measured": np.asarray(
                identity_tracker.close_detector_last_measured_center_px,
                dtype=np.float64,
            ).copy(),
            "anchor": np.asarray(
                identity_tracker.close_detector_last_flow_anchor_px,
                dtype=np.float64,
            ).copy(),
            "accepted": bool(
                identity_tracker.close_detector_last_detection_accepted
            ),
            "residual": float(
                identity_tracker.close_detector_last_frame_residual_px
            ),
        }

    def append_diagnostic(frame_index: int) -> None:
        diagnostic_samples.append(
            (
                frame_index,
                current_frame.color.copy(),
                current_target.copy(),
                (
                    None
                    if identity_tracker is None
                    else (
                        tracking_result.radius_px if tracking_result is not None
                        else float(identity_tracker.target_radius_px)
                    )
                ),
                close_tracking_debug(),
            )
        )

    def update_tracking(result=None) -> None:
        nonlocal current_frame, current_target, updates, last_report, tracking_result
        if result is not None:
            if tracking_result is not None and result is tracking_result:
                return
            tracking_result = result
            current_frame = result.frame
            current_target = np.asarray(result.center, dtype=np.float64)
            tracked_points = result.points
        elif identity_tracker is not None:
            next_frame = camera.capture()
            identity_tracker.update_frame(next_frame)
            # update_frame keeps the final image available for diagnostics,
            # but live motion must never continue on its last valid pixel.
            current_target = identity_tracker.target_center.copy()
            current_frame = identity_tracker.frame
            try:
                identity_tracker.raise_if_failed()
            except RuntimeError:
                if save_diagnostics:
                    append_diagnostic(updates + 1)
                raise
            tracked_points = identity_tracker.last_points
        else:
            next_frame = camera.capture()
            track = track_target_center(
                current_frame.color,
                next_frame.color,
                current_target,
                int(follow_config["target_flow_roi_radius_px"]),
                int(follow_config["target_flow_min_points"]),
                float(follow_config["target_flow_max_jump_px"]),
                float(follow_config["target_flow_lk_error_max"]),
            )
            current_target = track.center
            current_frame = next_frame
            tracked_points = track.points
        height, width = current_frame.color.shape[:2]
        if not (
            margin <= current_target[0] < width - margin
            and margin <= current_target[1] < height - margin
        ):
            raise RuntimeError(
                f"locked target left the usable D435 field at "
                f"{current_target.tolist()} during {label}"
            )
        updates += 1
        now = time.monotonic()
        if now - last_report >= 1.0:
            print(
                "%s live target=[%.1f, %.1f] px points=%d frame=%d"
                % (
                    label,
                    current_target[0],
                    current_target[1],
                    tracked_points,
                    updates,
                ),
                flush=True,
            )
            last_report = now
        if result is None or show_preview:
            _show_identity_preview(
                show_preview,
                current_frame.color,
                current_target,
                f"{label.upper()} CONTINUOUS frame={updates}",
                radius_px=(
                    None if identity_tracker is None
                    else (
                        result.radius_px if result is not None
                        else identity_tracker.target_radius_px
                    )
                ),
                frame_timestamp=getattr(current_frame, "timestamp", None),
                source_frame_number=getattr(current_frame, "source_frame_number", None),
            )
        if save_diagnostics and (
            updates == 1 or updates % diagnostic_interval == 0
        ):
            append_diagnostic(updates)

    normal_speed = int(arm_config["speed_percent"])
    descent_speed = int(
        follow_config.get("continuous_descent_speed_percent", 3)
    )
    position_tolerance_m = float(
        follow_config.get(
            "motion_position_tolerance_m",
            arm_config["motion_position_tolerance_m"],
        )
    )
    if not 1 <= descent_speed <= 100:
        raise RuntimeError(
            "target_follow continuous_descent_speed_percent must be 1..100"
        )
    if not 0.0 < position_tolerance_m <= 0.005:
        raise RuntimeError(
            "target_follow motion_position_tolerance_m must be in (0, 0.005]"
        )
    print(
        "【参数】高位至低位连续下降速度：%d%%；到位容差 %.1f mm"
        % (descent_speed, position_tolerance_m * 1000.0),
        flush=True,
    )
    try:
        hardware.robot.set_speed_percent(descent_speed)
        time.sleep(0.1)
        try:
            asynchronous = (
                isinstance(identity_tracker, _TapirIdentityTracker)
                and identity_tracker.worker is not None
            )

            def move(progress_callback, timeout_s):
                return hardware.move_to_tcp_target(
                    target_tcp,
                    position_tolerance_m,
                    timeout_s,
                    stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                    orientation_tolerance_rad=float(
                        arm_config["motion_orientation_tolerance_rad"]
                    ),
                    completion_fraction=float(
                        arm_config["motion_completion_fraction"]
                    ),
                    label=label,
                    linear=linear,
                    progress_callback=progress_callback,
                    progress_interval_s=0.03 if asynchronous else 0.06,
                    abort_on_progress_error=True,
                )

            timeout_s = float(arm_config["motion_timeout_s"])
            try:
                if asynchronous:
                    _move_with_motion_tracking(
                        hardware, identity_tracker, move, timeout_s, update_tracking,
                    )
                else:
                    move(update_tracking, timeout_s)
            except RuntimeError as error:
                # The Piper position loop can time out with a final Z residual
                # of about 1--2 mm even though XY and orientation are already
                # on target.  Treat that bounded, one-shot case as reached so
                # the low-view servo can take over; keep tracking/identity and
                # larger motion failures fail-closed.
                message = str(error).lower()
                actual = hardware.snapshot().tcp_pose
                xy_error = float(np.linalg.norm(actual[:2] - target_tcp[:2]))
                z_error = abs(float(actual[2] - target_tcp[2]))
                orientation_error = rotation_error_rad(
                    actual[3:], target_tcp[3:]
                )
                near_target = (
                    ("timed out" in message or "timeout" in message)
                    and xy_error <= max(0.0015, position_tolerance_m)
                    and z_error <= max(0.0025, 1.5 * position_tolerance_m)
                    and orientation_error <= 0.03
                )
                if not near_target:
                    raise
                print(
                    "【警告】%s 接近目标时超时但已在容差内，继续低位视觉伺服："
                    "XY=%.3f mm，Z=%.3f mm，姿态=%.4f rad。"
                    % (label, xy_error * 1000.0, z_error * 1000.0, orientation_error),
                    flush=True,
                )
            tracking_result = None
        finally:
            hardware.robot.set_speed_percent(normal_speed)
            time.sleep(0.1)
        if identity_tracker is not None:
            identity_tracker.raise_if_failed()
        update_tracking()
        if identity_tracker is not None:
            identity_tracker.raise_if_failed()
    finally:
        save_diagnostic_samples()
    return current_frame, current_target, hardware.snapshot().tcp_pose


def _local_detection(image: np.ndarray, gripper_center, config):
    return detect_local_tube_center(
        image,
        tuple(np.asarray(gripper_center, dtype=np.float64)),
        int(config["acquisition_radius_px"]),
        config["tube_hue_ranges"],
        int(config["tube_min_saturation"]),
        float(config["tube_hough_param1"]),
        float(config["tube_hough_param2"]),
        int(config["tube_min_radius_px"]),
        int(config["tube_max_radius_px"]),
    )


def _stable_local_detection(
    hardware: PiperHardware,
    camera: WristCamera,
    expected_center: np.ndarray,
    config,
) -> tuple[object, LocalTubeObservation, float]:
    """Re-detect one identity-bounded tube opening over stopped frames."""
    frame_count = int(config.get("precise_detection_frames", 7))
    minimum_inliers = int(config.get("precise_detection_min_inliers", 5))
    maximum_spread = float(config.get("precise_detection_max_spread_px", 2.0))
    if frame_count < 3 or minimum_inliers < 2 or minimum_inliers > frame_count:
        raise RuntimeError("invalid precise low-view frame/inlier configuration")
    hardware.wait_for_tcp_still(
        stable_duration_s=float(config.get("precise_settle_duration_s", 0.6)),
        translation_span_m=float(
            config.get("precise_settle_translation_span_m", 0.00015)
        ),
        orientation_span_rad=float(
            config.get("precise_settle_orientation_span_rad", 0.002)
        ),
        timeout_s=float(config.get("precise_settle_timeout_s", 5.0)),
    )
    discard_frames = int(config.get("precise_detection_discard_frames", 3))
    if discard_frames > 0:
        camera.capture_sequence(discard_frames)
    frames = camera.capture_sequence(frame_count)
    observations = []
    detection_errors = []
    for captured in frames:
        try:
            observation = detect_precise_tube_rim_center(
                captured.color,
                tuple(np.asarray(expected_center, dtype=np.float64)),
                int(config["acquisition_radius_px"]),
                config["tube_hue_ranges"],
                int(config["tube_min_saturation"]),
                float(config["tube_hough_param1"]),
                float(config["tube_hough_param2"]),
                int(config["tube_min_radius_px"]),
                int(config["tube_max_radius_px"]),
                identity_radius_px=float(
                    config.get(
                        "precise_identity_radius_px",
                        config["acquisition_radius_px"],
                    )
                ),
                pale_minimum_value=int(
                    config.get("ellipse_pale_minimum_value", 105)
                ),
                pale_neutral_ratio=float(
                    config.get("ellipse_pale_neutral_ratio", 0.42)
                ),
                ransac_iterations=int(
                    config.get("ellipse_ransac_iterations", 320)
                ),
                inlier_threshold_px=float(
                    config.get("ellipse_inlier_threshold_px", 1.6)
                ),
                minimum_inliers=int(
                    config.get("ellipse_minimum_inliers", 18)
                ),
                minimum_arc_coverage_deg=float(
                    config.get("ellipse_minimum_arc_coverage_deg", 145.0)
                ),
                minimum_axis_ratio=float(
                    config.get("ellipse_minimum_axis_ratio", 0.45)
                ),
                mouth_rim_only=bool(config.get("low_view_mouth_rim_only", False)),
                bilateral_rim_only=bool(
                    config.get("low_view_bilateral_rim_only", False)
                ),
                minimum_confidence=float(
                    config.get("ellipse_minimum_confidence", 0.0)
                ),
            )
            shift = float(
                np.linalg.norm(
                    np.asarray(observation.center, dtype=np.float64)
                    - np.asarray(expected_center, dtype=np.float64)
                )
            )
            identity_radius = float(
                config.get(
                    "precise_identity_radius_px",
                    config["acquisition_radius_px"],
                )
            )
            if shift > identity_radius:
                raise RuntimeError(
                    "tube-opening correction crossed the low-view identity "
                    f"gate: {shift:.2f} px > {identity_radius:.2f} px"
                )
            observations.append(observation)
        except RuntimeError as error:
            detection_errors.append(str(error))
            continue
    if len(observations) < minimum_inliers:
        detail = (
            detection_errors[-1]
            if detection_errors
            else "no detector exception was reported"
        )
        raise RuntimeError(
            "identity-bounded low-view tube opening detection retained only "
            f"{len(observations)}/{frame_count} frames; last_error={detail}"
        )
    centers = np.asarray(
        [observation.center for observation in observations], dtype=np.float64
    )
    temporal_median = np.median(centers, axis=0)
    distances = np.linalg.norm(centers - temporal_median, axis=1)
    inliers = distances <= maximum_spread
    if int(np.count_nonzero(inliers)) < minimum_inliers:
        raise RuntimeError(
            "low-view tube opening center is unstable: "
            f"spread={float(np.max(distances)):.2f} px; "
            f"centers={np.round(centers, 2).tolist()}"
        )
    fused_center = np.median(centers[inliers], axis=0)
    spread = float(
        np.max(np.linalg.norm(centers[inliers] - fused_center, axis=1))
    )
    confidence = float(
        np.median(
            [
                observation.confidence
                for observation, accepted in zip(observations, inliers)
                if accepted
            ]
        )
    )
    candidate_count = int(
        round(
            np.median(
                [
                    observation.candidate_count
                    for observation, accepted in zip(observations, inliers)
                    if accepted
                ]
            )
        )
    )
    accepted_radii = [
        observation.radius_px
        for observation, accepted in zip(observations, inliers)
        if accepted and observation.radius_px is not None
    ]
    radius_px = (
        None if not accepted_radii else float(np.median(accepted_radii))
    )
    accepted_axes = [
        observation.ellipse_axes_px
        for observation, accepted in zip(observations, inliers)
        if accepted and observation.ellipse_axes_px is not None
    ]
    ellipse_axes_px = (
        None
        if not accepted_axes
        else tuple(np.median(np.asarray(accepted_axes), axis=0).tolist())
    )
    accepted_angles = [
        observation.ellipse_angle_deg
        for observation, accepted in zip(observations, inliers)
        if accepted and observation.ellipse_angle_deg is not None
    ]
    accepted_support = [
        observation.inlier_fraction
        for observation, accepted in zip(observations, inliers)
        if accepted and observation.inlier_fraction is not None
    ]
    accepted_coverage = [
        observation.arc_coverage_deg
        for observation, accepted in zip(observations, inliers)
        if accepted and observation.arc_coverage_deg is not None
    ]
    return (
        median_observation(frames),
        LocalTubeObservation(
            center=(float(fused_center[0]), float(fused_center[1])),
            confidence=confidence,
            candidate_count=candidate_count,
            radius_px=radius_px,
            ellipse_axes_px=ellipse_axes_px,
            ellipse_angle_deg=(
                None
                if not accepted_angles
                else float(np.median(accepted_angles))
            ),
            inlier_fraction=(
                None
                if not accepted_support
                else float(np.median(accepted_support))
            ),
            arc_coverage_deg=(
                None
                if not accepted_coverage
                else float(np.median(accepted_coverage))
            ),
        ),
        spread,
    )


def _select_closed_loop_detection(
    observations: list[LocalTubeObservation],
    expected_center: np.ndarray,
    correction_max_px: float,
    correction_alpha: float,
    *,
    use_temporal_consensus: bool = False,
) -> tuple[LocalTubeObservation, float, float]:
    """Select and safely blend one fresh low-view tube observation.

    The motion tracker already predicts where the same semantic tube should be
    after each XY command. A fresh ellipse may correct that prediction, while
    the identity and innovation gates prevent a partial/occluded rim from
    pulling E2 into an adjacent slot. Temporal-consensus mode first finds the
    stopped-frame medoid so one glare-biased fit cannot win merely because it
    lies closer to the old, already biased prediction.
    """
    if not observations:
        raise RuntimeError("closed-loop tube redetection found no valid ellipse")
    expected = np.asarray(expected_center, dtype=np.float64)
    if expected.shape != (2,) or not np.isfinite(expected).all():
        raise ValueError("expected tube center must contain two finite values")
    maximum = float(correction_max_px)
    alpha = float(correction_alpha)
    if maximum <= 0.0 or not np.isfinite(maximum):
        raise ValueError("closed-loop correction limit must be positive")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("closed-loop correction alpha must be in (0, 1]")

    selection_center = expected
    if use_temporal_consensus:
        # A true physical rim remains at the same stopped-frame location,
        # whereas glare and partial finger occlusion tend to produce isolated
        # ellipse hypotheses. Select the temporal medoid before applying the
        # semantic identity/correction gates so the propagated point does not
        # bias the fit toward one side of the tube mouth.
        centers = np.asarray(
            [observation.center for observation in observations],
            dtype=np.float64,
        )
        selection_center = np.median(centers, axis=0)
    selected = min(
        observations,
        key=lambda observation: (
            float(
                np.linalg.norm(
                    np.asarray(observation.center, dtype=np.float64)
                    - selection_center
                )
            ),
            -float(observation.confidence),
        ),
    )
    detected = np.asarray(selected.center, dtype=np.float64)
    raw_correction = detected - expected
    raw_norm = float(np.linalg.norm(raw_correction))
    limited = raw_correction.copy()
    if raw_norm > maximum:
        limited *= maximum / raw_norm
    applied = alpha * limited
    filtered = expected + applied
    return (
        LocalTubeObservation(
            center=(float(filtered[0]), float(filtered[1])),
            confidence=float(selected.confidence),
            candidate_count=int(selected.candidate_count),
            radius_px=selected.radius_px,
            ellipse_axes_px=selected.ellipse_axes_px,
            ellipse_angle_deg=selected.ellipse_angle_deg,
            inlier_fraction=selected.inlier_fraction,
            arc_coverage_deg=selected.arc_coverage_deg,
            raw_center=selected.raw_center or selected.center,
        ),
        raw_norm,
        float(np.linalg.norm(applied)),
    )


def _redetect_local_after_motion(
    hardware: PiperHardware,
    camera: WristCamera,
    expected_center: np.ndarray,
    config,
) -> tuple[object, LocalTubeObservation, float]:
    """Re-detect the same opening from fresh frames after one servo move.

    Both the pale-rim ellipse and the red-ring/dark-opening fusion are
    measured independently.  The configuration chooses the primary family;
    when the oblique low view clips the pale rim, fusion avoids fitting a
    neighbouring highlight as the tube axis.
    """
    hardware.wait_for_tcp_still(
        stable_duration_s=float(config.get("precise_settle_duration_s", 0.6)),
        translation_span_m=float(
            config.get("precise_settle_translation_span_m", 0.00015)
        ),
        orientation_span_rad=float(
            config.get("precise_settle_orientation_span_rad", 0.002)
        ),
        timeout_s=float(config.get("precise_settle_timeout_s", 5.0)),
        **({"reuse_recent_s": .35, "unstable_duration_s": max(.6,
            float(config.get("precise_settle_duration_s", .6)))}
            if config.get("reuse_tcp_still_proof", False) else {}),
    )
    discard = int(config.get("closed_loop_detection_discard_frames", 2))
    if discard > 0:
        camera.capture_sequence(discard)
    frame_count = int(config.get("closed_loop_detection_frames", 5))
    if frame_count < 1:
        raise RuntimeError("closed-loop detection frame count must be positive")
    frames = camera.capture_sequence(frame_count)
    if config.get("closed_loop_require_independent_frames", False):
        timestamps = np.asarray(
            [getattr(captured, "timestamp", np.nan) for captured in frames],
            dtype=np.float64,
        )
        numbers = [
            getattr(captured, "source_frame_number", None) for captured in frames
        ]
        if (
            len(frames) != frame_count
            or not np.all(np.isfinite(timestamps))
            or not np.all(np.diff(timestamps) > 0.0)
            or (
                all(number is not None for number in numbers)
                and len(set(numbers)) != frame_count
            )
        ):
            raise RuntimeError(
                "post-motion verification requires independent fresh frames"
            )
    expected = np.asarray(expected_center, dtype=np.float64)
    observations: list[LocalTubeObservation] = []
    accepted_frames = []
    accepted_methods = []
    errors = []
    required_family = config.get("closed_loop_required_method_family")
    if required_family is not None:
        required_family = str(required_family)
        if required_family not in ("ellipse", "fusion"):
            raise RuntimeError(
                "closed_loop_required_method_family must be ellipse or fusion"
            )
    ellipse_primary = bool(config.get("closed_loop_ellipse_primary", True))
    allow_fusion_fallback = bool(
        config.get("closed_loop_allow_fusion_fallback", True)
    )
    for captured in frames:
        fusion = None
        ellipse = None
        frame_errors = []
        def measure_ellipse():
            try:
                ellipse = detect_precise_tube_rim_center(
                    captured.color,
                    tuple(expected),
                    int(config["acquisition_radius_px"]),
                    config["tube_hue_ranges"],
                    int(config["tube_min_saturation"]),
                    float(config["tube_hough_param1"]),
                    float(config["tube_hough_param2"]),
                    int(config["tube_min_radius_px"]),
                    int(config["tube_max_radius_px"]),
                    identity_radius_px=float(config["precise_identity_radius_px"]),
                    pale_minimum_value=int(
                        config.get("ellipse_pale_minimum_value", 105)
                    ),
                    pale_neutral_ratio=float(
                        config.get("ellipse_pale_neutral_ratio", 0.42)
                    ),
                    ransac_iterations=int(
                        config.get("ellipse_ransac_iterations", 320)
                    ),
                    inlier_threshold_px=float(
                        config.get("ellipse_inlier_threshold_px", 1.6)
                    ),
                    minimum_inliers=int(
                        config.get("ellipse_minimum_inliers", 18)
                    ),
                    minimum_arc_coverage_deg=float(
                        config.get("ellipse_minimum_arc_coverage_deg", 145.0)
                    ),
                    minimum_axis_ratio=float(
                        config.get("ellipse_minimum_axis_ratio", 0.45)
                    ),
                    mouth_rim_only=bool(config.get("low_view_mouth_rim_only", False)),
                    bilateral_rim_only=bool(
                        config.get("low_view_bilateral_rim_only", False)
                    ),
                    minimum_confidence=float(
                        config.get("ellipse_minimum_confidence", 0.0)
                    ),
                )
            except RuntimeError as error:
                ellipse = None
                frame_errors.append(f"ellipse: {error}")
            return ellipse

        def measure_fusion():
            try:
                fusion = detect_local_tube_center(
                    captured.color,
                    tuple(expected),
                    int(config["acquisition_radius_px"]),
                    config["tube_hue_ranges"],
                    int(config["tube_min_saturation"]),
                    float(config["tube_hough_param1"]),
                    float(config["tube_hough_param2"]),
                    int(config["tube_min_radius_px"]),
                    int(config["tube_max_radius_px"]),
                    identity_radius_px=float(config["precise_identity_radius_px"]),
                    use_bright_rim=False,
                )
                minimum_confidence = float(
                    config.get("closed_loop_fusion_minimum_confidence", 0.15)
                )
                if float(fusion.confidence) < minimum_confidence:
                    raise RuntimeError(
                        "Hough/red-ring/dark-hole fusion confidence is too low: "
                        f"{fusion.confidence:.3f} < {minimum_confidence:.3f}"
                    )
            except RuntimeError as error:
                fusion = None
                frame_errors.append(f"fusion: {error}")
            return fusion

        primary_only = bool(config.get("closed_loop_primary_only", False))
        if ellipse_primary:
            ellipse = measure_ellipse()
            if not primary_only or (ellipse is None and allow_fusion_fallback):
                fusion = measure_fusion()
        else:
            fusion = measure_fusion()
            if not primary_only or fusion is None:
                ellipse = measure_ellipse()

        method = None
        observation = None
        if ellipse_primary and ellipse is not None:
            observation = ellipse
            method = "ransac-primary"
        elif ellipse_primary and fusion is not None and allow_fusion_fallback:
            observation = fusion
            method = "fusion-fallback"
        elif not ellipse_primary and fusion is not None:
            observation = fusion
            method = "fusion"
            if ellipse is not None and required_family != "fusion":
                agreement = float(
                    np.linalg.norm(
                        np.asarray(ellipse.center, dtype=np.float64)
                        - np.asarray(fusion.center, dtype=np.float64)
                    )
                )
                agreement_limit = float(
                    config.get(
                        "closed_loop_ransac_refine_agreement_px",
                        max(2.0, float(config["closed_loop_correction_max_px"])),
                    )
                )
                if agreement <= agreement_limit:
                    observation = ellipse
                    method = "fusion+ransac"
                else:
                    frame_errors.append(
                        "ellipse: refinement disagreed with fusion by "
                        f"{agreement:.2f} px > {agreement_limit:.2f} px"
                    )
        elif not ellipse_primary and ellipse is not None:
            observation = ellipse
            method = "ransac-fallback"

        if observation is not None:
            observations.append(observation)
            accepted_frames.append(captured)
            accepted_methods.append(method)
        else:
            errors.append("; ".join(frame_errors))
    if "verification_objective_px" in config:
        objective = np.asarray(config["verification_objective_px"], dtype=float)
        tolerance = float(config["verification_tolerance_px"])
        aligned = [np.linalg.norm(np.asarray(o.center) - objective) <= tolerance
                   for o in observations]
        if not all(aligned):
            errors.append("real mouth alignment exceeds %.2f px tolerance" % tolerance)
        observations = [o for o, ok in zip(observations, aligned) if ok]
        accepted_frames = [f for f, ok in zip(accepted_frames, aligned) if ok]
        accepted_methods = [m for m, ok in zip(accepted_methods, aligned) if ok]
    minimum_successes = int(
        config.get("closed_loop_detection_min_successes", 1)
    )
    if observations and config.get("closed_loop_shape_consensus_enabled", False):
        groups = observation_groups(
            observations, float(config.get("closed_loop_consensus_radius_px", 4.0)),
            float(config.get("closed_loop_size_spread_px", 4.0)),
        )
        mask = groups[0] if groups else np.zeros(len(observations), dtype=bool)
        errors.append("mouth contour groups: " + str([
            np.flatnonzero(group).tolist() for group in groups]))
        observations = [o for o, ok in zip(observations, mask) if ok]
        accepted_frames = [f for f, ok in zip(accepted_frames, mask) if ok]
        accepted_methods = [m for m, ok in zip(accepted_methods, mask) if ok]
    consensus_radius = config.get("closed_loop_consensus_radius_px")
    if observations and consensus_radius is not None:
        consensus_radius = float(consensus_radius)
        centers = np.asarray(
            [observation.center for observation in observations],
            dtype=np.float64,
        )
        temporal_center = np.median(centers, axis=0)
        consensus = (
            np.linalg.norm(centers - temporal_center, axis=1)
            <= consensus_radius
        )
        observations = [
            observation
            for observation, accepted in zip(observations, consensus)
            if accepted
        ]
        accepted_frames = [
            captured
            for captured, accepted in zip(accepted_frames, consensus)
            if accepted
        ]
        accepted_methods = [
            method
            for method, accepted in zip(accepted_methods, consensus)
            if accepted
        ]
    if required_family is not None:
        def method_matches(method: str) -> bool:
            if required_family == "ellipse":
                return method in (
                    "ransac-primary",
                    "ransac-fallback",
                    "fusion+ransac",
                )
            return method in ("fusion", "fusion-fallback")

        family_mask = [method_matches(method) for method in accepted_methods]
        observations = [
            observation
            for observation, accepted in zip(observations, family_mask)
            if accepted
        ]
        accepted_frames = [
            captured
            for captured, accepted in zip(accepted_frames, family_mask)
            if accepted
        ]
        accepted_methods = [
            method
            for method, accepted in zip(accepted_methods, family_mask)
            if accepted
        ]
    if len(observations) < minimum_successes:
        detail = errors[-1] if errors else "no detector exception was reported"
        if not bool(config.get("closed_loop_allow_identity_hold", True)):
            raise RuntimeError(
                "fresh post-motion tube redetection retained only "
                f"{len(observations)}/{frame_count} frames; "
                f"last_error={detail}"
            )
        fallback_frame = median_observation(frames)
        print(
            "fresh post-motion tube fusion and ellipse redetection retained "
            "%d/%d frames, below required %d; "
            "holding the motion-propagated semantic target; reason=%s"
            % (len(observations), frame_count, minimum_successes, detail),
            flush=True,
        )
        return (
            fallback_frame,
            LocalTubeObservation(
                center=(float(expected[0]), float(expected[1])),
                confidence=0.0,
                candidate_count=0,
            ),
            0.0,
        )
    correction_limit = float(config["closed_loop_correction_max_px"])
    full_reanchor = bool(
        config.get("closed_loop_full_consensus_reanchor", False)
    )
    if full_reanchor:
        correction_limit = float(config["precise_identity_radius_px"])
    selected, raw_correction, applied_correction = (
        _select_closed_loop_detection(
            observations,
            expected,
            correction_limit,
            (
                1.0
                if full_reanchor
                else float(config.get("closed_loop_center_filter_alpha", 0.45))
            ),
            use_temporal_consensus=bool(
                config.get("closed_loop_use_temporal_consensus", False)
            ),
        )
    )
    raw_innovation_fraction = config.get(
        "closed_loop_raw_innovation_max_pitch_fraction"
    )
    if not full_reanchor and raw_innovation_fraction is not None:
        raw_innovation_fraction = float(raw_innovation_fraction)
        pitch = float(config["low_view_used_pitch_px"])
        if not 0.05 <= raw_innovation_fraction < 0.50:
            raise RuntimeError("invalid closed-loop raw-innovation gate")
        maximum_innovation = raw_innovation_fraction * pitch
        if raw_correction > maximum_innovation:
            message = (
                "fresh tube measurement rejected as a large innovation: "
                "%.2f px > %.2f px; holding the flow-propagated identity"
                % (raw_correction, maximum_innovation)
            )
            if not bool(config.get("closed_loop_allow_identity_hold", True)):
                raise RuntimeError(message)
            print(message, flush=True)
            return (
                median_observation(frames),
                LocalTubeObservation(
                    center=(float(expected[0]), float(expected[1])),
                    confidence=0.0,
                    candidate_count=0,
                ),
                raw_correction,
            )
    selected = replace(selected, measured_frames=frame_count,
                       consensus_frames=len(observations))
    if config.get("closed_loop_shape_consensus_enabled", False):
        selected = replace(selected, raw_center=tuple(np.median([
            o.raw_center or o.center for o in observations
        ], axis=0)))
    selected_center = np.asarray(selected.raw_center or selected.center, dtype=np.float64)
    selected_index = min(
        range(len(observations)),
        key=lambda index: (
            float(
                np.linalg.norm(
                    np.asarray(observations[index].center, dtype=np.float64)
                    - selected_center
                )
            ),
            -float(observations[index].confidence),
        ),
    )
    print(
        "fresh post-motion tube redetection: accepted=%d/%d "
        "selected=%s ellipse_primary=%d fusion=%d refined=%d "
        "ransac_primary=%d fusion_fallback=%d ransac_fallback=%d "
        "raw_correction=%.2f px applied=%.2f px limit=%.2f px "
        "full_reanchor=%d family=%s"
        % (
            len(observations),
            frame_count,
            accepted_methods[selected_index],
            int(ellipse_primary),
            sum(method == "fusion" for method in accepted_methods),
            sum(method == "fusion+ransac" for method in accepted_methods),
            sum(method == "ransac-primary" for method in accepted_methods),
            sum(method == "fusion-fallback" for method in accepted_methods),
            sum(method == "ransac-fallback" for method in accepted_methods),
            raw_correction,
            applied_correction,
            correction_limit,
            int(full_reanchor),
            "any" if required_family is None else required_family,
        ),
        flush=True,
    )
    return accepted_frames[selected_index], selected, raw_correction


def _narrow_and_verify_grasp_target(
    hardware: PiperHardware,
    camera: WristCamera,
    target_center: np.ndarray,
    gripper_center: np.ndarray,
    width_m: float,
    force_n: float,
    width_tolerance_m: float,
    config,
    *,
    image_setpoint: np.ndarray | None = None,
    run_directory: Path | None = None,
    diagnostics: dict | None = None,
    baseline_force_n: float | None = None,
    baseline_options: dict | None = None,
    arm_config=None,
    grasp_config=None,
    jacobian: OnlineImageJacobian | None = None,
    show_preview: bool = False,
):
    """Narrow without arm motion, then finely align and verify fresh rims.

    With servo context, correct XY at the narrowed opening using the existing
    response and objective. Without it, perform only the stationary gate.
    Failure raises before the caller can start the final grasp descent.
    """
    expected = np.asarray(target_center, dtype=np.float64).copy()
    objective = np.asarray(
        gripper_center if image_setpoint is None else image_setpoint,
        dtype=np.float64,
    ).copy()
    before = np.asarray(hardware.snapshot().tcp_pose, dtype=np.float64).copy()
    verification = {
        "passed": False,
        "command_width_m": float(width_m),
        "frame_count": 5,
        "minimum_real_measurements": 3,
        "final_alignment_performed": False,
    }
    if diagnostics is not None:
        diagnostics["pre_descent_verification"] = verification
    check_config = dict(config)
    check_config.update({
        "closed_loop_detection_frames": 5,
        "closed_loop_detection_min_successes": 3,
        "closed_loop_require_independent_frames": True,
        "closed_loop_detection_discard_frames": max(
            2, int(config.get("closed_loop_detection_discard_frames", 2))
        ),
        "closed_loop_allow_identity_hold": False,
        "closed_loop_full_consensus_reanchor": True,
        "closed_loop_use_temporal_consensus": True,
        "runtime_gripper_width_m": float(width_m),
    })

    def require_locked_measurement(observation, correction, anchor):
        center = np.asarray(observation.center, dtype=np.float64)
        identity_error = float(np.linalg.norm(center - anchor))
        if observation.candidate_count < 1 or not np.isfinite(identity_error):
            raise RuntimeError(
                "pre-descent verification needs a real tube measurement"
            )
        if (
            not np.isfinite(correction)
            or correction > float(config["precise_identity_radius_px"])
            or identity_error > float(config["precise_identity_radius_px"])
        ):
            raise RuntimeError(
                "pre-descent measurement left the locked target slot"
            )
        return center, identity_error

    merge_final = bool(config.get("merge_final_verification", False)
                       and arm_config is not None)
    # Retain the strict identity radius and the detector family locked during
    # servo; do not search anew around the gripper or switch to a neighbour.
    try:
        actual_width = hardware.move_gripper(width_m, force_n, width_tolerance_m)
        verification["feedback_width_m"] = float(actual_width)
        # Confirm stable jaw width and effort before photographing the
        # narrowed fingers. Keep this opening through alignment and descent.
        if merge_final:
            hardware.wait_for_gripper_still(width_m, width_tolerance_m)
            effort_baseline = None
        else:
            effort_baseline = hardware.measure_gripper_effort_baseline(
                width_m,
                force_n if baseline_force_n is None else baseline_force_n,
                **({} if baseline_options is None else baseline_options),
            )
            verification["stable_width_m"] = float(effort_baseline.width_m)
        frame, observation, correction = _redetect_local_after_motion(
            hardware, camera, expected, check_config,
        )
        center = np.asarray(observation.center, dtype=np.float64)
        error = float(np.linalg.norm(center - objective))
        identity_error = float(np.linalg.norm(center - expected))
        after = np.asarray(hardware.snapshot().tcp_pose, dtype=np.float64)
        translation = float(np.linalg.norm(after[:3] - before[:3]))
        rotation = float(np.linalg.norm(
            (after[3:] - before[3:] + np.pi) % (2.0 * np.pi) - np.pi
        ))
        tolerance = float(config["alignment_tolerance_px"])
        verification.update({
            "target_center_px": center.tolist(),
            "fixed_objective_px": objective.tolist(),
            "alignment_error_px": error,
            "alignment_tolerance_px": tolerance,
            "identity_error_px": identity_error,
            "raw_correction_px": float(correction),
            "tcp_translation_m": translation,
            "tcp_rotation_rad": rotation,
        })
        if run_directory is not None:
            prefix = "narrowed_target" if arm_config is not None else "pre_descent"
            cv2.imwrite(str(run_directory / f"{prefix}_raw.png"), frame.color)
            cv2.imwrite(
                str(run_directory / f"{prefix}_overlay.png"),
                _draw_local_overlay(
                    frame.color, center, gripper_center, "PRE-DESCENT RECHECK",
                    setpoint=image_setpoint, ellipse=observation,
                ),
            )
        require_locked_measurement(observation, correction, expected)
        if (
            not np.isfinite(translation + rotation)
            or translation > 0.0005
            or rotation > 0.005
        ):
            raise RuntimeError(
                "arm pose changed while narrowing the gripper: "
                f"translation={translation * 1000.0:.3f} mm "
                f"rotation={rotation:.4f} rad"
            )
        if arm_config is not None:
            if grasp_config is None or run_directory is None or jacobian is None:
                raise ValueError(
                    "final grasp alignment needs complete servo context"
                )
            fine_config = dict(check_config)
            maximum_step = min(
                float(config["maximum_step_m"]),
                float(config.get("final_alignment_maximum_step_m", 0.0015)),
            )
            fine_config.update({
                "maximum_step_m": maximum_step,
                "maximum_steps": min(
                    int(config["maximum_steps"]),
                    int(config.get("final_alignment_maximum_steps", 12)),
                ),
                "maximum_total_correction_m": min(
                    float(config.get("maximum_total_correction_m", 0.012)),
                    float(config.get(
                        "final_alignment_maximum_total_correction_m", 0.006
                    )),
                ),
                # Every update uses a full independent consensus, including
                # configurations with V2 shortcuts or a weaker fast profile.
                "fast_closed_loop_detection_frames": 5,
                "fast_closed_loop_detection_min_successes": 3,
                "fast_closed_loop_detection_discard_frames": check_config[
                    "closed_loop_detection_discard_frames"
                ],
                "closed_loop_reject_clipped_identity": True,
                "_v2_reuse_initial_identity_for_stability": False,
                "deadband_visual_tolerance_px": tolerance,
                "update_jacobian_during_alignment": False,
                "defer_final_verification": merge_final,
                "jacobian_cache_enabled": False,
                "alignment_stable_frames": 1 if merge_final else int(
                    config.get("alignment_stable_frames", 3)),
            })
            for key in (
                "fine_maximum_step_m", "first_alignment_step_max_m",
                "minimum_effective_xy_step_m", "xy_rejection_retry_step_m",
            ):
                if key in fine_config:
                    fine_config[key] = min(float(fine_config[key]), maximum_step)
            verification["post_narrow_alignment_error_px"] = error
            verification["final_alignment_performed"] = True
            emit_stage(
                "%.1f mm 开度下进行最终 XY 精对准" % (width_m * 1000.0)
            )
            (
                frame, center, _, _, _, observation,
            ) = _align_locally_at_configured_speed(
                hardware, camera, frame, center, gripper_center, after.copy(),
                run_directory / "final_grasp_servo_trace.csv",
                arm_config=arm_config,
                local_config=fine_config,
                jacobian=jacobian,
                run_probes=not jacobian.valid,
                stage_name="narrow final",
                stable_redetect=True,
                show_preview=show_preview,
                grasp_config=grasp_config,
                image_setpoint=image_setpoint,
                initial_detection=observation,
            )
            # XY motion may change the baseline; reacquire it at the final
            # pose and verify again using frames captured after all motion.
            effort_baseline = hardware.measure_gripper_effort_baseline(
                width_m,
                force_n if baseline_force_n is None else baseline_force_n,
                **({} if baseline_options is None else baseline_options),
            )
            if merge_final:
                check_config["verification_objective_px"] = objective.tolist()
                check_config["verification_tolerance_px"] = tolerance
            expected = np.asarray(center, dtype=np.float64).copy()
            frame, observation, correction = _redetect_local_after_motion(
                hardware, camera, expected, check_config,
            )
            center, identity_error = require_locked_measurement(
                observation, correction, expected,
            )
            final_pose = np.asarray(
                hardware.snapshot().tcp_pose, dtype=np.float64
            )
            final_rotation = float(np.linalg.norm(
                (final_pose[3:] - after[3:] + np.pi) % (2.0 * np.pi) - np.pi
            ))
            final_xy = float(np.linalg.norm(final_pose[:2] - after[:2]))
            if (
                not np.isfinite(final_pose).all()
                or abs(float(final_pose[2] - after[2])) > 0.0005
                or final_rotation > 0.005
                or final_xy > fine_config["maximum_total_correction_m"]
            ):
                raise RuntimeError(
                    "final grasp XY alignment exceeded its pose limits"
                )
            error = float(np.linalg.norm(center - objective))
            verification.update({
                "target_center_px": center.tolist(),
                "alignment_error_px": error,
                "identity_error_px": identity_error,
                "raw_correction_px": float(correction),
                "fine_aligned_tcp_pose": final_pose.tolist(),
                "fine_xy_correction_m": final_xy,
                "stable_width_m": float(effort_baseline.width_m),
                "consensus_frames": observation.consensus_frames,
                "measured_frames": observation.measured_frames,
            })
            cv2.imwrite(str(run_directory / "pre_descent_raw.png"), frame.color)
            cv2.imwrite(
                str(run_directory / "pre_descent_overlay.png"),
                _draw_local_overlay(
                    frame.color, center, gripper_center, "NARROW FINAL VERIFIED",
                    setpoint=image_setpoint, ellipse=observation,
                ),
            )
        if not np.isfinite(error) or not 0.0 < tolerance or error > tolerance:
            raise RuntimeError(
                "pre-descent alignment verification failed after narrowing: "
                f"error={error:.2f} px tolerance={tolerance:.2f} px; "
                "final descent refused"
            )
        verification["passed"] = True
        return frame, observation, error, effort_baseline
    except RuntimeError as failure:
        verification["error"] = str(failure)
        raise


def _redetect_local_with_optional_fast_fallback(
    hardware: PiperHardware,
    camera: WristCamera,
    expected_center: np.ndarray,
    config,
    *,
    allow_fusion_fallback: bool | None = None,
    full_quality: bool = False,
):
    """Run a bounded fast low-view read, then retry the legacy profile.

    The fast profile is useful only after a real XY move, where optical flow
    already predicts the same opening and a short consensus is sufficient for
    the next correction direction.  It is never used for the initial identity
    lock or final verification.  If the short read returns a semantic hold or
    raises a detector error, the old full profile is retried at the same pose;
    a transient segmentation failure therefore costs time but cannot steer
    the arm from an incomplete batch.
    """
    base_config = dict(config)
    detection_config = dict(base_config)
    if not full_quality:
        for destination_key, source_key in (
            (
                "closed_loop_detection_frames",
                "fast_closed_loop_detection_frames",
            ),
            (
                "closed_loop_detection_min_successes",
                "fast_closed_loop_detection_min_successes",
            ),
            (
                "closed_loop_detection_discard_frames",
                "fast_closed_loop_detection_discard_frames",
            ),
            (
                "precise_settle_duration_s",
                "fast_precise_settle_duration_s",
            ),
        ):
            if source_key in base_config:
                detection_config[destination_key] = base_config[source_key]
    if allow_fusion_fallback is not None:
        detection_config["closed_loop_allow_fusion_fallback"] = bool(
            allow_fusion_fallback
        )
        base_config["closed_loop_allow_fusion_fallback"] = bool(
            allow_fusion_fallback
        )

    adaptive_fast = bool(
        not full_quality
        and base_config.get("_v2_adaptive_fast_redetect", False)
        and not base_config.get("closed_loop_primary_only", False)
        and any(
            key in base_config
            for key in (
                "fast_closed_loop_detection_frames",
                "fast_closed_loop_detection_min_successes",
                "fast_closed_loop_detection_discard_frames",
                "fast_precise_settle_duration_s",
            )
        )
    )
    if not adaptive_fast:
        return _redetect_local_after_motion(
            hardware, camera, expected_center, detection_config
        )

    try:
        result = _redetect_local_after_motion(
            hardware, camera, expected_center, detection_config
        )
        if int(result[1].candidate_count) <= 0:
            raise RuntimeError(
                "fast low-view redetection returned a semantic hold"
            )
        print(
            "低位快速复测通过：%d 帧/%d 个有效中心；继续当前伺服步。"
            % (
                int(detection_config.get("closed_loop_detection_frames", 0)),
                int(detection_config.get("closed_loop_detection_min_successes", 0)),
            ),
            flush=True,
        )
        return result
    except RuntimeError as fast_error:
        if "operator stopped" in str(fast_error).lower():
            raise
        print(
            "低位快速复测未通过，保持当前位置并回退完整共识：%s"
            % fast_error,
            flush=True,
        )
        return _redetect_local_after_motion(
            hardware, camera, expected_center, base_config
        )


def _low_view_detection_label(observation: LocalTubeObservation) -> str:
    """Describe whether low-view identity was measured or only propagated."""
    if int(observation.candidate_count) <= 0:
        return "semantic target held; both fusion and RANSAC unavailable"
    if observation.ellipse_axes_px is not None:
        return "tube center measured from an identity-bounded rim ellipse"
    return "tube center measured by Hough/red-ring/dark-hole fusion"


def _configure_precise_low_view(config: dict, pitch_px: float) -> None:
    """Scale the low-view opening detector while excluding adjacent slots."""
    raw_pitch = float(pitch_px)
    minimum_pitch = float(config.get("low_view_pitch_min_px", 0.0))
    maximum_pitch = float(config.get("low_view_pitch_max_px", float("inf")))
    if minimum_pitch < 0.0 or maximum_pitch <= minimum_pitch:
        raise RuntimeError("invalid low-view pitch bounds")
    pitch = float(np.clip(raw_pitch, minimum_pitch, maximum_pitch))
    if not np.isfinite(pitch) or pitch <= 4.0:
        raise RuntimeError(f"invalid low-view tube pitch: {pitch}")
    config["low_view_raw_pitch_px"] = raw_pitch
    config["low_view_used_pitch_px"] = pitch
    identity_fraction = float(
        config.get("precise_identity_radius_pitch_fraction", 0.43)
    )
    if not 0.20 <= identity_fraction < 0.50:
        raise RuntimeError(
            "low-view ellipse identity radius must be in [0.20, 0.50) pitch"
        )
    identity_radius = float(identity_fraction * pitch)
    maximum_radius = max(4, int(round(0.52 * pitch)))
    config["acquisition_radius_px"] = max(
        10,
        int(np.ceil(identity_radius + maximum_radius + 4.0)),
    )
    config["precise_identity_radius_px"] = identity_radius
    config["tube_min_radius_px"] = max(2, int(round(0.20 * pitch)))
    config["tube_max_radius_px"] = max(
        config["tube_min_radius_px"] + 2,
        maximum_radius,
    )
    config["closed_loop_correction_max_px"] = max(
        2.0,
        float(config.get("closed_loop_correction_max_pitch_fraction", 0.08))
        * pitch,
    )
    flow_fraction = float(
        config.get("target_flow_max_jump_pitch_fraction", 0.35)
    )
    if not 0.10 <= flow_fraction < 0.50:
        raise RuntimeError(
            "low-view target-flow jump fraction must remain below half pitch"
        )
    config["target_flow_max_jump_px"] = min(
        float(
            config.get(
                "target_flow_max_jump_px",
                flow_fraction * pitch,
            )
        ),
        flow_fraction * pitch,
    )


def _low_view_reacquisition_reference(
    tracked_center: np.ndarray,
    taught_setpoint: np.ndarray | None,
    config,
) -> tuple[np.ndarray, bool, float]:
    """Use the taught low-view anchor after a clearly drifted image track.

    At the stopped pregrasp pose the requested rack slot was selected by the
    four-corner base-frame interpolation.  The taught image setpoint is
    therefore an independent identity anchor.  It is used only when the live
    image track is already farther away than local visual servo is allowed to
    correct; this prevents a repetitive-grid homography slip from steering
    the low detector toward a neighbouring tube or the rack border.
    """
    tracked = np.asarray(tracked_center, dtype=np.float64)
    if taught_setpoint is None:
        return tracked, False, 0.0
    taught = np.asarray(taught_setpoint, dtype=np.float64)
    discrepancy = float(np.linalg.norm(tracked - taught))
    trigger = float(
        config.get(
            "low_view_teach_reanchor_trigger_px",
            config.get("start_error_max_px", 90.0),
        )
    )
    if discrepancy <= trigger:
        return tracked, False, discrepancy
    return taught, True, discrepancy


def _validate_high_target_association(
    target_center: np.ndarray,
    gripper_center: np.ndarray,
    pitch_px: float,
    follow_config,
) -> tuple[float, float]:
    """Reject a tracked slot that accumulated one-cell drift before descent."""
    target = np.asarray(target_center, dtype=np.float64)
    gripper = np.asarray(gripper_center, dtype=np.float64)
    pitch = float(pitch_px)
    if target.shape != (2,) or gripper.shape != (2,) or pitch <= 4.0:
        raise ValueError("invalid high-pose target association geometry")
    horizontal_error = float(abs(target[0] - gripper[0]))
    distance = float(np.linalg.norm(target - gripper))
    maximum_horizontal = float(
        follow_config.get(
            "high_association_max_horizontal_pitch_fraction",
            0.70,
        )
    ) * pitch
    maximum_distance = float(
        follow_config.get(
            "high_association_max_distance_pitch_fraction",
            2.80,
        )
    ) * pitch
    # The wrist camera sees the gripper at nearly fixed image scale while
    # the measured tube pitch shrinks near the rack edge.  Keep the physical
    # high-pose tool-to-tube envelope from tightening with that local pitch.
    maximum_distance = max(
        maximum_distance,
        float(follow_config.get("high_association_distance_floor_px", 0.0)),
    )
    if horizontal_error > maximum_horizontal or distance > maximum_distance:
        raise RuntimeError(
            "high-pose target association is inconsistent with the fixed "
            "gripper geometry: horizontal=%.2f/%.2f px "
            "distance=%.2f/%.2f px pitch=%.2f px; refusing descent"
            % (
                horizontal_error,
                maximum_horizontal,
                distance,
                maximum_distance,
                pitch,
            )
        )
    return horizontal_error, distance


def _high_view_tracked_slot_reference(tracker, target, pitch, match_fraction):
    """Use the current registered slot only with fresh, validated identity."""
    tracker.validate_motion_identity()
    centers = getattr(tracker, "rack_centers", None)
    slot = getattr(tracker, "target_slot", None)
    if not isinstance(centers, dict) or slot not in centers:
        raise RuntimeError("high-view tracked slot reference is unavailable")
    if getattr(tracker, "semantic_anchor_error", None) is not None:
        raise RuntimeError("high-view tracked slot lacks fresh semantic evidence")
    if (hasattr(tracker, "semantic_anchor_updates")
            and int(tracker.semantic_anchor_updates) < 3):
        raise RuntimeError("high-view tracked slot has too few semantic updates")
    reference = np.asarray(centers[slot], dtype=np.float64)
    if (reference.shape != (2,) or not np.isfinite(reference).all()
            or target.shape != (2,) or not np.isfinite(target).all()):
        raise RuntimeError("high-view tracked slot reference is invalid")
    separation = float(np.linalg.norm(reference - target))
    if separation > match_fraction * pitch:
        # During a long wrist-camera move the cached rack lattice can retain
        # the observation-pose projection while TAPIR has already accumulated
        # fresh same-slot semantic anchors at the high pose.  In that case the
        # current target is the safer stopped-view search centre.  Keep a
        # bounded gate so a genuine slot jump still fails closed.
        fresh_updates = int(getattr(tracker, "semantic_anchor_updates", 0))
        semantic_error = getattr(tracker, "semantic_anchor_error", None)
        recovery_limit = float(
            getattr(tracker, "target_pitch_px", pitch)
        ) * 1.20
        if fresh_updates >= 3 and semantic_error is None and separation <= recovery_limit:
            print(
                "【信息】高位缓存槽位投影偏移 %.2f px；使用已通过语义锚定的"
                "当前 TAPIR 中心继续复核。" % separation,
                flush=True,
            )
            return target.copy()
        raise RuntimeError("high-view tracked target disagrees with its rack slot")
    return reference.copy()


class _HighViewOpeningVerificationError(RuntimeError):
    """Request one fresh stopped-view retry, without accepting weaker evidence."""


def _verify_high_view_identity(
    camera,
    tracker,
    grasp_config,
    perception_config,
    follow_config,
    run_directory: Path,
) -> tuple[object, np.ndarray, np.ndarray, dict]:
    """Confirm one stopped high-view slot using the tool and tube opening."""
    config = dict(follow_config.get("high_view_verification") or {})
    frame_count = int(config.get("frames", 5))
    minimum_inliers = int(config.get("minimum_inliers", 3))
    opening_x_offset = float(config.get("tool_to_opening_x_px", 4.0))
    opening_fraction = float(config.get("opening_identity_pitch_fraction", 0.43))
    tool_opening_fraction = float(
        config.get("tool_opening_max_distance_pitch_fraction", 0.70)
    )
    match_fraction = float(config.get("target_match_pitch_fraction", 0.48))
    minimum_tool_confidence = float(config.get("tool_minimum_confidence", 0.70))
    minimum_confidence = float(config.get("opening_minimum_confidence", 0.55))
    opening_y_px = float(config.get("opening_reference_y_px", 226.0))
    reference_mode = config.get("opening_reference_mode", "tool-pixel")
    use_tracked_slot = reference_mode == "tracked-slot"
    target_spread = float(config.get("target_spread_max_px", 8.0))
    tool_spread = float(config.get("tool_spread_max_px", 8.0))
    opening_spread = float(config.get("opening_spread_max_px", 6.0))
    jaw_gap_spread = float(config.get("jaw_gap_spread_max_px", 8.0))
    consensus_tool_confidence = float(
        config.get(
            "tool_consensus_minimum_confidence",
            min(0.60, minimum_tool_confidence),
        )
    )
    tool_hold_enabled = bool(
        follow_config.get("_v2_high_view_tool_hold_enabled", False)
    )
    tool_hold_max_frames = int(
        follow_config.get("_v2_high_view_tool_hold_max_frames", 0)
    )
    opening_hold_enabled = bool(
        follow_config.get("_v2_high_view_opening_hold_enabled", False)
    )
    opening_hold_max_frames = int(
        follow_config.get("_v2_high_view_opening_hold_max_frames", 0)
    )
    early_exit_enabled = bool(
        follow_config.get("_v2_high_view_early_exit_enabled", False)
    )
    early_exit_min_frames = int(
        follow_config.get("_v2_high_view_early_exit_min_frames", 4)
    )
    if config.get("opening_shape_consensus_enabled", False) and frame_count > 5:
        raise ValueError("high-view contour consensus allows at most five independent frames")
    if not (
        3 <= frame_count <= 9
        and 3 <= minimum_inliers <= frame_count
        and np.isfinite(opening_x_offset)
        and 0.10 <= opening_fraction < 0.50
        and 0.10 <= tool_opening_fraction <= 1.0
        and 0.10 <= match_fraction < 0.50
        and 0.20 <= minimum_tool_confidence <= 0.90
        and 0.20 <= consensus_tool_confidence <= minimum_tool_confidence
        and 0.20 <= minimum_confidence <= 0.90
        and (
            not tool_hold_enabled
            or 1 <= tool_hold_max_frames <= frame_count
        )
        and (
            not opening_hold_enabled
            or 1 <= opening_hold_max_frames <= frame_count
        )
        and (
            not early_exit_enabled
            or 3 <= early_exit_min_frames <= frame_count
        )
        and np.isfinite(opening_y_px)
        and reference_mode in ("tool-pixel", "tracked-slot")
        and all(
            0.0 < limit <= 20.0
            for limit in (
                target_spread,
                tool_spread,
                opening_spread,
                jaw_gap_spread,
            )
        )
    ):
        raise RuntimeError("invalid high-view identity verification settings")
    pitch = float(tracker.target_pitch_px)
    if not np.isfinite(pitch) or pitch <= 4.0:
        raise RuntimeError("invalid high-view target pitch")
    references = dict(config.get("slot_recovery_reference_px") or {})
    reference_value = references.get(str(getattr(tracker, "label", "")))
    reference_fraction = float(
        config.get("slot_recovery_reference_pitch_fraction", 0.25)
    )
    if not 0.05 <= reference_fraction < 0.40:
        raise RuntimeError("invalid high-view slot recovery reference gate")
    reference_acceptance_fraction = float(
        config.get(
            "opening_reference_acceptance_pitch_fraction",
            min(0.16, reference_fraction),
        )
    )
    if not 0.05 <= reference_acceptance_fraction <= reference_fraction:
        raise RuntimeError("invalid high-view opening reference gate")
    configured_reference = None
    if reference_value is not None:
        configured_reference = np.asarray(reference_value, dtype=np.float64)
        if configured_reference.shape != (2,) or not np.isfinite(
            configured_reference
            ).all():
            raise RuntimeError("invalid high-view slot recovery reference")
    reference = None
    reference_source = "none"

    # V1 only has a hand-taught high-view reference for a small set of slots.
    # V2 can promote the already tracked rack-plane slot center to the same
    # bounded reference after several semantic anchors have agreed.  When the
    # V2 preference flag is set, that current semantic estimate wins over a
    # stale hand-taught pixel; the configured value remains a safe fallback.
    semantic_reference = None
    if bool(follow_config.get("_v2_dynamic_high_slot_reference", False)):
        rack_centers = getattr(tracker, "rack_centers", None)
        target_slot = str(getattr(tracker, "target_slot", ""))
        semantic_updates = int(getattr(tracker, "semantic_anchor_updates", 0))
        semantic_misses = int(getattr(tracker, "semantic_anchor_misses", 0))
        minimum_updates = int(
            follow_config.get("_v2_dynamic_high_slot_reference_min_updates", 3)
        )
        maximum_misses = int(
            follow_config.get("_v2_dynamic_high_slot_reference_max_misses", 2)
        )
        # Misses are cumulative over the whole travel. A long move can have
        # several masked frames while still ending on a fresh successful
        # semantic anchor; use a bounded miss fraction instead of rejecting
        # that otherwise current reference.
        maximum_misses = max(maximum_misses, semantic_updates // 2)
        candidate = (
            None
            if not isinstance(rack_centers, dict)
            else rack_centers.get(target_slot)
        )
        if (
            candidate is not None
            and semantic_updates >= minimum_updates
            and semantic_misses <= maximum_misses
            and getattr(tracker, "semantic_anchor_error", None) is None
        ):
            candidate = np.asarray(candidate, dtype=np.float64)
            if candidate.shape == (2,) and np.isfinite(candidate).all():
                semantic_reference = candidate

    prefer_semantic_reference = bool(
        follow_config.get("_v2_prefer_dynamic_high_slot_reference", False)
    )
    if semantic_reference is not None and prefer_semantic_reference:
        reference = semantic_reference
        reference_source = "semantic-rack-plane-preferred"
    elif configured_reference is not None:
        reference = configured_reference
        reference_source = "configured"
    elif semantic_reference is not None:
        reference = semantic_reference
        reference_source = "semantic-rack-plane"
    if use_tracked_slot:
        # The slot identity is already propagated by rack geometry and local
        # flow. Its current Y replaces the old fixed high-view pixel prior;
        # measured tool X, a sub-half-cell gate and real rim support remain
        # independent checks. Do not fall back to a stale taught reference.
        reference = None
        reference_source = "tracked-rack-slot"
    detector_config = dict(follow_config)
    detector_config.update(config)
    if "_v2_high_view_hough_fallback_enabled" in follow_config:
        detector_config["opening_hough_fallback"] = bool(
            follow_config["_v2_high_view_hough_fallback_enabled"]
        )
    if "_v2_high_view_hough_min_red_fraction" in follow_config:
        detector_config["opening_hough_min_red_fraction"] = float(
            follow_config["_v2_high_view_hough_min_red_fraction"]
        )
    detector_config["opening_identity_max_pitch_fraction"] = (
        opening_fraction if reference is None
        else min(opening_fraction, reference_fraction)
    )
    detector_config["opening_minimum_confidence"] = minimum_confidence
    diagnostic_directory = run_directory / "high_view_verification"
    diagnostic_directory.mkdir(parents=True, exist_ok=True)
    high_tool_config = dict(grasp_config)
    high_tool_config["dark_gripper_left_tip_x_range_px"] = config.get(
        "left_tip_x_range_px", [280.0, 315.0]
    )
    high_tool_config["dark_gripper_right_tip_x_range_px"] = config.get(
        "right_tip_x_range_px", [375.0, 415.0]
    )
    high_tool_config["dark_gripper_max_tip_y_difference_fraction"] = float(
        config.get("tip_y_difference_fraction", 0.12)
    )
    if config.get("tip_max_width_px") is not None:
        high_tool_config["dark_gripper_max_tip_width_px"] = float(
            config["tip_max_width_px"]
        )
    records = []
    valid = []
    local_lattices = {}
    last_capture = follow_config.get("_high_view_after_frame")
    last_frame = None
    tracking_error = None
    last_tool_observation = None
    tool_hold_count = 0
    tool_measurement_count = 0
    last_opening_observation = None
    last_opening_center = None
    last_opening_target = None
    opening_hold_count = 0
    opening_measurement_count = 0
    early_exit = False
    fixed_slot_reference = None
    fixed_reference_source = None
    lock_roi = bool(config.get("stationary_roi_enabled", False) and use_tracked_slot)

    consensus_groups = []

    def consensus_mask():
        """Run exactly the same independent contour/geometry gates at any prefix."""
        nonlocal consensus_groups
        if not valid:
            return np.zeros(0, dtype=bool)
        targets = np.asarray([sample[1] for sample in valid])
        tools = np.asarray([sample[2] for sample in valid])
        openings = np.asarray([sample[3] for sample in valid])
        gaps = np.asarray([sample[4] for sample in valid])
        eligible = np.ones(len(valid), dtype=bool)
        grouped = bool(config.get("opening_shape_consensus_enabled", False))
        if lock_roi or grouped:
            eligible &= np.asarray([
                sample[0]["opening_measured"] and not sample[0]["tool_held"]
                and not sample[0]["opening_held"] for sample in valid
            ])
        if grouped:
            axes = [[sample[0]["opening_axis_1_px"], sample[0]["opening_axis_2_px"]]
                    for sample in valid]
            widths = [sample[0]["opening_width_px"] for sample in valid]
            groups = contour_groups(
                openings, axes, widths, eligible,
                float(config.get("opening_center_spread_max_px", 4.0)),
                float(config.get("opening_width_spread_max_px", 4.0)),
            )
        else:
            groups = [eligible]
        consensus_groups = [[valid[i][0]["frame"] for i in np.flatnonzero(mask)]
                            for mask in groups]
        best = np.zeros(len(valid), dtype=bool)
        for mask in groups:
            if not np.any(mask):
                continue
            keep = mask.copy()
            keep &= np.linalg.norm(targets - np.median(targets[mask], axis=0), axis=1) <= target_spread
            keep &= np.linalg.norm(tools - np.median(tools[mask], axis=0), axis=1) <= tool_spread
            keep &= np.abs(gaps - np.median(gaps[mask])) <= jaw_gap_spread
            if reference is not None:
                keep &= np.linalg.norm(openings - reference, axis=1) <= reference_acceptance_fraction * pitch
            else:
                keep &= np.linalg.norm(openings - np.median(openings[mask], axis=0), axis=1) <= opening_spread
            if use_tracked_slot:
                slots = np.asarray([[sample[0]["slot_x_px"], sample[0]["slot_y_px"]]
                                    for sample in valid], dtype=float)
                keep &= np.linalg.norm(slots - np.median(slots[mask], axis=0), axis=1) <= target_spread
                keep &= np.isfinite(slots).all(axis=1)
            if lock_roi:
                edges = np.asarray([[sample[0]["opening_left_px"], sample[0]["opening_right_px"]]
                                    for sample in valid], dtype=float)
                widths = edges[:, 1] - edges[:, 0]
                keep &= np.isfinite(edges).all(axis=1)
                keep &= np.max(np.abs(edges - np.nanmedian(edges[mask], axis=0)), axis=1) <= opening_spread
                keep &= np.abs(widths - np.nanmedian(widths[mask])) <= float(config.get("opening_width_spread_max_px", 4.0))
            # Match the final robust target/real-mouth association gate.
            if np.any(keep):
                separation = np.linalg.norm(np.median(targets[keep], axis=0)
                                            - np.median(openings[keep], axis=0))
                local_indices = [i for i in np.flatnonzero(keep)
                                 if valid[i][0]["local_lattice_measured"]]
                group_pitch = (float(np.median([
                    local_lattices[valid[i][0]["frame"]][2] for i in local_indices
                ])) if len(local_indices) >= minimum_inliers else pitch)
                # Final geometry uses this same independently measured pitch.
                recovery = (reference is not None and np.linalg.norm(
                    np.median(openings[keep], axis=0) - reference
                ) <= reference_fraction * group_pitch)
                if use_tracked_slot and len(local_indices) >= minimum_inliers:
                    recovery = recovery or np.linalg.norm(
                        np.median(openings[keep], axis=0) - np.median(slots[keep], axis=0)
                    ) <= opening_fraction * group_pitch
                if separation > match_fraction * group_pitch and not recovery:
                    keep[:] = False
            if np.sum(keep) > np.sum(best):
                best = keep
        return best

    def early_consensus_ready() -> bool:
        """Stop only after the complete final acceptance gate passes."""
        if not early_exit_enabled or len(valid) < early_exit_min_frames:
            return False
        # Held/failed prefixes must consume the full independent frame budget.
        if len(valid) != len(records):
            return False
        mask = consensus_mask()
        if int(np.sum(mask)) < max(minimum_inliers, early_exit_min_frames):
            return False
        if any(sample[0]["opening_held"] or sample[0]["tool_held"] for sample in valid):
            return False
        independent = sum(sample[0]["opening_measured"] and not sample[0]["tool_held"]
                          and not sample[0]["opening_held"]
                          for sample, ok in zip(valid, mask) if ok)
        if independent < minimum_inliers:
            return False
        tracker.validate_motion_identity()
        return True

    for index in range(frame_count):
        frame = camera.capture()
        last_frame = frame
        capture_identity = (
            getattr(frame, "source_frame_number", None),
            getattr(frame, "timestamp", None),
        )
        if last_capture is not None and any(
            current is not None and previous is not None
            and (not np.isfinite(current) or current <= previous)
            for current, previous in zip(capture_identity, last_capture)
        ):
            raise RuntimeError("high-view verification requires fresh camera frames")
        last_capture = capture_identity
        cv2.imwrite(
            str(diagnostic_directory / f"frame_{index + 1:02d}_raw.png"),
            frame.color,
        )
        record = {
            "target_label": str(getattr(tracker, "label", "unknown")),
            "frame": index + 1,
            "source_frame_number": getattr(frame, "source_frame_number", None),
            "capture_timestamp": getattr(frame, "timestamp", None),
            "pitch_px": pitch,
            "tracker_pitch_px": float(tracker.target_pitch_px),
            "target_x_px": None,
            "target_y_px": None,
            "slot_x_px": None,
            "slot_y_px": None,
            "tracked_slot_x_px": None,
            "tracked_slot_y_px": None,
            "local_lattice_measured": False,
            "local_lattice_status": "disabled",
            "tool_x_px": None,
            "tool_y_px": None,
            "jaw_gap_px": None,
            "tool_confidence": None,
            "tool_held": False,
            "predicted_x_px": None,
            "predicted_y_px": None,
            "tool_opening_error_px": None,
            "tool_opening_limit_px": None,
            "search_x_px": None,
            "search_y_px": None,
            "opening_x_px": None,
            "opening_y_px": None,
            "opening_confidence": None,
            "opening_candidate_count": None,
            "opening_radius_px": None,
            "opening_axis_1_px": None,
            "opening_axis_2_px": None,
            "opening_angle_deg": None,
            "opening_left_px": None,
            "opening_right_px": None,
            "opening_width_px": None,
            "opening_measured": False,
            "opening_held": False,
            "opening_hold_reason": "",
            "inlier": False,
            "contour_group": "",
            "consensus_rejection": "",
            "status": "",
        }
        records.append(record)
        try:
            tracker.update_frame(frame)
            tracker.raise_if_failed()
            target = np.asarray(tracker.target_center, dtype=np.float64).copy()
            record["target_x_px"], record["target_y_px"] = target.tolist()
            slot_reference = None
            frame_pitch = pitch
            frame_detector_config = dict(detector_config)
            if use_tracked_slot:
                slot_reference = _high_view_tracked_slot_reference(
                    tracker, target, pitch, match_fraction,
                )
                # Keep the tracker-derived slot identity separate from the
                # optional per-frame lattice fit.  The latter can jump a few
                # pixels when a divider is briefly occluded; that is detector
                # jitter, not evidence that the stopped robot moved.
                tracked_slot_reference = slot_reference.copy()
                if lock_roi and fixed_slot_reference is None:
                    # At the high pose the held tube can be displaced from
                    # the rack-plane centre by the calibrated tool offset.
                    # When that offset is clearly larger than normal grid
                    # jitter, search around the fresh semantic target while
                    # retaining the tracker slot as the identity check.
                    fallback_fraction = float(
                        config.get(
                            "target_slot_reference_fallback_pitch_fraction",
                            0.30,
                        )
                    )
                    if np.linalg.norm(
                        tracked_slot_reference - target
                    ) > fallback_fraction * pitch:
                        fixed_slot_reference = target.copy()
                        fixed_reference_source = "semantic-target-offset"
                    else:
                        fixed_slot_reference = tracked_slot_reference.copy()
                        fixed_reference_source = "tracked-slot"
                record["tracked_slot_x_px"], record["tracked_slot_y_px"] = (
                    slot_reference.tolist()
                )
                if bool(config.get("local_lattice_relocalization", False)):
                    try:
                        fitted, fitted_quad, frame_pitch, geometry = (
                            relocalize_high_view_lattice(
                                frame.color, tracker.rack_centers,
                                getattr(tracker, "rack_quadrilateral", None),
                                tracker.target_slot, perception_config, config,
                            )
                        )
                        slot_reference = fitted[tracker.target_slot].copy()
                        frame_detector_config["_opening_identity_neighbors"] = [
                            point for name, point in fitted.items()
                            if name != tracker.target_slot
                        ]
                        frame_detector_config["_opening_identity_margin_px"] = (
                            0.05 * frame_pitch
                        )
                        local_lattices[index + 1] = (fitted, fitted_quad, frame_pitch)
                        record["local_lattice_measured"] = True
                        record["local_lattice_status"] = "measured"
                    except RuntimeError as error:
                        geometry = {"status": str(error)}
                        record["local_lattice_status"] = str(error)
                    geometry["tracked_centers_px"] = {
                        name: np.asarray(point).tolist()
                        for name, point in tracker.rack_centers.items()
                    }
                    quad = getattr(tracker, "rack_quadrilateral", None)
                    geometry["tracked_quad_px"] = (
                        None if quad is None else np.asarray(quad).tolist()
                    )
                    (diagnostic_directory / f"frame_{index + 1:02d}_lattice.json").write_text(
                        json.dumps(geometry, indent=2) + "\n", encoding="utf-8",
                    )
                    if lock_roi:
                        stationary_reference = (
                            target if fixed_reference_source == "semantic-target-offset"
                            else tracked_slot_reference
                        )
                        if np.linalg.norm(
                            stationary_reference - fixed_slot_reference
                        ) > target_spread:
                            raise RuntimeError("high-view stationary slot reference moved")
                        # Use the first tracker identity for the stationary ROI;
                        # retain fresh lattice geometry only for neighbour gates.
                        slot_reference = fixed_slot_reference.copy()
                if "_opening_identity_neighbors" not in frame_detector_config:
                    # If the current image cannot refit the lattice, keep the
                    # verified tracked grid's relative neighbour positions,
                    # anchored at the same reference used by the rim search.
                    reference_offset = (
                        slot_reference - tracker.rack_centers[tracker.target_slot]
                    )
                    frame_detector_config["_opening_identity_neighbors"] = [
                        np.asarray(point) + reference_offset
                        for name, point in tracker.rack_centers.items()
                        if name != tracker.target_slot
                    ]
                    frame_detector_config["_opening_identity_margin_px"] = (
                        0.05 * frame_pitch
                    )
                record["pitch_px"] = frame_pitch
                record["slot_x_px"], record["slot_y_px"] = slot_reference.tolist()
            tool = None
            try:
                try:
                    candidate_tool = _gripper_observation(
                        frame.color, high_tool_config
                    )
                except RuntimeError as strict_tool_error:
                    # At the raised pose a jaw shoulder can merge with a
                    # rack shadow and hide one of the narrow fingertip
                    # runs.  Retry only this stopped high-view check with
                    # bounded geometry relaxation; low-view servo and the
                    # final tube identity gates remain strict.
                    relaxed_tool_config = dict(high_tool_config)
                    relaxed_tool_config.update({
                        "dark_gripper_left_tip_x_range_px": None,
                        "dark_gripper_right_tip_x_range_px": None,
                        "dark_gripper_max_tip_width_px": max(
                            30.0,
                            float(high_tool_config.get(
                                "dark_gripper_max_tip_width_px", 24.0
                            )),
                        ),
                        "dark_gripper_maximum_value": max(
                            170,
                            int(high_tool_config.get(
                                "dark_gripper_maximum_value", 130
                            )),
                        ),
                        # The gripper is now fully open during the
                        # high-view check; its dark shaft can begin
                        # well above the old closed-jaw tip band.
                        "dark_gripper_min_tip_y_fraction": 0.01,
                        "dark_gripper_search_top_fraction": 0.00,
                        "dark_gripper_allow_tip_above_search_band": True,
                        "dark_gripper_max_tip_y_difference_fraction": 0.20,
                    })
                    try:
                        candidate_tool = _gripper_observation(
                            frame.color, relaxed_tool_config
                        )
                    except RuntimeError:
                        raise strict_tool_error
                candidate_confidence = float(candidate_tool.confidence)
                if candidate_confidence < consensus_tool_confidence:
                    raise RuntimeError(
                        "high-view gripper confidence is too low: %.3f < %.3f"
                        % (candidate_confidence, consensus_tool_confidence)
                    )
                tool = candidate_tool
                last_tool_observation = candidate_tool
                tool_hold_count = 0
                tool_measurement_count += 1
            except RuntimeError:
                if (
                    tool_hold_enabled
                    and last_tool_observation is not None
                    and tool_hold_count < tool_hold_max_frames
                ):
                    tool = last_tool_observation
                    tool_hold_count += 1
                    record["tool_held"] = True
                else:
                    raise
            tool_center = np.asarray(tool.center, dtype=np.float64)
            jaw_gap = float(tool.right_inner_tip[0] - tool.left_inner_tip[0])
            record["tool_x_px"], record["tool_y_px"] = tool_center.tolist()
            record["jaw_gap_px"] = jaw_gap
            record["tool_confidence"] = float(tool.confidence)
            if float(tool.confidence) < minimum_tool_confidence:
                print(
                    "High-view gripper confidence %.3f is below the normal "
                    "gate %.3f; retaining it for the multi-frame geometry "
                    "consensus (floor %.3f)."
                    % (
                        tool.confidence,
                        minimum_tool_confidence,
                        consensus_tool_confidence,
                    ),
                    flush=True,
                )
            predicted = np.asarray(
                [
                    tool_center[0] + opening_x_offset,
                    opening_y_px if slot_reference is None else slot_reference[1],
                ],
                dtype=np.float64,
            )
            record["predicted_x_px"], record["predicted_y_px"] = (
                predicted.tolist()
            )
            tool_opening_limit = tool_opening_fraction * frame_pitch
            record["tool_opening_limit_px"] = tool_opening_limit
            search_center = predicted if reference is None else reference
            if slot_reference is not None:
                search_center = slot_reference
            if reference is not None and float(
                np.linalg.norm(reference - predicted)
            ) > tool_opening_limit:
                raise RuntimeError(
                    "high-view fixed slot reference is inconsistent with "
                    "the independently measured gripper geometry"
                )
            record["search_x_px"], record["search_y_px"] = (
                search_center.tolist()
            )
            # The validated slot and neighbour gates select the physical rim.
            # Coarse four-corner placement can leave an offset from the tool;
            # check that independently after detection, before low-view servo.
            frame_detector_config["_opening_center_gates"] = (
                () if use_tracked_slot else ((predicted, tool_opening_limit),)
            )
            try:
                opening = _detect_high_view_opening(
                    frame.color,
                    search_center,
                    frame_pitch,
                    perception_config,
                    frame_detector_config,
                )
                opening_center = np.asarray(opening.center, dtype=np.float64)
                if slot_reference is not None:
                    if float(np.linalg.norm(opening_center - slot_reference)) > (
                        opening_fraction * frame_pitch
                    ):
                        raise RuntimeError(
                            "high-view opening is outside the tracked slot gate"
                        )
                    _validate_high_target_association(
                        opening_center, tool_center, frame_pitch, follow_config,
                    )
                if reference is not None and float(
                    np.linalg.norm(opening_center - reference)
                ) > reference_acceptance_fraction * pitch:
                    raise RuntimeError(
                        "high-view opening is outside the taught slot reference "
                        "gate"
                    )
                tool_opening_error = float(
                    np.linalg.norm(opening_center - predicted)
                )
                record["tool_opening_error_px"] = tool_opening_error
                if tool_opening_error > tool_opening_limit:
                    raise RuntimeError(
                        "high-view opening exceeds coarse gripper geometry "
                        "tolerance: %.2f/%.2f px"
                        % (tool_opening_error, tool_opening_limit)
                    )
                opening_hold_count = 0
                opening_measurement_count += 1
                last_opening_observation = opening
                last_opening_center = opening_center.copy()
                last_opening_target = target.copy()
                record["opening_measured"] = True
            except RuntimeError as opening_error:
                # A red rim can disappear for one or two frames when the
                # gripper shaft or rack wall crosses it.  Reuse only the
                # immediately preceding *validated* opening, and only while
                # the independently measured tool and tracker remain at the
                # same stopped pose.  Held openings never enable early exit
                # and the final gate below still requires three real openings.
                can_hold_opening = (
                    opening_hold_enabled
                    and last_opening_observation is not None
                    and last_opening_center is not None
                    and last_opening_target is not None
                    and opening_hold_count < opening_hold_max_frames
                    and not record["tool_held"]
                    and float(tool.confidence) >= consensus_tool_confidence
                    and float(np.linalg.norm(target - last_opening_target))
                    <= target_spread
                    and float(np.linalg.norm(
                        last_opening_center - predicted
                    )) <= tool_opening_limit
                    and (
                        slot_reference is None
                        or float(np.linalg.norm(
                            last_opening_center - slot_reference
                        )) <= opening_fraction * frame_pitch
                    )
                )
                if not can_hold_opening:
                    raise
                opening = last_opening_observation
                opening_center = last_opening_center.copy()
                opening_hold_count += 1
                record["opening_held"] = True
                record["opening_hold_reason"] = str(opening_error)
                record["tool_opening_error_px"] = float(
                    np.linalg.norm(opening_center - predicted)
                )
            record["opening_x_px"], record["opening_y_px"] = (
                opening_center.tolist()
            )
            record["opening_confidence"] = float(opening.confidence)
            record["opening_candidate_count"] = int(opening.candidate_count)
            record["opening_radius_px"] = opening.radius_px
            if opening.ellipse_axes_px is not None:
                record["opening_axis_1_px"] = opening.ellipse_axes_px[0]
                record["opening_axis_2_px"] = opening.ellipse_axes_px[1]
                record["opening_angle_deg"] = opening.ellipse_angle_deg
                angle = np.radians(float(opening.ellipse_angle_deg))
                a, b = np.asarray(opening.ellipse_axes_px) / 2
                half_width = float(np.hypot(a*np.cos(angle), b*np.sin(angle)))
                record["opening_left_px"] = float(opening_center[0] - half_width)
                record["opening_right_px"] = float(opening_center[0] + half_width)
                record["opening_width_px"] = 2 * half_width
            record["status"] = (
                "held-opening"
                if record["opening_held"]
                else "held-tool"
                if record["tool_held"]
                else "measured"
            )
            valid.append((record, target, tool_center, opening_center, jaw_gap))
            overlay = _draw_local_overlay(
                frame.color, target, tool_center, "HIGH VIEW INDEPENDENT CHECK"
            )
            if opening.ellipse_axes_px is not None:
                cv2.ellipse(
                    overlay,
                    (opening.center, opening.ellipse_axes_px,
                     float(opening.ellipse_angle_deg)),
                    (255, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            cv2.drawMarker(
                overlay,
                tuple(np.round(opening_center).astype(int)),
                (255, 255, 0),
                cv2.MARKER_DIAMOND,
                14,
                2,
            )
        except RuntimeError as error:
            record["status"] = str(error)
            overlay = _draw_identity_overlay(
                frame.color,
                tracker.target_center,
                "HIGH VIEW MEASUREMENT FAILED",
            )
            if tracker.failure is not None:
                tracking_error = error
        cv2.imwrite(
            str(diagnostic_directory / f"frame_{index + 1:02d}_overlay.png"),
            overlay,
        )
        if tracking_error is not None:
            break
        if index + 1 < frame_count and early_consensus_ready():
            early_exit = True
            break
    if valid:
        targets = np.asarray([sample[1] for sample in valid])
        tools = np.asarray([sample[2] for sample in valid])
        openings = np.asarray([sample[3] for sample in valid])
        jaw_gaps = np.asarray([sample[4] for sample in valid])
        inlier_mask = consensus_mask()
        if use_tracked_slot:
            slots = np.asarray([[sample[0]["slot_x_px"], sample[0]["slot_y_px"]]
                                for sample in valid], dtype=float)
        for sample, inlier in zip(valid, inlier_mask):
            sample[0]["inlier"] = bool(inlier)
            sample[0]["contour_group"] = ";".join(
                str(i + 1) for i, group in enumerate(consensus_groups)
                if sample[0]["frame"] in group
            )
            sample[0]["consensus_rejection"] = (
                "" if inlier else "shape_or_final_geometry_consensus"
            )
    else:
        inlier_mask = np.zeros(0, dtype=bool)
    csv_path = diagnostic_directory / "measurements.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if tracking_error is not None:
        raise RuntimeError(
            f"high-view target tracking failed during independent check: {tracking_error}"
        ) from tracking_error
    if use_tracked_slot:
        fresh_slots = sum(record["slot_x_px"] is not None for record in records)
        if fresh_slots < minimum_inliers:
            raise RuntimeError(
                "high-view tracked slot lacked fresh semantic evidence: "
                f"{fresh_slots}/{len(records)}; see {csv_path}"
            )
    if tool_hold_enabled and tool_measurement_count < minimum_inliers:
        raise RuntimeError(
            "high-view gripper was independently measured in too few frames: "
            f"{tool_measurement_count}/{frame_count} required at least "
            f"{minimum_inliers}"
        )
    minimum_opening_measurements = minimum_inliers
    if opening_measurement_count < minimum_opening_measurements:
        raise _HighViewOpeningVerificationError(
            "high-view opening was independently measured in too few frames: "
            f"{opening_measurement_count}/{frame_count} required at least "
            f"{minimum_opening_measurements}"
        )
    if int(np.sum(inlier_mask)) < minimum_inliers:
        raise _HighViewOpeningVerificationError(
            "high-view independently detected tool/opening measurements lacked stable "
            f"consensus: {int(np.sum(inlier_mask))}/{frame_count} inliers; "
            f"see {csv_path}"
        )
    inlier_opening_measurements = sum(
        bool(sample[0]["opening_measured"])
        for sample in valid if sample[0]["inlier"]
    )
    if inlier_opening_measurements < minimum_opening_measurements:
        raise _HighViewOpeningVerificationError(
            "high-view opening consensus contains too few independent "
            f"measurements: {inlier_opening_measurements}; required at least "
            f"{minimum_opening_measurements}"
        )
    inlier_targets = targets[inlier_mask]
    inlier_tools = tools[inlier_mask]
    inlier_openings = openings[inlier_mask]
    inlier_gaps = jaw_gaps[inlier_mask]
    inlier_lattices = [
        local_lattices[sample[0]["frame"]]
        for sample in valid
        if sample[0]["inlier"] and sample[0]["local_lattice_measured"]
    ]
    local_geometry_verified = len(inlier_lattices) >= minimum_inliers
    if local_geometry_verified:
        pitch = float(np.median([item[2] for item in inlier_lattices]))
    center = np.median(inlier_openings, axis=0)
    tool_center = np.median(inlier_tools, axis=0)
    latest_target = np.asarray(tracker.target_center, dtype=np.float64).copy()
    maximum_separation = match_fraction * pitch
    # A single final TAPIR frame can be an outlier while the multi-frame
    # consensus is stable.  Compare the independent opening against the
    # robust target median; the latest point remains in the diagnostics.
    consensus_target = np.median(inlier_targets, axis=0)
    separation = float(np.linalg.norm(consensus_target - center))
    recovery_used = False
    reference_error = None
    if separation > maximum_separation:
        if reference is not None:
            reference_error = float(np.linalg.norm(center - reference))
            recovery_used = reference_error <= reference_fraction * pitch
        if local_geometry_verified:
            reference_error = float(np.linalg.norm(
                center - np.median(slots[inlier_mask], axis=0)
            ))
            recovery_used = reference_error <= opening_fraction * pitch
        if not recovery_used:
            raise _HighViewOpeningVerificationError(
                "high-view TAPIR target disagrees with independently detected "
                "same-slot tube opening: %.2f/%.2f px; fixed-slot recovery "
                "reference unavailable or inconsistent; refusing descent"
                % (separation, maximum_separation)
            )
    tracker.validate_motion_identity()
    shape_records = [
        sample[0] for sample in valid
        if sample[0]["inlier"]
        and sample[0]["opening_axis_1_px"] is not None
        and sample[0]["opening_axis_2_px"] is not None
        and sample[0]["opening_angle_deg"] is not None
    ]
    ellipse_axes = None
    ellipse_angle = None
    if len(shape_records) >= minimum_inliers:
        ellipse_axes = np.median(
            [[record["opening_axis_1_px"], record["opening_axis_2_px"]]
             for record in shape_records],
            axis=0,
        ).tolist()
        angles = np.radians(
            [record["opening_angle_deg"] for record in shape_records]
        )
        ellipse_angle = float(
            np.degrees(
                0.5 * np.arctan2(
                    np.mean(np.sin(2.0 * angles)),
                    np.mean(np.cos(2.0 * angles)),
                )
            )
        )
    summary = {
        "frames": len(records),
        "inliers": int(np.sum(inlier_mask)),
        "target_center_px": np.median(inlier_targets, axis=0).tolist(),
        "latest_target_center_px": latest_target.tolist(),
        "gripper_center_px": tool_center.tolist(),
        "jaw_gap_median_px": float(np.median(inlier_gaps)),
        "jaw_gap_range_px": [
            float(np.min(inlier_gaps)),
            float(np.max(inlier_gaps)),
        ],
        "opening_center_px": center.tolist(),
        "contour_groups_frames": consensus_groups,
        "opening_ellipse_axes_px": ellipse_axes,
        "opening_ellipse_angle_deg": ellipse_angle,
        "tool_confidence_median": float(
            np.median(
                [sample[0]["tool_confidence"] for sample in valid
                 if sample[0]["inlier"]]
            )
        ),
        "tool_measured_frames": int(tool_measurement_count),
        "tool_held_frames": int(sum(bool(item[0]["tool_held"]) for item in valid)),
        "opening_measured_frames": int(opening_measurement_count),
        "opening_inlier_measured_frames": int(inlier_opening_measurements),
        "tool_opening_max_distance_pitch_fraction": tool_opening_fraction,
        "tool_opening_error_median_px": float(np.median([
            sample[0]["tool_opening_error_px"] for sample in valid
            if sample[0]["inlier"]
        ])),
        "opening_held_frames": int(
            sum(bool(item[0]["opening_held"]) for item in valid)
        ),
        "opening_confidence_median": float(
            np.median(
                [sample[0]["opening_confidence"] for sample in valid
                 if sample[0]["inlier"]]
            )
        ),
        "target_opening_separation_px": separation,
        "target_opening_limit_px": maximum_separation,
        "tracker_drift_recovered": recovery_used,
        "slot_reference_error_px": reference_error,
        "slot_reference_source": (
            "current-rim-lattice" if local_geometry_verified else reference_source
        ),
        "local_lattice_measured_frames": len(inlier_lattices),
        "local_lattice_verified": local_geometry_verified,
        "measured_pitch_px": pitch if local_geometry_verified else None,
        "relocalized_rack_centers_px": (
            {name: np.median([item[0][name] for item in inlier_lattices], axis=0).tolist()
             for name in inlier_lattices[0][0]}
            if local_geometry_verified else None
        ),
        "relocalized_rack_quad_px": (
            np.median([item[1] for item in inlier_lattices], axis=0).tolist()
            if local_geometry_verified else None
        ),
        "opening_reference_mode": reference_mode,
        "tracked_slot_center_px": (
            np.median(slots[inlier_mask], axis=0).tolist()
            if use_tracked_slot else None
        ),
        "early_exit": early_exit,
        "csv": str(csv_path.relative_to(run_directory)),
    }
    assert last_frame is not None
    return last_frame, tool_center, center, summary


def _prepare_high_view_target(
    camera, tracker, grasp_config, perception_config, follow_config, run_directory,
):
    """Verify the opening and refresh features during one stopped high phase."""
    verification = dict(follow_config.get("high_view_verification") or {})
    retry_limit = int(verification.get("stopped_relocalization_retries", 0))
    if retry_limit not in (0, 1):
        raise RuntimeError("high-view stopped relocalization retries must be 0 or 1")
    first_failure = None
    try:
        verified = _verify_high_view_identity(
            camera, tracker, grasp_config, perception_config, follow_config,
            run_directory,
        )
    except _HighViewOpeningVerificationError as error:
        if retry_limit == 0:
            raise
        first_failure = str(error)
        print(
            "【信息】高位管口共识不足：保持当前停稳姿态，"
            "重新采集一组新帧并重建局部槽位几何（最多重试一次）。",
            flush=True,
        )
        retry_follow = dict(follow_config)
        retry_follow["high_view_verification"] = dict(verification)
        retry_follow["high_view_verification"]["local_lattice_relocalization"] = True
        retry_frame = getattr(tracker, "frame", None)
        retry_follow["_high_view_after_frame"] = (
            getattr(retry_frame, "source_frame_number", None),
            getattr(retry_frame, "timestamp", None),
        )
        verified = _verify_high_view_identity(
            camera, tracker, grasp_config, perception_config, retry_follow,
            run_directory / "high_view_retry_01",
        )
    frame, high_gripper_center, high_opening_center, high_view_summary = verified
    high_view_summary["stopped_relocalization_retries"] = int(first_failure is not None)
    high_view_summary["initial_verification_failure"] = first_failure
    if first_failure is not None:
        high_view_summary["csv"] = str(Path("high_view_retry_01") / high_view_summary["csv"])
    if high_view_summary["tracker_drift_recovered"] and (
        not isinstance(tracker, _TapirIdentityTracker)
        or not bool(
            (follow_config.get("tapir") or {}).get(
                "reanchor_at_high_pose", True
            )
        )
    ):
        raise RuntimeError(
            "high-view target drift requires a TAPIR high-pose reanchor "
            "and validation before continuing"
        )
    tracked_high_center = tracker.target_center.copy()
    geometry_verified = bool(high_view_summary.get("local_lattice_verified", False))
    if geometry_verified:
        tracker.rack_centers = {
            name: np.asarray(point, dtype=np.float64)
            for name, point in high_view_summary["relocalized_rack_centers_px"].items()
        }
        tracker.rack_quadrilateral = np.asarray(
            high_view_summary["relocalized_rack_quad_px"], dtype=np.float64,
        )
        tracker.target_pitch_px = float(high_view_summary["measured_pitch_px"])
    # Both the robot/tool pose and a local tube-opening detector identify
    # this slot within less than half a cell.  Use that independently
    # measured center before refreshing TAPIR at the stationary high view.
    tracker.target_center = high_opening_center.copy()
    tracker.last_motion_delta_px = np.zeros(2, dtype=np.float64)
    if high_view_summary["opening_ellipse_axes_px"] is not None:
        tracker.target_ellipse_axes_px = tuple(
            high_view_summary["opening_ellipse_axes_px"]
        )
        tracker.target_ellipse_angle_deg = (
            high_view_summary["opening_ellipse_angle_deg"]
        )
        # Use the measured mouth size when the high-view queries are
        # rebuilt, not the scaled outer-wall Hough radius from travel.
        tracker.target_radius_px = 0.25 * float(np.sum(
            high_view_summary["opening_ellipse_axes_px"]
        ))
    if high_view_summary["tracker_drift_recovered"]:
        if high_view_summary["opening_ellipse_axes_px"] is None:
            tracker.target_radius_px = (
                0.35 * float(tracker.target_pitch_px)
            )
        print(
            "【警告】高位 TAPIR 已偏离目标 %.2f px；独立管口与已验证"
            "槽位参考相符（%.2f px），刷新当前 %s 目标。"
            % (
                high_view_summary["target_opening_separation_px"],
                high_view_summary["slot_reference_error_px"],
                tracker.label,
            ),
            flush=True,
        )
    high_view_summary["tracker_correction_px"] = float(
        np.linalg.norm(high_opening_center - tracked_high_center)
    )
    tapir_config = dict(follow_config.get("tapir") or {})
    high_view_frames = int(high_view_summary.get("frames", 0))
    high_view_inliers = int(high_view_summary.get("inliers", 0))
    skip_high_reanchor = _high_view_track_can_skip_reanchor(
        tracker, high_view_summary, tapir_config,
    ) and not geometry_verified
    high_view_summary["high_reanchor_skipped"] = skip_high_reanchor
    if skip_high_reanchor:
        # Close-detector mode already follows the physical opening and
        # has no active causal queries to synchronize. A learned TAPIR
        # track must instead be rebound and validated below: changing
        # target_center alone leaves its queries at the old texture.
        tracker.reset_close_detector_segment("stable-high-identity")
        print(
            "【信息】高位独立复核稳定（%d/%d 帧），复用目标证据，跳过重复 TAPIR 重锚验证。"
            % (high_view_inliers, high_view_frames),
            flush=True,
        )
    if (
        isinstance(tracker, _TapirIdentityTracker)
        and bool(tapir_config.get("reanchor_at_high_pose", True))
        and not skip_high_reanchor
    ):
        # Long-distance identity propagation has completed. Refresh the
        # local learned descriptors at this stopped close view before the
        # final descent. This is a keyframe refresh of the already locked
        # semantic slot, not a new tube/rack detection.
        if high_view_summary["tracker_drift_recovered"] or geometry_verified:
            # A previous close-detector handoff may hold an anchor at the
            # drifted center. Reinitialize learned queries at the verified
            # physical opening and validate their stationary updates.
            tracker.close_detector_mode = False
        print(
            "【信息】高位管口中心修正 %.2f px：同步 TAPIR 特征并验证，完成后再下降。"
            % high_view_summary["tracker_correction_px"],
            flush=True,
        )
        reanchor_center = tracker.reanchor_current_view()
        validation_frames = int(
            tapir_config.get("reanchor_validation_frames", 5)
        )
        if not 3 <= validation_frames <= 9:
            raise RuntimeError(
                "TAPIR reanchor_validation_frames must be in 3..9"
            )
        maximum_shift_px = float(
            tapir_config.get("reanchor_validation_max_shift_px", 4.0)
        )
        soft_shift_fraction = float(
            tapir_config.get(
                "reanchor_validation_soft_shift_pitch_fraction",
                0.12,
            )
        )
        hard_shift_fraction = float(
            tapir_config.get(
                "reanchor_validation_hard_shift_pitch_fraction",
                0.25,
            )
        )
        inlier_spread_px = float(
            tapir_config.get("reanchor_validation_inlier_spread_px", 3.0)
        )
        minimum_inliers = int(
            tapir_config.get(
                "reanchor_validation_min_inliers",
                (validation_frames + 1) // 2,
            )
        )
        validation_centers = []
        previous_number = getattr(tracker.frame, "source_frame_number", None)
        previous_timestamp = getattr(tracker.frame, "timestamp", None)
        reanchor_debug_directory = run_directory / "debug_images"
        reanchor_debug_directory.mkdir(parents=True, exist_ok=True)
        for validation_index in range(validation_frames):
            tracker.update()
            tracker.raise_if_failed()
            frame_number = getattr(tracker.frame, "source_frame_number", None)
            timestamp = getattr(tracker.frame, "timestamp", None)
            if (
                previous_number is not None and frame_number is not None
                and frame_number <= previous_number
            ) or (
                previous_timestamp is not None and timestamp is not None
                and (not np.isfinite(timestamp) or timestamp <= previous_timestamp)
            ):
                raise RuntimeError(
                    "high-pose feature refresh requires fresh camera frames; "
                    "refusing descent"
                )
            previous_number, previous_timestamp = frame_number, timestamp
            validation_center = tracker.target_center.copy()
            validation_centers.append(validation_center)
            validation_overlay = _draw_identity_overlay(
                tracker.frame.color,
                validation_center,
                "HIGH REANCHOR VALIDATE %d/%d"
                % (validation_index + 1, validation_frames),
                radius_px=tracker.target_radius_px,
            )
            reference_pixel = tuple(
                np.round(reanchor_center).astype(int)
            )
            cv2.drawMarker(
                validation_overlay,
                reference_pixel,
                (255, 255, 0),
                cv2.MARKER_TILTED_CROSS,
                16,
                2,
            )
            cv2.imwrite(
                str(
                    reanchor_debug_directory
                    / (
                        "high_reanchor_validation_%02d.png"
                        % (validation_index + 1)
                    )
                ),
                validation_overlay,
            )
        (
            robust_reanchor_center,
            shift_px,
            maximum_observed_shift,
            reanchor_inliers,
            soft_shift_limit,
            hard_shift_limit,
        ) = _robust_high_reanchor_center(
            validation_centers,
            reanchor_center,
            tracker.target_pitch_px,
            maximum_shift_px,
            soft_shift_fraction,
            hard_shift_fraction,
            inlier_spread_px,
            minimum_inliers,
        )
        tracker.target_center = robust_reanchor_center.copy()
        tracker.last_motion_delta_px = np.zeros(2, dtype=np.float64)
        reanchor_opening_separation = float(
            np.linalg.norm(robust_reanchor_center - high_opening_center)
        )
        if reanchor_opening_separation > float(
            high_view_summary["target_opening_limit_px"]
        ):
            raise RuntimeError(
                "high-pose reanchor drifted from the independently "
                "confirmed tube opening: %.2f/%.2f px; refusing descent"
                % (
                    reanchor_opening_separation,
                    high_view_summary["target_opening_limit_px"],
                )
            )
        _validate_high_target_association(
            robust_reanchor_center,
            high_gripper_center,
            tracker.target_pitch_px,
            follow_config,
        )
        high_view_summary["feature_refresh"] = {
            "validation_frames": validation_frames,
            "inliers": reanchor_inliers,
            "shift_px": shift_px,
            "soft_shift_limit_px": soft_shift_limit,
            "maximum_shift_px": maximum_observed_shift,
            "hard_shift_limit_px": hard_shift_limit,
        }
        tracker.validate_motion_identity()
        tracker.reset_close_detector_segment("final-descent")
        frame = tracker.frame
        target_center = tracker.target_center.copy()
        cv2.imwrite(
            str(run_directory / "theoretical_high_reanchored.png"),
            _draw_identity_overlay(
                frame.color,
                target_center,
                "TAPIR HIGH REANCHOR %s" % tracker.label,
            ),
        )
        print(
            "【完成】高位目标特征刷新通过：验证 %d 帧，内点 %d，"
            "稳健漂移 %.2f/%.2f px，最大单帧 %.2f/%.2f px。"
            % (
                validation_frames,
                reanchor_inliers,
                shift_px,
                soft_shift_limit,
                maximum_observed_shift,
                hard_shift_limit,
            ),
            flush=True,
        )

    return frame, high_gripper_center, tracker.target_center.copy(), high_view_summary


def _high_view_identity_is_stable(summary: dict) -> bool:
    """Decide whether the independent high-view check is safe to reuse.

    The check is intentionally stricter than the normal per-frame gate: at
    least 80% of accepted frames must agree, no tracker drift recovery may
    have been needed, and the measured opening must remain inside its identity
    envelope. A false result keeps the original TAPIR reanchor validation.
    """
    frames = int(summary.get("frames", 0))
    inliers = int(summary.get("inliers", 0))
    if frames < 4:
        return False
    separation = float(summary.get("target_opening_separation_px", np.inf))
    limit = float(summary.get("target_opening_limit_px", 0.0))
    return bool(
        not bool(summary.get("tracker_drift_recovered", False))
        and int(summary.get("opening_held_frames", 0)) == 0
        and int(summary.get("tool_held_frames", 0)) == 0
        and inliers >= max(4, int(np.ceil(0.8 * frames)))
        and np.isfinite([separation, limit]).all()
        and 0 <= separation <= limit and limit > 0
    )


def _high_view_track_can_skip_reanchor(tracker, summary, tapir_config) -> bool:
    """Reuse stopped proof only when no learned queries need a new center."""
    return bool(
        isinstance(tracker, _TapirIdentityTracker)
        and tapir_config.get("_v2_skip_high_reanchor_if_stable", False)
        and _high_view_identity_is_stable(summary)
        and tracker.close_detector_mode
    )


def _robust_high_reanchor_center(
    centers,
    reference_center,
    pitch_px: float,
    nominal_shift_px: float,
    soft_shift_pitch_fraction: float,
    hard_shift_pitch_fraction: float,
    inlier_spread_px: float,
    minimum_inliers: int,
) -> tuple[np.ndarray, float, float, int, float, float]:
    """Validate a stopped high-view reanchor with a robust multi-frame gate."""
    values = np.asarray(centers, dtype=np.float64)
    reference = np.asarray(reference_center, dtype=np.float64)
    pitch = float(pitch_px)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 3:
        raise RuntimeError("high-pose reanchor requires at least three centers")
    if reference.shape != (2,) or not np.isfinite(values).all():
        raise RuntimeError("high-pose reanchor centers are invalid")
    if not np.isfinite(reference).all() or not pitch > 4.0:
        raise RuntimeError("high-pose reanchor reference geometry is invalid")
    if not (
        0.5 <= float(nominal_shift_px) <= 10.0
        and 0.05 <= float(soft_shift_pitch_fraction) < 0.25
        and float(soft_shift_pitch_fraction)
        < float(hard_shift_pitch_fraction)
        < 0.45
        and 0.5 <= float(inlier_spread_px) <= 8.0
        and 2 <= int(minimum_inliers) <= len(values)
    ):
        raise RuntimeError("invalid high-pose robust reanchor gates")

    soft_limit = max(
        float(nominal_shift_px),
        float(soft_shift_pitch_fraction) * pitch,
    )
    hard_limit = float(hard_shift_pitch_fraction) * pitch
    shifts = np.linalg.norm(values - reference, axis=1)
    maximum_shift = float(np.max(shifts))
    if maximum_shift > hard_limit:
        raise RuntimeError(
            "TAPIR high-pose reanchor crossed the hard identity gate: "
            "%.2f px > %.2f px" % (maximum_shift, hard_limit)
        )

    first_median = np.median(values, axis=0)
    residuals = np.linalg.norm(values - first_median, axis=1)
    inliers = residuals <= float(inlier_spread_px)
    inlier_count = int(np.count_nonzero(inliers))
    if inlier_count < int(minimum_inliers):
        raise RuntimeError(
            "TAPIR high-pose reanchor was not repeatable: inliers=%d/%d "
            "required=%d spread=%.2f px centers=%s"
            % (
                inlier_count,
                len(values),
                int(minimum_inliers),
                float(np.max(residuals)),
                np.round(values, 2).tolist(),
            )
        )
    robust_center = np.median(values[inliers], axis=0)
    robust_shift = float(np.linalg.norm(robust_center - reference))
    if robust_shift > soft_limit:
        raise RuntimeError(
            "TAPIR high-pose robust reanchor shift remained too large: "
            "%.2f px > %.2f px (%d/%d inliers)"
            % (robust_shift, soft_limit, inlier_count, len(values))
        )
    return (
        robust_center,
        robust_shift,
        maximum_shift,
        inlier_count,
        soft_limit,
        hard_limit,
    )


def _gripper_observation(image: np.ndarray, grasp_config):
    """Measure both inner fingertips and their center in one D435 frame."""
    return detect_dark_gripper_center(
        image,
        minimum_area=int(grasp_config["dark_gripper_minimum_area"]),
        maximum_value=int(grasp_config["dark_gripper_maximum_value"]),
        maximum_saturation=int(grasp_config["dark_gripper_maximum_saturation"]),
        search_top_fraction=float(
            grasp_config.get("dark_gripper_search_top_fraction", 0.40)
        ),
        reject_red_min_saturation=int(
            grasp_config.get("dark_gripper_reject_red_min_saturation", 80)
        ),
        minimum_tip_y_fraction=float(
            grasp_config.get("dark_gripper_min_tip_y_fraction", 0.52)
        ),
        maximum_tip_width_fraction=float(
            grasp_config.get("dark_gripper_max_tip_width_fraction", 0.035)
        ),
        maximum_tip_width_px=(
            None
            if grasp_config.get("dark_gripper_max_tip_width_px") is None
            else float(grasp_config["dark_gripper_max_tip_width_px"])
        ),
        allow_tip_above_search_band=bool(
            grasp_config.get("dark_gripper_allow_tip_above_search_band", False)
        ),
        maximum_tip_y_difference_fraction=float(
            grasp_config.get(
                "dark_gripper_max_tip_y_difference_fraction",
                0.08,
            )
        ),
        maximum_jaw_gap_px=float(
            grasp_config.get("dark_gripper_maximum_jaw_gap_px", 140.0)
        ),
        left_tip_x_range_px=grasp_config.get("dark_gripper_left_tip_x_range_px"),
        right_tip_x_range_px=grasp_config.get("dark_gripper_right_tip_x_range_px"),
    )


def _gripper_center_detection(image: np.ndarray, grasp_config) -> np.ndarray:
    """Detect the current markerless gripper center in one D435 frame."""
    tool = _gripper_observation(image, grasp_config)
    return np.asarray(tool.center, dtype=np.float64)


def _configured_fixed_gripper_center(
    config: dict,
    image: np.ndarray,
) -> np.ndarray | None:
    """Read the calibrated eye-in-hand grasp axis for low-view servo."""
    value = config.get("fixed_gripper_center_px")
    if value is None:
        return None
    center = np.asarray(value, dtype=np.float64)
    height, width = image.shape[:2]
    expected_size = np.asarray(
        config.get("fixed_gripper_center_image_size_px", [width, height]),
        dtype=np.int64,
    )
    if expected_size.shape != (2,) or not np.array_equal(
        expected_size, [width, height]
    ):
        raise RuntimeError(
            "fixed low-view gripper center was calibrated for a different "
            "D435 image size"
        )
    if center.shape != (2,) or not np.isfinite(center).all() or not (
        0.0 <= center[0] < width and 0.0 <= center[1] < height
    ):
        raise RuntimeError("invalid fixed low-view gripper center")
    return center.copy()


def _gripper_center_with_retries(
    camera: WristCamera,
    frame,
    grasp_config,
    previous_center: np.ndarray | None,
) -> tuple[object, np.ndarray, bool]:
    """Retry a transient finger miss and optionally hold the eye-in-hand center."""
    previous = (
        None
        if previous_center is None
        else np.asarray(previous_center, dtype=np.float64)
    )
    maximum_jump = float(
        grasp_config.get("dark_gripper_max_center_jump_px", 45.0)
    )

    def plausible(center: np.ndarray) -> bool:
        return previous is None or (
            float(np.linalg.norm(center - previous)) <= maximum_jump
        )

    last_error = None
    # The normal path should consume no extra frames: the same stopped frame
    # used for tube detection also contains the rigid wrist gripper.  Capture
    # retry frames only after a miss or an implausible temporal jump.  The old
    # eager capture added three frames to every servo update even when the
    # first detection was valid.
    try:
        current = _gripper_center_detection(frame.color, grasp_config)
        if plausible(current):
            return frame, current, True
        last_error = RuntimeError(
            "current gripper center jumped %.2f px (limit %.2f px)"
            % (float(np.linalg.norm(current - previous)), maximum_jump)
        )
    except RuntimeError as error:
        last_error = error

    retry_count = int(grasp_config.get("gripper_detection_retry_frames", 3))
    detections = []
    for captured in camera.capture_sequence(max(0, retry_count)):
        try:
            center = _gripper_center_detection(captured.color, grasp_config)
            if plausible(center):
                detections.append((captured, center))
            else:
                last_error = RuntimeError(
                    "retry gripper center jumped %.2f px (limit %.2f px)"
                    % (float(np.linalg.norm(center - previous)), maximum_jump)
                )
        except RuntimeError as error:
            last_error = error
    if detections:
        if previous is None:
            selected = detections[-1]
        else:
            selected = min(
                detections,
                key=lambda item: float(np.linalg.norm(item[1] - previous)),
            )
        return selected[0], selected[1], True
    if previous is not None:
        return frame, previous.copy(), False
    raise RuntimeError(
        "gripper center was not found in the current or retry frames: "
        f"{last_error}"
    ) from last_error


def _lock_low_view_gripper_center(
    camera: WristCamera,
    frame,
    config,
    previous_center: np.ndarray | None,
) -> tuple[object, np.ndarray]:
    """Measure one robust eye-in-hand gripper pixel and freeze it for servo."""
    fixed_center = _configured_fixed_gripper_center(config, frame.color)
    if fixed_center is not None:
        print(
            "【参数】低位伺服使用固定夹爪中心：[%.2f, %.2f] px"
            % (fixed_center[0], fixed_center[1]),
            flush=True,
        )
        return frame, fixed_center
    local_servo = config.get("local_servo", {})
    if not isinstance(local_servo, Mapping):
        local_servo = {}
    frame_count = int(
        config.get(
            "gripper_lock_frames",
            local_servo.get("gripper_lock_frames", 5),
        )
    )
    minimum_inliers = int(
        config.get(
            "gripper_lock_min_inliers",
            local_servo.get("gripper_lock_min_inliers", 3),
        )
    )
    maximum_spread = float(config.get("gripper_lock_max_spread_px", 3.0))
    if not 3 <= frame_count <= 15:
        raise RuntimeError("gripper_lock_frames must be in 3..15")
    if not 2 <= minimum_inliers <= frame_count:
        raise RuntimeError("invalid gripper-lock inlier count")
    if not 0.5 <= maximum_spread <= 10.0:
        raise RuntimeError("gripper-lock spread must be in [0.5, 10] px")

    expected = (
        None
        if previous_center is None
        else np.asarray(previous_center, dtype=np.float64)
    )
    maximum_jump = float(config.get("dark_gripper_max_center_jump_px", 45.0))
    fast_frame_count = int(
        config.get("_v2_gripper_lock_fast_frames", frame_count)
    )
    fast_minimum_inliers = int(
        config.get("_v2_gripper_lock_fast_min_inliers", minimum_inliers)
    )
    if not 3 <= fast_frame_count <= frame_count:
        raise RuntimeError(
            "_v2_gripper_lock_fast_frames must be between 3 and "
            "gripper_lock_frames"
        )
    if not 2 <= fast_minimum_inliers <= fast_frame_count:
        raise RuntimeError("invalid fast gripper-lock inlier count")

    def collect(existing, total: int):
        frames = list(existing)
        remaining = int(total) - len(frames)
        if remaining > 0:
            frames.extend(camera.capture_sequence(remaining))
        return frames

    def evaluate(frames, required: int):
        detections = []
        errors = []
        for captured in frames:
            try:
                center = _gripper_center_detection(captured.color, config)
                if expected is not None and float(
                    np.linalg.norm(center - expected)
                ) > maximum_jump:
                    raise RuntimeError(
                        "gripper center crossed the low-view temporal gate"
                    )
                detections.append((captured, center))
            except RuntimeError as error:
                errors.append(str(error))
        if len(detections) < required:
            detail = errors[-1] if errors else "no valid gripper center"
            raise RuntimeError(
                "low-view gripper lock retained only "
                f"{len(detections)}/{len(frames)} frames; last_error={detail}"
            )
        centers = np.asarray(
            [item[1] for item in detections], dtype=np.float64
        )
        median = np.median(centers, axis=0)
        distances = np.linalg.norm(centers - median, axis=1)
        inliers = distances <= maximum_spread
        if int(np.count_nonzero(inliers)) < required:
            raise RuntimeError(
                "low-view gripper center is not repeatable: spread=%.2f px "
                "limit=%.2f px centers=%s"
                % (
                    float(np.max(distances)),
                    maximum_spread,
                    np.round(centers, 2).tolist(),
                )
            )
        locked = np.median(centers[inliers], axis=0)
        selected = min(
            (
                item
                for item, accepted in zip(detections, inliers)
                if accepted
            ),
            key=lambda item: float(np.linalg.norm(item[1] - locked)),
        )
        spread = float(
            np.max(np.linalg.norm(centers[inliers] - locked, axis=1))
        )
        return selected, locked, spread, int(np.count_nonzero(inliers))

    frames = collect([frame], fast_frame_count)
    try:
        selected, locked, spread, inlier_count = evaluate(
            frames, fast_minimum_inliers
        )
        used_fast_path = fast_frame_count < frame_count
    except RuntimeError as fast_error:
        if fast_frame_count >= frame_count:
            raise
        # A clean stopped pose normally takes the short path.  Ambiguous
        # finger segmentation automatically consumes the remaining frames and
        # reuses the original full 5/3 consensus gate.
        frames = collect(frames, frame_count)
        try:
            selected, locked, spread, inlier_count = evaluate(
                frames, minimum_inliers
            )
        except RuntimeError as full_error:
            raise RuntimeError(
                f"{full_error}; fast-path reason: {fast_error}"
            ) from full_error
        used_fast_path = False
    print(
        "【完成】夹爪像素中心锁定：有效帧 %d/%d%s，中心 "
        "[%.2f, %.2f] px，离散 %.2f px"
        % (
            inlier_count,
            len(frames),
            "（快速）" if used_fast_path else "",
            locked[0],
            locked[1],
            spread,
        ),
        flush=True,
    )
    return selected[0], locked


def _validate_probe_pair_closure(
    outbound_motion: np.ndarray,
    return_motion: np.ndarray,
    outbound_visual: np.ndarray,
    return_visual: np.ndarray,
    config,
) -> tuple[float, float]:
    """Reject a probe pair that did not return to its physical/image anchor."""
    motion_closure = float(
        np.linalg.norm(
            np.asarray(outbound_motion, dtype=np.float64)
            + np.asarray(return_motion, dtype=np.float64)
        )
    )
    visual_closure = float(
        np.linalg.norm(
            np.asarray(outbound_visual, dtype=np.float64)
            + np.asarray(return_visual, dtype=np.float64)
        )
    )
    maximum_motion = float(
        config.get("probe_return_xy_closure_max_m", 0.0006)
    )
    maximum_visual = float(
        config.get("probe_visual_closure_max_px", 4.0)
    )
    if not 0.0 < maximum_motion <= 0.002:
        raise RuntimeError("invalid probe physical-closure limit")
    if not 0.5 <= maximum_visual <= 10.0:
        raise RuntimeError("invalid probe visual-closure limit")
    if motion_closure > maximum_motion or visual_closure > maximum_visual:
        raise RuntimeError(
            "local probe did not close consistently: physical=%.3f/%.3f mm "
            "visual=%.2f/%.2f px; refusing the image Jacobian"
            % (
                motion_closure * 1000.0,
                maximum_motion * 1000.0,
                visual_closure,
                maximum_visual,
            )
        )
    return motion_closure, visual_closure


def _deadband_adjusted_command(
    command: np.ndarray,
    visual_error_px: float,
    local_config,
) -> tuple[np.ndarray | None, str]:
    """Avoid sending Cartesian corrections below Piper's effective deadband."""
    value = np.asarray(command, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    minimum = float(local_config.get("minimum_effective_xy_step_m", 0.0010))
    deadband_tolerance = float(
        local_config.get(
            "deadband_visual_tolerance_px",
            local_config["alignment_tolerance_px"],
        )
    )
    if norm <= 0.0:
        return None, "verify"
    if norm >= minimum:
        return value, "normal"
    if float(visual_error_px) <= deadband_tolerance:
        return None, "verify"
    return value * (minimum / norm), "minimum-step"


def _xy_rejection_retry_command(
    command: np.ndarray,
    visual_error_px: float,
    local_config,
) -> np.ndarray | None:
    """Return one larger safe retry after a sub-deadband Piper rejection."""
    if not bool(local_config.get("xy_rejection_retry_enabled", True)):
        return None
    deadband_tolerance = float(
        local_config.get(
            "deadband_visual_tolerance_px",
            local_config["alignment_tolerance_px"],
        )
    )
    if float(visual_error_px) <= deadband_tolerance:
        return None
    value = np.asarray(command, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    retry_step = float(
        local_config.get("xy_rejection_retry_step_m", 0.0015)
    )
    maximum_step = float(local_config["maximum_step_m"])
    if not 0.0 < retry_step <= maximum_step:
        raise RuntimeError(
            "xy_rejection_retry_step_m must be positive and no larger "
            "than maximum_step_m"
        )
    # A command already at this stronger magnitude being rejected is not a
    # normal deadband event. Fail closed instead of repeatedly driving it.
    if norm <= 0.0 or norm >= retry_step:
        return None
    return value * (retry_step / norm)


def _adaptive_servo_step_limit_m(
    visual_error_px: float,
    local_config,
) -> float:
    """Use a large correction far away and a fine cap near convergence."""
    maximum = float(local_config["maximum_step_m"])
    fine = min(
        maximum,
        float(local_config.get("fine_maximum_step_m", maximum)),
    )
    tolerance = float(local_config["alignment_tolerance_px"])
    configured_coarse_error = float(
        local_config.get("coarse_step_error_px", max(12.0, 3.0 * tolerance))
    )
    coarse_error = max(configured_coarse_error, tolerance + 1.0)
    if maximum <= 0.0 or fine <= 0.0:
        raise RuntimeError("visual-servo step limits must be positive")
    blend = float(
        np.clip(
            (float(visual_error_px) - tolerance) / (coarse_error - tolerance),
            0.0,
            1.0,
        )
    )
    return fine + blend * (maximum - fine)


def _visual_servo_has_diverged(
    previous_error_px: float,
    current_error_px: float,
    start_error_max_px: float,
    maximum_increase_px: float,
    maximum_ratio: float,
) -> bool:
    """Detect one unsafe positive-feedback step without reacting to noise."""
    previous = float(previous_error_px)
    current = float(current_error_px)
    maximum = float(start_error_max_px)
    increase = float(maximum_increase_px)
    ratio = float(maximum_ratio)
    if not (
        previous >= 0.0
        and current >= 0.0
        and maximum > 0.0
        and increase >= 0.0
        and ratio > 1.0
    ):
        raise ValueError("invalid visual-servo divergence thresholds")
    return bool(
        current > maximum
        or (
            current > previous + increase
            and current > previous * ratio
        )
    )


def _teach_image_setpoint(
    config, box_id: int, slot: str | None = None
) -> np.ndarray | None:
    """Return the box-level taught pixel, then a slot fallback.

    A teach-by-showing image setpoint belongs to the fixed camera/TCP posture,
    so the reference point (for example E2) is intentionally shared by every
    slot in the same box.  A slot value is only a backward-compatible fallback
    for configurations created before box-level persistence was added.
    """
    teaching = (config["grasp"].get("teach_by_showing") or {}).get("boxes") or {}
    box = teaching.get(str(box_id))
    if not isinstance(box, dict):
        return None
    point_value = box.get("servo_target_px")
    if point_value is None and slot is not None:
        slots = box.get("slots") or {}
        slot_data = slots.get(str(slot))
        if isinstance(slot_data, dict):
            point_value = slot_data.get("taught_center_px")
    if point_value is None:
        return None
    point = np.asarray(point_value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise RuntimeError(f"box {box_id} teach-by-showing target is invalid")
    return point


def _teach_servo_z(config, box_id: int) -> float | None:
    """Return the taught servo height for one rack, when available."""
    teaching = (config["grasp"].get("teach_by_showing") or {}).get("boxes") or {}
    box = teaching.get(str(box_id))
    if not isinstance(box, dict) or box.get("servo_z_m") is None:
        return None
    value = float(box["servo_z_m"])
    if not 0.05 < value < 0.6:
        raise RuntimeError(f"box {box_id} teach-by-showing servo Z is invalid")
    return value


def _next_z_refinement_command(
    desired_z_m: float,
    previous_command_z_m: float,
    measured_z_m: float,
    gain: float,
    maximum_offset_m: float,
) -> tuple[float, float]:
    """Return one damped, bounded command for physical-Z feedback correction."""
    values = np.asarray(
        [desired_z_m, previous_command_z_m, measured_z_m],
        dtype=np.float64,
    )
    if not np.isfinite(values).all():
        raise ValueError("Z refinement values must be finite")
    if not 0.0 < float(gain) <= 1.0:
        raise ValueError("Z refinement gain must be in (0, 1]")
    if float(maximum_offset_m) <= 0.0:
        raise ValueError("Z refinement maximum offset must be positive")
    residual_m = float(measured_z_m) - float(desired_z_m)
    requested_z_m = float(previous_command_z_m) - float(gain) * residual_m
    lower_z_m = float(desired_z_m) - float(maximum_offset_m)
    upper_z_m = float(desired_z_m) + float(maximum_offset_m)
    return float(np.clip(requested_z_m, lower_z_m, upper_z_m)), residual_m


def _teach_servo_rpy(config, box_id: int) -> np.ndarray | None:
    """Return the teach-by-showing fixed wrist RPY, when available."""
    teaching = (config["grasp"].get("teach_by_showing") or {}).get("boxes") or {}
    box = teaching.get(str(box_id))
    if not isinstance(box, dict) or box.get("servo_rpy") is None:
        return None
    value = np.asarray(box["servo_rpy"], dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise RuntimeError(f"box {box_id} teach-by-showing servo RPY is invalid")
    return value


def _teach_joint_seed(
    config, box_id: int, slot: str
) -> np.ndarray | None:
    """Return the exact taught wrist-camera IK branch for its reference slot."""
    teaching = (config["grasp"].get("teach_by_showing") or {}).get("boxes") or {}
    box = teaching.get(str(box_id))
    if not isinstance(box, dict):
        return None
    if str(box.get("servo_reference_slot")) != str(slot):
        return None
    joint_value = box.get("servo_target_joint_rad")
    if joint_value is None:
        return None
    joints = np.asarray(joint_value, dtype=np.float64)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise RuntimeError(
            f"box {box_id} teach-by-showing joint seed is invalid"
        )
    return joints


def _teach_reference_slot(config, box_id: int) -> str:
    """Return the slot used to teach the shared image setpoint."""
    teaching = (config["grasp"].get("teach_by_showing") or {}).get("boxes") or {}
    box = teaching.get(str(box_id))
    if isinstance(box, dict):
        return str(box.get("servo_reference_slot", "unknown"))
    return "unknown"


def _teach_xy_registration_offset(
    config,
    box_id: int,
    box_teaching,
    orientation_tolerance_rad: float,
) -> np.ndarray | None:
    """Return the base-frame XY correction measured at the reference slot.

    Four-corner teaching predicts the nominal TCP position.  Teach-by-showing
    records the TCP position that actually places the reference tube at the
    shared D435 setpoint with the final wrist orientation.  Their planar
    difference is a rack-level translation and is therefore shared by all
    slots in the same box.
    """
    boxes = (config["grasp"].get("teach_by_showing") or {}).get("boxes") or {}
    taught_box = boxes.get(str(box_id))
    if not isinstance(taught_box, dict):
        return None
    reference_slot = taught_box.get("servo_reference_slot")
    taught_tcp_value = taught_box.get("servo_target_tcp_pose")
    if reference_slot is None or taught_tcp_value is None:
        return None
    taught_tcp = np.asarray(taught_tcp_value, dtype=np.float64)
    if taught_tcp.shape != (6,) or not np.isfinite(taught_tcp).all():
        raise RuntimeError(
            f"box {box_id} teach-by-showing reference TCP is invalid"
        )
    nominal_reference = interpolate_pregrasp_pose(
        box_teaching,
        str(reference_slot),
        float(orientation_tolerance_rad),
    )
    return taught_tcp[:2] - nominal_reference[:2]


def _move_and_track(
    hardware: PiperHardware,
    camera: WristCamera,
    before_frame,
    target_center: np.ndarray,
    command_xy: np.ndarray,
    locked_tcp: np.ndarray,
    arm_config,
    local_config,
    track_image: bool = True,
):
    motion_options = {}
    if (local_config.get("deadband_accumulation_enabled", False)
            and local_config.get("_alignment_visual_residual", False)):
        # A small stopped residual authorizes fresh image measurement only;
        # it never declares alignment or authorizes descent.
        motion_options = dict(
            visual_residual_limit_m=.00075,
            z_tolerance_m=float(
                local_config.get("deadband_z_tolerance_m", .0008)
            ),
            require_visual_confirmation=True,
        )
    before_tcp, after_tcp = hardware.move_xy(
        command_xy,
        float(
            local_config.get(
                "motion_position_tolerance_m",
                arm_config["motion_position_tolerance_m"],
            )
        ) if not motion_options else .0006,
        float(arm_config["motion_completion_fraction"]),
        float(arm_config["motion_timeout_s"]),
        stable_delta_m=float(arm_config["motion_stable_delta_m"]),
        orientation_tolerance_rad=float(
            arm_config["motion_orientation_tolerance_rad"]
        ),
        locked_tcp_pose=locked_tcp,
        **motion_options,
    )
    flow_capture_frames = int(
        local_config.get("_v2_flow_capture_frames", 3)
    )
    if not 1 <= flow_capture_frames <= 3:
        raise RuntimeError("flow capture frame count must be in 1..3")
    # Optical flow is only a short-lived same-slot prediction; the stopped
    # detector immediately below performs the actual identity check.  V2 can
    # therefore use the newest frame directly instead of collecting two
    # frames that are discarded by ``[-1]``.  V1 keeps the historical 3-frame
    # behavior when the private override is absent.
    after_frame = camera.capture_sequence(flow_capture_frames)[-1]
    if not track_image:
        return (
            after_frame,
            np.asarray(target_center, dtype=np.float64).copy(),
            after_tcp[:2] - before_tcp[:2],
            np.zeros(2, dtype=np.float64),
            after_tcp,
            0,
        )
    track = track_target_center(
        before_frame.color,
        after_frame.color,
        target_center,
        int(local_config["target_flow_roi_radius_px"]),
        int(local_config["target_flow_min_points"]),
        float(local_config["target_flow_max_jump_px"]),
        float(local_config["target_flow_lk_error_max"]),
    )
    return (
        after_frame,
        track.center,
        after_tcp[:2] - before_tcp[:2],
        track.delta,
        after_tcp,
        track.points,
    )


def _return_and_track(
    hardware: PiperHardware,
    camera: WristCamera,
    before_frame,
    target_center: np.ndarray,
    pregrasp_tcp: np.ndarray,
    arm_config,
    local_config,
    track_image: bool = True,
):
    before_tcp = hardware.snapshot().tcp_pose
    return_tolerance_m = float(
        local_config.get(
            "probe_return_position_tolerance_m",
            local_config.get(
                "motion_position_tolerance_m",
                arm_config["motion_position_tolerance_m"],
            ),
        )
    )
    closure_limit_m = local_config.get("probe_return_xy_closure_max_m")
    if not 0.0 < return_tolerance_m <= 0.002:
        raise RuntimeError(
            "probe_return_position_tolerance_m must be in (0, 0.002]"
        )
    if (
        closure_limit_m is not None
        and return_tolerance_m >= float(closure_limit_m)
    ):
        raise RuntimeError(
            "probe return position tolerance must be smaller than the "
            "probe XY closure limit"
        )
    _, after_tcp = hardware.move_to_tcp_target(
        pregrasp_tcp,
        return_tolerance_m,
        float(arm_config["motion_timeout_s"]),
        stable_delta_m=float(arm_config["motion_stable_delta_m"]),
        orientation_tolerance_rad=float(
            arm_config["motion_orientation_tolerance_rad"]
        ),
        completion_fraction=float(arm_config["motion_completion_fraction"]),
        label="local probe return",
    )
    flow_capture_frames = int(
        local_config.get("_v2_flow_capture_frames", 3)
    )
    if not 1 <= flow_capture_frames <= 3:
        raise RuntimeError("flow capture frame count must be in 1..3")
    after_frame = camera.capture_sequence(flow_capture_frames)[-1]
    if not track_image:
        return (
            after_frame,
            np.asarray(target_center, dtype=np.float64).copy(),
            after_tcp[:2] - before_tcp[:2],
            np.zeros(2, dtype=np.float64),
            after_tcp,
            0,
        )
    track = track_target_center(
        before_frame.color,
        after_frame.color,
        target_center,
        int(local_config["target_flow_roi_radius_px"]),
        int(local_config["target_flow_min_points"]),
        float(local_config["target_flow_max_jump_px"]),
        float(local_config["target_flow_lk_error_max"]),
    )
    return (
        after_frame,
        track.center,
        after_tcp[:2] - before_tcp[:2],
        track.delta,
        after_tcp,
        track.points,
    )


def _append_trace(
    writer,
    phase: str,
    target: np.ndarray,
    gripper: np.ndarray,
    command: np.ndarray,
    actual: np.ndarray,
    visual: np.ndarray,
    tcp: np.ndarray,
    jacobian: OnlineImageJacobian,
    image_setpoint: np.ndarray | None = None,
) -> None:
    error = (gripper if image_setpoint is None else image_setpoint) - target
    writer.writerow(
        {
            "timestamp": time.monotonic(),
            "phase": phase,
            "target_u": target[0],
            "target_v": target[1],
            "gripper_u": gripper[0],
            "gripper_v": gripper[1],
            "error_u": error[0],
            "error_v": error[1],
            "error_norm": np.linalg.norm(error),
            "command_x_m": command[0],
            "command_y_m": command[1],
            "actual_x_m": actual[0],
            "actual_y_m": actual[1],
            "visual_du_px": visual[0],
            "visual_dv_px": visual[1],
            "tcp_x_m": tcp[0],
            "tcp_y_m": tcp[1],
            "tcp_z_m": tcp[2],
            "jacobian_condition": jacobian.condition_number,
        }
    )


def _predict_target_from_anchor(
    jacobian: OnlineImageJacobian,
    anchor_center: np.ndarray,
    anchor_tcp_xy: np.ndarray,
    current_tcp_xy: np.ndarray,
) -> np.ndarray:
    """Predict one physical target from a fixed low-view identity anchor."""
    anchor = np.asarray(anchor_center, dtype=np.float64)
    if not jacobian.valid or jacobian.matrix is None:
        return anchor.copy()
    displacement = np.asarray(current_tcp_xy, dtype=np.float64) - np.asarray(
        anchor_tcp_xy,
        dtype=np.float64,
    )
    return anchor + jacobian.matrix @ displacement


def _validate_grasp_target_from_anchor(
    jacobian: OnlineImageJacobian,
    anchor_center: np.ndarray,
    anchor_tcp_xy: np.ndarray,
    current_tcp_xy: np.ndarray,
    measured_center: np.ndarray,
    pitch_px: float,
    maximum_pitch_fraction: float,
    *,
    image_setpoint_mode: bool,
    source: str,
) -> float:
    """Bound post-motion image tracking against a fixed physical-slot anchor."""
    if not jacobian.valid or jacobian.matrix is None:
        raise RuntimeError("grasp target anchor requires a valid image Jacobian")
    if not 0.05 <= maximum_pitch_fraction < 0.50:
        raise RuntimeError("invalid grasp target anchor fraction")
    pitch = float(pitch_px)
    if not np.isfinite(pitch) or pitch <= 4.0:
        raise RuntimeError("invalid grasp target anchor pitch")
    predicted_shift = jacobian.matrix @ (
        np.asarray(current_tcp_xy, dtype=np.float64)
        - np.asarray(anchor_tcp_xy, dtype=np.float64)
    )
    predicted = np.asarray(anchor_center, dtype=np.float64) + (
        predicted_shift if image_setpoint_mode else -predicted_shift
    )
    measured = np.asarray(measured_center, dtype=np.float64)
    if predicted.shape != (2,) or measured.shape != (2,):
        raise RuntimeError("invalid grasp target anchor coordinates")
    error = float(np.linalg.norm(measured - predicted))
    limit = maximum_pitch_fraction * pitch
    if not np.isfinite(error) or error > limit:
        raise RuntimeError(
            "post-motion tube center disagrees with the fixed slot anchor "
            "(%s): %.2f/%.2f px; refusing further XY correction"
            % (source, error, limit)
        )
    return error


def _align_locally(
    hardware: PiperHardware,
    camera: WristCamera,
    frame,
    target_center: np.ndarray,
    gripper_center: np.ndarray,
    locked_tcp: np.ndarray,
    arm_config,
    local_config,
    trace_path: Path,
    jacobian: OnlineImageJacobian | None = None,
    run_probes: bool = True,
    force_probes: bool = False,
    stage_name: str = "high",
    stable_redetect: bool = True,
    show_preview: bool = False,
    grasp_config=None,
    image_setpoint: np.ndarray | None = None,
    initial_detection: LocalTubeObservation | None = None,
):
    """Optionally fit local probe axes, then close the residual image error."""
    fields = (
        "timestamp",
        "phase",
        "target_u",
        "target_v",
        "gripper_u",
        "gripper_v",
        "error_u",
        "error_v",
        "error_norm",
        "command_x_m",
        "command_y_m",
        "actual_x_m",
        "actual_y_m",
        "visual_du_px",
        "visual_dv_px",
        "tcp_x_m",
        "tcp_y_m",
        "tcp_z_m",
        "jacobian_condition",
    )
    if grasp_config is None:
        raise ValueError("grasp_config is required for live gripper tracking")
    gripper_center = np.asarray(gripper_center, dtype=np.float64)
    fixed_gripper_center = _configured_fixed_gripper_center(
        local_config, frame.color
    )
    if fixed_gripper_center is not None:
        if not np.allclose(gripper_center, fixed_gripper_center, atol=1e-6):
            raise RuntimeError(
                "low-view gripper center differs from its fixed servo reference"
            )
        gripper_center = fixed_gripper_center
    freeze_gripper_center = bool(
        local_config.get("freeze_gripper_center_during_servo", True)
    ) or fixed_gripper_center is not None
    locked_gripper_center = gripper_center.copy()
    if image_setpoint is not None:
        image_setpoint = np.asarray(image_setpoint, dtype=np.float64)
        if image_setpoint.shape != (2,) or not np.isfinite(image_setpoint).all():
            raise ValueError("image_setpoint must contain two finite values")
    ellipse_detection: LocalTubeObservation | None = initial_detection

    def raw_target():
        if ellipse_detection is not None and ellipse_detection.candidate_count > 0:
            return np.asarray(ellipse_detection.raw_center or ellipse_detection.center,
                              dtype=np.float64).copy()
        return target_center.copy()

    gripper_hold_count = 0
    target_detection_hold_count = 0
    gripper_detection_config = dict(grasp_config)
    for option in (
        "gripper_detection_retry_frames",
        "gripper_detection_hold_max_consecutive",
    ):
        if option in local_config:
            gripper_detection_config[option] = local_config[option]

    def refresh_gripper(current_frame, previous_center):
        """Retry transient finger segmentation without aborting one frame."""
        nonlocal gripper_hold_count
        if freeze_gripper_center:
            return current_frame, locked_gripper_center.copy(), True
        refreshed_frame, center, fresh = _gripper_center_with_retries(
            camera,
            current_frame,
            gripper_detection_config,
            previous_center,
        )
        if fresh:
            gripper_hold_count = 0
        else:
            gripper_hold_count += 1
            maximum_holds = int(
                gripper_detection_config.get(
                    "gripper_detection_hold_max_consecutive",
                    3,
                )
            )
            print(
                "gripper center temporarily held from the previous frame "
                f"({gripper_hold_count}/{maximum_holds})",
                flush=True,
            )
            if (
                gripper_hold_count > maximum_holds
                and image_setpoint is None
            ):
                raise RuntimeError(
                    "gripper center remained unavailable after retries for "
                    f"{gripper_hold_count} consecutive updates"
                )
        return refreshed_frame, center, fresh

    def refresh_target(
        expected_center,
        *,
        allow_fusion_fallback: bool | None = None,
        full_quality: bool = False,
    ):
        """Re-detect, but tolerate a bounded run of occluded tube rims."""
        nonlocal target_detection_hold_count
        refreshed_frame, detection, raw = (
            _redetect_local_with_optional_fast_fallback(
                hardware,
                camera,
                expected_center,
                local_config,
                allow_fusion_fallback=allow_fusion_fallback,
                full_quality=full_quality,
            )
        )
        if local_config.get("closed_loop_reject_clipped_identity", False):
            identity_error = float(np.linalg.norm(
                np.asarray(detection.center) - expected_center
            ))
            if (
                int(detection.candidate_count) < 1
                or not np.isfinite(raw + identity_error)
                or max(raw, identity_error)
                > float(local_config["precise_identity_radius_px"])
            ):
                raise RuntimeError(
                    "final grasp measurement left the locked target slot"
                )
        if int(detection.candidate_count) > 0:
            target_detection_hold_count = 0
        else:
            target_detection_hold_count += 1
            maximum_holds = int(
                local_config.get(
                    "closed_loop_identity_hold_max_consecutive",
                    6,
                )
            )
            print(
                "tube center temporarily held from semantic tracking "
                f"({target_detection_hold_count}/{maximum_holds})",
                flush=True,
            )
            if target_detection_hold_count > maximum_holds:
                raise RuntimeError(
                    "low-view tube rim remained unavailable for "
                    f"{target_detection_hold_count} consecutive updates"
                )
        return refreshed_frame, detection, raw

    def visual_error() -> np.ndarray:
        """Return the image error for either teach-setpoint or old mode."""
        if image_setpoint is not None:
            return image_setpoint - target_center
        return target_center - gripper_center

    debug_image_index = 0
    debug_directory = trace_path.parent / "debug_images"
    save_debug_images = bool(local_config.get("save_debug_images", True))
    debug_stage = "".join(
        character if character.isalnum() else "_"
        for character in stage_name.lower()
    ).strip("_")

    def save_debug_frame(
        phase: str,
        current_frame,
        current_target: np.ndarray,
        current_gripper: np.ndarray,
        current_ellipse: LocalTubeObservation | None = None,
    ) -> None:
        """Save raw and marked stopped-view frames for post-run diagnosis."""
        nonlocal debug_image_index
        if not save_debug_images:
            return
        debug_image_index += 1
        debug_directory.mkdir(parents=True, exist_ok=True)
        prefix = debug_directory / (
            f"servo_{debug_stage}_{debug_image_index:03d}_{phase.lower()}"
        )
        diagnostic_images.write(str(prefix) + "_raw.png", current_frame.color)
        diagnostic_images.write(
            str(prefix) + "_overlay.png",
            _draw_local_overlay(
                current_frame.color,
                current_target,
                current_gripper,
                f"{stage_name.upper()} {phase}",
                setpoint=image_setpoint,
                ellipse=current_ellipse,
            ),
        )

    cache_enabled = bool(local_config.get("jacobian_cache_enabled", False)
                         and local_config.get("low_view_mouth_rim_only", False))
    cache_path = Path(local_config.get(
        "jacobian_cache_path", "learning_models/grasp_mouth_jacobian.json"))
    geometry = cache_geometry(local_config, locked_tcp, frame.color.shape, image_setpoint)
    cached_pending = False
    cache_evidence = ResponseEvidence()
    fixed_jacobian_loaded = False
    if jacobian is None:
        jacobian = OnlineImageJacobian(
            float(local_config["jacobian_condition_max"])
        )
        fixed_matrix = (None if local_config.get("low_view_mouth_rim_only", False)
                        else local_config.get("fixed_jacobian_px_per_m"))
        if fixed_matrix is not None and image_setpoint is None:
            reference_z_m = float(
                local_config.get(
                    "fixed_jacobian_reference_z_m",
                    locked_tcp[2],
                )
            )
            z_tolerance_m = float(
                local_config.get("fixed_jacobian_z_tolerance_m", 0.003)
            )
            z_difference_m = abs(float(locked_tcp[2]) - reference_z_m)
            if not 0.0 < z_tolerance_m <= 0.020:
                raise RuntimeError(
                    "fixed_jacobian_z_tolerance_m must be in (0, 0.020]"
                )
            if z_difference_m <= z_tolerance_m:
                jacobian.set_matrix(fixed_matrix)
                fixed_jacobian_loaded = True
                print(
                    "【完成】已加载固定图像雅可比：条件数 %.3f；"
                    "Z 偏差 %.2f mm；跳过局部 XY 探测。"
                    % (
                        float(jacobian.condition_number),
                        z_difference_m * 1000.0,
                    ),
                    flush=True,
                )
            else:
                print(
                    "【警告】当前伺服高度与固定雅可比参考高度相差 "
                    "%.2f mm，超过 %.2f mm；本次自动重新执行局部探测。"
                    % (z_difference_m * 1000.0, z_tolerance_m * 1000.0),
                    flush=True,
                )
        elif fixed_matrix is not None:
            converted = fixed_setpoint_response(
                local_config, locked_tcp, frame.color.shape, fixed_gripper_center
            )
            if converted is not None:
                jacobian.set_matrix(converted)
                fixed_jacobian_loaded = True
                print(
                    "【完成】复用低位图像响应：相机、开度、高度和姿态匹配；"
                    "已转换示教设定点符号，跳过 X/Y 往返探测。",
                    flush=True,
                )
            else:
                print(
                    "【信息】当前几何与固定响应标定不匹配，执行局部探测。",
                    flush=True,
                )
    if cache_enabled and not jacobian.valid:
        cache_load_details = {}
        cached_matrix = load_response(cache_path, geometry, diagnostics=cache_load_details)
        if cached_matrix is None:
            print("【信息】管口响应缓存未复用：%s" % cache_load_details["reason"], flush=True)
        trace_path.with_suffix(".cache_load.json").write_text(
            json.dumps(cache_load_details, indent=2), encoding="utf-8")
        if cached_matrix is not None:
            try:
                jacobian.set_matrix(cached_matrix)
                fixed_jacobian_loaded = True
                cached_pending = True
                print("【信息】复用已验证的管口响应；首步校验方向和位移。", flush=True)
            except ValueError:
                cache_path.unlink(missing_ok=True)
    with (DiagnosticImages(local_config.get("diagnostic_async_write", False)) as diagnostic_images,
          response_guard(cache_path, cached_pending),
          trace_path.open("w", newline="", encoding="utf-8") as stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        initial_error = float(np.linalg.norm(visual_error()))
        save_debug_frame(
            "INITIAL",
            frame,
            target_center,
            gripper_center,
            ellipse_detection,
        )
        if initial_error > float(local_config["start_error_max_px"]):
            raise RuntimeError(
                f"{stage_name} alignment error is {initial_error:.2f} px; "
                f"local correction is limited to "
                f"{float(local_config['start_error_max_px']):.2f} px"
            )
        needs_probe = bool(
            run_probes
            and not fixed_jacobian_loaded
            and (
                initial_error > float(local_config["alignment_tolerance_px"])
            )
        )
        if needs_probe:
            probe = float(local_config["probe_xy_m"])
            probe_use_flow = bool(
                local_config.get("probe_use_optical_flow_response", True)
            )
            print("【阶段】执行局部 XY 探测并建立图像雅可比", flush=True)
            for command in (
                np.asarray([probe, 0.0], dtype=np.float64),
                np.asarray([0.0, probe], dtype=np.float64),
            ):
                previous_target = target_center.copy()
                previous_raw = raw_target()
                previous_gripper = gripper_center.copy()
                frame, target_center, actual, visual, tcp, points = _move_and_track(
                    hardware,
                    camera,
                    frame,
                    target_center,
                    command,
                    locked_tcp,
                    arm_config,
                    local_config,
                    # Flow supplies only a same-slot ROI prediction. The
                    # stable detector below supplies the response used to fit
                    # the Jacobian, so calibration and control observe the
                    # same physical quantity.
                    track_image=True,
                )
                flow_center = target_center.copy()
                flow_visual = visual.copy()
                if stable_redetect:
                    frame, detection, _ = refresh_target(
                        flow_center,
                        allow_fusion_fallback=bool(
                            local_config.get(
                                "probe_allow_fusion_fallback",
                                True,
                            )
                        ),
                        full_quality=True,
                    )
                    if int(detection.candidate_count) > 0:
                        target_center = np.asarray(
                            detection.center,
                            dtype=np.float64,
                        )
                    elif probe_use_flow:
                        target_center = flow_center
                    if local_config.get("low_view_mouth_rim_only", False):
                        visual = np.asarray(detection.raw_center or detection.center) - previous_raw
                    elif not probe_use_flow:
                        visual = target_center - previous_target
                    else:
                        visual = flow_visual
                    ellipse_detection = detection
                frame, gripper_center, _ = refresh_gripper(
                    frame, previous_gripper
                )
                visual = (
                    visual
                    if image_setpoint is not None
                    else (gripper_center - previous_gripper) - visual
                )
                jacobian.add(actual, visual)
                _append_trace(
                    writer,
                    "PROBE_OUT",
                    target_center,
                    gripper_center,
                    command,
                    actual,
                    visual,
                    tcp,
                    jacobian,
                    image_setpoint=image_setpoint,
                )
                save_debug_frame(
                    "PROBE_OUT",
                    frame,
                    target_center,
                    gripper_center,
                    ellipse_detection,
                )
                outbound_actual = actual.copy()
                outbound_visual = visual.copy()
                previous_target = target_center.copy()
                previous_raw = raw_target()
                previous_gripper = gripper_center.copy()
                frame, target_center, actual, visual, tcp, points = _return_and_track(
                    hardware,
                    camera,
                    frame,
                    target_center,
                    locked_tcp,
                    arm_config,
                    local_config,
                    track_image=True,
                )
                flow_center = target_center.copy()
                flow_visual = visual.copy()
                if stable_redetect:
                    frame, detection, _ = refresh_target(
                        flow_center,
                        allow_fusion_fallback=bool(
                            local_config.get(
                                "probe_allow_fusion_fallback",
                                True,
                            )
                        ),
                        full_quality=True,
                    )
                    if int(detection.candidate_count) > 0:
                        target_center = np.asarray(
                            detection.center,
                            dtype=np.float64,
                        )
                    elif probe_use_flow:
                        target_center = flow_center
                    if local_config.get("low_view_mouth_rim_only", False):
                        visual = np.asarray(detection.raw_center or detection.center) - previous_raw
                    elif not probe_use_flow:
                        visual = target_center - previous_target
                    else:
                        visual = flow_visual
                    ellipse_detection = detection
                frame, gripper_center, _ = refresh_gripper(
                    frame, previous_gripper
                )
                visual = (
                    visual
                    if image_setpoint is not None
                    else (gripper_center - previous_gripper) - visual
                )
                jacobian.add(actual, visual)
                _append_trace(
                    writer,
                    "PROBE_RETURN",
                    target_center,
                    gripper_center,
                    -command,
                    actual,
                    visual,
                    tcp,
                    jacobian,
                    image_setpoint=image_setpoint,
                )
                save_debug_frame(
                    "PROBE_RETURN",
                    frame,
                    target_center,
                    gripper_center,
                    ellipse_detection,
                )
                stream.flush()
                motion_closure, visual_closure = _validate_probe_pair_closure(
                    outbound_actual,
                    actual,
                    outbound_visual,
                    visual,
                    local_config,
                )
                print(
                    "【信息】局部探测回程闭合：物理 %.3f mm，视觉 %.2f px，"
                    "雅可比条件数 %s"
                    % (
                        motion_closure * 1000.0,
                        visual_closure,
                        jacobian.condition_number,
                    ),
                    flush=True,
                )
                _show_local_preview(
                    show_preview,
                    frame.color,
                    target_center,
                    gripper_center,
                    f"{stage_name.upper()} PROBE",
                    ellipse=ellipse_detection,
                )
            if not jacobian.valid:
                raise RuntimeError(
                    "local D435 image Jacobian is ill-conditioned: "
                    f"{jacobian.condition_number}"
                )
        update_jacobian_during_alignment = bool(
            local_config.get("update_jacobian_during_alignment", False)
        )
        if (
            jacobian.valid
            and not update_jacobian_during_alignment
            and not fixed_jacobian_loaded
        ):
            print(
                "【完成】图像雅可比建立完成：条件数 %.3f"
                % float(jacobian.condition_number),
                flush=True,
            )
        identity_anchor_center = target_center.copy()
        identity_anchor_tcp_xy = hardware.snapshot().tcp_pose[:2].copy()
        anchor_pitch = float(local_config.get("low_view_used_pitch_px", 0.0))
        anchor_limit_fraction = float(
            local_config.get("post_motion_anchor_max_pitch_fraction", 0.35)
        )
        enforce_anchor = bool(
            stable_redetect
            and local_config.get("post_motion_anchor_enabled", True)
        )
        stable = 0
        reuse_initial_detection = bool(
            stable_redetect
            and initial_detection is not None
            and local_config.get(
                "_v2_reuse_initial_identity_for_stability", False
            )
            and initial_error <= float(local_config["alignment_tolerance_px"])
        )
        from .xy_deadband import XYDeadbandAccumulator
        deadband = (XYDeadbandAccumulator(
            float(local_config.get("minimum_effective_xy_step_m", .0012)),
            float(local_config["maximum_step_m"]),
        ) if local_config.get("deadband_accumulation_enabled", False) else None)
        final_error = float(np.linalg.norm(visual_error()))
        for index in range(int(local_config["maximum_steps"])):
            # In teach-by-showing mode the desired tube pixel is fixed.  This
            # absorbs the camera/TCP offset and oblique view.  Without a
            # taught setpoint retain the legacy target-to-gripper objective.
            desired = visual_error()
            final_error = float(np.linalg.norm(desired))
            if final_error <= float(local_config["alignment_tolerance_px"]):
                if local_config.get("defer_final_verification", False):
                    break
                if deadband is not None:
                    deadband.reset()
                if stable_redetect and reuse_initial_detection:
                    # The entry frame is already the selected member of the
                    # full stopped-pose identity consensus.  Count it once
                    # toward stability before collecting a fresh verification
                    # sample; this removes one duplicate full batch when the
                    # initial pose is already inside the deadband.
                    next_frame = frame
                    reuse_initial_detection = False
                elif stable_redetect:
                    # Verify the original physical tube at its pose-predicted
                    # pixel. Never let a previous noisy redetection or the
                    # gripper position redefine semantic slot identity.
                    reacquire_center = target_center.copy()
                    next_frame, detection, _ = refresh_target(
                        reacquire_center,
                        full_quality=True,
                    )
                    target_center = np.asarray(
                        detection.center, dtype=np.float64
                    )
                    ellipse_detection = detection
                else:
                    next_frame = _capture_stable(camera, 3)
                    track = track_target_center(
                        frame.color,
                        next_frame.color,
                        target_center,
                        int(local_config["target_flow_roi_radius_px"]),
                        int(local_config["target_flow_min_points"]),
                        float(local_config["target_flow_max_jump_px"]),
                        float(local_config["target_flow_lk_error_max"]),
                    )
                    target_center = track.center
                frame = next_frame
                frame, gripper_center, gripper_fresh = refresh_gripper(
                    frame, gripper_center
                )
                final_error = float(np.linalg.norm(visual_error()))
                # With a taught image setpoint the closed-loop objective is
                # target-to-setpoint; the gripper center is overlay-only.
                # Do not prevent convergence merely because the fingers are
                # temporarily indistinct in the low-view image.
                stability_sample_usable = bool(
                    gripper_fresh or image_setpoint is not None
                )
                stable = (
                    stable + 1
                    if stability_sample_usable
                    and final_error
                    <= float(local_config["alignment_tolerance_px"])
                    else 0
                )
                if stable >= int(local_config["alignment_stable_frames"]):
                    break
                save_debug_frame(
                    "VERIFY",
                    frame,
                    target_center,
                    gripper_center,
                    ellipse_detection,
                )
                _show_local_preview(
                    show_preview,
                    frame.color,
                    target_center,
                    gripper_center,
                    f"{stage_name.upper()} VERIFY",
                    setpoint=image_setpoint,
                    ellipse=ellipse_detection,
                )
                continue
            if not jacobian.valid:
                raise RuntimeError("local image Jacobian was not initialized")
            step_limit = _adaptive_servo_step_limit_m(
                final_error,
                local_config,
            )
            if index == 0:
                first_step_limit = float(
                    local_config.get(
                        "first_alignment_step_max_m",
                        step_limit,
                    )
                )
                if first_step_limit <= 0.0:
                    raise RuntimeError(
                        "first_alignment_step_max_m must be positive"
                    )
                step_limit = min(step_limit, first_step_limit)
            command = jacobian.motion_for_target_shift(
                desired,
                float(local_config["jacobian_damping"]),
                step_limit,
            )
            if deadband is not None:
                command, command_mode = deadband.update(command)
            else:
                command, command_mode = _deadband_adjusted_command(
                    command, final_error, local_config,
                )
            if command is None:
                next_frame, detection, _ = refresh_target(
                    target_center.copy(),
                    full_quality=True,
                )
                target_center = np.asarray(detection.center, dtype=np.float64)
                ellipse_detection = detection
                frame, gripper_center, gripper_fresh = refresh_gripper(
                    next_frame, gripper_center
                )
                final_error = float(np.linalg.norm(visual_error()))
                deadband_tolerance = float(
                    local_config.get(
                        "deadband_visual_tolerance_px",
                        local_config["alignment_tolerance_px"],
                    )
                )
                stable = (
                    stable + 1
                    if (gripper_fresh or image_setpoint is not None)
                    and final_error <= deadband_tolerance
                    else 0
                )
                print(
                    "【信息】死区复核：误差 %.2f px，稳定帧 %d/%d"
                    % (
                        final_error,
                        stable,
                        int(local_config["alignment_stable_frames"]),
                    ),
                    flush=True,
                )
                if stable >= int(local_config["alignment_stable_frames"]):
                    break
                save_debug_frame(
                    "DEADBAND_VERIFY",
                    frame,
                    target_center,
                    gripper_center,
                    ellipse_detection,
                )
                _show_local_preview(
                    show_preview,
                    frame.color,
                    target_center,
                    gripper_center,
                    f"{stage_name.upper()} DEADBAND VERIFY",
                    setpoint=image_setpoint,
                    ellipse=ellipse_detection,
                )
                continue
            # A deadband verification is allowed to accumulate across loop
            # iterations while the error remains inside its wider tolerance.
            # Reset only when a real XY correction is about to be issued.
            stable = 0
            if command_mode == "minimum-step":
                print(
                    "%s command raised to the %.2f mm effective XY step"
                    % (
                        stage_name,
                        1000.0 * float(np.linalg.norm(command)),
                    ),
                    flush=True,
                )
            previous_target = target_center.copy()
            previous_raw = raw_target()
            previous_gripper = gripper_center.copy()
            previous_tcp = hardware.snapshot().tcp_pose.copy()
            maximum_total = float(
                local_config.get("maximum_total_correction_m", 0.012)
            )
            if not 0.0 < maximum_total <= 0.03:
                raise RuntimeError(
                    "local-servo maximum_total_correction_m must be in "
                    "(0, 0.03]"
                )
            projected_total = float(
                np.linalg.norm(previous_tcp[:2] - locked_tcp[:2])
                + np.linalg.norm(command)
            )
            if projected_total > maximum_total:
                raise RuntimeError(
                    f"{stage_name} visual correction would exceed the "
                    f"{maximum_total * 1000.0:.1f} mm total XY limit"
                )
            try:
                frame, target_center, actual, target_visual, tcp, points = (
                    _move_and_track(
                        hardware,
                        camera,
                        frame,
                        target_center,
                        command,
                        locked_tcp,
                        arm_config,
                        dict(local_config, _alignment_visual_residual=True),
                        # Always propagate the already selected opening over
                        # this small XY move. Stable redetection then refines
                        # around that flow prediction instead of around a
                        # Jacobian-predicted point, avoiding circular positive
                        # feedback when the fitted Jacobian is wrong.
                        track_image=True,
                    )
                )
            except XYMotionRejectedError:
                deadband_tolerance = float(
                    local_config.get(
                        "deadband_visual_tolerance_px",
                        local_config["alignment_tolerance_px"],
                    )
                )
                retry_command = _xy_rejection_retry_command(
                    command,
                    final_error,
                    local_config,
                )
                if retry_command is not None:
                    current_tcp = hardware.snapshot().tcp_pose.copy()
                    retry_total = float(
                        np.linalg.norm(current_tcp[:2] - locked_tcp[:2])
                        + np.linalg.norm(retry_command)
                    )
                    if retry_total > maximum_total:
                        raise RuntimeError(
                            f"{stage_name} deadband retry would exceed the "
                            f"{maximum_total * 1000.0:.1f} mm total XY limit"
                        )
                    command = retry_command
                    print(
                        "【警告】XY 指令落入机械臂死区，单次放大到 "
                        "%.2f mm 后重试。"
                        % (1000.0 * float(np.linalg.norm(command))),
                        flush=True,
                    )
                    (
                        frame,
                        target_center,
                        actual,
                        target_visual,
                        tcp,
                        points,
                    ) = _move_and_track(
                        hardware,
                        camera,
                        frame,
                        target_center,
                        command,
                        locked_tcp,
                        arm_config,
                        local_config,
                        track_image=True,
                    )
                else:
                    if final_error > deadband_tolerance:
                        raise
                    print(
                        "【信息】接近容差的 XY 指令未产生运动，保持姿态并"
                        "重新检测。",
                        flush=True,
                    )
                    next_frame, detection, _ = refresh_target(
                        target_center.copy(),
                        full_quality=True,
                    )
                    target_center = np.asarray(
                        detection.center,
                        dtype=np.float64,
                    )
                    ellipse_detection = detection
                    frame, gripper_center, _ = refresh_gripper(
                        next_frame, gripper_center
                    )
                    continue
            if stable_redetect:
                flow_center = target_center.copy()
                if enforce_anchor and not cached_pending:
                    _validate_grasp_target_from_anchor(
                        jacobian,
                        identity_anchor_center,
                        identity_anchor_tcp_xy,
                        tcp[:2],
                        flow_center,
                        anchor_pitch,
                        anchor_limit_fraction,
                        image_setpoint_mode=image_setpoint is not None,
                        source="optical flow",
                    )
                frame, detection, _ = refresh_target(flow_center)
                target_center = np.asarray(detection.center, dtype=np.float64)
                if cached_pending:
                    predicted = jacobian.matrix @ actual
                    measured = (np.asarray(detection.raw_center or detection.center)
                                - previous_raw) * (1 if image_setpoint is not None else -1)
                    decision = cache_evidence.record(predicted, measured, actual)
                    trace_path.with_suffix(".response.json").write_text(
                        json.dumps(cache_evidence.records, indent=2), encoding="utf-8")
                    if decision == "mismatch":
                        _append_trace(writer, "CACHE_REJECTED", target_center,
                                      gripper_center, command, actual, measured, tcp,
                                      jacobian, image_setpoint=image_setpoint)
                        stream.flush()
                        cache_path.unlink(missing_ok=True)
                        hardware.move_to_tcp_target(
                            previous_tcp,
                            float(local_config["motion_position_tolerance_m"]),
                            float(arm_config["motion_timeout_s"]),
                            stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                            orientation_tolerance_rad=float(arm_config["motion_orientation_tolerance_rad"]),
                            completion_fraction=float(arm_config["motion_completion_fraction"]),
                            label="cached response rollback", linear=True,
                        )
                        raise CachedResponseMismatch(previous_target)
                    if decision == "validated":
                        cached_pending = False
                        print("【完成】复用响应实测校验通过。", flush=True)
                    else:
                        print("【信息】缓存响应校验证据不足，保留缓存并继续正常纠偏。", flush=True)
                if enforce_anchor and not cached_pending:
                    anchor_error = _validate_grasp_target_from_anchor(
                        jacobian,
                        identity_anchor_center,
                        identity_anchor_tcp_xy,
                        tcp[:2],
                        target_center,
                        anchor_pitch,
                        anchor_limit_fraction,
                        image_setpoint_mode=image_setpoint is not None,
                        source="fresh tube detection",
                    )
                    print(
                        "post-motion fixed-slot anchor check: error=%.2f px"
                        % anchor_error,
                        flush=True,
                    )
                target_visual = (
                    np.asarray(detection.raw_center or detection.center) - previous_raw
                    if local_config.get("low_view_mouth_rim_only", False)
                    else target_center - previous_target
                )
                ellipse_detection = detection
            frame, gripper_center, _ = refresh_gripper(
                frame, previous_gripper
            )
            visual = (
                target_visual
                if image_setpoint is not None
                else (gripper_center - previous_gripper) - target_visual
            )
            if update_jacobian_during_alignment:
                jacobian.add(actual, visual)
            measured_error = float(np.linalg.norm(visual_error()))
            maximum_increase = float(
                local_config.get("divergence_max_error_increase_px", 4.0)
            )
            maximum_ratio = float(
                local_config.get("divergence_max_error_ratio", 1.15)
            )
            start_error_max = float(local_config["start_error_max_px"])
            diverged = _visual_servo_has_diverged(
                final_error,
                measured_error,
                start_error_max,
                maximum_increase,
                maximum_ratio,
            )
            if diverged:
                hardware.move_to_tcp_target(
                    previous_tcp,
                    float(local_config["motion_position_tolerance_m"]),
                    float(arm_config["motion_timeout_s"]),
                    stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                    orientation_tolerance_rad=float(
                        arm_config["motion_orientation_tolerance_rad"]
                    ),
                    completion_fraction=float(
                        arm_config["motion_completion_fraction"]
                    ),
                    label=f"{stage_name} divergence rollback",
                    linear=True,
                )
                raise RuntimeError(
                    f"{stage_name} visual servo diverged: error increased "
                    f"from {final_error:.2f} px to {measured_error:.2f} px; "
                    "the last XY step was rolled back"
                )
            _append_trace(
                writer,
                "ALIGN",
                target_center,
                gripper_center,
                command,
                actual,
                visual,
                tcp,
                jacobian,
                image_setpoint=image_setpoint,
            )
            stream.flush()
            print(
                "【信息】视觉伺服第 %d 步：误差 %.2f px，XY 指令="
                "[%.2f, %.2f] mm"
                % (
                    index + 1,
                    np.linalg.norm(visual_error()),
                    command[0] * 1000.0,
                    command[1] * 1000.0,
                ),
                flush=True,
            )
            save_debug_frame(
                f"ALIGN_{index + 1:02d}",
                frame,
                target_center,
                gripper_center,
                ellipse_detection,
            )
            _show_local_preview(
                show_preview,
                frame.color,
                target_center,
                gripper_center,
                f"{stage_name.upper()} ALIGN {index + 1}",
                setpoint=image_setpoint,
                ellipse=ellipse_detection,
            )
        else:
            raise RuntimeError(
                f"{stage_name} D435 alignment exceeded maximum steps"
            )
    if cache_enabled and jacobian.valid and not cached_pending:
        try:
            save_response(cache_path, geometry, jacobian.matrix)
        except OSError as error:
            print("【警告】管口响应缓存未保存：%s" % error, flush=True)
    return (
        frame,
        target_center,
        gripper_center,
        final_error,
        jacobian,
        ellipse_detection,
    )


def _align_locally_at_configured_speed(
    hardware: PiperHardware,
    camera: WristCamera,
    frame,
    target_center: np.ndarray,
    gripper_center: np.ndarray,
    locked_tcp: np.ndarray,
    trace_path: Path,
    *,
    arm_config,
    local_config,
    **kwargs,
):
    """Run close-view servo at its speed and always restore travel speed."""
    normal_speed = int(arm_config["speed_percent"])
    servo_speed = int(local_config.get("motion_speed_percent", normal_speed))
    if not 1 <= servo_speed <= 30:
        raise RuntimeError("local-servo motion_speed_percent must be 1..30")
    if servo_speed != normal_speed:
        print(
            "【参数】低位 XY 视觉伺服速度：%d%%" % servo_speed,
            flush=True,
        )
        hardware.robot.set_speed_percent(servo_speed)
        time.sleep(0.1)
    try:
        try:
            return _align_locally(
                hardware,
                camera,
                frame,
                target_center,
                gripper_center,
                locked_tcp,
                arm_config=arm_config,
                local_config=local_config,
                trace_path=trace_path,
                **kwargs,
            )
        except CachedResponseMismatch as failure:
            if trace_path.exists():
                trace_path.replace(trace_path.with_suffix(".cache_rejected.csv"))
            print("【警告】缓存响应与实测不符，已回退；重新探测 X/Y。", flush=True)
            fresh_config = dict(
                local_config,
                jacobian_cache_enabled=False,
                closed_loop_full_consensus_reanchor=True,
            )
            frame, observation, _ = _redetect_local_after_motion(
                hardware, camera, failure.center, fresh_config
            )
            retry_kwargs = dict(
                kwargs, jacobian=None, run_probes=True, initial_detection=observation
            )
            result = _align_locally(
                hardware,
                camera,
                frame,
                np.asarray(observation.center),
                gripper_center,
                locked_tcp,
                arm_config,
                fresh_config,
                trace_path,
                **retry_kwargs,
            )
            if result[4].valid and local_config.get("jacobian_cache_enabled", False):
                try:
                    save_response(
                        local_config["jacobian_cache_path"],
                        cache_geometry(
                            local_config,
                            locked_tcp,
                            result[0].color.shape,
                            kwargs.get("image_setpoint"),
                        ),
                        result[4].matrix,
                    )
                except OSError as error:
                    print("【警告】重建响应未缓存：%s" % error, flush=True)
            return result
    finally:
        if servo_speed != normal_speed:
            hardware.robot.set_speed_percent(normal_speed)
            time.sleep(0.1)


def _draw_placement_servo_overlay(
    image: np.ndarray,
    observation: PlacementServoObservation,
    label: str,
) -> np.ndarray:
    """Draw the inferred close-view cell and held-tube axis."""
    canvas = image.copy()
    left = int(round(observation.left_boundary_x))
    right = int(round(observation.right_boundary_x))
    top = int(round(observation.top_boundary_y))
    bottom = int(round(observation.inferred_bottom_y))
    inferred_color = (0, 165, 255)
    cv2.line(
        canvas,
        (left, top),
        (left, bottom),
        inferred_color
        if observation.left_boundary_inferred
        else (255, 255, 0),
        2,
    )
    cv2.line(
        canvas,
        (right, top),
        (right, bottom),
        inferred_color
        if observation.right_boundary_inferred
        else (255, 255, 0),
        2,
    )
    cv2.line(canvas, (left, top), (right, top), (0, 255, 255), 2)
    cv2.line(canvas, (left, bottom), (right, bottom), (0, 165, 255), 2)
    slot = tuple(np.round(observation.slot_center).astype(int))
    tube = tuple(np.round(observation.tube_axis_center).astype(int))
    cv2.drawMarker(
        canvas,
        slot,
        (255, 0, 255),
        cv2.MARKER_CROSS,
        18,
        2,
        cv2.LINE_AA,
    )
    cv2.circle(canvas, tube, 8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.line(canvas, slot, tube, (0, 0, 255), 2, cv2.LINE_AA)
    error = np.asarray(observation.slot_center) - np.asarray(
        observation.tube_axis_center
    )
    cv2.putText(
        canvas,
        (
            f"{label} error={np.linalg.norm(error):.2f}px"
            + (" TEMPORAL-HOLD" if observation.temporal_recovered else "")
        ),
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _show_placement_servo_preview(
    enabled: bool,
    image: np.ndarray,
    observation: PlacementServoObservation,
    label: str,
    block: bool = False,
) -> None:
    """Publish the annotated placement-servo frame to GUI and optional CLI."""
    overlay = _draw_placement_servo_overlay(image, observation, label)
    emit_preview(overlay)
    if not enabled:
        return
    cv2.imshow(WRIST_PREVIEW_WINDOW, overlay)
    if block:
        print(
            "【操作】最终放置图像已显示，请在图像窗口按任意键继续。",
            flush=True,
        )
    key = cv2.waitKey(0 if block else 1) & 0xFF
    if not block and key in (27, ord("q")):
        raise ExecutionCancelled(
            "operator stopped from the placement preview window"
        )


def _motion_preview_callback(
    camera: WristCamera,
    label: str,
    show_preview: bool = False,
):
    """Return a live callback for the GUI and optional ``--show`` window."""
    capture_error_reported = False

    def update() -> None:
        nonlocal capture_error_reported
        try:
            frame = camera.capture()
        except Exception as error:
            if not capture_error_reported:
                print(
                    f"Live D435 motion preview unavailable ({label}): {error}",
                    flush=True,
                )
                capture_error_reported = True
            return
        canvas = frame.color.copy()
        cv2.putText(
            canvas,
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        emit_preview(canvas)
        if show_preview:
            # Reuse the same window for grasp, transport, and placement so the
            # operator always has exactly one wrist-camera view.
            cv2.imshow(WRIST_PREVIEW_WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                raise ExecutionCancelled(
                    "operator stopped from the D435 preview window"
                )

    return update


def _capture_placement_servo_observation(
    camera: WristCamera,
    perception_config,
    frame_count: int,
    *,
    detection_attempts: int = 1,
    consensus_required: int = 1,
    reference_frame=None,
    reference_observation: PlacementServoObservation | None = None,
    target_anchor_px=None,
    identity_max_center_jump_pitch_fraction: float = 0.35,
    pitch_relative_tolerance: float = 0.25,
    allow_stationary_recovery: bool = False,
    stationary_max_shift_px: float = 2.5,
    stationary_min_response: float = 0.20,
    debug_directory: Path | None = None,
    show_preview: bool = False,
    label: str = "PLACE SERVO DETECTING",
):
    """Fuse multi-frame line evidence while preserving the locked slot."""

    expected_slot_center = None
    if target_anchor_px is not None:
        expected_slot_center = np.asarray(
            target_anchor_px,
            dtype=np.float64,
        )
        if expected_slot_center.shape != (2,) or not np.isfinite(
            expected_slot_center
        ).all():
            raise ValueError(
                "placement target anchor must contain two finite values"
            )
    elif reference_observation is not None:
        expected_slot_center = np.asarray(
            reference_observation.slot_center,
            dtype=np.float64,
        )

    def pitch(value: PlacementServoObservation) -> float:
        return max(
            1.0,
            min(value.horizontal_pitch_px, value.vertical_pitch_px),
        )

    def identity_consistent(value: PlacementServoObservation) -> bool:
        if reference_observation is None:
            return True
        reference_pitch = pitch(reference_observation)
        current_pitch = pitch(value)
        relative_pitch_error = abs(current_pitch - reference_pitch) / max(
            reference_pitch,
            current_pitch,
            1.0,
        )
        center_jump = float(
            np.linalg.norm(
                np.asarray(value.slot_center, dtype=np.float64)
                - expected_slot_center
            )
        )
        return (
            relative_pitch_error <= float(pitch_relative_tolerance)
            and center_jump
            <= float(identity_max_center_jump_pitch_fraction)
            * min(reference_pitch, current_pitch)
        )

    def stationary_recovery(current_frame):
        if (
            not allow_stationary_recovery
            or reference_frame is None
            or reference_observation is None
        ):
            return None
        reference_gray = cv2.cvtColor(
            reference_frame.color,
            cv2.COLOR_BGR2GRAY,
        )
        current_gray = cv2.cvtColor(current_frame.color, cv2.COLOR_BGR2GRAY)
        if reference_gray.shape != current_gray.shape:
            return None
        upper = max(32, int(0.80 * reference_gray.shape[0]))
        reference_crop = reference_gray[:upper].astype(np.float32)
        current_crop = current_gray[:upper].astype(np.float32)
        window = cv2.createHanningWindow(
            (reference_crop.shape[1], reference_crop.shape[0]),
            cv2.CV_32F,
        )
        shift, response = cv2.phaseCorrelate(
            reference_crop,
            current_crop,
            window,
        )
        if (
            not np.isfinite(shift).all()
            or not np.isfinite(response)
            or float(np.linalg.norm(shift)) > float(stationary_max_shift_px)
            or float(response) < float(stationary_min_response)
        ):
            return None
        dx, dy = float(shift[0]), float(shift[1])
        source = reference_observation
        return PlacementServoObservation(
            slot_center=(
                source.slot_center[0] + dx,
                source.slot_center[1] + dy,
            ),
            tube_axis_center=(
                source.tube_axis_center[0] + dx,
                source.tube_axis_center[1] + dy,
            ),
            left_boundary_x=source.left_boundary_x + dx,
            right_boundary_x=source.right_boundary_x + dx,
            top_boundary_y=source.top_boundary_y + dy,
            inferred_bottom_y=source.inferred_bottom_y + dy,
            horizontal_pitch_px=source.horizontal_pitch_px,
            vertical_pitch_px=source.vertical_pitch_px,
            confidence=0.9 * source.confidence,
            line_count=source.line_count,
            left_boundary_inferred=source.left_boundary_inferred,
            right_boundary_inferred=source.right_boundary_inferred,
            temporal_recovered=True,
        )

    attempt_count = max(1, int(detection_attempts))
    required = max(1, int(consensus_required))
    if required > attempt_count:
        raise ValueError(
            "placement consensus cannot exceed detection attempts"
        )
    frames = [
        _capture_stable(camera, max(3, int(frame_count)))
        for _ in range(attempt_count)
    ]
    frame = frames[-1]
    if debug_directory is not None:
        for index, current in enumerate(frames, start=1):
            cv2.imwrite(
                str(
                    debug_directory
                    / f"placement_servo_evidence_{index:02d}_raw.png"
                ),
                current.color,
            )
    try:
        observation = detect_partial_destination_slot_multiframe(
            [current.color for current in frames],
            perception_config,
            reference_observation=reference_observation,
            minimum_valid_frames=required,
            target_anchor_px=expected_slot_center,
        )
        if not identity_consistent(observation):
            raise RuntimeError(
                "fused periodic grid jumped outside the locked slot identity"
            )
    except Exception as detection_error:
        recovered = stationary_recovery(frame)
        if recovered is not None and identity_consistent(recovered):
            observation = recovered
        else:
            error = RuntimeError(
                "close-view periodic grid fusion failed: "
                f"{detection_error}"
            )
            observation = None
    else:
        error = None
    if observation is not None:
        _show_placement_servo_preview(
            show_preview,
            frame.color,
            observation,
            label,
        )
        return frame, observation

    failure = frame.color.copy()
    cv2.putText(
        failure,
        "PLACE SERVO DETECTION FAILED",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        failure,
        str(error)[:88],
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    if debug_directory is not None:
        cv2.imwrite(
            str(
                debug_directory
                / "placement_servo_detection_failed_raw.png"
            ),
            frame.color,
        )
        cv2.imwrite(
            str(
                debug_directory
                / "placement_servo_detection_failed_overlay.png"
            ),
            failure,
        )
    emit_preview(failure)
    if show_preview:
        cv2.imshow(WRIST_PREVIEW_WINDOW, failure)
        print(
            "【操作】放置检测失败，请检查D435图像并按任意键结束。",
            flush=True,
        )
        cv2.waitKey(0)
    assert error is not None
    raise error


def _placement_visual_error(
    observation: PlacementServoObservation,
) -> np.ndarray:
    """Return the slot-minus-held-tube pixel displacement."""
    return np.asarray(observation.slot_center, dtype=np.float64) - np.asarray(
        observation.tube_axis_center,
        dtype=np.float64,
    )


def _align_destination_slot(
    hardware: PiperHardware,
    camera: WristCamera,
    frame,
    observation: PlacementServoObservation,
    locked_tcp: np.ndarray,
    arm_config,
    perception_config,
    servo_config,
    trace_path: Path,
    show_preview: bool,
    target_label: str = "",
):
    """Probe and close the inferred slot-to-held-tube XY image error."""
    fields = (
        "timestamp",
        "phase",
        "slot_u",
        "slot_v",
        "tube_u",
        "tube_v",
        "predicted_slot_u",
        "predicted_slot_v",
        "error_u",
        "error_v",
        "error_norm",
        "command_x_m",
        "command_y_m",
        "actual_x_m",
        "actual_y_m",
        "tcp_x_m",
        "tcp_y_m",
        "tcp_z_m",
        "jacobian_condition",
        "horizontal_pitch_px",
        "vertical_pitch_px",
        "left_boundary_inferred",
        "right_boundary_inferred",
        "temporal_recovered",
    )
    jacobian = OnlineImageJacobian(
        float(servo_config["jacobian_condition_max"])
    )
    frame_count = int(servo_config.get("detection_frames", 3))
    tolerance = float(servo_config["alignment_tolerance_px"])
    stable_required = int(servo_config["alignment_stable_frames"])
    maximum_total = float(
        servo_config.get("maximum_total_correction_m", 0.015)
    )
    motion_tolerance = float(servo_config["motion_position_tolerance_m"])
    visual_residual_limit = float(
        servo_config.get("visual_residual_limit_m", 0.00075)
    )
    if not 0.0 < motion_tolerance <= 0.005:
        raise RuntimeError("placement motion tolerance must be in (0, 5 mm]")
    if visual_residual_limit <= motion_tolerance:
        # A legacy configuration whose regular position tolerance already
        # consumes the residual budget keeps the old strict move semantics.
        visual_residual_limit = None
    elif visual_residual_limit > 0.00075:
        raise RuntimeError(
            "placement visual residual limit must be greater than motion "
            "tolerance and no more than 0.75 mm"
        )

    def move_destination_xy(command):
        """Return a bounded stopped residual for a fresh visual check."""
        try:
            return hardware.move_xy(
                command,
                motion_tolerance,
                float(arm_config["motion_completion_fraction"]),
                float(arm_config["motion_timeout_s"]),
                stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                orientation_tolerance_rad=float(
                    arm_config["motion_orientation_tolerance_rad"]
                ),
                locked_tcp_pose=locked_tcp,
                visual_residual_limit_m=visual_residual_limit,
            )
        except XYStoppedWithResidual as residual:
            print(
                "盒2视觉伺服已停稳但保留 %.3f mm TCP残差；重新采图确认。"
                % (residual.residual_m * 1000.0),
                flush=True,
            )
            return residual.before, residual.latest

    def show(current_frame, current_observation, label):
        display_label = (
            f"PLACE TARGET {target_label} {label}" if target_label else label
        )
        _show_placement_servo_preview(
            show_preview,
            current_frame.color,
            current_observation,
            display_label,
        )

    def capture(
        *,
        reference_frame=None,
        reference_observation=None,
        target_anchor_px=None,
        allow_stationary_recovery=False,
    ):
        full_attempts = int(servo_config.get("detection_attempts", 5))
        full_required = int(
            servo_config.get("detection_consensus_required", 3)
        )
        fast = reference_observation is not None and target_anchor_px is not None
        attempt_count = full_attempts
        required = full_required
        if fast:
            attempt_count = min(
                full_attempts,
                int(servo_config.get("tracking_fast_attempts", 3)),
            )
            required = min(
                full_required,
                int(servo_config.get("tracking_fast_consensus_required", 2)),
            )
        kwargs = dict(
            detection_attempts=attempt_count,
            consensus_required=required,
            reference_frame=reference_frame,
            reference_observation=reference_observation,
            target_anchor_px=target_anchor_px,
            identity_max_center_jump_pitch_fraction=float(
                servo_config.get(
                    "identity_max_center_jump_pitch_fraction",
                    0.35,
                )
            ),
            pitch_relative_tolerance=float(
                servo_config.get("pitch_relative_tolerance", 0.25)
            ),
            allow_stationary_recovery=allow_stationary_recovery,
            stationary_max_shift_px=float(
                servo_config.get("stationary_max_shift_px", 2.5)
            ),
            stationary_min_response=float(
                servo_config.get("stationary_min_response", 0.20)
            ),
            debug_directory=trace_path.parent,
            show_preview=show_preview if not fast else False,
            label=(
                f"PLACE TARGET {target_label} REDETECTING"
                if target_label
                else "PLACE SERVO REDETECTING"
            ),
        )
        try:
            return _capture_placement_servo_observation(
                camera, perception_config, frame_count, **kwargs
            )
        except RuntimeError as fast_error:
            if not fast or attempt_count >= full_attempts:
                raise
            print(
                "盒2视觉伺服快速复核未通过，回退完整共识采集：%s"
                % fast_error,
                flush=True,
            )
            kwargs["detection_attempts"] = full_attempts
            kwargs["consensus_required"] = full_required
            kwargs["show_preview"] = show_preview
            return _capture_placement_servo_observation(
                camera, perception_config, frame_count, **kwargs
            )

    def write_row(
        writer,
        phase,
        current_observation,
        command,
        actual,
        tcp,
        predicted_anchor=None,
    ):
        error = _placement_visual_error(current_observation)
        if predicted_anchor is None:
            predicted_anchor = current_observation.slot_center
        writer.writerow(
            {
                "timestamp": time.monotonic(),
                "phase": phase,
                "slot_u": current_observation.slot_center[0],
                "slot_v": current_observation.slot_center[1],
                "tube_u": current_observation.tube_axis_center[0],
                "tube_v": current_observation.tube_axis_center[1],
                "predicted_slot_u": predicted_anchor[0],
                "predicted_slot_v": predicted_anchor[1],
                "error_u": error[0],
                "error_v": error[1],
                "error_norm": np.linalg.norm(error),
                "command_x_m": command[0],
                "command_y_m": command[1],
                "actual_x_m": actual[0],
                "actual_y_m": actual[1],
                "tcp_x_m": tcp[0],
                "tcp_y_m": tcp[1],
                "tcp_z_m": tcp[2],
                "jacobian_condition": jacobian.condition_number,
                "horizontal_pitch_px": current_observation.horizontal_pitch_px,
                "vertical_pitch_px": current_observation.vertical_pitch_px,
                "left_boundary_inferred": (
                    current_observation.left_boundary_inferred
                ),
                "right_boundary_inferred": (
                    current_observation.right_boundary_inferred
                ),
                "temporal_recovered": current_observation.temporal_recovered,
            }
        )

    show(frame, observation, "PLACE SERVO INITIAL")

    initial_error = _placement_visual_error(observation)
    pitch = min(
        float(observation.horizontal_pitch_px),
        float(observation.vertical_pitch_px),
    )
    start_limit = float(
        servo_config.get("start_error_max_pitch_fraction", 0.65)
    ) * pitch
    if float(np.linalg.norm(initial_error)) > start_limit:
        raise RuntimeError(
            "box-2 placement coarse alignment is outside the local-cell "
            f"servo gate: error={np.linalg.norm(initial_error):.2f}px "
            f"limit={start_limit:.2f}px"
        )

    # A stopped initial consensus that is already inside the complete 2-D
    # placement tolerance does not need the signed X/Y identification probes.
    # Confirm it with fresh identity-gated frames first; any disagreement
    # falls through to the original probe path using the newest observation.
    if (
        bool(servo_config.get("_v2_skip_probe_if_initial_aligned", False))
        and float(np.linalg.norm(initial_error)) <= tolerance
    ):
        stable = 0
        for verification_index in range(stable_required):
            frame, observation = capture(
                reference_frame=frame,
                reference_observation=observation,
                target_anchor_px=np.asarray(
                    observation.slot_center, dtype=np.float64
                ),
                allow_stationary_recovery=True,
            )
            verified_error = float(
                np.linalg.norm(_placement_visual_error(observation))
            )
            stable = stable + 1 if verified_error <= tolerance else 0
            show(
                frame,
                observation,
                "PLACE SERVO INITIAL VERIFY "
                f"{verification_index + 1}/{stable_required}",
            )
            if stable >= stable_required:
                print(
                    "【完成】放置初始共识已在容差内，跳过 X/Y 探测："
                    "error=%.2fpx" % verified_error,
                    flush=True,
                )
                return (
                    frame,
                    observation,
                    verified_error,
                    hardware.snapshot().tcp_pose,
                    jacobian,
                )
        print(
            "盒2放置初始对准复核未形成稳定共识，恢复 X/Y 探测路径。",
            flush=True,
        )

    with trace_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        probe = float(servo_config["probe_xy_m"])
        for axis_name, command in (
            ("X", np.asarray([probe, 0.0], dtype=np.float64)),
            ("Y", np.asarray([0.0, probe], dtype=np.float64)),
        ):
            previous_error = _placement_visual_error(observation)
            before_tcp, after_tcp = move_destination_xy(command)
            actual = after_tcp[:2] - before_tcp[:2]
            predicted_anchor = np.asarray(
                observation.slot_center,
                dtype=np.float64,
            )
            if jacobian.valid and jacobian.matrix is not None:
                predicted_anchor += jacobian.matrix @ actual
            frame, observation = capture(
                reference_observation=observation,
                target_anchor_px=predicted_anchor,
            )
            error = _placement_visual_error(observation)
            jacobian.add(actual, error - previous_error)
            write_row(
                writer,
                f"PROBE_{axis_name}_OUT",
                observation,
                command,
                actual,
                after_tcp,
                predicted_anchor,
            )
            show(frame, observation, f"PLACE PROBE {axis_name}")

            previous_error = error
            before_return = hardware.snapshot().tcp_pose
            _, after_return = hardware.move_to_tcp_target(
                locked_tcp,
                float(servo_config["motion_position_tolerance_m"]),
                float(arm_config["motion_timeout_s"]),
                stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                orientation_tolerance_rad=float(
                    arm_config["motion_orientation_tolerance_rad"]
                ),
                completion_fraction=float(
                    arm_config["motion_completion_fraction"]
                ),
                label=f"box-2 placement {axis_name} probe return",
            )
            actual = after_return[:2] - before_return[:2]
            predicted_anchor = np.asarray(
                observation.slot_center,
                dtype=np.float64,
            )
            if jacobian.valid and jacobian.matrix is not None:
                predicted_anchor += jacobian.matrix @ actual
            frame, observation = capture(
                reference_observation=observation,
                target_anchor_px=predicted_anchor,
            )
            error = _placement_visual_error(observation)
            jacobian.add(actual, error - previous_error)
            write_row(
                writer,
                f"PROBE_{axis_name}_RETURN",
                observation,
                -command,
                actual,
                after_return,
                predicted_anchor,
            )
            stream.flush()
            print(
                "box-2 placement probe %s error=%.2fpx condition=%s"
                % (
                    axis_name,
                    np.linalg.norm(error),
                    jacobian.condition_number,
                ),
                flush=True,
            )
        if not jacobian.valid:
            raise RuntimeError(
                "box-2 placement image Jacobian is ill-conditioned: "
                f"{jacobian.condition_number}"
            )
        frozen_matrix = jacobian.matrix.copy()
        jacobian.set_matrix(frozen_matrix)
        identity_anchor_center = np.asarray(
            observation.slot_center,
            dtype=np.float64,
        )
        identity_anchor_tcp_xy = hardware.snapshot().tcp_pose[:2].copy()
        print(
            "【完成】放置图像雅可比建立并冻结：条件数 %.3f；"
            "目标槽 %s 身份锚点=[%.2f, %.2f]px。"
            % (
                float(jacobian.condition_number),
                target_label or "locked",
                identity_anchor_center[0],
                identity_anchor_center[1],
            ),
            flush=True,
        )

        def predicted_identity_anchor(tcp_xy) -> np.ndarray:
            return _predict_target_from_anchor(
                jacobian,
                identity_anchor_center,
                identity_anchor_tcp_xy,
                np.asarray(tcp_xy, dtype=np.float64),
            )

        stable = 0
        for index in range(int(servo_config["maximum_steps"])):
            error = _placement_visual_error(observation)
            error_norm = float(np.linalg.norm(error))
            if error_norm <= tolerance:
                current_tcp = hardware.snapshot().tcp_pose
                frame, observation = capture(
                    reference_frame=frame,
                    reference_observation=observation,
                    target_anchor_px=predicted_identity_anchor(
                        current_tcp[:2]
                    ),
                    allow_stationary_recovery=True,
                )
                verified = float(
                    np.linalg.norm(_placement_visual_error(observation))
                )
                stable = stable + 1 if verified <= tolerance else 0
                show(frame, observation, "PLACE SERVO VERIFY")
                if stable >= stable_required:
                    final_tcp = hardware.snapshot().tcp_pose
                    return frame, observation, verified, final_tcp, jacobian
                continue
            stable = 0
            command = jacobian.motion_for_target_shift(
                -error,
                float(servo_config["jacobian_damping"]),
                float(servo_config["maximum_step_m"]),
            )
            minimum_step = float(
                servo_config.get("minimum_effective_xy_step_m", 0.0008)
            )
            command_norm = float(np.linalg.norm(command))
            if 1e-6 < command_norm < minimum_step:
                command *= minimum_step / command_norm
            current_tcp = hardware.snapshot().tcp_pose
            if (
                float(np.linalg.norm(current_tcp[:2] - locked_tcp[:2]))
                + float(np.linalg.norm(command))
                > maximum_total
            ):
                raise RuntimeError(
                    "box-2 placement visual correction exceeded the "
                    f"{maximum_total * 1000.0:.1f} mm local limit"
                )
            before_tcp, after_tcp = move_destination_xy(command)
            predicted_anchor = predicted_identity_anchor(after_tcp[:2])
            frame, observation = capture(
                reference_observation=observation,
                target_anchor_px=predicted_anchor,
            )
            error = _placement_visual_error(observation)
            actual = after_tcp[:2] - before_tcp[:2]
            write_row(
                writer,
                "ALIGN",
                observation,
                command,
                actual,
                after_tcp,
                predicted_anchor,
            )
            stream.flush()
            print(
                "box-2 placement servo step=%d error=%.2fpx "
                "command=[%.3f, %.3f]mm"
                % (
                    index + 1,
                    np.linalg.norm(error),
                    command[0] * 1000.0,
                    command[1] * 1000.0,
                ),
                flush=True,
            )
            show(frame, observation, f"PLACE SERVO {index + 1}")
        raise RuntimeError(
            "box-2 placement visual servo exceeded maximum steps"
        )


def _align_d435_placement(
    hardware,
    camera,
    perception_config,
    grasp_config,
    arm_config,
    run_directory: Path,
    box_id: int,
    slot: str,
    servo_z: float,
    show_preview: bool,
    preview_interval_s: float,
    transit_tcp: np.ndarray,
    approach_tcp: np.ndarray,
    release_tcp: np.ndarray,
):
    """Use one D435 placement alignment for grasp-place and manual loading."""
    emit_stage("视觉对准放置孔位")
    servo_tcp = approach_tcp.copy()
    servo_tcp[2] = float(servo_z)
    hardware.move_to_tcp_target(
        servo_tcp,
        float(arm_config["motion_position_tolerance_m"]),
        float(arm_config["motion_timeout_s"]),
        stable_delta_m=float(arm_config["motion_stable_delta_m"]),
        orientation_tolerance_rad=float(
            arm_config["motion_orientation_tolerance_rad"]
        ),
        completion_fraction=float(arm_config["motion_completion_fraction"]),
        label="box-2 placement servo-height descent",
        linear=True,
        progress_callback=_motion_preview_callback(
            camera, "MOVING TO PLACE SERVO HEIGHT", show_preview
        ),
        progress_interval_s=preview_interval_s,
    )
    servo_tcp = hardware.snapshot().tcp_pose
    placement_servo = grasp_config["placement_servo"]
    full_attempts = int(placement_servo.get("detection_attempts", 5))
    full_required = int(placement_servo.get("detection_consensus_required", 3))
    initial_attempts = int(
        placement_servo.get("_v2_initial_detection_attempts", full_attempts)
    )
    initial_required = int(
        placement_servo.get(
            "_v2_initial_detection_consensus_required", full_required
        )
    )
    if not (
        1 <= initial_required <= initial_attempts <= full_attempts
        and 1 <= full_required <= full_attempts
    ):
        raise RuntimeError("invalid initial placement detection consensus")

    capture_kwargs = dict(
        debug_directory=run_directory,
        show_preview=show_preview,
        label=f"PLACE TARGET {box_id}:{slot} DETECTING",
    )
    try:
        frame, observation = _capture_placement_servo_observation(
            camera,
            perception_config,
            int(placement_servo.get("detection_frames", 3)),
            detection_attempts=initial_attempts,
            consensus_required=initial_required,
            **capture_kwargs,
        )
    except RuntimeError as initial_error:
        if initial_attempts >= full_attempts and initial_required >= full_required:
            raise
        print(
            "盒2放置初始快速共识未通过，回退完整采集：%s" % initial_error,
            flush=True,
        )
        frame, observation = _capture_placement_servo_observation(
            camera,
            perception_config,
            int(placement_servo.get("detection_frames", 3)),
            detection_attempts=full_attempts,
            consensus_required=full_required,
            **capture_kwargs,
        )
    cv2.imwrite(str(run_directory / "placement_servo_initial_raw.png"), frame.color)
    cv2.imwrite(
        str(run_directory / "placement_servo_initial_overlay.png"),
        _draw_placement_servo_overlay(
            frame.color, observation, "PLACE SERVO INITIAL"
        ),
    )
    initial_error = float(np.linalg.norm(_placement_visual_error(observation)))
    frame, observation, final_error, aligned_tcp, jacobian = (
        _align_destination_slot(
            hardware,
            camera,
            frame,
            observation,
            servo_tcp,
            arm_config,
            perception_config,
            grasp_config["placement_servo"],
            run_directory / "placement_servo_trace.csv",
            show_preview,
            target_label=f"{box_id}:{slot}",
        )
    )
    cv2.imwrite(str(run_directory / "placement_servo_aligned_raw.png"), frame.color)
    cv2.imwrite(
        str(run_directory / "placement_servo_aligned_overlay.png"),
        _draw_placement_servo_overlay(
            frame.color, observation, "PLACE SERVO ALIGNED"
        ),
    )
    _show_placement_servo_preview(
        show_preview, frame.color, observation, "PLACE SERVO ALIGNED"
    )
    for target in (transit_tcp, approach_tcp, release_tcp):
        target[:2] = aligned_tcp[:2]
    jacobian_is_valid = bool(
        getattr(jacobian, "valid", jacobian.condition_number is not None)
    )
    payload = {
        "servo_z_m": float(servo_tcp[2]),
        "initial_error_px": initial_error,
        "final_error_px": float(final_error),
        "slot_center_px": list(observation.slot_center),
        "tube_axis_center_px": list(observation.tube_axis_center),
        "horizontal_pitch_px": float(observation.horizontal_pitch_px),
        "vertical_pitch_px": float(observation.vertical_pitch_px),
        "confidence": float(observation.confidence),
        "jacobian_condition": (
            None
            if jacobian.condition_number is None
            else float(jacobian.condition_number)
        ),
        "alignment_mode": (
            "initial_consensus"
            if not jacobian_is_valid
            else "probed_jacobian"
        ),
        "aligned_tcp_pose": aligned_tcp.tolist(),
    }
    return frame, observation, servo_tcp, payload


def _position_axes(config, box_id, slot):
    """Resolve A-K and 1-10 axes from the same four-corner teaching."""
    teaching = config["rack_teaching"]
    box = teaching["boxes"][str(box_id)]
    tolerance = float(teaching["orientation_tolerance_rad"])
    a = interpolate_pregrasp_pose(box, f"A{slot[1:]}", tolerance)
    k = interpolate_pregrasp_pose(box, f"K{slot[1:]}", tolerance)
    first = interpolate_pregrasp_pose(box, f"{slot[0]}1", tolerance)
    last = interpolate_pregrasp_pose(box, f"{slot[0]}10", tolerance)
    return k[:2] - a[:2], last[:2] - first[:2]


def _apply_position_prior(memory, config, phase, box_id, slot, pose, targets):
    """Keep the nominal target as evidence and apply a bounded XY prior only."""
    context = {
        "contract": position_contract(config, phase, box_id, pose[2], pose[3:]),
        "slot": slot,
        "nominal_xy_m": pose[:2].copy(),
        "correction_xy_m": [0.0, 0.0],
        "source": "disabled",
    }
    if memory is None:
        return context
    try:
        row_axis, column_axis = _position_axes(config, box_id, slot)
        correction, source = memory.correction(
            context["contract"], slot, row_axis, column_axis,
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        print("【警告】成功位置记录不可用，保留示教粗位置：%s" % error, flush=True)
        return context
    context.update(correction_xy_m=correction.tolist(), source=source)
    for target in targets:
        target[:2] += correction
    if np.linalg.norm(correction) > 1e-9:
        print(
            "【参数】成功位置粗定位修正 %s %d:%s：dX=%.2f mm，dY=%.2f mm（%s）。"
            % (phase, box_id, slot, correction[0] * 1000, correction[1] * 1000, source),
            flush=True,
        )
    return context


def _record_successful_position(memory, context, snapshot, run_directory, evidence):
    """A learning-storage failure must never turn success into recovery motion."""
    if memory is None or snapshot is None:
        return False
    try:
        saved = memory.record(
            context["contract"], context["slot"], context["nominal_xy_m"],
            snapshot.tcp_pose, snapshot.joint_rad, str(run_directory.resolve()), evidence,
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        print("【警告】成功位置保存失败：%s" % error, flush=True)
        return False
    if saved:
        print(
            "【完成】已记录经验证的 %s 槽位 %d:%s 实际位置；仅用于有界 XY 粗定位。"
            % (context["contract"]["phase"], context["contract"]["box"], context["slot"]),
            flush=True,
        )
    return saved


def _position_context_payload(context):
    return {
        "nominal_xy_m": context["nominal_xy_m"].tolist(),
        "correction_xy_m": context["correction_xy_m"],
        "source": context["source"],
    }


@guard_placement_feedback
def _align_split_axis_placement(
    hardware,
    wrist_camera,
    side_camera,
    config,
    perception_config,
    grasp_config,
    arm_config,
    run_directory: Path,
    box_id: int,
    slot: str,
    row_axis,
    column_axis,
    side_tolerance_px: float,
    show_preview: bool,
    transit_tcp: np.ndarray,
    approach_tcp: np.ndarray,
    release_tcp: np.ndarray,
    servo_speed_percent: int | None = None,
    best_effort: bool = False,
) -> dict:
    """Run the same four-finger D415/D435 placement alignment in both modes."""
    if side_camera is None or row_axis is None or column_axis is None:
        raise RuntimeError("split-axis placement cameras or axes are missing")
    emit_stage("D415调整放置A-K方向")
    side_stage_error = None
    try:
        side_camera.start()
    except ExecutionCancelled:
        raise
    except Exception as error:
        if not best_effort:
            raise
        side_stage_error = "D415 camera startup failed: " + str(error)
    projection = None
    side_tolerance_px = ROW_TOLERANCE_PX
    row_session = AxisSession()
    column_session = AxisSession()
    config.get("side_camera", {}).get("servo", {}).pop("_measured_row_response", None)
    grasp_config["placement_servo"].pop("_measured_column_response", None)
    config["_placement_speed_percent"] = int(
        servo_speed_percent if servo_speed_percent is not None
        else grasp_config.get("place_servo_motion_speed_percent", 10))
    grasp_config["placement_servo"]["_motion_speed_percent"] = config["_placement_speed_percent"]
    grasp_config["placement_servo"]["_learning"] = config.get("learning", {})
    config.get("side_camera", {}).get("servo", {}).pop("_entry_projection", None)
    if side_stage_error is None and entry_settings(config).get("enabled", False):
        try:
            emit_stage("向上探测放置管底的竖直投影")
            projection = calibrate_entry_projection(
                hardware, side_camera, config, arm_config, box_id, slot,
                run_directory / "placement_entry",
            )
            config["side_camera"]["servo"]["_entry_projection"] = projection
            projection["release_tcp_z_m"] = float(release_tcp[2])
            hardware.robot.set_speed_percent(int(
                servo_speed_percent if servo_speed_percent is not None
                else grasp_config.get("place_servo_motion_speed_percent", 10)
            ))
            print(
                "【完成】放置高度投影已实测：dX/dY=%.4f，Z 响应 %.1f px/m。"
                % (projection["dx_dy"], projection["dy_dz_px_per_m"]), flush=True,
            )
            emit_stage("D415调整放置A-K方向")
        except ExecutionCancelled:
            raise
        except Exception as error:
            if not best_effort:
                raise
            side_stage_error = "D415 entry projection failed: " + str(error)
            projection = None
            config["side_camera"]["servo"].pop("_entry_projection", None)
    side_locked_tcp = hardware.snapshot().tcp_pose
    placement_locked_tcp = np.asarray(side_locked_tcp, dtype=float).copy()
    print(
        "【信息】放置连续纠偏锁定指令 Z=%.6f m。"
        % float(side_locked_tcp[2]), flush=True,
    )
    row_error = None
    try:
        if side_stage_error is not None:
            raise RuntimeError(side_stage_error)
        aligned_side_tcp, side_observation = align_side_row(
            hardware, side_camera, config, box_id, slot, side_locked_tcp,
            row_axis, arm_config, show_preview, run_directory,
            tolerance_px=side_tolerance_px, session=row_session,
        )
    except ExecutionCancelled:
        raise
    except Exception as error:
        if not best_effort:
            raise
        row_error = str(error)
        print(f"【警告】D415 放置伺服失败，继续 D435：{error}", flush=True)
        print("【信息】D415 本阶段结束，继续尝试 D435。", flush=True)
        aligned_side_tcp, side_observation = side_locked_tcp, None
    locked_side_lines = getattr(side_observation, "slot_divider_lines", None)
    side_delta_xy = aligned_side_tcp[:2] - side_locked_tcp[:2]
    for target in (transit_tcp, approach_tcp, release_tcp):
        target[:2] += side_delta_xy

    emit_stage("D435调整放置1-10方向")
    print("【信息】已进入 D435 伺服：先验证管底和目标列，再执行 XY 纠偏。", flush=True)
    column_locked_tcp = hardware.snapshot().tcp_pose
    column_locked_tcp[2:] = placement_locked_tcp[2:]
    column_error = None
    try:
        aligned_column_tcp, column_observation = align_wrist_column(
            hardware, wrist_camera, perception_config, box_id, slot,
            column_locked_tcp, column_axis, arm_config,
            grasp_config["placement_servo"], show_preview, run_directory,
            session=column_session,
        )
    except ExecutionCancelled:
        raise
    except Exception as error:
        if not best_effort:
            raise
        column_error = str(error)
        print(f"【警告】D435 放置伺服失败，继续使用标定角：{error}", flush=True)
        print(
            "【信息】D435 本阶段结束：图像验收未通过，已执行 %d 步纠偏。"
            % column_session.steps, flush=True,
        )
        aligned_column_tcp, column_observation = column_locked_tcp, None
    else:
        print(
            "【完成】D435 本阶段通过：已执行 %d 步纠偏。"
            % column_session.steps, flush=True,
        )
    if best_effort:
        row_success = row_error is None and side_observation is not None
        column_success = column_error is None and column_observation is not None
        use_saved_target = not (row_success and column_success)
        actual = np.asarray(hardware.snapshot().tcp_pose, dtype=float)
        for target in (transit_tcp, approach_tcp, release_tcp):
            target[:2] = actual[:2]
            target[3:] = placement_locked_tcp[3:]
        print(
            "【信息】双相机伺服均通过，使用最终伺服位置。"
            if not use_saved_target else
            "【信息】双相机尝试已结束，至少一路未通过，使用保存点位。",
            flush=True,
        )
        return {
            "mode": "fake-best-effort-d415-then-d435",
            "d415_error": row_error, "d435_error": column_error,
            "d415_success": row_success, "d435_success": column_success,
            "use_saved_target": use_saved_target,
            "target_source": "saved" if use_saved_target else "servo",
            "aligned_tcp_pose": actual.tolist(), "row_steps": row_session.steps,
            "column_steps": column_session.steps,
        }
    column_delta_xy = aligned_column_tcp[:2] - column_locked_tcp[:2]
    for target in (transit_tcp, approach_tcp, release_tcp):
        target[:2] += column_delta_xy
    side_servo_config = (config.get("side_camera") or {}).get("servo") or {}
    maximum_cycles = int(side_servo_config.get("final_joint_check_max_cycles", 2))
    if not 0 <= maximum_cycles <= 3:
        raise RuntimeError("final split-axis correction cycles must be 0..3")
    final_check = None
    for cycle in range(maximum_cycles + 1):
        cycle_directory = run_directory / f"v1_final_joint_check_{cycle:02d}"
        cycle_directory.mkdir(parents=True, exist_ok=True)
        final_check = verify_split_axes_without_motion(
            hardware,
            side_camera,
            wrist_camera,
            config,
            perception_config,
            grasp_config["placement_servo"],
            box_id,
            slot,
            side_tolerance_px,
            cycle_directory,
            locked_side_lines=locked_side_lines,
            locked_side_observation=side_observation,
            initial_wrist_observation=column_observation,
            placement_servo_z_m=float(placement_locked_tcp[2]),
        )
        final_check["cycle"] = cycle
        row_acceptance = final_check.get("row_acceptance")
        if row_acceptance is not None and row_acceptance["action"] == "stop":
            raise RuntimeError(f"D415 final placement check: {row_acceptance['reason']}; "
                               f"last error={final_check['row_error_px']:.2f}px")
        if final_check["row_pass"] and final_check["column_pass"]:
            print(
                "【完成】放置双轴终检：D415 %.2f/%.2f px，"
                "D435 %.2f/%.2f px。"
                % (
                    final_check["row_error_px"],
                    final_check["row_tolerance_px"],
                    final_check["column_error_px"],
                    final_check["column_tolerance_px"],
                ),
                flush=True,
            )
            break
        if cycle == maximum_cycles:
            raise RuntimeError(
                "D415/D435 did not jointly converge after %d correction "
                "cycles: row=%.2f/%.2f px column=%.2f/%.2f px"
                % (
                    maximum_cycles,
                    final_check["row_error_px"],
                    final_check["row_tolerance_px"],
                    final_check["column_error_px"],
                    final_check["column_tolerance_px"],
                )
            )
        if not final_check["row_pass"]:
            row_locked = hardware.snapshot().tcp_pose
            row_locked[2:] = placement_locked_tcp[2:]
            aligned_side_tcp, side_observation = align_side_row(
                hardware, side_camera, config, box_id, slot, row_locked,
                row_axis, arm_config, show_preview, run_directory,
                tolerance_px=side_tolerance_px, session=row_session,
                initial_observation=side_observation,
            )
            locked_side_lines = getattr(
                side_observation, "slot_divider_lines", None
            )
            delta = aligned_side_tcp[:2] - row_locked[:2]
            for target in (transit_tcp, approach_tcp, release_tcp):
                target[:2] += delta
        if not final_check["column_pass"]:
            column_locked = hardware.snapshot().tcp_pose
            column_locked[2:] = placement_locked_tcp[2:]
            aligned_column_tcp, column_observation = align_wrist_column(
                hardware, wrist_camera, perception_config, box_id, slot,
                column_locked, column_axis, arm_config,
                grasp_config["placement_servo"], show_preview, run_directory,
                session=column_session,
            )
            delta = aligned_column_tcp[:2] - column_locked[:2]
            for target in (transit_tcp, approach_tcp, release_tcp):
                target[:2] += delta
    actual = np.asarray(final_check["tcp_pose"], dtype=float)
    for target in (transit_tcp, approach_tcp, release_tcp):
        target[:2] = actual[:2]
        target[3:] = placement_locked_tcp[3:]
    aligned_column_tcp = actual.copy()
    if projection is not None:
        entry_observation, _ = capture_side_entry(
            side_camera, config, box_id, slot, run_directory / "placement_entry",
            "aligned_clearance", locked_side_lines,
        )
        require_clearance(entry_observation, entry_settings(config))
        config["side_camera"]["servo"]["_entry_slot_lines"] = entry_observation.slot_divider_lines
        config["side_camera"]["servo"]["_entry_tube_center_x"] = float(
            entry_observation.axis_source_center[0]
        )
        config["side_camera"]["servo"]["_entry_axis_tolerances_px"] = [
            float(final_check["row_tolerance_px"]),
            float(final_check["column_tolerance_px"]),
        ]
        actual = hardware.snapshot().tcp_pose
        for target in (transit_tcp, approach_tcp, release_tcp):
            target[:2] = actual[:2]
            target[3:] = placement_locked_tcp[3:]
        aligned_column_tcp = np.asarray(actual, dtype=float).copy()
    return {
        "mode": "d415-row+d435-column",
        "coupled_xy_used": False,
        "row_error_px": float(final_check["row_error_px"]),
        "target_center_px": list(side_observation.target_center),
        "tube_center_px": list(side_observation.tube_center),
        "side_detection_method": side_observation.detection_method,
        "side_tube_box_xyxy": side_observation.tube_box_xyxy,
        "side_tip_edges_x_px": side_observation.tip_edges_x,
        "side_row_limits_at_tip_x_px": side_observation.row_limits_at_tip_x,
        "side_aligned_tcp_pose": aligned_side_tcp.tolist(),
        "column_error_px": float(final_check["column_error_px"]),
        "column_target_x_px": float(column_observation.target_x),
        "column_left_boundary_x_px": float(
            column_observation.left_boundary_x
        ),
        "column_right_boundary_x_px": float(
            column_observation.right_boundary_x
        ),
        "aligned_tcp_pose": aligned_column_tcp.tolist(),
        "final_joint_check": final_check,
        "continuous_servo": {
            "response_basis": "command_step_and_pixel_change",
            "row_steps": row_session.steps,
            "row_travel_m": row_session.travel_m,
            "row_response_px_per_command_m": row_session.response,
            "row_history": row_session.history,
            "column_steps": column_session.steps,
            "column_travel_m": column_session.travel_m,
            "column_response_px_per_command_m": column_session.response,
            "column_history": column_session.history,
        },
        "entry_projection": projection,
    }


def _prewarm_side_camera(side_camera, *, best_effort=False):
    """Defer a camera-only prewarm failure to placement in fake mode."""
    emit_stage("预热 D415 侧视相机")
    try:
        side_camera.start()
    except ExecutionCancelled:
        raise
    except Exception as error:
        if not best_effort:
            raise
        print("【警告】D415 预热未完成：%s" % error, flush=True)
        print(
            "【信息】D415 将在放置阶段再次尝试，之后仍会进入 D435。",
            flush=True,
        )
        return False
    print("【完成】D415 侧视相机已预热并通过帧检查。", flush=True)
    return True


def _apply_fake_saved_placement_target(
    hardware, config, box_id: int, slot: str, arm_config, grasp_config,
    transit_tcp: np.ndarray, approach_tcp: np.ndarray, release_tcp: np.ndarray,
) -> None:
    """Approach saved XY (or joints) in steps and preserve release heights."""
    saved = placement_slot_joint_target(config, box_id, slot)
    if saved is None:
        raise RuntimeError(
            f"--fake requires a saved placement target for {box_id}:{slot}; "
            "run calibrate_placement_slot first"
        )
    joints, saved_pose = saved
    actual = move_saved_placement(
        hardware, joints, saved_pose, arm_config,
        float(grasp_config["direct_high_timeout_s"]), f"{box_id}:{slot}",
    )
    for target in (transit_tcp, approach_tcp, release_tcp):
        target[:2] = actual[:2]
        target[3:] = actual[3:]


def _release_and_retreat_placement(
    hardware,
    camera,
    arm_config,
    grasp_config,
    gripper_config,
    release_tcp: np.ndarray,
    transit_tcp: np.ndarray,
    show_preview: bool,
    preview_interval_s: float,
    release_preview=None,
    on_release_attempt=None,
    on_released=None,
    entry_guard=None,
    on_release_pose=None,
) -> float:
    """Share the final descent, gripper release and vertical retreat."""
    emit_stage("下降并释放试管")
    if entry_guard is not None:
        entry_guard()
    else:
        try:
            hardware.move_to_tcp_target(
                release_tcp,
                float(arm_config["motion_position_tolerance_m"]),
                float(arm_config["motion_timeout_s"]),
                stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                orientation_tolerance_rad=float(arm_config["motion_orientation_tolerance_rad"]),
                completion_fraction=float(arm_config["motion_completion_fraction"]),
                label="place final vertical descent",
                linear=True,
                progress_callback=_motion_preview_callback(
                    camera, "PLACE FINAL DESCENT", show_preview
                ),
                progress_interval_s=preview_interval_s,
            )
        except RuntimeError as error:
            # Piper can stop just outside the strict 1.6 mm completion gate
            # because of its Cartesian command quantisation.  Accept only a
            # near-target, vertical pose; otherwise preserve the hard failure
            # and keep the gripper closed.
            actual = np.asarray(hardware.snapshot().tcp_pose, dtype=float)
            xy_error = float(np.linalg.norm(actual[:2] - release_tcp[:2]))
            z_error = float(abs(actual[2] - release_tcp[2]))
            rpy_error = rotation_error_rad(actual[3:], release_tcp[3:])
            near_target_limit = max(
                0.002,
                1.25 * float(arm_config["motion_position_tolerance_m"]),
            )
            if (
                xy_error <= 0.001
                and z_error <= near_target_limit
                and rpy_error <= 0.03
            ):
                print(
                    "【警告】最终下降到位确认超时，但反馈已在安全近目标范围；"
                    f"继续释放并抬升（XY={xy_error * 1000:.2f} mm，"
                    f"Z={z_error * 1000:.2f} mm）。",
                    flush=True,
                )
            else:
                raise error
    if on_release_pose is not None:
        on_release_pose(hardware.snapshot())
    if on_release_attempt is not None:
        on_release_attempt()
    released_width = hardware.move_gripper(
        float(grasp_config.get("place_release_width_m", 0.02)),
        float(gripper_config["force_n"]),
        float(grasp_config.get("place_release_tolerance_m", 0.004)),
        progress_callback=_motion_preview_callback(
            camera, "PLACE RELEASING", show_preview
        ),
        progress_interval_s=preview_interval_s,
    )
    if on_released is not None:
        on_released(float(released_width))
    if release_preview is not None:
        release_preview()
    emit_stage("放置后抬升")
    if entry_guard is not None:
        move_vertical(hardware, transit_tcp, arm_config, "post-place vertical retreat")
    else:
        hardware.move_to_tcp_target(
            transit_tcp,
            float(arm_config["motion_position_tolerance_m"]),
            float(arm_config["motion_timeout_s"]),
            stable_delta_m=float(arm_config["motion_stable_delta_m"]),
            orientation_tolerance_rad=float(arm_config["motion_orientation_tolerance_rad"]),
            completion_fraction=float(arm_config["motion_completion_fraction"]),
            label="post-place vertical retreat",
            linear=True,
            progress_callback=_motion_preview_callback(
                camera, "PLACE RETREAT", show_preview
            ),
            progress_interval_s=preview_interval_s,
        )
    return float(released_width)


def _run_impl(
    arguments: argparse.Namespace,
    *,
    run_directory: Path | None = None,
) -> int:
    """Observe, identity-lock, follow, low-servo, and optionally grasp."""
    if int(getattr(arguments, "max_retries", 0)) < 0:
        raise RuntimeError("--max-retries cannot be negative")
    if arguments.box is None or arguments.slot is None:
        raise RuntimeError(
            "--box and --slot are required unless --place-only is used"
        )
    if arguments.high_descend_only_mm is not None and (
        arguments.observation_only
        or arguments.high_only
        or arguments.approach_servo_only
    ):
        raise RuntimeError(
            "--high-descend-only-mm cannot be combined with another stop mode"
        )
    if arguments.descend_servo_only_mm is not None and (
        arguments.high_only
        or arguments.observation_only
        or arguments.approach_servo_only
        or arguments.high_descend_only_mm is not None
    ):
        raise RuntimeError(
            "--descend-servo-only-mm cannot be combined with another stop "
            "mode"
        )
    config = configure_workflow(load_config(arguments.config))
    _apply_side_place_motion_overrides(arguments, config)
    _apply_place_entry_projection_override(arguments, config)
    _apply_d415_grid_mode_override(arguments, config)
    apply_placement_perception_overrides(config, arguments)
    _apply_unified_speed(arguments, config)
    position_memory = position_memory_from_config(config)
    side_place_tolerance_px = _resolve_side_place_tolerance_px(
        arguments, config
    )
    arm_config = config["arm"]
    camera_config = config["camera"]
    gripper_config = config["gripper"]
    perception_config = dict(config["perception"])
    perception_config["learning"] = config.get("learning", {})
    perception_config["destination_runtime_camera_serial"] = str(camera_config["serial"])
    perception_config.update(
        {
            key: value
            for key, value in config.get("servo", {}).items()
            if key.startswith("placement_")
        }
    )
    teaching_config = config["rack_teaching"]
    grasp_config = config["grasp"]
    # Pass the root-level adaptive learner settings through the placement
    # helpers without changing their public hardware-facing signatures.
    placement_servo_config = grasp_config.get("placement_servo")
    if isinstance(placement_servo_config, dict):
        placement_servo_config["_learning"] = config.get("learning", {})
    follow_config = dict(grasp_config["target_follow"])
    follow_config["tapir"] = dict(follow_config.get("tapir") or {})
    tracking_method = str(
        arguments.tracking_method
        or follow_config.get("tracking_method", "optical-flow")
    )
    if tracking_method not in {"optical-flow", "tapir"}:
        raise RuntimeError(
            "target_follow tracking_method must be optical-flow or tapir"
        )
    if arguments.tracking_model_path is not None and tracking_method != "tapir":
        raise RuntimeError(
            "--tracking-model-path requires --tracking-method tapir"
        )
    if arguments.tracking_min_fps is not None:
        if tracking_method != "tapir":
            raise RuntimeError("--tracking-min-fps requires --tracking-method tapir")
        if float(arguments.tracking_min_fps) <= 0.0:
            raise RuntimeError("--tracking-min-fps must be positive")
        follow_config["tapir"]["minimum_fps"] = float(
            arguments.tracking_min_fps
        )
    if arguments.servo_z is not None and not 0.05 < float(arguments.servo_z) < 0.6:
        raise RuntimeError("--servo-z must be between 0.05 and 0.6 m")
    if arguments.servo_start_error_max_px is not None and float(
        arguments.servo_start_error_max_px
    ) <= 0.0:
        raise RuntimeError("--servo-start-error-max-px must be positive")
    if arguments.servo_max_steps is not None and int(arguments.servo_max_steps) <= 0:
        raise RuntimeError("--servo-max-steps must be positive")
    if arguments.servo_tolerance_px is not None and float(
        arguments.servo_tolerance_px
    ) <= 0.0:
        raise RuntimeError("--servo-tolerance-px must be positive")
    if arguments.servo_xy_step_mm is not None and float(
        arguments.servo_xy_step_mm
    ) <= 0.0:
        raise RuntimeError("--servo-xy-step-mm must be positive")
    if arguments.servo_speed_percent is not None and not (
        1 <= int(arguments.servo_speed_percent) <= 30
    ):
        raise RuntimeError("--servo-speed-percent must be between 1 and 30")
    if arguments.servo_gripper_width_mm is not None and not (
        0.0 < float(arguments.servo_gripper_width_mm) <= 70.0
    ):
        raise RuntimeError("--servo-gripper-width-mm must be in (0, 70] mm")
    if arguments.pre_descent_gripper_width_mm is not None and not (
        0.0 < float(arguments.pre_descent_gripper_width_mm) <= 70.0
    ):
        raise RuntimeError("--pre-descent-gripper-width-mm must be in (0, 70] mm")
    if arguments.observation_speed_percent is not None and not (
        1 <= int(arguments.observation_speed_percent) <= 40
    ):
        raise RuntimeError(
            "--observation-speed-percent must be between 1 and 40"
        )
    if arguments.grasp_travel_speed_percent is not None and not (
        1 <= int(arguments.grasp_travel_speed_percent) <= 30
    ):
        raise RuntimeError("--grasp-travel-speed-percent must be between 1 and 30")
    if arguments.grasp_approach_speed_percent is not None:
        if not 1 <= int(arguments.grasp_approach_speed_percent) <= 30:
            raise RuntimeError(
                "--grasp-approach-speed-percent must be between 1 and 30"
            )
        follow_config["continuous_descent_speed_percent"] = int(
            arguments.grasp_approach_speed_percent
        )
    place_speed = _resolve_place_speed_percent(arguments, grasp_config)
    place_servo_speed = _resolve_place_servo_speed_percent(
        arguments, grasp_config, place_speed
    )
    if arguments.place_servo_speed_percent is not None and not (
        1 <= int(arguments.place_servo_speed_percent) <= 30
    ):
        raise RuntimeError(
            "--place-servo-speed-percent must be between 1 and 30"
        )
    if arguments.grasp_descent_mm is not None and not (
        0.0 < float(arguments.grasp_descent_mm) <= 70.0
    ):
        raise RuntimeError("--grasp-descent-mm must be in (0, 70] mm")
    if arguments.grasp_force_n is not None and not (
        0.0 < float(arguments.grasp_force_n) <= 3.0
    ):
        raise RuntimeError("--grasp-force-n must be in (0, 3] N")
    if arguments.grasp_width_mm is not None and not (
        0.0 < float(arguments.grasp_width_mm) <= 70.0
    ):
        raise RuntimeError("--grasp-width-mm must be in (0, 70] mm")
    grasp_force_n = float(
        gripper_config["force_n"]
        if arguments.grasp_force_n is None
        else arguments.grasp_force_n
    )
    configured_contact_residual_m = grasp_config.get(
        "grip_contact_min_residual_m"
    )
    if configured_contact_residual_m is None:
        configured_grasp_contact_minimum_m = float(
            grasp_config.get(
                "grip_feedback_min_m",
                grasp_config["grip_width_m"],
            )
        )
    else:
        configured_grasp_contact_minimum_m = float(
            grasp_config["grip_width_m"]
        ) + float(configured_contact_residual_m)
    grasp_width_m, grasp_contact_minimum_m = _resolve_grasp_contact_parameters(
        grasp_config["grip_width_m"],
        arguments.grasp_width_mm,
        configured_grasp_contact_minimum_m,
        )
    grasp_effort_delta_min_n = float(
        grasp_config.get("grip_effort_delta_min_n", 0.05)
    )
    grasp_effort_stability_n = float(
        grasp_config.get("grip_effort_stability_n", 0.05)
    )
    grasp_effort_noise_multiplier = float(
        grasp_config.get("grip_effort_noise_multiplier", 3.0)
    )
    grasp_effort_over_limit_tolerance_n = float(
        grasp_config.get("grip_effort_over_limit_tolerance_n", 0.2)
    )
    # The closing/contact gate remains noise-adaptive, but the force normally
    # unloads when a tube is lifted.  The post-lift gate therefore uses a
    # separate floor tied to the confirmed contact force and width.
    grasp_hold_effort_delta_min_n = float(
        grasp_config.get(
            "grip_hold_effort_delta_min_n", grasp_effort_delta_min_n
        )
    )
    grasp_hold_force_ratio_min = grasp_config.get(
        "grip_hold_force_ratio_min", 0.45
    )
    if grasp_hold_force_ratio_min is not None:
        grasp_hold_force_ratio_min = float(grasp_hold_force_ratio_min)
    grasp_hold_width_tolerance_m = float(
        grasp_config.get("grip_hold_width_tolerance_m", 0.0025)
    )
    grasp_contact_required_samples = int(
        grasp_config.get("grip_contact_required_samples", 5)
    )
    grasp_effort_baseline_samples = int(
        grasp_config.get("grip_effort_baseline_samples", 7)
    )
    if grasp_effort_delta_min_n <= 0.0:
        raise RuntimeError("grasp.grip_effort_delta_min_n must be positive")
    if grasp_effort_stability_n <= 0.0:
        raise RuntimeError("grasp.grip_effort_stability_n must be positive")
    if grasp_effort_noise_multiplier < 1.0:
        raise RuntimeError(
            "grasp.grip_effort_noise_multiplier must be at least 1"
        )
    if grasp_effort_over_limit_tolerance_n < 0.0:
        raise RuntimeError(
            "grasp.grip_effort_over_limit_tolerance_n may not be negative"
        )
    if grasp_hold_effort_delta_min_n <= 0.0:
        raise RuntimeError(
            "grasp.grip_hold_effort_delta_min_n must be positive"
        )
    if grasp_hold_force_ratio_min is not None and not (
        0.0 <= grasp_hold_force_ratio_min <= 1.0
    ):
        raise RuntimeError(
            "grasp.grip_hold_force_ratio_min must be between 0 and 1"
        )
    if grasp_hold_width_tolerance_m < 0.0:
        raise RuntimeError(
            "grasp.grip_hold_width_tolerance_m may not be negative"
        )
    if grasp_contact_required_samples < 2:
        raise RuntimeError(
            "grasp.grip_contact_required_samples must be at least 2"
        )
    if grasp_effort_baseline_samples < 3:
        raise RuntimeError(
            "grasp.grip_effort_baseline_samples must be at least 3"
        )
    servo_gripper_width_m = _resolve_servo_gripper_width_m(
        grasp_config.get(
            "servo_gripper_width_m", grasp_config["approach_gripper_width_m"]
        ),
        arguments.servo_gripper_width_mm,
    )
    final_servo_gripper_width_m = _resolve_servo_gripper_width_m(
        grasp_config["approach_gripper_width_m"],
        arguments.pre_descent_gripper_width_mm,
    )
    if not (
        grasp_contact_minimum_m
        < final_servo_gripper_width_m
        <= servo_gripper_width_m
    ):
        raise RuntimeError(
            "pre-descent width must exceed the contact-confirmation width "
            "and may not exceed the servo width"
        )
    print(
        "【参数】抓取开度顺序：低位伺服 %.1f mm → 下降前 %.1f mm → 闭合 %.1f mm"
        % (
            1000.0 * servo_gripper_width_m,
            1000.0 * final_servo_gripper_width_m,
            1000.0 * grasp_width_m,
        ),
        flush=True,
    )
    if arguments.servo_gripper_width_mm is not None:
        print(
            "【参数】低位视觉伺服夹爪宽度：%.3f mm"
            % (servo_gripper_width_m * 1000.0),
            flush=True,
        )
    if arguments.grasp_force_n is not None:
        print(
            "【参数】抓取 effort 上限：%.3f" % grasp_force_n,
            flush=True,
        )
    if arguments.grasp_width_mm is not None:
        print(
            "【参数】最终抓取闭合宽度：%.3f mm；接触残差下限：%.3f mm"
            % (
                grasp_width_m * 1000.0,
                (grasp_contact_minimum_m - grasp_width_m) * 1000.0,
            ),
            flush=True,
        )
    print(
        "【参数】夹持确认：effort 上限 %.3f，基线增量≥%.3f，"
        "窗口波动≤%.3f，连续 %d 帧"
        % (
            grasp_force_n,
            grasp_effort_delta_min_n,
            grasp_effort_stability_n,
            grasp_contact_required_samples,
        ),
        flush=True,
    )
    print(
        "【参数】提升后持管复检：基线增量≥%.3f，接触 effort 比例≥%s，"
        "宽度偏离≤%.3f mm"
        % (
            grasp_hold_effort_delta_min_n,
            "关闭"
            if grasp_hold_force_ratio_min is None
            else "%.2f" % grasp_hold_force_ratio_min,
            grasp_hold_width_tolerance_m * 1000.0,
        ),
        flush=True,
    )
    placing = arguments.place_box is not None or arguments.place_slot is not None
    if arguments.place_speed_percent is not None and not placing:
        raise RuntimeError(
            "--place-speed-percent requires --place-box/--place-slot"
        )
    if arguments.place_servo_speed_percent is not None and not placing:
        raise RuntimeError(
            "--place-servo-speed-percent requires --place-box/--place-slot"
        )
    if (arguments.place_box is None) != (arguments.place_slot is None):
        raise RuntimeError("--place-box and --place-slot must be used together")
    if arguments.place_descent_mm is not None and not placing:
        raise RuntimeError("--place-descent-mm requires --place-box/--place-slot")
    if arguments.place_release_z is not None and not placing:
        raise RuntimeError("--place-release-z requires --place-box/--place-slot")
    if arguments.place_high_z is not None and not placing:
        raise RuntimeError("--place-high-z requires --place-box/--place-slot")
    if arguments.place_approach_z is not None and not placing:
        raise RuntimeError(
            "--place-approach-z requires --place-box/--place-slot"
        )
    if arguments.servo_z_box_2 is not None and int(
        arguments.place_box or 0
    ) != 2:
        raise RuntimeError("--servo-z-box-2 requires --place-box 2")
    if arguments.place_servo_only and int(arguments.place_box or 0) != 2:
        raise RuntimeError(
            "--place-servo-only requires --place-box 2 and --place-slot"
        )
    if arguments.place_servo_only and arguments.no_place_servo:
        raise RuntimeError(
            "--place-servo-only cannot be combined with --no-place-servo"
        )
    if arguments.fake and not arguments.side_place_servo:
        raise RuntimeError("--fake requires --side-place-servo")
    if arguments.no_place_servo and not placing:
        raise RuntimeError("--no-place-servo requires --place-box/--place-slot")
    if arguments.side_place_servo and not placing:
        raise RuntimeError(
            "--side-place-servo requires --place-box/--place-slot"
        )
    if arguments.side_place_servo_z is not None and not arguments.side_place_servo:
        raise RuntimeError(
            "--side-place-servo-z requires --side-place-servo"
        )
    if arguments.side_place_servo and arguments.no_place_servo:
        raise RuntimeError(
            "--side-place-servo and --no-place-servo are different placement "
            "modes and cannot be combined"
        )
    if arguments.no_place_servo and arguments.servo_z_box_2 is not None:
        raise RuntimeError(
            "--servo-z-box-2 cannot be used when --no-place-servo is set"
        )
    if placing and (
        arguments.high_only
        or arguments.observation_only
        or arguments.approach_servo_only
        or arguments.high_descend_only_mm is not None
        or arguments.descend_servo_only_mm is not None
    ):
        raise RuntimeError("placement requires the complete grasp mode")
    placement = None
    place_servo_z_box_2 = None
    recovery_source_servo_z_m = None
    recovery_source_release_z_m = None
    if placing:
        grasp_config["_position_gripper_geometry"] = {
            "closed_width_m": grasp_width_m,
            "servo_width_m": servo_gripper_width_m,
            "force_n": grasp_force_n,
        }
        placement = _placement_targets(
            config,
            int(arguments.place_box),
            str(arguments.place_slot),
            arguments.place_descent_mm,
            arguments.place_high_z,
            arguments.place_approach_z,
            arguments.place_release_z,
        )
        print(
            "【参数】放置接近 TCP Z=%.6f m；最终释放 TCP Z=%.6f m；"
            "下降 %.3f mm"
            % (placement[2][2], placement[3][2], placement[4] * 1000.0),
            flush=True,
        )
        # Record source release Z before separating the recovery clearance
        # from an operator override of placement-servo Z below.
        recovery_source_release_z_m = float(placement[3][2])
        if arguments.side_place_servo:
            side_servo_z = _apply_side_place_servo_height(
                placement, arguments, grasp_config
            )
            recovery_source_servo_z_m = float(side_servo_z)
            print(
                "【参数】D415/D435 分轴伺服 TCP 高度：%.6f m"
                % side_servo_z,
                flush=True,
            )
        print(
            "Using configured fixed placement TCP RPY=%s"
            % np.round(placement[2][3:], 6).tolist(),
            flush=True,
        )
        if (
            int(arguments.place_box) == 2
            and not arguments.no_place_servo
            and not arguments.side_place_servo
        ):
            configured_servo_z = grasp_config.get("place_servo_z_box_2_m")
            place_servo_z_box_2 = float(
                arguments.servo_z_box_2
                if arguments.servo_z_box_2 is not None
                else configured_servo_z
            )
            recovery_source_servo_z_m = float(place_servo_z_box_2)
            grasp_config["_position_servo_z_m"] = float(place_servo_z_box_2)
            place_approach = placement[2]
            place_release = placement[3]
            if not (
                float(place_release[2]) < place_servo_z_box_2 < 0.6
            ):
                raise RuntimeError(
                    "--servo-z-box-2 must be above the final release Z and "
                    "below 0.6 m: "
                    f"release={place_release[2]:.6f} m "
                    f"servo={place_servo_z_box_2:.6f} m "
                    f"approach={place_approach[2]:.6f} m"
                )
            # The visual-servo view may intentionally be above the taught
            # approach pose. Keep transport above both heights; after high
            # visual alignment the code descends to the taught approach before
            # performing the short final release descent.
            placement[1][2] = max(
                float(placement[1][2]),
                place_servo_z_box_2
                + float(grasp_config.get("place_transit_above_m", 0.03)),
            )
            if (
                arguments.place_high_z is not None
                and float(arguments.place_high_z)
                < float(placement[1][2]) - 1e-9
            ):
                raise RuntimeError(
                    "--place-high-z must retain the configured clearance "
                    "above --servo-z-box-2 when placement servo is enabled: "
                    f"high={float(arguments.place_high_z):.6f} m "
                    f"required={float(placement[1][2]):.6f} m"
                )
    boxes = teaching_config.get("boxes") or {}
    box_teaching = boxes.get(str(arguments.box))
    if not isinstance(box_teaching, dict):
        raise RuntimeError(f"box {arguments.box} has no four-corner teaching")
    orientation_label = str(box_teaching.get("diagonal", ""))
    if (
        not arguments.observation_only
        and orientation_label not in {"row-0deg", "column-0deg"}
    ):
        raise RuntimeError(
            f"box {arguments.box} still has legacy grasp orientation "
            f"{orientation_label or 'unknown'}; re-teach A1 with "
            "--grasp-orientation row-0deg --reset-box, then re-teach the "
            "remaining corners before any arm approach"
        )
    if arguments.side_place_servo:
        project_side_slot(
            config, int(arguments.place_box), str(arguments.place_slot)
        )
    stop_before_final_grasp = bool(
        arguments.observation_only
        or arguments.high_only
        or arguments.approach_servo_only
        or arguments.high_descend_only_mm is not None
        or arguments.descend_servo_only_mm is not None
    )
    descent_m = _resolve_grasp_descent_m(
        box_teaching.get("fixed_descent_m"),
        arguments.grasp_descent_mm,
        required=not stop_before_final_grasp,
    )
    interpolated = interpolate_pregrasp_pose(
        box_teaching,
        arguments.slot,
        float(teaching_config["orientation_tolerance_rad"]),
    )
    teach_xy_offset = _teach_xy_registration_offset(
        config,
        arguments.box,
        box_teaching,
        float(teaching_config["orientation_tolerance_rad"]),
    )
    if teach_xy_offset is not None:
        interpolated[:2] += teach_xy_offset
        print(
            "【参数】示教 XY 修正：dX=%.2f mm，dY=%.2f mm（参考孔 %s）"
            % (
                teach_xy_offset[0] * 1000.0,
                teach_xy_offset[1] * 1000.0,
                _teach_reference_slot(config, arguments.box),
            ),
            flush=True,
        )
    else:
        print(
            "【参数】抓取 XY 粗定位：使用当前四角示教插值，无旧示教 XY 修正。",
            flush=True,
        )
    taught_rpy = _teach_servo_rpy(config, arguments.box)
    if taught_rpy is not None:
        interpolated[3:] = taught_rpy
        print(
            "【参数】使用示教腕部 RPY：%s"
            % np.round(taught_rpy, 6).tolist(),
            flush=True,
        )
    if arguments.grasp_descent_mm is not None:
        print(
            "【参数】最终抓取下降距离：%.3f mm"
            % float(arguments.grasp_descent_mm),
            flush=True,
        )
    grasp_config["_position_gripper_geometry"] = {
        "closed_width_m": grasp_width_m,
        "servo_width_m": servo_gripper_width_m,
        "force_n": grasp_force_n,
    }
    grasp_nominal_pose = interpolated.copy()
    learned_servo_z = (
        float(arguments.servo_z) if arguments.servo_z is not None
        else _teach_servo_z(config, arguments.box)
    )
    grasp_nominal_pose[2] = (
        float(interpolated[2]) if learned_servo_z is None else learned_servo_z
    ) - float(descent_m or 0.0)
    grasp_position_context = _apply_position_prior(
        position_memory, config, "grasp", arguments.box, arguments.slot,
        grasp_nominal_pose, (interpolated,),
    )
    approach_tcp = interpolated.copy()
    high_tcp = interpolated.copy()
    locked_rpy = interpolated[3:].copy()
    high_tcp[2] += float(grasp_config["tracking_high_above_approach_m"])
    if approach_tcp[2] >= high_tcp[2]:
        raise RuntimeError("theoretical high pose must be above the servo approach pose")
    if arguments.servo_z is not None and float(arguments.servo_z) >= high_tcp[2]:
        raise RuntimeError(
            "--servo-z must be below the theoretical high-pose Z "
            f"({high_tcp[2]:.6f} m)"
        )

    recovery_placement_servo_z_m = recovery_source_servo_z_m
    recovery_source_servo_z_m = (
        float(grasp_config.get("source_recovery_clearance_z_m", 0.229))
        if placing else None
    )
    if placing and not 0.229 <= recovery_source_servo_z_m < 0.6:
        raise RuntimeError(
            "source recovery clearance must be at least 0.229 m and below 0.6 m"
        )
    if placing:
        print("【参数】自动恢复横移 TCP 高度：%.6f m（独立于放置伺服高度）"
              % recovery_source_servo_z_m, flush=True)

    speed_plan = {
        "observation_percent": int(
            arguments.observation_speed_percent
            if arguments.observation_speed_percent is not None
            else arm_config["speed_percent"]
        ),
        "grasp_high_percent": int(
            arguments.grasp_travel_speed_percent
            if arguments.grasp_travel_speed_percent is not None
            else grasp_config["live_motion_speed_percent"]
        ),
        "grasp_approach_percent": int(
            follow_config.get("continuous_descent_speed_percent", 3)
        ),
        "low_servo_percent": int(
            arguments.servo_speed_percent
            if arguments.servo_speed_percent is not None
            else grasp_config["approach_servo"].get(
                "motion_speed_percent", arm_config["speed_percent"]
            )
        ),
        "final_grasp_percent": int(
            grasp_config["target_follow"].get(
                "continuous_descent_speed_percent", 3
            )
        ),
        "held_tube_observation_percent": int(arm_config["speed_percent"]),
        "place_percent": place_speed if placing else None,
        "place_servo_percent": place_servo_speed if placing else None,
    }
    if run_directory is None:
        run_directory = _new_run_directory(
            arguments.results_root or config["results_root"]
        )
    else:
        run_directory = Path(run_directory).expanduser().resolve()
        run_directory.mkdir(parents=True, exist_ok=False)
    save_run_manifest(run_directory, arguments, config)
    recovery_state = {
        "schema": "wrist_tube_sorter.recovery_state.v1",
        "enabled": bool(getattr(arguments, "auto_retry", False)),
        "source": f"{arguments.box}:{arguments.slot}",
        "destination": (
            None
            if arguments.place_box is None
            else f"{arguments.place_box}:{arguments.place_slot}"
        ),
        "phase": "startup",
        "grasp_attempt_started": False,
        "contact_confirmed": False,
        "release_command_started": False,
        "observation_joint_rad": None,
        "grasp_high_joint_rad": None,
        "grasp_high_tcp_pose": None,
        "grasp_joint_rad": None,
        "grasp_tcp_pose": None,
        "placement_joint_rad": None,
        "placement_servo_z_m": recovery_placement_servo_z_m,
        "source_recovery_clearance_z_m": recovery_source_servo_z_m,
        "source_recovery_servo_z_m": recovery_source_servo_z_m,
        "source_recovery_release_z_m": recovery_source_release_z_m,
        "source_recovery_servo_tcp_pose": None,
        "source_recovery_release_tcp_pose": None,
        "source_recovery_path": None,
        "recovery_attempted": False,
        "recovery_succeeded": False,
        "retry_eligible": False,
    }
    _write_recovery_state(run_directory, recovery_state)
    failure_context = _new_failure_context_recorder(run_directory, config)
    inventory_state = InventoryState(
        run_directory,
        f"{arguments.box}:{arguments.slot}",
        (
            f"{arguments.place_box}:{arguments.place_slot}"
            if placing else None
        ),
    )
    result = {
        "outcome": "FAIL",
        "mode": (
            "grasp-reobserve-empty-square-place"
            if placing
            else "observe-lock-direct-theory-no-high-reregistration"
        ),
        "successful_positions": {
            "enabled": position_memory is not None,
            "grasp_prior": _position_context_payload(grasp_position_context),
        },
        "box": arguments.box,
        "slot": arguments.slot,
        "place_box": arguments.place_box,
        "place_slot": arguments.place_slot,
        "v1_inventory_state_file": "v1_inventory_state.json",
        "place_servo_enabled": bool(
            not arguments.no_place_servo
            and (
                arguments.side_place_servo
                or arguments.place_box == 2
            )
        ),
        "place_servo_mode": (
            "d415-row+d435-column"
            if arguments.side_place_servo
            else "open-loop"
            if arguments.no_place_servo
            else "d435-close-view"
        ),
        "high_only": bool(arguments.high_only),
        "observation_only": bool(arguments.observation_only),
        "approach_servo_only": bool(arguments.approach_servo_only),
        "place_servo_only": bool(arguments.place_servo_only),
        "place_speed_percent": place_speed if placing else None,
        "place_servo_speed_percent": (
            place_servo_speed if placing else None
        ),
        "speed_plan": speed_plan,
        "side_place_servo_z_m": (
            float(placement[1][2])
            if placing and arguments.side_place_servo else None
        ),
        "source_recovery_clearance_z_m": recovery_source_servo_z_m,
        "source_recovery_servo_z_m": recovery_source_servo_z_m,
        "source_recovery_release_z_m": recovery_source_release_z_m,
        "side_place_tolerance_px": side_place_tolerance_px,
        "observation_speed_percent_override": (
            arguments.observation_speed_percent
        ),
        "grasp_travel_speed_percent_override": (
            arguments.grasp_travel_speed_percent
        ),
        "tracking_method": tracking_method,
        "tracking_model_path_override": arguments.tracking_model_path,
        "tracking_min_fps_override": arguments.tracking_min_fps,
        "grasp_force_n": grasp_force_n,
        "grasp_force_override_n": arguments.grasp_force_n,
        "grasp_width_m": grasp_width_m,
        "grasp_width_override_mm": arguments.grasp_width_mm,
        "grasp_contact_minimum_m": grasp_contact_minimum_m,
        "grasp_contact_minimum_residual_m": (
            grasp_contact_minimum_m - grasp_width_m
        ),
        "grasp_effort_delta_min_n": grasp_effort_delta_min_n,
        "grasp_effort_stability_n": grasp_effort_stability_n,
        "grasp_effort_noise_multiplier": grasp_effort_noise_multiplier,
        "grasp_effort_over_limit_tolerance_n": (
            grasp_effort_over_limit_tolerance_n
        ),
        "grasp_hold_effort_delta_min_n": grasp_hold_effort_delta_min_n,
        "grasp_hold_force_ratio_min": grasp_hold_force_ratio_min,
        "grasp_hold_width_tolerance_m": grasp_hold_width_tolerance_m,
        "grasp_effort_baseline_samples": grasp_effort_baseline_samples,
        "grasp_contact_required_samples": grasp_contact_required_samples,
        "servo_gripper_width_m": servo_gripper_width_m,
        "pre_descent_gripper_width_m": final_servo_gripper_width_m,
        "pre_descent_gripper_width_override_mm": arguments.pre_descent_gripper_width_mm,
        "servo_gripper_width_override_mm": (
            arguments.servo_gripper_width_mm
        ),
        "fixed_descent_m": descent_m,
        "locked_grasp_rpy_rad": locked_rpy.tolist(),
        "high_descend_only_mm": arguments.high_descend_only_mm,
        "descend_servo_only_mm": arguments.descend_servo_only_mm,
        "servo_z_override_m": arguments.servo_z,
        "servo_z_box_2_m": place_servo_z_box_2,
        "place_release_z_override_m": arguments.place_release_z,
        "place_high_z_override_m": arguments.place_high_z,
        "place_approach_z_override_m": arguments.place_approach_z,
        "auto_retry_enabled": bool(getattr(arguments, "auto_retry", False)),
        "max_retries_requested": int(getattr(arguments, "max_retries", 0)),
        "failure": None,
        "recovery": recovery_state,
        "teach_xy_registration_m": (
            None if teach_xy_offset is None else teach_xy_offset.tolist()
        ),
        "destination_observation": None,
        "reason": None,
        "terminal_mode": (
            "verbose" if arguments.verbose_terminal else "concise-zh"
        ),
        "full_terminal_log": "terminal_full.log",
    }
    hooks = current_execution_hooks()
    if hooks is not None:
        hooks.on_run_directory(str(run_directory))
    hardware = PiperHardware(
        str(arm_config["channel"]),
        with_gripper=True,
        cancel_event=None if hooks is None else hooks.cancel_event,
        status_callback=_failure_status_callback(failure_context, hooks),
    )
    hardware.xy_trace_path = run_directory / "v1_xy_motion_trace.jsonl"
    if hooks is not None:
        hooks.on_hardware(hardware)
    camera = _create_run_camera(
        hooks,
        serial=str(camera_config["serial"]),
        width=int(camera_config["width"]),
        height=int(camera_config["height"]),
        fps=int(camera_config["fps"]),
        warmup_frames=int(camera_config["warmup_frames"]),
        auto_exposure=camera_config.get("auto_exposure"),
        exposure=camera_config.get("exposure"),
        gain=camera_config.get("gain"),
        start_attempts=int(camera_config.get("start_attempts", 3)),
        frame_timeout_ms=int(camera_config.get("frame_timeout_ms", 2000)),
        start_retry_delay_s=float(
            camera_config.get("start_retry_delay_s", 0.15)
        ),
        # The GUI stream owner publishes raw frames continuously. This job's
        # callback records only the evidence frames consumed by the job.
        frame_callback=lambda image: failure_context.record_frame(
            "D435", image
        ),
    )
    side_camera = None
    if arguments.side_place_servo:
        side_config = config["side_camera"]
        side_camera = _create_run_camera(
            hooks,
            serial=str(side_config["serial"]),
            width=int(side_config.get("width", 640)),
            height=int(side_config.get("height", 480)),
            fps=int(side_config.get("fps", 30)),
            warmup_frames=int(side_config.get("warmup_frames", 20)),
            expected_model="D415",
            role="side camera",
            with_depth=False,
            start_attempts=int(side_config.get("start_attempts", 3)),
            frame_timeout_ms=int(side_config.get("frame_timeout_ms", 2000)),
            start_retry_delay_s=float(
                side_config.get("start_retry_delay_s", 0.15)
            ),
            frame_callback=lambda image: failure_context.record_frame(
                "D415", image
            ),
        )
    frame = None
    target_center = None
    gripper_center = None
    live_tracker = None
    preloaded_tapir_tracker = None
    tracking_shutdown_failed = False
    follow_config["_diagnostic_directory"] = str(run_directory)
    run_terminal = _RunTerminal(
        run_directory / "terminal_full.log",
        verbose=arguments.verbose_terminal,
        failure_recorder=failure_context,
    )
    run_terminal.install()
    print(
        "【信息】运行目录：%s；完整终端日志保存为 terminal_full.log"
        % run_directory,
        flush=True,
    )
    print(
        "【参数】运动速度计划：观察 %d%%，抓取高位 %d%%，高至低 %d%%，"
        "低位 XY %d%%，最终抓取下降 %d%%，携管复观察 %d%%，"
        "放置搬运 %s，放置伺服 %s"
        % (
            speed_plan["observation_percent"],
            speed_plan["grasp_high_percent"],
            speed_plan["grasp_approach_percent"],
            speed_plan["low_servo_percent"],
            speed_plan["final_grasp_percent"],
            speed_plan["held_tube_observation_percent"],
            "不执行" if not placing else f"{place_speed}%",
            "不执行" if not placing else f"{place_servo_speed}%",
        ),
        flush=True,
    )
    try:
        if tracking_method == "tapir" and not arguments.observation_only:
            tapir_config = dict(follow_config.get("tapir") or {})
            model_path = (
                arguments.tracking_model_path
                if arguments.tracking_model_path is not None
                else tapir_config.get(
                    "checkpoint_path",
                    DEFAULT_TAPIR_CHECKPOINT,
                )
            )
            preload_started = time.monotonic()
            preload_image = np.zeros(
                (
                    int(camera_config["height"]),
                    int(camera_config["width"]),
                    3,
                ),
                dtype=np.uint8,
            )
            preload_shape = tuple(preload_image.shape)
            cached_before = tapir_preload_available(
                model_path, tapir_config, preload_shape
            )
            if not cached_before:
                print(
                    "【阶段】预加载 TAPIR 并检查 GPU 实时性能",
                    flush=True,
                )
            (
                preloaded_tapir_tracker,
                preload_fps,
                loaded_now,
            ) = tracking_worker().call(lambda: preload_tapir_tracker(
                model_path, tapir_config, preload_shape
            ))
            if loaded_now:
                print(
                    "【完成】TAPIR 已就绪：%s，%.2f FPS，耗时 %.2f s"
                    % (
                        preloaded_tapir_tracker.device_description,
                        preload_fps,
                        time.monotonic() - preload_started,
                    ),
                    flush=True,
                )
            else:
                print(
                    "【信息】复用已预加载 TAPIR：%s，%.2f FPS"
                    % (
                        preloaded_tapir_tracker.device_description,
                        preload_fps,
                    ),
                    flush=True,
                )
        emit_stage("连接机械臂")
        hardware.connect()
        if side_camera is not None:
            _prewarm_side_camera(side_camera, best_effort=bool(arguments.fake))
        emit_stage("机械臂初始化")
        hardware.prepare_gripper(
            int(arm_config["speed_percent"]),
            payload_level=str(arm_config.get("payload", "half")),
            reset_controller=bool(arm_config.get("startup_reset", False)),
        )
        print("【完成】机械臂与夹爪初始化通过。", flush=True)
        survey_config = config["survey_seed"]
        observation_width = None
        if not arguments.observation_only:
            print(
                "Verifying fully-open gripper before arm motion...",
                flush=True,
            )
            observation_width = hardware.move_gripper(
                float(gripper_config["open_m"]),
                float(gripper_config["force_n"]),
                float(gripper_config["open_tolerance_m"]),
            )
        configured_observation_width = survey_config.get("gripper_width_m")
        if configured_observation_width is not None:
            if not 0.0 <= float(configured_observation_width) <= float(
                gripper_config["open_m"]
            ):
                raise RuntimeError(
                    "survey_seed.gripper_width_m must be between 0 and "
                    f"{float(gripper_config['open_m']):.3f} m"
                )
            print(
                "Setting saved observation gripper width: %.1f mm"
                % (float(configured_observation_width) * 1000.0),
                flush=True,
            )
            observation_width = hardware.move_gripper(
                float(configured_observation_width),
                float(gripper_config["force_n"]),
                float(grasp_config["approach_gripper_tolerance_m"]),
            )
        survey_joints = np.asarray(
            survey_config["joint_rad"], dtype=np.float64
        )
        normal_speed = int(arm_config["speed_percent"])
        observation_speed = int(
            arguments.observation_speed_percent
            if arguments.observation_speed_percent is not None
            else normal_speed
        )
        print(
            "Moving to the all-rack D435 observation pose at "
            f"{observation_speed}% speed...",
            flush=True,
        )
        emit_stage("前往观察位")
        if observation_speed != normal_speed:
            hardware.robot.set_speed_percent(observation_speed)
        try:
            hardware.move_to_joint_target(
                survey_joints,
                float(arm_config["joint_tolerance_rad"]),
                float(arm_config["joint_timeout_s"]),
                label="observation pose",
            )
        finally:
            if observation_speed != normal_speed:
                hardware.robot.set_speed_percent(normal_speed)
        print(
            "【完成】已到达全架观察位（速度 %d%%）。" % observation_speed,
            flush=True,
        )
        recovery_state["phase"] = "observation"
        recovery_state["observation_joint_rad"] = (
            np.asarray(hardware.snapshot().joint_rad, dtype=np.float64).tolist()
        )
        _write_recovery_state(run_directory, recovery_state)
        camera.start()
        motion_preview_interval_s = max(
            0.05,
            float(grasp_config.get("live_preview_interval_s", 0.10)),
        )
        emit_stage("识别抓取目标")
        if observation_width is not None:
            print(
                "Observation gripper width ready: "
                f"feedback={observation_width:.6f} m",
                flush=True,
            )
        elif arguments.observation_only:
            status = hardware.gripper.get_gripper_status()
            observation_width = (
                float(status.msg.value) if status is not None else float("nan")
            )
            print(
                "Observation-only mode: leaving gripper unchanged "
                f"(feedback={observation_width:.6f} m)",
                flush=True,
            )
        else:
            print(
                "Observation gripper already verified open: "
                f"feedback={observation_width:.6f} m",
                flush=True,
            )
        observation_detector_config = _observation_detector_config(
            perception_config, hooks,
            target_box=None if arguments.observation_only else int(arguments.box),
        )
        frame, scene = _capture_observation_scene(
            camera,
            WristSceneDetector(observation_detector_config),
            int(camera_config["median_frames"]),
            int(
                observation_detector_config.get(
                    "observation_detection_attempts", 5
                )
            ),
            diagnostic_directory=run_directory,
            requested_box=int(arguments.box),
            requested_slot=str(arguments.slot),
            requested_slot_expected_occupied=True,
        )
        scene = _recover_requested_observation_slot(
            frame,
            scene,
            int(arguments.box),
            str(arguments.slot),
            observation_detector_config,
            follow_config,
            diagnostic_directory=run_directory,
        )
        emit_stage("观察检测完成")
        observed_occupancy = {
            f"{int(box_id):02d}": {
                name: bool(slot.occupied)
                for name, slot in grid.slots.items()
            }
            for box_id, grid in scene.grids.items()
        }
        task_target_consensus = bool(
            not arguments.observation_only
            and perception_config.get("_target_observation_consensus", False)
        )
        if hooks is not None and not task_target_consensus:
            hooks.on_inventory_observation(observed_occupancy)
        emit_preview(
            draw_scene_occupancy_overlay(frame.color, scene)
        )
        if arguments.observation_only:
            result.update(
                {
                    "outcome": "PASS",
                    "observed_occupancy": observed_occupancy,
                }
            )
            print(f"Observation inventory scan PASS: {run_directory}", flush=True)
            print("【完成】全架观察与100孔中心检测通过。", flush=True)
            return 0
        selected_grid = scene.grids[arguments.box]
        selected = selected_grid.slots[arguments.slot]
        if not selected.occupied:
            raise RuntimeError(
                f"requested tube {arguments.box}:{arguments.slot} is not occupied"
            )
        inventory_state.record(
            "SOURCE_VERIFIED", "source-occupied-in-current-observation",
            {"center_px": list(selected.tube_center)},
        )
        target_center = np.asarray(selected.tube_center, dtype=np.float64)
        rack_centers = {
            name: np.asarray(slot.grid_center, dtype=np.float64)
            for name, slot in selected_grid.slots.items()
        }
        rack_centers[arguments.slot] = target_center.copy()
        observation_pitch = semantic_slot_pitch_px(
            rack_centers,
            arguments.slot,
        )
        observation_radius = 0.36 * observation_pitch
        # The full scene detector has already assigned this physical tube to
        # the requested semantic slot and refined its centre.  A second,
        # unconstrained Hough search here used to scan neighbouring red rims,
        # occasionally retain several candidates, and add a noticeable wait
        # before the target was locked.  Keep the scene result as the single
        # source of truth; enable the legacy local refinement only when
        # explicitly requested for calibration diagnostics.
        if bool(perception_config.get("observation_slot_refinement_enabled", False)):
            try:
                opening = _detect_observation_slot_opening(
                    frame.color,
                    target_center,
                    observation_pitch,
                    perception_config,
                    follow_config,
                )
                observation_radius = float(
                    opening.radius_px
                    if opening.radius_px is not None
                    else observation_radius
                )
            except RuntimeError as error:
                print(
                    "【警告】目标孔局部细化失败，保留全架语义网格中心；"
                    f"详细原因见完整日志：{error}",
                    flush=True,
                )
        rack_centers[arguments.slot] = target_center.copy()
        cv2.imwrite(
            str(run_directory / "observation_target_raw.png"),
            frame.color,
        )
        cv2.imwrite(
            str(run_directory / "observation_target_overlay.png"),
            _draw_identity_overlay(
                frame.color,
                target_center,
                f"LOCKED TARGET {arguments.box}:{arguments.slot}",
                radius_px=observation_radius,
            ),
        )
        _show_identity_preview(
            arguments.show,
            frame.color,
            target_center,
            f"LOCKED TARGET {arguments.box}:{arguments.slot}",
            radius_px=observation_radius,
        )
        print(
            "【完成】观察位已锁定目标 %d:%s：中心 [%.2f, %.2f] px，"
            "置信度 %.3f"
            % (
                arguments.box,
                arguments.slot,
                target_center[0],
                target_center[1],
                selected.local_score,
            ),
            flush=True,
        )
        observation_target = target_center.copy()
        ik_seed_name, ik_seed = nearest_corner_joint_target(
            box_teaching, arguments.slot
        )
        taught_joint_seed = _teach_joint_seed(
            config, arguments.box, arguments.slot
        )
        if taught_joint_seed is not None:
            ik_seed_name = (
                "teach-by-showing reference "
                f"{arguments.box}:{arguments.slot}"
            )
            ik_seed = taught_joint_seed
        high_joint_target = solve_inverse_kinematics(
            high_tcp,
            ik_seed,
            hardware.robot.fk,
            arm_config["joint_limits_rad"],
            characteristic_length_m=float(
                teaching_config["jacobian_characteristic_length_m"]
            ),
            position_tolerance_m=float(
                grasp_config["ik_position_tolerance_m"]
            ),
            orientation_tolerance_rad=float(
                grasp_config["ik_orientation_tolerance_rad"]
            ),
        )
        solved_condition = hardware.kinematic_condition(
            high_joint_target,
            float(teaching_config["jacobian_characteristic_length_m"]),
        )
        if solved_condition > float(teaching_config["jacobian_condition_max"]):
            raise RuntimeError(
                f"theoretical {arguments.slot} IK is near singular: "
                f"condition={solved_condition:.3f}"
            )
        print(
            "Theoretical %s IK solved from %s as a calculation seed only; "
            "commanding %s directly with move_j: %s"
            % (
                arguments.slot,
                ik_seed_name,
                arguments.slot,
                np.round(high_joint_target, 5).tolist(),
            ),
            flush=True,
        )
        tracker_class = (
            _TapirIdentityTracker
            if tracking_method == "tapir"
            else _LiveIdentityTracker
        )
        print(
            "Long-distance target tracking backend: %s"
            % (
                "causal BootsTAPIR (calibration-free)"
                if tracking_method == "tapir"
                else "legacy rack-plane + LK optical flow"
            ),
            flush=True,
        )
        tracker_kwargs = {}
        if tracking_method == "tapir":
            tracker_kwargs["checkpoint_path"] = arguments.tracking_model_path
            tracker_kwargs["preloaded_tracker"] = preloaded_tapir_tracker
            tracker_kwargs["worker"] = tracking_worker()

        def create_identity_tracker():
            return tracker_class(
                camera,
                frame,
                target_center,
                arguments.slot,
                follow_config,
                perception_config,
                arguments.show,
                f"{arguments.box}:{arguments.slot}",
                rack_centers=rack_centers,
                rack_quadrilateral=selected_grid.quadrilateral,
                initial_radius_px=observation_radius,
                **tracker_kwargs,
            )

        live_tracker = (
            tracking_worker().call(create_identity_tracker)
            if tracking_method == "tapir" else create_identity_tracker()
        )
        live_speed = int(
            arguments.grasp_travel_speed_percent
            if arguments.grasp_travel_speed_percent is not None
            else grasp_config["live_motion_speed_percent"]
        )
        normal_speed = int(arm_config["speed_percent"])
        print(
            "【参数】观察位至抓取高位速度：%d%%" % live_speed,
            flush=True,
        )
        hardware.robot.set_speed_percent(live_speed)
        time.sleep(0.2)
        try:
            emit_stage("连续前往抓取高位")
            def show_tracking(result):
                if arguments.show:
                    _show_identity_preview(
                        True, result.frame.color, np.asarray(result.center),
                        f"TAPIR LOCK {arguments.box}:{arguments.slot}",
                        radius_px=result.radius_px,
                        frame_timestamp=result.frame.timestamp,
                        source_frame_number=getattr(
                            result.frame, "source_frame_number", None
                        ),
                    )

            def move_high(progress_callback, timeout_s):
                return hardware.move_to_joint_target(
                    high_joint_target,
                    float(arm_config["joint_tolerance_rad"]),
                    timeout_s,
                    label=(
                        f"direct theoretical {arguments.slot} joint target "
                        f"{arguments.box}:{arguments.slot}"
                    ),
                    progress_callback=progress_callback,
                    progress_interval_s=float(
                        grasp_config["live_preview_interval_s"]
                    ),
                    abort_on_progress_error=True,
                )

            timeout_s = float(grasp_config["direct_high_timeout_s"])
            if tracking_method == "tapir":
                _move_with_motion_tracking(
                    hardware, live_tracker, move_high, timeout_s, show_tracking,
                )
            else:
                move_high(live_tracker.update, timeout_s)
        finally:
            hardware.robot.set_speed_percent(normal_speed)
            time.sleep(0.2)
        live_tracker.raise_if_failed()
        live_tracker.update()
        live_tracker.raise_if_failed()
        live_tracker.validate_motion_identity()
        frame = live_tracker.frame
        cv2.imwrite(str(run_directory / "theoretical_high_raw.png"), frame.color)
        # The target identity is already locked at the all-rack observation
        # pose and propagated by the rack-plane tracker during motion. Do not
        # re-select or re-register a tube at high; that can fail on a cropped
        # view and is unnecessary when the live target stayed visible.
        target_center = live_tracker.target_center.copy()
        high_actual = hardware.snapshot().tcp_pose
        high_position_error = float(
            np.linalg.norm(high_actual[:3] - high_tcp[:3])
        )
        high_orientation_error = rotation_error_rad(
            high_actual[3:], high_tcp[3:]
        )
        if (
            high_position_error
            > float(grasp_config["ik_execution_position_tolerance_m"])
            or high_orientation_error
            > float(grasp_config["ik_execution_orientation_tolerance_rad"])
        ):
            raise RuntimeError(
                f"direct {arguments.slot} joint execution missed theoretical TCP: "
                f"position_error_m={high_position_error:.6f} "
                f"orientation_error_rad={high_orientation_error:.6f}"
            )
        emit_stage("高位统一复核与特征刷新")
        hardware.wait_for_tcp_still()
        # V1 keeps a three-frame camera flush after the high-pose motion. V2
        # may shorten this bounded warmup because its synchronized view is
        # already running continuously; zero is allowed for offline replay.
        high_view_warmup_frames = int(
            follow_config.get("_v2_high_view_warmup_frames", 3)
        )
        if not 0 <= high_view_warmup_frames <= 5:
            raise RuntimeError(
                "high-view warmup frame count must be in 0..5"
            )
        if high_view_warmup_frames:
            camera.capture_sequence(high_view_warmup_frames)
        (
            frame,
            high_gripper_center,
            target_center,
            high_view_summary,
        ) = _prepare_high_view_target(
            camera,
            live_tracker,
            grasp_config,
            perception_config,
            follow_config,
            run_directory,
        )
        result["high_view_verification"] = high_view_summary
        target_center = live_tracker.target_center.copy()
        cv2.imwrite(str(run_directory / "theoretical_high_raw.png"), frame.color)
        print(
            "【完成】高位独立管口复核：%d/%d 帧一致，夹指间距 %.1f px，"
            "目标与管口偏差 %.2f/%.2f px；同槽位复核已完成。"
            % (
                high_view_summary["inliers"],
                high_view_summary["frames"],
                high_view_summary["jaw_gap_median_px"],
                high_view_summary["target_opening_separation_px"],
                high_view_summary["target_opening_limit_px"],
            ),
            flush=True,
        )
        high_theoretical_error = float(
            np.linalg.norm(target_center - high_gripper_center)
        )
        print(
            "Theoretical high %s association: target=[%.2f, %.2f] px, "
            "gripper=[%.2f, %.2f] px, error=%.2f px, tracked_frames=%d"
            % (
                arguments.slot,
                target_center[0],
                target_center[1],
                high_gripper_center[0],
                high_gripper_center[1],
                high_theoretical_error,
                live_tracker.updates,
            ),
            flush=True,
        )
        high_snapshot = hardware.snapshot()
        recovery_state["phase"] = "grasp_high"
        recovery_state["grasp_high_joint_rad"] = (
            np.asarray(high_snapshot.joint_rad, dtype=np.float64).tolist()
        )
        recovery_state["grasp_high_tcp_pose"] = np.asarray(
            high_actual, dtype=np.float64
        ).tolist()
        _write_recovery_state(run_directory, recovery_state)
        condition = hardware.kinematic_condition(
            high_snapshot.joint_rad,
            float(teaching_config["jacobian_characteristic_length_m"]),
        )
        if condition > float(teaching_config["jacobian_condition_max"]):
            raise RuntimeError(
                f"theoretical high pose is near singular: condition={condition:.3f}"
            )
        cv2.imwrite(
            str(run_directory / "theoretical_high_overlay.png"),
            _draw_local_overlay(
                frame.color,
                target_center,
                high_gripper_center,
                f"THEORETICAL HIGH {arguments.box}:{arguments.slot}",
            ),
        )
        _validate_high_target_association(
            target_center,
            high_gripper_center,
            live_tracker.target_pitch_px,
            follow_config,
        )
        print(
            "【完成】抓取高位到达并通过目标关联：误差 %.2f px，跟踪 %d 帧。"
            % (high_theoretical_error, live_tracker.updates),
            flush=True,
        )
        if arguments.high_only:
            result.update(
                {
                    "outcome": "PASS",
                    "observation_target_px": observation_target.tolist(),
                    "theoretical_high_target_px": target_center.tolist(),
                    "high_gripper_center_px": high_gripper_center.tolist(),
                    "high_theoretical_error_px": high_theoretical_error,
                    "high_joint_target_rad": high_joint_target.tolist(),
                    "ik_seed_calculation_only": ik_seed_name,
                    "high_tcp_position_error_m": high_position_error,
                    "high_tcp_orientation_error_rad": high_orientation_error,
                    "identity_track_updates": live_tracker.updates,
                    "live_motion_speed_percent": live_speed,
                    "high_tcp_pose": high_actual.tolist(),
                    "kinematic_condition": condition,
                }
            )
            _show_local_preview(
                arguments.show,
                frame.color,
                target_center,
                high_gripper_center,
                f"THEORETICAL HIGH PASS {arguments.box}:{arguments.slot}",
                block=True,
            )
            print(f"Direct theoretical high PASS: {run_directory}", flush=True)
            print("【完成】已到达理论高位，目标关联及特征刷新通过。", flush=True)
            return 0

        if arguments.high_descend_only_mm is not None:
            descend_m = float(arguments.high_descend_only_mm) / 1000.0
            if descend_m <= 0.0 or descend_m > 0.070:
                raise RuntimeError(
                    "--high-descend-only-mm must be between 0 and 70 mm"
                )
            descend_tcp = high_actual.copy()
            descend_tcp[2] -= descend_m
            descend_tcp[3:] = locked_rpy
            print(
                "Descending %.1f mm from the theoretical high pose without "
                "re-alignment or gripping..." % (descend_m * 1000.0),
                flush=True,
            )
            frame, target_center, descend_actual = _follow_tracked_target(
                hardware,
                camera,
                frame,
                target_center,
                descend_tcp,
                arm_config,
                follow_config,
                "tracked vertical descent",
                linear=True,
                show_preview=arguments.show,
                identity_tracker=live_tracker,
            )
            descent_gripper = _gripper_center_detection(
                frame.color, grasp_config
            )
            descent_error = float(np.linalg.norm(target_center - descent_gripper))
            cv2.imwrite(
                str(run_directory / "high_descend_overlay.png"),
                _draw_local_overlay(
                    frame.color,
                    target_center,
                    descent_gripper,
                    "HIGH DESCEND ONLY %s:%s" % (arguments.box, arguments.slot),
                ),
            )
            result.update(
                {
                    "outcome": "PASS",
                    "mode": "observe-lock-direct-theory-high-descend-only",
                    "theoretical_high_target_px": target_center.tolist(),
                    "high_gripper_center_px": high_gripper_center.tolist(),
                    "high_theoretical_error_px": high_theoretical_error,
                    "descend_gripper_center_px": descent_gripper.tolist(),
                    "descend_target_error_px": descent_error,
                    "descend_m": descend_m,
                    "descend_tcp_pose": descend_actual.tolist(),
                    "identity_track_updates": live_tracker.updates,
                }
            )
            _show_local_preview(
                arguments.show,
                frame.color,
                target_center,
                descent_gripper,
                "HIGH DESCEND ONLY PASS",
                block=True,
            )
            print(f"High descend-only PASS: {run_directory}", flush=True)
            print("【完成】高位下降测试通过。", flush=True)
            return 0

        if arguments.descend_servo_only_mm is not None:
            descend_m = float(arguments.descend_servo_only_mm) / 1000.0
            if descend_m <= 0.0 or descend_m > 0.070:
                raise RuntimeError(
                    "--descend-servo-only-mm must be between 0 and 70 mm"
                )
            descend_tcp = high_actual.copy()
            descend_tcp[2] -= descend_m
            descend_tcp[3:] = locked_rpy
            if arguments.servo_z is not None:
                descend_m = float(high_actual[2] - float(arguments.servo_z))
                if not 0.0 < descend_m <= 0.070:
                    raise RuntimeError(
                        "--servo-z must place descend-servo-only height "
                        "within 0..70 mm below the high pose"
                    )
                descend_tcp[2] = float(arguments.servo_z)
                print(
                    "Using explicit servo Z=%.6f m (effective descent %.1f mm)"
                    % (descend_tcp[2], descend_m * 1000.0),
                    flush=True,
                )
            print(
                "Descending %.1f mm with the gripper at %.1f mm "
                "and starting local D435 visual servo..."
                % (descend_m * 1000.0, servo_gripper_width_m * 1000.0),
                flush=True,
            )
            approach_width = hardware.move_gripper(
                servo_gripper_width_m,
                float(gripper_config["force_n"]),
                float(grasp_config["approach_gripper_tolerance_m"]),
            )
            emit_stage("连续下降至低位视觉伺服高度")
            frame, target_center, descend_actual = _follow_tracked_target(
                hardware,
                camera,
                frame,
                target_center,
                descend_tcp,
                arm_config,
                follow_config,
                "tracked servo-height descent",
                linear=True,
                show_preview=arguments.show,
                identity_tracker=live_tracker,
            )
            servo_reference = descend_actual.copy()
            servo_reference[3:] = locked_rpy
            approach_config = dict(grasp_config["local_servo"])
            approach_config.update(dict(grasp_config["approach_servo"]))
            _apply_v2_low_view_overrides(approach_config, grasp_config)
            approach_config.update(
                {
                    "tube_hue_ranges": perception_config["tube_hue_ranges"],
                    "tube_min_saturation": perception_config[
                        "tube_min_saturation"
                    ],
                    "tube_hough_param1": perception_config[
                        "tube_hough_param1"
                    ],
                    "tube_hough_param2": perception_config[
                        "tube_hough_param2"
                    ],
                }
            )
            approach_config["runtime_camera_serial"] = str(camera_config["serial"])
            approach_config["runtime_gripper_width_m"] = servo_gripper_width_m
            _apply_servo_cli_overrides(approach_config, arguments)
            identity_config = dict(approach_config)
            _configure_precise_low_view(
                identity_config,
                live_tracker.target_pitch_px,
            )
            servo_setpoint = _teach_image_setpoint(
                config, arguments.box, arguments.slot
            )
            reacquisition_center, reanchored, tracking_discrepancy = (
                _low_view_reacquisition_reference(
                    target_center,
                    servo_setpoint,
                    identity_config,
                )
            )
            if reanchored:
                print(
                    "Low-view image track disagrees with the taught pose by "
                    "%.2f px; rejecting the drifted rack-plane target and "
                    "reacquiring %s around its taught setpoint"
                    % (tracking_discrepancy, arguments.slot),
                    flush=True,
                )
                print(
                    "【信息】低位跟踪与示教点相差 %.2f px，已在当前画面内"
                    "重新确认同一目标。" % tracking_discrepancy,
                    flush=True,
                )
            raw_pitch = float(identity_config["low_view_raw_pitch_px"])
            used_pitch = float(identity_config["low_view_used_pitch_px"])
            if not np.isclose(raw_pitch, used_pitch):
                print(
                    "Low-view pitch safety clamp: tracked=%.2f px used=%.2f px"
                    % (raw_pitch, used_pitch),
                    flush=True,
                )
            low_grid_registration = False
            print(
                "Low-view opening reacquisition around %s %s center; "
                "search=%d px identity_radius=%.1f px opening_radius=%d..%d px"
                % (
                    "taught" if reanchored else "tracked",
                    arguments.slot,
                    identity_config["acquisition_radius_px"],
                    identity_config["precise_identity_radius_px"],
                    identity_config["tube_min_radius_px"],
                    identity_config["tube_max_radius_px"],
                ),
                flush=True,
            )
            initial_identity_config = dict(identity_config)
            initial_identity_config["closed_loop_allow_identity_hold"] = False
            initial_identity_config["closed_loop_allow_fusion_fallback"] = bool(
                identity_config.get(
                    "initial_closed_loop_allow_fusion_fallback",
                    True,
                )
            )
            initial_identity_config[
                "closed_loop_full_consensus_reanchor"
            ] = bool(
                identity_config.get("initial_full_consensus_reanchor", True)
            )
            frame, identity, raw_correction = _redetect_local_after_motion(
                hardware,
                camera,
                reacquisition_center,
                initial_identity_config,
            )
            target_center = np.asarray(identity.center, dtype=np.float64)
            detector_family = (
                "ellipse"
                if identity.ellipse_axes_px is not None
                else "fusion"
            )
            identity_config["closed_loop_required_method_family"] = (
                detector_family
            )
            identity_config["closed_loop_ellipse_primary"] = bool(
                detector_family == "ellipse"
            )
            print(
                "Low-view detector family locked for this servo run: %s"
                % detector_family,
                flush=True,
            )
            print(
                "【完成】低位目标重新确认：中心 [%.2f, %.2f] px，"
                "检测器 %s，原始修正 %.2f px。"
                % (
                    target_center[0],
                    target_center[1],
                    detector_family,
                    raw_correction,
                ),
                flush=True,
            )
            print(
                "Low-view %s: center="
                "[%.2f, %.2f] px axes=%s angle=%s confidence=%.3f "
                "support=%s coverage=%s raw_correction=%.2f px frames=%d"
                % (
                    _low_view_detection_label(identity),
                    target_center[0],
                    target_center[1],
                    (
                        "none"
                        if identity.ellipse_axes_px is None
                        else "[%.1f, %.1f]px" % identity.ellipse_axes_px
                    ),
                    (
                        "none"
                        if identity.ellipse_angle_deg is None
                        else "%.1fdeg" % identity.ellipse_angle_deg
                    ),
                    identity.confidence,
                    (
                        "none"
                        if identity.inlier_fraction is None
                        else "%.2f" % identity.inlier_fraction
                    ),
                    (
                        "none"
                        if identity.arc_coverage_deg is None
                        else "%.1fdeg" % identity.arc_coverage_deg
                    ),
                    raw_correction,
                    int(identity_config.get("closed_loop_detection_frames", 5)),
                ),
                flush=True,
            )
            if servo_setpoint is not None:
                print(
                    "Using shared teach-by-showing D435 setpoint="
                    "[%.2f, %.2f] px (reference slot %s)"
                    % (
                        servo_setpoint[0],
                        servo_setpoint[1],
                        _teach_reference_slot(config, arguments.box),
                    ),
                    flush=True,
                )
            initial_gripper_config = dict(grasp_config)
            initial_gripper_config.update(identity_config)
            frame, gripper_center = _lock_low_view_gripper_center(
                camera,
                frame,
                initial_gripper_config,
                high_gripper_center,
            )
            initial_error = float(
                np.linalg.norm(
                    target_center - servo_setpoint
                    if servo_setpoint is not None
                    else gripper_center - target_center
                )
            )
            cv2.imwrite(
                str(run_directory / "descend_servo_local_raw.png"),
                frame.color,
            )
            cv2.imwrite(
                str(run_directory / "descend_servo_local_overlay.png"),
                _draw_local_overlay(
                    frame.color,
                    target_center,
                    gripper_center,
                    "SERVO HEIGHT %s:%s"
                    % (arguments.box, arguments.slot),
                    setpoint=servo_setpoint,
                    ellipse=identity,
                ),
            )
            print(
                "【信息】低位伺服初始化：试管 [%.2f, %.2f] px，夹爪 "
                "[%.2f, %.2f] px，误差 %.2f px，夹爪宽度 %.1f mm"
                % (
                    target_center[0],
                    target_center[1],
                    gripper_center[0],
                    gripper_center[1],
                    initial_error,
                    approach_width * 1000.0,
                ),
                flush=True,
            )
            _show_local_preview(
                arguments.show,
                frame.color,
                target_center,
                gripper_center,
                "SERVO HEIGHT INITIAL",
                setpoint=servo_setpoint,
                ellipse=identity,
            )
            (
                frame,
                target_center,
                gripper_center,
                final_error,
                jacobian,
                final_ellipse,
            ) = _align_locally_at_configured_speed(
                hardware,
                camera,
                frame,
                target_center,
                gripper_center,
                servo_reference,
                run_directory / "descend_servo_trace.csv",
                arm_config=arm_config,
                local_config=identity_config,
                force_probes=True,
                stage_name="servo height",
                stable_redetect=True,
                show_preview=arguments.show,
                grasp_config=grasp_config,
                image_setpoint=servo_setpoint,
                initial_detection=identity,
            )
            aligned_tcp = hardware.snapshot().tcp_pose
            cv2.imwrite(
                str(run_directory / "descend_servo_aligned_overlay.png"),
                _draw_local_overlay(
                    frame.color,
                    target_center,
                    gripper_center,
                    "SERVO HEIGHT ALIGNED %s:%s"
                    % (arguments.box, arguments.slot),
                    setpoint=servo_setpoint,
                    ellipse=final_ellipse,
                ),
            )
            result.update(
                {
                    "outcome": "PASS",
                    "mode": "observe-lock-high-descend-local-servo-only",
                    "descend_m": descend_m,
                    "descend_tcp_pose": descend_actual.tolist(),
                    "approach_gripper_width_m": approach_width,
                    "servo_initial_error_px": initial_error,
                    "servo_final_error_px": final_error,
                    "servo_aligned_tcp_pose": aligned_tcp.tolist(),
                    "identity_track_updates": live_tracker.updates,
                    "jacobian_condition": jacobian.condition_number,
                    "low_grid_registration": low_grid_registration,
                    "teach_by_showing_setpoint_px": (
                        None if servo_setpoint is None else servo_setpoint.tolist()
                    ),
                }
            )
            _show_local_preview(
                arguments.show,
                frame.color,
                target_center,
                gripper_center,
                "SERVO HEIGHT PASS",
                block=True,
                setpoint=servo_setpoint,
            )
            print(f"Descend + local servo PASS: {run_directory}", flush=True)
            print("【完成】下降与低位视觉伺服测试通过。", flush=True)
            return 0

        servo_z = (
            float(arguments.servo_z)
            if arguments.servo_z is not None
            else _teach_servo_z(config, arguments.box)
        )
        approach_target = approach_tcp.copy()
        if servo_z is not None:
            approach_target[2] = servo_z
            print(
                "Using teach-by-showing servo Z=%.6f m for the low servo pose"
                % servo_z,
                flush=True,
            )
        emit_stage(
            "下降前张开夹爪至 %.1f mm" % (servo_gripper_width_m * 1000.0)
        )
        approach_width = hardware.move_gripper(
            servo_gripper_width_m,
            float(gripper_config["force_n"]),
            float(grasp_config["approach_gripper_tolerance_m"]),
        )
        emit_stage("连续下降至低位视觉伺服高度")
        frame, target_center, approach_actual = _follow_tracked_target(
            hardware,
            camera,
            frame,
            target_center,
            approach_target,
            arm_config,
            follow_config,
            "tracked approach",
            linear=True,
            show_preview=arguments.show,
            identity_tracker=live_tracker,
        )
        print(
            "【完成】已到达低位伺服高度：指令 %.6f m，反馈 %.6f m，"
            "误差 %+.3f mm"
            % (
                approach_target[2],
                approach_actual[2],
                1000.0 * (approach_actual[2] - approach_target[2]),
            ),
            flush=True,
        )
        z_residual_m = float(approach_actual[2] - approach_target[2])
        continuous_z_tolerance_m = float(
            follow_config.get(
                "continuous_descent_z_tolerance_m",
                follow_config.get("motion_position_tolerance_m", 0.0016),
            )
        )
        if not 0.0 < continuous_z_tolerance_m <= 0.005:
            raise RuntimeError(
                "target_follow continuous_descent_z_tolerance_m must be "
                "in (0, 0.005]"
            )
        if abs(z_residual_m) > continuous_z_tolerance_m:
            # Do not issue several small Z correction commands here. Those
            # stop/restart moves caused the observed shake between coarse and
            # servo height. Fail closed and let the operator inspect the one
            # continuous descent instead.
            raise RuntimeError(
                "one-shot continuous approach missed visual-servo height: "
                "error=%+.3f mm tolerance=%.3f mm; no corrective Z motion "
                "was commanded"
                % (
                    1000.0 * z_residual_m,
                    1000.0 * continuous_z_tolerance_m,
                )
            )
        approach_reference = approach_actual.copy()
        approach_reference[3:] = locked_rpy
        approach_config = dict(grasp_config["local_servo"])
        approach_config.update(dict(grasp_config["approach_servo"]))
        _apply_v2_low_view_overrides(approach_config, grasp_config)
        approach_config.update(
            {
                "tube_hue_ranges": perception_config["tube_hue_ranges"],
                "tube_min_saturation": perception_config["tube_min_saturation"],
                "tube_hough_param1": perception_config["tube_hough_param1"],
                "tube_hough_param2": perception_config["tube_hough_param2"],
            }
        )
        approach_config["runtime_camera_serial"] = str(camera_config["serial"])
        approach_config["runtime_gripper_width_m"] = servo_gripper_width_m
        _apply_servo_cli_overrides(approach_config, arguments)
        identity_config = dict(approach_config)
        _configure_precise_low_view(
            identity_config,
            live_tracker.target_pitch_px,
        )
        servo_setpoint = _teach_image_setpoint(
            config, arguments.box, arguments.slot
        )
        reacquisition_center, reanchored, tracking_discrepancy = (
            _low_view_reacquisition_reference(
                target_center,
                servo_setpoint,
                identity_config,
            )
        )
        if reanchored:
            print(
                "Low-view image track disagrees with the taught pose by "
                "%.2f px; rejecting the drifted rack-plane target and "
                "reacquiring %s around its taught setpoint"
                % (tracking_discrepancy, arguments.slot),
                flush=True,
            )
            print(
                "【信息】低位跟踪与示教点相差 %.2f px，已在当前画面内"
                "重新确认同一目标。" % tracking_discrepancy,
                flush=True,
            )
        raw_pitch = float(identity_config["low_view_raw_pitch_px"])
        used_pitch = float(identity_config["low_view_used_pitch_px"])
        if not np.isclose(raw_pitch, used_pitch):
            print(
                "Low-view pitch safety clamp: tracked=%.2f px used=%.2f px"
                % (raw_pitch, used_pitch),
                flush=True,
            )
        print(
            "Low-view opening reacquisition around %s %s center; search=%d px "
            "identity_radius=%.1f px opening_radius=%d..%d px"
            % (
                "taught" if reanchored else "tracked",
                arguments.slot,
                identity_config["acquisition_radius_px"],
                identity_config["precise_identity_radius_px"],
                identity_config["tube_min_radius_px"],
                identity_config["tube_max_radius_px"],
            ),
            flush=True,
        )
        initial_identity_config = dict(identity_config)
        initial_identity_config["closed_loop_allow_identity_hold"] = False
        initial_identity_config["closed_loop_allow_fusion_fallback"] = bool(
            identity_config.get(
                "initial_closed_loop_allow_fusion_fallback",
                True,
            )
        )
        initial_identity_config[
            "closed_loop_full_consensus_reanchor"
        ] = bool(
            identity_config.get("initial_full_consensus_reanchor", True)
        )
        frame, identity, raw_correction = _redetect_local_after_motion(
            hardware,
            camera,
            reacquisition_center,
            initial_identity_config,
        )
        target_center = np.asarray(identity.center, dtype=np.float64)
        detector_family = (
            "ellipse" if identity.ellipse_axes_px is not None else "fusion"
        )
        identity_config["closed_loop_required_method_family"] = detector_family
        identity_config["closed_loop_ellipse_primary"] = bool(
            detector_family == "ellipse"
        )
        print(
            "Low-view detector family locked for this servo run: %s"
            % detector_family,
            flush=True,
        )
        print(
            "【完成】低位目标重新确认：中心 [%.2f, %.2f] px，"
            "检测器 %s，原始修正 %.2f px。"
            % (
                target_center[0],
                target_center[1],
                detector_family,
                raw_correction,
            ),
            flush=True,
        )
        print(
            "Low-view %s: center="
            "[%.2f, %.2f] px axes=%s angle=%s confidence=%.3f "
            "support=%s coverage=%s raw_correction=%.2f px frames=%d"
            % (
                _low_view_detection_label(identity),
                target_center[0],
                target_center[1],
                (
                    "none"
                    if identity.ellipse_axes_px is None
                    else "[%.1f, %.1f]px" % identity.ellipse_axes_px
                ),
                (
                    "none"
                    if identity.ellipse_angle_deg is None
                    else "%.1fdeg" % identity.ellipse_angle_deg
                ),
                identity.confidence,
                (
                    "none"
                    if identity.inlier_fraction is None
                    else "%.2f" % identity.inlier_fraction
                ),
                (
                    "none"
                    if identity.arc_coverage_deg is None
                    else "%.1fdeg" % identity.arc_coverage_deg
                ),
                raw_correction,
                int(identity_config.get("closed_loop_detection_frames", 5)),
            ),
            flush=True,
        )
        if servo_setpoint is not None:
            print(
                "Using shared teach-by-showing D435 setpoint="
                "[%.2f, %.2f] px (reference slot %s)"
                % (
                    servo_setpoint[0],
                    servo_setpoint[1],
                    _teach_reference_slot(config, arguments.box),
                ),
                flush=True,
            )
        emit_stage("低位 XY 对中")
        initial_gripper_config = dict(grasp_config)
        initial_gripper_config.update(identity_config)
        frame, gripper_center = _lock_low_view_gripper_center(
            camera,
            frame,
            initial_gripper_config,
            high_gripper_center,
        )
        initial_error = float(
            np.linalg.norm(
                target_center - servo_setpoint
                if servo_setpoint is not None
                else gripper_center - target_center
            )
        )
        cv2.imwrite(
            str(run_directory / "approach_local_raw.png"),
            frame.color,
        )
        cv2.imwrite(
            str(run_directory / "approach_local_overlay.png"),
            _draw_local_overlay(
                frame.color,
                target_center,
                gripper_center,
                f"LOCKED LOW {arguments.box}:{arguments.slot}",
                setpoint=servo_setpoint,
                ellipse=identity,
            ),
        )
        print(
            "【信息】低位伺服初始化：试管 [%.2f, %.2f] px，夹爪 "
            "[%.2f, %.2f] px，误差 %.2f px，夹爪宽度 %.1f mm"
            % (
                target_center[0],
                target_center[1],
                gripper_center[0],
                gripper_center[1],
                initial_error,
                approach_width * 1000.0,
            ),
            flush=True,
        )
        _show_local_preview(
            arguments.show,
            frame.color,
            target_center,
            gripper_center,
            f"LOCKED LOW {arguments.box}:{arguments.slot}",
            setpoint=servo_setpoint,
            ellipse=identity,
        )
        (
            frame,
            target_center,
            gripper_center,
            final_error,
            jacobian,
            final_ellipse,
        ) = _align_locally_at_configured_speed(
            hardware,
            camera,
            frame,
            target_center,
            gripper_center,
            approach_reference,
            run_directory / "approach_servo_trace.csv",
            arm_config=arm_config,
            local_config={**identity_config,
                "alignment_tolerance_px": max(
                    float(identity_config["alignment_tolerance_px"]),
                    float(identity_config.get("prealignment_tolerance_px", 10.0))),
                "alignment_stable_frames": 1,
            },
            force_probes=True,
            stage_name="locked low prealign",
            stable_redetect=True,
            show_preview=arguments.show,
            grasp_config=grasp_config,
            image_setpoint=servo_setpoint,
            initial_detection=identity,
        )
        aligned_tcp = hardware.snapshot().tcp_pose
        aligned_tcp[3:] = locked_rpy
        cv2.imwrite(
            str(run_directory / "approach_aligned_overlay.png"),
            _draw_local_overlay(
                frame.color,
                target_center,
                gripper_center,
                f"LOW PREALIGNED {arguments.box}:{arguments.slot}",
                setpoint=servo_setpoint,
                ellipse=final_ellipse,
            ),
        )
        emit_stage(
            "预对准完成，保持机械臂位置收至 %.1f mm 并停稳"
            % (final_servo_gripper_width_m * 1000.0)
        )
        (
            frame, final_ellipse, final_error, effort_baseline,
        ) = _narrow_and_verify_grasp_target(
            hardware, camera, target_center, gripper_center,
            final_servo_gripper_width_m,
            float(gripper_config["force_n"]),
            float(grasp_config["approach_gripper_tolerance_m"]),
            identity_config,
            image_setpoint=servo_setpoint,
            run_directory=run_directory,
            diagnostics=result,
            arm_config=arm_config,
            grasp_config=grasp_config,
            jacobian=jacobian,
            show_preview=arguments.show,
            baseline_force_n=grasp_force_n,
            baseline_options={
                "timeout_s": float(
                    grasp_config.get("grip_effort_baseline_timeout_s", 2.0)
                ),
                "required_samples": grasp_effort_baseline_samples,
                "effort_stability_n": grasp_effort_stability_n,
                "width_tolerance_m": float(
                    grasp_config["approach_gripper_tolerance_m"]
                ),
            },
        )
        target_center = np.asarray(final_ellipse.center, dtype=np.float64)
        # Final descent must retain the XY reached at the narrowed opening.
        aligned_tcp = hardware.snapshot().tcp_pose.copy()
        aligned_tcp[3:] = locked_rpy
        print(
            "【完成】最终精对准及收爪复核通过：对中误差 %.2f px。" % final_error,
            flush=True,
        )
        if arguments.approach_servo_only:
            result.update(
                {
                    "outcome": "PASS",
                    "approach_initial_error_px": initial_error,
                    "approach_final_error_px": final_error,
                    "locked_target_px": target_center.tolist(),
                    "dark_gripper_center_px": gripper_center.tolist(),
                    "high_tcp_pose": high_actual.tolist(),
                    "approach_tcp_pose": aligned_tcp.tolist(),
                    "kinematic_condition": condition,
                    "teach_by_showing_setpoint_px": (
                        None if servo_setpoint is None else servo_setpoint.tolist()
                    ),
                }
            )
            _show_local_preview(
                arguments.show,
                frame.color,
                target_center,
                gripper_center,
                f"LOCKED LOW PASS {arguments.box}:{arguments.slot}",
                block=True,
                setpoint=servo_setpoint,
            )
            print(f"Locked-target low servo PASS: {run_directory}", flush=True)
            print("【完成】低位视觉伺服对准通过。", flush=True)
            return 0

        effective_effort_delta_min_n = max(
            grasp_effort_delta_min_n,
            grasp_effort_noise_multiplier * effort_baseline.spread_n,
        )
        result.update(
            {
                "grasp_effort_baseline": effort_baseline.force_n,
                "grasp_effort_baseline_spread": effort_baseline.spread_n,
                "grasp_effort_delta_threshold": (
                    effective_effort_delta_min_n
                ),
            }
        )
        print(
            "【完成】空载 effort 基线：%.3f，稳健波动 %.3f；接触增量门限 %.3f。"
            % (
                effort_baseline.force_n,
                effort_baseline.spread_n,
                effective_effort_delta_min_n,
            ),
            flush=True,
        )
        emit_stage("下降 %.1f mm 并抓取" % (descent_m * 1000.0))
        recovery_state["phase"] = "grasp"
        recovery_state["grasp_attempt_started"] = True
        recovery_state["grasp_pre_descent_joint_rad"] = (
            np.asarray(hardware.snapshot().joint_rad, dtype=np.float64).tolist()
        )
        _write_recovery_state(run_directory, recovery_state)
        inventory_state.record(
            "UNKNOWN", "final-grasp-descent-started",
            {"source": f"{arguments.box}:{arguments.slot}"},
        )
        grasp_tcp = aligned_tcp.copy()
        if descent_m is None:
            raise RuntimeError(
                f"box {arguments.box} fixed grasp height is missing"
            )
        grasp_tcp[2] -= float(descent_m)
        grasp_tcp[3:] = locked_rpy
        descent_speed = int(speed_plan["final_grasp_percent"])
        normal_speed = int(arm_config["speed_percent"])
        print(
            "【参数】最终抓取下降：%.3f mm，速度 %d%%"
            % (descent_m * 1000.0, descent_speed),
            flush=True,
        )
        hardware.robot.set_speed_percent(descent_speed)
        time.sleep(0.1)
        try:
            hardware.move_to_tcp_target(
                grasp_tcp,
                float(arm_config["motion_position_tolerance_m"]),
                float(arm_config["motion_timeout_s"]),
                stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                orientation_tolerance_rad=float(
                    arm_config["motion_orientation_tolerance_rad"]
                ),
                completion_fraction=float(
                    arm_config["motion_completion_fraction"]
                ),
                label="final continuous vertical descent",
                linear=True,
                progress_callback=_motion_preview_callback(
                    camera, "GRASP FINAL DESCENT", arguments.show
                ),
                progress_interval_s=motion_preview_interval_s,
            )
        finally:
            hardware.robot.set_speed_percent(normal_speed)
            time.sleep(0.1)
        grasp_position_snapshot = hardware.snapshot()
        recovery_state["grasp_joint_rad"] = (
            np.asarray(grasp_position_snapshot.joint_rad, dtype=np.float64).tolist()
        )
        recovery_state["grasp_tcp_pose"] = np.asarray(
            grasp_position_snapshot.tcp_pose, dtype=np.float64
        ).tolist()
        if recovery_state.get("source_recovery_servo_z_m") is not None:
            source_recovery_tcp = np.asarray(grasp_position_snapshot.tcp_pose).copy()
            source_recovery_tcp[2] = float(
                recovery_state["source_recovery_servo_z_m"]
            )
            recovery_state["source_recovery_servo_tcp_pose"] = (
                source_recovery_tcp.tolist()
            )
        if recovery_state.get("source_recovery_release_z_m") is not None:
            source_release_tcp = np.asarray(grasp_position_snapshot.tcp_pose).copy()
            source_release_tcp[2] = float(
                recovery_state["source_recovery_release_z_m"]
            )
            recovery_state["source_recovery_release_tcp_pose"] = (
                source_release_tcp.tolist()
            )
        _write_recovery_state(run_directory, recovery_state)
        grip_feedback = hardware.close_gripper_for_grasp(
            grasp_width_m,
            grasp_force_n,
            float(grasp_config["grip_feedback_max_m"]),
            minimum_contact_width_m=grasp_contact_minimum_m,
            timeout_s=float(grasp_config["grip_timeout_s"]),
            effort_baseline_n=effort_baseline.force_n,
            effort_delta_min_n=effective_effort_delta_min_n,
            effort_stability_n=grasp_effort_stability_n,
            effort_over_limit_tolerance_n=(
                grasp_effort_over_limit_tolerance_n
            ),
            required_samples=grasp_contact_required_samples,
            progress_callback=_motion_preview_callback(
                camera, "GRASP CLOSING", arguments.show
            ),
            progress_interval_s=motion_preview_interval_s,
        )
        grip_width = grip_feedback.width_m
        grip_force = grip_feedback.force_n
        print(
            "【完成】夹持接触确认：宽度 %.3f mm，残差 %.3f mm，"
            "反馈 effort %.3f，较基线上升 %.3f。"
            % (
                grip_width * 1000.0,
                grip_feedback.width_residual_m * 1000.0,
                grip_force,
                grip_feedback.effort_delta_n,
            ),
            flush=True,
        )
        recovery_state["contact_confirmed"] = True
        recovery_state["phase"] = "grasp_contact_confirmed"
        _write_recovery_state(run_directory, recovery_state)
        emit_stage("提升并复检")
        lift_tcp = _post_grasp_high_target(
            grasp_tcp,
            float(high_tcp[2]),
            float(grasp_config["lift_m"]),
        )
        recovery_state["grasp_high_tcp_pose"] = lift_tcp.tolist()
        _write_recovery_state(run_directory, recovery_state)
        print(
            "Post-grasp vertical retract to high pose: %.3f mm, "
            "target_z=%.6f m"
            % (
                (float(lift_tcp[2]) - float(grasp_tcp[2])) * 1000.0,
                float(lift_tcp[2]),
            ),
            flush=True,
        )
        hardware.move_to_tcp_target(
            lift_tcp,
            float(arm_config["motion_position_tolerance_m"]),
            float(arm_config["motion_timeout_s"]),
            stable_delta_m=float(arm_config["motion_stable_delta_m"]),
            orientation_tolerance_rad=float(
                arm_config["motion_orientation_tolerance_rad"]
            ),
            completion_fraction=float(arm_config["motion_completion_fraction"]),
            label="post-grasp vertical retract to high",
            linear=True,
            progress_callback=_motion_preview_callback(
                camera, "GRASPED TUBE RETRACTING TO HIGH", arguments.show
            ),
            progress_interval_s=motion_preview_interval_s,
        )
        emit_stage("验证持管状态")
        grip_feedback = hardware.verify_gripper_holding(
            grasp_width_m,
            grasp_force_n,
            float(grasp_config["grip_feedback_max_m"]),
            minimum_width_m=grasp_contact_minimum_m,
            timeout_s=float(grasp_config.get("grip_hold_verify_timeout_s", 2.0)),
            required_samples=grasp_contact_required_samples,
            effort_baseline_n=effort_baseline.force_n,
            effort_delta_min_n=effective_effort_delta_min_n,
            effort_stability_n=grasp_effort_stability_n,
            effort_over_limit_tolerance_n=(
                grasp_effort_over_limit_tolerance_n
            ),
            regrip_width_delta_m=float(
                grasp_config.get("grip_hold_regrip_delta_m", 0.0)
            ),
            regrip_delay_s=float(
                grasp_config.get("grip_hold_regrip_delay_s", 0.4)
            ),
            contact_width_m=grip_feedback.width_m,
            contact_force_n=grip_feedback.force_n,
            hold_width_tolerance_m=grasp_hold_width_tolerance_m,
            hold_effort_delta_min_n=grasp_hold_effort_delta_min_n,
            hold_force_ratio_min=grasp_hold_force_ratio_min,
        )
        grip_width = grip_feedback.width_m
        grip_force = grip_feedback.force_n
        inventory_state.record(
            "IN_GRIPPER", "gripper-contact-and-lift-verified",
            {"width_m": grip_width, "effort_delta": grip_feedback.effort_delta_n},
        )
        result["successful_positions"]["grasp_recorded"] = _record_successful_position(
            position_memory, grasp_position_context, grasp_position_snapshot,
            run_directory, {
                "target_identity_verified": True,
                "contact_verified": True,
                "lift_verified": True,
                "width_m": grip_width,
                "effort_delta": grip_feedback.effort_delta_n,
                "servo_error_px": float(final_error),
            },
        )
        recovery_state["phase"] = "held"
        recovery_state["contact_confirmed"] = True
        _write_recovery_state(run_directory, recovery_state)
        result.update(
            {
                "gripper_feedback_m": grip_width,
                "gripper_force_feedback_n": grip_force,
                "gripper_effort_delta": grip_feedback.effort_delta_n,
            }
        )
        print(
            "【完成】提升后持管复检：宽度 %.3f mm，残差 %.3f mm，"
            "反馈 effort %.3f，较基线上升 %.3f。"
            % (
                grip_width * 1000.0,
                grip_feedback.width_residual_m * 1000.0,
                grip_force,
                grip_feedback.effort_delta_n,
            ),
            flush=True,
        )
        placement_result = None
        if placement is not None:
            result["placement_phase_started"] = True
            emit_stage("重新观察放置目标")
            # Carry the grasped tube back to the fixed all-rack camera pose.
            # The destination rack is observed independently because box 1
            # now contains 99 tubes and must not be forced through the source
            # rack's original 100/100 registration gate.
            observation_clearance_tcp = lift_tcp.copy()
            observation_clearance_tcp[2] = max(
                float(observation_clearance_tcp[2]),
                float(high_tcp[2]),
                float(
                    grasp_config.get(
                        "place_observation_clearance_z_m",
                        0.25,
                    )
                ),
            )
            if observation_clearance_tcp[2] > lift_tcp[2] + 1e-5:
                print(
                    "Raising held tube to destination-observation clearance "
                    "Z=%.3f m" % observation_clearance_tcp[2],
                    flush=True,
                )
                hardware.move_to_tcp_target(
                    observation_clearance_tcp,
                    float(arm_config["motion_position_tolerance_m"]),
                    float(arm_config["motion_timeout_s"]),
                    stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                    orientation_tolerance_rad=float(
                        arm_config["motion_orientation_tolerance_rad"]
                    ),
                    completion_fraction=float(
                        arm_config["motion_completion_fraction"]
                    ),
                    label="held-tube vertical observation clearance",
                    linear=True,
                    progress_callback=_motion_preview_callback(
                        camera, "MOVING TO PLACE OBSERVATION", arguments.show
                    ),
                    progress_interval_s=motion_preview_interval_s,
                )
            print(
                "Returning held tube to the all-rack D435 observation "
                "pose...",
                flush=True,
            )
            hardware.move_to_joint_target(
                survey_joints,
                float(arm_config["joint_tolerance_rad"]),
                float(arm_config["joint_timeout_s"]),
                label="post-grasp destination observation pose",
                progress_callback=_motion_preview_callback(
                    camera, "MOVING TO PLACE OBSERVATION", arguments.show
                ),
                progress_interval_s=motion_preview_interval_s,
            )
            offset_start = hardware.snapshot()
            destination_observation_joints = offset_start.joint_rad.copy()
            offset_target_tcp = offset_start.tcp_pose.copy()
            absolute_flange_y = grasp_config.get(
                "place_observation_flange_y_m"
            )
            if absolute_flange_y is not None:
                absolute_flange_y = float(absolute_flange_y)
                if not np.isfinite(absolute_flange_y):
                    raise RuntimeError(
                        "grasp.place_observation_flange_y_m must be finite"
                    )
                # Piper is configured with a zero TCP offset, therefore the
                # reported/commanded TCP Y is the flange Y requested here.
                offset_target_tcp[1] = absolute_flange_y
                observation_offset_xy = (
                    offset_target_tcp[:2] - offset_start.tcp_pose[:2]
                )
                print(
                    "Setting held-tube destination observation flange "
                    "Y=%.6f m (current=%.6f m)"
                    % (absolute_flange_y, offset_start.tcp_pose[1]),
                    flush=True,
                )
            else:
                observation_offset_xy = np.asarray(
                    grasp_config.get(
                        "place_observation_offset_xy_m",
                        [0.0, 0.0],
                    ),
                    dtype=np.float64,
                )
                offset_target_tcp[:2] += observation_offset_xy
            if (
                observation_offset_xy.shape != (2,)
                or not np.isfinite(observation_offset_xy).all()
            ):
                raise RuntimeError(
                    "grasp.place_observation_offset_xy_m must contain two "
                    "finite base-frame XY values"
                )
            if float(np.linalg.norm(observation_offset_xy)) > 0.050:
                raise RuntimeError(
                    "held-tube destination-observation XY offset may not "
                    "exceed 50 mm"
                )
            if float(np.linalg.norm(observation_offset_xy)) > 1e-6:
                offset_joint_target = solve_inverse_kinematics(
                    offset_target_tcp,
                    offset_start.joint_rad,
                    hardware.robot.fk,
                    arm_config["joint_limits_rad"],
                    characteristic_length_m=float(
                        teaching_config["jacobian_characteristic_length_m"]
                    ),
                    position_tolerance_m=float(
                        grasp_config["ik_position_tolerance_m"]
                    ),
                    orientation_tolerance_rad=float(
                        grasp_config["ik_orientation_tolerance_rad"]
                    ),
                )
                offset_condition = hardware.kinematic_condition(
                    offset_joint_target,
                    float(teaching_config["jacobian_characteristic_length_m"]),
                )
                if offset_condition > float(
                    teaching_config["jacobian_condition_max"]
                ):
                    raise RuntimeError(
                        "destination-observation offset IK is near singular: "
                        f"condition={offset_condition:.3f}"
                    )
                print(
                    "Shifting held-tube destination observation pose: "
                    "base dX=%.1f mm dY=%.1f mm target_flange_Y=%.6f m "
                    "IK condition=%.3f"
                    % (
                        *(observation_offset_xy * 1000.0),
                        offset_target_tcp[1],
                        offset_condition,
                    ),
                    flush=True,
                )
                hardware.move_to_joint_target(
                    offset_joint_target,
                    float(arm_config["joint_tolerance_rad"]),
                    float(arm_config["joint_timeout_s"]),
                    label="held-tube destination observation XY offset",
                    progress_callback=_motion_preview_callback(
                        camera, "ADJUSTING PLACE OBSERVATION", arguments.show
                    ),
                    progress_interval_s=motion_preview_interval_s,
                )
                destination_observation_joints = np.asarray(
                    offset_joint_target,
                    dtype=np.float64,
                ).copy()
            hardware.wait_for_tcp_still(
                stable_duration_s=float(
                    grasp_config["approach_servo"].get(
                        "precise_settle_duration_s", 0.6
                    )
                ),
                translation_span_m=float(
                    grasp_config["approach_servo"].get(
                        "precise_settle_translation_span_m", 0.00015
                    )
                ),
                orientation_span_rad=float(
                    grasp_config["approach_servo"].get(
                        "precise_settle_orientation_span_rad", 0.002
                    )
                ),
                timeout_s=float(
                    grasp_config["approach_servo"].get(
                        "precise_settle_timeout_s", 5.0
                    )
                ),
            )
            recovery_state["phase"] = "destination_observation"
            recovery_state["destination_observation_joint_rad"] = (
                np.asarray(
                    hardware.snapshot().joint_rad, dtype=np.float64
                ).tolist()
            )
            _write_recovery_state(run_directory, recovery_state)
            emit_stage("识别放置目标")
            destination_frame, destination_observation = (
                _capture_destination_observation(
                    camera,
                    perception_config,
                    int(arguments.place_box),
                    str(arguments.place_slot),
                    int(camera_config["median_frames"]),
                    run_directory,
                )
            )
            cv2.imwrite(
                str(run_directory / "destination_observation_raw.png"),
                destination_frame.color,
            )
            destination_overlay = _draw_destination_overlay(
                destination_frame.color,
                destination_observation,
                int(arguments.place_box),
                str(arguments.place_slot),
            )
            cv2.imwrite(
                str(run_directory / "destination_observation_overlay.png"),
                destination_overlay,
            )
            _show_destination_preview(
                arguments.show,
                destination_frame.color,
                destination_observation,
                int(arguments.place_box),
                str(arguments.place_slot),
            )
            print(
                "Destination observation: box=%d slot=%s center="
                "[%.2f, %.2f]px square_confidence=%.3f junction_inliers=%d "
                "tube_color_fraction=%.3f occupied=%s"
                % (
                    int(arguments.place_box),
                    str(arguments.place_slot),
                    destination_observation.center[0],
                    destination_observation.center[1],
                    destination_observation.confidence,
                    destination_observation.inlier_count,
                    destination_observation.tube_color_fraction,
                    destination_observation.occupied,
                ),
                flush=True,
            )
            destination_payload = {
                "center_px": list(destination_observation.center),
                "cell_quadrilateral_px": (
                    destination_observation.cell_quadrilateral.tolist()
                ),
                "rack_quadrilateral_px": (
                    destination_observation.rack_quadrilateral.tolist()
                ),
                "occupied": bool(destination_observation.occupied),
                "tube_color_fraction": float(
                    destination_observation.tube_color_fraction
                ),
                "square_confidence": float(destination_observation.confidence),
                "corner_count": int(destination_observation.corner_count),
                "inlier_count": int(destination_observation.inlier_count),
            }
            result["destination_observation"] = destination_payload
            if destination_observation.occupied:
                raise RuntimeError(
                    "refusing placement because destination "
                    f"{arguments.place_box}:{arguments.place_slot} contains "
                    "a red tube"
                )

            (
                place_box_teaching,
                place_transit_tcp,
                place_approach_tcp,
                place_release_tcp,
                place_descent_m,
            ) = placement
            place_seed_name, place_seed = nearest_corner_joint_target(
                place_box_teaching,
                str(arguments.place_slot),
            )
            place_column = str(arguments.place_slot)[1:]
            row_a_pose = interpolate_pregrasp_pose(
                place_box_teaching,
                f"A{place_column}",
                float(teaching_config["orientation_tolerance_rad"]),
            )
            row_k_pose = interpolate_pregrasp_pose(
                place_box_teaching,
                f"K{place_column}",
                float(teaching_config["orientation_tolerance_rad"]),
            )
            place_base_row_axis = row_k_pose[:2] - row_a_pose[:2]
            if float(np.linalg.norm(place_base_row_axis)) < 0.05:
                raise RuntimeError(
                    "taught destination A-K base direction is degenerate"
                )
            place_row = str(arguments.place_slot)[0]
            column_1_pose = interpolate_pregrasp_pose(
                place_box_teaching,
                f"{place_row}1",
                float(teaching_config["orientation_tolerance_rad"]),
            )
            column_10_pose = interpolate_pregrasp_pose(
                place_box_teaching,
                f"{place_row}10",
                float(teaching_config["orientation_tolerance_rad"]),
            )
            place_base_column_axis = column_10_pose[:2] - column_1_pose[:2]
            if float(np.linalg.norm(place_base_column_axis)) < 0.05:
                raise RuntimeError(
                    "taught destination 1-10 base direction is degenerate"
                )
            place_position_context = _apply_position_prior(
                position_memory, config, "place", int(arguments.place_box),
                str(arguments.place_slot), place_release_tcp.copy(),
                (place_transit_tcp, place_approach_tcp, place_release_tcp),
            )
            result["successful_positions"]["place_prior"] = (
                _position_context_payload(place_position_context)
            )
            place_joint_target = solve_inverse_kinematics(
                place_transit_tcp,
                place_seed,
                hardware.robot.fk,
                arm_config["joint_limits_rad"],
                characteristic_length_m=float(
                    teaching_config["jacobian_characteristic_length_m"]
                ),
                position_tolerance_m=float(
                    grasp_config["ik_position_tolerance_m"]
                ),
                orientation_tolerance_rad=float(
                    grasp_config["ik_orientation_tolerance_rad"]
                ),
            )
            place_condition = hardware.kinematic_condition(
                place_joint_target,
                float(teaching_config["jacobian_characteristic_length_m"]),
            )
            if place_condition > float(
                teaching_config["jacobian_condition_max"]
            ):
                raise RuntimeError(
                    "destination transit IK is near singular: "
                    f"condition={place_condition:.3f}"
                )
            print("【参数】放置阶段运动速度：%d%%" % place_speed, flush=True)
            print(
                "Transporting held tube to box %d slot %s via %s; "
                "transit IK condition=%.3f"
                % (
                    int(arguments.place_box),
                    str(arguments.place_slot),
                    place_seed_name,
                    place_condition,
                ),
                flush=True,
            )
            emit_stage("前往放置目标")
            hardware.robot.set_speed_percent(place_speed)
            time.sleep(0.1)
            placement_servo_payload = None
            release_position_snapshots = []
            try:
                hardware.move_to_joint_target(
                    place_joint_target,
                    float(arm_config["joint_tolerance_rad"]),
                    float(grasp_config["direct_high_timeout_s"]),
                    label=(
                        f"place transit {arguments.place_box}:"
                        f"{arguments.place_slot}"
                    ),
                    progress_callback=_motion_preview_callback(
                        camera, "MOVING TO PLACE TARGET", arguments.show
                    ),
                    progress_interval_s=motion_preview_interval_s,
                )
                recovery_state["phase"] = "placement_transit"
                recovery_state["placement_transit_joint_rad"] = (
                    np.asarray(
                        hardware.snapshot().joint_rad, dtype=np.float64
                    ).tolist()
                )
                recovery_state["placement_joint_rad"] = list(
                    recovery_state["placement_transit_joint_rad"]
                )
                recovery_state["placement_tcp_pose"] = np.asarray(
                    place_transit_tcp, dtype=np.float64
                ).tolist()
                _write_recovery_state(run_directory, recovery_state)
                if arguments.side_place_servo:
                    print(
                        "【参数】放置分轴视觉伺服速度：%d%%" % place_servo_speed,
                        flush=True,
                    )
                    hardware.robot.set_speed_percent(place_servo_speed)
                    placement_servo_payload = _align_split_axis_placement(
                        hardware,
                        camera,
                        side_camera,
                        config,
                        perception_config,
                        grasp_config,
                        arm_config,
                        run_directory,
                        int(arguments.place_box),
                        str(arguments.place_slot),
                        place_base_row_axis,
                        place_base_column_axis,
                        side_place_tolerance_px,
                        bool(arguments.show),
                        place_transit_tcp,
                        place_approach_tcp,
                        place_release_tcp,
                        servo_speed_percent=place_servo_speed,
                        best_effort=bool(arguments.fake),
                    )
                    if arguments.fake and placement_servo_payload["use_saved_target"]:
                        _apply_fake_saved_placement_target(
                            hardware, config, int(arguments.place_box),
                            str(arguments.place_slot), arm_config, grasp_config,
                            place_transit_tcp, place_approach_tcp, place_release_tcp,
                        )
                    if arguments.place_servo_only and not arguments.fake:
                        placement_result = {
                            "box": int(arguments.place_box),
                            "slot": str(arguments.place_slot),
                            "destination_observation": destination_payload,
                            "placement_servo": placement_servo_payload,
                            "transit_tcp_pose": place_transit_tcp.tolist(),
                            "approach_tcp_pose": place_approach_tcp.tolist(),
                            "release_tcp_pose": None,
                            "descent_m": None,
                            "released_width_m": None,
                            "stopped_after_servo": True,
                            "kinematic_condition": place_condition,
                        }
                        result.update(
                            {
                                "outcome": "PASS",
                                "mode": "grasp-reobserve-place-servo-only",
                                "approach_initial_error_px": initial_error,
                                "approach_final_error_px": final_error,
                                "grasp_tcp_pose": grasp_tcp.tolist(),
                                "post_grasp_high_tcp_pose": lift_tcp.tolist(),
                                "fixed_descent_m": descent_m,
                                "gripper_feedback_m": grip_width,
                                "gripper_force_feedback_n": grip_force,
                                "gripper_effort_delta": (
                                    grip_feedback.effort_delta_n
                                ),
                                "kinematic_condition": condition,
                                "placement": placement_result,
                                "teach_by_showing_setpoint_px": (
                                    None if servo_setpoint is None
                                    else servo_setpoint.tolist()
                                ),
                            }
                        )
                        print(
                            "【完成】抓取与双相机放置伺服通过；保持夹持，"
                            "停在对准位，不下降或松爪。",
                            flush=True,
                        )
                        return 0
                    recovery_state["phase"] = "placement_aligned"
                    recovery_state["placement_joint_rad"] = (
                        np.asarray(
                            hardware.snapshot().joint_rad, dtype=np.float64
                        ).tolist()
                    )
                    recovery_state["placement_release_tcp"] = np.asarray(
                        place_release_tcp, dtype=np.float64
                    ).tolist()
                    _write_recovery_state(run_directory, recovery_state)
                    hardware.robot.set_speed_percent(place_speed)
                if (
                    int(arguments.place_box) == 2
                    and not arguments.no_place_servo
                    and not arguments.side_place_servo
                ):
                    (
                        placement_frame,
                        placement_observation,
                        place_servo_tcp,
                        placement_servo_payload,
                    ) = _align_d435_placement(
                        hardware,
                        camera,
                        perception_config,
                        grasp_config,
                        arm_config,
                        run_directory,
                        int(arguments.place_box),
                        str(arguments.place_slot),
                        float(place_servo_z_box_2),
                        bool(arguments.show),
                        motion_preview_interval_s,
                        place_transit_tcp,
                        place_approach_tcp,
                        place_release_tcp,
                    )
                    if arguments.place_servo_only:
                        placement_result = {
                            "box": int(arguments.place_box),
                            "slot": str(arguments.place_slot),
                            "destination_observation": destination_payload,
                            "placement_servo": placement_servo_payload,
                            "transit_tcp_pose": place_transit_tcp.tolist(),
                            "approach_tcp_pose": place_approach_tcp.tolist(),
                            "release_tcp_pose": None,
                            "descent_m": None,
                            "released_width_m": None,
                            "stopped_after_servo": True,
                            "kinematic_condition": place_condition,
                        }
                        result.update(
                            {
                                "outcome": "PASS",
                                "mode": "grasp-reobserve-place-servo-only",
                                "approach_initial_error_px": initial_error,
                                "approach_final_error_px": final_error,
                                "grasp_tcp_pose": grasp_tcp.tolist(),
                                "post_grasp_high_tcp_pose": lift_tcp.tolist(),
                                "fixed_descent_m": descent_m,
                                "gripper_feedback_m": grip_width,
                                "gripper_force_feedback_n": grip_force,
                                "gripper_effort_delta": (
                                    grip_feedback.effort_delta_n
                                ),
                                "kinematic_condition": condition,
                                "placement": placement_result,
                                "teach_by_showing_setpoint_px": (
                                    None
                                    if servo_setpoint is None
                                    else servo_setpoint.tolist()
                                ),
                            }
                        )
                        print(
                            "Box-2 placement visual servo PASS; stopping at "
                            "the aligned servo pose without descending or "
                            "releasing the held tube: %s" % run_directory,
                            flush=True,
                        )
                        return 0
                    recovery_state["phase"] = "placement_aligned"
                    recovery_state["placement_joint_rad"] = (
                        np.asarray(
                            hardware.snapshot().joint_rad, dtype=np.float64
                        ).tolist()
                    )
                    recovery_state["placement_release_tcp"] = np.asarray(
                        place_release_tcp, dtype=np.float64
                    ).tolist()
                    _write_recovery_state(run_directory, recovery_state)
                    if float(place_servo_tcp[2]) > float(
                        place_approach_tcp[2]
                    ) + float(arm_config["motion_position_tolerance_m"]):
                        print(
                            "Descending from high placement-servo view to "
                            "the taught box-2 approach height "
                            f"Z={place_approach_tcp[2]:.6f} m",
                            flush=True,
                        )
                        hardware.move_to_tcp_target(
                            place_approach_tcp,
                            float(arm_config["motion_position_tolerance_m"]),
                            float(arm_config.get("place_approach_timeout_s", 3.0)),
                            stable_delta_m=float(
                                arm_config["motion_stable_delta_m"]
                            ),
                            orientation_tolerance_rad=float(
                                arm_config["motion_orientation_tolerance_rad"]
                            ),
                            completion_fraction=float(
                                arm_config["motion_completion_fraction"]
                            ),
                            label="box-2 post-servo approach descent",
                            linear=True,
                            placement_approach=True,
                            progress_callback=_motion_preview_callback(
                                camera, "PLACE APPROACH DESCENT", arguments.show
                            ),
                            progress_interval_s=motion_preview_interval_s,
                        )
                elif not arguments.side_place_servo or not entry_settings(config).get(
                    "enabled", False
                ):
                    hardware.move_to_tcp_target(
                        place_approach_tcp,
                        float(arm_config["motion_position_tolerance_m"]),
                        float(arm_config.get("place_approach_timeout_s", 3.0)),
                        stable_delta_m=float(
                            arm_config["motion_stable_delta_m"]
                        ),
                        orientation_tolerance_rad=float(
                            arm_config["motion_orientation_tolerance_rad"]
                        ),
                        completion_fraction=float(
                            arm_config["motion_completion_fraction"]
                        ),
                        label="place approach descent",
                        linear=True,
                        placement_approach=True,
                        progress_callback=_motion_preview_callback(
                            camera, "PLACE APPROACH DESCENT", arguments.show
                        ),
                        progress_interval_s=motion_preview_interval_s,
                        )
                release_preview = None
                if (
                    int(arguments.place_box) == 2
                    and not arguments.no_place_servo
                    and not arguments.side_place_servo
                ):
                    release_preview = lambda: _show_placement_servo_preview(
                        bool(arguments.show), placement_frame.color,
                        placement_observation, "PLACE RELEASED"
                    )

                def mark_release_attempt() -> None:
                    recovery_state.update(
                        {
                            "phase": "release",
                            "release_command_started": True,
                        }
                    )
                    _write_recovery_state(run_directory, recovery_state)
                    inventory_state.record(
                        "UNKNOWN", "gripper-release-command-started"
                    )

                released_width = _release_and_retreat_placement(
                    hardware,
                    camera,
                    arm_config,
                    grasp_config,
                    gripper_config,
                    place_release_tcp,
                    place_transit_tcp,
                    bool(arguments.show),
                    motion_preview_interval_s,
                    release_preview=release_preview,
                    on_release_attempt=mark_release_attempt,
                    on_released=lambda width: inventory_state.record(
                        "RELEASED_UNVERIFIED", "gripper-open-feedback",
                        {"width_m": width},
                    ),
                    on_release_pose=release_position_snapshots.append,
                    entry_guard=(
                        lambda: guarded_entry_descent(
                            hardware, side_camera, camera, config, perception_config,
                            int(arguments.place_box), str(arguments.place_slot),
                            arm_config, place_release_tcp, run_directory / "placement_entry",
                        )
                    ) if arguments.side_place_servo and entry_settings(config).get(
                        "enabled", False
                    ) else None,
                )
            finally:
                hardware.robot.set_speed_percent(normal_speed)
                time.sleep(0.1)
            emit_stage("验证放置结果")
            print(
                "Returning to the calibrated destination observation pose "
                "to verify placement...",
                flush=True,
            )
            hardware.move_to_joint_target(
                destination_observation_joints,
                float(arm_config["joint_tolerance_rad"]),
                float(arm_config["joint_timeout_s"]),
                label="post-placement verification pose",
                progress_callback=_motion_preview_callback(
                    camera, "VERIFYING PLACEMENT", arguments.show
                ),
                progress_interval_s=motion_preview_interval_s,
            )
            verification_frame, verification_observation = (
                _confirm_destination_occupied(
                    camera,
                    perception_config,
                    int(arguments.place_box),
                    str(arguments.place_slot),
                    int(camera_config["median_frames"]),
                    run_directory,
                )
            )
            verification_overlay = _draw_destination_overlay(
                verification_frame.color,
                verification_observation,
                int(arguments.place_box),
                str(arguments.place_slot),
            )
            cv2.imwrite(
                str(run_directory / "post_place_verification_overlay.png"),
                verification_overlay,
            )
            _show_destination_preview(
                arguments.show,
                verification_frame.color,
                verification_observation,
                int(arguments.place_box),
                str(arguments.place_slot),
            )
            emit_stage("返回观察位")
            if not np.allclose(
                destination_observation_joints,
                survey_joints,
                atol=float(arm_config["joint_tolerance_rad"]),
                rtol=0.0,
            ):
                hardware.move_to_joint_target(
                    survey_joints,
                    float(arm_config["joint_tolerance_rad"]),
                    float(arm_config["joint_timeout_s"]),
                    label="post-placement observation pose",
                    progress_callback=_motion_preview_callback(
                        camera, "RETURNING TO OBSERVATION", arguments.show
                    ),
                    progress_interval_s=motion_preview_interval_s,
                )
            try:
                source_verification = _confirm_source_empty(
                    camera,
                    perception_config,
                    int(arguments.box),
                    str(arguments.slot),
                    int(camera_config["median_frames"]),
                    run_directory,
                )
            except RuntimeError as source_error:
                # Destination occupancy was already confirmed twice after the
                # release.  At this point the arm is back at the observation
                # pose and no further motion depends on a fresh 10x10 fit.
                # A transient source-rack registration failure therefore must
                # not turn a completed physical placement into a FAIL.  Keep
                # the strict failure for the important case where the source
                # slot is actually still occupied.
                source_error_text = str(source_error)
                allow_inferred_empty = bool(
                    perception_config.get(
                        "post_place_allow_inferred_source_empty", True
                    )
                )
                if (
                    not allow_inferred_empty
                    or "still appears occupied" in source_error_text
                ):
                    raise
                print(
                    "【警告】目的槽已连续确认放置成功，但返回观察位时源架"
                    "10x10 注册失败；根据已确认的释放和目的槽占用推断源槽"
                    "为空，保留本次放置结果。详细原因：%s"
                    % source_error_text,
                    flush=True,
                )
                source_verification = {
                    "box": int(arguments.box),
                    "slot": str(arguments.slot),
                    "empty": True,
                    "observations": 0,
                    "inferred": True,
                    "reason": source_error_text,
                }
            inventory_state.record(
                "PLACED_VERIFIED", (
                    "source-inferred-empty-and-destination-visually-occupied"
                    if source_verification.get("inferred", False)
                    else "source-visually-empty-and-destination-visually-occupied"
                ),
                {
                    "source": source_verification,
                    "source_confirmation": (
                        "inferred" if source_verification.get("inferred", False)
                        else "visual"
                    ),
                    "destination_confirmation": "visual",
                    "destination_center_px": list(
                        verification_observation.center
                    ),
                    "destination_tube_color_fraction": float(
                        verification_observation.tube_color_fraction
                    ),
                    "released_width_m": released_width,
                },
            )
            emit_stage("放置已验证")
            result["successful_positions"]["place_recorded"] = _record_successful_position(
                position_memory, place_position_context, release_position_snapshots[-1],
                run_directory, {
                    "destination_was_empty": destination_payload["occupied"] is False,
                    "release_verified": True,
                    "destination_occupied_verified": bool(verification_observation.occupied),
                    "released_width_m": released_width,
                    "destination_center_px": list(verification_observation.center),
                    "destination_tube_color_fraction": float(
                        verification_observation.tube_color_fraction
                    ),
                    "entry_guard_used": bool(entry_settings(config).get("enabled", False))
                    and bool(arguments.side_place_servo),
                    "entry_descent_verified": config.get("side_camera", {}).get(
                        "servo", {}).get("_entry_descent_verified", False) is True,
                },
            )
            placement_result = {
                "box": int(arguments.place_box),
                "slot": str(arguments.place_slot),
                "destination_observation": destination_payload,
                "placement_servo": placement_servo_payload,
                "transit_tcp_pose": place_transit_tcp.tolist(),
                "approach_tcp_pose": place_approach_tcp.tolist(),
                "release_tcp_pose": place_release_tcp.tolist(),
                "descent_m": place_descent_m,
                "released_width_m": released_width,
                "post_place_verification": {
                    "occupied": bool(verification_observation.occupied),
                    "tube_color_fraction": float(
                        verification_observation.tube_color_fraction
                    ),
                    "center_px": list(verification_observation.center),
                    "source": source_verification,
                },
                "kinematic_condition": place_condition,
                "returned_to_observation": True,
            }
            print(
                "Placement PASS: box %d slot %s"
                % (int(arguments.place_box), str(arguments.place_slot)),
                flush=True,
            )
        result.update(
            {
                "outcome": "PASS",
                "approach_initial_error_px": initial_error,
                "approach_final_error_px": final_error,
                "grasp_tcp_pose": grasp_tcp.tolist(),
                "post_grasp_high_tcp_pose": lift_tcp.tolist(),
                "fixed_descent_m": descent_m,
                "gripper_feedback_m": grip_width,
                "gripper_force_feedback_n": grip_force,
                "gripper_effort_delta": grip_feedback.effort_delta_n,
                "kinematic_condition": condition,
                "placement": placement_result,
                "teach_by_showing_setpoint_px": (
                    None if servo_setpoint is None else servo_setpoint.tolist()
                ),
            }
        )
        print(f"Locked-target grasp PASS: {run_directory}", flush=True)
        print("【完成】抓取流程通过。", flush=True)
        emit_stage("抓取放置完成")
        if placement_result is None:
            _show_local_preview(
                arguments.show,
                frame.color,
                target_center,
                gripper_center,
                f"GRASP PASS {arguments.box}:{arguments.slot}",
                block=True,
                setpoint=servo_setpoint,
            )
        elif (
            int(arguments.place_box) == 2
            and not arguments.no_place_servo
            and not arguments.side_place_servo
        ):
            # Keep the completed placement overlay in the embedded GUI.  The
            # old behavior replaced it with a stale pre-grasp image here.
            _show_placement_servo_preview(
                bool(arguments.show),
                placement_frame.color,
                placement_observation,
                f"PLACE PASS {arguments.place_box}:{arguments.place_slot}",
                block=True,
            )
        return 0
    except Exception as error:
        failure_monotonic_s = time.monotonic()
        tracking_shutdown_failed = isinstance(error, TrackingShutdownError)
        if tracking_shutdown_failed:
            result["tracking_shutdown_failed"] = True
        result["reason"] = str(error)
        result["failure_cleanup_action"] = "no_motion_commands"
        classification = classify_failure(
            str(error), {**result, **recovery_state}, inventory_state.state
        )
        result["failure"] = classification.as_dict()
        result["failure_hardware_snapshot"] = _failure_hardware_snapshot(
            hardware
        )
        recovery = _perform_failure_recovery(
            enabled=(bool(getattr(arguments, "auto_retry", False))
                     and not arguments.place_servo_only
                     and not tracking_shutdown_failed
                     and classification.category != "operator"),
            hardware=hardware,
            arm_config=arm_config,
            gripper_config=gripper_config,
            inventory_state=inventory_state,
            recovery_state=recovery_state,
            run_directory=run_directory,
        )
        result["recovery"] = dict(recovery_state)
        result["recovery_result"] = recovery
        if recovery.get("attempted"):
            result["failure_cleanup_action"] = (
                "automatic_recovery_completed"
                if recovery.get("succeeded")
                else "automatic_recovery_failed"
            )
        if (isinstance(live_tracker, _TapirIdentityTracker)
                and not tracking_shutdown_failed):
            result["last_tracker_state"] = {
                "target_center_px": live_tracker.target_center.tolist(),
                "visible_fraction": live_tracker.last_visible_fraction,
                "tracked_points": live_tracker.last_points,
                "updates": live_tracker.updates,
                "semantic_anchor_updates": live_tracker.semantic_anchor_updates,
                "semantic_anchor_misses": live_tracker.semantic_anchor_misses,
                "semantic_recoveries": live_tracker.semantic_recoveries,
            }
            if live_tracker.frame is not None:
                cv2.imwrite(
                    str(run_directory / "tracker_failure_raw.png"),
                    live_tracker.frame.color,
                )
                cv2.imwrite(
                    str(run_directory / "tracker_failure_overlay.png"),
                    _draw_lost_identity_overlay(
                        live_tracker.frame.color,
                        live_tracker.label,
                    ),
                )
            try:
                live_tracker.save_tracking_diagnostics()
            except Exception as diagnostic_error:
                print(
                    "【警告】TAPIR 诊断证据保存失败：%s" % diagnostic_error,
                    flush=True,
                )
        if frame is not None and target_center is not None:
            cv2.imwrite(
                str(run_directory / "failure_raw.png"),
                frame.color,
            )
            overlay = (
                _draw_local_overlay(
                    frame.color,
                    target_center,
                    gripper_center,
                    "TRACKED GRASP FAILED",
                )
                if gripper_center is not None
                else _draw_identity_overlay(
                    frame.color,
                    target_center,
                    "TRACKED TARGET FAILED",
                    ellipse_axes_px=(
                        None
                        if live_tracker is None or tracking_shutdown_failed
                        else live_tracker.target_ellipse_axes_px
                    ),
                    ellipse_angle_deg=(
                        None
                        if live_tracker is None or tracking_shutdown_failed
                        else live_tracker.target_ellipse_angle_deg
                    ),
                )
            )
            cv2.imwrite(str(run_directory / "failure_overlay.png"), overlay)
        print(f"Tracked-target D435 grasp FAIL: {run_directory}", flush=True)
        print(str(error), flush=True)
        print(
            "【分类】%s / %s：%s"
            % (
                classification.category,
                classification.code,
                classification.label_zh,
            ),
            flush=True,
        )
        if recovery.get("succeeded"):
            print(
                "Failure recovery completed; the GUI may start the next "
                "attempt from the observation pose.",
                flush=True,
            )
            failure_exit_note = "已完成自动恢复，GUI 将从观察位开始下一次尝试"
        else:
            print(
                "Failure exit: no unverified gripper opening or arm motion "
                "was commanded; operator inspection is required before "
                "further motion.",
                flush=True,
            )
            failure_exit_note = "未执行自动恢复，需要人工检查"
        print(
            "【失败】流程已安全停止：%s；%s。" % (error, failure_exit_note),
            flush=True,
        )
        result["failure_context"] = _save_failure_context(
            failure_context,
            error,
            result,
            failure_monotonic_s=failure_monotonic_s,
            extra={
                "last_tracker_available": live_tracker is not None,
                "last_frame_available": frame is not None,
                "hardware_snapshot": result["failure_hardware_snapshot"],
                "failure_classification": classification.as_dict(),
                "recovery": recovery,
                "recovery_state": recovery_state,
            },
        )
        return 1
    finally:
        try:
            if (isinstance(live_tracker, _TapirIdentityTracker)
                    and not tracking_shutdown_failed):
                try:
                    live_tracker.save_tracking_diagnostics()
                except Exception as diagnostic_error:
                    print(
                        "【警告】TAPIR 诊断证据保存失败：%s" % diagnostic_error,
                        flush=True,
                    )
            result["inventory_state"] = inventory_state.state
            result["recovery"] = recovery_state
            _write_recovery_state(run_directory, recovery_state)
            result["diagnostic_images"] = sorted(
                str(path.relative_to(run_directory))
                for path in run_directory.rglob("*.png")
            )
            result["diagnostic_csv"] = sorted(
                str(path.relative_to(run_directory))
                for path in run_directory.rglob("*.csv")
            )
            (run_directory / "result.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            camera.stop()
            if side_camera is not None:
                side_camera.stop()
            if arguments.show:
                cv2.destroyAllWindows()
            # Failure is not permission to release a possibly held tube.
            # Cleanup never commands gripper/arm motion, reset, or disable.
            hardware.disconnect()
            if hooks is not None:
                hooks.on_hardware(None)
        finally:
            run_terminal.close()


def _run_place_only_impl(
    arguments: argparse.Namespace,
    *,
    run_directory: Path | None = None,
) -> int:
    """Close a manually loaded tube and execute the box-2 placement phase."""
    if int(getattr(arguments, "max_retries", 0)) < 0:
        raise RuntimeError("--max-retries cannot be negative")
    if (
        arguments.grasp_travel_speed_percent is not None
        or arguments.grasp_approach_speed_percent is not None
        or arguments.servo_speed_percent is not None
    ):
        raise RuntimeError(
            "--place-only skips grasp motion; use --place-speed-percent "
            "for placement speed"
        )
    if arguments.place_box != 2 or arguments.place_slot is None:
        raise RuntimeError(
            "--place-only requires --place-box 2 and --place-slot"
        )
    if arguments.no_place_servo:
        raise RuntimeError(
            "--place-only requires a visual placement servo"
        )
    if arguments.side_place_servo and arguments.servo_z_box_2 is not None:
        raise RuntimeError(
            "--servo-z-box-2 is unused with --side-place-servo"
        )
    if arguments.side_place_servo_z is not None and not arguments.side_place_servo:
        raise RuntimeError(
            "--side-place-servo-z requires --side-place-servo"
        )
    if arguments.high_descend_only_mm is not None or (
        arguments.descend_servo_only_mm is not None
    ):
        raise RuntimeError(
            "--place-only cannot be combined with a grasp descent stop mode"
        )
    if (arguments.box is None) != (arguments.slot is None):
        raise RuntimeError(
            "source --box and --slot must either both be omitted or both be set"
        )
    if arguments.box is not None:
        print(
            "【警告】--place-only 已跳过源试管参数 --box/--slot。",
            flush=True,
        )

    config = configure_workflow(load_config(arguments.config))
    _apply_side_place_motion_overrides(arguments, config)
    _apply_place_entry_projection_override(arguments, config)
    _apply_d415_grid_mode_override(arguments, config)
    apply_placement_perception_overrides(config, arguments)
    _apply_unified_speed(arguments, config)
    position_memory = position_memory_from_config(config)
    side_place_tolerance_px = _resolve_side_place_tolerance_px(
        arguments, config
    )
    arm_config = config["arm"]
    camera_config = config["camera"]
    gripper_config = config["gripper"]
    perception_config = dict(config["perception"])
    perception_config["learning"] = config.get("learning", {})
    perception_config["destination_runtime_camera_serial"] = str(camera_config["serial"])
    perception_config.update(
        {
            key: value
            for key, value in config.get("servo", {}).items()
            if key.startswith("placement_")
        }
    )
    teaching_config = config["rack_teaching"]
    grasp_config = config["grasp"]
    if arguments.side_place_servo:
        # Validate the fixed D415 calibration before connecting to hardware.
        project_side_slot(config, 2, str(arguments.place_slot))
    place_speed = _resolve_place_speed_percent(arguments, grasp_config)
    place_servo_speed = _resolve_place_servo_speed_percent(
        arguments, grasp_config, place_speed
    )

    if arguments.observation_speed_percent is not None and not (
        1 <= int(arguments.observation_speed_percent) <= 40
    ):
        raise RuntimeError(
            "--observation-speed-percent must be between 1 and 40"
        )
    if arguments.grasp_force_n is not None and not (
        0.0 < float(arguments.grasp_force_n) <= 3.0
    ):
        raise RuntimeError("--grasp-force-n must be in (0, 3] N")
    if arguments.grasp_width_mm is not None and not (
        0.0 < float(arguments.grasp_width_mm) <= 70.0
    ):
        raise RuntimeError("--grasp-width-mm must be in (0, 70] mm")
    if arguments.servo_gripper_width_mm is not None and not (
        0.0 < float(arguments.servo_gripper_width_mm) <= 70.0
    ):
        raise RuntimeError("--servo-gripper-width-mm must be in (0, 70] mm")

    grasp_force_n = float(
        gripper_config["force_n"]
        if arguments.grasp_force_n is None
        else arguments.grasp_force_n
    )
    configured_contact_residual_m = grasp_config.get(
        "grip_contact_min_residual_m"
    )
    if configured_contact_residual_m is None:
        configured_contact_minimum_m = float(
            grasp_config.get(
                "grip_feedback_min_m",
                grasp_config["grip_width_m"],
            )
        )
    else:
        configured_contact_minimum_m = float(
            grasp_config["grip_width_m"]
        ) + float(configured_contact_residual_m)
    grasp_width_m, grasp_contact_minimum_m = _resolve_grasp_contact_parameters(
        grasp_config["grip_width_m"],
        arguments.grasp_width_mm,
        configured_contact_minimum_m,
    )
    baseline_width_m = _resolve_servo_gripper_width_m(
        grasp_config["approach_gripper_width_m"],
        arguments.servo_gripper_width_mm,
    )
    if baseline_width_m <= grasp_contact_minimum_m:
        raise RuntimeError(
            "manual-load baseline width must exceed the contact-confirmation "
            "width; increase --servo-gripper-width-mm"
        )

    effort_delta_min_n = float(
        grasp_config.get("grip_effort_delta_min_n", 0.05)
    )
    effort_stability_n = float(
        grasp_config.get("grip_effort_stability_n", 0.05)
    )
    effort_noise_multiplier = float(
        grasp_config.get("grip_effort_noise_multiplier", 3.0)
    )
    effort_over_limit_tolerance_n = float(
        grasp_config.get("grip_effort_over_limit_tolerance_n", 0.2)
    )
    hold_effort_delta_min_n = float(
        grasp_config.get("grip_hold_effort_delta_min_n", effort_delta_min_n)
    )
    hold_force_ratio_min = grasp_config.get("grip_hold_force_ratio_min", 0.45)
    if hold_force_ratio_min is not None:
        hold_force_ratio_min = float(hold_force_ratio_min)
    hold_width_tolerance_m = float(
        grasp_config.get("grip_hold_width_tolerance_m", 0.0025)
    )
    contact_required_samples = int(
        grasp_config.get("grip_contact_required_samples", 5)
    )
    baseline_required_samples = int(
        grasp_config.get("grip_effort_baseline_samples", 7)
    )

    grasp_config["_position_gripper_geometry"] = {
        "closed_width_m": grasp_width_m,
        "servo_width_m": baseline_width_m,
        "force_n": grasp_force_n,
    }
    placement = _placement_targets(
        config,
        2,
        str(arguments.place_slot),
        arguments.place_descent_mm,
        arguments.place_high_z,
        arguments.place_approach_z,
        arguments.place_release_z,
    )
    print(
        "【参数】放置接近 TCP Z=%.6f m；最终释放 TCP Z=%.6f m；"
        "下降 %.3f mm"
        % (placement[2][2], placement[3][2], placement[4] * 1000.0),
        flush=True,
    )
    if arguments.side_place_servo:
        place_servo_height = _apply_side_place_servo_height(
            placement, arguments, grasp_config
        )
    else:
        place_servo_height = None
    place_approach_tcp = placement[2]
    place_release_tcp = placement[3]
    place_servo_z = None
    if not arguments.side_place_servo:
        configured_servo_z = grasp_config.get("place_servo_z_box_2_m")
        if configured_servo_z is None and arguments.servo_z_box_2 is None:
            raise RuntimeError("grasp.place_servo_z_box_2_m is not configured")
        place_servo_z = float(
            arguments.servo_z_box_2
            if arguments.servo_z_box_2 is not None
            else configured_servo_z
        )
        grasp_config["_position_servo_z_m"] = place_servo_z
        if not float(place_release_tcp[2]) < place_servo_z < 0.6:
            raise RuntimeError(
                "--servo-z-box-2 must be above the final release Z and below "
                "0.6 m"
            )
        placement[1][2] = max(
            float(placement[1][2]),
            place_servo_z
            + float(grasp_config.get("place_transit_above_m", 0.03)),
        )
        if (
            arguments.place_high_z is not None
            and float(arguments.place_high_z)
            < float(placement[1][2]) - 1e-9
        ):
            raise RuntimeError(
                "--place-high-z must retain the configured clearance above "
                "--servo-z-box-2"
            )

    place_base_row_axis = None
    place_base_column_axis = None
    if arguments.side_place_servo:
        place_box_teaching = placement[0]
        place_column = str(arguments.place_slot)[1:]
        row_a_pose = interpolate_pregrasp_pose(
            place_box_teaching,
            f"A{place_column}",
            float(teaching_config["orientation_tolerance_rad"]),
        )
        row_k_pose = interpolate_pregrasp_pose(
            place_box_teaching,
            f"K{place_column}",
            float(teaching_config["orientation_tolerance_rad"]),
        )
        place_base_row_axis = row_k_pose[:2] - row_a_pose[:2]
        if float(np.linalg.norm(place_base_row_axis)) < 0.05:
            raise RuntimeError(
                "taught destination A-K base direction is degenerate"
            )
        place_row = str(arguments.place_slot)[0]
        column_1_pose = interpolate_pregrasp_pose(
            place_box_teaching,
            f"{place_row}1",
            float(teaching_config["orientation_tolerance_rad"]),
        )
        column_10_pose = interpolate_pregrasp_pose(
            place_box_teaching,
            f"{place_row}10",
            float(teaching_config["orientation_tolerance_rad"]),
        )
        place_base_column_axis = column_10_pose[:2] - column_1_pose[:2]
        if float(np.linalg.norm(place_base_column_axis)) < 0.05:
            raise RuntimeError(
                "taught destination 1-10 base direction is degenerate"
            )

    place_position_context = _apply_position_prior(
        position_memory, config, "place", 2, str(arguments.place_slot),
        place_release_tcp.copy(), (placement[1], placement[2], placement[3]),
    )
    if run_directory is None:
        run_directory = _new_run_directory(
            arguments.results_root or config["results_root"]
        )
    else:
        run_directory = Path(run_directory).expanduser().resolve()
        run_directory.mkdir(parents=True, exist_ok=False)
    save_run_manifest(run_directory, arguments, config)
    failure_context = _new_failure_context_recorder(run_directory, config)
    inventory_state = InventoryState(
        run_directory, None, f"2:{arguments.place_slot}"
    )
    result = {
        "outcome": "FAIL",
        "mode": "manual-load-place-only",
        "successful_positions": {
            "enabled": position_memory is not None,
            "place_prior": _position_context_payload(place_position_context),
        },
        "box": None,
        "slot": None,
        "place_box": 2,
        "place_slot": str(arguments.place_slot),
        "v1_inventory_state_file": "v1_inventory_state.json",
        "place_only": True,
        "place_servo_only": bool(arguments.place_servo_only),
        "place_servo_mode": (
            "d415-row+d435-column"
            if arguments.side_place_servo
            else "d435-close-view"
        ),
        "grasp_width_m": grasp_width_m,
        "grasp_force_n": grasp_force_n,
        "manual_load_baseline_width_m": baseline_width_m,
        "manual_load_confirmed": False,
        "servo_z_box_2_m": place_servo_z,
        "place_release_z_override_m": arguments.place_release_z,
        "side_place_servo_z_m": place_servo_height,
        "side_place_tolerance_px": side_place_tolerance_px,
        "place_speed_percent": place_speed,
        "place_servo_speed_percent": place_servo_speed,
        "reason": None,
        "failure_cleanup_action": None,
        "terminal_mode": (
            "verbose" if arguments.verbose_terminal else "concise-zh"
        ),
        "full_terminal_log": "terminal_full.log",
    }
    hooks = current_execution_hooks()
    if hooks is not None:
        hooks.on_run_directory(str(run_directory))
    hardware = PiperHardware(
        str(arm_config["channel"]),
        with_gripper=True,
        cancel_event=None if hooks is None else hooks.cancel_event,
        status_callback=_failure_status_callback(failure_context, hooks),
    )
    hardware.xy_trace_path = run_directory / "v1_xy_motion_trace.jsonl"
    if hooks is not None:
        hooks.on_hardware(hardware)
    camera = _create_run_camera(
        hooks,
        serial=str(camera_config["serial"]),
        width=int(camera_config["width"]),
        height=int(camera_config["height"]),
        fps=int(camera_config["fps"]),
        warmup_frames=int(camera_config["warmup_frames"]),
        auto_exposure=camera_config.get("auto_exposure"),
        exposure=camera_config.get("exposure"),
        gain=camera_config.get("gain"),
        start_attempts=int(camera_config.get("start_attempts", 3)),
        frame_timeout_ms=int(camera_config.get("frame_timeout_ms", 2000)),
        start_retry_delay_s=float(
            camera_config.get("start_retry_delay_s", 0.15)
        ),
        frame_callback=lambda image: failure_context.record_frame(
            "D435", image
        ),
    )
    side_camera = None
    if arguments.side_place_servo:
        side_config = config["side_camera"]
        side_camera = _create_run_camera(
            hooks,
            serial=str(side_config["serial"]),
            width=int(side_config.get("width", 640)),
            height=int(side_config.get("height", 480)),
            fps=int(side_config.get("fps", 30)),
            warmup_frames=int(side_config.get("warmup_frames", 20)),
            expected_model="D415",
            role="side camera",
            with_depth=False,
            start_attempts=int(side_config.get("start_attempts", 3)),
            frame_timeout_ms=int(side_config.get("frame_timeout_ms", 2000)),
            start_retry_delay_s=float(
                side_config.get("start_retry_delay_s", 0.15)
            ),
            frame_callback=lambda image: failure_context.record_frame(
                "D415", image
            ),
        )
    run_terminal = _RunTerminal(
        run_directory / "terminal_full.log",
        verbose=arguments.verbose_terminal,
        failure_recorder=failure_context,
    )
    run_terminal.install()
    placement_frame = None
    placement_observation = None
    camera_started = False
    try:
        print(
            "【信息】仅放置验证运行目录：%s" % run_directory,
            flush=True,
        )
        print(
            "【参数】人工装管闭合：空载宽度 %.1f mm，目标宽度 %.1f mm，"
            "effort 上限 %.3f"
            % (
                baseline_width_m * 1000.0,
                grasp_width_m * 1000.0,
                grasp_force_n,
            ),
            flush=True,
        )
        emit_stage("连接并初始化机械臂")
        hardware.connect()
        if side_camera is not None:
            _prewarm_side_camera(side_camera, best_effort=bool(arguments.fake))
        hardware.prepare_gripper(
            int(arm_config["speed_percent"]),
            payload_level=str(arm_config.get("payload", "half")),
            reset_controller=bool(arm_config.get("startup_reset", False)),
        )
        print("【完成】机械臂与夹爪初始化通过。", flush=True)

        emit_stage("张开夹爪并等待人工装管")
        hardware.move_gripper(
            baseline_width_m,
            grasp_force_n,
            float(grasp_config["approach_gripper_tolerance_m"]),
        )
        print(
            "【完成】夹爪已张开至 %.1f mm。"
            % (baseline_width_m * 1000.0),
            flush=True,
        )
        print(
            "【操作】请把试管放在夹爪正中，确认试管在当前开口下"
            "不接触夹爪，并将手完全移出工作区；准备好后按 Enter。"
            "确认前不会闭合夹爪。",
            flush=True,
        )
        try:
            input()
        except (EOFError, KeyboardInterrupt) as error:
            raise RuntimeError(
                "未收到人工装管确认，保持夹爪张开并停止"
            ) from error
        result["manual_load_confirmed"] = True
        emit_stage("记录空载 effort 并闭合夹爪")
        baseline = hardware.measure_gripper_effort_baseline(
            baseline_width_m,
            grasp_force_n,
            timeout_s=float(
                grasp_config.get("grip_effort_baseline_timeout_s", 2.0)
            ),
            required_samples=baseline_required_samples,
            effort_stability_n=effort_stability_n,
        )
        effective_effort_delta_min_n = max(
            effort_delta_min_n,
            effort_noise_multiplier * baseline.spread_n,
        )
        grip_feedback = hardware.close_gripper_for_grasp(
            grasp_width_m,
            grasp_force_n,
            float(grasp_config["grip_feedback_max_m"]),
            minimum_contact_width_m=grasp_contact_minimum_m,
            timeout_s=float(grasp_config["grip_timeout_s"]),
            effort_baseline_n=baseline.force_n,
            effort_delta_min_n=effective_effort_delta_min_n,
            effort_stability_n=effort_stability_n,
            effort_over_limit_tolerance_n=effort_over_limit_tolerance_n,
            required_samples=contact_required_samples,
        )
        result.update(
            {
                "grasp_effort_baseline": baseline.force_n,
                "grasp_effort_baseline_spread": baseline.spread_n,
                "grasp_effort_delta_threshold": effective_effort_delta_min_n,
                "gripper_feedback_m": grip_feedback.width_m,
                "gripper_force_feedback_n": grip_feedback.force_n,
                "gripper_effort_delta": grip_feedback.effort_delta_n,
            }
        )
        print(
            "【完成】人工装管夹持确认：宽度 %.3f mm，残差 %.3f mm，"
            "effort 增量 %.3f。"
            % (
                grip_feedback.width_m * 1000.0,
                grip_feedback.width_residual_m * 1000.0,
                grip_feedback.effort_delta_n,
            ),
            flush=True,
        )

        emit_stage("原地验证持管")
        grip_feedback = hardware.verify_gripper_holding(
            grasp_width_m,
            grasp_force_n,
            float(grasp_config["grip_feedback_max_m"]),
            minimum_width_m=grasp_contact_minimum_m,
            timeout_s=float(grasp_config.get("grip_hold_verify_timeout_s", 2.0)),
            required_samples=contact_required_samples,
            effort_baseline_n=baseline.force_n,
            effort_delta_min_n=effective_effort_delta_min_n,
            effort_stability_n=effort_stability_n,
            effort_over_limit_tolerance_n=effort_over_limit_tolerance_n,
            regrip_width_delta_m=float(
                grasp_config.get("grip_hold_regrip_delta_m", 0.0)
            ),
            regrip_delay_s=float(
                grasp_config.get("grip_hold_regrip_delay_s", 0.4)
            ),
            contact_width_m=grip_feedback.width_m,
            contact_force_n=grip_feedback.force_n,
            hold_width_tolerance_m=hold_width_tolerance_m,
            hold_effort_delta_min_n=hold_effort_delta_min_n,
            hold_force_ratio_min=hold_force_ratio_min,
        )
        inventory_state.record(
            "IN_GRIPPER", "manual-load-contact-verified",
            {
                "width_m": grip_feedback.width_m,
                "effort_delta": grip_feedback.effort_delta_n,
            },
        )
        print("【完成】原地持管复检通过。", flush=True)

        camera.start()
        camera_started = True
        motion_preview_interval_s = max(
            0.05,
            float(grasp_config.get("live_preview_interval_s", 0.10)),
        )
        survey_joints = np.asarray(
            config["survey_seed"]["joint_rad"], dtype=np.float64
        )
        normal_speed = int(arm_config["speed_percent"])
        observation_speed = int(
            arguments.observation_speed_percent
            if arguments.observation_speed_percent is not None
            else normal_speed
        )
        emit_stage("返回全架观察位")
        if observation_speed != normal_speed:
            hardware.robot.set_speed_percent(observation_speed)
        try:
            hardware.move_to_joint_target(
                survey_joints,
                float(arm_config["joint_tolerance_rad"]),
                float(arm_config["joint_timeout_s"]),
                label="manual-load destination observation pose",
                progress_callback=_motion_preview_callback(
                    camera, "MOVING TO PLACE OBSERVATION", arguments.show
                ),
                progress_interval_s=motion_preview_interval_s,
            )
        finally:
            if observation_speed != normal_speed:
                hardware.robot.set_speed_percent(normal_speed)

        offset_start = hardware.snapshot()
        destination_observation_joints = offset_start.joint_rad.copy()
        offset_target_tcp = offset_start.tcp_pose.copy()
        absolute_flange_y = grasp_config.get("place_observation_flange_y_m")
        if absolute_flange_y is not None:
            offset_target_tcp[1] = float(absolute_flange_y)
            observation_offset_xy = (
                offset_target_tcp[:2] - offset_start.tcp_pose[:2]
            )
        else:
            observation_offset_xy = np.asarray(
                grasp_config.get("place_observation_offset_xy_m", [0.0, 0.0]),
                dtype=np.float64,
            )
            offset_target_tcp[:2] += observation_offset_xy
        if (
            observation_offset_xy.shape != (2,)
            or not np.isfinite(observation_offset_xy).all()
            or float(np.linalg.norm(observation_offset_xy)) > 0.050
        ):
            raise RuntimeError(
                "held-tube destination-observation XY offset must contain two "
                "finite values and may not exceed 50 mm"
            )
        if float(np.linalg.norm(observation_offset_xy)) > 1e-6:
            offset_joint_target = solve_inverse_kinematics(
                offset_target_tcp,
                offset_start.joint_rad,
                hardware.robot.fk,
                arm_config["joint_limits_rad"],
                characteristic_length_m=float(
                    teaching_config["jacobian_characteristic_length_m"]
                ),
                position_tolerance_m=float(
                    grasp_config["ik_position_tolerance_m"]
                ),
                orientation_tolerance_rad=float(
                    grasp_config["ik_orientation_tolerance_rad"]
                ),
            )
            offset_condition = hardware.kinematic_condition(
                offset_joint_target,
                float(teaching_config["jacobian_characteristic_length_m"]),
            )
            if offset_condition > float(
                teaching_config["jacobian_condition_max"]
            ):
                raise RuntimeError(
                    "destination-observation offset IK is near singular: "
                    f"condition={offset_condition:.3f}"
                )
            hardware.move_to_joint_target(
                offset_joint_target,
                float(arm_config["joint_tolerance_rad"]),
                float(arm_config["joint_timeout_s"]),
                label="manual-load destination observation XY offset",
                progress_callback=_motion_preview_callback(
                    camera, "ADJUSTING PLACE OBSERVATION", arguments.show
                ),
                progress_interval_s=motion_preview_interval_s,
            )
            destination_observation_joints = np.asarray(
                offset_joint_target, dtype=np.float64
            ).copy()
        hardware.wait_for_tcp_still(
            stable_duration_s=float(
                grasp_config["approach_servo"].get(
                    "precise_settle_duration_s", 0.6
                )
            ),
            translation_span_m=float(
                grasp_config["approach_servo"].get(
                    "precise_settle_translation_span_m", 0.00015
                )
            ),
            orientation_span_rad=float(
                grasp_config["approach_servo"].get(
                    "precise_settle_orientation_span_rad", 0.002
                )
            ),
            timeout_s=float(
                grasp_config["approach_servo"].get(
                    "precise_settle_timeout_s", 5.0
                )
            ),
        )

        emit_stage("识别 Box 2 并确认目标槽为空")
        destination_frame, destination_observation = (
            _capture_destination_observation(
                camera,
                perception_config,
                2,
                str(arguments.place_slot),
                int(camera_config["median_frames"]),
                run_directory,
            )
        )
        destination_overlay = _draw_destination_overlay(
            destination_frame.color,
            destination_observation,
            2,
            str(arguments.place_slot),
        )
        cv2.imwrite(
            str(run_directory / "destination_observation_raw.png"),
            destination_frame.color,
        )
        cv2.imwrite(
            str(run_directory / "destination_observation_overlay.png"),
            destination_overlay,
        )
        _show_destination_preview(
            arguments.show,
            destination_frame.color,
            destination_observation,
            2,
            str(arguments.place_slot),
        )
        destination_payload = {
            "center_px": list(destination_observation.center),
            "cell_quadrilateral_px": (
                destination_observation.cell_quadrilateral.tolist()
            ),
            "rack_quadrilateral_px": (
                destination_observation.rack_quadrilateral.tolist()
            ),
            "occupied": bool(destination_observation.occupied),
            "tube_color_fraction": float(
                destination_observation.tube_color_fraction
            ),
            "square_confidence": float(destination_observation.confidence),
            "corner_count": int(destination_observation.corner_count),
            "inlier_count": int(destination_observation.inlier_count),
        }
        result["destination_observation"] = destination_payload
        if destination_observation.occupied:
            raise RuntimeError(
                "refusing placement because destination 2:%s contains a red "
                "tube" % arguments.place_slot
            )
        print("【完成】Box 2 目标槽为空。", flush=True)

        (
            place_box_teaching,
            place_transit_tcp,
            place_approach_tcp,
            place_release_tcp,
            place_descent_m,
        ) = placement
        place_seed_name, place_seed = nearest_corner_joint_target(
            place_box_teaching, str(arguments.place_slot)
        )
        place_joint_target = solve_inverse_kinematics(
            place_transit_tcp,
            place_seed,
            hardware.robot.fk,
            arm_config["joint_limits_rad"],
            characteristic_length_m=float(
                teaching_config["jacobian_characteristic_length_m"]
            ),
            position_tolerance_m=float(grasp_config["ik_position_tolerance_m"]),
            orientation_tolerance_rad=float(
                grasp_config["ik_orientation_tolerance_rad"]
            ),
        )
        place_condition = hardware.kinematic_condition(
            place_joint_target,
            float(teaching_config["jacobian_characteristic_length_m"]),
        )
        if place_condition > float(teaching_config["jacobian_condition_max"]):
            raise RuntimeError(
                "destination transit IK is near singular: "
                f"condition={place_condition:.3f}"
            )

        emit_stage("前往 Box 2 目标槽高位")
        print(
            "【参数】放置阶段运动速度：%d%%；双相机伺服高度：%.6f m"
            % (place_speed, float(placement[1][2])),
            flush=True,
        )
        hardware.robot.set_speed_percent(place_speed)
        time.sleep(0.1)
        released_width = None
        placement_servo_payload = None
        release_position_snapshots = []
        try:
            hardware.move_to_joint_target(
                place_joint_target,
                float(arm_config["joint_tolerance_rad"]),
                float(grasp_config["direct_high_timeout_s"]),
                label=f"manual-load place transit 2:{arguments.place_slot}",
                progress_callback=_motion_preview_callback(
                    camera, "MOVING TO PLACE TARGET", arguments.show
                ),
                progress_interval_s=motion_preview_interval_s,
            )
            if arguments.side_place_servo:
                print(
                    "【参数】放置分轴视觉伺服速度：%d%%" % place_servo_speed,
                    flush=True,
                )
                hardware.robot.set_speed_percent(place_servo_speed)
                placement_servo_payload = _align_split_axis_placement(
                    hardware,
                    camera,
                    side_camera,
                    config,
                    perception_config,
                    grasp_config,
                    arm_config,
                    run_directory,
                    2,
                    str(arguments.place_slot),
                    place_base_row_axis,
                    place_base_column_axis,
                    side_place_tolerance_px,
                    bool(arguments.show),
                    place_transit_tcp,
                    place_approach_tcp,
                    place_release_tcp,
                    servo_speed_percent=place_servo_speed,
                    best_effort=bool(arguments.fake),
                    )
                if arguments.fake and placement_servo_payload["use_saved_target"]:
                    _apply_fake_saved_placement_target(
                        hardware, config, 2, str(arguments.place_slot),
                        arm_config, grasp_config,
                        place_transit_tcp, place_approach_tcp, place_release_tcp,
                    )
                if arguments.place_servo_only and not arguments.fake:
                    result.update(
                        {
                            "outcome": "PASS",
                            "mode": "manual-load-split-axis-servo-only",
                            "placement_servo": placement_servo_payload,
                            "stopped_after_servo": True,
                        }
                    )
                    print(
                        "【完成】人工装管双相机分轴伺服通过；保持"
                        "夹持并停在对准位。",
                        flush=True,
                    )
                    return 0
                hardware.robot.set_speed_percent(place_speed)
                if not entry_settings(config).get("enabled", False):
                    hardware.move_to_tcp_target(
                        place_approach_tcp,
                        float(arm_config["motion_position_tolerance_m"]),
                        float(arm_config.get("place_approach_timeout_s", 3.0)),
                        stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                        orientation_tolerance_rad=float(
                            arm_config["motion_orientation_tolerance_rad"]
                        ),
                        completion_fraction=float(arm_config["motion_completion_fraction"]),
                        label="manual-load split-axis approach descent",
                        linear=True,
                        placement_approach=True,
                        progress_callback=_motion_preview_callback(
                            camera, "PLACE APPROACH DESCENT", arguments.show
                        ),
                        progress_interval_s=motion_preview_interval_s,
                    )
            else:
                (
                    placement_frame,
                    placement_observation,
                    place_servo_tcp,
                    placement_servo_payload,
                ) = _align_d435_placement(
                    hardware,
                    camera,
                    perception_config,
                    grasp_config,
                    arm_config,
                    run_directory,
                    2,
                    str(arguments.place_slot),
                    float(place_servo_z),
                    bool(arguments.show),
                    motion_preview_interval_s,
                    place_transit_tcp,
                    place_approach_tcp,
                    place_release_tcp,
                )
                if arguments.place_servo_only:
                    result.update(
                        {
                            "outcome": "PASS",
                            "mode": "manual-load-place-servo-only",
                            "placement_servo": placement_servo_payload,
                            "stopped_after_servo": True,
                        }
                    )
                    print(
                        "【完成】仅放置视觉伺服通过；保持夹持并停在"
                        "对准位。",
                        flush=True,
                    )
                    return 0
                if float(place_servo_tcp[2]) > float(
                    place_approach_tcp[2]
                ) + float(arm_config["motion_position_tolerance_m"]):
                    hardware.move_to_tcp_target(
                        place_approach_tcp,
                        float(arm_config["motion_position_tolerance_m"]),
                        float(arm_config.get("place_approach_timeout_s", 3.0)),
                        stable_delta_m=float(
                            arm_config["motion_stable_delta_m"]
                        ),
                        orientation_tolerance_rad=float(
                            arm_config["motion_orientation_tolerance_rad"]
                        ),
                        completion_fraction=float(
                            arm_config["motion_completion_fraction"]
                        ),
                        label="manual-load post-servo approach descent",
                        linear=True,
                        placement_approach=True,
                        progress_callback=_motion_preview_callback(
                            camera,
                            "PLACE APPROACH DESCENT",
                            arguments.show,
                        ),
                        progress_interval_s=motion_preview_interval_s,
                    )
            released_width = _release_and_retreat_placement(
                hardware,
                camera,
                arm_config,
                grasp_config,
                gripper_config,
                place_release_tcp,
                place_transit_tcp,
                bool(arguments.show),
                motion_preview_interval_s,
                on_release_attempt=lambda: inventory_state.record(
                    "UNKNOWN", "gripper-release-command-started"
                ),
                on_released=lambda width: inventory_state.record(
                    "RELEASED_UNVERIFIED", "gripper-open-feedback",
                    {"width_m": width},
                ),
                on_release_pose=release_position_snapshots.append,
                entry_guard=(
                    lambda: guarded_entry_descent(
                        hardware, side_camera, camera, config, perception_config,
                        2, str(arguments.place_slot), arm_config, place_release_tcp,
                        run_directory / "placement_entry",
                    )
                ) if arguments.side_place_servo and entry_settings(config).get(
                    "enabled", False
                ) else None,
            )
        finally:
            hardware.robot.set_speed_percent(normal_speed)
            time.sleep(0.1)

        emit_stage("验证试管已放入目标槽")
        hardware.move_to_joint_target(
            destination_observation_joints,
            float(arm_config["joint_tolerance_rad"]),
            float(arm_config["joint_timeout_s"]),
            label="manual-load post-placement verification pose",
            progress_callback=_motion_preview_callback(
                camera, "VERIFYING PLACEMENT", arguments.show
            ),
            progress_interval_s=motion_preview_interval_s,
        )
        verification_frame, verification_observation = (
            _confirm_destination_occupied(
                camera,
                perception_config,
                2,
                str(arguments.place_slot),
                int(camera_config["median_frames"]),
                run_directory,
            )
        )
        inventory_state.record(
            "PLACED_VERIFIED", "destination-occupied-after-release",
            {
                "center_px": list(verification_observation.center),
                "tube_color_fraction": float(
                    verification_observation.tube_color_fraction
                ),
            },
        )
        result["successful_positions"]["place_recorded"] = _record_successful_position(
            position_memory, place_position_context, release_position_snapshots[-1],
            run_directory, {
                "destination_was_empty": destination_payload["occupied"] is False,
                "release_verified": True,
                "destination_occupied_verified": bool(verification_observation.occupied),
                "released_width_m": released_width,
                "destination_center_px": list(verification_observation.center),
                "destination_tube_color_fraction": float(
                    verification_observation.tube_color_fraction
                ),
                "entry_guard_used": bool(entry_settings(config).get("enabled", False))
                and bool(arguments.side_place_servo),
                "entry_descent_verified": config.get("side_camera", {}).get(
                    "servo", {}).get("_entry_descent_verified", False) is True,
            },
        )
        cv2.imwrite(
            str(run_directory / "post_place_verification_overlay.png"),
            _draw_destination_overlay(
                verification_frame.color,
                verification_observation,
                2,
                str(arguments.place_slot),
            ),
        )
        if not np.allclose(
            destination_observation_joints,
            survey_joints,
            atol=float(arm_config["joint_tolerance_rad"]),
            rtol=0.0,
        ):
            emit_stage("返回全架观察位")
            hardware.move_to_joint_target(
                survey_joints,
                float(arm_config["joint_tolerance_rad"]),
                float(arm_config["joint_timeout_s"]),
                label="manual-load final observation pose",
                progress_callback=_motion_preview_callback(
                    camera, "RETURNING TO OBSERVATION", arguments.show
                ),
                progress_interval_s=motion_preview_interval_s,
            )
        result.update(
            {
                "outcome": "PASS",
                "placement_servo": placement_servo_payload,
                "transit_tcp_pose": place_transit_tcp.tolist(),
                "approach_tcp_pose": place_approach_tcp.tolist(),
                "release_tcp_pose": place_release_tcp.tolist(),
                "descent_m": place_descent_m,
                "released_width_m": released_width,
                "kinematic_condition": place_condition,
                "post_place_verification": {
                    "occupied": bool(verification_observation.occupied),
                    "tube_color_fraction": float(
                        verification_observation.tube_color_fraction
                    ),
                    "center_px": list(verification_observation.center),
                },
                "returned_to_observation": True,
            }
        )
        print(
            "【完成】仅放置流程通过：Box 2 槽位 %s。"
            % arguments.place_slot,
            flush=True,
        )
        if not arguments.side_place_servo:
            _show_placement_servo_preview(
                bool(arguments.show),
                placement_frame.color,
                placement_observation,
                f"PLACE PASS 2:{arguments.place_slot}",
                block=True,
            )
        return 0
    except Exception as error:
        result["reason"] = str(error)
        result["failure_cleanup_action"] = "no_motion_commands"
        classification = classify_failure(str(error), result, inventory_state.state)
        result["failure"] = classification.as_dict()
        print(
            "【失败】仅放置流程已安全停止（%s）：%s；未执行自动开夹、"
            "闭夹或回撤。"
            % (classification.label_zh, error),
            flush=True,
        )
        result["failure_context"] = _save_failure_context(
            failure_context,
            error,
            result,
            extra={
                "placement_frame_available": placement_frame is not None,
                "placement_observation_available": (
                    placement_observation is not None
                ),
                "hardware_snapshot": _failure_hardware_snapshot(hardware),
                "failure_classification": classification.as_dict(),
            },
        )
        return 1
    finally:
        try:
            result["inventory_state"] = inventory_state.state
            result["diagnostic_images"] = sorted(
                str(path.relative_to(run_directory))
                for path in run_directory.rglob("*.png")
            )
            result["diagnostic_csv"] = sorted(
                str(path.relative_to(run_directory))
                for path in run_directory.rglob("*.csv")
            )
            (run_directory / "result.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if camera_started:
                camera.stop()
            if side_camera is not None:
                side_camera.stop()
            if arguments.show:
                cv2.destroyAllWindows()
            hardware.disconnect()
            if hooks is not None:
                hooks.on_hardware(None)
        finally:
            run_terminal.close()


def run(
    arguments: argparse.Namespace,
    hooks=None,
    *,
    run_directory: Path | None = None,
) -> int:
    """Run the existing pipeline with optional non-invasive GUI hooks."""
    if arguments.place_servo_only:
        arguments = argparse.Namespace(**vars(arguments))
        arguments.auto_retry = False
    with installed_execution_hooks(hooks):
        if arguments.place_only:
            return _run_place_only_impl(arguments, run_directory=run_directory)
        return _run_impl(arguments, run_directory=run_directory)


def main() -> int:
    """CLI entry point."""
    try:
        return run(build_parser().parse_args())
    except Exception as error:
        print(f"【失败】程序启动失败：{error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
