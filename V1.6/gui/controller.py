"""Threaded operation controller used by the Tk GUI."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
import io
import json
from pathlib import Path
import queue
import shlex
import sys
import threading
import time
import traceback

import numpy as np

from wrist_tube_sorter.configuration import DEFAULT_CONFIG, load_config
from wrist_tube_sorter.execution_hooks import ExecutionCancelled, ExecutionHooks
from wrist_tube_sorter.grasp_interpolated import build_parser, run as run_grasp
from wrist_tube_sorter.learned_tracker import (
    DEFAULT_TAPIR_CHECKPOINT,
    preload_tapir_tracker,
)
from wrist_tube_sorter.piper_hardware import PiperHardware
from wrist_tube_sorter.tracking_worker import tracking_worker
from wrist_tube_sorter.retry_session import RetrySessionRecorder
from .inventory import InventoryStore
from .camera_preview import CameraPreviewService, PreviewMailbox


# GUI-only execution defaults.  Keep these explicit here so launching the
# desktop application does not change the defaults of the existing CLI.
GUI_SERVO_Z_M = 0.21
GUI_SERVO_START_ERROR_MAX_PX = 100.0
GUI_SERVO_Z_BOX_2_M = 0.23
GUI_PLACE_APPROACH_Z_M = 0.20
GUI_OBSERVATION_SPEED_PERCENT = 40


@dataclass(frozen=True)
class GuiGraspOptions:
    """Per-run grasp/place overrides supplied when the GUI is launched."""

    servo_z: float | None = GUI_SERVO_Z_M
    servo_start_error_max_px: float | None = GUI_SERVO_START_ERROR_MAX_PX
    servo_max_steps: int | None = None
    servo_tolerance_px: float | None = None
    servo_xy_step_mm: float | None = None
    servo_gripper_width_mm: float | None = None
    pre_descent_gripper_width_mm: float | None = None
    speed_percent: int | None = None
    observation_speed_percent: int | None = GUI_OBSERVATION_SPEED_PERCENT
    place_servo_speed_percent: int | None = None
    grasp_travel_speed_percent: int | None = None
    tracking_method: str | None = None
    tracking_min_fps: float | None = None
    grasp_descent_mm: float | None = 16.0
    grasp_width_mm: float | None = None
    grasp_force_n: float | None = None
    place_descent_mm: float | None = None
    place_release_z: float | None = None
    place_high_z: float | None = None
    place_approach_z: float | None = GUI_PLACE_APPROACH_Z_M
    servo_z_box_2: float | None = GUI_SERVO_Z_BOX_2_M
    side_place_servo_z: float | None = None
    side_place_tolerance_px: float | None = None
    d415_grid_mode: str | None = None
    place_perception: str | None = None
    place_wrist_model: str | None = None
    place_side_model: str | None = None
    place_grid_backend: str | None = None
    place_tube_backend: str | None = None
    place_deeplsd_checkpoint: str | None = None
    place_deeplsd_repo: str | None = None
    place_perception_device: str | None = None
    place_grid_device: str | None = None
    place_min_confidence: float | None = None
    place_max_inference_ms: float | None = None
    side_place_xy_tolerance_mm: float | None = None
    side_place_z_tolerance_mm: float | None = None
    place_entry_projection: bool | None = None
    no_place_servo: bool = False
    side_place_servo: bool = False
    auto_retry_enabled: bool = False
    max_retries: int = 0
    place_servo_only: bool = False
    fake: bool = False

    def append_cli_arguments(
        self, arguments: list[str], target_box: str
    ) -> None:
        """Append only configured overrides accepted by the existing CLI."""
        values = (
            ("--servo-z", self.servo_z),
            ("--servo-start-error-max-px", self.servo_start_error_max_px),
            ("--servo-max-steps", self.servo_max_steps),
            ("--servo-tolerance-px", self.servo_tolerance_px),
            ("--servo-xy-step-mm", self.servo_xy_step_mm),
            ("--servo-gripper-width-mm", self.servo_gripper_width_mm),
            ("--pre-descent-gripper-width-mm", self.pre_descent_gripper_width_mm),
            ("--speed-percent", self.speed_percent),
            ("--observation-speed-percent", self.observation_speed_percent),
            ("--place-servo-speed-percent", self.place_servo_speed_percent),
            (
                "--grasp-travel-speed-percent",
                self.grasp_travel_speed_percent,
            ),
            ("--tracking-method", self.tracking_method),
            ("--tracking-min-fps", self.tracking_min_fps),
            ("--grasp-descent-mm", self.grasp_descent_mm),
            ("--grasp-width-mm", self.grasp_width_mm),
            ("--grasp-force-n", self.grasp_force_n),
            ("--place-descent-mm", self.place_descent_mm),
            ("--place-release-z", self.place_release_z),
            ("--place-high-z", self.place_high_z),
            ("--d415-grid-mode", self.d415_grid_mode),
            ("--place-perception", self.place_perception),
            ("--place-wrist-model", self.place_wrist_model),
            ("--place-side-model", self.place_side_model),
            ("--place-grid-backend", self.place_grid_backend),
            ("--place-tube-backend", self.place_tube_backend),
            ("--place-deeplsd-checkpoint", self.place_deeplsd_checkpoint),
            ("--place-deeplsd-repo", self.place_deeplsd_repo),
            ("--place-perception-device", self.place_perception_device),
            ("--place-grid-device", self.place_grid_device),
            ("--place-min-confidence", self.place_min_confidence),
            ("--place-max-inference-ms", self.place_max_inference_ms),
            ("--side-place-xy-tolerance-mm", self.side_place_xy_tolerance_mm),
            ("--side-place-z-tolerance-mm", self.side_place_z_tolerance_mm),
            (
                "--place-approach-z",
                None if self.place_release_z is not None
                and self.place_approach_z == GUI_PLACE_APPROACH_Z_M
                else self.place_approach_z,
            ),
        )
        for flag, value in values:
            if value is not None:
                arguments.extend((flag, str(value)))
        if (
            int(target_box) == 2
            and self.servo_z_box_2 is not None
            and not self.no_place_servo
            and not self.side_place_servo
        ):
            arguments.extend(("--servo-z-box-2", str(self.servo_z_box_2)))
        if self.no_place_servo:
            arguments.append("--no-place-servo")
        if self.side_place_servo:
            arguments.append("--side-place-servo")
            if self.side_place_servo_z is not None:
                arguments.extend(("--side-place-servo-z", str(self.side_place_servo_z)))
            if self.side_place_tolerance_px is not None:
                arguments.extend(
                    ("--side-place-tolerance-px", str(self.side_place_tolerance_px))
                )
        if self.place_entry_projection is not None:
            arguments.append(
                "--place-entry-projection" if self.place_entry_projection
                else "--no-place-entry-projection"
            )
        if self.place_servo_only:
            arguments.append("--place-servo-only")
        if self.fake:
            arguments.append("--fake")


class _QueueWriter(io.TextIOBase):
    def __init__(self, callback, mirror=None, concise=False, log_file=None,
                 hide_diagnostics=False) -> None:
        from .log_visibility import GuiLogVisibility

        self.visibility = GuiLogVisibility(hide_diagnostics)
        self.log_file = log_file
        self.concise = concise
        self.in_traceback = False
        self.callback = callback
        self.mirror = mirror
        self.pending = ""

    def write(self, value: str) -> int:
        if self.mirror is not None:
            self.mirror.write(value)
        if self.log_file is not None:
            self.log_file.write(value)
        self.pending += str(value)
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            if line.strip():
                self._deliver(line)
        return len(value)

    def _deliver(self, line):
        if "Traceback (" in line:
            self.in_traceback = True
        if line.startswith(("【阶段】", "[阶段]")):
            self.in_traceback = False
        visible = (
            not self.concise
            or self.in_traceback
            or any(
                marker in line
                for marker in (
                    "【",
                    "[阶段]",
                    "ERROR",
                    "Error",
                    "FAILED",
                    "FAIL",
                    "REFUSED",
                    "失败",
                    "拒绝",
                    "错误",
                    "警告",
                )
            )
        )
        if visible and self.visibility.allow(line):
            self.callback(line)

    def flush(self) -> None:
        if self.pending.strip():
            self._deliver(self.pending.rstrip())
        self.pending = ""
        if self.mirror is not None:
            self.mirror.flush()
        if self.log_file is not None:
            self.log_file.flush()


class GuiController:
    """Serialize hardware jobs and deliver worker events to the Tk thread."""

    def __init__(
        self,
        inventory: InventoryStore,
        config_path: str | Path = DEFAULT_CONFIG,
        grasp_options: GuiGraspOptions | None = None,
    ) -> None:
        self.inventory = inventory
        self.config_path = str(Path(config_path).expanduser().resolve())
        self.grasp_options = grasp_options or GuiGraspOptions()
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._backend_jobs: queue.Queue = queue.Queue()
        self._backend_lock = threading.Lock()
        self._operation_active = threading.Event()
        self._cancel_event = threading.Event()
        self._hardware = None
        self._hardware_lock = threading.Lock()
        self._pending_move: tuple[str, str, str, str, str] | None = None
        self._tapir_preload_started = False
        self._tapir_preload_ready = threading.Event()
        self._tapir_preload_error: Exception | None = None
        self.previews = PreviewMailbox()
        self._camera_service: CameraPreviewService | None = None

    @property
    def busy(self) -> bool:
        return self._operation_active.is_set()

    def _submit_backend_job(self, operation) -> None:
        """Serialize robot jobs; the persistent TAPIR worker owns model work."""
        with self._backend_lock:
            if self._worker is None or not self._worker.is_alive():
                def worker() -> None:
                    while True:
                        job = self._backend_jobs.get()
                        try:
                            job()
                        except Exception:
                            self._put("log", traceback.format_exc())
                        finally:
                            self._backend_jobs.task_done()

                self._worker = threading.Thread(
                    target=worker,
                    name="piper-gui-backend",
                    daemon=True,
                )
                self._worker.start()
            self._backend_jobs.put(operation)

    def _put(self, kind: str, payload: object) -> None:
        if kind in ("preview", "global_preview"):
            role = "D435" if kind == "preview" else "D415"
            self.previews.publish(role, payload, annotated=True)
            return
        self.events.put((kind, payload))

    def start_camera_preview(self) -> None:
        """Start read-only live streams; jobs borrow these same owners."""
        if self._camera_service is None:
            def status(role, connected, reason):
                self._put("camera_status", {
                    "role": role, "connected": connected, "reason": reason,
                })
                if reason:
                    self._put("log", f"【相机】{role} 预览不可用：{reason}")

            self._camera_service = CameraPreviewService(
                load_config(self.config_path), self.previews.publish, status,
                include_frame_numbers=True,
            )
        self._camera_service.start()

    def close_camera_preview(self) -> None:
        if self._camera_service is not None:
            self._camera_service.close()

    @property
    def cameras_closed(self) -> bool:
        return self._camera_service is None or self._camera_service.closed

    def set_speed_options(
        self, speed_percent, observation_speed_percent, place_servo_speed_percent
    ) -> None:
        """Validate and apply speeds only between complete operations."""
        if self.busy:
            raise RuntimeError("任务执行中无法修改速度")
        for value, maximum, label in (
            (speed_percent, 30, "抓放速度"),
            (observation_speed_percent, 40, "观察速度"),
            (place_servo_speed_percent, 30, "放置伺服速度"),
        ):
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool)
                or not 1 <= value <= maximum
            ):
                raise ValueError(f"{label}必须为 1–{maximum}% 的整数或配置默认值")
        self.grasp_options = replace(
            self.grasp_options,
            speed_percent=speed_percent,
            observation_speed_percent=observation_speed_percent,
            place_servo_speed_percent=place_servo_speed_percent,
            grasp_travel_speed_percent=(
                self.grasp_options.grasp_travel_speed_percent
                if speed_percent is None else None
            ),
        )

    def set_grid_mode(self, mode: str) -> None:
        """Switch divider sources only between complete operations."""
        if self.busy:
            raise RuntimeError("任务执行中无法修改 D415 分割线模式")
        if mode not in ("fixed", "dynamic"):
            raise ValueError("D415 分割线模式必须为 fixed 或 dynamic")
        self.grasp_options = replace(self.grasp_options, d415_grid_mode=mode)

    def _set_hardware(self, hardware) -> None:
        with self._hardware_lock:
            self._hardware = hardware

    def start_tapir_preload(self) -> None:
        """Warm TAPIR once for this GUI process, without blocking Tk."""
        if self._tapir_preload_started:
            return
        options = self.grasp_options
        if options.tracking_method not in (None, "tapir"):
            self._tapir_preload_ready.set()
            return
        self._tapir_preload_started = True

        def preload() -> None:
            try:
                config = load_config(self.config_path)
                follow = dict(config["grasp"]["target_follow"])
                tracking_method = str(
                    options.tracking_method
                    or follow.get("tracking_method", "optical-flow")
                )
                if tracking_method != "tapir":
                    self._tapir_preload_ready.set()
                    return
                tapir_config = dict(follow.get("tapir") or {})
                if options.tracking_min_fps is not None:
                    tapir_config["minimum_fps"] = float(
                        options.tracking_min_fps
                    )
                model_path = tapir_config.get(
                    "checkpoint_path", DEFAULT_TAPIR_CHECKPOINT
                )
                camera = config["camera"]
                image_shape = (
                    int(camera["height"]),
                    int(camera["width"]),
                    3,
                )
                stage = "【阶段】预加载 TAPIR 并检查 GPU 实时性能"
                self._put("stage", "预加载 TAPIR 并检查 GPU 实时性能")
                self._put("log", stage)
                print(stage, flush=True)
                tracker, fps, loaded_now = tracking_worker().call(
                    lambda: preload_tapir_tracker(model_path, tapir_config, image_shape)
                )
                if loaded_now:
                    message = (
                        "【完成】TAPIR 已就绪：%s，%.2f FPS；后续抓取将复用"
                        % (tracker.device_description, fps)
                    )
                else:
                    message = (
                        "【信息】复用已预加载 TAPIR：%s，%.2f FPS"
                        % (tracker.device_description, fps)
                    )
                self._put("log", message)
                self._put("stage", "TAPIR 已就绪（后续任务复用）")
                print(message, flush=True)
            except Exception as error:  # report on the Tk thread, never crash it
                self._tapir_preload_error = error
                message = f"【失败】TAPIR GUI 预加载失败：{error}"
                self._put("log", message)
                self._put("stage", "TAPIR 预加载失败")
                print(message, flush=True)
            finally:
                self._tapir_preload_ready.set()

        self._submit_backend_job(preload)

    def _wait_for_tapir_preload(self) -> None:
        """Ensure a grasp never starts while GUI TAPIR loading is incomplete."""
        if not self._tapir_preload_started:
            return
        if not self._tapir_preload_ready.wait(timeout=300.0):
            raise RuntimeError("等待 GUI TAPIR 预加载超时")
        if self._tapir_preload_error is not None:
            raise RuntimeError(
                f"GUI TAPIR 预加载失败：{self._tapir_preload_error}"
            ) from self._tapir_preload_error

    def _hooks(self) -> ExecutionHooks:
        return ExecutionHooks(
            on_stage=lambda stage: self._put("stage", stage),
            on_log=lambda line: self._put("log", line),
            on_status=lambda status: self._put("status", status),
            on_preview=lambda image: self._put("preview", image),
            on_preview_frame=lambda image, timestamp, number: self.previews.publish(
                "D435", image, timestamp, number, annotated=True
            ),
            on_global_preview=lambda image: self._put(
                "global_preview", image
            ),
            on_inventory_observation=self._sync_inventory_observation,
            on_hardware=self._set_hardware,
            on_run_directory=lambda path: self._put("run_directory", path),
            camera_factory=(
                None if self._camera_service is None
                else lambda **settings: self._camera_service.borrow(
                    cancel_event=self._cancel_event, **settings
                )
            ),
            cancel_event=self._cancel_event,
        )

    def _sync_inventory_observation(self, observed) -> None:
        """Persist a verified camera occupancy scan in the worker thread."""
        summary = self.inventory.reconcile_occupancy(observed)
        self._put("inventory_updated", summary)
        print(
            "Inventory observation sync: cleared=%d restored=%d "
            "unknown_added=%d unknown_total=%d unchanged=%d"
            % (
                summary["cleared"],
                summary["restored"],
                summary.get("unknown_added", 0),
                summary.get("unknown_total", 0),
                summary["unchanged"],
            ),
            flush=True,
        )
        if summary.get("unknown_slots"):
            print(
                "Inventory observation unknown slots: "
                + ", ".join(summary["unknown_slots"]),
                flush=True,
            )
        if self._pending_move is not None:
            source_box, source_slot, target_box, target_slot, expected = (
                self._pending_move
            )
            current = self.inventory.validate_move(
                source_box,
                source_slot,
                target_box,
                target_slot,
            )
            if current != expected:
                raise RuntimeError(
                    "观察位同步后抓取目标的试管编号发生变化，已停止执行"
                )

    def start_sort(
        self,
        source_box: str,
        source_slot: str,
        target_box: str,
        target_slot: str,
        auto_retry_enabled: bool | None = None,
        max_retries: int | None = None,
        place_servo_only: bool | None = None,
    ) -> str:
        """Validate and start one grasp/place run, optionally with retries."""
        if self.busy:
            raise RuntimeError("已有机械臂任务正在执行")
        tube_id = self.inventory.validate_move(
            source_box, source_slot, target_box, target_slot
        )
        stop_after_servo = (
            self.grasp_options.place_servo_only if place_servo_only is None
            else bool(place_servo_only)
        )
        if stop_after_servo and int(target_box) != 2:
            raise ValueError("抓取并对准后结束模式需要目的盒 02")
        options = replace(self.grasp_options, place_servo_only=stop_after_servo)
        if stop_after_servo:
            options = replace(
                options, no_place_servo=False, side_place_servo=True,
                place_entry_projection=False,
            )
        retry_enabled = (
            self.grasp_options.auto_retry_enabled
            if auto_retry_enabled is None
            else bool(auto_retry_enabled)
        )
        retry_limit = int(
            self.grasp_options.max_retries
            if max_retries is None
            else max_retries
        )
        if stop_after_servo:
            retry_enabled = False
            retry_limit = 0
        if retry_limit < 0:
            raise ValueError("自动重试次数不能为负数")

        def operation(hooks: ExecutionHooks) -> None:
            self._wait_for_tapir_preload()
            config = load_config(self.config_path)
            session = None
            if retry_enabled:
                session = RetrySessionRecorder(
                    config["results_root"],
                    f"{source_box}:{source_slot}",
                    f"{target_box}:{target_slot}",
                    tube_id,
                )
                print(
                    "【自动重试】会话目录：%s；最大重试次数：%s"
                    % (
                        session.directory,
                        "无限" if retry_limit == 0 else retry_limit,
                    ),
                    flush=True,
                )
            attempt = 0
            base_run_directory_callback = hooks.on_run_directory
            while True:
                hooks.check_cancelled()
                attempt += 1
                run_directory_holder = {"path": None}

                def capture_run_directory(path) -> None:
                    run_directory_holder["path"] = str(path)
                    base_run_directory_callback(path)

                hooks.on_run_directory = capture_run_directory
                cli_arguments = [
                    "--config",
                    self.config_path,
                    "--box",
                    str(int(source_box)),
                    "--slot",
                    source_slot,
                    "--place-box",
                    str(int(target_box)),
                    "--place-slot",
                    target_slot,
                ]
                options.append_cli_arguments(
                    cli_arguments, target_box
                )
                if retry_enabled and "--auto-retry" not in cli_arguments:
                    cli_arguments.append("--auto-retry")
                    cli_arguments.extend(("--max-retries", str(retry_limit)))
                arguments = build_parser().parse_args(cli_arguments)
                print(
                    "GUI grasp/place arguments: "
                    + shlex.join(cli_arguments),
                    flush=True,
                )
                try:
                    if session is None:
                        code = run_grasp(arguments, hooks=hooks)
                    else:
                        code = run_grasp(
                            arguments, hooks=hooks,
                            run_directory=session.attempts_root / str(attempt),
                        )
                except ExecutionCancelled:
                    if session is not None:
                        session.finish("stopped", "operator stop")
                    raise
                except Exception as error:
                    if session is not None:
                        session.record_attempt(
                            attempt,
                            run_directory_holder["path"],
                            {},
                            exception=str(error),
                        )
                        session.finish("failed", str(error))
                    raise
                hooks.check_cancelled()
                run_directory = run_directory_holder["path"]
                result = {}
                if run_directory is not None:
                    result_path = Path(run_directory) / "result.json"
                    try:
                        result = json.loads(
                            result_path.read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError):
                        result = {}
                if session is not None:
                    session.record_attempt(attempt, run_directory, result)
                if code == 0:
                    if stop_after_servo:
                        # The tube is still held; a placement commit would
                        # falsely record it as released into the target slot.
                        return
                    committed = self.inventory.commit_move(
                        source_box,
                        source_slot,
                        target_box,
                        target_slot,
                        expected_tube_id=tube_id,
                    )
                    if committed != tube_id:
                        if session is not None:
                            session.finish(
                                "failed", "执行期间库存发生变化"
                            )
                        raise RuntimeError(
                            "执行期间库存发生变化，未能确认移动的试管编号"
                        )
                    if session is not None:
                        session.finish("success")
                    return
                if not retry_enabled:
                    failure_label = (result.get("failure") or {}).get(
                        "label_zh", "未分类运行失败"
                    )
                    failure_code = (result.get("failure") or {}).get(
                        "code", "unknown_runtime"
                    )
                    raise RuntimeError(
                        "现有抓取-放置程序返回 FAIL（%s/%s）：%s"
                        % (
                            failure_label,
                            failure_code,
                            result.get(
                                "reason", "请检查状态和结果目录"
                            ),
                        )
                    )
                recovery = result.get("recovery_result") or {}
                retry_eligible = bool(
                    recovery.get("retry_eligible")
                    and recovery.get("succeeded")
                )
                if not retry_eligible:
                    reason = result.get("reason") or "失败状态不允许自动恢复"
                    failure_label = (result.get("failure") or {}).get(
                        "label_zh", "未分类运行失败"
                    )
                    if session is not None:
                        session.finish("failed", str(reason))
                    raise RuntimeError(
                        "自动重试已停止（%s）：%s" % (failure_label, reason)
                    )
                retries_used = attempt - 1
                if retry_limit and retries_used >= retry_limit:
                    reason = "达到自动重试次数上限"
                    if session is not None:
                        session.finish("max_retries", reason)
                    raise RuntimeError("自动重试已停止：%s" % reason)
                category = (result.get("failure") or {}).get(
                    "label_zh", "可恢复失败"
                )
                print(
                    "【自动重试】第 %d 次尝试失败（%s），恢复已完成，"
                    "返回观察位后重新执行。"
                    % (attempt, category),
                    flush=True,
                )

        self._pending_move = (
            source_box,
            source_slot,
            target_box,
            target_slot,
            tube_id,
        )
        self._start_worker(
            "抓取并放置对准" if stop_after_servo else "抓取-放置",
            operation, place_servo_only=stop_after_servo,
        )
        return tube_id

    def start_home(self) -> None:
        """Move to verified all-zero joint home in the worker thread."""
        self._start_worker(
            "回零位", lambda hooks: self._run_pose(hooks, np.zeros(6), "零位")
        )

    def start_observation(self) -> None:
        """Move to observation, scan both racks, and reconcile inventory."""

        def operation(hooks: ExecutionHooks) -> None:
            cli_arguments = [
                "--config",
                self.config_path,
                "--box",
                "1",
                "--slot",
                "A1",
                "--observation-only",
            ]
            if self.grasp_options.observation_speed_percent is not None:
                cli_arguments.extend((
                    "--observation-speed-percent",
                    str(self.grasp_options.observation_speed_percent),
                ))
            arguments = build_parser().parse_args(cli_arguments)
            code = run_grasp(arguments, hooks=hooks)
            hooks.check_cancelled()
            if code != 0:
                raise RuntimeError("观察位库存扫描返回 FAIL，请检查日志")

        self._start_worker("观察位检查", operation)

    def _run_pose(self, hooks: ExecutionHooks, target, label: str) -> None:
        config = load_config(self.config_path)
        arm = config["arm"]
        gripper = config["gripper"]
        hardware = PiperHardware(
            str(arm["channel"]),
            with_gripper=True,
            cancel_event=hooks.cancel_event,
            status_callback=hooks.on_status,
        )
        hooks.on_hardware(hardware)
        try:
            hooks.on_stage("连接机械臂")
            hardware.connect()
            hooks.on_stage("机械臂初始化")
            hardware.prepare_gripper(
                int(arm["speed_percent"]),
                payload_level=str(arm.get("payload", "half")),
                reset_controller=bool(arm.get("startup_reset", False)),
            )
            hooks.on_stage("验证夹爪全开")
            hardware.move_gripper(
                float(gripper["open_m"]),
                float(gripper["force_n"]),
                float(gripper["open_tolerance_m"]),
            )
            hooks.on_stage(f"前往{label}")
            hardware.move_to_joint_target(
                target,
                float(arm["joint_tolerance_rad"]),
                float(arm["joint_timeout_s"]),
                label=label,
            )
            hooks.on_stage(f"{label}已验证")
        finally:
            hardware.disconnect()
            hooks.on_hardware(None)

    def _start_worker(self, action: str, operation, *, place_servo_only=False) -> None:
        if self.busy:
            raise RuntimeError("已有机械臂任务正在执行")
        self._cancel_event = threading.Event()
        hooks = self._hooks()
        self._operation_active.set()

        def target() -> None:
            hide_diagnostics = bool(self.grasp_options.fake)
            stdout_writer = _QueueWriter(
                hooks.on_log, sys.stdout, concise=True,
                hide_diagnostics=hide_diagnostics,
            )
            stderr_writer = _QueueWriter(
                hooks.on_log, sys.stderr, concise=True,
                hide_diagnostics=hide_diagnostics,
            )
            log_file = None
            success = False
            cancelled = False
            reason = None
            try:
                try:
                    log_directory = (
                        Path(self.config_path).parent.parent / "results" / "gui_logs"
                    )
                    log_directory.mkdir(parents=True, exist_ok=True)
                    log_path = log_directory / (str(time.time_ns()) + ".log")
                    log_file = log_path.open("w", encoding="utf-8")
                    stdout_writer.log_file = stderr_writer.log_file = log_file
                    hooks.on_log("完整任务日志：%s" % log_path)
                except OSError as error:
                    hooks.on_log("【警告】任务日志未创建，完整输出保留在终端：%s" % error)
                with redirect_stdout(stdout_writer), redirect_stderr(stderr_writer):
                    operation(hooks)
                success = True
            except ExecutionCancelled as error:
                cancelled = True
                reason = str(error)
            except Exception as error:
                reason = str(error)
                stderr_writer.write(traceback.format_exc())
            finally:
                stdout_writer.flush()
                stderr_writer.flush()
                if log_file is not None:
                    log_file.close()
                self._set_hardware(None)
                self._pending_move = None
                self._operation_active.clear()
                self._put(
                    "completed",
                    {
                        "action": action,
                        "success": success,
                        "cancelled": cancelled,
                        "reason": reason,
                        "place_servo_only": bool(place_servo_only),
                    },
                )

        self._submit_backend_job(target)

    def stop(self) -> bool:
        """Cancel future commands without issuing another hardware command."""
        if not self.busy:
            return False
        self._cancel_event.set()
        self._put("stage", "正在停止任务，不再发送后续指令")
        return True
