"""Threaded GUI bridge to the validated two-observation workflow."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import queue
import re
import sys
import threading
import time

import cv2
import yaml

from .cycle_store import CycleState, Episode, retry_decision
from .tapir_preload import TapirPreload, load_engine
from tube_sorting.common.vision.grasp.rim import draw_measurement
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.errors import ExecutionCancelled
from tube_sorting.common.workflow.barcode_scan import ScanInbox, duplicate_check_enabled
from tube_sorting.common.inventory.barcodes import BarcodeStore
from tube_sorting.common.workflow.types import slot_indices
from tube_sorting.common.rack_canvas import ROWS
from tube_sorting.common.terminal_logging import get_logger, plain_text

logger = get_logger(__name__)

_LOG_LEVEL = re.compile(r"^\d{4}-\d{2}-\d{2} .*? \| .*? \[\d+\] \| (DEBUG|INFO|WARNING|ERROR|CRITICAL) \| ")


STAGES = (
    ("observation_1_and_prepare_box2", "观察位1 → 盒2伺服并记录放置位"),
    ("move_to_observation_2", "到抓取观察位2"),
    ("fresh_observation_2_id4_pnp", "重新识别ID4，计算抓取粗位置"),
    ("approach_with_tapir_and_measured_reseed", "所选算法跟踪接近粗位置"),
    ("measured_mouth_xy_servo", "30mm第一次对准 → 13mm第二次对准"),
    ("grip_and_lift", "下降抓取并抬升"),
    ("return_loaded_to_observation_1", "保持夹持，返回观察位1"),
    ("scan_and_register", "到扫码位 → J6旋转扫码 → 编号入库"),
    ("return_scanned_to_observation_1", "扫码入库后保持夹持，返回观察位1"),
    ("transfer_release_and_observation_1_review", "盒2记录位放置 → 一次闭爪按压 → 观察位1复核"),
)
INSERTION_ACTIONS = {
    "xy": (("X+", "w"), ("X−", "s"), ("Y+", "a"), ("Y−", "d"),
           ("步长+", "+"), ("步长−", "-"), ("开始试插", "\n")),
    "pre_press": (("确认在目标槽", "correct"), ("在其他位置", "wrong"), ("看不清", "unknown")),
    "final_inspection": (("直立且已落座", "seated"), ("直立但偏高", "high"),
                         ("错槽或倾倒", "misplaced"), ("看不清", "unknown")),
    "seat": (("确认落座", "s"), ("退回微调", "r")),
    "seat_and_release": (("确认落座并松爪按压", "s"), ("退回微调", "r")),
}


def normalize_slot(text: str) -> str:
    slot = text.strip().upper()
    slot_indices(slot)
    return slot


def speed_value(value) -> int:
    if isinstance(value, bool) or not str(value).isdigit() or not 1 <= int(value) <= 100:
        raise ValueError("速度必须为1～100的整数百分比")
    return int(value)


class LogSink(io.TextIOBase):
    """Mirror complete worker log lines to Tk's event queue, never to widgets."""

    def __init__(self, callback, mirror, *, on_display=None):
        self.callback, self.mirror = callback, mirror
        self.on_display = on_display
        self.level = "INFO"
        self.pending = ""
        self.lock = threading.Lock()

    def _deliver(self, line):
        text = plain_text(line)
        match = _LOG_LEVEL.match(text)
        if match:
            self.level = match.group(1)
        self.callback(text)
        if self.on_display is not None:
            self.on_display(text, self.level)
        # A colored multiline record resets only after its final traceback line.
        if "\033[0m" in line:
            self.level = "INFO"

    def write(self, value):
        with self.lock:
            self.mirror.write(value)
            self.pending += value
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                if line.strip():
                    self._deliver(line)
        return len(value)

    def flush(self):
        with self.lock:
            self.mirror.flush()
            if self.pending.strip():
                self._deliver(self.pending)
            self.pending = ""


class CycleController:
    """One task and one shared wrist-camera owner; cancellation never releases a tube."""

    def __init__(self, config, *, runner=None, devices_class=None, tracker_loader=load_engine,
                 observation_runner=None, tracking_method="lk"):
        if tracking_method not in {"lk", "tapir"}:
            raise ValueError("跟踪方法应为lk或tapir")
        self.config, self.runner, self.devices_class = config, runner, devices_class
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.barcode_inbox = ScanInbox()
        self.insertion_request = None
        self.lock = threading.Lock()
        self.busy = False
        self.worker = None
        self.output = None
        self.active_output = None
        self.current_backend = "simulation"
        self.state = None
        self.episode = None
        self.retry_limit = 0
        self.press_enabled = True
        self.live_image = self.measured_image = None
        self.live_at = self.measured_at = None
        self.current_stage = ""
        self.observation_runner = observation_runner
        self.tracking_method = tracking_method
        self.tapir = TapirPreload(config, self._tapir_status, loader=tracker_loader)

    def select_observation(self, selected: str) -> None:
        """Switch the survey pose only while no task owns the devices."""
        with self.lock:
            if self.busy:
                raise RuntimeError("任务运行中不能切换观察位")
            self.config = self.config.with_observation(selected)

    def _tapir_status(self, state: str, message: str) -> None:
        self._event("tapir", {"state": state, "message": message})
        self._display_log(message, "ERROR" if state == "failed" else "INFO")

    def _display_log(self, message: str, level: str) -> None:
        self._event("log", {"message": message, "level": level})

    def preload_tracking(self) -> None:
        if self.tracking_method == "tapir":
            self.tapir.start()
        else:
            self._event("tracking", {"method": "lk", "message": "光流：LK＋每5帧尝试管口纠偏，无需TAPIR/GPU"})

    def select_tracking_method(self, method):
        if method not in {"lk", "tapir"}:
            raise ValueError("跟踪方法应为lk或tapir")
        with self.lock:
            if self.busy:
                raise RuntimeError("任务执行中不能切换跟踪方法")
            self.tracking_method = method
        self.preload_tracking()

    def _event(self, kind: str, payload) -> None:
        if kind == "inventory" and self.state is not None:
            self.state.update(payload, evidence=self.active_output or self.output or "restored")
        self.events.put((kind, payload))

    def restore_inventory(self, backend):
        self.current_backend = backend
        self.state = CycleState(self.config, backend)
        records = {int(box): slots for box, slots in self.state.data["boxes"].items()}
        self.events.put(("inventory", records))
        if self.state.error:
            self._event("log", f"库存文件无法读取，原文件保留：{self.state.error}")
        elif self.state.data.get("updated_at_utc"):
            self._event("log", f"已恢复{backend}库存：{self.state.data['updated_at_utc']}；可到观察位1重新确认")

    def images(self) -> tuple:
        with self.lock:
            return self.live_image, self.live_at, self.measured_image, self.measured_at

    def on_frame(self, frame) -> None:
        with self.lock:
            self.live_image = frame.color.copy()
            self.live_at = getattr(frame, "captured_at", getattr(frame, "timestamp", None))

    def inventory(self, directory: Path) -> None:
        records = {}
        for box in (1, 2):
            path = Path(directory) / f"box{box}/occupancy.json"
            if path.exists():
                data = json.loads(path.read_text())
                records[box] = {row["slot"]: (
                    row.get("occupied") if not row.get("review_reasons") else None
                ) for row in data["slots"]}
        if records:
            self._event("inventory", records)

    def on_status(self, **values) -> None:
        phase = values.get("phase", "")
        if phase == "approach_with_lk_and_periodic_detection":
            phase = "approach_with_tapir_and_measured_reseed"
        if phase in dict(STAGES):
            self.current_stage = phase
            with self.lock:
                self.measured_image = self.measured_at = None
        if "inventory_directory" in values:
            self.inventory(Path(values["inventory_directory"]))
        if values.get("wrist_review_overlay"):
            overlay = cv2.imread(values["wrist_review_overlay"])
            if overlay is not None:
                with self.lock:
                    self.measured_image, self.measured_at = overlay, time.monotonic()
        if values.get("side_frame") is not None:
            with self.lock:
                self.measured_image, self.measured_at = values["side_frame"].copy(), time.monotonic()
        frame, diagnostics = values.get("measured_frame"), values.get("measured_diagnostics")
        if frame is not None and diagnostics is not None:
            image = draw_measurement(frame, diagnostics)
            with self.lock:
                self.measured_image, self.measured_at = image, frame.captured_at
        elif phase == "servo: measured" and self.output is not None:
            files = sorted(((self.active_output or self.output) / "destination/servo").glob("*/servo_overlay.png"))
            if files:
                image = cv2.imread(str(files[-1]))
                with self.lock:
                    self.measured_image, self.measured_at = image, values.get("measured_at")
        # Large image arrays remain in the shared frame store, not Tk's queue.
        self._event("status", {key: value for key, value in values.items()
                               if key not in {"measured_frame", "measured_diagnostics", "side_frame"}})

    def start(self, source: str, target: str, *, backend: str, speed=30,
              grasp_servo_speed=20, place_servo_speed=20, movel_speed=10,
              retries=0, press_enabled=True, tracking_method=None) -> Path:
        source, target = normalize_slot(source), normalize_slot(target)
        options = [speed_value(value) for value in (speed, grasp_servo_speed, place_servo_speed, movel_speed)]
        if backend not in ("physical", "simulation"):
            raise ValueError("Unknown GUI backend")
        if type(retries) is not int or not 0 <= retries <= 3:
            raise ValueError("自动重试次数应为0～3")
        method = self.tracking_method if tracking_method is None else tracking_method
        if method not in {"lk", "tapir"}:
            raise ValueError("跟踪方法应为lk或tapir")
        if backend == "physical" and method == "tapir":
            self.tapir.require_ready()
        with self.lock:
            if self.busy:
                raise RuntimeError("已有抓放任务在执行")
            self.busy = True
            self.tracking_method = method
            self.current_backend = backend
            self.state = CycleState(self.config, backend)
            self.retry_limit, self.press_enabled = retries, press_enabled
            self.state.preferences(source, target, options)
            self.cancel.clear()
            self.barcode_inbox.end()
            self.live_image = self.measured_image = None
            self.live_at = self.measured_at = None
            self.output = output_directory("runs" if backend == "physical" else "tests",
                                           "episodes" if backend == "physical" else "episode_demo",
                                           root=self.config.root, label=f"A{source}_B{target}")
        self.worker = threading.Thread(target=self._work, args=(source, target, backend, options),
                                       name="v4-cycle-gui", daemon=True)
        self.worker.start()
        return self.output

    def _run_attempt(self, source, target, backend, speeds, attempt_output, *, insertion_operator=None):
        if backend == "simulation":
            report = self._demo(source, target, speeds, output=attempt_output)
        else:
            from ..workflow.observation2_cycle import load_settings, run
            settings = load_settings(self.config, self.config.path("config/observation2_cycle.yaml"),
                                     insertion_teaching=insertion_operator is not None)
            settings["speed_percent"] = settings["coarse_speed_percent"] = speeds[0]
            settings["cycle"]["speed_percent"] = speeds[0]
            if insertion_operator is not None and self.output is not None:
                settings["cycle"]["insertion_capture_session_id"] = self.output.name
            settings["grasp"].update(speed_percent=speeds[1], descent_speed_percent=speeds[3],
                                     lift_speed_percent=speeds[3])
            settings["placement_servo_speed_percent"] = speeds[2]
            settings["cycle"]["placement_descent_speed_percent"] = speeds[3]
            settings["cycle"]["placement_lift_speed_percent"] = speeds[3]
            settings["cycle"].setdefault("post_place_press", {}).update(
                enabled=self.press_enabled, speed_percent=speeds[3])
            if self.devices_class is None:
                from tube_sorting.common.hardware.grasp_only import GraspDevices
                devices_class = GraspDevices
            else:
                devices_class = self.devices_class
            def devices_factory(config, options):
                return devices_class(config, options, on_frame=self.on_frame,
                                     on_status=self.on_status, cancel_event=self.cancel)
            mode = ({"barcode_inbox": self.barcode_inbox} if insertion_operator is None
                    else {"insertion_operator": insertion_operator})
            report = (self.runner or run)(self.config, settings, source, attempt_output,
                                          target_slot=target, from_observation_2=False,
                                          align_only=False, devices_factory=devices_factory,
                                          tracker_factory=self.tapir.tracker if self.tracking_method == "tapir" else None,
                                          tracking_method=self.tracking_method, **mode)
            self.inventory(attempt_output / "destination/occupancy")
            final = attempt_output / "placement_review/occupancy/occupancy.json"
            if final.exists():
                data = json.loads(final.read_text())
                self._event("inventory", {2: {row["slot"]: row.get("occupied")
                    if not row.get("review_reasons") else None for row in data["slots"]},
                    1: {source: None}})
        return report

    def start_continuous(self, *, backend: str, speed, grasp_servo_speed, place_servo_speed,
                         movel_speed, tracking_method: str) -> Path:
        """Start a fresh-observation series using the existing physical cycle."""
        if backend != "physical":
            raise ValueError("随机连续纠偏需要 physical 后端读取实物槽位")
        if tracking_method not in {"lk", "tapir"}:
            raise ValueError("跟踪方法应为lk或tapir")
        if tracking_method == "tapir":
            self.tapir.require_ready()
        speeds = [speed_value(value) for value in (speed, grasp_servo_speed, place_servo_speed, movel_speed)]
        with self.lock:
            if self.busy:
                raise RuntimeError("已有任务在执行")
            output = output_directory("runs", "episodes", root=self.config.root, label="continuous_insertion")
            output.mkdir(parents=True, exist_ok=False)
            self.output, self.current_backend, self.tracking_method = output, backend, tracking_method
            self.state = CycleState(self.config, backend)
            self.press_enabled = True
            self.cancel.clear()
            self.barcode_inbox.end()
            self.live_image = self.measured_image = self.live_at = self.measured_at = None
            self.busy = True
        self.worker = threading.Thread(target=self._continuous_work, args=(output, speeds),
                                       name="v4-continuous-insertion", daemon=True)
        self.worker.start()
        return output

    def _insertion_input(self, kind, check) -> str:
        check()
        answers = queue.Queue(maxsize=1)
        token = time.monotonic_ns()
        with self.lock:
            self.insertion_request = (token, kind, answers)
        self._event("insertion_input", {"token": token, "kind": kind})
        try:
            while True:
                check()
                if self.cancel.is_set():
                    raise ExecutionCancelled("纠偏操作已停止")
                try:
                    answer = answers.get(timeout=.05)
                except queue.Empty:
                    continue
                check()
                return answer
        finally:
            with self.lock:
                self.insertion_request = None
            self._event("insertion_input", None)

    def latest_insertion_episode(self) -> Path | None:
        from ..workflow.insertion_cycle import latest_training_episode

        return latest_training_episode(self.config.path("experiments/insertion_training"))

    def discard_last_insertion_episode(self, expected: Path) -> None:
        from ..workflow.insertion_cycle import discard_training_episode

        with self.lock:
            if self.busy:
                raise RuntimeError("任务执行中不能删除记录")
            discard_training_episode(self.config.path("experiments/insertion_training"),
                                     self.config.path("output/visual_servo"), expected)

    def submit_insertion_input(self, token: int, answer: str) -> bool:
        with self.lock:
            request = self.insertion_request
            if request is None or token != request[0] or self.cancel.is_set():
                return False
            _, kind, answers = request
            if not any(value == answer for _, value in INSERTION_ACTIONS[kind]):
                return False
            answers.put_nowait(answer)
            self.insertion_request = None
            return True

    def _continuous_work(self, root: Path, speeds) -> None:
        from shutil import rmtree

        from tube_sorting.common.hardware.slot_approach import SlotApproachDevices
        from ..workflow.insertion_cycle import choose_pair, publish_training_episode, reserve_training_episode
        from ..workflow.observation_refresh import refresh_occupancy
        from tube_sorting.common.workflow.slot_approach_common import load_settings

        report = {"operation": "continuous_insertion", "status": "running", "output": str(root), "rounds": []}

        def factory(config, options):
            return (self.devices_class or SlotApproachDevices)(
                config, options, on_frame=self.on_frame, on_status=self.on_status, cancel_event=self.cancel)

        try:
            settings = load_settings(self.config.path("config/slot_approach.yaml"))
            settings["speed_percent"] = speeds[0]
            profile = yaml.safe_load(self.config.path("config/observation2_cycle.yaml").read_text())
            target_slot = profile.get("insertion_capture_target_slot")
            if target_slot is not None:
                target_slot = normalize_slot(target_slot)
            while not self.cancel.is_set():
                number = len(report["rounds"]) + 1
                folder = root / f"round_{number:03d}"
                observation = folder / "selection_observation"
                self.active_output = observation
                self.on_status(phase=f"第 {number} 轮：观察两盒并随机选槽")
                folder.mkdir()
                with (folder / "console.log").open("a") as log:
                    sink = LogSink(lambda line: (log.write(line + "\n"), log.flush()), sys.stdout,
                                   on_display=self._display_log)
                    with redirect_stdout(sink), redirect_stderr(sink):
                        try:
                            result = (self.observation_runner or refresh_occupancy)(
                                self.config, settings, observation, devices_factory=factory, cancel_event=self.cancel)
                        finally:
                            sink.flush()
                if result.get("status") != "completed" or not result.get("occupancy_updated"):
                    report.update(status=result.get("status", "failed"), error=result.get("error", "槽位观察失败"))
                    if report["status"] != "interrupted":
                        report["status"] = "failed"
                    break
                if self.cancel.is_set():
                    break
                self.inventory(observation / "occupancy")
                pair = choose_pair(observation / "occupancy", target_slot=target_slot)
                if pair is None:
                    report.update(status="completed", end_reason="no_eligible_pair")
                    rmtree(folder)
                    break
                source, target = pair
                training_episode = reserve_training_episode(self.config.path("experiments/insertion_training"))
                self._event("continuous_pair", {"number": number, "source": source, "target": target})
                episode = Episode(folder, self.config, backend="physical", source=source, target=target, speeds=speeds)
                self.episode = episode
                self.active_output = episode.attempt(1)
                entry = {"number": number, "source": source, "target": target, "output": str(folder),
                         "training_episode": str(training_episode), "status": "running"}
                report["rounds"].append(entry)
                atomic_json(root / "run_report.json", report)
                if self.cancel.is_set():
                    result = {"status": "interrupted"}
                else:
                    with (folder / "console.log").open("a") as log:
                        sink = LogSink(lambda line: (log.write(line + "\n"), log.flush()), sys.stdout,
                                       on_display=self._display_log)
                        with redirect_stdout(sink), redirect_stderr(sink):
                            try:
                                result = self._run_attempt(source, target, "physical", speeds, self.active_output,
                                                           insertion_operator=self._insertion_input)
                            except (Exception, KeyboardInterrupt) as error:
                                logger.exception("第 %s 轮执行异常", number)
                                result = {"status": "interrupted" if isinstance(error, (ExecutionCancelled, KeyboardInterrupt))
                                          else "failed", "error": f"{type(error).__name__}: {error}"}
                            finally:
                                sink.flush()
                self.active_output.mkdir(parents=True, exist_ok=True)
                if not (self.active_output / "run_report.json").exists():
                    atomic_json(self.active_output / "run_report.json", result)
                if any(result.get(key) for key in ("grasp_command_started", "grasp_executed", "release_command_started")):
                    self._event("inventory", {1: {source: None}})
                    if not (result.get("placement_state") or {}).get("measurement"):
                        self._event("inventory", {2: {target: None}})
                placement = result.get("placement_state") or {}
                export = result.get("insertion_dataset_export") or {}
                error = result.get("error")
                if result["status"] == "completed":
                    if placement.get("visual_state") != "occupied":
                        error = f"第 {number} 轮放置后未确认盒2 {target} 有管"
                    elif (placement.get("placement_press") or {}).get("status") != "completed":
                        error = f"第 {number} 轮按压未完成"
                    elif not export.get("retention_ready"):
                        error = export.get("error") or f"第 {number} 轮训练数据不完整，保留原始记录"
                try:
                    if export.get("status") == "completed":
                        dataset = publish_training_episode(training_episode, Path(export["output"]))
                        entry["training"] = str(dataset)
                    if result["status"] == "completed" and error is None and "training" in entry:
                        entry.update(status="completed")
                        atomic_json(training_episode / "run_status.json",
                                    {"status": "completed", "raw_output": str(folder)})
                        atomic_json(root / "run_report.json", report)
                        self.active_output = None
                        self._event("log", f"第 {number} 轮训练数据已保存：{dataset}")
                        continue
                except (OSError, ValueError, KeyError) as export_error:
                    error = f"第 {number} 轮归档失败：{export_error}"
                status = "failed" if result["status"] == "completed" else result["status"]
                entry.update(status=status, output=str(folder))
                atomic_json(training_episode / "run_status.json",
                            {"status": status, "error": error, "raw_output": str(folder)})
                episode.record(1, self.active_output, result)
                episode.finish({**result, "status": status, "error": error})
                report.update(status=status, error=error)
                break
            if report["status"] == "running":
                report.update(status="interrupted", end_reason="operator_stop")
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("连续纠偏结束")
            report.update(status="interrupted" if isinstance(error, (ExecutionCancelled, KeyboardInterrupt)) else "failed",
                          error=f"{type(error).__name__}: {error}")
        finally:
            self.barcode_inbox.end()
            self.active_output = None
            try:
                atomic_json(root / "run_report.json", report)
            finally:
                with self.lock:
                    self.busy = False
                self._event("done", report)

    def _work(self, source, target, backend, speeds) -> None:
        root = self.output
        episode = Episode(root, self.config, backend=backend, source=source, target=target, speeds=speeds)
        self.episode = episode
        sink = LogSink(lambda line: None, sys.stdout, on_display=self._display_log)
        report = None
        try:
            for number in range(1, self.retry_limit + 2):
                self.active_output = episode.attempt(number)
                self._event("log", f"Episode {root.name} · 第{number}次尝试")
                with (root / "console.log").open("a") as log:
                    sink = LogSink(lambda line: (log.write(line + "\n"), log.flush()), sys.stdout,
                                   on_display=self._display_log)
                    with redirect_stdout(sink), redirect_stderr(sink):
                        try:
                            report = self._run_attempt(source, target, backend, speeds, self.active_output)
                        except (Exception, KeyboardInterrupt) as error:
                            logger.exception("抓放任务异常：%s", error)
                            report = {"status": "interrupted" if isinstance(error, (ExecutionCancelled, KeyboardInterrupt)) else "failed",
                                      "error": f"{type(error).__name__}: {error}", "output": str(self.active_output)}
                            atomic_json(root / "gui_error.json", report)
                        finally:
                            sink.flush()
                self.active_output.mkdir(parents=True, exist_ok=True)
                if not (self.active_output / "run_report.json").exists():
                    atomic_json(self.active_output / "run_report.json", report)
                eligible = episode.record(number, self.active_output, report)
                if backend == "physical" and any(report.get(k) for k in ("grasp_command_started", "grasp_executed", "release_command_started")):
                    self.state.invalidate(source, target, evidence=self.active_output)
                    self._event("inventory", {1: {source: None}, 2: {target: None}})
                    final = self.active_output / "placement_review/occupancy/occupancy.json"
                    if final.exists():
                        data = json.loads(final.read_text())
                        self._event("inventory", {2: {r["slot"]: r.get("occupied") if not r.get("review_reasons") else None for r in data["slots"]}})
                if self.cancel.is_set() or not eligible or number > self.retry_limit:
                    break
                self._event("log", "已确认保持，准备从观察位1重新观察后重试；原记录保留")
                if self.cancel.wait(.5):
                    break
            episode.finish(report or {"status": "failed", "error": "No attempt result"})
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("抓放任务异常：%s", error)
            # Recording failures must not replace the original workflow cause.
            report = {**(report or {}), "status": "failed", "output": str(root),
                      "gui_error": {"type": type(error).__name__, "message": str(error)}}
            if not report.get("error"):
                report["error"] = str(error)
            atomic_json(root / "gui_error.json", report)
            episode.finish(report)
        finally:
            self.barcode_inbox.end()
            self.active_output = None
            with self.lock:
                self.busy = False
            self._event("done", report)

    def start_observation(self, *, backend: str, speed=30) -> Path:
        """Occupancy refresh owns the same task slot; it does not need TAPIR."""
        speed = speed_value(speed)
        if backend not in ("physical", "simulation"):
            raise ValueError("Unknown GUI backend")
        with self.lock:
            if self.busy:
                raise RuntimeError("已有任务在执行，请等待结束或先停止")
            output = output_directory("runs" if backend == "physical" else "tests",
                                      "episodes_observation", root=self.config.root)
            self.busy = True
            self.cancel.clear()
            self.live_image = self.measured_image = None
            self.live_at = self.measured_at = None
            self.output = output
            self.current_backend = backend
            self.state = CycleState(self.config, backend)
        self.worker = threading.Thread(target=self._observation_work, args=(backend, speed),
                                       name="v4-observation-refresh", daemon=True)
        self.worker.start()
        return output

    def _observation_work(self, backend: str, speed: int) -> None:
        root = self.output
        episode = Episode(root, self.config, backend=backend, source=None, target=None, speeds=[speed])
        self.active_output = episode.attempt(1)
        def record_log(line):
            with (root / "console.log").open("a") as log:
                log.write(line + "\n")
        sink = LogSink(record_log, sys.stdout, on_display=self._display_log)
        report = None
        try:
            with redirect_stdout(sink), redirect_stderr(sink):
                if backend == "simulation":
                    self.active_output.mkdir(parents=True, exist_ok=False)
                    self._event("log", "模拟观察更新：不连接设备，不生成或更改真实槽位占用。")
                    if self.cancel.wait(.2):
                        raise ExecutionCancelled("模拟观察更新已停止")
                    report = {"status": "demo_completed", "operation": "refresh_occupancy",
                              "output": str(self.active_output), "hardware_operated": False,
                              "occupancy_updated": False}
                    atomic_json(self.active_output / "run_report.json", report)
                else:
                    from tube_sorting.common.hardware.slot_approach import SlotApproachDevices
                    from ..workflow.observation_refresh import refresh_occupancy
                    from tube_sorting.common.workflow.slot_approach_common import load_settings
                    settings = load_settings(self.config.path("config/slot_approach.yaml"))
                    settings["speed_percent"] = speed
                    devices_class = self.devices_class or SlotApproachDevices
                    def factory(config, options):
                        return devices_class(config, options, on_frame=self.on_frame,
                                             on_status=self.on_status, cancel_event=self.cancel)
                    self.on_status(phase="到观察位1，采集新图并更新两盒占用")
                    report = (self.observation_runner or refresh_occupancy)(
                        self.config, settings, self.active_output, devices_factory=factory, cancel_event=self.cancel)
                    if report.get("status") == "completed" and report.get("occupancy_updated"):
                        self.inventory(self.active_output / "occupancy")
                        image = cv2.imread(str(self.active_output / "occupancy_overlay.png"))
                        with self.lock:
                            self.measured_image, self.measured_at = image, time.monotonic()
                        self._event("log", "已用本次观察图更新两盒占用；灰色表示未确认或需复核。")
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("占用更新异常：%s", error)
            report = {"status": "interrupted" if isinstance(error, (ExecutionCancelled, KeyboardInterrupt)) else "failed",
                      "operation": "refresh_occupancy", "output": str(self.active_output),
                      "error": f"{type(error).__name__}: {error}", "occupancy_updated": False}
            atomic_json(self.active_output / "gui_error.json", report)
        finally:
            sink.flush()
            self.active_output.mkdir(parents=True, exist_ok=True)
            episode.record(1, self.active_output, report or {"status": "failed"})
            episode.finish(report or {"status": "failed"})
            self.active_output = None
            with self.lock:
                self.busy = False
            self._event("done", report)

    def _demo(self, source, target, speeds, *, output=None) -> dict:
        """UI-only stage animation; never claims camera/physical verification."""
        output = output or self.output
        output.mkdir(parents=True, exist_ok=False)
        self._event("log", "模拟演示：不连接相机/CAN，不执行机械臂运动。")
        completed = []
        barcode_record = None
        scan_options = yaml.safe_load(self.config.path("config/observation2_cycle.yaml").read_text())["barcode_scan"]
        allow_duplicate = not duplicate_check_enabled(scan_options)
        for phase, label in STAGES:
            if self.cancel.wait(.18):
                raise ExecutionCancelled("模拟任务已停止")
            self.on_status(phase=phase)
            self._event("log", label)
            completed.append(phase)
            if phase == "scan_and_register":
                token = self.barcode_inbox.begin()
                self.on_status(scan_state="waiting", scan_session=token, scan_timeout_s=90.)
                started = time.monotonic()
                try:
                    while self.barcode_inbox.peek(token) is None:
                        if self.cancel.wait(.03):
                            raise ExecutionCancelled("模拟扫码已停止")
                        if time.monotonic() - started >= 90.:
                            raise RuntimeError("模拟扫码超时")
                    barcode_record = {**self.barcode_inbox.peek(token), "status": "registered",
                        "backend": "simulation", "source_box": 1, "source_slot": source,
                        "target_box": 2, "target_slot": target,
                        "attempt_path": str(output.resolve()), "physical_outcome": "unverified"}
                    barcode_record = BarcodeStore(self.config, "simulation").register(
                        barcode_record, allow_duplicate=allow_duplicate)
                    atomic_json(output / "barcode_scan/barcode.json", barcode_record)
                    self.on_status(scan_state="registered", barcode=barcode_record["barcode"],
                                   barcode_record=barcode_record)
                finally:
                    self.barcode_inbox.end()
        report = {"kind": "cycle_gui_demo", "status": "demo_completed", "slot": source,
                  "target_slot": target, "output": str(output), "stages": completed,
                  "speeds": speeds, "hardware_operated": False,
                  "grasp_executed": False, "placement_executed": False}
        if barcode_record:
            report["barcode_record"] = BarcodeStore(self.config, "simulation").finish(
                barcode_record["barcode"], barcode_record["attempt_path"], report)
            atomic_json(output / "barcode_scan/barcode.json", report["barcode_record"])
        atomic_json(output / "run_report.json", report)
        return report

    def stop(self) -> None:
        self.cancel.set()
        self.barcode_inbox.end()
        self._event("log", "已请求停止；保持当前状态，不自动松爪、放回或重试。")
