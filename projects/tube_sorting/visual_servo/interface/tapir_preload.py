"""GUI startup CUDA preflight, reused by sequential visual-worker owners."""

import queue
import threading

from tube_sorting.common.terminal_logging import get_logger, log_phase

logger = get_logger(__name__)


def load_engine(config):
    """Warm synthetic input without opening a camera or connecting CAN."""
    from tube_sorting.common.vision.grasp.tapir_driver import preload_tapir_tracker
    shape = (config["camera"]["height"], config["camera"]["width"], 3)
    engine, fps, _ = preload_tapir_tracker(
        config.path(config["tracking"]["checkpoint_path"]), config["tracking"], shape)
    owner = getattr(engine, "state_owner", None)
    if owner is not None and owner != threading.get_ident() and any(
            thread.ident == owner and thread.is_alive() for thread in threading.enumerate()):
        raise RuntimeError("TAPIR缓存仍由其他视觉线程使用")
    # Keep CUDA/cuDNN initialization and all real inference on this same
    # persistent thread. A new thread can otherwise pay another ~7 s cold call.
    engine.state_owner = threading.get_ident()
    return engine, fps


class InferenceJob:
    """A single visual-loop lifetime on the persistent GPU owner."""

    def __init__(self, worker, target):
        self.worker, self.target = worker, target
        self.done = threading.Event()
        self.error = None

    @property
    def ident(self):
        return self.worker.ident

    def is_alive(self) -> bool:
        return not self.done.is_set()

    def join(self, timeout=None) -> None:
        if self.done.wait(timeout) and self.error is not None:
            raise self.error


class TapirPreload:
    """Load once off the Tk thread; never lend an actively used causal state."""

    def __init__(self, config, notify, *, loader=load_engine):
        self.config, self.notify, self.loader = config, notify, loader
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.engine = self.worker = None
        self.error = None
        self.jobs = queue.Queue()
        self.active = None
        self.closed = False

    def start(self) -> None:
        with self.lock:
            if self.worker is not None:
                return
            if self.closed:
                raise RuntimeError("TAPIR后台线程已关闭")
            log_phase(logger, 0)
            self.notify("loading", "TAPIR：后台加载 / CUDA初始化预热中")
            self.worker = threading.Thread(target=self._load, name="v4-tapir-preload", daemon=True)
            self.worker.start()

    def _load(self) -> None:
        try:
            self.engine, fps = self.loader(self.config)
            tracking = self.config["tracking"]
            logger.debug("TAPIR已就绪：input=%dx%d; warmup_fps=%.1f",
                         tracking["input_width"], tracking["input_height"], fps)
            self.notify("ready", f"TAPIR：GPU已就绪 · {tracking['input_width']}×{tracking['input_height']} · "
                                  f"预热 {fps:.1f} FPS")
        except Exception as error:
            self.error = error
            logger.exception("TAPIR加载预热失败：%s", error)
            self.notify("failed", f"TAPIR加载失败：{error}")
        finally:
            self.ready.set()
        if self.error is not None:
            return
        # Do not exit after prewarming: cuDNN handles/caches are thread-local.
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                job.target()
            except BaseException as error:
                job.error = error
            finally:
                job.done.set()

    def submit(self, target) -> InferenceJob:
        self.require_ready()
        with self.lock:
            if self.active is not None and self.active.is_alive():
                raise RuntimeError("TAPIR视觉线程仍有任务运行")
            job = InferenceJob(self.worker, target)
            self.active = job
            self.jobs.put(job)
            return job

    def close(self) -> None:
        """Called after the visual loop has been stopped by its task owner."""
        with self.lock:
            if not self.closed:
                self.closed = True
                self.jobs.put(None)

    def tracker(self, config):
        self.require_ready()
        with self.lock:
            if self.active is not None and self.active.is_alive():
                raise RuntimeError("上一视觉线程尚未结束，不能复用TAPIR状态")
            owner = getattr(self.engine, "state_owner", None)
            if owner is not None and owner != self.worker.ident and any(
                    thread.ident == owner and thread.is_alive() for thread in threading.enumerate()):
                raise RuntimeError("上一视觉线程尚未结束，不能复用TAPIR状态")
            from tube_sorting.common.vision.grasp.service import TapirTracker
            tracker = TapirTracker(config, engine=self.engine)
            tracker.inference_worker = self
            return tracker

    def require_ready(self) -> None:
        if self.closed:
            raise RuntimeError("TAPIR后台线程已关闭")
        if not self.ready.is_set():
            raise RuntimeError("TAPIR仍在后台加载，请等待就绪后开始实机任务")
        if self.error is not None:
            raise RuntimeError(f"TAPIR加载失败：{self.error}") from self.error
