"""Serialize expert writes and replace an in-flight target before releasing CAN."""
from contextlib import contextmanager
import math
from threading import Event, Lock
import time

from ..diagnostics import get_logger
from .piper_can import fresh, STILL_ANGLE_RAD, STILL_WINDOW_S

logger = get_logger(__name__)


class ExpertStopped(RuntimeError):
    pass


def hold_enabled_joints(robot, *, check_transport=None):
    """Acquire a new six-axis sample, issue one MoveJ hold, then verify feedback."""
    report = {"sent": False, "confirmed": False}
    try:
        deadline = time.monotonic() + .25
        requested_at = time.time()
        while True:
            joints = robot.get_joint_angles()
            if fresh(joints) and joints.timestamp >= requested_at:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("没有收到停止请求后的新关节反馈")
            time.sleep(.005)
        target = list(joints.msg)
        if len(target) != 6 or not all(map(math.isfinite, target)):
            raise ValueError("六轴角度无效")
        status = robot.get_arm_status()
        if (not fresh(status) or status.msg.arm_status or status.msg.err_code
                or status.msg.ctrl_mode != 1 or status.msg.teach_status == 1):
            raise RuntimeError("控制器反馈异常或不在 CAN 控制模式")
        if robot.get_joints_enable_status_list() != [True] * 6:
            raise RuntimeError("六轴使能未确认")
        if check_transport is not None:
            check_transport()
        sent_at = time.time()
        robot.move_j(target)
        report.update(sent=True, target_rad=target, sent_ns=round(sent_at * 1e9))

        deadline = time.monotonic() + 2
        anchor = None
        last_stamp = sent_at
        while time.monotonic() < deadline:
            sample = robot.get_joint_angles()
            if fresh(sample) and sample.timestamp > last_stamp:
                q = list(sample.msg)
                if len(q) != 6 or not all(map(math.isfinite, q)):
                    raise ValueError("保持后的关节角度无效")
                gap = sample.timestamp - last_stamp
                last_stamp = sample.timestamp
                near_target = max(abs(a-b) for a, b in zip(q, target)) <= STILL_ANGLE_RAD
                if not near_target:
                    anchor = None
                elif (anchor is None or gap > STILL_WINDOW_S or
                      max(abs(a-b) for a, b in zip(q, anchor)) > STILL_ANGLE_RAD):
                    anchor, since = q, last_stamp
                elif last_stamp - since >= STILL_WINDOW_S:
                    status = robot.get_arm_status()
                    drives = [robot.get_driver_states(i) for i in range(1, 7)]
                    if (fresh(status) and status.timestamp >= sent_at and status.msg.ctrl_mode == 1
                            and not status.msg.arm_status and not status.msg.err_code
                            and all(fresh(d) and d.timestamp >= sent_at and
                                    d.msg.foc_status.driver_enable_status for d in drives)):
                        report.update(confirmed=True, feedback_rad=q, feedback_stamp_s=last_stamp)
                        return report
            time.sleep(.01)
        raise TimeoutError("未在时限内同时确认六轴使能和原位停稳")
    except Exception as exc:
        report["error"] = str(exc) or type(exc).__name__
        return report


class ExpertStop:
    """Optional check_transport must raise on an invalid link and never re-enter this lock."""

    def __init__(self, *, check_transport=None):
        self.requested = Event()
        self.lock = Lock()
        self._check_transport = check_transport
        self._transport_error = None
        self.arm = None
        self.dispatched = False
        self.report = None

    def check(self):
        if self._transport_error is not None:
            # A cleanup write must preserve the original failure, including its type.
            raise self._transport_error
        if self.requested.is_set():
            raise ExpertStopped("专家轨迹已停止")

    def write(self, method, *args, **kwargs):
        with self.lock:
            self.check()
            if self._check_transport is not None:
                try:
                    self._check_transport()
                except Exception as exc:
                    # Latch before releasing the lock. A concurrent stop must not send
                    # a hold to a different adapter, even after an earlier valid write.
                    self._transport_error = exc
                    self.report = dict(sent=False, confirmed=False, error=str(exc) or type(exc).__name__)
                    self.requested.set()
                    logger.error("CAN 身份校验失败，已拒绝写入，未发送保持指令，请检查现场。%s", self.report["error"])
                    raise
                self.check()  # A stop can be requested while checking the transport.
            self.dispatched = True
            return method(*args, **kwargs)

    def _hold_locked(self):
        if self.arm is not None and self.dispatched and self.report is None:
            if self._check_transport is None:
                self.report = hold_enabled_joints(self.arm.robot)
            else:
                self.report = hold_enabled_joints(self.arm.robot, check_transport=self._check_transport)
            if self.report["confirmed"]:
                logger.info("停止反馈已确认，六轴使能，关节已在保持目标处停稳。")
            else:
                logger.error("未确认原位保持，请立即检查现场。%s", self.report["error"])

    def request(self):
        self.requested.set()
        with self.lock:
            self._hold_locked()

    @contextmanager
    def attached(self, arm):
        with self.lock:
            self.check()
            self.arm = arm
            arm.stop_control = self
        try:
            yield
            self.check()
        except BaseException:
            self.request()
            raise
        finally:
            with self.lock:
                # A request can race the worker unwinding the device session.
                if self.requested.is_set():
                    self._hold_locked()
                self.arm = None
                arm.stop_control = None
