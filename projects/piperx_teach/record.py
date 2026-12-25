"""Passive log tap. Encoding and dataset export never run in the arm control loop."""

import time, queue, threading, csv, json, shutil
from pathlib import Path
from clock_io import host_ns, wall_ns
from guide import Guard, require
from streams import episode_path, save_json

PAIRS = ["stamp12_s", "stamp34_s", "stamp56_s", "stamp_grip_s"]
HEADER = ["host_ns", "wall_ns", "elapsed_s", *PAIRS, "gap_m", "mode", "raw_gap_m"] + [
    k + str(j) for k in ["q_rad_", "qd_est_", "ref_rad_", "ff_Nm_"] for j in range(1, 7)
]


def new_session(root, source, config):
    d = Path(root).expanduser().resolve() / (
        source + "_" + time.strftime("%Y%m%d_%H%M%S") + f"_{wall_ns() % 1000000:06d}"
    )
    d.mkdir(exist_ok=False, parents=True)
    save_json(
        d / "session.json",
        dict(
            source=source,
            installation=config,
            local_time=time.strftime("%Y-%m-%d %H:%M:%S %z"),
            convention="SocketCAN realtime stamps mapped with paired host clock. Cameras timestamped at host delivery. No hardware sync.",
            schema="piperx_r4.1",
        ),
    )
    return d


def row(host, wall, elapsed, s, c, dq):
    return [
        host,
        wall,
        elapsed,
        *s.stamps,
        s.grip_stamp,
        s.gap,
        c.mode,
        getattr(s, "raw_gap", s.gap),
        *s.q,
        *dq,
        *c.ref,
        *c.ff,
    ]


class Journal:
    """Bound memory and disk-write latency. Camera failures must not take away arm support."""

    def __init__(self, root, camera, log=None):
        self.root = Path(root)
        self.cam = camera
        self.n = 0
        self.current = 0
        self.issue = None
        self.worker_error = None
        self.queue = queue.Queue(maxsize=4000)
        # Only transitions and recording notices, never a stream of control samples.
        self.notices = queue.SimpleQueue()
        self.log = Path(log) if log else self.root / "control.csv"
        self.events = []
        self.last_toggle = -1
        self.disk_ok = True

    def __enter__(self):
        require(shutil.disk_usage(self.root).free > 500_000_000, "need free recording space")
        require(not self.log.exists(), "choose a fresh control log")
        self.thread = threading.Thread(target=self._write, daemon=True, name="write-control")
        self.ready = threading.Event()
        self.thread.start()
        self.ready.wait(3.0)
        require(self.ready.is_set() and not self.worker_error, "cannot open data log")
        self.console = threading.Thread(target=self._display, daemon=True, name="record-status")
        self.console.start()
        return self

    def notice(self, text):
        self.notices.put_nowait(text)

    def _display(self):
        # A slow terminal must not stall either the servo or the CSV writer.
        try:
            for text in iter(self.notices.get, None):
                print(text, flush=True)
        except (OSError, ValueError):
            return

    def _write(self):
        f = None
        last = 0
        counter = 0
        try:
            with self.log.open("x", encoding="utf8", newline="") as ctrl:
                log = csv.writer(ctrl)
                log.writerow(HEADER)
                self.ready.set()
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    n, r = item
                    if n != last:
                        if f:
                            f.close()
                            f = None
                        if n:
                            d = episode_path(self.root, n)
                            d.mkdir(exist_ok=True)
                            f = (d / "robot.csv").open("x", encoding="utf8", newline="")
                            out = csv.writer(f)
                            out.writerow(HEADER)
                        last = n
                    if r:
                        log.writerow(r)
                        if f:
                            out.writerow(r)
                        counter += 1
                        if counter % 100 == 0:
                            ctrl.flush()
                            if f:
                                f.flush()
                            self.disk_ok = shutil.disk_usage(self.root).free > 500_000_000
        except BaseException as e:
            self.worker_error = repr(e)
        finally:
            if f:
                f.close()
            self.ready.set()

    def quit(self, t: int) -> None:
        """Timestamp Q before driver shutdown. Recording I/O cannot delay the stop."""
        if self.current:
            self.cam.active.value = 0
            self.events[-1].update(stop_ns=t, reason="quit")
            self.current = 0

    def _end(self, t, why):
        if self.current:
            self.cam.active.value = 0
            self.events[-1].update(stop_ns=t, reason=why)
            self.notice(f"   END {self.current:04d}  {why}")
            self.current = 0

    def add(self, r, key="", expired=False):
        t = r[0]
        if self.issue:
            return
        try:
            self.cam.verify()
            require(not self.worker_error, "log writer failed " + str(self.worker_error))
            require(self.disk_ok, "low disk space")
            if expired:
                self._end(t, "duration reached")
            elif key == "r" and (self.last_toggle < 0 or t - self.last_toggle > 350_000_000):
                self.last_toggle = t
                if self.current:
                    self._end(t, "operator")
                else:
                    self.n += 1
                    self.current = self.n
                    self.events.append(dict(number=self.n, start_ns=t))
                    self.cam.active.value = self.n
                    self.notice(f"   REC {self.n:04d}   wrist + global + joints + gripper")
            self.queue.put_nowait((self.current, r))
        except (Guard, queue.Full) as e:
            self.issue = str(e) or "slow disk. Log queue full"
            self._end(t, self.issue)
            self.notice(f"   RECORDING DISABLED. Arm control still active. Support arm before q. {self.issue}")

    def __exit__(self, typ, val, tb):
        self._end(host_ns(), "fault" if typ else "quit")
        self.notices.put_nowait(None)
        self.console.join(0.25)
        if typ and self.events and self.events[-1].get("reason") == "quit":
            self.events[-1]["reason"] = "fault"
        try:
            self.queue.put(None, timeout=1.0)
        except queue.Full:
            self.issue = "log did not drain"
        self.thread.join(5.0)
        if self.thread.is_alive():
            self.issue = "writer timeout"
        if self.worker_error:
            self.issue = self.worker_error
        save_json(
            self.root / "events.json",
            dict(events=self.events, issue=self.issue, control_fault=str(val) if typ else None),
        )
