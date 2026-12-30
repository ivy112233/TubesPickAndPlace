"""Virtual time fixture. Synthetic frames and an independent actuator response; no device imports."""
import time

import cv2
import numpy as np

from .demo import EPOCH, synthetic_config
from .episode import Take
from .mask import Mask, base_flange
from .signals import (CAMERAS, FPS, GRIP, HEIGHT, IDS, J12, J34, J56, NS, RYRZ, STATUS,
                      TOP, WIDTH, XY, ZRX, Sample)
from .replay_control import State, finalize, play

PERIOD = NS // 100


def scene(q, mask, *, hand):
    """Geometric offline fixture with a distinct marker on the original workpiece."""
    center = np.rint(mask.project(base_flange(q)[:3,3], np.zeros((1,3)))[0]).astype(int)
    x, y = map(int, center)
    rgb = np.full((HEIGHT, WIDTH, 3), (36, 51, 62), np.uint8)
    for j in range(0, HEIGHT, 20):
        rgb[j:j+1] = 45
    for j in range(0, WIDTH, 20):
        rgb[:,j:j+1] = 44
    cv2.putText(rgb, "SIM   D455", (20,48), cv2.FONT_HERSHEY_SIMPLEX, .85, (240,240,240), 2)
    cv2.line(rgb, (300, 460), (x,y), (162,171,176), 24)
    cv2.circle(rgb, (x,y), 26, (85,99,108), -1)
    cv2.circle(rgb, (x,y), 13, (18,28,34), -1)
    cv2.rectangle(rgb,(x+5,y-12),(x+95,y+9),(15,23,33),-1)
    for z in range(20,95,10):
        cv2.line(rgb,(x+z,y-10),(x+z,y+7),(84,98,99),2)
    occlusion = np.zeros(rgb.shape[:2], np.uint8)
    if hand:
        cv2.rectangle(rgb,(x-32,y-106),(x+36,y-52),(42,184,103),-1)
        cv2.circle(rgb,(x,y-76),8,(230,240,250),-1)
        cv2.line(occlusion,(x+51,y+12),(x+118,y+51),255,25)
        cv2.ellipse(occlusion,(x+48,y+4),(27,16),10,0,360,255,-1)
        rgb[occlusion != 0] = (224, 148, 97)
    return rgb, occlusion


class SimPort:
    def __init__(self, take, q, gap, force, contacts=()):
        self.take = take
        self.t = 0
        self.q, self.gap, self.force = np.array(q), gap, force
        self.aim, self.width = self.q.copy(), gap
        self.load = force
        self.contacts = list(contacts)
        self.mask = Mask(synthetic_config(), simulated=True)
        self.frame = {k:0 for k in CAMERAS}
        self.latest = {}
        self.engaged = False
        self.gain = .45

    def now(self):
        return self.t

    def joints(self, q):
        self.aim = q.copy()

    def gripper(self, gap, drive):
        closing = gap <= self.width
        self.width, self.load = gap, 0.
        # A synthetic stop at the width of each expected regrasp. Its reaction depends
        # on drive effort, never on the requested force feedback.
        if self.contacts and closing and gap <= self.contacts[0]+.05:
            self.width = max(self.width, self.contacts[0])
            self.load = -self.gain*drive
            self.engaged = True
        elif self.contacts and self.engaged:
            self.contacts.pop(0)
            self.engaged = False

    def read(self):
        return State(self.q.copy(), self.gap, self.force, self.latest[GRIP].stamp)

    def advance(self):
        self.q += np.clip(self.aim-self.q, -.004, .004)
        self.gap += np.clip(self.width-self.gap, -.75, .75)
        self.force = self.load if abs(self.gap-self.width) < .05 else 0.

    def wait_until(self, deadline):
        while self.t < deadline:
            self.emit()
            self.advance()
            self.t += PERIOD

    def emit(self):
        from scipy.spatial.transform import Rotation
        mat = base_flange(self.q)
        x, y, z = mat[:3, 3]
        rx, ry, rz = Rotation.from_matrix(mat[:3,:3]).as_euler("xyz")
        values = {STATUS:(1,0,0,0) if self.take.replay else (2,11,1,0),
                  XY:(x,y), ZRX:(z,rx), RYRZ:(ry,rz),
                  J12:tuple(self.q[:2]), J34:tuple(self.q[2:4]), J56:tuple(self.q[4:]),
                  GRIP:(self.gap/1000,64,0,self.force)}
        for i,k in enumerate(IDS):
            rx_ns = self.t+i*10_000
            self.latest[k] = Sample(rx_ns+5_000, values[k], rx_ns)
            self.take.feedback(k, self.latest[k])
        for col, k in enumerate(self.take.cameras):
            number = self.frame[k]
            stamp = (col+1)*2_000_000 + number*NS//FPS
            if stamp >= self.t+PERIOD:
                continue
            rgb = np.full((HEIGHT, WIDTH, 3), (30+col*15, 60, 70), np.uint8)
            for line, msg in enumerate((f"SIM   {k}   #{number+1}", f"{stamp/NS:.3f} s",
                                        f"{self.gap:.1f} mm   {self.force:+.3f} N")):
                cv2.putText(rgb, msg, (32, 110+line*58), cv2.FONT_HERSHEY_SIMPLEX,
                            .85, (220, 240, 245), 2, cv2.LINE_AA)
            # Backpressure only in the accelerated simulator. Live overload still aborts.
            while self.take.images.qsize() >= 60:
                if self.take.error:
                    raise self.take.error
                time.sleep(.002)
            if k == TOP:
                rgb, _ = scene(self.q, self.mask, hand=not self.take.replay)
            stencil = self.mask.stencil(self.q) if k == TOP and not self.take.reference else None
            self.take.frame(k, stamp, number+1, rgb, stencil, paired=self.latest,
                            pair_ns=stamp+50_000, ready_ns=stamp+600_000,
                            device=(number*1000/FPS, b"synthetic", number*1_000_000//FPS, 1000))
            self.frame[k] += 1


def fixture(folder, samples=None):
    """Generate a separate v2 demonstration, including two holds and two releases."""
    take = Take(folder, synthetic_config(), simulated=True, epoch_offset=EPOCH, reserve_training=False)
    try:
        if samples is None:
            t = np.arange(501)*.01
            q = np.tile([0., .7, -.7, 0., 0., 0.], (len(t), 1))
            q[:,0] = .04*np.sin(t*2)
            gap = np.interp(t, [0,1,1.4,1.8,2.2,3.,3.4,3.6,4.9,5.],
                            [56,56,68,68,56,56,68,68,2,2])
            force = np.where(t <= 1, -.32, np.where((t >= 2.2) & (t <= 3), -.26, 0.))
            samples = q, gap, force
        port = SimPort(take, samples[0][0], 0., 0.)
        for port.q, port.gap, port.force in zip(*samples, strict=True):
            port.emit()
            port.t += PERIOD
    except BaseException:
        take.finish("interrupted")
        raise
    return take.finish("success")


def simulate(plan, folder, port_class=SimPort):
    take = Take(folder, synthetic_config(), simulated=True, epoch_offset=EPOCH,
                replay=True, reference=plan.reference, reserve_training=False)
    log, done = [], False
    try:
        stops = [e["gap_mm"] for e in plan.events if e["kind"] == "hold" and e["step"]]
        port = port_class(take, plan.q[0], plan.gap[0], plan.contact[0], stops)
        port.wait_until(100_000_000)
        play(plan, port, log)
        port.wait_until(port.now()+300_000_000)
        done = True
    finally:
        result = finalize(take, plan, log, completed=done)
    return result
