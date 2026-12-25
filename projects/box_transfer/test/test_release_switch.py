import sqlite3
from contextlib import closing

import numpy as np
import pytest

from tube_box_transfer.policy import release_switch
from tube_box_transfer.policy.act_trace import ActTick, ActTrace


def test_feedback_gate_and_fresh_history(monkeypatch):
    def decode(chunk, q):
        plan = np.zeros((50, 8))
        plan[:, :3] = q[:3] + chunk[:, :3]
        plan[:, 6] = 1.
        plan[:, 7] = chunk[:, 6]
        return plan

    monkeypatch.setattr(release_switch, "decode_chunk", decode)
    mix = release_switch.ReleaseSwitchACT()
    q = np.array([0., .26, .12, 0., 0., 0., .09])
    joint = np.zeros((50, 7))
    base = joint.copy()
    joint[:, 6] = base[:, 6] = .09
    base[:, 0] = .1
    for t in (0, 1, 2, 3, 4, 6, 7, 8):
        assert mix.step(t, q, joint, base)[0] == 0
    assert mix.events == {"release": 2}
    base[:, 0] = .008
    for t in range(9, 17):
        assert mix.step(t, q, joint, base)[0] == pytest.approx(.001*(t-8))
    assert mix.events["switch"] == 9 and mix.events["base"] == 16
    assert not mix.joint
    q[1], q[6] = .21, .005
    for t in range(17, 20):
        mix.step(t, q, joint, base)
    q[1], q[6] = .24, .04
    for t in range(20, 23):
        mix.step(t, q, joint, base)
    assert mix.events["push"] == 22
    base[:, 1] = -.006
    for t in (23, 24, 25, *range(27, 34)):
        mix.step(t, q, joint, base)
    assert "withdraw" not in mix.events
    target = mix.step(34, q, joint, base)
    assert mix.events["withdraw"] == 34
    assert target[1] == pytest.approx(.234)
    assert target[7] == pytest.approx(.09)


def test_dual_trace_roundtrip(tmp_path):
    path = tmp_path/"dual.sqlite3"
    img = np.zeros((8, 8, 3), np.uint8)
    row = ActTick(0, 0., (0., 0.), 0., 0., (img, img), np.zeros(7),
                  chunk=np.zeros((50, 7)), base_chunk=np.ones((50, 7)),
                  ensemble_tcp=np.arange(8))
    with ActTrace(path, 50, relative_tcp=True, hybrid=True) as trace:
        trace.submit(row)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("pragma user_version").fetchone()[0] == 3
        a, b, c = db.execute("""select ticks.chunk_f32,base_chunks.chunk_f32,xyz_quat_width_f64
            from ticks join base_chunks using(tick) join tcp_targets using(tick)""").fetchone()
        np.testing.assert_array_equal(np.frombuffer(a, '<f4'), np.zeros(350))
        np.testing.assert_array_equal(np.frombuffer(b, '<f4'), np.ones(350))
        np.testing.assert_array_equal(np.frombuffer(c, '<f8'), np.arange(8))
