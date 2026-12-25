"""Offline tests. Never call connect(). Exercise actual SDK packers against mock feedback."""

import sys
import json
import time
import struct
from types import SimpleNamespace
from unittest.mock import Mock, patch
from dataclasses import replace
import pytest
import numpy as np
import can
import practice as p
from guide import Model, Guide, Guard, HOLD_KP, TAU_MAX
from simulate import Q0, trial, plant, mj


def offline_driver(fw="v189"):
    a, g = p.arm_factory("can0", fw)
    assert a._ctx.get_comm() is None
    tx = []
    a._send_msg = lambda msg: tx.append(a._parser.pack(msg))
    return a, p.Monitor(a, g), tx


def feed(
    a,
    q=Q0,
    gap=0.04,
    enabled=True,
    ctrl=1,
    motion=6,
    err=0,
    teach=0,
    fault=0,
    gripper=0,
    stale=(),
    lag=1.0,
    when=None,
):
    now = when or time.time()

    def packet(i, data):
        a._ctx._run_parser_packet_funs(
            can.Message(
                timestamp=now - (lag if i in stale else 0.0),
                arbitration_id=i,
                data=data,
                is_extended_id=False,
            )
        )

    packet(0x2A1, [ctrl, err, motion, teach, 0, 0, 0, 0])
    for k in range(3):
        packet(
            0x2A5 + k,
            struct.pack(">ii", *np.rint(np.rad2deg(q[k * 2 : k * 2 + 2]) * 1000).astype(int)),
        )
    packet(0x2A8, struct.pack(">ihBB", round(gap * 1e6), 0, gripper, 0))
    for i in range(6):
        packet(0x261 + i, [0, 240, 0, 30, 30, 64 * int(enabled) + fault, 0, 0])


@pytest.mark.parametrize(
    "version,profile", [("S-V1.8-8", "v188"), ("S-V1.8-9", "v189"), ("S-V1.9-0", "v189")]
)
def test_sdk_sign_and_width(version, profile):
    a, m, tx = offline_driver(profile)
    a.get_firmware = lambda **kw: {"software_version": version}
    assert p.firmware(a) == profile
    feed(a)
    s = m.read(live=True)
    assert np.max(abs(s.q - Q0)) < 1e-5 and s.gap == pytest.approx(0.04)
    c = Guide(Model(175)).step(s.q, s.gap, 0.005)
    a.set_motion_mode("mit")
    p.send(a, c)
    a.electronic_emergency_stop()
    assert [msg.arbitration_id for msg in tx] == [0x151, *range(0x15A, 0x160), 0x150]
    assert tx[0].data[:4] == bytes([1, 6, 50, 173])
    assert tx[-1].data[0] == 1
    for i, msg in enumerate(tx[1:7]):
        st = -1 if profile == "v188" and i in (3, 4) else 1
        pos = int.from_bytes(msg.data[:2], "big") / 65535 * 25 - 12.5
        tau = ((int.from_bytes(msg.data[-2:], "big") & 4095) / 4095 * 32 - 16) * a.get_config()[
            "joint_torque_c"
        ][i]
        assert abs(pos - st * s.q[i]) < 0.0004
        assert abs(tau - st * c.ff[i]) < 0.009
    assert all(msg.arbitration_id != 0x159 for msg in tx)


@pytest.mark.parametrize("code", ["", "S-V1.8-2", "S-V1.8-7", "S-V1.9-1", "S-V1.8-90"])
def test_unknown_firmware(code):
    a, m, tx = offline_driver()
    a.get_firmware = lambda **kw: {"software_version": code}
    with pytest.raises(Guard):
        p.firmware(a)
    assert not tx


@pytest.mark.parametrize(
    "bad",
    [
        dict(ctrl=2),
        dict(teach=1),
        dict(err=7),
        dict(motion=1),
        dict(fault=8),
        dict(gripper=64),
        dict(enabled=False),
        dict(stale=(0x2A5,)),
        dict(stale=(0x2A6,), lag=0.02),
        dict(stale=(0x2A7,)),
        dict(stale=(0x2A1,)),
        dict(stale=(0x264,)),
        dict(stale=(0x2A8,)),
        dict(gap=0.111),
    ],
)
def test_reject_feedback(bad):
    a, m, tx = offline_driver()
    feed(a, **bad)
    with pytest.raises(Guard):
        m.read(live=True)
    assert not tx


def test_command_conflict():
    a, m, tx = offline_driver()
    feed(a)
    a._ctx._run_parser_packet_funs(can.Message(arbitration_id=0x159, data=bytes(8)))
    with pytest.raises(Guard):
        m.read()
    assert not tx


def test_stopped_teaching_is_distinct_from_active_teaching():
    arm, mon, tx = offline_driver()
    feed(arm, ctrl=2, teach=2, motion=1)
    s = mon.read()
    assert p.needs_transfer(s) and s.teach == 2 and s.control == 2
    with pytest.raises(Guard):
        mon.read(live=True)
    with pytest.raises(Guard):
        p.ready(mon, Model(175), False)  # original path for A
    for ctrl, teach in [(2, 0), (2, 1), (2, 3), (2, 4), (1, 1), (3, 2), (7, 2)]:
        feed(arm, ctrl=ctrl, teach=teach, motion=1)
        with pytest.raises(Guard):
            mon.read()
    assert not tx


def make_transfer():
    arm, mon, _ = offline_driver()
    feed(arm, ctrl=2, teach=2, motion=1)
    bus = Mock()
    comm = SimpleNamespace(send_bus=bus)
    gate = p.TxGate(SimpleNamespace(_ctx=SimpleNamespace(get_comm=lambda: comm)))
    return arm, gate, bus, replace(mon.read(), at_target=False)


@pytest.mark.parametrize("key", ["t", "q", "r", "a", " ", "\n", "p"])
def test_one_local_key_only(key):
    with patch.object(p, "keyboard") as keyboard, patch("builtins.input", side_effect=AssertionError):
        keyboard.return_value.__enter__.return_value = Mock(side_effect=["", key])
        if key == "t":
            p.wait_teach_key()
        else:
            with pytest.raises(Guard, match="取消"):
                p.wait_teach_key()


def test_estop_rejected_before_cameras_or_control(tmp_path):
    from contextlib import nullcontext
    from test_station import packets

    frames = list(packets(0, 0, 0, time.time()))
    frames[0].data[1] = 1
    bus = Mock()
    bus.recv.side_effect = frames + [None]
    args = SimpleNamespace(arm="B", live=True, enable=False, info={}, link={},
                           closed_mm=0, output=tmp_path)
    with (patch("passive.socket", return_value=nullcontext(bus)),
          patch.object(p, "Cameras") as cam, patch.object(p, "connect") as connect,
          pytest.raises(Guard, match="急停")):
        p.capture(args, {}, Model(175))
    bus.send.assert_not_called()
    cam.assert_not_called()
    connect.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_start_motion_reports_joint_and_range():
    arm, gate, bus, s = make_transfer()
    q = s.q.copy()
    q[3] -= np.deg2rad(0.235)
    mon = Mock()
    mon.read.side_effect = [s, s, replace(s, q=q)]
    with pytest.raises(p.StartMotion, match="J4.*0.2350") as caught:
        p.ready(mon, Model(175), False, prepare=True)
    assert caught.value.details["range_deg"] == pytest.approx([0, 0, 0, .235, 0, 0])
    assert not gate.live
    bus.send.assert_not_called()


@pytest.mark.parametrize("retry", ["cancel", "confirm", "transfer_error", "exit_error"])
def test_b_motion_retry_only_before_control(tmp_path, retry):
    arm, gate, bus, s = make_transfer()
    args = SimpleNamespace(arm="B", enable=False, seconds=10, link={"channel":"can0"}, info={})
    journal = SimpleNamespace(cam=Mock(), root=tmp_path, worker_error=None)
    failure = p.StartMotion(s.q, s.q + np.array([0, 0, 0, .004, 0, 0]), .25)
    def reply():
        assert not gate.live
        bus.send.assert_not_called()
        if retry == "cancel" and prompt.call_count == 2:
            raise Guard("取消")

    with (
        patch.object(sys.stdin, "isatty", return_value=True),
        patch.object(p, "keyboard"),
        patch.object(p.station, "resolve", return_value=args.link) as resolve,
        patch.object(p, "wait_teach_key", side_effect=reply) as prompt,
        patch.object(p, "ready", side_effect=[failure, s]) as ready,
        patch.object(p, "transfer", return_value=s) as transfer,
        patch.object(p, "enter") as enter,
        patch.object(p, "run_loop") as run,
        patch.object(p, "stop") as stop,
    ):
        if retry == "transfer_error":
            transfer.side_effect = failure
        if retry == "exit_error":
            transfer.side_effect = [s, Guard("退出保持未确认")]
        if retry == "confirm":
            p.practice(arm, Mock(), Model(175), args, gate, journal)
        else:
            with pytest.raises(Guard, match={"cancel":"取消", "exit_error":"退出保持未确认",
                                             "transfer_error":"J4"}[retry]):
                p.practice(arm, Mock(), Model(175), args, gate, journal)
        assert prompt.call_count == 2
        assert ready.call_count == resolve.call_count == (1 if retry == "cancel" else 2)
        assert stop.call_count == int(retry in ("transfer_error", "exit_error"))
        assert transfer.call_count == {"cancel": 0, "confirm": 2, "exit_error": 2, "transfer_error": 1}[retry]
        if retry in ("confirm", "exit_error"):
            assert transfer.call_args.kwargs["exiting"] is True
        assert enter.call_count == run.call_count == int(retry in ("confirm", "exit_error"))
        assert json.loads((tmp_path/"startup_motion_01.json").read_text())["largest_joint"] == 4


def test_exit_requires_mit_then_allows_only_one_current_pose_and_no_more_mit():
    arm, gate, bus, s = make_transfer()
    mit = replace(s, control=1, motion=6)
    with pytest.raises(Guard):
        gate.prepare_mode(arm, mit, exiting=True)
    gate.live = True
    for bad in (s, replace(mit, motion=1), replace(mit, control=0), replace(mit, grip_on=True),
                replace(mit, enabled=[False]*6), replace(mit, stamp=s.stamp-1)):
        with pytest.raises(Guard):
            gate.prepare_mode(arm, bad, exiting=True)
    bus.send.assert_not_called()
    gate.hold_sent = True
    gate.prepare_mode(arm, mit, exiting=True)
    frames = [c.args[0] for c in bus.send.call_args_list]
    assert [x.arbitration_id for x in frames] == [0x151, 0x155, 0x156, 0x157]
    assert struct.unpack(">6i", b"".join(x.data for x in frames[1:])) == tuple(
        np.rint(np.rad2deg(mit.q)*1000).astype(int))
    with pytest.raises(Guard):
        gate.prepare_mode(arm, mit, exiting=True)
    with pytest.raises(Guard):
        gate.send(can.Message(arbitration_id=0x15A, is_extended_id=False, data=bytes(8)))
    gate.send(can.Message(arbitration_id=0x150, is_extended_id=False, data=[1]+[0]*7))
    assert bus.send.call_count == 5


def test_hold_frames_require_authorization_and_exact_feedback():
    arm, gate, bus, s = make_transfer()
    with pytest.raises(Guard):
        gate.prepare_mode(arm, s)
    gate.live = True
    standby = replace(s, control=0)
    for bad in (replace(s, stamp=s.stamp-1), replace(s, grip_on=True), replace(s, teach=1),
                replace(s, enabled=[False]*6), replace(s, control=1)):
        with pytest.raises(Guard):
            gate.prepare_mode(arm, bad)
    wrong = arm._deal_move_j_msgs((s.q + 0.01).tolist())
    with patch.object(arm, "_deal_move_j_msgs", return_value=wrong), pytest.raises(Guard):
        gate.prepare_mode(arm, standby)
    bus.send.assert_not_called()
    gate.prepare_mode(arm, s)
    with pytest.raises(Guard):
        gate.prepare_mode(arm, s)
    gate.prepare_mode(arm, standby)
    with pytest.raises(Guard):
        gate.prepare_mode(arm, standby)
    frames = [c.args[0] for c in bus.send.call_args_list]
    assert [f.arbitration_id for f in frames] == [0x151, 0x151, 0x155, 0x156, 0x157]
    for f in frames:
        with pytest.raises(Guard):
            gate.send(f)  # no general MoveJ/standby permission


@pytest.mark.parametrize("failure", ["no_standby", "old", "movement", "axis", "grip", "no_target",
                                     "no_can", "no_movej"])
def test_transfer_never_enters_mit_on_missed_ack_or_motion(failure):
    arm, gate, bus, s = make_transfer()
    gate.live = True
    stamp = s.stamp + 0.01
    standby = replace(s, control=0, status_stamp=stamp, stamp=stamp, grip_stamp=stamp)
    current = replace(standby, status_stamp=stamp+.01, stamp=stamp+.01, grip_stamp=stamp+.01)
    wrong = {
        "no_standby": s, "old": replace(standby, status_stamp=s.stamp-1),
        "movement": replace(standby, q=s.q+0.004),
        "axis": replace(standby, enabled=[False]+[True]*5),
        "grip": replace(standby, grip_on=True),
        "no_target": replace(current, control=1, at_target=False),
        "no_can": current,
        "no_movej": replace(current, control=1, motion=0),
    }[failure]
    mon = Mock()
    phase_two = failure in ("no_target", "no_can", "no_movej")
    mon.read.side_effect = [standby, wrong] if phase_two else [wrong]
    ticks = [0, 0.1, 0.2, 0.3, 3] if phase_two else [0, 0.1, 3]
    wall = [int(s.stamp * 1e9)] * 2 + [int(stamp * 1e9)] * 2
    with (patch.object(p, "wall_ns", side_effect=wall),
          patch.object(p.time, "sleep"),
          patch.object(p.time, "perf_counter", side_effect=ticks),
          pytest.raises(Guard) as error):
        trace = []
        p.transfer(arm, mon, Model(175), gate, s, trace=trace)
    if phase_two:
        why = {"no_target": "未报告到位", "no_can": "未确认切换到 CAN", "no_movej": "MoveJ 模式未确认"}
        assert why[failure] in str(error.value)
        assert trace[-1]["control"] == wrong.control and trace[-1]["fresh"]
    frames = [c.args[0] for c in bus.send.call_args_list]
    assert len(frames) == (5 if phase_two else 1)
    assert all(f.arbitration_id not in p.JOINT_IDS and f.arbitration_id != 0x159 for f in frames)
    assert all(f.data[1] == 1 for f in frames if f.arbitration_id == 0x151)


@pytest.mark.parametrize("mass", [float("nan"), -1, 300])
def test_mass(mass):
    with pytest.raises(Guard):
        Model(mass)


@pytest.mark.parametrize(
    "change",
    [
        dict(q=np.deg2rad([0, -0.001, 0, 0, 0, 0])),
        dict(q=[np.nan] * 6),
        dict(q=[0.1] * 4),
        dict(gap=-0.02),
        dict(dt=0.04),
        dict(dt=0.0),
    ],
)
def test_guards(change):
    args = dict(q=Q0, gap=0.05, dt=0.005)
    args.update(change)
    with pytest.raises(Guard):
        Guide(Model(175.0)).step(**args)


def test_joint_bounds_use_full_urdf_range():
    model = Model(175)
    np.testing.assert_array_equal(model.lo, model.limits[:, 0])
    np.testing.assert_array_equal(model.hi, model.limits[:, 1])
    for pose in (np.zeros(6), model.lo, model.hi):
        cmd = Guide(model).step(pose.copy(), 0.05, 0.005)
        assert cmd.mode == "LOCK" and np.array_equal(cmd.ref, pose)
    for axis in range(6):
        for edge, direction in [(model.lo, -1), (model.hi, 1)]:
            q = edge.copy()
            q[axis] += direction * np.deg2rad(0.001)
            with pytest.raises(Guard, match=f"J{axis + 1} "):
                model.validate(q, 0.05)


def test_physical_limits_and_tau():
    loop = Guide(Model(175))
    loop.step(Q0, 0.1, 0.005)
    with pytest.raises(Guard, match="step"):
        loop.step(Q0 + 0.03, 0.1, 0.005)
    with pytest.raises(Guard, match="torque"):
        Model(175).validate([0, 2.7, -2.4, 0, 0, 0], 0.02)


def test_shove_and_stop():
    c = Guide(Model(175.0))
    states = []
    for i in range(300):
        q = Q0.copy()
        q[1] += min(0.14, max(0.0, (i - 60) * 0.001))
        cmd = c.step(q, 0.04, 0.005, "a" if i == 0 else "")
        states.append(cmd.mode)
    assert "DRAG" in states and states[-1] == "HOLD"
    assert np.allclose(cmd.ref, q)
    assert np.all(cmd.kd > 0)
    assert c.step(q, 0.04, 0.005, " ").mode == "LOCK"
    with pytest.raises(Guard):
        c.step(q + 0.25, 0.04, 0.005)


@pytest.mark.parametrize("mass,gap", [(130.0, 0), (185.0, 0.07), (220.0, 0.1)])
def test_gravity(mass, gap):
    model = Model(mass)
    m, d = plant(model, gap)
    for q in np.random.default_rng(3).uniform(model.lo, model.hi, (12, 6)):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        assert np.max(abs(model.gravity(q, gap) - d.qfrc_bias)) < 1e-6


@pytest.mark.parametrize("delta", [-30.0, 0, 30.0])
def test_no_runaway(delta):
    trace = trial(Q0, delta, release=1.95)
    xyz = np.array([v[2:5] for v in trace])
    assert np.linalg.norm(xyz[390] - xyz[0]) > 60
    assert np.linalg.norm(xyz[-1] - xyz[390]) < 5
    assert all(v[1] == "HOLD" for v in trace[-200:])


def test_attempted_stop_on_fault(tmp_path):
    a, m, tx = offline_driver()
    args = SimpleNamespace(log=tmp_path / "sample.csv", enable=False, seconds=10)
    feed(a)
    with (
        patch("builtins.input", return_value="PIPER-X SUPPORTED"),
        patch.object(sys.stdin, "isatty", return_value=True),
        patch.object(p, "keyboard"),
        patch.object(p, "ready", return_value=m.read()),
        patch.object(p, "run_loop", side_effect=Guard("fake fault")),
        patch.object(p, "enter", return_value=Guide(Model(175))),
        patch.object(
            a,
            "get_arm_status",
            side_effect=lambda: SimpleNamespace(
                timestamp=p.wall_ns() * 1e-9 - 0.005, msg=SimpleNamespace(arm_status=1)
            ),
        ),
    ):
        with pytest.raises(Guard, match="fake fault"):
            p.practice(
                a,
                m,
                Model(175),
                args,
                SimpleNamespace(),
                SimpleNamespace(
                    cam=SimpleNamespace(verify=lambda: None), root=tmp_path, worker_error=None
                ),
            )
    assert tx[-1].arbitration_id == 0x150
    assert all(f.arbitration_id in (p.JOINT_IDS | {0x150, 0x151}) for f in tx)


@pytest.mark.parametrize(
    "fid,data",
    [
        (0x159, [0] * 8),
        (0x471, [7, 2] + [0] * 6),
        (0x471, [255, 2] + [0] * 6),
        (0x150, [2] + [0] * 7),
        (0x151, [1, 1] + [0] * 6),
        (0x155, [0] * 8),
    ],
)
def test_gate_blocks_non_arm_payloads(fid, data):
    class Fake:
        def __init__(self):
            self.send_bus = self

    gate = p.TxGate(SimpleNamespace(_ctx=SimpleNamespace(get_comm=Fake)))
    gate.live = gate.enable = True
    with pytest.raises(Guard):
        gate.send(can.Message(arbitration_id=fid, is_extended_id=False, data=data))


def test_timing_probe_recognizes_overrun_before_handoff():
    a, mon, tx = offline_driver()
    feed(a)
    with (
        patch.object(p.time, "perf_counter", side_effect=[0.0, 0.002, 0.048]),
        patch.object(p.time, "sleep"),
    ):
        with pytest.raises(Guard, match="preflight period"):
            p.timing_probe(mon, Model(175), n=1)
    assert not tx


def test_unlock_keeps_previous_hold_position():
    ctrl = Guide(Model(175))
    ctrl.step(Q0, 0.04, 0.005)
    q = Q0.copy()
    q[1] += 0.003
    cmd = ctrl.step(q, 0.04, 0.005, "a")
    assert cmd.mode == "HOLD" and np.allclose(cmd.ref, Q0)
    assert np.allclose(ctrl.step(q, 0.04, 0.005, " ").ref, q)


def test_small_coherent_multi_joint_push():
    ctrl = Guide(Model(175))
    for i in range(140):
        q = Q0.copy()
        q[1:5] += min(0.018, i * 0.00016)
        c = ctrl.step(q, 0.05, 0.005, "a" if i == 0 else "")
        if c.mode == "DRAG":
            break
    assert c.mode == "DRAG" and np.max(abs(q - Q0)) < np.deg2rad(1.25)
    for _ in range(100):
        c = ctrl.step(q, 0.05, 0.005)
    assert c.mode == "HOLD"


def test_hand_shared_translation_regression():
    from hand_test import POSES, simulate

    r = simulate(POSES[1], np.eye(3)[2], -20.0, 0.0)
    assert r["acquired"] and r["tcp_end_mm"] < 7.0


@pytest.mark.parametrize("dm", [-30, 0, 30])
def test_no_drag_without_hand(dm):
    from hand_test import POSES, simulate

    r = simulate(POSES[1], np.zeros(3), dm, 0.0, stroke=0.0, delay=2)
    assert not r["drag_false"]


def test_offline_trim_rejects_missing_or_biased_data():
    from inspect_log import fit

    points = [(np.ones(6) * 0.2 * i, np.ones(6) * 3.06, np.ones(6) * 3) for i in range(6)]
    assert fit(points, 175)["factor"] == [1.0, 1.01, 1.01, 1.01, 1.0, 1.0]
    with pytest.raises(Guard):
        fit(points[:3], 175)
    with pytest.raises(Guard):
        fit([(a, b * 1.3, c) for a, b, c in points], 175)
