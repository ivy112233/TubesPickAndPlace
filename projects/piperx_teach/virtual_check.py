"""Integration check. Two in-process python-can VirtualBus endpoints, no hardware."""

import io, struct, csv, threading, time, math
from unittest.mock import patch
from collections import Counter
from types import SimpleNamespace
from can.interfaces.virtual import VirtualBus
from can import Message
import practice as p
from clock_io import wall_ns
from guide import Model, Guard


def check(fw, enable, journal=None, software=None, installation=None):
    software = software or ("S-V1.8-" + fw[-1])
    name = "R4_IN_PROCESS_TEST"
    a, g = p.arm_factory(name, fw)
    mon = p.Monitor(a, g)
    # Instantiate only VirtualBus, even if the user's machine has physical CAN.
    cfg = a._ctx._config["comm"]["can"]
    cfg.update(interface="virtual", enable_check_can=False, timeout=0.02)
    tx = Counter()
    armed = set() if enable else set(range(1, 7))
    stop = threading.Event()
    errors = []
    motion_epoch = None
    stopped = installation is not None
    initial = [(-2362, 27907), (-13506, -6729), (-412, -3286)] if stopped else [
        (5000, 80000), (-85000, 5000), (13500, 5500)]
    final_pose = [(initial[0][0] + 2800, initial[0][1]), *initial[1:]]
    startup = [(0, 1), (1, 1), 0x155, 0x156, 0x157]
    finished = [*startup, (1, 6), (1, 1), 0x155, 0x156, 0x157]
    sequence = []

    def worker(bus):
        def send(i, d):
            bus.send(
                Message(timestamp=wall_ns() * 1e-9, arbitration_id=i, is_extended_id=False, data=d)
            )

        try:
            ctrl, mode, err = (2 if stopped else 0 if enable else 1), 1, 0
            teach, pending = (2, 1) if stopped else (0, 0)
            next_report = time.perf_counter()
            while not stop.is_set():
                frame = bus.recv(timeout=max(0.0, next_report - time.perf_counter()))
                if frame is not None:
                    i = frame.arbitration_id
                    tx[i] += 1
                    if i == 0x4AF:
                        b = bytearray(88)
                        b[:8] = b"H-V1.2-1"
                        b[60:68] = software.encode()
                        for k in range(0, 88, 8):
                            send(0x4AF, b[k : k + 8])
                    elif i == 0x151:
                        ctrl, mode = frame.data[:2]
                        sequence.append((ctrl, mode))
                        if mode == 1:
                            assert stopped and frame.data[2:] == bytes([5, 0, 0, 0, 0, 0])
                            teach = 0
                            pending = 1
                        else:
                            assert (ctrl, mode) == (1, 6) and not pending
                    elif i in (0x155, 0x156, 0x157):
                        assert stopped and (ctrl, mode) == (1, 1)
                        exiting = (1, 6) in sequence
                        pose = final_pose if exiting else initial
                        assert struct.unpack(">ii", frame.data) == pose[i - 0x155]
                        sequence.append(i)
                        if i == 0x157:
                            assert sequence == (finished if exiting else startup)
                            pending = 0
                    elif i == 0x471:
                        assert frame.data[0] in range(1, 7)
                        armed.add(frame.data[0])
                    elif i == 0x150:
                        err = 1
                    else:
                        assert i in p.JOINT_IDS
                if time.perf_counter() >= next_report:
                    next_report = time.perf_counter() + 0.005
                    send(0x2A1, [ctrl, err, mode, teach, pending, 0, 0, 0])
                    # Artificial feedback only. There is no hardware transport in this test.
                    q1 = initial[0][0]
                    gap = 0 if journal is not None else 40000
                    if motion_epoch is not None:
                        elapsed = time.perf_counter() - motion_epoch
                        z = elapsed if elapsed < 6.55 else elapsed - 6.55
                        u = min(1.0, max(0.0, (z - 0.65) / 1.12))
                        q1 += round(4200 * (1.0 - math.cos(math.pi * u)))
                        k = min(1.0, max(0.0, (z - 3.55) / 1.12))
                        back = 2800 if stopped and elapsed >= 6.55 else 4200
                        q1 -= round(back * (1.0 - math.cos(math.pi * k)))
                        g = min(1.0, max(0.0, (z - 0.70) / 4.4))
                        gap = (
                            round(50000 * (1.0 - math.cos(2 * math.pi * g)))
                            if 0.70 < z < 5.1
                            else 0
                        )
                    for j, pair in enumerate([(q1, initial[0][1]), *initial[1:]]):
                        send(0x2A5 + j, struct.pack(">ii", *pair))
                    send(0x2A8, struct.pack(">ihBB", gap, 0, 0, 0))
                    for j in range(1, 7):
                        send(0x260 + j, [0, 240, 0, 30, 30, 64 * int(j in armed), 0, 0])
        except BaseException as e:
            errors.append(e)

    with (
        VirtualBus(name, preserve_timestamps=True) as peer,
        patch("can.interface.Bus", side_effect=lambda **kw: VirtualBus(name)),
    ):
        runner = threading.Thread(target=worker, args=(peer,), daemon=True)
        runner.start()
        try:
            a.connect()
            gate = p.TxGate(a)
            assert isinstance(gate.bus, VirtualBus)
            time.sleep(0.65)
            assert p.firmware_code(a) == software and p.ALLOWED[software] == fw
            model = p.make_model(installation) if stopped else Model(
                142.0, camera_g=105.0, camera_mm=(63.0, 26.0, 38.0))
            p.timing_probe(mon, model, n=60)
            if stopped:
                assert not enable and journal is not None
                keys = [(0.60, "r"), (6.5, "r"), (6.95, "r"), (12.85, "q")]

                def virtual_key():
                    nonlocal motion_epoch
                    if motion_epoch is None:
                        motion_epoch = time.perf_counter()
                    if keys and time.perf_counter() - motion_epoch > keys[0][0]:
                        return keys.pop(0)[1]
                    return ""

                def confirm():
                    assert not tx.keys() - {0x4AF} and isinstance(gate.bus, VirtualBus)
                    return "t"

                with (patch.object(p.sys.stdin, "isatty", return_value=True),
                      patch("builtins.input", side_effect=AssertionError),
                      patch.object(p, "keyboard") as keyboard):
                    keyboard.return_value.__enter__.side_effect = [confirm, virtual_key]
                    p.practice(a, mon, model, SimpleNamespace(arm="B", enable=False, seconds=14),
                               gate, journal)
                assert not errors and sequence == finished
                assert not tx[0x150] and not tx[0x471] and not tx[0x159] and tx[0x15a] > 30
                assert len(journal.events) == 2 and journal.issue is None
                return
            s = p.ready(mon, model, enable)
            assert not tx.keys() - {0x4AF}
            gate.live = True
            gate.enable = enable
            try:
                ctrl = p.enter(a, mon, model, enable, s)
                gate.enable = False
                buf = io.StringIO()
                start = time.perf_counter()
                press = iter(["a"])

                def key():
                    return "q" if time.perf_counter() - start > 0.65 else next(press, "")

                if journal is None:
                    p.run_loop(a, mon, ctrl, key, csv.writer(buf), 0.45)
                    assert ",HOLD," in buf.getvalue() and ",LOCK," in buf.getvalue()
                else:
                    motion_epoch = start
                    keys = [(0.05, "a"), (0.2, "r"), (6.1, "r"), (6.75, "r"), (12.65, "q")]

                    def record_key():
                        if time.perf_counter() - start > keys[0][0]:
                            return keys.pop(0)[1]
                        return ""

                    p.run_loop(a, mon, ctrl, record_key, journal, 14.0)
                    assert len(journal.events) == 2 and journal.issue is None
            finally:
                p.stop(a)
            assert not errors and (journal is not None or len(buf.getvalue().splitlines()) > 15)
            assert tx[0x471] == 6 * int(enable) and tx[0x150] == 1 and not tx[0x159]
            assert len({tx[i] for i in p.JOINT_IDS}) == 1 and tx[0x15A] > 30
            print(fw, "explicit enable", enable, "frames", {hex(k): v for k, v in tx.items()})
        finally:
            stop.set()
            runner.join(1)
            a.disconnect()


if __name__ == "__main__":
    check("v188", False)
    check("v189", True)
    check("v189", False, software="S-V1.9-0")
    print("PASS. Mock device only. No real bus, no physical motion.")
