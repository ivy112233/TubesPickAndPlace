"""No camera lease, physical interface or real CAN binding is allowed in these tests."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace as Box

import pytest

from v5_dual import execute


class Terminal:
    def __init__(self, line):
        self.line = line

    def isatty(self):
        return True

    def fileno(self):
        return -1

    def readline(self):
        return self.line


@pytest.mark.parametrize("answer,ok", [("HELD AG4\n", True), ("HELD AH4\n", False), ("\n", False)])
def test_station_review_only_continues_on_exact_order(monkeypatch, answer, ok):
    tty = Terminal(answer)
    monkeypatch.setattr(execute, "sys", Box(stdin=tty))
    monkeypatch.setattr(execute, "termios", Box(tcflush=lambda *a: None, TCIFLUSH=0))
    replies = iter([[], [tty]])
    monkeypatch.setattr(execute, "select", Box(select=lambda *a: (next(replies), [], [])))
    checks = []
    assert execute.review_lift("AG4", lambda: checks.append(True)) is ok
    assert len(checks) == 2


def test_terminal_dispatch_isolated_from_grid02_actor(tmp_path, monkeypatch):
    pair = ("AG4", "BE4")
    tty = Terminal("")
    events = []
    link = dict(channel="memory", serial="stub")
    device = Box(close=lambda: events.append("close"))
    rig = Box(session=lambda: nullcontext(), is_set=lambda: False)
    monkeypatch.setattr(execute, "sys", Box(stdin=tty, stdout=tty))
    monkeypatch.setattr(execute, "signal", Box(SIGINT=2, SIGTERM=15, SIGHUP=1, signal=lambda *a: None))
    monkeypatch.setattr(execute.dry, "prompt", events.append)
    monkeypatch.setattr(execute.deploy, "binding", lambda: link)
    monkeypatch.setattr(execute.deploy, "Rig", lambda *a: rig)
    monkeypatch.setattr(execute.deploy, "PickDevices", lambda *a, **kw: device)
    monkeypatch.setattr(execute.ga, "load", lambda: pytest.fail("Grid02 policy loaded"))

    def memory(setup, owner, dev, binding, actor):
        assert setup.actor is None and actor.seed == 419
        assert owner is rig and dev is device and binding == link
        assert owner.obs3_first and owner.pair == pair
        events.append("memory")
        return {"virtual": True}

    monkeypatch.setattr(execute, "perform", memory)
    assert execute.run(tmp_path, pair, 419) == {"virtual": True}
    assert events == ["RUN V5 AG4 BE4", "memory", "close"]
