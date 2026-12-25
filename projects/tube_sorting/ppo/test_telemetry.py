"""Fault and ordering tests for logging. Never touch robot devices."""
from io import StringIO
from threading import Event
from types import SimpleNamespace

import pytest

from .telemetry import StreamLog


def test_jsonl_stays_ordered_and_flushes_at_intent(tmp_path):
    path = tmp_path / "test.jsonl"
    with StreamLog(path) as log:
        for k in range(6):
            log.write(f"{k}\n")
        log.flush()
        assert path.read_text().splitlines() == list("012345")
        log.write("6\n")
    assert log.summary()["rows"] == 7 and path.read_text().endswith("6\n")
    assert not log.worker.is_alive()


def test_stalled_sink_never_blocks_control_and_backlog_is_fatal():
    started, release = Event(), Event()
    class Slow(StringIO):
        def write(self, line):
            started.set()
            if not release.wait(timeout=2.):
                raise TimeoutError("Producer waited on sink")
            return super().write(line)
    with StreamLog(SimpleNamespace(open=lambda *a, **kw: Slow())) as log:
        try:
            log.write("0\n")
            assert started.wait(timeout=.5)
            for k in range(32):
                log.write(f"{k+1}\n")
            with pytest.raises(RuntimeError, match="backlog"):
                log.write("33\n")
        finally:
            release.set()
    assert log.written == 33


def test_writer_fault_reaches_producer_and_fails_completion():
    class Failed(StringIO):
        def write(self, line):
            raise OSError("Test disk unavailable")
    with pytest.raises(RuntimeError, match="writer failed"):
        with StreamLog(SimpleNamespace(open=lambda *a, **kw: Failed())) as log:
            log.write("1\n")
            log.worker.join(timeout=.5)
            with pytest.raises(RuntimeError, match="writer failed"):
                log.check()
            with pytest.raises(RuntimeError, match="writer failed"):
                log.flush()
