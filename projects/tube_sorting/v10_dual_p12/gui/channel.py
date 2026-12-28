"""Owned process and line framing. Qt never imports the hardware or inference stack."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PyQt5.QtCore import QProcess, QProcessEnvironment, pyqtSignal

from .protocol import PREFIX


class Worker(QProcess):
    packet = pyqtSignal(dict)
    info = pyqtSignal(str)
    done = pyqtSignal(bool)

    def __init__(self, parent):
        super().__init__(parent)
        self.pending = b""
        self.readyReadStandardOutput.connect(self.receive)
        self.readyReadStandardError.connect(self.read_error)
        self.errorOccurred.connect(self.problem)
        self.finished.connect(self.complete)

    def launch(self, record):
        root = Path(__file__).resolve().parents[2]
        self.setWorkingDirectory(str(root))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", str(Path.cwd()) + os.pathsep + env.value("PYTHONPATH"))
        env.insert("PYTHONIOENCODING", "utf-8")
        args = ["-B", "-u", "-m", "v10_dual_p12.gui.worker"]
        if record is not None:
            args += ["--record", str(record.resolve())]
        else:
            parent = str(os.getpid())
            env.insert("V10_STATION_PARENT", parent)
            args += ["--station-parent", parent]
        self.setProcessEnvironment(env)
        self.start(sys.executable, args)

    def receive(self):
        buf = self.pending + bytes(self.readAllStandardOutput())
        *lines, self.pending = buf.split(b"\n")
        for line in lines:
            msg = line.decode("utf-8", "replace").rstrip()
            if msg.startswith(PREFIX):
                self.packet.emit(json.loads(msg[len(PREFIX) :]))
            elif msg:
                self.info.emit(msg)

    def read_error(self):
        error = bytes(self.readAllStandardError()).decode("utf-8", "replace").strip()
        if error:
            self.info.emit(error)

    def answer(self, ticket, action, pair):
        data = {"ticket": ticket, "action": action, "pair": pair}
        self.write((json.dumps(data) + "\n").encode("utf-8"))

    def problem(self, err):
        self.info.emit(self.errorString())
        if err == QProcess.FailedToStart:
            self.packet.emit({"kind": "failed", "message": self.errorString()})
            self.done.emit(False)

    def complete(self, code, status):
        self.receive()
        self.read_error()
        self.done.emit(status == QProcess.NormalExit and code == 0)
