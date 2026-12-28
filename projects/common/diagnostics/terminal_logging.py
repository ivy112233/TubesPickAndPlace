"""Shared, dependency-free terminal logging for robot projects."""

from __future__ import annotations

import logging
import re
import sys
from typing import TextIO


LOG_FORMAT = "%(asctime)s | %(filename)s [%(lineno)d] | %(levelname)s | %(message)s"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain_text(value: str) -> str:
    """Remove terminal colors before saving text or displaying it in Tk."""
    return _ANSI.sub("", value)


class ColorFormatter(logging.Formatter):
    """Color each record without modifying it for other logging handlers."""

    def __init__(self, *, color: bool = True):
        super().__init__(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
        self.color = color

    def format(self, record: logging.LogRecord) -> str:
        value = super().format(record)
        if not self.color:
            return value
        if record.levelno >= logging.ERROR:
            code = "31"
        elif record.levelno >= logging.WARNING:
            code = "33"
        elif record.levelno >= logging.INFO:
            code = "32"
        else:
            code = "34"
        return f"\033[{code}m{value}\033[0m"


class ConsoleHandler(logging.StreamHandler):
    """Follow stdout redirection so GUI workers also capture runtime logs."""

    def __init__(self, stream: TextIO | None = None):
        super().__init__(stream)
        self.fixed_stream = stream

    def emit(self, record: logging.LogRecord) -> None:
        # Handler.handle holds the handler lock, including across worker threads.
        self.stream = self.fixed_stream if self.fixed_stream is not None else sys.stdout
        super().emit(record)


def configure_logging(namespace: str, *, stream: TextIO | None = None, color: bool = True) -> logging.Logger:
    """Enable every project log level while leaving third-party/root loggers alone."""
    logger = logging.getLogger(namespace)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = next((h for h in logger.handlers if isinstance(h, ConsoleHandler)), None)
    if handler is None:
        handler = ConsoleHandler(stream)
        logger.addHandler(handler)
    else:
        handler.fixed_stream = stream
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(ColorFormatter(color=color))
    return logger
