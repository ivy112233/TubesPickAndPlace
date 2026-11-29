"""Shared, dependency-free terminal logging for V4 runtimes."""

import logging
import re
import sys
from typing import TextIO


LOG_FORMAT = "%(asctime)s | %(filename)s [%(lineno)d] | %(levelname)s | %(message)s"
PHASES = (
    "加载预热TAPIR", "更新占用", "前往放置粗位置", "进行放置伺服",
    "保存伺服结果", "前往抓取观察位", "跟踪目标试管", "进行抓取伺服",
    "下降抓取", "前往放置", "进行按压", "执行成功更新库存",
)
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


def configure_logging(*, stream: TextIO | None = None, color: bool = True) -> logging.Logger:
    """Enable every V4 level while leaving third-party/root loggers alone."""
    logger = logging.getLogger("wrist_tube_sorter")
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


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with the common V4 console configuration."""
    if not any(isinstance(h, ConsoleHandler)
               for h in logging.getLogger("wrist_tube_sorter").handlers):
        configure_logging()
    if name != "wrist_tube_sorter" and not name.startswith("wrist_tube_sorter."):
        name = f"wrist_tube_sorter.{name}"
    return logging.getLogger(name)


def log_phase(logger: logging.Logger, number: int) -> None:
    """Emit a stable phase number at the caller's actual source location."""
    logger.info("Phase %d: %s", number, PHASES[number], stacklevel=2)


def log_legacy_message(message: str, *, flush: bool = True) -> None:
    """Route the verbatim V1.6 snapshot's print calls through Python logging.

    Only the private snapshot imports this as its module-local ``print``.
    Its helpers are compared to the original V1.6 AST by the regression suite.
    """
    message = str(message)
    failed = any(word in message for word in (
        "write failed", "tracking lost:", "【失败】", "保存失败", "未保存：", "未缓存：", "写入失败",
    ))
    get_logger("legacy").log(logging.ERROR if failed else logging.DEBUG,
                             message, stacklevel=2)
