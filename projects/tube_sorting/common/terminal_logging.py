"""Tube sorting log namespace and workflow phase labels."""

import logging
from typing import TextIO

from common.diagnostics import (
    ColorFormatter, ConsoleHandler, LOG_FORMAT, plain_text,
    configure_logging as configure_project_logging,
)

PHASES = (
    "加载预热TAPIR", "更新占用", "前往放置粗位置", "进行放置伺服",
    "保存伺服结果", "前往抓取观察位", "跟踪目标试管", "进行抓取伺服",
    "下降抓取", "前往放置", "进行按压", "执行成功更新库存",
)


def configure_logging(*, stream: TextIO | None = None, color: bool = True) -> logging.Logger:
    return configure_project_logging("wrist_tube_sorter", stream=stream, color=color)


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
