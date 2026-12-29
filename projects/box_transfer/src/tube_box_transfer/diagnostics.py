"""Box-transfer log namespace and validation summaries."""
import logging
import sys

from common.diagnostics import ConsoleHandler, configure_logging


def get_logger(name: str) -> logging.Logger:
    """Keep shared motion messages visible when called outside a validation CLI."""
    project = logging.getLogger("tube_box_transfer")
    if not any(isinstance(h, ConsoleHandler) for h in project.handlers):
        configure_logging(project.name, color=sys.stdout.isatty())
    return logging.getLogger(name)


def log_validation_result(logger, task, report, directory):
    """Keep the recorded outcome distinct from independent hold confirmation."""
    outcome = report["outcome"]
    hold = report.get("hold")
    confirmed = bool(hold and hold.get("confirmed"))
    status = "已确认" if confirmed else ("无记录" if hold is None else "未确认")
    error = report.get("error") or (hold or {}).get("error")
    if error or (hold is not None and not confirmed):
        level = logging.ERROR
    elif outcome in ("p5_reached", "withdrawal_complete"):
        level = logging.INFO if confirmed else logging.ERROR
    elif outcome in ("operator_stop", "operator_finished", "start_not_ready", "time_limit"):
        level = logging.WARNING
    else:
        level = logging.ERROR
    logger.log(level, "%s验证结束 · %s · %s · 原位保持%s%s · %s%s",
               task, report["policy"], outcome, status, f" · {error}" if error else "",
               directory, " · 未自动松爪或回零" if task == "取盒" else "", stacklevel=2)
