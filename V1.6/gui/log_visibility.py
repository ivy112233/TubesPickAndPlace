"""Filter GUI-only diagnostics while preserving terminal/file output."""

import re


_DIAGNOSTIC = re.compile(
    r"警告|失败|错误|拒绝|Traceback|"
    r"\b(?:warning|error|failed|failure|fail|refused)\b|"
    r"\b\w*(?:Error|Exception):",
    re.IGNORECASE,
)


class GuiLogVisibility:
    """Suppress complete traceback blocks and diagnostic lines in fake mode."""

    def __init__(self, hide_diagnostics=False):
        self.hide_diagnostics = bool(hide_diagnostics)
        self.in_traceback = False

    def allow(self, line):
        text = str(line).strip()
        if text.startswith("Traceback ("):
            self.in_traceback = True
        elif text.startswith(("【", "[阶段]", "[结果目录]", "完整任务日志：")):
            # Structured events resume normal progress after an exception.
            self.in_traceback = False
        return not self.hide_diagnostics or not (
            self.in_traceback or _DIAGNOSTIC.search(text)
        )
