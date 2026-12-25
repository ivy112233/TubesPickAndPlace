"""Cancelable Enter confirmation, accepting only input after the waiting phase."""

import select
import sys
import termios

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def wait_for_enter(check, *, event=None, notify=None, stream=None):
    """Poll health while waiting; EOF, early keys and other text never confirm."""
    notify = notify or (lambda **values: None)
    stream = sys.stdin if stream is None else stream
    if event is not None:
        event.clear()
    else:
        if not stream.isatty():
            raise ValueError("Manual assembly requires an interactive terminal or preview window for Enter")
        termios.tcflush(stream.fileno(), termios.TCIFLUSH)
    check()
    logger.info("[等待人工装配] 已在观察位，夹爪15 mm；装配完成后在实时窗口按Enter"
          "（无实时窗口时在终端按Enter）。窗口Q/Esc或终端Ctrl+C可停止。")
    notify(operator_waiting=True)
    try:
        while True:
            check()
            if event is not None:
                confirmed = event.wait(.05)
            elif select.select([stream], [], [], .05)[0]:
                line = stream.readline()
                if not line:
                    raise ValueError("Terminal closed before Enter confirmation")
                confirmed = line in ("\n", "\r\n")
            else:
                confirmed = False
            if confirmed:
                check()
                return
    finally:
        notify(operator_waiting=False)
        if event is not None:
            event.clear()
