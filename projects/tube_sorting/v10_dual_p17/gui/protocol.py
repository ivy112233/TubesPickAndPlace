"""Small, one-command-per-prompt protocol between Qt and its own worker."""

from __future__ import annotations

import json
import secrets
import select
import sys
from pathlib import Path
from time import monotonic

PREFIX = "V10_UI "
DEFAULT_ARCHIVE = Path("output/ppo/v10_dual/20261227_142148_116257_v10_gui/20261227_142223_985477_AF5_BE4_pick")
ROWS = "ABCDEFGHJK"
INTERIOR = frozenset(r + str(i) for r in ROWS[1:-1] for i in range(2, 10))


def emit(kind: str, **data) -> None:
    # The native run journal owns sys.stdout. Messages for Qt travel on the process pipe.
    line = json.dumps({"kind": kind, **data}, ensure_ascii=False, allow_nan=False)
    print(PREFIX + line, file=sys.__stdout__, flush=True)


def decode(line: str, ticket: str, actions: tuple[str, ...], pair: tuple = ()) -> tuple[str, tuple]:
    request = json.loads(line)
    if request["ticket"] != ticket or request["action"] not in actions:
        raise ValueError("观测或操作已失效")
    selected = tuple(request["pair"])
    if pair and pair != selected:
        raise ValueError("操作与已预检的孔位不符")
    return request["action"], selected


def ask(
    stage: str,
    actions: tuple[str, ...],
    check,
    *,
    pair: tuple = (),
    timeout: float | None = None,
    on_prompt=None,
    **data,
) -> tuple[str, tuple]:
    check()
    ticket = secrets.token_hex(12)
    end = None if timeout is None else monotonic() + timeout
    emit(
        "prompt",
        stage=stage,
        actions=actions,
        pair=pair,
        ticket=ticket,
        timeout=timeout,
        deadline=end,
        **data,
    )
    if on_prompt is not None:
        on_prompt()
    while True:
        check()
        if end is not None and monotonic() >= end:
            raise TimeoutError("提离人工复核已超时，停止本单")
        if select.select([sys.stdin], [], [], 0.05 if pair else 0.2)[0]:
            line = sys.stdin.readline()
            if not line:
                raise InterruptedError("操作窗口已关闭")
            answer = decode(line, ticket, actions, pair)
            check()
            if end is not None and monotonic() >= end:
                raise TimeoutError("提离人工复核已超时，停止本单")
            return answer


def selectable(inventory: dict, name: str) -> bool:
    rack, slot = name[0], name[1:]
    return slot in INTERIOR and inventory[rack][slot] is (rack == "A")
