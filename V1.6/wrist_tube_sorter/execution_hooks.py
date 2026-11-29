"""Optional GUI observation and cancellation hooks for the existing pipeline."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import threading
from typing import Callable, Iterator

import numpy as np


class ExecutionCancelled(RuntimeError):
    """Raised after an operator requests that an active operation stop."""


def _ignore(*_args, **_kwargs) -> None:
    return None


@dataclass
class ExecutionHooks:
    """Callbacks observed by the GUI without changing standalone CLI behavior."""

    on_stage: Callable[[str], None] = _ignore
    on_log: Callable[[str], None] = _ignore
    on_status: Callable[[dict[str, object]], None] = _ignore
    on_preview: Callable[[np.ndarray], None] = _ignore
    on_preview_frame: (
        Callable[[np.ndarray, float | None, int | None], None] | None
    ) = None
    on_global_preview: Callable[[np.ndarray], None] = _ignore
    on_inventory_observation: Callable[[dict[str, dict[str, bool]]], None] = (
        _ignore
    )
    on_hardware: Callable[[object | None], None] = _ignore
    on_run_directory: Callable[[str], None] = _ignore
    camera_factory: Callable[..., object] | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def check_cancelled(self) -> None:
        """Abort at a cooperative checkpoint after a stop request."""
        if self.cancel_event.is_set():
            raise ExecutionCancelled("操作员已停止当前任务")


_CURRENT_HOOKS: ContextVar[ExecutionHooks | None] = ContextVar(
    "wrist_tube_sorter_execution_hooks", default=None
)


def current_execution_hooks() -> ExecutionHooks | None:
    """Return hooks installed for the current execution context."""
    return _CURRENT_HOOKS.get()


@contextmanager
def installed_execution_hooks(
    hooks: ExecutionHooks | None,
) -> Iterator[ExecutionHooks | None]:
    """Install hooks for one run and restore the previous context afterward."""
    token = _CURRENT_HOOKS.set(hooks)
    try:
        yield hooks
    finally:
        _CURRENT_HOOKS.reset(token)


def emit_stage(stage: str) -> None:
    """Publish and print one concise high-level execution stage."""
    print(f"【阶段】{stage}", flush=True)
    hooks = current_execution_hooks()
    if hooks is not None:
        hooks.check_cancelled()
        hooks.on_stage(str(stage))


def emit_preview(
    image: np.ndarray, *, timestamp=None, source_frame_number=None,
) -> None:
    """Publish a defensive image copy to an embedded preview."""
    hooks = current_execution_hooks()
    if hooks is not None:
        hooks.check_cancelled()
        owned_image = np.asarray(image).copy()
        if hooks.on_preview_frame is None:
            hooks.on_preview(owned_image)
        else:
            hooks.on_preview_frame(owned_image, timestamp, source_frame_number)


def emit_global_preview(image: np.ndarray) -> None:
    """Publish a defensive image copy to the side/global camera preview."""
    hooks = current_execution_hooks()
    if hooks is not None:
        hooks.check_cancelled()
        hooks.on_global_preview(np.asarray(image).copy())
