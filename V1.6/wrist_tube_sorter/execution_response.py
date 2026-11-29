"""Bounded actuator response, separate from pixels per actual TCP metre."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .adaptive_learning import model_path


class ExecutionResponseMemory:
    """Learn signed short-step execution by context, direction and magnitude.

    One converged run contributes one median per bucket. A fresh within-run
    estimate can guide that run, but cannot manufacture independent samples.
    Stored execution ratios never change geometric or travel safety gates.
    """

    def __init__(self, path, settings=None):
        self.path = Path(path)
        self.minimum_runs = int((settings or {}).get("minimum_samples", 3))
        self.data, self.pending, self.run_ids = {}, {}, {}
        if self.minimum_runs < 3:
            raise ValueError("execution response needs at least three independent runs")
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("version") == 2 and isinstance(payload.get("buckets"), dict):
                for key, value in payload["buckets"].items():
                    ratios = np.asarray(value if isinstance(value, list)
                                        else value.get("ratios", []), float)
                    runs = payload.get("runs", {}).get(key, [])
                    if (ratios.ndim == 1 and np.isfinite(ratios).all()
                            and len(ratios) <= 30 and np.all((ratios >= 0) & (ratios <= 1.25))
                            and len(runs) == len(ratios) and all(isinstance(r, str) and r for r in runs)
                            and len(set(runs)) == len(runs)):
                        self.data[key] = ratios.tolist()
                        self.run_ids[key] = runs
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    @staticmethod
    def bucket(context, command_m):
        magnitude = abs(float(command_m))
        band = "fine" if magnitude <= .001 else "medium" if magnitude <= .002 else "coarse"
        return f"{context}:direction={1 if command_m > 0 else -1}:step={band}"

    def observe(self, context, command_m, actual_m):
        if not np.isfinite([command_m, actual_m]).all() or abs(command_m) < .0003:
            return False
        ratio = float(actual_m/command_m)
        if not 0 <= ratio <= 1.25:
            return False
        self.pending.setdefault(self.bucket(context, command_m), []).append(ratio)
        return True

    def estimate(self, context, command_m):
        key = self.bucket(context, command_m)
        stored = self.data.get(key, [])
        local = self.pending.get(key, [])
        values = local if len(local) >= 2 else stored if len(stored) >= self.minimum_runs else []
        if not values:
            return 1.0, 0.25, False
        median = float(np.median(values))
        uncertainty = max(.10, float(np.max(np.abs(np.asarray(values)-median))))
        # A dead bucket cannot be inverted into an arbitrarily large command.
        return median, uncertainty, True

    def commit(self, context, run_id):
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("execution response requires a nonempty independent run id")
        keys = [key for key in self.pending if key.startswith(context+":direction=")]
        if not keys:
            return
        for key in keys:
            estimate = float(np.median(self.pending.pop(key)))
            runs = self.run_ids.setdefault(key, [])
            values = self.data.setdefault(key, [])
            if run_id in runs:
                index = runs.index(run_id)
                values[index] = float(.5*values[index]+.5*estimate)
            else:
                self.data[key] = (values+[estimate])[-30:]
                self.run_ids[key] = (runs+[run_id])[-30:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".execution_response_", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"version": 2, "buckets": self.data, "runs": self.run_ids},
                          stream, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def execution_memory_from_config(root):
    settings = root.get("learning", {}).get("execution_response", {})
    if not settings.get("enabled", False):
        return None
    return ExecutionResponseMemory(model_path(settings.get(
        "model_path", "learning_models/execution_response.json")), settings)


def choose_executable_step(error_px, derivative, minimum_m, maximum_m,
                           memory=None, context="", damping=1.0,
                           can_hold=False, noise_px=0.5, clearance_px=None):
    """Choose a useful bounded command instead of blindly rounding up."""
    values = [error_px, derivative, minimum_m, maximum_m, damping, noise_px]
    if (not np.isfinite(values).all() or abs(derivative) < 100
            or not 0 < minimum_m <= maximum_m or not .35 <= damping <= 1):
        raise ValueError("invalid executable-step model")
    desired = -float(error_px)/derivative*damping
    if abs(desired) < 1e-12:
        return 0.0
    sign = np.sign(desired)
    magnitude = np.clip(abs(desired), minimum_m, maximum_m)
    candidates = set([float(magnitude), float(minimum_m), float(maximum_m)])
    if memory is not None:
        ratio, _, ready = memory.estimate(context, sign*magnitude)
        if ready and ratio >= .35:
            candidates.add(float(np.clip(abs(desired)/ratio, minimum_m, maximum_m)))
    scored = []
    for candidate in candidates:
        command = sign*candidate
        ratio, uncertainty, ready = (memory.estimate(context, command)
                                    if memory is not None else (1.0, .25, False))
        if ready and ratio < .10:
            continue
        predicted = error_px + derivative*command*ratio
        spread = abs(derivative*command)*uncertainty
        # The minimum command must also fit the measured landing corridor;
        # a fine controller must not trade an edge collision for a small mean.
        if clearance_px is not None and abs(predicted) + spread > abs(error_px) + clearance_px:
            continue
        scored.append((abs(predicted)+.25*spread, candidate, command))
    if not scored:
        if can_hold:
            return 0.0
        raise RuntimeError("no safe executable XY correction under measured response")
    score, _, command = min(scored)
    if can_hold and score >= max(0, abs(error_px)-noise_px):
        return 0.0
    return float(command)


def update_optical_response(prior, actual_m, error_delta, history, *, consistent=True, noise_px=.5):
    """Use measured secants; require two agreeing samples before sign reversal."""
    if (not consistent or abs(actual_m) < .0003 or abs(error_delta) < max(1.0, 2*noise_px)
            or not np.isfinite([prior, actual_m, error_delta]).all()):
        return float(prior)
    measured = float(error_delta/actual_m)
    if not 100 <= abs(measured) <= 20000:
        return float(prior)
    history.append(measured)
    del history[:-6]
    if measured*prior < 0:
        if len(history) < 2 or history[-2]*measured <= 0 or not .7 <= abs(history[-2]/measured) <= 1.3:
            return float(prior)
        return float(np.median(history[-2:]))
    if .5 <= abs(measured/prior) <= 2:
        return float(.7*prior+.3*measured)
    return float(prior)
