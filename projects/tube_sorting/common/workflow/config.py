"""Resolve V4 configuration independently of the working directory."""

from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math

import yaml

DEFAULT_ROOT = Path(__file__).parents[3].resolve()


def merge(base, overlay):
    result = deepcopy(base)
    for key, value in overlay.items():
        result[key] = merge(result[key], value) if (
            isinstance(value, dict) and isinstance(result.get(key), dict)
        ) else deepcopy(value)
    return result


class Config:
    """Read-only-by-convention effective values and explicit source metadata."""

    def __init__(self, values, root, sources=None):
        self.values = deepcopy(values)
        self.root = Path(root).resolve()
        self.sources = sources or {}
        positions = self.values.get("observation_positions")
        if positions:
            selected = str(positions["selected"])
            record = positions["records"][selected]
            path = self.path(record["path"])
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError("Saved observation pose hash mismatch")
            pose = json.loads(raw)
            for key in ("joint_rad", "tcp_pose"):
                if len(pose[key]) != 6 or not all(math.isfinite(x) for x in pose[key]):
                    raise ValueError("Invalid saved observation pose")
            self.values["survey_seed"] = {
                key: deepcopy(pose[key]) for key in ("joint_rad", "tcp_pose", "gripper_width_m")}
        self.validate()

    @classmethod
    def load(cls, path=None, overrides=None):
        path = Path(path or DEFAULT_ROOT / "config/run_profile.yaml").resolve()
        base = yaml.safe_load(path.read_text())
        values = merge(base, overrides or {})
        return cls(values, path.parent.parent, {
            "profile": str(path), "overrides": overrides or {},
            "baseline": str(path.parent / "baseline_v1_6.yaml"),
        })

    def __getitem__(self, name):
        return self.values[name]

    def path(self, value):
        if value is None:
            return None
        p = Path(value).expanduser()
        # V8 pins run_profile.yaml byte-for-byte, including the former TAPIR path.
        if self.root == DEFAULT_ROOT and p == Path("../../models/causal_bootstapir_checkpoint.pt"):
            return self.root / "models" / p.name
        return p if p.is_absolute() else (self.root / p).resolve()

    def with_observation(self, selected):
        """Resolve a preserved global observation record for the next task."""
        values = deepcopy(self.values)
        positions = values.get("observation_positions")
        if not positions or str(selected) not in positions["records"]:
            raise ValueError(f"Unknown observation position: {selected}")
        positions["selected"] = str(selected)
        return Config(values, self.root, deepcopy(self.sources))

    @property
    def fingerprint(self):
        text = json.dumps(self.values, sort_keys=True, allow_nan=False)
        return hashlib.sha256(text.encode()).hexdigest()

    @property
    def route_fingerprint(self):
        """Bind cached motion to geometry/settings, not the result folder."""
        settings = {k: deepcopy(self.values[k]) for k in ["arm", "transport", "placement", "pressing"]}
        settings["transport"].pop("routes_path", None)
        settings["pressing"].pop("tool_profile_path", None)
        settings["pressing"].pop("tool_profile_id", None)
        return hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def validate(self):
        v = self.values
        if v.get("schema_version") != 4:
            raise ValueError("Expected V4 configuration schema")
        if v["workflow"]["auto_retry"] or v["workflow"]["task_rechecks"]:
            raise ValueError("This V4 profile has no automatic retry or task recheck")
        if v["tracking"]["method"] != "tapir":
            raise ValueError("Confirmed V4 tracking method is tapir")
        if v["placement"]["vision_alignment"]:
            raise ValueError("Recorded-slot placement does not run visual alignment")
        if v["pressing"]["cycles"] != 1:
            raise ValueError("V4 executes one press cycle")
        for section, names in {
            "grasp": ["servo_z_m", "descent_m", "tolerance_px", "maximum_steps", "maximum_step_m", "final_steps", "final_travel_m"],
            "placement": ["approach_z_m", "release_z_m", "soft_zone_m", "soft_step_m"],
            "pressing": ["step_m", "max_travel_m", "timeout_s"],
        }.items():
            for name in names:
                value = float(v[section][name])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{section}.{name} must be finite and positive")
        if v["grasp"]["descent_m"] >= v["grasp"]["servo_z_m"]:
            raise ValueError("Grasp descent extends below base Z=0")
        g = v["grasp"]
        if not 2 <= g["roi_min_px"] <= g["roi_size_px"]:
            raise ValueError("ROI limits must satisfy 2 <= minimum <= maximum")
        if not 0 < g["roi_pitch_fraction"] < 1 or not 0 < g["query_radius_pitch_fraction"] < .5:
            raise ValueError("ROI and query ring must be confined to one slot neighborhood")
        if v["placement"]["approach_z_m"] < v["placement"]["release_z_m"] + v["placement"]["soft_zone_m"]:
            raise ValueError("Placement approach must start above the soft zone")
        for section, name in [("arm", "speed_percent"), ("arm", "observation_speed_percent"), ("transport", "speed_percent"), ("placement", "soft_speed_percent"), ("pressing", "speed_percent")]:
            if not 1 <= v[section][name] <= 100:
                raise ValueError(f"Invalid speed: {section}.{name}")
