"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from pathlib import Path

from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "config" / "grasp_v16.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load and minimally validate the wrist-only YAML configuration."""
    resolved = Path(path).expanduser().resolve()
    with resolved.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    for section in (
        "camera",
        "arm",
        "gripper",
        "perception",
        "survey_seed",
        "servo",
        "rack_teaching",
        "grasp",
    ):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"missing configuration section: {section}")
    if str(config["camera"].get("serial", "")) == "":
        raise ValueError("D435 serial is required")
    if str(config["arm"].get("channel", "")) != "can0":
        raise ValueError("this feasibility package expects can0")
    root = resolved.parent.parent
    def resolve_paths(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if isinstance(child, str) and (key.endswith("_path") or key.endswith("_reference")):
                    candidate = Path(child).expanduser()
                    value[key] = str(candidate if candidate.is_absolute() else root / candidate)
                else:
                    resolve_paths(child)
        elif isinstance(value, list):
            for child in value:
                resolve_paths(child)
    resolve_paths(config)
    return config


