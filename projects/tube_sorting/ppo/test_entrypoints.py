"""Offline checks of the shared source tree and the two operator entry points."""
from pathlib import Path
import subprocess

import pytest

from wrist_tube_sorter import source_files
from wrist_tube_sorter.workflow.config import Config, DEFAULT_ROOT


def test_gui_profile_includes_both_saved_observations():
    config = Config.load()
    for position in ("1", "3"):
        assert config.with_observation(position)["observation_positions"]["selected"] == position


@pytest.mark.parametrize("script, flags, expected", [
    ("scripts/run_ppo.sh", [], "Grid02"),
    ("scripts/run_visual_servo.sh", [], "--tracking-method"),
    ("../../scripts/run_v4.sh", ["--grid02"], "Grid02"),
    ("../../scripts/run_v4.sh", ["--legacy"], "--tracking-method"),
])
def test_gui_routing_from_any_directory(tmp_path, script, flags, expected):
    result = subprocess.run([DEFAULT_ROOT / script, *flags, "--help"], cwd=tmp_path,
                            text=True, capture_output=True, check=True)
    assert expected in result.stdout


def test_station_fingerprint_covers_both_source_trees():
    project = Path(__file__).resolve().parents[1]
    assert DEFAULT_ROOT == project
    sources = [p.resolve(strict=True) for p in source_files()]
    assert len(sources) == len(set(sources))
    for name in ("common", "visual_servo"):
        assert set((project / name).rglob("*.py")).issubset(sources)
