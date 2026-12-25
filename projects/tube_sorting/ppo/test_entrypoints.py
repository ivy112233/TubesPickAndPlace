"""Offline checks of the shared source tree and the two operator entry points."""
from pathlib import Path
import subprocess

import pytest

from tube_sorting.common.source_tree import source_files
from tube_sorting.common.workflow.config import Config, DEFAULT_ROOT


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
    assert not (project.parents[1] / "V4").is_symlink()
    assert not (project / "src/wrist_tube_sorter").exists()
    for folder in ("common", "visual_servo", "ppo"):
        assert not (project / folder).is_symlink()
    sources = list(source_files())
    assert all(p == p.resolve(strict=True) for p in sources)
    assert len(sources) == len(set(sources))
    for name in ("common", "visual_servo"):
        assert set((project / name).rglob("*.py")).issubset(sources)


def test_historical_calibration_reference_still_checks_content(tmp_path, monkeypatch):
    from hashlib import sha256
    from tube_sorting.common.calibration.camera import records

    monkeypatch.setattr(records, "DEFAULT_ROOT", tmp_path)
    profile = tmp_path / "data/center.json"
    profile.parent.mkdir()
    profile.write_bytes(b"{}")
    ref = {"path": "/old/TubesPickAndPlace/V4/data/center.json",
           "sha256": sha256(profile.read_bytes()).hexdigest()}
    assert records.checked_reference(ref, tmp_path) == profile
    profile.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        records.checked_reference(ref, tmp_path)
