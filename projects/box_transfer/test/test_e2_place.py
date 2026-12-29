"""Placement E2/E3-C routing and recording tests. Never start a worker or connect to hardware."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import validate_placement as place

BOX = (116, 160, 214, 253)
TASK = dict(trajectory="fixture", can_port="mock", rgb_profile="640x480x30",
            selected_cameras=dict.fromkeys(place.CAMERAS), gripper_max_width_mm=90.)


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    for name in ("operate", "connected_piper", "piper_session", "color_stream", "policy_process"):
        monkeypatch.setattr(place, name, Mock(side_effect=AssertionError(name)))


@pytest.fixture(params=["e2", "e3-c"])
def version(request):
    return request.param


@pytest.mark.parametrize("policy,expected", [
    ("roll-jepa", "e0"), ("roll-jepa-e2", "e2"), ("roll-jepa-e3-c", "e3-c"), ("act-relative", None),
])
def test_preflight_selects_worker_and_preserves_p5_ik(monkeypatch, tmp_path, policy, expected, capsys):
    horizon = 50 if policy == "act-relative" else 16
    process = Mock(return_value=nullcontext((SimpleNamespace(goal_site=None), horizon)))
    checkpoint = Mock(return_value=tmp_path / "policy.pt")
    q = np.zeros(6)
    solve = Mock(return_value=np.zeros(7))
    monkeypatch.setattr(place, "load_task", Mock(return_value=TASK))
    monkeypatch.setattr(place, "plan_pick", Mock())
    monkeypatch.setattr(place, "check_fixture_lines", Mock(return_value=[SimpleNamespace(joints_rad=[q])]))
    monkeypatch.setattr(place, "decode_chunk", Mock(return_value=[q]))
    monkeypatch.setattr(place, "fixture_ik", Mock())
    monkeypatch.setattr(place, "offline_joint_limits", Mock())
    monkeypatch.setattr(place, "tcp_joint_action", solve)
    monkeypatch.setattr(place.roll_jepa, "checkpoint", checkpoint)
    monkeypatch.setattr(place, "policy_process", process)
    place.main(["--policy", policy])
    output = capsys.readouterr().out
    assert output.count(" | INFO | 放盒离线预检通过") == 1
    assert "validate_placement.py [" in output and "\x1b" not in output
    solve.assert_called_once()
    if policy == "act-relative":
        checkpoint.assert_not_called()
        path = place.RELATIVE_RUN.resolve() / "act/best.pt"
    else:
        path = checkpoint.return_value
        checkpoint.assert_called_once_with(place.PROJECT, "place", expected)
        assert output.count(f" | INFO | Roll-JEPA {expected.upper()} 放盒") == 1
    process.assert_called_once_with(place.PROJECT, policy, path, base_checkpoint=None)
    place.operate.assert_not_called()


@pytest.mark.parametrize("option", [
    "--run other", "--checkpoint other", "--hybrid-act", "--incremental-y", "--smooth-p5",
    "--act-7d", "--continuous-y-v8a", "--continuous-y-v8c", "--phase-goal-v1",
    "--multistage-v1", "--multistage-v2", "--ensemble-steps 8 --goal-box 116 160 214 253",
    "--seed 42", "--paired", "--baseline-windows", "--batch-root other", "--end-trial 2",
])
def test_versioned_roll_rejects_act_only_arguments_before_loading(option, version):
    with pytest.raises(SystemExit) as error:
        place.main(["--policy", f"roll-jepa-{version}", *option.split()])
    assert error.value.code == 2
    place.policy_process.assert_not_called()


def test_versioned_roll_requires_goal_before_fixture_pick_and_respects_auto_finish_switch(version):
    args = SimpleNamespace(policy=f"roll-jepa-{version}")
    assert place.auto_finish_enabled(args, None, 16)
    assert not place.auto_finish_enabled(args, None, 50)
    args.no_auto_finish = True
    assert not place.auto_finish_enabled(args, None, 16)
    panel = place.Panel(None, [.12, .04, .42, .95])
    assert not panel.start_pick(args.policy)
    with pytest.raises(ValueError, match="目标框"):
        place.run_trial(args, TASK, None, None, panel, None, None, 16, None)


@pytest.mark.parametrize("width", [50., 52.5])
def test_handover_uses_e0_controls_and_keeps_version_in_records(monkeypatch, tmp_path, width, bound_box, version):
    args = SimpleNamespace(policy=f"roll-jepa-{version}", batch_dir=tmp_path, side="right", max_seconds=60.)
    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_bytes(b"mock")
    panel = place.Panel(BOX, [.12, .04, .42, .95])
    handover = SimpleNamespace(quat_xyzw=(0, 0, 0, 1), xyz_m=(.3, 0., .2))
    arm = Mock()
    arm.joints.msg = [0.] * 6
    arm.joints_still.return_value = True
    arm.observed.return_value = handover
    arm.gripper_width_mm.return_value = width
    control = Mock(report={"confirmed": True})
    control.attached.return_value = nullcontext()
    cams, link = Mock(), Mock()
    cams.pair.return_value = (np.zeros(place.FRAME_SHAPE, np.uint8),) * 2
    trace = SimpleNamespace(path=Path("act_trace.sqlite3"), saved=12, schema_version=3)
    monkeypatch.setattr(place, "ActTrace", Mock(return_value=nullcontext(trace)))
    monkeypatch.setattr(place, "rollout", Mock())
    monkeypatch.setattr(place, "FixturePickup", Mock())
    monkeypatch.setattr(place, "measured_state", Mock())
    inputs = (args, dict(TASK, **bound_box), SimpleNamespace(handover=handover), cams, panel, control, link, 16, checkpoint)
    if width < 52.:
        with pytest.raises(ValueError, match="P5 夹爪开度"):
            place.run_trial(*inputs, active_arm=arm)
        place.rollout.assert_not_called()
        place.ActTrace.assert_not_called()
        return
    place.run_trial(*inputs, active_arm=arm)
    folder = panel.directory
    assert folder.name.endswith(f"_{args.policy}")
    config = json.loads((folder / "config_snapshot.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    assert config["policy"] == result["policy"] == args.policy
    assert result["can_port"] == "can1"
    assert result["can_transport"] == config["task_config"]["can_transport"] == bound_box["can_transport"]
    assert config["model_version"] == result["model_version"] == version.upper()
    assert config["model"]["checkpoint"] == result["checkpoint"] == str(checkpoint)
    assert result["action_representation"] == "relative_tcp"
    assert result["query_interval_steps"] == 1 and result["feedback_history_steps"] == 17
    assert result["action_horizon"] == result["ensemble_window_steps"] == 16
    assert result["act_trace"]["ticks_saved"] == 12
    assert result["hold"]["confirmed"] and "home" not in result
    place.ActTrace.assert_called_once_with(folder / "act_trace.sqlite3", 16, relative_tcp=True,
                                           hybrid=False, multistage=False)
    call = place.rollout.call_args
    assert call.args[2:6] == (BOX, link, "roll-jepa", 16)
    assert call.args[9] is trace and isinstance(call.kwargs["finish"], place.RollJepaFinish)
    call.args[1](1)
    cams.observation.assert_called_once_with(1, include_frame_stamps=True)
    control.request.assert_called_once()
