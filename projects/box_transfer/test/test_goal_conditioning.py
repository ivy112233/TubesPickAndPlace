import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
from train_placement import CAMERAS, GoalStateProjection, act_inputs, normalized_goal_center


def test_normalized_uv_uses_original_full_frame_and_half_pixel_center():
    uv = normalized_goal_center([112, 209, 210, 302], [640, 480])
    np.testing.assert_allclose(uv, [161 / 640, 255.5 / 480])
    with pytest.raises(ValueError):
        normalized_goal_center([112, 209, 210, 302], [160, 120])


def test_goal_conditioning_extends_state_and_preserves_initial_prediction():
    q = torch.arange(7, dtype=torch.float32)[None]
    batch = {"qpos": q[:, None], "goal_uv": torch.tensor([[.25, .5]])}
    batch.update({c: torch.zeros(1, 1, 3, 2, 2) for c in CAMERAS})
    stats = {"qpos_mean": torch.zeros(7), "qpos_std": torch.ones(7)}
    orig, _ = act_inputs(batch, stats)
    stats.update(goal_uv_mean=torch.tensor([.125, .25]), goal_uv_std=torch.tensor([.25, .25]))
    state, _ = act_inputs(batch, stats)
    torch.testing.assert_close(orig, q)
    torch.testing.assert_close(state, torch.cat((q, torch.tensor([[.5, 1.]])), dim=-1))
    projection = GoalStateProjection(torch.nn.Linear(7, 4))
    torch.testing.assert_close(projection(state), projection.state(orig))
    projection(state).sum().backward()
    torch.testing.assert_close(projection.goal_weight.grad, state[:, 7:].expand(4, 2))
    del batch["goal_uv"]
    with pytest.raises(ValueError, match="D455 box center"):
        act_inputs(batch, stats)


def test_release_error_changes_with_both_goal_and_measured_x():
    stats = dict(qpos_mean=torch.zeros(7), qpos_std=torch.ones(7),
                 release_x_coef_m=torch.tensor([.6, 0., -.75]),
                 error_x_mean=torch.tensor([-.02]), error_x_std=torch.tensor([.1]))
    batch = dict(qpos=torch.zeros(3, 1, 7),
                 goal_uv=torch.tensor([[.25, .4], [.25, .5], [.25, .4]]),
                 tcp_x_m=torch.tensor([[.5], [.5], [.3]]))
    batch.update({c: torch.zeros(3, 1, 3, 2, 2) for c in CAMERAS})
    state, _ = act_inputs(batch, stats)
    torch.testing.assert_close(state[:, 7], torch.tensor([-1.8, -2.55, .2]))
    assert state.shape[-1] == 8


def test_segmented_points_balance_unequal_durations_and_exclude_holdout():
    from release_x import segmented_points
    data = {3: {"segment_bounds": [0, 13, 26, 40, 100]}, 8: {"segment_bounds": [0, 8, 16, 24, 90]},
            99: {}}
    rng = np.random.default_rng(42)
    for _ in range(10):
        counts = np.zeros(4, dtype=int)
        for trial, tick in segmented_points(rng, data, [3, 8], 16):
            bounds = data[trial]["segment_bounds"]
            assert 0 <= tick < bounds[-1]
            counts[np.searchsorted(bounds[1:], tick, side="right")] += 1
        np.testing.assert_array_equal(counts, [4, 4, 4, 4])


def test_fit_reads_only_training_trials_and_uses_open_command(tmp_path):
    import h5py
    from release_x import prepare_release_fit, tcp_poses
    records, data, labels = {}, {}, []
    for i, uv in enumerate([[.2, .3], [.2, .5], [.3, .4], [.35, .45]]):
        name = f"source_{i}"
        (tmp_path / name).mkdir()
        (tmp_path / name / "stages.csv").write_text("stage,source_stamp_ns\nopen,49\n")
        records[i] = {"source": name, "hdf5": f"{i}.h5"}
        with h5py.File(tmp_path / records[i]["hdf5"], "x") as f:
            f.attrs["source_episode"] = name
            f["time_ns"] = np.arange(10) * 10
        action = np.zeros((10, 7), dtype=np.float32)
        action[5, 1] = .5 + i/10
        data[i] = dict(goal_uv=np.array(uv), action=action)
        labels.append(tcp_poses(action[5:6, :6])[0][0, 0])
    # A held-out record with inaccessible labels must never participate in fitting.
    records[45] = {"source": "missing", "hdf5": "missing.h5"}
    fit = prepare_release_fit(data, list(range(4)), records, tmp_path, tmp_path)
    np.testing.assert_allclose([r["release_x_m"] for r in fit["fit_trials"]], labels)
    design = [[1, *data[i]["goal_uv"]] for i in range(4)]
    np.testing.assert_allclose(fit["coef_m"], np.linalg.lstsq(design, labels, rcond=None)[0])
    assert all(r["open_tick"] == 5 for r in fit["fit_trials"])


def test_relative_dp_first_returned_action_is_current_command_in_latest_anchor():
    from relative_tcp import add_relative_chunks, tcp_poses, valid_labels
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(3)
    qpos = rng.uniform(-.2, .2, (22, 7)).astype("f4")
    action = rng.uniform(-.2, .2, (22, 7)).astype("f4")
    episode = dict(qpos=qpos, action=action)
    add_relative_chunks(episode, 16, keep_tcp_x=True, first_offset=-1)
    for t in (0, 6, 21):
        anchor_xyz, anchor_rot = tcp_poses(qpos[t:t+1, :6])
        ids = np.clip(t + np.arange(-1, 15), 0, 21)
        xyz, rot = tcp_poses(action[ids, :6])
        chunk = episode["relative_chunks"][t]
        np.testing.assert_allclose(chunk[:, :3] + anchor_xyz, xyz, atol=1e-7)
        rotation = Rotation.from_quat(anchor_rot) * Rotation.from_rotvec(chunk[:, 3:6])
        np.testing.assert_allclose((rotation.inv()*Rotation.from_quat(rot)).magnitude(), 0., atol=1e-6)
        np.testing.assert_array_equal(chunk[:, 6], action[ids, 6])
        assert chunk[1, 6] == action[t, 6]
    valid = sum(0 <= t+k < 22 for t in range(22) for k in range(-1, 15))
    assert len(valid_labels(episode)) == valid


def test_relative_dp_release_input_matches_act_for_each_observation():
    from train_placement import dp_obs
    stats = dict(qpos_mean=torch.zeros(7), qpos_std=torch.ones(7),
                 release_x_coef_m=torch.tensor([.6, .01, -.75]),
                 error_x_mean=torch.tensor([-.02]), error_x_std=torch.tensor([.1]))
    batch = dict(qpos=torch.zeros(3, 2, 7),
                 goal_uv=torch.tensor([[.25, .4], [.25, .5], [.25, .4]]),
                 tcp_x_m=torch.tensor([[[.5], [.48]], [[.5], [.47]], [[.3], [.29]]]))
    batch.update({c: torch.zeros(3, 2, 3, 2, 2) for c in CAMERAS})
    obs = dp_obs(batch, stats)
    assert obs["error_x"].shape == (3, 2, 1)
    for t in range(2):
        state, _ = act_inputs(dict(batch, tcp_x_m=batch["tcp_x_m"][:, t]), stats)
        torch.testing.assert_close(obs["error_x"][:, t], state[:, 7:])
