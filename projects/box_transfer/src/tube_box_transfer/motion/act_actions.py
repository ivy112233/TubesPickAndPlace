"""ACT checkpoint conventions shared by the GPU worker and the control process."""
import numpy as np
from scipy.spatial.transform import Rotation

from .relative_tcp import SPEC, decode_chunk, mean_target

ACT_REPRESENTATIONS = {
    "act": "absolute_joints",
    "act-relative-joints": "relative_joints",
    "act-absolute-tcp": "absolute_tcp",
    "act-relative": "relative_tcp",
}
BASELINE_WINDOWS = {"absolute_joints": 50, "relative_joints": 30,
                    "absolute_tcp": 50, "relative_tcp": 30}


def _ensemble_weights(plans, tick):
    """Expire uncovered plans and assign weights in the original oldest-to-newest order."""
    while plans and tick - plans[0][0] >= len(plans[0][1]):
        plans.popleft()
    if not plans or tick < plans[-1][0]:
        raise ValueError("当前控制拍没有有效 ACT 动作")
    return np.exp(-.01*np.arange(len(plans)))


def ensemble_at(plans, tick):
    weights = _ensemble_weights(plans, tick)
    actions = np.stack([p[tick-t] for t, p in plans])
    if actions.shape[1] == 8:
        return mean_target(actions, weights)
    return np.average(actions, axis=0, weights=weights)


def pick_ensemble_at(plans, tick):
    """Match each aligned step's phase and correction flags to the current query's first step."""
    weights = _ensemble_weights(plans, tick)
    if plans[-1][0] != tick:
        raise ValueError("阶段集成缺少当前拍预测")
    routes = np.stack([route[tick-t] for t, _, route in plans])
    keep = (routes == routes[-1]).all(axis=1)
    # Do not renumber ages after filtering. The current prediction always survives.
    actions = np.stack([plan[tick-t] for (t, plan, _), match in zip(plans, keep) if match])
    return mean_target(actions, weights[keep]), len(actions)


ABSOLUTE_ORIGIN = Rotation.from_euler("x", -90, degrees=True)
ACTION_SPECS = {
    "relative_tcp": SPEC,
    "absolute_tcp": dict(translation="base_link XYZ metres",
                         rotation="rotvec(R_base_fixed.inv() * R_target), radians",
                         fixed_xyzw=ABSOLUTE_ORIGIN.as_quat().tolist(),
                         gripper="absolute commanded width metres"),
    "relative_joints": dict(joints="command minus measured qpos[t] radians, one fixed anchor per chunk",
                            gripper="absolute commanded width metres"),
}


def absolute_plan(representation, chunk, joints):
    """Resolve the query's anchor once, before placing the plan into the ensemble."""
    if representation == "relative_tcp":
        return decode_chunk(chunk, joints)
    if representation == "absolute_tcp":
        rotation = ABSOLUTE_ORIGIN * Rotation.from_rotvec(chunk[:, 3:6])
        return np.column_stack((chunk[:, :3], rotation.as_quat(), chunk[:, 6]))
    if representation == "relative_joints":
        result = chunk.astype(np.float64)
        result[:, :6] += joints
        return result
    if representation == "absolute_joints":
        return chunk
    raise ValueError(f"未知 ACT 动作表示 {representation}")
