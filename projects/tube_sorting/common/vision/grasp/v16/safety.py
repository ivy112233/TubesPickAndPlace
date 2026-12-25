"""Fresh-feedback hold used only by the isolated V1.6 grasp runner."""


def request_hold(hardware) -> dict:
    """Request a healthy current-joint hold without releasing the gripper."""
    if hardware is None or not hardware.connected:
        return {"requested": False, "reason": "no connected arm"}
    try:
        from tube_sorting.common.hardware.slot_approach import hold_current_joints
        return hold_current_joints(hardware.robot)
    except (Exception, KeyboardInterrupt) as error:
        return {"requested": False, "error": str(error)}
