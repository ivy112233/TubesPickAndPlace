"""Order of the original station cycle. Breaks are possible only at stationary boundaries."""

from __future__ import annotations

from ..alignment import align


def staged_cycle(arm, authorize_place, progress) -> dict:
    arm.actor.reset()
    progress("pick", "前往源孔，开始视觉对准")
    arm.approach()
    align(arm, 0)
    progress("pick", "源孔已对准，闭爪并提离")
    arm.close_and_lift()
    progress("pick", "提离已确认，持管返回观察位 3")
    arm.return_loaded()
    authorized_pair = authorize_place(arm)
    arm.actor.handoff()
    progress("align", "保持夹持，前往目标孔并对准")
    arm.leave_observation()
    align(arm, 1)
    progress("align", "下降后已完成末段纠偏。停稳复拍，复核通过将自动浅插。")
    arm.insert_release_press(authorized_pair=authorized_pair)
    progress("inspect", "空爪回程完成，重新拍摄双架")
    return arm.check_result()
