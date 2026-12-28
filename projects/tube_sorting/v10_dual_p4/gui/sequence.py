"""Order of the original station cycle. Breaks are possible only at stationary boundaries."""

from __future__ import annotations

from v5_dual.workflow import align


def staged_cycle(arm, pause, progress) -> dict:
    arm.actor.reset()
    progress("pick", "前往源孔，开始视觉对准")
    arm.approach()
    align(arm, 0)
    progress("pick", "源孔已对准，闭爪并提离")
    arm.close_and_lift()
    progress("pick", "提离已确认，持管返回观察位 3")
    arm.return_loaded()
    pause("loaded", "align", arm)
    arm.actor.handoff()
    progress("align", "保持夹持，前往目标孔并对准")
    arm.leave_observation()
    align(arm, 1)
    pause("aligned", "insert", arm)
    progress("insert", "执行浅插、松爪、上撤、闭指和竖直按压")
    arm.insert_release_press()
    progress("inspect", "空爪回程完成，重新拍摄双架")
    return arm.check_result()
