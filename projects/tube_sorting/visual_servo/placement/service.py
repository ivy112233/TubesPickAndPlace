"""Use the recorded slot axis, without importing any visual servo module."""

from tube_sorting.common.workflow.types import finite_vector


class Placement:
    def __init__(self, config, hardware, transport, context):
        self.config, self.hardware = config, hardware
        self.transport, self.context = transport, context

    def execute(self, record, prepared=None):
        cfg = self.config["placement"]
        axis = finite_vector(record["tcp_pose"], 6, "recorded placement TCP")
        axis[2] = cfg["approach_z_m"]
        self.transport.approach(axis, extra_seeds=[record["joint_rad"]])
        self.context.stage("PLACE")
        self.context.set_budget(cfg["timeout_s"])
        soft_start = cfg["release_z_m"] + cfg["soft_zone_m"]
        target = axis.copy()
        target[2] = soft_start
        if prepared is None:
            self.transport.move_linear(target, self.config["transport"]["approach_speed_percent"])
            self.transport.execute_vertical(cfg["release_z_m"], cfg["soft_speed_percent"], cfg["soft_step_m"])
        else:
            segments = {s["name"]: s for s in prepared["segments"]}
            self.transport.execute_prepared(segments["soft_start"], self.config["transport"]["approach_speed_percent"])
            self.transport.execute_prepared(segments["release"], cfg["soft_speed_percent"])
        self.context.recorder.event("release_intent", critical=True, width_m=cfg["release_width_m"])
        self.context.released = True
        snapshot = self.hardware.move_gripper(cfg["release_width_m"], self.config["grasp"]["force_n"],
                                              tolerance_m=cfg["release_tolerance_m"],
                                              timeout_s=self.context.command_timeout(10.))
        self.context.recorder.telemetry("PLACE", "release", cfg["release_width_m"], snapshot)
        self.context.recorder.event("release_command_completed", physical_outcome="unverified")
        self.context.check_cancelled()
        self.context.set_budget()
