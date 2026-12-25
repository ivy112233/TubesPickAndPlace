"""Select a complete enabled teleop or policy command for the hardware topic."""

from __future__ import annotations

import numpy as np

from .contract import JOINT_NAMES, complete_action_by_name
from .safety import Deadman, SafeTargetController, TrackingError


class PartialCommandAggregator:
    """Aggregate legacy partial teleop commands by joint name."""

    def __init__(self) -> None:
        self.values: dict[str, float] = {}

    def clear(self) -> None:
        self.values.clear()

    def update(self, names, positions) -> np.ndarray | None:
        if len(names) != len(positions):
            return None
        for name, position in zip(names, positions):
            if name in JOINT_NAMES and np.isfinite(position):
                self.values[str(name)] = float(position)
        try:
            return np.asarray([self.values[name] for name in JOINT_NAMES], dtype=np.float32)
        except KeyError:
            return None


class TeleopIKGate:
    """Latch an IK failure until the operator restarts the teleop session."""

    def __init__(self) -> None:
        self.session_active = False
        self.ready = False
        self.fault_latched = False

    def update_session(self, enabled: bool) -> bool:
        """Update teleop session state and report a new rising edge."""
        enabled = bool(enabled)
        rising = enabled and not self.session_active
        if not enabled:
            self.session_active = False
            self.ready = False
            self.fault_latched = False
        elif rising:
            self.session_active = True
            self.ready = False
            self.fault_latched = False
        return rising

    def update_ik(self, valid: bool) -> None:
        if not self.session_active:
            self.ready = False
            return
        if not valid:
            self.fault_latched = True
            self.ready = False
        elif not self.fault_latched:
            self.ready = True


class CommandRouter:
    """Give a fresh policy heartbeat priority over enabled teleoperation."""

    def __init__(self, timeout_s: float = 0.25) -> None:
        self.policy_deadman = Deadman(timeout_s)
        self.policy_session_latched = False
        self.teleop_enabled = False
        self.teleop = PartialCommandAggregator()

    def set_policy_enabled(self, enabled: bool, now: float) -> None:
        self.policy_deadman.update(enabled, now)
        if enabled:
            # Once policy control has been admitted, never fall through to
            # teleoperation merely because its heartbeat failed.  A process
            # restart after a confirmed hardware-gate close is the reset.
            self.policy_session_latched = True

    def set_teleop_enabled(self, enabled: bool) -> None:
        self.teleop_enabled = bool(enabled)
        if not enabled:
            self.teleop.clear()

    def route_policy(self, names, positions, now: float) -> np.ndarray | None:
        if not self.policy_deadman.active(now):
            return None
        return complete_action_by_name(names, positions)

    def route_teleop(self, names, positions, now: float) -> np.ndarray | None:
        if not self.teleop_enabled or self.policy_session_latched:
            return None
        return self.teleop.update(names, positions)


def main() -> None:  # pragma: no cover - requires ROS graph
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool
    from std_srvs.srv import SetBool

    class PiperCommandMux(Node):
        def __init__(self) -> None:
            super().__init__("piper_command_mux")
            self.declare_parameter("teleop_topic", "/teleop/joint_states")
            self.declare_parameter("teleop_enabled_topic", "/teleop/enabled")
            self.declare_parameter("teleop_ik_valid_topic", "/teleop/ik_valid")
            self.declare_parameter("feedback_topic", "/feedback/joint_states")
            self.declare_parameter("policy_topic", "/policy/joint_states")
            self.declare_parameter("policy_enabled_topic", "/policy/enabled")
            self.declare_parameter("hardware_topic", "/control/joint_states")
            self.declare_parameter("control_rate_hz", 50.0)
            self.declare_parameter("feedback_timeout_s", 0.15)
            self.declare_parameter("teleop_target_timeout_s", 0.15)
            self.declare_parameter("max_teleop_target_delta_rad", 0.15)
            self.declare_parameter("manage_teleop_hardware_gate", False)
            self.declare_parameter("hardware_gate_service", "/control_enable")
            self.router = CommandRouter()
            self.teleop_controller = SafeTargetController(
                gripper_max_range=self.declare_parameter("gripper_max_range", 0.07).value
            )
            self.feedback = None
            self.feedback_arrival = None
            self.teleop_target_arrival = None
            self.teleop_ik_gate = TeleopIKGate()
            self.feedback_timeout_s = float(
                self.get_parameter("feedback_timeout_s").value
            )
            self.teleop_target_timeout_s = float(
                self.get_parameter("teleop_target_timeout_s").value
            )
            self.max_teleop_target_delta_rad = float(
                self.get_parameter("max_teleop_target_delta_rad").value
            )
            self.manage_teleop_hardware_gate = bool(
                self.get_parameter("manage_teleop_hardware_gate").value
            )
            self.hardware_gate_open = not self.manage_teleop_hardware_gate
            self.hardware_gate_future = None
            self.hardware_gate_requested_state = None
            self.hardware_gate_desired_state = self.hardware_gate_open
            self.hardware_gate_unavailable_logged = False
            self.hardware_gate_client = None
            if self.manage_teleop_hardware_gate:
                self.hardware_gate_client = self.create_client(
                    SetBool,
                    self.get_parameter("hardware_gate_service").value,
                )
            control_rate_hz = float(self.get_parameter("control_rate_hz").value)
            safety_values = np.asarray(
                [
                    control_rate_hz,
                    self.feedback_timeout_s,
                    self.teleop_target_timeout_s,
                    self.max_teleop_target_delta_rad,
                ],
                dtype=np.float64,
            )
            if not np.isfinite(safety_values).all() or np.any(safety_values <= 0.0):
                raise ValueError("teleoperation safety parameters must be positive")
            self.teleop_forward_logged = False
            self.policy_enabled_logged = False
            self.publisher = self.create_publisher(
                JointState, self.get_parameter("hardware_topic").value, 20
            )
            self.create_subscription(
                JointState, self.get_parameter("teleop_topic").value, self.on_teleop, 20
            )
            self.create_subscription(
                Bool,
                self.get_parameter("teleop_enabled_topic").value,
                self.on_teleop_enabled,
                10,
            )
            self.create_subscription(
                Bool,
                self.get_parameter("teleop_ik_valid_topic").value,
                self.on_teleop_ik_valid,
                10,
            )
            self.create_subscription(
                JointState,
                self.get_parameter("feedback_topic").value,
                self.on_feedback,
                20,
            )
            self.create_subscription(
                JointState, self.get_parameter("policy_topic").value, self.on_policy, 20
            )
            self.create_subscription(
                Bool,
                self.get_parameter("policy_enabled_topic").value,
                self.on_policy_enabled,
                10,
            )
            self.create_timer(1.0 / control_rate_hz, self.on_control_tick)
            self.get_logger().info(
                "Command mux ready: teleop=%s, ik_valid=%s, "
                "feedback=%s, policy=%s, hardware=%s, interpolation=%.1fHz, "
                "manage_hardware_gate=%s"
                % (
                    self.get_parameter("teleop_topic").value,
                    self.get_parameter("teleop_ik_valid_topic").value,
                    self.get_parameter("feedback_topic").value,
                    self.get_parameter("policy_topic").value,
                    self.get_parameter("hardware_topic").value,
                    control_rate_hz,
                    self.manage_teleop_hardware_gate,
                )
            )

        def now_seconds(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def on_teleop_enabled(self, message) -> None:
            enabled = bool(message.data)
            self.router.set_teleop_enabled(enabled)
            session_started = self.teleop_ik_gate.update_session(enabled)
            if not enabled:
                self._clear_teleop_motion()
                self._request_hardware_gate(False)
            elif session_started:
                self._clear_teleop_motion()
            self.teleop_forward_logged = False
            self.get_logger().info(
                "Teleoperation enabled" if enabled else "Teleoperation disabled"
            )

        def on_policy_enabled(self, message) -> None:
            enabled = bool(message.data)
            self.router.set_policy_enabled(enabled, self.now_seconds())
            if enabled and not self.policy_enabled_logged:
                self.get_logger().info(
                    "Policy heartbeat active; teleoperation commands are blocked"
                )
            self.policy_enabled_logged = enabled

        def on_teleop_ik_valid(self, message) -> None:
            valid = bool(message.data)
            if not self.teleop_ik_gate.session_active:
                self.teleop_ik_gate.update_ik(valid)
                return
            if not valid:
                self._latch_teleop_fault("IK reported an invalid solve")
                return
            self.teleop_ik_gate.update_ik(True)

        def on_feedback(self, message) -> None:
            feedback = complete_action_by_name(message.name, message.position)
            if feedback is None:
                return
            self.feedback = feedback
            self.feedback_arrival = self.now_seconds()

        def _clear_teleop_motion(self) -> None:
            self.teleop_controller.clear()
            self.teleop_target_arrival = None

        def _latch_teleop_fault(self, reason: str) -> None:
            if not self.teleop_ik_gate.fault_latched:
                self.get_logger().error(
                    f"Teleoperation safety gate latched: {reason}. "
                    "Press B, then A to retry."
                )
            self.teleop_ik_gate.update_ik(False)
            self._clear_teleop_motion()
            self._request_hardware_gate(False)

        def _request_hardware_gate(self, enabled: bool) -> None:
            if not self.manage_teleop_hardware_gate:
                self.hardware_gate_open = True
                return
            enabled = bool(enabled)
            self.hardware_gate_desired_state = enabled
            if (
                self.hardware_gate_future is not None
                and not self.hardware_gate_future.done()
            ):
                return
            if self.hardware_gate_open == enabled:
                return
            if not self.hardware_gate_client.service_is_ready():
                if enabled and not self.hardware_gate_unavailable_logged:
                    self.get_logger().error(
                        "Hardware control gate service is unavailable; "
                        "teleoperation remains blocked"
                    )
                    self.hardware_gate_unavailable_logged = True
                return
            self.hardware_gate_unavailable_logged = False
            request = SetBool.Request()
            request.data = enabled
            self.hardware_gate_requested_state = enabled
            self.hardware_gate_future = self.hardware_gate_client.call_async(request)
            self.hardware_gate_future.add_done_callback(self._hardware_gate_done)

        def _hardware_gate_done(self, future) -> None:
            requested = bool(self.hardware_gate_requested_state)
            try:
                response = future.result()
            except Exception as error:
                self.hardware_gate_open = False
                self.get_logger().error(
                    f"Hardware control gate request failed: {error}"
                )
                self.teleop_ik_gate.update_ik(False)
                self._clear_teleop_motion()
                return
            if not bool(response.success):
                self.hardware_gate_open = False
                self.get_logger().error(
                    "Hardware control gate rejected request: "
                    f"{response.message}"
                )
                self.teleop_ik_gate.update_ik(False)
                self._clear_teleop_motion()
                return
            self.hardware_gate_open = requested
            self.get_logger().info(
                "Teleoperation hardware gate opened"
                if requested
                else "Teleoperation hardware gate closed"
            )
            if self.hardware_gate_desired_state != requested:
                self._request_hardware_gate(self.hardware_gate_desired_state)

        def _feedback_is_fresh(self, now: float) -> bool:
            return bool(
                self.feedback is not None
                and self.feedback_arrival is not None
                and 0.0 <= now - self.feedback_arrival <= self.feedback_timeout_s
            )

        def on_teleop(self, message) -> None:
            now = self.now_seconds()
            action = self.router.route_teleop(message.name, message.position, now)
            if (
                action is None
                or not self.teleop_ik_gate.ready
                or self.teleop_ik_gate.fault_latched
            ):
                return
            if not self._feedback_is_fresh(now):
                self._latch_teleop_fault("joint feedback is unavailable or stale")
                return
            arm_delta = np.abs(action[:6] - self.feedback[:6])
            if np.any(arm_delta > self.max_teleop_target_delta_rad):
                self._latch_teleop_fault(
                    "IK target jump exceeds admission limit: "
                    f"delta={arm_delta.tolist()}, "
                    f"limit={self.max_teleop_target_delta_rad:.3f} rad"
                )
                return
            _, clipped = self.teleop_controller.set_target(action, self.feedback)
            self.teleop_target_arrival = now
            if clipped:
                self.get_logger().warning(
                    "Teleoperation target was clamped to configured joint limits"
                )

        def on_control_tick(self) -> None:
            now = self.now_seconds()
            if (
                not self.router.teleop_enabled
                or self.router.policy_session_latched
                or not self.teleop_ik_gate.ready
                or self.teleop_ik_gate.fault_latched
                or self.teleop_target_arrival is None
            ):
                return
            if not self._feedback_is_fresh(now):
                self._latch_teleop_fault("joint feedback became stale")
                return
            target_age = now - self.teleop_target_arrival
            if target_age < 0.0 or target_age > self.teleop_target_timeout_s:
                self._latch_teleop_fault(
                    f"teleoperation target became stale ({target_age:.3f} s)"
                )
                return
            try:
                if not self.hardware_gate_open:
                    self.teleop_controller.tick(
                        self.feedback,
                        advance=False,
                        enforce_tracking=False,
                    )
                    self._request_hardware_gate(True)
                    return
                command = self.teleop_controller.tick(self.feedback)
            except (TrackingError, ValueError) as error:
                self._latch_teleop_fault(str(error))
                return
            if command is None:
                return
            if not self.teleop_forward_logged:
                self.get_logger().info(
                    "Forwarding safety-bounded 50 Hz teleoperation commands "
                    "to hardware"
                )
                self.teleop_forward_logged = True
            self.publish(command)

        def on_policy(self, message) -> None:
            action = self.router.route_policy(message.name, message.position, self.now_seconds())
            if action is not None:
                self.publish(action)

        def publish(self, action) -> None:
            message = JointState()
            message.header.stamp = self.get_clock().now().to_msg()
            message.name = list(JOINT_NAMES)
            message.position = action.tolist()
            self.publisher.publish(message)

    rclpy.init()
    node = PiperCommandMux()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
