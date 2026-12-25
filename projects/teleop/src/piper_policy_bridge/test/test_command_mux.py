import unittest

from piper_policy_bridge.command_mux import CommandRouter, TeleopIKGate
from piper_policy_bridge.contract import JOINT_NAMES


class CommandMuxTest(unittest.TestCase):
    def test_ik_gate_starts_closed_for_every_teleop_session(self):
        gate = TeleopIKGate()
        self.assertTrue(gate.update_session(True))
        self.assertFalse(gate.ready)
        gate.update_ik(True)
        self.assertTrue(gate.ready)

        gate.update_session(False)
        self.assertFalse(gate.ready)
        self.assertTrue(gate.update_session(True))
        self.assertFalse(gate.ready)

    def test_ik_failure_requires_session_restart_before_retry(self):
        gate = TeleopIKGate()
        gate.update_session(True)
        gate.update_ik(False)
        self.assertTrue(gate.fault_latched)
        self.assertFalse(gate.ready)

        gate.update_ik(True)
        self.assertTrue(gate.fault_latched)
        self.assertFalse(gate.ready)

        gate.update_session(False)
        self.assertFalse(gate.fault_latched)
        gate.update_session(True)
        gate.update_ik(True)
        self.assertTrue(gate.ready)

    def test_policy_requires_fresh_heartbeat_and_complete_command(self):
        router = CommandRouter()
        action = [0.0] * 7
        self.assertIsNone(router.route_policy(JOINT_NAMES, action, 0.0))
        router.set_policy_enabled(True, 1.0)
        self.assertIsNotNone(router.route_policy(JOINT_NAMES, action, 1.2))
        self.assertIsNone(router.route_policy(JOINT_NAMES, action, 1.3))
        self.assertIsNone(router.route_policy(JOINT_NAMES[:-1], action[:-1], 1.1))

    def test_policy_has_priority_over_teleop(self):
        router = CommandRouter()
        router.set_teleop_enabled(True)
        router.set_policy_enabled(True, 1.0)
        self.assertIsNone(router.route_teleop(JOINT_NAMES, [0.0] * 7, 1.1))
        router.set_policy_enabled(False, 1.2)
        self.assertIsNone(router.route_teleop(JOINT_NAMES, [0.0] * 7, 1.2))

    def test_future_dated_heartbeat_is_not_active(self):
        router = CommandRouter()
        router.set_policy_enabled(True, 2.0)
        self.assertIsNone(router.route_policy(JOINT_NAMES, [0.0] * 7, 1.9))

    def test_teleop_requires_enabled_session(self):
        router = CommandRouter()
        action = [0.0] * 7
        self.assertIsNone(router.route_teleop(JOINT_NAMES, action, 1.0))

        router.set_teleop_enabled(True)
        self.assertIsNotNone(router.route_teleop(JOINT_NAMES, action, 1.1))

    def test_disabling_teleop_clears_partial_command(self):
        router = CommandRouter()
        router.set_teleop_enabled(True)
        self.assertIsNone(router.route_teleop(["joint1"], [0.1], 1.0))

        router.set_teleop_enabled(False)
        self.assertIsNone(router.route_teleop(["joint1"], [0.2], 1.1))
        router.set_teleop_enabled(True)
        self.assertIsNone(
            router.route_teleop(JOINT_NAMES[1:], [0.0] * 6, 1.2)
        )


if __name__ == "__main__":
    unittest.main()
