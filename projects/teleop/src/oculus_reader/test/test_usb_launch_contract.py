"""Safety contract tests for the standard USB teleoperation launch."""

from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]


def test_usb_launch_routes_commands_through_mux():
    launch_source = (
        PACKAGE_DIR / "launch" / "teleop_single_piper_usb.launch.py"
    ).read_text(encoding="utf-8")

    assert 'default_value="/teleop/joint_states"' in launch_source
    assert 'package="piper_policy_bridge"' in launch_source
    assert 'executable="piper_command_mux"' in launch_source
    assert '"hardware_topic": "/control/joint_states"' in launch_source
    assert '"control_enabled": "false"' in launch_source
    assert '"home_position_tolerance"' in launch_source
    assert 'default_value="0.05"' in launch_source
    assert '"max_handle_translation_step_m"' in launch_source
    assert "/teleop/deadman" not in launch_source
    assert '"teleop_ik_valid_topic": "/teleop/ik_valid"' in launch_source
    assert '"feedback_topic": "/feedback/joint_states"' in launch_source
    assert '"control_rate_hz": 50.0' in launch_source
    assert '"max_teleop_target_delta_rad": 0.15' in launch_source
    assert '"manage_teleop_hardware_gate": True' in launch_source
    assert '"hardware_gate_service": "/control_enable"' in launch_source
    assert '"max_handle_rotation_step_rad"' in launch_source
    assert 'default_value="0.175"' in launch_source
    assert '"handle_pose_timeout_s"' in launch_source
    assert 'default_value="0.25"' in launch_source
    assert '"emergency_stop_service", "/emergency_stop"' in (
        PACKAGE_DIR / "scripts" / "pub_delta_pose.py"
    ).read_text(encoding="utf-8")
    assert '"quest_input"' in launch_source
    assert "IfCondition" in launch_source


def test_usb_launch_requires_valid_feedback_aware_ik_before_motion():
    launch_source = (
        PACKAGE_DIR / "launch" / "teleop_single_piper_usb.launch.py"
    ).read_text(encoding="utf-8")
    ik_source = (
        PACKAGE_DIR / "scripts" / "arm_ik_pose_node.py"
    ).read_text(encoding="utf-8")

    assert '"require_deadman": True' not in launch_source
    assert '"ik_valid_topic": "/teleop/ik_valid"' in launch_source
    assert '"feedback_timeout_s": 0.15' in launch_source
    assert '"max_ik_joint_delta_rad": 0.15' in launch_source
    assert "feedback_freshness_error" in ik_source
    assert "pose_residual" in ik_source


def test_oculus_reader_declares_mux_runtime_dependency():
    package_xml = (PACKAGE_DIR / "package.xml").read_text(encoding="utf-8")

    assert "<exec_depend>piper_policy_bridge</exec_depend>" in package_xml


def test_piper_x_launch_uses_usb_mux_and_safe_defaults():
    launch_source = (
        PACKAGE_DIR / "launch" / "teleop_single_piper_x.launch.py"
    ).read_text(encoding="utf-8")

    assert '"teleop_single_piper_usb.launch.py"' in launch_source
    assert '"arm_type": "piper_x"' in launch_source
    assert 'DeclareLaunchArgument("gripper_max_range", default_value="0.09")' in launch_source
    assert 'default_value="5"' in launch_source
    assert 'default_value="0.03"' in launch_source
    assert '"ros_to_arm_roll", default_value="-1.5708"' in launch_source
    assert '"ros_to_arm_pitch", default_value="0.0"' in launch_source
    assert '"ros_to_arm_yaw", default_value="-1.5708"' in launch_source


def test_usb_launch_builds_controller_rotation_as_float_array():
    launch_source = (
        PACKAGE_DIR / "launch" / "teleop_single_piper_usb.launch.py"
    ).read_text(encoding="utf-8")

    assert "def _launch_pub_pose_node(context):" in launch_source
    assert "float(LaunchConfiguration(name).perform(context))" in launch_source
    assert '"ros_to_arm_rpy": ros_to_arm_rpy' in launch_source
    assert '"ros_to_arm_rpy": [' not in launch_source


def test_recording_launch_pairs_three_rgb_streams_with_piper_x(monkeypatch):
    import runpy
    from unittest.mock import Mock

    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
    from launch_ros.actions import Node
    from launch_ros.utilities import evaluate_parameters, normalize_parameters

    monkeypatch.setattr("ament_index_python.packages.get_package_share_directory", lambda _: str(PACKAGE_DIR))
    description = runpy.run_path(str(
        PACKAGE_DIR / "launch" / "teleop_single_piper_usb_realsense_record.launch.py"
    ))["generate_launch_description"]
    node_factory = Mock(wraps=Node)
    monkeypatch.setitem(description.__globals__, "Node", node_factory)
    monkeypatch.setattr("oculus_reader_launch.cameras.Node", node_factory)
    context = LaunchContext()
    context.launch_configurations["d455_serial_no"] = "0012345"
    included = []
    for action in description().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
        elif isinstance(action, IncludeLaunchDescription):
            assert action.launch_description_source.get_launch_description(context)
            included.append(Path(action.launch_description_source.location).name)
    assert included == ["teleop_single_piper_x.launch.py"]

    cameras = {}
    recorders = {}
    for call in node_factory.call_args_list:
        node = call.kwargs
        params, = evaluate_parameters(context, normalize_parameters(node["parameters"]))
        if node["package"] == "realsense2_camera":
            cameras[params["device_type"]] = (params["serial_no"], node["name"])
            assert params["rgb_camera.color_profile"] == "640x480x30"
            assert node["namespace"] == "camera"
            assert params["enable_color"] and not params["enable_depth"]
        else:
            recorders[params["file_prefix"]] = params["color_topic"]
            assert params["record_topic"] == "/teleop/enabled"

    assert cameras == {
        "d435": ("801212071416", "wrist_camera"),
        "d415": ("211622069098", "side_camera"),
        "d455": ("0012345", "global_camera"),
    }
    assert recorders == {
        model: f"/camera/{name}/color/image_raw" for model, (_, name) in cameras.items()
    }
