"""Record wrist, side and global RealSense RGB views during Piper X teleoperation."""

import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from oculus_reader_launch.cameras import camera_environment, camera_node


def generate_launch_description():
    share = Path(get_package_share_directory("oculus_reader"))
    camera_env = camera_environment(share)
    rig = json.loads((share / "config" / "camera_rig.json").read_text())
    actions = [
        DeclareLaunchArgument("fast_mode", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("video_output_dir", default_value="recordings"),
        DeclareLaunchArgument("record_on_start", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("video_fps", default_value="30.0"),
        DeclareLaunchArgument(
            "color_profile", default_value="640x480x30",
            choices=["424x240x30", "640x480x30"],
            description="RGB capture profile supported by all three cameras.",
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / "launch" / "teleop_single_piper_x.launch.py")),
            launch_arguments={"fast_mode": LaunchConfiguration("fast_mode")}.items(),
        ),
    ]
    for slot in ("wrist_d435_1", "side_d415", "global_d455"):
        camera = rig[slot]
        model, name, serial = camera["model"], camera["node"], camera["serial"]
        serial_arg = f"{model}_serial_no"
        actions.append(DeclareLaunchArgument(
            serial_arg, default_value=serial,
            description=f"Select the {model.upper()} by serial number (empty selects by model).",
        ))
        actions.append(camera_node(model, name, LaunchConfiguration(serial_arg),
                                   LaunchConfiguration("color_profile"), camera_env))
        actions.append(Node(
            package="oculus_reader",
            executable="realsense_video_recorder.py",
            name=f"{model}_video_recorder",
            output="screen",
            additional_env=camera_env,
            parameters=[{
                "color_topic": f"/camera/{name}/color/image_raw",
                "record_topic": "/teleop/enabled",
                "file_prefix": model,
                "output_dir": ParameterValue(LaunchConfiguration("video_output_dir"), value_type=str),
                "record_on_start": ParameterValue(LaunchConfiguration("record_on_start"), value_type=bool),
                "fps": ParameterValue(LaunchConfiguration("video_fps"), value_type=float),
            }],
        ))
    return LaunchDescription(actions)
