"""Start one prepared Piper X handover with the selected RGB and robot streams."""

import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from oculus_reader_launch.cameras import camera_environment, camera_node


def start_episode(context):
    directory = Path(LaunchConfiguration("episode_dir").perform(context))
    spec = json.loads((directory / "episode.json").read_text())
    share = Path(get_package_share_directory("oculus_reader"))
    env = camera_environment(share)
    cameras = [
        camera_node(cam["model"], cam["node"], cam["serial"], spec["rgb_profile"], env,
                    on_exit=Shutdown(reason=f"Camera {name} exited"))
        for name, cam in spec["selected_cameras"].items()
    ]
    return [
        *cameras,
        Node(package="oculus_reader", executable="task_recorder.py", output="screen",
             additional_env=env, parameters=[{"episode_dir": str(directory)}],
             on_exit=Shutdown(reason="Task recorder finished")),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / "launch" / "teleop_single_piper_x.launch.py")),
            launch_arguments={
                "can_port": spec["can_port"], "capture_handover": "true",
                "gripper_max_range": str(spec["gripper_max_width_mm"] / 1000),
                "motion_gain": str(spec.get("motion_gain", 1.0)),
                "auto_home_on_stop": "false",
            }.items()),
    ]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("episode_dir"), OpaqueFunction(function=start_episode)])
