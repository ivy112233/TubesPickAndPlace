"""Shared RealSense RGB-only settings and DDS image transport."""

import os

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def camera_environment(share):
    # A 640x480 RGB frame exceeds Humble Fast DDS's default 512 KiB SHM segment.
    # Scope the transport settings to the image path and respect site DDS profiles.
    camera_env = {}
    if not any(os.environ.get(key) for key in (
        "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE"
    )):
        camera_env["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(share / "config" / "camera_fastdds.xml")
    return camera_env


def camera_node(model, name, serial, profile, camera_env, on_exit=None):
    return Node(
        package="realsense2_camera",
        executable="realsense2_camera_node",
        namespace="camera",
        name=name,
        output="screen",
        additional_env=camera_env,
        on_exit=on_exit,
        parameters=[{
            "camera_name": name,
            "device_type": model,
            "serial_no": ParameterValue(serial, value_type=str),
            "enable_color": True,
            "enable_depth": False,
            "enable_infra": False,
            "enable_infra1": False,
            "enable_infra2": False,
            "enable_gyro": False,
            "enable_accel": False,
            "enable_motion": False,
            "rgb_camera.color_profile": profile,
            "rgb_camera.color_format": "RGB8",
        }],
    )
