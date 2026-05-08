#!/usr/bin/env python3
"""robot_state_publisher만 단독 실행하는 launch 스크립트"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command


def generate_launch_description():
    urdf_path = '/home/wego/piper_ros/src/midi_description/urdf/midi_description.urdf'
    robot_description = ParameterValue(
        Command(['xacro ', urdf_path]), value_type=str
    )
    return LaunchDescription([
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            output='screen',
        ),
    ])
