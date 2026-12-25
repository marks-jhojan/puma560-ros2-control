"""Launch único para los seis nodos obligatorios del examen."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    experiment_id = LaunchConfiguration("experiment_id")
    params_file = PathJoinSubstitution(
        [FindPackageShare("puma560_final_exam"), "config", "puma560_params.yaml"]
    )

    common_parameters = [
        params_file,
        {"experiment_id": ParameterValue(experiment_id, value_type=int)},
    ]

    node_names = [
        "trajectory_generator",
        "computed_torque_controller",
        "robot_simulator",
        "kinematics_monitor",
        "experiment_manager",
        "data_logger",
    ]

    nodes = [
        Node(
            package="puma560_final_exam",
            executable=name,
            name=name,
            namespace="puma560",
            output="screen",
            emulate_tty=True,
            parameters=common_parameters,
        )
        for name in node_names
    ]

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "experiment_id",
                default_value="1",
                description="Experimento a ejecutar: 1, 2 o 3",
            ),
            *nodes,
        ]
    )
