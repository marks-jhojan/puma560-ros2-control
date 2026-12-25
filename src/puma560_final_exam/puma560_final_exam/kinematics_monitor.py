"""Monitor cinemático, trayectoria TCP y métricas del Jacobiano."""

from __future__ import annotations

import json

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

from .model_utils import (
    BASE_FRAME,
    load_puma,
    pose_position_array,
    transform_to_pose_stamped,
)


class KinematicsMonitor(Node):
    """Calcula pose real, error cartesiano y Jacobiano."""

    def __init__(self) -> None:
        super().__init__("kinematics_monitor")

        self.declare_parameter(
            "jacobian_epsilon",
            1e-8,
        )
        self.declare_parameter(
            "condition_number_cap",
            1e12,
        )
        self.declare_parameter(
            "path_publish_stride",
            10,
        )
        self.declare_parameter(
            "max_path_points",
            1500,
        )

        self.epsilon = float(
            self.get_parameter(
                "jacobian_epsilon"
            ).value
        )

        self.condition_cap = float(
            self.get_parameter(
                "condition_number_cap"
            ).value
        )

        self.path_publish_stride = max(
            1,
            int(
                self.get_parameter(
                    "path_publish_stride"
                ).value
            ),
        )

        self.max_path_points = max(
            1,
            int(
                self.get_parameter(
                    "max_path_points"
                ).value
            ),
        )

        self.robot = load_puma()

        self.q = None
        self.desired_pose = None

        self.fresh_state = False
        self.fresh_reference = False

        self.running = False
        self.path_poses = []
        self.path_counter = 0

        self.tcp_pose_pub = self.create_publisher(
            PoseStamped,
            "tcp_pose",
            1,
        )

        self.jacobian_pub = self.create_publisher(
            Float64MultiArray,
            "jacobian_metrics",
            1,
        )

        self.cartesian_error_pub = self.create_publisher(
            Float64,
            "cartesian_error",
            1,
        )

        self.path_pub = self.create_publisher(
            Path,
            "tcp_path",
            1,
        )

        self.create_subscription(
            JointState,
            "joint_states",
            self.state_callback,
            1,
        )

        self.create_subscription(
            PoseStamped,
            "tcp_reference",
            self.reference_callback,
            1,
        )

        self.create_subscription(
            String,
            "experiment_command",
            self.command_callback,
            10,
        )

        self.get_logger().info(
            "Monitor cinemático listo"
        )

    def command_callback(self, msg: String) -> None:
        try:
            command = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        name = command.get("command")

        if name == "reset":
            self.running = False
            self.path_poses.clear()
            self.path_counter = 0

            self.q = None
            self.desired_pose = None

            self.fresh_state = False
            self.fresh_reference = False

            self.publish_path()

        elif name == "enable":
            self.running = bool(
                command.get("value", False)
            )

            if not self.running:
                # Publicar la trayectoria final al pausar o finalizar.
                self.publish_path()

    def reference_callback(
        self,
        msg: PoseStamped,
    ) -> None:
        self.desired_pose = msg
        self.fresh_reference = True
        self.try_process_sample()

    def state_callback(
        self,
        msg: JointState,
    ) -> None:
        if len(msg.position) != 6:
            self.get_logger().warning(
                "Estado articular incompleto en "
                "kinematics_monitor"
            )
            return

        q = np.asarray(
            msg.position,
            dtype=float,
        )

        if not np.all(np.isfinite(q)):
            self.get_logger().error(
                "Posición articular no finita"
            )
            return

        self.q = q
        self.fresh_state = True
        self.try_process_sample()

    def try_process_sample(self) -> None:
        if not (
            self.fresh_state
            and self.fresh_reference
        ):
            return

        if self.q is None or self.desired_pose is None:
            return

        self.fresh_state = False
        self.fresh_reference = False

        try:
            transform = self.robot.fkine(
                self.q
            )

            pose_msg = transform_to_pose_stamped(
                self,
                transform,
            )

            self.tcp_pose_pub.publish(
                pose_msg
            )

            desired_position = pose_position_array(
                self.desired_pose
            )

            real_position = pose_position_array(
                pose_msg
            )

            error_vector = (
                desired_position
                - real_position
            )

            error_norm = float(
                np.linalg.norm(error_vector)
            )

            self.cartesian_error_pub.publish(
                Float64(data=error_norm)
            )

            jacobian = np.asarray(
                self.robot.jacob0(self.q),
                dtype=float,
            )

            singular_values = np.linalg.svd(
                jacobian,
                compute_uv=False,
            )

            sigma_max = float(
                np.max(singular_values)
            )

            sigma_min = float(
                np.min(singular_values)
            )

            condition = (
                sigma_max
                / max(sigma_min, self.epsilon)
            )

            condition = min(
                condition,
                self.condition_cap,
            )

            metrics_msg = Float64MultiArray()
            metrics_msg.data = [
                float(condition),
                float(sigma_min),
            ]

            self.jacobian_pub.publish(
                metrics_msg
            )

            if self.running:
                self.path_poses.append(
                    pose_msg
                )

                if (
                    len(self.path_poses)
                    > self.max_path_points
                ):
                    self.path_poses = (
                        self.path_poses[
                            -self.max_path_points:
                        ]
                    )

                self.path_counter += 1

                if (
                    self.path_counter
                    % self.path_publish_stride
                    == 0
                ):
                    self.publish_path()

        except Exception as exc:
            self.get_logger().error(
                f"Error cinemático: "
                f"{type(exc).__name__}: {exc}"
            )

    def publish_path(self) -> None:
        path_msg = Path()
        path_msg.header.stamp = (
            self.get_clock().now().to_msg()
        )
        path_msg.header.frame_id = BASE_FRAME
        path_msg.poses = list(
            self.path_poses
        )

        self.path_pub.publish(
            path_msg
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = KinematicsMonitor()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
