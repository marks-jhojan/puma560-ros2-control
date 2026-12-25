"""Controlador de torque computado para las seis articulaciones."""

from __future__ import annotations

import json

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from .model_utils import as_vector, load_puma


class ComputedTorqueController(Node):
    """Implementa feedforward dinámico más realimentación PD."""

    def __init__(self) -> None:
        super().__init__("computed_torque_controller")

        self.declare_parameter(
            "kp",
            [80.0, 80.0, 70.0, 45.0, 35.0, 25.0],
        )
        self.declare_parameter(
            "kd",
            [18.0, 18.0, 16.0, 10.0, 8.0, 6.0],
        )
        self.declare_parameter("torque_limits", [100.0] * 6)

        self.kp = as_vector(self.get_parameter("kp").value)
        self.kd = as_vector(self.get_parameter("kd").value)
        self.torque_limits = np.abs(
            as_vector(self.get_parameter("torque_limits").value)
        )

        self.robot = load_puma()

        self.q = None
        self.qd = None
        self.q_ref = None
        self.qd_ref = None
        self.qdd_ref = np.zeros(6)

        self.enabled = False

        # Banderas de sincronización.
        self.fresh_state = False
        self.fresh_reference = False
        self.fresh_acceleration_reference = False

        self.has_state = False
        self.has_reference = False
        self.has_acceleration_reference = False

        self.torque_pub = self.create_publisher(
            Float64MultiArray,
            "joint_torques",
            1,
        )

        self.error_pub = self.create_publisher(
            Float64MultiArray,
            "joint_error",
            1,
        )

        self.create_subscription(
            JointState,
            "joint_states",
            self.state_callback,
            1,
        )

        self.create_subscription(
            JointState,
            "joint_reference",
            self.reference_callback,
            1,
        )

        self.create_subscription(
            Float64MultiArray,
            "joint_acceleration_reference",
            self.acceleration_reference_callback,
            1,
        )

        self.create_subscription(
            String,
            "experiment_command",
            self.command_callback,
            10,
        )

        self.get_logger().info(
            f"Controlador listo. "
            f"Kp={self.kp.tolist()}, "
            f"Kd={self.kd.tolist()}"
        )

    def command_callback(self, msg: String) -> None:
        try:
            command = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        name = command.get("command")

        if name == "enable":
            self.enabled = bool(command.get("value", False))

            if self.enabled:
                # Fuerza un cálculo inicial con los últimos datos disponibles.
                self.fresh_state = self.has_state
                self.fresh_reference = self.has_reference
                self.fresh_acceleration_reference = (
                    self.has_acceleration_reference
                )
                self.try_compute_and_publish()
            else:
                self.clear_fresh_flags()
                self.publish_zero_torque()

        elif name == "reset":
            self.enabled = False

            self.q = None
            self.qd = None
            self.q_ref = None
            self.qd_ref = None
            self.qdd_ref = np.zeros(6)

            self.has_state = False
            self.has_reference = False
            self.has_acceleration_reference = False

            self.clear_fresh_flags()
            self.publish_zero_torque()

    def clear_fresh_flags(self) -> None:
        self.fresh_state = False
        self.fresh_reference = False
        self.fresh_acceleration_reference = False

    def state_callback(self, msg: JointState) -> None:
        if len(msg.position) != 6 or len(msg.velocity) != 6:
            self.get_logger().warning(
                "JointState real con dimensión incorrecta"
            )
            return

        q = np.asarray(msg.position, dtype=float)
        qd = np.asarray(msg.velocity, dtype=float)

        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)):
            self.get_logger().error("Estado articular no finito")
            return

        self.q = q
        self.qd = qd

        self.has_state = True
        self.fresh_state = True

        self.try_compute_and_publish()

    def reference_callback(self, msg: JointState) -> None:
        if len(msg.position) != 6 or len(msg.velocity) != 6:
            self.get_logger().warning(
                "Referencia articular con dimensión incorrecta"
            )
            return

        q_ref = np.asarray(msg.position, dtype=float)
        qd_ref = np.asarray(msg.velocity, dtype=float)

        if not np.all(np.isfinite(q_ref)) or not np.all(np.isfinite(qd_ref)):
            self.get_logger().error("Referencia articular no finita")
            return

        self.q_ref = q_ref
        self.qd_ref = qd_ref

        self.has_reference = True
        self.fresh_reference = True

        self.try_compute_and_publish()

    def acceleration_reference_callback(
        self,
        msg: Float64MultiArray,
    ) -> None:
        if len(msg.data) != 6:
            self.get_logger().warning(
                "Referencia de aceleración con dimensión incorrecta"
            )
            return

        qdd_ref = np.asarray(msg.data, dtype=float)

        if not np.all(np.isfinite(qdd_ref)):
            self.get_logger().error(
                "Referencia de aceleración no finita"
            )
            return

        self.qdd_ref = qdd_ref

        self.has_acceleration_reference = True
        self.fresh_acceleration_reference = True

        self.try_compute_and_publish()

    def publish_zero_torque(self) -> None:
        message = Float64MultiArray()
        message.data = [0.0] * 6
        self.torque_pub.publish(message)

    def try_compute_and_publish(self) -> None:
        if not self.enabled:
            return

        if not (
            self.fresh_state
            and self.fresh_reference
            and self.fresh_acceleration_reference
        ):
            return

        if (
            self.q is None
            or self.qd is None
            or self.q_ref is None
            or self.qd_ref is None
        ):
            return

        # Cada conjunto de datos se usa una sola vez.
        self.clear_fresh_flags()

        position_error = self.q_ref - self.q
        velocity_error = self.qd_ref - self.qd

        error_msg = Float64MultiArray()
        error_msg.data = position_error.tolist()
        self.error_pub.publish(error_msg)

        commanded_acceleration = (
            self.qdd_ref
            + self.kd * velocity_error
            + self.kp * position_error
        )

        try:
            mass = np.asarray(
                self.robot.inertia(self.q),
                dtype=float,
            )

            coriolis = np.asarray(
                self.robot.coriolis(self.q, self.qd),
                dtype=float,
            )

            gravity = np.asarray(
                self.robot.gravload(self.q),
                dtype=float,
            ).reshape(6)

            torque = (
                mass @ commanded_acceleration
                + coriolis @ self.qd
                + gravity
            )

            torque = np.clip(
                torque,
                -self.torque_limits,
                self.torque_limits,
            )

        except Exception as exc:
            self.get_logger().error(
                f"No se pudo calcular el torque: "
                f"{type(exc).__name__}: {exc}"
            )
            self.publish_zero_torque()
            return

        if not np.all(np.isfinite(torque)):
            self.get_logger().error(
                "Torque no finito; se publica torque cero"
            )
            self.publish_zero_torque()
            return

        torque_msg = Float64MultiArray()
        torque_msg.data = torque.tolist()
        self.torque_pub.publish(torque_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ComputedTorqueController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
