"""Planta dinámica simulada del PUMA 560 con integración RK4."""

from __future__ import annotations

import json

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

from .model_utils import (
    JOINT_NAMES,
    as_vector,
    clamp_joint_state,
    load_puma,
)


class RobotSimulator(Node):
    """Recibe torques, integra la dinámica y publica el estado real."""

    def __init__(self) -> None:
        super().__init__("robot_simulator")

        self.declare_parameter("experiment_id", 1)
        self.declare_parameter("simulation_frequency", 100.0)
        self.declare_parameter("integration_step", 0.01)
        self.declare_parameter("experiment_duration", 12.0)
        self.declare_parameter("torque_limits", [100.0] * 6)

        self.declare_parameter(
            "disturbance_torque",
            [0.0, 15.0, -10.0, 0.0, 5.0, 0.0],
        )

        self.declare_parameter("disturbance_start", 5.0)
        self.declare_parameter("disturbance_end", 6.0)
        self.declare_parameter("disturbance_enabled", False)

        self.experiment_id = int(
            self.get_parameter("experiment_id").value
        )

        self.frequency = float(
            self.get_parameter("simulation_frequency").value
        )

        self.dt = float(
            self.get_parameter("integration_step").value
        )

        self.duration = float(
            self.get_parameter("experiment_duration").value
        )

        self.torque_limits = np.abs(
            as_vector(self.get_parameter("torque_limits").value)
        )

        self.disturbance_torque = as_vector(
            self.get_parameter("disturbance_torque").value
        )

        self.disturbance_start = float(
            self.get_parameter("disturbance_start").value
        )

        self.disturbance_end = float(
            self.get_parameter("disturbance_end").value
        )

        if self.frequency <= 0.0 or self.dt <= 0.0:
            raise ValueError(
                "La frecuencia y el paso deben ser positivos"
            )

        self.robot = load_puma()

        self.qc = np.deg2rad(
            [0.0, 35.0, -55.0, 0.0, 30.0, 0.0]
        )

        self.q = np.zeros(6)
        self.qd = np.zeros(6)
        self.qdd = np.zeros(6)

        self.control_torque = np.zeros(6)
        self.last_applied_torque = np.zeros(6)

        self.time_value = 0.0
        self.enabled = False

        self.fresh_control_torque = False
        self.publish_current_state_pending = True

        self.disturbance_enabled = bool(
            self.get_parameter("disturbance_enabled").value
        )

        self._set_initial_state()

        self.state_pub = self.create_publisher(
            JointState,
            "joint_states",
            1,
        )

        self.acceleration_pub = self.create_publisher(
            Float64MultiArray,
            "joint_accelerations",
            1,
        )

        self.time_pub = self.create_publisher(
            Float64,
            "simulation_time",
            1,
        )

        self.create_subscription(
            Float64MultiArray,
            "joint_torques",
            self.torque_callback,
            1,
        )

        self.create_subscription(
            String,
            "experiment_command",
            self.command_callback,
            10,
        )

        self.timer = self.create_timer(
            1.0 / self.frequency,
            self.timer_callback,
        )

        self.get_logger().info(
            f"Simulador listo: experimento={self.experiment_id}, "
            f"frecuencia={self.frequency:.1f} Hz, "
            f"dt={self.dt:.4f} s"
        )

    def _set_initial_state(self) -> None:
        if self.experiment_id == 3:
            self.q = self.qc.copy()
        else:
            self.q = np.zeros(6)

        self.qd = np.zeros(6)
        self.qdd = np.zeros(6)

        self.control_torque = np.zeros(6)
        self.last_applied_torque = np.zeros(6)

        self.time_value = 0.0
        self.fresh_control_torque = False
        self.publish_current_state_pending = True

    def torque_callback(
        self,
        msg: Float64MultiArray,
    ) -> None:
        if len(msg.data) != 6:
            self.get_logger().warning(
                "Torque recibido con dimensión distinta de seis"
            )
            return

        torque = np.asarray(msg.data, dtype=float)

        if not np.all(np.isfinite(torque)):
            self.get_logger().error(
                "Se recibió un torque NaN o infinito"
            )
            return

        self.control_torque = np.clip(
            torque,
            -self.torque_limits,
            self.torque_limits,
        )

        self.fresh_control_torque = True

    def command_callback(self, msg: String) -> None:
        try:
            command = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        name = command.get("command")

        if name == "enable":
            requested_state = bool(
                command.get("value", False)
            )

            self.enabled = requested_state

            if self.enabled:
                # Se publica nuevamente el estado actual para solicitar
                # un torque calculado específicamente para este estado.
                self.fresh_control_torque = False
                self.publish_current_state_pending = True
            else:
                self.fresh_control_torque = False
                self.control_torque = np.zeros(6)

        elif name == "reset":
            self.enabled = False
            self.disturbance_enabled = False
            self._set_initial_state()

            self.get_logger().info(
                "Estado dinámico reiniciado"
            )

        elif name == "disturbance":
            self.disturbance_enabled = bool(
                command.get("value", False)
            )

            self.get_logger().info(
                "Perturbación "
                + (
                    "activada"
                    if self.disturbance_enabled
                    else "desactivada"
                )
            )

    def _external_torque(
        self,
        time_value: float,
    ) -> np.ndarray:
        if (
            self.experiment_id == 2
            and self.disturbance_enabled
            and self.disturbance_start
            <= time_value
            < self.disturbance_end
        ):
            return self.disturbance_torque.copy()

        return np.zeros(6)

    def _state_derivative(
        self,
        state: np.ndarray,
        total_torque: np.ndarray,
    ) -> np.ndarray:
        q = state[:6]
        qd = state[6:]

        mass = np.asarray(
            self.robot.inertia(q),
            dtype=float,
        )

        coriolis = np.asarray(
            self.robot.coriolis(q, qd),
            dtype=float,
        )

        gravity = np.asarray(
            self.robot.gravload(q),
            dtype=float,
        ).reshape(6)

        right_side = (
            total_torque
            - coriolis @ qd
            - gravity
        )

        # No se calcula la inversa explícita de M(q).
        qdd = np.linalg.solve(
            mass,
            right_side,
        )

        return np.concatenate(
            (qd, qdd)
        )

    def _rk4_step(
        self,
        total_torque: np.ndarray,
    ) -> None:
        state = np.concatenate(
            (self.q, self.qd)
        )

        k1 = self._state_derivative(
            state,
            total_torque,
        )

        k2 = self._state_derivative(
            state + 0.5 * self.dt * k1,
            total_torque,
        )

        k3 = self._state_derivative(
            state + 0.5 * self.dt * k2,
            total_torque,
        )

        k4 = self._state_derivative(
            state + self.dt * k3,
            total_torque,
        )

        next_state = state + (
            self.dt / 6.0
        ) * (
            k1
            + 2.0 * k2
            + 2.0 * k3
            + k4
        )

        if not np.all(np.isfinite(next_state)):
            raise FloatingPointError(
                "RK4 produjo valores NaN o infinitos"
            )

        q_next = next_state[:6]
        qd_next = next_state[6:]

        q_next, qd_next = clamp_joint_state(
            self.robot,
            q_next,
            qd_next,
        )

        self.q = q_next
        self.qd = qd_next

        derivative = self._state_derivative(
            np.concatenate((self.q, self.qd)),
            total_torque,
        )

        self.qdd = derivative[6:]

        if not np.all(np.isfinite(self.qdd)):
            raise FloatingPointError(
                "La aceleración contiene NaN o infinitos"
            )

    def publish_state(
        self,
        applied_actuator_torque: np.ndarray,
    ) -> None:
        # Primero se publica el tiempo para que los demás nodos
        # generen la referencia correspondiente a esta muestra.
        self.time_pub.publish(
            Float64(data=float(self.time_value))
        )

        state_msg = JointState()
        state_msg.header.stamp = (
            self.get_clock().now().to_msg()
        )
        state_msg.name = JOINT_NAMES.copy()
        state_msg.position = self.q.tolist()
        state_msg.velocity = self.qd.tolist()
        state_msg.effort = (
            applied_actuator_torque.tolist()
        )

        self.state_pub.publish(state_msg)

        acceleration_msg = Float64MultiArray()
        acceleration_msg.data = self.qdd.tolist()

        self.acceleration_pub.publish(
            acceleration_msg
        )

    def timer_callback(self) -> None:
        # Publicación única para iniciar o reanudar la sincronización.
        if self.publish_current_state_pending:
            self.publish_current_state_pending = False

            self.publish_state(
                self.last_applied_torque
            )
            return

        if not self.enabled:
            return

        if self.time_value >= self.duration:
            self.enabled = False
            self.qdd = np.zeros(6)
            return

        # El simulador no avanza hasta recibir un torque nuevo.
        if not self.fresh_control_torque:
            return

        applied_actuator_torque = (
            self.control_torque.copy()
        )

        self.fresh_control_torque = False

        external_torque = self._external_torque(
            self.time_value
        )

        total_torque = (
            applied_actuator_torque
            + external_torque
        )

        try:
            self._rk4_step(total_torque)

            self.time_value = min(
                self.duration,
                self.time_value + self.dt,
            )

            self.last_applied_torque = (
                applied_actuator_torque.copy()
            )

            self.publish_state(
                applied_actuator_torque
            )

        except Exception as exc:
            self.enabled = False
            self.qdd = np.zeros(6)
            self.fresh_control_torque = False

            self.get_logger().error(
                f"Simulación detenida por error numérico: "
                f"{type(exc).__name__}: {exc}"
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RobotSimulator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
