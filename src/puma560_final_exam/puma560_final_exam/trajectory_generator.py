"""Nodo generador de referencias articulares y cartesianas."""

from __future__ import annotations

import json
import math

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, Int32, String
from geometry_msgs.msg import PoseStamped
from spatialmath import SE3

from .model_utils import (
    JOINT_NAMES,
    load_puma,
    quintic_blend,
    transform_to_pose_stamped,
    within_joint_limits,
)


class TrajectoryGenerator(Node):
    """Genera las referencias de los tres experimentos obligatorios."""

    def __init__(self) -> None:
        super().__init__("trajectory_generator")

        self.declare_parameter("experiment_id", 1)
        self.declare_parameter("integration_step", 0.01)
        self.declare_parameter("experiment_duration", 12.0)
        self.declare_parameter("joint_motion_duration", 10.0)
        self.declare_parameter("circle_radius", 0.05)

        self.experiment_id = int(self.get_parameter("experiment_id").value)
        self.dt = float(self.get_parameter("integration_step").value)
        self.duration = float(self.get_parameter("experiment_duration").value)
        self.joint_motion_duration = float(
            self.get_parameter("joint_motion_duration").value
        )
        self.circle_radius = float(self.get_parameter("circle_radius").value)

        self.robot = load_puma()
        self.q0 = np.zeros(6, dtype=float)
        self.qf = np.deg2rad([45.0, 40.0, -60.0, 90.0, 30.0, -90.0])
        self.qc = np.deg2rad([0.0, 35.0, -55.0, 0.0, 30.0, 0.0])

        if not within_joint_limits(self.robot, self.qf):
            raise RuntimeError("qf está fuera de los límites articulares del PUMA 560")
        if not within_joint_limits(self.robot, self.qc):
            raise RuntimeError("qc está fuera de los límites articulares del PUMA 560")

        self.joint_reference_pub = self.create_publisher(
            JointState, "joint_reference", 10
        )
        self.joint_acceleration_pub = self.create_publisher(
            Float64MultiArray, "joint_acceleration_reference", 10
        )
        self.tcp_reference_pub = self.create_publisher(
            PoseStamped, "tcp_reference", 10
        )
        self.ik_failures_pub = self.create_publisher(Int32, "ik_failures", 10)

        self.create_subscription(Float64, "simulation_time", self.time_callback, 20)
        self.create_subscription(String, "experiment_command", self.command_callback, 10)

        self.ik_failures = 0
        self.cartesian_q = None
        self.cartesian_qd = None
        self.cartesian_qdd = None
        self.cartesian_poses = None

        if self.experiment_id == 3:
            self._prepare_cartesian_trajectory()

        self.get_logger().info(
            f"Generador listo para el experimento {self.experiment_id}"
        )

    def _prepare_cartesian_trajectory(self) -> None:
        """Precalcular círculo cartesiano e IK continua para el experimento 3."""

        self.get_logger().info("Precalculando trayectoria cartesiana e IK...")
        sample_count = int(round(self.duration / self.dt)) + 1
        times = np.linspace(0.0, self.duration, sample_count)

        initial_transform = self.robot.fkine(self.qc)
        initial_position = np.asarray(initial_transform.t, dtype=float).reshape(3)
        initial_rotation = np.asarray(initial_transform.R, dtype=float).reshape(3, 3)

        # El círculo inicia exactamente en la pose obtenida con qc.
        center = initial_position - np.array([self.circle_radius, 0.0, 0.0])

        q_path = np.zeros((sample_count, 6), dtype=float)
        pose_matrices = np.zeros((sample_count, 4, 4), dtype=float)
        seed = self.qc.copy()
        failures = 0

        for index, time_value in enumerate(times):
            angle = 2.0 * math.pi * time_value / self.duration
            desired_position = center + np.array(
                [
                    self.circle_radius * math.cos(angle),
                    self.circle_radius * math.sin(angle),
                    0.0,
                ]
            )
            desired_transform = SE3.Rt(initial_rotation, desired_position)
            pose_matrices[index] = desired_transform.A

            try:
                solution = self.robot.ikine_LM(
                    desired_transform,
                    q0=seed,
                    ilimit=100,
                    tol=1e-7,
                )
                if hasattr(solution, "q"):
                    candidate = np.asarray(solution.q, dtype=float).reshape(6)
                    success = bool(getattr(solution, "success", True))
                elif isinstance(solution, (tuple, list)) and len(solution) >= 2:
                    candidate = np.asarray(solution[0], dtype=float).reshape(6)
                    success = bool(solution[1])
                else:
                    candidate = seed.copy()
                    success = False
                valid = success and np.all(np.isfinite(candidate))
                valid = valid and within_joint_limits(self.robot, candidate, tolerance=1e-6)
            except Exception as exc:  # pragma: no cover - depende del toolbox instalado
                self.get_logger().warning(
                    f"Fallo de IK en muestra {index}: {type(exc).__name__}"
                )
                candidate = seed.copy()
                valid = False

            if valid:
                # Ajuste de continuidad angular alrededor de la semilla anterior.
                candidate = seed + np.arctan2(
                    np.sin(candidate - seed), np.cos(candidate - seed)
                )
                if within_joint_limits(self.robot, candidate, tolerance=1e-6):
                    seed = candidate.copy()
                else:
                    failures += 1
            else:
                failures += 1

            q_path[index] = seed

        qd_path = np.gradient(q_path, self.dt, axis=0, edge_order=2)
        qdd_path = np.gradient(qd_path, self.dt, axis=0, edge_order=2)

        self.cartesian_q = q_path
        self.cartesian_qd = qd_path
        self.cartesian_qdd = qdd_path
        self.cartesian_poses = pose_matrices
        self.ik_failures = failures

        self.get_logger().info(
            f"Trayectoria cartesiana lista: {sample_count} muestras, "
            f"fallos de IK={failures}"
        )

    def command_callback(self, msg: String) -> None:
        try:
            command = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if command.get("command") == "reset":
            self.ik_failures_pub.publish(Int32(data=int(self.ik_failures)))

    def _joint_reference(self, time_value: float):
        if time_value <= self.joint_motion_duration:
            blend, blend_d, blend_dd = quintic_blend(
                time_value, self.joint_motion_duration
            )
            delta = self.qf - self.q0
            q = self.q0 + delta * blend
            qd = delta * blend_d
            qdd = delta * blend_dd
        else:
            q = self.qf.copy()
            qd = np.zeros(6)
            qdd = np.zeros(6)
        transform = self.robot.fkine(q)
        return q, qd, qdd, transform

    def _cartesian_reference(self, time_value: float):
        if self.cartesian_q is None:
            raise RuntimeError("La trayectoria cartesiana no fue preparada")
        index = int(round(max(0.0, min(time_value, self.duration)) / self.dt))
        index = min(index, self.cartesian_q.shape[0] - 1)
        q = self.cartesian_q[index].copy()
        qd = self.cartesian_qd[index].copy()
        qdd = self.cartesian_qdd[index].copy()
        transform = SE3(self.cartesian_poses[index])
        return q, qd, qdd, transform

    def time_callback(self, msg: Float64) -> None:
        time_value = float(msg.data)

        if self.experiment_id in (1, 2):
            q, qd, qdd, transform = self._joint_reference(time_value)
        elif self.experiment_id == 3:
            q, qd, qdd, transform = self._cartesian_reference(time_value)
        else:
            self.get_logger().error(f"Experimento no válido: {self.experiment_id}")
            return

        acceleration_msg = Float64MultiArray()
        acceleration_msg.data = qdd.tolist()
        self.joint_acceleration_pub.publish(acceleration_msg)

        self.tcp_reference_pub.publish(
            transform_to_pose_stamped(self, transform)
        )

        reference_msg = JointState()
        reference_msg.header.stamp = self.get_clock().now().to_msg()
        reference_msg.name = JOINT_NAMES.copy()
        reference_msg.position = q.tolist()
        reference_msg.velocity = qd.tolist()
        reference_msg.effort = [0.0] * 6
        self.joint_reference_pub.publish(reference_msg)

        self.ik_failures_pub.publish(Int32(data=int(self.ik_failures)))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TrajectoryGenerator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
