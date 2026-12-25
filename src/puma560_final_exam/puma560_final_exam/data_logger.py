"""Registro CSV, métricas y figuras de cada experimento."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Backend gráfico:
# - En Ubuntu con escritorio abre las ventanas.
# - Sin DISPLAY solo guarda las imágenes.
import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, Int32, String
from std_srvs.srv import Trigger

from .model_utils import as_vector, pose_position_array


class DataLogger(Node):
    """Registra los datos y exporta métricas y figuras."""

    def __init__(self) -> None:
        super().__init__("data_logger")

        # ============================================================
        # PARÁMETROS
        # ============================================================

        self.declare_parameter("experiment_id", 1)
        self.declare_parameter("experiment_duration", 12.0)
        self.declare_parameter("integration_step", 0.01)

        self.declare_parameter(
            "results_directory",
            "~/puma560_exam_ws/resultados",
        )

        self.declare_parameter("show_summary_window", True)
        self.declare_parameter("torque_limits", [100.0] * 6)

        self.declare_parameter("recovery_threshold", 0.05)
        self.declare_parameter("recovery_hold_time", 0.5)
        self.declare_parameter("disturbance_start", 5.0)
        self.declare_parameter("disturbance_end", 6.0)

        self.experiment_id = int(
            self.get_parameter("experiment_id").value
        )

        self.duration = float(
            self.get_parameter("experiment_duration").value
        )

        self.dt = float(
            self.get_parameter("integration_step").value
        )

        self.results_root = Path(
            str(
                self.get_parameter(
                    "results_directory"
                ).value
            )
        ).expanduser()

        self.show_summary = bool(
            self.get_parameter(
                "show_summary_window"
            ).value
        )

        self.torque_limits = np.abs(
            as_vector(
                self.get_parameter(
                    "torque_limits"
                ).value
            )
        )

        self.recovery_threshold = float(
            self.get_parameter(
                "recovery_threshold"
            ).value
        )

        self.recovery_hold_time = float(
            self.get_parameter(
                "recovery_hold_time"
            ).value
        )

        self.disturbance_start = float(
            self.get_parameter(
                "disturbance_start"
            ).value
        )

        self.disturbance_end = float(
            self.get_parameter(
                "disturbance_end"
            ).value
        )

        # ============================================================
        # MEMORIA DEL EXPERIMENTO
        # ============================================================

        self.rows: List[Dict[str, object]] = []

        self.current_time = 0.0
        self.pending_time = 0.0
        self.last_logged_time = -1.0

        self.experiment_state = "IDLE"
        self.disturbance_armed = False

        self.exported = False
        self.export_pending = False
        self.export_requested_at: Optional[float] = None

        self.ik_failures = 0
        self.summary_figure = None

        # Referencia articular.
        self.q_ref: Optional[np.ndarray] = None
        self.qd_ref: Optional[np.ndarray] = None
        self.qdd_ref = np.zeros(6)

        # Estado real.
        self.q: Optional[np.ndarray] = None
        self.qd: Optional[np.ndarray] = None
        self.qdd = np.zeros(6)

        # Torques.
        self.torque = np.zeros(6)
        self.latest_commanded_torque = np.zeros(6)

        # TCP.
        self.tcp_ref: Optional[np.ndarray] = None
        self.tcp: Optional[np.ndarray] = None

        # Métricas cinemáticas.
        self.cartesian_error = 0.0
        self.jacobian_condition = 0.0
        self.jacobian_sigma_min = 0.0

        # Sincronización sencilla.
        self.pending_state = False
        self.fresh_tcp = False
        self.fresh_cartesian_error = False
        self.fresh_jacobian = False

        # ============================================================
        # SUSCRIPCIONES
        # ============================================================

        self.create_subscription(
            Float64,
            "simulation_time",
            self.time_callback,
            1,
        )

        self.create_subscription(
            String,
            "experiment_state",
            self.state_callback,
            10,
        )

        self.create_subscription(
            String,
            "experiment_command",
            self.command_callback,
            10,
        )

        self.create_subscription(
            JointState,
            "joint_reference",
            self.joint_reference_callback,
            1,
        )

        self.create_subscription(
            Float64MultiArray,
            "joint_acceleration_reference",
            self.qdd_reference_callback,
            1,
        )

        self.create_subscription(
            JointState,
            "joint_states",
            self.joint_state_callback,
            1,
        )

        self.create_subscription(
            Float64MultiArray,
            "joint_accelerations",
            self.qdd_callback,
            1,
        )

        # Se conserva como respaldo.
        self.create_subscription(
            Float64MultiArray,
            "joint_torques",
            self.torque_callback,
            1,
        )

        self.create_subscription(
            PoseStamped,
            "tcp_reference",
            self.tcp_ref_callback,
            1,
        )

        self.create_subscription(
            PoseStamped,
            "tcp_pose",
            self.tcp_callback,
            1,
        )

        self.create_subscription(
            Float64MultiArray,
            "jacobian_metrics",
            self.jacobian_callback,
            1,
        )

        self.create_subscription(
            Float64,
            "cartesian_error",
            self.cartesian_error_callback,
            1,
        )

        self.create_subscription(
            Int32,
            "ik_failures",
            self.ik_failures_callback,
            1,
        )

        # ============================================================
        # SERVICIO Y TEMPORIZADOR
        # ============================================================

        self.create_service(
            Trigger,
            "export_results",
            self.export_service_callback,
        )

        # Da un pequeño tiempo para recibir la última muestra antes
        # de exportar automáticamente.
        self.export_timer = self.create_timer(
            0.25,
            self.automatic_export_callback,
        )

        self._prepare_directories()

        self.get_logger().info(
            "Logger listo. Resultados: "
            f"{self.results_root / self._experiment_name()}"
        )

    # ================================================================
    # DIRECTORIOS
    # ================================================================

    def _experiment_name(self) -> str:
        return f"Experimento_{self.experiment_id}"

    def _prepare_directories(self) -> None:
        base = (
            self.results_root
            / self._experiment_name()
        )

        for folder in (
            "csv",
            "figuras",
            "metricas",
        ):
            (
                base
                / folder
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

    # ================================================================
    # COMANDOS Y ESTADOS
    # ================================================================

    def command_callback(
        self,
        msg: String,
    ) -> None:
        try:
            command = json.loads(
                msg.data
            )
        except json.JSONDecodeError:
            return

        name = command.get("command")

        if name == "reset":
            self._reset_memory()

        elif name == "disturbance":
            self.disturbance_armed = bool(
                command.get(
                    "value",
                    False,
                )
            )

    def _reset_memory(self) -> None:
        self.rows.clear()

        self.current_time = 0.0
        self.pending_time = 0.0
        self.last_logged_time = -1.0

        self.experiment_state = "IDLE"
        self.disturbance_armed = False

        self.exported = False
        self.export_pending = False
        self.export_requested_at = None

        self.ik_failures = 0

        self.q_ref = None
        self.qd_ref = None
        self.qdd_ref = np.zeros(6)

        self.q = None
        self.qd = None
        self.qdd = np.zeros(6)

        self.torque = np.zeros(6)
        self.latest_commanded_torque = np.zeros(6)

        self.tcp_ref = None
        self.tcp = None

        self.cartesian_error = 0.0
        self.jacobian_condition = 0.0
        self.jacobian_sigma_min = 0.0

        self.pending_state = False
        self.fresh_tcp = False
        self.fresh_cartesian_error = False
        self.fresh_jacobian = False

        if self.summary_figure is not None:
            plt.close(
                self.summary_figure
            )
            self.summary_figure = None

        self.get_logger().info(
            "Historial del logger reiniciado"
        )

    def time_callback(
        self,
        msg: Float64,
    ) -> None:
        time_value = float(
            msg.data
        )

        if np.isfinite(
            time_value
        ):
            self.current_time = time_value

    def state_callback(
        self,
        msg: String,
    ) -> None:
        try:
            payload = json.loads(
                msg.data
            )
        except json.JSONDecodeError:
            return

        self.experiment_state = str(
            payload.get(
                "state",
                self.experiment_state,
            )
        )

        self.disturbance_armed = bool(
            payload.get(
                "disturbance_enabled",
                self.disturbance_armed,
            )
        )

        if (
            self.experiment_state
            == "FINISHED"
            and not self.exported
            and not self.export_pending
        ):
            self.export_pending = True
            self.export_requested_at = (
                time.monotonic()
            )

    def automatic_export_callback(
        self,
    ) -> None:
        if not self.export_pending:
            return

        if self.exported:
            self.export_pending = False
            return

        if self.export_requested_at is None:
            self.export_requested_at = (
                time.monotonic()
            )
            return

        # Espera 0.75 s de tiempo real para que lleguen
        # los últimos mensajes ROS.
        elapsed = (
            time.monotonic()
            - self.export_requested_at
        )

        if elapsed < 0.75:
            return

        if not self.rows:
            return

        try:
            output = self.export_results()

            self.get_logger().info(
                "Exportación automática completada: "
                f"{output}"
            )

        except Exception as exc:
            self.get_logger().error(
                "Falló la exportación automática: "
                f"{type(exc).__name__}: {exc}"
            )

        finally:
            self.export_pending = False

    # ================================================================
    # CALLBACKS DE REFERENCIAS
    # ================================================================

    def joint_reference_callback(
        self,
        msg: JointState,
    ) -> None:
        if (
            len(msg.position) != 6
            or len(msg.velocity) != 6
        ):
            return

        q_ref = np.asarray(
            msg.position,
            dtype=float,
        )

        qd_ref = np.asarray(
            msg.velocity,
            dtype=float,
        )

        if (
            np.all(np.isfinite(q_ref))
            and np.all(np.isfinite(qd_ref))
        ):
            self.q_ref = q_ref
            self.qd_ref = qd_ref

    def qdd_reference_callback(
        self,
        msg: Float64MultiArray,
    ) -> None:
        if len(msg.data) != 6:
            return

        value = np.asarray(
            msg.data,
            dtype=float,
        )

        if np.all(
            np.isfinite(value)
        ):
            self.qdd_ref = value

    # ================================================================
    # CALLBACKS DEL ESTADO REAL
    # ================================================================

    def joint_state_callback(
        self,
        msg: JointState,
    ) -> None:
        if (
            len(msg.position) != 6
            or len(msg.velocity) != 6
        ):
            return

        q = np.asarray(
            msg.position,
            dtype=float,
        )

        qd = np.asarray(
            msg.velocity,
            dtype=float,
        )

        if (
            not np.all(np.isfinite(q))
            or not np.all(np.isfinite(qd))
        ):
            return

        self.q = q
        self.qd = qd

        # Este es el torque realmente utilizado por el simulador
        # durante la integración que produjo este estado.
        if len(msg.effort) == 6:
            effort = np.asarray(
                msg.effort,
                dtype=float,
            )

            if np.all(
                np.isfinite(effort)
            ):
                self.torque = effort
            else:
                self.torque = (
                    self.latest_commanded_torque.copy()
                )
        else:
            self.torque = (
                self.latest_commanded_torque.copy()
            )

        self.pending_time = float(
            self.current_time
        )

        self.pending_state = True

        # Se esperan los resultados cinemáticos asociados
        # con este nuevo estado.
        self.fresh_tcp = False
        self.fresh_cartesian_error = False
        self.fresh_jacobian = False

    def qdd_callback(
        self,
        msg: Float64MultiArray,
    ) -> None:
        if len(msg.data) != 6:
            return

        value = np.asarray(
            msg.data,
            dtype=float,
        )

        if np.all(
            np.isfinite(value)
        ):
            self.qdd = value

    def torque_callback(
        self,
        msg: Float64MultiArray,
    ) -> None:
        if len(msg.data) != 6:
            return

        value = np.asarray(
            msg.data,
            dtype=float,
        )

        if np.all(
            np.isfinite(value)
        ):
            self.latest_commanded_torque = value

    # ================================================================
    # CALLBACKS CINEMÁTICOS
    # ================================================================

    def tcp_ref_callback(
        self,
        msg: PoseStamped,
    ) -> None:
        value = pose_position_array(
            msg
        )

        if np.all(
            np.isfinite(value)
        ):
            self.tcp_ref = value

    def tcp_callback(
        self,
        msg: PoseStamped,
    ) -> None:
        value = pose_position_array(
            msg
        )

        if np.all(
            np.isfinite(value)
        ):
            self.tcp = value
            self.fresh_tcp = True
            self._try_append_sample()

    def jacobian_callback(
        self,
        msg: Float64MultiArray,
    ) -> None:
        if len(msg.data) < 2:
            return

        condition = float(
            msg.data[0]
        )

        sigma_min = float(
            msg.data[1]
        )

        if (
            np.isfinite(condition)
            and np.isfinite(sigma_min)
        ):
            self.jacobian_condition = condition
            self.jacobian_sigma_min = sigma_min
            self.fresh_jacobian = True
            self._try_append_sample()

    def cartesian_error_callback(
        self,
        msg: Float64,
    ) -> None:
        value = float(
            msg.data
        )

        if np.isfinite(
            value
        ):
            self.cartesian_error = value
            self.fresh_cartesian_error = True
            self._try_append_sample()

    def ik_failures_callback(
        self,
        msg: Int32,
    ) -> None:
        self.ik_failures = int(
            msg.data
        )

    # ================================================================
    # REGISTRO SINCRONIZADO
    # ================================================================

    def _try_append_sample(
        self,
    ) -> None:
        if not self.pending_state:
            return

        if not (
            self.fresh_tcp
            and self.fresh_cartesian_error
            and self.fresh_jacobian
        ):
            return

        if (
            self.q is None
            or self.qd is None
            or self.q_ref is None
            or self.qd_ref is None
            or self.tcp is None
            or self.tcp_ref is None
        ):
            return

        # Evita muestras duplicadas al estar pausado
        # o al publicar nuevamente t=0.
        if (
            self.pending_time
            <= self.last_logged_time
            + 0.25 * self.dt
        ):
            self._clear_pending_sample()
            return

        joint_error_norm = float(
            np.linalg.norm(
                self.q_ref
                - self.q
            )
        )

        disturbance_active = int(
            self.experiment_id == 2
            and self.disturbance_armed
            and self.disturbance_start
            <= self.pending_time
            < self.disturbance_end
        )

        row: Dict[str, object] = {
            "time": float(
                self.pending_time
            ),
            "q_ref": self.q_ref.copy(),
            "q": self.q.copy(),
            "qd_ref": self.qd_ref.copy(),
            "qd": self.qd.copy(),
            "qdd_ref": self.qdd_ref.copy(),
            "qdd": self.qdd.copy(),
            "torque": self.torque.copy(),
            "tcp_ref": self.tcp_ref.copy(),
            "tcp": self.tcp.copy(),
            "joint_error_norm": (
                joint_error_norm
            ),
            "cartesian_error_norm": float(
                self.cartesian_error
            ),
            "jacobian_condition": float(
                self.jacobian_condition
            ),
            "jacobian_sigma_min": float(
                self.jacobian_sigma_min
            ),
            "disturbance_active": (
                disturbance_active
            ),
        }

        self.rows.append(
            row
        )

        self.last_logged_time = float(
            self.pending_time
        )

        self._clear_pending_sample()

    def _clear_pending_sample(
        self,
    ) -> None:
        self.pending_state = False
        self.fresh_tcp = False
        self.fresh_cartesian_error = False
        self.fresh_jacobian = False

    # ================================================================
    # SERVICIO DE EXPORTACIÓN
    # ================================================================

    def export_service_callback(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ):
        del request

        try:
            output = self.export_results()

            response.success = True
            response.message = (
                "Resultados guardados en "
                f"{output}"
            )

        except Exception as exc:
            response.success = False
            response.message = (
                "No se pudieron exportar "
                f"resultados: {exc}"
            )

        return response

    # ================================================================
    # CONVERSIÓN A ARRAYS
    # ================================================================

    def _arrays(
        self,
    ) -> Dict[str, np.ndarray]:
        if not self.rows:
            raise RuntimeError(
                "No existen muestras registradas"
            )

        arrays: Dict[str, np.ndarray] = {
            "time": np.asarray(
                [
                    row["time"]
                    for row in self.rows
                ],
                dtype=float,
            ),
            "q_ref": np.vstack(
                [
                    row["q_ref"]
                    for row in self.rows
                ]
            ),
            "q": np.vstack(
                [
                    row["q"]
                    for row in self.rows
                ]
            ),
            "qd_ref": np.vstack(
                [
                    row["qd_ref"]
                    for row in self.rows
                ]
            ),
            "qd": np.vstack(
                [
                    row["qd"]
                    for row in self.rows
                ]
            ),
            "qdd_ref": np.vstack(
                [
                    row["qdd_ref"]
                    for row in self.rows
                ]
            ),
            "qdd": np.vstack(
                [
                    row["qdd"]
                    for row in self.rows
                ]
            ),
            "torque": np.vstack(
                [
                    row["torque"]
                    for row in self.rows
                ]
            ),
            "tcp_ref": np.vstack(
                [
                    row["tcp_ref"]
                    for row in self.rows
                ]
            ),
            "tcp": np.vstack(
                [
                    row["tcp"]
                    for row in self.rows
                ]
            ),
            "joint_error": np.asarray(
                [
                    row[
                        "joint_error_norm"
                    ]
                    for row in self.rows
                ],
                dtype=float,
            ),
            "cartesian_error": np.asarray(
                [
                    row[
                        "cartesian_error_norm"
                    ]
                    for row in self.rows
                ],
                dtype=float,
            ),
            "condition": np.asarray(
                [
                    row[
                        "jacobian_condition"
                    ]
                    for row in self.rows
                ],
                dtype=float,
            ),
            "sigma_min": np.asarray(
                [
                    row[
                        "jacobian_sigma_min"
                    ]
                    for row in self.rows
                ],
                dtype=float,
            ),
            "disturbance": np.asarray(
                [
                    row[
                        "disturbance_active"
                    ]
                    for row in self.rows
                ],
                dtype=int,
            ),
        }

        return arrays

    # ================================================================
    # MÉTRICAS
    # ================================================================

    def _calculate_recovery_time(
        self,
        time_data: np.ndarray,
        error: np.ndarray,
    ) -> float:
        if self.experiment_id != 2:
            return float("nan")

        required_samples = max(
            1,
            int(
                round(
                    self.recovery_hold_time
                    / self.dt
                )
            ),
        )

        start_index = int(
            np.searchsorted(
                time_data,
                self.disturbance_end,
                side="left",
            )
        )

        final_index = (
            len(time_data)
            - required_samples
            + 1
        )

        for index in range(
            start_index,
            final_index,
        ):
            window = error[
                index:
                index + required_samples
            ]

            if np.all(
                window
                < self.recovery_threshold
            ):
                return max(
                    0.0,
                    float(
                        time_data[index]
                        - self.disturbance_end
                    ),
                )

        return float("nan")

    def _calculate_metrics(
        self,
        arrays: Dict[str, np.ndarray],
    ) -> Dict[str, object]:
        joint_difference = (
            arrays["q_ref"]
            - arrays["q"]
        )

        cart_difference = (
            arrays["tcp_ref"]
            - arrays["tcp"]
        )

        joint_norm = np.linalg.norm(
            joint_difference,
            axis=1,
        )

        cart_norm = np.linalg.norm(
            cart_difference,
            axis=1,
        )

        absolute_torque = np.abs(
            arrays["torque"]
        )

        flat_index = int(
            np.argmax(
                absolute_torque
            )
        )

        _, joint_index = np.unravel_index(
            flat_index,
            absolute_torque.shape,
        )

        finite_condition_mask = np.isfinite(
            arrays["condition"]
        )

        finite_condition = arrays[
            "condition"
        ][finite_condition_mask]

        finite_sigma = arrays[
            "sigma_min"
        ][
            np.isfinite(
                arrays["sigma_min"]
            )
        ]

        if finite_condition.size:
            finite_indices = np.flatnonzero(
                finite_condition_mask
            )

            worst_local_index = int(
                np.argmax(
                    finite_condition
                )
            )

            worst_index = int(
                finite_indices[
                    worst_local_index
                ]
            )

            worst_condition_time = float(
                arrays["time"][
                    worst_index
                ]
            )

        else:
            worst_condition_time = float(
                "nan"
            )

        nominal_joint_increment = float(
            "nan"
        )

        nominal_cart_increment = float(
            "nan"
        )

        if self.experiment_id == 2:
            nominal_path = (
                self.results_root
                / "Experimento_1"
                / "csv"
                / "datos_experimento_1.csv"
            )

            if nominal_path.exists():
                nominal_joint_max = 0.0
                nominal_cart_max = 0.0

                with nominal_path.open(
                    "r",
                    newline="",
                    encoding="utf-8",
                ) as file:
                    for row in csv.DictReader(
                        file
                    ):
                        nominal_joint_max = max(
                            nominal_joint_max,
                            float(
                                row[
                                    "joint_error_norm"
                                ]
                            ),
                        )

                        nominal_cart_max = max(
                            nominal_cart_max,
                            float(
                                row[
                                    "cartesian_error_norm"
                                ]
                            ),
                        )

                nominal_joint_increment = float(
                    np.max(
                        joint_norm
                    )
                    - nominal_joint_max
                )

                nominal_cart_increment = float(
                    np.max(
                        cart_norm
                    )
                    - nominal_cart_max
                )

        metrics: Dict[str, object] = {
            "experimento": (
                self.experiment_id
            ),
            "muestras": int(
                len(
                    arrays["time"]
                )
            ),
            "rmse_articular_total_rad": float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            joint_difference**2,
                            axis=1,
                        )
                    )
                )
            ),
            "error_articular_maximo_rad": float(
                np.max(
                    joint_norm
                )
            ),
            "rmse_cartesiano_m": float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            cart_difference**2,
                            axis=1,
                        )
                    )
                )
            ),
            "error_cartesiano_maximo_m": float(
                np.max(
                    cart_norm
                )
            ),
            "torque_maximo_absoluto_nm": float(
                np.max(
                    absolute_torque
                )
            ),
            "articulacion_mayor_torque": int(
                joint_index
                + 1
            ),
            "condicion_maxima_jacobiano": float(
                np.max(
                    finite_condition
                )
                if finite_condition.size
                else float("nan")
            ),
            "menor_sigma_min_jacobiano": float(
                np.min(
                    finite_sigma
                )
                if finite_sigma.size
                else float("nan")
            ),
            "instante_peor_condicionamiento_s": (
                worst_condition_time
            ),
            "tiempo_recuperacion_s": (
                self._calculate_recovery_time(
                    arrays["time"],
                    joint_norm,
                )
            ),
            "incremento_error_articular_vs_nominal_rad": (
                nominal_joint_increment
            ),
            "incremento_error_cartesiano_vs_nominal_m": (
                nominal_cart_increment
            ),
            "fallos_cinematica_inversa": int(
                self.ik_failures
            ),
        }

        return metrics

    # ================================================================
    # ESCRITURA DE ARCHIVOS
    # ================================================================

    def _write_data_csv(
        self,
        arrays: Dict[str, np.ndarray],
        path: Path,
    ) -> None:
        headers = [
            "time",
            "experiment_id",
        ]

        for prefix in (
            "q_ref",
            "q",
            "qd_ref",
            "qd",
            "qdd_ref",
            "qdd",
            "tau",
        ):
            headers.extend(
                [
                    f"{prefix}_{index}"
                    for index in range(
                        1,
                        7,
                    )
                ]
            )

        headers.extend(
            [
                "tcp_ref_x",
                "tcp_ref_y",
                "tcp_ref_z",
                "tcp_x",
                "tcp_y",
                "tcp_z",
                "joint_error_norm",
                "cartesian_error_norm",
                "jacobian_condition",
                "jacobian_sigma_min",
                "disturbance_active",
            ]
        )

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(
                file
            )

            writer.writerow(
                headers
            )

            for index, time_value in enumerate(
                arrays["time"]
            ):
                row = [
                    float(
                        time_value
                    ),
                    self.experiment_id,
                ]

                row.extend(
                    arrays["q_ref"][
                        index
                    ].tolist()
                )

                row.extend(
                    arrays["q"][
                        index
                    ].tolist()
                )

                row.extend(
                    arrays["qd_ref"][
                        index
                    ].tolist()
                )

                row.extend(
                    arrays["qd"][
                        index
                    ].tolist()
                )

                row.extend(
                    arrays["qdd_ref"][
                        index
                    ].tolist()
                )

                row.extend(
                    arrays["qdd"][
                        index
                    ].tolist()
                )

                row.extend(
                    arrays["torque"][
                        index
                    ].tolist()
                )

                row.extend(
                    arrays["tcp_ref"][
                        index
                    ].tolist()
                )

                row.extend(
                    arrays["tcp"][
                        index
                    ].tolist()
                )

                row.extend(
                    [
                        float(
                            arrays[
                                "joint_error"
                            ][index]
                        ),
                        float(
                            arrays[
                                "cartesian_error"
                            ][index]
                        ),
                        float(
                            arrays[
                                "condition"
                            ][index]
                        ),
                        float(
                            arrays[
                                "sigma_min"
                            ][index]
                        ),
                        int(
                            arrays[
                                "disturbance"
                            ][index]
                        ),
                    ]
                )

                writer.writerow(
                    row
                )

    def _write_metrics(
        self,
        metrics: Dict[str, object],
        csv_path: Path,
        json_path: Path,
    ) -> None:
        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(
                file
            )

            writer.writerow(
                [
                    "metrica",
                    "valor",
                ]
            )

            for key, value in metrics.items():
                writer.writerow(
                    [
                        key,
                        value,
                    ]
                )

        with json_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metrics,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=True,
            )

    def _update_consolidated_metrics(
        self,
        metrics: Dict[str, object],
    ) -> None:
        path = (
            self.results_root
            / "metricas_consolidadas.csv"
        )

        fieldnames = list(
            metrics.keys()
        )

        existing: List[
            Dict[str, str]
        ] = []

        if path.exists():
            with path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as file:
                existing = list(
                    csv.DictReader(
                        file
                    )
                )

        existing = [
            row
            for row in existing
            if int(
                float(
                    row.get(
                        "experimento",
                        -1,
                    )
                )
            )
            != self.experiment_id
        ]

        existing.append(
            {
                key: str(value)
                for key, value
                in metrics.items()
            }
        )

        existing.sort(
            key=lambda item: int(
                float(
                    item[
                        "experimento"
                    ]
                )
            )
        )

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(
                existing
            )

    # ================================================================
    # FIGURAS
    # ================================================================

    def _save_figure(
        self,
        figure,
        path: Path,
    ) -> None:
        figure.tight_layout()

        figure.savefig(
            path,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(
            figure
        )

    def _generate_individual_figures(
        self,
        arrays: Dict[str, np.ndarray],
        folder: Path,
    ) -> None:
        time_data = arrays[
            "time"
        ]

        # ------------------------------------------------------------
        # 1. Posiciones articulares
        # ------------------------------------------------------------

        fig, axes = plt.subplots(
            3,
            2,
            figsize=(11, 10),
            sharex=True,
        )

        for joint, axis in enumerate(
            axes.flat
        ):
            axis.plot(
                time_data,
                arrays["q_ref"][
                    :,
                    joint,
                ],
                "--",
                label="Deseada",
            )

            axis.plot(
                time_data,
                arrays["q"][
                    :,
                    joint,
                ],
                label="Real",
            )

            axis.set_ylabel(
                f"q{joint + 1} [rad]"
            )

            axis.grid(
                True
            )

            axis.legend()

        axes[-1, 0].set_xlabel(
            "Tiempo [s]"
        )

        axes[-1, 1].set_xlabel(
            "Tiempo [s]"
        )

        fig.suptitle(
            f"Experimento {self.experiment_id}: "
            "posiciones articulares"
        )

        self._save_figure(
            fig,
            folder
            / "01_posiciones_articulares.png",
        )

        # ------------------------------------------------------------
        # 2. Velocidades articulares
        # ------------------------------------------------------------

        fig, axes = plt.subplots(
            3,
            2,
            figsize=(11, 10),
            sharex=True,
        )

        for joint, axis in enumerate(
            axes.flat
        ):
            axis.plot(
                time_data,
                arrays["qd_ref"][
                    :,
                    joint,
                ],
                "--",
                label="Deseada",
            )

            axis.plot(
                time_data,
                arrays["qd"][
                    :,
                    joint,
                ],
                label="Real",
            )

            axis.set_ylabel(
                f"dq{joint + 1} [rad/s]"
            )

            axis.grid(
                True
            )

            axis.legend()

        axes[-1, 0].set_xlabel(
            "Tiempo [s]"
        )

        axes[-1, 1].set_xlabel(
            "Tiempo [s]"
        )

        fig.suptitle(
            f"Experimento {self.experiment_id}: "
            "velocidades articulares"
        )

        self._save_figure(
            fig,
            folder
            / "02_velocidades_articulares.png",
        )

        # ------------------------------------------------------------
        # 3. Torques
        # ------------------------------------------------------------

        fig, axes = plt.subplots(
            3,
            2,
            figsize=(11, 10),
            sharex=True,
        )

        for joint, axis in enumerate(
            axes.flat
        ):
            axis.plot(
                time_data,
                arrays["torque"][
                    :,
                    joint,
                ],
                label=f"tau{joint + 1}",
            )

            axis.axhline(
                self.torque_limits[
                    joint
                ],
                linestyle="--",
                label="Límite",
            )

            axis.axhline(
                -self.torque_limits[
                    joint
                ],
                linestyle="--",
            )

            axis.set_ylabel(
                "Torque [N m]"
            )

            axis.grid(
                True
            )

            axis.legend()

        axes[-1, 0].set_xlabel(
            "Tiempo [s]"
        )

        axes[-1, 1].set_xlabel(
            "Tiempo [s]"
        )

        fig.suptitle(
            f"Experimento {self.experiment_id}: "
            "torques articulares"
        )

        self._save_figure(
            fig,
            folder
            / "03_torques.png",
        )

        # ------------------------------------------------------------
        # 4. Error articular
        # ------------------------------------------------------------

        fig, axis = plt.subplots(
            figsize=(9, 5)
        )

        axis.plot(
            time_data,
            arrays[
                "joint_error"
            ],
        )

        axis.set_title(
            f"Experimento {self.experiment_id}: "
            "norma del error articular"
        )

        axis.set_xlabel(
            "Tiempo [s]"
        )

        axis.set_ylabel(
            "||q_ref - q||2 [rad]"
        )

        axis.grid(
            True
        )

        self._save_figure(
            fig,
            folder
            / "04_error_articular.png",
        )

        # ------------------------------------------------------------
        # 5. Trayectoria TCP 3D
        # ------------------------------------------------------------

        fig = plt.figure(
            figsize=(8, 7)
        )

        axis = fig.add_subplot(
            111,
            projection="3d",
        )

        axis.plot(
            arrays["tcp_ref"][
                :,
                0,
            ],
            arrays["tcp_ref"][
                :,
                1,
            ],
            arrays["tcp_ref"][
                :,
                2,
            ],
            "--",
            label="Deseada",
        )

        axis.plot(
            arrays["tcp"][
                :,
                0,
            ],
            arrays["tcp"][
                :,
                1,
            ],
            arrays["tcp"][
                :,
                2,
            ],
            label="Real",
        )

        axis.set_title(
            f"Experimento {self.experiment_id}: "
            "trayectoria TCP"
        )

        axis.set_xlabel(
            "X [m]"
        )

        axis.set_ylabel(
            "Y [m]"
        )

        axis.set_zlabel(
            "Z [m]"
        )

        axis.legend()

        self._save_figure(
            fig,
            folder
            / "05_trayectoria_tcp_3d.png",
        )

        # Proyección X-Y del experimento 3.
        if self.experiment_id == 3:
            fig, axis = plt.subplots(
                figsize=(7, 7)
            )

            axis.plot(
                arrays["tcp_ref"][
                    :,
                    0,
                ],
                arrays["tcp_ref"][
                    :,
                    1,
                ],
                "--",
                label="Deseada",
            )

            axis.plot(
                arrays["tcp"][
                    :,
                    0,
                ],
                arrays["tcp"][
                    :,
                    1,
                ],
                label="Real",
            )

            axis.set_title(
                "Experimento 3: "
                "proyección X-Y del círculo"
            )

            axis.set_xlabel(
                "X [m]"
            )

            axis.set_ylabel(
                "Y [m]"
            )

            axis.axis(
                "equal"
            )

            axis.grid(
                True
            )

            axis.legend()

            self._save_figure(
                fig,
                folder
                / "05b_proyeccion_xy_circulo.png",
            )

        # ------------------------------------------------------------
        # 6. Error cartesiano
        # ------------------------------------------------------------

        fig, axis = plt.subplots(
            figsize=(9, 5)
        )

        axis.plot(
            time_data,
            arrays[
                "cartesian_error"
            ],
        )

        axis.set_title(
            f"Experimento {self.experiment_id}: "
            "error cartesiano"
        )

        axis.set_xlabel(
            "Tiempo [s]"
        )

        axis.set_ylabel(
            "||p_ref - p||2 [m]"
        )

        axis.grid(
            True
        )

        self._save_figure(
            fig,
            folder
            / "06_error_cartesiano.png",
        )

        # ------------------------------------------------------------
        # 7. Jacobiano
        # ------------------------------------------------------------

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(9, 7),
            sharex=True,
        )

        axes[0].plot(
            time_data,
            arrays[
                "condition"
            ],
        )

        axes[0].set_ylabel(
            "Condición kappa(J)"
        )

        axes[0].grid(
            True
        )

        axes[1].plot(
            time_data,
            arrays[
                "sigma_min"
            ],
        )

        axes[1].set_xlabel(
            "Tiempo [s]"
        )

        axes[1].set_ylabel(
            "sigma min(J)"
        )

        axes[1].grid(
            True
        )

        fig.suptitle(
            f"Experimento {self.experiment_id}: "
            "métricas del Jacobiano"
        )

        self._save_figure(
            fig,
            folder
            / "07_jacobiano.png",
        )

        # ------------------------------------------------------------
        # 8. Comparación nominal contra perturbado
        # ------------------------------------------------------------

        if self.experiment_id == 2:
            self._generate_nominal_comparison(
                arrays,
                folder,
            )

    def _generate_nominal_comparison(
        self,
        arrays: Dict[str, np.ndarray],
        folder: Path,
    ) -> None:
        nominal_path = (
            self.results_root
            / "Experimento_1"
            / "csv"
            / "datos_experimento_1.csv"
        )

        if not nominal_path.exists():
            self.get_logger().warning(
                "No se creó la comparación nominal: "
                "ejecute primero el experimento 1"
            )
            return

        nominal_time = []
        nominal_error = []

        with nominal_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            for row in csv.DictReader(
                file
            ):
                nominal_time.append(
                    float(
                        row["time"]
                    )
                )

                nominal_error.append(
                    float(
                        row[
                            "joint_error_norm"
                        ]
                    )
                )

        fig, axis = plt.subplots(
            figsize=(9, 5)
        )

        axis.plot(
            nominal_time,
            nominal_error,
            label="Experimento 1 nominal",
        )

        axis.plot(
            arrays["time"],
            arrays["joint_error"],
            label="Experimento 2 perturbado",
        )

        axis.axvspan(
            self.disturbance_start,
            self.disturbance_end,
            alpha=0.2,
            label="Perturbación",
        )

        axis.set_title(
            "Comparación del error nominal "
            "y perturbado"
        )

        axis.set_xlabel(
            "Tiempo [s]"
        )

        axis.set_ylabel(
            "||q_ref - q||2 [rad]"
        )

        axis.grid(
            True
        )

        axis.legend()

        self._save_figure(
            fig,
            folder
            / "08_comparacion_nominal_perturbado.png",
        )

    # ================================================================
    # VENTANA RESUMEN
    # ================================================================

    def _create_summary_window(
        self,
        arrays: Dict[str, np.ndarray],
        metrics: Dict[str, object],
        path: Path,
    ) -> None:
        time_data = arrays[
            "time"
        ]

        if self.summary_figure is not None:
            plt.close(
                self.summary_figure
            )

        fig = plt.figure(
            figsize=(15, 11)
        )

        fig.suptitle(
            "PUMA 560 - Resumen del "
            f"Experimento {self.experiment_id}"
        )

        ax1 = fig.add_subplot(
            4,
            2,
            1,
        )

        ax1.plot(
            time_data,
            arrays["q_ref"],
        )

        ax1.plot(
            time_data,
            arrays["q"],
            linestyle="--",
        )

        ax1.set_title(
            "Posiciones: deseadas y reales"
        )

        ax1.set_ylabel(
            "rad"
        )

        ax1.grid(
            True
        )

        ax2 = fig.add_subplot(
            4,
            2,
            2,
        )

        ax2.plot(
            time_data,
            arrays["qd_ref"],
        )

        ax2.plot(
            time_data,
            arrays["qd"],
            linestyle="--",
        )

        ax2.set_title(
            "Velocidades: deseadas y reales"
        )

        ax2.set_ylabel(
            "rad/s"
        )

        ax2.grid(
            True
        )

        ax3 = fig.add_subplot(
            4,
            2,
            3,
        )

        ax3.plot(
            time_data,
            arrays["torque"],
        )

        ax3.set_title(
            "Torques"
        )

        ax3.set_ylabel(
            "N m"
        )

        ax3.grid(
            True
        )

        ax4 = fig.add_subplot(
            4,
            2,
            4,
        )

        ax4.plot(
            time_data,
            arrays["joint_error"],
        )

        ax4.set_title(
            "Norma del error articular"
        )

        ax4.set_ylabel(
            "rad"
        )

        ax4.grid(
            True
        )

        ax5 = fig.add_subplot(
            4,
            2,
            5,
            projection="3d",
        )

        ax5.plot(
            arrays["tcp_ref"][
                :,
                0,
            ],
            arrays["tcp_ref"][
                :,
                1,
            ],
            arrays["tcp_ref"][
                :,
                2,
            ],
            "--",
            label="Deseada",
        )

        ax5.plot(
            arrays["tcp"][
                :,
                0,
            ],
            arrays["tcp"][
                :,
                1,
            ],
            arrays["tcp"][
                :,
                2,
            ],
            label="Real",
        )

        ax5.set_title(
            "Trayectoria TCP"
        )

        ax5.set_xlabel(
            "X"
        )

        ax5.set_ylabel(
            "Y"
        )

        ax5.set_zlabel(
            "Z"
        )

        ax5.legend()

        ax6 = fig.add_subplot(
            4,
            2,
            6,
        )

        ax6.plot(
            time_data,
            arrays["cartesian_error"],
        )

        ax6.set_title(
            "Error cartesiano"
        )

        ax6.set_ylabel(
            "m"
        )

        ax6.grid(
            True
        )

        ax7 = fig.add_subplot(
            4,
            2,
            7,
        )

        ax7.plot(
            time_data,
            arrays["condition"],
            label="kappa(J)",
        )

        ax7.plot(
            time_data,
            arrays["sigma_min"],
            label="sigma min(J)",
        )

        ax7.set_title(
            "Jacobiano"
        )

        ax7.set_xlabel(
            "Tiempo [s]"
        )

        ax7.grid(
            True
        )

        ax7.legend()

        ax8 = fig.add_subplot(
            4,
            2,
            8,
        )

        ax8.axis(
            "off"
        )

        metric_text = "\n".join(
            [
                "RMSE articular: "
                f"{metrics['rmse_articular_total_rad']:.6f} rad",

                "Error articular máx.: "
                f"{metrics['error_articular_maximo_rad']:.6f} rad",

                "RMSE cartesiano: "
                f"{metrics['rmse_cartesiano_m']:.6f} m",

                "Torque máximo: "
                f"{metrics['torque_maximo_absoluto_nm']:.3f} N m",

                "Articulación mayor torque: "
                f"q{metrics['articulacion_mayor_torque']}",

                "Condición máxima: "
                f"{metrics['condicion_maxima_jacobiano']:.3e}",

                "Peor condicionamiento: "
                f"t={metrics['instante_peor_condicionamiento_s']:.3f} s",

                "Fallos IK: "
                f"{metrics['fallos_cinematica_inversa']}",
            ]
        )

        ax8.text(
            0.02,
            0.95,
            metric_text,
            va="top",
            fontsize=11,
        )

        ax8.set_title(
            "Métricas principales"
        )

        fig.tight_layout(
            rect=[
                0.0,
                0.0,
                1.0,
                0.96,
            ]
        )

        fig.savefig(
            path,
            dpi=170,
            bbox_inches="tight",
        )

        self.summary_figure = fig

        if (
            self.show_summary
            and os.environ.get(
                "DISPLAY"
            )
        ):
            plt.show(
                block=False
            )

            plt.pause(
                0.1
            )

        else:
            plt.close(
                fig
            )

            self.summary_figure = None

    # ================================================================
    # EXPORTACIÓN FINAL
    # ================================================================

    def export_results(
        self,
    ) -> Path:
        arrays = self._arrays()

        metrics = self._calculate_metrics(
            arrays
        )

        base = (
            self.results_root
            / self._experiment_name()
        )

        csv_folder = (
            base
            / "csv"
        )

        figure_folder = (
            base
            / "figuras"
        )

        metrics_folder = (
            base
            / "metricas"
        )

        self._prepare_directories()

        data_path = (
            csv_folder
            / (
                "datos_experimento_"
                f"{self.experiment_id}.csv"
            )
        )

        metrics_csv = (
            metrics_folder
            / (
                "metricas_experimento_"
                f"{self.experiment_id}.csv"
            )
        )

        metrics_json = (
            metrics_folder
            / (
                "metricas_experimento_"
                f"{self.experiment_id}.json"
            )
        )

        summary_path = (
            figure_folder
            / (
                "00_resumen_experimento_"
                f"{self.experiment_id}.png"
            )
        )

        self._write_data_csv(
            arrays,
            data_path,
        )

        self._write_metrics(
            metrics,
            metrics_csv,
            metrics_json,
        )

        self._update_consolidated_metrics(
            metrics
        )

        self._generate_individual_figures(
            arrays,
            figure_folder,
        )

        self._create_summary_window(
            arrays,
            metrics,
            summary_path,
        )

        self.exported = True
        self.export_pending = False

        return base


def main(
    args=None,
) -> None:
    rclpy.init(
        args=args
    )

    node = DataLogger()

    try:
        rclpy.spin(
            node
        )

    except KeyboardInterrupt:
        pass

    finally:
        if node.summary_figure is not None:
            plt.close(
                node.summary_figure
            )

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
