"""Administrador de experimentos y servicios obligatorios."""

from __future__ import annotations

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String
from std_srvs.srv import SetBool, Trigger


class ExperimentManager(Node):
    """Coordina inicio, pausa, reinicio y perturbación."""

    def __init__(self) -> None:
        super().__init__("experiment_manager")

        self.declare_parameter("experiment_id", 1)
        self.declare_parameter(
            "experiment_duration",
            12.0,
        )
        self.declare_parameter(
            "state_publish_frequency",
            10.0,
        )
        self.declare_parameter(
            "disturbance_enabled",
            False,
        )

        self.experiment_id = int(
            self.get_parameter(
                "experiment_id"
            ).value
        )

        self.duration = float(
            self.get_parameter(
                "experiment_duration"
            ).value
        )

        state_frequency = float(
            self.get_parameter(
                "state_publish_frequency"
            ).value
        )

        self.time_value = 0.0
        self.state = "IDLE"
        self.enabled = False

        self.disturbance_enabled = bool(
            self.get_parameter(
                "disturbance_enabled"
            ).value
        )

        self.command_pub = self.create_publisher(
            String,
            "experiment_command",
            20,
        )

        self.state_pub = self.create_publisher(
            String,
            "experiment_state",
            20,
        )

        self.create_subscription(
            Float64,
            "simulation_time",
            self.time_callback,
            10,
        )

        self.create_service(
            SetBool,
            "enable_simulation",
            self.enable_callback,
        )

        self.create_service(
            Trigger,
            "reset_simulation",
            self.reset_callback,
        )

        self.create_service(
            SetBool,
            "apply_disturbance",
            self.disturbance_callback,
        )

        self.timer = self.create_timer(
            1.0 / state_frequency,
            self.publish_state,
        )

        self.get_logger().info(
            f"Administrador listo para el "
            f"experimento {self.experiment_id}"
        )

    def publish_command(
        self,
        command: str,
        value=None,
    ) -> None:
        payload = {
            "command": command,
            "experiment_id": self.experiment_id,
            "time": self.time_value,
        }

        if value is not None:
            payload["value"] = value

        message = String()
        message.data = json.dumps(
            payload,
            separators=(",", ":"),
        )

        self.command_pub.publish(
            message
        )

    def publish_state(self) -> None:
        payload = {
            "experiment_id": self.experiment_id,
            "state": self.state,
            "time": round(
                self.time_value,
                6,
            ),
            "enabled": self.enabled,
            "disturbance_enabled": (
                self.disturbance_enabled
            ),
        }

        message = String()
        message.data = json.dumps(
            payload,
            separators=(",", ":"),
        )

        self.state_pub.publish(
            message
        )

    def time_callback(
        self,
        msg: Float64,
    ) -> None:
        self.time_value = float(
            msg.data
        )

        if (
            self.time_value >= self.duration
            and self.state == "RUNNING"
        ):
            self.enabled = False
            self.state = "FINISHED"

            # Detiene controlador, monitor y simulador.
            self.publish_command(
                "enable",
                False,
            )

            self.publish_state()

            self.get_logger().info(
                f"Experimento {self.experiment_id} "
                f"finalizado en "
                f"{self.time_value:.2f} s"
            )

    def enable_callback(
        self,
        request: SetBool.Request,
        response: SetBool.Response,
    ):
        if request.data:
            if self.time_value >= self.duration:
                response.success = False
                response.message = (
                    "El experimento ya terminó. "
                    "Use reset_simulation antes "
                    "de reiniciar."
                )
                return response

            self.enabled = True
            self.state = "RUNNING"

            self.publish_command(
                "enable",
                True,
            )

            response.success = True
            response.message = (
                f"Experimento "
                f"{self.experiment_id} iniciado"
            )

        else:
            self.enabled = False
            self.state = "PAUSED"

            self.publish_command(
                "enable",
                False,
            )

            response.success = True
            response.message = (
                "Simulación pausada y "
                "estado dinámico congelado"
            )

        self.publish_state()
        return response

    def reset_callback(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ):
        del request

        self.time_value = 0.0
        self.enabled = False
        self.disturbance_enabled = False
        self.state = "IDLE"

        self.publish_command(
            "reset"
        )

        self.publish_command(
            "disturbance",
            False,
        )

        self.publish_state()

        response.success = True
        response.message = (
            "Tiempo, estados, historial "
            "y métricas reiniciados"
        )

        return response

    def disturbance_callback(
        self,
        request: SetBool.Request,
        response: SetBool.Response,
    ):
        if (
            self.experiment_id != 2
            and request.data
        ):
            response.success = False
            response.message = (
                "La perturbación externa solo "
                "corresponde al experimento 2"
            )
            return response

        self.disturbance_enabled = bool(
            request.data
        )

        self.publish_command(
            "disturbance",
            self.disturbance_enabled,
        )

        self.publish_state()

        response.success = True

        if self.disturbance_enabled:
            response.message = (
                "Perturbación armada para "
                "t entre 5.0 y 6.0 s"
            )
        else:
            response.message = (
                "Perturbación desactivada"
            )

        return response


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ExperimentManager()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
