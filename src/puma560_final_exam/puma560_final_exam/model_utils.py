"""Funciones compartidas para el examen final del PUMA 560.

Este módulo centraliza utilidades sencillas. El modelo físico no se programa
manualmente: se carga desde Robotics Toolbox for Python.
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np


JOINT_NAMES = [f"joint{i}" for i in range(1, 7)]
BASE_FRAME = "puma560_base"


def _apply_scipy_compatibility_patch() -> None:
    """Compatibilidad para Robotics Toolbox 1.0.3 con SciPy reciente.

    Algunas instalaciones antiguas de Robotics Toolbox importan ``randn``
    desde SciPy. En versiones recientes esa función ya no está en el espacio
    principal de SciPy. Se crea un alias seguro antes de importar el toolbox.
    """

    try:
        import scipy  # type: ignore

        if not hasattr(scipy, "randn"):
            scipy.randn = np.random.randn  # type: ignore[attr-defined]
    except Exception:
        # Si SciPy no está instalado, el error real aparecerá al cargar RTB.
        pass


def load_puma():
    """Cargar el modelo DH oficial del PUMA 560 incluido en RTB."""

    _apply_scipy_compatibility_patch()
    from roboticstoolbox.models.DH import Puma560  # type: ignore

    return Puma560()


def as_vector(values: Iterable[float], size: int = 6) -> np.ndarray:
    """Convertir datos a vector NumPy y validar su dimensión."""

    vector = np.asarray(list(values), dtype=float).reshape(-1)
    if vector.size != size:
        raise ValueError(f"Se esperaban {size} elementos y llegaron {vector.size}")
    return vector


def within_joint_limits(robot, q: np.ndarray, tolerance: float = 1e-9) -> bool:
    """Comprobar que una configuración respeta los límites del robot."""

    q = np.asarray(q, dtype=float).reshape(6)
    qlim = np.asarray(robot.qlim, dtype=float)
    return bool(
        np.all(q >= qlim[0, :] - tolerance)
        and np.all(q <= qlim[1, :] + tolerance)
    )


def clamp_joint_state(robot, q: np.ndarray, qd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Limitar posiciones y detener velocidades que empujan fuera del rango."""

    q = np.asarray(q, dtype=float).copy().reshape(6)
    qd = np.asarray(qd, dtype=float).copy().reshape(6)
    qlim = np.asarray(robot.qlim, dtype=float)

    for i in range(6):
        lower = qlim[0, i]
        upper = qlim[1, i]
        if q[i] < lower:
            q[i] = lower
            if qd[i] < 0.0:
                qd[i] = 0.0
        elif q[i] > upper:
            q[i] = upper
            if qd[i] > 0.0:
                qd[i] = 0.0

    return q, qd


def quintic_blend(t: float, duration: float) -> Tuple[float, float, float]:
    """Mezcla quíntica s, ds/dt y d2s/dt2 entre 0 y 1."""

    if duration <= 0.0:
        raise ValueError("La duración debe ser positiva")

    if t <= 0.0:
        return 0.0, 0.0, 0.0
    if t >= duration:
        return 1.0, 0.0, 0.0

    u = t / duration
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    sd = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / duration
    sdd = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (duration**2)
    return s, sd, sdd


def rotation_matrix_to_quaternion(rotation: np.ndarray) -> Tuple[float, float, float, float]:
    """Convertir una matriz 3x3 a cuaternión ROS (x, y, z, w)."""

    r = np.asarray(rotation, dtype=float).reshape(3, 3)
    trace = float(np.trace(r))

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return x / norm, y / norm, z / norm, w / norm


def transform_to_pose_stamped(node, transform, frame_id: str = BASE_FRAME):
    """Crear ``PoseStamped`` a partir de una transformación SE3 o matriz 4x4."""

    from geometry_msgs.msg import PoseStamped

    matrix = np.asarray(transform.A if hasattr(transform, "A") else transform, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError(f"La transformación debe ser 4x4 y llegó {matrix.shape}")

    msg = PoseStamped()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(matrix[0, 3])
    msg.pose.position.y = float(matrix[1, 3])
    msg.pose.position.z = float(matrix[2, 3])
    x, y, z, w = rotation_matrix_to_quaternion(matrix[:3, :3])
    msg.pose.orientation.x = x
    msg.pose.orientation.y = y
    msg.pose.orientation.z = z
    msg.pose.orientation.w = w
    return msg


def pose_position_array(pose_stamped) -> np.ndarray:
    """Extraer XYZ de un ``PoseStamped``."""

    return np.array(
        [
            pose_stamped.pose.position.x,
            pose_stamped.pose.position.y,
            pose_stamped.pose.position.z,
        ],
        dtype=float,
    )
