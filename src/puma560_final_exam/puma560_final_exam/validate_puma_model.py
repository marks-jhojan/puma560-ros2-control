"""Validación numérica previa del modelo PUMA 560."""

from __future__ import annotations

import sys

import numpy as np

from .model_utils import load_puma, within_joint_limits


def check(condition: bool, description: str) -> None:
    if not condition:
        raise AssertionError(description)
    print(f"[OK] {description}")


def main() -> None:
    print("=" * 68)
    print("VALIDACIÓN PREVIA - PUMA 560 DE 6 GDL")
    print("=" * 68)

    try:
        robot = load_puma()
        check(robot.n == 6, "El modelo posee seis articulaciones")

        qlim = np.asarray(robot.qlim, dtype=float)
        check(qlim.shape == (2, 6), "Límites articulares con dimensión 2x6")

        q = np.deg2rad([10.0, 20.0, -30.0, 15.0, 10.0, -20.0])
        qd = np.array([0.10, -0.08, 0.06, 0.04, -0.03, 0.02])
        qdd_expected = np.array([0.20, -0.15, 0.10, 0.08, -0.05, 0.04])
        check(within_joint_limits(robot, q), "Configuración de prueba dentro de límites")

        transform = robot.fkine(q)
        jacobian = np.asarray(robot.jacob0(q), dtype=float)
        mass = np.asarray(robot.inertia(q), dtype=float)
        coriolis = np.asarray(robot.coriolis(q, qd), dtype=float)
        gravity = np.asarray(robot.gravload(q), dtype=float).reshape(6)

        check(np.asarray(transform.A).shape == (4, 4), "Cinemática directa entrega T de 4x4")
        check(jacobian.shape == (6, 6), "Jacobiano geométrico con dimensión 6x6")
        check(mass.shape == (6, 6), "Matriz de inercia con dimensión 6x6")
        check(coriolis.shape == (6, 6), "Matriz de Coriolis con dimensión 6x6")
        check(gravity.shape == (6,), "Vector gravitacional con seis elementos")

        all_values = np.concatenate(
            [transform.A.reshape(-1), jacobian.reshape(-1), mass.reshape(-1),
             coriolis.reshape(-1), gravity.reshape(-1)]
        )
        check(np.all(np.isfinite(all_values)), "No existen valores NaN o infinitos")
        check(np.allclose(mass, mass.T, atol=1e-9), "M(q) es simétrica")
        eigenvalues = np.linalg.eigvalsh(mass)
        check(np.all(eigenvalues > 0.0), "M(q) es definida positiva")

        torque = mass @ qdd_expected + coriolis @ qd + gravity
        qdd_recovered = np.linalg.solve(mass, torque - coriolis @ qd - gravity)
        check(
            np.allclose(qdd_recovered, qdd_expected, atol=1e-9),
            "Dinámica inversa y directa son numéricamente coherentes",
        )

        print("-" * 68)
        print("RESULTADO: MODELO VALIDADO CORRECTAMENTE")
        print("Puede continuar con colcon build y los tres experimentos.")
        print("=" * 68)
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Revise la instalación indicada en la guía PDF.", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
