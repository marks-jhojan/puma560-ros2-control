#!/usr/bin/env bash
set -u

echo "=== Verificación del entorno PUMA 560 ==="
echo "Sistema: $(lsb_release -ds 2>/dev/null || uname -a)"
echo "Python: $(python3 --version 2>&1)"

echo
echo "ROS 2:"
if command -v ros2 >/dev/null 2>&1; then
  ros2 --help >/dev/null 2>&1 && echo "[OK] comando ros2 disponible"
else
  echo "[ERROR] ros2 no está disponible. Ejecute: source /opt/ros/galactic/setup.bash"
fi

echo
echo "Robotics Toolbox:"
python3 - <<'PY'
import sys
import numpy as np
try:
    import scipy
    if not hasattr(scipy, "randn"):
        scipy.randn = np.random.randn
    from roboticstoolbox.models.DH import Puma560
    robot = Puma560()
    print("[OK] PUMA 560 cargado")
    print("GDL:", robot.n)
    print("Límites:", robot.qlim.shape)
except Exception as exc:
    print("[ERROR]", type(exc).__name__, exc)
    sys.exit(1)
PY
