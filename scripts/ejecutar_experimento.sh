#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[123]$ ]]; then
  echo "Uso: $0 <1|2|3>"
  exit 1
fi

EXPERIMENTO="$1"
WORKSPACE="${HOME}/puma560_exam_ws"

source /opt/ros/galactic/setup.bash
source "${WORKSPACE}/install/setup.bash"

ros2 launch puma560_final_exam puma560_exam.launch.py experiment_id:="${EXPERIMENTO}" &
LAUNCH_PID=$!
trap 'kill ${LAUNCH_PID} 2>/dev/null || true' EXIT

echo "Esperando a que los nodos y la referencia estén listos..."
for _ in $(seq 1 120); do
  if ros2 topic info /puma560/joint_reference 2>/dev/null | grep -Eq 'Publisher count: [1-9]'; then
    break
  fi
  sleep 1
done

if ! ros2 topic info /puma560/joint_reference 2>/dev/null | grep -Eq 'Publisher count: [1-9]'; then
  echo "No se detectó el generador de trayectoria. Revise la consola del launch."
  exit 1
fi

ros2 service call /puma560/reset_simulation std_srvs/srv/Trigger "{}"

if [[ "${EXPERIMENTO}" == "2" ]]; then
  ros2 service call /puma560/apply_disturbance std_srvs/srv/SetBool "{data: true}"
else
  ros2 service call /puma560/apply_disturbance std_srvs/srv/SetBool "{data: false}" || true
fi

ros2 service call /puma560/enable_simulation std_srvs/srv/SetBool "{data: true}"

echo "Experimento ${EXPERIMENTO} iniciado. Espere al menos 12 s."
echo "La ventana resumen se abrirá al finalizar."
echo "Presione Ctrl+C después de revisar la ventana."
wait "${LAUNCH_PID}"
