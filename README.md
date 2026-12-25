# Examen final - PUMA 560 de 6 GDL con ROS 2

**Integrantes**

- Cristian Emmanuel Lara Chacón
- Jhojan Vicente Jiménez Armijos

Entorno previsto: Ubuntu 20.04, ROS 2 Galactic y Python 3.8.

## 1. Contenido

El paquete `puma560_final_exam` contiene los seis nodos obligatorios:

1. `trajectory_generator`
2. `computed_torque_controller`
3. `robot_simulator`
4. `kinematics_monitor`
5. `experiment_manager`
6. `data_logger`

El modelo se carga mediante `roboticstoolbox.models.DH.Puma560`. No se programa manualmente el modelo DH o dinámico.

## 2. Instalación rápida

```bash
sudo apt update
sudo apt install -y python3-pip python3-tk
cd ~/puma560_exam_ws
python3 -m pip install --user -r requirements.txt
```

Compruebe la librería:

```bash
python3 -c "import numpy as np, scipy; scipy.randn=getattr(scipy,'randn',np.random.randn); from roboticstoolbox.models.DH import Puma560; print(Puma560().n)"
```

Debe imprimir `6`.

## 3. Compilación

```bash
cd ~/puma560_exam_ws
source /opt/ros/galactic/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## 4. Validación previa

```bash
ros2 run puma560_final_exam validate_puma_model
```

## 5. Ejecución

Experimento 1:

```bash
ros2 launch puma560_final_exam puma560_exam.launch.py experiment_id:=1
```

Experimento 2:

```bash
ros2 launch puma560_final_exam puma560_exam.launch.py experiment_id:=2
```

Experimento 3:

```bash
ros2 launch puma560_final_exam puma560_exam.launch.py experiment_id:=3
```

En otra terminal:

```bash
source /opt/ros/galactic/setup.bash
source ~/puma560_exam_ws/install/setup.bash
ros2 service call /puma560/reset_simulation std_srvs/srv/Trigger "{}"
```

Para el experimento 2, antes de iniciar:

```bash
ros2 service call /puma560/apply_disturbance std_srvs/srv/SetBool "{data: true}"
```

Iniciar o reanudar:

```bash
ros2 service call /puma560/enable_simulation std_srvs/srv/SetBool "{data: true}"
```

Pausar:

```bash
ros2 service call /puma560/enable_simulation std_srvs/srv/SetBool "{data: false}"
```

Exportar manualmente:

```bash
ros2 service call /puma560/export_results std_srvs/srv/Trigger "{}"
```

Al alcanzar 12 s, los resultados se exportan automáticamente y se abre una ventana resumen de Matplotlib. Las figuras individuales, CSV y métricas quedan en:

```text
~/puma560_exam_ws/resultados/Experimento_1/
~/puma560_exam_ws/resultados/Experimento_2/
~/puma560_exam_ws/resultados/Experimento_3/
```

## 6. Orden obligatorio recomendado

1. Validación previa.
2. Experimento 1 nominal.
3. Experimento 2 perturbado.
4. Experimento 3 cartesiano.

El experimento 1 debe ejecutarse antes que el 2 para crear la comparación nominal frente a perturbado.

## 7. Parámetros

Todos los parámetros se encuentran en:

```text
src/puma560_final_exam/config/puma560_params.yaml
```

Las ganancias iniciales son:

```text
Kp = [80, 80, 70, 45, 35, 25]
Kd = [18, 18, 16, 10, 8, 6]
```

## 8. Verificación de ROS 2

```bash
ros2 node list
ros2 topic list
ros2 service list
rqt_graph
```

Todos los elementos del proyecto deben aparecer bajo el namespace `/puma560`.


## Resultados guardados

De `resultados/metricas_consolidadas.csv` (simulación):

| Experimento | RMSE articular (rad) | Error articular máx. (rad) | RMSE cartesiano (m) |
|---|---|---|---|
| 1. Nominal | 3,81e-05 | 6,70e-05 | 7,87e-06 |
| 2. Con perturbación | 0,235 | 0,906 | 0,0120 |
| 3. Círculo | 7,47e-04 | 4,62e-03 | 1,31e-04 |

En el experimento 2 el tiempo de recuperación registrado fue de 0,47 s.

## English summary

ROS 2 Galactic package that simulates a 6-DOF PUMA 560 under computed-torque
control: trajectory generator, controller, dynamic simulator, kinematics
monitor, experiment manager and data logger. The model comes from Peter Corke's
Robotics Toolbox for Python. Saved results are in `resultados/`. University work
by Cristian Emmanuel Lara Chacón and Jhojan Vicente Jiménez Armijos.
