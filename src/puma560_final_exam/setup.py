from glob import glob
from setuptools import find_packages, setup

package_name = "puma560_final_exam"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Cristian Lara y Jhojan Jiménez",
    maintainer_email="153632015+marks-jhojan@users.noreply.github.com",
    description="Simulación y control dinámico del PUMA 560 de 6 GDL con ROS 2.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "trajectory_generator = puma560_final_exam.trajectory_generator:main",
            "computed_torque_controller = puma560_final_exam.computed_torque_controller:main",
            "robot_simulator = puma560_final_exam.robot_simulator:main",
            "kinematics_monitor = puma560_final_exam.kinematics_monitor:main",
            "experiment_manager = puma560_final_exam.experiment_manager:main",
            "data_logger = puma560_final_exam.data_logger:main",
            "validate_puma_model = puma560_final_exam.validate_puma_model:main",
        ],
    },
)
