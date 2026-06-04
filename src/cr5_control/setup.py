from setuptools import find_packages, setup

package_name = 'cr5_control'


setup(
    name=package_name,
    version='0.0.0',
    packages=[
        package_name,
        package_name + '.TCP_IP_Python_V3',
    ],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='xb',
    maintainer_email='xb@todo.todo',
    description='ROS2 control node for Dobot CR5 robot',
    license='TODO',
    entry_points={
        'console_scripts': [
            'cr5_node = cr5_control.cr5_node:main',
            'grasp_node = cr5_control.grasp_node:main',
            'handeye_node = cr5_control.handeye_node:main'
        ],
    },
)
