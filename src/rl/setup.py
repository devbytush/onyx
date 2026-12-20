from glob import glob
from setuptools import find_packages, setup

package_name = 'rl'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/configs', glob('configs/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ario',
    maintainer_email='ario@todo.todo',
    description='Residual reinforcement learning training and evaluation',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'train = rl.train:main',
            'eval_node = rl.eval_node:main',
            'web_viz = rl.common.web_viz:main',
        ],
    },
)
