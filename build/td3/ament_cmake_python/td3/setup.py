from setuptools import find_packages
from setuptools import setup

setup(
    name='td3',
    version='0.0.0',
    packages=find_packages(
        include=('td3', 'td3.*')),
)
