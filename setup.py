from Cython.Build import cythonize
from setuptools import Extension, setup

setup(ext_modules=cythonize([Extension("ais_colab._hull", ["src/ais_colab/_hull.pyx"])]))
