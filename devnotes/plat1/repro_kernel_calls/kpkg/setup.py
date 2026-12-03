from setuptools import setup
from Cython.Build import cythonize
setup(ext_modules=cythonize(["mxkern/kern.pyx"], language_level=3))
