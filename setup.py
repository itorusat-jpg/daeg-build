"""Cython build: compile the daeg core package into binary extension
modules so the source is not distributed as readable .py files.

daeg/studio/ is left as plain Python (telemetry glue, no IP concern).
__init__.py stays plain Python too (it's just an import shim + version
string, Cython requires special handling for package __init__ and it's
not where any protected math lives).
"""
import glob
import os

from setuptools import setup, find_packages
from Cython.Build import cythonize

CORE_MODULES = [
    f for f in glob.glob("daeg/*.py")
    if os.path.basename(f) not in ("__init__.py",)
]

setup(
    name="daeg",
    version="2.2.0",
    packages=find_packages(include=["daeg", "daeg.studio"]),
    py_modules=[],
    package_data={"daeg": ["__init__.py"]},
    include_package_data=True,
    ext_modules=cythonize(
        CORE_MODULES,
        compiler_directives={"language_level": "3", "embedsignature": False},
        build_dir="build_cython",
    ),
    install_requires=["numpy>=1.26", "torch>=2.0"],
    zip_safe=False,
)
