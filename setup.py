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
from setuptools.command.build_py import build_py as _build_py
from Cython.Build import cythonize

CORE_MODULES = [
    f for f in glob.glob("daeg/*.py")
    if os.path.basename(f) not in ("__init__.py",)
]
# module names (no .py, no dir) that get compiled -- their .py source
# must NOT be copied into the wheel, only __init__.py and daeg.studio
# (plain telemetry code) ship as readable Python.
COMPILED_NAMES = {os.path.splitext(os.path.basename(f))[0] for f in CORE_MODULES}


class build_py(_build_py):
    """Skip .py source files that were compiled to extension modules --
    otherwise setuptools copies BOTH the .pyd and the readable .py into
    the wheel, defeating the whole point of compiling."""

    def find_modules(self):
        return [m for m in super().find_modules() if m[1] not in COMPILED_NAMES]

    def find_package_modules(self, package, package_dir):
        mods = super().find_package_modules(package, package_dir)
        if package == "daeg":
            mods = [m for m in mods if m[1] not in COMPILED_NAMES]
        return mods


setup(
    name="daeg",
    version="2.2.0",
    packages=find_packages(include=["daeg", "daeg.studio"]),
    py_modules=[],
    cmdclass={"build_py": build_py},
    ext_modules=cythonize(
        CORE_MODULES,
        compiler_directives={"language_level": "3", "embedsignature": False},
        build_dir="build_cython",
    ),
    install_requires=["numpy>=1.26", "torch>=2.0", "cryptography>=42"],
    zip_safe=False,
)
