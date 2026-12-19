"""Builds the OpenMP kernel qebias.fullsky._smaps when a C compiler is available; without one the package still
installs and compiles the kernel at first use (qebias/fullsky/_clib.py)."""
import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as e:      # noqa: BLE001
            print(f"qebias: building {ext.name} failed ({e}); it will be compiled at first use", file=sys.stderr)


omp = [] if sys.platform == "darwin" else ["-fopenmp"]
native = ["-march=native"] if os.environ.get("QEBIAS_NATIVE", "1") == "1" else []
exts = [
    Extension("qebias.fullsky._smaps", ["src/qebias/fullsky/_smaps.c"], define_macros=[("QEBIAS_PYMODULE", "1")],
              extra_compile_args=["-O3"] + native + omp, extra_link_args=omp, libraries=["m"]),
    Extension("qebias.flatsky._bispec", ["src/qebias/flatsky/_bispec.c"], define_macros=[("QEBIAS_PYMODULE", "1")],
              extra_compile_args=["-O3"] + native + omp, extra_link_args=omp, libraries=["m"]),
]
setup(ext_modules=exts, cmdclass={"build_ext": OptionalBuildExt})
