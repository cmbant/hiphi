"""Builds the OpenMP kernels qebias.fullsky._smaps and qebias.flatsky._bispec when a C compiler is available; without
one the package still installs and compiles the kernels at first use (qebias/fullsky/_clib.py)."""
import hashlib
import os
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as e:      # noqa: BLE001
            print(f"qebias: building {ext.name} failed ({e}); it will be compiled at first use", file=sys.stderr)


omp = [] if sys.platform == "darwin" else ["-fopenmp"]
if os.environ.get("QEBIAS_NATIVE", "1") == "1":
    arch = ["-march=native"]
elif sysconfig.get_platform().endswith(("x86_64", "amd64")):
    arch = ["-mavx2", "-mfma"]          # to run elsewhere, e.g. wheels (a CPU without AVX2 compiles the kernels at first use)
else:
    arch = []


def ext(name, src):
    """The extension with the hash of its source compiled in, so that the loader can tell a build from an edited or
    updated source (editable installs) and recompile instead of silently using stale kernels."""
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()
    return Extension(name, [src], define_macros=[("QEBIAS_PYMODULE", "1"), ("QEBIAS_SRC_HASH", f'"{tag}"')],
                     depends=["src/qebias/_module.h"], extra_compile_args=["-O3"] + arch + omp, extra_link_args=omp,
                     libraries=["m"])


exts = [ext("qebias.fullsky._smaps", "src/qebias/fullsky/_smaps.c"),
        ext("qebias.flatsky._bispec", "src/qebias/flatsky/_bispec.c")]
setup(ext_modules=exts, cmdclass={"build_ext": OptionalBuildExt})
