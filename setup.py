"""Builds the C kernels when a C compiler is available; without one the package still installs and compiles the kernels
at first use (hiphi/fullsky/_clib.py)."""
import hashlib
import os
import sys
import sysconfig

from setuptools import Extension, setup

omp = [] if sys.platform == "darwin" else ["-fopenmp"]         # (the option for the vectorized loops needs no library)
if os.environ.get("HIPHI_NATIVE", "1") == "1":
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
    return Extension(name, [src], define_macros=[("HIPHI_PYMODULE", "1"), ("HIPHI_SRC_HASH", f'"{tag}"')],
                     depends=["src/hiphi/_module.h"], extra_compile_args=["-O3"] + arch + (omp or ["-fopenmp-simd"]), extra_link_args=omp,
                     libraries=["m"], optional=True)


kernels = ("fullsky._smaps", "flatsky._bispec", "iterative._hodlr", "iterative._tiles", "iterative._flat")
setup(ext_modules=[ext(f"hiphi.{k}", f"src/hiphi/{k.replace('.', '/')}.c") for k in kernels])
