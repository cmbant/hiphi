"""Builds the C kernels when a C compiler is available; without one the package still installs (except on Windows, which needs
gcc) and compiles the kernels at first use (hiphi/fullsky/_clib.py). HIPHI_NATIVE=0 is for builds to be used on other machines."""
import hashlib
import os
import shlex
import subprocess
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

windows, macos = sys.platform == "win32", sys.platform == "darwin"
native = os.environ.get("HIPHI_NATIVE", "1") == "1"
abi3 = not sysconfig.get_config_var("Py_GIL_DISABLED")         # one build for all versions of Python from 3.11


def is_gcc():
    try:
        out = subprocess.check_output(shlex.split(os.environ.get("CC") or "cc") + ["--version"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return "Free Software Foundation" in out


# (Apple clang has no OpenMP library; the option for the vectorized loops needs none)
omp = ["-fopenmp-simd"] if macos and not is_gcc() else ["-fopenmp"]
if native:
    arch = ["-march=native"]
elif sysconfig.get_platform().endswith(("x86_64", "amd64")):
    arch = ["-mavx2", "-mfma"]          # (a CPU without AVX2 compiles the kernels at first use)
else:
    arch = []
link = list(omp)
if windows:
    # gcc saves AVX registers on the stack with instructions for more alignment than it has (https://gcc.gnu.org/PR54412)
    arch += ["-Wa,-muse-unaligned-vector-move"]
    link += ["-static", "-Wl,--export-all-symbols", "-Wl,--wrap=___w64_mingwthr_add_key_dtor"]      # (see _windows.c)


class BuildExt(build_ext):
    def get_libraries(self, ext):       # python3.dll in place of that of one version
        return [*ext.libraries, "python3"] if windows and abi3 else super().get_libraries(ext)


def ext(name, src):
    """The extension with the hash of its source compiled in, so that the loader can tell a build from an edited or
    updated source (editable installs) and recompile instead of silently using stale kernels."""
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()
    macros = [("HIPHI_PYMODULE", "1"), ("HIPHI_SRC_HASH", f'"{tag}"')] + abi3 * [("Py_LIMITED_API", "0x030B0000")]
    srcs = [src] + windows * ["src/hiphi/_windows.c"]
    return Extension(name, srcs, define_macros=macros, depends=["src/hiphi/_module.h"],
                     extra_compile_args=["-O3", *arch, *omp], extra_link_args=link, libraries=["m"], py_limited_api=abi3, optional=native)


kernels = ("fullsky._smaps", "flatsky._bispec", "iterative._hodlr", "iterative._tiles", "iterative._flat")
options = {"bdist_wheel": {"py_limited_api": "cp311"}} if abi3 else {}
if windows:
    options["build_ext"] = {"compiler": "mingw32"}
setup(ext_modules=[ext(f"hiphi.{k}", f"src/hiphi/{k.replace('.', '/')}.c") for k in kernels], cmdclass={"build_ext": BuildExt},
      options=options)
