"""Loader of the C kernels (_smaps.c): the extension module built at install time, or else a shared library compiled
at run time with the C compiler ($CC, default cc) into config.cache_dir()."""
import ctypes
import os
import subprocess
import sysconfig

from .. import config

_LIB = None


def _compile():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "_smaps.c")
    so = os.path.join(config.cache_dir(), "qebias_smaps" + (sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"))
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        cc = os.environ.get("CC", "cc")
        tmp = f"{so}.{os.getpid()}.tmp"
        base = [cc, "-O3", "-shared", "-fPIC", src, "-o", tmp, "-lm"]
        try:
            subprocess.check_call(base[:2] + ["-march=native", "-fopenmp"] + base[2:])
        except (subprocess.CalledProcessError, OSError):
            subprocess.check_call(base)            # no OpenMP (e.g. Apple clang): single-threaded kernels
        os.replace(tmp, so)
    return so


def lib():
    global _LIB
    if _LIB is None:
        try:
            from . import _smaps
            path = _smaps.__file__
        except ImportError:
            path = _compile()
        _LIB = ctypes.CDLL(path)
        for f in (_LIB.s_maps_r, _LIB.s_maps_r_flat, _LIB.s_maps_cart, _LIB.contract_cart):
            f.restype = None
    return _LIB
