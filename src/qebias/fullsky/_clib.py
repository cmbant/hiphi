"""Loader of the C kernels (_smaps.c): the extension module built at install time, or else a shared library compiled
at run time with the C compiler ($CC, default cc) into config.cache_dir()."""
import ctypes
import hashlib
import os
import subprocess
import sysconfig
import threading

from .. import config

_LIB = None
_LOCK = threading.Lock()


def _compile():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "_smaps.c")
    cc = os.environ.get("CC", "cc")
    with open(src, "rb") as f:          # keyed by the source and compiler: installs sharing the cache never collide
        tag = hashlib.sha1(f.read() + cc.encode()).hexdigest()[:12]
    so = os.path.join(config.cache_dir(), f"qebias_smaps_{tag}" + (sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"))
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.{threading.get_ident()}.tmp"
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
        with _LOCK:                     # one compile per process even when threads ask together
            if _LIB is None:
                _LIB = _load()
    return _LIB


def _load():
    try:
        from . import _smaps
        path = _smaps.__file__
    except ImportError:
        path = _compile()
    dll = ctypes.CDLL(path)
    for f in (dll.s_maps_r, dll.s_maps_r_flat, dll.s_maps_cart, dll.contract_cart, dll.accum_auto_c):
        f.restype = None
    return dll
