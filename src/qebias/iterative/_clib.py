"""Loader of the iterative HODLR C kernel (_hodlr.c): compiled at run time with $CC (default cc) into
config.cache_dir(), returning None if compilation is unavailable so callers fall back cleanly to Python."""
import ctypes
import hashlib
import os
import platform
import shlex
import subprocess
import sysconfig
import threading

from .. import config

_LIB = None
_TRIED = False
_LOCK = threading.Lock()


def _cpu_id():
    out = platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith(("flags", "model name", "Features")):
                    out += line
                    if line.startswith(("flags", "Features")):
                        break
    except OSError:
        out += platform.processor()
    return out


def _compile():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "_hodlr.c")
    cc = os.environ.get("CC", "cc")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read() + cc.encode() + _cpu_id().encode()).hexdigest()[:12]
    so = os.path.join(config.cache_dir(), f"qebias_hodlr_{tag}" + (sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"))
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.{threading.get_ident()}.tmp"
        cmd = shlex.split(cc)
        base = cmd + ["-O3", "-shared", "-fPIC", src, "-o", tmp, "-lm"]
        try:
            try:
                subprocess.check_call(cmd + ["-O3", "-march=native", "-fopenmp"] + base[len(cmd) + 1:],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except (subprocess.CalledProcessError, OSError):
                subprocess.check_call(base, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.replace(tmp, so)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise
    return so


def lib():
    global _LIB, _TRIED
    if not _TRIED:
        with _LOCK:
            if not _TRIED:
                try:
                    path = _compile()
                    dll = ctypes.CDLL(path)
                    dll.hodlr_solve_forest.restype = ctypes.c_int
                    dll.apply_2x2_complex.restype = None
                    dll.apply_permode_curved.restype = None
                    _LIB = dll
                except Exception:
                    _LIB = None
                _TRIED = True
    return _LIB
