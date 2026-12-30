"""Loader of the C kernels (_smaps.c): the extension module built at install time when it was built from the present
source, or else a shared library compiled at run time with the C compiler ($CC, default cc, or gcc on
Windows) into config.cache_dir()."""
import ctypes
import hashlib
import importlib
import os
import platform
import shlex
import subprocess
import sys
import sysconfig
import threading

from .. import config

_LIB = None
_LOCK = threading.Lock()
# Compiler options in order of preference.  Without the OpenMP library (e.g. Apple clang) the kernels are single-threaded, but
# still need the vectorized loops
_FLAGS = ["-march=native", "-fopenmp"], ["-fopenmp"], ["-march=native", "-fopenmp-simd"], ["-fopenmp-simd"], []
# (on Windows: a library that needs no other files of gcc; for the option of the assembler see setup.py, and for --wrap
# _windows.c)
_WINDOWS = ["-static", "-Wa,-muse-unaligned-vector-move", "-Wl,--wrap=___w64_mingwthr_add_key_dtor",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_windows.c")] if sys.platform == "win32" else []


def compile_kernels(src, quiet=False):
    """The shared library compiled from the C source src, in config.cache_dir() (kept for later processes)."""
    cc = os.environ.get("CC") or ("gcc" if _WINDOWS else "cc")
    # keyed by the source, the compiler and the CPU (built with -march=native): installs or machines sharing the cache
    # (e.g. on a network file system) never load a library built for another instruction set
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read() + repr(_FLAGS + tuple(_WINDOWS[:-1])).encode() + cc.encode() + _cpu_id().encode()).hexdigest()[:12]
    name = os.path.splitext(os.path.basename(src))[0]
    so = os.path.join(config.cache_dir(), f"hiphi{name}_{tag}" + (sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"))
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.{threading.get_ident()}.tmp"
        cmd, out = [c.strip('"') for c in shlex.split(cc, posix=not _WINDOWS)] + ["-O3"] + _WINDOWS, ["-shared", "-fPIC", src, "-o", tmp, "-lm"]
        kw = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if quiet else {}
        try:
            for flags in _FLAGS:
                try:
                    subprocess.check_call(cmd + flags + out, **kw)
                    break
                except (subprocess.CalledProcessError, OSError):
                    if flags is _FLAGS[-1]:
                        raise
            try:
                os.replace(tmp, so)
            except PermissionError:             # on Windows, when another process has compiled and loaded it meanwhile
                if not os.path.exists(so):
                    raise
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return so


def _cpu_id():
    """Machine type and, on Linux, the CPU model and feature flags."""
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


def lib():
    global _LIB
    if _LIB is None:
        with _LOCK:                     # one compile per process even when threads ask together
            if _LIB is None:
                _LIB = _load()
    return _LIB


def library(module, src, quiet=False):
    """Path of the kernels: the extension module built at install time, unless the C source beside it is not the one
    it was built from (an editable install whose source was edited or updated since) or it was built for instructions
    that this CPU does not have, when the source is compiled at run time instead."""
    try:
        path = importlib.import_module(module).__file__
    except ImportError:
        try:
            return compile_kernels(src, quiet)
        except (subprocess.CalledProcessError, OSError) as exc:
            raise ImportError(f"{module} was not built at install time and compiling {os.path.basename(src)} failed: a C "
                              "compiler (gcc or clang; set CC) and a writable cache directory (set HIPHI_CACHE) are "
                              "needed") from exc
    try:
        with open(src, "rb") as f:
            tag = hashlib.sha1(f.read()).hexdigest()
    except OSError:
        return path                     # installed without the source
    try:
        dll = ctypes.CDLL(path)
        dll.hiphi_src_hash.restype = ctypes.c_char_p
        if dll.hiphi_src_hash().decode() == tag and dll.hiphi_cpu_ok():
            return path
    except (AttributeError, OSError):
        pass                            # built before the hash was recorded
    try:
        return compile_kernels(src, quiet)
    except (subprocess.CalledProcessError, OSError) as exc:
        raise ImportError(f"{module} is out of date (or not for this CPU) and rebuilding {os.path.basename(src)} failed. "
                          "Install a matching binary build or rebuild the editable install.") from exc


def _load():
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_smaps.c")
    dll = ctypes.CDLL(library("hiphi.fullsky._smaps", src))
    config.OPENMP_LIBS.append(dll)
    dll.accum_auto_c.restype = None
    dll.accum_lowL_q.restype = None
    for f in (dll.s_maps_r, dll.s_maps_r_flat, dll.s_maps_cart, dll.contract_cart, dll.contract_s, dll.contract_l,
              dll.hankel_low_c):
        f.restype = ctypes.c_int            # 0, or nonzero when a heap allocation failed (see check_alloc)
    return dll


def check_alloc(status, name):
    """Raise MemoryError when the C kernel `name` returned a nonzero status (a failed heap allocation)."""
    if status:
        raise MemoryError(f"C kernel allocation failed in {name}")
