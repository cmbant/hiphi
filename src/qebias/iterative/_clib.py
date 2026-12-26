"""Loader of the iterative C kernels (_hodlr.c, _tiles.c, _flat.c): the extension modules built at install time, or else
compiled at run time with $CC (default cc) into config.cache_dir(). Where neither is possible the loaders return None
(with one warning) and the callers use slower Python code."""
import ctypes
import hashlib
import os
import shlex
import subprocess
import sysconfig
import threading
import warnings

from .. import config
from ..fullsky._clib import _cpu_id, library

_LIBS = {}
_LOCK = threading.Lock()


def _compile(name):
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, f"_{name}.c")
    cc = os.environ.get("CC", "cc")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read() + cc.encode() + _cpu_id().encode()).hexdigest()[:12]
    so = os.path.join(config.cache_dir(), f"qebias_{name}_{tag}" + (sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"))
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


def _get(name, setup):
    if name not in _LIBS:
        with _LOCK:
            if name not in _LIBS:
                src = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"_{name}.c")
                try:
                    dll = ctypes.CDLL(library(f"qebias.iterative._{name}", src, lambda: _compile(name)))
                    setup(dll)
                    config.OPENMP_LIBS.append(dll)
                except Exception as e:      # noqa: BLE001
                    dll = None
                    if not any(v is None for v in _LIBS.values()):
                        warnings.warn(f"the C kernels of the Wiener filters are not used, which is slower: {e}", stacklevel=3)
                _LIBS[name] = dll
    return _LIBS[name]


def _setup_hodlr(dll):
    dll.hodlr_solve_forest.restype = ctypes.c_int
    dll.apply_2x2_complex.restype = None
    dll.apply_permode_curved.restype = None


def _linalg_pointers():
    """Function pointers of the BLAS and LAPACK routines used by _tiles.c, from the interfaces of scipy.linalg."""
    from scipy.linalg import cython_blas, cython_lapack
    api = ctypes.pythonapi
    api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
    api.PyCapsule_GetPointer.restype, api.PyCapsule_GetPointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    caps = [m.__pyx_capi__[f] for m, f in ((cython_blas, "dgemm"), (cython_blas, "dsyrk"), (cython_blas, "dtrsm"),
                                           (cython_lapack, "dpotrf"), (cython_lapack, "dsyevd"))]
    if any(b"int *" not in api.PyCapsule_GetName(c) for c in caps):
        raise OSError("BLAS with 64-bit integers")
    return (ctypes.c_void_p * len(caps))(*[api.PyCapsule_GetPointer(c, api.PyCapsule_GetName(c)) for c in caps])


def _setup_tiles(dll):
    i, n, d, p = ctypes.c_int, ctypes.c_long, ctypes.c_double, ctypes.c_void_p
    dll.tile_kernel.restype, dll.tile_kernel.argtypes = None, [i, n, p, n, p, d, n, p, p, p]
    dll.tile_pstrf.restype, dll.tile_pstrf.argtypes = n, [n, p, d, n, p]
    dll.tiles_build.restype = None
    dll.tiles_build.argtypes = [i, n, p, p, p, p, p, p, d, n, p, p, p, p, p, p, d, p, p, p, p, i]
    dll.linalg = _linalg_pointers()
    dll.tiles_apply.restype, dll.tiles_apply.argtypes = i, [n, p, p, p, p, p, i, n, p, i]


def _setup_flat(dll):
    i, n, d, p = ctypes.c_int, ctypes.c_long, ctypes.c_double, ctypes.c_void_p
    dll.permode_flat.restype, dll.permode_flat.argtypes = None, [n, i, i, p, p, p, p, p, p, n, n]
    dll.dot_flat.restype, dll.dot_flat.argtypes = d, [n, i, p, p, p, n, n]
    for s in ("d", "s"):
        for name, args in (("scatter", [n, n, p, d, p, p, p, p, p, n, n]), ("gather", [n, n, n, p, d, p, p, p, p, p, n, n]),
                           ("herm_pack", [n, p, p])):
            f = getattr(dll, f"{name}_{s}")
            f.restype, f.argtypes = None, args
    dll.strips_apply.restype, dll.strips_apply.argtypes = i, [n, p, p, p, p, p, n, n, p, p, p]
    dll.flat_tiles_apply.restype, dll.flat_tiles_apply.argtypes = i, [n, p, p, p, p, p, i, n, n, p, p, p]


def lib():
    """The kernels of _hodlr.c, or None."""
    return _get("hodlr", _setup_hodlr)


def tiles():
    """The kernels of _tiles.c, or None."""
    return _get("tiles", _setup_tiles)


def flat():
    """The kernels of _flat.c, or None."""
    return _get("flat", _setup_flat)
