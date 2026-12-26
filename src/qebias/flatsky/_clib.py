"""Loader of the flat-sky bispectrum C/OpenMP kernels (_bispec.c): the extension module built at install time when
it was built from the present source, or else a shared library compiled at run time with $CC (default cc) into
config.cache_dir()."""
import ctypes
import hashlib
import os
import shlex
import subprocess
import sysconfig
import threading

from .. import config
from ..fullsky._clib import _cpu_id, check_alloc, library  # noqa: F401  (check_alloc: re-exported)

_LIB = None
_LOCK = threading.Lock()


class SpecDataC(ctypes.Structure):
    _fields_ = [
        ("na", ctypes.c_int),
        ("b_vals", ctypes.c_int * 3),
        ("shift", ctypes.c_double),
        ("edge", ctypes.c_double),
        ("n_ct", ctypes.c_int),
        ("Ct_pair", ctypes.c_void_p),
        ("n_cg", ctypes.c_int),
        ("Cg_pair", ctypes.c_void_p),
        ("n_cp", ctypes.c_int),
        ("Cp_pair", ctypes.c_void_p),
        ("n_cl", ctypes.c_int),
        ("Cl_pair", ctypes.c_void_p),
        ("n_ht", ctypes.c_int),
        ("Ht_pair", ctypes.c_void_p),
    ]


class EstDataC(ctypes.Structure):
    _fields_ = [
        ("na", ctypes.c_int),
        ("nlegs", ctypes.c_int),
        ("n_ent", ctypes.c_int),
        ("n_bands", ctypes.c_int),
        ("leg_s", ctypes.c_void_p),
        ("band_i0", ctypes.c_void_p),
        ("band_i1", ctypes.c_void_p),
        ("ent_leg", ctypes.c_void_p),
        ("ent_ia", ctypes.c_void_p),
        ("ent_band", ctypes.c_void_p),
        ("leg_w", ctypes.c_void_p),
        ("nterms", ctypes.c_int),
        ("term_A", ctypes.c_void_p),
        ("term_B", ctypes.c_void_p),
        ("term_h", ctypes.c_void_p),
        ("rmin2", ctypes.c_double),
        ("rmax2", ctypes.c_double),
    ]


class SpecDataRealC(ctypes.Structure):
    _fields_ = [
        ("na", ctypes.c_int),
        ("shift", ctypes.c_double),
        ("edge", ctypes.c_double),
        ("inv_edge", ctypes.c_double),
        ("n_ct", ctypes.c_int),
        ("Ct_teb", ctypes.c_void_p),
        ("n_cg", ctypes.c_int),
        ("Cg_teb", ctypes.c_void_p),
        ("Cg_sd", ctypes.c_void_p),
        ("Cg_sd_soa", ctypes.c_void_p),
        ("n_cp", ctypes.c_int),
        ("Cp_teb", ctypes.c_void_p),
        ("n_cl", ctypes.c_int),
        ("Cl_teb", ctypes.c_void_p),
        ("n_ht", ctypes.c_int),
        ("Ht_teb", ctypes.c_void_p),
        ("Ht_teb_soa", ctypes.c_void_p),
    ]


class EstDataRealC(ctypes.Structure):
    _fields_ = [
        ("na", ctypes.c_int),
        ("nlegs", ctypes.c_int),
        ("n_ent", ctypes.c_int),
        ("n_bands", ctypes.c_int),
        ("max_abs_s", ctypes.c_int),
        ("leg_s", ctypes.c_void_p),
        ("leg_bmask", ctypes.c_void_p),
        ("leg_has_im", ctypes.c_void_p),
        ("band_i0", ctypes.c_void_p),
        ("band_i1", ctypes.c_void_p),
        ("band_off", ctypes.c_void_p),
        ("ent_slot", ctypes.c_void_p),
        ("leg_w", ctypes.c_void_p),
        ("ngroups", ctypes.c_int),
        ("grp_A", ctypes.c_void_p),
        ("grp_off", ctypes.c_void_p),
        ("nterms", ctypes.c_int),
        ("term_B", ctypes.c_void_p),
        ("term_hr", ctypes.c_void_p),
        ("term_hi", ctypes.c_void_p),
        ("rmin2", ctypes.c_double),
        ("rmax2", ctypes.c_double),
    ]


def _compile():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "_bispec.c")
    cc = os.environ.get("CC", "cc")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read() + cc.encode() + _cpu_id().encode()).hexdigest()[:12]
    so = os.path.join(config.cache_dir(), f"qebias_bispec_{tag}" + (sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"))
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.{threading.get_ident()}.tmp"
        cmd = shlex.split(cc)
        base = cmd + ["-O3", "-shared", "-fPIC", src, "-o", tmp, "-lm"]
        try:
            subprocess.check_call(cmd + ["-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-fopenmp"]
                                  + base[len(cmd) + 1:])
        except (subprocess.CalledProcessError, OSError):
            subprocess.check_call(base)
        os.replace(tmp, so)
    return so


def lib():
    global _LIB
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                _LIB = _load()
    return _LIB


def _load():
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_bispec.c")
    dll = ctypes.CDLL(library("qebias.flatsky._bispec", src, _compile))
    config.OPENMP_LIBS.append(dll)
    for name in (
        "eval_G_grid_c", "r2u_single_c", "r2u_c", "su_c", "t0u_c", "pair_loops_c", "ring110_c", "response_c",
        "eval_G_grid_real_c", "r2u_real_c", "su_real_c", "t0u_real_c",
        "pair_loops_real_c", "ring110_real_c", "response_real_c", "ring_lensed_c", "ring_lensed_real_c",
        "n2_prep_h_c", "n2_links_c", "n2_sum_f", "n2_sum_d",
        "tab_bispec_eval_c", "n32_links_c", "n32_sum_f", "n32_sum_d", "n32_ring_P_c",
    ):
        getattr(dll, name).restype = ctypes.c_int   # 0, or nonzero when a heap allocation failed (see check_alloc)
    return dll


def call(name, *args):
    """Run the C kernel `name` of the library and raise MemoryError if it reports a failed allocation."""
    check_alloc(getattr(lib(), name)(*args), name)
