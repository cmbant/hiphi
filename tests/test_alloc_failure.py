"""Heap-allocation failures in the C kernels are reported to Python as MemoryError (the kernels return nonzero)
instead of dereferencing NULL. The failure is forced by asking a kernel for much more scratch than a 16 GB address-space
limit in a subprocess allows (about a terabyte per thread in s_maps_cart, with degenerate sizes that keep every loop
empty; 137 GB in r2u_real_c, which returns before it reads its arrays)."""
import ctypes
import os
import subprocess
import sys
import textwrap

import pytest

from hiphi.fullsky._clib import check_alloc

_SCRIPT = textwrap.dedent("""
    import ctypes, resource, sys
    from hiphi.fullsky._clib import lib, check_alloc
    dll = lib()                                       # compile and load before limiting the address space
    resource.setrlimit(resource.RLIMIT_AS, (16 << 30, 16 << 30))
    null = ctypes.c_void_p(0)
    rc = dll.s_maps_cart(ctypes.c_int(0), ctypes.c_double(1.0), ctypes.c_double(0.0), ctypes.c_double(1.0),
                         ctypes.c_double(0.0), ctypes.c_int(2**31 - 1), ctypes.c_int64(0), ctypes.c_double(1.0),
                         ctypes.c_int(0), null, null, null, null, ctypes.c_int(0), null, null, null,
                         ctypes.c_int(1))
    print("rc", rc)
    try:
        check_alloc(rc, "s_maps_cart")
    except MemoryError as e:
        print("MemoryError", e)
""")


_SCRIPT_BISPEC = textwrap.dedent("""
    import ctypes, resource
    from hiphi.flatsky import _clib
    _clib.lib()
    resource.setrlimit(resource.RLIMIT_AS, (16 << 30, 16 << 30))
    S, null, i, d = _clib.SpecDataRealC(na=1), ctypes.c_void_p(0), ctypes.c_int, ctypes.c_double
    try:
        _clib.call("r2u_real_c", i(2**31 - 1), null, null, d(1.0), d(0.0), i(1), null, null, i(0), i(0),
                   ctypes.byref(S), null, i(1))
    except MemoryError as e:
        print("MemoryError", e)
""")


def _run(script):
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300, check=False,
                         env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_check_alloc():
    check_alloc(0, "s_maps_cart")
    with pytest.raises(MemoryError, match="allocation failed in s_maps_cart"):
        check_alloc(1, "s_maps_cart")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="relies on RLIMIT_AS limiting malloc (Linux)")
def test_kernel_reports_failed_allocation():
    from hiphi.fullsky._clib import lib
    assert lib().s_maps_cart.restype is ctypes.c_int
    out = _run(_SCRIPT)
    assert "rc 1" in out and "MemoryError C kernel allocation failed in s_maps_cart" in out


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="relies on RLIMIT_AS limiting malloc (Linux)")
def test_bispectrum_kernel_reports_failed_allocation():
    assert "MemoryError C kernel allocation failed in r2u_real_c" in _run(_SCRIPT_BISPEC)
