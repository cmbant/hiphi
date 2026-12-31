"""Run-time settings and checks of the input."""
import multiprocessing
import os
import subprocess
import sys

import numpy as np
import pytest

import hiphi

THREADS = """
import numpy as np, hiphi, ducc0
ducc0.fft.c2c(np.ones((200, 200), complex), nthreads=2)
print(hiphi.config.NTHREADS)
"""


@pytest.mark.parametrize("value, n", [("3", 3), ("4,2", 4), ("", None), ("-2", None), ("0", None), ("x", None), (None, None)])
def test_omp_num_threads(value, n, monkeypatch):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if value is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", value)
    assert hiphi.config._default_nthreads() == (n or cpus)


@pytest.mark.parametrize("value, n", [("4,2", 4), ("-2", None), (None, None)])
def test_omp_num_threads_import(value, n):
    """ducc0 does not accept all the values."""
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"} | ({} if value is None else {"OMP_NUM_THREADS": value})
    out = subprocess.run([sys.executable, "-c", THREADS], env=env, capture_output=True,
                         text=True, check=True).stdout
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    assert int(out) == (n or cpus)


FORK = """
import multiprocessing, numpy as np, hiphi
l = np.arange(1001.0)
C = 1 / (l + 10) ** 2
spec = {f"{a}_{b}": 0 * C if b == "TE" else C for a in ("len", "grad", "unl") for b in ("TT", "EE", "BB", "TE")} | {"pp": 1e-7 / (l + 1) ** 4}
rec = hiphi.Reconstruction(hiphi.Experiment(30.0, 5.0, lmax_T=100, lmax_P=100), "T", spec=spec, Lmax=20)
def f(n):
    if n:
        hiphi.set_nthreads(n)
    return rec.N1()
want = f(2)
with multiprocessing.get_context("fork").Pool(1) as pool:
    for n in (0, 2):            # the default, and threads asked for in the child or by an object made in the parent
        assert np.allclose(pool.map(f, [n])[0], want, rtol=1e-12)
"""


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods() or sys.platform == "darwin",
                    reason="no fork, or not safe (the Accelerate library of macOS)")
def test_fork():
    """The kernels run in a forked process after the parent has used OpenMP threads."""
    subprocess.run([sys.executable, "-W", "ignore", "-c", FORK], check=True, timeout=100)


def test_unwritable_cache(cmb, monkeypatch, tmp_path):
    pytest.importorskip("camb")
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("HIPHI_CACHE", str(tmp_path / "file" / "cache"))
    monkeypatch.setattr(hiphi.spectra, "_camb_pars", lambda *a: None)
    monkeypatch.setattr("camb.get_results", lambda pars: None)
    monkeypatch.setattr(hiphi.spectra, "_spectra_from_results", lambda *a: "spectra")
    with pytest.warns(UserWarning, match="not cached"):
        assert hiphi.spectra.camb_spectra(100) == "spectra"


def test_input_checks(cmb):
    for kw in (dict(lmin=2.5), dict(lmax_T=300.5), dict(lmax_P=-3), dict(lmin_P=-1),
               dict(lmax_T=np.inf), dict(lmax_T=np.nan), dict(lmin=True)):
        with pytest.raises(ValueError, match="must be an integer"):
            hiphi.Experiment(1.0, 1.0, **kw)
    e = hiphi.Experiment(1.0, 1.0, lmax_T=300.0, lmax_P=300)
    assert e.lmax_T == 300 and isinstance(e.lmax_T, int)
    for Lmax in (100.5, -5, np.inf, np.nan, True):
        with pytest.raises(ValueError, match="Lmax must be an integer"):
            hiphi.Reconstruction(e, "T", spec=cmb, Lmax=Lmax)
    for x, match in ((np.nan, "not finite at l = 40"), (-1.0, "negative at l = 40")):
        C = np.array(cmb["len_TT"])
        C[40] = x
        with pytest.raises(ValueError, match=match):
            hiphi.Reconstruction(e, "T", spec=dict(cmb) | {"len_TT": C}, Lmax=100)
    pp_bad = np.array(cmb["pp"])
    pp_bad[50] = np.nan
    with pytest.raises(ValueError, match="not finite at l = 50"):
        hiphi.Reconstruction(e, "T", spec=dict(cmb) | {"pp": pp_bad}, Lmax=100)
