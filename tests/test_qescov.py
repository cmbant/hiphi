"""
Temperature N1 / N0 against qescov (github.com/carronj/qescov), an independent exact full-sky calculation of the
rows of the n1 matrix by Wigner transforms (optimal TT weights, white noise and a Gaussian beam).

  QESCOV=/path/to/qescov [LENSPYX=/path/to/lenspyx] python tests/test_qescov.py [t0] [config ...]

qescov needs a recent lenspyx (lenspyx.wigners.get_thgwg); LENSPYX puts a checkout first on the path. Configurations
(CMB multipoles, noise in muK-arcmin, beam FWHM in arcmin):
  litebird13  2-2000, 1.77, 13'   (noise-damped at lmax: one run is enough)
  cut100      100-1000, 5, 1'     (sharp cuts at both ends)
  cut2        2-1000, 5, 1'       (sharp cut at lmax with high signal to noise: needs exact rows at low L)
For each, this code's N1 (truncated run, exact rows for L <= Lswitch), and a single truncated run with beta_max = 8
deg, rk = 12 deg, are compared with qescov at a few L; the test fails if the former is off by more than the
configuration's tolerance at any of them.

`t0` compares the Gaussian three-point function of three temperature estimators with qescov's exact full-sky reduced
triangle t_{L1 L2 L3} = Tr(g_L1 g_L2 g_L3): for optimal weights the full-sky reduced bispectrum is
  t / (R1 R2 R3) / [sqrt((2 L1 + 1)(2 L2 + 1)(2 L3 + 1) / 4 pi) (L1 L2 L3; 0 0 0)]
and the flat-sky FlatKernels.T0 should agree with it, up to the flat-sky approximation at the lowest L.
"""
import os
import sys
import time

import numpy as np
import pytest

for env in ("LENSPYX", "QESCOV"):
    if os.environ.get(env):
        sys.path.insert(0, os.environ[env])

from hiphi import LensingBiases, inverse_filter, lensing, spectra, teb_matrix   # noqa: E402
from hiphi.flatsky import FlatKernels   # noqa: E402

CONFIGS = {
    "litebird13": dict(lmin=2, lmax=2000, nlev=2.5 / np.sqrt(2), fwhm=13.0, tol=1e-4,
                       kw=dict(Lswitch=10, rk_hi=np.radians(12))),
    "cut100": dict(lmin=100, lmax=1000, nlev=5.0, fwhm=1.0, tol=2e-3, kw={}),
    "cut2": dict(lmin=2, lmax=1000, nlev=5.0, fwhm=1.0, tol=2e-3, kw={}),
}
LS = [2, 3, 5, 10, 30, 100, 300, 1000]


def run(name):
    from qescov import nMatrixTT
    c = CONFIGS[name]
    lmin, lmax = c["lmin"], c["lmax"]
    s = spectra.camb_spectra(max(3000, 2 * lmax))
    k = lambda n: np.asarray(s[n][:2 * lmax + 1], dtype=float)  # noqa: E731
    l = np.arange(lmax + 1.0)
    sig = np.radians(c["fwhm"] / 60) / np.sqrt(8 * np.log(2))
    NT = np.radians(c["nlev"] / 60) ** 2 * np.exp(l * (l + 1) * sig ** 2)
    Lq = np.arange(2 * lmax + 1.0)
    q = nMatrixTT(nlev_t=c["nlev"], beam_fwhm=c["fwhm"], lmin_ivf=lmin, lmax_ivf=lmax, lmax_qlm=2 * lmax,
                  cl_tt_kernel=k("grad_TT")[:lmax + 1], cl_tt_filter=k("len_TT")[:lmax + 1],
                  cl_kk=(Lq * (Lq + 1) / 2) ** 2 * k("pp"))
    Ls = [L for L in LS if L <= lmax]
    t0 = time.time()
    Rq = q.response()
    ref = {L: q.n1_bias(L) * Rq[L] for L in Ls}                    # N1 / N0 (unit-free)
    tq = time.time() - t0
    Ct = teb_matrix(lmax, k("len_TT")[:lmax + 1] + NT)
    Cg = teb_matrix(lmax, k("grad_TT")[:lmax + 1])
    est = lensing(lmax, Cg, inverse_filter(Ct, lmin, lmax, lmax, joint=False), "T", Lmax=max(Ls))
    lb = LensingBiases(est, est, Ct, Cg, Lmax=max(Ls))
    t0 = time.time()
    N0u = lb.N0u().real
    two = lb.N1u(k("pp"), **c["kw"]).real
    t2 = time.time() - t0
    one = lb.N1u(k("pp"), Lswitch=2, beta_hi=np.radians(8), rk_hi=np.radians(12)).real
    print(f"{name}: T {lmin}-{lmax}, {c['nlev']:.2f} muK-arcmin, {c['fwhm']:g}' beam; qescov {tq:.0f}s for "
          f"{len(Ls)} L, this code {t2:.0f}s for all L <= {max(Ls)}")
    print("      L    N1/N0 qescov   this code / qescov - 1   one run / qescov - 1")
    worst = 0.0
    for L in Ls:
        a, b = two[L] / N0u[L] / ref[L] - 1, one[L] / N0u[L] / ref[L] - 1
        worst = max(worst, abs(a))
        print(f"   {L:5d}  {ref[L]:+.6e}   {a:+.1e}                  {b:+.1e}")
    print(f"   worst {worst:.1e}: {'pass' if worst < c['tol'] else 'FAIL'} (tolerance {c['tol']:g})")
    return worst < c["tol"]


T0_TRIANGLES = {40: [(40, 40), (100, 100), (300, 300), (800, 800), (800, 780), (1000, 1000)],
                100: [(100, 100), (200, 200), (200, 120), (600, 600)], 300: [(300, 300), (500, 400), (800, 800)]}


def run_t0(lmin=100, lmax=1500, nlev=5.0, fwhm=1.0, tol=5e-3, tol_low=1e-2):
    """Flat-sky T0 / full-sky qescov - 1, within tol (tol_low if all L < 100)"""
    from ducc0.misc import wigner3j_int
    from qescov import tMatrixTT
    s = spectra.camb_spectra(max(3000, 2 * lmax))
    grad, lensed = (np.asarray(s[n][:lmax + 1], dtype=float) for n in ("grad_TT", "len_TT"))
    l = np.arange(lmax + 1.0)
    sig = np.radians(fwhm / 60) / np.sqrt(8 * np.log(2))
    q = tMatrixTT(nlev_t=nlev, beam_fwhm=fwhm, lmin_ivf=lmin, lmax_ivf=lmax, lmax_qlm=2 * lmax, cl_tt_kernel=grad,
                  cl_tt_filter=lensed)
    R = q.response()
    Ct = teb_matrix(lmax, lensed + np.radians(nlev / 60) ** 2 * np.exp(l * (l + 1) * sig ** 2))
    Cg = teb_matrix(lmax, grad)
    est = lensing(lmax, Cg, inverse_filter(Ct, lmin, lmax, lmax, joint=False), "T", Lmax=lmax)
    fk = FlatKernels(est, Ctot=Ct, Cresp=Cg)
    ok = True
    for c, pairs in T0_TRIANGLES.items():
        t = q.t_matrix_row(c, Lmax=max(max(p) for p in pairs))
        for a, b in pairs:
            m, w = wigner3j_int(b, c, 0, 0)
            g = np.sqrt((2 * a + 1) * (2 * b + 1) * (2 * c + 1) / (4 * np.pi)) * w[a - int(m)]
            full = t[a, b] / (R[a] * R[b] * R[c]) / g
            d = fk.T0(a, b, c) / full - 1
            ok &= abs(d) < (tol if max(a, b) >= 100 else tol_low)
            print(f"   T0({a}, {b}, {c})  full sky {full:+.4e}   flat / full - 1 {d:+.1e}")
    return bool(ok)


@pytest.mark.slow
def test_qescov_t0():
    pytest.importorskip("qescov")
    pytest.importorskip("camb")
    assert run_t0()


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CONFIGS))
def test_qescov(name):
    pytest.importorskip("qescov")
    pytest.importorskip("camb")
    assert run(name)


if __name__ == "__main__":
    ok = [run_t0() if name == "t0" else run(name) for name in sys.argv[1:] or ["t0", "litebird13", "cut100", "cut2"]]
    sys.exit(0 if all(ok) else 1)
