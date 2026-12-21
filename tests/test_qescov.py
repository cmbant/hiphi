"""
Temperature N1 / N0 against qescov (github.com/carronj/qescov), an independent exact full-sky calculation of the
rows of the n1 matrix by Wigner transforms (optimal TT weights, white noise and a Gaussian beam).

  QESCOV=/path/to/qescov [LENSPYX=/path/to/lenspyx] python tests/test_qescov.py [config ...]

qescov needs a recent lenspyx (lenspyx.wigners.get_thgwg); LENSPYX puts a checkout first on the path. Configurations
(CMB multipoles, noise in muK-arcmin, beam FWHM in arcmin):
  litebird13  2-2000, 1.77, 13'   (noise-damped at lmax: one run is enough)
  cut100      100-1000, 5, 1'     (sharp cuts at both ends)
  cut2        2-1000, 5, 1'       (sharp cut at lmax with high signal to noise: needs exact rows at low L)
For each, this code's N1 (truncated run, exact rows for L <= Lswitch), and a single truncated run with beta_max = 8
deg, rk = 12 deg, are compared with qescov at a few L; the test fails if the former is off by more than the
configuration's tolerance at any of them.
"""
import os
import sys
import time

import numpy as np
import pytest

for env in ("LENSPYX", "QESCOV"):
    if os.environ.get(env):
        sys.path.insert(0, os.environ[env])

from qebias import LensingBiases, inverse_filter, lensing, spectra, teb_matrix  # noqa: E402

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


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CONFIGS))
def test_qescov(name):
    pytest.importorskip("qescov")
    pytest.importorskip("camb")
    assert run(name)


if __name__ == "__main__":
    ok = [run(name) for name in sys.argv[1:] or ["litebird13", "cut100", "cut2"]]
    sys.exit(0 if all(ok) else 1)
