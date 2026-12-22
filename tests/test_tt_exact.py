"""Full-sky TT response and N1 against the exact m-block calculation of the curved_sky_n1 prototype (PR 1)."""
import os
import sys

import numpy as np
import pytest

from qebias import FullSkyBiases as Biases
from qebias.estimators import lensing, teb_matrix

if "CURVED_N1_REF" in os.environ:                     # directory of the prototype
    sys.path.insert(0, os.environ["CURVED_N1_REF"])
curved_n1 = pytest.importorskip("curved_n1")
n1_tt, toy_spectra = curved_n1.n1_tt, curved_n1.toy_spectra


def run(lmax=12, lpmax=14, Ls=(1, 2, 3, 7, 12, 20)):
    rng = np.random.default_rng(5)
    f, cw, c, cpp = toy_spectra(lmax, lpmax)
    cw = cw * rng.uniform(0.8, 1.2, len(cw))          # weights differ from the response spectrum
    est = lensing(lmax, teb_matrix(lmax, TT=cw), teb_matrix(lmax, TT=f), "T")
    ctot = np.where(f > 0, 1 / np.where(f > 0, f, 1), 0)
    b = Biases(est, est, teb_matrix(lmax, TT=ctot), teb_matrix(lmax, TT=c))
    R = b.response()
    n1u = b.N1u_exact(cpp, Lpmax=lpmax)              # the toy lens spectrum stops at lpmax < 2 lmax
    n1s = b.N1u_exact_S(cpp, Lpmax=lpmax)
    n1t = b.N1u(cpp, beta_max=np.pi, taper=0, os_=64, margin=10 ** 6, Lpmax=lpmax)
    n1m, M = b.N1u(cpp, beta_max=np.pi, taper=0, os_=64, margin=10 ** 6, matrix=True, Lpmax=lpmax)
    print("matrix mode vs direct:", np.abs(n1m / n1t - 1)[1:2 * lmax].max())
    print('table/C version (no truncation) vs J version:', np.abs(n1t / n1u - 1)[1:2 * lmax].max())
    print('S-kernel version vs J version:', np.abs(n1s / n1u - 1)[1:2 * lmax].max())
    print("max |Im R|, |Im N1u|:", np.abs(R.imag).max(), np.abs(n1u.imag).max() / np.abs(n1u.real).max())
    worst = 0
    for L in Ls:
        ref, info = n1_tt(L, f, cw, c, cpp, return_info=True)
        mine = (n1u[L] / R[L] ** 2).real
        print(f"L={L:3d}  1/R {1 / R[L].real: .8e}  A_ref {info['A']: .8e}   N1 {mine: .8e}  ref {ref: .8e}"
              f"  rel {mine / ref - 1: .2e}")
        worst = max(worst, abs(mine / ref - 1), abs(1 / R[L].real / info['A'] - 1))
    return worst


if __name__ == "__main__":
    print("worst relative difference:", run())


def test_tt_exact():
    assert run() < 1e-8
