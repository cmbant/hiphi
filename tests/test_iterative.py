"""Partially delensed spectra (spectra.CambLensing) and the iterated N0 (iterative_N0).  Against plancklens
(n0s.get_N0_iter, which uses lensed rather than lensed-gradient spectra in the response) the iterated N0 agrees to
1e-4 with the same response spectra (checked separately; plancklens is not a requirement)."""
import numpy as np
import pytest

import qebias as qb
from qebias import spectra

pytest.importorskip("camb")


@pytest.mark.slow
def test_iterative_N0():
    c = spectra.CambLensing(3500)
    s0 = c.spectra(gradgrad=False)
    s1 = c.spectra(clpp_res=s0["pp"], gradgrad=False)        # residual = full lensing: the lensed spectra again
    for k in ("len_TT", "len_EE", "len_BB", "grad_TT", "grad_EE"):
        assert np.abs(s1[k][2:3000] / s0[k][2:3000] - 1).max() < 1e-10
    s2 = c.spectra(clpp_res=np.zeros(4001), gradgrad=False)   # delensed to L = 4000: B modes nearly gone
    assert s2["len_BB"][100] < 0.02 * s0["len_BB"][100]
    exp = qb.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=1000, lmax_P=1000)
    N0s, rec = qb.iterative_N0(exp, "EB", n_iter=2, camb=c)
    plain = qb.Reconstruction(exp, "EB", spec=s0).N0()
    L = np.arange(2, 2001)
    assert np.abs(N0s[0][L] / plain[L] - 1).max() < 1e-12
    Li = np.arange(2, 1801)                                      # (not the band edge L -> 2 lmax)
    r = [n[Li].real / N0s[0][Li].real for n in N0s]
    assert np.all(r[1] < 1) and np.all(r[2] <= r[1] + 1e-12) and r[2][:100].max() < 0.7
    assert "pp_res" in rec.spec and np.all(rec.spec["pp_res"][2:2001] < s0["pp"][2:2001])
