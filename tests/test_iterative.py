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
    # MAPLensing.forecast: the IterativeLensing model with the solver's Lmax for the outputs and the delensing
    from qebias.iterative import CurvedPixelNoise, MAPLensing
    mp = MAPLensing(exp, "EB", spec=s0, Lmax=600, sky="flat", n=64, box=np.radians(5.0))
    it = mp.forecast(n_iter=1, camb=c)
    assert it.Lmax == it.Lmax_delens == 600 and len(it.W) == 601 and np.all((it.W[2:] > 0) & (it.W[2:] < 1))
    noise = CurvedPixelNoise.healpix(8, 16, ninv_T=np.full(768, 1e3), fields="T")
    with pytest.raises(ValueError, match="Experiment"):
        MAPLensing(spec=s0, Lmax=16, lmax_unl=20, noise=noise, mf="none").forecast()


@pytest.mark.slow
def test_iterative_N1():
    """IterativeLensing.N1: residual-lens N1 below the quadratic-estimator N1, the matrix (derivative with respect
    to the full C^phiphi at fixed W) contracts to the N1, and N1(clpp=..., flat=True) of Reconstruction."""
    import warnings
    c = spectra.CambLensing(3500)
    exp = qb.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=800, lmax_P=800)
    it = qb.IterativeLensing(exp, "EB", n_iter=2, camb=c, Lmax=1000)
    Ld = it.Lmax_delens                                     # the delensing reconstructions go to 2 lmax = 1600
    assert Ld == 1600 and len(it.N0()) == 1001 and len(it.W) == Ld + 1
    assert np.all(it.clpp_res[Ld + 1:] == it.clpp[Ld + 1:]) and np.all(it.clpp_res[2:Ld + 1] < it.clpp[2:Ld + 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # small-lmax truncation warning of the flat N1
        n1, mat = it.N1(matrix=True, flat=True, beta_max=np.radians(16), rk=np.radians(12))
        qe = it.steps[0].N1(flat=True, beta_max=np.radians(16), rk=np.radians(12)).real
        full = it.N1(lenses="full", flat=True, beta_max=np.radians(16), rk=np.radians(12)).real
    assert np.allclose(it.N1(step=0, flat=True, beta_max=np.radians(16), rk=np.radians(12)).real, qe[:1001])
    L = np.arange(30, 1001)
    assert np.allclose(mat @ it.clpp[:mat.shape[1]], n1, rtol=1e-10, atol=1e-12 * np.abs(n1).max())
    assert np.all(n1[L].real < full[L]) and np.all(n1[L].real < qe[L])
    # N2: step 0 is the quadratic estimator's; the last step has the residual lenses in every spectrum and in the ring
    kw = dict(dl=25.0, nq=(16, 8))
    rec = qb.Reconstruction(exp, "EB", spec=c.spectra(), Lmax=1000)
    assert np.allclose(it.N2([100, 500], step=0, **kw), rec.N2([100, 500], **kw), rtol=1e-8)
    a, b = it.N2([100, 500], **kw), it.N2([100, 500], lenses="full", **kw)
    assert np.allclose(a, it.rec.N2([100, 500], clpp=it.clpp_res, **kw), rtol=1e-12)
    assert np.all(np.abs(a) < 0.5 * np.abs(b)) and "gradgrad" in it.rec.spec
    with pytest.raises(ValueError, match="norm"):
        it.N2([100], norm="Kappa")


def test_unresolved_E():
    """The B modes lensed from unmeasured E: against CAMB's lensed BB, and their effect on N0."""
    from qebias.reconstruction import _UnresolvedB
    cam = spectra.CambLensing(3500)
    s = cam.spectra(gradgrad=False)
    blind = qb.Experiment(delta_T=1e6, fwhm=1.0, lmin=30, lmax_T=800, lmax_P=800)
    b = _UnresolvedB(blind, "EB", s).add(np.zeros(801), s["pp"])        # no E measured: all the lensed B modes
    assert np.max(np.abs(b[2:] / s["len_BB"][2:801] - 1)) < 0.01
    deep = qb.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=800, lmax_P=800)
    kw = dict(n_iter=3, camb=cam, Lmax=800)
    new, old = (qb.IterativeLensing(deep, "EB", unresolved_E=x, **kw) for x in (True, False))
    np.testing.assert_allclose(new.N0(step=0)[2:], old.N0(step=0)[2:], rtol=1e-12)      # the quadratic estimator
    r = new.N0()[[30, 100, 300, 600]] / old.N0()[[30, 100, 300, 600]]
    assert np.all((r > 1.05) & (r < 1.2)), r            # 1.07-1.14
    t = [qb.IterativeLensing(deep, "T", unresolved_E=x, **kw).N0()[2:] for x in (True, False)]
    np.testing.assert_array_equal(*t)                                    # no B modes used
