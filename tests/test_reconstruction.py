"""High-level Reconstruction: normalization by the true response, consistency with the low-level classes."""
import numpy as np

import qebias as qb


def test_reconstruction(cmb):
    exp = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    rec = qb.Reconstruction(exp, "TEB", spec=cmb)
    rec0 = qb.Reconstruction(exp, "TEB", spec=cmb, perp=False)
    L = np.arange(2, 600)
    # without perp the weights are the response: N0 = 1 / R (kappa normalization)
    assert np.abs(rec0.N0()[L] / (qb.norm_factor(L, "kappa") / rec0.response()[L].real) - 1).max() < 1e-10
    # with perp the response, not N0u, normalizes; the difference is small
    d = rec.response()[L].real / rec0.response()[L].real - 1
    assert 1e-6 < np.abs(d).max() < 1e-2
    # optimal weights including perp restore N0 = 1 / R
    recp = qb.Reconstruction(exp, "TEB", spec=cmb, perp_weights=True)
    assert np.abs(recp.N0()[L] / (qb.norm_factor(L, "kappa") / recp.response()[L].real) - 1).max() < 1e-9


def test_reconstruction_options(cmb):
    import pytest
    from qebias import spectra
    exp = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=100, lmax_P=400)
    rT = qb.Reconstruction(exp, "T", spec=cmb)
    assert rT.lmax == 100 and rT.Lmax == 200
    # perp weights without perp in the response: the weights still carry perp
    a = qb.Reconstruction(exp, "EB", spec=cmb, perp=False, perp_weights=True)
    b = qb.Reconstruction(exp, "EB", spec=cmb, perp=False)
    assert a.Cperp is None
    wa, wb = (r.est.terms[0].B.w for r in (a, b))
    assert max(np.abs(np.asarray(wa[k]) - np.asarray(wb.get(k, 0))).max() for k in wa) > 0
    # N2 with float multipoles and N2u keywords
    v = rT.N2(np.array([50.0]), dl=50.0, nq=(4, 8), quadrant=False, qmin=4.0)
    assert np.isfinite(v).all()
    with pytest.raises(ValueError):
        qb.norm_factor(10, "kap")
    with pytest.raises(ValueError):
        spectra.matrices(cmb, 10, response="unlensed")
    assert spectra._version_tuple("2.0.5rc1") == (2, 0, 5) and spectra._version_tuple("2.1") == (2, 1, 0)
    with pytest.raises(ValueError):
        qb.Reconstruction(exp, "EB", spec=cmb, weights="unl", perp_weights=True)
    with pytest.raises(ValueError):
        rT.N2([rT.Lmax + 1])
    with pytest.raises(ValueError):
        qb.Reconstruction(exp, "TE", spec=cmb)
