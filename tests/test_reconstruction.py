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
