"""Identities and limits: N0u = R for the optimal (GMV, inverse-variance) estimator with response weights, on the
full and the flat sky; the curl response of a gradient estimator vanishes; flat-sky response and N0 approach the
full-sky ones at high L."""
import numpy as np

from conftest import setup
from qebias import FlatSkyBiases, FullSkyBiases


def test_n0_equals_response(cmb, lmax=300):
    Ctot, Cg, clpp, est = setup(cmb, lmax, lmin=2)
    # optimal weights: the response spectra equal the weight spectra and the filter is the inverse covariance
    for fields, curl in (("T", False), ("TEB", False), ("TEB", True)):
        e = est(fields, curl)
        b = FullSkyBiases(e, e, Ctot, Cg)
        R, N0 = b.response(curl=curl), b.N0u()
        L = np.arange(2, 2 * lmax - 1)
        assert np.abs(N0[L] - R[L]).max() < 1e-11 * np.abs(R[L]).max(), (fields, curl)
        Rp = b.response(curl=not curl)
        assert np.abs(Rp[L]).max() < 1e-12 * np.abs(R[L]).max()
        fb = FlatSkyBiases(e, e, Ctot, Cg)
        Ls = np.array([20, 100, 300])
        Rf, N0f = fb.response(Ls, curl=curl), fb.N0u(Ls)
        assert np.abs(N0f / Rf - 1).max() < 2e-3, (fields, curl, N0f / Rf - 1)   # band-edge smoothing
        assert np.abs(Rf / R[Ls] - 1).max() < 1e-2, (fields, curl, Rf / R[Ls] - 1)
