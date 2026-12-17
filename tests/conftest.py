import numpy as np
import pytest

from qebias import inverse_filter, lensing, spectra


@pytest.fixture(scope="session")
def cmb():
    """CAMB spectra to lmax 3000 (cached in the qebias cache directory after the first run)."""
    pytest.importorskip("camb")
    return spectra.camb_spectra(3000)


def setup(cmb, lmax, lmin=2, delta=6.0, fwhm=1.4):
    """Ctot, Cg, clpp (to 2 lmax) and a builder est(fields, curl) of inverse-variance filtered lensing estimators."""
    NT = spectra.white_noise(delta, fwhm, lmax)
    Ctot, Cg = spectra.matrices(cmb, lmax, NT, 2 * NT)
    clpp = np.asarray(cmb["pp"])[:2 * lmax + 1]

    def est(fields, curl=False, Lmax=None):
        F = inverse_filter(Ctot, lmin, lmax, lmax, joint=(fields == "TEB"))
        return lensing(lmax, Cg, F, fields, Lmax=2 * lmax if Lmax is None else Lmax, curl=curl)
    return Ctot, Cg, clpp, est
