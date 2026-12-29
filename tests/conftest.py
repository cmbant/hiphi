import numpy as np
import pytest

from hiphi import inverse_filter, lensing, spectra


@pytest.fixture(scope="session")
def cmb():
    """CAMB spectra to lmax 3000 (cached in the hiphi cache directory after the first run)."""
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


def _skip_without_camb(item):
    """Skips the tests that calculate spectra where CAMB is not installed."""
    try:
        return (yield)
    except ModuleNotFoundError as e:
        if e.name != "camb":
            raise
        pytest.skip("needs CAMB")


pytest_runtest_setup = pytest_runtest_call = pytest.hookimpl(wrapper=True)(_skip_without_camb)
