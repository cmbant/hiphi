import numpy as np
import pytest

from qebias import spectra

camb = pytest.importorskip("camb")


def test_camb_lmax():
    """CAMB parameters for lmax give lensed and gradient spectra to lmax; parameters for less are refused."""
    pars = camb.set_params(H0=67.5, ombh2=0.022, omch2=0.122, As=2.1e-9, ns=0.965, lmax=800)
    assert spectra.camb_accurate_lmax(pars) == 800
    with pytest.raises(ValueError, match="set_for_lmax"):
        spectra.camb_spectra(900, pars=pars)
    s = spectra.camb_spectra(800, pars=pars)
    for k in ("len_TT", "len_EE", "len_BB", "grad_TT", "grad_EE", "grad_TE"):
        assert len(s[k]) == 801 and np.all(np.abs(s[k][100:]) > 0), k
