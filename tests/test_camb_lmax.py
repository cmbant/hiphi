import numpy as np
import pytest

from qebias import spectra

camb = pytest.importorskip("camb")


def test_camb_lmax():
    """camb_spectra refuses CAMB parameters that do not give accurate lensed spectra to max(lmax, CAMB_LMIN)."""
    fid = dict(H0=67.5, ombh2=0.022, omch2=0.122, As=2.1e-9, ns=0.965)
    low = camb.set_params(**fid, lmax=2000)
    assert spectra.camb_accurate_lmax(low) == 2000
    with pytest.raises(ValueError, match="set_for_lmax"):
        spectra.camb_spectra(800, pars=low)             # lensing to 2000 only: below CAMB_LMIN = 2500
    pars = camb.set_params(**fid, lmax=2600)
    with pytest.raises(ValueError, match="set_for_lmax"):
        spectra.camb_spectra(2700, pars=pars)
    s = spectra.camb_spectra(800, pars=pars)
    for k in ("len_TT", "len_EE", "len_BB", "grad_TT", "grad_EE", "grad_TE"):
        assert len(s[k]) == 801 and np.all(np.abs(s[k][100:]) > 0), k
    with pytest.raises(ValueError, match="cannot pass both"):
        spectra.camb_spectra(800, pars=pars, H0=70.0)
