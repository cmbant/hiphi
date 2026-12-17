"""Full-sky responses against plancklens.qresp (github.com/carronj/plancklens) when it is importable (PLANCKLENS: a
directory to append to sys.path): T and polarization with separate filters, GMV lensing and curl."""
import os
import sys

import numpy as np
import pytest

import qebias as qb
from qebias import spectra

if os.environ.get("PLANCKLENS"):
    sys.path.append(os.environ["PLANCKLENS"])
qresp = pytest.importorskip("plancklens.qresp")


@pytest.fixture(autouse=True)
def _lenspyx_dtypes(monkeypatch):
    """lenspyx's Wigner helpers pass int64 mval/mstart, which current ducc0 rejects: cast them."""
    try:
        import lenspyx.wigners.wigners as lw
    except ImportError:
        return

    def cast(f):
        def g(*a, **kw):
            for key in ("mval", "mstart"):
                if key in kw:
                    kw[key] = np.asarray(kw[key], dtype=np.uint64)
            return f(*a, **kw)
        return g
    for name in ("alm2leg", "leg2alm"):
        if hasattr(lw, name):
            monkeypatch.setattr(lw, name, cast(getattr(lw, name)))


def test_vs_plancklens(cmb, lmax=600, lmin=30):
    NT = spectra.white_noise(6.0, 1.4, lmax)
    Ctot, Cg = spectra.matrices(cmb, lmax, NT, 2 * NT)
    k = lambda n: np.asarray(cmb[n][:lmax + 1], float)  # noqa: E731
    cls_w = dict(tt=k("grad_TT"), ee=k("grad_EE"), bb=k("grad_BB"), te=k("grad_TE"))
    Ls = np.arange(2, 2 * lmax - 10)
    for joint, cases in ((False, (("ptt", "T", False), ("p_p", "EB", False))),
                         (True, (("p", "TEB", False), ("x", "TEB", True)))):
        F = qb.inverse_filter(Ctot, lmin, lmax, lmax, joint=joint)
        fal = dict(tt=F[:, 0, 0], ee=F[:, 1, 1], bb=F[:, 2, 2], te=F[:, 0, 1])
        for key, fields, curl in cases:
            GG, CC = qresp.get_response(key, lmax, "x" if curl else "p", cls_w, cls_w, fal, lmax_qlm=2 * lmax)[:2]
            ref = (CC if curl else GG)[Ls]
            e = qb.lensing(lmax, Cg, F, fields, curl=curl)
            R = qb.FullSkyBiases(e, e, Ctot, Cg).response(curl=curl)[Ls]
            assert np.abs(R.imag).max() == 0
            assert np.abs(R.real / ref - 1).max() < 1e-5, (key, np.abs(R.real / ref - 1).max())
