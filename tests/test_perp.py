"""Perpendicular gradient spectra in the lens response: the full-sky kernels (C_par +/- i C_perp on the lowering and
raising kernels) against the flat-sky response vectors l C_par + l_perp C_perp at high L, for the response to phi and
to the curl, and N1; and the flat-sky correction against lensing_bispectrum/code/qe.py (whose convention is checked
against lensed maps) when that code is present."""
import os
import sys

import numpy as np
import pytest

from conftest import setup
from qebias import FlatSkyBiases, FullSkyBiases, spectra

QE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "lensing_bispectrum", "code")


@pytest.fixture(scope="module")
def pol(cmb):
    lmax = 500
    Ctot, Cg, clpp, est = setup(cmb, lmax, lmin=30, delta=3.0, fwhm=3.0)
    _, _, Cp = spectra.matrices(cmb, lmax, perp=True)
    return Ctot, Cg, Cp, clpp, est


@pytest.mark.parametrize("fields,curl", [("EB", False), ("TEB", False), ("EB", True), ("TEB", True)])
def test_response_full_vs_flat(pol, fields, curl):
    Ctot, Cg, Cp, clpp, est = pol
    e = est(fields, curl)
    Ls = [150, 400]
    d_flat = (FlatSkyBiases(e, e, Ctot, Cg, Cperp=Cp).response(Ls, curl=curl)
              / FlatSkyBiases(e, e, Ctot, Cg).response(Ls, curl=curl) - 1).real
    r1, r0 = FullSkyBiases(e, e, Ctot, Cg, Cperp=Cp).response(curl=curl), FullSkyBiases(e, e, Ctot, Cg).response(curl=curl)
    d_full = (r1[Ls] / r0[Ls] - 1).real
    assert np.all(np.abs(d_full) > 1e-5)                       # a real effect, of definite sign
    assert np.abs(d_full - d_flat).max() < 0.02 * np.abs(d_full).max()


def test_n1_full_vs_flat(pol):
    Ctot, Cg, Cp, clpp, est = pol
    e = est("EB")
    Ls = [200]
    full = FullSkyBiases(e, e, Ctot, Cg, Cperp=Cp).N1u(clpp)[Ls] / FullSkyBiases(e, e, Ctot, Cg).N1u(clpp)[Ls] - 1
    flat = FlatSkyBiases(e, e, Ctot, Cg, Cperp=Cp).N1u(Ls, clpp) / FlatSkyBiases(e, e, Ctot, Cg).N1u(Ls, clpp) - 1
    assert abs(full[0]) > 1e-4 and abs(full[0] - flat[0]) < 0.02 * abs(full[0])


def test_n1_lowL_vs_exact_perp(cmb, lmax=10):
    """The exact low-L rows and the untruncated two-centre N1 with the perpendicular spectra."""
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    Cp = np.zeros_like(Cg)                                      # synthetic, comparable to the gradient spectra
    Cp[:, 1, 2] = Cp[:, 2, 1] = 0.3 * Cg[:, 1, 1]
    Cp[:, 0, 2] = Cp[:, 2, 0] = 0.3 * Cg[:, 0, 1]
    e = est("TEB")
    fb = FullSkyBiases(e, e, Ctot, Cg, Cperp=Cp)
    ref, ref0 = fb.N1u_exact(clpp), FullSkyBiases(e, e, Ctot, Cg).N1u_exact(clpp)
    assert np.abs(ref[2:7] - ref0[2:7]).max() > 1e-3 * np.abs(ref0[2:7]).max()
    v = fb.N1u_lowL(clpp, 6)
    assert np.abs(v[1:7] - ref[1:7]).max() < 1e-10 * np.abs(ref[1:7]).max()


@pytest.mark.skipif(not os.path.exists(os.path.join(QE_DIR, "qe.py")), reason="lensing_bispectrum/code not present")
def test_flat_vs_qe(cmb):
    sys.path.insert(0, QE_DIR)
    from qe import QE, cross  # noqa: F401
    from spectra import Experiment as PExp
    lmax = 800
    NT, NP = spectra.white_noise(3.0, 3.0, lmax), spectra.white_noise(3.0 * np.sqrt(2), 3.0, lmax)
    Ctot, Cg, Cp = spectra.matrices(cmb, lmax, NT, NP, perp=True)
    q = QE(PExp("toy", 3.0, 3.0, lmin=30, lmax_T=lmax, lmax_P=lmax), fields="EB", nr=400, nphi=384,
           spec={k: np.asarray(v) for k, v in cmb.items()})
    q._perp = dict(PP_perp=2 * np.asarray(cmb["perp_EB"]), TP_perp=np.asarray(cmb["perp_TB"]))
    from qebias import inverse_filter, lensing
    e = lensing(lmax, Cg, inverse_filter(Ctot, 30, lmax, lmax, joint=False), "EB")
    L = 300
    Lv, l = np.array([float(L), 0.0]), q.lv
    g = q.g(l, Lv)
    ref = q._int(np.einsum("nij,nij->n", g, q.f_perp(l, Lv - l))) / q._int(np.einsum("nij,nij->n", g, q.f(l, Lv - l)))
    d = (FlatSkyBiases(e, e, Ctot, Cg, Cperp=Cp).response([L]) / FlatSkyBiases(e, e, Ctot, Cg).response([L]) - 1).real
    assert abs(d[0] - ref) < 0.02 * abs(ref)
