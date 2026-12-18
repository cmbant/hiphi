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
    flat = FlatSkyBiases(e, e, Ctot, Cg, Cperp=Cp).N1u_points(Ls, clpp) / FlatSkyBiases(e, e, Ctot, Cg).N1u_points(Ls, clpp) - 1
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
@pytest.mark.parametrize("fields,joint,use_eb,use_tb", [
    ("EB", False, True, False),
    ("TEB", True, True, True),
    ("TEB", True, False, True),
])
def test_flat_vs_qe(cmb, fields, joint, use_eb, use_tb):
    sys.path.insert(0, QE_DIR)
    from qe import QE, cross  # noqa: F401
    from spectra import Experiment as PExp
    lmax = 800
    NT, NP = spectra.white_noise(3.0, 3.0, lmax), spectra.white_noise(3.0 * np.sqrt(2), 3.0, lmax)
    Ctot, Cg, Cp = spectra.matrices(cmb, lmax, NT, NP, perp=True)
    if not use_eb:
        Cp[:, 1, 2] = Cp[:, 2, 1] = 0
    if not use_tb:
        Cp[:, 0, 2] = Cp[:, 2, 0] = 0
    q = QE(PExp("toy", 3.0, 3.0, lmin=30, lmax_T=lmax, lmax_P=lmax), fields=fields, nr=400, nphi=384,
           spec={k: np.asarray(v) for k, v in cmb.items()}, f2="grad")
    q._perp = dict(PP_perp=(2 * np.asarray(cmb["perp_EB"]) if use_eb else np.zeros_like(cmb["perp_EB"])),
                   TP_perp=(np.asarray(cmb["perp_TB"]) if use_tb else np.zeros_like(cmb["perp_TB"])))
    from qebias import inverse_filter, lensing
    e = lensing(lmax, Cg, inverse_filter(Ctot, 30, lmax, lmax, joint=joint), fields)
    L = 300
    Lv, l = np.array([float(L), 0.0]), q.lv
    g = q.g(l, Lv)
    ref = q._int(np.einsum("nij,nij->n", g, q.f_perp(l, Lv - l))) / q._int(np.einsum("nij,nij->n", g, q.f(l, Lv - l)))
    d = (FlatSkyBiases(e, e, Ctot, Cg, Cperp=Cp).response([L]) / FlatSkyBiases(e, e, Ctot, Cg).response([L]) - 1).real
    assert abs(d[0] - ref) < 0.02 * abs(ref)


def _c_mp_x(s, t, Cg, Cp, l):
    """(C^-(s,t), C^+(s,t)) in qebias's _sX convention from full_sky_lensed_gradient_spectra.tex Eqs. (14)-(15)."""
    tt, ee, bb, te = Cg[l, 0, 0], Cg[l, 1, 1], Cg[l, 2, 2], Cg[l, 0, 1]
    eb_p, tb_p = Cp[l, 1, 2], Cp[l, 0, 2]
    if (s, t) == (0, 0):
        cpar, cperp = tt, 0.0
    elif (s, t) in ((2, -2), (-2, 2)):
        cpar, cperp = ee + bb, 0.0
    elif (s, t) == (2, 2):
        cpar, cperp = ee - bb, 2.0 * eb_p
    elif (s, t) == (-2, -2):
        cpar, cperp = ee - bb, -2.0 * eb_p
    elif (s, t) in ((2, 0), (0, 2)):
        cpar, cperp = te, tb_p
    else:
        cpar, cperp = te, -tb_p
    sgn = -1.0 if ((s == 0) != (t == 0)) else 1.0
    return sgn * (cpar + cperp), sgn * (cpar - cperp)


def test_fullsky_response_perp_vs_3j(cmb, lmax=8):
    """Independent harmonic Wigner-3j check of FullSkyBiases.response with Cperp (both perp_EB and perp_TB,
    lensing and curl) directly from full_sky_lensed_gradient_spectra.tex Eqs. (9)-(15)."""
    from sympy.physics.wigner import wigner_3j
    cache = {}

    def w3j(j1, j2, j3, m1, m2, m3):
        if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3 or j3 < abs(j1 - j2) or j3 > j1 + j2:
            return 0.0
        k = (int(j1), int(j2), int(j3), int(m1), int(m2), int(m3))
        if k not in cache:
            cache[k] = float(wigner_3j(*k))
        return cache[k]

    up = lambda l, s: np.sqrt(max((l - s) * (l + s + 1.0), 0.0))  # noqa: E731
    dn = lambda l, s: -np.sqrt(max((l + s) * (l - s + 1.0), 0.0))  # noqa: E731

    Ctot, Cg, _, est = setup(cmb, lmax)
    Cp_eb = np.zeros_like(Cg)
    Cp_eb[:, 1, 2] = Cp_eb[:, 2, 1] = 0.25 * Cg[:, 1, 1]
    Cp_tb = np.zeros_like(Cg)
    Cp_tb[:, 0, 2] = Cp_tb[:, 2, 0] = 0.25 * Cg[:, 0, 1]
    Ls = [2, 3, 5, 8]

    for Cp in (Cp_eb, Cp_tb, Cp_eb + Cp_tb):
        for fields, curl in (("EB", False), ("TEB", False), ("TEB", True)):
            e = est(fields, curl)
            r0 = FullSkyBiases(e, e, Ctot, Cg).response(curl=curl)[Ls]
            r_qb = FullSkyBiases(e, e, Ctot, Cg, Cperp=Cp).response(curl=curl)[Ls]
            r_3j = np.zeros(len(Ls), complex)
            for iL, L in enumerate(Ls):
                aL = 0.5 * np.sqrt(L * (L + 1.0))
                R = 0.0j
                for t in e.terms:
                    hL = t.h[L]
                    sA, sB, S = t.A.s, t.B.s, t.S
                    cWA, cWB = e.cW(t.A), e.cW(t.B)
                    for l1 in range(abs(sA), lmax + 1):
                        for l2 in range(max(abs(sB), abs(L - l1)), min(lmax, L + l1) + 1):
                            gs = (-1.0) ** S * w3j(L, l1, l2, S, -sA, -sB)
                            if gs == 0.0:
                                continue
                            val = 0.0j
                            for a, wa in cWA.items():
                                if wa[l1] == 0 or l1 < abs(a):
                                    continue
                                for b, wb in cWB.items():
                                    if wb[l2] == 0 or l2 < abs(b):
                                        continue
                                    cm1, cp1 = _c_mp_x(a, b, Cg, Cp, l2)
                                    mm1 = aL * w3j(L, l1, l2, -1, a, 1 - a) * dn(l2, a)
                                    mp1 = aL * w3j(L, l1, l2, 1, a, -1 - a) * up(l2, a)
                                    d1 = (1j * (mm1 * cm1 + mp1 * cp1)) if curl else (mm1 * cm1 - mp1 * cp1)
                                    cm2, cp2 = _c_mp_x(b, a, Cg, Cp, l1)
                                    mm2 = aL * w3j(L, l2, l1, -1, b, 1 - b) * dn(l1, b)
                                    mp2 = aL * w3j(L, l2, l1, 1, b, -1 - b) * up(l1, b)
                                    d2 = (1j * (mm2 * cm2 + mp2 * cp2)) if curl else (mm2 * cm2 - mp2 * cp2)
                                    val += wa[l1] * wb[l2] * ((-1.0) ** (L + l1 + l2) * d1 + d2)
                            R += hL * (2 * l1 + 1) * (2 * l2 + 1) / (4 * np.pi) * gs * val
                r_3j[iL] = R
            assert np.abs(r_qb - r_3j).max() < 1e-11 * np.abs(r_qb).max()
            if fields == "TEB" or Cp is Cp_eb:
                assert np.abs(r_qb - r0).max() > 1e-4 * np.abs(r0).max()


def test_fullsky_n1_perp_vs_dense_3j(cmb, lmax=4):
    """Independent dense harmonic-3j trace check of FullSkyBiases (response, N1u_exact, N1u_lowL, N1u)
    with Cperp (both perp_EB and perp_TB, lensing, curl, perp_weights, and cross-spectrum)."""
    from sympy.physics.wigner import wigner_3j
    from test_dense import DOFs, Q_matrices, phi_dofs
    from qebias import inverse_filter, lensing

    cache = {}

    def w3j(j1, j2, j3, m1, m2, m3):
        if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3 or j3 < abs(j1 - j2) or j3 > j1 + j2:
            return 0.0
        k = (int(j1), int(j2), int(j3), int(m1), int(m2), int(m3))
        if k not in cache:
            cache[k] = float(wigner_3j(*k))
        return cache[k]

    up = lambda l, s: np.sqrt(max((l - s) * (l + s + 1.0), 0.0))  # noqa: E731
    dn = lambda l, s: -np.sqrt(max((l + s) * (l - s + 1.0), 0.0))  # noqa: E731

    Lp = 2 * lmax
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    Cp = np.zeros_like(Cg)
    Cp[:, 1, 2] = Cp[:, 2, 1] = 0.3 * Cg[:, 1, 1]
    Cp[:, 0, 2] = Cp[:, 2, 0] = 0.3 * Cg[:, 0, 1]

    dofs = DOFs(lmax)
    T, E, B = (dofs.full_basis(k) for k in range(3))
    M = {0: np.conj(T), 2: -0.5 * np.conj(E) + 0.5j * np.conj(B), -2: -0.5 * np.conj(E) - 0.5j * np.conj(B)}
    phis = phi_dofs(Lp)
    R_phi = []
    for (La, Ma, _), phi_arr in phis:
        Rm = np.zeros((dofs.n, dofs.n), complex)
        aL = 0.5 * np.sqrt(La * (La + 1.0))
        for M_phi in ([0] if Ma == 0 else [Ma, -Ma]):
            coeff = np.conj(phi_arr[La, Lp + M_phi])
            for l1 in range(lmax + 1):
                for l2 in range(abs(La - l1), min(lmax, La + l1) + 1):
                    pref = np.sqrt((2 * La + 1) * (2 * l1 + 1) * (2 * l2 + 1) / (4 * np.pi))
                    par = (-1.0) ** (La + l1 + l2)
                    for m1 in range(-l1, l1 + 1):
                        m2 = -M_phi - m1
                        if abs(m2) > l2:
                            continue
                        wm = w3j(La, l1, l2, M_phi, m1, m2)
                        if wm == 0.0:
                            continue
                        for a in (0, 2, -2):
                            if l1 < abs(a):
                                continue
                            ma = M[a][l1, lmax + m1]
                            if not np.any(ma):
                                continue
                            for b in (0, 2, -2):
                                if l2 < abs(b):
                                    continue
                                mb = M[b][l2, lmax + m2]
                                if not np.any(mb):
                                    continue
                                cm1, cp1 = _c_mp_x(a, b, Cg, Cp, l2)
                                d1 = aL * (w3j(La, l1, l2, -1, a, 1 - a) * dn(l2, a) * cm1
                                           - w3j(La, l1, l2, 1, a, -1 - a) * up(l2, a) * cp1)
                                cm2, cp2 = _c_mp_x(b, a, Cg, Cp, l1)
                                d2 = aL * (w3j(La, l2, l1, -1, b, 1 - b) * dn(l1, b) * cm2
                                           - w3j(La, l2, l1, 1, b, -1 - b) * up(l1, b) * cp2)
                                val = coeff * pref * wm * (par * d1 + d2)
                                if val != 0:
                                    Rm += val * np.outer(ma, mb)
        R_phi.append(Rm.real)
    R_phi = np.array(R_phi)
    w_a = clpp[np.array([a[0][0] for a in phis])]

    F_gmv = inverse_filter(Ctot, 2, lmax, lmax, joint=True)
    e_eb = est("EB")
    e_teb = est("TEB")
    e_cur = est("TEB", True)
    e_pw = lensing(lmax, Cg, F_gmv, "TEB", Lmax=2 * lmax, Cperp=Cp)
    Qs = {id(e): Q_matrices(e, dofs, 2 * lmax)[0] for e in (e_eb, e_teb, e_cur, e_pw)}

    for x, y in ((e_eb, e_eb), (e_teb, e_teb), (e_cur, e_cur), (e_pw, e_pw), (e_eb, e_teb)):
        Qx, Qy = Qs[id(x)], Qs[id(y)]
        N1_ref = np.zeros(2 * lmax + 1, complex)
        for L in range(1, 2 * lmax + 1):
            A = np.einsum("ij,ajk->aik", Qx[L, 2 * lmax], R_phi)
            B = np.einsum("ij,ajk->aik", np.conj(Qy[L, 2 * lmax]), R_phi)
            N1_ref[L] = 2 * np.einsum("a,aik,aki->", w_a, A, B)
        fb = FullSkyBiases(x, y, Ctot, Cg, Cperp=Cp)
        L = slice(1, 2 * lmax + 1)
        sc = np.abs(N1_ref[L]).max()
        assert np.abs(fb.N1u_exact(clpp)[L] - N1_ref[L]).max() < 1e-11 * sc
        assert np.abs(fb.N1u_lowL(clpp, 5)[1:6] - N1_ref[1:6]).max() < 1e-11 * np.abs(N1_ref[1:6]).max()
        fast = fb.N1u(clpp, beta_max=np.pi, taper=0, Lsplit=None, os_=64, margin=10 ** 6)
        assert np.abs(fast[L] - N1_ref[L]).max() < 1e-8 * sc
