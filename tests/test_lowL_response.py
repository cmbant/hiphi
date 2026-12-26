"""Full-sky responses at the lowest multipoles (L = 1, 2, 3) at a realistic lmax against a direct harmonic 3j sum
(the formula of test_perp.test_fullsky_response_perp_vs_3j without perpendicular spectra, with ducc0's Wigner 3j
recursion so that it runs at lmax of hundreds).  FullSkyBiases evaluates L = 1 by its own harmonic sum (the real-space
quadrature leaves roundoff of ~1e-7 of the L = 2 response, large where R_1 is small: lensing TB, about 1e-4 of its
L = 2 value, and the curl dipole, zero for T and E-E but not for EB, TB, TE: a curl dipole is a rigid rotation plus a
polarization rotation by an angle proportional to cos(theta)); L = 2, 3 test the quadrature.  The dense map-level
reference (test_dense) confirms the nonzero polarization curl dipole at lmax 4."""
import numpy as np
import pytest

from conftest import setup
from hiphi import FullSkyBiases, inverse_filter, lensing

ducc0 = pytest.importorskip("ducc0")


def _w3j(j1, j2, j3, m1, m2, m3):
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3 or not abs(j2 - j3) <= j1 <= j2 + j3:
        return 0.0
    lo, v = ducc0.misc.wigner3j_int(j2, j3, m2, m3)
    i = j1 - lo
    return float(v[i]) if 0 <= i < len(v) else 0.0


def direct_response(e, Cg, Ls, lmax, curl=False):
    from test_perp import _c_mp_x
    Cp = np.zeros_like(Cg)
    up = lambda l, s: np.sqrt(max((l - s) * (l + s + 1.0), 0.0))  # noqa: E731
    dn = lambda l, s: -np.sqrt(max((l + s) * (l - s + 1.0), 0.0))  # noqa: E731
    out = []
    for L in Ls:
        aL = 0.5 * np.sqrt(L * (L + 1.0))
        R = 0.0j
        for t in e.terms:
            sA, sB, S = t.A.s, t.B.s, t.S
            cWA, cWB = e.cW(t.A), e.cW(t.B)
            for l1 in range(abs(sA), lmax + 1):
                for l2 in range(max(abs(sB), abs(L - l1)), min(lmax, L + l1) + 1):
                    gs = (-1.0) ** S * _w3j(L, l1, l2, S, -sA, -sB)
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
                            mm1 = aL * _w3j(L, l1, l2, -1, a, 1 - a) * dn(l2, a)
                            mp1 = aL * _w3j(L, l1, l2, 1, a, -1 - a) * up(l2, a)
                            d1 = (1j * (mm1 * cm1 + mp1 * cp1)) if curl else (mm1 * cm1 - mp1 * cp1)
                            cm2, cp2 = _c_mp_x(b, a, Cg, Cp, l1)
                            mm2 = aL * _w3j(L, l2, l1, -1, b, 1 - b) * dn(l1, b)
                            mp2 = aL * _w3j(L, l2, l1, 1, b, -1 - b) * up(l1, b)
                            d2 = (1j * (mm2 * cm2 + mp2 * cp2)) if curl else (mm2 * cm2 - mp2 * cp2)
                            val += wa[l1] * wb[l2] * ((-1.0) ** (L + l1 + l2) * d1 + d2)
                    R += t.h[L] * (2 * l1 + 1) * (2 * l2 + 1) / (4 * np.pi) * gs * val
        out.append(R)
    return np.array(out)


@pytest.mark.slow
@pytest.mark.parametrize("pairs,curl,tol1", [("TB", False, 1e-8), ("EE", False, 1e-8), ("TT", False, 1e-8),
                                             ("EB", True, 1e-8), ("TE", True, 1e-8), ("TT", True, None),
                                             ("EE", True, None)])
def test_lowL_response_vs_3j(cmb, pairs, curl, tol1, lmax=500):
    Ctot, Cg, _, _ = setup(cmb, lmax)
    e = lensing(lmax, Cg, inverse_filter(Ctot, 2, lmax, lmax, joint=False), "TEB", Lmax=10, curl=curl, pairs=pairs)
    Ls = [1, 2, 3]
    ref = direct_response(e, Cg, Ls, lmax, curl=curl)
    got = FullSkyBiases(e, e, Ctot, Cg, 10).response(curl=curl)[Ls]
    scale = np.abs(ref[1:]).max()
    assert np.abs(got[1:] - ref[1:]).max() < 1e-6 * scale
    if tol1 is None:        # curl dipole: a rigid rotation, plus a polarization rotation that E-E cannot see
        assert abs(ref[0]) < 1e-12 * scale and abs(got[0]) < 1e-12 * scale
    else:
        assert abs(got[0] - ref[0]) < tol1 * abs(ref[0])


def test_curl_dipole_structural_zeros(cmb):
    """The curl dipole response of the E-E and B-B (and T) estimators vanishes by symmetry: the exact L = 1 sum must
    return 0, not roundoff that the normalization would divide by (lmax 50 gave N0[1] ~ 1e52 before the guard); the
    EB curl dipole is nonzero and finite."""
    import hiphi
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=2, lmax_T=50, lmax_P=50)
    for pairs in ("EE", "BB", "TT"):
        rec = hiphi.Reconstruction(exp, "TEB", curl=True, spec=cmb, Lmax=10, pairs=pairs)
        assert rec.response()[1] == 0 and rec.N0()[1] == 0 and rec.cross(rec).N0()[1] == 0, pairs
    eb = hiphi.Reconstruction(exp, "EB", curl=True, spec=cmb, Lmax=10)
    assert abs(eb.response()[1]) > 1e-3 * abs(eb.response()[2]) and np.isfinite(eb.N0()[1]) and eb.N0()[1] > 0
