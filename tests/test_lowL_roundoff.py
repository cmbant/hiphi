"""Low-L response and N0 for a CMB band far from L: the quadrature roundoff of the small separations is removed."""
import ducc0
import numpy as np
import pytest

from qebias import FullSkyBiases, inverse_filter, lensing, teb_matrix


@pytest.mark.parametrize("fields", ["T", "TEB"])
def test_low_L_against_3j(fields):
    lmin, lmax, Lmax = 300, 4500, 6
    l = np.arange(lmax + 1.0)
    x = np.maximum(l, 2.0)
    TT = 1e3 / x ** 2 * np.exp(-(x / 1500) ** 1.2) * (1 + 0.3 * np.cos(x / 95))
    noise = 1e-6 * np.exp((x / 6000) ** 2)
    z = 0 * l
    Cg = teb_matrix(lmax, TT, 0.03 * TT, z, z)
    Ct = teb_matrix(lmax, TT + noise, 0.03 * TT + 2 * noise, 2 * noise, z)
    F = inverse_filter(Ct, lmin, lmax, lmax, joint=(fields == "TEB"))
    for curl in (False, True):
        e = lensing(lmax, Cg, F, fields, Lmax=lmax, curl=curl)
        b = FullSkyBiases(e, e, Ct, Cg)
        R, N = b.response(curl=curl).real[:Lmax + 1], b.N0u().real[:Lmax + 1]
        short = lensing(lmax, Cg, F, fields, Lmax=Lmax, curl=curl)             # estimator output cut below that of b
        np.testing.assert_allclose(FullSkyBiases(short, short, Ct, Cg, Lmax=2 * Lmax).response(curl=curl).real,
                                   np.r_[R, np.zeros(Lmax)], rtol=1e-6)
        # optimal weights: N0u = R, here with independent evaluations at L = 1
        np.testing.assert_allclose(N[2:], R[2:], rtol=1e-6)
        assert abs(N[1] - R[1]) < 1e-6 * R[2]
        if fields == "T" and not curl:
            C, f = Cg[:, 0, 0], F[:, 0, 0]
            for L in range(1, Lmax + 1):
                s = 0.0
                for l1 in range(lmin, lmax + 1):
                    lo, w = ducc0.misc.wigner3j_int(L, l1, 0, 0)
                    l2 = lo + np.arange(len(w))
                    ok = (l2 >= lmin) & (l2 <= lmax)
                    l2, w = l2[ok], w[ok]
                    a, c, d = l1 * (l1 + 1.0), l2 * (l2 + 1.0), L * (L + 1.0)
                    s += np.sum((2 * l1 + 1) * (2 * l2 + 1) * w ** 2 * f[l1] * f[l2]
                                * ((d + a - c) / 2 * C[l1] + (d + c - a) / 2 * C[l2]) ** 2)
                assert R[L] == pytest.approx(s / (8 * np.pi), rel=1e-6)


def test_dipole_is_local_with_odd_spectra():
    C = teb_matrix(12, *(np.full(13, v) for v in (5., 4., 2., .3, .8, .6)))
    x = lensing(12, C, inverse_filter(C, 2, 12, 12), "TEB")
    b = FullSkyBiases(x, x, C, C)
    R = b.response()
    for term in x.terms:
        term.h[1] = 0
    assert np.allclose(R[2:], b.response()[2:], rtol=1e-10, atol=0)
