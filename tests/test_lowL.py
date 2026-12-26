"""Exact low-L N1 rows (FullSkyBiases.N1u_lowL) against the untruncated two-centre calculation N1u_exact, for
temperature, polarization, the GMV curl estimator and a cross spectrum, with the N1 matrix; lmax 12."""
import numpy as np
import pytest

from conftest import setup
from qebias import FullSkyBiases


def test_lowL(cmb, lmax=12, Lmax_low=6, tol=1e-10):
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    t, eb = est("T"), est("EB")
    cases = {"T": (t, t), "EB": (eb, eb), "GMV curl": (est("TEB", True),) * 2, "T x EB": (t, eb)}
    L = np.arange(1, Lmax_low + 1)
    for name, (x, y) in cases.items():
        b = FullSkyBiases(x, y, Ctot, Cg)
        ex, exm = b.N1u_exact(clpp), b.N1u_exact(clpp, matrix=True)
        lo, rows = b.N1u_lowL(clpp, Lmax_low, matrix=True)
        assert np.abs(lo[L] / ex[L] - 1).max() < tol, name
        assert np.abs(rows[L] - exm[L]).max() < tol * np.abs(exm[L]).max(), name


def test_lowL_general_vanishing_rows(cmb, lmax=8):
    """A complex estimator with no -M symmetry whose low rows vanish (h_L = 0 for L <= 2): the automatic symmetry
    check must not be fooled by the vanishing rows; also a short h array."""
    from qebias import Estimator, Leg, Term
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    rng = np.random.default_rng(3)
    w = lambda: rng.normal(size=lmax + 1) + 1j * rng.normal(size=lmax + 1)  # noqa: E731
    h = w()
    h[:3] = 0
    e = Estimator([Term(Leg(1, {0: w(), 2: w()}), Leg(1, {-2: w()}), h)], est("T").F)
    fb = FullSkyBiases(e, e, Ctot, Cg)
    ref = fb.N1u_exact(clpp)
    v = fb.N1u_lowL(clpp, 6)
    assert np.abs(v[1:7] - ref[1:7]).max() < 1e-10 * np.abs(ref[1:7]).max()


def test_inverse_filter_zero_spectra():
    """Vanishing spectra (BB = 0) give zero filter entries, not overflow; l < 2 is never used (CAMB's monopole and
    dipole of T vanish, so the noise alone would otherwise weight them enormously)."""
    from qebias import inverse_filter, teb_matrix
    l = np.arange(11.0)
    C = teb_matrix(10, TT=1 + l, EE=0.5 + l, BB=0 * l, TE=0.1 + 0 * l)
    F = inverse_filter(C, 0, 10, 10)
    assert np.all(np.isfinite(F)) and np.all(F[:, 2, 2] == 0) and np.all(F[:2] == 0) and F[2, 0, 0] > 0


def test_lowL_L0_and_edge_cases(cmb, lmax=8):
    """N1u_lowL at L=0 for a spin-0 estimator, FullSkyBiases.N1u / LensingBiases / maps.qe_alm edge cases."""
    import qebias as qb
    from qebias import Estimator, Leg, LensingBiases, Term, lensing, teb_matrix
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    # 1. Spin-0 estimator at L = 0
    F = est("T").F
    e0 = Estimator([Term(Leg(0, {0: np.ones(lmax + 1)}), Leg(0, {0: np.ones(lmax + 1)}), np.ones(2 * lmax + 1))], F)
    fb0 = FullSkyBiases(e0, e0, Ctot, Cg)
    ex0, lo0 = fb0.N1u_exact(clpp), fb0.N1u_lowL(clpp, 4, Lmin=0)
    assert abs(lo0[0] - ex0[0]) < 1e-11 * abs(ex0[0])
    # 2. LensingBiases.N1u with Lmax < Lswitch and float nodes in N1u_flat
    eT = est("T")
    lb = LensingBiases(eT, eT, Ctot, Cg)
    r_sub = lb.N1u(clpp, Lmax=6, Lswitch=10)
    assert r_sub.shape == (7,)
    ref_T = lb.full.N1u_exact(clpp)
    assert np.abs(r_sub[1:7] - ref_T[1:7]).max() < 1e-10 * np.abs(ref_T[1:7]).max()
    r_fl = lb.N1u_flat(clpp, nodes=[4.0, 8.0, 12.0], Lswitch=4)   # (Lswitch below Lmax: the flat nodes are used)
    assert r_fl.shape == (2 * lmax + 1,) and np.all(np.isfinite(r_fl))
    # 3. FullSkyBiases.N1u validation and zero-filter per_beta
    ez = Estimator(eT.terms, 0 * F)
    out, bth, contrib = FullSkyBiases(ez, ez, Ctot, Cg).N1u(clpp, per_beta=True)
    assert out.shape == (2 * lmax + 1,) and bth.shape == (0,) and contrib.shape == (0, 2 * lmax + 1)
    fbT = FullSkyBiases(eT, eT, Ctot, Cg)
    for bad_kw in (dict(matrix=True, per_beta=True), dict(rk=0.0), dict(beta_max=0.0), dict(Lsplit=-1)):
        with pytest.raises(ValueError):
            fbT.N1u(clpp, **bad_kw)
    # 3b. FullSkyBiases.N1u with Lsplit=0 skips pass 0 cleanly, and N1u_lowL with Lpmax > 2*lmax zeros beyond 2*lmax
    n1_ref = fbT.N1u(clpp, beta_max=np.pi, taper=0.0, Lsplit=None)
    n1_ls0 = fbT.N1u(clpp, beta_max=np.pi, taper=0.0, Lsplit=0, rk=None)
    assert np.allclose(n1_ls0, n1_ref, rtol=1e-12, atol=1e-14 * np.abs(n1_ref).max())
    _, rows_wide = fbT.N1u_lowL(cmb["pp"], 4, Lpmax=2 * lmax + 6, matrix=True)
    assert rows_wide.shape == (5, 2 * lmax + 7) and np.all(rows_wide[:, 2 * lmax + 1:] == 0)
    # 4. qb.maps export & qe_alm on zero-weight leg
    e_zw = lensing(lmax, teb_matrix(lmax, TT=np.zeros(lmax + 1)), F, "T")
    z = np.zeros((lmax + 1) * (lmax + 2) // 2, complex)
    z[2] = 1.0
    assert np.all(qb.maps.qe_alm(e_zw, z, 0 * z, 0 * z) == 0)


@pytest.mark.slow
def test_n1_matrix(cmb, lmax=40):
    """The two-centre N1 matrix (untruncated) against N1u_exact's matrix, and N1 = matrix @ C^phiphi."""
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    e = est("TEB")
    fb = FullSkyBiases(e, e, Ctot, Cg)
    n1, m = fb.N1u(clpp, matrix=True, beta_max=np.pi, taper=0.0, Lsplit=None)
    ref = fb.N1u_exact(clpp, matrix=True)
    L = slice(2, 2 * lmax)
    assert np.abs(m[L] - ref[L]).max() < 1e-6 * np.abs(ref[L]).max()
    assert np.abs(n1 - fb.N1u(clpp, beta_max=np.pi, taper=0.0, Lsplit=None)).max() < 1e-10 * np.abs(n1).max()


def test_hybrid_switch_row_independent_of_Lmax(cmb, lmax=12):
    """The row L = Lswitch comes from the exact low-L tier whether or not Lmax exceeds Lswitch (full and flat)."""
    from qebias import LensingBiases
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    eT = est("T")
    lb = LensingBiases(eT, eT, Ctot, Cg)
    ref = lb.full.N1u_exact(clpp)
    sw = 6
    for f in (lambda **k: lb.N1u(clpp, Lswitch=sw, beta_hi=np.radians(40.0), rk_hi=np.radians(30.0), **k),
              lambda **k: lb.N1u_flat(clpp, Lswitch=sw, **k)):
        a, b = f(Lmax=sw), f(Lmax=sw + 4)
        assert np.allclose(a, b[:sw + 1], rtol=1e-12, atol=0)
        assert abs(b[sw] / ref[sw] - 1) < 1e-10
