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
    """Vanishing spectra (BB = 0, l < 2 for polarization) give zero filter entries, not overflow."""
    from qebias import inverse_filter, teb_matrix
    l = np.arange(11.0)
    C = teb_matrix(10, TT=1 + l, EE=0.5 + l, BB=0 * l, TE=0.1 + 0 * l)
    F = inverse_filter(C, 0, 10, 10)
    assert np.all(np.isfinite(F)) and np.all(F[:, 2, 2] == 0) and np.all(F[:2, 1, 1] == 0) and F[0, 0, 0] == 1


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
