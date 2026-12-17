"""Exact low-L N1 rows (FullSkyBiases.N1u_lowL) against the untruncated two-centre calculation N1u_exact, for
temperature, polarization, the GMV curl estimator and a cross spectrum, with the N1 matrix; lmax 12."""
import numpy as np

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
