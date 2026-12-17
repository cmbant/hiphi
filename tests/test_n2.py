"""Flat-sky N2: the FFT lattice correlation against the brute-force lattice double sum, and the f2 symmetries."""
import numpy as np
import pytest

from qebias.flatsky import FlatN2

from conftest import setup


@pytest.fixture(scope="module")
def models(cmb):
    lmax = 300
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    from qebias import spectra
    _, Cg_ext = spectra.matrices(cmb, 1500)

    def make(fields, curl, **kw):
        e = est(fields, curl)
        return FlatN2(e, e, Cg_ext, cmb["pp"], dl=40.0, qmax=900.0, **kw)
    return make


@pytest.mark.parametrize("fields,curl,partition", [("T", False, 0), ("EB", False, 4), ("TEB", True, 4)])
def test_ring_vs_direct(models, fields, curl, partition):
    m = models(fields, curl, partition=partition)
    q = np.array([120.0, 70.0])
    f, d = m.ring(100, q), m.ring_direct(100, q)
    assert abs(f - d) < 1e-11 * abs(d)


def test_f2_symmetric(models):
    """f2 is symmetric in the two lens modes (which the lens-mode partition relies on)."""
    m = models("TEB", False)
    rng = np.random.default_rng(1)
    l, q1 = rng.uniform(-300, 300, (2, 2, 7))
    lp = rng.uniform(-300, 300, (2, 7))
    q2 = l - lp - q1
    a, b = m.f2(l, lp, q1, q2), m.f2(l, lp, q2, q1)
    assert np.abs(a - b).max() < 1e-12 * np.abs(a).max()
