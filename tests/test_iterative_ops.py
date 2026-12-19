"""Lensing operators of the iterative estimator: identity at zero deflection, exact adjoints, agreement with lenspyx
(curved) and with a direct Fourier sum at the deflected points (flat)."""
import numpy as np
import pytest

from qebias import maps
from qebias.iterative import CurvedLensingOp, FlatLensingOp, alm_dot, flat_dot

rng = np.random.default_rng(1)


def ralm(lmax, s, lmin=2):
    l, m = maps.packed_index(lmax)
    a = (rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))) / np.sqrt(2)
    a[m == 0] = rng.standard_normal((m == 0).sum())
    a *= s / (l + 10.0)
    a[l < lmin] = 0
    return a


@pytest.fixture(scope="module")
def curved():
    return CurvedLensingOp(24, 36, epsilon=1e-11, nthreads=1)


def test_curved_identity_and_adjoint(curved):
    op = curved
    X = [ralm(36, 10), ralm(36, 1), ralm(36, .3)]
    Y = op.forward(op.deflection(np.zeros(maps.packed_index(24)[0].size, complex)), *X)
    for x, y in zip(X, Y):
        assert np.abs(y - maps.truncate_alm(x, 24)).max() < 1e-10 * np.abs(x).max()
    plm, olm = ralm(24, 1e-4), ralm(24, 1e-4)
    for o in (None, olm):
        st = op.deflection(plm, o)
        DX = op.forward(st, *X)
        Z = [ralm(24, 5), ralm(24, 2), ralm(24, 1)]
        DtZ = op.adjoint(st, *Z)
        lhs = sum(alm_dot(a, b) for a, b in zip(DX, Z))
        rhs = sum(alm_dot(a, b) for a, b in zip(X, DtZ))
        assert abs(lhs - rhs) < 1e-10 * abs(lhs)
        assert np.abs(DX[0] - maps.truncate_alm(X[0], 24)).max() > 1e-3 * np.abs(X[0]).max()   # it does lens


def test_curved_vs_lenspyx(curved):
    pytest.importorskip("lenspyx")
    from lenspyx.remapping.utils_geom import Geom
    from lenspyx.remapping.deflection import deflection
    op = curved
    g = op.grid.geom
    w = np.ascontiguousarray(op.grid.wpix[g["ringstart"].astype(int)])
    G = Geom(g["theta"].copy(), g["phi0"].copy(), g["nphi"].copy(), g["ringstart"].copy(), w)
    X = [ralm(36, 10), ralm(36, 1), ralm(36, .3)]
    plm, olm = ralm(24, 1e-4), ralm(24, 1e-4)
    aL = np.sqrt(np.arange(25.) * np.arange(1., 26.))[maps.packed_index(24)[0]]
    d = deflection(G, aL * plm, 24, numthreads=1, dclm=aL * olm, epsilon=1e-11, single_prec=False)
    DX = op.forward(op.deflection(plm, olm), *X)
    t = d.lensgclm(X[0], 36, 0, 24, 24)
    eb = d.lensgclm(np.stack(X[1:]), 36, 2, 24, 24)
    assert np.abs(DX[0] - t).max() < 1e-9 * np.abs(t).max()
    assert np.abs(np.stack(DX[1:]) - eb).max() < 1e-9 * np.abs(eb).max()


def test_flat_identity_adjoint_direct():
    n, box = 24, np.radians(20.)
    op = FlatLensingOp(n, box, lmax_dat=180, lmax_unl=250, epsilon=1e-12, nthreads=1)

    def rflat(s):
        return np.where(op.band_unl, np.fft.fft2(rng.standard_normal((n, n))) * s, 0)

    X = [rflat(1.), rflat(.5), rflat(.2)]
    Y = op.forward(op.deflection(np.zeros((n, n), complex)), *X)
    for x, y in zip(X, Y):
        assert np.abs(y - np.where(op.band_dat, x, 0)).max() < 1e-10 * np.abs(x).max()
    phi, om = rflat(3e-9), rflat(3e-9)
    for o in (None, om):
        st = op.deflection(phi, o)
        DX = op.forward(st, *X)
        Z = [np.where(op.band_dat, rflat(1.), 0) for _ in range(3)]
        DtZ = op.adjoint(st, *Z)
        lhs = sum(flat_dot(a, b, box) for a, b in zip(DX, Z))
        rhs = sum(flat_dot(a, b, box) for a, b in zip(X, DtZ))
        assert abs(lhs - rhs) < 1e-10 * abs(lhs)
        pts = op._grid + st["alpha"]
        direct = np.einsum("kl,pkl->p", X[0], np.exp(1j * (pts[:, 0, None, None] * op.lx
                                                          + pts[:, 1, None, None] * op.ly))) / box ** 2
        assert np.abs(op._u2nu(X[0], st) - direct).max() < 1e-10 * np.abs(direct).max()
