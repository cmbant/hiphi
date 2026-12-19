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


def test_operator_edge_cases_and_weighted_adjoint(curved):
    # olm with larger lmax than plm is not silently truncated; lphi=0 and Lmax=0 do not crash ducc0
    plm_s, olm_l = ralm(8, 1e-4), ralm(20, 1e-4)
    st1 = curved.deflection(plm_s, olm_l)
    l20, _ = maps.packed_index(20)
    plm_pad = np.zeros(len(olm_l), complex)
    plm_pad[l20 <= 8] = plm_s
    st2 = curved.deflection(plm_pad, olm_l)
    assert np.abs(st1["loc"] - st2["loc"]).max() < 1e-12
    st0 = curved.deflection(np.array([0.0 + 0j]))
    assert np.all(st0["d1"] == 0)
    X = [ralm(36, 10), ralm(36, 1), ralm(36, .3)]
    Z = [ralm(24, 5), ralm(24, 2), ralm(24, 1)]
    gp0, gc0 = curved.grad_qd(st0, Z, X, Lmax=0)
    assert gp0.shape == (1,) and gp0[0] == 0 and gc0[0] == 0
    # Weighted (Jacobian) adjoint identity: <M_J D X, Z> == <X, D^T M_J Z>
    J = curved.jacobian(st1)
    DX = curved.forward(st1, *X, weight=J)
    DtZ = curved.adjoint(st1, *Z, weight=J)
    lhs = sum(alm_dot(a, b) for a, b in zip(DX, Z))
    rhs = sum(alm_dot(a, b) for a, b in zip(X, DtZ))
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)
    # Flat weighted adjoint identity
    n, box = 24, np.radians(20.0)
    op = FlatLensingOp(n, box, lmax_dat=180, lmax_unl=250, epsilon=1e-12, nthreads=1)
    rf = lambda s, b: np.where(b, np.fft.fft2(rng.standard_normal((n, n))) * s, 0)
    Xf = [rf(1.0, op.band_unl) for _ in range(3)]
    Zf = [rf(1.0, op.band_dat) for _ in range(3)]
    stf = op.deflection(rf(3e-9, op.band_phi(180)))
    Jf = op.jacobian(stf)
    lhs_f = sum(flat_dot(a, b, box) for a, b in zip(op.forward(stf, *Xf, weight=Jf), Zf))
    rhs_f = sum(flat_dot(a, b, box) for a, b in zip(Xf, op.adjoint(stf, *Zf, weight=Jf)))
    assert abs(lhs_f - rhs_f) < 1e-10 * abs(lhs_f)
