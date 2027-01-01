"""Lensing operators of the iterative estimator: identity at zero deflection, exact adjoints, agreement with lenspyx
(curved) and with a direct Fourier sum at the deflected points (flat)."""
import numpy as np
import pytest

from hiphi import maps
from hiphi.iterative import CurvedLensingOp, FlatLensingOp, alm_dot, flat_dot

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
    from lenspyx.remapping.deflection import deflection
    from lenspyx.remapping.utils_geom import Geom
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
    # the FFTs without a deflection are the same as the general transforms
    st = op.deflection(np.zeros((n, n), complex))
    gen = dict(st, is_zero=False)
    for a, b in ((op._u2nu(st, X[1], X[2], w=op.lx, e2=op.e2), op._u2nu(gen, X[1], X[2], w=op.lx, e2=op.e2)),
                 (op.adjoint(st, *X), op.adjoint(gen, *X)), (op.grad_qd(st, X, X, 30), op.grad_qd(gen, X, X, 30))):
        for u, v in zip(a, b):
            assert np.abs(u - v).max() < 1e-10 * np.abs(v).max()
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
        assert np.abs(op._u2nu(st, X[0]) - direct).max() < 1e-10 * np.abs(direct).max()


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


@pytest.mark.parametrize("lmax", [1, 4])
def test_curved_area_jacobian(lmax):
    """Differentiate the remapped unit vectors in both angular coordinates, including curl."""
    op = CurvedLensingOp(12, band=40, nthreads=1)
    rng = np.random.default_rng(7)
    m = maps.packed_index(lmax)[1]
    phi, om = (rng.normal(size=(2, len(m))) + 1j * rng.normal(size=(2, len(m)))) * (0.12 / (lmax + 1) ** 3)
    phi[m == 0], om[m == 0] = phi[m == 0].real, om[m == 0].real
    geom = op.grid.geom
    J = op.jacobian(op.deflection(phi, om))

    def position(dt, dp):
        op._geom = dict(geom, theta=geom["theta"] + dt, phi0=geom["phi0"] + dp)
        t, p = op.deflection(phi, om)["loc"].T
        return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)

    h = 2e-5
    xt = (position(h, 0) - position(-h, 0)) / (2 * h)
    xp = (position(0, h) - position(0, -h)) / (2 * h)
    area = np.sum(position(0, 0) * np.cross(xt, xp), axis=1)
    np.testing.assert_allclose(J, area / np.repeat(np.sin(geom["theta"]), geom["nphi"].astype(int)), rtol=2e-9)
    assert abs(op.grid.wpix @ J - 4 * np.pi) < 1e-12


def test_thinned_grid():
    """The Gauss-Legendre grid thinned in longitude towards the poles (the default of CurvedLensingOp) has fewer
    points but the same quadrature of band-limited products to round-off, and gives the same lensing operator,
    adjoint and quadratic gradient as the full grid once the band covers the remapped field (order k in the deflection
    reaches lmax_unl + k Lmax: with band = lmax_dat + lmax_unl + 4 Lmax and a 2 arcmin deflection what is left is
    below 1e-8; with less band the two grids alias the remainder differently, at the level of their common error)."""
    import ducc0
    ld, lu, Lmax = 150, 200, 150
    band = ld + lu + 4 * Lmax
    full, thin = maps.GLGrid(band, lu), maps.GLGrid(band, lu, thin=True)
    assert not full.thin and thin.thin and np.all(full.geom["nphi"] == full.nphi)
    assert len(thin.wpix) < 0.85 * len(full.wpix) and thin.geom["nphi"].max() == thin.nphi == full.nphi
    a, b = ralm(band // 2, 1.0), ralm(band // 2, 1.0)
    for g in (full, thin):
        assert np.isclose(g.wpix.sum(), 4 * np.pi, rtol=1e-13)
        geom = {k: g.geom[k] for k in ("theta", "nphi", "phi0", "ringstart")}
        ma, mb = (ducc0.sht.synthesis(alm=x[None], spin=0, lmax=band // 2, nthreads=1, **geom)[0] for x in (a, b))
        assert np.isclose(np.sum(g.wpix * ma * mb), alm_dot(a, b), rtol=1e-12)        # product of total band `band`
    ops = [CurvedLensingOp(ld, lu, band=band, epsilon=1e-12, nthreads=2, thin=t) for t in (False, True)]
    plm = ralm(Lmax, 1.5e-5)
    X = [ralm(lu, 10), ralm(lu, 1), ralm(lu, .3)]
    Z = [ralm(ld, 5), ralm(ld, 2), ralm(ld, 1)]
    out = []
    for op in ops:
        st = op.deflection(plm)
        out.append((op.forward(st, *X), op.adjoint(st, *Z), op.grad_qd(st, Z, X, Lmax)))
    for i in range(3):
        for x, y in zip(out[0][i], out[1][i]):
            assert np.abs(x - y).max() < 1e-8 * np.abs(x).max()


def test_inner_products():
    """rdot (the BLAS-free inner product of the solvers) and the alm / flat inner products built on it."""
    from hiphi.iterative.operators import rdot
    r = np.random.default_rng(3)
    a, b = (r.standard_normal((3, 40, 50)) + 1j * r.standard_normal((3, 40, 50)) for _ in range(2))
    ref = np.vdot(a, b).real
    assert np.isclose(rdot(a, b), ref, rtol=1e-13)
    assert np.isclose(rdot(a[:, ::2], b[:, ::2]), np.vdot(a[:, ::2], b[:, ::2]).real, rtol=1e-13)      # strided
    assert np.isclose(rdot(a.astype(np.complex64), b.astype(np.complex64)), ref, rtol=1e-5)
    assert np.isclose(rdot(a.real, b.real), np.sum(a.real * b.real), rtol=1e-13)
    assert np.isclose(rdot(a, b.real), np.sum(a.real * b.real), rtol=1e-13)                           # mixed types
    assert np.isclose(flat_dot(a[0], b[0], 2.0), np.vdot(a[0], b[0]).real / 4.0, rtol=1e-13)
    x, y = np.stack([ralm(30, 1.0), ralm(30, 2.0)]), np.stack([ralm(30, 1.0), ralm(30, 0.5)])
    full = sum(np.sum(maps.full_from_packed(u, 30).conj() * maps.full_from_packed(v, 30)).real for u, v in zip(x, y))
    assert np.isclose(alm_dot(x, y), full, rtol=1e-12)
