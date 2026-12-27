"""Iterative MAP lensing: Wiener filter, quadratic gradient and analytic mean field (small, exact checks)."""
import ducc0
import numpy as np
import pytest

from hiphi import maps, estimators as es
from hiphi.flatsky import maps as fm
from hiphi.iterative import CurvedLensingOp, FlatLensingOp, alm_dot, flat_dot
from hiphi.iterative.harmonic import _apply_D, FIELDS, PerMode
from hiphi.iterative.wiener import WienerFilter
from hiphi.iterative.meanfield import mf_response_curved, mf_response_flat

rng = np.random.default_rng(11)


def ralm(lmax, s, lmin=2):
    l, m = maps.packed_index(lmax)
    a = (rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))) / np.sqrt(2)
    a[m == 0] = rng.standard_normal((m == 0).sum())
    a *= s / (l + 10.0)
    a[l < lmin] = 0
    return a


def spectra(lu, ld, cbb=0.0, shift=10.0):
    l = np.arange(lu + 1.0)
    TT, EE = 1e3 / (l + shift) ** 2, 30.0 / (l + shift) ** 2
    C = es.teb_matrix(lu, TT=TT, EE=EE, BB=cbb * EE / 5, TE=0.4 * np.sqrt(TT * EE))
    C[:2] = 0
    Ninv = np.zeros((ld + 1, 3, 3))
    Ninv[2:, 0, 0] = 1 / (0.3 * TT[2:ld + 1])
    Ninv[3:, 1, 1] = Ninv[3:, 2, 2] = 1 / (0.5 * EE[3:ld + 1])
    return C, Ninv


def inv_cov(C, Ninv, fields):
    idx = list(FIELDS[fields])
    F = np.zeros_like(Ninv)
    for ll in range(len(Ninv)):
        Ni, Cl = Ninv[ll][np.ix_(idx, idx)], C[ll][np.ix_(idx, idx)]
        F[ll][np.ix_(idx, idx)] = Ni @ np.linalg.inv(np.eye(len(idx)) + Cl @ Ni)
    return F


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_curved_wiener(fields):
    ld, lu = 20, 28
    C, Ninv = spectra(lu, ld, cbb=1.0)
    op = CurvedLensingOp(ld, lu, epsilon=1e-12, nthreads=1)
    wf = WienerFilter(op, C, Ninv, fields)
    d = wf.stack(*[maps.truncate_alm(ralm(lu, 1), ld) for _ in range(3)])
    xwf, xbar, u, info = wf.solve(op.deflection(np.zeros(len(maps.packed_index(4)[0]), complex)), d, tol=1e-12)
    assert info["iters"] == 1
    F = PerMode(op, inv_cov(C, Ninv, fields), "dat", fields)
    assert np.abs(xbar - F(d)).max() < 1e-9 * np.abs(xbar).max()
    st = op.deflection(ralm(20, 1e-4))
    xwf, xbar, u, info = wf.solve(st, d, tol=1e-11, maxiter=300)
    assert info["converged"]
    assert np.abs(xwf - wf.C(_apply_D(op, st, xbar, fields, adjoint=True))).max() < 1e-8 * np.abs(xwf).max()


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_flat_wiener(fields):
    n, box = 32, np.radians(10.0)
    C, Ninv = spectra(500, 400, cbb=1.0)
    op = FlatLensingOp(n, box, 400, 500, epsilon=1e-12, nthreads=1)
    wf = WienerFilter(op, C, Ninv, fields)
    d = wf.stack(*[np.where(op.band_dat, np.fft.fft2(rng.standard_normal((n, n))), 0) for _ in range(3)])
    xwf, xbar, u, info = wf.solve(op.deflection(np.zeros((n, n), complex)), d, tol=1e-12)
    assert info["iters"] == 1
    Cd, Nd = PerMode(op, C, "dat", fields).table, wf.Ninv.table      # spectra interpolated per mode
    Ft = np.einsum("kij,kjl->kil", Nd, np.linalg.inv(np.eye(Cd.shape[-1]) + np.einsum("kij,kjl->kil", Cd, Nd)))
    xbar_an = np.einsum("kij,jk->ik", Ft, d.reshape(len(d), -1)).reshape(d.shape)
    assert np.abs(xbar - xbar_an).max() < 1e-10 * np.abs(xbar).max()
    st = op.deflection(np.where(op.band_phi(800), np.fft.fft2(rng.standard_normal((n, n))) * 4e-11, 0))
    xwf, xbar, u, info = wf.solve(st, d, tol=1e-11, maxiter=300)
    assert info["converged"]
    assert np.abs(xwf - wf.C(_apply_D(op, st, xbar, fields, adjoint=True))).max() < 1e-8 * np.abs(xwf).max()


def test_curved_gradient_qe_and_fd():
    lmax, Lmax = 16, 24
    l = np.arange(lmax + 1.0)
    Cw, _ = spectra(lmax, lmax, cbb=1.0)
    Cw[:2] = es.teb_matrix(1, TT=[1, 1], EE=[1, 1], BB=[1, 1])
    op = CurvedLensingOp(lmax, lmax, band=2 * lmax + Lmax, epsilon=1e-12, nthreads=1)
    X = np.stack([ralm(lmax, 1.0) for _ in range(3)])
    li = maps.packed_index(lmax)[0]
    st0 = op.deflection(np.zeros(len(maps.packed_index(Lmax)[0]), complex))
    for fields, (lT, lP) in (("T", (lmax, 1)), ("EB", (1, lmax)), ("TEB", (lmax, lmax))):
        F = es.inverse_filter(Cw, 2, lT, lP, joint=True)
        xb = np.einsum("nab,bn->an", F[li], X)
        xw = np.einsum("nab,bn->an", Cw[li], xb)
        sel = lambda v: tuple(v[i] if "TEB"[i] in fields else None for i in range(3))
        gp, gc = op.grad_qd(st0, sel(xb), sel(xw), Lmax)
        ests = [es.lensing(lmax, Cw, F, fields, Lmax=Lmax), es.lensing(lmax, Cw, F, fields, Lmax=Lmax, curl=True)]
        rp, rc = [maps.packed_from_full(r) for r in maps.qe_alm(ests, *X, Lmax=Lmax)]
        assert np.abs(gp - rp).max() < 1e-10 * np.abs(rp).max()
        assert np.abs(gc - rc).max() < 1e-10 * np.abs(rc).max()
    op2 = CurvedLensingOp(lmax, lmax + 6, band=2 * lmax + 6 + Lmax, epsilon=1e-13, nthreads=1)
    xb = tuple(ralm(lmax, 1.0) for _ in range(3))
    xw = tuple(ralm(lmax + 6, 1.0) for _ in range(3))
    plm, olm, dp, do = ralm(Lmax, 5e-3), ralm(Lmax, 2e-3), ralm(Lmax, 1.0), ralm(Lmax, 1.0)

    def Q(p, o):
        return sum(alm_dot(a, b) for a, b in zip(xb, op2.forward(op2.deflection(p, o), *xw)))
    gp, gc = op2.grad_qd(op2.deflection(plm, olm), xb, xw, Lmax)
    h = 1e-6
    assert abs(alm_dot(gp, dp) / ((Q(plm + h * dp, olm) - Q(plm - h * dp, olm)) / (2 * h)) - 1) < 1e-6
    assert abs(alm_dot(gc, do) / ((Q(plm, olm + h * do) - Q(plm, olm - h * do)) / (2 * h)) - 1) < 1e-6


def test_flat_gradient_qe_and_fd():
    n, box, lm = 48, np.radians(10.0), 500
    op = FlatLensingOp(n, box, lm, lm, band=3 * lm, epsilon=1e-13, nthreads=1)

    def rflat(s, band):
        return np.where(band, np.fft.fft2(rng.standard_normal((n, n))) * s, 0)
    keep = op.band_phi(lm)
    xb = [rflat(1.0, op.band_dat) for _ in range(3)]
    xw = [rflat(1.0, op.band_unl) for _ in range(3)]
    phi, om, dp, do = (rflat(s, keep) for s in (4e-11, 2e-11, 4e-11, 4e-11))

    def Q(p, o):
        return sum(flat_dot(a, b, box) for a, b in zip(xb, op.forward(op.deflection(p, o), *xw)))
    gp, gc = op.grad_qd(op.deflection(phi, om), xb, xw, lm)
    h = 1e-3
    assert abs(flat_dot(gp, dp, box) / ((Q(phi + h * dp, om) - Q(phi - h * dp, om)) / (2 * h)) - 1) < 1e-5
    assert abs(flat_dot(gc, do, box) / ((Q(phi, om + h * do) - Q(phi, om - h * do)) / (2 * h)) - 1) < 1e-5
    # phi = 0: the estimator of qe_flat up to its interpolated (curved-sky) eth factors
    Cw, _ = spectra(lm, lm, cbb=1.0)
    F = es.inverse_filter(Cw + 1e-6, 2, lm, lm, joint=True)
    X = [rflat(1.0, op.band_dat) for _ in range(3)]
    xbar = PerMode(op, F, "dat", "TEB")(np.stack(X))
    xwf = PerMode(op, Cw, "dat", "TEB")(xbar)
    gp, gc = op.grad_qd(op.deflection(np.zeros((n, n), complex)), tuple(xbar), tuple(xwf), lm)
    ests = [es.lensing(lm, Cw, F, "TEB", Lmax=lm), es.lensing(lm, Cw, F, "TEB", Lmax=lm, curl=True)]
    rp, rc = (fm.qe_flat(e, *X, box, Lmax=lm) for e in ests)
    sel = keep & (op.t > 50)
    assert np.abs(gp - rp)[sel].max() < 1e-3 * np.abs(rp[sel]).max()
    assert np.abs(gc - rc)[sel].max() < 1e-3 * np.abs(rc[sel]).max()


def _dense_A(op, wf, fields, dot, basis):
    def A(phi):
        st = op.deflection(phi)
        cols = [wf.S(_apply_D(op, st, wf.Ninv(_apply_D(op, st, wf.S(v), fields)), fields, adjoint=True))
                for v in basis]
        M = np.array([[sum(dot(a, b) for a, b in zip(e, c)) for c in cols] for e in basis])
        return np.eye(len(basis)) + 0.5 * (M + M.T)
    return A


def test_mean_field_curved_dense():
    """R^MF_L = second derivative of (1/2) ln det Cov, from dense matrices on a small sphere."""
    ld, lu, Lmax, fields = 4, 6, 2, "TEB"
    C, Ninv = spectra(lu, ld, cbb=1.0)
    op = CurvedLensingOp(ld, lu, band=ld + lu + 2 * Lmax + 2, epsilon=1e-13, nthreads=1)
    wf = WienerFilter(op, C, Ninv, fields)
    li, mi = maps.packed_index(lu)
    basis = []
    for f in range(3):
        for k in range(len(li)):
            for ph in ((1,) if mi[k] == 0 else (1 / np.sqrt(2), 1j / np.sqrt(2))):
                v = np.zeros((3, len(li)), complex)
                v[f, k] = ph
                basis.append(v)
    A = _dense_A(op, wf, fields, alm_dot, basis)
    lp, mp = maps.packed_index(Lmax)
    ld0 = np.linalg.slogdet(A(np.zeros(len(lp), complex)))[1]
    Rmf = mf_response_curved(C, inv_cov(C, Ninv, fields), Lmax, fields)[0]
    h = 2e-3
    for L in (1, 2):
        tot = 0.0
        for k in np.flatnonzero(lp == L):
            for ph in ((1,) if mp[k] == 0 else (1 / np.sqrt(2), 1j / np.sqrt(2))):
                v = np.zeros(len(lp), complex)
                v[k] = ph
                tot += 0.5 * (np.linalg.slogdet(A(h * v))[1] - 2 * ld0 + np.linalg.slogdet(A(-h * v))[1]) / h ** 2
        assert abs(Rmf[L] / (tot / (2 * L + 1)) - 1) < 2e-3


def test_mean_field_flat_dense():
    n, fields = 8, "TEB"
    box = 2 * np.pi * 5 / 600.0
    C, Ninv = spectra(420, 360, cbb=1.0, shift=50.0)
    Ninv[:100] = 0
    op = FlatLensingOp(n, box, 360, 420, band=360 + 420 + 1400, epsilon=1e-13, nthreads=1)
    wf = WienerFilter(op, C, Ninv, fields)
    basis, seen = [], set()
    for i in range(n):
        for j in range(n):
            if not op.band_unl[i, j] or (i, j) == (0, 0) or ((-i) % n, (-j) % n) in seen:
                continue
            seen.add((i, j))
            for f in range(3):
                for ph in (1, 1j):
                    v = np.zeros((3, n, n), complex)
                    v[f, i, j] = ph * box / np.sqrt(2)
                    v[f, (-i) % n, (-j) % n] = np.conj(ph) * box / np.sqrt(2)
                    basis.append(v)
    A = _dense_A(op, wf, fields, lambda a, b: flat_dot(a, b, box), basis)
    ld0 = np.linalg.slogdet(A(np.zeros((n, n), complex)))[1]
    Rmf = mf_response_flat(op, C, inv_cov(C, Ninv, fields), fields)[0]
    h = 3e-9
    for i, j in ((1, 0), (2, 1)):
        tot = 0.0
        for ph in (1, 1j):
            v = np.zeros((n, n), complex)
            v[i, j] = ph * box / np.sqrt(2)
            v[(-i) % n, (-j) % n] = np.conj(ph) * box / np.sqrt(2)
            tot += 0.5 * (np.linalg.slogdet(A(h * v))[1] - 2 * ld0 + np.linalg.slogdet(A(-h * v))[1]) / h ** 2
        assert abs(Rmf[i, j] / (tot / 2) - 1) < 1e-3


def test_wiener_delens_and_equilibrated_pinv():
    # Dynamic range > 1e12 between T and B or 1/f N_T and white N_P must not be zeroed by pinv
    ld, lu = 20, 28
    l = np.arange(lu + 1.0)
    TT = 1e4 / (l + 1.0) ** 2
    EE = 1.0 / (l + 10.0) ** 2
    C = es.teb_matrix(lu, TT=TT, EE=EE, BB=np.zeros_like(TT), TE=0.3 * np.sqrt(TT * EE))
    C[:2] = 0
    Clen = C.copy()
    Clen[2:, 2, 2] = 1e-10
    Ninv = np.zeros((ld + 1, 3, 3))
    Ninv[2:, 0, 0] = 1.0 / 1e-8
    Ninv[2:, 1, 1] = Ninv[2:, 2, 2] = 1.0 / 1e-11
    op = CurvedLensingOp(ld, lu, epsilon=1e-12, nthreads=1)
    wf = WienerFilter(op, C, Ninv, "TEB", Clen=Clen)
    assert np.isclose(wf.P.table[2, 2, 2], 1.0 / (Clen[2, 2, 2] + 1e-11), rtol=1e-6)
    Ninv_1f = Ninv.copy()
    Ninv_1f[2, 0, 0] = 1e-14
    Ninv_1f[2, 1, 1] = Ninv_1f[2, 2, 2] = 1.0
    wf_1f = WienerFilter(op, C, Ninv_1f, "TEB", Clen=Clen)
    assert np.isclose(wf_1f.N.table[2, 0, 0], 1e14, rtol=1e-6)
    # Delens method agrees with data and whitened, and masks unmasked u0 on cut modes
    C2, Ninv2 = spectra(lu, ld, cbb=0.0)
    Ninv2[:4, 0, 0] = 0
    Ninv2[15:, 0, 0] = 0
    Clen2 = C2.copy()
    Clen2[2:, 2, 2] = 0.05 * C2[2:, 1, 1]
    wf2 = WienerFilter(op, C2, Ninv2, "TEB", Clen=Clen2)
    d = wf2.stack(*[ralm(ld, 1.0) for _ in range(3)])
    st = op.deflection(ralm(ld, 1e-3))
    a = wf2.solve(st, d, tol=1e-10, maxiter=300, method="data")
    b = wf2.solve(st, d, tol=1e-10, maxiter=300, method="delens")
    u_dirty = wf2.stack(*[ralm(ld, 5.0, lmin=0) for _ in range(3)])
    c = wf2.solve(st, d, u0=u_dirty, tol=1e-10, maxiter=300, method="delens")
    assert a[3]["converged"] and b[3]["converged"] and c[3]["converged"]
    for x, y in zip(a[:2], b[:2]):
        assert np.abs(x - y).max() < 1e-7 * np.abs(y).max()
    for x, y in zip(a[:2], c[:2]):
        assert np.abs(x - y).max() < 1e-7 * np.abs(y).max()


def test_mean_field_flat_asymmetric_boundary_dense():
    """Flat MF with Ninv passed stays exact against dense slogdet across a TEB cut discontinuity (lmin_P != lmin)."""
    n, box = 8, 2 * np.pi / 100.0
    l = np.arange(361.0)
    TT, EE = 1e3 / (l + 10.0) ** 2, 30.0 / (l + 10.0) ** 2
    C = es.teb_matrix(360, TT=TT, EE=EE, BB=np.zeros_like(TT), TE=0.9 * np.sqrt(TT * EE))
    C[:2] = 0
    Ninv = np.zeros((321, 3, 3))
    Ninv[80:301, 0, 0] = 1.0 / (0.05 * TT[80:301])
    Ninv[141:301, 1, 1] = Ninv[141:301, 2, 2] = 1.0 / (0.05 * EE[141:301])
    op = FlatLensingOp(n, box, 320, 360, band=320 + 360 + 1200, epsilon=1e-13, nthreads=1)
    wf = WienerFilter(op, C, Ninv, "TEB")
    basis, seen = [], set()
    for i in range(n):
        for j in range(n):
            if not op.band_unl[i, j] or (i, j) == (0, 0) or ((-i) % n, (-j) % n) in seen:
                continue
            seen.add((i, j))
            for f in range(3):
                for ph in (1, 1j):
                    v = np.zeros((3, n, n), complex)
                    v[f, i, j] = ph * box / np.sqrt(2)
                    v[f, (-i) % n, (-j) % n] = np.conj(ph) * box / np.sqrt(2)
                    basis.append(v)
    A = _dense_A(op, wf, "TEB", lambda a, b: flat_dot(a, b, box), basis)
    ld0 = np.linalg.slogdet(A(np.zeros((n, n), complex)))[1]
    Rmf = mf_response_flat(op, C, inv_cov(C, Ninv, "TEB"), "TEB", Ninv=Ninv)[0]
    h = 3e-9
    for i, j in ((1, 0), (1, 1)):
        tot = 0.0
        for ph in (1, 1j):
            v = np.zeros((n, n), complex)
            v[i, j] = ph * box / np.sqrt(2)
            v[(-i) % n, (-j) % n] = np.conj(ph) * box / np.sqrt(2)
            tot += 0.5 * (np.linalg.slogdet(A(h * v))[1] - 2 * ld0 + np.linalg.slogdet(A(-h * v))[1]) / h ** 2
        assert abs(Rmf[i, j] / (tot / 2) - 1) < 1e-3


def test_legendre_functions_near_pole():
    # sin(theta)^m underflows, but the functions at l sin(theta) > m do not
    from hiphi.iterative.legendre import _spin0_leg_chunk, _spin2_leg_chunk
    lmax, m, theta = 1500, 520, np.array([0.1, 0.3, 0.37, 0.4])
    ls = np.arange(m, lmax + 1, 49)
    kw = dict(lmax=lmax, mval=np.array([m], np.uint64), mstart=np.array([-m], np.int64).astype(np.uint64), theta=theta)
    for spin, new in ((0, _spin0_leg_chunk(lmax, theta, np.array([m]))), (2, _spin2_leg_chunk(lmax, theta, np.array([m]))[1])):
        ref = []
        for l in ls:
            alm = np.zeros((1 if spin == 0 else 2, lmax + 1 - m), complex)
            alm[0, l - m] = 1
            ref.append(ducc0.sht.alm2leg(alm=alm, spin=spin, **kw)[0, :, 0].real)
        ref = np.array(ref)
        new = new[ls - m, :, 0] * (1 if spin == 0 else -1)
        assert np.abs(ref).max() > 1 and np.abs(new - ref).max() < 1e-10
