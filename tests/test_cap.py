"""Transforms, lensing operator, quadratic and iterative estimators restricted to a cap around the pole, against the full sky."""
import ducc0
import numpy as np
import pytest

import qebias as qb
from qebias import maps
from qebias.iterative import CapLensingOp, CurvedLensingOp, CurvedPixelNoise, MAPLensing, alm_dot, gaussian_beam

DEG = np.pi / 180


def ralm(rng, lmax, s=1.0, lmin=2):
    l, m = maps.packed_index(lmax)
    a = rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))
    a[m == 0] = a[m == 0].real * 2 ** 0.5
    return np.where(l >= lmin, a * s / (l + 10.0), 0)


@pytest.mark.parametrize("spin, mode", [(0, "STANDARD"), (1, "DERIV1"), (2, "STANDARD"), (2, "GRAD_ONLY"), (3, "STANDARD")])
@pytest.mark.parametrize("radius", [12, 75])
@pytest.mark.parametrize("backend", ["ducc0", "capsht"])
def test_cap_transform(spin, mode, radius, backend):
    if backend == "capsht":
        pytest.importorskip("capsht.experimental")
    rng, lmax, n = np.random.default_rng(1), 120, 3000
    loc = np.column_stack([radius * DEG * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)])
    alm = np.array([ralm(rng, lmax, lmin=spin) for _ in range(1 if spin == 0 or mode != "STANDARD" else 2)])
    kw = dict(spin=spin, lmax=lmax, loc=loc, epsilon=1e-12, nthreads=1, mode=mode)
    T = maps.CapTransform(lmax, loc, 1e-9, nthreads=1, backend=backend)
    assert T.backend == backend
    ref = ducc0.sht.synthesis_general(alm=alm, **kw)
    assert np.abs(T.synthesis(alm, spin, mode) - ref).max() < 1e-7 * ref.std()
    m = rng.standard_normal(ref.shape)
    ref = ducc0.sht.adjoint_synthesis_general(map=m, **kw)
    assert np.abs(T.adjoint(m, spin, mode) - ref).max() < 1e-7 * np.abs(ref).max()


def test_ring_transforms_drop_no_orders():
    rng, lmax = np.random.default_rng(2), 300
    g = maps.CapGrid(600, 8 * DEG, lmax, nthreads=1)
    assert g.mtop(lmax) < lmax / 3 and len(g.wpix) < 0.02 * len(maps.GLGrid(600, lmax, thin=True).wpix)
    alm = np.array([ralm(rng, lmax), ralm(rng, lmax)])
    a, b = maps.ring_synthesis(alm, 2, lmax, g.geom, nthreads=1), ducc0.sht.synthesis(alm=alm, spin=2, lmax=lmax, nthreads=1, **g.geom)
    assert np.abs(a - b).max() < 1e-12 * b.std()
    a, b = maps.ring_adjoint(b, 2, lmax, g.geom, nthreads=1), ducc0.sht.adjoint_synthesis(map=b, spin=2, lmax=lmax, nthreads=1, **g.geom)
    assert np.abs(a - b).max() < 1e-12 * np.abs(b).max()


def test_rotate_alm():
    lmax, lon, lat = 40, 1.1, -0.4
    a = ralm(np.random.default_rng(3), lmax)
    b = maps.rotate_alm(a, lon, lat, nthreads=1)
    v = lambda x, t, p: ducc0.sht.synthesis_general(alm=x[None], spin=0, lmax=lmax, loc=np.array([[t, p]]), epsilon=1e-12)[0, 0]  # noqa: E731
    assert abs(v(b, 0.0, 0.0) - v(a, np.pi / 2 - lat, lon)) < 1e-10
    assert np.abs(maps.rotate_alm(b, lon, lat, inverse=True, nthreads=1) - a).max() < 1e-12


def test_cap_lensing_op():
    rng, ld, lu = np.random.default_rng(4), 80, 110
    kw = dict(band=300, epsilon=1e-10, nthreads=1)
    full, cap = CurvedLensingOp(ld, lu, **kw), CapLensingOp(ld, 25 * DEG, lu, taper=10 * DEG, **kw)
    plm, olm, X, Z = ralm(rng, lu, 1e-4), ralm(rng, lu, 1e-4), [ralm(rng, lu) for _ in range(3)], [ralm(rng, ld) for _ in range(3)]
    s, c = full.deflection(plm, olm), cap.deflection(plm, olm)
    n = len(cap.grid.wpix)
    ref = full.deflection(plm, olm)["loc"][:n]
    assert np.abs(c["loc"] - ref).max() < 1e-12
    # P [x + w (lensed - unlensed)], from the full-sky operator with weights that vanish outside the cap
    w = np.zeros(len(full.grid.wpix))
    w[:n] = cap.grid.wpix / full.grid.wpix[:n]
    s0 = full.deflection(0 * plm)
    for a, x, b, b0 in zip(cap.forward(c, *X), X, full.forward(s, *X, weight=w), full.forward(s0, *X, weight=w)):
        assert np.abs(a - maps.truncate_alm(x, ld) - (b - b0)).max() < 1e-8 * np.abs(b).max()
    DX, DtZ = cap.forward(c, *X), cap.adjoint(c, *Z)
    lhs, rhs = (sum(alm_dot(a, b) for a, b in zip(*p)) for p in ((DX, Z), (X, DtZ)))
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)
    g = cap.grad_qd(c, Z, X, 60)                             # the gradient of <Z, D X>
    dp, do, h = maps.truncate_alm(ralm(rng, lu, 1e-4), 60), maps.truncate_alm(ralm(rng, lu, 1e-4), 60), 1e-3
    pad = lambda a: cap._match(a, lu)  # noqa: E731
    f = [sum(alm_dot(a, b) for a, b in zip(cap.forward(cap.deflection(plm + x * pad(dp), olm + x * pad(do)), *X), Z)) for x in (h, -h)]
    assert abs((f[0] - f[1]) / (2 * h) - alm_dot(g[0], dp) - alm_dot(g[1], do)) < 1e-4 * abs(alm_dot(g[0], dp))


def test_qe_on_cap():
    """The estimate from an apodized patch, inside the patch"""
    rng, lmax, Lmax = np.random.default_rng(5), 400, 200
    sp = qb.spectra.camb_spectra(1000)
    rec = qb.Reconstruction(qb.Experiment(delta_T=5, fwhm=10, lmin=20, lmax_T=lmax, lmax_P=lmax), "TEB", spec=sp, Lmax=Lmax)
    g = maps.GLGrid(2 * lmax + Lmax, lmax, nthreads=1, thin=True)
    th = np.repeat(g.geom["theta"], g.geom["nphi"].astype(int))
    x = np.clip((12 * DEG - th) / (6 * DEG), 0, 1)
    mask = x - np.sin(2 * np.pi * x) / (2 * np.pi)
    C = np.sqrt(np.stack([sp["len_" + p][:lmax + 1] for p in ("TT", "EE", "BB")]))
    l = maps.packed_index(lmax)[0]
    n = lambda a: np.where(l > 0, a * (l + 10.0), 0)  # noqa: E731
    d = [n(ralm(rng, lmax)) * c[l] for c in C]
    t = ducc0.sht.synthesis(alm=d[0][None], spin=0, lmax=lmax, nthreads=1, **g.geom) * mask * g.wpix
    p = ducc0.sht.synthesis(alm=np.stack(d[1:]), spin=2, lmax=lmax, nthreads=1, **g.geom) * mask * g.wpix
    d = [*ducc0.sht.adjoint_synthesis(map=t, spin=0, lmax=lmax, nthreads=1, **g.geom),
         *ducc0.sht.adjoint_synthesis(map=p, spin=2, lmax=lmax, nthreads=1, **g.geom)]
    c = maps.CapGrid(2 * lmax + Lmax, 40 * DEG, lmax, nthreads=1)
    q, qc = (maps.qe_alm(rec, *d, Lmax=Lmax, grid=x) for x in (g, c))
    a, b = np.real(maps.alm_power(q - qc)), np.real(maps.alm_power(q))
    L = np.arange(10, Lmax)
    assert np.sqrt(a[L].sum() / b[L].sum()) < 5e-3


def _patch(nside=64, lmax=100, radius=20):
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th = hb.pix2ang(np.arange(hb.npix()))[:, 0]
    nP = np.where(th < radius * DEG, 4 * np.pi / hb.npix() / (1.0 * DEG / 60) ** 2, 0.0)
    return CurvedPixelNoise.healpix(nside, lmax, ninv_P=nP, beam_P=gaussian_beam(200.0, lmax, lmin=2), fields="EB"), th


def test_map_on_cap_and_errors():
    N, th = _patch()
    kw = dict(spec=qb.spectra.camb_spectra(1000), Lmax=80, lmax_unl=160, mf="none", nthreads=1)
    F, C = MAPLensing(noise=N, **kw), MAPLensing(noise=N, cap=55 * DEG, **kw)
    assert isinstance(C.op, CapLensingOp) and C.op.radius == 55 * DEG
    d, _ = F.simulate(np.random.default_rng(6))
    a, b = (M.run(None, d[1], d[2], n_iter=2, init="newton", cg_tol=1e-6) for M in (F, C))
    x, y = (np.real(maps.alm_power(v)) for v in (a.phi[-1] - b.phi[-1], a.phi[-1]))
    L = np.arange(2, 81.0)
    assert (x[2:] * L ** 5).sum() < 0.03 ** 2 * (y[2:] * L ** 5).sum()
    assert MAPLensing(noise=N, cap=True, **kw).op.radius > th[N.ninv_P[0] > 0].max()
    with pytest.raises(ValueError, match="turn the patch"):
        MAPLensing(noise=N, cap=10 * DEG, **kw)
    with pytest.raises(ValueError, match="pixel noise"):
        MAPLensing(qb.Experiment(delta_T=5, fwhm=10, lmax_T=100, lmax_P=100), "EB", cap=True, **kw)
