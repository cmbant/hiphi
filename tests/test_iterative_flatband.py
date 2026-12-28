"""The compiled kernels of iterative/_flat.c against their numpy versions: grids and bands (flatband.Band), strip blocks, tiles and the
operators of the flat sky."""
import copy

import numpy as np
import pytest

from hiphi import estimators as es
from hiphi.iterative import FlatLensingOp, FlatPixelNoise, WienerFilter, _clib, flatband, gaussian_beam
from hiphi.iterative.flatstrip import make_flat_strip_precond
from hiphi.iterative.harmonic import FIELDS, PerMode

pytestmark = pytest.mark.skipif(_clib.flat() is None, reason="needs a C compiler")


def _both(monkeypatch, run):
    """run() with the kernels (on one thread and on several) and without them."""
    monkeypatch.setattr(flatband, "NPAR", 1)
    out = run()
    monkeypatch.setattr(flatband, "NPAR", 10 ** 9)
    one = run()
    monkeypatch.setattr(_clib, "flat", lambda: None)
    ref = run()
    monkeypatch.undo()
    return [(a, b) for o in (out, one) for a, b in zip(o, ref, strict=True)]


@pytest.mark.parametrize("n,kmax", [(16, 0), (16, 7.2), (33, 9.9), (33, 16.2), (64, 20.0)])
def test_band(n, kmax, monkeypatch):
    rng = np.random.default_rng(0)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)  # noqa: E731
    k = np.fft.fftfreq(n, 1 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    band = flatband.Band((np.hypot(kx, ky) <= kmax) & (np.maximum(abs(kx), abs(ky)) <= (n - 1) // 2), 3)
    e2, w = np.exp(2j * np.arctan2(ky, kx)), rng.random((n, n))
    a, b, x, y = cplx(n, n), cplx(n, n), cplx(3, n, n), cplx(3, n, n)
    grids = {g: cplx(g, g) for g in (2 * band.kmax + 1, 2 * band.kmax + 2, n + 7)}
    v = rng.standard_normal((n + 7, n + 7))

    def run():
        out = [np.array(band.dot(x, y)), band.permode([(0, 0, w), (0, 1, e2.real.copy()), (1, 1, w)], x, 3),
               band.real(n + 7, a, w=w), band.fourier(v, w=w), band.fourier_pol(v + 0j, e2, w=w), band.gather(np.fft.rfft2(v))]
        for g, P in grids.items():
            for single in (False, True):
                out += [band.scatter(g, a, w=w, single=single), band.scatter(g, a, b, w=w, e2=e2, factor=0.3, single=single),
                        band.scatter(g, a, e2=e2, single=single)]
                Q = P.astype(np.complex64) if single else P
                out += [band.gather(Q, w=w, factor=0.3), band.gather(Q, e2=e2)]
        return out

    for p, q in _both(monkeypatch, run):
        assert p.shape == q.shape and p.dtype == q.dtype
        assert np.max(np.abs(p - q)) <= (1e-6 if p.dtype == np.complex64 else 1e-13) * np.max(np.abs(q))
    h = np.fft.fft2(rng.standard_normal((n, n)))                                 # against plain transforms
    assert np.allclose(band.real(n, h), np.fft.ifft2(np.where(band.mask, h, 0)).real * n * n, atol=1e-10 * n * n)
    assert np.allclose(band.fourier(v[:n, :n]), np.where(band.mask, np.fft.fft2(v[:n, :n]), 0), atol=1e-10 * n * n)


def _filter_inputs(n=32, ld=300, box=np.radians(12.0)):
    l = np.arange(ld + 1.0)
    C = es.teb_matrix(ld, TT=1e3 / (l + 10.0) ** 2)
    C[:2] = 0.0
    x = (np.arange(n) - n / 2) / n
    op = FlatLensingOp(n, box, ld, ld, nthreads=1)
    noise = FlatPixelNoise(n, box, ld, ninv_T=(np.hypot(x[:, None], x) < 0.35) * (box / n) ** 2 * 3 / C[ld, 0, 0],
                           beam_T=gaussian_beam(10.0, ld, lmin=2), fields="T", nthreads=1)
    return op, noise, C


def test_copies_of_preconditioners_have_their_own_factors():
    op, noise, C = _filter_inputs()
    M = make_flat_strip_precond(op, noise, PerMode(op, C, "dat", "T").sqrt(), "T", tiles=True)
    X = np.fft.fft2(np.random.default_rng(2).standard_normal((1, 1, op.n, op.n))) * op.band_dat
    for P in (*M.Bs, M.tiles):
        ref, Q = P.apply_dat_batch(X), copy.deepcopy(P)
        for a in (b[2] for b in P._flat) if hasattr(P, "_flat") else (V for _, V in P._tiles):
            a[:] = np.nan
        assert np.array_equal(Q.apply_dat_batch(X), ref)


def test_delens_with_tight_nufft_accuracy():
    """prec_epsilon below the limit of the single-precision transforms."""
    op, _, C = _filter_inputs()
    N = np.zeros_like(C)
    N[:, 0, 0] = 0.01 * C[-1, 0, 0]
    wf = WienerFilter(op, C, N, fields="T", Clen=C, prec_epsilon=1e-7)
    rng = np.random.default_rng(4)
    d = np.fft.fft2(rng.standard_normal((1, op.n, op.n))) * op.band_dat
    st = op.deflection(np.fft.fft2(rng.standard_normal((op.n, op.n))) * op.band_unl * 1e-9)
    assert wf.solve(st, d, method="delens", tol=1e-6)[3]["converged"]


def test_band_checks_shape():
    band = flatband.Band(np.hypot(*np.meshgrid(*2 * [np.fft.fftfreq(16, 1 / 16)])) < 6)
    for shape in ((3, 8, 8), (4, 16, 16), (2, 16, 16)):
        with pytest.raises(ValueError):
            band.permode([(0, 0, np.ones((16, 16)))], np.ones(shape, complex), 3)
    x, c = np.ones((1, 16, 16), complex), np.random.default_rng(1).random((16, 16))
    with pytest.raises(ValueError):
        band.permode([(0, 0, np.ones((8, 8)))], x, 1)
    ref = band.permode([(0, 0, c)], x, 1)
    for a in (np.asfortranarray(c), c.astype(np.float32)):                       # any layout and precision
        assert np.allclose(band.permode([(0, 0, a)], x, 1), ref, rtol=1e-6, atol=0)


def test_band_needs_filled_symmetric_mask():
    k = abs(np.fft.fftfreq(16, 1 / 16))
    disc = np.hypot(k[:, None], k) < 6
    for bad in (disc & (k > 1), disc & (np.arange(16) < 9), np.ones((16, 16), bool)):
        with pytest.raises(ValueError):
            flatband.Band(bad)


@pytest.mark.medium
@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
@pytest.mark.parametrize("qu", [False, True])
def test_preconditioner_and_operators(fields, qu, monkeypatch):
    n, box, ld = 32, np.radians(12.0), 300
    l = np.arange(ld + 1.0)
    TT, EE = 1e3 / (l + 10.0) ** 2, 30.0 / (l + 10.0) ** 2
    C = es.teb_matrix(ld, TT=TT, EE=EE, BB=0.2 * EE, TE=0.4 * np.sqrt(TT * EE))
    C[:2] = 0.0
    x = (np.arange(n) - n / 2) / n
    w = (np.hypot(x[:, None], x) < 0.35) * (1 + 0.3 * np.cos(9 * x)) * (box / n) ** 2 * 3 / C[ld, 0, 0]
    wP = w * C[ld, 0, 0] / C[ld, 1, 1]
    beam = gaussian_beam(10.0, ld, lmin=2)
    rng = np.random.default_rng(1)
    grid = lambda: np.fft.fft2(rng.standard_normal((n, n)))  # noqa: E731
    R, phi = [[grid() for _ in fields] for _ in range(3)], grid() * 1e-6
    U = [grid() for _ in fields]

    def run():
        op = FlatLensingOp(n, box, ld, ld, epsilon=1e-10, nthreads=2)
        noise = FlatPixelNoise(n, box, ld, ninv_T=w if "T" in fields else None, ninv_P=None if fields == "T" else (wP, 0.1 * wP, 0.8 * wP) if qu else wP,
                               beam_T=beam, beam_P=beam, fields=fields, nthreads=2)
        S = PerMode(op, C, "dat", fields).sqrt()
        X = np.array(R) * op.band_dat
        M = make_flat_strip_precond(op, noise, S, fields, tiles=True)
        out = [B.apply_dat_batch(X) for B in M.Bs] + [M.apply_dat_batch(X), M(X[0]), M.tiles.apply_dat_batch(X), M.tiles(X[0])]
        d, e = [None] * 3, [None] * 3
        for i, u, r in zip(FIELDS[fields], U, X[0]):
            d[i], e[i] = u * op.band_unl, r
        st = op.deflection(phi * op.band_unl)
        return out + [a for a in op.forward(st, *d) + op.adjoint(st, *e) + op.grad_qd(st, e, d, ld) if a is not None]

    pairs = _both(monkeypatch, run)
    assert len(pairs) > 10
    for p, q in pairs:
        assert np.max(np.abs(p - q)) < 1e-5 * np.max(np.abs(q))                 # (blocks and tiles can be in single precision)
