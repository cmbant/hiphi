"""Flat-sky strip-block preconditioners (iterative/flatstrip.py):
- a strip block is the exact inverse of the whitened operator for a weight depending on one pixel axis (T, EB, TEB
  with a TE correlation and B power, asymmetric profiles, both axes, even and odd n);
- the two-strip sweep is symmetric and positive, and converges on a sharp high-S/N patch where the isotropic
  preconditioner does not;
- overlapping tiles give a small condition number on a disc and on an irregular footprint (unequal Q and U noise with a
  QU term, a field without data), alone and inside the sweep;
- WienerFilter "dual_fcg" on a masked flat box agrees with the "data" solver at phi = 0 and at a lensed phi."""
import gc
import pickle
import weakref

import numpy as np
import pytest

from hiphi import estimators as es
from hiphi.iterative import FlatLensingOp, FlatPixelNoise, WienerFilter, gaussian_beam
from hiphi.iterative.flatstrip import _StripBlockPrecond, _StripSweepPrecond, make_flat_strip_precond, strip_axes
from hiphi.iterative.cgsolvers import _solve_harm_pcg_energy, _solve_harm_pcg_energy_batch
from hiphi.iterative.harmonic import _dot, FIELDS, PerMode


def _spec(lmax, snr=1.0, cbb=0.2):
    l = np.arange(lmax + 1.0)
    TT, EE = 1e3 / (l + 10.0) ** 2, 30.0 / (l + 10.0) ** 2
    C = es.teb_matrix(lmax, TT=TT, EE=EE, BB=cbb * EE, TE=0.4 * np.sqrt(TT * EE)) * snr
    C[:2] = 0.0
    return C


def _setup(n, fields, w, snr=1.0, ld=200, box=np.radians(15.0)):
    op = FlatLensingOp(n, box, ld, ld, epsilon=1e-10, nthreads=1)
    beam = gaussian_beam(10.0, ld, lmin=2)
    C = _spec(ld)
    wn = w * (box / n) ** 2 * snr / C[ld, 0, 0]
    noise = FlatPixelNoise(n, box, ld, ninv_T=wn if "T" in fields else None,
                           ninv_P=wn * C[ld, 0, 0] / C[ld, 1, 1] if "E" in fields else None,
                           beam_T=beam, beam_P=beam, fields=fields, nthreads=1)
    S = PerMode(op, C, "dat", fields).sqrt()
    return op, noise, S, C


def _rand(op, rng, nf):
    return np.stack([np.where(op.band_dat, np.fft.fft2(rng.standard_normal((op.n, op.n))), 0) for _ in range(nf)])


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
@pytest.mark.parametrize("n,axis", [(24, 0), (24, 1), (25, 0)])
def test_strip_block_exact_inverse(fields, n, axis, monkeypatch):
    monkeypatch.setattr(_StripBlockPrecond, "SNR_MIN", 0.0)              # (all modes, in double precision)
    monkeypatch.setattr(_StripBlockPrecond, "SNR_SINGLE", 0.0)
    rng = np.random.default_rng(7)
    prof = np.where((np.arange(n) > 3) & (np.arange(n) < 0.7 * n), rng.uniform(0.3, 1.0, n), 0.0)   # asymmetric
    w = np.repeat(prof[:, None], n, 1) if axis == 0 else np.repeat(prof[None, :], n, 0)
    op, noise, S, _ = _setup(n, fields, w, snr=300.0)
    (ax, wT, wP), = strip_axes(noise)
    assert ax == axis
    M = _StripBlockPrecond(op, noise, S, fields, ax, wT, wP)
    v = _rand(op, rng, len(FIELDS[fields]))
    Av = v + S(noise.apply_Ninv(S(v)))
    assert np.max(np.abs(M(Av) - v)) < 1e-9 * np.max(np.abs(v))
    out = M(v)                                   # Hermitian grids stay Hermitian
    neg = (-np.arange(n)) % n
    assert np.max(np.abs(out - np.conj(out[:, neg][:, :, neg]))) < 1e-12 * np.max(np.abs(out))


@pytest.mark.parametrize("fields", ["T", "TEB"])
def test_strip_sweep_patch(fields):
    rng = np.random.default_rng(8)
    n = 48
    x = np.arange(n) / n
    w = np.outer(np.abs(x - 0.5) < 0.3, np.abs(x - 0.45) < 0.33).astype(float)
    w[20:22, 22:24] = 0.0                        # a hole
    w *= 1.0 + 0.5 * np.sin(2 * np.pi * x)[:, None]
    op, noise, S, _ = _setup(n, fields, w, snr=3e3, ld=400)
    M = make_flat_strip_precond(op, noise, S, fields)
    assert isinstance(M, _StripSweepPrecond) and M.factor_nbytes() > 0
    nf = len(FIELDS[fields])
    a, b = _rand(op, rng, nf), _rand(op, rng, nf)
    assert abs(_dot(op, a, M(b)) - _dot(op, M(a), b)) < 1e-9 * abs(_dot(op, a, M(b)))
    assert _dot(op, a, M(a)) > 0

    def A0(u):
        return u + S(noise.apply_Ninv(S(u)))

    rhs = S(noise.data_to_harm(tuple(rng.standard_normal((n, n)) for _ in range(1 if fields == "T" else 3))))
    u, it, res = _solve_harm_pcg_energy(op, A0, M, rhs, tol=1e-7, maxiter=80)
    assert res[-1] < 1e-7 and it < 60
    assert np.sqrt(_dot(op, rhs - A0(u), rhs - A0(u)) / _dot(op, rhs, rhs)) < 1e-6
    M_iso = S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "dat", fields))
    assert _solve_harm_pcg_energy(op, A0, M_iso, rhs, tol=1e-7, maxiter=80)[2][-1] > 1e-4


def test_no_strip_without_edge():
    n = 24
    x = np.arange(n) / n
    w = 1.0 / (1.0 + np.outer(np.sin(np.pi * x) ** 2, np.cos(np.pi * x) ** 2))      # depth varies by 2, no edge
    op, noise, S, _ = _setup(n, "T", w)
    assert strip_axes(noise) == [] and make_flat_strip_precond(op, noise, S, "T") is None


@pytest.mark.medium
@pytest.mark.parametrize("fields", ["T", "TEB"])
@pytest.mark.parametrize("shape", ["rectangle", "disc"])
def test_flat_dual_fcg_matches_data(fields, shape):
    rng = np.random.default_rng(9)
    n, box, ld, lu = 32, np.radians(15.0), 250, 300
    x = np.arange(n) / n
    w = np.outer(np.abs(x - 0.5) < 0.36, np.abs(x - 0.5) < 0.4) * (1.0 + 0.4 * np.cos(2 * np.pi * x)[None, :])
    if shape == "disc":
        w = w * (np.hypot(x[:, None] - 0.5, x[None, :] - 0.5) < 0.38)
    C = _spec(lu, cbb=0.0)
    Clen = _spec(ld, cbb=0.05)
    op = FlatLensingOp(n, box, ld, lu, band=ld + lu + ld, epsilon=1e-10, nthreads=1)
    beam = gaussian_beam(8.0, ld, lmin=2)
    wn = w * (box / n) ** 2 * 100.0 / C[ld, 0, 0]
    noise = FlatPixelNoise(n, box, ld, ninv_T=wn if "T" in fields else None,
                           ninv_P=wn * C[ld, 0, 0] / C[ld, 1, 1] if "E" in fields else None,
                           beam_T=beam, beam_P=beam, fields=fields, nthreads=1)
    wf = WienerFilter(op, C, noise=noise, Clen=Clen)
    assert (getattr(wf._get_flat_strip("len")[1], "tiles", None) is not None) == (shape == "disc")
    d = tuple(rng.standard_normal((n, n)) * np.sqrt(C[20, 0, 0]) / box * n for _ in range(1 if fields == "T" else 3))
    st = op.deflection(np.where(op.band_phi(ld), np.fft.fft2(rng.standard_normal((n, n))) * 3e-10, 0))
    for s in (None, st):
        x1, xb1, _, i1 = wf.solve(s, d, tol=1e-9, maxiter=300, method="dual_fcg")
        x2, xb2, _, i2 = wf.solve(s, d, tol=1e-9, maxiter=2000, method="data")
        assert i1["converged"] and i2["converged"]
        assert i1["iters"] < 60
        assert np.max(np.abs(x1 - x2)) < 1e-5 * np.max(np.abs(x2))
        assert np.max(np.abs(xb1 - xb2)) < 1e-5 * np.max(np.abs(xb2))
        assert abs(i1["r_ninv_r"] - i2["r_ninv_r"]) < 1e-6 * abs(i2["r_ninv_r"])


def test_strip_footprint_guard():
    from hiphi.iterative.flatstrip import strip_footprint_ok
    n = 32
    x = np.arange(n) / n
    rect = np.outer(np.abs(x - 0.5) < 0.3, np.abs(x - 0.5) < 0.4).astype(float)
    holes = rect.copy()
    holes[12:14, 15:17] = 0.0
    disc = (np.hypot(x[:, None] - 0.5, x[None, :] - 0.5) < 0.35).astype(float)
    assert strip_footprint_ok(_setup(n, "T", rect)[1]) and strip_footprint_ok(_setup(n, "TEB", holes)[1])
    assert not strip_footprint_ok(_setup(n, "T", disc)[1])


def test_diagonal_strip_and_diamond():
    """A weight depending on (i + j) mod n is inverted exactly; a diamond patch selects the diagonal pair."""
    rng = np.random.default_rng(11)
    n = 24
    i, j = np.indices((n, n))
    prof = np.where((np.arange(n) > 4) & (np.arange(n) < 17), rng.uniform(0.4, 1.0, n), 0.0)
    for fields in ("T", "TEB"):
        op, noise, S, _ = _setup(n, fields, prof[(i + j) % n], snr=300.0)
        (ax, wT, wP), = strip_axes(noise)
        assert ax == 2
        M = _StripBlockPrecond(op, noise, S, fields, ax, wT, wP)
        v = _rand(op, rng, len(FIELDS[fields]))
        assert np.max(np.abs(M(v + S(noise.apply_Ninv(S(v)))) - v)) < 1e-9 * np.max(np.abs(v))
    n = 48
    i, j = np.indices((n, n))
    w = ((np.abs((i + j) % n - 24) < 12) & (np.abs((i - j) % n - 24) < 14)).astype(float)
    op, noise, S, _ = _setup(n, "T", w, snr=3e3, ld=400)
    from hiphi.iterative.flatstrip import strip_footprint_ok
    assert [a[0] for a in strip_axes(noise)] == [2, 3] and strip_footprint_ok(noise)
    M = make_flat_strip_precond(op, noise, S, "T")
    rhs = S(noise.data_to_harm((rng.standard_normal((n, n)),)))
    u, it, res = _solve_harm_pcg_energy(op, lambda x: x + S(noise.apply_Ninv(S(x))), M, rhs, tol=1e-7, maxiter=80)
    assert res[-1] < 1e-7 and it < 60


def test_flat_solve_zero_batch():
    rng = np.random.default_rng(12)
    n, box, ld = 32, np.radians(15.0), 250
    x = np.arange(n) / n
    w = np.outer(np.abs(x - 0.5) < 0.36, np.abs(x - 0.5) < 0.4).astype(float)
    C = _spec(ld, cbb=0.0)
    op = FlatLensingOp(n, box, ld, ld, epsilon=1e-10, nthreads=2)
    beam = gaussian_beam(8.0, ld, lmin=2)
    wn = w * (box / n) ** 2 * 100.0 / C[ld, 0, 0]
    noise = FlatPixelNoise(n, box, ld, ninv_T=wn, ninv_P=wn * C[ld, 0, 0] / C[ld, 1, 1], beam_T=beam, beam_P=beam,
                           fields="TEB", nthreads=2)
    wf = WienerFilter(op, C, noise=noise)
    assert wf.can_batch_zero("dual_fcg") and not wf.can_batch_zero("data")
    ds = [tuple(rng.standard_normal((n, n)) for _ in range(3)) for _ in range(3)]
    bat = wf.solve_zero_batch(ds, tol=1e-9, maxiter=200, method="dual_fcg")
    for d, (xw, xb, u, info) in zip(ds, bat):
        x1, xb1, u1, i1 = wf.solve(None, d, tol=1e-9, maxiter=200, method="dual_fcg")
        assert info["converged"] and i1["converged"]
        assert np.max(np.abs(xw - x1)) < 1e-7 * np.max(np.abs(x1))
        assert np.max(np.abs(xb - xb1)) < 1e-7 * np.max(np.abs(xb1))
        assert abs(info["r_ninv_r"] - i1["r_ninv_r"]) < 1e-8 * abs(i1["r_ninv_r"])


def _real_matrices(op, noise, S, M, nf):
    """The whitened operator and a preconditioner as symmetric matrices on real maps of the band."""
    n = op.n
    N = nf * n * n
    A, P = np.empty((N, N)), np.empty((N, N))
    for i in range(N):
        e = np.zeros(N)
        e[i] = 1.0
        v = np.fft.fft2(e.reshape(nf, n, n)) * op.band_dat / n
        A[:, i] = (np.fft.ifft2(v + S(noise.apply_Ninv(S(v)))).real * n).ravel()
        P[:, i] = (np.fft.ifft2(M(v)).real * n).ravel()
    return A, P


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_strip_block_without_weak_modes(fields):
    """Leaving out the modes of signal to noise below 0.1, and single precision, keep the spectrum of M A within the
    bound for a cut along one direction, where the full blocks are the exact inverse."""
    n = 16
    x = np.arange(n) / n
    w = np.repeat(((x > 0.2) & (x < 0.8))[:, None] * 1.0, n, 1)
    for snr in (0.1, 3.0, 300.0):
        op, noise, S, _ = _setup(n, fields, w, snr=snr)
        (ax, wT, wP), = strip_axes(noise)
        M = _StripBlockPrecond(op, noise, S, fields, ax, wT, wP)
        nf = len(FIELDS[fields])
        m = sum(len(b[1]) for b in M.blocks)
        types = {b[3].real.dtype.name for b in M.blocks}                         # (packed as real numbers with the compiled kernels)
        if snr == 3.0:
            assert 0 < m < nf * np.sum(op.band_dat[:, :n // 2 + 1]) and "float32" in types
        elif snr == 300.0:
            assert "float64" in types
        A, P = _real_matrices(op, noise, S, M, nf)
        ev, V = np.linalg.eigh(A)
        keep = ev > 0.5
        Q = V[:, keep] * np.sqrt(ev[keep])
        assert np.max(np.abs(P - P.T)) < 1e-6 * np.max(np.abs(P))
        e = np.linalg.eigvalsh(Q.T @ (0.5 * (P + P.T)) @ Q)
        assert e[0] > 0.6 and e[-1] < 1.56, (snr, e[0], e[-1])


@pytest.mark.medium
@pytest.mark.parametrize("fields,case", [("T", "disc"), ("EB", "QU"), ("TEB", "QU"), ("TEB", "no T")])
def test_tiles_spectrum(fields, case):
    """Dense check of the spectrum of M A for the tiles alone and between the strips: SPD, well conditioned (the
    unpreconditioned condition number is above 1e4), and the batched application equal to the single one."""
    n = 20
    x = np.arange(n) / n - 0.5
    r = np.hypot(x[:, None], x[None, :])
    w = (r < 0.36) * (1.0 + 0.5 * np.sin(7.0 * x))
    op, noise, S, _ = _setup(n, fields, w, snr=1000.0)
    if case != "disc":
        q = noise.ninv_P[0]
        nP = (1.5 * q, 0.8 * q * np.cos(9.0 * x)[None, :], 0.6 * q)
        nT = None if noise.ninv_T is None else (0.0 if case == "no T" else 1.0) * noise.ninv_T
        noise = FlatPixelNoise(n, op.box, 200, ninv_T=nT, ninv_P=nP, beam_T=noise.beam_T, beam_P=noise.beam_P,
                               fields=fields, nthreads=2)
    nf = len(FIELDS[fields])
    for axes in (None, []):
        M = make_flat_strip_precond(op, noise, S, fields, axes=axes, tiles=True)
        A, P = _real_matrices(op, noise, S, M, nf)
        ev, V = np.linalg.eigh(A)
        keep = ev > 0.5                                  # (the modes outside the band are not represented)
        Q = V[:, keep] * np.sqrt(ev[keep])
        assert ev[-1] / ev[keep][0] > 1e4
        assert np.max(np.abs(P - P.T)) < 1e-5 * np.max(np.abs(P))
        e = np.linalg.eigvalsh(Q.T @ (0.5 * (P + P.T)) @ Q)
        assert e[0] > 0 and e[-1] / e[0] < (6.0 if axes is None else 40.0), (e[0], e[-1])
        X = np.stack([_rand(op, np.random.default_rng(i), nf) for i in range(3)])
        np.testing.assert_allclose(M.apply_dat_batch(X), np.stack([M(v) for v in X]), atol=1e-5 * np.max(np.abs(X)))


def test_tile_over_the_box_is_exact():
    """Tiles as large as the box (cells of half the box: four copies, damped by 1/4), without
    truncation or depth threshold, give the exact inverse for any weight."""
    from hiphi.iterative.flatstrip import _TileSchwarz
    n = 20
    rng = np.random.default_rng(3)
    op, noise, S, _ = _setup(n, "EB", rng.uniform(0.0, 1.0, (n, n)) * (rng.uniform(size=(n, n)) > 0.4), snr=30.0)
    T = _TileSchwarz(op, noise, S, "EB", [n // 2], drop=1e-12, depth_ratio=1.0)
    v = _rand(op, rng, 2)
    err = T(v + S(noise.apply_Ninv(S(v)))) - v
    assert T.n_tiles == 4 and np.max(np.abs(err)) < 1e-4 * np.max(np.abs(v))


def test_large_hole_gets_tiles():
    """A hole well below 5% of the box but many correlation lengths wide is not left to the conjugate gradients."""
    n = 64
    x = np.arange(n) / n - 0.5
    op, noise, S, _ = _setup(n, "T", (np.hypot(x[:, None], x[None, :]) > 0.11).astype(float), snr=1e4, ld=600)
    M = make_flat_strip_precond(op, noise, S, "T")
    assert type(M).__name__ == "_TileSchwarz"
    rng = np.random.default_rng(4)
    b = S(noise.data_to_harm((rng.standard_normal((n, n)),)))
    _, it, res = _solve_harm_pcg_energy(op, lambda u: u + S(noise.apply_Ninv(S(u))), M, b, tol=1e-6, maxiter=100)
    assert res[-1] < 1e-6 and it < 40


def test_whitened_extended_preconditioner():
    """Isotropic "whitened" with lmax_unl > lmax_dat: exact at phi = 0, and at a lensed phi converged to the "delens"
    solution from a cold and from a warm start, in many fewer iterations than with the phi = 0 preconditioner."""
    from hiphi.iterative import IsotropicNoise
    rng = np.random.default_rng(5)
    n, box, ld, lu = 64, np.radians(15.0), 400, 600
    op = FlatLensingOp(n, box, ld, lu, epsilon=1e-10, nthreads=1)
    C, Clen = _spec(lu, cbb=0.0), _spec(ld, cbb=0.05)
    Ninv = np.zeros((ld + 1, 3, 3))
    for i in (1, 2):
        Ninv[2:, i, i] = 300.0 / C[ld, 1, 1]
    wf = WienerFilter(op, C, Ninv, "EB", Clen=Clen)
    assert isinstance(wf.noise, IsotropicNoise)
    d = _rand(op, rng, 2) * np.sqrt(C[50, 1, 1])
    assert wf.solve(None, d, tol=1e-8, method="whitened")[3]["iters"] <= 1
    phi = np.where(op.band_phi(ld), np.fft.fft2(rng.standard_normal((n, n))) * 2e-10, 0)
    st = op.deflection(phi)
    x0 = wf.solve(st, d, tol=1e-10, maxiter=1000, method="delens")[0]
    x1, _, u1, i1 = wf.solve(st, d, tol=1e-7, maxiter=400, method="whitened")
    x2, _, _, i2 = wf.solve(st, d, u0=0.7 * u1, tol=1e-7, maxiter=400, method="whitened")
    wf._M_iso_len = wf.M_iso
    i3 = wf.solve(st, d, tol=1e-7, maxiter=400, method="whitened")[3]
    assert i1["converged"] and i2["converged"] and i1["iters"] < 0.6 * i3["iters"], (i1["iters"], i3["iters"])
    for x in (x1, x2):
        assert np.max(np.abs(x - x0)) < 1e-4 * np.max(np.abs(x0))


def test_describe():
    """MAPLensing.describe names the method and the preconditioner in use, and keeps the one it sets up."""
    from hiphi.iterative import MAPLensing
    n, box, lm = 32, np.radians(10.0), 250
    x = np.abs(np.arange(n) / n - 0.5)
    C = _spec(800, cbb=0.0)
    spec = {f"{k}_{f}": C[:, i, j] for k in ("unl", "len") for f, i, j in (("TT", 0, 0), ("EE", 1, 1), ("BB", 2, 2),
                                                                          ("TE", 0, 1))}
    spec["pp"] = 1e-7 / (np.arange(801.0) + 10) ** 4
    beam = gaussian_beam(2.0, lm)
    for w, text in ((np.outer(x < 0.3, x < 2), "strip blocks ("), (np.outer(x < 0.3, x < 0.3), "two sets of strip blocks (")):
        noise = FlatPixelNoise(n, box, lm, ninv_T=w * (box / n) ** 2 * 1e4 / C[lm, 0, 0], beam_T=beam, fields="T", nthreads=1)
        mp = MAPLensing(spec=spec, noise=noise, Lmax=lm, lmax_unl=lm + 100, mf="none", nthreads=1)
        s = mp.describe()
        assert "flat-sky T on 32 x 32" in s and "'dual_fcg'" in s and text in s and s.endswith("MB)"), s
        assert mp.describe() == s
        mp = MAPLensing(spec=spec, noise=noise, Lmax=lm, lmax_unl=lm + 100, mf="none", nthreads=1, prec="iso",
                        cg_method="dual_fcg")
        assert mp.describe().endswith("isotropic preconditioner") and not mp.wf.__dict__.get("_flat_strip_cache")
    # a much deeper pixel in Q and U does not make the temperature look shallow
    w = np.outer(x < 0.3, x < 0.3) * (box / n) ** 2 / C[lm, 0, 0]
    hot = 1e-2 * w * C[lm, 0, 0] / C[lm, 1, 1]
    hot[n // 2, n // 2] *= 1e5
    noise = FlatPixelNoise(n, box, lm, ninv_T=1e4 * w, ninv_P=hot, beam_T=beam, beam_P=beam, fields="TEB", nthreads=1)
    assert MAPLensing(spec=spec, noise=noise, Lmax=lm, lmax_unl=lm + 100, mf="none", nthreads=1).cg_method == "dual_fcg"
    # beam-limited but deep polarization with a cut along one direction: strip blocks, as on the sphere
    b = gaussian_beam(120.0, lm)
    noise = FlatPixelNoise(n, box, lm, ninv_P=np.outer(x < 0.3, x < 2) * (box / n) ** 2 * 1e5 / C[lm, 1, 1], beam_P=b, fields="EB",
                           nthreads=1)
    snr = C[2:lm + 1, 1, 1] * b[2:lm + 1] ** 2 * 1e5 / C[lm, 1, 1]
    assert snr[-1] < 1 and snr.max() > 1e4
    assert MAPLensing(spec=spec, noise=noise, Lmax=lm, lmax_unl=lm + 100, mf="none", nthreads=1).cg_method == "dual_fcg"


def test_unequal_qu_weights_and_shared_preconditioner():
    """Unequal Q and U weights on a disc (the peak weight times dx^2 / dx^2 can be a rounding error below the weight
    itself, which gave NaN and a zero solution reported as converged); the preconditioner kept with the noise model is
    shared between filters, not pickled, and freed with the model."""
    rng = np.random.default_rng(8)
    n, ld = 32, 250
    x = np.arange(n) / n - 0.5
    C = _spec(ld, cbb=0.0)
    disc = np.hypot(x[:, None], x[None, :]) < 0.35
    d = tuple(rng.standard_normal((n, n)) for _ in range(2))
    op, _, _, _ = _setup(n, "EB", disc * 1.0, ld=ld)
    dx2 = (op.box / n) ** 2
    top = 300.0 * dx2 / C[ld, 1, 1]
    top = next(v for v in top * (1.0 + 1e-3 * np.arange(1000)) if v / dx2 * dx2 < v)
    noise = FlatPixelNoise(n, op.box, ld, ninv_P=(0.2 * top * disc, top * disc), beam_P=gaussian_beam(8.0, ld, lmin=2),
                           fields="EB", nthreads=1)
    wf = WienerFilter(op, C, noise=noise)
    x1, _, _, i1 = wf.solve(None, d, tol=1e-8, maxiter=300, method="dual_fcg")
    x2, _, _, i2 = wf.solve(None, d, tol=1e-8, maxiter=2000, method="data")
    assert i1["converged"] and i2["converged"] and np.max(np.abs(x1 - x2)) < 1e-5 * np.max(np.abs(x2))
    assert WienerFilter(op, C, noise=noise)._get_flat_strip("unl")[1] is wf._get_flat_strip("unl")[1]
    assert not hasattr(pickle.loads(pickle.dumps(noise)), "_flat_strip_shared")
    ref = weakref.ref(noise)
    gc.disable()
    try:
        del wf, noise
        assert ref() is None
    finally:
        gc.enable()


def test_nan_preconditioner_is_not_converged():
    op, noise, S, _ = _setup(16, "T", np.ones((16, 16)))
    b = _rand(op, np.random.default_rng(1), 1)
    nan = lambda x: x * np.nan                                    # noqa: E731
    assert _solve_harm_pcg_energy(op, lambda x: x, nan, b)[2][-1] == np.inf
    assert _solve_harm_pcg_energy_batch(op, lambda x: x, nan, b[None])[2][0][-1] == np.inf


def test_tiles_hole_position_and_deep_pixel():
    """The iteration count does not depend on where a hole lies relative to the tiles (every pixel is in four tiles, also
    when the cells do not divide n), and one very deep pixel does not switch the tiles off."""
    n = 64
    X, Y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")

    def solve(w):
        op, noise, S, _ = _setup(n, "T", w.astype(float), snr=1e4, ld=600)
        M = make_flat_strip_precond(op, noise, S, "T")
        b = S(noise.data_to_harm((np.random.default_rng(4).standard_normal((n, n)),)))
        _, it, res = _solve_harm_pcg_energy(op, lambda u: u + S(noise.apply_Ninv(S(u))), M, b, tol=1e-6, maxiter=250)
        assert res[-1] < 1e-6
        return it

    for shift in (0, 5, 10, 12):
        assert solve(np.hypot(X - 20 - shift, Y - 20 - shift) > 10.0) < 35
    w = 1.0 * (np.hypot(X - 32, Y - 32) < 23)
    w[30, 33] = 2000.0
    solve(w)


def test_auto_method_depth_variation():
    """cg_method="auto" for EB: "whitened" when the depth varies without a cut, also with one much deeper pixel, and a
    dual method with unobserved pixels; the solutions agree at a lensed phi."""
    from hiphi.iterative import MAPLensing
    n, box, ld = 64, np.radians(12.0), 700
    l = np.arange(2601.0)
    EE = np.where(l < 2, 0, 30.0 / (l + 10.0) ** 2)
    spec = dict(len_TT=100 * EE, len_EE=EE, len_BB=0.01 * EE, len_TE=0 * EE, unl_TT=100 * EE, unl_EE=EE, unl_BB=0 * EE,
                unl_TE=0 * EE, pp=np.where(l < 1, 0, 1e-7 / (l + 1.0) ** 4))
    y = 2 * np.pi * np.arange(n) / n
    w = 30.0 ** (-0.5 * (1 - np.sin(y)[:, None] * np.cos(y))) * (box / n) ** 2 * 100.0 / EE[ld]
    deep, cut = w.copy(), w.copy()
    deep[3, 4] *= 100.0
    cut[:20] = 0.0

    def solver(w, **kw):
        noise = FlatPixelNoise(n, box, ld, ninv_P=w, fields="EB", nthreads=1)
        return MAPLensing(noise=noise, fields="EB", spec=spec, mf="none", lmax_unl=ld + 200, Lmax=ld, nthreads=1, **kw)

    mp = solver(w)
    assert mp.cg_method == "whitened" and solver(deep).cg_method == "whitened"
    assert solver(cut).cg_method == "delens"
    X, phi = mp.simulate(1)
    d, st = mp.data(q=X[1], u=X[2]), mp.op.deflection(phi)
    x1, _, _, i1 = mp.wf.solve(st, d, tol=1e-8, maxiter=400, method="whitened")
    x2, _, _, i2 = mp.wf.solve(st, d, tol=1e-8, maxiter=400, method="delens")
    assert i1["converged"] and i2["converged"]
    assert np.max(np.abs(x1 - x2)) < 1e-4 * np.max(np.abs(x2))
