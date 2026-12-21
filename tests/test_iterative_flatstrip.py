"""Flat-sky strip-block preconditioners (iterative/flatstrip.py):
- a strip block is the exact inverse of the whitened operator for a weight depending on one pixel axis (T, EB, TEB
  with a TE correlation and B power, asymmetric profiles, both axes, even and odd n);
- the two-strip sweep is symmetric and positive, and converges on a sharp high-S/N patch where the isotropic
  preconditioner does not;
- WienerFilter "dual_fcg" on a masked flat box agrees with the "data" solver at phi = 0 and at a lensed phi."""
import numpy as np
import pytest

from qebias import estimators as es
from qebias.iterative import FlatLensingOp, FlatPixelNoise, WienerFilter, gaussian_beam
from qebias.iterative.flatstrip import _StripBlockPrecond, _StripSweepPrecond, make_flat_strip_precond, strip_axes
from qebias.iterative.wiener import FIELDS, PerMode, _dot, _solve_harm_pcg_energy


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
def test_strip_block_exact_inverse(fields, n, axis):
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


@pytest.mark.parametrize("fields", ["T", "TEB"])
def test_flat_dual_fcg_matches_data(fields):
    rng = np.random.default_rng(9)
    n, box, ld, lu = 32, np.radians(15.0), 250, 300
    x = np.arange(n) / n
    w = np.outer(np.abs(x - 0.5) < 0.36, np.abs(x - 0.5) < 0.4) * (1.0 + 0.4 * np.cos(2 * np.pi * x)[None, :])
    C = _spec(lu, cbb=0.0)
    Clen = _spec(ld, cbb=0.05)
    op = FlatLensingOp(n, box, ld, lu, band=ld + lu + ld, epsilon=1e-10, nthreads=1)
    beam = gaussian_beam(8.0, ld, lmin=2)
    wn = w * (box / n) ** 2 * 100.0 / C[ld, 0, 0]
    noise = FlatPixelNoise(n, box, ld, ninv_T=wn if "T" in fields else None,
                           ninv_P=wn * C[ld, 0, 0] / C[ld, 1, 1] if "E" in fields else None,
                           beam_T=beam, beam_P=beam, fields=fields, nthreads=1)
    wf = WienerFilter(op, C, noise=noise, Clen=Clen)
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
    from qebias.iterative.flatstrip import strip_footprint_ok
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
    from qebias.iterative.flatstrip import strip_footprint_ok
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
