"""Tile preconditioner of the curved-sky Wiener filter (qebias.iterative.curvedtiles)."""
import ducc0
import numpy as np
import pytest

from qebias import spectra
from qebias.iterative import CurvedLensingOp, CurvedPixelNoise, WienerFilter
from qebias.iterative import _clib, curvedtiles
from qebias.iterative.operators import _pixel_angles
from qebias.iterative.wiener import _make_curved_ring_precond


@pytest.fixture(scope="module")
def cmb():
    return spectra.camb_spectra(3000)


def _vectors(theta, phi):
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)


def _irregular(v):
    """Observed region with a wavy Galactic cut, a hole and depth varying by a factor of two."""
    lat, lon = np.degrees(np.arcsin(v[:, 2])), np.arctan2(v[:, 1], v[:, 0])
    m = np.abs(lat) > 18 + 8 * np.sin(3 * lon) + 5 * np.cos(5 * lon + 1)
    m &= v @ _vectors(0.6, 1.0) < np.cos(np.radians(6))
    return m * (0.75 + 0.25 * np.sin(2 * lon))


def _healpix(ns):
    return _vectors(*ducc0.healpix.Healpix_Base(ns, "RING").pix2ang(np.arange(12 * ns ** 2)).T)


def _setup(cmb, fields, lmax=120, ns=64, depth=None, lensed_B=True, gl=False, fwhm=6.5):
    l = np.arange(lmax + 1)
    beam = np.exp(-0.5 * l * (l + 1) * (fwhm / lmax) ** 2 / (8 * np.log(2)))      # S/N of a few at lmax
    beam[:2] = 0
    C = np.zeros((lmax + 1, 3, 3))
    pre = "len_" if lensed_B else "unl_"
    C[:, 0, 0], C[:, 1, 1] = cmb[pre + "TT"][:lmax + 1], cmb[pre + "EE"][:lmax + 1]
    C[:, 0, 1] = C[:, 1, 0] = cmb[pre + "TE"][:lmax + 1]
    if lensed_B:
        C[:, 2, 2] = cmb["len_BB"][:lmax + 1]
    w0 = 1 / ((depth or (1.0 if fields == "EB" else 20.0)) * np.pi / 10800) ** 2
    kw = dict(beam_T=beam if "T" in fields else None, beam_P=beam if "E" in fields else None, fields=fields, nthreads=2)
    if gl:
        g = ducc0.misc.GL_thetas(lmax + 10)
        nphi = 2 * lmax + 12
        th, ph = np.repeat(g, nphi), np.tile(np.arange(nphi) * 2 * np.pi / nphi, len(g))
        geom = dict(theta=g, nphi=np.full(len(g), nphi, np.uint64), phi0=np.zeros(len(g)),
                    ringstart=(np.arange(len(g)) * nphi).astype(np.uint64))
        wpix = np.repeat(ducc0.misc.GL_weights(lmax + 10, nphi), nphi)
        w = _irregular(_vectors(th, ph)) * w0 * wpix
        noise = CurvedPixelNoise(geom, lmax, ninv_T=w if "T" in fields else None, ninv_P=w / 2 if "E" in fields else None,
                                 wpix=wpix, **kw)
    else:
        w = _irregular(_healpix(ns)) * w0 * 4 * np.pi / (12 * ns ** 2)
        noise = CurvedPixelNoise.healpix(ns, lmax, ninv_T=w if "T" in fields else None,
                                         ninv_P=w / 2 if "E" in fields else None, **kw)
    return CurvedLensingOp(lmax, lmax, nthreads=2), noise, C


def _random(op, noise, C, rng):
    """Data map from a random signal, in the units of the filter."""
    wf = WienerFilter(op, C, noise=noise, prec="iso")
    n = (op.lmax_dat + 1) * (op.lmax_dat + 2) // 2
    x = rng.standard_normal((len(wf.S.table[0]), n)) + 1j * rng.standard_normal((len(wf.S.table[0]), n))
    x[:, :op.lmax_dat + 1] = x[:, :op.lmax_dat + 1].real * np.sqrt(2)
    d = noise.signal_to_data(wf.S(x / np.sqrt(2)))
    out = []
    for i, m in enumerate(d):
        w = noise.ninv_T if (noise.fields[0] == "T" and i == 0) else noise.ninv_P[0]
        out.append(np.where(w > 0, m + rng.standard_normal(m.shape) / np.sqrt(np.where(w > 0, w, 1)), 0))
    return tuple(out)


@pytest.mark.parametrize("spin", [0, 2])
def test_c_and_python_tiles_agree(spin, monkeypatch):
    if _clib.tiles() is None:
        pytest.skip("no C compiler")
    l = np.arange(61)
    G = np.r_[0, 0, 1e4 / (l[2:] * (l[2:] + 1.0))]
    F = 1 / (1 + G)
    f = np.stack([G * F, 0.1 * G * F]) if spin else (G * F)[None]
    K1, K2 = (curvedtiles._Kernel(x, spin, 60, 2.0) for x in (f, f * F))
    g = curvedtiles._Grid(32, spin, 2 if spin else 1, 60, 1)
    c = _vectors(np.array([0.3, 1.2]), np.array([1.0, 2.0]))
    p, bp = g.discs(c, [0.2, 0.18])
    q, bq = g.discs(c + 0.05, [0.3, 0.3])
    d, w = np.linspace(0.028, 0.032, len(p)), np.full(len(q), 1e-3)

    def rows(x):
        return np.concatenate(g.frame(x), 1)
    args = rows(p), d, bp, rows(q), w, bq, K1, K1, K2, 2
    fast = curvedtiles._tile_factors(*args)
    V = curvedtiles._Tiles(2 if spin else 1, g.npix, 2)
    for i, v in enumerate(fast):
        V.add(p[bp[i]:bp[i + 1]], v)
    V.finish()
    m = np.random.default_rng(0).standard_normal((2 if spin else 1, g.npix))
    y = V(m)
    monkeypatch.setitem(_clib._LIBS, "tiles", None)
    slow = curvedtiles._tile_factors(*args)
    for a, b in zip(fast, slow):
        assert a.shape == b.shape and a.shape[0] > 3
        np.testing.assert_allclose(a.T @ a, b.T @ b, atol=1e-5 * np.max(np.abs(b.T @ b)))
    np.testing.assert_allclose(V(m), y, atol=1e-5 * np.max(np.abs(y)))


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_symmetric_positive_definite(cmb, fields):
    op, noise, C = _setup(cmb, fields, lmax=90, ns=64)
    M = _make_curved_ring_precond(op, noise, C, fields)
    assert isinstance(M, curvedtiles.TilePrecond)
    rng = np.random.default_rng(1)
    n = 91 * 92 // 2
    l = curvedtiles._alm_l(90)
    x, y = (rng.standard_normal((len(M.S_d.table[0]), n)) + 1j * rng.standard_normal((len(M.S_d.table[0]), n)) for _ in "ab")
    for v in (x, y):
        v[:, :91] = v[:, :91].real
        v[:, l < 2] = 0
    Mx, My = M(x), M(y)
    a, b = op.dot(y, Mx), op.dot(x, My)
    assert abs(a - b) < 1e-7 * np.sqrt(op.dot(x, Mx) * op.dot(y, My))
    assert op.dot(x, Mx) > 0 and op.dot(y, My) > 0


@pytest.mark.parametrize("fields, lensed_B, gl", [("T", True, False), ("EB", True, False), ("TEB", True, False),
                                                  ("EB", False, False), ("TEB", False, True)])
def test_irregular_mask_converges(cmb, fields, lensed_B, gl):
    op, noise, C = _setup(cmb, fields, lensed_B=lensed_B, gl=gl)
    d = _random(op, noise, C, np.random.default_rng(2))
    wf = WienerFilter(op, C, noise=noise, prec="multigrid")
    assert isinstance(wf.M, curvedtiles.TilePrecond)
    x, _, u, info = wf.solve(None, d, tol=1e-8, maxiter=50, method="dual_fcg")
    assert info["converged"] and info["iters"] < 130
    # the operator A = 1 + S N^-1 S is at least 1, so its residual bounds the error of u
    u = np.asarray(u)
    r = wf.S(noise.data_to_harm(d)) - u - wf.S(noise.apply_Ninv(wf.S(u)))
    assert op.dot(r, r) < 1e-8 * op.dot(u, u)
    np.testing.assert_allclose(x, wf.S(u), atol=1e-10 * np.max(np.abs(x)))


def test_choice_of_preconditioner(cmb):
    op, noise, C = _setup(cmb, "T")
    v = _healpix(64)
    w0 = noise.ninv_T.max()
    l = np.arange(121)
    beam = np.where(l < 2, 0.0, 1.0)

    def kind(m, beam=beam, kind="auto"):
        nz = CurvedPixelNoise.healpix(64, 120, ninv_T=m * w0, beam_T=beam, fields="T", nthreads=2)
        return type(_make_curved_ring_precond(op, nz, C, "T", kind=kind)).__name__
    gal, band = np.abs(v @ _vectors(1.0, 0.0)) > 0.3, (v[:, 2] > -0.7) & (v[:, 2] < 0.4)
    assert kind(_irregular(v)) == "TilePrecond"
    assert kind(_irregular(v), kind="ring") in ("_RingBlockPrecond", "_MultiAxisRingPrecond")
    assert kind(gal) == "_RingBlockPrecond" and kind(gal, kind="tiles") == "TilePrecond"
    assert kind(gal & band) == "_MultiAxisRingPrecond"
    # small waves of the edge of a cut are described by ring blocks, larger ones and holes in two cuts are not
    lat, lon = np.degrees(np.arcsin(v[:, 2])), np.arctan2(v[:, 1], v[:, 0])
    assert kind(np.abs(lat) > 20 + 0.7 * np.sin(5 * lon)) == "_RingBlockPrecond"
    assert kind(np.abs(lat) > 20 + 2 * np.sin(5 * lon)) == "TilePrecond"
    assert kind(gal & band & (v @ _vectors(np.pi / 2, np.radians(40)) < np.cos(np.radians(12)))) == "TilePrecond"
    assert kind(np.where(np.abs(lat) < 25 + 10 * np.sin(3 * lon), 1.0, 0.2)) == "_RingBlockPrecond"      # no mask
    # the mask of polarization differs
    P = _irregular(v) * w0 / 2
    nz = CurvedPixelNoise.healpix(64, 120, ninv_T=gal * w0, ninv_P=P, beam_T=beam, beam_P=beam, fields="TEB", nthreads=2)
    assert type(_make_curved_ring_precond(op, nz, _setup(cmb, "TEB")[2], "TEB")).__name__ == "TilePrecond"
    # a cut in l above 2: the kernels are not compact
    with pytest.warns(RuntimeWarning, match="irregular"):
        assert kind(_irregular(v), np.where(l < 10, 0.0, 1.0)) in ("_RingBlockPrecond", "_MultiAxisRingPrecond")
    with pytest.raises(ValueError, match="tiles"):
        kind(gal, np.where(l < 10, 0.0, 1.0), "tiles")


def _solve(op, noise, C, d, **kw):
    wf = WienerFilter(op, C, noise=noise, prec="tiles")
    return wf.solve(None, d, tol=1e-6, maxiter=20, method="dual_fcg", **kw)[3]


def test_unusual_input(cmb):
    """Grids, units, empty fields and starting points that the tiles have to allow for."""
    rng = np.random.default_rng(5)
    op, noise, C = _setup(cmb, "T", lmax=60, ns=48)                       # nside not a power of two
    d = _random(op, noise, C, rng)
    assert _solve(op, noise, C, d)["converged"]
    # a start with l < 2, where there is no signal
    l = curvedtiles._alm_l(60)
    u0 = np.where(l == 0, 5.0, 0.0)[None].astype(complex)
    assert _solve(op, noise, C, d, u0=u0)["converged"]
    # units
    for f in (1e16, 1e-20):
        nz = CurvedPixelNoise.healpix(48, 60, ninv_T=noise.ninv_T / f ** 2, beam_T=noise.beam_T, fields="T", nthreads=2)
        assert _solve(op, nz, C * f ** 2, [x * f for x in d])["converged"]
    # no data in one field
    op, noise, C = _setup(cmb, "TEB", lmax=60, ns=32)
    for t, p in ((0, 1), (1, 0)):
        nz = CurvedPixelNoise.healpix(32, 60, ninv_T=t * noise.ninv_T, ninv_P=p * noise.ninv_P[0], beam_T=noise.beam_T,
                                      beam_P=noise.beam_P, fields="TEB", nthreads=2)
        assert _solve(op, nz, C, _random(op, nz, C, rng))["converged"]
    # E-B correlation is not supported
    op, noise, C = _setup(cmb, "EB", lmax=60, ns=32)
    C[2:, 1, 2] = C[2:, 2, 1] = 0.1 * np.sqrt(C[2:, 1, 1] * C[2:, 2, 2])
    assert not curvedtiles.TilePrecond.supported(noise, C, "EB")


def test_order_of_rings(cmb):
    """The rings of a map may be stored in any order."""
    op, noise, C = _setup(cmb, "T", lmax=60, gl=True)
    d = _random(op, noise, C, np.random.default_rng(6))
    g, n = noise.geom, int(noise.geom["nphi"][0])
    rev = np.arange(len(g["theta"]))[::-1]

    def flip(x):
        return x.reshape(-1, n)[::-1].ravel()
    geom = dict(theta=g["theta"], nphi=g["nphi"], phi0=g["phi0"], ringstart=(rev * n).astype(np.uint64))
    nz = CurvedPixelNoise(geom, 60, ninv_T=flip(noise.ninv_T), wpix=flip(noise.wpix), beam_T=noise.beam_T, fields="T",
                          nthreads=2)
    for x, y in zip(_pixel_angles(g), _pixel_angles(geom)):
        np.testing.assert_allclose(y, flip(x), atol=1e-14)
    assert [type(_make_curved_ring_precond(op, x, C, "T")).__name__ for x in (noise, nz)] == ["TilePrecond"] * 2
    a, b = _solve(op, noise, C, d), _solve(op, nz, C, [flip(d[0])])
    assert a["converged"] and b["converged"] and abs(a["iters"] - b["iters"]) <= 2


@pytest.mark.parametrize("fields", ["T", "EB"])
def test_lensed_solve_with_tiles(cmb, fields):
    op, noise, C = _setup(cmb, fields, lmax=100, lensed_B=False)
    Clen = _setup(cmb, fields, lmax=100)[2]
    rng = np.random.default_rng(4)
    l = curvedtiles._alm_l(100)
    phi = (rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))) / np.sqrt(2)
    phi[:101] = phi[:101].real
    phi *= np.sqrt(np.where(l > 1, 1e-7 / np.maximum(l, 1.0) ** 4, 0))
    st = op.deflection(phi)
    d = _random(op, noise, Clen, rng)
    wf = WienerFilter(op, C, noise=noise, Clen=Clen, prec="multigrid")
    x, _, _, info = wf.solve(st, d, tol=1e-6, maxiter=20, method="dual_fcg")
    assert info["converged"]
    # a different system and stopping criterion
    y, _, _, info = wf.solve(st, d, tol=1e-6, maxiter=400, method="whitened")
    assert info["converged"]
    assert op.dot(x - y, x - y) < 1e-6 * op.dot(y, y)
