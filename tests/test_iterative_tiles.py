"""Tile preconditioner of the curved-sky Wiener filter (hiphi.iterative.curvedtiles)."""
import warnings

import ducc0
import numpy as np
import pytest

from hiphi import spectra
from hiphi.iterative import CurvedLensingOp, CurvedPixelNoise, WienerFilter, _clib, curvedtiles
from hiphi.iterative.maskshape import _hole_pixels
from hiphi.iterative.operators import _pixel_angles
from hiphi.iterative.ringcombined import _make_curved_ring_precond
from hiphi.maps import GLGrid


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


@pytest.mark.medium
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


@pytest.mark.medium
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


def _edge(x, width):
    """0 for x < 0 rising to 1 at x = width (degrees)."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x / width, 0, 1))


@pytest.mark.medium
@pytest.mark.parametrize("case, kind", [("tilted cut, holes", "TilePrecond"), ("clouds", "_RingBlockPrecond"),
                                        ("large clouds", "TilePrecond"), ("two caps", "_DisjointCapPrecond"),
                                        ("sharp cuts", "TilePrecond"), ("deep cuts, holes", "_MultiAxisRingPrecond")])
def test_choice_converges(cmb, case, kind):
    """The automatic choice for apodized cuts, holes and caps, and that it converges."""
    lmax, ns = 120, 64
    v = _healpix(ns)

    def dist(theta, phi):
        return np.degrees(np.arccos(np.clip(v @ _vectors(np.radians(theta), np.radians(phi)), -1, 1)))

    def lat(theta, phi):
        return np.abs(90 - dist(theta, phi))
    spots = [(35, 20), (145, 140), (140, 270)]
    depth, fwhm = 20.0, 6.5
    if case == "tilted cut, holes":
        m = _edge(lat(60, 20) - 20, 3)
        for c in ((100, 30), (45, 250), (130, 190), (20, 100)):
            m = m * _edge(dist(*c) - 4, 3)
    elif "clouds" in case:
        m = _edge(lat(0, 0) - 20, 3)
        for c in spots:
            m = m * _edge(dist(*c) - (6 if case == "clouds" else 22), 3)
    elif case == "two caps":
        m = np.maximum(_edge(25 - dist(140, 30), 4), _edge(25 - dist(60, 200), 4))
    else:
        dec, gal = 90 - dist(0, 0), lat(62, 200)
        if case == "sharp cuts":
            m = 1.0 * ((dec > -60) & (dec < 20) & (gal > 15))
        else:
            m = _edge(dec + 60, 3) * _edge(20 - dec, 3) * _edge(gal - 15, 3)
            for c in ((110, 100), (120, 330)):
                m = m * _edge(dist(*c) - 2.5, 0.5)
            depth, fwhm = 5.0, 1.0
    l = np.arange(lmax + 1)
    beam = np.exp(-0.5 * l * (l + 1) * (fwhm / lmax) ** 2 / (8 * np.log(2))) * (l > 1)
    op, _, C = _setup(cmb, "T")
    noise = CurvedPixelNoise.healpix(ns, lmax, ninv_T=m * 4 * np.pi / len(v) / (depth * np.pi / 10800) ** 2, beam_T=beam,
                                     fields="T", nthreads=2)
    wf = WienerFilter(op, C, noise=noise, prec="multigrid")
    assert type(wf.M).__name__ == kind
    info = wf.solve(None, _random(op, noise, C, np.random.default_rng(3)), tol=1e-5, maxiter=60, method="dual_fcg")[3]
    print(case, info["iters"])
    assert info["converged"] and info["iters"] < (250 if "deep" in case else 80)


@pytest.mark.parametrize("gl", [False, True])
def test_hole_pixels(cmb, gl):
    """Compact holes of the ring blocks: with their apodized edges, also across phi = 0, but not depth variations."""
    noise = _setup(cmb, "T", lmax=60, ns=32, gl=gl)[1]
    v = _vectors(*_pixel_angles(noise.geom))
    lat, lon = np.degrees(np.arcsin(v[:, 2])), np.arctan2(v[:, 1], v[:, 0])
    depth = np.where(np.abs(lat) > 15, 1 + np.sin(np.radians(lat)) ** 2, 0) * noise.wpix
    d = np.degrees(np.arccos(np.clip(v @ _vectors(np.radians(50), 0.0), -1, 1)))
    hole, dens = _hole_pixels(noise, depth * _edge(d - 8, 6))
    assert np.array_equal(hole, (_edge(d - 8, 6) < 0.3) & (depth > 0))
    np.testing.assert_allclose(dens, (depth / noise.wpix)[noise.geom["ringstart"].astype(int)], rtol=0.15)
    for m in (1 + 0.8 * np.cos(lon), np.where(d < 10, 0.2, 1.0), np.where(d < 10, 30.0, 1.0)):
        assert not np.any(_hole_pixels(noise, depth * m)[0])
    # a small hole in a region of low depth does not take the region with it
    small = d < 6
    assert np.array_equal(_hole_pixels(noise, depth * (1 - 0.8 * np.cos(lon)) * ~small)[0], small & (depth > 0))


@pytest.mark.medium
def test_nearly_coaxial_patches(cmb):
    """Two round patches: ring blocks about their common axis, or for each one if they are a few degrees off it."""
    op, noise, C = _setup(cmb, "T")
    v = _healpix(64)
    npix = len(v)
    for off, snr, kind in ((0, 2e3, "_RingBlockPrecond"), (5, 1e4, "_DisjointCapPrecond"), (8, 1e4, "_DisjointCapPrecond"),
                           (5, 100, "TilePrecond"), (20, 100, "_DisjointCapPrecond")):
        m = 0.0
        for t, p in ((20, 0), (160 - off, 180)):
            d = np.degrees(np.arccos(np.clip(v @ _vectors(np.radians(t), np.radians(p)), -1, 1)))
            m = np.maximum(m, _edge(25 - d, 3))
        w = m * 4 * np.pi / npix * snr / (C[120, 0, 0] * noise.beam_T[120] ** 2)
        nz = CurvedPixelNoise.healpix(64, 120, ninv_T=w, beam_T=noise.beam_T, fields="T", nthreads=2)
        wf = WienerFilter(op, C, noise=nz, prec="multigrid")
        info = wf.solve(None, _random(op, nz, C, np.random.default_rng(4)), tol=1e-5, maxiter=30, method="dual_fcg")[3]
        assert type(wf._get_ring_unl()).__name__ == kind and info["converged"] and info["iters"] < 60, (off, info["iters"])


def test_crowded_and_tilted(cmb):
    """Apodized holes that fill most of a ring keep their correction, and a slightly tilted cut is not one about z."""
    op, noise, C = _setup(cmb, "T")
    v = _healpix(64)

    def dist(theta, phi):
        return np.degrees(np.arccos(np.clip(v @ _vectors(np.radians(theta), np.radians(phi)), -1, 1)))
    m = (np.abs(v[:, 2]) > np.sin(np.radians(15))) * 1.0
    for k in range(20):
        m = m * _edge(dist(70, 18 * k) - 5, 2)
    w = m * noise.ninv_T.max()
    nz = CurvedPixelNoise.healpix(64, 120, ninv_T=w, beam_T=noise.beam_T, fields="T", nthreads=2)
    wf = WienerFilter(op, C, noise=nz, prec="ring")
    info = wf.solve(None, _random(op, nz, C, np.random.default_rng(4)), tol=1e-5, maxiter=30, method="dual_fcg")[3]
    assert info["converged"] and info["iters"] < 150
    op, noise, C = _setup(cmb, "EB")
    kinds = []
    for tilt in (0, 2.5):
        cut = np.abs(90 - dist(tilt, 40)) > 20
        nz = CurvedPixelNoise.healpix(64, 120, ninv_P=cut * noise.ninv_P[0].max(), beam_P=noise.beam_P, fields="EB", nthreads=2)
        kinds.append(type(_make_curved_ring_precond(op, nz, C, "EB")).__name__)
    assert kinds == ["_RingBlockPrecond", "TilePrecond"]


def _solve(op, noise, C, d, **kw):
    wf = WienerFilter(op, C, noise=noise, prec="tiles")
    return wf.solve(None, d, tol=1e-6, maxiter=20, method="dual_fcg", **kw)[3]


@pytest.mark.medium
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


def test_coarse_grid(cmb):
    """Grids without an exact quadrature: a warning if they do not carry the band, and tiles that stay positive."""
    lmax = 60
    op, _, C = _setup(cmb, "T", lmax=lmax)
    beam = np.exp(-6.5 ** 2 / (16 * np.log(2)) * (np.arange(lmax + 1) / lmax) ** 2) * (np.arange(lmax + 1) > 1)
    for band, coarse in ((lmax, True), (2 * lmax, False)):
        g = GLGrid(band, lmax, nthreads=2)
        w = (_irregular(_vectors(*_pixel_angles(g.geom))) > 0) * g.wpix / (20 * np.pi / 10800) ** 2
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            noise = CurvedPixelNoise.gl(band, lmax, ninv_T=w, beam_T=beam, fields="T", nthreads=2)
        assert any("too coarse" in str(r.message) for r in rec) == coarse
        assert (noise.dual_quad_norm() > 1.5) == coarse
        M = _make_curved_ring_precond(op, noise, C, "T", kind="tiles")
        F = M.parts[0][2].level.F[0][curvedtiles._alm_l(lmax)]
        x = np.random.default_rng(8).standard_normal((1, len(F))) + 0j
        x[:, curvedtiles._alm_l(lmax) < 2] = 0
        for _ in range(40):                             # largest eigenvalue of F A, which the sweep needs below 2
            x = F * (x + M.S_d(noise.apply_Ninv(M.S_d(x))))
            x /= np.sqrt(op.dot(x, x))
        Ax = x + M.S_d(noise.apply_Ninv(M.S_d(x)))
        assert op.dot(x, Ax) < 1.6 * op.dot(x, x / F)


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


@pytest.mark.medium
@pytest.mark.parametrize("fields", ["T", "EB"])
def test_lensed_solve_with_tiles(cmb, fields):
    op, noise, C = _setup(cmb, fields, lmax=60, ns=32, lensed_B=False)
    Clen = _setup(cmb, fields, lmax=60, ns=32)[2]
    rng = np.random.default_rng(4)
    l = curvedtiles._alm_l(60)
    phi = (rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))) / np.sqrt(2)
    phi[:61] = phi[:61].real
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


def test_holes_shifted_longitude_and_tile_pickle():
    import pickle
    from types import SimpleNamespace
    geom = dict(nphi=np.array([20, 20]), ringstart=np.array([0, 20]), theta=np.array([1.2, 1.4]),
                phi0=np.array([0., np.pi]))
    noise = SimpleNamespace(npix=40, nside=None, geom=geom, wpix=np.ones(40))
    w = np.ones(40)
    w[5], w[35] = 0., 0.1
    assert np.array_equal(np.flatnonzero(_hole_pixels(noise, w)[0]), [5, 35])
    t = curvedtiles._Tiles(1, 2, 1)
    t.BLOCK = 16
    t.add(np.arange(2), np.array([[1., 2.]], np.float32))
    u = pickle.loads(pickle.dumps(t.finish()))
    assert u.ptr[0] == u._V[0].ctypes.data


def test_weights_of_other_grids(ns=512):
    """The HEALPix map of the weights of a Gauss-Legendre grid: the mean of the nearest pixels to the points of a finer map, in pieces
    that take much less memory than that map."""
    import tracemalloc
    lmax, start = 200, 0.001                                       # (the first longitude, for no points halfway between pixels)
    th = ducc0.misc.GL_thetas(lmax + 10)
    nphi = 2 * lmax + 12
    wpix = np.repeat(ducc0.misc.GL_weights(lmax + 10, nphi), nphi)
    v = _vectors(np.repeat(th, nphi), np.tile(start + np.arange(nphi) * 2 * np.pi / nphi, len(th)))
    depth = _irregular(v)
    geom = dict(theta=th, nphi=np.full(len(th), nphi, np.uint64), phi0=np.full(len(th), start),
                ringstart=(np.arange(len(th)) * nphi).astype(np.uint64))
    noise = CurvedPixelNoise(geom, lmax, ninv_T=depth * wpix, wpix=wpix, fields="T", nthreads=1)
    tracemalloc.start()
    got = curvedtiles._healpix_weights(noise, 0, ns)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    k = np.arange(0, 12 * ns ** 2, 1009)
    sub = 16 * ducc0.healpix.Healpix_Base(ns, "RING").ring2nest(k)[:, None] + np.arange(16)
    a = ducc0.healpix.Healpix_Base(4 * ns, "NEST").pix2ang(sub)
    r = np.argmin(np.abs(a[..., 0, None] - th), axis=-1)
    want = depth[r * nphi + np.rint((a[..., 1] - start) * nphi / (2 * np.pi)).astype(int) % nphi].mean(1) * 4 * np.pi / (12 * ns ** 2)
    assert np.allclose(got[k], want, rtol=1e-12, atol=0)
    assert peak < 6e8                                                          # (2.2e9 for a map of all the points)
