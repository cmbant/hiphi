"""Input checks of the noise models, the Wiener filter and the iterative solver, the mean fields kept between runs, and the
convergence of the default flat-sky filter of deep polarization."""
import numpy as np
import pytest

import hiphi
from hiphi import spectra
from hiphi.flatsky import maps as fm
from hiphi.iterative import (CurvedLensingOp, CurvedPixelNoise, FlatLensingOp, FlatPixelNoise, IsotropicNoise, MAPLensing,
                             WienerFilter, gaussian_beam)


def flat_noise(n, box, ld, depth, fields="EB", m=1.0, **kw):
    ninv = np.broadcast_to(m, (n, n)) * (box / n) ** 2 / (depth * spectra.ARCMIN) ** 2
    beam = gaussian_beam(2.0, ld)
    return FlatPixelNoise(n, box, ld, ninv_T=ninv, ninv_P=ninv, beam_T=beam, beam_P=beam, fields=fields, **kw)


@pytest.mark.parametrize("prec", ["auto", "multigrid"])
def test_flat_whitened_deep(cmb, prec):
    """The whitened filters (two-level and multigrid) of deep flat-sky EB data with varying depth converge at a lensed phi
    with lmax_unl > lmax_dat: their preconditioners include the modes above lmax_dat, which lensing couples to the data."""
    n, box, ld, lu = 128, np.radians(12.0), 1000, 1500
    x = np.arange(n) / n * 2 * np.pi
    noise = flat_noise(n, box, ld, 1.41, m=1 + 0.6 * np.sin(x)[:, None] * np.cos(x))
    mp = MAPLensing(spec=cmb, Lmax=1000, lmax_unl=lu, noise=noise, mf="none", prec=prec, cg_method="whitened", nthreads=2)
    assert mp.cg_method == "whitened" and mp.wf.prec_mode == ("twolevel" if prec == "auto" else "multigrid")
    d, phi = mp.simulate(5)
    st = mp.op.deflection(phi)
    xwf, xbar, u, info = mp.wf.solve(st, mp.data(q=d[1], u=d[2]), tol=1e-6, maxiter=250)
    assert info["converged"] and info["iters"] < 200
    # the solution: X_WF = S S D^T N^-1 (d - D X_WF)
    from hiphi.iterative.harmonic import _apply_D
    r = noise.data_to_harm(mp.data(q=d[1], u=d[2])) - noise.apply_Ninv(_apply_D(mp.op, st, xwf, "EB"))
    y = mp.wf.C(_apply_D(mp.op, st, r, "EB", adjoint=True))
    assert np.linalg.norm(y - xwf) < 1e-3 * np.linalg.norm(xwf)


def test_filter_input_checks(cmb):
    """Operators and noise models that do not match, and data of another shape, are errors and not another answer."""
    n, box, ld = 32, np.radians(12.0), 150
    op = FlatLensingOp(n, box, ld, ld)
    C = spectra.matrices(cmb, ld, response="len")[0]
    for a in (dict(box=1.1 * box), dict(ld=100), dict(shift=0.0)):
        k = {**dict(n=n, box=box, ld=ld, depth=5.0, fields="T"), **a}
        with pytest.raises(ValueError, match="the noise model has"):
            WienerFilter(op, C, noise=flat_noise(**k))
    wf = WienerFilter(op, C, noise=flat_noise(n, box, ld, 5.0, "T", m=1 + 0.5 * np.eye(n)))
    d = np.random.default_rng(1).standard_normal((n, n))
    for bad in (d, (d, d), (d[:-1],)):
        with pytest.raises(ValueError, match=r"tuple of 1 maps \(T\)"):
            wf.solve(None, bad)
        with pytest.raises(ValueError, match="tuple of 1 maps"):
            wf.solve_zero_batch([bad])
    # without a batched solution: as solve
    assert not wf.can_batch_zero("whitened")
    a, b = wf.solve_zero_batch([(d,)], tol=1e-8, method="whitened")[0], wf.solve(None, (d,), tol=1e-8, method="whitened")
    assert np.array_equal(a[0], b[0])
    with pytest.raises(ValueError, match="below lmax_dat"):
        WienerFilter(FlatLensingOp(n, box, ld, ld - 50), C, noise=flat_noise(n, box, ld, 5.0, "T"))
    import ducc0
    hb = ducc0.healpix.Healpix_Base(64, "RING")
    op_c = CurvedLensingOp(ld, ld)
    noise_c = CurvedPixelNoise.healpix(64, ld, ninv_T=np.ones(hb.npix()), beam_T=gaussian_beam(2.0, ld), fields="T")
    with pytest.raises(ValueError, match="different skies"):
        WienerFilter(op_c, C, noise=flat_noise(n, box, ld, 5.0, "T"))
    with pytest.raises(ValueError, match="different skies"):
        WienerFilter(op, C, noise=noise_c)
    N = np.zeros((ld + 1, 3, 3))
    N[2:] = np.eye(3)
    with pytest.raises(ValueError, match="different skies"):
        WienerFilter(op_c, C, noise=IsotropicNoise(op, N, "T"))


def test_noise_input_checks():
    op = FlatLensingOp(32, 0.2, 100, 100)
    N = np.zeros((101, 3, 3))
    N[2:] = np.eye(3)
    IsotropicNoise(op, N)
    N_asym = N.copy()
    N_asym[10, 0, 1] = 10.0
    for bad, msg in ((N[:90], "expected"), (-N, "semi-definite"), (np.where(N > 0, np.nan, 0), "finite"),
                     (N_asym, "symmetric")):
        with pytest.raises(ValueError, match=msg):
            IsotropicNoise(op, bad)
    fn = flat_noise(32, 0.2, 100, 5.0, "T")
    fm_map = np.zeros((32, 32))
    with pytest.raises(ValueError, match="must have shape"):
        fn.prepare_data(fm_map[1:])
    fm_map[0, 0] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        fn.prepare_data(fm_map)
    import ducc0
    hb = ducc0.healpix.Healpix_Base(8, "RING")
    geom = hb.sht_info()
    kw = dict(ninv_T=np.ones(hb.npix()), beam_T=np.ones(9), fields="T")
    noise = CurvedPixelNoise(geom, 8, wpix=4 * np.pi / hb.npix(), **kw)
    assert np.isclose(noise.fsky, 1)
    with pytest.raises(ValueError, match="more than the 4 pi"):
        CurvedPixelNoise(geom, 8, wpix=1.0, **kw)
    m = np.zeros(hb.npix())
    with pytest.raises(ValueError, match="shape"):
        noise.prepare_data(m[1:])
    m[3] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        noise.prepare_data(m)


def test_mean_fields_of_further_runs(cmb, monkeypatch):
    """The mean fields at phi = 0 are kept for the next run with the same options, and a run continued with another mf_sims
    makes a new one."""
    n, box, ld = 48, np.radians(24.0), 200
    m = np.ones((n, n))
    m[10:20, 5:25] = 0
    mp = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld, noise=flat_noise(n, box, ld, 3.0, m=m), nthreads=2)
    d = [mp.simulate(i)[0] for i in range(2)]
    run = lambda i, **kw: mp.run(q=d[i][1], u=d[i][2], n_iter=1, **kw)                                      # noqa: E731
    from hiphi.iterative import solver
    calls, mc = [], solver.mc_mean_field
    monkeypatch.setattr(solver, "mc_mean_field", lambda *a, **kw: calls.append(kw["seed"]) or mc(*a, **kw))
    a = run(0, mf_sims=4)
    assert len(calls) == 2                                                                     # of the filters of run and qe_start
    mf0, mf_qe = a.mf0.copy(), a.mf_qe.copy()
    a.mf_qe[:] = a.mf0_split[0][:] = 0                                                         # copies, not the ones that are kept
    b = run(1, mf_sims=4)
    assert len(calls) == 2 and np.array_equal(mf0, b.mf0) and np.array_equal(mf_qe, b.mf_qe)
    assert b.mf0_n == 4 and np.any(b.mf0_split[0])
    assert not np.array_equal(run(1, mf_sims=4, mf_seed=1).mf0, a.mf0) and len(calls) == 4
    for seed in (np.array([1, 2]), None):                                                      # not kept
        x, y = (run(0, init="zero", mf_sims=2, mf_seed=seed).mf0 for _ in range(2))
        assert np.array_equal(x, y) == (seed is not None)
    assert len(calls) == 8
    for seed in (None, [1, 2], np.random.SeedSequence(5)):                                     # non-int seeds with init="qe"
        res_s = mp.run(q=d[0][1], u=d[0][2], n_iter=0, init="qe", mf_sims=2, mf_seed=seed)
        assert not np.array_equal(res_s.mf_qe, res_s.mf0)
        if seed is not None:                                                                   # the same numbers each time
            r2 = mp.run(q=d[0][1], u=d[0][2], n_iter=0, init="qe", mf_sims=2, mf_seed=seed)
            assert np.array_equal(res_s.mf_qe, r2.mf_qe) and np.array_equal(res_s.mf0, r2.mf0)
    fresh = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld, noise=mp.noise, nthreads=2)
    assert np.allclose(fresh.run(q=d[1][1], u=d[1][2], n_iter=1, mf_sims=4).mf0, a.mf0, rtol=1e-3, atol=1e-6 * np.abs(a.mf0).max())
    c = run(0, init=a)
    assert np.array_equal(c.mf0, a.mf0) and run(0, init=a, mf_sims=4).mf0_n == 4 and run(0, init=a, mf_sims=6).mf0_n == 6


def test_mean_field_seed_is_not_that_of_data(cmb):
    """The simulations of a mean field with seed 0 are independent of the data of simulate(0)."""
    from hiphi.iterative.meanfield import MCMeanField
    n, box, ld = 48, np.radians(24.0), 200
    mp = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld, noise=flat_noise(n, box, ld, 3.0), mf="none", nthreads=2)
    q = mp.noise.simulate_noise(np.random.default_rng(0))[0]
    mf = MCMeanField(mp.op, mp.wf, ld, n_sims=1, seed=0, method="noi")
    assert abs(np.corrcoef(q.ravel(), mf.ns[0][0].ravel())[0, 1]) < 0.15


def test_flat_bands_beyond_lmax(cmb):
    """Band powers average over the modes that the estimate has, for a band that reaches beyond Lmax."""
    from hiphi.iterative.debias import bin_spectrum, map_power
    n, box, ld = 64, np.radians(20.0), 300
    exp = hiphi.Experiment(delta_T=5.0, fwhm=2.0, lmin=2, lmax_T=ld, lmax_P=ld)
    mp = MAPLensing(exp, "EB", sky="flat", n=n, box=box, spec=cmb, Lmax=ld, lmax_unl=ld)
    phi = np.where(mp.keep, box, 0) + 0j                                                   # power 1 up to Lmax
    edges = [50, 200, 450]
    Lc, p = mp.band_power(phi, edges=edges)
    assert np.allclose(p, 1) and Lc[1] < ld and np.array_equal(map_power(mp, phi, edges=edges), p)
    assert np.allclose(bin_spectrum(mp, np.ones(ld + 1), edges), 1)
    assert np.allclose(bin_spectrum(mp, np.arange(ld + 1.0), edges), Lc, rtol=1e-3)
    assert fm.annular_power(phi, box, edges)[1][1] < 0.9


@pytest.mark.parametrize("n", [17, 45, 135])
def test_flat_tiles_cover_odd_grids(n):
    """Every pixel of an odd grid is in 4 tiles, each at most once in a tile."""
    from hiphi.iterative.flatstrip import _tile_edges
    for nc in range(2, 12):
        e = _tile_edges(n, nc)
        w = np.diff(e)
        assert len(e) == nc + 2 and e[nc] == n and w[nc] == w[0] and np.all(w > 0)
        assert np.all(e[2:] - e[:-2] <= n)
        cover = np.zeros(n, int)
        for i in range(nc):
            cover[np.arange(e[i], e[i + 2]) % n] += 1
        assert np.all(cover == 2)


def test_ring_lmax_keys():
    from hiphi.iterative.harmonic import _parse_l_mb_caps
    assert _parse_l_mb_caps({"T": 10, "P": 20}) == {"T": 10, "E": 20, "B": 20}
    with pytest.raises(ValueError, match="keys of ring_lmax"):
        _parse_l_mb_caps({"t": 10})
