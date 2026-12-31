"""Files of MAP results and mean fields, results read when they are used in calibrate_debias, simulated splits, and the noise of
the mean field."""
import gc
import pickle
import warnings

import ducc0
import numpy as np
import pytest

from hiphi import spectra
from hiphi.iterative import CurvedPixelNoise, FlatPixelNoise, MAPLensing, gaussian_beam

RUN = dict(n_iter=2, cg_tol=1e-5)


def _solver(cmb, sky="full", curl=False, delta=300.0, lmax=40, lost=None, width=60.0, **kw):
    if sky == "flat":
        n, box = 32, np.radians(width)
        mask = np.ones((n, n))
        mask[:, :8] = 0
        mask[0, 8:8 + (lost or 0)] = 0
        w = mask * (np.radians(60.0) / n) ** 2 / (delta * spectra.ARCMIN) ** 2
        return MAPLensing(sky="flat", n=n, box=box, spec=cmb, Lmax=lmax, lmax_unl=lmax,
                          noise=FlatPixelNoise(n, box, lmax, ninv_T=w, beam_T=gaussian_beam(60.0, lmax), fields="T"), curl=curl, **kw)
    ns = 32
    th = ducc0.healpix.Healpix_Base(ns, "RING").pix2ang(np.arange(12 * ns ** 2))[:, 0]
    w = (np.abs(np.pi / 2 - th) > np.radians(20.0)) * 4 * np.pi / (12 * ns ** 2) / (delta * spectra.ARCMIN) ** 2
    w[:lost or 0] = 0
    noise = CurvedPixelNoise.healpix(ns, lmax, ninv_T=w, beam_T=gaussian_beam(60.0, lmax), fields="T", nthreads=1)
    return MAPLensing(spec=cmb, Lmax=lmax, lmax_unl=lmax, noise=noise, epsilon=1e-6, nthreads=1, curl=curl, **kw)


def _equal(a, b):                                                      # (nan where both are)
    if a is None or b is None:
        return a is b
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(map(_equal, a, b))
    return np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("sky, curl", [("full", False), ("full", True), ("flat", False)])
@pytest.mark.filterwarnings("ignore:MAPLensing.run. the noise of the mean field")
def test_save_and_load(cmb, tmp_path, sky, curl):
    """A result read from its file, by another solver of the same options, is the same and gives the same continued run."""
    mp, mp2 = _solver(cmb, sky, curl), _solver(cmb, sky, curl)
    d, _ = mp.simulate(rng=1)
    res = mp.run(*d, mf_sims=4, mf_seed=3, **RUN)
    file = tmp_path / "a.npz"
    res.save(file)
    got = mp2.load_result(str(file))
    assert [p.name for p in tmp_path.iterdir()] == ["a.npz"]
    assert len(got.phi) == len(res.phi) and _equal(list(got.phi), res.phi) and _equal(got.phi[-1], res.phi[-1])
    assert (got.Omega is None) == (not curl) and (not curl or _equal(got.Omega[1:], res.Omega[1:]))
    for k in ("xwf", "xbar", "mf0", "mf_qe", "mf0_split", "mf0_n", "converged"):
        assert _equal(getattr(got, k), getattr(res, k)) if k[0] in "xm" and k != "mf0_n" else getattr(got, k) == getattr(res, k)
    assert tuple(got.mf0_key) == tuple(res.mf0_key) and got.solver is mp2 and "a.npz" in repr(got)
    x = got.phi[-1]
    assert got.phi[-1] is x                                         # one array while it is in use, none after
    del x
    gc.collect()
    assert _equal(pickle.loads(pickle.dumps(got)).phi[-1], res.phi[-1])
    assert not len(got._held)
    init = lambda r: (r.phi[-1], r.Omega[-1]) if curl else r.phi[-1]
    a, b = mp.run(*d, init=init(res), mf0=res.mf0, **RUN), mp2.run(*d, init=init(got), mf0=got.mf0, **RUN)
    assert np.allclose(a.phi[-1], b.phi[-1], rtol=0, atol=1e-8 * np.abs(a.phi[-1]).max())
    for other in (_solver(cmb, sky, curl, delta=310.0), _solver(cmb, sky, curl, lost=1), _solver(cmb, sky, not curl),
                  _solver({**cmb, "pp": 1.01 * cmb["pp"]}, sky, curl), _solver({**cmb, "len_TT": 1.01 * cmb["len_TT"]}, sky, curl),
                  *([_solver(cmb, sky, curl, width=59.0)] if sky == "flat" else []),
                  *([_solver(cmb, sky, True, cloo=0.5)] if curl else [])):
        with pytest.raises(ValueError, match="another solver"):
            other.load_result(file)
    with pytest.raises(ValueError, match="not a file of mean fields"):
        mp.mean_fields(file, mf_sims=4)
    np.savez(tmp_path / "b.npz", a=1)
    with pytest.raises(ValueError, match="not a file of MAPResult"):
        mp.load_result(tmp_path / "b.npz")


@pytest.mark.filterwarnings("ignore:MAPLensing.run. the noise of the mean field")
def test_result_without_steps(cmb, tmp_path):
    """Results of isotropic noise, without the steps between the first and the last."""
    from hiphi import Experiment
    mp = MAPLensing(Experiment(delta_T=300.0, fwhm=60.0, lmax_T=40, lmax_P=40), "TEB", spec=cmb, Lmax=40, lmax_unl=40, nthreads=1)
    d, _ = mp.simulate(rng=1)
    res = mp.run(*d, n_iter=2, cg_tol=1e-6, keep_steps=False)
    res.save(tmp_path / "a.npz")
    got = mp.load_result(tmp_path / "a.npz")
    assert _equal(list(got.phi), list(res.phi)) and got.mf0 is None and got.mf0_split is None and got.mf_noise_fraction([2, 40]) is None
    assert _equal(got.normalized(), res.normalized())


@pytest.mark.filterwarnings("ignore:MAPLensing.run. the noise of the mean field")
def test_mean_fields(cmb, tmp_path, monkeypatch):
    """run finds the mean fields of mean_fields, computed or read, and gives the same as when it computes them."""
    from hiphi.iterative import solver
    file = tmp_path / "mf.npz"
    mp, mp2, mp3 = (_solver(cmb) for _ in range(3))
    d, _ = mp.simulate(rng=1)
    opts = mp.mean_fields(file, mf_sims=4, mf_seed=3, cg_tol=1e-5)
    ref = mp3.run(*d, mf_sims=4, mf_seed=3, **RUN)

    def fail(*a, **k):
        raise AssertionError("computed again")
    monkeypatch.setattr(solver, "mc_mean_field", fail)
    assert mp2.mean_fields(str(file), mf_sims=4, mf_seed=3, cg_tol=1e-5) == opts
    for m in (mp, mp2):
        res = m.run(*d, **RUN, **opts)
        assert res.mf0_n == 4 and _equal(res.mf0_split, ref.mf0_split) and np.allclose(res.phi[-1], ref.phi[-1], rtol=1e-9)
    with pytest.raises(ValueError, match="other options"):
        mp2.mean_fields(file, mf_sims=5, mf_seed=3, cg_tol=1e-5)
    with pytest.raises(ValueError, match="integer mf_seed"):
        mp2.mean_fields(file, mf_seed=np.random.default_rng(1))
    with pytest.raises(ValueError, match="pixel noise"):
        _solver(cmb, mf="none").mean_fields()


@pytest.mark.filterwarnings("ignore:MAPLensing.run. the noise of the mean field")
def test_calibrate_with_files(cmb, tmp_path):
    """calibrate_debias of results in files is that of the results."""
    mp = _solver(cmb)
    a, b, pin = [], [], []
    for i in range(3):
        d, p = mp.simulate(rng=i)
        d2, _ = mp.simulate(rng=100 + i, phi=p)
        for x, dd, n in ((a, d, "a"), (b, d2, "b")):
            x.append(mp.run(*dd, mf_sims=4, mf_seed=3, **RUN))
            x[-1].save(tmp_path / f"{n}{i}.npz")
        pin.append(p)
    fa, fb = ([mp.load_result(tmp_path / f"{n}{i}.npz") for i in range(3)] for n in "ab")
    kw = dict(edges=[8, 20, 40], norm="kappa")
    c1, c2 = mp.calibrate_debias(a, pin, phis_hat_b=b, **kw), mp.calibrate_debias(fa, pin, phis_hat_b=fb, **kw)
    assert c1.mode == c2.mode == "paired"
    for k in ("N_mc", "N_mc_err", "R_pow_pair", "C_xbar_fid", "mean_power"):
        assert _equal(getattr(c1, k), getattr(c2, k)), k
    assert _equal(c1.debiased_spectrum(a[0])[1], c2.debiased_spectrum(fa[0])[1])
    assert _equal(a[0].mf_noise_bias(edges=[8, 20, 40]), fa[0].mf_noise_bias(edges=[8, 20, 40]))


def test_simulated_splits(cmb):
    """Splits have the sky of the whole, and their mean its noise."""
    mp = _solver(cmb)
    phi = 0 * mp._zero_phi()
    one, _ = mp.simulate(rng=5, phi=phi)
    d, p = mp.simulate(rng=5, phi=phi, splits=4.0)
    assert len(d) == 4 and all(len(x) == 3 and x[1] is None for x in d) and np.array_equal(p, phi)
    d1, _ = mp.simulate(rng=5, phi=phi, splits=1)
    assert np.array_equal(d1[0][0], one[0])
    t, on = np.array([x[0] for x in d]), mp.noise.ninv_T > 0
    sky = one[0] - (t[0] - one[0])                                  # the noise of the first split is twice that of the whole
    n = (t - sky)[:, on] * np.sqrt(mp.noise.ninv_T[on])
    npix = on.sum()
    assert np.allclose(n @ n.T / npix, 4 * np.eye(4), atol=4 * 5 / np.sqrt(npix) * 1.5)
    assert abs(np.mean(n.mean(0) ** 2) - 1) < 5 * np.sqrt(2 / npix)
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match="splits must"):
            mp.simulate(rng=1, splits=bad)


def test_mean_field_noise(cmb):
    """The noise of a mean field from few simulations: a warning, and the estimate of its power against the change of the estimate of phi
    with the seeds of the simulations."""
    mp = _solver(cmb, delta=30.0)
    d, _ = mp.simulate(rng=1)
    edges = [2, 12, 25, 41]
    with pytest.warns(RuntimeWarning, match="the noise of the mean field from 2 simulations"):
        few = [mp.run(*d, mf_sims=2, mf_seed=100 * s, **RUN) for s in range(8)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        odd = [mp.run(*d, mf_sims=3, mf_seed=100 * s, **RUN) for s in range(24)]
        assert not np.any(mp.run(*d, mf_sims=2, init="zero", n_iter=0).phi[-1])
    got = np.mean([r.mf_noise_fraction(edges)[1] * mp.band_power(r.phi[-1], None, edges)[1] for r in odd], 0)
    mean = sum(r.phi[-1] for r in odd) / len(odd)
    want = sum(mp.band_power(r.phi[-1] - mean, None, edges)[1] for r in odd) / (len(odd) - 1)
    print("noise, estimated / simulated:", got / want)
    assert np.all(np.abs(got / want - 1) < 0.35)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mp.run(*d, mf0=few[0].mf0, **RUN)
