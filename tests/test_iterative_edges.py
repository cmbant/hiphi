"""Edge cases of the MAP estimator and its inputs: cuts of the realization-dependent noise bias, provenance of the mean
field on continuation, convergence flag, pickling, one-sided polarization weights, and the end of the flat response."""
import pickle
import warnings
from unittest.mock import patch

import numpy as np
import pytest

import hiphi
from hiphi.flatsky import maps as fm
from hiphi.iterative import FlatPixelNoise, MAPLensing
from hiphi.iterative.flatstrip import _depth_range
from hiphi.iterative.noise import _sim_noise_P

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def spec():
    return hiphi.spectra.camb_spectra(3000)


def test_rdn0_ignores_modes_outside_cuts(spec):
    exp = hiphi.Experiment(10, 1.4, lmax_T=5, lmax_P=10)
    mp = MAPLensing(exp, "TEB", spec=spec, Lmax=7, lmax_unl=12, sky="flat", n=49, box=4 * np.pi, nthreads=1)
    (t, e, b), _ = mp.simulate(6)
    out = (mp.op.t >= 5.5) & (mp.op.t < 6) & mp.op.band_dat
    assert out.sum() == 80
    t2 = t.copy()
    t2[out] += 1e4
    kw = dict(spec_res=spec, edges=[2, 8])
    np.testing.assert_allclose(mp.rdn0(data=(t2, e, b), **kw)[0], mp.rdn0(data=(t, e, b), **kw)[0], rtol=1e-12)
    # a field without any measured mode
    exp = hiphi.Experiment(10, 1.4, lmax_T=12, lmax_P=12, N_T=np.full(13, np.inf))
    mp = MAPLensing(exp, "TEB", spec=spec, Lmax=7, lmax_unl=14, nthreads=1, mf="linear")
    assert np.all(np.isfinite(mp.rdn0(data=mp.simulate(5)[0], **kw)[0]))


def test_rdn0_mean_is_n0(spec):
    """The realization-dependent bias averages to the fiducial one, on both skies and with different cuts."""
    exp = hiphi.Experiment(10, 1.4, lmin=2, lmax_T=30, lmax_P=40)
    for kw in (dict(), dict(sky="flat", n=95, box=2 * np.pi)):
        mp = MAPLensing(exp, "TEB", spec=spec, Lmax=20, lmax_unl=45, nthreads=1, mf="linear", **kw)
        r = []
        for i in range(24):
            n, d = mp.rdn0(data=mp.simulate(100 + i)[0], spec_res=spec, edges=[2, 8, 20])
            r.append(d / (n - d) if np.any(d) else d)
        r = np.array(r)
        assert np.all(np.abs(r.mean(0)) < 4 * r.std(0, ddof=1) / np.sqrt(len(r)) + 0.01), (kw, r.mean(0), r.std(0))


def _strip_solver(spec):
    ninv = np.ones((19, 19))
    ninv[:3, :] = 0
    ninv[:, :2] = 0
    noise = FlatPixelNoise(19, 2 * np.pi, 8, ninv_T=ninv, fields="T", nthreads=1)
    return MAPLensing(noise=noise, spec=spec, Lmax=6, lmax_unl=9, nthreads=1, mf="hybrid", cg_method="dual_fcg")


def test_continuation_and_pickle(spec):
    mp = _strip_solver(spec)
    d, _ = mp.simulate(4)
    res = mp.run(*d, init="zero", n_iter=0, mf_sims=3)
    more = mp.run(*d, init=res, n_iter=0)
    assert more.mf0_n == res.mf0_n == 3 and more.mf0_split is not None and np.array_equal(more.mf0, res.mf0)
    # another solver starts from the lens map, with a mean field of its own
    other = _strip_solver(spec).run(*d, init=res, n_iter=0, mf_sims=2)
    assert other.mf0_n == 2
    # solver, filter with its built preconditioner, and result survive pickling and give the same solution
    back = pickle.loads(pickle.dumps(res))
    assert back.solver.wf.default_method == mp.cg_method
    assert back.mf0_n == 3 and np.array_equal(back.phi[-1], res.phi[-1])
    x, y = mp.wf.solve(None, mp.data(*d), tol=1e-8)[0], back.solver.wf.solve(None, back.solver.data(*d), tol=1e-8)[0]
    np.testing.assert_allclose(y, x, atol=1e-6 * np.max(np.abs(x)))


def test_converged_needs_inner_solve(spec):
    mp = MAPLensing(hiphi.Experiment(10, 1.4, lmax_T=12, lmax_P=12), "T", spec=spec, Lmax=8, lmax_unl=14, nthreads=1)
    d, _ = mp.simulate(47)
    for ok in (True, False):
        fake = lambda phi, d, **kw: (0.0, np.zeros_like(phi), dict(xwf=None, xbar=None, u=None,
                                                                  cg=dict(iters=0, converged=ok)))
        with patch.object(mp, "evaluate", side_effect=fake), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert mp.run(*d, init="zero", n_iter=1).converged is ok


def test_one_sided_polarization_weights(spec):
    one = np.ones((19, 19))
    noise = FlatPixelNoise(19, 2 * np.pi, 8, ninv_P=(one, np.zeros_like(one)), fields="EB", nthreads=1)
    assert _depth_range(noise)[0] == 0
    assert MAPLensing(noise=noise, spec=spec, Lmax=6, lmax_unl=9, nthreads=1, mf="hybrid").cg_method != "whitened"
    rng = np.random.default_rng(0)
    q, u = _sim_noise_P((np.ones(4000), np.zeros(4000), np.full(4000, 1e-13)), rng)
    assert abs(np.std(u) * np.sqrt(1e-13) - 1) < 0.05 and abs(np.std(q) - 1) < 0.05
    v = _sim_noise_P((np.full(4, 0.3), np.full(4, 0.3), np.full(4, 0.3 * (1 + 1e-16))), rng)
    assert np.max(np.abs(v)) < 100          # rank one to round-off: no spurious noise of the unmeasured combination


def test_flat_curl_response_at_end_of_support(spec):
    """TT curl has no spherical response at L = 2 lmax, where the flat-sky integral is still nonzero."""
    rec = hiphi.Reconstruction(hiphi.Experiment(10, 1.4, lmax_T=12, lmax_P=12), "T", field="curl", spec=spec, Lmax=24)
    n, box = 53, 2 * np.pi / (24.5 / 24)             # |l| - 1/2 = 24 for the mode (24, 0)
    want = rec.flat.response([24])[0]
    assert rec.response()[24] == 0 and want > 0
    np.testing.assert_allclose(fm.flat_response(dense=4)(rec, n, box, 0.5)[24, 0], want, rtol=1e-3)


def test_covariance_validation():
    C = np.zeros((4, 3, 3))
    C[:, 0, 0] = C[:, 1, 1] = 1
    C[:, 0, 1] = 50
    with pytest.raises(ValueError, match="symmetric"):
        hiphi.maps.gaussian_alm(C, rng=0)
