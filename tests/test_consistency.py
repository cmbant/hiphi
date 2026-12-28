"""Consistency of general estimators, correlated noise, tracers and input checks: results that must not depend on how the same
problem is stated, and input that must raise rather than give a wrong number."""
import dataclasses

import numpy as np
import pytest

import hiphi
from hiphi import maps
from hiphi.flatsky.maps import _interp_matrix
from hiphi.iterative import CurvedLensingOp, FlatLensingOp, IsotropicNoise, MAPLensing, WienerFilter, bin_spectrum


@pytest.fixture(scope="module")
def spec():
    return hiphi.spectra.camb_spectra(3000)


def _rec(spec, lmax=60, fields="T", **kw):
    return hiphi.Reconstruction(hiphi.Experiment(6, 1, lmax_T=lmax, lmax_P=lmax), fields, spec=spec, Lmax=lmax, **kw)


def _flat(spec, **kw):
    kw = {**dict(Lmax=80, lmax_unl=98, sky="flat", n=64, box=np.pi / 2), **kw}
    return MAPLensing(hiphi.Experiment(6, 1, lmax_T=80, lmax_P=80), "T", spec=spec, **kw)


@pytest.mark.parametrize("phase", [1j, np.exp(0.3j), 1e-32j])
def test_phase_of_estimator(spec, phase):
    """The normalized biases do not depend on a constant factor of the estimator, complex or small."""
    a = _rec(spec)
    est = hiphi.Estimator([hiphi.Term(t.A, t.B, t.h * phase) for t in a.est.terms], a.est.F, "lens")
    b = _rec(spec, est=est)
    np.testing.assert_allclose(b.response(), phase * a.response(), rtol=1e-10)
    np.testing.assert_allclose(b.N0(), a.N0(), rtol=1e-10)
    ka, kb = (r.bispectrum(nr=32, nphi=32) for r in (a, b))
    kw = dict(nq=(8, 8))
    np.testing.assert_allclose(kb.N1([20], spec["pp"], **kw), ka.N1([20], spec["pp"], **kw), rtol=1e-8)
    np.testing.assert_allclose(kb.N2_M([20], spec["pp"], **kw), ka.N2_M([20], spec["pp"], **kw), rtol=1e-8)
    kw = dict(n=1024, nrep=2, bispectrum=lambda x, y, z: 1.0 / (x * y * z))
    np.testing.assert_allclose(kb.rings(20, 20, 20, spec["pp"], **kw)[0], ka.rings(20, 20, 20, spec["pp"], **kw)[0], rtol=1e-8)
    for flat in (False, True):
        n1 = a.N1(Lmax=3, flat=flat)
        np.testing.assert_allclose(b.N1(Lmax=3, flat=flat), n1, rtol=1e-10)
        np.testing.assert_allclose(a.cross(b).N1(Lmax=3, flat=flat), n1, rtol=1e-8)


@pytest.mark.parametrize("size", [1e-9, 1e-18])
def test_phase_at_one_multipole(spec, size):
    """The same for a factor that depends on L"""
    a = _rec(spec)
    z = np.ones(61, complex)
    z[2] = 1j * size
    b = _rec(spec, est=hiphi.Estimator([hiphi.Term(t.A, t.B, t.h * z) for t in a.est.terms], a.est.F, "lens"))
    np.testing.assert_allclose(b.response(), z * a.response(), rtol=1e-9)
    np.testing.assert_allclose(b.N0(), a.N0(), rtol=1e-9)
    for flat in (False, True):
        np.testing.assert_allclose(b.N1(Lmax=4, flat=flat), a.N1(Lmax=4, flat=flat), rtol=1e-8)


def test_complex_combination_n1(spec):
    """The sum of a real estimator and i times another has the sum of their (unnormalized) powers"""
    a = _rec(spec)
    C = a.Cresp.copy()
    C[:, 0, 0] *= np.linspace(0.1, 2, 61)
    b = _rec(spec, est=hiphi.lensing(60, C, a.est.F, "T", Lmax=60))
    ab = _rec(spec, est=hiphi.Estimator(a.est.terms + [hiphi.Term(t.A, t.B, 1j * t.h) for t in b.est.terms], a.est.F, "lens"))
    for L in (2, 20):
        k = [r.bispectrum(nr=32, nphi=32) for r in (a, b, ab)]
        n1 = [x.N1([L], spec["pp"], nq=(8, 8))[0] for x in k]
        w = [abs(x.R_of(x.x, L)) ** 2 for x in k[:2]]
        assert np.isrealobj(n1[2])
        np.testing.assert_allclose(n1[2], np.average(n1[:2], weights=w), rtol=1e-8)


def test_filter_of_estimator_is_a_copy(spec):
    F = _rec(spec).est.F.copy()
    est = hiphi.Estimator([], F)
    F[:] = 0
    assert np.any(est.F) and not est.F.flags.writeable


def test_noise_reaches_filter(spec):
    """A given estimator that uses multipoles beyond the noise spectra has no N0"""
    a = _rec(spec)
    for n, ok in ((21, False), (61, True)):
        e = hiphi.Experiment(N_T=np.full(n, 100.0), N_P=np.ones(61), lmax_T=20, lmax_P=60)
        if ok:
            hiphi.Reconstruction(e, "T", spec=spec, Lmax=60, est=a.est)
        else:
            with pytest.raises(ValueError, match="N_T of the experiment ends at 20"):
                hiphi.Reconstruction(e, "T", spec=spec, Lmax=60, est=a.est)


@pytest.mark.parametrize("change", ["nan", "asymmetric", "zero"])
def test_inverse_filter_checks(change):
    C = np.tile(np.eye(3), (11, 1, 1))
    C[:, 1, 2] = C[:, 2, 1] = 0.1
    F = hiphi.inverse_filter(C, 2, 10, 10)
    D = C.copy()
    D[:, 0, 2] = 1e-17                                             # round-off
    np.testing.assert_allclose(hiphi.inverse_filter(D, 2, 10, 10), F, atol=1e-15)
    if change == "nan":
        C[5, 0, 1] = C[5, 1, 0] = np.nan
    elif change == "asymmetric":
        C[5, 1, 2] = 0.3
    else:
        C[5, 2, 2] = 0
    with pytest.raises(ValueError, match="at l = 5"):
        hiphi.inverse_filter(C, 2, 10, 10)
    hiphi.inverse_filter(C, 6, 10, 10)


@pytest.mark.parametrize("key, L", [("pp", 1), ("pp", 70), ("unl_TE", 70)])
def test_spectra_of_all_modes_checked(spec, key, L):
    """Also beyond the band of the data, for lenses and simulations"""
    s = {**spec, key: spec[key].copy()}
    s[key][L] = -1e5
    kw = dict(spec=s, lmax_unl=40, sky="flat", n=48, box=2 * np.pi * 5 / 70.5)
    exp = hiphi.Experiment(6, 1, lmax_T=30, lmax_P=30)
    with pytest.raises(ValueError, match="negative"):
        MAPLensing(exp, "TEB", Lmax=30, **kw).simulate(rng=1, lmax_sim=80, Lmax_sim=80)
    if key == "pp":
        with pytest.raises(ValueError, match="negative"):
            MAPLensing(exp, "TEB", Lmax=75, **kw)


def test_calibration_refusals(spec):
    """Bands where the reference filter vanishes for some modes, and estimates that were not kept"""
    mp = MAPLensing(hiphi.Experiment(6, 1, lmax_T=30, lmax_P=30), "T", spec=spec, Lmax=8, lmax_unl=40)
    p = mp.keep.astype(complex)
    W = np.ones(9)
    W[5:] = 0
    with pytest.raises(ValueError, match="bands .0."):
        mp.calibrate_debias([p, -p], [p, -p], W_ref=W, norm="phi", edges=[2, 9])
    cal = mp.calibrate_debias([p, -p], [p, -p], W_ref=W, norm="phi", edges=[2, 5])
    np.testing.assert_allclose(cal.debiased_spectrum(p, rd=False), 1, rtol=1e-12)
    (t, _, _), phi = mp.simulate(rng=1)
    res = mp.run(t, n_iter=2, keep_steps=False)
    with pytest.raises(ValueError, match="keep_steps"):
        mp.calibrate_debias([res, res], [phi, phi], W_ref=np.ones(9), step=0)


def test_points_off_diagonal_filter(spec):
    """An estimator of T made with a filter that takes T from the E input has an N1, also by interpolation"""
    a = _rec(spec)
    F = np.zeros_like(a.est.F)
    F[:, 0, 1] = a.est.F[:, 0, 0]
    est = hiphi.Estimator(a.est.terms, F, "lens")
    f = hiphi.FlatSkyBiases(est, est, a.Ctot, a.Cresp, Cperp=a.Cperp, Lmax=45)
    x = f.N1u_points([40], spec["pp"], dl=2)[0]
    assert abs(x) > 0
    np.testing.assert_allclose(f.N1u(spec["pp"], method="points", dl=2, Lswitch=0)[40], x, rtol=1e-2)


def test_joint_filter_general():
    C = np.tile(np.array([[4, 1, 0.5], [1, 3, 0.75], [0.5, 0.75, 2]]), (6, 1, 1))
    F = hiphi.inverse_filter(C, 2, 4, 5)
    np.testing.assert_allclose((F @ C)[2:5], np.tile(np.eye(3), (3, 1, 1)), atol=1e-14)
    np.testing.assert_allclose(F[5, 1:, 1:] @ C[5, 1:, 1:], np.eye(2), atol=1e-14)
    assert not np.any(F[5, 0]) and not np.any(F[:2])
    C[3, 0, 1] = C[3, 1, 0] = 4
    with pytest.raises(ValueError, match="l = 3"):
        hiphi.inverse_filter(C, 2, 4, 5)


@pytest.mark.parametrize("sky", ["full", "flat"])
def test_unmeasured_combination(sky):
    """Data in a combination of T and E that the noise model gives no weight have no effect"""
    l = 8
    op = CurvedLensingOp(l, l, nthreads=2) if sky == "full" else FlatLensingOp(24, 2 * np.pi, l, l, nthreads=2)
    C = np.tile(np.eye(3), (l + 1, 1, 1))
    C[:2] = 0
    Ninv = C.copy()
    Ninv[2:, 0, 1] = Ninv[2:, 1, 0] = 1
    wf = WienerFilter(op, C, Ninv, fields="TEB", Clen=C)
    d = np.zeros((3,) + wf._mask.shape[1:], complex)
    i = 3 if sky == "full" else (0, 3)
    d[(0, *np.atleast_1d(i))], d[(1, *np.atleast_1d(i))] = 1, -1
    for x in (wf.solve(None, d)[0], wf.solve_zero(d)[0]):
        assert np.max(np.abs(x)) < 1e-12
    for method in ("data", "delens"):
        with pytest.raises(ValueError, match="singular"):
            wf.solve(None, d, method=method)


def test_interpolated_matrices_positive():
    M = np.tile(np.eye(3), (31, 1, 1))
    M[:, 0, 1] = M[:, 1, 0] = 0.95
    M[11:] = 0.01 * np.eye(3)
    M[25:, 0] = M[25:, :, 0] = 0                                   # T ends at 24
    M[20:, 0, 1] = M[20:, 1, 0] = 0.0099 * (np.arange(20, 31) < 25)
    t = np.linspace(-0.5, 31, 400)
    X = _interp_matrix(M, t)
    assert np.linalg.eigvalsh(X).min() > -1e-15
    np.testing.assert_array_equal(X[t >= 30.5], 0)
    np.testing.assert_allclose(X[(t > 24) & (t < 24.5), 0, 0], 0.01, rtol=1e-14)
    assert not np.any(X[t >= 24.5, 0])
    np.testing.assert_allclose(_interp_matrix(M, np.arange(31.0)), M, atol=1e-16)
    N = np.zeros((31, 4, 4))                                       # an independent field with another band changes nothing
    N[:, :3, :3], N[:11, 3, 3] = M, 2
    Y = _interp_matrix(N, t)
    np.testing.assert_allclose(Y[:, :3, :3], X, atol=1e-15)
    assert not np.any(Y[:, :3, 3])
    np.testing.assert_allclose(Y[:, 3, 3], 2.0 * (t < 10.5))
    n = IsotropicNoise(FlatLensingOp(32, 2 * np.pi / 10.75, 30, nthreads=2), M[:, :, :], fields="TEB")
    assert np.linalg.eigvalsh(n.Ninv_pm.table).min() > -1e-15


def test_tracers_between_multipoles(spec):
    """The simulated tracers have the correlation with the lenses that the prior assumes, for a correlation that jumps with L"""
    sp = {**spec, "pp": np.r_[0.0, 0.0, np.full(300, 1e-10)]}
    rho = np.r_[np.full(11, 0.9), np.full(10, 0.1), np.full(20, 0.9)]
    tr = hiphi.LensingTracers.from_correlation(sp["pp"], rho, norm="phi")
    mp = MAPLensing(hiphi.Experiment(6, 1, lmax_T=30, lmax_P=30), "T", spec=sp, Lmax=30, lmax_unl=40, sky="flat", n=96,
                    box=np.pi / 5.5, tracers=tr)
    one = np.ones(mp.keep.shape, complex)
    t1, t0 = (mp.simulate_tracers(x, rng=4)[0] for x in (one, 0 * one))
    k = mp.keep & (mp.prior > 0)
    # <mu | phi> = (1 - var / C) phi
    np.testing.assert_allclose(mp.prior_mean(t1 - t0)[k].real, 1 - 1 / (1e-10 * mp.prior[k]), atol=1e-12)
    assert abs(mp.op.t[1, 0] - 10.5) < 1e-9 and abs(1 / (1e-10 * mp.prior[1, 0]) - 0.75) < 1e-9    # rho = 0.5


@pytest.mark.parametrize("seed", [42, np.random.SeedSequence(42), np.random.SeedSequence(42, spawn_key=(3,))])
def test_tracer_noise_independent(spec, seed):
    sp = {**spec, "pp": np.r_[0.0, np.full(300, 1e-15)]}
    mp = _flat(sp, tracers=hiphi.LensingTracers.from_correlation(sp["pp"], 0.6, norm="phi"))
    phi = mp.simulate(rng=seed)[1]
    assert abs(mp.correlation(phi, mp.simulate_tracers(phi, rng=seed)[0], [10, 80])[1][0] - 0.6) < 0.1         # (4 sigma)


def test_residual_second_order_response():
    """The gradient-gradient spectra of a forecast for a finite solver band are of the lenses of its other spectra"""
    c = hiphi.CambLensing(3000)
    it = hiphi.IterativeLensing(hiphi.Experiment(6, 1, lmax_T=500, lmax_P=500), "T", n_iter=1, camb=c, Lmax=300, Lmax_delens=300,
                                solver_lmax_unl=800)
    rec = it._ensure_gradgrad(-1, None)[0]
    s = c.spectra(clpp_res=np.r_[rec.spec["pp_res"][:301], np.zeros(50000)])
    np.testing.assert_allclose(rec.spec["gradgrad"], s["gradgrad"], rtol=1e-12)
    np.testing.assert_allclose(rec.spec["grad_TT"], s["grad_TT"], rtol=1e-12)
    with pytest.raises(ValueError, match="rho2"):
        it.rho2(Lmax=3)


def test_input_spectra(spec):
    exp = hiphi.Experiment(6, 1, lmax_T=60, lmax_P=60)

    def changed(k, i, v):
        a = spec[k].copy()
        a[i] = v
        return {**spec, k: a}
    n0 = _rec(spec).N0()
    np.testing.assert_array_equal(_rec(changed("len_TT", slice(0, 2), np.nan)).N0(), n0)
    with pytest.raises(ValueError, match="negative"):
        _rec(changed("pp", 15, -1e-12))
    with pytest.raises(ValueError, match="TE"):
        _rec(changed("len_TE", 30, 1.0e3), fields="TEB")
    for bad in (changed("pp", 15, -1e-12), changed("unl_TE", 30, 1.0e3)):
        with pytest.raises(ValueError):
            MAPLensing(exp, "TEB", spec=bad, Lmax=60, lmax_unl=80)
    with pytest.raises(ValueError, match="zero power"):
        hiphi.LensingTracers([0, 0, 1, 1], [1, 1, 2, 2], norm="phi").rho2([0, 0, 0, 1])


def test_bands_of_spectra(spec):
    """The lenses and the unlensed CMB have their own ranges, and no array is shortened silently"""
    exp = hiphi.Experiment(6, 1, lmax_T=30, lmax_P=30)
    mp = MAPLensing(exp, "T", spec={**spec, "pp": spec["pp"][:31]}, Lmax=30)
    assert mp.lmax_unl == 530
    for k, v, lens in (("unl_TE", spec["unl_TE"][:1], 30), ("pp", spec["pp"][:31], 40)):
        with pytest.raises(ValueError, match=k):
            MAPLensing(exp, "TEB", spec={**spec, k: v}, Lmax=lens, lmax_unl=60)
    np.testing.assert_allclose(bin_spectrum(mp, np.arange(31.0), [2, 31]), 20.2424, atol=1e-4)
    with pytest.raises(ValueError, match="ends at L = 9"):
        bin_spectrum(mp, np.arange(10.0), [2, 31])
    bin_spectrum(mp, np.arange(10.0), [2, 10])
    with pytest.raises(ValueError, match="response"):
        mp._per_L_divide(mp._zero_phi(), np.ones(10))
    with pytest.raises(ValueError, match="integer"):
        hiphi.l_nodes(1, 3.5)


def test_bispectrum_called_in_range(spec):
    def b(x, y, z):
        assert max(x.max(), y.max()) <= 40
        return np.ones_like(x)
    k = _rec(spec).bispectrum(nr=16, nphi=16)
    assert np.isfinite(k.terms(20, 20, 20, spec["pp"], tracers=[spec["kk"]], bispectrum=b, nq=(8, 8), qmax=40)["P32"])


def test_keep_steps(spec):
    mp = _flat(spec)
    d, _ = mp.simulate(rng=1)
    a, b = (mp.run(*d, n_iter=3, keep_steps=k) for k in (True, False))
    with pytest.raises(ValueError, match="not kept"):
        b.normalized(mp.expected_response(), step=1)
    assert len(a.phi) == len(b.phi) and all(p is None for p in b.phi[:-1])
    np.testing.assert_allclose(a.phi[-1], b.phi[-1], rtol=1e-9, atol=0)
    np.testing.assert_allclose(a.normalized(), b.normalized(), rtol=1e-9, atol=0)


def test_scalar_lens_draw():
    cl = np.r_[0, 0, 1 / np.arange(2.0, 400) ** 2]
    a = maps.gaussian_alm(hiphi.teb_matrix(399, TT=cl), rng=3)
    np.testing.assert_allclose(maps.alm_power(a[0])[100:].sum(), cl[100:].sum(), rtol=0.02)
    assert not np.any(a[1]) and not np.any(a[2])


def test_fields_of_different_lmax(spec):
    """A field need only reach the largest multipole that the estimator uses"""
    rec = hiphi.Reconstruction(hiphi.Experiment(6, 1, lmax_T=30, lmax_P=50), "TEB", spec=spec, Lmax=40)
    a = maps.gaussian_alm(rec.Ctot, rng=2)
    x = maps.qe_alm(rec, *a)
    np.testing.assert_allclose(maps.qe_alm(rec, maps.truncate_alm(a[0], 30), *a[1:]), x, atol=1e-13 * np.max(np.abs(x)))
    with pytest.raises(ValueError, match="tlm has lmax = 29"):
        maps.qe_alm(rec, maps.truncate_alm(a[0], 29), *a[1:])


def test_mc_n1_batches(spec, monkeypatch):
    """All the pairs of the Monte Carlo N1 are used, a few at a time"""
    from hiphi.iterative import debias
    solve, n = debias._solve_zero_list, []
    monkeypatch.setattr(debias, "_solve_zero_list", lambda wf, d, *a: n.append(len(d)) or solve(wf, d, *a))
    mp = _flat(spec)
    kw = dict(seed=3, edges=[10, 40, 80])
    (m8, e8), (m9, e9) = (debias.map_mc_n1(mp, n_pairs=k, **kw) for k in (8, 9))
    assert n == [24, 24, 3]
    x = 9 * m9 - 8 * m8                                           # the ninth pair, also from the scatter
    np.testing.assert_allclose(9 * 8 * e9 ** 2 - 8 * 7 * e8 ** 2, 8 / 9 * (x - m8) ** 2, rtol=1e-6)


@pytest.mark.parametrize("flat", [False, True])
def test_cross_zero_by_parity(spec, flat):
    """The cross-spectrum of lensing and curl vanishes: real round-off, not complex numbers"""
    x = _rec(spec).cross(_rec(spec, curl=True))
    n1, mat = x.N1(Lmax=10, matrix=True, flat=flat)
    for a in (x.N0(), n1, mat, x.N1(Lmax=10, flat=flat)):
        assert a.dtype == float
    assert np.max(np.abs(x.N0())) < 1e-10 * np.max(_rec(spec).N0())


def test_spec_is_kept(spec):
    mp = _flat(spec)
    assert mp.spec is spec                                         # (functions compare it with a spec they are given)
    s = {k: v for k, v in spec.items() if k != "unl_EE"}
    with pytest.raises(KeyError, match="unl_EE"):
        _flat(s)
    with pytest.raises(ValueError, match="len_TE"):
        te = spec["len_TE"].copy()
        te[30] = 1.1 * np.sqrt(spec["len_TT"][30] * spec["len_EE"][30])
        _rec({**spec, "len_TE": te})


def test_squeezed_two_maps(spec):
    """The estimate from a deep and a noisy map is not that much worse than from two maps of the mean noise"""
    a, b = hiphi.Experiment(30, 5, lmin=30, lmax_T=3000), hiphi.Experiment(6, 1.4, lmin=30, lmax_T=3000)
    sp = hiphi.spectra.camb_spectra(3000)
    n = [hiphi.Reconstruction(x, "T", spec=sp, Lmax=30, weights="squeezed-shear", exp_grad=y, symmetrize=s, noise_cross=0).N0()[20]
         for x, y, s in ((a, b, False), (b, a, False), (a, b, True), (a, b, "optimal"))]
    assert np.max(n) < 1.01 * np.min(n)
    one = [hiphi.Reconstruction(x, "T", spec=sp, Lmax=30, weights="squeezed-shear").N0()[20] for x in (a, b)]
    assert min(one) < min(n) < max(one)


def test_squeezed_two_cuts(spec):
    """Multipoles that only one of the maps has are used: more of them do not make the estimate worse"""
    e = [hiphi.Experiment(6, 1.4, lmin=lo, lmax_T=hi) for lo, hi in ((30, 400), (30, 600), (420, 600))]
    N = lambda a, b, **kw: hiphi.Reconstruction(e[a], "T", spec=spec, Lmax=400, weights="squeezed-shear",  # noqa: E731
                                                exp_grad=e[b], **kw).N0()
    ref = hiphi.Reconstruction(e[0], "T", spec=spec, Lmax=400, weights="squeezed-shear").N0()
    assert np.all(N(0, 1, symmetrize="optimal")[300:380] < 0.8 * ref[300:380])
    apart = N(0, 2, symmetrize="optimal")[300:380]
    assert np.all(np.isfinite(apart)) and np.all(apart > 0)


def test_hardened_optimal(spec):
    """The minimum-variance combination of the two hardened orders is no noisier than either, and does not respond to the source"""
    e0, e1 = hiphi.Experiment(6, 1.4, lmax_T=100), hiphi.Experiment(6, 1.4, lmax_T=60)
    r = hiphi.Reconstruction(e0, "T", spec=spec, Lmax=80, exp_grad=e1, symmetrize="optimal")
    h, parts = r.hardened("amp"), [r._order(i).hardened("amp") for i in (0, 1)]
    L = slice(2, 81)
    best = np.minimum(*(p.N0() for p in parts))[L]
    assert np.all(h.N0()[L] <= best * (1 + 1e-9)) and np.any(h.N0()[L] < 0.99 * best)
    assert np.max(np.abs(h.full.response(field="amp")[L] / r.full.response(field="amp")[L])) < 1e-8


def test_hardened_optimal_one_order(spec):
    """Where the hardening removes the response of one of the two orders only, the other is used"""
    flat = {k: np.array(v, float) for k, v in spec.items()}                      # an amplitude has the response of sources here
    for k in ("TT", "TE"):
        flat["len_" + k][:81] = flat["grad_" + k][:81] = float(k == "TT")
    e0, e1 = (hiphi.Experiment(1.0, 1.4, lmin=30, lmax_T=n) for n in (80, 120))
    r = hiphi.Reconstruction(e0, "T", field="amp", spec=flat, Lmax=160, exp_grad=e1, symmetrize="optimal")
    with pytest.warns(UserWarning, match="null target"):
        parts = [r._order(i).hardened("src") for i in (0, 1)]
    null = [p.response() == 0 for p in parts]
    one = np.flatnonzero(null[0] ^ null[1])
    assert len(one) > 50
    N = r.hardened("src").N0()
    for i in (0, 1):
        L = one[null[1 - i][one]]
        np.testing.assert_allclose(N[L], parts[i].N0()[L], rtol=1e-10)
    assert np.all(N[null[0] & null[1]] == 0)


def test_filter_rejects(spec):
    C = np.tile(np.eye(3), (6, 1, 1))
    for i in range(3):
        bad = C.copy()
        bad[4, i, i] = -1
        with pytest.raises(ValueError, match="l = 4"):
            hiphi.inverse_filter(bad, 2, 5, 5)
    bad = C.copy()
    bad[4, 0, 1] = bad[4, 1, 0] = 1
    with pytest.raises(ValueError, match="fully correlated at l = 4"):
        hiphi.inverse_filter(bad, 2, 5, 5)
    assert np.all(np.isfinite(hiphi.inverse_filter(bad, 2, 5, 5, joint=False)))
    with pytest.raises(ValueError, match="symmetrize"):
        hiphi.IterativeLensing(hiphi.Experiment(6, 1, lmax_T=60, lmax_P=60), "T", symmetrize=True)


def test_small_arguments():
    from hiphi.bessel import j_small_orders
    from hiphi.flatsky import twocentre
    with np.errstate(all="raise"):
        x = j_small_orders(8, np.array([0, 1e-100, 1e-10, 1.0, 50.0]))
    from scipy.special import jv
    np.testing.assert_allclose(x[:, 3:], [jv(n, [1.0, 50.0]) for n in range(9)], rtol=1e-12)
    C = np.tile(np.eye(3), (41, 1, 1))
    f = hiphi.FlatSkyBiases(*[hiphi.lensing(20, C, hiphi.inverse_filter(C, 2, 20, 20), "T")] * 2, C, C, Lmax=20)
    with pytest.raises(ValueError, match="beta_max"):
        twocentre.n1u(f, np.ones(41), 20, 40, beta_max=1e-4, beta_extra=0)
    e = hiphi.Estimator([], hiphi.inverse_filter(C, 2, 20, 20))
    assert not np.any(hiphi.FullSkyBiases(e, e, C, C, Lmax=10).response(field="lens"))


def test_noise_spectra_only():
    n = np.ones(31)
    e = hiphi.Experiment(N_T=n, N_P=2 * n, lmax_T=30, lmax_P=30)
    np.testing.assert_array_equal(e.noise(), [n, 2 * n])
    with pytest.raises(ValueError, match="delta_T is needed"):
        hiphi.Experiment(N_T=n)
    with pytest.raises(ValueError, match="delta_T is needed"):
        dataclasses.replace(e, N_P=None)


@pytest.mark.medium
def test_continue_mean_field(spec):
    """Continuing a run uses its mean field only for the same simulations"""
    from hiphi.iterative import FlatPixelNoise
    n, box = 32, np.pi / 4
    mask = np.zeros((n, n))
    mask[8:24, 8:24] = 1 / (6 * hiphi.spectra.ARCMIN) ** 2 * (box / n) ** 2
    noise = FlatPixelNoise(n, box, 80, ninv_T=mask, fields="T")
    mp = MAPLensing(noise=noise, spec=spec, Lmax=80, lmax_unl=98)
    d, _ = mp.simulate(rng=1)
    kw = dict(n_iter=1, mf_sims=2, cg_tol=1e-4)
    a = mp.run(*d[:1], mf_seed=1, **kw)
    np.testing.assert_array_equal(mp.run(*d[:1], mf_seed=1, init=a, **kw).mf0, a.mf0)
    b = mp.run(*d[:1], mf_seed=2, init=a, **kw)
    assert np.max(np.abs(b.mf0 - a.mf0)) > 0.1 * np.max(np.abs(a.mf0))
    c = mp.run(*d[:1], n_iter=1, cg_tol=1e-4, init=b)                              # the options of the earlier run
    np.testing.assert_array_equal(c.mf0, b.mf0)
    r = mp.run(*d[:1], mf_seed=np.array([1, 2]), **kw)
    for seed, same in (("default", True), ([1, 2], True), ([1, 3], False), (None, False)):
        c = mp.run(*d[:1], mf_seed=seed, init=r, **kw)
        assert np.array_equal(c.mf0, r.mf0) == same
    with pytest.warns(RuntimeWarning, match="cg_tol"):                             # simulations that had not converged
        x = mp.run(*d[:1], n_iter=0, init="zero", mf_sims=2, mf_seed=1, cg_tol=1e-4, mf_cg_tol=1e-6, cg_maxiter=1)
        np.testing.assert_array_equal(mp.run(*d[:1], n_iter=0, cg_tol=1e-4, cg_maxiter=1, init=x).mf0, x.mf0)
    y, z = (mp.run(*d[:1], n_iter=0, cg_tol=1e-4, **k) for k in (dict(init=x), dict(mf_sims=2, mf_seed=1, mf_cg_tol=1e-6)))
    assert np.max(np.abs(x.mf0 - z.mf0)) > 1e-3 * np.max(np.abs(z.mf0))
    np.testing.assert_allclose(y.mf0, z.mf0, rtol=1e-9, atol=1e-12 * np.max(np.abs(z.mf0)))
    c = mp.run(*d[:1], n_iter=1, cg_tol=1e-4, init=b, mf_sims=3)
    assert c.mf0_key[:3] == (3, 2, "sig_cv") and np.any(c.mf0 != b.mf0)
    x = mp.run(*d[:1], n_iter=1, mf_sims=2, cg_tol=0.1)                            # and at least the accuracy of cg_tol
    y = mp.run(*d[:1], n_iter=1, init=x, cg_tol=1e-4)
    z = mp.run(*d[:1], n_iter=1, mf_sims=2, cg_tol=1e-4)
    np.testing.assert_allclose(y.mf0, z.mf0, rtol=1e-9, atol=1e-12 * np.max(np.abs(z.mf0)))
    assert np.max(np.abs(x.mf0 - z.mf0)) > 1e-3 * np.max(np.abs(z.mf0))
    x = mp.run(*d[:1], n_iter=1, mf0=0.5 * z.mf0, cg_tol=1e-4)                     # a given one is kept, unless simulations are asked for
    np.testing.assert_array_equal(mp.run(*d[:1], n_iter=1, init=x, cg_tol=1e-4).mf0, x.mf0)
    np.testing.assert_allclose(mp.run(*d[:1], n_iter=1, init=x, mf_sims=2, cg_tol=1e-4).mf0, z.mf0, rtol=1e-9,
                               atol=1e-12 * np.max(np.abs(z.mf0)))
    mc = MAPLensing(noise=noise, spec=spec, Lmax=80, lmax_unl=98, mf="mc")
    a = mc.run(*d[:1], n_iter=1, mf_sims=2, mf_seed=3)
    b, c = (mc.run(*d[:1], n_iter=0, init=a, **kw) for kw in ({}, dict(mf_seed=4)))
    np.testing.assert_allclose(b.info[-1]["gnorm"], a.info[-1]["gnorm"], rtol=1e-3)
    assert abs(c.info[-1]["gnorm"] / a.info[-1]["gnorm"] - 1) > 0.01
    with pytest.raises(ValueError, match="mf_method"):
        mp.run(*d[:1], mf_method="cmb", init=a, **kw)
