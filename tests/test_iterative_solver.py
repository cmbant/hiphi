"""Iterative MAP lensing solver: objective/gradient consistency and a small flat-sky run."""
import numpy as np
import pytest

import hiphi
from hiphi import maps
from hiphi.flatsky import maps as fm
from hiphi.iterative import CurvedPixelNoise, FlatPixelNoise
from hiphi.iterative.solver import MAPLensing


def _exp(ld, delta=1.0):
    return hiphi.Experiment(delta_T=delta, fwhm=1.0, lmin=30, lmax_T=ld, lmax_P=ld)


def _fd_check(mp, phi, d, rng, h=1e-3):
    """Central difference of J along a random direction against <grad J, delta>."""
    delta = rng.standard_normal(phi.shape) + 1j * rng.standard_normal(phi.shape)
    if mp.sky == "full":
        delta[maps.packed_index(mp.Lmax)[1] == 0] = delta[maps.packed_index(mp.Lmax)[1] == 0].real
    else:                                               # Fourier grid of a real field
        delta = 0.5 * (delta + np.conj(np.roll(np.flip(delta, (0, 1)), 1, (0, 1))))
    scale = mp.op.box if mp.sky == "flat" else 1.0       # typical posterior scale per mode
    delta = np.where(mp.keep, delta * np.sqrt(mp.H0inv) * scale, 0)
    Jp = mp.evaluate(phi + h * delta, d, cg_tol=1e-10, maxiter=500)[0]
    Jm = mp.evaluate(phi - h * delta, d, cg_tol=1e-10, maxiter=500)[0]
    G = mp.evaluate(phi, d, cg_tol=1e-10, maxiter=500)[1]
    return (Jp - Jm) / (2 * h), mp.dot(G, delta)


@pytest.mark.parametrize("fields,method", [("T", "whitened"), ("EB", "whitened"), ("T", "data"),
                                           ("TEB", "data"), ("TEB", "delens"), ("EB", "delens")])
def test_flat_objective_gradient(cmb, fields, method):
    rng = np.random.default_rng(3)
    ld, lu, n, box = 800, 800, 48, np.radians(6.0)
    mp = MAPLensing(_exp(ld, 10.0), fields, spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box,
                    band=ld + lu + ld, epsilon=1e-11, nthreads=2, cg_method=method)
    d = mp.data(*fm.gaussian_teb(mp.C, n, box, rng=rng))
    Cp = np.zeros((lu + 1, 3, 3))
    Cp[:, 0, 0] = np.asarray(cmb["pp"])[:lu + 1]
    phi = np.where(mp.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0)
    fd, an = _fd_check(mp, phi, d, rng)
    assert abs(fd - an) < 1e-4 * abs(an)


def test_curved_objective_gradient(cmb):
    rng = np.random.default_rng(4)
    ld, lu, Lmax = 40, 60, 40
    mp = MAPLensing(_exp(ld), "EB", spec=cmb, Lmax=Lmax, lmax_unl=lu, sky="full", band=ld + lu + Lmax,
                    epsilon=1e-12, nthreads=2)
    l, m = maps.packed_index(ld)
    d = mp.data(*[(rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))) * 1e-2 * (m > 0)
                  + rng.standard_normal(len(l)) * 1e-2 * (m == 0) for _ in range(3)])
    phi = np.sqrt(np.where(mp.keep, 1 / (mp.prior + ~mp.keep), 0)) * (rng.standard_normal(mp.keep.shape) + 0j)
    fd, an = _fd_check(mp, phi, d, rng)
    assert abs(fd - an) < 1e-4 * abs(an)


def test_flat_run_improves_on_qe(cmb):
    """Small lensed EB simulation: J falls monotonically and the MAP correlates better with the input than the
    QE start on the intermediate scales where iteration helps."""
    rng = np.random.default_rng(1)
    ld, lu, n, box = 1500, 2000, 96, np.radians(8.0)
    hiphi.set_nthreads(2)
    Cu = hiphi.spectra.matrices(cmb, 3000, response="unl")[1]
    T, E, B = fm.gaussian_teb(Cu, n, box, rng=rng)
    Cp = np.zeros((3001, 3, 3))
    Cp[:, 0, 0] = np.asarray(cmb["pp"])[:3001]
    phi = fm.gaussian_teb(Cp, n, box, rng=rng)[0]
    from hiphi.iterative import FlatLensingOp
    opsim = FlatLensingOp(n, box, ld, 2900, band=ld + 2900 + 3000, epsilon=1e-9, nthreads=2)
    lensed = opsim.forward(opsim.deflection(phi), T, E, B)
    exp = _exp(ld)
    NT, NP = exp.noise(ld)
    Nm = np.zeros((ld + 1, 3, 3))
    Nm[:, 0, 0], Nm[:, 1, 1], Nm[:, 2, 2] = NT, NP, NP
    noise = fm.gaussian_teb(Nm, n, box, rng=rng)
    d = [np.where(opsim.band_dat, x + y, 0) for x, y in zip(lensed, noise)]
    mp = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box, nthreads=2)
    res = mp.run(*d, n_iter=6)
    J = [r["J"] for r in res.info[1:]]
    assert np.all(np.diff(J) <= 1e-8 * abs(J[0]))
    s = mp.keep & (mp.op.t >= 100) & (mp.op.t < 800)

    def rho(p):
        return np.sum(np.real(np.conj(p[s]) * phi[s])) / np.sqrt(np.sum(np.abs(p[s]) ** 2) * np.sum(np.abs(phi[s]) ** 2))
    assert rho(res.phi[-1]) > rho(res.phi[1]) + 0.02
    # the B template correlates with the lensing B modes of the simulation (noise 1 muK-arcmin << lensing B)
    bt, bl = res.b_template(), lensed[2]
    sb = opsim.band_dat & (mp.op.t >= 100) & (mp.op.t < 1000)
    r = np.sum(np.real(np.conj(bt[sb]) * bl[sb])) / np.sqrt(np.sum(np.abs(bt[sb]) ** 2) * np.sum(np.abs(bl[sb]) ** 2))
    assert r > 0.8
    # continuing from the final estimate does not raise J; normalized accepts an IterativeLensing-like object
    res2 = mp.run(*d, n_iter=2, init=res.phi[-1])
    assert np.allclose(res2.phi[1], res.phi[-1]) and res2.info[-1]["J"] <= res.info[-1]["J"] * (1 + 1e-12)
    W = np.linspace(0.1, 0.9, ld + 1)

    class _It:
        pass
    it = _It()
    it.W = W
    assert np.array_equal(res.normalized(it, norm="kappa"), res.normalized(W, norm="kappa"))
    calls = []
    mp.expected_response = lambda: calls.append(1) or W          # the default W, of the last step only, kept by the solver
    for _ in range(2):
        assert np.array_equal(res.normalized(), res.normalized(W))
    assert len(calls) == 1
    with pytest.raises(ValueError, match="final estimate"):
        res.normalized(step=1)
    with pytest.raises(ValueError, match="no MAP iterations"):
        type(res).normalized(type("R", (), dict(phi=res.phi[:2], solver=mp, converged=False))())
    with pytest.raises(ValueError, match="curl"):
        type(res).normalized(type("R", (), dict(omega=res.phi, solver=mp))(), field="curl")
    with pytest.raises(ValueError):
        mp.run(*d, n_iter=1, init=res.phi[-1][:10])


@pytest.mark.parametrize("sky", ["flat", "full"])
def test_wiener_methods_agree(cmb, sky):
    """Data-space, delensing-preconditioned and whitened Wiener filters give the same solution with
    lmax_unl > lmax_dat and high S/N."""
    rng = np.random.default_rng(5)
    if sky == "flat":
        ld, lu, n, box = 1500, 1800, 64, np.radians(4.0)
        mp = MAPLensing(_exp(ld, 5.0), "TEB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box, nthreads=2)
        d = mp.data(*fm.gaussian_teb(hiphi.spectra.matrices(cmb, ld)[0], n, box, rng=rng))
        Cp = np.zeros((ld + 1, 3, 3))
        Cp[:, 0, 0] = np.asarray(cmb["pp"])[:ld + 1]
        phi = np.where(mp.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0)
    else:
        ld, lu = 60, 90
        mp = MAPLensing(_exp(ld, 300.0), "TEB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="full", nthreads=2)
        d = mp.data(*maps.gaussian_alm(hiphi.spectra.matrices(cmb, ld)[0], rng=rng))
        l = maps.packed_index(ld)[0]
        phi = np.sqrt(np.asarray(cmb["pp"])[l]) * (rng.standard_normal(len(l)) + 0j)
    assert mp.cg_method == "delens"
    st = mp.op.deflection(phi)
    a = mp.wf.solve(st, d, tol=1e-9, maxiter=3000, method="data")
    b = mp.wf.solve(st, d, tol=1e-9, maxiter=3000, method="whitened")
    c = mp.wf.solve(st, d, tol=1e-9, maxiter=3000, method="delens")
    assert a[3]["converged"] and b[3]["converged"] and c[3]["converged"]
    for other in (a, c):
        for x, y in zip(other[:2], b[:2]):
            assert np.abs(x - y).max() < 1e-5 * np.abs(y).max()


def test_solver_edge_cases_and_helpers(cmb):
    """Edge cases: flat L=2/Lmax interpolation, L=1 consistency, minimal spec without grad_*, already-converged QE /
    zero data (no warnings), custom N_T=inf auto selection, and normalized(norm='kappa') / b_template()."""
    import warnings
    # 1. Flat-sky interpolation at 1.5 <= t < 2.0 and Lmax < t < Lmax + 0.5
    box, n = 2 * np.pi / 2.1, 128
    exp = hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=10, lmax_T=100, lmax_P=100)
    mp = MAPLensing(exp, "T", spec=cmb, Lmax=100, lmax_unl=120, sky="flat", n=n, box=box, nthreads=2)
    assert np.isclose(mp.prior[1, 0], 1.0 / cmb["pp"][2], rtol=1e-12)
    top = (mp.op.t > 100.0) & (mp.op.t < 100.5) & ~mp.op.nyq
    assert np.any(top) and np.all(mp.keep[top])
    W = np.zeros(101)
    W[2:] = 0.5
    from hiphi.iterative.solver import MAPResult
    res_mock = MAPResult(phi=[np.ones((n, n), complex) * mp.keep], xwf=None, xbar=None, solver=mp)
    norm_phi = res_mock.normalized(W, norm="phi")
    assert np.isclose(norm_phi[1, 0], 2.0) and np.allclose(norm_phi[top], 2.0)
    norm_kap = res_mock.normalized(W)
    assert np.isclose(norm_kap[1, 0], 2.0 * mp.op.t[1, 0] * (mp.op.t[1, 0] + 1) / 2)

    # 2. Minimal spec without grad_* works with init='qe', and already-converged QE / zero data emit no warning
    spec_min = {k: v for k, v in cmb.items() if not k.startswith("grad") and not k.startswith("perp")}
    exp_s = hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=10, lmax_T=40, lmax_P=40)
    mp_s = MAPLensing(exp_s, "EB", spec=spec_min, Lmax=40, lmax_unl=50, sky="full", nthreads=1)
    t, e, b = maps.gaussian_alm(hiphi.spectra.matrices(cmb, 40)[0], rng=7)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = mp_s.run(e=e, b=b, n_iter=2, init="qe")
        z = np.zeros_like(e)
        res_z = mp_s.run(e=z, b=z, n_iter=2, init="zero")
    assert not w
    assert all(set(r.keys()) == set(res.info[0].keys()) for r in res.info)
    assert len(res_z.phi) == 1
    bt = res.b_template()
    assert bt.shape == b.shape and np.all(np.isfinite(bt))

    # 3. L=1 consistency when pp[1] > 0
    spec1 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cmb.items()}
    spec1["pp"][1] = spec1["pp"][2]
    mp_c = MAPLensing(exp_s, "T", spec=spec1, Lmax=40, lmax_unl=50, sky="full", nthreads=1)
    mp_f = MAPLensing(exp_s, "T", spec=spec1, Lmax=40, lmax_unl=50, sky="flat", n=64, box=2 * np.pi / 1.5, nthreads=1)
    assert np.any(mp_c.keep[maps.packed_index(40)[0] == 1])
    assert np.any(mp_f.keep[(mp_f.op.t >= 0.5) & (mp_f.op.t < 1.5)])

    # 4. Custom N_T with inf at lmax_T still picks 'data' when interior S/N is high
    NT = hiphi.spectra.white_noise(1.0, 1.0, 500)
    NT[500] = np.inf
    exp_inf = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=500, lmax_P=500, N_T=NT)
    mp_inf = MAPLensing(exp_inf, "T", spec=cmb, Lmax=500, lmax_unl=600, sky="flat", n=32, box=np.radians(6.0), nthreads=2)
    assert mp_inf.cg_method == "data"

    # 5. Unused fields with smaller lmax are ignored by data() / qe_start() / run()
    exp_u = hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=2, lmax_T=10, lmax_P=20)
    mp_u = MAPLensing(exp_u, "EB", spec=cmb, Lmax=20, lmax_unl=28, sky="full", nthreads=1)
    t_small = maps.gaussian_alm(hiphi.spectra.matrices(cmb, 10)[0], rng=8)[0]
    _, e20, b20 = maps.gaussian_alm(hiphi.spectra.matrices(cmb, 20)[0], rng=9)
    res_u = mp_u.run(t_small, e20, b20, n_iter=1, cg_maxiter=150)
    assert np.all(np.isfinite(res_u.phi[-1]))

    # 6. Zero-padded custom N_T / N_P falls back to smooth positive extrapolation for delens Q_unl
    NTz = np.zeros(51)
    NTz[10:21] = hiphi.spectra.white_noise(1.0, 1.0, 20)[10:21]
    NPz = np.zeros(51)
    NPz[10:21] = hiphi.spectra.white_noise(1.4, 1.0, 20)[10:21]
    exp_z = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=10, lmax_T=20, lmax_P=20, N_T=NTz, N_P=NPz)
    mp_z = MAPLensing(exp_z, "TEB", spec=cmb, Lmax=20, lmax_unl=30, sky="full", cg_method="delens", nthreads=1)
    assert mp_z.wf.Q_unl.table[2, 2, 2] > 0 and mp_z.wf.Q_unl.table[25, 2, 2] > 0

    # 7. spec with len_* only to lmax (shorter than lmax_unl) works cleanly
    sp_short = {k: (v[:21].copy() if (isinstance(v, np.ndarray) and k.startswith("len_")) else v)
                for k, v in cmb.items()}
    mp_sh = MAPLensing(exp_u, "EB", spec=sp_short, Lmax=20, lmax_unl=30, sky="full", nthreads=1)
    assert mp_sh.lmax_unl == 30

    # 8. run() accepts cg_maxiter and emits RuntimeWarning mentioning cg_maxiter when CG misses cg_tol
    exp_w = hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=2, lmax_T=20, lmax_P=20)
    mp_w = MAPLensing(exp_w, "EB", spec=cmb, Lmax=20, lmax_unl=28, sky="full", cg_method="delens", nthreads=1)
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        mp_w.run(e=e20, b=b20, n_iter=0, init="qe", cg_tol=1e-12, cg_maxiter=1)
    assert any("cg_maxiter" in str(x.message) for x in w2)

    # 9. Curved-sky delens single_prec preconditioner (tol=1e-6) agrees with float64 data-space solve
    mp_sp = MAPLensing(hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=4, lmin_P=8, lmax_T=20, lmax_P=24), "TEB",
                       spec=cmb, Lmax=20, lmax_unl=32, sky="full", nthreads=1)
    t24, e24, b24 = maps.gaussian_alm(hiphi.spectra.matrices(cmb, 24)[0], rng=10)
    d24 = mp_sp.data(t24, e24, b24)
    l20, m20 = maps.packed_index(20)
    phi20 = np.sqrt(np.asarray(cmb["pp"])[l20]) * (np.random.default_rng(10).standard_normal(len(l20)) + 0j)
    st20 = mp_sp.op.deflection(phi20)
    a_ref = mp_sp.wf.solve(st20, d24, tol=1e-10, maxiter=200, method="data")
    a_sp = mp_sp.wf.solve(st20, d24, tol=1e-6, maxiter=200, method="delens")
    assert a_ref[3]["converged"] and a_sp[3]["converged"]
    assert np.abs(a_sp[1] - a_ref[1]).max() < 1e-4 * np.abs(a_ref[1]).max()


def test_simulate(cmb):
    """MAPLensing.simulate: data in the layout run() takes for isotropic and pixel noise, reproducible, lensed on a
    grid fine enough for the remapping; the default fields are TEB (as Reconstruction); evaluate's cg_maxiter."""
    exp = hiphi.Experiment(delta_T=3.0, fwhm=2.0, lmin=30, lmax_T=1000, lmax_P=1000)
    n, box = 96, np.radians(8.0)
    mp = MAPLensing(exp, spec=cmb, sky="flat", n=n, box=box, nthreads=2)
    assert mp.fields == "TEB"
    data, phi = mp.simulate(rng=5)
    assert all(d.shape == (n, n) for d in data) and phi.shape == (n, n) and not np.any(phi[~mp.keep])
    again = mp.simulate(rng=5)
    assert all(np.array_equal(x, y) for x, y in zip(data, again[0])) and np.array_equal(phi, again[1])
    res = mp.run(*data, n_iter=3)
    s = mp.keep & (mp.op.t >= 100) & (mp.op.t < 600)

    def rho(p):
        return np.sum(np.real(np.conj(p[s]) * phi[s])) / np.sqrt(np.sum(np.abs(p[s]) ** 2) * np.sum(np.abs(phi[s]) ** 2))
    assert rho(res.phi[-1]) > max(rho(res.phi[1]), 0.6)
    # band powers and cross-correlation coefficients in the solver's layout
    Lc, r = mp.correlation(res.phi[-1], phi, [100, 600])
    assert 100 < Lc[0] < 600 and np.isclose(r[0], rho(res.phi[-1]), rtol=1e-12)
    Lb, pb = mp.band_power(phi, edges=[100, 300, 600])
    assert np.allclose(pb, fm.annular_power(phi, box, [100, 300, 600])[1])
    assert np.all(np.abs(pb / fm.annular_average(cmb["pp"], n, box, [100, 300, 600]) - 1) < 0.5)
    with pytest.raises(ValueError, match="band edges"):
        mp.band_power(phi)
    with pytest.raises(ValueError, match="shape"):
        mp.band_power(phi[:10], edges=[100, 600])
    # callback: called with each accepted iterate; returning True stops the run
    seen = []
    res_cb = mp.run(*data, n_iter=3, callback=lambda p, info: seen.append((p, info["J"])) or len(seen) == 2)
    assert len(seen) == 2 and len(res_cb.phi) == 4 and np.allclose(res_cb.phi[-1], res.phi[3], rtol=0, atol=1e-6 * np.abs(res.phi[3]).max())
    # (the final iterate is re-solved at cg_tol after an early stop, so its J may move at the solve tolerance)
    assert np.isclose(seen[1][1], res_cb.info[-1]["J"], rtol=1e-8) and seen[1][0] is res_cb.phi[-1]
    d = mp.data(*data)
    J1, G1, _ = mp.evaluate(res.phi[1], d, cg_maxiter=300)
    J2, G2, _ = mp.evaluate(res.phi[1], d, maxiter=300)
    assert np.isclose(J1, J2, rtol=1e-10) and np.allclose(G1, G2, rtol=1e-8, atol=1e-8 * np.abs(G1).max())
    # a given phi is used as it is; unlensed power beyond lmax_unl changes the lensed data only a little
    d_hi, p_hi = mp.simulate(rng=5, phi=phi, lmax_sim=2500)
    assert p_hi is not None and np.array_equal(p_hi, phi)
    with pytest.raises(ValueError, match="lmax_sim"):
        mp.simulate(lmax_sim=500)
    with pytest.raises(ValueError, match="Fourier grid"):
        mp.simulate(phi=phi[:10])
    # a curl potential adds to the deflection: the same CMB and noise for the same seed, lensed by (phi, omega)
    omega = 0.5 * phi[::-1, ::-1].conj() * (mp.op.t < 400)
    omega = 0.5 * (omega + fm._refl2d(omega).conj())          # a real curl potential
    d_c, _ = mp.simulate(rng=5, phi=phi, omega=omega)
    d_0, _ = mp.simulate(rng=5, phi=phi)
    d_z, _ = mp.simulate(rng=5, phi=phi, omega=np.zeros_like(phi))
    assert all(np.array_equal(x, y) for x, y in zip(d_0, d_z))
    cmb_sky = fm.gaussian_teb(mp.C, n, box, rng=np.random.default_rng(5), shift=mp.op.shift, nthreads=2)
    ref = mp.op.forward(mp.op.deflection(phi, omega), *cmb_sky), mp.op.forward(mp.op.deflection(phi), *cmb_sky)
    for i in range(3):
        # the noise is the same, so the difference of the data is that of the lensed skies
        dd, dr = d_c[i] - d_0[i], np.asarray(mp.noise.signal_to_data(np.stack(ref[0]))[i] - mp.noise.signal_to_data(np.stack(ref[1]))[i])
        assert np.abs(dr).max() > 0 and np.abs(dd - dr).max() < 1e-6 * np.abs(dr).max()
    with pytest.raises(ValueError, match="omega must be"):
        mp.simulate(phi=phi, omega=omega[:10])
    # full sky, polarization only: unused T is None; a solver with a coarse operator grid still simulates on a fine one
    exp = hiphi.Experiment(delta_T=5.0, fwhm=5.0, lmin=2, lmax_T=60, lmax_P=60)
    mc = MAPLensing(exp, "EB", spec=cmb, Lmax=60, lmax_unl=80, nthreads=2, epsilon=1e-10)
    coarse = MAPLensing(exp, "EB", spec=cmb, Lmax=60, lmax_unl=80, nthreads=2, epsilon=1e-10, band=140)
    (t, e, b), plm = mc.simulate(rng=6)
    assert t is None and e.shape == b.shape == (maps.packed_index(60)[0].size,) and plm.shape == mc.keep.shape
    (_, e2, b2), plm2 = coarse.simulate(rng=6)
    assert np.array_equal(plm, plm2) and np.abs(b2 - b).max() < 1e-7 * np.abs(b).max()
    # a curl deflection alone: phi = 0 with omega; no lens at all returns the unlensed sky plus noise
    (_, e_c, b_c), _ = mc.simulate(rng=6, phi=np.zeros_like(plm), omega=plm)
    (_, e_u, b_u), _ = mc.simulate(rng=6, phi=np.zeros_like(plm))
    (_, e_g, b_g), _ = mc.simulate(rng=6, phi=plm)
    for x in (e_c, b_c, e_g, b_g):
        assert x.shape == e_u.shape
    # gradient and curl lenses of the same potential both change the sky at first order, differently
    assert np.abs(b_c - b_u).max() > 1e-3 * np.abs(e_u).max() and np.abs(b_g - b_u).max() > 1e-3 * np.abs(e_u).max()
    assert np.abs(b_c - b_g).max() > 1e-3 * np.abs(e_u).max()
    with pytest.raises(ValueError, match="omega must be packed"):
        mc.simulate(phi=plm, omega=plm.reshape(1, -1))
    L, cl = mc.band_power(plm)
    assert np.array_equal(L, np.arange(61)) and np.allclose(cl, maps.alm_power(plm))
    Lb, pb = mc.band_power(plm, 2.0 * plm, edges=[2, 10, 61, 80])
    w = 2 * L + 1
    assert np.allclose(pb[:2], [2 * np.sum((w * cl)[2:10]) / w[2:10].sum(), 2 * np.sum((w * cl)[10:]) / w[10:].sum()])
    assert np.isclose(Lb[0], np.sum((w * L)[2:10]) / w[2:10].sum()) and np.isnan(pb[2])
    assert np.allclose(mc.correlation(plm, -3.0 * plm, [2, 30, 61])[1], -1.0)
    # pixel noise: real maps (t, q, u) with None for the unused ones
    from hiphi.iterative import CurvedPixelNoise
    nside = 16
    npix = 12 * nside ** 2
    ninv = np.full(npix, (4 * np.pi / npix) / (10.0 * hiphi.spectra.ARCMIN) ** 2)
    ninv[:npix // 8] = 0.0
    noise = CurvedPixelNoise.healpix(nside, 32, ninv_T=ninv, fields="T")
    mpix = MAPLensing(spec=cmb, Lmax=32, lmax_unl=40, noise=noise, mf="none", nthreads=1)
    (tp, qp, up), _ = mpix.simulate(rng=7)
    assert tp.shape == (npix,) and np.isrealobj(tp) and qp is None and up is None
    assert len(mpix.data(tp, qp, up)) == 1


def test_line_search_low_information(cmb):
    """A warm-started Wiener filter that already meets cg_tol takes no CG iterations; J must still change along the
    line search (variational value of the quadratic form), or every step is rejected at the QE start."""
    import warnings
    exp = hiphi.Experiment(delta_T=30.0, fwhm=60.0, lmin=2, lmax_T=24, lmax_P=24)
    for fields in ("EB", "TEB"):
        mp = MAPLensing(exp, fields, spec=cmb, Lmax=24, lmax_unl=32, nthreads=2)
        data, _ = mp.simulate(rng=2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = mp.run(*data, n_iter=6)
        assert len(res.phi) > 2 and res.info[-1]["gnorm"] < 1e-3 * res.info[0]["gnorm"]
        # J is second order in the CG error: a loose tolerance changes it by much less than the tolerance
        d = mp.data(*data)
        J0 = mp.evaluate(res.phi[1], d, cg_tol=1e-11)[0]
        J1 = mp.evaluate(res.phi[1], d, cg_tol=1e-3)[0]
        assert abs(J1 - J0) < 1e-6 * abs(J0)


def test_run_convergence_and_input_checks(cmb):
    """converged and the warning of the default n_iter, init=MAPResult, and the checks of the data and of the grid."""
    import warnings
    exp = hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=2, lmax_T=300, lmax_P=300)
    n, kw = 48, dict(spec=cmb, Lmax=300, lmax_unl=400, sky="flat", nthreads=2)
    box = 2 * np.pi * n / 1000
    mp = MAPLensing(exp, "EB", n=n, box=box, curl=True, **kw)
    data, _ = mp.simulate(np.random.default_rng(1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = mp.run(*data)
        assert res.converged and len(res.info) < 40
        again = mp.run(*data, init=res)
        assert again.converged and len(again.info) == 2
        assert np.array_equal(again.omega[-1], res.omega[-1])
        assert not mp.run(*data, n_iter=1, init="zero", grad_tol=1e-9).converged
    with pytest.raises(ValueError, match="tuple"):
        mp.run(*data, init=res.phi[-1])
    for s in (1e-6, 2.0):
        with pytest.warns(UserWarning, match="times the power expected"):
            mp.run(None, s * data[1], s * data[2], n_iter=1)
    # Even real Fourier coefficients describe a valid cosine-only field.
    cosine = np.zeros((n, n))
    cosine[2, 0] = cosine[-2, 0] = 1
    assert np.array_equal(mp.data(t=np.ones_like(cosine), e=cosine, b=cosine)[0], cosine)
    with pytest.raises(ValueError, match="Fourier coefficients must be even"):
        mp.data(e=np.roll(cosine, 1, axis=0), b=cosine)
    with pytest.warns(UserWarning, match="go up to 400"):
        MAPLensing(exp, "EB", n=24, box=box, **kw)


def test_linear_mode_masked_mean_field(cmb):
    """mf="linear" with pixel noise contains the mean field of the mask at phi = 0."""
    from hiphi.iterative import FlatPixelNoise
    n, ld = 32, 200
    box = 2 * np.pi * n / 700
    mask = np.zeros((n, n))
    mask[6:26, 6:26] = 1
    noise = FlatPixelNoise(n, box, ld, ninv_T=mask * (box / n) ** 2 / (10 * hiphi.spectra.ARCMIN) ** 2, fields="T")
    mp = MAPLensing(spec=cmb, noise=noise, Lmax=ld, lmax_unl=ld + 50, mf="linear", nthreads=2)
    data, _ = mp.simulate(np.random.default_rng(1))
    res = mp.run(*data, n_iter=2, mf_sims=4)
    assert res.mf0 is not None and res.mf0_n == 4
    d = mp.data(*data)
    zero = np.zeros_like(res.phi[0])
    G, G0 = mp.evaluate(zero, d, mf0=res.mf0)[1], mp.evaluate(zero, d)[1]
    assert np.allclose(G - G0, np.where(mp.keep, res.mf0, 0), atol=1e-6 * np.abs(G).max())


def test_grid_and_options_checked(cmb):
    """Options and grids that would silently give something else than asked for."""
    exp, box = _exp(200, 20.0), np.radians(40.0)
    kw = dict(spec=cmb, Lmax=200, lmax_unl=300, nthreads=1, mf="none")
    with pytest.raises(ValueError, match="flat sky"):
        MAPLensing(exp, "T", n=64, box=box, **kw)
    with pytest.warns(UserWarning, match="go up to 300"):                  # reaches l = 279
        MAPLensing(exp, "T", sky="flat", n=64, box=box, **kw)
    with pytest.warns(UserWarning, match="ring_lmax"):
        mp = MAPLensing(exp, "T", sky="flat", n=80, box=box, ring_lmax=50, **kw)
    with pytest.warns(UserWarning, match="lmax_sim go up to 900"):
        mp.simulate(rng=1, lmax_sim=900)


def test_auto_method_consistent(cmb):
    """cg_method="auto" for deep and shallow EB: cuts along one and two directions, and a few very deep pixels."""
    n, box, ld = 64, np.radians(20.0), 300
    kw = dict(spec=cmb, Lmax=ld, lmax_unl=400, nthreads=1, mf="none")
    x = np.abs(np.arange(n) - n / 2)
    strip = np.repeat((x < 20)[None], n, 0) * 1.0
    l = np.arange(ld + 1)
    beam = np.where(l > 1, 1.0, 0.0)

    def flat(m, depth):
        w = m * (box / n) ** 2 / (depth * np.pi / 10800) ** 2
        return MAPLensing(noise=FlatPixelNoise(n, box, ld, ninv_P=w, beam_P=beam, fields="EB", nthreads=1), **kw)

    def sphere(m, depth):
        w = m * 4 * np.pi / len(m) / (depth * np.pi / 10800) ** 2
        return MAPLensing(noise=CurvedPixelNoise.healpix(16, 32, ninv_P=w, beam_P=beam[:33], fields="EB", nthreads=1),
                          spec=cmb, Lmax=32, lmax_unl=40, nthreads=1, mf="none")
    assert flat(strip, 1.0).cg_method == "dual_fcg" and flat(strip * strip.T, 1.0).cg_method == "delens"
    cut = np.ones(3072)
    cut[1000:2000] = 0
    for f, m, d in ((flat, strip * strip.T, 60.0), (sphere, cut, 60.0)):
        deep = m.copy()
        deep[np.unravel_index(np.argmax(m), m.shape)] = 1e6
        assert f(m, d).cg_method == f(deep, d).cg_method == "data"
    mp = flat(strip, 1.0)
    d, _ = mp.simulate(rng=2)
    a, b = (mp.wf.solve(None, mp.data(*d), tol=1e-8, maxiter=200, method=m) for m in ("dual_fcg", "delens"))
    assert a[3]["converged"] and b[3]["converged"]
    np.testing.assert_allclose(a[0], b[0], atol=1e-5 * np.abs(b[0]).max())
