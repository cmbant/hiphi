"""Iterative MAP lensing solver: objective/gradient consistency and a small flat-sky run."""
import numpy as np
import pytest

import qebias as qb
from qebias import maps
from qebias.flatsky import maps as fm
from qebias.iterative.solver import MAPLensing


def _exp(ld, delta=1.0):
    return qb.Experiment(delta_T=delta, fwhm=1.0, lmin=30, lmax_T=ld, lmax_P=ld)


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
    qb.set_nthreads(2)
    Cu = qb.spectra.matrices(cmb, 3000, response="unl")[1]
    T, E, B = fm.gaussian_teb(Cu, n, box, rng=rng)
    Cp = np.zeros((3001, 3, 3))
    Cp[:, 0, 0] = np.asarray(cmb["pp"])[:3001]
    phi = fm.gaussian_teb(Cp, n, box, rng=rng)[0]
    from qebias.iterative import FlatLensingOp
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


@pytest.mark.parametrize("sky", ["flat", "full"])
def test_wiener_methods_agree(cmb, sky):
    """Data-space, delensing-preconditioned and whitened Wiener filters give the same solution with
    lmax_unl > lmax_dat and high S/N."""
    rng = np.random.default_rng(5)
    if sky == "flat":
        ld, lu, n, box = 1500, 1800, 64, np.radians(4.0)
        mp = MAPLensing(_exp(ld, 5.0), "TEB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box, nthreads=2)
        d = mp.data(*fm.gaussian_teb(qb.spectra.matrices(cmb, ld)[0], n, box, rng=rng))
        Cp = np.zeros((ld + 1, 3, 3))
        Cp[:, 0, 0] = np.asarray(cmb["pp"])[:ld + 1]
        phi = np.where(mp.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0)
    else:
        ld, lu = 60, 90
        mp = MAPLensing(_exp(ld, 300.0), "TEB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="full", nthreads=2)
        d = mp.data(*maps.gaussian_alm(qb.spectra.matrices(cmb, ld)[0], rng=rng))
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
    exp = qb.Experiment(delta_T=5.0, fwhm=1.0, lmin=10, lmax_T=100, lmax_P=100)
    mp = MAPLensing(exp, "T", spec=cmb, Lmax=100, lmax_unl=120, sky="flat", n=n, box=box, nthreads=2)
    assert np.isclose(mp.prior[1, 0], 1.0 / cmb["pp"][2], rtol=1e-12)
    top = (mp.op.t > 100.0) & (mp.op.t < 100.5) & ~mp.op.nyq
    assert np.any(top) and np.all(mp.keep[top])
    W = np.zeros(101)
    W[2:] = 0.5
    from qebias.iterative.solver import MAPResult
    res_mock = MAPResult(phi=[np.ones((n, n), complex) * mp.keep], xwf=None, xbar=None, solver=mp)
    norm_phi = res_mock.normalized(W)
    assert np.isclose(norm_phi[1, 0], 2.0) and np.allclose(norm_phi[top], 2.0)
    norm_kap = res_mock.normalized(W, norm="kappa")
    assert np.isclose(norm_kap[1, 0], 2.0 * mp.op.t[1, 0] * (mp.op.t[1, 0] + 1) / 2)

    # 2. Minimal spec without grad_* works with init='qe', and already-converged QE / zero data emit no warning
    spec_min = {k: v for k, v in cmb.items() if not k.startswith("grad") and not k.startswith("perp")}
    exp_s = qb.Experiment(delta_T=5.0, fwhm=1.0, lmin=10, lmax_T=40, lmax_P=40)
    mp_s = MAPLensing(exp_s, "EB", spec=spec_min, Lmax=40, lmax_unl=50, sky="full", nthreads=1)
    t, e, b = maps.gaussian_alm(qb.spectra.matrices(cmb, 40)[0], rng=7)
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
    NT = qb.spectra.white_noise(1.0, 1.0, 500)
    NT[500] = np.inf
    exp_inf = qb.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=500, lmax_P=500, N_T=NT)
    mp_inf = MAPLensing(exp_inf, "T", spec=cmb, Lmax=500, lmax_unl=600, sky="flat", n=32, box=np.radians(6.0), nthreads=2)
    assert mp_inf.cg_method == "data"
