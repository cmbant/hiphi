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


@pytest.mark.parametrize("fields,method", [("T", "whitened"), ("EB", "whitened"), ("T", "data"), ("TEB", "data")])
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
    """Data-space and whitened Wiener filters give the same solution with lmax_unl > lmax_dat and high S/N."""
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
    assert mp.cg_method == "data"
    st = mp.op.deflection(phi)
    a = mp.wf.solve(st, d, tol=1e-9, maxiter=3000, method="data")
    b = mp.wf.solve(st, d, tol=1e-9, maxiter=3000, method="whitened")
    assert a[3]["converged"] and b[3]["converged"]
    for x, y in zip(a[:2], b[:2]):
        assert np.abs(x - y).max() < 1e-5 * np.abs(y).max()
