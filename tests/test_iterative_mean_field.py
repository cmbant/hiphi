"""Finite-phi analytic mean field (meanfield.MeanFieldFunctional): derivative, small-phi limit, simulations, solver."""
import numpy as np
import pytest

import qebias as qb
from qebias import maps, spectra
from qebias.iterative import MAPLensing, MeanFieldFunctional, mf_response_curved
from qebias.iterative.meanfield import MCMeanField, _ScatterEB


@pytest.fixture(scope="module")
def cmb():
    pytest.importorskip("camb")
    return spectra.camb_spectra(1500)


def _model(cmb, ld, lu, noise):
    C = spectra.teb_matrix(lu, cmb["unl_TT"][:lu + 1], cmb["unl_EE"][:lu + 1], np.zeros(lu + 1), cmb["unl_TE"][:lu + 1])
    Ninv = np.zeros((ld + 1, 3, 3))
    for i in range(3):
        Ninv[2:, i, i] = 1 / (noise * spectra.ARCMIN) ** 2
    cpp = np.array(cmb["pp"][:ld + 1])
    cpp[0] = 0
    return C, Ninv, cpp


def test_scatter_kernel(cmb):
    """E -> B scattering: exact adjoint, and the lensing B modes of CAMB to first order."""
    ld, lu = 300, 1480
    C, _, cpp = _model(cmb, ld, lu, 1.0)
    cpp = np.array(cmb["pp"][:lu + 1])
    K = _ScatterEB(ld, lu, lu)
    K.set_lenses(cpp, 0.3 * cpp)
    rng = np.random.default_rng(1)
    f = rng.random(ld + 1)
    x, y = K.forward(C[:, 1, 1]), K.adjoint(f)
    w = lambda n: 2 * np.arange(n + 1) + 1                                                            # noqa: E731
    assert np.isclose(np.sum(w(ld) * f * x), np.sum(w(lu) * y * C[:, 1, 1]), rtol=1e-11)
    K.set_lenses(cpp)
    l = np.array([50, 150, 300])
    assert np.allclose(K.forward(C[:, 1, 1])[l], np.asarray(cmb["len_BB"])[l], rtol=0.06)


@pytest.mark.parametrize("fields", ["EB", "TEB"])
def test_functional_derivative_and_limit(cmb, fields):
    ld, lu = 150, 200
    C, Ninv, cpp = _model(cmb, ld, lu, 0.5)
    cpp = 10 * cpp
    fun = MeanFieldFunctional(C, Ninv, ld, fields)
    w = np.arange(ld + 1) + 0.5
    v = cpp * np.random.default_rng(2).random(ld + 1)
    P, dR, dRc = fun(cpp, 0.1 * cpp)
    e = 1e-2
    for k, R in enumerate((dR, dRc)):
        a = [fun(cpp + s * e * v * (k == 0), 0.1 * cpp + s * e * v * (k == 1))[0] for s in (1, -1)]
        assert np.isclose((a[0] - a[1]) / (2 * e), np.sum(w * R * v), rtol=1e-4)
    P, dR, _ = fun(1e-6 * cpp)
    F = Ninv @ np.linalg.inv(np.eye(3) + C[:ld + 1] @ Ninv)
    assert np.max(np.abs(dR[2:] / mf_response_curved(C, F, ld, fields)[0][2:])) < 1e-2


def test_inactive_without_eb(cmb):
    C, Ninv, cpp = _model(cmb, 60, 80, 1.0)
    fun = MeanFieldFunctional(C, Ninv, 60, "T")
    P, dR, dRc = fun(cpp, cpp)
    assert not fun.active and P == 0 and not np.any(dR) and not np.any(dRc)


@pytest.mark.parametrize("curl", [False, True])
@pytest.mark.parametrize("sky", ["full", "flat"])
def test_solver_gradient(cmb, sky, curl):
    """The gradient of MAPLensing(mf="analytic") is that of its objective, with lenses strong enough that the
    finite-phi correction matters."""
    ld, lu = 60, 80
    exp = qb.Experiment(delta_T=1.0, fwhm=10.0, lmin=2, lmax_T=ld, lmax_P=ld)
    spec = dict(cmb)
    spec["pp"] = 100 * np.asarray(cmb["pp"])
    kw = dict(sky="flat", n=48, box=2 * np.pi / 6) if sky == "flat" else {}
    mp = MAPLensing(exp, "EB", spec=spec, Lmax=ld, lmax_unl=lu, epsilon=1e-11, nthreads=2, curl=curl, **kw)
    assert mp.mf == "analytic" and mp._mf_fun is not None
    rng = np.random.default_rng(3)
    data, phi = mp.simulate(rng)
    _, v = mp.simulate(rng)
    d = mp.data(*data)
    ev = lambda p, o: mp.evaluate((p, o) if curl else p, d, cg_tol=1e-12, cg_maxiter=1000)          # noqa: E731
    zero = np.zeros_like(phi)
    for part in range(2 if curl else 1):
        dp, do = (v, zero) if part == 0 else (zero, v)
        h, om = 1e-3, 0.3 * v
        g = ev(phi, om)[1]
        g = g[part] if curl else g
        Jp, Jm = (ev(phi + s * h * dp, om + s * h * do)[0] for s in (1, -1))
        assert np.isclose((Jp - Jm) / (2 * h), mp.dot(g, v), rtol=1e-4)
        P, gf, gfc = mp._mf_finite(phi, om if curl else None)
        assert abs(mp.dot(gfc if part else gf, v)) > 1e-3 * abs(mp.dot(g, v))                          # it matters


def test_against_simulated_mean_field(cmb):
    """Response <g_MF phi> / <phi phi> of simulated mean fields at the true phi: the phi = 0 response is far too large,
    the finite-phi one good to a few per cent."""
    ld, lu = 300, 500
    exp = qb.Experiment(delta_T=0.5, fwhm=1.0, lmin=2, lmax_T=ld, lmax_P=ld)
    mp = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, nthreads=4)
    _, phi = mp.simulate(np.random.default_rng(4))
    phi = np.where(mp.keep, phi, 0)
    g = MCMeanField(mp.op, mp.wf, ld, n_sims=4, seed=5).evaluate(mp.op.deflection(phi), cg_tol=1e-5,
                                                                 cg_method="delens")[0]
    x = np.where(mp._lidx >= 100, phi, 0)
    linear = mp.dot(mp.Rmf * phi, x)
    full = linear + mp.dot(mp._mf_finite(phi)[1], x)
    sim = mp.dot(g, x)
    assert sim < 0.6 * linear
    assert np.isclose(sim, full, rtol=0.06)
    assert maps.alm_power(phi).size == ld + 1
