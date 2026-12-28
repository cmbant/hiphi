"""Finite-phi analytic mean field (meanfield.MeanFieldFunctional): derivative, small-phi limit, simulations, solver."""
import numpy as np
import pytest

import hiphi
from hiphi import maps, spectra
from hiphi.iterative import FlatPixelNoise, MAPLensing, MeanFieldFunctional, gaussian_beam, mc_mean_field, mf_response_curved
from hiphi.iterative.meanfield import MCMeanField, _ScatterEB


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
    a = K.lenses(cpp, 0.3 * cpp)
    rng = np.random.default_rng(1)
    f = rng.random(ld + 1)
    x, y = K.forward(C[:, 1, 1], a), K.adjoint(f, a)
    w = lambda n: 2 * np.arange(n + 1) + 1                                                            # noqa: E731
    assert np.isclose(np.sum(w(ld) * f * x), np.sum(w(lu) * y * C[:, 1, 1]), rtol=1e-11)
    a = K.lenses(cpp)
    l = np.array([50, 150, 300])
    assert np.allclose(K.forward(C[:, 1, 1], a)[l], np.asarray(cmb["len_BB"])[l], rtol=0.06)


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


def test_masked_response_bounded():
    """The mean-field response of deep polarization is negative at low L, by more than the prior.  With a mask it must not make the
    objective decrease without limit for lenses in the unobserved area; with every pixel observed it is unchanged."""
    pytest.importorskip("camb")
    cmb = spectra.camb_spectra(3000)
    ld, lu, n, box = 2000, 2500, 256, np.radians(15.0)
    x = (np.arange(n) - n / 2) * 15 / n
    r = np.hypot(*np.meshgrid(x, x, indexing="ij"))
    kw = dict(spec=cmb, Lmax=ld, lmax_unl=lu, mf="hybrid", curl=True)
    out = []
    for w in (np.ones((n, n)), (r < 5) * 1.0):
        noise = hiphi.iterative.FlatPixelNoise(n, box, ld, ninv_P=w * (box / n) ** 2 / (2 * spectra.ARCMIN) ** 2,
                                               beam_P=hiphi.iterative.gaussian_beam(2.0, ld), fields="EB")
        mp = MAPLensing(noise=noise, **kw)
        phi = np.where(mp.keep, mp.simulate(3)[1], 0)
        phi = 10 * np.where(mp.keep, np.fft.fft2(np.fft.ifft2(np.where(mp.op.t < 100, phi, 0)) * (r > 6)), 0)
        out.append((mp, mp.dot(phi, mp.prior * phi + mp._mf_analytic(phi)[1]) / mp.dot(phi, mp.prior * phi)))
    (full, _), (masked, ratio) = out
    low = full.keep & (full.op.t < 60)
    assert np.all(full.Rmf[low] < -full.prior[low]) and full._mf_mask is None
    assert ratio > 0.8
    # in the observed area the response is the same as without a mask
    phi = np.where(masked.keep, np.fft.fft2(np.fft.ifft2(np.where(masked.op.t < 300, masked.simulate(4)[1], 0)) * np.exp(-(r / 1.5) ** 2)), 0)
    a, b = masked.dot(masked._mf_analytic(phi)[1], phi), masked.dot(masked.Rmf * phi + masked._mf_finite(phi)[1], phi)
    assert np.isclose(a, b, rtol=1e-4)


@pytest.mark.medium
@pytest.mark.parametrize("curl", [False, True])
@pytest.mark.parametrize("sky", ["full", "flat"])
def test_solver_gradient(cmb, sky, curl):
    """The gradient of MAPLensing(mf="analytic") is that of its objective, with lenses strong enough that the
    finite-phi correction matters."""
    ld, lu = 60, 80
    exp = hiphi.Experiment(delta_T=1.0, fwhm=10.0, lmin=2, lmax_T=ld, lmax_P=ld)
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


@pytest.mark.medium
def test_against_simulated_mean_field(cmb):
    """Response <g_MF phi> / <phi phi> of simulated mean fields at the true phi: the phi = 0 response is far too large,
    the finite-phi one good to a few per cent."""
    ld, lu = 300, 500
    exp = hiphi.Experiment(delta_T=0.5, fwhm=1.0, lmin=2, lmax_T=ld, lmax_P=ld)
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


def test_deterministic_equivalent_random_matrix():
    """The coupled equations against (1/2) ln det of dense random matrices, for a made-up variance profile."""
    rng = np.random.default_rng(6)
    ld, lu = 13, 17
    C = np.zeros((lu + 1, 3, 3))
    C[8:, 1, 1] = np.linspace(3.0, 1.0, lu - 7)
    Ninv = np.zeros((ld + 1, 3, 3))
    Ninv[8:, 1, 1], Ninv[8:, 2, 2] = 2.0, np.linspace(5.0, 20.0, ld - 7)
    C[8:, 2, 2] = 0.03                                               # adds to the noise of B
    V = np.zeros((ld + 1, lu + 1))                                    # variance of each element of M
    V[8:, 8:] = 0.01 * (1 + rng.random((ld - 7, lu - 7)))
    wd, wu = 2 * np.arange(ld + 1) + 1, 2 * np.arange(lu + 1) + 1

    class Kernel:
        lenses = staticmethod(lambda *a: None)
        forward = staticmethod(lambda c, a: V @ (wu * c))
        adjoint = staticmethod(lambda f, a: V.T @ (wd * f))

    fun = MeanFieldFunctional(C, Ninv, 5, "EB")
    fun.K = Kernel
    fun._response = lambda *a: np.zeros(6)
    P = fun(np.zeros(6))[0]
    ie, ib = np.repeat(np.arange(lu + 1), wu), np.repeat(np.arange(ld + 1), wd)
    ie, ib = ie[ie >= 8], ib[ib >= 8]
    te = np.where(ie <= ld, 2.0, 0.0)
    c, nb = C[ie, 1, 1], 1 / (1 / Ninv[ib, 2, 2] + 0.03)
    out = []
    for _ in range(12):
        M = rng.standard_normal((len(ib), len(ie))) * np.sqrt(V[np.ix_(ib, ie)] * c * nb[:, None])
        out.append(0.5 * (np.linalg.slogdet(np.eye(len(ie)) + np.diag(c * te) + M.T @ M)[1] - np.sum(np.log1p(c * te))))
    assert np.mean(out) > 20
    assert abs(np.mean(out) - P) < 5e-3 * P


def test_modes_linear_option_and_different_priors(cmb):
    ld, lu = 40, 50
    exp = hiphi.Experiment(delta_T=1.0, fwhm=10.0, lmin=2, lmax_T=ld, lmax_P=ld)
    kw = dict(spec=cmb, Lmax=ld, lmax_unl=lu, nthreads=2)
    lin = MAPLensing(exp, "EB", mf="linear", **kw)
    assert lin._mf_fun is None and np.any(lin.Rmf)
    noise = hiphi.iterative.CurvedPixelNoise.gl(2 * ld, ld, ninv_P=np.ones(maps.GLGrid(2 * ld, ld).wpix.size), fields="EB")
    with pytest.raises(ValueError, match="isotropic"):
        MAPLensing(noise=noise, mf="analytic", **kw)
    # curl modes where the prior of phi vanishes still have a mean field, on both skies
    spec = dict(cmb)
    spec["pp"] = np.where(np.arange(len(cmb["pp"])) < 20, 0, cmb["pp"])
    for sky in (dict(), dict(sky="flat", n=32, box=2 * np.pi / 6)):
        mp = MAPLensing(exp, "EB", curl=True, cloo=np.array(cmb["pp"]) * 100, **{**kw, "spec": spec, **sky})
        extra = mp.keep_curl & ~mp.keep
        assert np.any(extra)
        om = np.where(extra, 1e-4, 0).astype(complex)
        a, b = (mp._mf_finite(0 * om, om) for _ in range(2))
        assert np.all(a[2][extra] != 0) and a[0] == b[0]


@pytest.mark.medium
def test_masked_hybrid_response(cmb):
    """mf="hybrid": the finite-phi term against simulated g_MF(phi) - g_MF(0) under a mask, for a phi confined to the
    observed area as a MAP estimate is; for uniform depth it is the term of mf="analytic"."""
    ld, lu, n, box = 400, 600, 128, np.radians(24.0)
    dx = box / n
    x = (np.arange(n) + 0.5) / n
    prof = 0.5 - 0.5 * np.cos(np.pi * np.clip(np.minimum(x - 0.12, 0.88 - x) / 0.05, 0, 1))
    beam = hiphi.iterative.gaussian_beam(1.0, ld, lmin=2)
    kw = dict(spec=cmb, Lmax=ld, lmax_unl=lu, nthreads=4)
    for mask in (np.outer(prof, prof), np.ones((n, n))):
        ninv = mask * dx ** 2 / (1.0 * spectra.ARCMIN) ** 2
        noise = hiphi.iterative.FlatPixelNoise(n, box, ld, ninv_P=ninv, beam_P=beam, fields="EB")
        mp = MAPLensing(noise=noise, mf="hybrid", **kw)
        if mask.min() == 1:
            exp = hiphi.Experiment(delta_T=1 / np.sqrt(2), fwhm=1.0, lmin=2, lmax_T=ld, lmax_P=ld)
            iso = MAPLensing(exp, "EB", sky="flat", n=n, box=box, **kw)
            assert np.allclose(mp.Rmf, iso.Rmf, rtol=1e-6)
            assert np.allclose(mp._mf_finite(phi)[1], iso._mf_finite(phi)[1], rtol=1e-6)      # noqa: F821 (from the first mask)
            break
        _, phi = mp.simulate(np.random.default_rng(8))
        # apodized window on the potential, keeping only L > 60 to limit the edge gradients
        real = np.fft.ifft2(np.where(mp.op.t > 60, phi, 0)) * mask
        phi = np.where(mp.keep, np.fft.fft2(real), 0)
        st = mp.op.deflection(phi)
        mc = MCMeanField(mp.op, mp.wf, ld, n_sims=6, seed=9)
        g = mc.evaluate(st, cg_tol=1e-4)[0] - mc.evaluate(None, cg_tol=1e-4)[0]
        y = np.where(mp.keep & (mp.op.t >= 150), phi, 0)
        model = mp.dot(mp._mf_analytic(phi)[1], y)
        ratio = mp.dot(g, y) / model
        assert mp.dot(g, y) < 0.7 * mp.dot(mp.Rmf * phi, y)
    assert abs(ratio - 1) < 0.12


@pytest.mark.medium
@pytest.mark.parametrize("curl", [False, True])
@pytest.mark.parametrize("sky", ["full", "flat"])
def test_masked_solver_gradient(cmb, sky, curl):
    """The objective that run() minimizes under a mask (with the phi = 0 mean field) contains the finite-phi term, and
    its gradient is that of the objective."""
    ld, lu = (40, 60) if sky == "flat" else (24, 36)
    beam = hiphi.iterative.gaussian_beam(10.0, ld, lmin=2)
    nv = (1.0 * spectra.ARCMIN) ** 2
    if sky == "flat":
        n, box = 40, 2 * np.pi / 6
        mask = np.where(np.arange(n) < 25, 1.0, 0.0)[:, None] * np.ones(n)
        noise = hiphi.iterative.FlatPixelNoise(n, box, ld, ninv_P=mask * (box / n) ** 2 / nv, beam_P=beam, fields="EB")
    else:
        gl = maps.GLGrid(2 * ld, ld, nthreads=1)
        mask = np.arange(gl.wpix.size) < 0.6 * gl.wpix.size
        noise = hiphi.iterative.CurvedPixelNoise.gl(2 * ld, ld, ninv_P=mask * gl.wpix / nv, beam_P=beam, fields="EB")
    spec = dict(cmb)
    spec["pp"] = 100 * np.asarray(cmb["pp"])
    mp = MAPLensing(noise=noise, spec=spec, Lmax=ld, lmax_unl=lu, epsilon=1e-11, nthreads=2, curl=curl)
    assert mp.mf == "hybrid" and mp._mf_fsky < 0.8
    rng = np.random.default_rng(3)
    data, phi = mp.simulate(rng)
    _, v = mp.simulate(rng)
    d = mp.data(*data)
    om, m0 = 0.3 * v, 1e-3 * mp.RF * v
    x = (phi, om) if curl else phi
    mf0 = (m0, m0) if curl else m0
    ev = lambda y, m=mf0: mp.evaluate(y, d, cg_tol=1e-12, cg_maxiter=3000, mf0=m)                    # noqa: E731
    G, G0 = ev(x)[1], ev(x, None)[1]
    gf = mp._mf_finite(phi, om if curl else None)[1:]
    for part in range(2 if curl else 1):
        h = 1e-3
        step = lambda s: ((phi + s * h * v * (part == 0), om + s * h * v * (part == 1)) if curl       # noqa: E731
                          else phi + s * h * v)
        g, g0 = (G[part], G0[part]) if curl else (G, G0)
        keep = mp.keep_curl if part else mp.keep
        assert np.allclose(g - g0, np.where(keep, m0, 0), atol=1e-6 * np.max(np.abs(g)))
        assert np.isclose((ev(step(1))[0] - ev(step(-1))[0]) / (2 * h), mp.dot(g, v), rtol=1e-4)
        assert abs(mp.dot(gf[part], v)) > 1e-3 * abs(mp.dot(g, v))


def test_run_deep_polarization_steps(cmb):
    """Deep polarization: the scaled initial inverse Hessian gives accepted full steps and a steadily decreasing
    objective (unscaled it is about twice too large, and steps are rejected)."""
    exp = hiphi.Experiment(delta_T=1.5 / np.sqrt(2), fwhm=1.0, lmin=2, lmax_T=500, lmax_P=500)
    n = 64
    mp = MAPLensing(exp, "EB", spec=cmb, Lmax=500, lmax_unl=800, sky="flat", n=n, box=2 * np.pi * n / 1700, nthreads=2)
    data, _ = mp.simulate(np.random.default_rng(1))
    info = mp.run(*data, n_iter=8, cg_tol=1e-5).info
    J = np.array([i["J"] for i in info[1:]])
    assert np.all(np.diff(J) < 0)
    assert all(i["step"] == 1 for i in info[2:])
    assert info[-1]["gnorm"] < 0.15 * info[1]["gnorm"]


@pytest.mark.parametrize("sky", ["full", "flat"])
def test_masked_analytic_above_lmax_dat(cmb, sky):
    """_observed_part keeps modes with lmax_dat < L <= Lmax (not truncated to lmax_dat) and matches the finite-difference
    gradient of the objective on both curved and flat skies."""
    ld, Lmax, lu = 40, 70, 60
    beam = hiphi.iterative.gaussian_beam(10.0, ld, lmin=2)
    nv = (1.0 * spectra.ARCMIN) ** 2
    if sky == "flat":
        n, box = 48, 2 * np.pi / 4.5
        mask = np.where(np.arange(n) < 30, 1.0, 0.0)[:, None] * np.ones(n)
        noise = hiphi.iterative.FlatPixelNoise(n, box, ld, ninv_P=mask * (box / n) ** 2 / nv, beam_P=beam, fields="EB")
    else:
        gl = maps.GLGrid(2 * Lmax, ld, nthreads=1)
        mask = np.arange(gl.wpix.size) < 0.6 * gl.wpix.size
        noise = hiphi.iterative.CurvedPixelNoise.gl(2 * Lmax, ld, ninv_P=mask * gl.wpix / nv, beam_P=beam, fields="EB")
    mp = MAPLensing(noise=noise, spec=cmb, Lmax=Lmax, lmax_unl=lu, epsilon=1e-11, nthreads=2)
    rng = np.random.default_rng(7)
    _, phi = mp.simulate(rng)
    _, v = mp.simulate(rng)
    hi = mp.keep & ((mp._lidx > ld) if sky == "full" else (mp.op.t > ld + 1))
    phi_hi = np.where(hi, phi, 0.0)
    J0, g0, _ = mp._mf_analytic(phi_hi)
    assert mp.dot(g0, g0) > 0.1 * mp.dot(mp.Rmf * phi_hi, mp.Rmf * phi_hi)
    # Exact adjoint and finite-difference gradient check across all L <= Lmax
    assert np.isclose(mp.dot(mp._observed_part(phi, mp.keep), v), mp.dot(phi, mp._observed_part(v, mp.keep, True)), rtol=1e-12)
    h = 1e-4
    Jp = mp._mf_analytic(phi + h * v)[0]
    Jm = mp._mf_analytic(phi - h * v)[0]
    assert np.isclose((Jp - Jm) / (2 * h), mp.dot(mp._mf_analytic(phi)[1], v), rtol=1e-5)


@pytest.mark.medium
@pytest.mark.parametrize("pixels", ["gl", "healpix", "patch"])
def test_observed_part_unresolved_lens_modes(cmb, pixels):
    """For Lmax > lmax_dat, on pixels that only resolve lmax_dat, _observed_part is that of a grid that resolves Lmax"""
    ld, Lmax, r = 100, 200, 0.35 if pixels == "patch" else 2.0
    beam, nv = hiphi.iterative.gaussian_beam(30.0, ld), spectra.ARCMIN ** 2

    def solver(fine):
        g = maps.GLGrid(4 * Lmax if fine else 2 * ld, ld, nthreads=1)
        geom, wpix = g.geom, g.wpix
        if pixels == "healpix" and not fine:
            one = hiphi.iterative.CurvedPixelNoise.healpix(64, ld, ninv_P=np.ones(12 * 64 ** 2), beam_P=beam, fields="EB")
            geom, wpix = one.geom, one.wpix
        th, _ = hiphi.iterative.operators._pixel_angles(geom)
        w = 1 / (1 + np.exp((th - r) / 0.03)) * (th < r + 0.05)                 # an edge that the data resolve
        noise = hiphi.iterative.CurvedPixelNoise(geom, ld, ninv_P=w ** 2 * wpix / nv, beam_P=beam, fields="EB", wpix=wpix)
        if pixels == "patch":
            noise = noise.at_pole((0.0, np.pi / 2))
        return MAPLensing(noise=noise, spec=cmb, Lmax=Lmax, lmax_unl=150, nthreads=2, prec="cap" if pixels == "patch" else "auto")

    mp, ref = solver(False), solver(True)
    k = mp._lidx * (mp._lidx + 1.0)
    phi = mp.simulate(1)[1]
    a, b = (k * m._observed_part(phi, m.keep) for m in (mp, ref))
    for lo in range(0, Lmax, 50):
        s = (mp._lidx > lo) & (mp._lidx <= lo + 50)
        assert np.linalg.norm((a - b)[s]) < 0.02 * np.linalg.norm(b[s])
    if pixels != "patch":
        mp._mf_mask, mp._mf_grid = np.ones_like(mp._mf_mask), None
        assert np.allclose(mp._observed_part(phi, mp.keep), phi, rtol=0, atol=2e-3 * np.abs(phi).max())


def test_observed_weight_area_and_empty_pol(cmb):
    """_observed_weight uses area weighting (wpix) on non-equal-area grids and falls back to T when ninv_P is all zeros."""
    from hiphi.iterative.solver import _observed_weight
    gl = maps.GLGrid(64, 30, nthreads=1)
    th, _ = hiphi.iterative.operators._pixel_angles(gl.geom)
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(10.0))).astype(float)
    dens = mask * (0.2 + 0.8 * np.sin(th) ** 2)
    noise_gl = hiphi.iterative.CurvedPixelNoise.gl(64, 30, ninv_P=dens * gl.wpix / (5.0 * spectra.ARCMIN) ** 2,
                                                   beam_P=hiphi.iterative.gaussian_beam(30.0, 30), fields="EB")
    w_eff = np.sum(dens * dens * gl.wpix) / np.sum(dens * gl.wpix)
    assert np.allclose(_observed_weight(noise_gl), np.sqrt(dens / w_eff), rtol=1e-12)
    # TEB with zero polarization weight must not produce NaN
    n, box, ld = 32, np.radians(15.0), 150
    wT = (np.arange(n)[:, None] < 20) * (box / n) ** 2 / (6.0 * spectra.ARCMIN) ** 2 * np.ones(n)
    noise_t = hiphi.iterative.FlatPixelNoise(n, box, ld, ninv_T=wT, ninv_P=np.zeros((n, n)),
                                             beam_T=hiphi.iterative.gaussian_beam(5.0, ld), beam_P=hiphi.iterative.gaussian_beam(5.0, ld),
                                             fields="TEB")
    M = _observed_weight(noise_t)
    assert np.all(np.isfinite(M)) and np.isclose(M.max(), 1.0) and np.any(M == 0.0)


def test_deep_in_shallow_bounded():
    """An unmasked sky with a deep patch inside a shallow background (noise.fsky == 1, _mf_fsky < 1) still masks the
    analytic mean field so low-L lenses in the shallow region stay bounded."""
    pytest.importorskip("camb")
    cmb = spectra.camb_spectra(3000)
    ld, lu, n, box = 2000, 2500, 256, np.radians(15.0)
    x = (np.arange(n) - n / 2) * 15.0 / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.hypot(X, Y)
    w_map = np.where(r < 2.5, 1.0, 0.0025)
    noise = hiphi.iterative.FlatPixelNoise(n, box, ld, ninv_P=w_map * (box / n) ** 2 / (1.0 * spectra.ARCMIN) ** 2,
                                           beam_P=hiphi.iterative.gaussian_beam(2.0, ld), fields="EB")
    mp = MAPLensing(noise=noise, sky="flat", spec=cmb, Lmax=ld, lmax_unl=lu, mf="hybrid")
    assert noise.fsky == 1.0 and mp._mf_fsky < 0.2 and mp._mf_mask is not None
    low = mp.keep & (mp.op.t < 60)
    env = np.exp(-((X - 5.0) ** 2 + (Y - 5.0) ** 2) / (2 * 1.5 ** 2))
    phi = np.where(low, np.fft.fft2(env) * (box / n) ** 2, 0.0)
    phi *= 1e-6 / np.sqrt(mp.dot(phi, mp.prior * phi))
    _, g_mf, _ = mp._mf_analytic(phi)
    assert mp.dot(phi, mp.prior * phi + g_mf) > 0.8 * mp.dot(phi, mp.prior * phi)


def test_line_search_after_mean_field_error(cmb, monkeypatch):
    """A step to lenses where the finite-phi mean field does not converge is shortened without running the Wiener
    filter on the rejected step, and does not end the run."""
    from hiphi.iterative.meanfield import MeanFieldError
    exp = hiphi.Experiment(delta_T=1.0, fwhm=10.0, lmin=2, lmax_T=60, lmax_P=60)
    mp = MAPLensing(exp, "EB", spec=cmb, Lmax=60, lmax_unl=80, nthreads=2, sky="flat", n=48, box=2 * np.pi / 6)
    data, _ = mp.simulate(3)
    f, calls = mp._mf_finite, []
    solve, solves = mp.wf.solve, []

    def finite(*a):
        calls.append(1)
        if len(calls) == 3:                                  # the first step after phi = 0 and the starting point
            raise MeanFieldError("test")
        return f(*a)

    def count_solve(*a, **kw):
        solves.append(len(calls))
        return solve(*a, **kw)

    monkeypatch.setattr(mp, "_mf_finite", finite)
    monkeypatch.setattr(mp.wf, "solve", count_solve)
    res = mp.run(e=data[1], b=data[2], n_iter=2)
    assert len(calls) > 3 and [i["step"] for i in res.info][2] == 0.5
    assert 3 not in solves


def test_teb_unmasked_pol_and_curved_cap_mf_grid(cmb):
    """With uniform full-sky P (part=False, _mf_mask=None) and masked T, mf='hybrid' uses Ninv_full consistently with
    mf='linear'; and CurvedPixelNoise with cap=True uses CapGrid in _mf_weight_grid for Lmax > lmax_dat."""
    n, box, ld, lu = 48, np.radians(10.0), 180, 220
    maskT = (np.arange(n)[:, None] < int(0.3 * n)) * np.ones(n)
    noise_t = hiphi.iterative.FlatPixelNoise(
        n, box, ld,
        ninv_T=maskT * (box / n) ** 2 / (20.0 * spectra.ARCMIN) ** 2,
        ninv_P=np.ones((n, n)) * (box / n) ** 2 / (40.0 * spectra.ARCMIN) ** 2,
        beam_T=hiphi.iterative.gaussian_beam(10.0, ld), beam_P=hiphi.iterative.gaussian_beam(10.0, ld),
        fields="TEB", nthreads=2,
    )
    mp_h = MAPLensing(noise=noise_t, spec=cmb, Lmax=ld, lmax_unl=lu, mf="hybrid", nthreads=2)
    mp_l = MAPLensing(noise=noise_t, spec=cmb, Lmax=ld, lmax_unl=lu, mf="linear", nthreads=2)
    assert mp_h._mf_mask is None and np.allclose(mp_h.Rmf, mp_l.Rmf, rtol=1e-12)

    # CurvedPixelNoise with cap=True and Lmax > lmax_dat uses CapGrid (not full-sky GLGrid)
    ld_c, Lmax_c = 100, 200
    beam_c = hiphi.iterative.gaussian_beam(30.0, ld_c)
    one = hiphi.iterative.CurvedPixelNoise.healpix(64, ld_c, ninv_P=np.ones(12 * 64 ** 2), beam_P=beam_c, fields="EB")
    th, _ = hiphi.iterative.operators._pixel_angles(one.geom)
    w = (th < 0.25).astype(float)
    noise_c = hiphi.iterative.CurvedPixelNoise.healpix(64, ld_c, ninv_P=w * one.wpix / spectra.ARCMIN ** 2,
                                                       beam_P=beam_c, fields="EB", nthreads=2)
    mp_cap = MAPLensing(noise=noise_c, spec=cmb, Lmax=Lmax_c, lmax_unl=150, cap=True, nthreads=2)
    mp_full = MAPLensing(noise=noise_c, spec=cmb, Lmax=Lmax_c, lmax_unl=150, cap=False, nthreads=2)
    _, w_cap = mp_cap._mf_weight_grid()
    _, w_full = mp_full._mf_weight_grid()
    assert len(w_cap) < 0.15 * len(w_full)
    phi_c = mp_cap.simulate(1)[1]
    k = mp_cap._lidx * (mp_cap._lidx + 1.0)
    a, b = k * mp_cap._observed_part(phi_c, mp_cap.keep), k * mp_full._observed_part(phi_c, mp_full.keep)
    assert np.linalg.norm(a - b) < 1e-3 * np.linalg.norm(b)


@pytest.mark.parametrize("fields", ["T", "EB"])
def test_linear_response_from_noise(cmb, fields):
    """R^MF is the response of the quadratic estimator to lensing of a CMB with the spectrum of the noise, very large above lmax
    with the sums over all unlensed multipoles (as in Legrand & Carron 2504.20919 and lenspyx)."""
    from hiphi import estimators
    from hiphi.fullsky.biases import FullSkyBiases
    ld, lu, Lmax = 300, 500, 200
    C, _, _ = _model(cmb, ld, lu, 5.0)
    i = [0] if fields == "T" else [1, 2]
    C[:, [j for j in range(3) if j not in i]] = 0
    C[:, 0, 1] = C[:, 1, 0] = 0
    N, F, Fd = np.zeros((lu + 1, 3, 3)), np.zeros((lu + 1, 3, 3)), np.zeros((ld + 1, 3, 3))
    for j in i:
        N[2:, j, j] = (5.0 * spectra.ARCMIN) ** 2
        Fd[2:, j, j] = 1 / (C + N)[2:ld + 1, j, j]
        N[ld + 1:, j, j] *= 1e12
        F[2:, j, j] = 1 / (C + N)[2:, j, j]
    est = estimators.lensing(lu, C, F, fields, Lmax=Lmax, **({} if fields == "T" else dict(pairs=("EE", "BB", "EB"))))
    R = FullSkyBiases(est, est, C + N, N, Lmax).response().real
    np.testing.assert_allclose(R[2:], mf_response_curved(C, Fd, Lmax, fields)[0][2:], rtol=1e-5)


@pytest.mark.medium
@pytest.mark.parametrize("fields,noise", [("T", 2.0), ("EB", 5.0)])
def test_response_without_mean_field(fields, noise):
    """expected_response includes the missing mean field of mf="none": ratio to the default, on the same simulations."""
    pytest.importorskip("camb")
    exp = hiphi.Experiment(delta_T=noise, fwhm=1.0, lmin=30, lmax_T=2000, lmax_P=2000)
    kw = dict(spec=spectra.camb_spectra(5000), sky="flat", n=144, box=np.radians(10.0))
    a, b = (MAPLensing(exp, fields, mf=mf, **kw) for mf in ("analytic", "none"))
    edges = np.array([30, 100, 200, 400, 800])
    data, phi = a.simulate(rng=0)
    phi = np.where(a.keep, phi, 0)
    p = [mp.band_power(mp.run(*data, grad_tol=2e-3).phi[-1], phi, edges)[1] for mp in (a, b)]
    want = b.expected_response() / np.where(a.expected_response() > 0, a.expected_response(), 1)
    assert (want[50] > 1.04) if fields == "T" else (want[50] < 0.9)            # (either sign, from the cut at lmax)
    np.testing.assert_allclose(p[1] / p[0], [want[lo:hi].mean() for lo, hi in zip(edges, edges[1:])], atol=0.03)


@pytest.mark.medium
def test_response_without_mean_field_warns():
    """Deep polarization at low lmax: the first-order response of mf="none" is not good enough."""
    pytest.importorskip("camb")
    exp = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=1000, lmax_P=1000)
    mp = MAPLensing(exp, "EB", mf="none", spec=spectra.camb_spectra(5000), sky="flat", n=144, box=np.radians(15.0))
    with pytest.warns(UserWarning, match="without the mean field"):
        assert np.all(np.isfinite(mp.expected_response()))


@pytest.mark.parametrize("fields,noise,cg_method", [("T", 5, "auto"), ("EB", 3, "auto"), ("EB", 20, "whitened")])
def test_tolerance_of_mean_field_simulations(cmb, fields, noise, cg_method):
    """The looser tolerance of the phi = 0 mean-field simulations changes them by much less than their Monte Carlo noise,
    and the filter of the solver is used with its own method when none is given."""
    n, box, ld = 72, np.radians(12.0), 800
    x = np.abs((np.arange(n) + 0.5) / n - 0.5)
    w = np.clip((0.4 - np.maximum.outer(x, x)) / 0.1, 0, 1) * (box / n / (noise * spectra.ARCMIN)) ** 2
    kw = dict(ninv_T=w, beam_T=gaussian_beam(1.0, ld)) if fields == "T" else dict(
        ninv_P=w / 2, beam_P=gaussian_beam(1.0, ld))
    mp = MAPLensing(noise=FlatPixelNoise(n, box, ld, fields=fields, nthreads=1, **kw), spec=cmb, sky="flat", n=n, box=box,
                    Lmax=ld, lmax_unl=1000, cg_method=cg_method, nthreads=1)
    rng = np.random.default_rng(1)
    data, _ = mp.simulate(rng)
    d = dict(t=data[0]) if fields == "T" else dict(q=data[1], u=data[2])
    a, b, c = (mp.run(**d, n_iter=1, mf_sims=6, mf_cg_tol=tol) for tol in (None, 1e-8, 1e-6))
    size = lambda g: np.sqrt(np.sum((np.abs(g) ** 2 * mp.H0inv)[mp.keep]))  # noqa: E731
    scatter = size(b.mf0_split[0] - b.mf0_split[1]) / 2
    for name in ("mf0", "mf_qe"):
        ga, gb, gc = (getattr(r, name) for r in (a, b, c))
        assert 3 * size(gc - gb) < size(ga - gb) < 0.05 * scatter
    for wf, method, ref in ((mp.wf, mp.cg_method, b.mf0), (mp.wf_qe, mp._qe_method, b.mf_qe)):
        assert wf.default_method == method
        g, info = mc_mean_field(mp.op, wf, None, ld, n_sims=6, seed=0 if wf is mp.wf else 1000003, cg_tol=1e-8)
        assert info["cg_bad"] == 0
        assert size(np.where(mp.keep, g - ref, 0)) < 1e-4 * scatter


def test_low_l_cut_of_pixel_noise(cmb):
    """A beam that is zero below an lmin above the coarse grids of the preconditioner, on a large box."""
    n, box, ld = 96, np.radians(30.0), 500
    x = np.abs((np.arange(n) + 0.5) / n - 0.5)
    w = np.clip((0.4 - np.maximum.outer(x, x)) / 0.1, 0, 1) * (box / n / (5 * spectra.ARCMIN)) ** 2
    beam = gaussian_beam(1.4, ld) * (np.arange(ld + 1) >= 200)
    noise = FlatPixelNoise(n, box, ld, fields="T", ninv_T=w, beam_T=beam, nthreads=1)
    mp = MAPLensing(noise=noise, spec=cmb, sky="flat", Lmax=ld, lmax_unl=560, nthreads=1)
    data, _ = mp.simulate(np.random.default_rng(1))
    xwf, _, _, info = mp.wf.solve(None, mp.data(t=data[0]), tol=1e-6)
    assert info["converged"] and np.all(np.isfinite(xwf)) and np.any(xwf)
