"""The model of the lens bispectrum, and N^(3/2) with it against the published theory curves of Fabbian, Lewis & Beck."""
import numpy as np
import pytest

import qebias as qb

camb = pytest.importorskip("camb")
pytest.importorskip("scipy")

# Fig. of N^(3/2) / C^kk [%] of the cross-spectrum with the true lenses in arXiv:1906.08760, S4-like survey (1 muK-arcmin, 1' beam,
# l <= 4000), read from the vector graphics at L = 40, 100, 300, 600, 1000: LSS (Gil-Marin fit) and post-Born
LS = np.array([40, 100, 300, 600, 1000])
FLB = {"TT": ([-6.153, -4.588, -3.770, -3.426, -3.098], [3.100, 2.872, 2.804, 2.587, 2.205]),
       "EB": ([-0.047, -0.039, -0.055, -0.132, -0.278], [0.102, 0.090, 0.105, 0.193, 0.356])}


@pytest.fixture(scope="module")
def pars():
    h, kw = 0.67, dict(mnu=0.0, tau=0.0925, ns=0.96)
    p = camb.set_params(H0=100 * h, ombh2=0.05 * h ** 2, omch2=0.27 * h ** 2, As=2.12590e-9, **kw)      # sigma_8 = 0.83
    p.set_for_lmax(7000, lens_potential_accuracy=4)
    return p


@pytest.fixture(scope="module")
def model(pars):
    return qb.LensBispectrum(pars)


@pytest.fixture(scope="module")
def parts(model):
    return [model.select(p) for p in ("lss", "postborn")]


def test_symmetry_and_sum(parts, pars):
    x = np.array([100.0, 40.0]), np.array([250.0, 900.0]), np.array([300.0, 910.0])
    lss, pb = (B(*x) for B in parts)
    for B, v in zip(parts, (lss, pb)):
        assert np.allclose(B(x[2], x[0], x[1]), v, rtol=1e-12, atol=0) and np.allclose(B(x[1], x[0], x[2]), v, rtol=1e-12, atol=0)
        assert np.isclose(B(100.0, 250.0, 300.0), v[0], rtol=1e-12, atol=0)
    assert np.all(lss > 0)
    with pytest.raises(ValueError):
        qb.LensBispectrum(pars, parts="tree")
    with pytest.raises(ValueError):
        qb.LensBispectrum(pars, H0=70)


def test_terms_and_fits(model):
    x = np.array([[100.0, 1000.0], [1000.0, 30.0]]), 1000.0, np.array([1000.0, 990.0])
    for fit in ("GM", "SC", "tree", "linear"):
        t, B = model.terms(*x, fit=fit), model.select(fit=fit)
        assert t["lss"].shape == t["postborn"].shape == (3, 2, 2)
        assert np.allclose(t["lss"].sum(0), model.lss(*x, fit=fit), rtol=1e-12, atol=0)
        assert np.allclose(t["postborn"].sum(0), model.postborn(*x, fit=fit), rtol=1e-12, atol=0)
        assert (fit != "linear") == np.allclose(t["postborn"].sum(0), model.postborn(*x), rtol=1e-12, atol=0)
        assert np.allclose(B(*x), t["lss"].sum(0) + t["postborn"].sum(0), rtol=1e-12, atol=0)
        # the side that carries the second-order field follows the order of the arguments
        assert np.allclose(model.terms(x[2], x[0], x[1], fit=fit)["lss"], t["lss"][[2, 0, 1]], rtol=1e-12, atol=0)
    assert model.fit == "GM" and model.parts == ("lss", "postborn")
    # equilateral triangles at L = 1000: the fits are about 2 (SC) and 2.5 (GM) times tree level (Pratten & Lewis 2016)
    sc, gm, tree = (model.lss(1000.0, 1000.0, 1000.0, fit=f) for f in ("SC", "GM", "tree"))
    assert 1.8 < sc / tree < 2.2 and 2.25 < gm / tree < 2.75
    # and all of them agree on large scales, to the non-linear corrections
    a = [float(model.lss(10.0, 10.0, 10.0, fit=f)) for f in ("SC", "GM", "tree", "linear")]
    assert max(a) / min(a) < 1.1, a


@pytest.mark.parametrize("fit", ["SC", "GM", "tree", "linear"])
def test_perturbation_theory_limit(model, fit):
    """Equilateral triangles at low L against the Limber integral of the tree-level kernel, F2 = 5/7 + mu (k1/k2 + k2/k1) / 2 + 2 mu^2 / 7."""
    L = np.array([8.0, 8.0, 8.0])
    k = (L[0] + 0.5) / model.chi
    P = model._power(k[None], fit)[0]
    F2 = 5 / 7 - 0.5 + 0.25 * 2 / 7                        # equilateral: mu = -1/2
    want = np.sum(6 * F2 * P ** 2 * model.W ** 3 / model.chi ** 4) * model.dchi
    assert np.isclose(model.lss(*L, fit=fit), want, rtol=1e-12 if fit in ("tree", "linear") else 0.1, atol=0)


@pytest.mark.parametrize("pair", ["TT", "EB"])
def test_published_n32(parts, pars, pair):
    exp = qb.Experiment(delta_T=1.0, fwhm=1.0, lmin=2, lmax_T=4000, lmax_P=4000)
    rec = qb.Reconstruction(exp, pairs=pair, camb_pars=pars, weights="len", Lmax=1100, spec_lmax=6500)
    if "gradgrad" not in rec.spec:
        pytest.skip("needs the gradient-gradient spectra of CAMB 2.0.6")
    kk = rec.spec["kk"][LS]
    for B, want in zip(parts, FLB[pair]):
        got = 100 * np.real(rec.N32_cross(LS, B, nq=(24, 20))) / kk
        assert np.allclose(got, want, rtol=0.06, atol=0), (got, want)
