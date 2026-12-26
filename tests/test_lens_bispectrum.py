"""The model of the lens bispectrum, and N^(3/2) with it against the published theory curves of Fabbian, Lewis & Beck."""
import numpy as np
import pytest

import hiphi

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
    return hiphi.LensBispectrum(pars)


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
        hiphi.LensBispectrum(pars, parts="tree")
    with pytest.raises(ValueError):
        hiphi.LensBispectrum(pars, H0=70)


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


def test_edge_cases_and_continuity(model, pars):
    """Zero multipoles, invalid arguments, high-z linear GM limit, and smooth continuation across kmax."""
    # L <= 0 returns 0 without warnings or NaNs
    for fn in (model, model.lss, model.postborn):
        v = fn(np.array([0.0, 100.0]), np.array([100.0, 100.0]), np.array([100.0, 100.0]))
        assert v[0] == 0.0 and np.isfinite(v[1]) and v[1] != 0.0
    t0 = model.terms(0.0, 100.0, 100.0)
    assert np.all(t0["lss"] == 0.0) and np.all(t0["postborn"] == 0.0)
    # High-z linear slices must return tree-level (a, b, c) = (1, 1, 1) for GM rather than diverging
    if np.any(model._lin_z):
        k = (np.array([500.0, 5000.0])[:, None] + 0.5) / model.chi
        for f in model._abc(k, "GM"):
            assert np.all(f[:, model._lin_z] == 1.0)
    # P(k) continues smoothly above kmax: no steps as L crosses kmax chi
    B, x = hiphi.LensBispectrum(pars, kmax=5.0), (10.0, np.linspace(800.0, 2600.0, 37), np.linspace(800.0, 2600.0, 37))
    for part in ("lss", "postborn"):
        v = getattr(B, part)(*x)
        assert np.max(np.abs(np.diff(np.log(np.abs(v)), 2))) < 0.006 and np.allclose(v, getattr(model, part)(*x), rtol=0.01, atol=0)
    for bad in (dict(nchi=0), dict(kmax=0.0)):
        with pytest.raises(ValueError):
            hiphi.LensBispectrum(pars, **bad)


def test_postborn_full_sky(model):
    """The post-Born couplings at low L against the integrals over the sphere of grad^a Y_i (grad_a grad_b Y_j) grad^b Y_m."""
    x, w = np.polynomial.legendre.leggauss(30)

    def Y(L):                                              # m = 0: the function and its first two derivatives in theta
        P = np.polynomial.Legendre.basis(L)
        return P(x), -np.sqrt(1 - x ** 2) * P.deriv()(x), (1 - x ** 2) * P.deriv(2)(x) - x * P.deriv()(x)

    for Ls in ((3, 4, 5), (2, 7, 7)):
        y, sq = [Y(L) for L in Ls], [L * (L + 1) for L in Ls]
        P, _, C = zip(*(model._leg_data(np.array([float(L)]), "GM", False, True) for L in Ls))
        M = lambda j, m: (P[j] * C[m])[0] @ (model.W ** 2 / model.chi ** 2 * model.dchi)                     # noqa: E731
        c = lambda i, j, m: np.sum(w * y[i][1] * y[j][2] * y[m][1]) / np.sum(w * y[i][0] * y[j][0] * y[m][0])  # noqa: E731
        want = [2 / (sq[j] * sq[m]) * (c(i, j, m) * M(j, m) + c(i, m, j) * M(m, j)) for i, j, m in ((0, 1, 2), (1, 2, 0), (2, 0, 1))]
        assert np.allclose(model.terms(*map(float, Ls))["postborn"], want, rtol=1e-10, atol=0)


@pytest.mark.parametrize("pair", ["TT", "EB"])
def test_published_n32(parts, pars, pair):
    exp = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=2, lmax_T=4000, lmax_P=4000)
    rec = hiphi.Reconstruction(exp, pairs=pair, camb_pars=pars, weights="len", Lmax=1100, spec_lmax=6500)
    if "gradgrad" not in rec.spec:
        pytest.skip("needs the gradient-gradient spectra of CAMB 2.0.6")
    kk = rec.spec["kk"][LS]
    for B, want in zip(parts, FLB[pair]):
        got = 100 * np.real(rec.N32_cross(LS, B, nq=(24, 20))) / kk
        assert np.allclose(got, want, rtol=0.06, atol=0), (got, want)


@pytest.fixture
def counted(model, monkeypatch):
    """The model without tables, and the number of triangles of each call of it."""
    B, n, call = model.select(), [], hiphi.LensBispectrum.__call__
    B._tables = {}
    monkeypatch.setattr(hiphi.LensBispectrum, "__call__", lambda self, *L: (n.append(np.size(L[0])), call(self, *L))[1])
    return B, n


TABLE = 48 * 40 * 17                                       # triangles of a table


def test_n32_tabulates_by_default(counted, cmb):
    """N32 interpolates a LensBispectrum from a table unless tabulate=False, and other functions only on request."""
    exp = hiphi.Experiment(delta_T=2.0, fwhm=1.4, lmin=10, lmax_T=200, lmax_P=200)
    rec = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=220)
    (B, n), Ls, kw = counted, [60, 140], dict(dl=20.0, nq=(8, 8), nq_mean=(16, 12), qmax=600.0)
    default = rec.N32(Ls, B, **kw)
    assert n == [TABLE]                                  # one evaluation, of the table, which is kept
    assert np.allclose(default, rec.N32(Ls, B, tabulate=True, **kw), rtol=1e-10, atol=0)
    assert np.allclose(default, rec.cross(rec).N32(Ls, B, **kw), rtol=1e-10, atol=0)
    assert n == [TABLE]
    lss, pb = (rec.N32(Ls, B.select(p), **kw) for p in ("lss", "postborn"))          # not from the table of the sum
    assert n == [TABLE] * 3 and np.allclose(lss + pb, default, rtol=1e-3)
    n.clear()
    direct = rec.N32(Ls, B, tabulate=False, **kw)
    assert np.allclose(rec.N32(Ls, lambda *L: B(*L), **kw), direct, rtol=1e-10, atol=0)
    assert len(n) > 2 and TABLE not in n
    assert np.allclose(default, direct, rtol=2e-3)


def test_kept_tables(counted):
    """Tables are kept for each range, normalization, part and fit, but not for a subclass."""
    from hiphi.flatsky.n32 import tabulated
    B, n = counted
    a = tabulated(B, "kappa", [60], 2.0, 600.0)
    assert tabulated(B, "kappa", [100], 2.0, 600.0) is a and tabulated(B.select(), "kappa", [60], 2.0, 600.0) is a
    others = [tabulated(B, "kappa", [60], 2.0, 700.0), tabulated(B, "kappa", [60], 20.0, 600.0), tabulated(B, "phi", [60], 2.0, 600.0),
              tabulated(B.select("lss"), "kappa", [60], 2.0, 600.0), tabulated(B.select(fit="SC"), "kappa", [60], 2.0, 600.0)]
    assert n == [TABLE] * 6 and len({id(t) for t in [a, *others]}) == 6

    class Scaled(hiphi.LensBispectrum):
        def __call__(self, *L):
            return self.amp * super().__call__(*L)

    S, x = B.select(), np.array([200.0])
    S.__class__ = Scaled
    for S.amp in (1.0, 2.0):
        assert np.allclose(tabulated(S, "kappa", [60], 2.0, 600.0)(x, x, x), S(x, x, x), rtol=1e-3)


def test_terms_tabulate(counted):
    """rings and terms interpolate a LensBispectrum from the same table, and terms without rings evaluates it directly."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    rec = hiphi.Reconstruction(exp, "T", spec_lmax=1000)
    k, L, (B, n) = rec.bispectrum(nr=96, nphi=64), (150, 100, 200), counted
    kw = dict(nq=(24, 16), nq_T1=(16, 16), qmax=600)
    r, _ = k.rings(*L, rec.clpp, B, n=2 ** 10, qmax=600)
    assert n == [TABLE]
    o = k.terms(*L, rec.clpp, bispectrum=B, n_rings=2 ** 10, **kw)
    assert n == [TABLE, 1] and np.isclose(o["T32"], r[1], rtol=1e-10, atol=0)      # 1: the signal
    d = k.terms(*L, rec.clpp, bispectrum=lambda *x: B(*x), n_rings=2 ** 10, **kw)
    assert d.keys() == o.keys() and all(np.isclose(o[a], d[a], rtol=1e-2) for a in o)
    n.clear()
    q = k.terms(*L, rec.clpp, bispectrum=B, n_rings=0, **kw)
    assert np.isclose(q["P32"], d["P32"], rtol=1e-10, atol=0) and TABLE not in n
    # the bispectrum is in the normalization bnorm, whatever that of the result
    for norm in ("phi", "deflection"):
        scale = np.prod([hiphi.field_norm(x, norm, "lens") / hiphi.field_norm(x, "kappa", "lens") for x in L])
        o_n = k.terms(*L, rec.clpp, bispectrum=B, norm=norm, n_rings=2 ** 10, **kw)
        for key in ("signal", "M", "P1", "T0", "T1", "P2", "P32", "T2", "T32", "raw", "rd"):
            assert np.isclose(o_n[key], o[key] * scale, rtol=1e-10, atol=0)
        r_n, _ = k.rings(*L, rec.clpp, B, norm=norm, n=2 ** 10, qmax=600)
        assert np.allclose(r_n, r * scale, rtol=1e-10, atol=0)
        f = lambda x: hiphi.field_norm(x, norm, "lens") / hiphi.field_norm(x, "kappa", "lens")          # noqa: E731, B023
        c = k.terms(*L, rec.clpp, bispectrum=lambda *x: B(*x) * f(x[0]) * f(x[1]) * f(x[2]), norm=norm, bnorm=norm, n_rings=0, **kw)
        assert np.allclose([c["signal"], c["P32"]], [q["signal"] * scale, q["P32"] * scale], rtol=1e-10, atol=0)
        # tracers are as given
        kk = np.asarray(rec.spec["kk"])
        ell = np.arange(1.0, len(kk))
        ka = np.r_[0, kk[1:] * f(ell)]
        for m in (1, 2):
            t0 = k.terms(*L, rec.clpp, tracers=[kk] * m, bispectrum=B, **kw)
            t1 = k.terms(*L, rec.clpp, tracers=[ka] * m, bispectrum=B, norm=norm, **kw)
            for key in t0:
                assert np.isclose(t1[key], t0[key] * np.prod([f(x) for x in L[:3 - m]]), rtol=1e-10, atol=0), (key, m)


@pytest.mark.parametrize("omk", [-0.05, 0.05])
def test_curved_universe(omk):
    """C^kappakappa of the model with spatial curvature against CAMB."""
    p = camb.set_params(H0=67.0, ombh2=0.022, omch2=0.12, mnu=0.0, omk=omk, As=2.1e-9, ns=0.965)
    p.set_for_lmax(3000, lens_potential_accuracy=2)
    L = np.array([200, 500, 1000])
    pp = camb.get_results(p).get_lens_potential_cls(2000, raw_cl=True)[:, 0]
    m = hiphi.LensBispectrum(p)
    kk = m._power((L[:, None] + 0.5) / m.r, "GM") @ (m.W ** 2 / m.r ** 2 * m.dchi)
    assert np.allclose(kk, (L * (L + 1.0)) ** 2 / 4 * pp[L], rtol=0.02)
