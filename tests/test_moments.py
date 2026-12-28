"""Spherical shear and dilation estimators (moments.moment)."""
import numpy as np
import pytest

import hiphi
import test_dense as td
from hiphi import estimators as E
from hiphi import maps


def direct(L, lo, hi, m, v, C, Ctot):
    """By sums over l1 and l2, with the 3j symbols from integrals of Legendre polynomials: S = l1 + l2 for each pair, and for the
    weights P_m / (v v) (c = 1) the terms of the lensing response, of the response to point sources and of the variance; and
    those of the information of the usual estimator."""
    x, w = np.polynomial.legendre.leggauss((L + 2 * hi) // 2 + 1)
    P = np.polynomial.legendre.legvander(x, max(L, hi))
    l = np.arange(lo, hi + 1)
    l1, l2 = np.meshgrid(l, l, indexing="ij")
    w3 = np.einsum("i,ij,ik->jk", w * P[:, L] / 2, P[:, l], P[:, l])                 # (L l1 l2; 0 0 0)^2
    w3 = np.where((np.abs(l1 - l2) <= L) & (l1 + l2 >= L) & ((l1 + l2 + L) % 2 == 0), w3, 0)
    G2 = w3 * (2 * l1 + 1) * (2 * l2 + 1) / (4 * np.pi)
    a, a1, a2 = L * (L + 1), l1 * (l1 + 1), l2 * (l2 + 1)
    f = (a + a1 - a2) / 2 * C[l1] + (a + a2 - a1) / 2 * C[l2]
    q = (2 * (l2 - l1) ** 2 - a if m == 2 else 1.0) / (v[l1] * v[l2])
    CC = Ctot[l1] * Ctot[l2]
    return l1 + l2, G2 * q * f / 2, G2 * q / 2, G2 * q ** 2 * CC / 2, G2 * f ** 2 / CC / 2


def by_sum(S, *x):
    return [np.bincount(S.ravel(), np.asarray(a).ravel()) for a in x]


def test_direct_sums(cmb):
    """The angular dependence is exact for any function of l1 + l2: N0 and the source response against sums over l1 and l2."""
    # (one function of l1 + l2 leaves no freedom to cancel the source response: sources need more)
    lo, hi = 20, 150
    e = hiphi.Experiment(delta_T=60.0, fwhm=10.0, lmin=lo, lmax_T=hi, lmax_P=hi)
    l = np.arange(hi + 1.0)
    for kind, m, fun in (("shear", 2, (-3.0, 0)), ("shear", 2, (2.0, 0)), ("dilation", 0, (1.0, 0))):
        r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=200, perp=False, weights=kind, weights_kw=dict(basis=[fun]))
        C, Ct = r.Cresp[:, 0, 0], r.Ctot[:, 0, 0]
        v = np.sqrt((2 * l + 1) * np.maximum(Ct, 1e-30))
        for L in (2, 3, 20, 101, 180):
            S, rl, rs, n, _ = direct(L, lo, hi, m, v, C, Ct)
            c = np.exp(-fun[0] * S / (2 * hi)) * ((S + 1.0) ** 2 - L * (L + 1) / 2 if m == 2 else 1)
            R, Rs, N = np.sum(c * rl), np.sum(c * rs), np.sum(c ** 2 * n)
            assert np.isclose(r.N0("phi")[L], N / R ** 2, rtol=1e-8)
            assert np.isclose(r.response("src")[L] / r.response()[L], Rs / R, rtol=1e-8, atol=1e-9 * np.sum(np.abs(c * rs)) / abs(R))


def efficiency(r, Ls, m, cuts, v):
    """The efficiency of the reconstruction r at the multipoles Ls from its N0 and sums over l1 and l2 (closed form)"""
    from hiphi.moments import _sums
    C, Ct, n0, e = r.Cresp[:, 0, 0], np.maximum(r.Ctot[:, 0, 0], 1e-30), r.N0("phi"), []
    for i in Ls:
        S, q, n, _ = _sums(int(i), m, cuts, v, C, Ct, np.ones(len(C)))
        e.append(8 * np.pi / n0[i] / np.sum(q[n > 0] ** 2 / n[n > 0]))
    return e


@pytest.mark.medium
def test_between_nodes(cmb):
    """The coefficients are fitted at some L: the noise at others, and its efficiency."""
    rng = np.random.default_rng(2)
    for lmin, lmax, Lmax, kind, kw in ((30, 600, 900, "dilation", {}), (30, 600, 900, "dilation", dict(basis="full")),
                                       (30, 600, 900, "shear", {}), (30, 600, 900, "shear", dict(basis="full", sources="src")),
                                       (400, 600, 1190, "dilation", {})):
        e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=lmin, lmax_T=lmax, lmax_P=lmax)
        r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=Lmax, perp=False, weights=kind, weights_kw=kw)
        l = np.arange(lmax + 1.0)
        v = 2 * l + 1 if "sources" in kw else np.sqrt((2 * l + 1) * np.maximum(r.Ctot[:, 0, 0], 1e-30))
        assert np.all(r.N0()[2:] > 0)
        L = np.sort(rng.integers(12, Lmax, 60))
        e = efficiency(r, L, 2 if kind == "shear" else 0, (lmin, lmax), v)
        assert np.allclose(e, np.interp(L, *r.est.efficiency), atol=0.02)
        assert "sources" in kw or min(e) > 0.95


@pytest.mark.medium
def test_dense(lmax=5, Lp=3, tol=1e-9):
    """Response, N0 and N1 against brute-force matrices."""
    rng = np.random.default_rng(3)
    Cw, Ctot, Cresp, S = (td.rand_teb(lmax, rng) for _ in range(4))
    F = E.inverse_filter(Ctot, 2, lmax, lmax)
    dense = td.Dense(lmax, Ctot, Cresp, Lp)
    L, clpp = np.arange(2, 9), np.array([0, 1.0, 0.5, 0.2])
    for kind in ("shear", "dilation"):
        x = hiphi.moment(lmax, Cw, F, kind, basis=[(0, 0), (1, 0.4)])
        fb = hiphi.FullSkyBiases(x, x, Ctot, Cresp, dense.Lmax)
        for a, b in ((fb.response()[2:Lp + 1], td.m_stats(dense.response(x)[0], dense.Lmax)[0][2:Lp + 1]),
                     (fb.N0u()[L], td.m_stats(dense.N0u(x, x), dense.Lmax)[0][L]),
                     (fb.N1u_exact(clpp, Lpmax=Lp)[L], td.m_stats(dense.N1u(x, x, clpp), dense.Lmax)[0][L])):
            assert np.abs(b).max() > 0 and np.abs(a - b).max() < tol * np.abs(b).max()


def test_optimal(cmb):
    """The fitted function of l1 + l2 is close to the optimal one, whose variance is a sum over l1 + l2, and the two moments have
    nearly all the information at low L (the band limits, where they are not orthogonal, change it by 1% at L = 40)."""
    lo, hi = 10, 500
    e = hiphi.Experiment(delta_T=10.0, fwhm=5.0, lmin=lo, lmax_T=hi, lmax_P=hi)
    l, Ls = np.arange(hi + 1.0), (2, 5, 40, 160, 400)
    info, full = np.zeros(len(Ls)), np.zeros(len(Ls))
    for kind, m, least in (("shear", 2, 0.95), ("dilation", 0, 0.85)):
        r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=600, perp=False, weights=kind)
        C, Ct = r.Cresp[:, 0, 0], r.Ctot[:, 0, 0]
        assert np.allclose(r.full.N0u()[2:5].real / r.response()[2:5], 1, atol=0.12)          # normalized as quadratic()
        eff = np.interp(Ls, *r.est.efficiency)
        for i, L in enumerate(Ls):
            S, rl, _, n, usual = direct(L, lo, hi, m, np.sqrt((2 * l + 1) * np.maximum(Ct, 1e-30)), C, Ct)
            a, b = by_sum(S, rl, n)
            best = np.sum(a[b > 0] ** 2 / b[b > 0])                                          # 1 / N0 for the optimal c(S)
            assert np.isclose(1 / r.N0("phi")[L] / best, eff[i], rtol=5e-3) and least < eff[i] <= 1 + 1e-9
            info[i] += best
            full[i] = np.sum(usual)
    qe = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=600, perp=False)
    assert np.allclose(full, 1 / qe.N0("phi")[list(Ls)], rtol=1e-8)
    assert np.allclose(info[:3], full[:3], rtol=0.02)


@pytest.mark.medium
def test_sources(cmb):
    """Weights without a response to sources of a given profile."""
    lo, hi, l = 10, 150, np.arange(151.0)
    for L in (2, 17, 60):                          # none at each l1 + l2 where the limits allow all values of l1 - l2
        for prof in (np.ones(151), 1 / (1 + (l / 80.0) ** 2)):
            S, _, rs, _, _ = direct(L, lo, hi, 2, (2 * l + 1) * prof, l, l)
            l1, l2 = np.meshgrid(*[np.arange(lo, hi + 1)] * 2, indexing="ij")
            rs = rs * prof[l1] * prof[l2]
            q, scale = by_sum(S, rs, np.abs(rs))
            inside = (np.arange(len(q)) >= 2 * lo + L) & (np.arange(len(q)) <= 2 * hi - L) & (scale > 0)
            assert np.sum(inside) > 50 and np.all(np.abs(q[inside]) < 1e-11 * scale[inside])
    e = hiphi.Experiment(delta_T=10.0, fwhm=2.0, lmin=30, lmax_T=1500, lmax_P=1500)
    kw = dict(spec=cmb, Lmax=600, perp=False)
    L = np.arange(10, 400)
    u = hiphi.Profile(1 / (1 + (np.arange(1501) / 800.0) ** 2), "clusters")
    qe = hiphi.Reconstruction(e, "T", **kw)
    ratio = lambda r, f: np.abs(r.response(f)[L] / r.response()[L])  # noqa: E731
    approx = hiphi.Reconstruction(e, "T", weights="squeezed-shear", **kw).N0()
    minvar = hiphi.Reconstruction(e, "T", weights="shear", weights_kw=dict(basis="full"), **kw)
    n = minvar.N0()
    assert np.allclose(n[2:20], approx[2:20], rtol=0.03) and np.all(n[40:400] < approx[40:400])
    assert np.all(qe.N0()[L] < n[L])
    for f in ("src", u):
        r = hiphi.Reconstruction(e, "T", weights="shear", weights_kw=dict(sources=f), **kw)
        assert np.max(ratio(r, f) / ratio(qe, f)) < 1e-9
        assert np.all(r.N0()[L] > 0.98 * n[L]) and np.all(r.N0()[L] < 1.4 * n[L])
        hard = minvar.hardened(f).N0()[L]                                # a lower noise, from the cross-terms with the source estimator
        assert np.all(hard < 1.01 * n[L])


@pytest.mark.medium
def test_flat_and_simulations(cmb):
    """Flat sky against full sky, and the power of estimates from simulated maps."""
    e = hiphi.Experiment(delta_T=20.0, fwhm=6.0, lmin=30, lmax_T=600, lmax_P=600)
    L = np.arange(60, 500)
    for kind in ("shear", "dilation"):
        r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=500, weights=kind, weights_kw=dict(basis=[(-4, 0), (3, 0)]))
        assert np.allclose(r.flat.response(L).real / r.response()[L], 1, atol=0.05)
        assert np.allclose(r.flat.N0u(L).real / r.full.N0u()[L].real, 1, atol=0.05)
        assert np.all(np.isfinite(r.N1(flat=True)[2:]))
        n0, l = r.N0(), np.arange(501)
        p = np.mean([maps.alm_power(r.normalize(maps.qe_alm(r, *maps.gaussian_alm(r.Ctot, rng=i)))) for i in range(6)], 0)
        w = (2 * l[L] + 1)
        z = np.sum(w * p[L] / n0[L]) / np.sum(w) - 1
        assert abs(z) < 5 * np.sqrt(2 / 6 / np.sum(w))


def test_arguments(cmb):
    e = hiphi.Experiment(delta_T=20.0, fwhm=6.0, lmin=30, lmax_T=100, lmax_P=100)
    kw = dict(spec=cmb, Lmax=100)
    for bad, match in ((dict(fields="TEB"), "temperature estimator"), (dict(field="amp"), "temperature estimator"),
                       (dict(exp_grad=e), "one data map"), (dict(weights_kw=dict(basis="x")), "basis"),
                       (dict(weights="dilation", weights_kw=dict(sources="src")), "only the shear"),
                       (dict(weights_kw=dict(basis=[])), "no functions"),
                       (dict(weights_kw=dict(basis=[(0, 0)], sources="src")), "at least two"),
                       (dict(weights="grad", weights_kw=dict(sources="src")), "weights_kw"), (dict(weights="m4"), "weights")):
        with pytest.raises(ValueError, match=match):
            hiphi.Reconstruction(e, **{"fields": "T", "weights": "shear", **bad}, **kw)
    for kind, Lmax in (("shear", 1), ("dilation", 0)):
        with pytest.raises(ValueError, match="needs Lmax"):
            hiphi.Reconstruction(e, "T", weights=kind, spec=cmb, Lmax=Lmax)
    one = hiphi.Experiment(delta_T=20.0, fwhm=6.0, lmin=100, lmax_T=100, lmax_P=100)
    r = hiphi.Reconstruction(one, "T", weights="shear", spec=cmb, Lmax=8)         # l1 = l2 = 100: even L only
    assert np.all(np.isfinite(r.N0()[2::2])) and not np.any(r.response()[1::2])
    r = hiphi.Reconstruction(e, "T", weights="shear", spec=cmb, Lmax=250)
    assert not np.any(r.response()[:2]) and not np.any(r.response()[201:]) and np.all(np.isfinite(r.N0()[2:200]))
    # source weights: near 2 lmax cancelling the sources leaves nothing
    for basis in ("fast", "full"):
        r = hiphi.Reconstruction(e, "T", weights="shear", spec=cmb, weights_kw=dict(sources="src", basis=basis))
        n = r.full.N0u().real
        top = np.flatnonzero(n)[-1]
        assert np.all(n >= 0) and np.all(n[2:top + 1] > 0) and 120 < top < 200
        L = np.arange(2, top)
        assert np.allclose(efficiency(r, L, 2, (30, 100), 2 * np.arange(101.0) + 1), np.interp(L, *r.est.efficiency), atol=5e-3)
    for exp, k in ((one, dict(sources="src")), (e, dict(sources="src", basis=[(0, 0), (0, 0)]))):
        with pytest.raises(ValueError, match="source"):
            hiphi.Reconstruction(exp, "T", weights="shear", spec=cmb, Lmax=50, weights_kw=k)
    F = np.zeros((101, 3, 3))
    F[50, 0, 0] = 1
    assert np.allclose(hiphi.moment(100, F, F, "shear", Lmax=10, basis=[(0.0, 1.0)]).efficiency[1], 1)    # sin(0) = 0 for the only l


@pytest.mark.medium
def test_flat_n1_points(cmb):
    """The N1 of an estimator of many terms from a spline through N1u_points, against the two-centre method and the points."""
    e = hiphi.Experiment(delta_T=20.0, fwhm=6.0, lmin=30, lmax_T=1000, lmax_P=1000)
    r = hiphi.Reconstruction(e, "T", weights="shear", spec=cmb, Lmax=700, perp=False)
    f, n0 = r.hybrid.flat, r.full.N0u().real
    x = f.N1u(r.clpp)
    assert "t_points" in f.info
    L = np.array([5, 14, 100, 333, 512, 700])
    y = f.N1u_points(L, r.clpp)
    top = np.max(np.abs(x[2:] / n0[2:]))
    assert np.allclose(x[L] / n0[L], y / n0[L], atol=5e-3 * top, rtol=0)
    a, m = f.N1u(r.clpp, matrix=True, Lmax=60)
    assert np.allclose(a, m @ r.clpp[:m.shape[1]], rtol=1e-10) and np.allclose(a[2:], x[2:61], rtol=5e-3)
    t = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=300, perp=False)
    a, b = t.N1(flat=True, method="points"), t.N1(flat=True, beta_max=np.radians(16.0), rk=np.radians(12.0))
    assert np.allclose(a[2:], b[2:], rtol=5e-3)
    for kw in (dict(method="x"), dict(method="points", beta_max=0.1)):
        with pytest.raises(ValueError, match="method"):
            t.N1(flat=True, **kw)


def test_source_tail_and_monopole(cmb):
    e = hiphi.Experiment(6, 1.4, 30, 1000, 1000)
    r = hiphi.Reconstruction(e, "T", spec=cmb, weights="shear", weights_kw=dict(basis="full", sources="src"))
    v = r.full.N0u().real
    assert np.all(v >= 0) and v[1700] > 0 and v[1996] == 0
    # the variance against sums over l1 and l2, for the function c(L, S) in the scalar terms
    from hiphi.moments import _sums
    l, Ct = np.arange(1001.0), np.maximum(r.Ctot[:, 0, 0], 1e-30)
    for L in (2, 500, 1000, 1500, 1800):
        S, _, n, _ = _sums(L, 2, (30, 1000), 2 * l + 1, r.Cresp[:, 0, 0], Ct, np.ones(1001))
        l1, l2, c = (S - L % 2) // 2, (S + L % 2) // 2, 0
        for t in r.est.terms:
            if t.S == 0:
                a, b = ((2 * l + 1) / Ct * x.w[0] for x in (t.A, t.B))
                c = c + (a[l1] * b[l2] + a[l2] * b[l1]) / 2 * t.h[L]
        c *= 4 / ((L - 1) * L * (L + 1) * (L + 2)) * ((S + 1.0) ** 2 - L * (L + 1) / 2)
        assert np.isclose(v[L], np.sum(c ** 2 * n) / (8 * np.pi), rtol=1e-4, atol=0)
    src = hiphi.Reconstruction(hiphi.Experiment(6, 1.4, 2, 40, 40), "T", field="src", spec=cmb, Lmax=0)
    got = src.flat.N1u(src.clpp, method="points", Lswitch=0, dl=5)[0]
    ref = src.flat.N1u_points([0], src.clpp, dl=5)[0]
    assert abs(ref) > 0 and np.isclose(got, ref, rtol=1e-10, atol=0)


@pytest.mark.medium
def test_wide_beam(cmb):
    """Many multipoles with almost no signal: the fitted functions follow the steep weights, without large rounding errors"""
    e = hiphi.Experiment(30, 10.0, 30, 2500, 2500)
    ref, r, src = (hiphi.Reconstruction(e, "T", spec=cmb, Lmax=5000, perp=False, weights="shear", weights_kw=k)
                   for k in (dict(basis="full"), {}, dict(sources="src")))
    L = [2, 50, 200, 500]
    assert np.all(r.N0()[L] < 1.12 * ref.N0()[L]) and np.all(src.N0()[L] < 1.15 * ref.N0()[L])
    for x in (r, src):
        v = x.full.N0u().real
        assert np.all(v >= 0) and np.all(v[2:np.flatnonzero(v)[-1]] > 0)          # and no gaps
    assert np.all(np.abs(src.full.response(field="src")[L]) < 1e-10 * np.abs(src.response()[L]))
    lim = np.flatnonzero(src.est.terms[2].A.w[0])[-1]
    x = src.Cresp[:, 0, 0] / np.maximum(src.Ctot[:, 0, 0], 1e-30)
    x = x / np.max(x[30:])
    assert x[lim] > 0.05 and np.all(x[lim + 1:] <= 0.05)
    k = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=500, perp=False, weights="shear", weights_kw=dict(sources="src", min_signal=0.3))
    assert np.flatnonzero(k.est.terms[2].A.w[0])[-1] < lim


def test_even_and_odd(cmb):
    """The source response comes from the ends of the range of l1 + l2, which differ for even and odd L"""
    e = hiphi.Experiment(6, 1.4, 30, 2500, 2500)
    kw = dict(sources=hiphi.Profile(np.maximum(np.arange(2501.0), 1), "steep"))
    n = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=20, perp=False, weights="shear", weights_kw=kw).N0()
    L = np.arange(2.0, 9.0)
    n = n[2:9] * (L - 1) * (L + 2) / L / (L + 1)                                   # constant for L << l
    assert np.all(np.abs(n / n[0] - 1) < 0.01)
    # almost no signal: the same relative cut, and no overflow of the functions beyond it
    r = hiphi.Reconstruction(hiphi.Experiment(4e4, 7.0, 30, 2500, 2500), "T", spec=cmb, Lmax=20, perp=False, weights="shear", weights_kw=dict(sources="src"))
    assert np.isfinite(r.N0()[2]) and r.N0()[2] > 0 and all(np.all(np.isfinite(t.A.w[k])) for t in r.est.terms for k in t.A.w)
