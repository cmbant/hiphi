"""
Spherical shear and dilation estimators of lensing: the angular moments m = 2 and m = 0 of the full-sky temperature weights
(Carron & Lewis 2024, arXiv:2404.16797), as sums of separable terms.

Definition (exact on the sphere, no flat-sky or L << l limit).  For a reconstruction multipole L and CMB multipoles l1, l2 let
S = l1 + l2 and M = l2 - l1, |M| <= L, with L + S even.  At fixed L and S the square of the 3j symbol (L l1 l2; 0 0 0) is a
function of S times w_M = [d^L_{0M}(pi/2)]^2, and the polynomials

    P_0 = 1,    P_2(M) = 2 M^2 - L(L+1)

are orthogonal in M with the weight w_M; they become 1 and L^2 cos(2 phi), cos(phi) = M / L, at high L.  The estimator with moment m is

    xbar_LM' = (1/2) sum_{l1 l2} G(L l1 l2) c(L, S) P_m(M) [T_l1 / v_l1] [T_l2 / v_l2],

with G the Gaunt integral and v_l one of
    v_l = sqrt((2l+1) Ctot_l):  the moments m = 0 and 2 of the minimum-variance weights, with uncorrelated noise;
    v_l = (2l+1) u_l:           the response to sources of profile u_l vanishes for m = 2 at every S where the band limits allow
                                all M; what is left from S near 2 lmin + L and 2 lmax - L is cancelled here with c (below).
These hold for any function c(L, S) (the first also only where the band limits allow all M: the noise of the two moments is correlated for L near
lmax); the optimal one has the least variance.  It is what makes the estimator not
separable.

Separable form.  Two facts are used here:
1. c(L, S) = sum_k a_k(L) g_k(l1) g_k(l2) is exactly a function of S for exponentials, g_k(l) = exp(-alpha_k l) (alpha real, or complex
   for oscillations, which gives products of cosines and sines).  The coefficients a_k(L) are fitted for the least variance.
2. For P_2, with A, B two scalar maps, b_L = sqrt((L-1) L (L+1) (L+2)), and eth A of spin 1, repeated use of
   eth-bar eth A = -l(l+1) A gives exactly

       -2 b_L ([eth A eth B]_{2,LM'} + [ethbar A ethbar B]_{-2,LM'}) + (b_L^2 / 2) [A B]_LM'
           = {[(S + 1)^2 - L(L+1)/2] P_2(M)} [A B]_LM'     (the braces inside the sum over l1, l2),

   whose first factor depends on L and S alone, and so is absorbed in c.
The approximation is therefore only in how close c is to optimal (efficiency below), not in the angular dependence.
With sources, the a_k(L) are those of least variance among the ones for which the sum over all S of the source response is zero.

estimators.squeezed has instead the usual approximate weights: the flat-sky limit L << l, with C_l a continuous function of l.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import gammaln

from .estimators import Estimator, Leg, Term, _sky_top, _source_profile, teb_matrix

ACOUSTIC = 311.0                         # period in l of the oscillation of the optimal c with l1 + l2 at fixed l1 = l2 (acoustic peaks)
# Functions of (l1 + l2) / 2, as (decay constant in units of 1 / lmax, frequency in units of 1 / ACOUSTIC).  They were chosen for
# the variance at lmax 600 to 4500 and noise of 1 to 6 uK arcmin; see efficiency
_SMOOTH = [(a, 0.0) for a in (-6.0, -2.0, 0.0, 4.0, 10.0)]
_WIDE = [(a, 0.0) for a in (-20.0, -12.0, -6.0, -2.0, 0.0, 4.0, 10.0, 20.0)]
BASES = {
    ("shear", "fast"): [(-8.0, 0.0), (-3.0, 0.0), (1.0, 0.0), (6.0, 0.0), (0.0, 1.0)],
    ("shear", "full"): _SMOOTH + [(a, w) for a in (-3.0, 4.0) for w in (0.96, 1.1)],
    ("dilation", "fast"): _SMOOTH + [(a, w) for a in (-3.0, 4.0) for w in (0.96, 1.1)],
    ("dilation", "full"): _WIDE + [(a, w) for a in (-8.0, 0.0, 8.0) for w in (0.93, 1.13)],
    ("sources", "fast"): [(a, 0.0) for a in (-15.3, -10.7, -4.8, -1.8, 0.0)] + [(1.5, 1.1), (1.3, 0.99)],
    ("sources", "full"): [(a, 0.0) for a in (-14.0, -11.0, -8.0, -5.0, -3.0, -1.0, 2.0, 5.0)] + [
        (a, w) for a in (-5.0, 0.0, 5.0) for w in (0.93, 1.13)],
}


PENALTY = 1e-3                           # of the coefficients, relative to the largest singular value of the fit


def _a(n):
    """binom(2n, n) / 4^n"""
    return np.exp(gammaln(2 * n + 1) - 2 * gammaln(n + 1) - n * np.log(4))


def _sums(L, m, l_cut, v, Cw, Ctot, u):
    """At one L: S, and for the weights q = P_m(M) / (v v) (c = 1) the sums over M at fixed S of G^2 q f (response to lensing),
    G^2 q^2 Ctot Ctot (variance) and G^2 q u u (response to sources of profile u)."""
    lo, hi = l_cut
    M = np.arange(L % 2, min(L, hi - lo, 2 * hi - L) + 1, 2)         # (the sums are even in M)
    S = np.arange(max(L, 2 * lo) + (max(L, 2 * lo) - L) % 2, 2 * hi + 1, 2)
    if not len(S):
        return S, S * 0.0, S * 0.0, S * 0.0
    l1, l2 = (S[:, None] - M) // 2, (S[:, None] + M) // 2
    ok = (np.minimum(l1, l2) >= lo) & (np.maximum(l1, l2) <= hi)
    l1, l2 = np.where(ok, l1, lo), np.where(ok, l2, lo)
    # (L l1 l2; 0 0 0)^2 = A((S-L)/2) A((L+M)/2) A((L-M)/2) / [A((S+L)/2) (S+L+1)], a function of S times one of M
    G2 = ok * np.where(M > 0, 2, 1) * (2 * l1 + 1.0) * (2 * l2 + 1.0) * _a((L + M) / 2) * _a((L - M) / 2)
    G2 *= (_a((S - L) / 2) / _a((S + L) / 2) / (S + L + 1))[:, None]
    lam = L * (L + 1.0)
    d = (S[:, None] + 1.0) * M                                               # l2(l2+1) - l1(l1+1)
    f = 0.5 * (Cw[l1] * (lam - d) + Cw[l2] * (lam + d))
    q = (1.0 if m == 0 else 2.0 * M ** 2 - lam) / (v[l1] * v[l2])
    CC = Ctot[l1] * Ctot[l2]
    return S, np.sum(G2 * q * f, 1), np.sum(G2 * q ** 2 * CC, 1), np.sum(G2 * q * u[l1] * u[l2], 1)


def _basis(basis, lmax, kind, sources):
    """[(decay constant, frequency)] of the functions exp(-a x) {1 or cos, sin}(2 pi w x), x = (l1 + l2) / (2 lmax)."""
    if not isinstance(basis, str):
        return [(float(a), float(w)) for a, w in basis]
    if basis not in ("fast", "full"):
        raise ValueError(f"basis must be 'fast', 'full' or a list of (decay, frequency), not {basis!r}")
    return [(a, w * lmax / ACOUSTIC) for a, w in BASES["sources" if sources else kind, basis]]


def moment(lmax, Cw, F, kind="shear", Lmax=None, sources=None, basis="fast"):
    """Spherical temperature estimator of the lensing potential from one angular moment of the weights (module docstring):
    kind="shear" (m = 2) or "dilation" (m = 0).

    Cw: weight spectra (lmax + 1, 3, 3) (the lensed gradient spectra for the optimal weights); F: the filter, whose TT element is
    the inverse of the total spectrum in the range of l used (for a filter with T and E, inverse_filter(..., joint=False)).  sources (for the shear): None for the moment of the
    minimum-variance weights, which responds little to sources at low L; "src" or a Profile for weights with no response to these
    sources at any L, at a higher variance.
    basis: the functions of l1 + l2 whose sum approximates the optimal c(L, S): "fast", "full" (closer to the least
    variance), or a list of (decay a, frequency w) for exp(-a x) and, for w != 0, its products with cos and sin(2 pi w x),
    x = (l1 + l2) / (2 lmax).  Each smooth function takes 3 separable terms for the shear and 1 for the dilation, and each frequency 3
    times that: "fast" has 21 (shear; 33 with sources) or 17 (dilation), "full" 51 (78) or 26.  N1 is much faster on the
    flat sky (rec.N1(flat=True), whose time grows slower than the number of terms) than on the full sky (quadratic).

    The attribute efficiency of the result is (L, e): the variance of the best estimator of this moment (with this v_l, any c(L, S), and
    no constraint from the band limits with sources) over that of this one, at the multipoles L of the fit and half way between them.  With sources the estimator is zero at the
    high L (above 1.4 to 1.9 lmax) where cancelling their response leaves less than 1% of the information."""
    if kind not in ("shear", "dilation"):
        raise ValueError(f"kind must be 'shear' or 'dilation', not {kind!r}")
    if sources is not None and kind != "shear":
        raise ValueError("only the shear can avoid a response to sources, which are a monopole (m = 0)")
    m = 2 if kind == "shear" else 0
    F, Cw = np.asarray(F), np.asarray(Cw)
    if F.ndim != 3:
        raise ValueError("the spherical shear and dilation estimators are for one data map")
    if min(len(F), len(Cw)) < lmax + 1:
        raise ValueError(f"F and Cw must reach lmax = {lmax}")
    Lmax = 2 * lmax if Lmax is None else int(Lmax)
    if Lmax < max(m, 1):
        raise ValueError(f"the {kind} estimator needs Lmax >= {max(m, 1)}")
    f, C, l = np.array(F[:lmax + 1, 0, 0]), Cw[:lmax + 1, 0, 0], np.arange(lmax + 1.0)
    used = np.flatnonzero(f)
    if not len(used):
        raise ValueError("the filter uses no temperature multipoles")
    lo, hi = int(used[0]), int(used[-1])
    if len(used) != hi - lo + 1:
        raise ValueError("the filter must use a range of multipoles without gaps")
    Ctot = np.divide(1.0, f, out=np.zeros(lmax + 1), where=f != 0)
    if sources is None:
        u = np.ones(lmax + 1)
        v = np.sqrt((2 * l + 1) * np.where(f != 0, Ctot, 1.0))
    else:
        u = np.asarray(_source_profile(sources, lmax), float)
        if np.any(u[lo:hi + 1] <= 0):
            raise ValueError("the source profile must be positive over the multipoles used")
        v = (2 * l + 1) * np.where(u > 0, u, 1.0)
    fun = _basis(basis, lmax, kind, sources is not None)
    if not fun:
        raise ValueError("the basis has no functions of l1 + l2")
    if sources is not None:
        if len(fun) == 1 and fun[0][1] == 0:
            raise ValueError("cancelling the response to sources needs a basis of at least two functions")
        if hi > lo:                    # the optimal c for v = (2l+1) u has a factor of about u^2 / Ctot more than that for the v without
            s = slice(lo, hi + 1)      # sources: its exponential part goes into the functions
            slope = np.polyfit(l[s], np.log(u[s] ** 2 / Ctot[s]), 1)[0]
            fun = [(a - slope * lmax, w) for a, w in fun]
    y = (l - lmax / 2) / lmax                                    # x - 1/2 = (y1 + y2) / 2

    def of_S(S):
        x = S / (2 * lmax) - 0.5
        out = []
        for a, w in fun:
            g = np.exp(-a * x)
            out += [g] if w == 0 else [g * np.cos(2 * np.pi * w * x), g * np.sin(2 * np.pi * w * x)]
        return np.array(out).T

    def problem(L):
        """The functions times sqrt(n), r / sqrt(n) and s at the values of S at this L"""
        S, r, n, s = _sums(int(L), m, (lo, hi), v, C, Ctot, u)
        k = n > 0
        S, r, n, s = S[k], r[k], np.sqrt(n[k]), s[k]
        X = of_S(S) * ((S + 1.0) ** 2 - L * (L + 1.0) / 2)[:, None] / (2.0 * hi) ** 2 if m == 2 else of_S(S)
        return X * n[:, None], r / n, s / n

    def efficiency(X, q, c):
        x = X @ c
        d = np.sum(x ** 2) * np.sum(q ** 2)
        return (q @ x) ** 2 / d if d > 0 else 0.0

    # Least-variance coefficients at nodes in L, for orthonormal combinations U of the functions (at a reference L).  The functions are
    # nearly degenerate, so the fit has a small penalty on the coefficients: they are then smooth in L and have no large
    # cancellations.  They are interpolated in log L, with more nodes where that would increase the variance
    def usable(L):
        """Whether l1 + l2 has a value at L, and with sources two values: their response cannot be cancelled with one"""
        p = L % 2
        return (2 * hi - p - np.maximum(L, 2 * lo + p)) // 2 + 1 >= (1 if sources is None else 2)
    L = np.arange(max(m, 1), min(Lmax, 2 * hi) + 1)
    L = L[usable(L)]
    top = L[-1] if len(L) else 0
    nodes = np.unique(np.concatenate([np.arange(max(m, 1), 12), np.geomspace(12, max(top, 13), 70).astype(int), [top]]))
    cases = {int(L): problem(int(L)) for L in np.intersect1d(nodes, L)}
    nodes = [L for L, x in cases.items() if len(x[1])]
    if not nodes:
        raise ValueError(f"no {'' if sources is None else 'source-free '}{kind} estimator from the multipoles {lo} to {hi} at L <= Lmax = {Lmax}")
    X = cases[min(nodes, key=lambda L: abs(L - hi // 10))][0]
    sc = np.sqrt(np.sum(X ** 2, 0))
    sc = np.where(sc > 0, sc, 1.0)
    _, w, V = np.linalg.svd(X / sc, full_matrices=False)
    keep = w > PENALTY * w[0]
    U = V[keep].T / w[keep] / sc[:, None]
    if sources is not None and U.shape[1] < 2:
        raise ValueError("cancelling the response to sources needs a basis of at least two independent functions, and more than one l1 + l2")

    def without_sources(X, s, c):
        """The coefficients c with the part that responds to sources removed: z.c = 0, z = U^T X^T s"""
        z = U.T @ (X.T @ s)
        return c if sources is None or not np.any(z) else c - z * (z @ c) / (z @ z)

    def fit(X, q, s):
        A = X @ U
        if sources is not None:                                  # in the space of coefficients with no source response
            z = A.T @ s
            Z = np.linalg.svd(z[None])[2][1:].T if np.any(z) else np.eye(len(z))
            A = A @ Z
        a, w, V = np.linalg.svd(A, full_matrices=False)
        c = V.T @ (w / (w ** 2 + (PENALTY * w[0]) ** 2) * (a.T @ q)) if w[0] > 0 else np.zeros(A.shape[1])
        return c if sources is None else Z @ c

    def interpolate(L, c):
        k = sorted(c)
        if len(k) < 4:
            return np.array([np.interp(L, k, y) for y in np.array([c[i] for i in k]).T]).T
        return CubicSpline(np.log(k), np.array([c[i] for i in k]))(np.log(L))
    c = {L: fit(*cases[L]) for L in nodes}
    for step in range(6):                                        # checks half way between the nodes, all again after each change
        k = sorted(c)
        for L in {(a + b) // 2 for a, b in zip(k[:-1], k[1:])} - set(cases):
            if usable(L):
                cases[L] = problem(L)
        tests = sorted(L for L in set(cases) - set(c) if len(cases[L][1]))
        eff = {L: efficiency(*cases[L][:2], U @ c[L]) for L in c}
        if not tests:
            break
        eff.update({L: efficiency(*cases[L][:2], U @ without_sources(cases[L][0], cases[L][2], x)) for L, x in zip(tests, interpolate(tests, c))})
        new = {L: fit(*cases[L]) for L in tests}
        new = {L: x for L, x in new.items() if eff[L] < efficiency(*cases[L][:2], U @ x) - 0.003}
        if not new or step == 5:
            break
        c.update(new)
    L = np.arange(Lmax + 1.0)
    a = np.zeros((Lmax + 1, U.shape[1]))
    sel = (L >= min(c)) & (L <= max(c)) & usable(L.astype(int))
    if sources is not None:                                      # not where cancelling the sources leaves almost nothing (and round-off)
        sel &= np.interp(L, sorted(eff), [eff[i] for i in sorted(eff)]) > 0.01
        if not np.any(sel):
            raise ValueError(f"no source-free shear estimator from the multipoles {lo} to {hi} at L <= Lmax = {Lmax}")
    a[sel] = interpolate(L[sel], c)
    bL = np.sqrt(np.maximum((L - 1) * L * (L + 1) * (L + 2), 0))
    grad = np.sqrt(l * (l + 1))
    plain = np.where(f != 0, Ctot / v, 0.0)                      # on the filtered map: T / v

    def product(g1, g2, h):
        """h_L c P_m for the product of the functions g1, g2 of l1, l2"""
        g1, g2 = g1 * plain, g2 * plain
        if m == 0:
            return [Term(Leg(0, {0: g1}), Leg(0, {0: g2}), h)]
        h = h / (2.0 * hi) ** 2
        return [Term(Leg(s, {0: s * grad * g1}), Leg(s, {0: s * grad * g2}), -2 * bL * h) for s in (1, -1)] + [
            Term(Leg(0, {0: g1}), Leg(0, {0: g2}), bL ** 2 / 2 * h)]
    parts, one = [], np.full(Lmax + 1, 0.5)                      # the terms of each function, for a = 1
    for dec, w in fun:
        g = np.exp(-dec * y / 2)
        if w == 0:
            parts.append(product(g, g, one))
        else:                         # cos(p1 + p2) = cc - ss,  sin(p1 + p2) = 2 sc (symmetrized)
            cs, sn = g * np.cos(np.pi * w * y), g * np.sin(np.pi * w * y)
            parts += [product(cs, cs, one) + product(sn, sn, -one), product(sn, cs, 2 * one)]
    F = teb_matrix(lmax, TT=f)
    if sources is not None:                                      # the interpolated coefficients: z.a = 0 at every L
        from .fullsky import FullSkyBiases
        z = []
        for p in parts:
            x = Estimator(p, F, "lens")
            z.append(FullSkyBiases(x, x, F, F, Lmax).response(field=sources).real)
        z = np.array(z).T @ U
        zz = np.sum(z ** 2, 1)
        a -= z * np.divide(np.sum(z * a, 1), zz, out=np.zeros(Lmax + 1), where=zz > 0)[:, None]
    a = a @ U.T                                                  # (L, function)
    est = Estimator([Term(t.A, t.B, t.h * a[:, k]) for k, p in enumerate(parts) for t in p], F, "lens")
    est.sky_top = _sky_top(est.F, {(0, 0)}, "lens")
    est.standard = True
    est.efficiency = (np.array(sorted(eff)), np.array([eff[i] for i in sorted(eff)]))
    return est
