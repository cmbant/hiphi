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
import itertools

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import gammaln

from .estimators import Estimator, Leg, Term, _sky_top, _source_profile, teb_matrix

ACOUSTIC = 311.0                         # period in l of the oscillation of the optimal c with l1 + l2 at fixed l1 = l2 (acoustic peaks)
# Functions of (l1 + l2) / 2, as (decay constant in units of 1 / lmax, frequency in units of 1 / ACOUSTIC): the first guesses, which
# _optimize then changes for the least variance with the given spectra (for the sources on top of a common rate, see moment)
_SMOOTH = [(a, 0.0) for a in (-6.0, -2.0, 0.0, 4.0, 10.0)]
_WIDE = [(a, 0.0) for a in (-20.0, -12.0, -6.0, -2.0, 0.0, 4.0, 10.0, 20.0)]
BASES = {
    ("shear", "fast"): [(-8.0, 0.0), (-3.0, 0.0), (1.0, 0.0), (6.0, 0.0), (0.0, 1.0)],
    ("shear", "full"): _SMOOTH + [(a, w) for a in (-3.0, 4.0) for w in (0.96, 1.1)],
    ("dilation", "fast"): _SMOOTH + [(a, w) for a in (-3.0, 4.0) for w in (0.96, 1.1)],
    ("dilation", "full"): _WIDE + [(a, w) for a in (-8.0, 0.0, 8.0) for w in (0.93, 1.13)],
    ("sources", "fast"): [(a, 0.0) for a in (-12.0, -6.0, -2.0, 2.0, 6.0)] + [(1.5, 1.1), (1.3, 0.99)],
    ("sources", "full"): [(a, 0.0) for a in (-14.0, -11.0, -8.0, -5.0, -3.0, -1.0, 2.0, 5.0)] + [
        (a, w) for a in (-5.0, 0.0, 5.0) for w in (0.93, 1.13)],
}


PENALTY = 1e-3                           # of the coefficients, relative to the largest singular value of the fit
ROUND = 1e-9                             # the variance allowed for a unit of the round-off scale of the terms (see moment)


def _a(n):
    """binom(2n, n) / 4^n"""
    return np.exp(gammaln(2 * n + 1) - 2 * gammaln(n + 1) - n * np.log(4))


def _sums(L, m, l_cut, v, Cw, Ctot, u, nmax=None):
    """At one L: S, and for the weights q = P_m(M) / (v v) (c = 1) the sums over M at fixed S of G^2 q f (response to lensing),
    G^2 q^2 Ctot Ctot (variance) and G^2 q u u (response to sources of profile u).  nmax: only at about nmax or
    fewer than 3 nmax values of S, with the weights of the trapezium rule for the sum over all of them.  The response to sources comes from
    the ends of the range, where not all M are possible: all S there are kept if there are fewer than nmax."""
    lo, hi = l_cut
    M = np.arange(L % 2, min(L, hi - lo, 2 * hi - L) + 1, 2)         # (the sums are even in M)
    S = np.arange(max(L, 2 * lo) + (max(L, 2 * lo) - L) % 2, 2 * hi + 1, 2)
    if not len(S):
        return S, S * 0.0, S * 0.0, S * 0.0
    w = np.ones(len(S))
    if nmax and len(S) > nmax:
        end = (S < 2 * lo + L) | (S > 2 * hi - L)
        i = np.union1d(np.append(np.arange(0, len(S), len(S) // nmax), len(S) - 1), np.flatnonzero(end) if np.sum(end) < nmax else [0])
        e = np.concatenate([[-0.5], (i[1:] + i[:-1]) / 2, [len(S) - 0.5]])
        S, w = S[i], np.diff(e)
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
    return S, w * np.sum(G2 * q * f, 1), w * np.sum(G2 * q ** 2 * CC, 1), w * np.sum(G2 * q * u[l1] * u[l2], 1)


def _functions(fun, x):
    """The functions of x (columns)"""
    out = []
    for a, w in fun:
        g = np.exp(-a * x)
        out += [g] if w == 0 else [g * np.cos(2 * np.pi * w * x), g * np.sin(2 * np.pi * w * x)]
    return np.array(out).T


def _optimize(fun, cases, unit):
    """Decay constants and frequencies (in units of unit) of the functions fun with the least variance, in the least-squares sense over the
    cases (x, weight of the functions, target q, source response s or None), all in units of the noise as in moment.  The linear
    coefficients are eliminated (variable projection).  They stay within bounds that keep the rounding errors of N0 small."""
    ns, nf = sum(w == 0 for _, w in fun), len(fun)
    order = [i for i in range(nf) if fun[i][1] == 0] + [i for i in range(nf) if fun[i][1] != 0]
    fun = [fun[i] for i in order]

    def unpack(p):
        return [(10 * p[i], 0.0 if i < ns else p[nf + i - ns] * unit) for i in range(nf)]

    def residual(p):
        out, f = [], unpack(p)
        for x, n, q, s in cases:
            X = _functions(f, x) * n[:, None]
            norm = np.sqrt(np.sum(X ** 2, 0))
            X = X / np.where(norm > 0, norm, 1.0)
            if s is not None and np.any(X.T @ s):                # only combinations without a source response
                X = X @ np.linalg.svd((X.T @ s)[None])[2][1:].T
            U, w, _ = np.linalg.svd(X, full_matrices=False)
            out.append((q - U @ (w ** 2 / (w ** 2 + (PENALTY * w[0]) ** 2) * (U.T @ q))) / np.sqrt(q @ q))
        return np.concatenate(out + [0.03 * (p - p0) * scale])
    p0 = np.array([a / 10 for a, _ in fun] + [w / unit for _, w in fun[ns:]])
    scale = np.r_[np.full(nf, 0.1), np.ones(nf - ns)]
    c = np.mean(p0[:nf])
    lo, hi = np.r_[np.full(nf, c - 2.0), np.full(nf - ns, 0.6)], np.r_[np.full(nf, c + 2.0), np.full(nf - ns, 1.5)]
    p = np.clip(p0, lo + 1e-6, hi - 1e-6)
    return unpack(least_squares(residual, p, bounds=(lo, hi), max_nfev=30).x)


def _basis(basis, lmax, kind, sources):
    """[(decay constant, frequency)] of the functions exp(-a x) {1 or cos, sin}(2 pi w x), x = (l1 + l2) / (2 lmax)."""
    if not isinstance(basis, str):
        return [(float(a), float(w)) for a, w in basis]
    if basis not in ("fast", "full"):
        raise ValueError(f"basis must be 'fast', 'full' or a list of (decay, frequency), not {basis!r}")
    return [(a, w * lmax / ACOUSTIC) for a, w in BASES["sources" if sources else kind, basis]]


def moment(lmax, Cw, F, kind="shear", Lmax=None, sources=None, basis="fast", min_signal=None):
    """Spherical temperature estimator of the lensing potential from one angular moment of the weights (module docstring):
    kind="shear" (m = 2) or "dilation" (m = 0).

    Cw: weight spectra (lmax + 1, 3, 3) (the lensed gradient spectra for the optimal weights); F: the filter, whose TT element
    is the inverse of the total spectrum in the range of l used (for a filter with T and E, inverse_filter(..., joint=False)).
    sources (for the shear): None for the moment of the minimum-variance weights, which responds little to sources at low L;
    "src" or a Profile for weights with no response to these sources at any L, at a higher variance.
    min_signal: only the multipoles up to the last one with Cw / Ctot > min_signal times its largest value are used. The default
    is 0.05 with sources, where the weights do not go to zero where the noise dominates in only one of the two legs, so that
    more multipoles would increase the variance at most L. It is 0.001 without, where the others have almost no information, and
    their very steep weights would give large rounding errors.
    basis: the functions of l1 + l2 whose sum approximates the optimal c(L, S): "fast", "full" (more functions, closer to the
    least variance), with decays and frequencies fitted to the spectra, or a list of (decay a, frequency w) for exp(-a x) and,
    for w != 0, its products with cos and sin(2 pi w x), x = (l1 + l2) / (2 lmax). Each smooth function takes 3 separable terms
    for the shear and 1 for the dilation, and each frequency 3 times that: "fast" has 21 (shear; 33 with sources) or 17
    (dilation), "full" 51 (78) or 26. N1 is much faster on the flat sky (rec.N1(flat=True), whose time grows slower than the
    number of terms) than on the full sky (quadratic).

    The attribute efficiency of the result is (L, e): the variance of the best estimator of this moment (with this v_l, any c(L,
    S), and no constraint from the band limits with sources, from the same multipoles) over that of this one, at the multipoles
    L of the fit and half way between them. With sources the estimator is zero at the high L (above 1.4 to 1.9 lmax) where
    cancelling their response leaves less than 1% of the information."""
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
    if min_signal is None:
        min_signal = 0.001 if sources is None else 0.05
    good = np.flatnonzero(C * f > min_signal * np.max(C * f))
    if len(good):
        hi = int(good[-1])
        f[hi + 1:] = 0
    Ctot = np.divide(1.0, f, out=np.zeros(lmax + 1), where=f != 0)
    if sources is None:
        u = np.ones(lmax + 1)
        v = np.sqrt((2 * l + 1) * np.where(f != 0, Ctot, 1.0))
    else:
        u = np.asarray(_source_profile(sources, lmax), float)
        if np.any(u[lo:hi + 1] <= 0):
            raise ValueError("the source profile must be positive over the multipoles used")
        v = (2 * l + 1) * np.where(u > 0, u, 1.0)
    named = isinstance(basis, str)                               # functions of x = (l1 + l2 - lo - hi) / (2 width)
    width = max(hi - lo, 1) if named else lmax
    fun = _basis(basis, width, kind, sources is not None)
    if not fun:
        raise ValueError("the basis has no functions of l1 + l2")
    if sources is not None:
        if len(fun) == 1 and fun[0][1] == 0:
            raise ValueError("cancelling the response to sources needs a basis of at least two functions")
        if hi > lo:                    # the optimal c for v = (2l+1) u has a factor of about u^2 / Ctot more than that for the v without
            s = slice(lo, hi + 1)      # sources: its exponential part goes into the functions
            slope = np.polyfit(l[s], 2 * np.log(u[s]) - np.log(Ctot[s]), 1, w=np.sqrt(2 * l[s] + 1) * np.maximum(C[s] / Ctot[s], 1e-6))[0]
            fun = [(a - slope * width, w) for a, w in fun]
    y = np.where(f != 0, (l - (lo + hi) / 2) / width, 0.0)       # x = (y1 + y2) / 2

    def x_of(S):
        return (S - lo - hi) / (2 * width)

    def scaled(L, nmax=800):
        """x, the weight of the functions, r / sqrt(n) and s / sqrt(n), at the values of S at this L"""
        S, r, n, s = _sums(int(L), m, (lo, hi), v, C, Ctot, u, nmax)
        k = n > 0
        S, r, n, s = S[k], r[k], np.sqrt(n[k]), s[k]
        return x_of(S), n * ((S + 1.0) ** 2 - L * (L + 1.0) / 2) / (2.0 * hi) ** 2 if m == 2 else n, r / n, s / n
    if named and hi > lo:
        cases = [scaled(L, 500) for L in sorted({max(m, 1), 30, hi // 10, hi // 4, hi // 2, 3 * hi // 4}) if max(m, 1) <= L < 2 * hi]
        cases = [x for x in cases if len(x[0]) > 1]
        fun = _optimize(fun, [(x, n, q, None if sources is None else s) for x, n, q, s in cases], width / ACOUSTIC)

    def problem(L):
        """The functions times sqrt(n), and r / sqrt(n), at the values of S at this L"""
        x, n, q, _ = scaled(L)
        return _functions(fun, x) * n[:, None], q

    def efficiency(X, q, c):
        x = X @ c
        d = np.sum(x ** 2) * np.sum(q ** 2)
        return (q @ x) ** 2 / d if d > 0 else 0.0

    # The separable terms of each function, for a = 1
    L = np.arange(Lmax + 1.0)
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
    parts, one = [], np.full(Lmax + 1, 0.5)
    for dec, w in fun:
        g = np.exp(-dec * y / 2)
        if w == 0:
            parts.append(product(g, g, one))
        else:                         # cos(p1 + p2) = cc - ss,  sin(p1 + p2) = 2 sc (symmetrized)
            cs, sn = g * np.cos(np.pi * w * y), g * np.sin(np.pi * w * y)
            parts += [product(cs, cs, one) + product(sn, sn, -one), product(sn, cs, 2 * one)]
    F = teb_matrix(lmax, TT=f)                                   # (zero at the multipoles that are not used)
    if sources is not None:                                      # their responses to the sources
        from .fullsky import FullSkyBiases
        z = []
        for p in parts:
            x = Estimator(p, F, "lens")
            z.append(FullSkyBiases(x, x, F, F, Lmax).response(field=sources).real)
        z = np.array(z).T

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

    # N0 from the terms is an integral of products of correlation functions, to which all l1 + l2 contribute, also those below L that
    # cancel in the integral.  Its rounding error is about 1e-16 times the sum of the contributions without the 3j symbols, amp(L)^2 for
    # each function: the fit has a penalty ROUND amp^2 a^2, so that it is small compared to the variance
    w2 = np.where(f != 0, (2 * l + 1) * Ctot / v ** 2, 0.0)
    pairs = np.convolve(w2, w2)[2 * lo:2 * hi + 1] / 2          # the sum over l1 at fixed l1 + l2, half of which have L + l1 + l2 even
    Sa = np.arange(2 * lo, 2 * hi + 1)
    g2 = _functions(fun, x_of(Sa)) ** 2 * (pairs / (Sa + 1.0) ** 2)[:, None]
    if m == 2:
        moments_ = [np.sum(g2 * ((Sa + 1.0) / (2 * hi))[:, None] ** (2 * k), 0) for k in range(3)]

    def amp(L):
        if m == 0:
            return np.sqrt(np.sum(g2, 0))
        b = L * (L + 1.0) / 2 / (2.0 * hi) ** 2                              # L (L + 1) [(S + 1)^2 + L (L + 1) / 2] / (2 hi)^2
        return L * (L + 1.0) * np.sqrt(moments_[2] + 2 * b * moments_[1] + b ** 2 * moments_[0])

    zU = None if sources is None else z @ U

    def without_sources(L, c):
        """The coefficients c with the part that responds to sources removed"""
        return c if sources is None or not np.any(zU[L]) else c - zU[L] * (zU[L] @ c) / (zU[L] @ zU[L])

    def fit(L):
        X, q = cases[L]
        A, D = X @ U, np.sqrt(ROUND) * amp(L)[:, None] * U
        if sources is not None:                                  # in the space of coefficients with no source response
            Z = np.linalg.svd(zU[L][None])[2][1:].T if np.any(zU[L]) else np.eye(U.shape[1])
            A, D = A @ Z, D @ Z
        w0 = np.linalg.norm(A, 2)
        c = np.linalg.lstsq(np.concatenate([A, D, PENALTY * w0 * np.eye(A.shape[1])]),
                            np.concatenate([q, np.zeros(sum(A.shape[1:]) + len(D))]), rcond=None)[0]
        return c if sources is None else Z @ c

    def interpolate(L, c):
        k = sorted(c)
        if len(k) < 4:
            return np.array([np.interp(L, k, y) for y in np.array([c[i] for i in k]).T]).T
        return CubicSpline(np.log(k), np.array([c[i] for i in k]))(np.log(L))
    c = {L: fit(L) for L in nodes}
    for step in range(6):                                        # checks half way between the nodes, all again after each change
        k = sorted(c)
        for L in {(a + b) // 2 for a, b in itertools.pairwise(k)} - set(cases):
            if usable(L):
                cases[L] = problem(L)
        tests = sorted(L for L in set(cases) - set(c) if len(cases[L][1]))
        eff = {L: efficiency(*cases[L], U @ c[L]) for L in c}
        if not tests:
            break
        eff.update({L: efficiency(*cases[L], U @ without_sources(L, x)) for L, x in zip(tests, interpolate(tests, c))})
        new = {L: fit(L) for L in tests}
        new = {L: x for L, x in new.items() if eff[L] < efficiency(*cases[L], U @ x) - 0.003}
        if not new or step == 5:
            break
        c.update(new)
    L = np.arange(Lmax + 1.0)
    a = np.zeros((Lmax + 1, U.shape[1]))
    sel = (L >= min(c)) & (L <= max(c)) & usable(L.astype(int))
    if sources is not None:                                      # not where cancelling the sources leaves almost nothing (and round-off)
        e = np.interp(L, sorted(eff), [eff[i] for i in sorted(eff)])
        sel &= np.maximum.accumulate((e <= 0.01) & (L > max(eff, key=eff.get))) == 0
        if not np.any(sel):
            raise ValueError(f"no source-free shear estimator from the multipoles {lo} to {hi} at L <= Lmax = {Lmax}")
    a[sel] = interpolate(L[sel], c)
    if sources is not None:                                      # the interpolated coefficients: z.a = 0 at every L
        a -= zU * np.divide(np.sum(zU * a, 1), np.sum(zU ** 2, 1), out=np.zeros(Lmax + 1), where=np.any(zU, axis=1))[:, None]
    a = a @ U.T                                                  # (L, function)
    est = Estimator([Term(t.A, t.B, t.h * a[:, k]) for k, p in enumerate(parts) for t in p], F, "lens")
    est.sky_top = _sky_top(est.F, {(0, 0)}, "lens")
    est.standard = True
    est.efficiency = (np.array(sorted(eff)), np.array([eff[i] for i in sorted(eff)]))
    return est
