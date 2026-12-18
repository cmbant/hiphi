"""
Map-level evaluation of separable quadratic estimators (`estimators.Estimator`) on harmonic coefficients, with ducc0.

Follows only the definitions of the `estimators` module docstring:

  * sky fields (T, E, B) are filtered in harmonic space, Xbar_lm = F_l X_lm (3x3 TEB matrix per l);
  * spin components _0Xbar = Tbar, _{+-2}Xbar = -(Ebar +- i Bbar)  (so _{+-2}Xbar(n) = Qbar +- i Ubar, ducc0/healpy);
  * a leg Leg(s, w) is the map A(n) = sum_a sum_lm w^a_l [_aXbar]_lm sY_lm(n)  (any integer s, complex w allowed);
  * a term Term(A, B, h) contributes h_L d_LM, d_LM = int d^2n conj(SY_LM(n)) A(n) B(n), S = s_A + s_B;
  * xbar_LM = sum over terms (unnormalized estimator).

Coefficient layouts
  * Input fields: real-field coefficients in the ducc0/healpy layout (m >= 0, index m (2 lmax + 1 - m) / 2 + l).
  * Internally, and for the output, "full" complex arrays a[l, lmax + m] over all m = -lmax..lmax (zero for |m| > l);
    no real-field symmetry is assumed (xbar of the curl or of a general estimator need not be a real field).

Quadrature: Gauss-Legendre rings with nring = band // 2 + 1 and nphi > band, band = 2 lmax + Lmax, integrate all the
products exactly, so qe_alm is exact up to round-off for band-limited inputs.
"""
import numpy as np
import ducc0

from . import config


def _u64(a):
    return np.ascontiguousarray(a, dtype=np.uint64)


def packed_index(lmax):
    """(l, m) arrays of the ducc0 real-field layout, m >= 0."""
    ls, ms = [], []
    for m in range(lmax + 1):
        ls.append(np.arange(m, lmax + 1))
        ms.append(np.full(lmax + 1 - m, m))
    return np.concatenate(ls), np.concatenate(ms)


def full_from_packed(alm, lmax):
    """Real-field packed coefficients -> full array a[l, lmax + m] using a_{l,-m} = (-1)^m conj(a_lm)."""
    l, m = packed_index(lmax)
    out = np.zeros((lmax + 1, 2 * lmax + 1), complex)
    out[l, lmax + m] = alm
    out[l, lmax - m] = (-1.0) ** m * np.conj(alm)
    return out


def realfield_split(a, lmax):
    """Full complex coefficients a -> packed real-field coefficients (g, c) with a = g + i c for all m."""
    l, m = packed_index(lmax)
    ap, am = a[l, lmax + m], (-1.0) ** m * np.conj(a[l, lmax - m])
    return 0.5 * (ap + am), -0.5j * (ap - am)


class GLGrid:
    """Gauss-Legendre geometry exact for integrands of total band limit `band` (and syntheses up to `mmax`)."""

    def __init__(self, band, mmax=0, nthreads=None):
        self.nring = band // 2 + 1
        self.nphi = ducc0.fft.good_size(max(band, 2 * mmax) + 1)
        th = ducc0.misc.GL_thetas(self.nring)
        self.geom = dict(theta=th, nphi=_u64(np.full(self.nring, self.nphi)), phi0=np.zeros(self.nring),
                         ringstart=_u64(np.arange(self.nring) * self.nphi))
        # pixel weights (sum = 4 pi)
        self.wpix = np.repeat(ducc0.misc.GL_weights(self.nring, self.nphi), self.nphi)
        self.nthreads = nthreads or config.NTHREADS

    def synth(self, a, s):
        """Complex spin-s map f(n) = sum_lm a_lm sY_lm(n) from full coefficients a[l, lmax + m]."""
        lmax = a.shape[0] - 1
        g, c = realfield_split(a, lmax)
        kw = dict(lmax=lmax, nthreads=self.nthreads, **self.geom)
        if s == 0:
            return (ducc0.sht.synthesis(alm=g[None, :], spin=0, **kw)[0]
                    + 1j * ducc0.sht.synthesis(alm=c[None, :], spin=0, **kw)[0])
        k = abs(s)
        if lmax < k:
            return np.zeros(self.wpix.shape, complex)
        if s > 0:   # Q + iU = -sum (G + iC) sY
            QU = ducc0.sht.synthesis(alm=np.stack([-g, -c]), spin=k, **kw)
            return QU[0] + 1j * QU[1]
        sg = (-1.0) ** k       # Q - iU = -(-1)^k sum (G - iC) (-k)Y
        QU = ducc0.sht.synthesis(alm=np.stack([-sg * g, sg * c]), spin=k, **kw)
        return QU[0] - 1j * QU[1]

    def coeffs(self, f, s, lmax):
        """Full spin-s coefficients int d^2n conj(sY_lm(n)) f(n), l <= lmax, of a complex spin-s map f."""
        fw = f * self.wpix
        kw = dict(lmax=lmax, nthreads=self.nthreads, **self.geom)
        if s == 0:
            g = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(fw.real)[None], spin=0, **kw)[0]
            c = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(fw.imag)[None], spin=0, **kw)[0]
            return full_from_packed(g, lmax) + 1j * full_from_packed(c, lmax)
        k = abs(s)
        if lmax < k:
            return np.zeros((lmax + 1, 2 * lmax + 1), complex)
        QU = np.stack([fw.real, fw.imag if s > 0 else -fw.imag])
        G, C = ducc0.sht.adjoint_synthesis(map=QU, spin=k, **kw)
        G, C = full_from_packed(G, lmax), full_from_packed(C, lmax)
        if s > 0:
            out = -(G + 1j * C)
        else:
            out = -(-1.0) ** k * (G - 1j * C)
        out[:k] = 0
        return out


def spin_components(est, tlm, elm, blm):
    """Full coefficients {0, 2, -2} of the filtered spin components _aXbar (filter est.F, TEB basis)."""
    lmax = est.lmax
    X = np.stack([full_from_packed(np.asarray(a), lmax) for a in (tlm, elm, blm)])   # (3, l, m)
    Xb = np.einsum("lab,blm->alm", est.F[:lmax + 1], X)
    return {0: Xb[0], 2: -(Xb[1] + 1j * Xb[2]), -2: -(Xb[1] - 1j * Xb[2])}


def qe_alm(est, tlm, elm, blm, Lmax=None, grid=None):
    """Unnormalized estimator xbar_LM of `est` (estimators.Estimator) for real sky fields with ducc0-layout coefficients
    tlm, elm, blm (lmax = est.lmax; unused fields may be zero arrays).  Pass `grid` (a GLGrid for band
    2 lmax + Lmax) to reuse the geometry over many calls.  `est` may also be a list of estimators with the same lmax
    and filter (e.g. the lensing gradient and curl estimators): the leg maps and the transforms of identical leg
    products are then shared, so the curl comes with the gradient at no extra cost, and a list is returned.

    Returns a complex array xbar[L, Lmax + M], L = 0..Lmax, M = -Lmax..Lmax (zero for |M| > L)."""
    many = isinstance(est, (list, tuple))
    ests = list(est) if many else [est]
    if not ests:
        return []
    lmax = ests[0].lmax
    for e in ests[1:]:
        if e.lmax != lmax or not np.array_equal(e.F[:lmax + 1], ests[0].F[:lmax + 1]):
            raise ValueError("the estimators must have the same lmax and filter")
    Lmax = 2 * lmax if Lmax is None else Lmax
    grid = grid or GLGrid(2 * lmax + Lmax, max(lmax, Lmax))
    Xs = spin_components(ests[0], tlm, elm, blm)
    maps_ = {}

    def leg_key(leg):
        return (leg.s,) + tuple((c, np.asarray(w)[:lmax + 1].tobytes()) for c, w in sorted(leg.w.items()))

    def leg_map(leg):
        k = leg_key(leg)
        if k not in maps_:
            if not leg.w:
                maps_[k] = np.zeros(grid.wpix.shape, complex)
            else:
                a = sum(np.asarray(w)[:lmax + 1, None] * Xs[c] for c, w in leg.w.items())
                maps_[k] = grid.synth(a, leg.s)
        return maps_[k]

    # group terms sharing spin and h (one analysis per group); groups of different estimators with the same leg
    # products share the analysis
    work = {}
    for ie, e in enumerate(ests):
        groups = {}
        for t in e.terms:
            h = np.asarray(t.h)[:Lmax + 1]
            h = np.pad(h, (0, Lmax + 1 - len(h)))
            groups.setdefault((t.S, h.tobytes()), [h, []])[1].append(t)
        for (S, _), (h, terms) in groups.items():
            key = (S, tuple(sorted((leg_key(t.A), leg_key(t.B)) for t in terms)))
            work.setdefault(key, [terms, []])[1].append((ie, h))
    outs = [np.zeros((Lmax + 1, 2 * Lmax + 1), complex) for _ in ests]
    for (S, _), (terms, uses) in work.items():
        c = grid.coeffs(sum(leg_map(t.A) * leg_map(t.B) for t in terms), S, Lmax)
        for ie, h in uses:
            outs[ie] += h[:, None] * c
    return outs if many else outs[0]
