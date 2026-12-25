"""
Flat-sky N^(3/2): the biases of the power spectrum of two reconstructions x, y (estimators.Estimator) of first order in the
bispectrum B of the lensing potential, <phi(q1) phi(q2) phi(q3)> = (2 pi)^2 delta(q1 + q2 + q3) B(q1, q2, q3) (Boehm, Schmittfull
& Sherwin 2016 [1605.01392]; Beck, Fabbian & Errard 2018 [1806.01216]; Fabbian, Lewis & Beck 2019 [1906.08760]), with the
non-perturbative responses f (first order) and f2 (second order) of flatsky.bispectrum and flatsky.n2.  There are two terms:

  mean  one estimator responds at first and the other at second order (FlatKernels.N32_M),
          R_x conj(m_y) + m_x conj(R_y),    m_x(L) = (1/2) int_q R2u_x(L; q, L - q) B(L, q, |L - q|);
  pair  the ring of one first-order and one second-order link (FlatN32), with P = l1 - l3 the lens mode of the first,
          2 int_{l1} int_{l3} int_q G_x^{bb'}(l1, l2) conj(Gbar_y^{cc'}(l3, l4)) f^{bc}(l1, l3) f2^{b'c'}(l2, l4; -q, q - P)
              B(P, q, |P - q|),            l2 = L - l1, l4 = L - l3
        (the factor of 2 for the ring with the two links exchanged, which is equal as both weights are symmetrized).

Terms with a link of third order only change the isotropic spectra (the lensed spectra of N0), so RDN0 removes them, but it
does not remove the mean and pair terms.

Method of the pair term.  The integrand is steep in each of the three lens modes P, q, P - q where that mode is small, so the
integral is divided with the weights m_i^-4 / sum_j m_j^-4 of the three lengths m_i, and the smallest mode is always
integrated in polar coordinates, with the others on a lattice:

  q (or P - q, equal by symmetry) smallest:  as FlatN2, for each q a sum of lattice correlations in d = l1 - l3 = P, with the
      kernels d_a (d - q)_b B(|d|, |q|, |d - q|);
  P smallest:  for each P the loop over q of f2 is a correlation of the kernel q_a (P - q)_b B(P, |q|, |P - q|) with the
      second-derivative tensor H_ab of the CMB, done with FFTs for all l2 (and shared by all L); the sum over l2 is direct.
"""
import copy
from concurrent.futures import ThreadPoolExecutor

import ducc0
import numpy as np

from .. import wigner
from ..estimators import cov_to_spin
from .biases import _check_Ls, _spin_conj_sign
from .n2 import FlatN2, _interp


def phi_bispectrum(B, norm="kappa", shift=0.5, qmin=0.0, qmax=np.inf):
    """The function b(q1, q2, q3) of three wavenumbers (arrays that broadcast) that gives the bispectrum of phi, zero unless
    all are in [qmin, qmax], from B(L1, L2, L3), a function of arrays of (non-integer) multipoles L = q - shift that returns the
    bispectrum of the convergence (norm="kappa"), of phi ("phi") or of the deflection ("deflection")."""
    from ..reconstruction import field_norm
    field_norm(1.0, norm, "lens")                               # (checks norm)

    def b(q1, q2, q3):
        q = np.broadcast_arrays(*(np.asarray(x, float) for x in (q1, q2, q3)))
        ok = np.logical_and.reduce([(x >= qmin) & (x <= qmax) & (x > shift) for x in q])
        out = np.zeros(ok.shape)
        L = [x[ok] - shift for x in q]
        if len(L[0]):
            v = np.asarray(B(*L))
            if np.iscomplexobj(v) or v.shape != L[0].shape or not np.all(np.isfinite(v)):
                raise ValueError("the bispectrum must return a finite real array of the shape of its arguments")
            out[ok] = v / np.prod([field_norm(x, norm, "lens") for x in L], axis=0)
        return out
    return b


class TabulatedBispectrum:
    """Interpolation of a slow symmetric bispectrum B(L1, L2, L3) (a function of one-dimensional arrays): tabulated for the
    sides a <= b <= c in ln a, ln b and (c - b) / a, with n points in each from Lmin to Lmax, times (a b c)^slope to reduce the
    variation, and interpolated with cubic splines.  Zero outside [Lmin, Lmax] and off the triangle inequality."""

    def __init__(self, B, Lmax, Lmin=1.5, n=(56, 56, 17), slope=1.0):
        from scipy.ndimage import spline_filter
        if not 0 < Lmin < Lmax or min(n) < 4:
            raise ValueError("need 0 < Lmin < Lmax and at least 4 points in each direction")
        self.Lmin, self.Lmax, self.n, self.slope = float(Lmin), float(Lmax), tuple(int(i) for i in n), float(slope)
        la, lb = (np.linspace(np.log(Lmin), np.log(Lmax), i) for i in self.n[:2])
        a, b, u = np.meshgrid(np.exp(la), np.exp(lb), np.linspace(0, 1, self.n[2]), indexing="ij")
        # the points with a > b are only used by the splines next to the diagonal a = b: the triangles (b, a, a + u b) are the
        # continuation, not smooth across it in general, but continuous
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        c = hi + u * lo
        v = np.asarray(B(lo.ravel(), hi.ravel(), c.ravel()), float).reshape(a.shape) * (lo * hi * c) ** self.slope
        if not np.all(np.isfinite(v)):
            raise ValueError("the bispectrum is not finite on the table")
        self._c = spline_filter(v, order=3, mode="nearest")

    def __call__(self, L1, L2, L3):
        from scipy.ndimage import map_coordinates
        s = np.sort(np.stack(np.broadcast_arrays(*(np.asarray(x, float) for x in (L1, L2, L3)))), axis=0)
        a, b, c = s
        ok = (a >= self.Lmin * (1 - 1e-12)) & (c <= self.Lmax * (1 + 1e-12)) & (c - b <= a * (1 + 1e-9) + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = [np.log(x / self.Lmin) / np.log(self.Lmax / self.Lmin) * (n - 1) for x, n in zip((a, b), self.n)]
            u = np.clip((c - b) / a, 0, 1) * (self.n[2] - 1)
        out = np.zeros(a.shape)
        if np.any(ok):
            out[ok] = map_coordinates(self._c, [f[0][ok], f[1][ok], u[ok]], order=3, mode="nearest", prefilter=False
                                      ) / (a * b * c)[ok] ** self.slope
        return out


class FlatN32(FlatN2):
    """The pair term of N^(3/2) of the power spectrum of estimators x, y.  bispectrum: B(L1, L2, L3) of the lenses, symmetric, a
    function of arrays of multipoles, in the normalization bnorm (phi_bispectrum); it is evaluated at about 10^5 triangles
    for each lens mode: tabulate a slow one with TabulatedBispectrum.  Cperp: perpendicular gradient spectra of the first-order
    response.  The others are the arguments of FlatN2: lens modes outside [qmin, qmax] are dropped.  The defaults (dl = lmax / 70,
    at most 40, and nq = (24, 12) of N32u) are within 1% of finer grids (T and EB, lmax 1500, L = 100 to 1200)."""

    def __init__(self, x, y, Cresp, bispectrum, bnorm="kappa", Cperp=None, dl=None, shift=0.5, qmax=None, qmin=2.0,
                 nthreads=None, gradgrad=None):
        qmax = float(x.lmax + 2000.0 if qmax is None else qmax)
        dl = min(40.0, x.lmax / 70) if dl is None else dl
        super().__init__(x, y, Cresp, np.zeros(int(qmax) + 2), dl=dl, shift=shift, qmax=qmax, nthreads=nthreads, qmin=qmin,
                         gradgrad=gradgrad)
        if self.qmin <= shift:
            raise ValueError(f"need qmin > {shift}")
        self.B = phi_bispectrum(bispectrum, bnorm, shift, self.qmin, self.qmax)
        self.Cps = None
        if Cperp is not None and np.any(Cperp):
            if len(Cperp) < self.lmax + 1:
                raise ValueError(f"Cperp ends at {len(Cperp) - 1} < lmax = {self.lmax}")
            self.Cps = cov_to_spin(np.asarray(Cperp)[:self.lmax + 1])[:, self.act][:, :, self.act]
        self._Hhat = None

    # ---- the integrand ------------------------------------------------------------------------------------------
    @staticmethod
    def _weights(P, q, a):
        """The shares of the regions where P, and where q or a, is the smallest of the three lens modes."""
        with np.errstate(divide="ignore", invalid="ignore"):
            wP = 1 / (1 + (P / q) ** 4 + (P / a) ** 4)
        wP = np.where((q > 0) & (a > 0), np.nan_to_num(wP), 0.0)
        return wP, 1 - wP

    def _first(self, l):
        """V_a^{bc}(l) = l_a M^{bc}(l) + lperp_a Mperp^{bc}(l) at l (2, npts), with which the first-order response of
        <X_b(l) conj(X_c(l'))> to phi(P), P = l - l', is f = u_b(l) P_a [V_a(l) - V_a(l')] conj(u_c(l'))."""
        V = l[:, None, None] * self._M(*l)[None]
        if self.Cps is not None:
            t = np.clip(np.hypot(*l) - self.shift, 0, self.lmax)
            i = np.minimum(t.astype(int), max(self.lmax - 1, 0))
            f = t - i
            C = np.moveaxis(self.Cps[i] * (1 - f)[:, None, None] + self.Cps[np.minimum(i + 1, self.lmax)] * f[:, None, None], 0, -1)
            u = self._u(*l)
            V = V + np.stack([-l[1], l[0]])[:, None, None] * (np.conj(u)[:, None] * C * u[None])[None]
        return V

    def f1(self, l, lp):
        """First-order response f^{bc}(l, l') of <X_b(l) conj(X_c(l'))> to phi(l - l') (vectors (2, npts)): (na, na, npts)."""
        v = np.einsum("an,abcn->bcn", l - lp, self._first(l) - self._first(lp))
        return self._u(*l)[:, None] * v * np.conj(self._u(*lp))[None]

    def pair_direct(self, L, q):
        """Brute-force lattice sums (small lattices only, for tests) of the two regions at one polar mode q: as ring32 and ring_P."""
        P = self._prep(L)
        l1, l2, gx, gy = P["l1"], P["l2"], P["gx"], P["gy"]
        q = np.asarray(q, float)[:, None]
        nq = np.hypot(*q)
        tot = 0.0
        for i in range(l1.shape[1]):
            s1, s2 = l1[:, i:i + 1] + 0 * l1, l2[:, i:i + 1] + 0 * l1
            d = s1 - l1
            r, a = np.hypot(*d), np.hypot(*(d - q))
            w = self._weights(r, nq, a)
            # (the share of q being the smallest is half of that of q or a on average: the symmetric 2 w_q)
            wq = 2 * w[1] * a ** 4 / (a ** 4 + nq ** 4)
            tot += np.einsum("ij,ckn,icn,jkn,n->", gx[:, :, i], gy, self.f1(s1, l1), self.f2(s2, l2, -q + 0 * d, q - d),
                             wq * self.B(r, nq, a))
        # P = q fixed, the other lens modes on the lattice P / 2 + k
        n, dl = self.n_P, self.dl
        k = np.stack([x.ravel() for x in np.meshgrid(*[np.fft.fftfreq(n, 1 / n) * dl] * 2, indexing="ij")])
        pts = self._points_P(q[:, 0])
        l2, l4, gx, gy = pts["l2"], pts["l4"], *self._weights_P(L, pts)
        l1 = np.array([L + self.shift, 0.0])[:, None] - l2
        f1 = self.f1(l1, l1 - q)
        qq = q / 2 + k
        r, a = np.hypot(*qq), np.hypot(*(q - qq))
        w = self._weights(nq, r, a)[0] * self.B(nq, r, a)
        ok = w != 0
        J = np.stack([np.sum(self.f2(l2[:, i:i + 1] + 0 * qq[:, ok], l4[:, i:i + 1] + 0 * qq[:, ok], -qq[:, ok], qq[:, ok] - q)
                             * w[ok], -1) for i in range(l2.shape[1])], -1)
        return complex(tot), complex(np.einsum("ijn,ckn,icn,jkn->", gx, gy, f1, J))

    # ---- region where q (or P - q) is the smallest ------------------------------------------------------------------
    def _prep(self, L):
        P = super()._prep(L)
        for k in ("X4h_self", "X4h_canon", "Y1h_self", "Y1h_canon", "X4h", "Y1h"):        # (of the other ring)
            P.pop(k, None)
        P.update(M1=self._Htab(P["l1"]), M2=self._Htab(P["l2"]))
        u1, u2 = P["u1"], P["u2"]
        V = self._first(P["l1"])
        P["FA"] = u1[None, :, None] * V                                    # f = P_a [FA_a(l1) conj(u(l3)) + u(l1) HA_a(l3)]
        P["HA"] = -V * np.conj(u1)[None, None]
        P["GA"] = np.einsum("ijn,aicn->acjn", P["gx"], P["FA"])
        P["Y4a"] = np.einsum("ckn,aicn->aikn", P["gy"], P["HA"])
        na = len(self.act)
        # spin pairs to transform: with real skies the pairs (b, b') and (-b, -b') are conjugate, up to the signs of the weights
        pairs, sign = [(i, j, 1.0) for i in range(na) for j in range(na)], None
        if P["use_spin_red"] and (self.Cps is None or self._conj(self.Cps)):
            sign = P["sig_x"] * P["sig_y"]
            pairs = [(i, j, 1.0) for i, j in self.self_pairs] + [(i, j, 2.0) for i, j in self.canon_pairs]
        P["pairs"], P["sign"] = pairs, sign
        ii, jj = [p[0] for p in pairs], [p[1] for p in pairs]
        P["ij"] = ii, jj
        P["X4h"] = self._fft(P["idx"], (P["gx"] * u1[:, None] * u2[None])[ii, jj], inverse=True)
        P["Y1h"] = self._fft(P["idx"], (P["gy"] * np.conj(u1)[:, None] * np.conj(u2)[None])[ii, jj])
        P["X3h"] = P["Y3h"] = None
        return P

    def _conj(self, C):
        f = C[:, self.neg_act][:, :, self.neg_act]
        return np.max(np.abs(f - np.conj(C)), initial=0.0) <= 1e-11 * np.max(np.abs(C), initial=0.0)

    def kernels32(self, q):
        """FFTs (2, 2, n, n) of the lattice kernels d_a (d - q)_b B(|d|, |q|, |d - q|) times the share of the region."""
        nq = float(np.hypot(*q))
        ex, ey = self.dx - q[0], self.dy - q[1]
        r, a = np.hypot(self.dx, self.dy), np.hypot(ex, ey)
        c = np.zeros_like(r)
        ok = self.box & (r > 0) & (a > 0)
        r, a = r[ok], a[ok]
        c[ok] = self.B(r, nq, a) * 2 * self._weights(r, nq, a)[1] * a ** 4 / (a ** 4 + nq ** 4)
        W = np.stack([np.stack([d * e * c for e in (ex, ey)]) for d in (self.dx, self.dy)])
        return ducc0.fft.c2c(W.astype(complex), axes=(-2, -1), forward=True, nthreads=self.nt, inorm=0)

    def ring32(self, L, q, P=None, Wh=None):
        """Lattice sum over l1 and l3 at the lens mode q (without the measure)."""
        P = P or self._prep(L)
        Wh = self.kernels32(q) if Wh is None else Wh
        FB, HB = self._sides(P, q, -1)
        gx, gy, u1, u2, idx = P["gx"], P["gy"], P["u1"], P["u2"], P["idx"]
        ii, jj = P["ij"]
        ein = np.einsum
        X1 = ein("acjn,bjkn->abckn", P["GA"], FB)[:, :, ii, jj]                     # f1 and f2 on the side of l1
        Y2 = ein("ckn,cn,bjkn->bcjn", gy, np.conj(u1), HB)[:, ii, jj]               # f1 on that of l1, f2 on that of l3
        X2 = (P["GA"] * u2)[:, ii, jj]
        X3 = ein("ijn,in,bjkn->bikn", gx, u1, FB)[:, ii, jj]                        # f1 on that of l3, f2 on that of l1
        Y3 = (P["Y4a"] * np.conj(u2))[:, ii, jj]
        Y4 = ein("aikn,bjkn->abijn", P["Y4a"], HB)[:, :, ii, jj]
        tot = 0.0
        if P["X3h"] is None:                                    # (independent of q)
            P["X3h"], P["Y3h"] = self._fft(idx, X2, inverse=True), self._fft(idx, Y3)
        hX2, hY3 = P["X3h"], P["Y3h"]
        hX1, hY2, hX3, hY4 = (self._fft(idx, X1, True), self._fft(idx, Y2), self._fft(idx, X3, True), self._fft(idx, Y4))
        for p, (_, _, m) in enumerate(P["pairs"]):
            v = 0.0
            for a in range(2):
                for b in range(2):
                    v += np.sum(Wh[a, b] * (hX1[a, b, p] * P["Y1h"][p] + hX2[a, p] * hY2[b, p] + hX3[b, p] * hY3[a, p]
                                            + P["X4h"][p] * hY4[a, b, p]))
            tot += v if m == 1 else (2 * v.real if P["sign"] == 1 else 2j * v.imag)
        return complex(tot) / self.n ** 2

    # ---- region where P is the smallest ------------------------------------------------------------------------------
    @property
    def n_P(self):
        """Side of the lattice of q - P / 2: the CMB modes l2 + q reach lmax + qmax."""
        top = self.lmax + 1 + self.shift + min(self.qmax, self._lr + self.lmax) + 2 * self.dl
        return ducc0.fft.good_size(int(np.ceil(2 * top / self.dl)) + 1)

    @property
    def _lr(self):
        return len(self.Cs if self._Hs is None else self._Hs) - 1

    def _points_P(self, P):
        """The lattice points p (offset by half a cell) of l2 = p - P / 2, l4 = p + P / 2, both in the band."""
        n, dl = self.n_P, self.dl
        k = (np.fft.fftfreq(n, 1 / n) + 0.5) * dl
        px, py = (x.ravel() for x in np.meshgrid(k, k, indexing="ij"))
        top = self.lmax + 0.5 + self.shift + dl / 2
        ok = np.flatnonzero((np.hypot(px - P[0] / 2, py - P[1] / 2) < top) & (np.hypot(px + P[0] / 2, py + P[1] / 2) < top))
        p = np.stack([px[ok], py[ok]])
        h = np.asarray(P)[:, None] / 2
        return dict(idx=ok, l2=p - h, l4=p + h)

    def _point(self, l):
        r = np.hypot(*l)
        return dict(x=l[0], y=l[1], t=r - self.shift, w=self.dl, e=np.where(r > 0, (l[0] + 1j * l[1]) / np.where(r > 0, r, 1.0), 1.0))

    def _weights_P(self, L, pts):
        """G_x(l1, l2) and conj(Gbar_y(l3, l4)) at the points (symmetrized in the legs)."""
        Lv = np.array([L + self.shift, 0.0])[:, None]
        p = [self._point(l) for l in (Lv - pts["l2"], pts["l2"], Lv - pts["l4"], pts["l4"])]
        top = self.lmax + 0.5 + self.dl / 2
        out = []
        for est, a, b in ((self.x, p[0], p[1]), (self.y, p[2], p[3])):
            ok = np.flatnonzero((a["t"] > -1) & (a["t"] < top) & (b["t"] > -1) & (b["t"] < top))
            a, b = ({k: v[ok] if np.ndim(v) else v for k, v in x.items()} for x in (a, b))
            G = np.zeros((len(self.act),) * 2 + (pts["l2"].shape[1],), complex)
            G[..., ok] = 0.5 * (self.fb._G(est, L, a, b) + np.swapaxes(self.fb._G(est, L, b, a), 0, 1))
            out.append(G)
        return out[0], np.conj(out[1])

    def _H_lattice(self):
        """FFTs of H_xx, H_xy, H_yy (3, na, na, n, n) on the lattice p, conjugated for the correlations."""
        if self._Hhat is None:
            n, dl = self.n_P, self.dl
            k = (np.fft.fftfreq(n, 1 / n) + 0.5) * dl
            p = np.stack([x.ravel() for x in np.meshgrid(k, k, indexing="ij")])
            H = self._tensor(p)
            na = len(self.act)
            self._Hhat = ducc0.fft.c2c(H.reshape(3, na, na, n, n), axes=(-2, -1), forward=False, nthreads=self.nt, inorm=2)
        return self._Hhat

    def _tensor(self, p):
        """H_xx, H_xy, H_yy at p (2, npts): (3, na, na, npts)."""
        tab = self._Htab(p)
        if tab[0] == "exact":
            return np.stack(tab[1:])
        return np.stack([p[0] * p[0], p[0] * p[1], p[1] * p[1]])[:, None, None] * tab[2][None]

    def loop_P(self, P):
        """The loop over q of the second-order link at fixed P: its points (_points_P) and J^{b'c'}(l2) = sum_q f2^{b'c'}(l2, l4;
        -q, q - P) B(P, q, |P - q|) times the share of the region (without the measure)."""
        P = np.asarray(P, float)
        n, dl = self.n_P, self.dl
        k = np.fft.fftfreq(n, 1 / n) * dl
        kx, ky = np.meshgrid(k, k, indexing="ij")
        qx, qy, ax, ay = P[0] / 2 + kx, P[1] / 2 + ky, P[0] / 2 - kx, P[1] / 2 - ky
        r, a, nP = np.hypot(qx, qy), np.hypot(ax, ay), float(np.hypot(*P))
        c = self._weights(nP, r, a)[0]
        ok = c > 0
        c[ok] *= self.B(nP, r[ok], a[ok])
        W = np.stack([qx * ax * c, (qx * ay + qy * ax) * c, qy * ay * c])           # contracted with H_xx, H_xy, H_yy
        pts = self._points_P(P)
        # the terms H(l2 + q) and H(l4 - q) are equal by the symmetry q <-> P - q of the lattice
        Wh = ducc0.fft.c2c(W.astype(complex), axes=(-2, -1), forward=True, nthreads=self.nt, inorm=0)
        na = len(self.act)
        T = np.einsum("axy,aijxy->ijxy", Wh, self._H_lattice())
        T = ducc0.fft.c2c(T, axes=(-2, -1), forward=True, nthreads=self.nt, inorm=0).reshape(na, na, -1)[..., pts["idx"]]
        J = np.einsum("a,aijn->ijn", W.sum((1, 2)), self._tensor(pts["l2"]) + self._tensor(pts["l4"])) - 2 * T
        return pts, self._u(*pts["l2"])[:, None] * J * np.conj(self._u(*pts["l4"]))[None]

    def ring_P(self, L, P, loop=None):
        """Lattice sums over l2 and q at the first-order lens mode P (without the measure)."""
        pts, J = loop or self.loop_P(P)
        gx, gy = self._weights_P(L, pts)
        ok = np.flatnonzero(np.any(gx != 0, (0, 1)) & np.any(gy != 0, (0, 1)))
        Lv = np.array([L + self.shift, 0.0])[:, None]
        l1, l3 = Lv - pts["l2"][:, ok], Lv - pts["l4"][:, ok]
        return complex(np.einsum("ijn,ckn,icn,jkn->", gx[..., ok], gy[..., ok], self.f1(l1, l3), J[..., ok]))

    # ---- driver ---------------------------------------------------------------------------------------------------------
    def N32u(self, Ls, nq=(24, 12), half=None):
        """Unnormalized pair term at the integer multipoles Ls (complex array).  nq: polar grid of the smallest lens mode
        (Gauss-Legendre points in sqrt(q), angles over the circle, a multiple of 4); half: use the reflection q_y -> -q_y
        to do half of the circle, for pairs of estimators of the same parity; None checks it."""
        Ls = _check_Ls(Ls)
        if len(Ls) == 0 or not self.act:
            return np.zeros(len(Ls), complex)
        nr, nphi = nq
        if nphi % 4 or nphi < 4:
            raise ValueError("the angular node count must be a multiple of 4")
        xg, wg = wigner.gl_unit(nr)
        a, b = np.sqrt(self.qmin), np.sqrt(self.qmax)
        tq = 0.5 * (b - a) * (xg + 1) + a
        rq, wr = tq ** 2, 0.5 * (b - a) * wg * 2 * tq ** 3 * 2 * np.pi / nphi
        preps = {L: self._prep(L) for L in Ls}
        self._H_lattice()
        if half is None:
            r0 = rq[nr // 2]
            v = [[self.ring32(L, r0 * np.array([np.cos(p), np.sin(p)]), preps[L]) for p in (0.37, -0.37)] for L in Ls]
            half = all(abs(x - y) <= 1e-8 * max(abs(x), 1e-300) for x, y in v)
        for L in Ls:                                            # (filled before the threads share it)
            if preps[L]["X3h"] is None:
                self.ring32(L, np.array([rq[0], 0.0]), preps[L])
        phis = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        modes = [(r, w * (2 if half else 1), ph) for r, w in zip(rq, wr) for ph in phis if not half or ph < np.pi]
        meas = self.dl ** 2 / (2 * np.pi) ** 2

        def work(modes_):
            m = copy.copy(self)                        # its own work buffers; the rest is only read
            m._buf_c, m._buf_r, m._nt = {}, {}, 1
            out = np.zeros(len(Ls), complex)
            for r, w, ph in modes_:
                q = r * np.array([np.cos(ph), np.sin(ph)])
                Wh, loop = m.kernels32(q), m.loop_P(q)
                out += [w * (m.ring32(L, q, preps[L], Wh) + m.ring_P(L, q, loop)) for L in Ls]
            return out
        nt = max(1, min(self.nt, len(modes)))
        if nt > 1:
            with ThreadPoolExecutor(nt) as pool:
                out = sum(pool.map(work, [modes[i::nt] for i in range(nt)]))
        else:
            out = work(modes)
        return 2 * out * meas ** 2 / (2 * np.pi) ** 2
