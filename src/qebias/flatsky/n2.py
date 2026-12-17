"""
Flat-sky second-order pair bias N2 of the cross spectrum of two quadratic estimators x, y (estimators.Estimator):
the ring of two second-order links whose lens legs are contracted with each other,

  N2u_L = int_{l1} int_{l3} int_q C^pp_q C^pp_|P-q| G_x^{bb'}(l1, l2) conj(Gbar_y^{cc'}(l3, l4))
                                       f2^{bc}(l1, l3; q, P - q) f2^{b'c'}(l2, l4; -q, q - P),

l2 = L - l1, l4 = L - l3, P = l1 - l3, int_l = int d^2l / (2 pi)^2; G is the flat-sky weight of FlatSkyBiases._G and
Gbar_y its symmetrization in the two legs (which accounts for the second pairing of the legs).  N2u is unnormalized:
the bias of the normalized cross spectrum is N2u / (R^x conj(R^y)), times L^4/4 for kappa (or omega).

Second-order response of the sky covariance (spin basis, u_b(l) = exp(-i b phi_l); flat-sky remapping of each spin
component, with the response spectra C, e.g. lensed gradient spectra):
  <X_b(l1) conj(X_c(l3))> contains (1/2) int_q f2^{bc}(l1, l3; q, l1 - l3 - q) phi(q) phi(l1 - l3 - q),
  f2^{bc}(l, l'; q1, q2) = sum_{S in {1, 2}} (-1)^|S| (q1.p_S)(q2.p_S) u_b(l) conj(u_b(p_S)) C^{bc}(p_S) u_c(p_S)
                           conj(u_c(l')),          p_S = l - sum_{k in S} q_k,
which is the spin-basis form of the TEB response of qe.QE.fn (Lewis, Challinor & Hanson 2011 for the gradient
spectra).

Method (as the TEB code of lensing_bispectrum/code/n2p.py, N2PMat).  With l1 = L/2 + s, l3 = L/2 + t on a lattice of
spacing dl, the second lens mode of both links is +-(d - q), d = s - t, and every subset term of f2 is (d - q)_beta
times a product of a function of s and one of t.  At fixed q the (s, t) sum is then a sum of lattice correlations
sum_{s,t} X(s) Y(t) W_{beta delta}(s - t) with kernels W_{beta delta}(d) = (d - q)_beta (d - q)_delta C^pp_{|d - q|},
done with FFTs (16 na^2 per (L, q) for na sky components, plus 3 per q shared by all L).  The lens mode q is
integrated in polar coordinates (Gauss-Legendre in sqrt(q), uniform in angle).

The integrand is symmetric in the two lens modes q and d - q, so the kernel is weighted by 2 a^4 / (a^4 + q^4),
a = |d - q| (partition=4): the lattice then carries mainly the larger lens mode, where C^pp varies slowly, and the
quadrature in q the smaller one.  This leaves the integral unchanged and makes the q quadrature converge much
faster.  Convergence (T, lmax 600, 5 muK-arcmin, L = 300 and 800): nq = (32, 16) agrees with (64, 16) and
(32, 32) to 1e-4; the lattice spacing dl = 30 is within 0.2% of dl = 10 (0.5% at dl = 40).  Only the gradient
response spectra enter (the perpendicular spectra and the second-order descendants of the full non-perturbative
response are not included).
"""
import numpy as np
import ducc0

from .. import config
from ..estimators import COMPS, cov_to_spin
from .biases import FlatSkyBiases


def _interp(a, t):
    """Linear interpolation of the spectrum a (index = multipole; complex allowed) at t >= -1, zero beyond the end."""
    n = len(a) - 1
    tc = np.clip(t, 0, n)
    i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
    f = tc - i
    v = a[i] * (1 - f) + a[np.minimum(i + 1, n)] * f
    return np.where(t <= n, v, 0.0)


class FlatN2:
    """N2 pair bias of estimators x, y on the flat sky.

    Cresp: (lr + 1, 3, 3) TEB response spectra to any lr >= lmax (the intermediate momenta of f2 exceed the CMB
    multipoles; zero beyond lr); clpp: C^phiphi_L.  dl: lattice spacing; shift: a full-sky multipole l is the
    flat-sky wavenumber |l| = l + shift (as FlatSkyBiases); qmax: largest lens mode (default min(lmax + 2000, len(clpp)
    - 1)), applied to both lens modes."""

    def __init__(self, x, y, Cresp, clpp, dl=30.0, shift=0.5, qmax=None, nthreads=None, partition=4):
        self.x, self.y = x, y
        self.lmax = x.lmax
        Cresp = np.asarray(Cresp)
        self.fb = FlatSkyBiases(x, y, np.zeros_like(Cresp[:self.lmax + 1]), Cresp[:self.lmax + 1], shift=shift)
        self.act = self.fb.act
        self.ca = [COMPS[i] for i in self.act]
        self.Cs = cov_to_spin(Cresp)[:, self.act][:, :, self.act]          # (lr + 1, na, na)
        self.clpp = np.asarray(clpp, dtype=float)
        self.qmax = float(qmax or min(self.lmax + 2000.0, len(self.clpp) - 1 - shift))
        self.shift, self.dl = shift, dl
        self.partition = partition
        self._nt = nthreads
        # both weights vanish unless |s|, |t| <= lmax + 1, so |d_x|, |d_y| <= dmax; a period above 2 dmax avoids aliasing
        self.dmax = 2 * (self.lmax + 1 + shift) + dl
        n = ducc0.fft.good_size(int(np.ceil(2 * self.dmax / dl)) + 2)
        self.n = n
        k = np.fft.fftfreq(n, 1.0 / n) * dl
        self.dx, self.dy = np.meshgrid(k, k, indexing="ij")
        self.box = (np.abs(self.dx) <= self.dmax) & (np.abs(self.dy) <= self.dmax)

    @property
    def nt(self):
        return self._nt or config.NTHREADS

    # ---- spectra and phases at arbitrary wavevectors ------------------------------------------------------------
    def _pp(self, r):
        """C^phiphi at the wavenumbers r (cut at qmax)."""
        return np.where(r <= self.qmax, _interp(self.clpp, r - self.shift), 0.0)

    def _ppw(self, a, b):
        """C^phiphi_a times the lens-mode partition weight 2 a^k / (a^k + b^k) (see kernels)."""
        c = self._pp(a)
        if self.partition:
            c = c * 2 / (1 + (b / np.maximum(a, 1e-30)) ** self.partition)
        return c

    def _u(self, px, py):
        """u_b = exp(-i b phi_p) for the active components: (na, npts)."""
        r = np.hypot(px, py)
        e = np.where(r > 0, (px - 1j * py) / np.where(r > 0, r, 1.0), 1.0)
        return np.array([e ** b for b in self.ca])

    def _M(self, px, py):
        """conj(u_b(p)) C^{bc}(p) u_c(p): (na, na, npts)."""
        t = np.hypot(px, py) - self.shift
        na = len(self.act)
        C = np.zeros((na, na, len(t)), complex)
        for i in range(na):
            for j in range(na):
                if np.any(self.Cs[:, i, j]):
                    C[i, j] = _interp(self.Cs[:, i, j], t)
        u = self._u(px, py)
        return np.conj(u)[:, None] * C * u[None, :]

    def f2(self, l, lp, q1, q2):
        """f2^{bc}(l, l'; q1, q2) (vectors of shape (2, npts), q1 + q2 = l - l'), for tests: (na, na, npts)."""
        out = 0.0
        ul, ulp = self._u(*l), self._u(*lp)
        for S in ((), (0,), (1,), (0, 1)):
            p = l - sum((q1, q2)[k] for k in S) if S else l
            fac = (-1.0) ** len(S) * (q1[0] * p[0] + q1[1] * p[1]) * (q2[0] * p[0] + q2[1] * p[1])
            out = out + fac * ul[:, None] * self._M(*p) * np.conj(ulp)[None, :]
        return out

    # ---- per-L set-up -----------------------------------------------------------------------------------------
    def _prep(self, L):
        fb, n, dl = self.fb, self.n, self.dl
        idx, p1, p2 = fb._points(L, dl, n)
        Gx = fb._G(self.x, L, p1, p2)
        Gy = fb._G(self.y, L, p1, p2)
        Gys = fb._G(self.y, L, p2, p1)                                  # G_y(l4, l3)
        gy = np.conj(0.5 * (Gy + np.swapaxes(Gys, 0, 1)))
        keep = np.flatnonzero(np.abs(Gx).sum((0, 1)) + np.abs(gy).sum((0, 1)) > 0)
        P = dict(idx=idx[keep], gx=Gx[..., keep], gy=gy[..., keep])
        l1 = np.array([p1["x"][keep], p1["y"][keep]])
        l2 = np.array([p2["x"][keep], p2["y"][keep]])
        P.update(l1=l1, l2=l2, u1=self._u(*l1), u2=self._u(*l2), M1=self._M(*l1), M2=self._M(*l2))
        # q-independent X4 (x side) and Y1 (y side); with l3, l4 = l1, l2 on the same points
        P["X4"] = P["gx"] * P["u1"][:, None] * P["u2"][None, :]
        P["Y1"] = P["gy"] * np.conj(P["u1"])[:, None] * np.conj(P["u2"])[None, :]
        P["X4h"] = self._fft(P["idx"], P["X4"][None], inverse=True)[0]
        P["Y1h"] = self._fft(P["idx"], P["Y1"][None])[0]
        return P

    def _fft(self, idx, a, inverse=False):
        """Values (k, na, na, npts) on the points idx -> their 2D FFTs (k, na, na, n, n); inverse=True gives
        sum_s a(s) exp(+i k.s) (for the x side of the correlations)."""
        n = self.n
        sh = a.shape[:-1]
        out = np.zeros(sh + (n * n,), complex)
        out[..., idx] = a
        out = out.reshape(sh + (n, n))
        return ducc0.fft.c2c(out, axes=(-2, -1), forward=not inverse, nthreads=self.nt, inorm=0)

    def kernels(self, q):
        """FFTs of W_xx, W_xy, W_yy at the lens mode q.  With partition = k > 0 the kernel is multiplied by
        2 a^k / (a^k + |q|^k), a = |d - q|: the integrand is symmetric in the two lens modes, so this leaves the
        integral unchanged while the lattice samples only the larger mode (C^pp a^2 grows as a^-2 at small a, which
        the lattice resolves poorly) and the quadrature in q, which is fine at small q, takes the smaller."""
        ex, ey = self.dx - q[0], self.dy - q[1]
        c = np.where(self.box, self._ppw(np.hypot(ex, ey), np.hypot(*q)), 0.0)
        W = np.array([ex * ex * c, ex * ey * c, ey * ey * c]).astype(complex)
        return ducc0.fft.c2c(W, axes=(-2, -1), forward=True, nthreads=self.nt)

    def _sides(self, P, q, sgn):
        """F_beta (s side) and H_beta (t side) of one link as (2, na, na, npts) arrays: link A (sgn = +1:
        f2(l1, l3; q, d - q)) or link B (sgn = -1: f2(l2, l4; -q, q - d)); l3, l4 run over the same points as l1, l2."""
        la, Ma, ua = (P["l1"], P["M1"], P["u1"]) if sgn > 0 else (P["l2"], P["M2"], P["u2"])
        qx, qy = q
        # s side: p = la (S = {}, +) and p = la - sgn q (S = {1}, -);  t side: p = lb + sgn q (S = {2}, -), p = lb (+)
        F, H = 0.0, 0.0
        for sign, p, M in ((1.0, la, Ma), (-1.0, la - sgn * np.asarray(q)[:, None], None)):
            M = self._M(*p) if M is None else M
            w = sign * (qx * p[0] + qy * p[1])
            F = F + (w * p)[:, None, None, :] * M[None]
        F = ua[None, :, None, :] * F
        for sign, p, M in ((-1.0, la + sgn * np.asarray(q)[:, None], None), (1.0, la, Ma)):
            M = self._M(*p) if M is None else M
            w = sign * (qx * p[0] + qy * p[1])
            H = H + (w * p)[:, None, None, :] * M[None]
        H = H * np.conj(ua)[None, None, :, :]
        return F, H

    def ring(self, L, q, P=None, Wh=None):
        """sum over the lattice points s, t of the integrand at the lens mode q (without the measure)."""
        P = P or self._prep(L)
        Wh = self.kernels(q) if Wh is None else Wh
        FA, HA = self._sides(P, q, 1)
        FB, HB = self._sides(P, q, -1)
        gx, gy, u1, u2 = P["gx"], P["gy"], P["u1"], P["u2"]
        cu1, cu2 = np.conj(u1), np.conj(u2)
        ein = np.einsum
        # X1_{bd, cc'} = sum gx^{bb'} FA_{b,bc} FB_{d,b'c'}           Y1_{cc'} = gy^{cc'} cu_c(l3) cu_c'(l4)
        X1 = ein("ijn,bicn,djkn->bdckn", gx, FA, FB).reshape(4, *gx.shape)
        # X2_{b, cb'} = sum_b gx^{bb'} FA_{b,bc} u_b'(l2)              Y2_{d, cb'} = sum_c' gy^{cc'} cu_c(l3) HB_{d,b'c'}
        X2 = ein("ijn,bicn,jn->bcjn", gx, FA, u2)
        Y2 = ein("ckn,cn,djkn->dcjn", gy, cu1, HB)
        # X3_{d, bc'} = sum_b' gx^{bb'} u_b(l1) FB_{d,b'c'}           Y3_{b, bc'} = sum_c gy^{cc'} HA_{b,bc} cu_c'(l4)
        X3 = ein("ijn,in,djkn->dikn", gx, u1, FB)
        Y3 = ein("ckn,bicn,kn->bikn", gy, HA, cu2)
        # X4_{bb'} = gx^{bb'} u_b(l1) u_b'(l2)                          Y4_{bd, bb'} = sum gy^{cc'} HA_{b,bc} HB_{d,b'c'}
        Y4 = ein("ckn,bicn,djkn->bdijn", gy, HA, HB).reshape(4, *gy.shape)
        idx = P["idx"]
        cX1 = self._fft(idx, X1, inverse=True)
        cX2, cX3 = self._fft(idx, X2, inverse=True), self._fft(idx, X3, inverse=True)
        hY2, hY3, hY4 = self._fft(idx, Y2), self._fft(idx, Y3), self._fft(idx, Y4)
        X4h, Y1h = P["X4h"], P["Y1h"]
        acc = {}
        for b in range(2):
            for d in range(2):
                acc[b, d] = ((cX1[2 * b + d] * Y1h).sum((0, 1)) + (cX2[b] * hY2[d]).sum((0, 1))
                             + (cX3[d] * hY3[b]).sum((0, 1)) + (X4h * hY4[2 * b + d]).sum((0, 1)))
        tot = Wh[0] * acc[0, 0] + Wh[1] * (acc[0, 1] + acc[1, 0]) + Wh[2] * acc[1, 1]
        return complex(tot.sum()) / self.n ** 2

    def ring_direct(self, L, q):
        """Brute-force double sum over the lattice points (small lattices only), with f2 from FlatN2.f2."""
        P = self._prep(L)
        l1, l2, gx, gy = P["l1"], P["l2"], P["gx"], P["gy"]
        q = np.asarray(q, float)
        tot = 0.0
        for i in range(l1.shape[1]):
            s1, s2 = l1[:, i:i + 1], l2[:, i:i + 1]
            d = s1 - l1                                             # P = l1 - l3 for all l3
            qq = np.broadcast_to(q[:, None], d.shape)
            fa = self.f2(np.broadcast_to(s1, d.shape), l1, qq, d - qq)
            fb = self.f2(np.broadcast_to(s2, d.shape), l2, -qq, qq - d)
            c = self._ppw(np.hypot(*(d - qq)), np.hypot(*q))
            tot += np.einsum("ij,ckn,icn,jkn,n->", gx[:, :, i], gy, fa, fb, c)
        return complex(tot)

    def N2u(self, Ls, nq=(32, 16), qmin=2.0, quadrant=None, verbose=False):
        """Unnormalized N2 at the integer multipoles Ls (complex array).  nq: (radial Gauss-Legendre nodes in sqrt(q),
        angular nodes over the full circle, a multiple of 4).  quadrant: integrate one quadrant of q using the
        reflections q_y -> -q_y and q_x -> -q_x (with L reversed), which hold for parity-even or parity-odd pairs
        of estimators of the same kind (e.g. lensing x lensing, curl x curl); None checks them at one q per L."""
        Ls = np.atleast_1d(Ls)
        nr, nphi = nq
        if nphi % 4:
            raise ValueError("the angular node count must be a multiple of 4")
        xg, wg = np.polynomial.legendre.leggauss(nr)
        a, b = np.sqrt(qmin), np.sqrt(self.qmax)
        tq = 0.5 * (b - a) * (xg + 1) + a
        rq, wr = tq ** 2, 0.5 * (b - a) * wg * 2 * tq ** 3             # q dq = 2 t^3 dt
        phis = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        preps = {L: self._prep(int(L)) for L in Ls}
        quad = {}
        for L in Ls:
            if quadrant is None:
                r0 = rq[nr // 2]
                qs = [r0 * np.array([np.cos(p), np.sin(p)]) for p in (0.37, -0.37, np.pi - 0.37)]
                v = [self.ring(int(L), qv, preps[L]) for qv in qs]
                quad[L] = abs(v[1] - v[0]) < 1e-8 * abs(v[0]) and abs(v[2] - v[0]) < 1e-8 * abs(v[0])
            else:
                quad[L] = bool(quadrant)
        out = np.zeros(len(Ls), complex)
        for ir, (r, w) in enumerate(zip(rq, wr)):
            cq = self._pp(r)
            if cq == 0:
                continue
            for ip, ph in enumerate(phis):
                inq = ph < np.pi / 2
                if not inq and all(quad.values()):
                    continue
                qv = r * np.array([np.cos(ph), np.sin(ph)])
                Wh = self.kernels(qv)
                for iL, L in enumerate(Ls):
                    if quad[L] and not inq:
                        continue
                    out[iL] += (4 if quad[L] else 1) * w * (2 * np.pi / nphi) * cq * self.ring(int(L), qv, preps[L], Wh)
            if verbose:
                print(f"  q = {r:.0f} done", flush=True)
        # measures: (dl^2 / (2 pi)^2)^2 for s, t and 1 / (2 pi)^2 for q
        return out * (self.dl ** 2 / (2 * np.pi) ** 2) ** 2 / (2 * np.pi) ** 2
