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
import ctypes
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import ducc0
import numpy as np

from .. import config, wigner
from ..estimators import cov_to_spin
from ..lens_bispectrum import LensBispectrum
from ._clib import call
from .biases import _spin_conj_sign
from .n2 import FlatN2, _ptr


def _sums32(W, X16s, Y1s, X4s, Y46s, X2s, Y3s):
    """Fused C/SIMD lattice sums for FlatN32.ring32 sharing W = (W_00, W_01, W_10, W_11) (4, nx, ny).
    When Y1s is None (auto-spectrum), Y1 = conj(X4) and Y3 = -conj(X2) are formed in-register."""
    npairs = len(X16s)
    if npairs == 0:
        return np.zeros(0, complex)
    is_auto = Y1s is None
    arrays = [W, *X16s, *X4s, *Y46s, *X2s] if is_auto else [W, *X16s, *Y1s, *X4s, *Y46s, *X2s, *Y3s]
    assert all(a.dtype == W.dtype and a.flags.c_contiguous for a in arrays)
    ptrs = lambda v: (ctypes.c_void_p * npairs)(*(a.ctypes.data for a in v))  # noqa: E731
    out = np.zeros(npairs, complex)
    p_y1 = ctypes.c_void_p(0) if is_auto else ptrs(Y1s)
    p_y3 = ctypes.c_void_p(0) if is_auto else ptrs(Y3s)
    call("n32_sum_f" if W.dtype == np.complex64 else "n32_sum_d",
         *(ctypes.c_long(n) for n in W.shape[1:]), _ptr(W), ctypes.c_int(npairs),
         ptrs(X16s), p_y1, ptrs(X4s), ptrs(Y46s), ptrs(X2s), p_y3, _ptr(out))
    return out


def _expand_r2c(half, n):
    """Expand a half-plane r2c FFT (..., n, n // 2 + 1) of real arrays into full (..., n, n)."""
    nh = n // 2 + 1
    full = np.empty(half.shape[:-1] + (n,), half.dtype)
    full[..., :nh] = half
    n_rem = n - nh
    if n_rem > 0:
        src = np.conj(half[..., n_rem:0:-1])
        full[..., 0, nh:] = src[..., 0, :]
        full[..., 1:, nh:] = src[..., :0:-1, :]
    return full


def phi_bispectrum(B, norm="kappa", shift=0.5, qmin=0.0, qmax=np.inf):
    """The function b(q1, q2, q3) of three wavenumbers (arrays that broadcast) that gives the bispectrum of phi, zero unless
    all are in [qmin, qmax], from B(L1, L2, L3), a function of arrays of (non-integer) multipoles L = q - shift that returns the
    bispectrum of the convergence (norm="kappa"), of phi ("phi") or of the deflection ("deflection")."""
    from ..reconstruction import field_norm
    if getattr(B, "__func__", None) is LensBispectrum.curl:
        raise ValueError("LensBispectrum.curl is the bispectrum of the rotation and two convergences, not of three lenses")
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


def _bspline3_nak_1d(y, axis=0):
    """Not-a-knot uniform cubic B-spline coefficients (size n + 2 along `axis`) for values on 0..n - 1."""
    y = np.moveaxis(y, axis, 0)
    n = y.shape[0]
    A = np.zeros((n + 2, n + 2), dtype=np.float64)
    A[0, :5] = (1.0, -4.0, 6.0, -4.0, 1.0)
    for j in range(1, n + 1):
        A[j, j - 1:j + 2] = (1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0)
    A[n + 1, n - 3:] = (1.0, -4.0, 6.0, -4.0, 1.0)
    rhs = np.zeros((n + 2,) + y.shape[1:], dtype=np.float64)
    rhs[1:n + 1] = y
    c = np.linalg.solve(A, rhs.reshape(n + 2, -1)).reshape(rhs.shape)
    return np.moveaxis(c, 0, axis)


class TabulatedBispectrum:
    """Interpolation of a slow symmetric bispectrum B(L1, L2, L3) (a function of one-dimensional arrays): tabulated on the
    smooth triangle domain Lmin <= a <= b <= c in ln b, ln(a / Lmin) / ln(b / Lmin) and (c - b) / (a + shift), with n points
    in each from Lmin to Lmax, times (a b c)^slope to reduce the variation, and interpolated with not-a-knot tricubic
    B-splines (evaluated in C).  shift (default 0.5, matching flat-sky L = q - shift) lets the table cover collinear flat-sky
    wavevector triangles without clamping at c = a + b.  Zero outside [Lmin, Lmax] and off the triangle inequality.  B must be
    symmetric in all three arguments (checked at a few triangles), so not that of the lenses with a tracer."""

    def __init__(self, B, Lmax, Lmin=1.5, n=(48, 40, 17), slope=1.0, shift=0.5):
        if not 0 < Lmin < Lmax or len(n) != 3 or min(n) < 4 or float(shift) < 0:
            raise ValueError("need 0 < Lmin < Lmax, at least 4 points in each direction, and shift >= 0")
        self.Lmin, self.Lmax = float(Lmin), float(Lmax)
        self.n, self.slope, self.shift = tuple(int(i) for i in n), float(slope), float(shift)
        lnmin = np.log(self.Lmin)
        lb = np.linspace(lnmin, np.log(self.Lmax), self.n[0])
        s = np.linspace(0.0, 1.0, self.n[1])
        u = np.linspace(0.0, 1.0, self.n[2])
        LB, S, U = np.meshgrid(lb, s, u, indexing="ij")
        b = np.exp(LB)
        a = np.exp(lnmin + S * (LB - lnmin))
        c = b + U * (a + self.shift)
        v = np.asarray(B(a.ravel(), b.ravel(), c.ravel()), float).reshape(a.shape) * (a * b * c) ** self.slope
        if not np.all(np.isfinite(v)):
            raise ValueError("the bispectrum is not finite on the table")
        if not isinstance(B, LensBispectrum):
            self._check_symmetry(B, v, a, b, c)
        c3 = _bspline3_nak_1d(_bspline3_nak_1d(_bspline3_nak_1d(v, 0), 1), 2)
        self._c = np.ascontiguousarray(c3, dtype=np.float64)

    def _check_symmetry(self, B, v, a, b, c):
        """Compare the table v at a few scalene triangles (a, b, c) with B for other orders of the sides"""
        i = np.ravel_multi_index(np.meshgrid(*(np.arange(1, m, max(m // 3, 1)) for m in self.n), indexing="ij"), self.n).ravel()
        x, v = [t.ravel()[i] for t in (a, b, c)], v.ravel()[i]
        sc = np.prod(x, axis=0) ** self.slope
        for o in ((2, 0, 1), (1, 0, 2)):
            if np.any(np.abs(np.asarray(B(*(x[j] for j in o)), float) * sc - v) > 1e-6 * np.max(np.abs(v))):
                raise ValueError("the bispectrum is not symmetric in its three arguments: it cannot be tabulated")

    def __call__(self, L1, L2, L3):
        a1, a2, a3 = np.broadcast_arrays(*(np.asarray(x, float) for x in (L1, L2, L3)))
        shape = a1.shape
        npts = a1.size
        out = np.zeros(npts, dtype=np.float64)
        if npts:
            c1, c2, c3 = (np.ascontiguousarray(x.ravel(), dtype=np.float64) for x in (a1, a2, a3))
            nt = config.NTHREADS if threading.current_thread() is threading.main_thread() else 1
            call("tab_bispec_eval_c", ctypes.c_long(npts), _ptr(c1), _ptr(c2), _ptr(c3),
                 ctypes.c_int(self.n[0]), ctypes.c_int(self.n[1]), ctypes.c_int(self.n[2]),
                 ctypes.c_double(self.Lmin), ctypes.c_double(self.Lmax), ctypes.c_double(self.slope),
                 ctypes.c_double(self.shift), _ptr(self._c), _ptr(out), ctypes.c_int(nt))
        return out.reshape(shape)


def _check_table(bispectrum, qmax):
    """Warn if a table of the bispectrum, which is zero beyond its end, does not reach the largest lens mode."""
    if isinstance(bispectrum, TabulatedBispectrum) and bispectrum.Lmax < qmax - 1:
        warnings.warn(f"the table of the bispectrum ends at {bispectrum.Lmax:g} < qmax = {qmax:g}: the lens modes beyond are left out",
                      stacklevel=3)


def tabulated(bispectrum, bnorm, Ls, qmin, qmax, shift=0.5):
    """TabulatedBispectrum of B(L1, L2, L3) in the normalization bnorm for lens modes in [qmin, qmax] and the multipoles Ls.
    The tables of a LensBispectrum (not of a subclass, which may depend on more) are kept with it, for the next call with the
    same range."""
    Ls = np.asarray(Ls, float)
    pos = Ls[Ls > 0]
    lmin = max(min(qmin - shift, float(np.min(pos)) if len(pos) else qmin), 0.5)
    lmax = max(float(qmax), float(np.max(Ls, initial=0)) + 1)
    slope = {"kappa": 1.0, "deflection": 2.0, "phi": 3.0}[bnorm]
    if type(bispectrum) is not LensBispectrum:
        return TabulatedBispectrum(bispectrum, lmax, lmin, slope=slope, shift=shift)
    key = tuple(bispectrum.parts), bispectrum.fit, lmax, lmin, slope, float(shift)
    tables = bispectrum._tables
    table = tables.get(key)
    if table is None:
        table = TabulatedBispectrum(bispectrum, lmax, lmin, slope=slope, shift=shift)
        if len(tables) >= 32:                                  # (0.3 MB each)
            tables.clear()
        tables[key] = table
    return table


class FlatN32(FlatN2):
    """The pair term of N^(3/2) of the power spectrum of estimators x, y.  bispectrum: B(L1, L2, L3) of the lenses, symmetric, a
    function of arrays of multipoles, in the normalization bnorm (phi_bispectrum); it is evaluated at about 10^5 triangles
    for each lens mode: tabulate a slow one with TabulatedBispectrum.  Cperp: perpendicular gradient spectra of the first-order
    response.  The others are the arguments of FlatN2 (Cresp has to reach well beyond lmax here too: with spectra that end at
    lmax = 500 the result is 70% too large at L = 200): lens modes outside [qmin, qmax] are dropped.  The defaults (dl = lmax / 70,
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
        self.Cs = np.ascontiguousarray(self.Cs, dtype=np.complex128)
        self.Cps = None
        self._cps_herm = True
        self._cps_conj = True
        if Cperp is not None and np.any(Cperp):
            if len(Cperp) < self.lmax + 1:
                raise ValueError(f"Cperp ends at {len(Cperp) - 1} < lmax = {self.lmax}")
            self.Cps = np.ascontiguousarray(cov_to_spin(np.asarray(Cperp)[:self.lmax + 1])[:, self.act][:, :, self.act],
                                            dtype=np.complex128)
            sc = np.max(np.abs(self.Cps), initial=0.0)
            self._cps_herm = np.max(np.abs(self.Cps - np.conj(np.swapaxes(self.Cps, 1, 2))), initial=0.0) <= 1e-12 * sc
            self._cps_conj = self.neg_act is not None and self._conj(self.Cps)
        self._ca_i32 = np.ascontiguousarray(self.ca, dtype=np.int32)
        self._Hhat_cache = {}
        self._H32 = None
        self._single = False
        # Group unique (i, j) entries of H_ab(p) for loop_P using Hermiticity and spin-conjugation symmetry
        na = len(self.act)
        self._hp_real = []    # list of (i, j, [(ti, tj), ...]) where H^{ij} is real
        self._hp_cplx = []    # list of (i, j, [(ti, tj, is_conj), ...]) where H^{ij} is complex
        done = set()
        for i in range(na):
            for j in range(na):
                if (i, j) in done:
                    continue
                is_real = self.cs_herm and i == j
                if is_real:
                    grp = [(i, j)]
                    done.add((i, j))
                    if self.cs_conj and self.neg_act is not None:
                        ni, nj = self.neg_act[i], self.neg_act[j]
                        if (ni, nj) not in done:
                            grp.append((ni, nj))
                            done.add((ni, nj))
                    self._hp_real.append((i, j, grp))
                else:
                    grp = [(i, j, False)]
                    done.add((i, j))
                    if self.cs_herm and (j, i) not in done:
                        grp.append((j, i, True))
                        done.add((j, i))
                    if self.cs_conj and self.neg_act is not None:
                        ni, nj = self.neg_act[i], self.neg_act[j]
                        if (ni, nj) not in done:
                            grp.append((ni, nj, True))
                            done.add((ni, nj))
                        if self.cs_herm and (nj, ni) not in done:
                            grp.append((nj, ni, False))
                            done.add((nj, ni))
                    self._hp_cplx.append((i, j, grp))
        # Precompute P-lattice k grid and half-plane reflection slices for loop_P (W(-k) == W(k))
        nP = self.n_P
        kP = np.fft.fftfreq(nP, 1.0 / nP) * self.dl
        self._kxP, self._kyP = np.meshgrid(kP, kP, indexing="ij")
        self._nhP = nP // 2 + 1
        kP_p = (np.fft.fftfreq(nP, 1.0 / nP) + 0.5) * self.dl
        pxP, pyP = (x.ravel() for x in np.meshgrid(kP_p, kP_p, indexing="ij"))
        self._pxP, self._pyP = pxP, pyP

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
        l2, gx = P["l2"], P["gx"]
        l1 = np.array([[L + self.shift], [0.0]]) - l2
        gy = np.conj(gx) if P["gy"] is None else P["gy"]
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

    def _pack_L(self, est, L):
        return self._pack_est(est, int(L), tuple(self.act))

    # ---- region where q (or P - q) is the smallest ------------------------------------------------------------------
    def _prep_fft_c(self, idx, arr, inverse, cdt):
        """2D complex FFTs of arr (m, npts) at idx in-place into a fresh array of dtype cdt (zero extra scratch memory)."""
        n = self.n
        out = np.zeros((len(arr), n, n), cdt)
        rows = self._rows(idx)
        for o, a in zip(out, arr):
            o.reshape(-1)[idx] = a
            self._fft2(o, rows, inverse)
        return out

    def _prep_fft_r(self, idx, arr, sig, inverse, cdt):
        """Half-plane r2c FFTs of real (sig=1) or imag (sig=-1) part of arr (m, npts) into a fresh array of dtype cdt."""
        n, nh = self.n, self.n // 2 + 1
        rdt = np.float32 if np.dtype(cdt) == np.complex64 else np.float64
        out = np.zeros((len(arr), n, nh), cdt)
        b = np.zeros((n, n), rdt)
        kw = dict(forward=True, nthreads=self.nt, inorm=0)
        rows = self._rows(idx)
        for o, a in zip(out, arr):
            for r in rows:
                b[r] = 0.0
            b.reshape(-1)[idx] = a.real if sig == 1 else a.imag
            for r in rows:
                ducc0.fft.r2c(b[r], axes=(1,), out=o[r], **kw)
            ducc0.fft.c2c(o, axes=(0,), out=o, **kw)
            if inverse:
                np.conj(o, out=o)
            if sig == -1:
                o *= 1j
        return out

    def _prep(self, L, single=False, h_scale=1.0):
        fb, n, dl = self.fb, self.n, self.dl
        idx, p1, p2 = fb._points(L, dl, n)
        Gx = fb._G(self.x, L, p1, p2)
        Gxs = fb._G(self.x, L, p2, p1)
        gx_sym = 0.5 * (Gx + np.swapaxes(Gxs, 0, 1))
        if self.x is self.y:
            gy_sym = None
            keep = np.flatnonzero(np.abs(gx_sym).sum((0, 1)) > 0)
            auto = True
        else:
            Gy = fb._G(self.y, L, p1, p2)
            Gys = fb._G(self.y, L, p2, p1)
            gy_sym = np.conj(0.5 * (Gy + np.swapaxes(Gys, 0, 1)))
            keep = np.flatnonzero(np.abs(gx_sym).sum((0, 1)) + np.abs(gy_sym).sum((0, 1)) > 0)
            auto = (len(keep) > 0 and np.max(np.abs(gx_sym[..., keep] - np.conj(gy_sym[..., keep])))
                    <= 1e-12 * np.max(np.abs(gx_sym[..., keep])))
        auto = auto and self.cs_herm and self._cps_herm
        c = lambda a, t=complex: np.ascontiguousarray(a, dtype=t)  # noqa: E731
        l1, l2 = (c([p["x"][keep], p["y"][keep]], float) for p in (p1, p2))
        u1, u2 = c(self._u(*l1)), c(self._u(*l2))
        gx = c(gx_sym[..., keep])
        gy = None if auto else (np.conj(gx) if gy_sym is None else c(gy_sym[..., keep]))
        na, grad = len(self.act), self._Hs is None
        H2 = np.empty((len(keep), (1 if grad else 3) * na ** 2), complex)
        if len(keep):
            call("n2_prep_h_c", ctypes.c_long(len(keep)), ctypes.c_int(na), _ptr(self._ca_i32), _ptr(l2),
                 ctypes.c_void_p(0), ctypes.c_double(self.shift), ctypes.c_long(len(self._H) - 1), _ptr(self._H),
                 ctypes.c_int(grad), _ptr(H2))
        sig_x = _spin_conj_sign(gx, self.neg_act) if self.cs_conj else None
        sig_y = sig_x if auto else (_spin_conj_sign(gy, self.neg_act) if self.cs_conj else None)
        use_spin_red = (sig_x is not None and sig_y is not None and self._cps_conj)
        V = self._first(l1) if len(keep) else np.zeros((2, na, na, 0), complex)
        FA = u1[None, :, None] * V
        GA = c(np.einsum("ijn,aicn->acjn", gx, FA))
        Y4a = None if auto else c(np.einsum("ckn,aicn->aikn", gy, -V * np.conj(u1)[None, None]))
        vscale = float(np.max(np.abs(V), initial=0.0)) or 1.0
        del V, FA, l1
        if single and len(keep):
            top = lambda arr: float(np.max(np.abs(arr), initial=0.0)) or 1.0  # noqa: E731
            scX = top(gx)
            scY = scX if auto else top(gy)
            scale32 = scX * scY * vscale * h_scale
            gx /= scX
            GA /= (scX * vscale)
            H2 /= h_scale
            if not auto:
                gy /= scY
                Y4a /= (scY * vscale)
        else:
            scale32 = 1.0
        Ex = self._pack_L(self.x, L)
        Ey = Ex if self.x is self.y else self._pack_L(self.y, L)
        P = dict(idx=idx[keep], gx=gx, gy=gy, auto=auto, l2=l2, u1=u1, u2=u2, H2=H2,
                 GA=GA, Y4a=Y4a, vscale=vscale, scale32=scale32,
                 sig_x=sig_x, sig_y=sig_y, use_spin_red=use_spin_red, Ex=Ex, Ey=Ey)
        if len(keep) == 0:
            return P
        cdt = np.complex64 if single else np.complex128
        X4 = gx * u1[:, None] * u2[None]
        X2 = GA * u2[None, None, :]
        Y1 = None if auto else (gy * np.conj(u1)[:, None] * np.conj(u2)[None])
        Y3 = None if auto else (Y4a * np.conj(u2)[None, None, :])
        nh = n // 2 + 1
        if use_spin_red:
            if self.self_pairs:
                ii, jj = [p[0] for p in self.self_pairs], [p[1] for p in self.self_pairs]
                n_s = len(self.self_pairs)
                P["X4h_self"] = self._prep_fft_r(P["idx"], X4[ii, jj], sig_x, True, cdt).reshape(n_s, n, nh)
                P["X2h_self"] = self._prep_fft_r(P["idx"], np.swapaxes(X2[:, ii, jj], 0, 1).reshape(2 * n_s, -1),
                                                 sig_x, True, cdt).reshape(n_s, 2, n, nh)
                if not auto:
                    P["Y1h_self"] = self._prep_fft_r(P["idx"], Y1[ii, jj], sig_y, False, cdt).reshape(n_s, n, nh)
                    P["Y3h_self"] = self._prep_fft_r(P["idx"], np.swapaxes(Y3[:, ii, jj], 0, 1).reshape(2 * n_s, -1),
                                                     sig_y, False, cdt).reshape(n_s, 2, n, nh)
            if self.canon_pairs:
                ii, jj = [p[0] for p in self.canon_pairs], [p[1] for p in self.canon_pairs]
                n_c = len(self.canon_pairs)
                P["X4h_canon"] = self._prep_fft_c(P["idx"], X4[ii, jj], True, cdt).reshape(n_c, n, n)
                P["X2h_canon"] = self._prep_fft_c(P["idx"], np.swapaxes(X2[:, ii, jj], 0, 1).reshape(2 * n_c, -1),
                                                  True, cdt).reshape(n_c, 2, n, n)
                if not auto:
                    P["Y1h_canon"] = self._prep_fft_c(P["idx"], Y1[ii, jj], False, cdt).reshape(n_c, n, n)
                    P["Y3h_canon"] = self._prep_fft_c(P["idx"], np.swapaxes(Y3[:, ii, jj], 0, 1).reshape(2 * n_c, -1),
                                                      False, cdt).reshape(n_c, 2, n, n)
        else:
            P["X4h"] = self._prep_fft_c(P["idx"], X4.reshape(na * na, -1), True, cdt).reshape(na * na, n, n)
            P["X2h"] = self._prep_fft_c(P["idx"], X2.reshape(2, na * na, -1).transpose(1, 0, 2).reshape(2 * na * na, -1),
                                        True, cdt).reshape(na * na, 2, n, n)
            if not auto:
                P["Y1h"] = self._prep_fft_c(P["idx"], Y1.reshape(na * na, -1), False, cdt).reshape(na * na, n, n)
                P["Y3h"] = self._prep_fft_c(P["idx"], Y3.reshape(2, na * na, -1).transpose(1, 0, 2).reshape(2 * na * na, -1),
                                            False, cdt).reshape(na * na, 2, n, n)
        return P

    def _conj(self, C):
        f = C[:, self.neg_act][:, :, self.neg_act]
        return np.max(np.abs(f - np.conj(C)), initial=0.0) <= 1e-11 * np.max(np.abs(C), initial=0.0)

    def kernels32(self, q):
        """Real-to-complex FFTs of W = d_a (d - q)_b B(|d|, |q|, |d - q|) times the share of the region:
        returns (full (4, n, n), half (4, n, nh)) with order (xx, xy, yx, yy)."""
        nq = float(np.hypot(*q))
        ex, ey = self.dx - q[0], self.dy - q[1]
        r, a = np.hypot(self.dx, self.dy), np.hypot(ex, ey)
        c = np.zeros_like(r)
        ok = self.box & (r > 0) & (a > 0)
        r, a = r[ok], a[ok]
        c[ok] = self.B(r, nq, a) * 2 * self._weights(r, nq, a)[1] * a ** 4 / (a ** 4 + nq ** 4)
        W = np.stack([self.dx * ex * c, self.dx * ey * c, self.dy * ex * c, self.dy * ey * c])
        half = ducc0.fft.r2c(W, axes=(-2, -1), forward=True, nthreads=self.nt, inorm=0)
        return _expand_r2c(half, self.n), half

    def _links32(self, P, q, self_pairs, pairs, sig_x=1, sig_y=1, dtype=complex):
        npts = P["l2"].shape[1]
        single = np.dtype(dtype) == np.complex64
        rdt = np.float32 if single else float
        xs = self._buf("l32_xs", (len(self_pairs), 6, npts), rdt)
        ys = self._buf("l32_ys", (len(self_pairs), 6, npts), rdt)
        xc = self._buf("l32_xc", (len(pairs), 6, npts), dtype)
        yc = self._buf("l32_yc", (len(pairs), 6, npts), dtype)
        i32 = lambda v: np.ascontiguousarray(v, dtype=np.int32)  # noqa: E731
        ij = [i32([p[k] for p in prs]) for prs in (self_pairs, pairs) for k in (0, 1)]
        qv = np.ascontiguousarray(q, dtype=float)
        H32 = self._H if self._H32 is None else self._H32
        gy_p = ctypes.c_void_p(0) if P["gy"] is None else _ptr(P["gy"])
        y4_p = ctypes.c_void_p(0) if P["Y4a"] is None else _ptr(P["Y4a"])
        call("n32_links_c", ctypes.c_long(npts), ctypes.c_int(len(self.act)), _ptr(self._ca_i32),
             _ptr(P["l2"]), _ptr(P["u1"]), _ptr(P["u2"]), _ptr(P["gx"]), gy_p, _ptr(P["GA"]), y4_p,
             _ptr(qv), ctypes.c_double(self.shift), ctypes.c_long(len(H32) - 1), _ptr(H32),
             ctypes.c_int(self._Hs is None), _ptr(P["H2"]),
             ctypes.c_int(len(self_pairs)), _ptr(ij[0]), _ptr(ij[1]), ctypes.c_int(sig_x), ctypes.c_int(sig_y),
             _ptr(xs), _ptr(ys),
             ctypes.c_int(len(pairs)), _ptr(ij[2]), _ptr(ij[3]), _ptr(xc), _ptr(yc), ctypes.c_int(single))
        return xs, ys, xc, yc

    def ring32(self, L, q, P=None, Wh=None):
        """Lattice sum over l1 and l3 at the lens mode q (without the measure)."""
        if not self.act:
            return 0j
        P = P or self._prep(L)
        if len(P["idx"]) == 0:
            return 0j
        if Wh is None:
            Wh_full, Wh_half = self.kernels32(q)
        elif isinstance(Wh, tuple):
            Wh_full, Wh_half = Wh
        else:
            Wh_full = Wh.reshape(4, self.n, self.n)
            Wh_half = Wh_full[:, :, :self.n // 2 + 1]
        idx, n = P["idx"], self.n
        dt, rdt = Wh_full.dtype, Wh_full.real.dtype
        auto = P["auto"]
        total = 0.0 + 0.0j

        # Transform and sum one spin pair at a time so each worker holds only 2 x 6 planes (not 2 x 6 x npairs)
        if not P["use_spin_red"]:
            na = len(self.act)
            pairs = [(i, j) for i in range(na) for j in range(na)]
            _, _, xc, yc = self._links32(P, q, [], pairs, dtype=dt)
            for p in range(na * na):
                hX = self._c2c(idx, xc[p], inverse=True, tag="x32_c", dtype=dt)
                hY = self._c2c(idx, yc[p], inverse=False, tag="y32_c", dtype=dt)
                y1p = None if auto else [P["Y1h"][p]]
                y3p = None if auto else [P["Y3h"][p]]
                total += _sums32(Wh_full, [hX], y1p, [P["X4h"][p]], [hY], [P["X2h"][p]], y3p)[0]
            return complex(total) / n ** 2

        sx, sy = P["sig_x"], P["sig_y"]
        sign = sx * sy
        n_self, n_can = len(self.self_pairs), len(self.canon_pairs)
        xs, ys, xc, yc = self._links32(P, q, self.self_pairs, self.canon_pairs, sx, sy, dt)
        if n_self:
            W = np.ascontiguousarray(Wh_half * self._r2c_wt.astype(rdt))
            v = 0.0j
            for p in range(n_self):
                hX = self._r2c(idx, xs[p], inverse=True, tag="x32_r", dtype=rdt)
                if sx == -1:
                    hX *= 1j
                hY = self._r2c(idx, ys[p], inverse=False, tag="y32_r", dtype=rdt)
                if sy == -1:
                    hY *= 1j
                y1p = None if auto else [P["Y1h_self"][p]]
                y3p = None if auto else [P["Y3h_self"][p]]
                v += _sums32(W, [hX], y1p, [P["X4h_self"][p]], [hY], [P["X2h_self"][p]], y3p)[0]
            total += v.real if sign == 1 else 1j * v.imag
        if n_can:
            v = 0.0j
            for p in range(n_can):
                hX = self._c2c(idx, xc[p], inverse=True, tag="x32_c", dtype=dt)
                hY = self._c2c(idx, yc[p], inverse=False, tag="y32_c", dtype=dt)
                y1p = None if auto else [P["Y1h_canon"][p]]
                y3p = None if auto else [P["Y3h_canon"][p]]
                v += _sums32(Wh_full, [hX], y1p, [P["X4h_canon"][p]], [hY], [P["X2h_canon"][p]], y3p)[0]
            total += 2 * v.real if sign == 1 else 2j * v.imag
        return complex(total) / n ** 2

    # ---- region where P is the smallest ------------------------------------------------------------------------------
    @property
    def n_P(self):
        """Side of the lattice of q - P / 2: covers |l2| <= lmax and |q| <= qmax without aliasing."""
        top = self.lmax + 1 + self.shift + self.qmax + 2 * self.dl
        return ducc0.fft.good_size(int(np.ceil(2 * top / self.dl)) + 1)

    def _points_P(self, P):
        """The lattice points p (offset by half a cell) of l2 = p - P / 2, l4 = p + P / 2, both in the band."""
        px, py = self._pxP, self._pyP
        top = self.lmax + 0.5 + self.shift + self.dl / 2
        ok = np.flatnonzero((np.hypot(px - P[0] / 2, py - P[1] / 2) < top) & (np.hypot(px + P[0] / 2, py + P[1] / 2) < top))
        p = np.stack([px[ok], py[ok]])
        h = np.asarray(P)[:, None] / 2
        return dict(idx=ok, l2=np.ascontiguousarray(p - h, float), l4=np.ascontiguousarray(p + h, float))

    def _point(self, l):
        r = np.hypot(*l)
        return dict(x=l[0], y=l[1], t=r - self.shift, w=self.dl, e=np.where(r > 0, (l[0] + 1j * l[1]) / np.where(r > 0, r, 1.0), 1.0))

    def _weights_P(self, L, pts):
        """G_x(l1, l2) and conj(Gbar_y(l3, l4)) at the points (symmetrized in the legs), for pair_direct."""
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

    def _tensor_c(self, p):
        """H_xx, H_xy, H_yy at p (2, npts) via single-point C n2_prep_h_c: (3, na, na, npts)."""
        npts = p.shape[1]
        na = len(self.act)
        if npts == 0:
            return np.zeros((3, na, na, 0), complex)
        grad = self._Hs is None
        p_c = np.ascontiguousarray(p, dtype=float)
        H1 = np.empty((npts, (1 if grad else 3) * na ** 2), complex)
        call("n2_prep_h_c", ctypes.c_long(npts), ctypes.c_int(na), _ptr(self._ca_i32), _ptr(p_c), ctypes.c_void_p(0),
             ctypes.c_double(self.shift), ctypes.c_long(len(self._H) - 1), _ptr(self._H), ctypes.c_int(grad), _ptr(H1))
        if grad:
            M = H1.reshape(npts, na, na).transpose(1, 2, 0)
            return np.stack([p_c[0] * p_c[0], p_c[0] * p_c[1], p_c[1] * p_c[1]])[:, None, None] * M[None]
        return H1.reshape(npts, 3, na, na).transpose(1, 2, 3, 0)

    def _H_lattice(self, single=False):
        """FFTs of unique (i, j) entries of H_xx, H_xy, H_yy on the p lattice, conjugated for correlations
        (evaluated in row chunks to keep peak memory small at high lmax)."""
        key = bool(single)
        if key not in self._Hhat_cache:
            n = self.n_P
            if key:
                l2 = (np.arange(len(self._H), dtype=float) + self.shift) ** 2
                sc = float(np.max(np.abs(self._H) * l2.reshape((-1,) + (1,) * (self._H.ndim - 1)), initial=0.0))
                scale = sc if sc > 0.0 else 1.0
            else:
                scale = 1.0
            inv_sc = 1.0 / scale
            rdt = np.float32 if key else np.float64
            cdt = np.complex64 if key else np.complex128
            hr_bufs = [np.empty((3, n, n), rdt) for _ in self._hp_real]
            hc_bufs = [np.empty((3, n, n), cdt) for _ in self._hp_cplx]
            kP_p = (np.fft.fftfreq(n, 1.0 / n) + 0.5) * self.dl
            chunk = max(1, min(n, 64))
            for r0 in range(0, n, chunk):
                r1 = min(n, r0 + chunk)
                px, py = np.meshgrid(kP_p[r0:r1], kP_p, indexing="ij")
                H = self._tensor_c(np.stack([px.ravel(), py.ravel()]))
                if inv_sc != 1.0:
                    H *= inv_sc
                nr = r1 - r0
                for buf, (i, j, _) in zip(hr_bufs, self._hp_real):
                    buf[:, r0:r1, :] = H[:, i, j].real.reshape(3, nr, n)
                for buf, (i, j, _) in zip(hc_bufs, self._hp_cplx):
                    buf[:, r0:r1, :] = H[:, i, j].reshape(3, nr, n)
            h_real = [np.ascontiguousarray(np.conj(ducc0.fft.r2c(buf, axes=(-2, -1), forward=True, nthreads=self.nt, inorm=2)),
                                           dtype=cdt) for buf in hr_bufs]
            del hr_bufs
            h_cplx = []
            for buf in hc_bufs:
                ducc0.fft.c2c(buf, axes=(-2, -1), forward=False, nthreads=self.nt, inorm=2, out=buf)
                h_cplx.append(buf)
            self._Hhat_cache[key] = (scale, h_real, h_cplx)
        return self._Hhat_cache[key]

    def loop_P(self, P):
        """The loop over q of the second-order link at fixed P: its points (_points_P) and J^{b'c'}(l2) = sum_q f2^{b'c'}(l2, l4;
        -q, q - P) B(P, q, |P - q|) times the share of the region (without the measure)."""
        P = np.asarray(P, float)
        n, nh = self.n_P, self._nhP
        kx, ky = self._kxP, self._kyP
        qx, qy, ax, ay = P[0] / 2 + kx, P[1] / 2 + ky, P[0] / 2 - kx, P[1] / 2 - ky
        nP = float(np.hypot(*P))
        # W(-k) == W(k) because q <-> P - q under k -> -k: evaluate B on the half-grid kx[0..nh-1] only
        c = np.zeros((n, n), float)
        r_h, a_h = np.hypot(qx[:nh], qy[:nh]), np.hypot(ax[:nh], ay[:nh])
        c_h = self._weights(nP, r_h, a_h)[0]
        ok = c_h > 0
        if np.any(ok):
            c_h[ok] *= self.B(nP, r_h[ok], a_h[ok])
        c[:nh] = c_h
        n_rem = n - nh
        if n_rem > 0:
            c[nh:, 0] = c_h[n_rem:0:-1, 0]
            c[nh:, 1:] = c_h[n_rem:0:-1, :0:-1]
        W = np.stack([qx * ax * c, (qx * ay + qy * ax) * c, qy * ay * c])           # contracted with H_xx, H_xy, H_yy
        del qx, qy, ax, ay, c
        pts = self._points_P(P)
        na, idx = len(self.act), pts["idx"]
        Wsum = W.sum((1, 2))
        single = self._single
        h_scale, h_real, h_cplx = self._H_lattice(single=single)
        w_scale = (float(np.max(np.abs(W), initial=0.0)) or 1.0) if single else 1.0
        rdt = np.float32 if single else np.float64
        Ws = np.ascontiguousarray(W / w_scale, dtype=rdt)
        del W
        Wh_half = ducc0.fft.r2c(Ws, axes=(-2, -1), forward=True, nthreads=self.nt, inorm=0)
        del Ws
        Wh_full = _expand_r2c(Wh_half, n) if self._hp_cplx else None
        T = np.empty((na, na, len(idx)), complex)
        sc_tot = w_scale * h_scale
        for (_, _, grp), hh in zip(self._hp_real, h_real):
            prod = Wh_half[0] * hh[0] + Wh_half[1] * hh[1] + Wh_half[2] * hh[2]
            t_r = ducc0.fft.c2r(prod, axes=(-2, -1), forward=True, lastsize=n, nthreads=self.nt, inorm=0).ravel()[idx] * sc_tot
            for ti, tj in grp:
                T[ti, tj] = t_r
        for (_, _, grp), hh in zip(self._hp_cplx, h_cplx):
            prod = Wh_full[0] * hh[0] + Wh_full[1] * hh[1] + Wh_full[2] * hh[2]
            t_c = ducc0.fft.c2c(prod, axes=(-2, -1), forward=True, nthreads=self.nt, inorm=0).ravel()[idx] * sc_tot
            t_cc = np.conj(t_c)
            for ti, tj, is_c in grp:
                T[ti, tj] = t_cc if is_c else t_c
        del Wh_half, Wh_full
        # the terms H(l2 + q) and H(l4 - q) are equal by the symmetry q <-> P - q of the lattice
        J = -2.0 * T
        del T
        for lp_pts in (pts["l2"], pts["l4"]):
            J += np.einsum("a,aijn->ijn", Wsum, self._tensor_c(lp_pts))
        J *= self._u(*pts["l2"])[:, None] * np.conj(self._u(*pts["l4"]))[None]
        pts["J_T"] = np.ascontiguousarray(J.transpose(2, 0, 1), dtype=np.complex128)
        return pts, J

    def ring_P(self, L, P, loop=None, P_prep=None):
        """Lattice sums over l2 and q at the first-order lens mode P (without the measure)."""
        if not self.act:
            return 0j
        pts, J = loop or self.loop_P(P)
        npts = pts["l2"].shape[1]
        if npts == 0:
            return 0j
        if P_prep is not None:
            Ex, Ey = P_prep["Ex"], P_prep["Ey"]
        else:
            Ex = self._pack_L(self.x, L)
            Ey = Ex if self.x is self.y else self._pack_L(self.y, L)
        if Ex[0].nterms == 0 or Ey[0].nterms == 0:
            return 0j
        J_T = pts["J_T"] if "J_T" in pts else np.ascontiguousarray(J.transpose(2, 0, 1), dtype=np.complex128)
        l2, l4 = pts["l2"], pts["l4"]
        out_re, out_im = ctypes.c_double(0.0), ctypes.c_double(0.0)
        cp_ptr = _ptr(self.Cps) if self.Cps is not None else ctypes.c_void_p(0)
        lr_p = len(self.Cps) - 1 if self.Cps is not None else 0
        call("n32_ring_P_c", ctypes.c_long(npts), _ptr(l2[0]), _ptr(l2[1]), _ptr(l4[0]), _ptr(l4[1]),
             ctypes.c_double(L + self.shift), ctypes.c_double(float(P[0])), ctypes.c_double(float(P[1])),
             ctypes.c_double(self.shift), ctypes.c_double(self.dl),
             ctypes.byref(Ex[0]), ctypes.byref(Ey[0]),
             ctypes.c_int(len(self.act)), _ptr(self._ca_i32),
             ctypes.c_long(len(self.Cs) - 1), _ptr(self.Cs), ctypes.c_long(lr_p), cp_ptr,
             _ptr(J_T), ctypes.byref(out_re), ctypes.byref(out_im))
        return complex(out_re.value, out_im.value)

    # ---- driver ---------------------------------------------------------------------------------------------------------
    def _default_batch(self, single):
        """Batch size keeping prepared per-L tables under ~280 MB (up to 8; e.g. 8 at lmax 3000, 4 for GMV at lmax 5000)."""
        na = len(self.act)
        n_s, n_c = len(self.self_pairs), len(self.canon_pairs)
        npts = min(self.n * self.n, int(np.pi * (self.lmax / self.dl) ** 2))
        mult_y = 1 if (self.x is self.y and self.cs_herm and self._cps_herm) else 2
        fft_b = mult_y * (3 * n_c * self.n * self.n + 3 * n_s * self.n * (self.n // 2 + 1)) * (8 if single else 16)
        pts_b = npts * ((1 if self._Hs is None else 3) * na * na + mult_y * 3 * na * na) * 16
        return max(1, min(8, int(280_000_000 // max(1, fft_b + pts_b))))

    def N32u(self, Ls, nq=(24, 12), half=None, batch=None, single=True, verbose=False):
        """Unnormalized pair term at the integer multipoles Ls (complex array).  nq: polar grid of the smallest lens mode
        (Gauss-Legendre points in sqrt(q), angles over the circle, a multiple of 4); half: use reflection symmetry q_y -> -q_y
        (and q -> -q conjugate symmetry for auto-spectra, reducing to one quadrant) when True, disable all angular folding
        when False, or check automatically when None; batch: number of L done together (default None: up to 8, capped to
        limit memory at high lmax); single: transforms and lattice sums in single precision (within ~1e-5 of double precision)."""
        Ls = self.fb._check_out(Ls, self.x, self.y)
        if len(Ls) == 0 or not self.act:
            return np.zeros(len(Ls), complex)
        bsize = self._default_batch(single) if batch is None else int(batch)
        if bsize < 1:
            raise ValueError("batch must be at least 1")
        if len(Ls) > bsize:
            nb = (len(Ls) + bsize - 1) // bsize
            return np.concatenate([self.N32u(chunk, nq=nq, half=half, batch=bsize, single=single, verbose=verbose)
                                   for chunk in np.array_split(Ls, nb)])
        nr, nphi = nq
        if nphi % 4 or nphi < 4:
            raise ValueError("the angular node count must be a multiple of 4")
        xg, wg = wigner.gl_unit(nr)
        a, b = np.sqrt(self.qmin), np.sqrt(self.qmax)
        tq = 0.5 * (b - a) * (xg + 1) + a
        rq, wr = tq ** 2, 0.5 * (b - a) * wg * 2 * tq ** 3 * 2 * np.pi / nphi
        top = lambda arr: float(np.max(np.abs(arr), initial=0.0)) or 1.0  # noqa: E731
        hs = top(self._H) if single else 1.0
        H_work = (self._H / hs) if single else self._H
        preps = {L: self._prep(L, single=single, h_scale=hs) for L in dict.fromkeys(Ls)}
        self._H_lattice(single=single)
        zero = lambda P: P["Ex"][0].nterms == 0 or P["Ey"][0].nterms == 0       # noqa: E731 (h_L = 0)
        all_auto = all(zero(P) or P["auto"] for P in preps.values())
        if half is False:
            refl, use_auto = False, False
        elif half is True:
            refl, use_auto = True, all_auto
        else:
            mp = self._worker(self._nt)
            mp._H32 = H_work
            mp._single = single
            probe_cache = {}

            def probe_val(L, P, q):
                key = (float(q[0]), float(q[1]))
                if key not in probe_cache:
                    Wh = mp.kernels32(q)
                    if single:
                        ws = top(Wh[1])
                        Wh = tuple((x / ws).astype(np.complex64) for x in Wh)
                    else:
                        ws = 1.0
                    probe_cache[key] = (Wh, ws, mp.loop_P(q))
                Wh, ws, loop = probe_cache[key]
                return ws * P["scale32"] * mp.ring32(L, q, P, Wh) + mp.ring_P(L, q, loop, P_prep=P)

            tol = 1e-5 if single else 1e-8
            refl = all(zero(P) or self._reflects(lambda q: probe_val(L, P, q), rq, len(P["idx"]) == 0, tol=tol)
                       for L, P in preps.items())
            use_auto = all_auto
            del probe_cache, mp

        phis = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        if use_auto and refl:
            # First quadrant only: q -> -q conjugates (2 Re) and q_y -> -q_y reflects (x 2) -> 4 Re
            modes = [(r, w * 4, ph, True) for r, w in zip(rq, wr) for ph in phis if ph < np.pi / 2]
        elif use_auto:
            # Half circle: q -> -q conjugates -> 2 Re
            modes = [(r, w * 2, ph, True) for r, w in zip(rq, wr) for ph in phis if ph < np.pi]
        elif refl:
            # Upper half circle: q_y -> -q_y reflects -> x 2
            modes = [(r, w * 2, ph, False) for r, w in zip(rq, wr) for ph in phis if ph < np.pi]
        else:
            modes = [(r, w, ph, False) for r, w in zip(rq, wr) for ph in phis]
        if verbose:
            print(f"N32u: L = {Ls[0]}..{Ls[-1]}, {len(modes)} lens modes (single={single})", flush=True)

        meas = self.dl ** 2 / (2 * np.pi) ** 2

        def work(modes_, nthreads=1):
            m = self._worker(nthreads)
            m._H32 = H_work
            m._single = single
            out = np.zeros(len(Ls), complex)
            for r, w, ph, take_re in modes_:
                q = r * np.array([np.cos(ph), np.sin(ph)])
                Wh = m.kernels32(q)
                if single:
                    ws = top(Wh[1])
                    Wh = tuple((x / ws).astype(np.complex64) for x in Wh)
                else:
                    ws = 1.0
                loop = m.loop_P(q)
                for i, L in enumerate(Ls):
                    P_L = preps[L]
                    if zero(P_L):
                        continue
                    v = ws * P_L["scale32"] * m.ring32(L, q, P_L, Wh) + m.ring_P(L, q, loop, P_prep=P_L)
                    out[i] += w * (v.real if take_re else v)
            return out

        nt = max(1, min(self.nt, len(modes)))
        if nt > 1:
            with ThreadPoolExecutor(nt) as pool:
                out = sum(pool.map(work, [modes[i::nt] for i in range(nt)]))
        else:
            out = work(modes, self._nt)
        return 2 * out * meas ** 2 / (2 * np.pi) ** 2
