"""Flat-sky N1 at all L by the two-centre method of fullsky.biases.FullSkyBiases.N1u, carried over to the plane.

For each separation beta of the two estimator points (Gauss-Legendre nodes, tapered to zero at beta_max) the scalar
response kernels S(y) of the leg pairs are evaluated in the lens position y, with the two points at y = -+(beta/2, 0)
measured from their midpoint.  The kernel profiles are Hankel transforms,
  sum_l (l + shift)/(2 pi) spec_l J_{s_y - s_c}((l + shift) x)    (the flat limit of the full-sky d^l_{s_c s_y}(x)),
so with the wavenumber |l| = l + shift the result is the flat-sky N1 of FlatSkyBiases.N1u_points.  The kernels'
products in Fourier space give
  Xi(beta) = int d^2L' / (2 pi)^2  C^phiphi(L') S~1(L') S~2(-L'),     S~(k) = int d^2y e^{-i k.y} S(y),
and N1_L = sum h_t h_u^* (-1)^S_t 2 pi int beta dbeta Xi(beta) J_{S_u - S_t}((L + shift) beta).
High lens wavenumbers use a Cartesian grid on a cap of radius beta/2 + rk about the midpoint (two-dimensional real
FFT); low ones, which need the whole kernel, use polar rings of radius R_low with an FFT in azimuth and a Hankel
transform in radius.  A smooth (erf) partition of unity in L' around Lsplit joins the two, which keeps the Riemann sum
of the Cartesian grid accurate.  Multipoles L < Lswitch, where the truncation in beta matters, come from
FlatSkyBiases.N1u_points at a few nodes and a spline (FlatSkyBiases.N1u)."""
import ctypes
import time
from concurrent.futures import ThreadPoolExecutor

import ducc0
import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import erf, i0

from .. import config, wigner
from ..bessel import j_small_orders, jn_upto
from ..estimators import COMPS, n1_angles
from ..fullsky._clib import check_alloc
from ..fullsky._clib import lib as _clib
from ..fullsky.biases import _h, _pairs

_dp, _ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)


def _P(a, t=_dp):
    return a.ctypes.data_as(t)


def _iarr(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def _sin2(u):
    return np.sin(0.5 * np.pi * np.clip(u, 0, 1)) ** 2


def _half_gl(n, rmax):
    """n nodes on (0, rmax) and weights for r dr, from the first half (0, pi/2) of 2n Gauss-Legendre nodes in
    cos(theta) mapped linearly by r = (2 rmax / pi) theta: smooth at r = 0 (matches r dr analytically) and uniform
    spacing rmax / n (1.57x finer at the midpoint than gl_unit(n) on [0, rmax])."""
    th, wth = wigner.gl_nodes(2 * n)
    th, wth = th[:n], wth[:n]
    c = 2.0 * rmax / np.pi
    return c * th, (c * c) * wth * (th / np.sin(th))


def _bessel_tabs(jobs, n, pad, dx, shift, chunk=512, nthreads=None):
    """Kernel profiles sum_l (l + shift)/(2 pi) spec_l J_{sy - sc}((l + shift) x) on the signed grid x = (i - pad) dx,
    i = 0..n - 1, one row per job (spec, sc, sy); J_n(-x) = (-1)^n J_n(x), J_{-n} = (-1)^n J_n.  The profiles are band-limited
    to lmax + shift, so on a finer grid they are interpolated from a coarser one (to about 1e-14)."""
    orders = [sy - sc for _, sc, sy in jobs]
    k = np.arange(max(len(j[0]) for j in jobs)) + float(shift)
    C = {m: np.zeros((len(k), len(jobs))) for m in {abs(m) for m in orders}}
    for i, (m, (spec, _, _)) in enumerate(zip(orders, jobs)):
        C[abs(m)][:len(spec), i] = spec * (k[:len(spec)] / (2 * np.pi)) * ((-1.0) ** m if m < 0 else 1.0)

    def signed(npos, nneg, h):
        """The profiles at x = i h, i = -nneg..npos - 1, from the Bessel functions at x >= 0."""
        npos = max(npos, nneg + 1)
        out = np.empty((len(jobs), nneg + npos))

        def work(a):
            J = j_small_orders(max(C), np.outer(np.arange(a, min(a + chunk, npos)) * h, k))
            out[:, nneg + a:nneg + a + chunk] = sum(J[m] @ c for m, c in C.items()).T
        with ThreadPoolExecutor(nthreads or config.NTHREADS) as ex:         # the special functions release the GIL
            list(ex.map(work, range(0, npos, chunk)))
        out[:, :nneg] = out[:, 2 * nneg:nneg:-1] * np.where(np.array(orders) % 2, -1.0, 1.0)[:, None]
        return out

    # coarse grid of spacing R dx, at least 3.9 times finer than the Nyquist spacing pi / kmax, and an interpolation kernel
    # sinc(t) W(t) with a Kaiser-Bessel window W over |t| <= M + 1 points
    R, M, beta = int(np.pi / (3.9 * max(k[-1], 1.0) * dx)), 24, 34.0
    if R < 2 or n // R + 2 * M > n // 2:
        return signed(n - pad, pad, dx)[:, :n]
    j0, j1 = -pad // R, (n - 1 - pad) // R                              # the grid points are R j + r, j = j0..j1, r = 0..R - 1
    coarse = signed(j1 + M + 1, M - j0, R * dx)[:, :j1 - j0 + 2 * M + 1]
    out = np.empty((len(jobs), j1 - j0 + 1, R))
    for r in range(R):
        t = np.arange(-M, M + 1) + r / R
        w = np.sinc(t) * i0(beta * np.sqrt(np.maximum(1 - (t / (M + 1)) ** 2, 0))) / i0(beta)
        out[:, :, r] = convolve1d(coarse, w, axis=1, mode="constant")[:, M:-M]
    return out.reshape(len(jobs), -1)[:, -pad - R * j0:][:, :n]


class Kernels:
    """Tabulated kernel profiles of the legs of FlatSkyBiases fb (x, y and their spectra), on x in [-pad dx, xmax]
    with spacing dx = pi / (os_ lmax), and the leg pairs (a at n, c at n') whose response kernels S^{ac} are
    evaluated (one of each pair related by S^{ca}(k) = conj S^{ac}(k))."""

    def __init__(self, fb, os_=32, xmax=0.6):
        lmax = self.lmax = fb.lmax
        self.os_, self.shift = os_, fb.shift
        Cg = fb.Cg[:lmax + 1]
        if fb.Cp is not None:
            ip = 1j * fb.Cp[:lmax + 1]
            Cg = (Cg + ip, Cg - ip)
        ps = self.ps = _pairs(fb.x, fb.y, Cg, shift=fb.shift)
        self.dx = np.pi / (os_ * max(lmax, 1))
        self.pad = 4
        self.ngrid = int(xmax / self.dx) + 2 * self.pad + 8
        self.xmax = xmax
        jobs, psc, psy, ofs, comp = [], [], [], [], []
        for k in ps.K:
            ofs.append(len(jobs))
            c3 = [-1, -1, -1]
            for j, (c, lst) in enumerate(k.items):
                c3[COMPS.index(c)] = j
                for sy, spec in lst:
                    if np.iscomplexobj(spec):
                        if np.abs(np.imag(spec)).max() > 1e-12 * np.abs(spec).max():
                            raise ValueError("the two-centre N1 requires real kernel spectra")
                        spec = np.real(spec)
                    jobs.append((spec, k.s, sy))
                    psc.append(k.s)
                    psy.append(sy)
            comp.append(c3)
        self.empty = not jobs
        if self.empty:
            return
        if max(abs(s) for s in psc) > 4 or max(abs(s) for s in psy) > 6:
            raise ValueError("the two-centre N1 supports leg spins |s| <= 4")
        t = time.time()
        self.tab = np.ascontiguousarray(_bessel_tabs(jobs, self.ngrid, self.pad, self.dx, fb.shift, nthreads=fb.nt).T)   # (ngrid, nprof)
        self.t_tables = time.time() - t
        self.psc, self.ofs, self.comp = _iarr(psc), _iarr(ofs), _iarr(comp)
        # one stored pair per class under swapping the legs and conjugating both (ps.canon):
        # S^{ca}(y) = conj S^{ac}(-y) and S^{a*c*}(y) = conj S^{ac}(y)
        need = {}
        for A, B, C, D in ps.tidx:
            for a, c in ((A, C), (B, D), (A, D), (B, C)):
                need.setdefault(ps.canon(a, c)[0], len(need))
        self.plist = sorted(need, key=need.get)
        self.pidx = need
        self.pa, self.pc = _iarr([p[0] for p in self.plist]), _iarr([p[1] for p in self.plist])

    def ref(self, a, c):
        """(index of the stored pair, flag): S^{ac} is the stored one (flag 0), its swap (1), its conjugate (2) or
        both (3)."""
        rep, (cf, sw) = self.ps.canon(a, c)
        return self.pidx[rep], sw + 2 * cf

    def _common(self):
        return (ctypes.c_int(self.tab.shape[1]), ctypes.c_int64(self.ngrid), ctypes.c_double(self.dx),
                ctypes.c_int(self.pad), _P(self.tab), _P(self.psc, _ip), _P(self.ofs, _ip),
                _P(self.comp, _ip), ctypes.c_int(len(self.plist)), _P(self.pa, _ip), _P(self.pc, _ip))

    def cart(self, N, D, tc, tcap, ctw, nthreads=None, out=None):
        """Re S + Im S of the leg pairs on an N x N grid (FFT order, spacing D) on the cap of radius tcap about the
        midpoint, tapered over ctw at its edge, times -1/2 and the pixel area: array (npair, N, N)."""
        R = np.empty((len(self.plist), N, N)) if out is None else out
        nt = config.NTHREADS if nthreads is None else nthreads
        check_alloc(_clib().s_maps_cart(ctypes.c_int(N), ctypes.c_double(D), ctypes.c_double(tc), ctypes.c_double(tcap),
                                        ctypes.c_double(ctw), *self._common(), _P(R), ctypes.c_int(nt)), "s_maps_cart")
        return R

    def rings(self, rr, wr, nphi, tc, nthreads=None, out=None):
        """Re S + Im S of the leg pairs on rings of radii rr about the midpoint (nphi azimuths), times -wr/2."""
        F = np.empty((len(self.plist), len(rr), nphi)) if out is None else out
        nt = config.NTHREADS if nthreads is None else nthreads
        check_alloc(_clib().s_maps_r_flat(ctypes.c_int(len(rr)), _P(rr), _P(wr), ctypes.c_int(nphi),
                                          ctypes.c_double(tc), *self._common(), _P(F), ctypes.c_int(nt)),
                    "s_maps_r_flat")
        return F


def _canon_prod(r1, r2):
    """Canonical key (i1, i2, df) of a real pair product Re[S1(k) S2(-k) + S1(-k) S2(k)], where r1 = (i1, f1) and
    r2 = (i2, f2): invariant under swapping r1 <-> r2 and XORing both flags by 1, 2 or 3 (depends only on f1 ^ f2)."""
    (i1, f1), (i2, f2) = r1, r2
    if i1 > i2:
        i1, i2 = i2, i1
    return (i1, i2, f1 ^ f2)


def n1u(fb, clpp, Lmax, Lp, beta_max=None, Lsplit=100, rk=None, os_=32, taper=0.2,
        cap_taper=0.5, R_low=np.radians(25.0), low_taper=0.3, box_pad=2.0, nr_fac=0.20, beta_extra=2.0,
        ring_fac=3.0, margin=40, sigma=20.0, matrix=False, verbose=False, kernels=None, smooth=1.0):
    """Unnormalized flat-sky N1 of FlatSkyBiases fb for L = 0..Lmax by the two-centre method (accurate for L >~ 30
    with the default separations), and with matrix=True its derivative with respect to C^phiphi_L' (L' <= Lp).
    Returns (N1u, matrix or None, info).  Parameters as FullSkyBiases.N1u (beta_max and rk: default estimators.n1_angles), and: Lsplit, sigma: centre and width of
    the erf partition between the ring (low L') and Cartesian (high L') passes; R_low, low_taper, nr_fac: radius,
    taper fraction and radial nodes (per unit of the band 2 lmax + Lsplit + 4 sigma and radius) of the rings;
    box_pad: side of the Cartesian box over the cap diameter; ring_fac: extra wavenumber room for the cap taper.

    The Cartesian pass samples the lens wavevectors on a grid of spacing dk ~ 10 (2 pi over the box), too coarse to
    resolve a unit-width ring in L'.  Its samples are therefore binned linearly in L' and the bins smoothed with a
    kernel of width smooth * dk, chosen so that binning and smoothing together leave a quintic in L' unchanged (for
    a continuous distribution of samples), before the erf partition is applied.  The matrix is the smoothed
    histogram; the scalar pass contracts the samples with the transposed operation applied to C^phiphi, so that
    N1u = matrix @ clpp to rounding error for any C^phiphi, including one cut off below 2 lmax."""
    lmax = fb.lmax
    beta_max, rk = (a if v is None else v for v, a in zip((beta_max, rk), n1_angles(lmax)))
    cl = np.asarray(clpp, float)[:Lp + 1].copy()
    cl[0] = 0.0                                              # a lens monopole does not deflect
    info = {}
    T0 = time.time()
    xmax = max(beta_max + rk, R_low + beta_max / 2) + 0.01
    for name, v, lo in (("beta_max", beta_max, 0), ("rk", rk, 0), ("R_low", R_low, 0), ("taper", taper, 0),
                        ("cap_taper", cap_taper, 0), ("low_taper", low_taper, 0), ("sigma", sigma, 0),
                        ("box_pad", box_pad, 1), ("smooth", smooth, 0)):
        if not v > lo:
            raise ValueError(f"{name} must be > {lo}, not {v}")
    if Lsplit < 0:
        raise ValueError(f"Lsplit must be >= 0, not {Lsplit}")
    if beta_max > np.pi / 2:
        raise ValueError("beta_max must be <= pi/2 (the separations are in the plane)")
    if kernels is None or kernels.xmax < xmax or kernels.os_ != os_ or kernels.shift != fb.shift:
        kernels = Kernels(fb, os_, xmax)
    fl = info["kernels"] = kernels
    nout = (Lmax + 1,) + ((Lp + 1,) if matrix else ())
    if fl.empty or not fl.plist:
        out = np.zeros(nout, complex)
        return (out @ cl if matrix else out), (out if matrix else None), info
    ps = fl.ps
    nt = fb.nt
    extra = int(beta_extra * np.pi / (taper * beta_max))
    # separations: the nodes below beta_max of Gauss-Legendre in cos(beta) (uniform in beta, the density of the band
    # (2 lmax + Lmax) / 2 + extra over [0, pi]), with weights for beta dbeta
    bth, bw = wigner.gl_nodes((2 * lmax + Lmax) // 2 + 2 + extra)
    sel = bth <= beta_max
    if not np.any(sel):
        raise ValueError(f"no integration nodes below beta_max = {beta_max}")
    bth, bw = bth[sel], bw[sel] * bth[sel] / np.sin(bth[sel])
    bwt = _sin2((beta_max - bth) / (taper * beta_max))
    # Deduplicate quads using the exact real pair-product symmetry (depends only on {i1, i2} and f1 ^ f2):
    # cuts 36 -> 12 for GMV, 16 -> 6 for EB, 4 -> 2 for T
    quad_map, quads, quad_prods, tq = {}, [], [], []
    prod_map, prods = {}, []
    for A, B, C, D in ps.tidx:
        p1 = _canon_prod(fl.ref(A, C), fl.ref(B, D))
        p2 = _canon_prod(fl.ref(A, D), fl.ref(B, C))
        key = (p1, p2) if p1 <= p2 else (p2, p1)
        iq = quad_map.get(key)
        if iq is None:
            iq = len(quads)
            quad_map[key] = iq
            quads.append((A, B, C, D))
            ip1 = prod_map.setdefault(p1, len(prods))
            if ip1 == len(prods):
                prods.append(p1)
            ip2 = prod_map.setdefault(p2, len(prods))
            if ip2 == len(prods):
                prods.append(p2)
            quad_prods.append((ip1, ip2))
        tq.append(iq)
    nquad = len(quads)

    def whi(t):
        return 0.5 * (1 + erf((t - Lsplit) / sigma))

    # ---- low L': rings, FFT in azimuth, Hankel transform in radius -------------------------------------------
    Llow = min(int(Lsplit + 4 * sigma), Lp)
    Lps = np.arange(Llow + 1)
    n_r = max(16, int(nr_fac * (2 * lmax + Llow) * R_low) + 20)
    rr, rw_r = _half_gl(n_r, R_low)                                   # rw_r includes r dr
    rtap = _sin2((R_low - rr) / (low_taper * R_low))
    mtop = int(Llow * R_low + margin)
    Jtab = np.ascontiguousarray(jn_upto(mtop, np.outer(Lps + fb.shift, rr)).transpose(0, 2, 1), dtype=float)   # (m, r, L')
    wl = np.ascontiguousarray((2 * (Lps + fb.shift)) / (4 * np.pi) * (1 - whi(Lps)) * (1.0 if matrix else cl[:Llow + 1]),
                              dtype=float)
    wl[0] = 0.0
    # ---- high L': Cartesian cap -------------------------------------------------------------------------------
    Kh = max(2 * lmax, Lp) + Lp + 2 + ring_fac * np.pi / (cap_taper * rk)
    Dh = 2 * np.pi / Kh

    def grid_size(beta):
        N = ducc0.fft.good_size(int(np.ceil(box_pad * 2 * (beta / 2 + rk) / Dh)) + 2)
        while N % 2:
            N = ducc0.fft.good_size(N + 1)
        return N

    # smoothing kernel of the L' histogram of the grid: width smooth * (largest grid spacing in wavenumber), a
    # combination of Gaussians of widths s, s sqrt 2, s sqrt 3 whose second and fourth moments cancel those of
    # the linear binning, so that the smoothed histogram is exact for a quintic in L'
    sk = max(smooth * Kh / grid_size(bth[0]), 1.0)
    W = int(np.ceil(6 * np.sqrt(3) * sk))
    nk_arr = np.arange(-W, W + 1.0)
    gs = [np.exp(-nk_arr ** 2 / (2 * j * sk ** 2)) for j in (1, 2, 3)]
    gs = [g / g.sum() for g in gs]
    A = np.array([[1.0] * 3, [(nk_arr ** 2 * g).sum() for g in gs], [(nk_arr ** 4 * g).sum() for g in gs]])
    kern = np.array(gs).T @ np.linalg.solve(A, [1.0, -1.0 / 6, 0.1])
    Lh = Lp + W
    info["smooth_width"] = sk
    # Xi and Xh are real (complex phases sit only in h_t conj(h_u))
    if matrix:
        Xi = np.zeros((nquad, len(bth), Llow + 1))                    # ring pass, exact in L'
        Xh = np.zeros((nquad, len(bth), Lh + 1))                      # Cartesian pass, binned (not yet smoothed)
    else:
        clc = np.ascontiguousarray(np.convolve(whi(np.arange(Lp + 1)) * cl, kern)[W:])
        Xi = np.zeros((nquad, len(bth)))
    refs = [fl.ref(a, c) for (A, B, C, D) in quads for a, c in ((A, C), (B, D), (A, D), (B, C))]
    qi, qsw = _iarr([r[0] for r in refs]), _iarr([r[1] for r in refs])
    tk = tf = tc_ = tl = 0.0
    sizes = set()
    npair = len(fl.plist)
    pi1 = _iarr([p[0] for p in prods])
    pi2 = _iarr([p[1] for p in prods])
    pdf = _iarr([p[2] for p in prods])
    nprod = len(prods)
    # Preallocate reusable work buffers across separations to avoid repeated large mmap/munmap page faults
    N_max = grid_size(beta_max)
    R_pool = np.empty(npair * N_max * N_max, float)
    H_pool = np.empty(npair * N_max * (N_max // 2 + 1), complex)
    max_mb = int(2 * lmax * (beta_max / 2) + margin)
    max_nphi = 2 * ducc0.fft.good_size((max_mb + min(max_mb, mtop)) // 2 + 2)
    F_pool = np.empty(npair * n_r * max_nphi, float)
    Rh_pool = np.empty(npair * n_r * (max_nphi // 2 + 1), complex)
    acc = np.empty((nquad, Lh + 1) if matrix else nquad)
    # the ring passes of several separations share one Hankel transform (a matrix product with the Bessel table,
    # which is then read once per chunk): chunk of about 128 MB of ring modes
    nchunk = max(1, int(16e6 // (max(mtop + 1, 1) * npair * n_r)))
    Gp_pool = np.empty((mtop + 1, nchunk * npair, n_r))
    Gn_pool = np.empty((max(mtop, 1), nchunk * npair, n_r))
    stride_m = nchunk * npair * n_r
    pv_buf = np.empty((nprod, nchunk, Llow + 1) if matrix else (nprod, nchunk), float)
    chunk_meta = []
    clib = _clib()

    def low_flush():
        """Hankel transform of the ring modes of the separations in chunk and their contribution to Xi."""
        nb = len(chunk_meta)
        mc = max(m_k for _, m_k in chunk_meta)                        # highest m active in this chunk
        for k, (_, m_k) in enumerate(chunk_meta):
            if m_k < mc:
                sl = slice(k * npair, (k + 1) * npair)
                Gp_pool[m_k + 1:mc + 1, sl] = 0.0
                Gn_pool[m_k:mc, sl] = 0.0
        pv = pv_buf[:, :nb, :] if matrix else pv_buf[:, :nb]
        pv = np.ascontiguousarray(pv) if nb < nchunk else pv
        check_alloc(clib.hankel_low_c(
            ctypes.c_int(mc), ctypes.c_int(nb), ctypes.c_int(npair), ctypes.c_int(n_r), ctypes.c_int(Llow + 1),
            ctypes.c_int64(stride_m), _P(Gp_pool), _P(Gn_pool), _P(Jtab), _P(wl),
            ctypes.c_int(nprod), _P(pi1, _ip), _P(pi2, _ip), _P(pdf, _ip),
            ctypes.c_int(1 if matrix else 0), _P(pv), ctypes.c_int(nt)), "hankel_low_c")
        ibs = [ib for ib, _ in chunk_meta]
        bw_k = bwt[ibs]
        if matrix:
            w_bw = bw_k[:, None] * wl
            for iq, (ip1, ip2) in enumerate(quad_prods):
                Xi[iq, ibs] += w_bw * (pv[ip1] + pv[ip2])
        else:
            for iq, (ip1, ip2) in enumerate(quad_prods):
                Xi[iq, ibs] += bw_k * (pv[ip1] + pv[ip2])
        chunk_meta.clear()
    for ib, beta in enumerate(bth):
        if bwt[ib] == 0:
            continue
        tc = beta / 2
        tcap = tc + rk
        N = grid_size(beta)
        sizes.add(N)
        nk = N // 2 + 1
        t0 = time.time()
        R = R_pool[:npair * N * N].reshape(npair, N, N)
        fl.cart(N, Dh, tc, tcap, cap_taper * rk, nthreads=nt, out=R)
        t1 = time.time()
        H = H_pool[:npair * N * nk].reshape(npair, N, nk)
        ducc0.fft.r2c(R, axes=(1, 2), forward=True, nthreads=nt, out=H)
        t2 = time.time()
        acc.fill(0.0)
        # Apply the partition after smoothing, or its transpose to the supplied spectrum.
        check_alloc(clib.contract_cart(ctypes.c_int(N), ctypes.c_double(Dh), ctypes.c_int(npair), _P(H),
                                       ctypes.c_int(nquad), _P(qi, _ip), _P(qsw, _ip), ctypes.c_double(fb.shift),
                                       ctypes.c_int(Lh), None if matrix else _P(clc), _P(acc), ctypes.c_int(nt)),
                    "contract_cart")
        if matrix:
            Xh[:, ib] += bwt[ib] * acc
        else:
            Xi[:, ib] += bwt[ib] * acc
        t3 = time.time()
        # rings: the azimuthal band of S is about 2 lmax tc; that of the low L' Hankel kernels Llow R_low
        mb = int(2 * lmax * tc + margin)
        mmax = int(min(mb, mtop))
        nphi = 2 * ducc0.fft.good_size((mb + mmax) // 2 + 2)
        wr = np.ascontiguousarray(rw_r * rtap * (2 * np.pi / nphi))
        F = F_pool[:npair * n_r * nphi].reshape(npair, n_r, nphi)
        fl.rings(rr, wr, nphi, tc, nthreads=nt, out=F)
        t4 = time.time()
        nphi_h = nphi // 2 + 1
        Rh = Rh_pool[:npair * n_r * nphi_h].reshape(npair, n_r, nphi_h)
        ducc0.fft.r2c(F, axes=(2,), forward=True, nthreads=nt, out=Rh)      # sum_phi R e^{-i m phi}, m >= 0
        # R = Re S + Im S, so the azimuthal modes of S are S_m = Re Rh_m - Im Rh_m, S_-m = Re Rh_m + Im Rh_m
        rh_sub = Rh[:, :, :mmax + 1]
        k_c = len(chunk_meta)
        sl = slice(k_c * npair, (k_c + 1) * npair)
        Gp_pool[:mmax + 1, sl] = (rh_sub.real - rh_sub.imag).transpose(2, 0, 1)
        if mmax > 0:
            Gn_pool[:mmax, sl] = (rh_sub[:, :, 1:].real + rh_sub[:, :, 1:].imag).transpose(2, 0, 1)
        chunk_meta.append((ib, mmax))
        if len(chunk_meta) == nchunk:
            low_flush()
        t5 = time.time()
        tk += (t1 - t0) + (t4 - t3)
        tf += t2 - t1
        tc_ += t3 - t2
        tl += t5 - t4
    t4 = time.time()
    if chunk_meta:
        low_flush()
    tl += time.time() - t4
    # ---- to L: Hankel transform of Xi in beta ------------------------------------------------------------------
    Ls = np.arange(Lmax + 1)
    out = np.zeros(nout, complex)
    # Group term pairs by (n = u.S - t.S, h) so identical transforms sum real Xi/Xh first (e.g. 36 -> 3 for GMV)
    groups = {}
    for it, (t_, u_) in enumerate(ps.tpairs):
        h = _h(t_, Lmax + 1) * np.conj(_h(u_, Lmax + 1)) * (-1.0) ** t_.S
        if not np.any(h):
            continue
        n = u_.S - t_.S
        key = (n, h.tobytes())
        iq = tq[it]
        if key in groups:
            groups[key][2] += Xi[iq]
            if matrix:
                groups[key][3] += Xh[iq]
        else:
            groups[key] = [n, h, Xi[iq].copy(), Xh[iq].copy() if matrix else None]
    if matrix:
        # Smooth each group's real histogram Xhg (n_beta, Lh+1) directly in L' (avoiding FFT cross-scale roundoff
        # across the large dynamic range of Xhg and C^phiphi) before the beta -> L Hankel transform
        whi_lp = whi(np.arange(Lp + 1.0))
        whi_lp[0] = 0.0
        kern_rev = np.ascontiguousarray(kern[::-1])
        nb = len(bth)
        smh_buf = np.empty((nb, Lp + 1))

        def _smooth_xhg(Xhg):
            if nt > 1 and nb >= 32:
                step = (nb + nt - 1) // nt
                slices = [slice(a, min(a + step, nb)) for a in range(0, nb, step)]

                def _work(sl):
                    smh_buf[sl] = convolve1d(Xhg[sl], kern_rev, axis=1, mode="constant", cval=0.0)[:, :Lp + 1]

                with ThreadPoolExecutor(len(slices)) as ex:
                    list(ex.map(_work, slices))
            else:
                smh_buf[:] = convolve1d(Xhg, kern_rev, axis=1, mode="constant", cval=0.0)[:, :Lp + 1]
            return smh_buf
    Jcache = {}
    for n, h, Xg, Xhg in groups.values():
        if n not in Jcache:
            Jcache[n] = (j_small_orders(abs(n), np.outer(Ls + fb.shift, bth))[abs(n)]
                         * ((-1.0) ** n if n < 0 else 1.0))
        Jm = Jcache[n]
        if matrix:
            Xtot = _smooth_xhg(Xhg) * whi_lp[None, :]
            Xtot[:, :Llow + 1] += Xg
            out += (h * 2 * np.pi)[:, None] * (Jm @ (bw[:, None] * Xtot))
        else:
            out += h * 2 * np.pi * (Jm @ (bw * Xg))
    info.update(t_tables=getattr(fl, "t_tables", 0.0), t_kernels=tk, t_fft=tf, t_contract=tc_, t_low=tl,
                n_beta=int(np.sum(bwt > 0)), grids=sorted(sizes), t_total=time.time() - T0)
    if verbose:
        print(f"flat two-centre N1: tables {info['t_tables']:.1f}s kernels {tk:.1f}s fft {tf:.1f}s contract "
              f"{tc_:.1f}s low {tl:.1f}s; {info['n_beta']} separations; total {info['t_total']:.1f}s", flush=True)
    if matrix:
        return out @ cl, out, info
    return out, None, info
