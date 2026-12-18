"""Flat-sky N1 at all L by the two-centre method of fullsky.biases.FullSkyBiases.N1u, carried over to the plane.

For each separation beta of the two estimator points (Gauss-Legendre nodes, tapered to zero at beta_max) the scalar
response kernels S(y) of the leg pairs are evaluated in the lens position y, with the two points at y = -+(beta/2, 0)
measured from their midpoint.  The kernel profiles are Hankel transforms,
  sum_l (2l+1)/(4 pi) spec_l J_{s_y - s_c}((l + shift) x)    (the flat limit of the full-sky d^l_{s_c s_y}(x)),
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

import numpy as np
import ducc0
from scipy.special import erf

from .. import config, wigner
from ..bessel import j_small_orders, jn_upto
from ..estimators import COMPS, cov_to_spin
from ..fullsky._clib import lib as _clib
from ..fullsky.biases import _pairs, _h

_dp, _ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)


def _P(a, t=_dp):
    return a.ctypes.data_as(t)


def _iarr(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def _sin2(u):
    return np.sin(0.5 * np.pi * np.clip(u, 0, 1)) ** 2


def _bessel_tabs(jobs, xg, shift, chunk=2000):
    """Kernel profiles sum_l (2l+1)/(4 pi) spec_l J_{sy - sc}((l + shift) x) on the signed grid xg, one row per job
    (spec, sc, sy); J_n(-x) = (-1)^n J_n(x), J_{-n} = (-1)^n J_n."""
    ax = np.abs(xg)
    L = max(len(j[0]) for j in jobs)
    nmax = max(abs(sy - sc) for _, sc, sy in jobs)
    C = np.zeros((nmax + 1, L, len(jobs)))
    for i, (spec, sc, sy) in enumerate(jobs):
        n = sy - sc
        C[abs(n), :len(spec), i] = spec * (2 * np.arange(len(spec)) + 1) / (4 * np.pi) * ((-1.0) ** n if n < 0 else 1)
    out = np.zeros((len(jobs), len(xg)))
    k = np.arange(L) + shift
    used = [n for n in range(nmax + 1) if np.any(C[n])]

    def work(a):
        Jn = j_small_orders(nmax, np.outer(ax[a:a + chunk], k))
        for n in used:
            out[:, a:a + chunk] += (Jn[n] @ C[n]).T

    with ThreadPoolExecutor(config.NTHREADS) as ex:         # the special functions release the GIL
        list(ex.map(work, range(0, len(xg), chunk)))
    for i, (spec, sc, sy) in enumerate(jobs):
        out[i] *= np.where(xg < 0, (-1.0) ** (sy - sc), 1.0)
    return out


class Kernels:
    """Tabulated kernel profiles of the legs of FlatSkyBiases fb (x, y and their spectra), on x in [-pad dx, xmax]
    with spacing dx = pi / (os_ lmax), and the leg pairs (a at n, c at n') whose response kernels S^{ac} are
    evaluated (one of each pair related by S^{ca}(k) = conj S^{ac}(k))."""

    def __init__(self, fb, os_=32, xmax=0.6):
        lmax = self.lmax = fb.lmax
        Cg = fb.Cg[:lmax + 1]
        if fb.Cp is not None:
            ip = 1j * fb.Cp[:lmax + 1]
            Cg = (Cg + ip, Cg - ip)
        ps = self.ps = _pairs(fb.x, fb.y, Cg, shift=fb.shift)
        self.dx = np.pi / (os_ * max(lmax, 1))
        self.pad = 4
        self.ngrid = int(xmax / self.dx) + 2 * self.pad + 8
        self.xmax = xmax
        xg = (np.arange(self.ngrid) - self.pad) * self.dx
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
        self.tab = np.ascontiguousarray(_bessel_tabs(jobs, xg, fb.shift))
        self.t_tables = time.time() - t
        self.psc, self.psy, self.ofs, self.comp = _iarr(psc), _iarr(psy), _iarr(ofs), _iarr(comp)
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
        return (ctypes.c_int(len(self.tab)), ctypes.c_long(self.ngrid), ctypes.c_double(self.dx),
                ctypes.c_int(self.pad), _P(self.tab), _P(self.psc, _ip), _P(self.psy, _ip), _P(self.ofs, _ip),
                _P(self.comp, _ip), ctypes.c_int(len(self.plist)), _P(self.pa, _ip), _P(self.pc, _ip))

    def cart(self, N, D, tc, tcap, ctw):
        """Re S + Im S of the leg pairs on an N x N grid (FFT order, spacing D) on the cap of radius tcap about the
        midpoint, tapered over ctw at its edge, times -1/2 and the pixel area: array (npair, N, N)."""
        R = np.empty((len(self.plist), N, N))
        _clib().s_maps_cart(ctypes.c_int(N), ctypes.c_double(D), ctypes.c_double(tc), ctypes.c_double(tcap),
                            ctypes.c_double(ctw), *self._common(), _P(R), ctypes.c_int(config.NTHREADS))
        return R

    def rings(self, rr, wr, nphi, tc):
        """Re S + Im S of the leg pairs on rings of radii rr about the midpoint (nphi azimuths), times -wr/2."""
        F = np.empty((len(self.plist), len(rr), nphi))
        _clib().s_maps_r_flat(ctypes.c_int(len(rr)), _P(rr), _P(wr), ctypes.c_int(nphi), ctypes.c_double(tc),
                              *self._common(), _P(F), ctypes.c_int(config.NTHREADS))
        return F


def n1u(fb, clpp, Lmax, Lp, beta_max=np.radians(8.0), Lsplit=100, rk=np.radians(6.0), os_=32, taper=0.2,
        cap_taper=0.5, R_low=np.radians(25.0), low_taper=0.3, box_pad=2.0, nr_fac=0.3, beta_extra=2.0,
        ring_fac=3.0, margin=40, sigma=20.0, matrix=False, verbose=False, kernels=None):
    """Unnormalized flat-sky N1 of FlatSkyBiases fb for L = 0..Lmax by the two-centre method (accurate for L >~ 30
    with the default separations), and with matrix=True its derivative with respect to C^phiphi_L' (L' <= Lp).
    Returns (N1u, matrix or None, info).  Parameters as FullSkyBiases.N1u, and: Lsplit, sigma: centre and width of
    the erf partition between the ring (low L') and Cartesian (high L') passes; R_low, low_taper, nr_fac: radius,
    taper fraction and radial nodes (per unit of the band 2 lmax + Lsplit + 4 sigma and radius) of the rings;
    box_pad: side of the Cartesian box over the cap diameter; ring_fac: extra wavenumber room for the cap taper."""
    lmax = fb.lmax
    cl = np.asarray(clpp, float)[:Lp + 1]
    clc = np.ascontiguousarray(cl)
    info = {}
    T0 = time.time()
    xmax = max(beta_max + rk, R_low + beta_max / 2) + 0.01
    if kernels is None or kernels.xmax < xmax:
        kernels = Kernels(fb, os_, xmax)
    fl = info["kernels"] = kernels
    nout = (Lmax + 1,) + ((Lp + 1,) if matrix else ())
    if fl.empty or not fl.plist:
        out = np.zeros(nout)
        return (out @ cl if matrix else out), (out if matrix else None), info
    ps = fl.ps
    nt = config.NTHREADS
    extra = int(beta_extra * np.pi / (taper * beta_max))
    bth, bw = wigner.gl_nodes((2 * lmax + Lmax) // 2 + 2 + extra)
    sel = bth <= beta_max
    bth, bw = bth[sel], bw[sel] * bth[sel] / np.sin(bth[sel])        # weights for beta dbeta on [0, pi]
    bwt = _sin2((beta_max - bth) / (taper * beta_max))
    quads, tq = {}, []
    for q in ps.tidx:                                 # distinct leg sets (A, B, C, D); the sign (-1)^S_t comes later
        tq.append(quads.setdefault(tuple(q), len(quads)))
    quads = list(quads)
    Xi = np.zeros((len(quads), len(bth)) + ((Lp + 1,) if matrix else ()), complex)

    def whi(t):
        return 0.5 * (1 + erf((t - Lsplit) / sigma))

    # ---- low L': rings, FFT in azimuth, Hankel transform in radius -------------------------------------------
    Llow = min(int(Lsplit + 4 * sigma), Lp)
    Lps = np.arange(Llow + 1)
    rr, rw = np.polynomial.legendre.leggauss(int(nr_fac * (2 * lmax + Llow) * R_low) + 20)
    rr, rw = 0.5 * R_low * (rr + 1), 0.5 * R_low * rw
    rtap = _sin2((R_low - rr) / (low_taper * R_low))
    mtop = int(min(2 * lmax, Llow * R_low + margin))
    Jtab = jn_upto(mtop, np.outer(Lps + fb.shift, rr)).transpose(0, 2, 1).copy()   # (m, r, L')
    wl = (2 * (Lps + fb.shift)) / (4 * np.pi) * (1 - whi(Lps)) * (1.0 if matrix else cl[:Llow + 1])
    # ---- high L': Cartesian cap -------------------------------------------------------------------------------
    Kh = 2 * lmax + Lp + 2 + ring_fac * np.pi / (cap_taper * rk)
    Dh = 2 * np.pi / Kh
    refs = [fl.ref(a, c) for (A, B, C, D) in quads for a, c in ((A, C), (B, D), (A, D), (B, C))]
    qi, qsw = _iarr([r[0] for r in refs]), _iarr([r[1] for r in refs])
    tk = tf = tc_ = tl = 0.0
    sizes = set()
    npair = len(fl.plist)
    sgm = ((-1.0) ** np.arange(1, mtop + 1))[:, None, None]
    # the ring passes of several separations share one Hankel transform (a matrix product with the Bessel table,
    # which is then read once per chunk): chunk of about 128 MB of ring modes
    nchunk = max(1, int(16e6 // ((mtop + 1) * npair * len(rr))))
    chunk = []

    def low_flush():
        """Hankel transform of the ring modes of the separations in chunk and their contribution to Xi."""
        nb = len(chunk)
        Gp = np.zeros((mtop + 1, nb * npair, len(rr)))
        Gn = np.zeros((mtop + 1, nb * npair, len(rr)))
        for k, (_, gp, gn) in enumerate(chunk):
            Gp[:len(gp), k * npair:(k + 1) * npair] = gp
            Gn[1:len(gn) + 1, k * npair:(k + 1) * npair] = gn
        # S~_{+m} = (-i)^m A_m, S~_{-m} = (-1)^m i^m B_m with real A, B (the Hankel transforms of the real ring modes),
        # so that sum_m (-1)^m S~1_m S~2_{-m} = A1_0 A2_0 + sum_{m >= 1} (A1_m B2_m + B1_m A2_m) is real
        P = np.matmul(Gp, Jtab).reshape(mtop + 1, nb, npair, Llow + 1)
        Nm = np.matmul(Gn[1:], Jtab[1:]).reshape(mtop, nb, npair, Llow + 1)
        ibs = [ib for ib, _, _ in chunk]
        bw_k = bwt[ibs][:, None]

        def lowget(a, c):
            """A_m (m >= 0) and B_m (m >= 1) of the pair (a, c): arrays (m, separation, L').  Swapped legs,
            S~^{ca}_m = conj S~^{ac}_{-m}: (A, B) -> (-1)^m (B, A); conjugate legs, S~^{a*c*}_m = (-1)^m conj
            S~^{ac}_{-m}: (A, B) -> (B, A); A_0 is unchanged."""
            i, flag = fl.ref(a, c)
            A, B = P[:, :, i], Nm[:, :, i]
            if flag == 0:
                return A, B
            if flag == 3:
                return np.concatenate([A[:1], sgm * A[1:]]), sgm * B
            s = sgm if flag == 1 else 1.0
            return np.concatenate([A[:1], s * B]), s * A[1:]

        for iq, (A, B, C, D) in enumerate(quads):
            v = 0
            for (a1, c1), (a2, c2) in (((A, C), (B, D)), ((A, D), (B, C))):
                p1, n1 = lowget(a1, c1)
                p2, n2 = lowget(a2, c2)
                v = v + p1[0] * p2[0] + np.einsum("mkl,mkl->kl", p1[1:], n2) + np.einsum("mkl,mkl->kl", n1, p2[1:])
            if matrix:
                Xi[iq, ibs, :Llow + 1] += bw_k * wl * v
            else:
                Xi[iq, ibs] += bwt[ibs] * (v @ wl)
        chunk.clear()

    for ib, beta in enumerate(bth):
        if bwt[ib] == 0:
            continue
        tc = beta / 2
        tcap = tc + rk
        N = ducc0.fft.good_size(int(np.ceil(box_pad * 2 * tcap / Dh)) + 2)
        while N % 2:
            N = ducc0.fft.good_size(N + 1)
        sizes.add(N)
        t0 = time.time()
        R = fl.cart(N, Dh, tc, tcap, cap_taper * rk)
        t1 = time.time()
        H = ducc0.fft.r2c(R, axes=(1, 2), forward=True, nthreads=nt)
        del R
        t2 = time.time()
        acc = np.zeros((len(quads), Lp + 1) if matrix else len(quads), complex)
        _clib().contract_cart(ctypes.c_int(N), ctypes.c_double(Dh), ctypes.c_int(npair), _P(H),
                              ctypes.c_int(len(quads)), _P(qi, _ip), _P(qsw, _ip), ctypes.c_double(fb.shift),
                              ctypes.c_double(Lsplit), ctypes.c_double(sigma), ctypes.c_int(Lp),
                              None if matrix else _P(clc), _P(acc), ctypes.c_int(nt))
        del H
        Xi[:, ib] += bwt[ib] * acc
        t3 = time.time()
        # rings: the azimuthal band of S is about 2 lmax tc; that of the low L' Hankel kernels Llow R_low
        mb = int(min(2 * lmax, 2 * lmax * tc + margin))
        mmax = int(min(mb, mtop))
        nphi = ducc0.fft.good_size(mb + mmax + 2)
        nphi += nphi % 2
        wr = np.ascontiguousarray(rw * rr * rtap * (2 * np.pi / nphi))
        R = fl.rings(rr, wr, nphi, tc)
        t4 = time.time()
        Rh = ducc0.fft.r2c(R, axes=(2,), forward=True, nthreads=nt)       # sum_phi R e^{-i m phi}, m >= 0
        del R
        # R = Re S + Im S, so the azimuthal modes of S are S_m = Re Rh_m - Im Rh_m, S_-m = Re Rh_m + Im Rh_m
        chunk.append((ib, (Rh[:, :, :mmax + 1].real - Rh[:, :, :mmax + 1].imag).transpose(2, 0, 1),
                      (Rh[:, :, 1:mmax + 1].real + Rh[:, :, 1:mmax + 1].imag).transpose(2, 0, 1)))
        del Rh
        if len(chunk) == nchunk:
            low_flush()
        t5 = time.time()
        tk += (t1 - t0) + (t4 - t3)
        tf += t2 - t1
        tc_ += t3 - t2
        tl += t5 - t4
    t4 = time.time()
    if chunk:
        low_flush()
    tl += time.time() - t4
    # ---- to L: Hankel transform of Xi in beta ------------------------------------------------------------------
    Ls = np.arange(Lmax + 1)
    out = np.zeros(nout, complex)
    for it, (t_, u_) in enumerate(ps.tpairs):
        h = _h(t_, Lmax + 1) * np.conj(_h(u_, Lmax + 1)) * (-1.0) ** t_.S
        n = u_.S - t_.S
        Jm = j_small_orders(abs(n), np.outer(Ls + fb.shift, bth))[abs(n)] * ((-1.0) ** n if n < 0 else 1.0)
        X = Xi[tq[it]]
        out += (h * 2 * np.pi)[:, None] * (Jm @ (bw[:, None] * X)) if matrix else h * 2 * np.pi * (Jm @ (bw * X))
    info.update(t_tables=getattr(fl, "t_tables", 0.0), t_kernels=tk, t_fft=tf, t_contract=tc_, t_low=tl,
                n_beta=int(np.sum(bwt > 0)), grids=sorted(sizes), t_total=time.time() - T0)
    if verbose:
        print(f"flat two-centre N1: tables {info['t_tables']:.1f}s kernels {tk:.1f}s fft {tf:.1f}s contract "
              f"{tc_:.1f}s low {tl:.1f}s; {info['n_beta']} separations; total {info['t_total']:.1f}s", flush=True)
    if matrix:
        return out @ cl, out, info
    return out, None, info
