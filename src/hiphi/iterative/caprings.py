"""Data-space Wiener filter for a small patch around the pole (CapLensingOp): the system, its preconditioner from the covariance
between the rings, and the choice between that and the one on a plane (capflat.py)."""
import copy
import weakref

import ducc0
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import blas, cho_factor, cho_solve, lapack

from ..maps import cap_mmax, gaussian_alm, nalm, packed_index
from ._threads import _blas_single_thread, _get_ring_pool
from .capflat import CapFlatPrecond, suits_plane
from .harmonic import PerMode, _CurvedDatOp, _extrapolate_noise
from .noise import _apply_ninv_P, _sqrt_ninv_P, rdot


def _jacobi_sum(x, a, b, coef):
    """sum_n coef[n] P_n^(a, b)(x)"""
    if len(coef) == 0:
        return np.zeros_like(x, dtype=float)
    p0 = np.ones_like(x, dtype=float)
    if len(coef) == 1:
        return coef[0] * p0
    p1 = 0.5 * (a - b + (a + b + 2) * x)
    out = coef[0] * p0 + coef[1] * p1
    for n in range(2, len(coef)):
        c = 2 * n + a + b
        p2 = ((c - 1) * (c * (c - 2) * x + a * a - b * b) * p1 - 2 * (n + a - 1) * (n + b - 1) * c * p0) / (
            2 * n * (n + a + b) * (c - 2))
        p0, p1 = p1, p2
        out += coef[n] * p2
    return out


class RingCovariance:
    """Covariance sum_l C_l lambda_lm(i) lambda_lm(j) of the azimuthal modes m of (T, Q, -i U) on the rings i, j at colatitudes th, from
    Fourier transforms of the correlation functions in the azimuth difference.  CT, CE, CB, CX: spectra including
    the beams; mring: largest order that reaches each ring (rising with th)."""

    def __init__(self, th, mring, spectra, fields):
        CT, CE, CB, CX = spectra
        ld = len(CT) - 1
        self.th, self.mring, self.T, self.P = th, mring, "T" in fields, "E" in fields
        l = np.arange(ld + 1)
        w = (2 * l + 1) / (4 * np.pi)
        bmax = max(min(2 * float(th[-1]), np.pi), 1e-6)
        beta = np.linspace(0, bmax, int(np.ceil(bmax * max(ld, 1) / 0.04)) + 4)
        x, f = np.cos(beta), []
        if self.T:
            f.append(_jacobi_sum(x, 0, 0, w * CT))
        if self.P:                                            # without the factors cos^4, sin^4 and sin^2 / 4 of beta
            f += [_jacobi_sum(x, 0, 4, (w * (CE + CB))[2:]), _jacobi_sum(x, 4, 0, (w * (CE - CB))[2:])]
            if self.T:
                k = l[2:].astype(float)
                f.append(_jacobi_sum(x, 2, 2, (w * CX)[2:] * np.sqrt((k + 1) * (k + 2) / ((k - 1) * k))))
        self.nc = self.T + 2 * self.P
        self.xi = CubicSpline(beta, np.stack(f, 1))

    def row(self, i, js):
        """(nc, nc, len(js), mring[i] + 1): ring i with the rings js, which lie further from the pole"""
        M = int(self.mring[i])
        N = ducc0.fft.good_size(2 * M + 2, True)
        N *= 1 + N % 2
        e = np.exp(0.5j * (2 * np.pi / N) * np.arange(N // 2 + 1))
        ci, si, cj, sj = np.cos(self.th[i] / 2), np.sin(self.th[i] / 2), np.cos(self.th[js] / 2), np.sin(self.th[js] / 2)
        V = (ci * sj)[:, None] * e - (si * cj)[:, None] * e.conj()
        f = np.moveaxis(self.xi(2 * np.arcsin(np.minimum(np.abs(V), 1.0))), -1, 0)
        out = np.empty((self.nc, self.nc, len(js), M + 1))

        def modes(h):                                         # Fourier coefficients of orders m and -m
            c = ducc0.fft.c2r(h, axes=(1,), lastsize=N, forward=True, inorm=2)
            return c[:, :M + 1], c[:, -np.arange(M + 1)]
        if self.T:
            out[0, 0] = modes(f[0].astype(complex))[0]
        if self.P:
            U = (ci * cj)[:, None] * e.conj() + (si * sj)[:, None] * e
            k = self.nc - 2
            Fp, Fm = modes(f[k] * (U * U) ** 2)
            Gp, Gm = modes(f[k + 1] * (V * V) ** 2)
            out[k, k], out[k + 1, k + 1] = (Fp + Fm + Gp + Gm) / 4, (Fp + Fm - Gp - Gm) / 4
            out[k, k + 1], out[k + 1, k] = (Fm - Fp + Gm - Gp) / 4, (Fm - Fp + Gp - Gm) / 4
            if k:
                for h, a, b in ((U * V, 0, 1), (U.conj() * V, 1, 0)):
                    Xp, Xm = modes(f[3] * h * h)
                    if a == 0:
                        out[0, 1], out[0, 2] = (Xp + Xm) / 2, (Xm - Xp) / 2
                    else:
                        out[1, 0], out[2, 0] = (Xp + Xm) / 2, (Xp - Xm) / 2
        return out


class CapRingPrecond:
    """(1 + W K W)^-1 for pixel maps on the rings of a patch around the pole, with K = P B C B^T P^T the covariance of an isotropic
    signal (that of the lensed CMB) and W^2 = N^-1.  The Fourier modes of different m on the rings are independent for noise that only
    depends on theta, and K is then a small matrix for each m between the rings: no harmonic coefficients are needed.  The
    inverses are those for the typical noise of the observed pixels of each ring; for other noise and masks an inner conjugate
    gradient iteration uses them as its preconditioner.  This suits round patches with holes and varying depth, and other
    outlines for polarization but usually not for temperature (suits()).  Rings next to the pole with too few pixels for the signal (HEALPix), where it is aliased
    between orders m, are solved together as one block of pixels.  Rings and orders with a negligible signal are left out and the
    matrices are in single precision where the S/N is not too high: as a preconditioner, this can only change the number of
    iterations of the filter."""

    is_disjoint = True                                        # (WienerFilter then calls apply_dual_bj)
    tol_inner = 1e-2                                          # of the inner iteration, for the squared residual (r, M r)
    snr_single = 1e3                                          # largest S/N (in power) of an order m for single precision
    inner = 0                                                 # number of iterations of the last solution
    max_polar = 1500                                          # largest number of pixels of the polar block
    max_bytes = 4e9                                           # largest memory for which MAPLensing chooses it by itself

    @staticmethod
    def nbytes(noise):
        """Approximate peak memory of the set-up (bytes)"""
        th = np.sort(noise.geom["theta"])
        m = np.array([cap_mmax(noise.lmax_dat, x) for x in np.sin(np.minimum(th, np.pi / 2))])
        nc, n = len(noise.fields), len(th)                    # (EB: Q and U)
        return 8.0 * nc ** 2 * np.sum((n - np.arange(n)) * (m + 1.0)) + 4.0 * nc ** 2 * np.sum(np.cumsum(np.bincount(m)[::-1]) ** 2.0)

    def __init__(self, noise, C, fields, eps=1e-2):
        self.noise, self.fields = noise, fields
        self._nthreads = noise.nthreads
        g, ld = noise.geom, noise.lmax_dat
        self._Cl = C = np.asarray(C, float)[:ld + 1]
        order = np.argsort(g["theta"])                        # rings from the pole
        th, nphi = g["theta"][order], g["nphi"].astype(int)
        rs = g["ringstart"].astype(int)

        def ring_mean(a):                                     # (weighted by a itself: the depth where the ring is observed)
            return np.array([np.sum(a[s:s + n] ** 2) / max(np.sum(a[s:s + n]), 1e-300) for s, n in zip(rs, nphi)])
        ninv = [noise.ninv_T] if "T" in fields else []
        w = [ring_mean(a) for a in ninv]
        if "E" in fields:
            ninv += [noise.ninv_P[0], noise.ninv_P[2]]
            w += [ring_mean(0.5 * (ninv[-1] + ninv[-2]))] * 2
        self.nc = nc = len(w)
        self._geom = dict(nphi=g["nphi"], phi0=g["phi0"], ringstart=g["ringstart"])
        ring = np.empty(noise.npix, int)
        for r, (s, n) in enumerate(zip(rs, nphi)):
            ring[s:s + n] = r
        # square root of the noise weight relative to its ring average

        def relative(a, x):
            return np.divide(a, x[ring], out=np.zeros(noise.npix), where=x[ring] > 0)
        self._gain_T = np.sqrt(relative(ninv[0], w[0])) if "T" in fields else None
        self._gain_P = _sqrt_ninv_P([None if a is None else relative(a, w[-1]) for a in noise.ninv_P]) if "E" in fields else None
        obs = [self._gain_T > 0] if "T" in fields else []
        if "E" in fields:
            if noise.ninv_P[1] is None:
                obs += [self._gain_P[0] > 0, self._gain_P[2] > 0]
            else:
                p_obs = (self._gain_P[0] > 0) | (self._gain_P[2] > 0)
                obs += [p_obs, p_obs]
        self._obs = np.stack(obs)
        gains = ([(self._gain_T, w[0])] if "T" in fields else []) + ([(self._gain_P[i], w[-1]) for i in (0, 2)] if "E" in fields else [])
        self.even = all(np.abs(a[x[ring] > 0] - 1).max(initial=0) < 1e-6 for a, x in gains) and (
            "E" not in fields or noise.ninv_P[1] is None)
        n = nphi[order]
        self._D = D = np.sqrt(np.array(w)[:, order] * n)      # (nc, nring)
        bT, bP = noise.beam_T[:ld + 1], noise.beam_P[:ld + 1]
        self._C = (C[:, 0, 0] * bT ** 2, C[:, 1, 1] * bP ** 2, C[:, 2, 2] * bP ** 2, -C[:, 0, 1] * bT * bP)    # (sign of Q)
        s = np.sin(np.minimum(th, np.pi / 2))
        self._mring = np.array([cap_mmax(ld, x) for x in s])  # orders that reach each ring
        self.mmax = int(self._mring.max())
        # variance (relative to the noise) of the orders that a ring aliases
        alias = np.zeros(len(th))
        cand = np.flatnonzero(n <= 2 * self._mring)
        cov = RingCovariance(th, self._mring, self._C, fields)
        for i in cand:
            m = np.arange((n[i] + 1) // 2, self._mring[i] + 1)
            v = cov.row(i, np.array([i]))[:, :, 0]
            alias[i] = max(2 * np.sum(v[c, c][m]) * D[c, i] ** 2 for c in range(nc))
        bad = np.flatnonzero(alias > eps)
        npol = int(bad.max()) + 1 if len(bad) else 0
        while npol and n[:npol].sum() * nc > self.max_polar:
            npol -= 1
        self._extra = extra = np.where(np.arange(len(th)) < npol, 0, alias)
        self._order, self._npol = order, npol
        self._pring = order[:npol]                            # the rings of the polar block and their pixels
        self._ppix = np.concatenate([np.arange(rs[r], rs[r] + nphi[r]) for r in self._pring]) if npol else np.zeros(0, int)
        self._pgeom = dict(nphi=g["nphi"][self._pring], phi0=g["phi0"][self._pring],
                           ringstart=np.r_[0, np.cumsum(nphi[self._pring])[:-1]].astype(np.uint64)) if npol else None
        self.mats = [None] * (self.mmax + 1)
        np_pix = len(self._ppix) * nc
        phases = np.concatenate([g["phi0"][r] + 2 * np.pi * np.arange(nphi[r]) / nphi[r] for r in self._pring]) if npol else None
        pr = np.repeat(np.arange(npol), nphi[self._pring]) if npol else None

        rows = self._map(lambda i: cov.row(i, np.arange(i, len(th))), range(len(th)))

        def covariances(ms, reach):
            """The matrices of the orders ms on the rings from the first of reach"""
            nr = len(reach)
            out = np.zeros((len(ms), nc, nr, nc, nr))
            for k, i in enumerate(reach):
                x = rows[i][..., ms[0]:ms[-1] + 1]
                x = np.moveaxis(x, -1, 0) * D[:, i][:, None, None] * D[:, i:]
                q = len(x)
                out[:q, :, k, :, k:] = x
                out[:q, :, k:, :, k] = x.transpose(0, 2, 3, 1)
            return out.reshape(len(ms), nc * nr, nc * nr)

        def build(ms):
            S = np.zeros((np_pix, np_pix))
            reach = np.flatnonzero(self._mring >= ms[0])
            if len(reach) == 0:
                return S
            for m, K in zip(ms, covariances(ms, reach)):
                pol = reach < npol
                rest = ~pol & (n[reach] > 2 * m)
                kr, kp = np.flatnonzero(np.tile(rest, nc)), np.flatnonzero(np.tile(pol, nc))
                Kpp = K[np.ix_(kp, kp)]
                L = B = None
                kind = np.float32
                if len(kr):
                    A = np.asfortranarray(K[np.ix_(kr, kr)])
                    if np.trace(A) > eps or len(kp):
                        A[np.diag_indices(len(A))] += 1 + np.tile(extra[reach[rest]], nc)
                        L, info = lapack.dpotrf(A, lower=1, overwrite_a=1)
                        if info:
                            raise np.linalg.LinAlgError("ring covariance is not positive definite")
                        if np.max(np.diagonal(L), initial=0) ** 2 > self.snr_single:
                            kind = float
                        if len(kp):
                            H = blas.dtrsm(1.0, L, K[np.ix_(kr, kp)], lower=1)
                            Kpp = Kpp - H.T @ H
                            B = np.asfortranarray(blas.dtrsm(1.0, L, H, lower=1, trans_a=1), kind)
                        L = np.asfortranarray(L, kind)
                if len(kp):                                   # pixel covariance of the polar block, given the other rings
                    ip = reach[pol]
                    sel = np.isin(pr, ip)
                    where = np.searchsorted(ip, pr[sel])
                    e = np.exp(1j * m * phases[sel]) / np.sqrt(nphi[self._pring][pr[sel]])
                    f = np.ones(nc, complex)
                    if nc > 1:
                        f[-1] = 1j
                    idx = np.concatenate([where + c * len(ip) for c in range(nc)])
                    ph = np.concatenate([e * f[c] for c in range(nc)])
                    px = np.concatenate([np.flatnonzero(sel) + c * len(self._ppix) for c in range(nc)])
                    E = np.zeros((len(px), len(kp)), complex)
                    E[np.arange(len(px)), idx] = (1 if m == 0 else np.sqrt(2)) * ph
                    V = E @ Kpp
                    V = np.hstack([V.real, V.imag]) @ np.hstack([E.real, E.imag]).T
                    if len(px) == np_pix:
                        S += V
                    else:
                        S[np.ix_(px, px)] += V
                Kp = None if self.even or not len(kp) else [np.asfortranarray(K[np.ix_(k, kp)], kind) for k in (kr, kp)]
                self.mats[m] = (reach[rest], L, reach[pol], B, Kp)
            return S

        S = sum(self._map(build, self._chunks(self.mmax)))
        self._schur = cho_factor(S + np.eye(np_pix), lower=True) if npol else None
        # Pre-index per-m ring arrays and diagonal shifts to avoid repeated allocations inside inner CG loops
        self._pre = []
        self._max_dim = 0
        for m in range(self.mmax + 1):
            item = self.mats[m]
            if item is None:
                self._pre.append(None)
                continue
            rest, L, pol, B, Kp = item
            ir, ip = order[rest], order[pol]
            ex = None if L is None else np.tile(1 + extra[rest], nc)[:, None].astype(L.dtype)
            if L is not None and L.shape[0] > self._max_dim:
                self._max_dim = L.shape[0]
            self._pre.append((ir, L, pol, ip, B, Kp, ex))

    def clone_for_worker(self, nthreads=1):
        """Thread-safe shallow clone for parallel phi = 0 solves (shares read-only factor matrices)."""
        out = copy.copy(self)
        out._nthreads = int(nthreads)
        out.inner = 0
        return out

    @staticmethod
    def _chunks(mmax):
        return [np.arange(m, min(m + 16, mmax + 1)) for m in range(0, mmax + 1, 16)]

    def _map(self, f, args):
        nt = self._nthreads
        with _blas_single_thread():
            return list(_get_ring_pool(nt).map(f, args)) if nt > 1 else [f(a) for a in args]

    def _run_m(self, f_chunk):
        """Run a per-m chunk function across orders 0..mmax without Python GIL contention on small matrices."""
        nt = self._nthreads
        if nt <= 1 or self._max_dim < 400:
            f_chunk(range(self.mmax + 1))
        else:
            chunks = [range(k, self.mmax + 1, nt) for k in range(nt)]
            self._map(f_chunk, chunks)

    def suits(self, maxiter=40):
        """Whether the inner iteration converges within maxiter iterations, tested on simulated data (and there is little aliasing
        outside the polar block)"""
        if self._extra.max(initial=0) > 10:
            return False
        if self.even:
            return True
        rng = np.random.default_rng(0)
        x = gaussian_alm(self._Cl, rng=rng)
        s = self.noise.apply_ninv_sqrt_pix(self.noise.signal_to_data(np.stack([x["TEB".index(f)] for f in self.fields])))
        self.apply_dual_bj([a + np.where(m, rng.standard_normal(len(a)), 0.0) for a, m in zip(s, self._obs)], maxiter_in=maxiter)
        return self.inner < maxiter

    def factor_nbytes(self):
        a = [x for m in self.mats if m is not None for x in (m[1], m[3], *(m[4] or ())) if x is not None]
        return sum(x.nbytes for x in a) + (self._schur[0].nbytes if self._schur else 0)

    def _leg(self, maps, geom):
        leg = ducc0.sht.map2leg(map=np.ascontiguousarray(maps, float), mmax=self.mmax, nthreads=self._nthreads, **geom)
        leg /= np.sqrt(geom["nphi"].astype(float))[:, None]
        if self.nc > 1:
            leg[-1] *= -1j                                    # the covariances of T, Q and -i U are real
        return leg

    def _pix(self, leg, geom):
        leg /= np.sqrt(geom["nphi"].astype(float))[:, None]
        if self.nc > 1:
            leg[-1] *= 1j
        return ducc0.sht.leg2map(leg=leg, nthreads=self._nthreads, **geom)

    @staticmethod
    def _re(v, kind):
        x = np.empty((v.size, 2), kind, order="F")
        x[:, 0] = v.real.ravel()
        x[:, 1] = v.imag.ravel()
        return x

    @staticmethod
    def _cx(y, shape):
        return (y[:, 0].astype(float) + 1j * y[:, 1]).reshape(shape)

    def signal(self, maps):
        """K maps, for the noise averaged over the rings (without the orders that the rings outside the polar block alias)"""
        leg = self._leg(maps, self._geom)
        out = np.zeros_like(leg)
        pre = self._pre

        def work_chunk(ms):
            for m in ms:
                item = pre[m]
                if item is None:
                    continue
                ir, L, _, ip, _, Kp, ex = item
                if L is not None:                             # K = L L^T - (1 + extra)
                    v = leg[:, ir, m]
                    x = self._re(v, L.dtype)
                    trmm = blas.strmm if L.dtype == np.float32 else blas.dtrmm
                    y = trmm(1.0, L, trmm(1.0, L, x, lower=1, trans_a=1), lower=1, overwrite_b=1)
                    y -= ex * x
                    out[:, ir, m] = self._cx(y, v.shape)
                if Kp is not None:
                    v, vp = leg[:, ir, m], leg[:, ip, m]
                    x, xp = self._re(v, Kp[0].dtype), self._re(vp, Kp[0].dtype)
                    out[:, ir, m] += self._cx(Kp[0] @ xp, v.shape)
                    out[:, ip, m] = self._cx(Kp[0].T @ x + Kp[1] @ xp, vp.shape)

        self._run_m(work_chunk)
        return self._pix(out, self._geom)

    def solve(self, maps):
        """(1 + K)^-1 maps, for the noise averaged over the rings"""
        leg = self._leg(maps, self._geom)
        out = np.zeros_like(leg)
        npol = self._npol
        lp = np.zeros((self.nc, npol, self.mmax + 1), complex) if npol else None
        pre = self._pre

        def work_chunk(ms):
            for m in ms:
                item = pre[m]
                if item is None or item[1] is None:
                    continue
                ir, L, pol, _, B, _, _ = item
                v = leg[:, ir, m]
                x = self._re(v, L.dtype)
                trsm = blas.strsm if L.dtype == np.float32 else blas.dtrsm
                y = trsm(1.0, L, trsm(1.0, L, x, lower=1), lower=1, trans_a=1, overwrite_b=1)
                out[:, ir, m] = self._cx(y - x, v.shape)
                if B is not None:
                    lp[:, pol, m] = self._cx(B.T @ x, (self.nc, len(pol)))

        self._run_m(work_chunk)
        if not npol:
            return maps + self._pix(out, self._geom)
        t = maps[:, self._ppix] - self._pix(lp, self._pgeom)
        zp = cho_solve(self._schur, t.ravel()).reshape(t.shape)
        lp = self._leg(zp, self._pgeom)

        def work2_chunk(ms):
            for m in ms:
                item = pre[m]
                if item is not None and item[4] is not None:
                    ir, _, pol, _, B, _, _ = item
                    out[:, ir, m] -= self._cx(B @ self._re(lp[:, pol, m], B.dtype), (self.nc, len(ir)))

        self._run_m(work2_chunk)
        z = maps + self._pix(out, self._geom)
        z[:, self._ppix] = zp
        return z

    def _weigh(self, x):
        """The square root of the noise weight relative to that of the rings, times the maps x"""
        out = [self._gain_T * x[0]] if self._gain_T is not None else []
        if self._gain_P is not None:
            out += _apply_ninv_P(self._gain_P, x[-2], x[-1])
        return np.stack(out)

    def apply_dual_bj(self, r_pix, maxiter_in=100):
        """(1 + W K W)^-1 r: tuple of maps"""
        r = np.stack(r_pix)
        self.inner = 0
        if self.even:
            return tuple(self.solve(r))
        obs = self._obs
        x = np.where(obs, 0.0, r)                             # (unobserved pixels: A = I, unchanged)
        r = np.where(obs, r, 0.0)
        z = np.where(obs, self.solve(r), 0.0)
        dot = lambda a, b: sum(rdot(p, q) for p, q in zip(a, b))
        p, rz = z.copy(), dot(r, z)
        rz0 = rz
        if rz0 > 0:
            while rz > self.tol_inner * rz0 and self.inner < maxiter_in:
                Ap = p + self._weigh(self.signal(self._weigh(p)))
                pAp = dot(p, Ap)
                if not pAp > 0:
                    break
                a = rz / pAp
                x += a * p
                r = r - a * Ap
                z = np.where(obs, self.solve(r), 0.0)
                new = dot(r, z)
                if not new > 0:
                    self.inner += 1
                    break
                p = z + (new / rz) * p
                rz = new
                self.inner += 1
        else:
            x = x + r
        return tuple(x)


def cap_preconditioner(noise, Clen, fields, force=False):
    """The preconditioner for a patch around the pole at phi = 0, which all existing filters with this noise model and lensed covariance
    share: a CapFlatPrecond for polarization in a small patch, a CapRingPrecond where its inner iteration converges fast (for
    temperature, which takes many iterations on the plane, mostly round patches), and otherwise the former if the patch is small.
    None if neither suits, or with force=True the one that can be used."""
    noise = noise.observed_rings()[0]
    kept = noise.__dict__.setdefault("_cap_shared", [])
    kept[:] = [x for x in kept if x[1] is None or x[1]() is not None]
    hit = next((i for i, (c, _) in enumerate(kept) if c.shape == Clen.shape and np.allclose(c, Clen, rtol=1e-10, atol=0)), None)
    if hit is None:
        plane = suits_plane(noise, Clen, fields)
        on_rings = noise.spin_phase is None and CapRingPrecond.nbytes(noise) <= CapRingPrecond.max_bytes
        M = None
        if on_rings and not (plane and fields == "EB"):
            M = CapRingPrecond(noise, Clen, fields)
            M = M if M.suits() else None
        if M is None and plane:
            M = CapFlatPrecond(noise, None, Clen, fields)
        kept.append((Clen, None if M is None else weakref.ref(M)))
        hit = len(kept) - 1
    else:
        ref = kept[hit][1]
        M = None if ref is None else ref()
    if M is None and force:
        M = CapRingPrecond(noise, Clen, fields) if noise.spin_phase is None else CapFlatPrecond(noise, None, Clen, fields)
        kept[hit] = (Clen, weakref.ref(M))
    return M


class CapDual:
    """The matrix A = 1 + W P B D C D^T B P^T W of the data-space system of a WienerFilter wf for a patch around the pole at one phi
    (its state st, None for phi = 0), and its preconditioner M.  Harmonic coefficients have only the orders m that reach the cap: the
    first ones of the packed layout, a fraction of the total for a small patch.

    base: the preconditioner for phi = 0.  That on the plane (CapFlatPrecond) has the lensing for the present phi (skipped for
    temperature alone, where lensing hardly changes the covariance).
    With M0 the matrices between the rings for the lensed covariance C (a CapRingPrecond) and X = W P B,
    M = M0 + M0 X [(C + N) Q (C + N) - (C + N)] X^T M0 for polarization on measured modes, where
    Q = D_J (C_unl + N)^-1 D_J^T approximates the inverse covariance by delensing. D_J weights the remapped
    samples by the Jacobian before projection. N is the isotropic noise of the observed area plus the fraction residual of the lensed
    B-mode power, for what this delensing leaves (at 1 muK-arcmin this saves a third of the iterations).  M0 alone has the average
    effect of the lensing, which is enough for temperature alone and not enough where lensed B modes are measured."""

    residual = 0.25

    def __init__(self, wf, base, st, nthreads=None):
        op, fields = wf.op, wf.fields
        self.op, self.base, self.noise, self.st, self.grad = op, base, base.noise, st, wf._zero_B
        self._nthreads = nthreads
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        need_delens = st is not None and "E" in fields
        is_plane = isinstance(base, CapFlatPrecond)
        eps = max(min(float(wf.prec_epsilon), 1e-2), op.epsilon)
        if st is None:
            lu = ld                                           # (nothing couples to the unlensed modes above lmax_dat)
            M = base.mmax
        elif is_plane or not need_delens:
            M = op._cap(st, lu, op.epsilon).mmax
        else:
            M = max(op._cap(st, lu, e).mmax for e in (op.epsilon, eps))
        self.mu, self.md = min(M, lu), min(M, ld)
        l, m = (x[:nalm(ld, self.md)] for x in packed_index(ld))
        lidx = packed_index(lu)[0][:nalm(lu, self.mu)]
        self._iu = m * (2 * lu + 1 - m) // 2 + l              # the coefficients to lmax_dat in those to lmax_unl
        self.nu = len(lidx)
        op_d = _CurvedDatOp(op)

        def short(p, l):
            p.idx, p._curved_lmax = l, None
            return p
        self.C = short(PerMode(op_d if st is None else op, wf._C_arr[:lu + 1], "dat" if st is None else "unl", fields), lidx)
        self.parts = ([(slice(0, 1), 0)] if "T" in fields else []) + ([(slice(-2, None), 2)] if "E" in fields else [])
        self.plane = None
        self._delens = False
        if st is None:
            if is_plane and wf._zero_B:                       # (the covariance of the system has no lensed B modes)
                if nthreads is not None:
                    self.plane = base                         # worker already received cloned unlensed plane
                else:
                    self.plane = wf._get_cap_plane_unl(base)
            return
        Clen = wf._Clen_arr if wf._Clen_arr is not None else wf._C_arr[:ld + 1]
        if is_plane:
            self.plane = base.with_lensing(wf._C_arr, Clen, st) if need_delens else base
            return
        if not need_delens:
            return
        self._delens = True
        Ninv = wf.noise.mean_Ninv_spec("obs").copy()
        for i in (1, 2):
            Ninv[:, i, i] /= 1 + self.residual * Clen[:len(Ninv), 2, 2] * Ninv[:, i, i]
        Ninv_pm = PerMode(op_d, Ninv, "dat", fields)
        self.CN = short(PerMode(op_d, Clen, "dat", fields) + Ninv_pm.pinv(), l)
        self.active = (np.einsum("kii->ki", Ninv_pm.table) > 0).astype(float).T[:, l]
        CNu = wf._C_arr[:lu + 1] + _extrapolate_noise(Ninv, lu, fields)
        CNu[:2] = 0.0
        self.Q = short(PerMode(op, CNu, "unl", fields).pinv(), lidx)
        self._kw = dict(weight=op.jacobian(st), epsilon=eps, single_prec=True)

    def D(self, x, weight=None, epsilon=None, single_prec=False, grad=False):
        """D x: coefficients to lmax_unl -> lmax_dat; grad: x has no B modes"""
        if self.st is None:
            return x
        out = x[:, self._iu]
        for s, spin in self.parts:
            a, mode = (x[s][:1], "GRAD_ONLY") if grad and spin else (x[s], "STANDARD")
            out[s] += self.op._diff(a, spin, self.st, weight, epsilon, single_prec, mode, self.md)
        return out

    def Dt(self, x, weight=None, epsilon=None, single_prec=False, grad=False):
        """D^T x: lmax_dat -> lmax_unl; grad: leave B zero"""
        if self.st is None:
            return x
        out = np.zeros((len(x), self.nu), complex)
        out[:, self._iu] = x
        for s, spin in self.parts:
            mode = "GRAD_ONLY" if grad and spin else "STANDARD"
            y = self.op._diff_adj(x[s] if spin else x[0], spin, self.st, weight, epsilon, single_prec, mode, self.mu)
            out[s][:1 if grad and spin else None] += y
            if grad and spin:
                out[-1] = 0
        return out

    def A(self, y):
        noise, nt = self.noise, self._nthreads
        x = self.Dt(noise.adj_beam(noise.apply_ninv_sqrt_pix(y), nthreads=nt, mtop=self.md), grad=self.grad)
        s = noise.apply_ninv_sqrt_pix(noise.signal_to_data(self.D(self.C(x), grad=self.grad), nthreads=nt))
        return tuple(a + b for a, b in zip(y, s))

    def M(self, r):
        if self.plane is not None:
            return self.plane.apply_dual_bj(r)
        z = self.base.apply_dual_bj(r)
        if not self._delens:
            return z
        noise, on = self.noise, self.active
        f = self.CN(noise.adj_beam(noise.apply_ninv_sqrt_pix(z), mtop=self.md)) * on
        m = self.D(self.Q(self.Dt(f, **self._kw)), **self._kw)
        x = noise.apply_ninv_sqrt_pix(noise.signal_to_data((self.CN(m * on) - f) * on))
        return tuple(a + b for a, b in zip(z, self.base.apply_dual_bj(x)))
