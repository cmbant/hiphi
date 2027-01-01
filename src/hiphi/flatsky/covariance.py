"""
Covariance of the bands of a lensing power spectrum from flat-sky simulations of the estimator: lensed CMB maps with Gaussian
lenses, isotropic noise (optionally with a mask and a varying depth), the quadratic estimate with the isotropic filter, and the
realization-dependent N0 and the correction for the measured CMB spectra of each simulation (LikelihoodData.simulated_cov).

The simulations have all that the Gaussian covariance leaves out: the non-Gaussian noise of the estimate, its correlation with the
lenses, the response to the realized CMB, and the covariance of N1.  These hardly depend on the area, the mask or the variation of
the depth when they are taken relative to the Gaussian covariance with the same mask and depth.  So the covariance of a survey is
that relative covariance, from a small periodic box, times the Gaussian standard deviations of the survey.
"""
import threading
from itertools import pairwise

import ducc0
import numpy as np

from .. import config
from ..estimators import _TEB_INDEX
from ..fullsky import FullSkyBiases
from ..likelihood import SimulatedCovariance
from ..spectra import teb_matrix
from .maps import (
    FlatGrid,
    _off_nyquist,
    annular_average,
    annular_power,
    gaussian_teb,
    lgrid,
    maps_from_teb,
    normalize_flat,
    qe_flat,
    teb_from_maps,
)


def _check_map(a, name):
    a = np.asarray(a, float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.all(np.isfinite(a)) or np.any(a < 0) or not np.any(a):
        raise ValueError(f"{name} must be a square map of finite values >= 0")
    return a


def _resample(a, n, name):
    """A periodic map on n x n pixels, from any (k, k) array, by linear interpolation"""
    a = _check_map(a, name)
    k = len(a)
    if k == n:
        return a
    x = np.arange(n) * k / n
    i = np.floor(x).astype(np.int64)
    f = x - i
    a = a[i % k] * (1 - f[:, None]) + a[(i + 1) % k] * f[:, None]
    return a[:, i % k] * (1 - f) + a[:, (i + 1) % k] * f


class _BandSimulations:
    """The simulations of simulated_cov for the bands of a LikelihoodData d and a Reconstruction rec with the N1 given"""

    def __init__(self, d, rec, N1, box, lmax_unl, mask, depth):
        self.rec, lmax, spec = rec, rec.lmax, rec.spec
        self.used = used = rec.used
        # fields of the sky: E makes the lensed B, and T, E those of the correction for the measured spectra
        need = set(used) | {f for k in d.dcmb for f in k}
        self.fields = [0] * ("T" in need) + [1, 2] * bool(need & {"E", "B"})
        top = min(len(spec["unl_TT"]), len(spec["pp"])) - 1
        self.lmax_unl = lu = min(lmax + 500, top) if lmax_unl is None else int(lmax_unl)
        if not lmax <= lu <= top:
            raise ValueError(f"lmax_unl must be from lmax = {lmax} to the end of the spectra, {top}")
        edges = d.edges
        self.Lmax = Lmax = int(edges[-1]) - 1
        mask = None if mask is None else _check_map(mask, "mask")
        depth = None if depth is None else _check_map(depth, "depth")
        area = 1.0 if mask is None else float(np.mean(mask ** 4) ** 2 / np.mean(mask ** 8))
        if box is None:                                                  # about 10 independent modes in the lowest band
            box = np.clip(np.sqrt(80 * np.pi / (edges[1] ** 2 - edges[0] ** 2) / area), np.radians(10), np.radians(30))
        self.box = box = float(box)
        if not 0 < box < 1.5:
            raise ValueError(f"box is the side of the simulated maps in radians, not {box}")
        dl = 2 * np.pi / box
        self.n = n = 2 * ducc0.fft.good_size(int(np.ceil((max(lu, Lmax) + 1) / dl)) + 1)
        # weights of the modes of the half plane in each band
        lx, ly = lgrid(n, box)
        t = np.hypot(lx, ly) - 0.5
        half = ((lx > 0) | ((lx == 0) & (ly > 0))) & _off_nyquist(n).reshape(n, n)
        L = np.rint(t).astype(np.int64)
        sel = half & (L >= edges[0]) & (t < Lmax + 0.5)
        norm = normalize_flat(rec, sel.astype(complex), box)
        self.sel = sel = sel & (norm != 0)                              # (the estimate is zero elsewhere)
        t, L = t[sel], L[sel]
        W = d.windows[:, L] / (2 * L + 1)
        size = W.sum(axis=1)
        if not np.all(size > 0):
            raise ValueError(f"the box of {np.degrees(box):.3g} degrees has no modes in the band {d.edges[np.argmin(size)]}-"
                             f"{d.edges[np.argmin(size) + 1] - 1}: give a larger box")
        self.W = W / size[:, None]
        self.norm = norm[sel]
        # the modes of the box have to make pairs for the modes of each band: the number of pairs, on the grid of the estimator
        g = FlatGrid(n, box, lmax, Lmax, nthreads=1)
        index = lambda *l: tuple(np.rint(x / dl).astype(np.int64) % g.m for x in l)
        on = lambda x: np.any([np.zeros(lmax + 1)] + [np.asarray(v) != 0 for v in rec.est.cW(x).values()], axis=0)

        def modes(x):
            a, s = np.zeros((g.m, g.m)), (g.wl_in(np.frombuffer(x, bool).astype(float)) != 0) & _off_nyquist(g.nc).reshape(g.nc, g.nc)
            a[index(*(l[s] for l in lgrid(g.nc, box)))] = 1
            return ducc0.fft.r2c(a, nthreads=1)
        legs = {tuple(on(x).tobytes() for x in (q.A, q.B)) for q in rec.est.terms}
        ft = {x: modes(x) for x in set().union(*legs)}
        pairs = ducc0.fft.c2r(sum(ft[a] * ft[b] for a, b in legs), lastsize=g.m, forward=False, inorm=2, nthreads=1)
        pairs = pairs[index(lx[sel], ly[sel])] > 0.5
        if not np.all(W @ pairs > 0):
            raise ValueError(f"the box of {np.degrees(box):.3g} degrees has no pairs of CMB modes for a band: give a larger box")
        # spectra
        ones = np.ones(lu + 1)
        unl = {k: np.asarray(spec["unl_" + k], float)[:lu + 1] for k in ("TT", "EE", "TE")}
        BB = np.asarray(spec["unl_BB"], float)[:lu + 1] if "unl_BB" in spec else 0 * ones
        self.unl = teb_matrix(lu, unl["TT"], unl["EE"], BB, unl["TE"])
        self.pp = np.zeros((lu + 1, 3, 3))
        self.pp[1:, 0, 0] = np.asarray(spec["pp"], float)[1:lu + 1]
        NT, NP = (np.where(np.isfinite(x), x, 0.0) for x in rec.exp.noise(lmax, fields=need))
        self.noise = teb_matrix(lmax, NT, NP, NP, 0 * NT)
        # mask and depth
        self.m = self.v = None
        self.m2 = self.m4 = 1.0
        if mask is not None or depth is not None:
            self.m = m = np.ones((n, n)) if mask is None else _resample(mask, n, "mask")
            v = np.ones((n, n)) if depth is None else _resample(depth, n, "depth")
            self.m2, self.m4 = np.mean(m ** 2), np.mean(m ** 4)
            if not np.mean(m ** 2 * v) > 0:
                raise ValueError("depth is zero where the mask is not")
            self.v = v = v * self.m2 / np.mean(m ** 2 * v)                # (the mean noise of the masked maps is that of the estimator)
        q = None if self.v is None or np.ptp(self.v) == 0 else tuple(np.mean(self.m ** 4 * self.v ** k) / self.m4 for k in (1, 2))
        # the N0 of each simulation, and the correction for its CMB spectra, are linear in its spectra: maps from their relative changes in
        # annuli of about two multipole spacings of the box, for the multipoles that the estimator uses
        F = np.any(rec.est.filter() != 0, axis=2)                         # (l, field)
        self.keys = [k for k in ("TT", "EE", "BB", "TE") if all(f in used for f in k) or k in d.dcmb]
        # the multipoles of each spectrum in the filter, and in the correction (TE also where only one of the fields is used)
        filt = {k: np.all([F[:, "TEB".index(f)] for f in k], axis=0) for k in self.keys}
        on = np.array([filt[k] | (np.any(d.dcmb[k][:, :lmax + 1] != 0, axis=0) if k in d.dcmb else False) for k in self.keys])
        some = np.flatnonzero(on.any(axis=0))
        lo, hi = some[0], some[-1] + 1
        cuts = np.flatnonzero(np.any(on[:, 1:] != on[:, :-1], axis=0)) + 1            # (each has its own range)
        cuts = np.r_[cuts, np.flatnonzero(np.any(F[1:] != F[:-1], axis=1)) + 1]
        le = np.arange(lo, hi, max(2 * dl, 10.0)).astype(np.int64)
        cuts = np.unique(np.r_[lo, cuts[(cuts > lo) & (cuts < hi)], hi])
        self.le = le = np.unique(np.r_[le[np.min(np.abs(le[:, None] - cuts), axis=1) >= dl], cuts])
        total = np.real(rec.Clen) + self.noise
        self.scale, self.C = {}, {}
        for k, s in zip(self.keys, on):
            i, j = _TEB_INDEX[k]
            self.C[k] = np.where(s, total[:, i, j], 0.0)
            self.scale[k] = np.where(s, np.sqrt(total[:, i, i] * total[:, j, j]), 0.0)
        # the derivatives of N0, for the covariance C of the maps or with the depth of q (as RDN0), by interpolation to the modes of the bands
        l, n_L, R2 = np.arange(lmax + 1), rec.Lmax + 1, np.abs(rec._response()) ** 2
        norm = np.divide((np.arange(n_L) * np.arange(1.0, n_L + 1)) ** 2 / 4, R2, out=np.zeros(n_L), where=R2 > 0)
        i, x = np.clip(t.astype(np.int64), 0, n_L - 2), np.minimum(t, n_L - 1)
        W = np.array([np.bincount(i, w * (1 - x + i), n_L) + np.bincount(i + 1, w * (x - i), n_L) for w in self.W]) * norm
        Ct = rec.Ctot
        if q is not None and not np.allclose(Ct, rec.Clen, rtol=1e-12, atol=0):                       # (nothing varies without noise)
            Ct = q[0] * Ct + (q[1] - q[0]) * (Ct - rec.Clen)
        active = [k for k in self.keys if all(f in used for f in k)]
        dN0 = dict(zip(active, np.real(FullSkyBiases(rec.est, rec.est, Ct, rec.Cresp, rec.Lmax).N0_matrix(active, W))))
        rd, cm = [], []
        for k in self.keys:
            D = d.dcmb.get(k)
            for a, b in pairwise(le):
                on = (l >= a) & (l < b)
                rd.append(dN0[k][:, on] @ self.scale[k][on] if k in dN0 else np.zeros(len(W)))
                cm.append(np.zeros(len(W)) if D is None else D[:, on] @ (l * (l + 1) / (2 * np.pi) * self.scale[k])[on])
        self.rd, self.cm = np.array(rd).T, np.array(cm).T
        # the Gaussian covariance: N0 = c0 + c1 v + c2 v^2 for the relative noise variance v (the simulations have no other biases)
        N0 = np.real(rec.N0())
        rest = np.interp(t, np.arange(len(d.clkk)), d.clkk + N1)
        P = [np.interp(t, np.arange(len(N0)), N0) + rest]
        moments, first = np.ones((1, 1)), np.ones(1)
        if self.m is not None:
            m, v = self.m, self.v
            moments = np.mean(m ** 8) / self.m4 ** 2 * np.ones((1, 1))
            if q is not None:
                n12, n24 = (np.real(rec.N0(depth=x)) for x in ((1.0, 2.0), (2.0, 4.0)))
                c2 = n12 - N0
                c1 = n24 - N0 - 3 * c2
                P = [np.interp(t, np.arange(len(N0)), x) for x in (N0 - c1 - c2, c1, c2)]
                P[0] = P[0] + rest
                moments = np.array([[np.mean(m ** 8 * v ** (i + j)) for j in range(3)] for i in range(3)]) / self.m4 ** 2
                first = np.array([1.0, *q])
        P2 = sum(P[i] * P[j] * moments[i, j] for i in range(len(P)) for j in range(len(P)))
        self.gaussian = (self.W * P2) @ self.W.T                         # |kappa|^2 of independent modes, of the half plane
        self.bias = self.W @ (sum(p * x for p, x in zip(P, first)) - np.interp(t, np.arange(len(d.clkk)), d.clkk))             # N0 and N1
        self._local = threading.local()

    def _setup(self):
        s = self._local
        if not hasattr(s, "grid"):
            from ..iterative.operators import FlatLensingOp
            s.op = FlatLensingOp(self.n, self.box, self.rec.lmax, self.lmax_unl, band=self.rec.lmax + 2 * self.lmax_unl, nthreads=1)
            s.grid = FlatGrid(self.n, self.box, self.rec.lmax, self.Lmax, nthreads=1)
            s.ref = {k: annular_average(x, self.n, self.box, self.le, lmax=self.rec.lmax) * self.m2 for k, x in self.scale.items()}
            s.mean = {k: annular_average(x, self.n, self.box, self.le, lmax=self.rec.lmax) * self.m2 for k, x in self.C.items()}
        return s

    def __call__(self, seed):
        """(the estimate in the modes, or its bands without a mask; relative change of the CMB spectra) of a simulation"""
        s, n, box = self._setup(), self.n, self.box
        rng = np.random.default_rng(seed)
        phi = gaussian_teb(self.pp, n, box, rng, nthreads=1)[0]
        u, noise = gaussian_teb(self.unl, n, box, rng, nthreads=1), gaussian_teb(self.noise, n, box, rng, nthreads=1)
        x = s.op.forward(s.op.deflection(phi), *(a if i in self.fields else None for i, a in enumerate(u)))
        if self.m is None:
            x = [x[i] + noise[i] if i in self.fields else None for i in range(3)]
        else:
            f = np.sqrt(self.v)
            signal, noise = (maps_from_teb(*(a[i] if i in self.fields else None for i in range(3)), box, nthreads=1) for a in (x, noise))
            x = teb_from_maps(*(None if a is None else self.m * (a + f * b) for a, b in zip(signal, noise)), box, nthreads=1)
        fields = (a if f in self.used else None for f, a in zip("TEB", x))
        k = qe_flat(self.rec.est, *fields, box, Lmax=self.Lmax, grid=s.grid)[self.sel] * self.norm
        r = []
        for q in self.keys:
            i, j = _TEB_INDEX[q]
            cl = annular_power(x[i], box, self.le, b=x[j], lmax=self.rec.lmax)[1]
            r.append(np.divide(cl - s.mean[q], s.ref[q], out=np.zeros(len(cl)), where=s.ref[q] > 0))
        k = self.bands(k) if self.m is None else k.astype(np.complex64)
        return k, np.concatenate(r)

    def bands(self, k):
        return np.abs(k) ** 2 @ self.W.T / (self.box ** 2 * self.m4)


def simulated_covariance(d, rec, N1, n_sims=400, box=None, seed=0, mask=None, depth=None, lmax_unl=None, nthreads=None):
    """SimulatedCovariance of the bands of the LikelihoodData d for the estimator rec with the bias N1 (LikelihoodData.simulated_cov)"""
    from ..iterative._threads import _blas_single_thread, _get_ring_pool
    n_sims = int(n_sims)
    if n_sims < 3:
        raise ValueError("n_sims must be at least 3")
    sims = _BandSimulations(d, rec, N1, box, lmax_unl, mask, depth)
    seeds = np.random.SeedSequence(seed).spawn(n_sims)
    with _blas_single_thread():
        out = list(_get_ring_pool(min(max(1, int(nthreads or config.NTHREADS)), n_sims), "covariance").map(sims, seeds))
    x, r = (np.array(a) for a in zip(*out))
    if sims.m is not None:
        x -= x.mean(axis=0)                                              # the mean field, which has each simulation too
        x = np.array([sims.bands(k) for k in x]) * n_sims / (n_sims - 1)
        if mask is not None:
            r -= r.mean(axis=0)                                          # (E modes that a mask leaks to B are not noise of the estimate)
    x = x - r @ sims.rd.T - sims.bias
    return SimulatedCovariance(x, x - r @ sims.cm.T, d.cov, np.sqrt(np.diag(d.cov) / np.diag(sims.gaussian)))
