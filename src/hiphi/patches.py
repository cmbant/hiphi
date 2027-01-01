"""
Quadratic reconstruction of the lenses from maps with uneven depth and a mask, in the approximation of independent patches of
homogeneous depth: Mirmelstein, Carron & Lewis 2019 (arXiv:1909.02653), and the likelihood of the Planck PR4 lensing
(Carron, Mirmelstein & Lewis 2022, arXiv:2206.07773).

The estimate in the patch p is w_p,L kappa_LM + noise, with noise power w_p,L^2 N0_p,L.  Its power spectrum over the full sky has the
signal A_L C_L, with the effective area

    A_L = sum_p f_p w_p,L^2,

f_p the sky fractions (sum_p f_p w_p,L for the cross-spectrum with an unfiltered map of the lenses).  Divided by A_L, it has

    N0_L = sum_p f_p w_p^2 N0_p / A_L (N1, and the linear corrections of a likelihood, as well),
    Var(C_L) = sum_p f_p w_p^4 2 (C + N0_p + N1_p)^2 / ((2L + 1) A_L^2).

The weights w_p,L follow from the filters:

    isotropic: one filter in all patches, of maps multiplied by a mask m:                    m_p^2
    cmb:       the optimal filter of the CMB, for the noise in each pixel:                   R_p,L / mean R_L
    kappa:     the same, then the Wiener filter of the normalized estimate for its           C_L / (C_L + N_p) R_p,L / Rbar_p
               local noise, taken to be white ("kappa-filter")

with R_p the response of the unnormalized estimate of kappa in the patch, close to 1 / N0_p, and Rbar_p and N_p the means of R_p and
N0_p over the multipoles Leff, where they are nearly constant.  The optimal filter of the CMB weights the patches by about
1 / N0_p.  That is optimal for a power spectrum dominated by noise, but on large scales deep surveys measure the lenses with a high
signal-to-noise ratio, and there all of the area should have the same weight, as with the kappa-filter: w_p is close to the optimal
C / (C + N0_p).
"""
from dataclasses import replace

import numpy as np

from .reconstruction import Reconstruction, norm_factor
from .spectra import Experiment, white_noise

FILTERS = ("kappa", "cmb", "isotropic")


def _bins(s, w, n):
    """Groups of pixels with similar s: the index of each pixel in at most n groups with equal parts of the sum of w.  Pixels with the
    same s stay together, with a group of their own if they are more than one part (such as the area where a mask is 1)."""
    order = np.argsort(s, kind="stable")
    v = np.cumsum(np.r_[False, np.diff(s[order]) > 1e-9 * np.abs(s[order][1:])])        # the different values
    g, W = np.arange(v[-1] + 1), np.bincount(v, w[order])
    if len(W) > n:
        own, k = np.zeros(len(W), bool), n
        while k > 1:
            more = np.flatnonzero(~own & (W > W[~own].sum() / k))[:k - 1]
            if len(more) == 0:
                break
            own[more], k = True, k - len(more)
        c = np.where(own, 0, W)
        c = c if c.sum() > 0 else 1.0 * ~own
        g = np.where(own, k + np.cumsum(own), np.minimum((np.cumsum(c) - 0.5 * c) / c.sum() * k, k - 1).astype(np.int64))
    out = np.empty(len(s), np.int64)
    out[order] = np.unique(g, return_inverse=True)[1][v]
    return out


def _distinct(w, n):
    """The number of different columns of w (the inverse noise variances of pixels), at most n + 1, and their groups if it is at most n"""
    c = np.zeros(w.shape[1], complex)
    with np.errstate(divide="ignore"):
        c.real, c.imag = np.round(np.log(w), 8)
    if len(np.unique(c[::len(c) // 10000 + 1])) > n:                                # (quick for large maps)
        return n + 1, None
    k, g = np.unique(c, return_inverse=True)
    return (len(k), g) if len(k) <= n else (n + 1, None)


def _allocate(n, u, k):
    """The numbers of groups for parts with weights u, at least 1 and at most k each, and about n in total: what the parts with small k
    do not need is for the others"""
    out, left, order = np.ones(len(u), np.int64), n, np.argsort(np.asarray(k) / u)
    for j, total in zip(order, np.cumsum(np.asarray(u)[order[::-1]])[::-1]):          # (sums of those that are left)
        out[j] = min(max(1, round(left * u[j] / total)), k[j])
        left -= out[j]
    return out


def _group(w, n):
    """Groups of similar depth from the inverse noise variances w (n_fields, pixels) per solid angle, all positive in some field: the
    index of the group of each pixel.  They have equal parts of the integral of the square root of w, between equal areas and equal
    information.  Pixels with data of different fields are never in the same group (even for n = 1), and where the ratio of the depths
    of T and P varies there are groups in both.  If there are at most n different depths, each has a group."""
    s = np.sum(w / w.mean(axis=1, keepdims=True).clip(1e-300), axis=0)
    u = np.sqrt(s)
    if len(w) == 1:
        return _bins(s, u, n)
    g = _distinct(w, n)[1]
    if g is not None:
        return g
    out, top = np.zeros(len(s), np.int64), 0
    cover = 2 * (w[0] > 0) + (w[1] > 0)
    parts = [np.flatnonzero(cover == c) for c in np.unique(cover)]
    for i, m in zip(parts, _allocate(n, [u[i].sum() for i in parts], [_distinct(w[:, i], n)[0] for i in parts])):
        si, ui, g = s[i], u[i], _distinct(w[:, i], m)[1]
        if g is None:
            ratio = np.log(w[0, i] / w[1, i]) if cover[i[0]] == 3 else np.zeros(len(i))
            spread = [np.std(x) for x in (np.log(si), ratio)]
            k = round(np.sqrt(m * spread[1] / max(spread[0], 1e-3))) if spread[1] > 1e-3 else 1
            r, g = _bins(ratio, ui, int(np.clip(k, 1, m))), np.zeros(len(i), np.int64)
            ks = [_distinct(w[:, i[r == j]], m)[0] for j in range(r.max() + 1)]
            for j, k in enumerate(_allocate(m, np.bincount(r, ui), ks)):                 # the groups for each ratio
                q = r == j
                g[q] = _bins(si[q], ui[q], k) + (g.max() + 1 if j else 0)
        out[i], top = g + top, top + g.max() + 1
    return out


def _count(n, name):
    if int(n) != n or n < 1:
        raise ValueError(f"{name} must be a positive integer, not {n}")
    return int(n)


class PatchReconstruction:
    """Response, biases and variance of a quadratic lensing reconstruction from maps with uneven depth, for patches of
    homogeneous noise that are taken to be independent (the module docstring has the formulas; larger than the lenses and the CMB
    scales used).

    exp: the Experiment, for a noise variance of 1.
    fsky: (n,) sky fractions of the patches.
    depth: (n,) noise variance in each patch relative to exp, or (n, 2) for temperature and polarization; inf where there is no data.
    fields: "T", "EB" or "TEB", as in Reconstruction.
    filter: "kappa", "cmb" or "isotropic" (the filter for exp); mask: (n,) the values of the mask that multiplies the maps, for
    "isotropic" (default 1).
    n1_nodes: N1 and the linear corrections of the likelihood are calculated for this number of depths, and interpolated in the log of
        the response at Leff, as they vary much less with the depth than N0 but take much longer (minutes each for polarization at
        lmax above 4000).  The depths, the patches `nodes`, span 90% of the spectrum at each L >= Leff[0].  Areas with data of
        different fields (T alone, or P alone) have their own, and so have up to three ranges of the ratio of the depths of T and P, if
        it varies by more than a factor of 4.  With n1_nodes >= len(patches) all are calculated.
        For noise variances over a factor of 11, 3 depths give N1 to 0.3% of C^kappakappa for TEB at 5 muK-arcmin and L < 2000,
        and one to 4% (0.05% and 0.8% for T).
    Leff: the multipoles (first, last) for the mean response and noise of the kappa-filter (Planck PR4 has (8, 100)).
    kw: options of Reconstruction (spec, Lmax, weights, perp, camb parameters).

    from_maps makes the patches from maps of the noise variance and mask, from_noise from a pixel-noise model of the
    iterative package (iterative.QuadraticLensing does that for the reconstruction from maps).

    Attributes: fsky, depth, filter; w: (n, Lmax + 1) the weights w_p,L; R, N0_local: (n, Lmax + 1) response of the unnormalized
    estimate of kappa, and N0 of the normalized one, in each patch; R_eff, N_eff: (n,) their means over Leff; area: (Lmax + 1,)
    A_L; area_cross: (Lmax + 1,) sum_p f_p w_p,L; share: (n, Lmax + 1) f_p w_p^2 / A_L, the shares of the patches in the spectrum;
    fsky_eff: (Lmax + 1,) A_L^2 / sum_p f_p w_p,L^4, the sky fraction of a uniform survey with as many modes; nodes: the patches for
    which N1 is calculated; index: with from_maps and from_noise, the patch of each pixel, or -1."""

    def __init__(self, exp, fsky, depth=1.0, fields="TEB", filter="kappa", mask=None, *, n1_nodes=3, Leff=(40, 90), **kw):
        if filter not in FILTERS:
            raise ValueError(f"filter must be one of {', '.join(FILTERS)}, not {filter!r}")
        self.fsky = f = np.atleast_1d(np.asarray(fsky, float))
        n = len(f)
        if f.ndim != 1 or not np.all(f > 0) or not f.sum() < 1 + 1e-6:
            raise ValueError("fsky must be the positive sky fractions of the patches, with a sum of at most 1")
        n1_nodes, d = _count(n1_nodes, "n1_nodes"), np.asarray(depth, float)
        if d.shape in ((), (n,)):                              # the same for T and P
            d = np.repeat(np.broadcast_to(d, (n,))[:, None], 2, axis=1)
        if d.shape != (n, 2) or not np.all(d >= 0):
            raise ValueError(f"depth must have the shape ({n},) or ({n}, 2), of values >= 0")
        used = [i for i, k in enumerate(("T", "EB")) if any(x in fields for x in k)]
        if np.any(np.all(np.isinf(d[:, used]), axis=1)):
            raise ValueError("the depth of a patch is inf for all the fields used: leave it out")
        if filter == "isotropic" and np.any(np.isinf(d[:, used])):
            raise ValueError("with one isotropic filter all the patches need data of all the fields")
        if mask is not None and filter != "isotropic":
            raise ValueError("mask is for filter='isotropic': the optimal filters have the mask in the noise, as pixels without data")
        m = np.ones(n) if mask is None else np.broadcast_to(np.asarray(mask, float), (n,))
        if any(k in kw for k in ("field", "curl", "est", "pairs", "exp_grad", "noise_cross")):
            raise ValueError("PatchReconstruction is for estimators of lensing from T, EB or TEB of one data map")
        self.exp, self.depth, self.filter, self.fields, self.index = exp, d, filter, fields, None
        first = Reconstruction(exp, fields, **kw)
        self.spec, self.Lmax, self.lmax = first.spec, first.Lmax, first.lmax
        self._kw = {k: v for k, v in kw.items() if k in ("weights", "weights_kw", "perp", "perp_weights", "joint", "symmetrize")}
        if filter == "isotropic":
            self._kw = dict(est=first.est, perp=kw.get("perp", True))
        self._recs, self._n1, self._mean_depth = {}, {}, None
        L = np.arange(self.Lmax + 1)
        x = 4.0 / np.maximum(L * (L + 1.0), 1) ** 2                                # from R of phi to that of kappa
        clpp = np.asarray(first.clpp, float)
        if len(clpp) <= self.Lmax:
            raise ValueError(f"C^phiphi ends at L = {len(clpp) - 1} < Lmax = {self.Lmax}")
        self.clkk = np.where(L > 0, clpp[:len(L)] / x, 0.0)
        R, N0 = np.empty((n, len(L))), np.empty((n, len(L)))
        for p in range(n):
            r = self._rec(p, keep=False)
            R[p], N0[p] = np.real(r.response())[:len(L)] * x, np.real(r.N0())
        self.R, self.N0_local = R, N0
        try:
            lo, hi = (int(a) for a in Leff)
        except (TypeError, ValueError):
            raise ValueError(f"Leff must be the first and the last multipole, not {Leff!r}") from None
        if not 1 <= lo <= hi:
            raise ValueError(f"Leff must be 1 <= first <= last, not {Leff!r}")
        at = slice(min(lo, self.Lmax), min(hi, self.Lmax) + 1)
        self.R_eff, self.N_eff = R[:, at].mean(axis=1), N0[:, at].mean(axis=1)
        if not np.all(R[:, at] > 0):
            raise ValueError("the response of a patch is not positive at the multipoles Leff")
        C = self.clkk
        if filter == "isotropic":
            self.w = np.repeat((m ** 2)[:, None], len(L), axis=1)
        elif filter == "cmb":
            mean = f @ R / f.sum()
            self.w = np.divide(R, mean, out=np.zeros_like(R), where=mean != 0)
        else:
            self.w = C * R / ((C + self.N_eff[:, None]) * self.R_eff[:, None])
        self.w = np.where(R != 0, self.w, 0.0)
        fw2 = f[:, None] * self.w ** 2
        self.area, self.area_cross = fw2.sum(axis=0), f @ self.w
        self.share = np.divide(fw2, self.area, out=np.zeros_like(fw2), where=self.area > 0)               # of the patches in the spectrum
        fourth = (f[:, None] * self.w ** 4).sum(axis=0)
        self.fsky_eff = np.divide(self.area ** 2, fourth, out=np.zeros(len(L)), where=fourth > 0)
        if not np.any(self.area > 0):
            raise ValueError("C^phiphi or the response is zero at all L")
        self._at = at
        self.nodes, self._hat = self._n1_depths(n1_nodes, at)

    def _n1_depths(self, m, at):
        """The patches for which N1 is calculated, and the (patches, nodes) weights of the interpolation"""
        n, s = len(self.fsky), np.log(self.R_eff)
        if self.filter == "isotropic":                                              # (N1 does not depend on the noise for a fixed filter)
            return [0], np.ones((n, 1))
        if n <= m:
            return list(range(n)), np.eye(n)
        cover = np.isfinite(self.depth) @ (2 * ("T" in self.fields), "E" in self.fields)
        both, w = cover == 3, self.share[:, at.start:].max(axis=1)
        if np.any(both):                                                           # up to three ranges of the ratio of the depths of T and P
            x = np.subtract(*np.log(np.maximum(self.depth[both], 1e-4)).T)             # (0 without noise)
            used = x[w[both] > 0.02]
            cover[both] = 3 + _bins(x - x.min(), w[both], int(np.clip(np.ceil((np.ptp(used) if len(used) else 0) / np.log(4)), 1, 3)))
        nodes, hat = [], []
        for c in np.unique(cover):
            i = np.flatnonzero(cover == c)
            i = i[np.argsort(s[i], kind="stable")]
            near = i
            if len(i) > m:
                q = self.share[i][:, at if m == 1 else slice(at.start, None)]
                q = np.cumsum(q if np.any(q > 0) else self.share[i], axis=0)                          # (all L, without lenses there)
                q = np.array([q.mean(axis=1)]).T if m == 1 or not np.any(q[-1] > 0) else q[:, q[-1] > 0.01 * q[-1].max()]
                a, b = (s[i[np.argmax(q >= e * q[-1], axis=0)]] for e in ((0.5, 0.5) if m == 1 else (0.05, 0.95)))
                near = sorted({i[np.argmin(np.abs(s[i] - v))] for v in np.linspace(a.min(), b.max(), m)}, key=lambda p: s[p])
            h = np.zeros((n, len(near)))
            # (patches can have the same response for different depths of T and P)
            h[i] = np.eye(len(i)) if len(i) <= m else np.array([np.interp(s[i], s[near], e) for e in np.eye(len(near))]).T
            nodes += [int(p) for p in near]
            hat.append(h)
        return nodes, np.concatenate(hat, axis=1)

    @classmethod
    def from_maps(cls, exp, var, mask, fields="TEB", filter="kappa", *, wpix=None, n_patches=32, **kw):
        """The patches of maps with the noise variance var per unit solid angle, relative to that of exp (one map, or a pair for T
        and P), and a mask, which multiplies the maps for filter="isotropic", and the inverse noise variance for the others.
        wpix: solid angles of the pixels (steradians, an array or one number), by default those of equal pixels that cover the
        sky."""
        m = np.asarray(mask, float)
        pair = isinstance(var, (tuple, list)) or np.ndim(var) == m.ndim + 1
        if pair and len(var) != 2:
            raise ValueError("var must be one map or a pair, for T and P")
        v = np.array([np.broadcast_to(np.asarray(a, float), m.shape) for a in (var if pair else (var, var))])
        on = m != 0
        if not np.any(on) or not np.all(np.isfinite(m)) or np.any(np.isnan(v[:, on])) or np.any(v[:, on] <= 0):
            raise ValueError("var must be positive where the mask is not 0")
        if filter != "isotropic":
            on &= np.any(np.isfinite(v[[any(x in fields for x in k) for k in ("T", "EB")]]), axis=0)
            if not np.any(on):
                raise ValueError("var is inf in all the pixels where the mask is not 0")
        used = np.array(["T" in fields, "E" in fields])
        area = np.broadcast_to(np.asarray(4 * np.pi / m.size if wpix is None else wpix, float), m.shape)[on] / (4 * np.pi)
        ninv = 1 / v[:, on]
        if filter != "isotropic":
            if np.any(m[on] < 0):
                raise ValueError("the mask must not be negative where it multiplies the inverse variance")
            ninv = ninv * m[on]
            return cls._grouped(exp, ninv, area, on, fields, filter, n_patches, **kw)
        # groups in both the mask and the depth: of the depth in each of the groups of the mask
        n_patches = _count(n_patches, "n_patches")
        k = max(int(np.sqrt(n_patches)), 1) if np.ptp(m[on]) > 0 else 1
        gm = _group(np.abs(m[on])[None] ** 4, k)
        g = np.zeros(len(gm), np.int64)
        for i in range(gm.max() + 1):
            s = gm == i
            g[s] = _group(ninv[used][:, s], -(-n_patches // (gm.max() + 1))) + (g.max() + 1 if i else 0)
        a = np.bincount(g, area)
        mean = lambda q: np.bincount(g, area * q) / a
        m4 = mean(m[on] ** 4)                                                      # (exact A_L and mean N0 to first order in var)
        out = cls(exp, a, np.array([mean(m[on] ** 4 * x) / m4 for x in v[:, on]]).T, fields, filter, m4 ** 0.25, **kw)
        out._set_index(on, g)
        out._mean_depth = v[:, on] @ (area * m[on] ** 2) / (area @ m[on] ** 2)              # (the groups have the mean for mask^4)
        return out

    @classmethod
    def _grouped(cls, exp, ninv, area, on, fields, filter, n_patches, **kw):
        """The patches for inverse noise variances ninv (T and P, observed pixels) relative to exp, and areas (of the full sky)"""
        used = np.array(["T" in fields, "E" in fields])
        g = _group(ninv[used], _count(n_patches, "n_patches"))
        a = np.bincount(g, area)
        with np.errstate(divide="ignore"):
            depth = 1 / np.array([np.bincount(g, area * x) / a for x in ninv])            # (the inverse variances add up)
        out = cls(exp, a, depth.T, fields, filter, **kw)
        out._set_index(on, g)
        return out

    def _set_index(self, on, g):
        self.index = np.full(on.shape, -1, np.int32)
        self.index[on] = g

    @classmethod
    def from_noise(cls, noise, filter="kappa", *, n_patches=32, lmin=2, lmax=None, **kw):
        """The patches of a pixel-noise model (iterative.CurvedPixelNoise, PatchPixelNoise or FlatPixelNoise), for its fields and
        beams and the optimal filters.  The pixels are grouped by the inverse noise variance (the mean of Q and U for
        polarization).  lmin, lmax: the CMB multipoles of the filtered maps that the estimates use, by default all with a beam."""
        if filter == "isotropic":
            raise ValueError("from_noise is for the optimal filters, 'kappa' or 'cmb' (from_maps for an isotropic one)")
        P = None if noise.ninv_P is None else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])
        flat = getattr(noise, "sky", "full") == "flat"
        shape = np.shape(P if noise.ninv_T is None else noise.ninv_T)
        wpix = np.broadcast_to(noise.dx2 if flat else noise.wpix, shape)
        ninv = np.array([np.zeros(shape) if a is None else a / wpix for a in (noise.ninv_T, P)])
        from .iterative.noise import _observed
        on = np.any([_observed(a) for a in ninv if np.any(a)], axis=0)
        ninv, area = ninv[:, on], wpix[on] / (4 * np.pi)
        scale = (ninv @ area / area.sum())[:, None]                                    # the mean depth, for exp
        scale[scale == 0] = 1.0
        N, ends = [], []
        for b, s in zip((noise.beam_T, noise.beam_P), scale[:, 0]):
            with np.errstate(divide="ignore", over="ignore"):
                N.append(np.where(b > 0, 1 / (s * b ** 2), np.inf))
            seen = np.flatnonzero(b > 0)
            ends.append((max(lmin, seen[0]), seen[-1] if lmax is None else min(lmax, seen[-1])) if len(seen) else (lmin, lmin))
        exp = Experiment(N_T=N[0], N_P=N[1], lmin=ends[0][0], lmin_P=ends[1][0], lmax_T=ends[0][1], lmax_P=ends[1][1])
        return cls._grouped(exp, ninv / scale, area, on, noise.fields, filter, n_patches, **kw)

    def __len__(self):
        return len(self.fsky)

    def _rec(self, p, keep=True):
        """Reconstruction for the depth of the patch p"""
        if p in self._recs:
            return self._recs[p]
        r = Reconstruction(_scaled(self.exp, self.lmax, *self.depth[p]), self.fields, spec=self.spec, Lmax=self.Lmax, **self._kw)
        if keep:
            self._recs[p] = r
        return r

    def _mean_rec(self):
        """Reconstruction for the mean inverse noise variance, or for the noise of the masked maps with one isotropic filter"""
        with np.errstate(divide="ignore"):
            if self.filter == "isotropic":                                              # (w = mask^2)
                w = self.fsky * self.w.max(axis=1)
                d = w @ self.depth / w.sum() if self._mean_depth is None else self._mean_depth
            else:
                d = self.fsky.sum() / (self.fsky @ np.divide(1.0, self.depth, out=np.full(self.depth.shape, np.inf), where=self.depth > 0))
        return Reconstruction(_scaled(self.exp, self.lmax, *d), self.fields, spec=self.spec, Lmax=self.Lmax, **self._kw)

    def _mean_N1(self, flat=True):
        """N1 of _mean_rec, interpolated between the depths as those of the patches if they are of one kind"""
        L = np.arange(self.Lmax + 1)
        T, P = self.depth.T
        with np.errstate(invalid="ignore"):
            if self.filter != "isotropic" and self.fields == "TEB" and not np.allclose(T * P[0], P * T[0], rtol=0.01, atol=0):
                return np.real(self._mean_rec().N1(flat=flat))
        lo, hi = self._at.start, self._at.stop
        R = (np.real(self._mean_rec().response())[:len(L)] * 4.0 / np.maximum(L * (L + 1.0), 1) ** 2)[lo:hi].mean()
        s, i = np.log(self.R_eff[self.nodes]), np.argsort(self.R_eff[self.nodes])
        return np.array([np.interp(np.log(R), s[i], e[i]) for e in np.eye(len(s))]) @ self._N1_nodes(flat)

    def _parts(self):
        """[(share_L, Reconstruction), ...]: the depths for N1 and the linear corrections, with their shares of the spectrum (of sum 1)"""
        return [(s, self._rec(p)) for s, p in zip(self._hat.T @ self.share, self.nodes)]

    def average(self, x):
        """The mean over the patches of a spectrum x (n, Lmax + 1) of the normalized local estimates, as it enters the measured
        spectrum: sum_p f_p w_p^2 x_p / A_L.  x can also be a function of a Reconstruction, which is called for that of each
        patch, e.g. for the template of the point sources:
        lambda r: np.abs(r.response("src") / r.response()) ** 2 * (L * (L + 1)) ** 2 / 4."""
        if callable(x):
            with np.errstate(divide="ignore", invalid="ignore"):                   # (L without a response have no share)
                x = np.array([x(self._rec(p, keep=False)) for p in range(len(self))])
        x = np.asarray(x)
        if x.shape != self.share.shape:
            raise ValueError(f"x must have the shape {self.share.shape}, of the patches and L = 0..Lmax")
        return np.sum(np.where(self.share > 0, x, 0) * self.share, axis=0)

    def _norm(self, L, norm):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(L > 0, norm_factor(L, norm) / norm_factor(L, "kappa"), 0.0)

    def N0(self, norm="kappa"):
        """N0 of the measured spectrum, L = 0..Lmax (norm as in Reconstruction.N0)"""
        return self.average(self.N0_local) * self._norm(np.arange(self.Lmax + 1), norm)

    def _N1_nodes(self, flat=True, matrix=False, clpp=None):
        """N1 of each depth for N1, (nodes, Lmax + 1), and the matrices dN1 / dC^phiphi"""
        if matrix or clpp is not None:
            out = [r.N1(matrix=matrix, clpp=clpp, flat=flat) for _, r in self._parts()]
            N1 = np.real(np.array([a[0] for a in out] if matrix else out))
            if clpp is None:
                self._n1[flat] = N1
            return (N1, [np.real(a[1]) for a in out]) if matrix else N1
        if flat not in self._n1:
            self._n1[flat] = np.real(np.array([r.N1(flat=flat) for _, r in self._parts()]))
        return self._n1[flat]

    def N1(self, norm="kappa", matrix=False, clpp=None, flat=True):
        """N1 of the measured spectrum, L = 0..Lmax, and with matrix=True dN1_L / dC^phiphi_L', as Reconstruction.N1, but on the flat
        sky by default, as likelihood_data (flat=False takes about twice as long)"""
        share = self._hat.T @ self.share * self._norm(np.arange(self.Lmax + 1), norm)
        if not matrix:
            return np.sum(share * self._N1_nodes(flat, clpp=clpp), axis=0)
        N1, M = self._N1_nodes(flat, True, clpp)
        return np.sum(share * N1, axis=0), sum(s[:, None] * a for s, a in zip(share, M))

    def variance(self, bias=0.0, n1=True, flat=True):
        """Gaussian variance of the measured spectrum of kappa at each L, for the independent multipoles of a full sky (2L + 1
        modes); inf without response.  bias: other biases, a spectrum L = 0..Lmax.  n1=False leaves N1 out, which is by far the
        slowest part and adds a few per cent."""
        N1 = self._hat @ self._N1_nodes(flat) if n1 else 0.0
        return self._variance(self.clkk + self.N0_local + N1 + bias)

    def _variance(self, P):
        """2 sum_p f_p w_p^4 P_p^2 / ((2L + 1) A_L^2), for the local power P of the normalized estimates"""
        v = np.sum(self.fsky[:, None] * self.w ** 4 * 2 * P ** 2, axis=0) / (2 * np.arange(self.Lmax + 1) + 1)
        return np.divide(v, self.area ** 2, out=np.full(len(v), np.inf), where=self.area > 0)

    def likelihood_data(self, edges, weights="variance", bias=None, flat=True, *, dl=None, step=None):
        """The ingredients of a Gaussian likelihood of the spectrum normalized by A_L, as Reconstruction.likelihood_data: a
        likelihood.LikelihoodData whose biases, linear corrections and covariance are those of the patches.  It takes n1_nodes
        times the time of that of a uniform depth.  The covariances of the CMB spectra, cov_cmb and cov_cmb_same_sky, are for
        spectra from the sky fraction d.fsky = mean(fsky_eff) at L = 40-90: rescale them for a different area."""
        from .likelihood import LikelihoodData
        return LikelihoodData(self, edges, weights=weights, bias=bias, flat=flat, dl=dl, step=step)


def _scaled(exp, lmax, vT, vP):
    """The Experiment with its noise variances multiplied by vT and vP (inf: no data)"""
    if vT == vP == 1:
        return exp
    out = {}
    for k, v, N, d in (("N_T", vT, exp.N_T, exp.delta_T), ("N_P", vP, exp.N_P, exp.delta_P)):
        N = white_noise(d, exp.fwhm, lmax) if N is None else np.asarray(N)
        out[k] = np.full(len(N), np.inf)
        if np.isfinite(v):
            out[k][np.isfinite(N)] = N[np.isfinite(N)] * v
    return replace(exp, **out)
