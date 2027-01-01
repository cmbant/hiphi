"""
Quadratic lensing reconstruction from pixel maps with a mask and uneven depth: the optimal filter of the CMB, the kappa-filter of the
estimate (Mirmelstein, Carron & Lewis 2019, arXiv:1909.02653), and the debiasing and the covariance of its power spectrum as for
the Planck PR4 lensing (Carron, Mirmelstein & Lewis 2022, arXiv:2206.07773), on the full sky, a cap or a flat box.
"""
import warnings

import ducc0
import numpy as np

from .. import spectra as _spectra
from ..flatsky.maps import _interp, _off_nyquist
from ..likelihood import LikelihoodData, SimulatedCovariance
from ..maps import CapTransform, GLGrid, _mean_err, _n1_samples, alm_power, pad_m, ring_adjoint, ring_synthesis
from ..patches import PatchReconstruction
from ..reconstruction import _check_edges
from .harmonic import PerMode
from .operators import _pixel_angles
from .solver import MAPLensing, _warn_cg

__all__ = ["QuadraticLensing"]


class _Rings:
    """The layout of maps on rings of pixels, of which some can be missing (as in observed_rings): what it resolves, and linear
    interpolation in longitude and then in latitude, with zero on the missing rings.

    Lmax: the pixels integrate products of two fields to this, if the weight that multiplies them is smooth.  It does not depend on the
    mask, and is B / 2 for a Gauss-Legendre grid of band B, and 2.44 nside for HEALPix (2.7 nside at low latitudes).
    width: the distance between neighbouring rings."""

    def __init__(self, geom, wpix):
        order = np.argsort(geom["theta"], kind="stable")
        self.theta, self.phi0 = (np.asarray(geom[k], float)[order] for k in ("theta", "phi0"))
        self.n, self.start = (np.asarray(geom[k])[order].astype(np.int64) for k in ("nphi", "ringstart"))
        area = wpix[self.start] * self.n
        # the distance between rings from the solid angle, as neighbours can be missing (for a ring at a pole it is a disc)
        self.width = area / (2 * np.pi * np.maximum(np.sin(self.theta), np.sqrt(area / np.pi) / 4))
        gap = np.diff(self.theta)
        self.next = gap < 1.5 * np.maximum(self.width[:-1], self.width[1:])        # the next ring is the neighbour
        # along the rings m is exact to half the number of pixels; with neighbours shifted by half a pixel the next modes are oblique
        # (0.9 for the curvature and the modes of the mask)
        k = self.n / np.maximum(np.sin(self.theta), 1e-9) - 1
        x = np.diff(self.phi0) * self.n[1:] / (2 * np.pi)
        half = self.next & (self.n[1:] == self.n[:-1]) & (np.abs(x - np.floor(x) - 0.5) < 0.01)
        half = np.r_[True, half | ~self.next] & np.r_[half | ~self.next, True] & (np.r_[False, half] | np.r_[half, False])
        k = np.where(half, np.clip(0.9 * np.hypot(k, np.pi / self.width), k, 2 * k), k)
        # n Gauss-Legendre rings are exact to 2 n - 1, and pi / (n + 1/2) apart
        between = 2 * np.pi / np.where(self.next, gap, np.minimum(self.width[1:], self.width[:-1])) - 2.9
        self.Lmax = min(k.min(), between.min(initial=np.inf), 2 * np.pi / self.width.max() - 2.9 if len(k) == 1 else np.inf) / 2

    def weights(self, theta, phi):
        """Indices (4, points) of the pixels for the values at theta, phi, and their weights.  They add up to less than one only
        between an edge of the rings and the missing ring next to it."""
        t, last = self.theta, len(self.theta) - 1
        r = np.searchsorted(t, theta, side="right") - 1
        north, south = r < 0, r == last
        up, down = np.maximum(r, 0), np.minimum(r + 1, last)                       # the rings on the two sides
        x, y = theta - np.where(north, -t[0], t[up]), np.where(south, 2 * np.pi - t[last], t[down]) - theta
        # over a pole to the other side of the same ring
        joined = np.r_[self.next, t[last] > np.pi - 1.3 * self.width[last], t[0] < 1.3 * self.width[0]][r]
        gap = np.maximum(x + y, 1e-12)
        i, c = np.empty((4, len(theta)), np.int64), np.empty((4, len(theta)))
        for k, q, d, other in ((0, up, x, north), (2, down, y, south)):
            z = (phi + np.pi * other - self.phi0[q]) * self.n[q] / (2 * np.pi)
            f = np.floor(z)
            i[k], i[k + 1] = (self.start[q] + (f + e).astype(np.int64) % self.n[q] for e in (0, 1))
            w = np.maximum(1 - d / np.where(joined, gap, self.width[q]), 0)
            w[other & (~joined | (x + y < 1e-12))] = 0                             # (once for a ring at the pole)
            c[k], c[k + 1] = w * (1 - z + f), w * (z - f)
        return i, c


class QuadraticLensing:
    """Quadratic estimates of the lenses from maps with the mask, noise and beams of a MAPLensing solver mp (with a pixel-noise
    model), and their power spectra.

    The maps are filtered with the inverse of their covariance: the lensed CMB, and the noise in each pixel (that of the start of
    mp.run).  The unnormalized estimate of kappa, g, is then local, with a response R_p,L that depends on the local depth, and noise
    of about the same power.  The kappa-filter (filter="kappa") is the Wiener filter for noise that is white,

        kappa = [1 / C^kappakappa + 1 / N]^-1 1 / (N R) g,

    with 1 / N = 0 where there are no data, and maps N and R of the noise and response of each depth at the multipoles Leff
    (PatchReconstruction).  It weights the area by the signal-to-noise ratio of the lenses at each L.  filter="cmb" divides g by the
    mean response, which weights it by about the inverse noise variance.  The kappa-filter reduces the variance most at low L and
    for uneven depth, but both filters neglect the edges of the mask, where it gives more weight: for wavelengths of more than
    about a third of the width of the area it can be the worse one (docs/validation.md).  Compare them on simulations for small
    patches.

    The estimates are not locally normalized: their power spectra are divided by the effective area of `patches`, the
    PatchReconstruction for this noise, which has the N0, N1 and variance too, and the likelihood of the bands.

        qe = QuadraticLensing(mp)
        x = qe.filter(t=T, q=Q, u=U)                                    # filtered maps, of the data and of simulations
        top = dict(lmax_sim=lmax + 1000, Lmax_sim=lmax + 1000)           # for all the lensed power (lmax: of the data)
        data, phis = zip(*(mp.simulate(seed, **top) for seed in range(100)))
        sims = [qe.filter(*maps) for maps in data]
        d = qe.patches.likelihood_data(edges)
        bands = qe.bandpowers(x, sims, d)                               # less the mean field, RDN0 and N1, for the model d.theory()
        cov = qe.simulated_cov(sims, d, n_data=len(sims))               # each simulation treated as the data
        A = cov.mean / d.bin(d.clkk)                                    # the edges of the mask, which the patches neglect
        bands, C = bands / A, cov.cov / np.outer(A, A)

    For n simulations the error of A adds a fraction of about 1 / n to the variance.  Where the noise dominates the bands, use the
    square of the mean response, mc_response(sims, phis, d), instead.  estimate(), mean_field(), power() and rdn0() are the parts of
    bandpowers(), also for bands given by their edges.

    filter: "kappa" or "cmb".  n_patches: number of depths of the noise model.  lmin, lmax: the CMB multipoles of the filtered maps
    that the estimate uses (the maps are always filtered with all).  For different ranges of T and P set their beams to zero.
    weights: the CMB spectra in the weights, "grad" (lensed gradient spectra, as Reconstruction) or "len".
    Leff, n1_nodes: as in PatchReconstruction.  cg_tol, cg_maxiter: for the filter of the CMB (MAPLensing.run) and for the kappa-filter.

    Estimates have the layout of mp (packed alm of phi, or n x n Fourier arrays).  Simulations are a sequence of filtered maps,
    read one or two at a time, so that a large set can be an array on disk (np.memmap).  Wherever power spectra are returned,
    bands is a sequence of edges, or a LikelihoodData for its windows, or on the sphere None for all L = 0..Lmax.  In a flat box
    edges have the annuli of flatsky.maps.annular_average (edges[b] <= |L| - 1/2 < edges[b+1]), to compare with its means of
    spectra, and a LikelihoodData the windows at the integers nearest to |L| - 1/2, to compare with d.bin.  The means over the
    modes of a small box differ from both by up to a few per cent in the lowest bands: compare with the lenses of the simulations."""

    def __init__(self, mp, filter="kappa", *, n_patches=32, lmin=2, lmax=None, weights="grad", Leff=(40, 90), n1_nodes=3,
                 cg_tol=1e-5, cg_maxiter=200):
        if not isinstance(mp, MAPLensing):
            raise TypeError("QuadraticLensing needs a MAPLensing solver")
        if mp.noise.is_isotropic:
            raise ValueError("QuadraticLensing is for pixel noise: for isotropic noise use Reconstruction, and maps.qe_alm or "
                             "flatsky.maps.qe_flat")
        if mp.curl:
            raise ValueError("QuadraticLensing has no curl estimate: give a solver with curl=False")
        if weights not in ("grad", "len"):
            raise ValueError(f"weights must be 'grad' or 'len', not {weights!r}")
        if not 0 < cg_tol < 1 or int(cg_maxiter) < 1:
            raise ValueError("cg_tol must be in (0, 1) and cg_maxiter at least 1")
        self.mp, self.kind, self.cg_tol, self.cg_maxiter = mp, filter, float(cg_tol), int(cg_maxiter)
        self.patches = p = PatchReconstruction.from_noise(mp.noise, filter, n_patches=n_patches, lmin=lmin, lmax=lmax, spec=mp.spec,
                                                          Lmax=mp.Lmax, weights=weights, Leff=Leff, n1_nodes=n1_nodes)
        C = _spectra.matrices(mp.spec, mp.lmax, response=weights)[1]
        C[:2] = 0
        cut = np.zeros_like(C)
        l = np.arange(mp.lmax + 1)
        e = p.exp
        for i, (a, b) in enumerate(((e.lmin, e.lmax_T), (e.lmin_pol, e.lmax_P), (e.lmin_pol, e.lmax_P))):
            cut[(l >= a) & (l <= b), i, i] = 1
        self._cut = PerMode(mp.op, cut, "dat", mp.fields)
        self._C = PerMode(mp.op, np.pad(C, ((0, mp.lmax_unl - mp.lmax), (0, 0), (0, 0))), "unl", mp.fields)
        self._zero = dict(is_zero=True) if mp.sky == "full" or mp.op.m > 2 * mp.op.B_unl.kmax else mp.op.deflection(mp._zero_phi())
        flat = mp.sky == "flat"
        size = 4 * np.pi / mp.op.box ** 2 if flat else 1
        self._area, self._area_cross = p.area * size, p.area_cross * size
        # modes of the estimate: the kappa-filter needs C^phiphi > 0
        if filter == "kappa":
            self._keep = mp.keep
        else:
            self._keep = mp.op.band_phi(mp.Lmax) & (mp.op.t >= 0.5) if flat else mp._lidx >= 1
        L = np.arange(mp.Lmax + 1.0)
        self._half = self._modes(L * (L + 1) / 2, shift=True)                       # kappa / phi
        self._inv = np.divide(1.0, self._half, out=np.zeros_like(self._half), where=self._half > 0)         # phi / kappa
        self._bands = None                                                          # the modes of the last bands of a flat box
        maps = {"ninv": 1 / p.N_eff, "norm": 1 / (p.N_eff * p.R_eff), "resp": p.R_eff} if filter == "kappa" else {"resp": p.R_eff}
        self._setup_local({k: np.where(p.index >= 0, x[p.index], 0.0) for k, x in maps.items()})
        if filter == "kappa":
            self._sqrt = self._pack(np.sqrt(self._modes(p.clkk))).real
            self._precond = 1 / (1 + self._sqrt ** 2 * (p.fsky @ (1 / p.N_eff)) * size)
            w = p.clkk / (p.clkk + p.N_eff[:, None])                                # the weights of _weighted
        else:
            R = p.fsky @ p.R / p.fsky.sum()
            inv = np.divide(1.0, R, out=np.zeros_like(R), where=R != 0)
            self._filter_cmb = self._modes(inv)
            w = p.R_eff[:, None] * inv
        self._area_mixed, self._area_lenses = p.fsky @ (p.w * w) * size, p.fsky @ w ** 2 * size

    def _modes(self, a, shift=False):
        """A spectrum a_L, L = 0..Lmax, on the modes of phi"""
        mp = self.mp
        if mp.sky == "full":
            return np.where(self._keep, a[mp._lidx], 0.0)
        t = mp.op.t
        return np.where(self._keep, t * (t + 1) / 2 if shift else _interp(a, t, band=False), 0.0)

    # ---- the kappa-filter ------------------------------------------------------------------------------
    def _setup_local(self, maps):
        """_local(a, w), from coefficients a of a field to those of its product with the map maps[w]: "ninv", the inverse 1/N of
        the local noise, "norm", 1 / (N R), or "resp", R (only this one for filter="cmb", for mc_response).
        The coefficients are those of _pack(a): in a flat box the modes of half of the plane, and on the sphere all.  _unpack is
        the inverse."""
        mp, nt = self.mp, self.mp.nthreads
        if mp.sky == "flat":
            n = mp.op.n
            k = np.fft.fftfreq(n, 1 / n).astype(np.int64)
            i, j = np.nonzero(self._keep & ((k > 0) | ((k == 0) & (k[:, None] > 0))))
            K = max(np.max(np.abs(k[i]), initial=0), np.max(j, initial=0))
            g = min(n, ducc0.fft.good_size(int(4 * K + 1), True))
            if g < n:                                                              # the products need only the modes of the maps to 2 K
                q = np.arange(-2 * K, 2 * K + 1)
                for name, m in maps.items():
                    a, b = np.zeros((g, g // 2 + 1), complex), ducc0.fft.r2c(m, forward=True, inorm=2, nthreads=nt)
                    a[q, :2 * K + 1] = b[q, :2 * K + 1]
                    maps = {**maps, name: ducc0.fft.c2r(a, lastsize=g, forward=False, nthreads=nt)}
            y0, half, minus = np.flatnonzero(j == 0), (k[i], j), ((-i) % n, (-j) % n)

            def local(a, w):
                x = np.zeros((g, g // 2 + 1), complex)
                x[half] = a
                x[-k[i[y0]], 0] = np.conj(a[y0])
                m = ducc0.fft.c2r(x, lastsize=g, forward=False, inorm=2, nthreads=nt)
                m *= maps[w]
                return ducc0.fft.r2c(m, forward=True, nthreads=nt, out=x)[half]

            def unpack(a):
                x = np.zeros((n, n), complex)
                x[i, j], x[minus] = a, np.conj(a)
                return x
            self._pack, self._unpack = lambda a: a[i, j], unpack
            self._dot = lambda a, b: np.vdot(a, b).real
        else:
            products = None
            if "ninv" in maps:                                                     # (for "cmb" only when mc_response needs them)
                products, maps = self._curved_products(maps), None

            def local(a, w):
                nonlocal products, maps
                if products is None:
                    products, maps = self._curved_products(maps), None
                synth, adjoint, weights = products
                m = synth(a)
                m *= weights[w]
                return adjoint(m)
            self._pack = self._unpack = lambda a: a
            self._dot = mp.op.dot
        self._local = local

    def _curved_products(self, maps):
        """For _local on the sphere: the synthesis, its adjoint, and the maps times the solid angles, on pixels that resolve the products"""
        mp, noise, nt = self.mp, self.mp.noise, self.mp.nthreads
        geom, weights = self._finer_grid(maps) or (None, None)
        if geom is None and hasattr(noise, "_loc"):                                # (points of a patch turned to the pole)
            T = CapTransform(mp.Lmax, noise._loc, 1e-8, nthreads=nt)
            return (lambda a: T.synthesis(pad_m(a[None], mp.Lmax, T.mmax), 0, nthreads=nt), lambda m: T.adjoint(m, 0, nthreads=nt)[0],
                    {k: x * noise.wpix for k, x in maps.items()})
        if geom is None:
            obs, sel = noise.observed_rings()
            geom, weights = obs.geom, {k: (x if sel is None else x[sel]) * obs.wpix for k, x in maps.items()}
        return (lambda a: ring_synthesis(a[None], 0, mp.Lmax, geom, nthreads=nt), lambda m: ring_adjoint(m, 0, mp.Lmax, geom, nthreads=nt)[0],
                weights)

    def _finer_grid(self, maps):
        """For the sphere, if the pixels of the data do not resolve products of two fields to Lmax, which can be beyond their lmax:
        Gauss-Legendre rings that do, and the maps there, linear between the pixels, times the solid angles.  Otherwise None."""
        mp, noise, nt = self.mp, self.mp.noise, self.mp.nthreads
        patch = hasattr(noise, "_loc")
        if not patch:
            obs, sel = noise.observed_rings()
            rings = _Rings(obs.geom, obs.wpix)
            full = lambda m: m if sel is None else m[sel]
        elif noise.rings is None:
            if 0.79 * np.pi / np.sqrt(np.max(noise.wpix)) < mp.Lmax:               # (2.44 nside for HEALPix, as _Rings)
                warnings.warn(f"the pixels of this patch do not resolve products of fields to Lmax={mp.Lmax}, which the kappa-filter and "
                              "mc_response need: use smaller ones, or CurvedPixelNoise.at_pole() for maps on rings", RuntimeWarning,
                              stacklevel=5 if "ninv" in maps else 6)               # (the line that calls QuadraticLensing or mc_response)
            return None
        else:
            geom, wpix, pix = noise.rings
            rings = _Rings(geom, wpix)

            def full(m):
                out = np.zeros(len(wpix))
                out[pix] = m
                return out
        if rings.Lmax >= mp.Lmax:
            return None
        # (if any strip has the width of fewer than 16 rings of band 3 Lmax, at least two for each of the data, to keep its area)
        strips = np.add.reduceat(rings.width, np.flatnonzero(np.r_[True, ~rings.next]))
        narrow = strips.min() < 16 * 2 * np.pi / (3 * mp.Lmax)
        g = GLGrid(max(3 * mp.Lmax, int(4 * np.pi / np.median(rings.width)) if narrow else 0), mp.Lmax, nthreads=nt, thin=True)
        start, n = (g.geom[k].astype(np.int64) for k in ("ringstart", "nphi"))
        t = g.geom["theta"]
        if patch:                                                                  # within its radius and the size of a pixel of the pole
            size = 2 * np.max(np.maximum(rings.width, 2 * np.pi * np.sin(rings.theta) / rings.n))
            near = np.flatnonzero(t < noise._loc[:, 0].max() + size)
        else:                                                                      # near rings of the data
            i = np.searchsorted(rings.theta, t)
            i, j = np.maximum(i - 1, 0), np.minimum(i, len(rings.theta) - 1)
            near = np.flatnonzero((np.abs(t - rings.theta[i]) < 1.5 * rings.width[i]) | (np.abs(t - rings.theta[j]) < 1.5 * rings.width[j]))
        maps = {k: full(m) for k, m in maps.items()}
        used, v = [], {k: [] for k in maps}
        for block in np.array_split(near, np.sum(n[near]) // 2 ** 21 + 1):         # (in blocks for the memory)
            geom = {k: x[block] for k, x in g.geom.items()}
            geom["ringstart"] = np.cumsum(n[block]) - n[block]
            th, ph = _pixel_angles(geom)
            i, c = rings.weights(*(noise.sky_angles(th, ph) if patch else (th, ph)))
            c *= np.repeat(g.wpix[start[block]], n[block])
            x = {k: np.sum(c * m[i], axis=0) for k, m in maps.items()}
            keep = np.add.reduceat(next(iter(x.values())), geom["ringstart"]) > 0
            used.append(block[keep])
            for k in x:
                v[k].append(x[k][np.repeat(keep, n[block])])
        used = np.concatenate(used)
        geom = {k: x[used] for k, x in g.geom.items()}
        geom["ringstart"] = (np.cumsum(n[used]) - n[used]).astype(np.uint64)
        return geom, {k: np.concatenate(v.pop(k)) for k in maps}

    def _normalize(self, g):
        """The filtered estimate of phi from the gradient g in phi (conjugate gradients for the kappa-filter)"""
        if self.kind == "cmb":
            return self._filter_cmb * np.where(self._keep, g, 0) * self._inv ** 2
        s, dot = self._sqrt, self._dot
        r = s * self._local(self._pack(self._inv * np.where(self._keep, g, 0)), "norm")     # for kappa = s u: (1 + s 1/N s) u = s 1/(N R) g
        u, p = np.zeros_like(r), self._precond * r
        rz = dot(r, p)
        end = self.cg_tol ** 2 * rz
        for _ in range(self.cg_maxiter):
            if rz <= end:
                break
            q = p + s * self._local(s * p, "ninv")
            a = rz / dot(p, q)
            u += a * p
            r -= a * q
            z, old = self._precond * r, rz
            rz = dot(r, z)
            p *= rz / old
            p += z
        else:
            _warn_cg("the kappa-filter", 1, 1)
        return self._inv * self._unpack(s * u)

    # ---- maps to estimates -----------------------------------------------------------------------------
    def filter(self, t=None, q=None, u=None):
        """The maps T, Q, U filtered with the inverse of their covariance: harmonic coefficients (fields, modes), in single precision to
        keep many simulations"""
        mp = self.mp
        d = mp.data(t, q, u)
        _, x, _, info = mp.wf_qe.solve(None, d, tol=self.cg_tol, maxiter=self.cg_maxiter, method=mp._qe_method)
        _warn_cg("the filter of the CMB", 0 if info["converged"] else 1, 1)
        return self._cut(x).astype(np.complex64)

    def _gradient(self, x, y=None):
        """The unnormalized estimate of phi from the filtered maps x and y, symmetrized"""
        mp, wf = self.mp, self.mp.wf_qe
        x = np.asarray(x, complex)
        y = x if y is None else np.asarray(y, complex)
        w = lambda a: wf.unstack(self._C(wf._to_unl(a)))
        g = mp.op.grad_qd(self._zero, wf.unstack(x), w(y), mp.Lmax)[0]
        return g if y is x else 0.5 * (g + mp.op.grad_qd(self._zero, wf.unstack(y), w(x), mp.Lmax)[0])

    def estimate(self, x, y=None):
        """The filtered estimate of phi from filtered maps x, or the symmetrized one of two skies x and y, before the subtraction
        of a mean field. In a patch of the depth p it is w_p,L phi (PatchReconstruction.w)."""
        return self._normalize(self._gradient(x, y))

    def mean_field(self, sims):
        """The means (mf1, mf2) of the estimates of the even and of the odd simulations (independent lenses, with the mask, noise
        and beams of the data).  Subtract their mean from an estimate for a map, and one from each side of a power spectrum,
        power(phi - mf1, phi - mf2), so that their noise adds no bias."""
        n = len(sims)
        if n < 2:
            raise ValueError("a mean field needs at least two simulations")
        return tuple(self._normalize(sum(self._gradient(sims[i]) for i in range(k, n, 2)) / len(range(k, n, 2))) for k in (0, 1))

    # ---- power spectra -----------------------------------------------------------------------------------
    def _edges(self, bands):
        e = _check_edges(bands)
        if e[0] < 1 or e[-1] > self.mp.Lmax + 1:
            raise ValueError(f"the edges must be from 1 to Lmax + 1 = {self.mp.Lmax + 1}")
        return e

    def _binned(self, a, b, bands, area):
        mp = self.mp
        d = bands if isinstance(bands, LikelihoodData) else None
        if d is not None and d.windows.shape[1] != mp.Lmax + 1:
            raise ValueError(f"the LikelihoodData has Lmax = {d.windows.shape[1] - 1}, not {mp.Lmax}")
        if mp.sky == "full":
            c = alm_power(self._half * a, self._half * b)
            c = np.divide(c, area, out=np.zeros_like(c), where=area > 0)
            if d is not None:
                return d.bin(c)
            if bands is None:
                return c
            edges, n = self._edges(bands), (2 * np.arange(mp.Lmax + 1.0) + 1) * (self._area > 0)
            tot = np.add.reduceat(np.r_[n, 0.0], edges)[:-1]
            if not np.all(tot > 0):
                raise ValueError("a band has no multipoles with a response")
            return np.add.reduceat(np.r_[n * c, 0.0], edges)[:-1] / tot
        if bands is None:
            raise ValueError("the flat sky needs bands: edges, or a LikelihoodData")
        key = d if d is not None else tuple(self._edges(bands))
        if self._bands is None or (self._bands[0] is not key and self._bands[0] != key):
            sel = np.flatnonzero(self._keep & (self._modes(self._area) > 0) & _off_nyquist(mp.op.n).reshape(self._keep.shape))
            edges, t = np.asarray(key if d is None else d.edges), mp.op.t.ravel()[sel]
            L = np.rint(t).astype(np.int64)
            i = np.searchsorted(edges, t if d is None else L, side="right") - 1
            on = (i >= 0) & (i < len(edges) - 1)
            sel, i, L = sel[on], i[on], L[on]
            w = np.ones(len(i)) if d is None else d.windows[i, L] / (2 * L + 1)
            size = np.bincount(i, w, len(edges) - 1)
            if not np.all(size > 0):
                raise ValueError("a band has no modes with a response on this box")
            self._bands = key, sel, i, w / size[i], len(size)
        _, sel, i, w, n = self._bands
        t = mp.op.t.ravel()[sel]
        c = (t * (t + 1) / 2) ** 2 / _interp(area, t, band=False) * np.real(np.ravel(a)[sel] * np.conj(np.ravel(b)[sel]))
        return np.bincount(i, w * c, n) / mp.op.box ** 2

    def power(self, a, b=None, bands=None):
        """The power spectrum of kappa from two estimates (by default the power of a), divided by the effective area patches.area:
        C^kappakappa + N0 + N1 for estimates of the same data"""
        return self._binned(a, a if b is None else b, bands, self._area)

    def cross_power(self, a, phi, bands=None):
        """The cross-spectrum of kappa from an estimate a, divided by patches.area_cross, with a map of the lenses over all of the sky
        or the box, a potential phi (such as the input of a simulation).  For simulations its ratio to the power of the lenses is
        the correction of cross-spectra with other maps of the lenses or matter; that of the auto-spectrum is mc_response."""
        return self._binned(a, phi, bands, self._area_cross)

    def _check(self, d):
        if not isinstance(d, LikelihoodData):
            raise TypeError("d must be the LikelihoodData of the bands, patches.likelihood_data(edges)")
        if d.N0.shape != (self.mp.Lmax + 1,) or not np.allclose(d.bin(d.N0), d.bin(self.patches.N0()), rtol=1e-3, atol=0):
            raise ValueError("d is for another noise or filter: give patches.likelihood_data(edges)")

    def bandpowers(self, x, sims, d):
        """The debiased bands of the filtered maps x, for the model d.theory() of d = patches.likelihood_data(edges): the power less
        the mean field from halves of the simulations, their RDN0, and the N1 and other biases of d.  It takes 2.5 n + 1 gradients
        and 1.5 n + 2 filters, and reads each simulation once."""
        self._check(d)
        n, gx, tot = len(sims), self._gradient(x), [0.0, 0.0]

        def add(i, g):
            tot[i % 2] = tot[i % 2] + g

        rd = self._rdn0(x, sims, d, gx, add)[0]
        if n % 2:
            add(n - 1, self._gradient(sims[n - 1]))
        a, b = (self._normalize(gx - t / len(range(k, n, 2))) for k, t in enumerate(tot))
        return self.power(a, b, d) - rd - d.bin(d.bias)

    def _weighted(self, phi):
        """The lenses phi with the weights of the patches, as a noiseless estimate without the effects of the edges"""
        return self._normalize(self._half * self._unpack(self._local(self._pack(self._half * np.asarray(phi, complex)), "resp")))

    def mc_response(self, sims, phis, bands=None):
        """The mean response of the estimate to the lenses phis of simulations, relative to that of the patches, which neglect the edges
        of the mask: (R, its standard error), from the cross-spectrum with the lenses, given about the same weights over the area as
        the estimate (cross_power has uniform lenses).

        R^2 is an approximation for the auto-spectrum, with a smaller error than the mean of the debiased bands where the noise
        dominates.  It leaves out the variation of the response over the area, which adds to the power, and the coupling of the
        modes by the mask.  The weights of the lenses are those of the kappa-filter or of the local response at Leff."""
        if len(sims) != len(phis) or len(sims) < 2:
            raise ValueError("the response needs at least two simulations, with the lenses of each")
        c, p = [], []
        for x, phi in zip(sims, phis):
            t = self._weighted(phi)
            c.append(self._binned(self.estimate(x), t, bands, self._area_mixed))
            p.append(self._binned(t, t, bands, self._area_lenses))
        c, p = np.array(c), np.array(p)
        mean = p.mean(axis=0)
        div = lambda a: np.divide(a, mean, out=np.zeros_like(mean), where=mean > 0)
        R = div(c.mean(axis=0))
        return R, div((c - R * p).std(axis=0, ddof=1) / np.sqrt(len(c)))

    def _pair_power(self, x, y, bands, gx=None, gy=None):
        """The power of the symmetrized estimate of two skies.  With the gradients gx and gy of x and y alone it takes one more, not
        two: the estimate is quadratic, so g(x, y) = [g(x + y) - g(x) - g(y)] / 2."""
        g = self._gradient(x, y) if gx is None else 0.5 * (self._gradient(np.add(x, y, dtype=complex)) - gx - gy)
        return self.power(self._normalize(g), None, bands)

    def rdn0(self, x, sims, bands=None):
        """The realization-dependent N0 of the power spectrum of the estimate of the filtered maps x, 4 <C[x, S]> - 2 <C[S, S']>,
        with C[X, Y] the power of the symmetrized estimate of two skies, from pairs of independent simulations, as maps.mc_rdn0:
        (RDN0, its standard error for the given x).  It takes 2.5 n + 1 gradients for n simulations (a last one of an odd number
        is not used), of which bandpowers also uses n + 1 for the mean field.  It removes the errors of the noise model and of the
        CMB spectra to first order, and lowers the correlations of the bands."""
        return self._rdn0(x, sims, bands, self._gradient(x))

    def _rdn0(self, x, sims, bands, gx, add=None):
        """rdn0, for the gradient gx of x.  add(i, g) is called with the gradient g of each simulation i that is used."""
        if len(sims) < 4:
            raise ValueError("RDN0 needs at least four simulations")
        est = []
        for i in range(0, len(sims) - 1, 2):
            a, b = sims[i], sims[i + 1]
            ga, gb = self._gradient(a), self._gradient(b)
            if add is not None:
                add(i, ga)
                add(i + 1, gb)
            est.append(2 * (self._pair_power(x, a, bands, gx, ga) + self._pair_power(x, b, bands, gx, gb))
                       - 2 * self._pair_power(a, b, bands, ga, gb))
        return _mean_err(est)

    def mc_n1(self, same, diff, bands=None, group=1):
        """Monte Carlo N1, 2 <C[S_phi, S'_phi]> - 2 <C[S, S']>, from pairs of filtered simulations that share the lenses or not:
        (N1, its standard error), as maps.mc_n1, which describes the pairs and group.  Compare patches.N1()."""
        e = list(_n1_samples(lambda X, Y, *_: self._pair_power(X, Y, bands), lambda X: None, same, diff, group))
        return _mean_err(e)

    def simulated_cov(self, sims, d, n_rd=16, cmb=None, *, n_data=None):
        """The covariance of the bands of d = patches.likelihood_data(edges) from simulations that are treated as the data: a
        likelihood.SimulatedCovariance, whose mean is that of the debiased bands.  Each simulation has the mean field of the others
        and its own RDN0, from only n_rd (even) of the others.  The noise of this RDN0 adds 4 / n_rd times the variance of N0 alone,
        that of the Gaussian variance with C = N1 = 0, to the variance of the bands, and (n - 2) / (n - 1) times this to that of the n
        samples, as each pair is in the RDN0 of both.  This is divided out, with the ratio of the patches
        (Carron, Mirmelstein & Lewis 2022, Eqs. 2.9-2.10, for a uniform depth), also from the covariances: compare different n_rd.
        The noise of the mean fields is not: the variance can be about 10% off for 6 simulations, and for 32 by 3% with
        n_rd = 2 and 0.1% with n_rd = 16.
        It takes len(sims) (1 + n_rd / 2) estimates, and keeps the modes of the gradient of each simulation in memory.
        n_data: the number of simulations for the RDN0 of the data, len(sims) for bandpowers(x, sims, d).  Its noise adds 6 / n_data
        times the same variance.  By default it is left out, for n_data of several hundred or more.
        cmb: the CMB spectra measured from each simulation, for cov_same_sky (LikelihoodData.sample_cov)."""
        self._check(d)
        n, n_rd = len(sims), int(n_rd)
        if n_rd < 2 or n_rd % 2 or n < n_rd + 1 or n < 6:
            raise ValueError("simulated_cov needs an even n_rd >= 2, and more simulations than that and at least 6")
        if n_data is not None and not n_data >= 4:
            raise ValueError("n_data, the number of simulations for the RDN0 of the data, must be at least 4")
        if cmb is not None and len(cmb) != n:
            raise ValueError("cmb must have the spectra of each simulation")
        g, unpack = [self._pack(self._gradient(sims[i])).astype(np.complex64) for i in range(n)], self._unpack
        mean, size = sum(a.astype(complex) for a in g) / n, [len(g[k::2]) for k in (0, 1)]                # (the filter is faster without it)
        tot = self._normalize(unpack(sum(a.astype(complex) for a in g[::2]) - size[0] * mean))
        tot = tot, -tot
        raw = np.array([self.power(*(a - (tot[k] - a) / (size[k] - 1) if i % 2 == k else a - tot[k] / size[k] for k in (0, 1)), d)
                        for i, a in enumerate(self._normalize(unpack(a - mean)) for a in g)])
        ds, ss = np.zeros_like(raw), 0.0
        for k in range(1, n_rd // 2 + 1):
            for i in range(n):
                j = (i + k) % n
                c = self._pair_power(sims[i], sims[j], d, unpack(g[i]), unpack(g[j]))
                ds[i] += c / n_rd
                ds[j] += c / n_rd
                ss = ss + c / (n * n_rd // 2)
        x = raw - (4 * ds - 2 * ss) - d.bin(d.bias)
        # the part of the Gaussian variance of the bands that is from the disconnected noise alone
        p, W = self.patches, d.windows ** 2
        ok = p.area > 0
        part = (W[:, ok] @ p._variance(p.N0_local)[ok]) / (W[:, ok] @ d.variance[ok])
        scale = np.sqrt((1 + (0 if n_data is None else 3 / (n_data // 2)) * part) / (1 + 4 / n_rd * (n - 2) / (n - 1) * part))
        y = None if cmb is None else x - np.array([d.cmb_correction(c) for c in cmb])
        return SimulatedCovariance(x, y, d.cov, scale)
