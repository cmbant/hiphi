"""
Other tracers of the lenses (galaxies, the cosmic infrared background, a lensing reconstruction from other data), used together with the
CMB in iterative reconstruction.

For jointly Gaussian lenses and tracers t_i, with cross-spectra C^{phi i}_L and total spectra C^{ij}_L (signal and noise), the lenses given the
tracers are Gaussian, with mean and power (Sherwin & Schmittfull 2015)

    mu_LM = sum_i w^i_L t^i_LM,  w^i = sum_j C^{phi j} (C^-1)_ji,      C^phiphi_L (1 - rho_L^2),  rho^2 = sum_i w^i C^{phi i} / C^phiphi,

and rho is the correlation of mu with the lenses.  This replaces the prior of the lenses in MAPLensing(tracers=...).  The tracers count as
an estimate of the lenses with noise N = C^phiphi (1 / rho^2 - 1), which is combined with the CMB noise in IterativeLensing(tracers=...).
"""
import numpy as np

from .reconstruction import norm_factor


class LensingTracers:
    """Gaussian tracers of the lenses (module docstring), statistically isotropic and independent of the unlensed CMB and its noise.

    cl_cross: C^{kappa i}_L ((n, lmax + 1), or (lmax + 1) for one tracer), L = 0..lmax; norm: "kappa" (default), or "phi" or "deflection" if
    that is what is correlated with the tracers.  cl_auto: C^{ij}_L ((n, n, lmax + 1), or (lmax + 1) for one tracer), including the noise.
    Tracer i is used at the multipoles where its auto-spectrum is finite and positive (set it to np.inf for scales to leave out), and
    none beyond lmax."""

    def __init__(self, cl_cross, cl_auto, norm="kappa"):
        x, a = np.asarray(cl_cross, float), np.asarray(cl_auto, float)
        if x.ndim == 1:
            x, a = x[None], a[None, None] if a.ndim == 1 else a
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0 or a.shape != (len(x), len(x), x.shape[1]):
            raise ValueError(f"cl_auto has shape {a.shape}, not (n, n, lmax + 1) for the n = {len(x)} tracers of cl_cross {x.shape}")
        if np.any(np.isnan(a)):
            raise ValueError("cl_auto has nan: use inf for the multipoles to leave out")
        if np.any(np.isnan(x)):
            raise ValueError("cl_cross has nan")
        if not np.all(np.isfinite(x)):
            raise ValueError("cl_cross must be finite")
        self.n, self.lmax = len(x), x.shape[1] - 1
        L = np.arange(self.lmax + 1)
        f = np.sqrt(norm_factor(L, norm))
        d = np.einsum("iil->il", a)
        if np.any(d < 0):
            raise ValueError("cl_auto diagonal must be non-negative")
        if np.any((d == 0) & (L >= 1) & (x != 0)):
            raise ValueError("cl_auto is zero where cl_cross is nonzero")
        use = np.isfinite(d) & (d > 0) & (L >= 1)
        self.use = use
        both = use[:, None] & use[None]
        a = np.where(both, a, np.eye(self.n)[:, :, None])
        if not np.all(np.isfinite(a)):
            raise ValueError("cl_auto must be finite between tracers that are both used")
        if not np.allclose(a, np.swapaxes(a, 0, 1), rtol=1e-8, atol=0):
            raise ValueError("cl_auto must be symmetric in the tracers")
        self.clpt = np.where(use, x, 0) / np.where(f > 0, f, 1)                     # C^{phi i}
        self.cltt = a
        s = np.sqrt(np.einsum("iil->il", a))
        corr = np.moveaxis(a / s[:, None] / s[None], -1, 0)                         # (scaled: tracers may have any units)
        if np.min(np.linalg.eigvalsh(corr)) < 1e-10:
            raise ValueError("cl_auto must be positive definite")
        self.weights = np.linalg.solve(corr, (self.clpt / s).T[..., None])[..., 0].T / s
        self._var = np.sum(self.weights * self.clpt, 0)                             # power of mu

    @classmethod
    def from_noise(cls, clpp, noise, norm="kappa"):
        """An unbiased estimate of the lenses with noise power `noise` (a number or array, in `norm` normalization,
        default "kappa"), e.g. a reconstruction from other data whose noise is independent of the CMB maps used here.
        Multipoles with zero, infinite or nan noise are left out (N0 is zero where an estimator has no response).
        clpp: C^phiphi (spec["pp"]).  The map is in the normalization `norm`."""
        clpp = np.asarray(clpp, float)
        N = np.asarray(noise, float)
        N = np.full(len(clpp), float(N)) if N.ndim == 0 else N
        if np.any(N < 0):
            raise ValueError("noise must be non-negative")
        m = min(len(N), len(clpp))
        c = clpp[:m] * norm_factor(np.arange(m), norm)
        N = N[:m]
        return cls(c, np.where(np.isfinite(N) & (N > 0), c + N, np.inf), norm=norm)

    @classmethod
    def from_correlation(cls, clpp, rho, norm="kappa"):
        """One tracer of correlation coefficient rho (a number, or rho_L) with the lenses, for forecasts; as a map it
        has the power of the lenses in normalization `norm` ("kappa" by default)."""
        clpp = np.asarray(clpp, float)
        rho = np.asarray(rho, float)
        rho = np.full(len(clpp), float(rho)) if rho.ndim == 0 else rho
        if not np.all(np.isfinite(rho)):
            raise ValueError("rho must be finite")
        m = min(len(rho), len(clpp))
        rho = rho[:m]
        c = clpp[:m] * norm_factor(np.arange(m), norm)
        if np.any((np.abs(rho) >= 1) & (c > 0) & (np.arange(m) >= 1)):
            raise ValueError("rho must have |rho| < 1 where C^phiphi > 0")
        return cls(rho * c, np.where(rho != 0, c, np.inf), norm=norm)

    @classmethod
    def combine(cls, *tracers, clpp):
        """Combine LensingTracers sets whose noises (the parts uncorrelated with the lenses) are mutually independent,
        e.g. galaxies and an external lensing reconstruction, keeping each tracer's original map units.  clpp: C^phiphi
        (spec["pp"]), used for the common lensing signal C^{phi i} C^{phi j} / C^phiphi between groups."""
        if not tracers:
            raise ValueError("need at least one LensingTracers to combine")
        clpp = np.asarray(clpp, float)
        lmax = max(t.lmax for t in tracers)
        if len(clpp) <= lmax:
            raise ValueError(f"clpp ends at L = {len(clpp) - 1} < lmax = {lmax} of the tracers")
        for t in tracers:
            t.rho2(clpp, Lmax=lmax)
        n = sum(t.n for t in tracers)
        clpt = np.zeros((n, lmax + 1))
        cltt = np.zeros((n, n, lmax + 1))
        for i in range(n):
            cltt[i, i] = np.inf
        C = clpp[:lmax + 1]
        off = 0
        slices = []
        for t in tracers:
            s = slice(off, off + t.n)
            m = t.lmax + 1
            clpt[s, :m] = t.clpt
            block = np.where(t.use[:, None] & t.use[None], t.cltt, 0.0)
            for i in range(t.n):
                block[i, i] = np.where(t.use[i], t.cltt[i, i], np.inf)
            cltt[s, s, :m] = block
            slices.append(s)
            off += t.n
        for a, sa in enumerate(slices):
            for sb in slices[a + 1:]:
                cross = np.divide(clpt[sa, None] * clpt[None, sb], C,
                                  out=np.zeros((sa.stop - sa.start, sb.stop - sb.start, lmax + 1)), where=C > 0)
                cltt[sa, sb] = cross
                cltt[sb, sa] = np.swapaxes(cross, 0, 1)
        return cls(clpt, cltt, norm="phi")

    def rho2(self, clpp, Lmax=None):
        """Squared correlation coefficient of mu with the lenses of spectrum clpp (C^phiphi), L = 0..Lmax (default that of clpp)."""
        clpp = np.asarray(clpp, float)
        if Lmax is not None:
            Lmax = int(Lmax)
            if Lmax < 0:
                raise ValueError(f"Lmax must be >= 0, not {Lmax}")
            if Lmax >= len(clpp):
                raise ValueError(f"clpp ends at L = {len(clpp) - 1} < Lmax = {Lmax}")
            clpp = clpp[:Lmax + 1]
        if np.any(clpp < 0):
            raise ValueError("clpp must be non-negative")
        out = np.zeros(len(clpp))
        m = min(len(out), self.lmax + 1)
        bad = np.flatnonzero((clpp[2:m] == 0) & (self._var[2:m] > 0))
        if len(bad):
            raise ValueError(f"the tracers are correlated with lenses of zero power at L = {bad[0] + 2}")
        out[:m] = np.divide(self._var[:m], clpp[:m], out=np.zeros(m), where=clpp[:m] > 0)
        if np.any(out >= 1):
            L = int(np.flatnonzero(out >= 1)[0])
            raise ValueError(f"the tracers have a correlation of {np.sqrt(out[L]):.4g} >= 1 with the lenses at L = {L}: C^phiphi, cl_cross "
                             "and cl_auto are not consistent (cl_auto must include the noise; check norm)")
        return out

    def noise(self, clpp, Lmax=None, norm="kappa"):
        """Noise N_L = C^phiphi (1 / rho^2 - 1) of the tracers as an estimate of the lenses (inf where there are none)."""
        r = self.rho2(clpp, Lmax)
        c = np.asarray(clpp, float)[:len(r)] * norm_factor(np.arange(len(r)), norm)
        return np.divide(c * (1 - r), r, out=np.full(len(r), np.inf), where=r > 0)
