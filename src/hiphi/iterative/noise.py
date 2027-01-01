"""
Noise models for map-level iterative (MAP) lensing reconstruction: isotropic harmonic noise (the default full-sky
and periodic-box model) and diagonal / 2x2 Stokes pixel-space inverse noise with masks and beams on the sphere
(any ducc0 ring geometry, including HEALPix and Gauss-Legendre) and on a periodic flat box.

Pixel-space data model: d = P B D(phi) X + n, with P the synthesis from harmonic coefficients (to lmax_dat) to pixel
maps (T and/or Q, U in CMB temperature units), B a per-multipole beam/transfer function, and pixel inverse noise
N_pix^-1 (inverse variance per pixel, zero in masked pixels; for uniform white noise of spectrum N_0 and pixel area
Omega_p, N_pix^-1 = Omega_p / N_0).  With the Euclidean pixel inner product sum_p a_p b_p and the harmonic inner
products `alm_dot` / `flat_dot`, P^T is ducc0 adjoint_synthesis (curved) or forward 2D FFT (flat) with no pixel-area
factor, so B^T P^T N_pix^-1 P B reduces identically to diag(B_l^2 / N_0) for uniform unmasked noise on a
Gauss-Legendre grid (band >= 2 lmax_dat) or a flat periodic box.
"""
import copy
import warnings

import ducc0
import numpy as np

from .. import config
from ..flatsky import maps as _fm
from ..maps import CapTransform, GLGrid, gaussian_alm, pad_m, ring_adjoint, ring_synthesis, rotate_alm, truncate_alm
from ..spectra import ARCMIN
from .flatband import Band
from .harmonic import FIELDS, PerMode
from .operators import _alm_l, _pixel_angles, rdot


def gaussian_beam(fwhm, lmax, lmin=2):
    """Gaussian beam transfer function B_l = exp(-l(l+1) sigma^2 / 2) for FWHM `fwhm` in arcmin, l = 0..lmax,
    zeroed below `lmin`."""
    l = np.arange(int(lmax) + 1, dtype=float)
    b = np.exp(-0.5 * l * (l + 1.0) * (float(fwhm) * ARCMIN) ** 2 / (8.0 * np.log(2.0)))
    if lmin > 0:
        b[:int(lmin)] = 0.0
    return b


def _validate_ninv_T(ninv_T, shape):
    if ninv_T is None:
        raise ValueError("ninv_T is required when 'T' is in fields")
    a = np.ascontiguousarray(ninv_T, dtype=np.float64)
    if a.shape != shape:
        raise ValueError(f"ninv_T has shape {a.shape}, expected {shape}")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("ninv_T must be finite and non-negative")
    return a


def _check_some_data(ninv_T, ninv_P):
    """Reject inverse-variance maps that are zero everywhere (no data at all)."""
    some_T = ninv_T is not None and np.any(ninv_T)
    some_P = ninv_P is not None and (np.any(ninv_P[0]) or np.any(ninv_P[2]))
    if not (some_T or some_P):
        raise ValueError("the pixel inverse-variance maps are zero everywhere: there are no data")


OBSERVED = 1e-6     # pixels with at least this fraction of the largest inverse variance count as observed in fsky


def _observed(w):
    """Pixels that count as observed in the sky fraction and the mean depth: not those with only the round-off or
    the far tail of a smoothed mask."""
    return w > OBSERVED * np.max(w)


def _parse_ninv_P(ninv_P, shape):
    """Parse polarization pixel inverse noise into (nQQ, nQU, nUU), with nQU=None when diagonal."""
    if ninv_P is None:
        raise ValueError("ninv_P is required when polarization is in fields")
    if isinstance(ninv_P, (tuple, list)):
        if len(ninv_P) == 2:
            q, u = (np.ascontiguousarray(x, dtype=np.float64) for x in ninv_P)
            if q.shape != shape or u.shape != shape:
                raise ValueError(f"ninv_P entries have shapes {q.shape}, {u.shape}, expected {shape}")
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(u))) or np.any(q < 0) or np.any(u < 0):
                raise ValueError("ninv_P entries must be finite and non-negative")
            return q, None, u
        if len(ninv_P) == 3 and ninv_P[1] is None:
            return _parse_ninv_P(ninv_P[0] if ninv_P[2] is ninv_P[0] else (ninv_P[0], ninv_P[2]), shape)
        if len(ninv_P) == 3:
            qq, qu, uu = (np.ascontiguousarray(x, dtype=np.float64) for x in ninv_P)
            if qq.shape != shape or qu.shape != shape or uu.shape != shape:
                raise ValueError(f"ninv_P entries must all have shape {shape}")
            if not (np.all(np.isfinite(qq)) and np.all(np.isfinite(qu)) and np.all(np.isfinite(uu))):
                raise ValueError("ninv_P entries must be finite")
            lim = np.sqrt(np.maximum(qq, 0)) * np.sqrt(np.maximum(uu, 0))
            if np.any(qq < 0) or np.any(uu < 0) or np.any(np.abs(qu) > (1 + 1e-14) * lim):
                raise ValueError("ninv_P = (nQQ, nQU, nUU) must be positive semi-definite at every pixel")
            return qq, np.clip(qu, -lim, lim), uu
        raise ValueError("ninv_P must be an array, a 2-tuple (nQ, nU) or a 3-tuple (nQQ, nQU, nUU)")
    a = np.ascontiguousarray(ninv_P, dtype=np.float64)
    if a.shape != shape:
        raise ValueError(f"ninv_P has shape {a.shape}, expected {shape}")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("ninv_P must be finite and non-negative")
    return a, None, a


def _map_P(nP, f):
    """f of each distinct map of nP = (qq, qu, uu): None if qu is, and the same array twice if uu is qq"""
    qq, qu, uu = nP
    a = f(qq)
    return a, None if qu is None else f(qu), a if uu is qq else f(uu)


def _apply_ninv_P(nP, q, u):
    qq, qu, uu = nP
    if qu is None:
        return qq * q, uu * u
    return qq * q + qu * u, qu * q + uu * u


def _sqrt_ninv_P(nP):
    """Symmetric PSD pixel-wise square root of nP = (qq, qu, uu), preserving exact 2x2 Stokes structure."""
    qq, qu, uu = nP
    if qu is None:
        if qq is uu:
            s = np.sqrt(qq)
            return s, None, s
        return np.sqrt(qq), None, np.sqrt(uu)
    det = np.maximum(qq * uu - qu * qu, 0.0)
    s = np.sqrt(det)
    t = np.sqrt(np.maximum(qq + uu + 2.0 * s, 0.0))
    inv_t = np.where(t > 0, 1.0 / np.where(t > 0, t, 1.0), 0.0)
    return (qq + s) * inv_t, qu * inv_t, (uu + s) * inv_t


def _extrapolate_beam(beam, lu):
    """Smoothly extrapolate a 1D beam transfer array (length ld + 1) to lu >= ld using a Gaussian log-tail."""
    ld = len(beam) - 1
    out = np.zeros(int(lu) + 1, dtype=np.float64)
    if lu <= ld:
        out[:] = beam[:lu + 1]
        return out
    out[:ld + 1] = beam
    if ld >= 2 and beam[ld] > 0:
        l0 = max(ld - 10, 2)
        if beam[l0] > 0 and ld > l0:
            c = -np.log(beam[ld] / beam[l0]) / (ld * (ld + 1.0) - l0 * (l0 + 1.0))
        else:
            c = 0.0
        l_ex = np.arange(ld + 1, lu + 1, dtype=np.float64)
        out[ld + 1:] = beam[ld] * np.exp(-max(c, 0.0) * (l_ex * (l_ex + 1.0) - ld * (ld + 1.0)))
    return out


def _sim_noise_1d(ninv, rng):
    obs = ninv > 0
    z = rng.standard_normal(ninv.shape)
    return np.where(obs, z / np.sqrt(np.where(obs, ninv, 1.0)), 0.0)


def _sim_noise_P(nP, rng):
    qq, qu, uu = nP
    if qu is None:
        return _sim_noise_1d(qq, rng), _sim_noise_1d(uu, rng)
    # Exact per-pixel 2x2 symmetric eigendecomposition of [[qq, qu], [qu, uu]]
    tr = qq + uu
    df = qq - uu
    rad = np.hypot(df, 2.0 * qu)
    lam1 = 0.5 * (tr + rad)
    lam2 = np.maximum(qq * uu - qu * qu, 0) / np.where(lam1 > 0, lam1, 1)
    # Eigenvector for lam1: (cos a, sin a) where tan(2a) = 2 qu / (qq - uu)
    ang = 0.5 * np.arctan2(2.0 * qu, df)
    c, s = np.cos(ang), np.sin(ang)
    floor = 1e-14 * lam1        # round-off of lam2: one measured polarization angle, no information on the other
    z1 = rng.standard_normal(qq.shape)
    z2 = rng.standard_normal(qq.shape)
    a1 = np.where(lam1 > 0, z1 / np.sqrt(np.where(lam1 > 0, lam1, 1.0)), 0.0)
    a2 = np.where(lam2 > floor, z2 / np.sqrt(np.where(lam2 > floor, lam2, 1.0)), 0.0)
    return c * a1 - s * a2, s * a1 + c * a2


def _lanczos_max(apply, n, k=40, seed=12345):
    """Estimate the largest eigenvalue of a symmetric PSD operator on R^n in blocks of k Lanczos steps.
    The residual beta_k |s_k| bounds the distance of the top Ritz value to a nearby eigenvalue,
    which need not be the largest."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(n)
    q /= np.linalg.norm(q)
    q_prev = np.zeros(n)
    beta = 0.0
    alphas, betas = [], []
    for i in range(1, 4 * k + 1):
        w = apply(q) - beta * q_prev
        a = float(q @ w)
        w -= a * q
        alphas.append(a)
        beta = float(np.linalg.norm(w))
        betas.append(beta)
        done = beta <= 1e-14 * max(abs(a), 1.0)
        if done or i % k == 0:
            T = np.diag(alphas) + np.diag(betas[:-1], 1) + np.diag(betas[:-1], -1)
            theta, S = np.linalg.eigh(T)
            residual = beta * abs(S[-1, -1])
            if done or residual <= 1e-7 * max(theta[-1], 1.0):
                return float(theta[-1] + residual)
        q_prev, q = q, w / beta
    warnings.warn("the quadrature norm estimate has not converged, so the pixel preconditioner may lose positivity",
                  RuntimeWarning, stacklevel=2)
    return float(theta[-1] + residual)


def _parse_beam(beam, lmax, name):
    if beam is None:
        b = np.ones(lmax + 1, dtype=np.float64)
        b[:2] = 0.0
        return b
    b = np.asarray(beam, dtype=np.float64)
    if b.ndim != 1 or len(b) < lmax + 1:
        raise ValueError(f"{name} must be a 1D array of length >= lmax_dat + 1 = {lmax + 1}")
    if not np.all(np.isfinite(b[:lmax + 1])):
        raise ValueError(f"{name} must be finite")
    if np.any(b[:lmax + 1] < 0) or not np.any(b[:lmax + 1]):
        raise ValueError(f"{name} must be non-negative and not zero at every l <= lmax_dat")
    return np.ascontiguousarray(b[:lmax + 1], dtype=np.float64)


def _coarse_beam(beam, lc):
    """The beam up to lc for the coarse grid of a preconditioner; negligible rather than zero, which the noise models
    reject, where all of these multipoles are cut."""
    b = beam[:lc + 1]
    return b if np.any(b) else np.full(lc + 1, 1e-30)


def _singular(M):
    """Whether any of the inverse noise matrices M (k, nf, nf) gives no weight to a combination of the fields it uses"""
    d = np.einsum("kii->ki", M)
    s = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
    cor = M * s[:, :, None] * s[:, None, :] + np.where(d > 0, 0.0, 1.0)[:, :, None] * np.eye(M.shape[-1])
    return bool(len(M)) and float(np.linalg.eigvalsh(cor)[:, 0].min()) < 1e-10


class IsotropicNoise:
    """Isotropic harmonic inverse noise Ninv ((lmax_dat + 1, 3, 3), zero outside multipole cuts and unused fields)
    in the layout of `op` (CurvedLensingOp or FlatLensingOp).  A combination of the fields that is not measured (Ninv singular
    between fields that are used) is allowed with the Wiener-filter method "whitened"."""

    is_isotropic = True
    is_uniform = True
    fsky = 1.0

    def __init__(self, op, Ninv, fields="TEB"):
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        self.op = op
        self.fields = fields
        self.lmax_dat = int(op.lmax_dat)
        self.Ninv = np.asarray(Ninv, dtype=np.float64)
        if self.Ninv.ndim != 3 or self.Ninv.shape[1:] != (3, 3) or len(self.Ninv) < self.lmax_dat + 1:
            raise ValueError(f"Ninv has shape {self.Ninv.shape}, expected (lmax_dat + 1 = {self.lmax_dat + 1}, 3, 3)")
        self.Ninv = self.Ninv[:self.lmax_dat + 1]                 # the data cut applies also to responses and preconditioners
        if not np.all(np.isfinite(self.Ninv)):
            raise ValueError("Ninv must be finite (zero for data that are not used)")
        asym = np.max(np.abs(self.Ninv - self.Ninv.swapaxes(-1, -2)), axis=(1, 2))
        if np.any(asym > 1e-10 * np.max(np.abs(self.Ninv), axis=(1, 2))):
            raise ValueError("Ninv must be symmetric at every multipole")
        ev = np.linalg.eigvalsh(self.Ninv)
        if np.any(ev[:, 0] < -1e-10 * ev[:, 2]):
            raise ValueError("Ninv must be positive semi-definite at every multipole")
        self.Ninv_pm = PerMode(op, self.Ninv, "dat", fields)
        self.N_pm = self.Ninv_pm.pinv()
        self.singular = _singular(self.Ninv_pm.table)
        keep = (np.abs(np.einsum("kii->ki", self.Ninv_pm.table)) > 0).astype(float)
        self._mask = keep.T[:, self.Ninv_pm.idx]

    def prepare_data(self, t=None, e=None, b=None):
        used = FIELDS[self.fields]
        raw = (t, e, b)
        for i in used:
            if raw[i] is None:
                raise ValueError(f"fields={self.fields!r} needs the {'TEB'[i]} data (the order is t, e, b: "
                                 "pass them by name, e.g. e=e, b=b)")
            if not np.all(np.isfinite(raw[i])):
                raise ValueError(f"the {'TEB'[i]} data are not finite")
        maps_ = tuple(raw[i] if i in used else None for i in range(3))
        if np.issubdtype(self.op.ells("dat").dtype, np.integer):
            vals = [truncate_alm(np.asarray(maps_[i]), self.lmax_dat) for i in used]
        else:
            for i in used:
                if np.shape(maps_[i]) != self.op.band_dat.shape:
                    raise ValueError(f"the {'TEB'[i]} data have shape {np.shape(maps_[i])}, expected "
                                     f"{self.op.band_dat.shape} Fourier coefficients")
            vals = [np.where(self.op.band_dat, maps_[i], 0) for i in used]
            # A real Fourier array is valid for a cosine-only map. An arbitrary
            # real pixel map generally lacks the even symmetry of that spectrum.
            for a in vals:
                if np.isrealobj(a):
                    neg = (-np.arange(a.shape[0])) % a.shape[0]
                    tolerance = 1e-10 * np.max(np.abs(a))
                    if np.max(np.abs(a - a[np.ix_(neg, neg)])) > tolerance:
                        raise ValueError("real-valued Fourier coefficients must be even under wavevector reversal")
        return np.stack([np.asarray(v, complex) for v in vals])

    def apply_Ninv(self, x):
        return self.Ninv_pm(x)

    def data_to_harm(self, d):
        return self.Ninv_pm(d)

    def signal_to_data(self, x_dat):
        return x_dat

    def residual_xbar(self, d, Dx):
        return self.Ninv_pm(d - Dx), None

    def data_quad(self, d, xbar, r_ninv_r=None, u=None):
        return 0.5 * sum(self.op.dot(a, b) for a, b in zip(d, xbar))

    def mean_Ninv_spec(self, mode="full"):
        return self.Ninv

    def simulate_noise(self, rng):
        rng = np.random.default_rng(rng)
        idx = FIELDS[self.fields]
        if np.issubdtype(self.op.ells("dat").dtype, np.integer):
            ld = self.lmax_dat
            N = np.zeros((ld + 1, 3, 3))
            N[np.ix_(np.arange(ld + 1), idx, idx)] = self.N_pm.table
            raw = gaussian_alm(N, ld, rng=rng)
            return np.stack([raw[i] for i in idx])
        from .meanfield import _draw_white_flat
        return self.N_pm.sqrt()(_draw_white_flat(self.op, len(idx), rng))


class CurvedPixelNoise:
    """Pixel-space inverse noise, mask and beam on a curved-sky ducc0 ring geometry (HEALPix RING, Gauss-Legendre
    or a custom ring geometry).

    Data maps are 1D real pixel arrays of length npix: T and/or (Q, U) in CMB temperature units, with the HEALPix
    (COSMO) sign of U: negate U of maps in the IAU convention.  wpix: solid angle of each pixel (not a window
    function), or one value for equal-area pixels.  The beams must include the pixel window function of maps made by
    averaging in pixels (e.g. healpy.pixwin).
    ninv_T: (npix,) inverse variance per pixel (zero in masked pixels);
    ninv_P: (npix,) for isotropic Q/U pixel noise, or (ninv_Q, ninv_U), or (ninv_QQ, ninv_QU, ninv_UU);
    beam_T, beam_P: 1D multipole transfer arrays of length >= lmax_dat + 1 (default 1 on l >= 2, 0 on l < 2), of any
    shape: for 1/f noise, sqrt(N_white / N_l) times the beam, with maps filtered by sqrt(N_white / N_l) (docs/iterative.md).  Keep them
    zero at l < 2, where the CMB spectra vanish: otherwise the fast solver of "dual_fcg" at a lensed phi is not used."""

    is_isotropic = False
    sky = "full"
    spin_phase = None                                         # (factor of Q + i U to the axes of angles(), for PatchPixelNoise)

    def __getstate__(self):
        """Drop ephemeral caches and weak references so noise models can be pickled."""
        drop = ("_cap_shared", "_observed", "_disjoint_caps_cache", "_quad_norm_cache")
        return {k: v for k, v in self.__dict__.items() if k not in drop}

    def __init__(self, geom, lmax_dat, ninv_T=None, ninv_P=None, beam_T=None, beam_P=None, fields="TEB",
                 wpix=None, nthreads=None, nside=None):
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        self.fields = fields
        self.lmax_dat = int(lmax_dat)
        self.nthreads = nthreads or config.NTHREADS
        self.nside = None if nside is None else int(nside)
        self.geom = dict(
            theta=np.ascontiguousarray(geom["theta"], dtype=np.float64),
            phi0=np.ascontiguousarray(geom["phi0"], dtype=np.float64),
            nphi=np.ascontiguousarray(geom["nphi"], dtype=np.uint64),
            ringstart=np.ascontiguousarray(geom["ringstart"], dtype=np.uint64),
        )
        self.npix = int(np.sum(self.geom["nphi"]))
        th = np.sort(self.geom["theta"])
        sin_th, nphi = np.sin(self.geom["theta"]), self.geom["nphi"].astype(float)      # (a ring at theta needs 2 lmax sin(theta) + 1)
        smax = float(sin_th.max()) if len(sin_th) else 0.0
        if nside is None and ((smax > 1e-12 and np.max(nphi[sin_th > 0.99 * smax]) < 2 * self.lmax_dat * smax + 1)
                              or (len(th) > 1 and np.median(np.diff(th)) > 1.05 * np.pi / (self.lmax_dat + 0.5))):
            warnings.warn(f"the pixels are too coarse for lmax_dat = {self.lmax_dat} (2 lmax + 1 pixels per ring and rings "
                          "pi / lmax apart are needed): the Wiener filter converges slowly or not at all",
                          RuntimeWarning, stacklevel=2)
        self._set_noise(ninv_T, ninv_P, beam_T, beam_P, wpix)
        self.is_uniform = self._even_depth and self._exact_quadrature()

    def _set_noise(self, ninv_T, ninv_P, beam_T, beam_P, wpix):
        fields = self.fields
        if wpix is None:
            raise ValueError("wpix (the solid angle of each pixel, or one value for equal-area pixels) is needed for a "
                             "custom geometry")
        elif np.ndim(wpix) == 0:
            self.wpix = np.broadcast_to(np.float64(wpix), (self.npix,))      # (no memory; read-only)
        else:
            self.wpix = np.ascontiguousarray(wpix, dtype=np.float64)
            if self.wpix.shape != (self.npix,):
                raise ValueError(f"wpix has shape {self.wpix.shape}, expected ({self.npix},)")
        if not np.all(np.isfinite(self.wpix)) or np.any(self.wpix <= 0):
            raise ValueError("wpix must be positive")
        if self.wpix.sum() > 4 * np.pi * (1 + 1e-6):
            raise ValueError(f"the solid angles wpix add up to {self.wpix.sum():.4g}, more than the 4 pi of the sphere")
        self._lidx = _alm_l(self.lmax_dat)
        self.ninv_T = _validate_ninv_T(ninv_T, (self.npix,)) if "T" in fields else None
        self.ninv_P = _parse_ninv_P(ninv_P, (self.npix,)) if "E" in fields else None
        _check_some_data(self.ninv_T, self.ninv_P)
        self.beam_T = _parse_beam(beam_T, self.lmax_dat, "beam_T") if "T" in fields else np.zeros(self.lmax_dat + 1)
        self.beam_P = _parse_beam(beam_P, self.lmax_dat, "beam_P") if "E" in fields else np.zeros(self.lmax_dat + 1)
        self._bT = self.beam_T[self._lidx]
        self._bP = self.beam_P[self._lidx]
        self.fsky, self._even_depth = self._sky_stats()

    def _synth(self, alm, spin, nthreads, geom=None):
        """Maps of coefficients to lmax_dat, on the rings geom (default all)"""
        return ring_synthesis(alm, spin, self.lmax_dat, geom or self.geom, nthreads=nthreads)

    def _adjoint(self, maps, spin, nthreads, geom=None, mtop=None):
        return ring_adjoint(maps, spin, self.lmax_dat, geom or self.geom, nthreads=nthreads, mtop=mtop)

    def angles(self):
        """Colatitude and longitude of the pixels"""
        return _pixel_angles(self.geom)

    def observed(self):
        """Mask of the pixels with a non-zero weight"""
        obs = np.zeros(self.npix, bool)
        for a in ([self.ninv_T] if self.ninv_T is not None else []) + ([self.ninv_P[0], self.ninv_P[2]] if self.ninv_P else []):
            obs |= a > 0
        return obs

    def at_pole(self, centre=None):
        """This noise model for the patch turned to the north pole (PatchPixelNoise, for MAPLensing(cap=True)).  The data
        remain the maps on the present pixels.  centre: (longitude, latitude) in radians, default that of the smallest circle around
        the observed pixels."""
        noise, sel = self.observed_rings()
        P = noise.ninv_P
        new = PatchPixelNoise(*noise.angles(), self.lmax_dat, noise.ninv_T,
                              P if P is None or P[1] is not None else P[0] if P[0] is P[2] else (P[0], P[2]),
                              self.beam_T if "T" in self.fields else None, self.beam_P if "E" in self.fields else None,
                              self.fields, noise.wpix, self.nthreads, centre)
        new.npix_map = self.npix
        new.rings = noise.geom, noise.wpix, new.sel
        if sel is not None:
            new.sel = new.sel + sel.start if isinstance(sel, slice) else sel[new.sel]
        return new

    @classmethod
    def healpix(cls, nside, lmax_dat, ninv_T=None, ninv_P=None, beam_T=None, beam_P=None, fields="TEB",
                nthreads=None):
        """HEALPix RING geometry of resolution `nside` (using ducc0.healpix.Healpix_Base)."""
        hb = ducc0.healpix.Healpix_Base(int(nside), "RING")
        npix = hb.npix()
        return cls(hb.sht_info(), lmax_dat, ninv_T=ninv_T, ninv_P=ninv_P, beam_T=beam_T, beam_P=beam_P,
                   fields=fields, wpix=4.0 * np.pi / npix, nthreads=nthreads, nside=int(nside))

    @classmethod
    def gl(cls, band, lmax_dat, ninv_T=None, ninv_P=None, beam_T=None, beam_P=None, fields="TEB", nthreads=None):
        """Gauss-Legendre geometry integrating products to `band` exactly (maps.GLGrid)."""
        grid = GLGrid(int(band), int(lmax_dat), nthreads=nthreads)
        return cls(grid.geom, lmax_dat, ninv_T=ninv_T, ninv_P=ninv_P, beam_T=beam_T, beam_P=beam_P,
                   fields=fields, wpix=grid.wpix, nthreads=nthreads)

    def _exact_quadrature(self, tol=1e-8):
        """Whether the pixel weights integrate products of two fields of the data band exactly, P^T W P = 1 (tested
        on a random field): true for a Gauss-Legendre grid of band >= 2 lmax_dat, not for HEALPix.  Only then is
        an unmasked constant depth an isotropic noise (is_uniform), for which the harmonic preconditioners are
        exact; on HEALPix the quadrature error of a uniform depth needs the pixel-noise preconditioners."""
        rng = np.random.default_rng(20261220)
        nf = len(FIELDS[self.fields])
        x = rng.standard_normal((nf, self._lidx.size)) + 1j * rng.standard_normal((nf, self._lidx.size))
        x[:, :self.lmax_dat + 1] = x[:, :self.lmax_dat + 1].real
        if "E" in self.fields:
            x[-2:, self._lidx < 2] = 0.0
        y = self.unbeamed_adj(tuple(m * self.wpix for m in self.unbeamed_synth(x)))
        return bool(np.max(np.abs(y - x)) <= tol * np.max(np.abs(x)))

    def _sky_stats(self):
        fskys = []
        uniform = True
        if self.ninv_T is not None:
            dens = self.ninv_T / self.wpix
            nz = _observed(self.ninv_T)
            if np.any(nz):
                w_full = float(np.sum(self.ninv_T)) / (4.0 * np.pi)
                w_obs = float(np.sum(self.ninv_T[nz])) / float(np.sum(self.wpix[nz]))
                fskys.append(w_full / w_obs)
                if not np.all(nz) or (np.max(dens) - np.min(dens)) > 1e-10 * np.max(dens):
                    uniform = False
            else:
                fskys.append(0.0)
                uniform = False
        if self.ninv_P is not None:
            qq, qu, uu = self.ninv_P
            tr = 0.5 * (qq + uu)
            dens = tr / self.wpix
            nz = _observed(tr)
            if np.any(nz):
                w_full = float(np.sum(tr)) / (4.0 * np.pi)
                w_obs = float(np.sum(tr[nz])) / float(np.sum(self.wpix[nz]))
                fskys.append(w_full / w_obs)
                if (qu is not None and np.any(qu != 0)) or np.any(qq != uu) or not np.all(nz) or (np.max(dens) - np.min(dens)) > 1e-10 * np.max(dens):
                    uniform = False
            else:
                fskys.append(0.0)
                uniform = False
        return float(np.mean(fskys)) if fskys else 0.0, uniform

    def prepare_data(self, t=None, q=None, u=None):
        """Validate and pack real pixel maps into a tuple of active components: (T,), (Q, U) or (T, Q, U)."""
        out = []
        if "T" in self.fields:
            if t is None:
                raise ValueError(f"fields={self.fields!r} needs the T pixel map")
            ta = np.ascontiguousarray(t, dtype=np.float64)
            if ta.shape != (self.npix,):
                raise ValueError(f"T map must have shape ({self.npix},), got {ta.shape}")
            if not np.all(np.isfinite(ta)):
                raise ValueError("T map must be finite (set pixels of zero weight to 0)")
            out.append(ta)
        if "E" in self.fields:
            if q is None or u is None:
                raise ValueError(f"fields={self.fields!r} needs Q and U pixel maps")
            qa = np.ascontiguousarray(q, dtype=np.float64)
            ua = np.ascontiguousarray(u, dtype=np.float64)
            if qa.shape != (self.npix,) or ua.shape != (self.npix,):
                raise ValueError(f"Q and U maps must have shape ({self.npix},), got {qa.shape} and {ua.shape}")
            if not (np.all(np.isfinite(qa)) and np.all(np.isfinite(ua))):
                raise ValueError("Q and U maps must be finite (set pixels of zero weight to 0)")
            out.extend([qa, ua])
        return tuple(out)

    def signal_to_data(self, x_dat, nthreads=None):
        """P B x_dat: stacked harmonic coefficients (to lmax_dat, and to that order m or a smaller one) -> tuple of real
        pixel maps."""
        n = x_dat[0].shape[-1]
        nt = self.nthreads if nthreads is None else int(nthreads)
        out = []
        k = 0
        if "T" in self.fields:
            t_alm = np.ascontiguousarray(self._bT[:n] * x_dat[k], dtype=np.complex128)[None]
            out.append(self._synth(t_alm, 0, nt)[0])
            k += 1
        if "E" in self.fields:
            eb = np.ascontiguousarray(np.stack([self._bP[:n] * x_dat[k], self._bP[:n] * x_dat[k + 1]]), dtype=np.complex128)
            qu = self._synth(eb, 2, nt)
            out.extend([qu[0], qu[1]])
        return tuple(out)

    def adj_beam(self, pix, nthreads=None, mtop=None):
        """B^T P^T pix: tuple of real pixel maps -> stacked harmonic coefficients (exact adjoint of signal_to_data), to order
        m = mtop (default lmax_dat)."""
        nt = self.nthreads if nthreads is None else int(nthreads)
        parts = []
        k = 0
        if "T" in self.fields:
            t = self._adjoint(np.ascontiguousarray(pix[k], dtype=np.float64)[None], 0, nt, mtop=mtop)[0]
            parts.append(self._bT[:len(t)] * t)
            k += 1
        if "E" in self.fields:
            qu = np.ascontiguousarray(np.stack([pix[k], pix[k + 1]]), dtype=np.float64)
            eb = self._adjoint(qu, 2, nt, mtop=mtop)
            parts.extend([self._bP[:eb.shape[1]] * eb[0], self._bP[:eb.shape[1]] * eb[1]])
        return np.stack(parts)

    def apply_ninv_pix(self, pix):
        """N_pix^-1 pix on a tuple of pixel maps."""
        out = []
        k = 0
        if "T" in self.fields:
            out.append(self.ninv_T * pix[k])
            k += 1
        if "E" in self.fields:
            out.extend(_apply_ninv_P(self.ninv_P, pix[k], pix[k + 1]))
        return tuple(out)

    def _ensure_sqrt_cache(self):
        if hasattr(self, "_w_sqrt_T"):
            return
        wp = self.wpix
        if self.ninv_T is not None:
            self._w_sqrt_T = np.sqrt(self.ninv_T)
            wT_max = float(np.max(self.ninv_T / wp))
            self._wmax_T = wT_max
        else:
            self._w_sqrt_T = None
            self._wmax_T = 0.0
        if self.ninv_P is not None:
            self._w_sqrt_P = _sqrt_ninv_P(self.ninv_P)
            qq, qu, uu = self.ninv_P
            if qu is None:
                wP_max = float(max(np.max(qq / wp), np.max(uu / wp)))
            else:
                tr = (qq + uu) / wp
                rad = np.hypot((qq - uu) / wp, 2.0 * qu / wp)
                wP_max = float(np.max(0.5 * (tr + rad)))
            self._wmax_P = wP_max
        else:
            self._w_sqrt_P = None
            self._wmax_P = 0.0

    def release_sqrt_cache(self):
        """Free the maps of the square root of the weight (recomputed when next needed)."""
        for k in ("_w_sqrt_T", "_w_sqrt_P"):
            self.__dict__.pop(k, None)

    def apply_ninv_sqrt_pix(self, pix):
        """Symmetric PSD pixel-wise square root W = N_pix^-1/2 applied to a tuple of pixel maps."""
        self._ensure_sqrt_cache()
        out = []
        k = 0
        if "T" in self.fields:
            out.append(self._w_sqrt_T * pix[k])
            k += 1
        if "E" in self.fields:
            out.extend(_apply_ninv_P(self._w_sqrt_P, pix[k], pix[k + 1]))
        return tuple(out)

    def apply_dual_alpha_pix(self, pix):
        """Normalized pixel weight W / sqrt(w_max) = alpha * sqrt(wpix) (||alpha|| <= 1) for dual Woodbury."""
        out = self.apply_ninv_sqrt_pix(pix)
        wmax = ([self._wmax_T] if "T" in self.fields else []) + ([self._wmax_P] * 2 if "E" in self.fields else [])
        for x, w in zip(out, wmax):
            x *= 1 / np.sqrt(w) if w > 0 else 0.0
        return out

    def dual_quad_norm(self, ramp=None):
        """Upper estimate of ||sqrt(wpix) P R^1/2||^2, at least one (P the unbeamed synthesis to
        lmax_dat, R an optional per-l taper). The dual Woodbury preconditioners divide by this
        factor for positivity. At lmax_dat = 2 nside the excess over one for temperature on HEALPix
        is about 9% at nside 4 and 4% at nside 32. Use a direct bound on fully sampled Gauss-Legendre
        rings, otherwise a cached estimate from 40 to 160 Lanczos steps per spin."""
        key = None if ramp is None else hash(np.asarray(ramp, float).tobytes())
        cache = self.__dict__.setdefault("_quad_norm_cache", {})
        if key in cache:
            return cache[key]
        ld, nt = self.lmax_dat, self.nthreads
        # With enough longitudes, GL weights integrate the squared synthesis exactly. The
        # maximum ratio of actual to GL areas then bounds the Gram norm for either spin.
        g = self.geom
        nr = len(g["theta"]) if g is not None else 0
        if nr > ld and np.all(g["nphi"] > 2 * ld) and np.array_equal(g["theta"], ducc0.misc.GL_thetas(nr)):
            start = g["ringstart"].astype(int)
            order = np.argsort(start)
            peak = np.maximum.reduceat(self.wpix, start[order])
            area = ducc0.misc.GL_weights(nr, 1) / g["nphi"]
            lam = float(np.max(peak / area[order]))
            if ramp is not None:
                lam *= float(np.max(ramp[:ld + 1]))
            cache[key] = max(1.0, lam)
            return cache[key]
        sw = np.sqrt(self.wpix)
        r_alm = None if ramp is None else np.asarray(ramp, float)[:ld + 1][self._lidx]
        lam = 0.0
        spins = ([0] if "T" in self.fields else []) + ([2] if "E" in self.fields else [])
        for spin in spins:
            ncomp = 1 if spin == 0 else 2

            def apply(v, spin=spin, ncomp=ncomp):
                m = (v.reshape(ncomp, -1) * sw).astype(np.float64)
                alm = self._adjoint(m, spin, nt)
                if r_alm is not None:
                    alm = alm * r_alm
                out = self._synth(alm, spin, nt)
                return (out * sw).ravel()

            lam = max(lam, _lanczos_max(apply, ncomp * self.npix))
        # exact quadratures give lam = 1 to rounding; otherwise add a small margin over the Lanczos estimate
        lam = 1.0 if lam <= 1.0 + 1e-10 else lam * (1.0 + 1e-6)
        cache[key] = lam
        return lam

    def max_Ninv_spec(self, lmax=None):
        """Peak-depth isotropic harmonic Ninv ((lmax + 1, 3, 3)) using w_max and (extrapolated) beams."""
        self._ensure_sqrt_cache()
        lu = self.lmax_dat if lmax is None else int(lmax)
        Ninv = np.zeros((lu + 1, 3, 3))
        if self.ninv_T is not None:
            bT = _extrapolate_beam(self.beam_T, lu)
            Ninv[:, 0, 0] = bT ** 2 * self._wmax_T
        if self.ninv_P is not None:
            bP = _extrapolate_beam(self.beam_P, lu)
            Ninv[:, 1, 1] = Ninv[:, 2, 2] = bP ** 2 * self._wmax_P
        return Ninv

    def unbeamed_synth(self, x_dat):
        """Unbeamed synthesis P x_dat (harmonic dat space -> tuple of real pixel maps)."""
        out = []
        k = 0
        if "T" in self.fields:
            a = np.ascontiguousarray(x_dat[k], dtype=np.complex128)[None]
            m = self._synth(a, 0, self.nthreads)[0]
            out.append(np.asarray(m, dtype=np.float64))
            k += 1
        if "E" in self.fields:
            eb = np.ascontiguousarray(np.stack([x_dat[k], x_dat[k + 1]]), dtype=np.complex128)
            qu = self._synth(eb, 2, self.nthreads)
            out.extend([np.asarray(qu[0], dtype=np.float64), np.asarray(qu[1], dtype=np.float64)])
        return tuple(out)

    def unbeamed_adj(self, pix):
        """Unbeamed adjoint P^T pix (tuple of real pixel maps -> stacked harmonic coefficients)."""
        parts = []
        k = 0
        if "T" in self.fields:
            t = self._adjoint(np.ascontiguousarray(pix[k], dtype=np.float64)[None], 0, self.nthreads)[0]
            parts.append(np.asarray(t, dtype=np.complex128))
            k += 1
        if "E" in self.fields:
            qu = np.ascontiguousarray(np.stack([pix[k], pix[k + 1]]), dtype=np.float64)
            eb = self._adjoint(qu, 2, self.nthreads)
            parts.extend([np.asarray(eb[0], dtype=np.complex128), np.asarray(eb[1], dtype=np.complex128)])
        return np.stack(parts)

    def pix_dot(self, a, b):
        """Euclidean pixel inner product sum_p a_p b_p over active pixel maps."""
        return float(sum(rdot(x, y) for x, y in zip(a, b)))

    def observed_rings(self):
        """(noise, sel): this noise model on the rings with observed pixels alone (cached), and the index of their pixels
        in the maps (None if this is all rings)"""
        if "_observed" not in self.__dict__:
            g = self.geom
            obs = self.observed()
            rs, nphi = g["ringstart"].astype(int), g["nphi"].astype(int)
            k = np.flatnonzero([obs[s:s + n].any() for s, n in zip(rs, nphi)])
            if len(k) == len(rs):
                self._observed = self, None
                return self._observed
            sel = np.concatenate([np.arange(rs[r], rs[r] + nphi[r]) for r in k])
            if sel[-1] - sel[0] == len(sel) - 1 and np.all(np.diff(sel) == 1):
                sel = slice(sel[0], sel[-1] + 1)
            new = copy.copy(self)
            for a in [a for a in new.__dict__ if a.startswith(("_obs", "_w_sqrt", "_quad", "_flat", "_cap"))]:
                del new.__dict__[a]
            new.geom = dict(theta=g["theta"][k], phi0=g["phi0"][k], nphi=g["nphi"][k],
                            ringstart=np.r_[0, np.cumsum(nphi[k])[:-1]].astype(np.uint64))
            new.nside, new.npix, new.wpix = None, int(nphi[k].sum()), np.ascontiguousarray(self.wpix[sel])
            if self.ninv_T is not None:
                new.ninv_T = np.ascontiguousarray(self.ninv_T[sel])
            if self.ninv_P is not None:
                new.ninv_P = _map_P(self.ninv_P, lambda x: np.ascontiguousarray(x[sel]))
            self._observed = new, sel
        return self._observed

    def _ensure_obs_rings(self):
        """Lazily build compact sub-geometries omitting completely masked (all-zero) rings for exact
        zero-overhead skipping inside apply_Ninv, data_to_harm and residual_xbar."""
        if hasattr(self, "_obs_rings_ready"):
            return
        geom = self.geom
        nphi = geom["nphi"].astype(int)
        rs = geom["ringstart"].astype(int)
        nring = len(nphi)

        def build_sub(nz_mask):
            keep = np.array([bool(np.any(nz_mask[rs[r]:rs[r] + nphi[r]])) for r in range(nring)], dtype=bool)
            n_keep = int(np.sum(keep))
            if n_keep == nring:
                return geom, None
            if n_keep == 0:
                return None, np.zeros(0, dtype=np.intp)
            obs_nphi = np.ascontiguousarray(geom["nphi"][keep], dtype=np.uint64)
            obs_rs = np.zeros(n_keep, dtype=np.uint64)
            obs_rs[1:] = np.cumsum(obs_nphi[:-1])
            sub_geom = dict(
                theta=np.ascontiguousarray(geom["theta"][keep], dtype=np.float64),
                phi0=np.ascontiguousarray(geom["phi0"][keep], dtype=np.float64),
                nphi=obs_nphi,
                ringstart=obs_rs,
            )
            k = np.flatnonzero(keep)
            if np.all(rs[k[1:]] == rs[k[:-1]] + nphi[k[:-1]]):              # adjacent rings: views instead of copies
                return sub_geom, slice(rs[k[0]], rs[k[-1]] + nphi[k[-1]])
            return sub_geom, np.concatenate([np.arange(rs[r], rs[r] + nphi[r], dtype=np.intp) for r in k])

        if "T" in self.fields:
            gT, idxT = build_sub(self.ninv_T > 0)
            self._obs_geom_T = gT
            self._obs_pix_T = idxT
            self._obs_ninv_T = (None if gT is None else
                                (self.ninv_T if idxT is None else np.ascontiguousarray(self.ninv_T[idxT], np.float64)))
        if "E" in self.fields:
            qq, qu, uu = self.ninv_P
            gP, idxP = build_sub((qq > 0) | (uu > 0))
            self._obs_geom_P = gP
            self._obs_pix_P = idxP
            if gP is None:
                self._obs_ninv_P = None
            elif idxP is None:
                self._obs_ninv_P = self.ninv_P
            else:
                self._obs_ninv_P = _map_P(self.ninv_P, lambda x: np.ascontiguousarray(x[idxP], np.float64))
        self._obs_rings_ready = True

    def _ensure_obs_P32(self):
        if hasattr(self, "_obs_ninv_P32"):
            return
        self._ensure_obs_rings()
        self._bP32 = np.ascontiguousarray(self._bP, dtype=np.float32)
        if self._obs_ninv_P is None:
            self._obs_ninv_P32 = None
        else:
            self._obs_ninv_P32 = _map_P(self._obs_ninv_P, lambda x: np.ascontiguousarray(x, dtype=np.float32))

    def apply_Ninv(self, x, single_prec_P=False, nthreads=None):
        """B^T P^T N_pix^-1 P B x on stacked harmonic coefficients (to lmax_dat), skipping completely masked rings."""
        self._ensure_obs_rings()
        nt = self.nthreads if nthreads is None else int(nthreads)
        parts = []
        k = 0
        if "T" in self.fields:
            if self._obs_geom_T is None:
                parts.append(np.zeros_like(x[k], dtype=np.complex128))
            else:
                t_alm = np.ascontiguousarray(self._bT * x[k], dtype=np.complex128)[None]
                m = self._synth(t_alm, 0, nt, self._obs_geom_T)
                m[0] *= self._obs_ninv_T
                t_out = self._adjoint(m, 0, nt, self._obs_geom_T)[0]
                parts.append(self._bT * t_out)
            k += 1
        if "E" in self.fields:
            if self._obs_geom_P is None:
                z = np.zeros_like(x[k], dtype=np.complex128)
                parts.extend([z, z.copy()])
            elif single_prec_P:
                self._ensure_obs_P32()
                eb = np.empty((2, len(self._bP32)), dtype=np.complex64)
                eb[0] = self._bP32 * x[k]
                eb[1] = self._bP32 * x[k + 1]
                qu = self._synth(eb, 2, nt, self._obs_geom_P)
                qq, qu_m, uu = self._obs_ninv_P32
                if qu_m is None:
                    qu[0] *= qq
                    qu[1] *= uu
                else:
                    q0, u0 = qu[0].copy(), qu[1].copy()
                    qu[0] = qq * q0 + qu_m * u0
                    qu[1] = qu_m * q0 + uu * u0
                eb_o = self._adjoint(qu, 2, nt, self._obs_geom_P)
                parts.extend([(self._bP32 * eb_o[0]).astype(np.complex128),
                              (self._bP32 * eb_o[1]).astype(np.complex128)])
            else:
                eb = np.ascontiguousarray(np.stack([self._bP * x[k], self._bP * x[k + 1]]), dtype=np.complex128)
                qu = self._synth(eb, 2, nt, self._obs_geom_P)
                qq, qu_m, uu = self._obs_ninv_P
                if qu_m is None:
                    qu[0] *= qq
                    qu[1] *= uu
                else:
                    q0, u0 = qu[0].copy(), qu[1].copy()
                    qu[0] = qq * q0 + qu_m * u0
                    qu[1] = qu_m * q0 + uu * u0
                eb_o = self._adjoint(qu, 2, nt, self._obs_geom_P)
                parts.extend([self._bP * eb_o[0], self._bP * eb_o[1]])
        return np.stack(parts)

    def data_to_harm(self, d, nthreads=None):
        """B^T P^T N_pix^-1 d, skipping completely masked rings."""
        self._ensure_obs_rings()
        nt = self.nthreads if nthreads is None else int(nthreads)
        parts = []
        k = 0
        if "T" in self.fields:
            if self._obs_geom_T is None:
                parts.append(np.zeros(len(self._bT), dtype=np.complex128))
            else:
                dk = d[k] if self._obs_pix_T is None else d[k][self._obs_pix_T]
                m = np.ascontiguousarray(self._obs_ninv_T * dk, dtype=np.float64)[None]
                t_out = self._adjoint(m, 0, nt, self._obs_geom_T)[0]
                parts.append(self._bT * t_out)
            k += 1
        if "E" in self.fields:
            if self._obs_geom_P is None:
                z = np.zeros(len(self._bP), dtype=np.complex128)
                parts.extend([z, z.copy()])
            else:
                q_k = d[k] if self._obs_pix_P is None else d[k][self._obs_pix_P]
                u_k = d[k + 1] if self._obs_pix_P is None else d[k + 1][self._obs_pix_P]
                nq, nu = _apply_ninv_P(self._obs_ninv_P, q_k, u_k)
                qu = np.ascontiguousarray(np.stack([nq, nu]), dtype=np.float64)
                eb_o = self._adjoint(qu, 2, nt, self._obs_geom_P)
                parts.extend([self._bP * eb_o[0], self._bP * eb_o[1]])
        return np.stack(parts)

    def residual_xbar(self, d, Dx, nthreads=None):
        """(Xbar, r^T N_pix^-1 r) from pixel data d and lensed signal Dx = D(phi) X_WF (harmonic dat space)."""
        self._ensure_obs_rings()
        nt = self.nthreads if nthreads is None else int(nthreads)
        parts = []
        r_ninv_r = 0.0
        k = 0
        if "T" in self.fields:
            if self._obs_geom_T is None:
                parts.append(np.zeros(len(self._bT), dtype=np.complex128))
            else:
                t_alm = np.ascontiguousarray(self._bT * Dx[k], dtype=np.complex128)[None]
                sig_t = self._synth(t_alm, 0, nt, self._obs_geom_T)[0]
                dk = d[k] if self._obs_pix_T is None else d[k][self._obs_pix_T]
                res_t = dk - sig_t
                nres_t = self._obs_ninv_T * res_t
                r_ninv_r += rdot(res_t, nres_t)
                t_out = self._adjoint(np.ascontiguousarray(nres_t, np.float64)[None], 0, nt, self._obs_geom_T)[0]
                parts.append(self._bT * t_out)
            k += 1
        if "E" in self.fields:
            if self._obs_geom_P is None:
                z = np.zeros(len(self._bP), dtype=np.complex128)
                parts.extend([z, z.copy()])
            else:
                eb = np.ascontiguousarray(np.stack([self._bP * Dx[k], self._bP * Dx[k + 1]]), dtype=np.complex128)
                sig_qu = self._synth(eb, 2, nt, self._obs_geom_P)
                q_k = d[k] if self._obs_pix_P is None else d[k][self._obs_pix_P]
                u_k = d[k + 1] if self._obs_pix_P is None else d[k + 1][self._obs_pix_P]
                res_q = q_k - sig_qu[0]
                res_u = u_k - sig_qu[1]
                nq, nu = _apply_ninv_P(self._obs_ninv_P, res_q, res_u)
                r_ninv_r += rdot(res_q, nq) + rdot(res_u, nu)
                eb_o = self._adjoint(np.ascontiguousarray(np.stack([nq, nu]), np.float64), 2, nt, self._obs_geom_P)
                parts.extend([self._bP * eb_o[0], self._bP * eb_o[1]])
        return np.stack(parts), r_ninv_r

    def data_quad(self, d, xbar, r_ninv_r=None, u=None, op=None):
        """(1/2) d^T Cov^-1 d = (1/2) (r^T N_pix^-1 r + ||u||^2) when r_ninv_r and whitened u are given
        (non-negative, cancellation-free, second-order accurate in CG error)."""
        if r_ninv_r is not None and u is not None and op is not None:
            return 0.5 * (float(r_ninv_r) + sum(op.dot(a, a) for a in u))
        if r_ninv_r is not None:
            return 0.5 * float(r_ninv_r)
        raise ValueError("CurvedPixelNoise.data_quad needs r_ninv_r from residual_xbar")

    def mean_Ninv_spec(self, mode="full"):
        """Effective isotropic harmonic Ninv ((lmax_dat + 1, 3, 3)): mode='full' averages over 4 pi (exact m-averaged
        harmonic diagonal), mode='obs' averages over observed pixels (ninv > 0)."""
        if mode not in ("full", "obs"):
            raise ValueError("mode must be 'full' or 'obs'")
        ld = self.lmax_dat
        Ninv = np.zeros((ld + 1, 3, 3))
        if self.ninv_T is not None:
            if mode == "full":
                w = float(np.sum(self.ninv_T)) / (4.0 * np.pi)
            else:
                nz = _observed(self.ninv_T)
                w = float(np.sum(self.ninv_T[nz])) / float(np.sum(self.wpix[nz])) if np.any(nz) else 0.0
            Ninv[:, 0, 0] = self.beam_T ** 2 * w
        if self.ninv_P is not None:
            tr = 0.5 * (self.ninv_P[0] + self.ninv_P[2])
            if mode == "full":
                w = float(np.sum(tr)) / (4.0 * np.pi)
            else:
                nz = _observed(tr)
                w = float(np.sum(tr[nz])) / float(np.sum(self.wpix[nz])) if np.any(nz) else 0.0
            Ninv[:, 1, 1] = Ninv[:, 2, 2] = self.beam_P ** 2 * w
        return Ninv

    def simulate_noise(self, rng):
        """Gaussian pixel noise realization (zero in masked pixels) in the layout of prepare_data."""
        rng = np.random.default_rng(rng)
        out = []
        if self.ninv_T is not None:
            out.append(_sim_noise_1d(self.ninv_T, rng))
        if self.ninv_P is not None:
            out.extend(_sim_noise_P(self.ninv_P, rng))
        return tuple(out)

    def degrade(self, lc, min_nside=4):
        """Coarsen the pixel inverse-noise maps onto a coarse HEALPix grid resolving l <= lc (preserving total
        inverse variance by summing pixels into coarse cells, hence strictly non-negative)."""
        lc = int(lc)
        nside_c = max(4, int(min_nside))
        while nside_c * 2 < lc:
            nside_c *= 2
        if self.nside is not None and nside_c > self.nside:
            nside_c = self.nside
        pow2 = lambda k: k & (k - 1) == 0
        if self.nside is not None and nside_c < self.nside and pow2(self.nside) and pow2(nside_c):  # NESTED sums
            hb_old = ducc0.healpix.Healpix_Base(self.nside, "RING")
            hb_new = ducc0.healpix.Healpix_Base(nside_c, "RING")
            ratio = (self.nside // nside_c) ** 2
            n2r_old = hb_old.nest2ring(np.arange(hb_old.npix()))
            n2r_new = hb_new.nest2ring(np.arange(hb_new.npix()))

            def deg(a):
                nest = a[n2r_old].reshape(-1, ratio).sum(axis=1)
                out = np.empty_like(nest)
                out[n2r_new] = nest
                return out
        else:
            hb_new = ducc0.healpix.Healpix_Base(nside_c, "RING")
            npix_c = hb_new.npix()
            pix_c = hb_new.ang2pix(np.column_stack(_pixel_angles(self.geom)))

            def deg(a):
                return np.bincount(pix_c, weights=a, minlength=npix_c)

        nT = None if self.ninv_T is None else deg(self.ninv_T)
        nP = None if self.ninv_P is None else _map_P(self.ninv_P, deg)
        bT = _coarse_beam(self.beam_T, lc) if "T" in self.fields else None
        bP = _coarse_beam(self.beam_P, lc) if "E" in self.fields else None
        return CurvedPixelNoise.healpix(nside_c, lc, ninv_T=nT, ninv_P=nP, beam_T=bT, beam_P=bP,
                                        fields=self.fields, nthreads=self.nthreads)


def enclosing_circle(theta, phi, n=30):
    """(longitude, latitude, radius) of the smallest circle on the sphere around points: exact (active-set search) for points in a
    hemisphere, otherwise approximate"""
    theta = np.asarray(theta, float).ravel()
    phi = np.asarray(phi, float).ravel()
    if len(theta) == 0 or len(theta) != len(phi):
        raise ValueError("enclosing_circle needs non-empty theta and phi of the same length")
    v = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    if v.shape[1] == 1:
        c = v[:, 0]
        return float(np.arctan2(c[1], c[0])), float(np.arcsin(np.clip(c[2], -1.0, 1.0))), 0.0
    # Approximate diameter from two farthest-point sweeps
    a = int(np.argmin(v[:, 0] @ v))
    b = int(np.argmin(v[:, a] @ v))
    s = v[:, a] + v[:, b]
    if np.linalg.norm(s) < 1e-12:
        return 0.0, np.pi / 2, float(np.max(theta))
    c = s / np.linalg.norm(s)
    active = [a, b] if a != b else [a]

    def solve_small(S):
        k = S.shape[1]
        best_c, best_d = None, -2.0
        for i in range(k):
            for j in range(i + 1, k):
                m = S[:, i] + S[:, j]
                nm = np.linalg.norm(m)
                if nm < 1e-12:
                    continue
                cand = m / nm
                d = float((cand @ S).min())
                if d > best_d:
                    best_d, best_c = d, cand
        for i in range(k):
            for j in range(i + 1, k):
                for h in range(j + 1, k):
                    nrm = np.cross(S[:, j] - S[:, i], S[:, h] - S[:, i])
                    nn = np.linalg.norm(nrm)
                    if nn < 1e-14:
                        continue
                    cand = nrm / nn
                    if cand @ S[:, i] < 0:
                        cand = -cand
                    d = float((cand @ S).min())
                    if d > best_d:
                        best_d, best_c = d, cand
        if best_c is None:
            best_c = S[:, 0]
            best_d = float((best_c @ S).min())
        return best_c, best_d

    for _ in range(int(n)):
        dots = c @ v
        far = int(np.argmin(dots))
        d_all = float(dots[far])
        d_act = float((c @ v[:, active]).min())
        if d_all >= d_act - 1e-10:
            break
        if far not in active:
            active.append(far)
        c_new, d_new = solve_small(v[:, active])
        if d_new <= 0.0:
            cm = v.mean(1)
            if np.linalg.norm(cm) < 1e-3:
                return 0.0, np.pi / 2, float(np.max(theta))
            c = cm / np.linalg.norm(cm)                       # (not in a hemisphere: steps towards the farthest point, keeping the best)
            best = -2.0, c
            for i in range(300):
                k = int(np.argmin(c @ v))
                best = max(best, (float(c @ v[:, k]), c), key=lambda x: x[0])
                c = c + (v[:, k] - c) / (i + 2)
                c = c / max(np.linalg.norm(c), 1e-12)
            c = best[1]
            break
        dS = c_new @ v[:, active]
        active = [idx for idx, val in zip(active, dS) if val <= d_new + 1e-7]
        c = c_new
    r = float(np.arccos(np.clip((c @ v).min(), -1.0, 1.0)))
    return float(np.arctan2(c[1], c[0])), float(np.arcsin(np.clip(c[2], -1.0, 1.0))), r


class PatchPixelNoise(CurvedPixelNoise):
    """Pixel noise model of a small patch anywhere on the sky, for MAPLensing(cap=True).  The harmonic coefficients are those of the sky
    rotated to take the centre of the patch to the north pole; the maps stay on their own pixels, at any positions theta, phi
    (n,), and with Q and U for the meridians there (HEALPix sign of U).  No map is interpolated or rotated: the transforms are
    those at arbitrary points of a cap (maps.CapTransform).

    The other arguments are those of CurvedPixelNoise, with maps of length n; only the observed pixels are kept.  Data are maps of
    length n, or of the observed pixels alone (as simulate returns them).  centre: longitude and latitude (radians) to take to the
    pole, by default the centre of the smallest circle around the observed pixels.  to_sky(alm) turns a reconstruction back.

    CurvedPixelNoise.at_pole() makes this from a noise model on the sphere."""

    rings = None             # the rings (geometry, solid angles) that the pixels are from, and their indices there

    def __init__(self, theta, phi, lmax_dat, ninv_T=None, ninv_P=None, beam_T=None, beam_P=None, fields="TEB", wpix=None,
                 nthreads=None, centre=None):
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        self.fields, self.lmax_dat, self.nthreads = fields, int(lmax_dat), nthreads or config.NTHREADS
        theta, phi = np.asarray(theta, float), np.asarray(phi, float)
        if theta.ndim != 1 or phi.ndim != 1 or len(theta) != len(phi):
            raise ValueError(f"theta and phi must be 1D arrays of the same length, got {theta.shape} and {phi.shape}")
        if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(phi))) or np.any((theta < 0) | (theta > np.pi)):
            raise ValueError("theta must be finite in [0, pi] and phi must be finite")
        n = self.npix_map = len(theta)
        if ninv_P is not None and "E" in fields:
            ninv_P = _parse_ninv_P(ninv_P, (n,))
        ninv_T = _validate_ninv_T(ninv_T, (n,)) if "T" in fields else None
        use = np.zeros(n, bool)
        for a in (ninv_T, *((ninv_P[0], ninv_P[2]) if ninv_P is not None and "E" in fields else ())):
            if a is not None:
                use |= a > 0
        self.sel = sel = np.flatnonzero(use)
        self.npix, self.nside, self.geom, self.is_uniform = len(sel), None, None, False
        if "E" in fields and ninv_P is not None:
            q, x, u = ninv_P
            ninv_P = q[sel] if x is None and q is u else (q[sel], u[sel]) if x is None else (q[sel], x[sel], u[sel])
        self._set_noise(None if ninv_T is None else ninv_T[sel], ninv_P, beam_T, beam_P,
                        wpix if wpix is None or np.ndim(wpix) == 0 else np.asarray(wpix)[sel])
        theta, phi = theta[sel], phi[sel]
        if centre is None:
            lon, lat = enclosing_circle(theta, phi)[:2]
        else:
            if len(centre) != 2 or not np.all(np.isfinite(centre)):
                raise ValueError("centre must be a finite (lon, lat) pair in radians")
            lon, lat = centre
        self.centre = float(lon), float(lat)
        # the position in the rotated frame, and the angle between its meridian and the image of the original one
        st, ct, dp = np.sin(theta), np.cos(theta), phi - lon
        s, c = np.sin(lat), np.cos(lat)
        x, y, z = s * st * np.cos(dp) - c * ct, st * np.sin(dp), c * st * np.cos(dp) + s * ct
        ex, ey, ez = s * ct * np.cos(dp) + c * st, ct * np.sin(dp), c * ct * np.cos(dp) - s * st        # d/dtheta
        r = np.hypot(x, y)
        self._loc = np.stack([np.arctan2(r, z), np.arctan2(y, x) % (2 * np.pi)], 1)
        cp, sp = np.cos(self._loc[:, 1]), np.sin(self._loc[:, 1])
        self.spin_phase = np.exp(2j * np.arctan2(ey * cp - ex * sp, z * (ex * cp + ey * sp) - r * ez))
        self._transform = CapTransform(self.lmax_dat, self._loc, 1e-8, nthreads=self.nthreads)

    def angles(self):
        return self._loc[:, 0], self._loc[:, 1]

    def sky_angles(self, theta, phi):
        """The colatitude and longitude on the sky of points in the frame of the patch"""
        x, y, z = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
        lon, lat = self.centre
        s, c = np.sin(lat), np.cos(lat)
        u, w = s * x + c * z, s * z - c * x
        return np.arctan2(np.hypot(u, y), w), lon + np.arctan2(y, u)

    def to_sky(self, alm):
        """Packed coefficients of a scalar field (phi, kappa), or of E or B, turned from the frame of the patch to that of the sky"""
        return rotate_alm(alm, *self.centre, inverse=True, nthreads=self.nthreads)

    def to_patch(self, alm):
        """The inverse of to_sky"""
        return rotate_alm(alm, *self.centre, nthreads=self.nthreads)

    def _synth(self, alm, spin, nthreads, geom=None):
        alm = np.asarray(alm)
        if not np.iscomplexobj(alm):
            alm = alm.astype(np.complex128)
        m = self._transform.synthesis(pad_m(alm, self.lmax_dat, self._transform.mmax), spin, nthreads=nthreads)
        if spin:
            ph = self.spin_phase.astype(np.complex64) if m.dtype == np.float32 else self.spin_phase
            p = (m[0] + 1j * m[1]) * np.conj(ph)
            m[0], m[1] = p.real, p.imag
        return m

    def _adjoint(self, maps, spin, nthreads, geom=None, mtop=None):
        maps = np.asarray(maps)
        if maps.dtype not in (np.float32, np.float64):
            maps = maps.astype(np.float64)
        if spin:
            ph = self.spin_phase.astype(np.complex64) if maps.dtype == np.float32 else self.spin_phase
            p = (maps[0] + 1j * maps[1]) * ph
            maps = np.stack([p.real, p.imag])
        return self._transform.adjoint(maps, spin, mtop=mtop, nthreads=nthreads)

    def _ensure_obs_rings(self):
        self._obs_geom_T = self._obs_geom_P = "all"
        self._obs_pix_T = self._obs_pix_P = None
        self._obs_ninv_T, self._obs_ninv_P = self.ninv_T, self.ninv_P

    def observed_rings(self):
        return self, None

    def at_pole(self, centre=None):
        raise NotImplementedError("this patch is at the pole already")

    def degrade(self, lc, min_nside=4):
        raise NotImplementedError("PatchPixelNoise is for MAPLensing(cap=True) with the preconditioner 'cap'")

    def prepare_data(self, t=None, q=None, u=None):
        """As CurvedPixelNoise.prepare_data, for maps on all original pixels or on the observed ones"""
        return super().prepare_data(*(a if a is None or np.shape(a) != (self.npix_map,) else np.asarray(a)[self.sel] for a in (t, q, u)))


class FlatPixelNoise:
    """Pixel-space inverse noise, mask and beam on an (n, n) periodic flat box of side `box` radians.

    Data maps are real (n, n) pixel arrays: T and/or (Q, U) in CMB temperature units, with
    T = box^-2 sum_l T(l) exp(i l.x) and Q + iU = -box^-2 sum_l (E + iB)(l) exp(2 i phi_l) exp(i l.x) (phi_l the angle of
    l from the first array axis), the sign of Hu & Okamoto (2002), of the spin-2 components of flatsky.maps and of the
    flat limit of the HEALPix convention used by CurvedPixelNoise.  For a small patch of a HEALPix map this means the
    HEALPix Q and U unchanged, with the first array axis pointing east and the second north; Q and U referred to the
    array axes themselves (Q > 0 along the first axis) have the opposite sign (which flips TE and TB, not EB), and
    arrays ordered (north, east) must be transposed.  The window function of square pixels is not a function of |l|:
    include its azimuthal average in the beams if the maps are averages in pixels, and keep lmax_dat well below the
    Nyquist frequency.  ninv_T: (n, n) inverse variance per pixel (zero in
    masked pixels); ninv_P: (n, n),
    (ninv_Q, ninv_U) or (ninv_QQ, ninv_QU, ninv_UU); beam_T, beam_P: 1D multipole transfer arrays (length >=
    lmax_dat + 1; default 1 on l >= 2)."""

    is_isotropic = False
    sky = "flat"

    def __getstate__(self):
        """Without the preconditioners that Wiener filters keep here (wiener._get_flat_strip)."""
        return {k: v for k, v in self.__dict__.items() if k != "_flat_strip_shared"}

    def __init__(self, n, box, lmax_dat, ninv_T=None, ninv_P=None, beam_T=None, beam_P=None, fields="TEB",
                 shift=0.5, nthreads=None):
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        self.n = int(n)
        self.box = float(box)
        self.lmax_dat = int(np.floor(lmax_dat))
        self.fields = fields
        self.shift = float(shift)
        self.nthreads = nthreads or config.NTHREADS
        self.dx2 = (self.box / self.n) ** 2
        if self.lmax_dat > np.pi * self.n / self.box:
            warnings.warn(f"lmax_dat = {self.lmax_dat} is beyond the Nyquist frequency {np.pi * self.n / self.box:.0f} of "
                          f"the {self.n} x {self.n} grid (box is in radians)", stacklevel=2)
        shape = (self.n, self.n)
        self.ninv_T = _validate_ninv_T(ninv_T, shape) if "T" in fields else None
        self.ninv_P = _parse_ninv_P(ninv_P, shape) if "E" in fields else None
        _check_some_data(self.ninv_T, self.ninv_P)
        self.beam_T = _parse_beam(beam_T, self.lmax_dat, "beam_T") if "T" in fields else np.zeros(self.lmax_dat + 1)
        self.beam_P = _parse_beam(beam_P, self.lmax_dat, "beam_P") if "E" in fields else np.zeros(self.lmax_dat + 1)
        k = 2.0 * np.pi * np.fft.fftfreq(self.n, 1.0 / self.n) / self.box
        lx, ly = np.meshgrid(k, k, indexing="ij")
        r = np.hypot(lx, ly)
        self.e2 = -np.where(r > 0, ((lx + 1j * ly) / np.where(r > 0, r, 1.0)) ** 2, 1.0)   # Q + iU = -(E + iB) e^{2i phi_l}
        t = r - self.shift
        nyq = np.zeros(shape, bool)
        if self.n % 2 == 0:
            nyq[self.n // 2, :] = nyq[:, self.n // 2] = True
        self.band_dat = (t < float(lmax_dat) + 0.5) & ~nyq
        self._bT = np.where(self.band_dat, _fm._interp(self.beam_T, t, band=True), 0.0)
        self._bP = np.where(self.band_dat, _fm._interp(self.beam_P, t, band=True), 0.0)
        self.band = Band(self.band_dat, self.nthreads)
        self.fsky, self.is_uniform = self._sky_stats()

    def _sky_stats(self):
        fskys = []
        uniform = True
        if self.ninv_T is not None:
            nz = _observed(self.ninv_T)
            if np.any(nz):
                w_full = float(np.sum(self.ninv_T)) / self.box ** 2
                w_obs = float(np.sum(self.ninv_T[nz])) / (self.dx2 * float(np.sum(nz)))
                fskys.append(w_full / w_obs)
                if not np.all(nz) or (np.max(self.ninv_T) - np.min(self.ninv_T)) > 1e-10 * np.max(self.ninv_T):
                    uniform = False
            else:
                fskys.append(0.0)
                uniform = False
        if self.ninv_P is not None:
            qq, qu, uu = self.ninv_P
            tr = 0.5 * (qq + uu)
            nz = _observed(tr)
            if np.any(nz):
                w_full = float(np.sum(tr)) / self.box ** 2
                w_obs = float(np.sum(tr[nz])) / (self.dx2 * float(np.sum(nz)))
                fskys.append(w_full / w_obs)
                if (qu is not None and np.any(qu != 0)) or np.any(qq != uu) or not np.all(nz) or (np.max(tr) - np.min(tr)) > 1e-10 * np.max(tr):
                    uniform = False
            else:
                fskys.append(0.0)
                uniform = False
        return float(np.mean(fskys)) if fskys else 0.0, uniform

    def prepare_data(self, t=None, q=None, u=None):
        shape = (self.n, self.n)
        out = []
        if "T" in self.fields:
            if t is None:
                raise ValueError(f"fields={self.fields!r} needs the T pixel map")
            ta = np.ascontiguousarray(t, dtype=np.float64)
            if ta.shape != shape:
                raise ValueError(f"T map must have shape {shape}, got {ta.shape}")
            if not np.all(np.isfinite(ta)):
                raise ValueError("T map must be finite (set pixels of zero weight to 0)")
            out.append(ta)
        if "E" in self.fields:
            if q is None or u is None:
                raise ValueError(f"fields={self.fields!r} needs Q and U pixel maps")
            qa = np.ascontiguousarray(q, dtype=np.float64)
            ua = np.ascontiguousarray(u, dtype=np.float64)
            if qa.shape != shape or ua.shape != shape:
                raise ValueError(f"Q and U maps must have shape {shape}, got {qa.shape} and {ua.shape}")
            if not (np.all(np.isfinite(qa)) and np.all(np.isfinite(ua))):
                raise ValueError("Q and U maps must be finite (set pixels of zero weight to 0)")
            out.extend([qa, ua])
        return tuple(out)

    def _synth(self, x, wT, wP, nthreads):
        out, f = [], 1 / self.box ** 2
        if "T" in self.fields:
            out.append(self.band.real(self.n, x[0], w=wT, factor=f, nthreads=nthreads))
        if "E" in self.fields:
            m = self.band.real_pol(self.n, x[-2], x[-1], self.e2, w=wP, factor=f, nthreads=nthreads)
            out.extend([m.real, m.imag])
        return tuple(out)

    def _adj_synth(self, pix, wT, wP, nthreads):
        parts = []
        if "T" in self.fields:
            parts.append(self.band.fourier(pix[0], w=wT, nthreads=nthreads)[None])
        if "E" in self.fields:
            parts.append(self.band.fourier_pol(pix[-2] + 1j * pix[-1], self.e2, w=wP, nthreads=nthreads))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def signal_to_data(self, x_dat, nthreads=None):
        """P B x_dat: stacked (n, n) Fourier coefficients -> tuple of real (n, n) pixel maps."""
        return self._synth(x_dat, self._bT, self._bP, nthreads)

    def adj_beam(self, pix, nthreads=None):
        """B^T P^T pix: tuple of real (n, n) pixel maps -> stacked (n, n) Fourier coefficients."""
        return self._adj_synth(pix, self._bT, self._bP, nthreads)

    def apply_ninv_pix(self, pix):
        out = []
        k = 0
        if "T" in self.fields:
            out.append(self.ninv_T * pix[k])
            k += 1
        if "E" in self.fields:
            out.extend(_apply_ninv_P(self.ninv_P, pix[k], pix[k + 1]))
        return tuple(out)

    def _ensure_sqrt_cache(self):
        if hasattr(self, "_w_sqrt_T"):
            return
        dx2 = self.dx2
        if self.ninv_T is not None:
            self._w_sqrt_T = np.sqrt(self.ninv_T)
            wT_max = float(np.max(self.ninv_T)) / dx2
            self._wmax_T = wT_max
        else:
            self._w_sqrt_T = None
            self._wmax_T = 0.0
        if self.ninv_P is not None:
            self._w_sqrt_P = _sqrt_ninv_P(self.ninv_P)
            qq, qu, uu = self.ninv_P
            if qu is None:
                wP_max = float(max(np.max(qq), np.max(uu))) / dx2
            else:
                tr = (qq + uu) / dx2
                rad = np.hypot((qq - uu) / dx2, 2.0 * qu / dx2)
                wP_max = float(np.max(0.5 * (tr + rad)))
            self._wmax_P = wP_max
        else:
            self._w_sqrt_P = None
            self._wmax_P = 0.0

    def apply_ninv_sqrt_pix(self, pix):
        """Symmetric PSD pixel-wise square root W = N_pix^-1/2 applied to a tuple of (n, n) pixel maps."""
        self._ensure_sqrt_cache()
        out = []
        k = 0
        if "T" in self.fields:
            out.append(self._w_sqrt_T * pix[k])
            k += 1
        if "E" in self.fields:
            out.extend(_apply_ninv_P(self._w_sqrt_P, pix[k], pix[k + 1]))
        return tuple(out)

    def apply_dual_alpha_pix(self, pix):
        """Normalized pixel weight W / sqrt(w_max) = alpha * dx (||alpha|| <= 1) for dual Woodbury."""
        out = self.apply_ninv_sqrt_pix(pix)
        wmax = ([self._wmax_T] if "T" in self.fields else []) + ([self._wmax_P] * 2 if "E" in self.fields else [])
        for x, w in zip(out, wmax):
            x *= 1 / np.sqrt(w) if w > 0 else 0.0
        return out

    def dual_quad_norm(self, ramp=None):
        """||dx P||^2 for the dual Woodbury preconditioners: 1 on the periodic box (exact FFT quadrature)."""
        return 1.0

    def max_Ninv_spec(self, lmax=None):
        """Peak-depth isotropic harmonic Ninv ((lmax + 1, 3, 3)) using w_max and (extrapolated) beams."""
        self._ensure_sqrt_cache()
        lu = self.lmax_dat if lmax is None else int(lmax)
        Ninv = np.zeros((lu + 1, 3, 3))
        if self.ninv_T is not None:
            bT = _extrapolate_beam(self.beam_T, lu)
            Ninv[:, 0, 0] = bT ** 2 * self._wmax_T
        if self.ninv_P is not None:
            bP = _extrapolate_beam(self.beam_P, lu)
            Ninv[:, 1, 1] = Ninv[:, 2, 2] = bP ** 2 * self._wmax_P
        return Ninv

    def unbeamed_synth(self, x_dat):
        """Unbeamed synthesis P x_dat (harmonic dat space -> tuple of real (n, n) pixel maps)."""
        return self._synth(x_dat, None, None, None)

    def unbeamed_adj(self, pix):
        """Unbeamed adjoint P^T pix (tuple of real (n, n) pixel maps -> stacked (n, n) Fourier coefficients)."""
        return self._adj_synth(pix, None, None, None)

    def pix_dot(self, a, b):
        """Euclidean pixel inner product sum_p a_p b_p over active pixel maps."""
        return float(sum(rdot(x, y) for x, y in zip(a, b)))

    def apply_Ninv(self, x, nthreads=None):
        return self.adj_beam(self.apply_ninv_pix(self.signal_to_data(x, nthreads)), nthreads)

    def data_to_harm(self, d, nthreads=None):
        return self.adj_beam(self.apply_ninv_pix(d), nthreads)

    def residual_xbar(self, d, Dx, nthreads=None):
        sig = self.signal_to_data(Dx, nthreads)
        res = tuple(a - b for a, b in zip(d, sig))
        nres = self.apply_ninv_pix(res)
        r_ninv_r = float(sum(rdot(a, b) for a, b in zip(res, nres)))
        return self.adj_beam(nres, nthreads), r_ninv_r

    def data_quad(self, d, xbar, r_ninv_r=None, u=None, op=None):
        if r_ninv_r is not None and u is not None and op is not None:
            return 0.5 * (float(r_ninv_r) + sum(op.dot(a, a) for a in u))
        if r_ninv_r is not None:
            return 0.5 * float(r_ninv_r)
        raise ValueError("FlatPixelNoise.data_quad needs r_ninv_r from residual_xbar")

    def mean_Ninv_spec(self, mode="full"):
        if mode not in ("full", "obs"):
            raise ValueError("mode must be 'full' or 'obs'")
        ld = self.lmax_dat
        Ninv = np.zeros((ld + 1, 3, 3))
        if self.ninv_T is not None:
            if mode == "full":
                w = float(np.sum(self.ninv_T)) / self.box ** 2
            else:
                nz = _observed(self.ninv_T)
                w = float(np.sum(self.ninv_T[nz])) / (self.dx2 * float(np.sum(nz))) if np.any(nz) else 0.0
            Ninv[:, 0, 0] = self.beam_T ** 2 * w
        if self.ninv_P is not None:
            tr = 0.5 * (self.ninv_P[0] + self.ninv_P[2])
            if mode == "full":
                w = float(np.sum(tr)) / self.box ** 2
            else:
                nz = _observed(tr)
                w = float(np.sum(tr[nz])) / (self.dx2 * float(np.sum(nz))) if np.any(nz) else 0.0
            Ninv[:, 1, 1] = Ninv[:, 2, 2] = self.beam_P ** 2 * w
        return Ninv

    def simulate_noise(self, rng):
        rng = np.random.default_rng(rng)
        out = []
        if self.ninv_T is not None:
            out.append(_sim_noise_1d(self.ninv_T, rng))
        if self.ninv_P is not None:
            out.extend(_sim_noise_P(self.ninv_P, rng))
        return tuple(out)

    def degrade(self, nc, lc):
        """Block-sum pixel inverse noise onto an (nc, nc) coarse grid (n must be divisible by nc)."""
        nc = int(nc)
        lc = int(lc)
        f = self.n // nc
        if f * nc != self.n:
            raise ValueError(f"cannot block-sum n={self.n} to nc={nc}")

        def deg(a):
            return a.reshape(nc, f, nc, f).sum(axis=(1, 3))

        nT = None if self.ninv_T is None else deg(self.ninv_T)
        nP = None if self.ninv_P is None else _map_P(self.ninv_P, deg)
        bT = _coarse_beam(self.beam_T, lc) if "T" in self.fields else None
        bP = _coarse_beam(self.beam_P, lc) if "E" in self.fields else None
        return FlatPixelNoise(nc, self.box, lc, ninv_T=nT, ninv_P=nP, beam_T=bT, beam_P=bP,
                              fields=self.fields, shift=self.shift, nthreads=self.nthreads)
