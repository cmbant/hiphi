"""
Map-level evaluation of separable quadratic estimators (`estimators.Estimator`) on harmonic coefficients, with ducc0.

Follows only the definitions of the `estimators` module docstring:

  * sky fields (T, E, B) are filtered in harmonic space, Xbar_lm = F_l X_lm (3x3 TEB matrix per l);
  * spin components _0Xbar = Tbar, _{+-2}Xbar = -(Ebar +- i Bbar)  (so _{+-2}Xbar(n) = Qbar +- i Ubar, ducc0/healpy);
  * a leg Leg(s, w) is the map A(n) = sum_a sum_lm w^a_l [_aXbar]_lm sY_lm(n)  (any integer s, complex w allowed);
  * a term Term(A, B, h) contributes h_L d_LM, d_LM = int d^2n conj(SY_LM(n)) A(n) B(n), S = s_A + s_B;
  * xbar_LM = sum over terms (unnormalized estimator).

Coefficient layouts
  * Input fields: real-field coefficients in the ducc0/healpy layout (m >= 0, index m (2 lmax + 1 - m) / 2 + l).
  * Internally, filtering and synthesis stay in the packed m >= 0 real-field split (g, c) with a = g + i c;
    the output is the "full" complex array xbar[L, Lmax + M] over all M = -Lmax..Lmax (zero for |M| > L);
    no real-field symmetry is assumed (xbar of a general estimator with complex weights need not be a real field).

Quadrature: Gauss-Legendre rings with nring = band // 2 + 1 and nphi > band, band = 2 lmax + Lmax, integrate all the
products exactly, so qe_alm is exact up to round-off for band-limited inputs.
"""
import itertools
import threading

import ducc0
import numpy as np

from . import config
from .estimators import _check_fields, _check_psd, _joint_cov, _psd_sqrt, _signed_groups, _sky_maps


def _u64(a):
    return np.ascontiguousarray(a, dtype=np.uint64)


def packed_index(lmax):
    """(l, m) arrays of the ducc0 real-field layout, m >= 0."""
    ls, ms = [], []
    for m in range(lmax + 1):
        ls.append(np.arange(m, lmax + 1))
        ms.append(np.full(lmax + 1 - m, m))
    return np.concatenate(ls), np.concatenate(ms)


def full_from_packed(alm, lmax):
    """Real-field packed coefficients (to m = lmax, or the first ones to a smaller m) -> full array a[l, lmax + m] using
    a_{l,-m} = (-1)^m conj(a_lm)."""
    l, m = (i[:len(alm)] for i in packed_index(lmax))
    out = np.zeros((lmax + 1, 2 * lmax + 1), complex)
    out[l, lmax + m] = alm
    out[l, lmax - m] = (-1.0) ** m * np.conj(alm)
    return out


def alm_lmax(alm):
    """lmax of packed real-field (ducc0/healpy layout) coefficients, from their number (lmax + 1)(lmax + 2) / 2."""
    n = len(alm)
    lmax = round((np.sqrt(8 * n + 1) - 3) / 2)
    if (lmax + 1) * (lmax + 2) // 2 != n:
        raise ValueError(f"{n} coefficients is not a packed real-field layout with mmax = lmax")
    return lmax


def truncate_alm(alm, lmax):
    """Packed real-field coefficients cut to a smaller lmax (e.g. simulated skies to the estimator's lmax)."""
    alm = np.asarray(alm)
    lin = alm_lmax(alm)
    lmax = int(lmax)
    if lmax < 0 or lmax > lin:
        raise ValueError(f"cannot truncate coefficients of lmax = {lin} to lmax = {lmax}")
    out = np.empty((lmax + 1) * (lmax + 2) // 2, dtype=alm.dtype)
    a = b = 0
    for m in range(lmax + 1):
        n = lmax + 1 - m
        out[b:b + n] = alm[a:a + n]
        a += lin + 1 - m
        b += n
    return out


def packed_from_full(a):
    """Full coefficients a[l, lmax + m] of a real field -> packed real-field coefficients (m >= 0).  For a field that
    need not be real use realfield_split."""
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] != 2 * a.shape[0] - 1:
        raise ValueError(f"expected full coefficients of shape (lmax + 1, 2 lmax + 1), not {a.shape}")
    lmax = a.shape[0] - 1
    l, m = packed_index(lmax)
    return a[l, lmax + m]


def alm_power(a, b=None):
    """Cross-power spectrum sum_m a_lm conj(b_lm) / (2l + 1) (real part for real fields) of full coefficients
    a[l, lmax + m] (e.g. xbar of qe_alm) or of packed real-field coefficients; b defaults to a."""
    a = np.asarray(a)
    b = a if b is None else np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"the two coefficient arrays differ in shape, {a.shape} and {b.shape}")
    if a.ndim == 2:
        if a.shape[0] == 0 or a.shape[1] % 2 == 0 or a.shape[1] < 2 * a.shape[0] - 1:
            raise ValueError(f"expected full coefficients a[l, lmax + m] (odd width >= 2 L + 1), not {a.shape}")
        lmax = a.shape[0] - 1
        p = np.sum(a * np.conj(b), axis=1) / (2 * np.arange(lmax + 1) + 1)
        # the imaginary part vanishes for real fields: drop it when it is round-off of the sums at every L
        s = np.sqrt(np.sum(np.abs(a) ** 2, axis=1) * np.sum(np.abs(b) ** 2, axis=1)) / (2 * np.arange(lmax + 1) + 1)
        return p.real if np.all(np.abs(p.imag) <= 1e-10 * s) else p
    if a.ndim != 1:
        raise ValueError(f"expected 1D packed or 2D full coefficients, not shape {a.shape}")
    lmax = alm_lmax(a)
    l, m = packed_index(lmax)
    w = np.where(m == 0, 1.0, 2.0)
    return np.bincount(l, w * np.real(a * np.conj(b)), lmax + 1) / (2 * np.arange(lmax + 1) + 1)


def gaussian_alm(C, lmax=None, rng=None):
    """Gaussian real-field T, E, B packed coefficients (ducc0/healpy layout) with the (lmax + 1, 3, 3) TEB power
    matrices C (e.g. Reconstruction.Ctot for the observed, noisy sky; a non-negative definite matrix per l).
    For the covariances (n, n, lmax + 1, 3, 3) of n data maps (Reconstruction.Ctot of an estimator of two maps), T, E
    and B are tuples of the n maps, as qe_alm takes them."""
    C = np.asarray(C, dtype=float)
    n = len(C) if C.ndim == 5 else 0
    if n:
        C = _joint_cov(C)
    lmax = len(C) - 1 if lmax is None else int(lmax)
    if lmax < 0 or lmax >= len(C):
        raise ValueError(f"lmax = {lmax} out of range for C of length {len(C)}")
    _check_psd(C[:lmax + 1])
    rng = np.random.default_rng(rng)
    sq = _psd_sqrt(C[:lmax + 1])
    l, m = packed_index(lmax)
    nf = sq.shape[-1]
    z = rng.standard_normal((nf, len(l))) + 1j * rng.standard_normal((nf, len(l)))
    z[:, m > 0] /= np.sqrt(2.0)
    z.imag[:, m == 0] = 0
    a = np.zeros_like(z)
    for i, j in zip(*np.nonzero(np.any(sq != 0, axis=0))):
        a[i] += sq[l, i, j] * z[j]
    return tuple(tuple(a[i::3]) for i in range(3)) if n else (a[0], a[1], a[2])


def realfield_split(a, lmax):
    """Full complex coefficients a -> packed real-field coefficients (g, c) with a = g + i c for all m."""
    l, m = packed_index(lmax)
    ap, am = a[l, lmax + m], (-1.0) ** m * np.conj(a[l, lmax - m])
    return 0.5 * (ap + am), -0.5j * (ap - am)


def cap_mmax(lmax, sin_theta):
    """Largest order m of the spherical harmonics to lmax that is not negligible (below round-off) on rings of sin(theta) up
    to sin_theta: they fall off exponentially for m > l sin(theta)."""
    x = lmax * min(float(sin_theta), 1.0)
    return int(min(lmax, np.ceil(x + 8.0 * (x + 1) ** (1 / 3) + 10)))


def cut_m(alm, lmax, mmax):
    """The coefficients with m <= mmax of the packed layout (ordered by m: the first ones)."""
    return alm if mmax >= lmax else alm[..., :nalm(lmax, mmax)]


def nalm(lmax, mmax):
    """Number of packed coefficients with m <= mmax."""
    return (mmax + 1) * (2 * lmax + 2 - mmax) // 2


def pad_m(alm, lmax, mmax=None):
    """Packed coefficients to some order m -> those to mmax (default lmax), with zeros at the missing ones."""
    n = nalm(lmax, lmax if mmax is None else mmax)
    if alm.shape[-1] >= n:
        return alm[..., :n]
    out = np.zeros(alm.shape[:-1] + (n,), alm.dtype)
    out[..., :alm.shape[-1]] = alm
    return out


def ring_synthesis(alm, spin, lmax, geom, nthreads=None, mode="STANDARD", map=None):
    """ducc0.sht.synthesis on the rings of `geom` (theta, nphi, phi0, ringstart) with only the orders m that reach them: the
    same result, faster for rings that are all near the poles.  alm: packed coefficients (1 or 2, n) to m = lmax or to that
    order."""
    m = cap_mmax(lmax, np.sin(geom["theta"]).max()) if len(geom["theta"]) else 0
    return ducc0.sht.synthesis(alm=cut_m(alm, lmax, m), spin=spin, lmax=lmax, mmax=m, mode=mode, map=map,
                               nthreads=nthreads or config.NTHREADS, **geom)


def ring_adjoint(map, spin, lmax, geom, nthreads=None, mode="STANDARD", pad=True, mtop=None):
    """Adjoint of ring_synthesis (ducc0.sht.adjoint_synthesis), padded with zeros to order mtop (default lmax);
    pad=False: without the zeros at larger m."""
    m = cap_mmax(lmax, np.sin(geom["theta"]).max()) if len(geom["theta"]) else 0
    alm = ducc0.sht.adjoint_synthesis(map=map, spin=spin, lmax=lmax, mmax=m, mode=mode, nthreads=nthreads or config.NTHREADS, **geom)
    return pad_m(alm, lmax, mtop) if pad else alm


class GLGrid:
    """Gauss-Legendre geometry exact for integrands of total band limit `band` (and syntheses up to `mmax`).

    thin=True reduces the number of points of each ring towards the poles (as the "thinned" Gauss-Legendre grids of
    libsharp and lenspyx): a ring at colatitude theta keeps band sin(theta) + margin azimuthal modes, the modes above
    that being negligible there (margin = 100 + band / 50 leaves the quadrature of band-filling products exact to
    round-off).  It has about 2/pi of the pixels of the full grid for band >> margin; rings then differ in `nphi`
    (self.nphi is the largest), which every method here and ducc0 handle."""

    def __init__(self, band, mmax=0, nthreads=None, thin=False):
        self.band, self.mmax = int(band), int(mmax)
        self.nring = self.band // 2 + 1
        self._set_rings(ducc0.misc.GL_thetas(self.nring), ducc0.misc.GL_weights(self.nring, 1), thin)
        self.nthreads = nthreads or config.NTHREADS

    def _set_rings(self, th, w, thin):
        """The geometry and the pixel weights for the rings at colatitudes th of Gauss-Legendre weights w (sum 4 pi for a sphere)"""
        top = max(self.band, 2 * self.mmax)
        full = ducc0.fft.good_size(top + 1)
        nphi = np.full(len(th), full)
        if thin:
            need = np.minimum(top, np.ceil(top * np.sin(th) + 100.0 + top / 50.0)).astype(int) + 1
            sizes = {k: min(ducc0.fft.good_size(int(k)), full) for k in np.unique(need)}
            nphi = np.array([sizes[k] for k in need])
        self.thin, self.nphi = bool(thin), int(nphi.max())
        self.geom = dict(theta=th, nphi=_u64(nphi), phi0=np.zeros(len(th)),
                         ringstart=_u64(np.concatenate([[0], np.cumsum(nphi)[:-1]])))
        self.wpix = np.repeat(w / nphi, nphi)

    def mtop(self, lmax):
        """Largest order m of coefficients to lmax that the grid needs (CapGrid: those that reach the cap)"""
        return lmax

    def _alm2map(self, alm, spin, lmax, map):
        ring_synthesis(alm, spin, lmax, self.geom, nthreads=self.nthreads, map=map)

    def _map2alm(self, map, spin, lmax):
        """Adjoint of the synthesis (no pixel weights), to m = mtop(lmax)"""
        return ring_adjoint(map, spin, lmax, self.geom, nthreads=self.nthreads, pad=False)

    def _cmap(self):
        """Complex pixel buffer and its (2, npix) real view of the real and imaginary parts (ducc0 reads and writes
        the two components of a map through the view, without copies)."""
        f = np.empty(self.wpix.shape, complex)
        return f, f.view(float).reshape(-1, 2).T

    def synth_packed(self, g, c, s, lmax):
        """Complex spin-s map f(n) = sum_lm (g_lm + i c_lm) sY_lm(n) from packed real-field coefficients g, c
        (either may be None for zero)."""
        has_g = g is not None and np.any(g)
        has_c = c is not None and np.any(c)
        if not has_g and not has_c:
            return np.zeros(self.wpix.shape, complex)
        f, v = self._cmap()
        if s == 0:
            for a, has, part in ((g, has_g, v[0:1]), (c, has_c, v[1:2])):
                if has:
                    self._alm2map(np.ascontiguousarray(a, complex)[None, :], 0, lmax, part)
                else:
                    part[...] = 0.0
            return f
        k = abs(s)
        if lmax < k:
            return np.zeros(self.wpix.shape, complex)
        g_ = np.zeros_like(c, complex) if not has_g else np.asarray(g, complex)
        c_ = np.zeros_like(g, complex) if not has_c else np.asarray(c, complex)
        if s > 0:   # Q + iU = -sum (G + iC) sY
            self._alm2map(np.stack([-g_, -c_]), k, lmax, v)
            return f
        sg = (-1.0) ** k       # Q - iU = -(-1)^k sum (G - iC) (-k)Y
        self._alm2map(np.stack([-sg * g_, sg * c_]), k, lmax, v)
        return np.conj(f, out=f)

    def synth(self, a, s):
        """Complex spin-s map f(n) = sum_lm a_lm sY_lm(n) from full coefficients a[l, lmax + m]."""
        lmax = a.shape[0] - 1
        g, c = realfield_split(a, lmax)
        return self.synth_packed(g, c, s, lmax)

    def coeffs(self, f, s, lmax):
        """Full spin-s coefficients int d^2n conj(sY_lm(n)) f(n), l <= lmax, of a complex spin-s map f."""
        k = abs(s)
        out = np.zeros((lmax + 1, 2 * lmax + 1), complex)
        if lmax < k:
            return out
        fw = np.multiply(f, self.wpix, dtype=complex)                    # a weighted complex copy, read through views
        v = fw.view(float).reshape(-1, 2).T
        if s == 0:
            for part, fac in ((v[0:1], 1.0), (v[1:2], 1j)):
                if np.any(part):
                    a = self._map2alm(part, 0, lmax)[0]
                    out += fac * full_from_packed(a, lmax)
            return out
        if s < 0:
            np.conj(fw, out=fw)
        G, C = self._map2alm(v, k, lmax)
        G, C = full_from_packed(G, lmax), full_from_packed(C, lmax)
        if s > 0:
            out = -(G + 1j * C)
        else:
            out = -(-1.0) ** k * (G - 1j * C)
        out[:k] = 0
        return out


class CapGrid(GLGrid):
    """The rings of the thinned GLGrid at colatitudes below `radius` (radians), for fields that vanish outside a cap around the
    north pole: a small patch of the sky after a rotation of its centre to the pole (rotate_alm).  The syntheses and analyses use
    the orders m <= mtop(lmax) alone, as the harmonics of larger m vanish there; they are exact otherwise (no flat-sky
    approximation), and cost about the fraction of the sky covered, or somewhat more for small caps.  Use it as `grid` in qe_alm, mc_rdn0
    and the other functions of this module.  Coefficients keep the usual layouts, with zeros for larger m: the coefficients of
    a field with power outside the cap are those of the field cut at the edge.

    taper: width (radians) of the outer part of the cap over which the pixel weights go smoothly to zero.  Without it the
    edge is sharp, which is right for products that vanish before it (e.g. an apodized mask with a margin for the width of the
    filter).  Give radius the radius of the patch plus this margin."""

    def __init__(self, band, radius, mmax=0, nthreads=None, taper=0.0, thin=True):
        self.band, self.mmax = int(band), int(mmax)
        self.radius, self.taper = float(radius), float(taper)
        if not 0 < self.radius <= np.pi:
            raise ValueError(f"radius must be in (0, pi] radians, not {radius}")
        if not 0 <= self.taper <= self.radius:
            raise ValueError("taper must be between 0 and radius")
        nring_full = self.band // 2 + 1
        th_full = ducc0.misc.GL_thetas(nring_full)
        n = int(np.searchsorted(th_full, self.radius, side="right"))
        if n == 0:
            raise ValueError("no rings within the radius")
        th = np.ascontiguousarray(th_full[:n], dtype=float)
        self.nring = n
        self._set_rings(th, ducc0.misc.GL_weights(nring_full, 1)[:n], thin)
        if self.taper:
            x = np.clip((self.radius - th) / self.taper, 0, 1)
            self.wpix *= np.repeat(x - np.sin(2 * np.pi * x) / (2 * np.pi), self.geom["nphi"].astype(int))
        self.nthreads = nthreads or config.NTHREADS

    def mtop(self, lmax):
        return cap_mmax(lmax, np.sin(self.geom["theta"]).max())


class CapTransform:
    """ducc0.sht synthesis_general and its adjoint for points that all lie in a cap around the north pole, by the method of Carron &
    Reinecke (arXiv:2603.17166), with the transforms of ducc0.  The field continued through the pole is periodic after a smooth window takes it to
    zero beyond the last point, on a period 2 theta_max < 2 pi: its values on lmax_eff + 1 rings with theta < theta_max, a fraction of
    about theta_max / pi of those of the sphere, give its Fourier coefficients, and a non-uniform FFT the values at the points.

    loc: (n, 2) array of theta, phi; epsilon: accuracy (relative to the rms of the field), which sets the width of the window.
    backend: "capsht" for the authors' faster C++ code (https://github.com/carronj/capsht), "ducc0" for the version here, None for capsht
    where it is installed."""

    def __init__(self, lmax, loc, epsilon=1e-7, nthreads=None, backend=None):
        if backend not in (None, "capsht", "ducc0"):
            raise ValueError("backend must be None, 'capsht' or 'ducc0'")
        self._capsht = None
        if backend != "ducc0":
            try:
                from capsht import experimental
                self._capsht = experimental if hasattr(experimental, "adjoint_synthesis_general_cap") else None
            except ImportError:
                pass
            if self._capsht is None and backend == "capsht":
                raise ImportError("backend='capsht' needs capsht, from https://github.com/carronj/capsht")
        self.backend = "ducc0" if self._capsht is None else "capsht"
        self.lmax, self.epsilon, self.nthreads = int(lmax), float(epsilon), nthreads or config.NTHREADS
        if self.lmax < 0:
            raise ValueError(f"lmax must be non-negative, not {lmax}")
        if not 0 < self.epsilon < 1:
            raise ValueError(f"epsilon must be in (0, 1), not {epsilon}")
        loc = np.ascontiguousarray(loc, dtype=float)
        if loc.ndim != 2 or loc.shape[1] != 2:
            raise ValueError(f"loc must have shape (n, 2), got {loc.shape}")
        if len(loc) and not np.all(np.isfinite(loc)):
            raise ValueError("loc must be finite")
        self._npts = len(loc)
        top = min(max(float(loc[:, 0].max()), 1e-3), np.pi) if len(loc) else 1e-3
        # window: the integral of a bell exp(b sqrt(1 - x^2)), b = |ln epsilon|, over the optimal width
        b = -np.log(self.epsilon)
        width = np.sqrt(2 * b * top / max(self.lmax, 1))
        self.theta_max = T = top + width
        if T >= np.pi:
            raise ValueError("the points reach too far from the pole: use ducc0.sht.synthesis_general")
        self.mmax = M = cap_mmax(self.lmax, np.sin(min(T, np.pi / 2)))
        if self._capsht is not None:
            self._ckw = dict(lmax=self.lmax, mmax=M, loc=loc, epsilon=self.epsilon,
                             thtcap=top, eps_apo=width / top, nthreads=self.nthreads)
            return
        n = ducc0.fft.good_size(int(np.ceil((self.lmax + 2 * b / width) * T / np.pi)) + 1)
        self.n, th = n, (np.arange(n) + 0.5) * T / n
        u = np.linspace(-1, 1, 40001)
        c = np.cumsum(np.exp(b * (np.sqrt(1 - u ** 2) - 1)))
        self.window = np.interp(2 * np.clip((T - th) / width, 0, 1) - 1, u, (c - c[0]) / (c[-1] - c[0]))
        m = np.arange(M + 1)
        self._kw = dict(lmax=self.lmax, mval=m.astype(np.uint64), mstart=(m * (2 * self.lmax + 1 - m) // 2).astype(np.uint64),
                        theta=th)
        k = np.arange(-n, n)                                  # the samples j < 2 n are at (j + 1/2 - n) theta_max / n
        self._phase = (np.exp(-1j * np.pi * k * (0.5 - n) / n) * (k > -n))[:, None] / (2 * n)
        self._phase_c = np.conj(self._phase)
        self._w = self.window[:, None]
        self._sign = (-1.0) ** m
        self._nu = dict(coord=np.ascontiguousarray(np.column_stack([loc[:, 0] * (np.pi / T), loc[:, 1]]), dtype=float),
                        epsilon=self.epsilon, periodicity=2 * np.pi, fft_order=False)
        self._plan_tls = threading.local()

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_plan_tls"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._capsht is None:
            self._plan_tls = threading.local()

    def _get_plan(self, nu2u, single, nt):
        """Thread-local cached ducc0.nufft.plan (plans hold scratch buffers and are not concurrent-safe)."""
        if not hasattr(ducc0.nufft, "plan"):
            return None
        cache = getattr(self._plan_tls, "plans", None)
        if cache is None:
            cache = self._plan_tls.plans = {}
        key = (nu2u, single, nt)
        plan = cache.get(key)
        if plan is None:
            coord = self._nu["coord"].astype(np.float32) if single else self._nu["coord"]
            plan = ducc0.nufft.plan(nu2u=nu2u, coord=coord, grid_shape=(2 * self.n, 2 * self.mmax + 1),
                                    epsilon=self.epsilon, nthreads=nt, periodicity=2 * np.pi, fft_order=False)
            cache[key] = plan
        return plan

    def synthesis(self, alm, spin, mode="STANDARD", map=None, nthreads=None):
        """Real maps (1 or 2, n) of coefficients (1 or 2, nalm) to m = lmax, as ducc0.sht.synthesis_general"""
        nt = self.nthreads if nthreads is None else int(nthreads)
        alm = np.asarray(alm)
        ncomp = 1 if spin == 0 else 2
        if self._npts == 0:
            rt = np.float32 if alm.dtype == np.complex64 else np.float64
            return np.empty((ncomp, 0), rt) if map is None else map
        if alm.shape[-1] not in nalm(self.lmax, np.arange(self.lmax + 1)):
            raise ValueError(f"alm of length {alm.shape[-1]} is not that for lmax = {self.lmax} and some largest m")
        alm = pad_m(alm, self.lmax, self.mmax)
        if self._capsht is not None:
            kw = self._ckw if nt == self.nthreads else dict(self._ckw, nthreads=nt)
            return self._capsht.synthesis_general_cap(alm=np.ascontiguousarray(alm), spin=spin, mode=mode, map=map, **kw)
        # ducc0 single-precision NUFFT kernels require epsilon >= 1e-6; promote below that
        promote = alm.dtype == np.complex64 and self.epsilon < 1e-6
        if promote:
            alm = alm.astype(np.complex128)
        n, M = self.n, self.mmax
        leg = ducc0.sht.alm2leg(alm=alm, spin=spin, mode=mode, nthreads=nt, **self._kw)
        ct, rt = leg.dtype, leg.real.dtype
        single = ct == np.complex64
        G = np.zeros((2 * n, 2 * M + 1), ct)
        w = self._w.astype(rt) if single else self._w
        ph = self._phase.astype(ct) if single else self._phase
        sg = (self._sign * (-1) ** spin).astype(rt)

        def half(a):                                          # Fourier coefficients in theta, k = -n ... n - 1
            a = a * w
            F = ducc0.fft.c2c(np.concatenate([a[::-1] * sg, a]), axes=(0,), forward=True, nthreads=nt)
            F = np.concatenate([F[n:], F[:n]])
            F *= ph
            return F

        out_dtype = np.float32 if promote else rt
        out = np.empty((leg.shape[0], self._npts), out_dtype) if map is None else map
        plan = self._get_plan(False, single, nt)
        if leg.shape[0] == 1:
            F = half(leg[0])
            F[:, 1:] *= 2
            G[:, M:] = F
            if plan is not None:
                out[0] = plan.u2nu(grid=G, forward=False).real
            else:
                coord = self._nu["coord"].astype(np.float32) if single else self._nu["coord"]
                out[0] = ducc0.nufft.u2nu(grid=G, coord=coord, forward=False, epsilon=self.epsilon,
                                          nthreads=nt, periodicity=2 * np.pi, fft_order=False).real
        else:
            G[:, M:] = half(leg[0] + 1j * leg[1])
            G[1:, M - 1::-1] = np.conj(half(leg[0] - 1j * leg[1]))[:0:-1, 1:]
            if plan is not None:
                p = plan.u2nu(grid=G, forward=False)
            else:
                coord = self._nu["coord"].astype(np.float32) if single else self._nu["coord"]
                p = ducc0.nufft.u2nu(grid=G, coord=coord, forward=False, epsilon=self.epsilon,
                                     nthreads=nt, periodicity=2 * np.pi, fft_order=False)
            out[0], out[1] = p.real, p.imag
        return out

    def adjoint(self, map, spin, mode="STANDARD", mtop=None, nthreads=None):
        """Coefficients (to m = mtop, by default lmax) of the transposed operation, as ducc0.sht.adjoint_synthesis_general"""
        nt = self.nthreads if nthreads is None else int(nthreads)
        map = np.asarray(map)
        if self._npts == 0:
            ncomp = 1 if spin == 0 or mode != "STANDARD" else 2
            cdtype = np.complex64 if map.dtype == np.float32 else np.complex128
            return np.zeros((ncomp, nalm(self.lmax, self.lmax if mtop is None else mtop)), cdtype)
        if self._capsht is not None:
            kw = self._ckw if nt == self.nthreads else dict(self._ckw, nthreads=nt)
            return pad_m(self._capsht.adjoint_synthesis_general_cap(map=np.ascontiguousarray(map), spin=spin, mode=mode, **kw),
                         self.lmax, mtop)
        promote = map.dtype == np.float32 and self.epsilon < 1e-6
        if promote:
            map = map.astype(np.float64)
        n, M = self.n, self.mmax
        p = map[0] + 1j * map[1] if len(map) == 2 else map[0].astype(np.result_type(map.dtype, np.complex64))
        rt = map.dtype
        single = p.dtype == np.complex64
        plan = self._get_plan(True, single, nt)
        if plan is not None:
            G = plan.nu2u(points=p, forward=True)
        else:
            coord = self._nu["coord"].astype(np.float32) if single else self._nu["coord"]
            G = ducc0.nufft.nu2u(points=p, coord=coord, forward=True, out=np.empty((2 * n, 2 * M + 1), p.dtype),
                                 epsilon=self.epsilon, nthreads=nt, periodicity=2 * np.pi, fft_order=False)
        w = self._w.astype(rt) if single else self._w
        sg = (self._sign * (-1) ** spin).astype(rt)
        ph = self._phase_c.astype(p.dtype) if single else self._phase_c

        def rings(F):
            F = F * ph
            a = ducc0.fft.c2c(np.concatenate([F[n:], F[:n]]), axes=(0,), forward=False, nthreads=nt)
            return (a[n:] + a[n - 1::-1] * sg) * w

        a = rings(G[:, M:])
        if len(map) == 2:                                     # the transforms of the real and imaginary parts
            H = np.zeros((2 * n, M + 1), p.dtype)
            H[1:] = np.conj(G[:0:-1, M::-1])
            c = rings(H)
            leg = np.stack([0.5 * (a + c), -0.5j * (a - c)]).astype(p.dtype)
        else:
            leg = a[None]
        alm = ducc0.sht.leg2alm(leg=leg, spin=spin, mode=mode, nthreads=nt, **self._kw)
        if promote:
            alm = alm.astype(np.complex64)
        return pad_m(alm, self.lmax, mtop)


def rotate_alm(alm, lon, lat, inverse=False, nthreads=None):
    """Packed coefficients of a real scalar field, or of E or B, after the rotation that takes the point at longitude lon and latitude
    lat (radians) to the north pole (inverse=True: back, from the pole to that point), for CapGrid."""
    alm = np.asarray(alm, complex)
    lmax, a = alm_lmax(alm), (-float(lon), float(lat) - np.pi / 2, 0.0)
    return ducc0.sht.rotate_alm(np.ascontiguousarray(alm), lmax, *((-a[2], -a[1], -a[0]) if inverse else a),
                                nthreads=nthreads or config.NTHREADS)


def _packed_input(a, lmax, name, lmin=None):
    """Packed coefficients to lmax: None -> zeros, a larger lmax is truncated, and a smaller one zero-padded if it is at least lmin
    (default: lmax)."""
    if a is None:
        return np.zeros((lmax + 1) * (lmax + 2) // 2, complex)
    a = np.asarray(a)
    try:
        lin = alm_lmax(a)
    except ValueError:
        raise ValueError(f"{name}: {len(a)} coefficients is not a packed layout with mmax = lmax") from None
    if lin < (lmax if lmin is None else lmin):
        raise ValueError(f"{name} has lmax = {lin} < the estimator lmax = {lmax if lmin is None else lmin}")
    if lin < lmax:
        out = np.zeros((lmax + 1) * (lmax + 2) // 2, complex)
        for m in range(lin + 1):
            i, j = m * (2 * lin + 1 - m) // 2, m * (2 * lmax + 1 - m) // 2
            out[j + m:j + lin + 1] = a[i + m:i + lin + 1]
        return out
    return truncate_alm(a, lmax) if lin > lmax else a


def _filter_inputs(F, lmax, fields):
    """The packed fields T, E, B (or None) to lmax, each reaching at least the last l at which the filter F uses it"""
    out = []
    for i, (a, n) in enumerate(zip(fields, ("tlm", "elm", "blm"))):
        used = np.flatnonzero(np.any(F[:, :, i] != 0, axis=1))
        out.append(None if a is None else _packed_input(a, lmax, n, lmin=used[-1] if len(used) else 0))
    return out


def spin_components(est, tlm, elm, blm, data=0):
    """Full coefficients {0, 2, -2} of the filtered spin components _aXbar (est.filter(data), TEB basis); fields may be
    None (zero) or have a larger lmax (truncated)."""
    lmax = est.lmax
    F = est.filter(data)[:lmax + 1]
    X = np.stack([full_from_packed(np.zeros(nalm(lmax, lmax), complex) if a is None else a, lmax)
                  for a in _filter_inputs(F, lmax, (tlm, elm, blm))])                         # (3, l, m)
    Xb = np.einsum("lab,blm->alm", F, X)
    return {0: Xb[0], 2: -(Xb[1] + 1j * Xb[2]), -2: -(Xb[1] - 1j * Xb[2])}


def _spin_components_packed(est, tlm, elm, blm, l_idx, data=0):
    """Packed real-field splits {0: (g0, c0), 2: (g2, c2), -2: (gm2, cm2)} of the filtered spin components _aXbar
    without expanding to full (l, m) layout; None entries denote identically zero arrays."""
    lmax = est.lmax
    F = est.filter(data)[:lmax + 1]
    raw = [None if a is None else a[:len(l_idx)] for a in _filter_inputs(F, lmax, (tlm, elm, blm))]
    has_im = np.iscomplexobj(F) and np.any(F.imag)
    Fr = F.real
    Fi = F.imag if has_im else None

    def lincomb(Fm):
        out = [None, None, None]
        for a in range(3):
            acc = None
            for b in range(3):
                if raw[b] is None:
                    continue
                col = Fm[:, a, b]
                if np.any(col):
                    term = col[l_idx] * raw[b]
                    acc = term if acc is None else acc + term
            out[a] = acc
        return out

    Xg = lincomb(Fr)
    Xc = lincomb(Fi) if has_im else [None, None, None]

    def sub(a, b, sa=1.0, sb=1.0):
        if a is None and b is None:
            return None
        if a is None:
            return sb * b
        if b is None:
            return sa * a
        return sa * a + sb * b

    return {
        0: (Xg[0], Xc[0]),
        2: (sub(Xg[1], Xc[2], -1.0, 1.0), sub(Xc[1], Xg[2], -1.0, -1.0)),
        -2: (sub(Xg[1], Xc[2], -1.0, -1.0), sub(Xc[1], Xg[2], -1.0, 1.0)),
    }


_STRUCTURAL_CONJ = True    # recognize conjugate groups of terms from their legs (False: only by comparing the maps)


def _conj_match(a, b, tol=1e-13):
    """Return sigma in (+1, -1) if b == sigma * conj(a) to tolerance, else 0."""
    # Quick reject on a small slice before scanning the full map
    n = min(len(a), 32)
    sc0 = max(float(np.max(np.abs(a[:n]))), float(np.max(np.abs(b[:n]))))
    if sc0 > 0:
        ac0 = np.conj(a[:n])
        if np.max(np.abs(b[:n] - ac0)) > tol * sc0 and np.max(np.abs(b[:n] + ac0)) > tol * sc0:
            return 0
    sc = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if sc == 0.0:
        return 1
    ac = np.conj(a)
    if np.max(np.abs(b - ac)) <= tol * sc:
        return 1
    if np.max(np.abs(b + ac)) <= tol * sc:
        return -1
    return 0


def _conj_partners(groups, leg_conj):
    """The groups of terms whose product map is sigma = +-1 times the complex conjugate of that of an earlier group, leg by leg.
    groups: {key: (terms, signs)}, with key[0] the spin; leg_conj(key2, leg2, key1, leg1): sigma for the maps of two legs, or 0.
    Returns {key: (key of the earlier group, sigma)}, and the set of these earlier groups."""
    def match(k2, k1):
        (terms2, signs2), (terms1, signs1) = groups[k2], groups[k1]
        if len(terms2) != len(terms1):
            return 0
        sig, used = 0, set()
        for t2, s2 in zip(terms2, signs2):
            for j, t1 in enumerate(terms1):
                sg = 0 if j in used else s2 * signs1[j] * leg_conj(k2, t2.A, k1, t1.A) * leg_conj(k2, t2.B, k1, t1.B)
                if sg and sig in (0, sg):
                    sig = sg
                    used.add(j)
                    break
            else:
                return 0
        return sig
    partner, keep = {}, set()
    if _STRUCTURAL_CONJ:
        keys = list(groups)
        for i2, k2 in enumerate(keys):
            for k1 in keys[:i2]:
                sig = match(k2, k1) if k1[0] == -k2[0] and k1 not in partner else 0
                if sig:
                    partner[k2] = (k1, sig)
                    keep.add(k1)
                    break
    return partner, keep


def qe_alm(est, tlm, elm, blm, Lmax=None, grid=None, fields2=None, nthreads=None, _legs=None):
    """Unnormalized estimator xbar_LM of `est` (estimators.Estimator, or a Reconstruction) for real sky fields with
    ducc0/healpy-layout coefficients tlm, elm, blm (truncated to est.lmax; they must reach the largest l at which the estimator uses
    the field, and fields that it does not use may be None).  They are the unfiltered fields (the estimator contains the filter), with the beam
    and pixel window divided out, in the units of the spectra (muK), as rec.Ctot describes them.  fields2 = (tlm2, elm2, blm2): the symmetrized estimator of two different skies X, Y (each term
    h [A(X) B(Y) + A(Y) B(X)] / 2, e.g. for realization-dependent N0 or Monte Carlo N1), which reduces to the usual
    one for Y = X.  Pass `grid` (a GLGrid for band 2 lmax + Lmax) to reuse the geometry over many calls (nthreads
    sets the threads of a new one).  For an estimator of several data maps (Leg.data, e.g. a separate map for the gradient
    leg) each of tlm, elm, blm (and of fields2) is a tuple of the arrays of the maps.  `est` may also be a list of estimators with the same lmax and filter (e.g. the
    lensing gradient and curl estimators): the leg maps and the transforms of identical leg products are then
    shared, so the curl comes with the gradient at no extra cost, and a list is returned.

    Returns a complex array xbar[L, Lmax + M], L = 0..Lmax (default: the estimator's, the length of its h_L),
    M = -Lmax..Lmax (zero for |M| > L); divide by the response (Reconstruction.normalize) for the normalized field,
    and alm_power gives power spectra."""
    many = isinstance(est, (list, tuple))
    raw = list(est) if many else [est]
    ests = [getattr(e, "est", e) for e in raw]
    if not ests:
        return []
    lmax = ests[0].lmax
    for e in ests[1:]:
        if e.lmax != lmax or not np.array_equal(e.F, ests[0].F):
            raise ValueError("the estimators must have the same lmax and filter (call qe_alm for each filter)")
    if Lmax is None:
        Lmax = max(r.Lmax if hasattr(r, "est") and hasattr(r, "Lmax")
                   else max((len(np.atleast_1d(t.h)) - 1 for t in e.terms), default=0)
                   for r, e in zip(raw, ests))
    else:
        Lmax = int(Lmax)
    if grid is not None and grid.band < 2 * lmax + Lmax:      # (nphi >= band + 1 by construction)
        raise ValueError(f"grid must be a GLGrid(band >= 2 lmax + Lmax = {2 * lmax + Lmax}), not GLGrid({grid.band}):"
                         " the products would alias")
    nmaps, names = ests[0].nmaps, ("tlm", "elm", "blm")
    if fields2 is not None and len(fields2) != 3:
        raise ValueError("fields2 must be (tlm2, elm2, blm2)")
    skies = [_sky_maps(sky, nmaps, names, raw) for sky in ((tlm, elm, blm), *(() if fields2 is None else (fields2,)))]
    for sky in skies:
        for d in range(nmaps):
            _check_fields(ests, sky[d], names, (d,) * len(ests))
    grid = grid or GLGrid(2 * lmax + Lmax, max(lmax, Lmax), nthreads=nthreads, thin=True)
    l_idx = cut_m(packed_index(lmax)[0], lmax, grid.mtop(lmax))      # (with CapGrid the orders m that reach the cap alone)
    F_real = not (np.iscomplexobj(ests[0].F) and np.any(ests[0].F.imag))
    Xs = {}                           # filtered spin components of each sky and data map, made when a leg map needs them

    def spin_comps(i, d=0):
        if (i, d) not in Xs:
            Xs[i, d] = _spin_components_packed(ests[0], *skies[i][d], l_idx, d)
        return Xs[i, d]

    # leg maps of each sky: (maps by leg, legs by (spin, data map) as (w_dict, map) for exact conjugate-leg reuse).  _legs gives
    # one such store per sky to keep the maps over several calls with the same filter, lmax and grid (mc_rdn0).
    stores = [({}, {}) for _ in skies] if _legs is None else list(_legs)
    if _legs is None:
        for i in range(len(skies)):
            spin_comps(i)

    def leg_key(leg):
        return ((leg.s, leg.data),) + tuple((c, np.asarray(w)[:lmax + 1].tobytes()) for c, w in sorted(leg.w.items()))

    def leg_map(leg, i=0):
        k = leg_key(leg)
        maps_, by_spin = stores[i]
        if k in maps_:
            return maps_[k]
        if not leg.w:
            maps_[k] = np.zeros(grid.wpix.shape, complex)
            return maps_[k]
        # Conjugate-leg reuse (real F): conj(sum w^c [_c Xbar] sY) = sum (-1)^s conj(w^c) [_{-c} Xbar] (-s)Y
        w_clean = {c: np.asarray(w)[:lmax + 1] for c, w in leg.w.items()}
        if F_real and leg.s != 0:
            sg = (-1.0) ** leg.s
            for prev_w, prev_m in by_spin.get((-leg.s, leg.data), ()):
                if len(prev_w) == len(w_clean) and all(-c in prev_w for c in w_clean):
                    if all(np.array_equal(w_clean[c], sg * np.conj(prev_w[-c])) for c in w_clean):
                        maps_[k] = np.conj(prev_m)
                        return maps_[k]
                    if all(np.array_equal(w_clean[c], -sg * np.conj(prev_w[-c])) for c in w_clean):
                        maps_[k] = -np.conj(prev_m)
                        return maps_[k]
        g_acc, c_acc = None, None
        for c, w in w_clean.items():
            xg, xc = spin_comps(i, leg.data)[c]
            if xg is None and xc is None:
                continue
            wr = w.real
            wi = w.imag if (np.iscomplexobj(w) and np.any(w.imag)) else None
            if np.any(wr):
                wrl = wr[l_idx]
                if xg is not None:
                    term = wrl * xg
                    g_acc = term if g_acc is None else g_acc + term
                if xc is not None:
                    term = wrl * xc
                    c_acc = term if c_acc is None else c_acc + term
            if wi is not None:
                wil = wi[l_idx]
                if xc is not None:
                    term = -wil * xc
                    g_acc = term if g_acc is None else g_acc + term
                if xg is not None:
                    term = wil * xg
                    c_acc = term if c_acc is None else c_acc + term
        m = grid.synth_packed(g_acc, c_acc, leg.s, lmax)
        maps_[k] = m
        if F_real:
            by_spin.setdefault((leg.s, leg.data), []).append((w_clean, m))
        return m

    def add_product(acc, t, sign):
        """acc + sign times the product of the leg maps of term t (symmetrized over the two skies), in place when acc exists."""
        if len(skies) == 1:
            p = leg_map(t.A) * leg_map(t.B)
        else:
            p = leg_map(t.A, 0) * leg_map(t.B, 1)
            p += leg_map(t.A, 1) * leg_map(t.B, 0)
            p *= 0.5
        if acc is None:
            return p if sign > 0 else -p
        if sign > 0:
            acc += p
        else:
            acc -= p
        return acc

    # group terms sharing spin and h up to a sign (one analysis per group); groups of different estimators with the same leg
    # products share the analysis
    work = {}
    for ie, e in enumerate(ests):
        for S, h, signs, terms, key in _signed_groups(e.terms, Lmax, lambda t: (leg_key(t.A), leg_key(t.B))):
            work.setdefault(key, [(terms, signs), []])[1].append((ie, np.pad(h, (0, Lmax + 1 - len(h)))))
    # A group whose terms are, leg by leg, sigma times the complex conjugates of the terms of an earlier group (the
    # +-S halves of the lensing estimators) has the conjugate product map: its coefficients follow from the earlier
    # ones, and neither its leg maps nor its products are made.
    conj_cache = {}

    def leg_conj(l2, l1):
        """sigma = +-1 if the map of leg l2 is sigma conj(map of l1) for real sky fields, else 0 (as in leg_map)."""
        k = (id(l2), id(l1))
        if k not in conj_cache:
            sig = 0
            if F_real and l2.data == l1.data and l2.s == -l1.s and len(l2.w) == len(l1.w) and all(-c in l1.w for c in l2.w):
                w1 = {c: np.asarray(w)[:lmax + 1] for c, w in l1.w.items()}
                w2 = {c: np.asarray(w)[:lmax + 1] for c, w in l2.w.items()}
                sg = (-1.0) ** l2.s
                if all(np.array_equal(w2[c], sg * np.conj(w1[-c])) for c in w2):
                    sig = 1
                elif all(np.array_equal(w2[c], -sg * np.conj(w1[-c])) for c in w2):
                    sig = -1
            conj_cache[k] = sig
        return conj_cache[k]

    partner, keep = _conj_partners({k: g for k, (g, _) in work.items()}, lambda k2, l2, k1, l1: leg_conj(l2, l1))
    # Count pending opposite-spin work groups so we only retain product maps that can still be reused (by the
    # numerical comparison of the product maps, for conjugate groups the test above does not recognize)
    rem_spin = {}
    for key in work:
        if key not in partner:
            rem_spin[key[0]] = rem_spin.get(key[0], 0) + 1
    # A leg map is dropped after the last term that uses it or its conjugate (each is npix complex numbers), unless
    # the caller keeps the maps.
    last = {}
    if _legs is None:
        legs = {}
        for j, t in enumerate(t for key, ((terms, _), _) in work.items() if key not in partner for t in terms):
            for leg in (t.A, t.B):
                k = leg_key(leg)
                legs.setdefault(k, leg)
                last[k] = j
        direct = dict(last)
        for k1, l1 in legs.items():
            for k2, l2 in legs.items():
                if direct[k2] > last[k1] and leg_conj(l2, l1):
                    last[k1] = direct[k2]
    done = 0

    def drop_legs(j):
        for maps_, by_spin in stores:
            for k in [k for k in maps_ if last.get(k, j + 1) <= j]:
                m = maps_.pop(k)
                by_spin[k[0]] = [e for e in by_spin.get(k[0], ()) if e[1] is not m]

    saved_by_spin = {}    # S -> list of (prod_map, coeffs_array)
    kept = {}             # coefficients of the groups that have a conjugate partner
    M_arr = np.arange(-Lmax, Lmax + 1)
    outs = [np.zeros((Lmax + 1, 2 * Lmax + 1), complex) for _ in ests]
    used = slice(Lmax - grid.mtop(Lmax), Lmax + grid.mtop(Lmax) + 1)
    for key, ((terms, signs), uses) in work.items():
        S = key[0]
        if key in partner:
            k1, sig = partner[key]
            c = sig * ((-1.0) ** (S + M_arr))[None, :] * np.conj(kept[k1][:, ::-1])
        else:
            rem_spin[S] -= 1
            pmap = None
            for t, sign in zip(terms, signs):
                pmap = add_product(pmap, t, sign)
                if _legs is None:
                    drop_legs(done)
                done += 1
            c = None
            if S != 0 and -S in saved_by_spin:
                for prev_m, prev_c in saved_by_spin[-S]:
                    sig = _conj_match(prev_m, pmap)
                    if sig:
                        c = sig * ((-1.0) ** (S + M_arr))[None, :] * np.conj(prev_c[:, ::-1])
                        break
            if c is None:
                c = grid.coeffs(pmap, S, Lmax)
                if S != 0 and rem_spin.get(-S, 0) > 0:
                    saved_by_spin.setdefault(S, []).append((pmap, c))
            if S != 0 and rem_spin.get(S, 0) == 0:
                saved_by_spin.pop(-S, None)
            if key in keep:
                kept[key] = c
        for ie, h in uses:
            outs[ie][:, used] += h[:, None] * c[:, used]
    for e, a in zip(ests, outs):
        a[getattr(e, "sky_top", 2 * e.lmax) + 1:] = 0
    return outs if many else outs[0]


def depth_moments(var, mask, wpix=None):
    """Moments (m1, m2) of a varying depth, for the argument depth of Reconstruction.N0 and RDN0: the N0 of masked maps, with a
    filter that does not follow the depth, is the mean over the sky of that for the local noise v N_l, weighted by mask^4.
    var: map of the noise variance per unit solid angle, in any units (1 / hits); not used where the mask is 0.  mask: the
    apodized mask that multiplies the maps.  wpix: the solid angles of the pixels when they differ (GLGrid.wpix).

        m1 = <mask^4 v> / <mask^4>,  m2 = <mask^4 v^2> / <mask^4>,  with <mask^2 v> = <mask^2>,

    so that N_l is the noise as measured from the masked maps, maps.alm_power / <mask^2>, which the model of the
    Reconstruction should have too.  Both are 1 for a uniform depth.  The mask and the depth must be smooth on the scale
    of the CMB modes used.  For independent noise of T and P the variation is assumed to be the same."""
    W, v = np.asarray(mask, float), np.asarray(var, float)
    if W.shape != v.shape:
        raise ValueError(f"var and mask must be maps of the same pixels, not of shapes {v.shape} and {W.shape}")
    on = W != 0
    W, v = W[on], v[on]
    if not len(W) or not np.all(np.isfinite(W)) or not np.all(np.isfinite(v)) or np.any(v < 0) or not np.any(v > 0):
        raise ValueError("var must be finite and not negative, with some noise, where the mask is not 0")
    w = 1.0 if wpix is None else np.broadcast_to(np.asarray(wpix, float), on.shape)[on]
    a, b = w * W ** 2, w * W ** 4
    v = v * np.sum(a) / np.sum(a * v)
    b = b / np.sum(b)
    return float(np.sum(b * v)), float(np.sum(b * v ** 2))


def _split_power(estimate, power, X, Y, sx, sy, mean=False):
    """The power of quadratic estimates over all sets of four different splits: the mean of C(x_ij, x_kl) over distinct i, j,
    k, l, with x_ij the symmetrized estimate of the split i of the sky X and the split j of Y (of X and Y exchanged too).
    estimate(X_i, Y_j, store_i, store_j) -> a tuple of estimates, power(estimates) -> their (cross-)power.  With
    A_i = sum_j x_ij (j != i) and A = sum_i A_i, the sum over distinct i, j, k, l is C(A, A) - 4 sum_i C(A_i, A_i)
    + 4 sum_(i<j) C(x_ij, x_ij) (Madhavacheril et al. 2021).  mean: also the mean of the x_ij."""
    m = len(X)
    if m < 4 or len(Y) != m:
        raise ValueError("a power spectrum without noise bias needs at least 4 splits (the same number for every sky)")
    sx, sy = sx or [None] * m, sy or [None] * m
    A, pairs = [None] * m, 0.0
    for i in range(m):
        for j in range(i + 1, m):
            x = estimate(X[i], Y[j], sx[i], sy[j])
            if X is not Y:
                x = tuple(0.5 * (p + q) for p, q in zip(x, estimate(Y[i], X[j], sy[i], sx[j])))
            pairs = pairs + power(x)
            for k in (i, j):
                A[k] = x if A[k] is None else tuple(p + q for p, q in zip(A[k], x))
    A2 = sum(power(a) for a in A)
    tot = tuple(sum(a) for a in zip(*A))
    C = (power(tot) - 4 * A2 + 4 * pairs) / (m * (m - 1) * (m - 2) * (m - 3))
    return (C, tuple(a / (m * (m - 1)) for a in tot)) if mean else C


def _mean_field_pair(mf):
    """The mean fields of the two sides of a power spectrum, as arrays"""
    if not isinstance(mf, (tuple, list)) or len(mf) != 2 or any(np.ndim(m) != 2 for m in mf):
        raise ValueError("mean_field must be a pair (mf1, mf2) of mean fields for the two estimates, as from mean_field(..., splits=True)")
    return [np.asarray(m) for m in mf]


def _pair_power(rec, grid, norm, nthreads, cache, splits=False, mf=None):
    """power(X, Y, sx, sy), the (cross-)power C[X, Y] of the normalized symmetrized estimates of two skies for a
    Reconstruction or CrossReconstruction, and store(X), a new leg-map store for the sky X (None without cache).
    splits: each sky is a sequence of splits, and the power is that of _split_power.  mf: mean fields to subtract from the
    estimates of the two sides."""
    cross = hasattr(rec, "ea") and hasattr(rec, "a")
    a, b = (rec.a, rec.b) if cross else (rec, rec)
    Lmax, own = rec.Lmax, cross and getattr(rec, "separate_maps", False)

    def of(X, i):
        """the fields of a sky for a (i = 0) or b (1): (T, E, B), or one such sky for each when their data maps differ"""
        if not own:
            return X
        if len(X) != 2:
            raise ValueError("the data maps of the two reconstructions differ (noise_cross): each sky must be a pair (sky for the "
                             "first, sky for the second), each (tlm, elm, blm)")
        return X[i]
    lmax = max(a.lmax, b.lmax)
    if grid is None:
        grid = GLGrid(2 * lmax + Lmax, max(lmax, Lmax), nthreads=nthreads, thin=True)
    shared = a.lmax == b.lmax and np.array_equal(a.est.F, b.est.F) and not own

    def store(X):
        # leg maps of one sky, for the filter of a and (when it differs) of b
        if not cache:
            return None
        return [[({}, {}), ({}, {})] for _ in X] if splits else [({}, {}), ({}, {})]

    def estimate(X, Y, sx, sy):
        legs = [None, None] if sx is None else [(sx[0], sy[0]), (sx[1], sy[1])]
        if a is b and not own:
            xa = xb = qe_alm(a, *X, Lmax=Lmax, grid=grid, fields2=Y, _legs=legs[0])
        elif shared:
            xa, xb = qe_alm([a, b], *X, Lmax=Lmax, grid=grid, fields2=Y, _legs=legs[0])
        else:
            xa = qe_alm(a, *of(X, 0), Lmax=Lmax, grid=grid, fields2=of(Y, 0), _legs=legs[0])
            xb = qe_alm(b, *of(X, 1), Lmax=Lmax, grid=grid, fields2=of(Y, 1), _legs=legs[1])
        xa0, xa = xa, a.normalize(xa, norm)
        xb = xa if xb is xa0 else b.normalize(xb, norm)
        return (xa, xb) if mf is None else (xa - mf[0], xb - mf[1])
    if mf is not None:                      # (a cross-spectrum has the smaller Lmax of its two sides)
        mf = _cut_mean_fields(mf, Lmax)

    def power(X, Y, sx, sy):
        if splits:
            return _split_power(estimate, lambda x: alm_power(*x), X, Y, sx, sy)
        return alm_power(*estimate(X, Y, sx, sy))

    return power, store


def split_power(rec, splits, grid=None, norm="kappa", nthreads=None, cache=True, mean_field=None, return_estimate=False):
    """Power spectrum of a reconstruction (for rec = a.cross(b) the cross-spectrum) without noise bias, from m >= 4 splits of
    the data with independent noise (Madhavacheril et al. 2021, arXiv:2011.02475): the mean of the cross-spectra of
    the estimates x_ij and x_kl over all distinct i, j, k, l, L = 0..Lmax in the normalization norm.  splits: a sequence of the
    data maps (tlm, elm, blm) of the splits.  The noise of the splits, whatever its spectrum, enters the variance
    alone.  The Gaussian bias left is that of the sky, without noise: rec.cross(rec, noise_cross=0).N0() (a.cross(b, noise_cross=0) for a cross-spectrum), or
    realization-dependent RDN0(cl_data) of the same object with the mean cross-spectra of the splits, or
    mc_rdn0(rec, splits, sims, splits=True); N1 is unchanged.  The filter of rec should be that for the noise of the sum of the
    splits.  Takes m (m - 1) / 2 estimates; cache: keep the leg maps of all the splits.
    mean_field: (mf1, mf2), subtracted from the estimates of the two sides, in the same normalization: the two halves of
    mean_field(rec, sims, splits=True) (for a cross-spectrum, one of rec.a and one of rec.b).
    rec may also be a list of Reconstructions with the same filter, lmax and Lmax (e.g. lensing and its curl), which share the transforms:
    the powers are then a list, and so is mean_field (of one pair for each).
    return_estimate: also return the normalized estimate [L, Lmax + M] of a Reconstruction (or the list of them), the mean of
    those of two different splits, without subtraction of mean_field: its mean over simulations is the mean field, which so needs no
    further estimates (leave a simulation out of the mean that is subtracted from it)."""
    splits = list(splits)
    many = isinstance(rec, (list, tuple))
    if many or return_estimate:
        return _split_powers(list(rec) if many else [rec], splits, grid, norm, nthreads, cache,
                             mean_field if many or mean_field is None else [mean_field], return_estimate, many)
    power, store = _pair_power(rec, grid, norm, nthreads, cache, splits=True, mf=mean_field)
    s = store(splits)
    return power(splits, splits, s, s)


def _cut_mean_fields(mf, Lmax):
    """The pair of mean fields cut to Lmax"""
    mf = [m[:Lmax + 1, (m.shape[1] - 1) // 2 - Lmax:(m.shape[1] - 1) // 2 + Lmax + 1] if m.shape[0] > Lmax + 1 else m
          for m in _mean_field_pair(mf)]
    if any(m.shape != (Lmax + 1, 2 * Lmax + 1) for m in mf):
        raise ValueError(f"the mean fields must reach Lmax = {Lmax}, with the shape (Lmax + 1, 2 Lmax + 1)")
    return mf


def _split_powers(recs, splits, grid, norm, nthreads, cache, mean_field, return_estimate, many):
    """split_power for a list of reconstructions, and for the estimates"""
    if not recs or any(not hasattr(r, "normalize") for r in recs):
        raise TypeError("split_power takes a list, and return_estimate, for Reconstructions, not for cross-spectra")
    Lmax = recs[0].Lmax
    if any(r.Lmax != Lmax for r in recs):
        raise ValueError("the reconstructions of a list must have the same Lmax")
    if mean_field is not None:
        if len(mean_field) != len(recs):
            raise ValueError("mean_field must be a list of one pair (mf1, mf2) for each reconstruction")
        mean_field = [_cut_mean_fields(mf, Lmax) for mf in mean_field]
    lmax = recs[0].lmax
    if grid is None:
        grid = GLGrid(2 * lmax + Lmax, max(lmax, Lmax), nthreads=nthreads, thin=True)

    def estimate(X, Y, sx, sy):
        x = qe_alm(recs, *X, Lmax=Lmax, grid=grid, fields2=Y, _legs=None if sx is None else [sx, sy])
        return tuple(r.normalize(a, norm) for r, a in zip(recs, x))

    def power(x):
        return np.array([alm_power(a, a) for a in x])
    legs = [({}, {}) for _ in splits] if cache else None
    if mean_field is None:
        C, x = _split_power(estimate, power, splits, splits, legs, legs, mean=True)
    else:                                                        # C[x - mf1, x - mf2] = C[x - a, x - a] - C[d, d], a, d = (mf1 +- mf2) / 2
        def less(X, Y, sx, sy):
            return tuple(a - 0.5 * (mf[0] + mf[1]) for a, mf in zip(estimate(X, Y, sx, sy), mean_field))
        C, x = _split_power(less, power, splits, splits, legs, legs, mean=True)
        C = C - np.array([alm_power(0.5 * (mf[0] - mf[1])) for mf in mean_field])
        x = tuple(a + 0.5 * (mf[0] + mf[1]) for a, mf in zip(x, mean_field))
    C, x = (list(C), list(x)) if many else (C[0], x[0])
    return (C, x) if return_estimate else C


def mc_rdn0(rec, data, sims, grid=None, norm="kappa", nthreads=None, cache=True, splits=False):
    """Monte Carlo realization-dependent N0 of a reconstruction power spectrum, 4 <C[d, S]> - 2 <C[S, S']>, where
    C[X, Y] is the power (for rec = a.cross(b) the cross-power) of the normalized symmetrized estimates of skies X
    and Y (qe_alm with fields2).  rec: a Reconstruction or CrossReconstruction; data: the data (tlm, elm, blm);
    sims: an iterable of pairs (S, S') of independent simulations (tlm, elm, blm) with the model spectra (e.g.
    gaussian_alm(rec.Ctot), or lensed simulations with independent lenses).  Each pair gives
    2 (C[d, S] + C[d, S']) - 2 C[S, S'].  Returns the mean over pairs and its standard error, L = 0..Lmax, in the
    normalization norm; the semi-analytic counterpart is rec.RDN0 of the measured data spectra.  cache: keep the
    filtered leg maps of the data (for all pairs) and of the two simulations (for their pair) instead of
    recomputing them for each of the three products, which saves two thirds of the syntheses at the cost of
    holding the maps of three skies rather than two (cache=False for the lower memory use, e.g. at lmax = 3000, where
    each leg map of a sky takes 0.3-0.4 GB).
    splits=True: the RDN0 of split_power: the data and every simulation are sequences of the same number of splits."""
    if splits:
        data = list(data)
    power, store = _pair_power(rec, grid, norm, nthreads, cache, splits)

    return _mean_err(_rdn0_samples(power, store, data, sims, splits))


def _mean_err(est):
    """Mean of a list of arrays and its standard error (nan for one)"""
    if not est:
        raise ValueError("need at least one pair of simulations")
    est = np.array(est)
    err = est.std(0, ddof=1) / np.sqrt(len(est)) if len(est) > 1 else np.full(est.shape[1], np.nan)
    return est.mean(0), err


def _rdn0_samples(power, store, data, sims, splits):
    """The estimate of the realization-dependent N0 from each pair of simulations (mc_rdn0, flatsky.maps.mc_rdn0_flat)"""
    est = []
    sd = store(data)
    for pair in sims:
        if len(pair) != 2:
            raise ValueError("sims must be pairs (S, S') of simulations, each a sky of T, E and B")
        S1, S2 = (list(S) for S in pair) if splits else pair
        s1, s2 = store(S1), store(S2)
        est.append(2 * (power(data, S1, sd, s1) + power(data, S2, sd, s2)) - 2 * power(S1, S2, s1, s2))
    return est


def rd_bispectrum(qe, bispectrum, data, sims, tracer=None, mean_field=None):
    """Bispectrum of three reconstructions of the same data with realization-dependent subtraction, or of two and a tracer.

    qe(X, Y): the normalized quadratic estimate of two skies, symmetrized in X and Y (e.g. qe_alm with fields2), as an array
    or anything that bispectrum accepts; bispectrum(a, b, c): a trilinear estimate of the bispectrum of three estimates (binned
    triangles, for example), which need not be symmetric; sims: at least three (two with a tracer) independent simulations
    with the fiducial total spectra, e.g. gaussian_alm(rec.Ctot).  All pairs and triples of them are used.
    mean_field: optional mean of qe(s, s), for a mask or anisotropic noise: one estimate, or a list of three from independent
    simulations (not sims) for the three legs, so that their noise does not add a bias.

    Returns (rd, raw).  The subtraction replaces the data by their Wick-ordered products for the covariance of the
    simulations: it removes all contractions with an isotropic covariance (T0, T1 and P1 of FlatKernels.terms), and leaves the signal, the second-order means and the terms with lens-induced covariances only."""
    sims = list(sims)
    n = len(sims)
    if n < (3 if tracer is None else 2):
        raise ValueError("need at least three simulations, or two with a tracer")
    B = bispectrum
    pairs = list(itertools.combinations(range(n), 2))
    dd = qe(data, data)
    ds = [qe(data, s) for s in sims]
    ss = {p: qe(sims[p[0]], sims[p[1]]) for p in pairs}
    ss.update({(j, i): v for (i, j), v in list(ss.items())})

    def pair(f):                                         # 4 <f(ds, ds)> - 2 <f(ss', ss')>
        return 4 * sum(f(x, x) for x in ds) / n - 2 * sum(f(ss[p], ss[p]) for p in pairs) / len(pairs)

    if mean_field is None:
        D = [dd] * 3
    else:
        D = [dd - m for m in (mean_field if isinstance(mean_field, (list, tuple)) else [mean_field] * 3)]
    if tracer is not None:
        return B(D[0], D[1], tracer) - pair(lambda a, b: B(a, b, tracer)), B(dd, dd, tracer)
    chain = 0.0
    for i, j in pairs:
        for x, y in ((ds[i], ds[j]), (ds[j], ds[i])):
            z = ss[i, j]
            chain = chain + (B(x, y, z) + B(x, z, y) + B(z, x, y)) / (2 * len(pairs))
    rings = list(itertools.permutations(range(n), 3))
    ring = sum(B(ss[a, b], ss[b, c], ss[c, a]) for a, b, c in rings) / len(rings)
    rd = (B(*D) - pair(lambda a, b: B(a, b, D[2])) - pair(lambda a, b: B(a, D[1], b)) - pair(lambda a, b: B(D[0], a, b))
          + 8 * chain - 8 * ring)
    return rd, B(dd, dd, dd)


def _mean_halves(estimates):
    """Means of the even and of the odd elements of an iterable of arrays."""
    tot, n = [0.0, 0.0], [0, 0]
    for k, x in enumerate(estimates):
        tot[k % 2] = tot[k % 2] + x
        n[k % 2] += 1
    if not n[1]:
        raise ValueError("a mean field needs at least two simulations")
    return tot[0] / n[0], tot[1] / n[1]


def _split_mean(qe, X):
    """Mean of the estimates x(X_i, X_j) over different splits i, j: [x(S, S) - sum_i x(X_i, X_i)] / (m (m - 1)), S = sum_i X_i."""
    X = list(X)
    m = len(X)
    if m < 2:
        raise ValueError("the estimates of different splits need at least 2 splits")

    def add(f):
        if f[0] is None:
            return None
        return tuple(add(c) for c in zip(*f)) if isinstance(f[0], (tuple, list)) else sum(f)
    return (qe(tuple(add(f) for f in zip(*X))) - sum(qe(x) for x in X)) / (m * (m - 1))


def mean_field(rec, sims, grid=None, norm="kappa", nthreads=None, splits=False):
    """Monte Carlo mean field of a Reconstruction: the means of its normalized estimates [L, Lmax + M] over the two
    halves of the simulations sims (an iterable of skies (tlm, elm, blm), with the mask, filter and inhomogeneous noise of the
    data and independent lenses).  Subtract the mean of the two from an estimate for a map, and a different one from each side
    of a power spectrum, C[x - mf1, x - mf2], which has then no bias from the noise of the mean field:

        mf1, mf2 = maps.mean_field(rec, sims)
        x = rec.normalize(maps.qe_alm(rec, tlm, elm, blm))
        cl = maps.alm_power(x - mf1, x - mf2)

    splits=True: that of the estimates from two different splits, which has no contribution from the noise of the splits, for
    split_power(..., mean_field=(mf1, mf2)); each simulation is then a sequence of splits (tlm, elm, blm)."""
    if not hasattr(rec, "normalize"):
        raise TypeError("mean_field is for a Reconstruction: call it for each side of a cross-spectrum")
    if grid is None:
        grid = GLGrid(2 * rec.lmax + rec.Lmax, max(rec.lmax, rec.Lmax), nthreads=nthreads, thin=True)

    def qe(s):
        return rec.normalize(qe_alm(rec, *s, grid=grid, nthreads=nthreads), norm)
    return _mean_halves(_split_mean(qe, s) if splits else qe(s) for s in sims)


def _chunks(it, n):
    it = iter(it)
    while True:
        c = list(itertools.islice(it, n))
        if not c:
            return
        yield c


def mc_n1(rec, same, diff, grid=None, norm="kappa", nthreads=None, cache=True, group=1):
    """Monte Carlo N1 of a reconstruction power spectrum, 2 <C[S_phi, S'_phi]> - 2 <C[S, S']>, with C[X, Y] as in
    mc_rdn0: for two skies with independent CMB and noise the power of the symmetrized estimate is N0 / 2 (of the
    lensed spectra), and a common lens adds N1 / 2 (plus higher orders in C^phiphi).  same: an iterable of pairs
    (S_phi, S'_phi) of simulations (tlm, elm, blm) lensed by the same phi with independent unlensed CMB and noise
    (e.g. MAPLensing.simulate(rng, phi=phi) for two rng; the lenses to 2 lmax, the modes that source N1, or
    compare with rec.N1(clpp=) of the simulated lensing power); diff: as many pairs with independent lenses as well.
    The scatter is smallest when both lists pair the same skies differently: from X_ak = lens(u_k, phi_a) + n_k
    (a, k = 1, 2), same = (X_11, X_12), (X_21, X_22) and diff = (X_11, X_22), (X_21, X_12), in which the Gaussian
    part of the power cancels.  group: the number of consecutive pairs of each list that belong together (2 for
    that construction): each group gives one estimate, and skies that are the same objects within a group share
    their leg maps (cache).  Returns the mean over groups and its standard error, L = 0..Lmax, in the normalization
    norm; the analytic counterpart is rec.N1(), plus at second order in C^phiphi the pair bias rec.N2 (not N2_M:
    the two skies of a pair do not share the CMB, so the mean response of the estimate vanishes)."""
    power, store = _pair_power(rec, grid, norm, nthreads, cache)
    return _mean_err(_n1_samples(power, store, same, diff, group))


def _n1_samples(power, store, same, diff, group):
    """The estimate of N1 from each group of pairs of simulations (mc_n1, flatsky.maps.mc_n1_flat)"""
    group = int(group)
    if group < 1:
        raise ValueError("group must be at least 1")
    est = []
    for cs, cd in itertools.zip_longest(_chunks(same, group), _chunks(diff, group)):
        if cs is None or cd is None or len(cs) != len(cd):
            raise ValueError("same and diff must have the same number of pairs")
        if len(cs) != group:
            raise ValueError("incomplete final group of simulation pairs")
        stores = {}

        def legs(X):
            # the leg maps of a sky, shared within the group when it is the same object (kept here, so that its id
            # is not reused)
            hit = stores.get(id(X))
            if hit is None or hit[0] is not X:
                hit = stores[id(X)] = (X, store(X))
            return hit[1]

        def mean_power(pairs):
            tot = 0.0
            for pair in pairs:
                if len(pair) != 2:
                    raise ValueError("same and diff must be pairs (S, S') of simulations, each a sky of T, E and B")
                X, Y = pair
                tot = tot + power(X, Y, legs(X), legs(Y))
            return tot / len(pairs)

        est.append(2 * (mean_power(cs) - mean_power(cd)))
    return est
