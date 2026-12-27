"""
Map-level evaluation of separable quadratic estimators (estimators.Estimator) on a periodic flat-sky box, with FFTs:
the flat-sky counterpart of hiphi.maps.qe_alm, in the conventions of FlatSkyBiases (flatsky.biases).

Box of side `box` (radians) with n x n pixels of side dx = box / n; Fourier modes l = 2 pi k / box (numpy FFT
ordering, axes (x, y)); coefficients X(l) = dx^2 sum_n X(n) exp(-i l.n), so that <X(l) conj(X(l'))> = box^2
delta_ll' C_l and X(n) = box^-2 sum_l X(l) exp(i l.n).  Sky spin components _0X = T, _{+-2}X = -(E +- i B), and the
spin-s harmonic _sE_l(n) = i^{-s} exp(i s phi_l) exp(i l.n).  A full-sky multipole l is the wavenumber |l| = l +
shift (shift = 1/2), with spectra interpolated linearly in l and a band [l0, l1] of nonzero values covering
|l| in [l0 - 1/2 + shift, l1 + 1/2 + shift) (as FlatSkyBiases).

  leg A(n) = box^-2 sum_l sum_b cW^b_A(|l|) X_b(l) _sE_l(n)          (cW = leg weights times the filter, Estimator.cW)
  term d(L) = dx^2 sum_n conj(_SE_L(n)) A(n) B(n),  S = s_A + s_B,   xbar(L) = sum_terms h(|L|) d(L).

With <xbar(L) conj(ybar(L))> = box^2 N_L for the unnormalized power N_L of FlatSkyBiases (N0u, response, ...).
Products are evaluated on a grid fine enough to avoid aliasing into |L| <= Lmax.  Pass a `FlatGrid` to `qe_flat`
to reuse the geometry, spin phases and interpolated leg/output weights across an ensemble of simulations.
"""
import warnings
import weakref

import numpy as np
import ducc0

from .. import config
from ..estimators import (_check_fields, _check_psd, _joint_cov, _psd_sqrt, _real_if_close, _signed_groups, _sky_maps,
                          _used_fields)
from ..maps import (_conj_partners, _mean_err, _mean_field_pair, _mean_halves, _n1_samples, _rdn0_samples, _split_mean,
                    _split_power)
from .biases import _refl2d


def _scatter(buf, a, p, q):
    """Copy (n, n) FFT array `a` into zeroed (m, m) `buf` using contiguous slices (p + q = n)."""
    buf[:p, :p] = a[:p, :p]
    if q:
        buf[:p, -q:] = a[:p, -q:]
        buf[-q:, :p] = a[-q:, :p]
        buf[-q:, -q:] = a[-q:, -q:]


def _scatter_half(bh, a, p, q):
    """Copy non-negative ky half (n, p) of `a` into zeroed (m, m // 2 + 1) `bh`."""
    bh[:p, :p] = a[:p, :p]
    if q:
        bh[-q:, :p] = a[-q:, :p]


def _gather(P, n, p, q):
    """Extract (n, n) input modes from (m, m) FFT array `P` using contiguous slices."""
    out = np.empty((n, n), P.dtype)
    out[:p, :p] = P[:p, :p]
    if q:
        out[:p, -q:] = P[:p, -q:]
        out[-q:, :p] = P[-q:, :p]
        out[-q:, -q:] = P[-q:, -q:]
    return out


def _gather_neg(P, n, p, q):
    """Extract P[(-kin) % m, (-kin) % m] as an (n, n) array using contiguous/reversed slices."""
    m = P.shape[0]
    tmp = np.empty((n, m), P.dtype)
    tmp[0] = P[0]
    if p > 1:
        tmp[1:p] = P[m - 1:m - p:-1]
    if q:
        tmp[p:] = P[q:0:-1]
    out = np.empty((n, n), P.dtype)
    out[:, 0] = tmp[:, 0]
    if p > 1:
        out[:, 1:p] = tmp[:, m - 1:m - p:-1]
    if q:
        out[:, p:] = tmp[:, q:0:-1]
    return out


def lgrid(n, box):
    """(lx, ly) wavevector arrays (n, n) of a box of side `box` radians with n pixels (numpy FFT ordering)."""
    k = 2 * np.pi * np.fft.fftfreq(n, 1.0 / n) / box
    return np.meshgrid(k, k, indexing="ij")


def _interp(a, t, band=True):
    """Spectrum a (index = multipole) at t = |l| - shift: linear interpolation, continued by the edge values and,
    with band=True, zero outside [l0 - 1/2, l1 + 1/2) of its nonzero values."""
    a = np.asarray(a)
    nz = np.flatnonzero(a)
    if len(nz) == 0:
        return np.zeros(t.shape, a.dtype)
    i0, i1 = (nz[0], nz[-1]) if band else (0, len(a) - 1)
    tc = np.clip(t, i0, i1)
    i = np.minimum(np.floor(tc).astype(np.int64), max(i1 - 1, i0))
    f = tc - i
    v = a[i] * (1 - f) + a[np.minimum(i + 1, i1)] * f
    if band:
        v = np.where((t >= i0 - 0.5) & (t < i1 + 0.5), v, 0)
    return v


def _interp_matrix(M, t):
    """Symmetric matrices M (n, nf, nf), index = multipole, at t = |l| - shift, positive semi-definite if all M are.  Each field has
    its band, that of _interp for its diagonal element.  The fields with both neighbouring multipoles in their bands are interpolated
    linearly with common weights.  A field with only one of them (at the edge of its band) keeps its diagonal, its regression
    on those fields and its correlations with others at their edge from that multipole.  A field that is independent of the
    others thus changes nothing for them.  Returns an array t.shape + (nf, nf)."""
    M, t = np.asarray(M, float), np.asarray(t, float)
    n, nf = M.shape[:2]
    active = np.zeros((n, nf), bool)
    for i in range(nf):
        nz = np.flatnonzero(M[:, i, i])
        if len(nz):
            active[nz[0]:nz[-1] + 1, i] = True
    l0 = np.clip(np.floor(t).astype(np.int64), 0, max(n - 2, 0))
    l1 = np.minimum(l0 + 1, n - 1)
    f = np.clip(t - l0, 0, 1)
    near = np.where(f >= 0.5, l1, l0)
    on = active[near] & ((t >= -0.5) & (t < n - 0.5))[..., None]
    inner = on & active[l0] & active[l1]
    out = np.empty(t.shape + (nf, nf))
    for i in range(nf):
        for j in range(nf):
            m = M[:, i, j]
            out[..., i, j] = np.where(inner[..., i] & inner[..., j], m[l0] * (1 - f) + m[l1] * f, 0.0)
    e = np.any(on & ~inner, axis=-1)
    if np.any(e):
        X, a, b = M[near[e]], inner[e], (on & ~inner)[e]
        d = np.sqrt(np.einsum("...ii->...i", X))
        d = np.where(d > 0, d, 1.0)
        X = X / d[:, :, None] / d[:, None]                          # correlations at the nearest multipole
        A = out[e] / d[:, :, None] / d[:, None]
        Xba = X * (b[:, :, None] & a[:, None])
        B = Xba @ np.linalg.pinv(X * (a[:, :, None] & a[:, None]), rcond=1e-12, hermitian=True)
        BA = B @ A
        V = X * (b[:, :, None] & b[:, None]) + (BA - Xba) @ np.swapaxes(B, 1, 2)         # (its variance here)
        v = np.einsum("...ii->...i", V)
        s = np.where(b & (v > 0), np.sqrt(np.einsum("...ii->...i", X) / np.where(v > 0, v, 1.0)), 1.0)
        BA, V = BA * s[:, :, None], V * s[:, :, None] * s[:, None]
        out[e] = (A + BA + np.swapaxes(BA, 1, 2) + 0.5 * (V + np.swapaxes(V, 1, 2))) * d[:, :, None] * d[:, None]
    return out


def spin_components(T, E, B):
    """Fourier coefficients of the spin components {0: T, 2: -(E + iB), -2: -(E - iB)}."""
    return {0: np.asarray(T, complex), 2: -(np.asarray(E) + 1j * np.asarray(B)),
            -2: -(np.asarray(E) - 1j * np.asarray(B))}


def teb_from_maps(T, Q, U, box):
    """Fourier coefficients (T, E, B) in the module conventions, as qe_flat takes them, of the maps T, Q, U ((n, n) arrays with
    axes (x, y); T, or Q and U, may be None, as then are the coefficients) on a periodic box of side `box` radians.  Q + iU =
    -box^-2 sum_l (E + iB)(l) exp(2 i phi_l) exp(i l.n), as in iterative.FlatPixelNoise: Q and U of a small patch of a HEALPix map
    unchanged, with x pointing east and y north.  Q and U referred to the array axes (Q > 0 along x) have the opposite sign, which
    flips TE and TB.  No beam or pixel window is divided out."""
    if (Q is None) != (U is None):
        raise ValueError("give both Q and U, or neither")
    given = [np.asarray(a, float) for a in (T, Q, U) if a is not None]
    if not given or given[0].ndim != 2 or len(set(given[0].shape)) != 1 or any(a.shape != given[0].shape for a in given):
        raise ValueError("T, Q and U must be (n, n) arrays")
    n = len(given[0])
    fft = lambda a: ducc0.fft.c2c(np.asarray(a, complex), nthreads=config.NTHREADS) * (box / n) ** 2                  # noqa: E731
    t = None if T is None else fft(T)
    if Q is None:
        return t, None, None
    c, s = _spin2_phase(n, box)
    q, u = fft(Q), fft(U)
    return t, q * c + u * s, u * c - q * s


def maps_from_teb(T, E, B, box):
    """The maps (T, Q, U) of Fourier coefficients T, E, B: the inverse of teb_from_maps, apart from the Nyquist row and column of
    the polarization for even n, which are left out.  T, or E and B together, may be None."""
    if (E is None) != (B is None):
        raise ValueError("give both E and B, or neither")
    given = [np.asarray(a) for a in (T, E, B) if a is not None]
    if not given or given[0].ndim != 2 or len(set(given[0].shape)) != 1 or any(a.shape != given[0].shape for a in given):
        raise ValueError("T, E and B must be (n, n) arrays")
    n = len(given[0])
    ifft = lambda a: ducc0.fft.c2c(np.asarray(a, complex), forward=False, nthreads=config.NTHREADS).real / box ** 2     # noqa: E731
    t = None if T is None else ifft(T)
    if E is None:
        return t, None, None
    c, s = _spin2_phase(n, box)
    keep = _off_nyquist(n).reshape(n, n)
    return t, ifft(np.where(keep, E * c - B * s, 0)), ifft(np.where(keep, E * s + B * c, 0))


def _spin2_phase(n, box):
    """Real and imaginary parts of -exp(2 i phi_l), with the angle phi_l of the wavevectors (0 at l = 0)"""
    lx, ly = lgrid(n, box)
    l2 = lx ** 2 + ly ** 2
    l2[0, 0] = 1.0
    c, s = (lx ** 2 - ly ** 2) / l2, 2 * lx * ly / l2
    c[0, 0] = 1.0
    return -c, -s


def _unfold_r2c(half, n):
    """Unfold an (..., n, n // 2 + 1) Hermitian half-plane r2c array to the full (..., n, n) FFT layout."""
    nh = n // 2 + 1
    out = np.empty(half.shape[:-1] + (n,), np.complex128)
    out[..., :nh] = half
    if n > nh:
        neg_x = (-np.arange(n)) % n
        neg_y = np.arange(n - nh, 0, -1)
        out[..., nh:] = np.conj(half[..., neg_x, :][..., neg_y])
    return out


def gaussian_teb(C, n, box, rng=None, shift=0.5, nthreads=None):
    """Fourier coefficients (T, E, B), (n, n) arrays in the module conventions, of a Gaussian realization on a
    periodic box of side `box` radians of the TEB spectra C ((lmax + 1, 3, 3), e.g. Reconstruction.Ctot), zero above
    lmax; rng: a numpy Generator or seed.  For the covariances (nmaps, nmaps, lmax + 1, 3, 3) of several data maps, T, E
    and B are tuples of the maps, as qe_flat takes them."""
    rng = np.random.default_rng(rng)
    C = np.asarray(C, float)
    several = C.ndim == 5
    if several:
        C = _joint_cov(C)
    nf = C.shape[-1]
    _check_psd(C)
    nt = nthreads or config.NTHREADS
    nh = n // 2 + 1
    kx = 2 * np.pi * np.fft.fftfreq(n, 1.0 / n) / box
    ky = 2 * np.pi * np.fft.rfftfreq(n, 1.0 / n) / box
    lx, ly = np.meshgrid(kx, ky, indexing="ij")
    t = np.hypot(lx, ly) - shift
    mask = t < len(C) - 0.5
    M = np.empty((np.count_nonzero(mask), nf, nf))
    for i in range(nf):
        for j in range(i, nf):
            M[:, i, j] = M[:, j, i] = _interp(C[:, i, j], t[mask], band=False)
    S = _psd_sqrt(M)
    raw = np.stack([rng.normal(size=(n, n)) for _ in range(nf)], axis=0)
    W = ducc0.fft.r2c(raw, axes=(-2, -1), forward=True, inorm=0, nthreads=nt) * (box / n)  # (3, n, nh)
    X_half = np.zeros((nf, n, nh), complex)
    X_half[:, mask] = np.einsum("xij,jx->ix", S, W[:, mask])
    X = _unfold_r2c(X_half, n)
    return tuple(tuple(X[i::3]) for i in range(3)) if several else (X[0], X[1], X[2])


def _off_nyquist(n):
    """Mask of the (n, n) Fourier modes off the Nyquist row and column (all modes for odd n): for even n those hold
    one sign of the axis frequency only (qe_flat drops them from its inputs and samples the output there on a
    larger lattice), so band powers leave them out."""
    keep = np.ones(n, bool)
    if n % 2 == 0:
        keep[n // 2] = False
    return (keep[:, None] & keep[None, :]).ravel()


def annular_power(a, box, edges, b=None, shift=0.5, lmax=None):
    """Band powers box^-2 <Re a conj(b)> (b = a by default) of Fourier arrays in annuli edges[i] <= |l| - shift <
    edges[i + 1]: returns (mean multipole of each annulus, band power); annular_average gives the prediction from a
    spectrum (e.g. FlatSkyBiases.N0u on a grid of multipoles).  For even n the Nyquist row and column are left out, and so are the
    multipoles above lmax, if given (that of the arrays, for an annulus that reaches beyond it)."""
    n = np.shape(a)[0]
    lx, ly = lgrid(n, box)
    t = (np.hypot(lx, ly) - shift).ravel()
    p = (np.asarray(a) * np.conj(a if b is None else b)).real.ravel() / box ** 2
    k = np.digitize(t, edges) - 1
    ok = (k >= 0) & (k < len(edges) - 1) & _off_nyquist(n) & (t < (np.inf if lmax is None else lmax + 0.5))
    cnt = np.bincount(k[ok], minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.bincount(k[ok], t[ok], len(edges) - 1) / cnt, np.bincount(k[ok], p[ok], len(edges) - 1) / cnt)


def annular_average(spec, n, box, edges, shift=0.5, lmax=None):
    """Band averages over the modes of the annuli of annular_power of the real part of a spectrum given at the
    multipoles 0, 1, ... (linear interpolation in |l| - shift): the prediction for the band powers of annular_power
    (with the same modes, and lmax as there).  The spectrum has to reach the end of the annuli, or lmax."""
    lx, ly = lgrid(n, box)
    t = (np.hypot(lx, ly) - shift).ravel()
    spec = np.asarray(spec)
    v = np.interp(t, np.arange(len(spec)), spec.real)
    k = np.digitize(t, edges) - 1
    ok = (k >= 0) & (k < len(edges) - 1) & _off_nyquist(n) & (t < (np.inf if lmax is None else lmax + 0.5))
    if np.any(t[ok] >= len(spec) - 0.5):
        raise ValueError(f"the annuli reach L = {t[ok].max():.0f}, beyond the end of the spectrum at {len(spec) - 1}")
    cnt = np.bincount(k[ok], minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(k[ok], v[ok], len(edges) - 1) / cnt


class FlatGrid:
    """Reusable anti-aliased flat-sky product grid and cached weights for `qe_flat` (analogous to `maps.GLGrid`):
    precomputes the product-grid geometry, spin phases and interpolated leg/output weights once for an ensemble of
    simulations on an (n, n) box of side `box` radians.  Only the nc x nc modes that can be used, up to the larger of lmax and
    Lmax, are kept of an oversampled map."""

    def __init__(self, n, box, lmax, Lmax=None, shift=0.5, nthreads=None):
        self.n, self.box, self.lmax = int(n), float(box), int(lmax)
        self.Lmax = 2 * self.lmax if Lmax is None else int(Lmax)
        self.shift = float(shift)
        self.nthreads = nthreads or config.NTHREADS
        dk = 2 * np.pi / self.box
        self.nc = min(self.n, 2 * int((max(self.lmax, self.Lmax) + self.shift + 0.5) / dk) + 1)     # (odd if smaller than n)
        # no aliasing into the output modes: neither the inputs nor the outputs reach beyond the (nc, nc) lattice
        nyq = (self.nc // 2 + 1) * dk
        need = int(np.ceil((2 * min(self.lmax + self.shift + 1, nyq) + min(self.Lmax + self.shift + 1, nyq)) / dk)) + 1
        self.m = m = 2 * ducc0.fft.good_size((max(self.nc, need) + 1) // 2)     # even and FFT-friendly
        self.dx = self.box / m
        # Geometry only needed on the (nc, nc) input modes (weights and phases are applied before zero-padding to m x m)
        lx, ly = lgrid(self.nc, self.box)
        ll = np.hypot(lx, ly)
        self.t_in = ll - self.shift
        self.e_in = np.where(ll > 0, (lx + 1j * ly) / np.where(ll > 0, ll, 1.0), 1.0)
        self._w_cache = {}
        self._h_cache = {}
        self._ep_in_cache = {}
        self._ec_in_cache = {}

    def wl_in(self, spec):
        arr = np.asarray(spec)
        k = arr.tobytes()
        if k not in self._w_cache:
            self._w_cache[k] = _interp(arr, self.t_in)
        return self._w_cache[k]

    def hl_in(self, h_arr):
        k = h_arr.tobytes()
        if k not in self._h_cache:
            h = _interp(h_arr, self.t_in, band=False)
            self._h_cache[k] = np.where(self.t_in < len(h_arr) - 0.5, h, 0)
        return self._h_cache[k]

    def epow_in(self, s):
        if s not in self._ep_in_cache:
            self._ep_in_cache[s] = (1j ** (-s)) * self.e_in ** s
        return self._ep_in_cache[s]

    def ecpow_in(self, S):
        if S not in self._ec_in_cache:
            self._ec_in_cache[S] = self.dx ** 2 * (1j ** S) * np.conj(self.e_in) ** S
        return self._ec_in_cache[S]


def _is_hermitian_sky(sky, n, tol=1e-12):
    """True if every non-None field (T, E, B) in `sky` is Hermitian (real-space real) on the interior modes."""
    nyq = n // 2 if n % 2 == 0 else None
    for a in sky:
        if a is None:
            continue
        arr = np.asarray(a)
        sc = float(np.max(np.abs(arr)))
        if sc == 0.0:
            continue
        diff = arr - np.conj(_refl2d(arr))
        if nyq is not None:
            diff[nyq, :] = 0.0
            diff[:, nyq] = 0.0
        if np.max(np.abs(diff)) > tol * sc:
            return False
    return True


def _conj_match_2d(a, b, tol=1e-13):
    """Return sigma in (+1, -1) if b == sigma * conj(a) to tolerance, else 0."""
    # Quick reject on the first row before scanning the full 2D map
    sc0 = max(float(np.max(np.abs(a[0]))), float(np.max(np.abs(b[0]))))
    if sc0 > 0:
        ac0 = np.conj(a[0])
        if np.max(np.abs(b[0] - ac0)) > tol * sc0 and np.max(np.abs(b[0] + ac0)) > tol * sc0:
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


def qe_flat(est, T, E, B, box, Lmax=None, shift=0.5, nthreads=None, fields2=None, grid=None, _legs=None):
    """Unnormalized estimator xbar(L) of `est` (an Estimator or a Reconstruction) for the Fourier coefficients T, E,
    B ((n, n) arrays, module docstring; fields that the estimator does not use may be None) of a box of side `box`
    radians: the unfiltered fields (the estimator contains the filter), with the beam and pixel window divided out, in the
    units of the spectra (muK).  For an estimator of several data maps (Leg.data) each of T, E, B (and of fields2) is a
    tuple of the arrays of the maps.  fields2 =
    (T2, E2, B2): the symmetrized estimator of two different skies X, Y (each term h [A(X) B(Y) + A(Y) B(X)] / 2),
    the usual one for Y = X.  `est` may be a list of estimators with the same lmax (then a list is returned; leg
    maps and identical products are shared, e.g. lensing gradient and curl).  Pass `grid` (a `FlatGrid` for this
    box, n, lmax, Lmax and shift) to reuse the geometry and interpolated weights across an ensemble of skies.
    Returns xbar on the same (n, n) Fourier grid, zero for |L| >= Lmax + 0.5 + shift (default: the estimator's
    Lmax, the length of its h_L). On even grids the input Nyquist axes are discarded. Output coefficients there
    sample the negative Nyquist frequency of the padded transform, so exclude those axes before a real inverse FFT."""
    many = isinstance(est, (list, tuple))
    raw = list(est) if many else [est]
    ests = [getattr(e, "est", e) for e in raw]
    if not ests:
        return []
    lmax = ests[0].lmax
    if any(e.lmax != lmax for e in ests):
        raise ValueError("the estimators must have the same lmax")
    if Lmax is None:
        Lmax = max(r.Lmax if hasattr(r, "est") and hasattr(r, "Lmax")
                   else max((len(np.atleast_1d(t.h)) - 1 for t in e.terms), default=0)
                   for r, e in zip(raw, ests))
    else:
        Lmax = int(Lmax)
    if fields2 is not None and len(fields2) != 3:
        raise ValueError("fields2 must be (T2, E2, B2)")
    nmaps = ests[0].nmaps
    if any(e.nmaps != nmaps for e in ests):
        raise ValueError("the estimators must use the same data maps")
    # the skies, for each data map in turn: skies_raw[i][d] = (T, E, B)
    skies_raw = [_sky_maps(sky, nmaps, ests=raw) for sky in ((T, E, B), *(() if fields2 is None else (fields2,)))]
    shapes = {np.shape(a) for sky in skies_raw for m_ in sky for a in m_ if a is not None}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2 or len(set(next(iter(shapes)))) != 1:
        raise ValueError("T, E, B (and fields2) must be (n, n) arrays (or None)")
    n = next(iter(shapes))[0]
    for sky in skies_raw:
        for d in range(nmaps):
            _check_fields(ests, sky[d], "TEB", (d,) * len(ests))
    if grid is not None:
        if grid.n != n or not np.isclose(grid.box, box, rtol=1e-12, atol=0.0) or grid.shift != float(shift):
            raise ValueError("grid geometry (n, box, shift) does not match the input maps")
        if grid.lmax < lmax or grid.Lmax < Lmax:
            raise ValueError(f"grid(lmax={grid.lmax}, Lmax={grid.Lmax}) is too small for lmax={lmax}, Lmax={Lmax}")
        nt = nthreads or grid.nthreads
    else:
        grid = FlatGrid(n, box, lmax, Lmax=Lmax, shift=shift, nthreads=nthreads)
        nt = grid.nthreads
    m, n_out, n = grid.m, n, grid.nc
    if n < n_out:                     # the modes that are used
        skies_raw = [[tuple(None if a is None else _gather(np.asarray(a), n, (n + 1) // 2, n // 2) for a in m_) for m_ in sky]
                     for sky in skies_raw]
    sky_herm = [all(_is_hermitian_sky(m_, n) for m_ in sky) for sky in skies_raw]
    skies = [[tuple(np.zeros((n, n), complex) if a is None else a for a in m_) for m_ in sky] for sky in skies_raw]
    # Keep spin components on the compact (n, n) grid of the modes; drop the ambiguous Nyquist row/column when n is even
    Xs = {}

    def spin_comps(i, d=0):
        if (i, d) not in Xs:
            Xs[i, d] = {}
            for c, a in spin_components(*skies[i][d]).items():
                a = a.copy()
                if n % 2 == 0:
                    a[n // 2, :] = 0
                    a[:, n // 2] = 0
                Xs[i, d][c] = a
        return Xs[i, d]

    n_pos = (n + 1) // 2              # positive/zero k modes in 0..n_pos-1
    n_neg = n // 2                    # negative k modes in n_pos..n-1 (maps to -n_neg:)
    # leg maps of each sky: (maps by leg, legs by (spin, data map) as (cw_dict, map) for conjugate-leg reuse on Hermitian skies).
    # _legs gives one such store per sky to keep the maps over several calls with the same grid (mc_rdn0_flat).
    stores = [({}, {}) for _ in skies] if _legs is None else list(_legs)

    def leg_key(e_, leg):
        return ((leg.s, leg.data),) + tuple((b, np.asarray(w).tobytes()) for b, w in sorted(e_.cW(leg).items()))

    def leg_map(e_, leg, i=0):
        k = leg_key(e_, leg)
        maps_, by_spin = stores[i]
        if k in maps_:
            return maps_[k]
        cw = e_.cW(leg)
        if not cw:
            maps_[k] = np.zeros((m, m), complex)
            return maps_[k]
        # Conjugate-leg reuse for real-space real skies: conj(A(n)) has spin -s and cW'[-b] = (-1)^s conj(cW[b])
        if sky_herm[i] and leg.s != 0:
            sg = (-1.0) ** leg.s
            for prev_cw, prev_m in by_spin.get((-leg.s, leg.data), ()):
                if len(prev_cw) == len(cw) and all(-b in prev_cw for b in cw):
                    if all(np.array_equal(cw[b], sg * np.conj(prev_cw[-b])) for b in cw):
                        maps_[k] = np.conj(prev_m)
                        return maps_[k]
                    if all(np.array_equal(cw[b], -sg * np.conj(prev_cw[-b])) for b in cw):
                        maps_[k] = -np.conj(prev_m)
                        return maps_[k]
        a_in = sum(grid.wl_in(w) * spin_comps(i, leg.data)[b] for b, w in cw.items())
        if leg.s != 0:
            a_in = a_in * grid.epow_in(leg.s)
        # Real-valued spin-0 leg on a Hermitian sky: scatter half-plane and run c2r (half the cost of c2c)
        if sky_herm[i] and leg.s == 0 and all(-b in cw and np.array_equal(cw[b], np.conj(cw[-b])) for b in cw):
            bh = np.zeros((m, m // 2 + 1), np.complex128)   # per call: a FlatGrid may be shared between threads
            _scatter_half(bh, a_in, n_pos, n_neg)
            maps_[k] = ducc0.fft.c2r(bh, axes=(0, 1), forward=False, inorm=0, lastsize=m, nthreads=nt) / box ** 2
        else:
            buf = np.zeros((m, m), np.complex128)
            _scatter(buf, a_in, n_pos, n_neg)
            maps_[k] = ducc0.fft.c2c(buf, axes=(0, 1), forward=False, inorm=0, nthreads=nt) / box ** 2
        if sky_herm[i]:
            by_spin.setdefault((leg.s, leg.data), []).append((cw, maps_[k]))
        return maps_[k]

    def product(e_, tm):
        if len(skies) == 1:
            return leg_map(e_, tm.A) * leg_map(e_, tm.B)
        return 0.5 * (leg_map(e_, tm.A, 0) * leg_map(e_, tm.B, 1) + leg_map(e_, tm.A, 1) * leg_map(e_, tm.B, 0))

    # Group terms sharing spin and h up to a sign across estimators; identical groups share the analysis FFT, and
    # opposite-spin conjugate product groups share one FFT via Q_{-S}(L) = sigma * (-1)^S * conj(Q_S(-L))
    work = {}
    for ie, e_ in enumerate(ests):
        for S, h, signs, terms, k in _signed_groups(e_.terms, Lmax, lambda t: (leg_key(e_, t.A), leg_key(e_, t.B))):  # noqa: B023
            work.setdefault(k, [e_, (terms, signs), []])[2].append((ie, h))

    # A group whose terms are, leg by leg, sigma times the complex conjugates of the terms of an earlier group (the
    # +-S halves of the lensing estimators, on Hermitian skies) has the conjugate product map: its transform follows
    # from the earlier one, and neither its leg maps nor its products are made.
    herm_all = all(sky_herm)
    conj_cache = {}

    def leg_conj(e2, l2, e1, l1):
        """sigma = +-1 if the map of leg l2 is sigma conj(map of l1) on Hermitian skies, else 0 (as in leg_map)."""
        k = (id(e2), id(l2), id(e1), id(l1))
        if k not in conj_cache:
            sig = 0
            if herm_all and l2.data == l1.data and l2.s == -l1.s:
                cw1, cw2 = e1.cW(l1), e2.cW(l2)
                if len(cw1) == len(cw2) and all(-b in cw1 for b in cw2):
                    sg = (-1.0) ** l2.s
                    if all(np.array_equal(cw2[b], sg * np.conj(cw1[-b])) for b in cw2):
                        sig = 1
                    elif all(np.array_equal(cw2[b], -sg * np.conj(cw1[-b])) for b in cw2):
                        sig = -1
            conj_cache[k] = sig
        return conj_cache[k]

    partner, keep = _conj_partners({k: g for k, (_, g, _) in work.items()},
                                   lambda k2, l2, k1, l1: leg_conj(work[k2][0], l2, work[k1][0], l1))
    # pending opposite-spin groups for which a product map may still be reused by comparing the maps
    rem_spin = {}
    for key in work:
        if key not in partner:
            rem_spin[key[0]] = rem_spin.get(key[0], 0) + 1
    saved_by_spin = {}    # S -> list of (pmap, Q_conj_in) where Q_conj_in is the exact -S transform of conj(pmap)
    kept = {}             # Q_conj_in of the groups that have a conjugate partner
    outs = [np.zeros((n, n), complex) for _ in ests]
    for key, (e_, (terms, signs), uses) in work.items():
        S = key[0]
        if key in partner:
            k1, sig = partner[key]
            Q_in = kept[k1] if sig == 1 else -kept[k1]
        else:
            rem_spin[S] -= 1
            pmap = sum(s * product(e_, tm) for tm, s in zip(terms, signs))
            Q_in = None
            if S != 0 and -S in saved_by_spin and key not in keep:
                for prev_m, prev_Q_conj in saved_by_spin[-S]:
                    sig = _conj_match_2d(prev_m, pmap)
                    if sig:
                        Q_in = prev_Q_conj if sig == 1 else -prev_Q_conj
                        break
            if Q_in is None:
                if not np.iscomplexobj(pmap):
                    P_half = ducc0.fft.r2c(pmap, axes=(0, 1), forward=True, inorm=0, nthreads=nt)
                    P = _unfold_r2c(P_half, m)
                else:
                    P = ducc0.fft.c2c(pmap, axes=(0, 1), forward=True, inorm=0, nthreads=nt)
                Q_in = _gather(P, n, n_pos, n_neg) * grid.ecpow_in(S)
                save = S != 0 and rem_spin.get(-S, 0) > 0
                if save or key in keep:
                    Q_conj_in = np.conj(_gather_neg(P, n, n_pos, n_neg)) * grid.ecpow_in(-S)
                    if save:
                        saved_by_spin.setdefault(S, []).append((pmap, Q_conj_in))
                    if key in keep:
                        kept[key] = Q_conj_in
            if S != 0 and rem_spin.get(S, 0) == 0:
                saved_by_spin.pop(-S, None)
        for ie, h_arr in uses:
            outs[ie] += grid.hl_in(h_arr) * Q_in
    if n < n_out:
        small, outs = outs, [np.zeros((n_out, n_out), complex) for _ in ests]
        for o, x in zip(outs, small):
            _scatter(o, x, n_pos, n_neg)
    return outs if many else outs[0]


def _flat_response_nodes(Lo, Hi, dense=40, ratio=1.1, step=40):
    """Multipoles at which flat_response evaluates the flat-sky response: every L from Lo to Lo + dense, then spaced
    by about `ratio`, at most `step`, up to Hi (included)."""
    Ls = list(range(Lo, min(Hi, Lo + dense) + 1))
    x = float(max(Ls[-1], 1))
    while Ls[-1] < Hi:
        x *= ratio
        Ls.append(min(Hi, Ls[-1] + step, max(Ls[-1] + 1, int(round(x)))))
    return np.array(Ls)


def _h_groups(est):
    """The terms of est grouped by the shape of |h_L| (proportional within a group): list of (terms, |h|) with
    the |h| of the largest term of each group, e.g. one group for a lensing estimator and two for a bias-hardened
    one (lensing and the subtracted field).  qe_flat interpolates each h linearly in |L| - shift."""
    groups = []
    for tm in est.terms:
        h = np.abs(np.atleast_1d(np.asarray(tm.h, complex)))
        for g in groups:
            ref = g[1]
            if len(ref) == len(h) and ref.any() and h.any():
                c = np.dot(h, ref) / np.dot(ref, ref)
                if np.max(np.abs(h - c * ref)) <= 1e-10 * h.max():
                    g[0].append(tm)
                    if h.max() > ref.max():
                        g[1] = h
                    break
        else:
            groups.append([[tm], h])
    return [(g[0], g[1]) for g in groups]


def _response_interpolant(Ln, Rn, shift, h=None):
    """Shape-preserving interpolant of the response Rn at the multipoles Ln (|L| = Ln + shift), as a function of
    t = |L| - shift: monotone cubic (PCHIP) in log |R / h(t)| against log |L| where R has one sign (the steep
    low-L power law of a lensing response, R / h ~ |L|^3, is then interpolated almost exactly), otherwise in R
    itself.  h: the multipole weight common to a group of terms (_h_groups), which qe_flat interpolates
    linearly in t (so that it vanishes linearly towards t = 0 for lensing), or None."""
    from scipy.interpolate import PchipInterpolator
    Ln, Rn = np.asarray(Ln, float), np.asarray(Rn)
    if np.iscomplexobj(Rn):
        re, im = _response_interpolant(Ln, Rn.real, shift, h), _response_interpolant(Ln, Rn.imag, shift, h)
        return lambda t: re(t) + 1j * im(t)
    if h is not None:
        hn = _interp(h, Ln, band=False) if len(h) > 1 else np.full(len(Ln), float(h[0]))
        ok = hn > 0
        if not np.any(ok):
            return lambda t: np.zeros(np.shape(t), Rn.dtype)
        inner = _response_interpolant(Ln[ok], Rn[ok] / hn[ok], shift)
        if len(h) == 1:
            return lambda t: float(h[0]) * inner(t)
        return lambda t: _interp(h, np.asarray(t, float), band=False) * inner(t)
    if len(Ln) == 0:
        return lambda t: np.zeros(np.shape(t), Rn.dtype)
    use = (Ln + shift > 0) & (Rn != 0)
    sgn = np.sign(Rn[use])
    if len(sgn) >= 2 and np.all(sgn == sgn[0]):
        f = PchipInterpolator(np.log(Ln[use] + shift), np.log(np.abs(Rn[use])), extrapolate=True)

        def interp(t):
            u = np.asarray(t, float) + shift
            return np.where(u > 0, sgn[0] * np.exp(f(np.log(np.where(u > 0, u, 1.0)))), 0.0)
        return interp
    if len(Ln) == 1:
        return lambda t: np.full(np.shape(t), Rn[0])
    return PchipInterpolator(Ln, Rn, extrapolate=True)


def _spherical_response(rec, t, shift, low=40):
    """The spherical response rec.response() at t = |L| - shift: exact at integer t, linear between them above t = low,
    and below it _response_interpolant (a linear response between the integers is 10% too high at |L| = 2 for
    lensing with shift = 1/2)."""
    R = np.asarray(rec.response())
    out = _interp(R, t, band=False)
    n = np.round(t)
    sel = (t >= 0) & (t < min(low, len(R) - 1)) & (np.abs(t - n) > 1e-9)
    if np.any(sel):
        groups = _h_groups(rec.est)
        m = min(low + 2, len(R))
        f = _response_interpolant(np.arange(m), R[:m], shift, groups[0][1][:m] if len(groups) == 1 else None)
        out[sel] = f(t[sel])
    return out


def flat_response(dl=4.0, dense=40, ratio=1.1, step=40):
    """A `response` callable for normalize_flat, mc_rdn0_flat and mc_n1_flat: the flat-sky (continuum) response of the
    reconstruction, FlatSkyBiases.response with the same shift, at |L| - shift.  It is evaluated at the `dense`
    multipoles from just below the smallest nonzero |L| of the lattice and then at multipoles spaced by about
    `ratio` (at most `step`, and closer towards 2 lmax) up to Lmax (or the largest |L| of the lattice), with
    radial nodes spaced by dl (FlatSkyBiases.response).  Over the dense nodes it is interpolated to each |L| of the lattice
    with a monotone cubic in log(R / h) against log |L| (for each group of terms with the same h) (_response_interpolant), and above them it is the spherical response times the interpolated
    flat/spherical ratio, which is within a few 1e-4 of one (about 1% where the lowest CMB multipoles dominate, as for
    temperature amp and tau with lmin = 2).  The flat response differs from the spherical one of the same multipole at low L (for
    temperature at lmax = 3000 by a factor 2.3 at L = 1, 26% at L = 2, 1.2% at L = 10 and 0.14% at L = 30), which
    matters for boxes with lattice spacing 2 pi / box of a few multipoles.  Neither accounts for the discreteness
    of the lattice sums: for temperature at lmax = 3000 the response of the actual lattice differs from the
    continuum by 0.1-0.4% (10 degree box) and up to 0.5% at its lowest mode (20 degrees), and by more for coarse
    lattices; calibrate with simulations (the cross-spectrum with the input) for that.  The interpolant of each
    reconstruction, lattice and shift is computed once and kept as long as the reconstruction: per callable, or for response="flat"
    for all calls."""
    dl, dense, step, ratio = float(dl), int(dense), int(step), float(ratio)
    if not dl > 0:
        raise ValueError("dl must be positive")
    if dense < 0 or step < 1 or not ratio > 1:
        raise ValueError("need dense >= 0, step >= 1 and ratio > 1")
    cache = weakref.WeakKeyDictionary()

    def response(rec, n, box, shift):
        from .biases import FlatSkyBiases
        need = ("est", "Ctot", "Cresp", "Lmax", "field")
        if not all(hasattr(rec, k) for k in need):
            raise TypeError("flat_response needs a Reconstruction (with est, Ctot, Cresp, Lmax and field)")
        lx, ly = lgrid(n, box)
        t = np.hypot(lx, ly) - shift
        key = (int(n), float(box), float(shift))
        try:
            tables = cache.setdefault(rec, {})
        except TypeError:              # a stand-in for a Reconstruction without a hash or weak references
            tables = {}
        hit = tables.get(key)
        if hit is None:
            # only the multipoles that the lattice samples: from below its smallest nonzero |L| to Lmax, and L = 0
            # for the mode L = 0 when shift <= 0 (where normalize_flat keeps it)
            Lo = int(max(0, min(np.floor(2 * np.pi / box - shift) - 1, rec.Lmax)))
            Hi = int(min(rec.Lmax, np.ceil(t.max()) + 1))
            Hi = max(Hi, Lo)
            fb = FlatSkyBiases(rec.est, rec.est, rec.Ctot, rec.Cresp, shift=shift, Cperp=getattr(rec, "Cperp", None),
                               Clen=getattr(rec, "Clen", None), Lmax=rec.Lmax)
            Ln = _flat_response_nodes(Lo, Hi, dense, ratio, step)
            # more nodes towards 2 lmax, where the response falls to zero and the flat/spherical ratio changes
            E, d, extra = 2 * int(rec.est.lmax), 1.0, []
            while d < 0.2 * E:
                extra.append(E - int(round(d)))
                d = max(d * 1.1, d + 1)
            Ln = np.unique(np.concatenate([Ln, [L for L in extra if Lo + dense < L <= Hi]])).astype(int)
            Rn = _real_if_close(fb.response(Ln, field=rec.field, dl=dl))
            R0 = None
            if shift <= 0:
                R0 = Rn[0] if Ln[0] == 0 else _real_if_close(fb.response([0], field=rec.field, dl=dl))[0]
            # below the end of the dense nodes the interpolant of the flat response itself; above it the
            # spherical response (linear between integer L) times the smooth flat/spherical ratio (1 to a few 1e-4
            # except near 2 lmax), which follows the structure that the sparse nodes would miss
            Ls_ = min(Hi, Lo + dense)
            low = Ln <= Ls_
            groups = _h_groups(rec.est)
            if len(groups) == 1:
                lowf = _response_interpolant(Ln[low], Rn[low], shift, groups[0][1])
            else:
                # terms with different h (e.g. bias hardening): each group's response interpolated with its own h
                from ..estimators import Estimator
                parts = [_response_interpolant(
                    Ln[low], _real_if_close(fb.response(Ln[low], est=Estimator(terms, rec.est.F, field=rec.field),
                                                          field=rec.field, dl=dl)), shift, h)
                         for terms, h in groups]
                lowf = (lambda ps: (lambda tt: sum(p(tt) for p in ps)))(parts)
            Rs = np.asarray(rec.response())
            hi_n = (Ln >= Ls_) & (np.abs(Rs[Ln]) > 0)
            if np.count_nonzero(hi_n) >= 2:
                from scipy.interpolate import PchipInterpolator
                qr = Rn[hi_n] / Rs[Ln[hi_n]]
                qf = (PchipInterpolator(Ln[hi_n], qr.real) if not np.iscomplexobj(qr) else
                      (lambda a, b: (lambda x: a(x) + 1j * b(x)))(PchipInterpolator(Ln[hi_n], qr.real),
                                                                  PchipInterpolator(Ln[hi_n], qr.imag)))
                L1, L2 = float(Ln[hi_n][0]), float(Ln[hi_n][-1])

                # Spherical support can end before the continuum convolution does, especially
                # for parity-odd estimators. Interpolate the continuum samples past the join.
                tail = Ln >= L2
                direct_tail = (PchipInterpolator(Ln[tail], Rn[tail].real, extrapolate=False)
                               if np.count_nonzero(tail) > 1 else None)
                imag_tail = (PchipInterpolator(Ln[tail], Rn[tail].imag, extrapolate=False)
                             if direct_tail is not None and np.iscomplexobj(Rn) else None)

                def f(tt, lowf=lowf, qf=qf, Rs=Rs, L1=L1, L2=L2,
                      direct_tail=direct_tail, imag_tail=imag_tail):
                    tc = np.clip(tt, L1, L2)
                    mid = _interp(Rs, tt, band=False) * qf(tc)
                    out = np.where(tt <= L1, lowf(np.minimum(tt, L1)), mid)
                    if direct_tail is not None:
                        t_tail = np.maximum(tt, L2)
                        v = direct_tail(t_tail)
                        if imag_tail is not None:
                            v = v + 1j * imag_tail(t_tail)
                        out = np.where(tt > L2, v, out)
                    return out
            else:
                f = lowf
            hit = tables[key] = (f, R0, float(Ln[-1]))
        f, R0, Lend = hit
        out = f(np.minimum(t, Lend))          # (beyond the last node: modes that normalize_flat drops)
        if R0 is not None:
            out = np.where(np.hypot(lx, ly) == 0, R0, out)
        return out

    response.continuum = True             # (of all modes to lmax, not only those of the lattice)
    return response


_FLAT_RESPONSE = flat_response()          # that of response="flat"


def _resolve_response(response):
    if isinstance(response, str):
        if response != "flat":
            raise ValueError(f"response must be None, 'flat' or a callable, not {response!r}")
        return _FLAT_RESPONSE
    return response


def _check_lattice(rec, n, box, shift):
    """Warn when the modes of an (n, n) lattice stop below the multipoles of the filter: the estimate then lacks modes
    that the continuum response counts."""
    top = max((np.flatnonzero(u)[-1] for u in _used_fields([rec.est]) if np.any(u)), default=0)
    lat = ((n - 1) // 2) * 2 * np.pi / box
    if lat < top + shift:
        warnings.warn(f"the {n} x {n} lattice of the {np.degrees(box):.3g} degree box reaches |l| = {lat:.0f} along the axes, "
                      f"below the estimator's lmax = {top}: the normalized estimate is too small (use n >= "
                      f"{2 * int(np.ceil((top + shift) * box / (2 * np.pi))) + 1}, or a response of the lattice)",
                      UserWarning, stacklevel=3)


def normalize_flat(rec, xbar, box, norm="kappa", shift=0.5, response=None):
    """Normalized estimate on the (n, n) Fourier grid from the unnormalized xbar of qe_flat for the Reconstruction
    rec: xbar(L) / R at |L| - shift (the response rec.response(), interpolated), times L(L+1)/2 for norm="kappa"
    (default; sqrt(L(L+1)) for "deflection", 1 for "phi") for lensing and curl; zero where the response vanishes or beyond rec.Lmax.  The default
    uses the spherical convention. Unit response on the box requires response(rec, n, box, shift) returning
    the response of the actual lattice as an (n, n) array; response="flat" (or flat_response()) uses the flat-sky
    response, which is close to it. A spherical noise curve is only an approximation."""
    from ..reconstruction import field_norm
    response = _resolve_response(response)
    xbar = np.asarray(xbar)
    if response is None or getattr(response, "continuum", False):
        _check_lattice(rec, xbar.shape[0], box, shift)
    lx, ly = lgrid(xbar.shape[0], box)
    t = np.hypot(lx, ly) - shift
    r = (_spherical_response(rec, t, shift) if response is None else
         np.asarray(response(rec, xbar.shape[0], box, shift)))
    if r.shape != xbar.shape or not np.isfinite(r).all():
        raise ValueError("expected a finite response on the same grid as xbar")
    ok = (t >= 0) & (t < rec.Lmax + 0.5) & (np.abs(r) > 0)
    f = field_norm(np.where(ok, t, 1.0), norm, rec.field)
    return np.where(ok, xbar * f / np.where(ok, r, 1.0), 0.0)


def _pair_power_flat(rec, box, edges, norm, shift, nthreads, cache, response, splits=False, mf=None):
    """power(X, Y, sx, sy), the band (cross-)powers (annular_power) of the normalized symmetrized estimates of two
    skies for a Reconstruction or CrossReconstruction, store(X), a new leg-map store for the sky X (None without
    cache), and centres(), the mean multipoles of the annuli (after a call of power).
    splits: each sky is a sequence of splits, and the power is that of maps._split_power."""
    cross = hasattr(rec, "a") and hasattr(rec, "b")
    a, b = (rec.a, rec.b) if cross else (rec, rec)
    own = cross and getattr(rec, "separate_maps", False)
    response = _resolve_response(response)          # one table per reconstruction for all simulations
    Lmax = max(a.Lmax, b.Lmax)
    if np.max(edges) > min(a.Lmax, b.Lmax) + 0.5:
        raise ValueError(f"the annuli reach {np.max(edges):g}, beyond Lmax = {min(a.Lmax, b.Lmax)} of the reconstruction, where the "
                         "normalized estimate is zero")
    grids = {}
    sizes = set()
    mf = None if mf is None else _mean_field_pair(mf)

    def estimate(i, X, Y, sx, sy):
        r = (a, b)[i]
        if own:                       # the skies are pairs: the data maps of a, those of b
            if len(X) != 2 or len(Y) != 2:
                raise ValueError("the data maps of the two reconstructions differ (noise_cross): each sky must be a pair (sky for the "
                                 "first, sky for the second), each (T, E, B)")
            X, Y = X[i], Y[i]
        flat = [m for x in X for m in (x if isinstance(x, (tuple, list)) else (x,)) if m is not None]
        n = np.shape(flat[0])[0]
        sizes.add(n)
        if len(sizes) != 1:
            raise ValueError("all simulations must use the same lattice")
        if (r.lmax, n) not in grids:
            grids[r.lmax, n] = FlatGrid(n, box, r.lmax, Lmax, shift=shift, nthreads=nthreads)
        legs = None if sx is None else tuple(s.setdefault((r.lmax, own and i), ({}, {})) for s in (sx, sy))
        x = qe_flat(r, *X, box, Lmax=Lmax, shift=shift, nthreads=nthreads, fields2=Y, grid=grids[r.lmax, n],
                    _legs=legs)
        return normalize_flat(r, x, box, norm, shift, response)

    def both(X, Y, sx, sy):
        xa = estimate(0, X, Y, sx, sy)
        if mf is None and a is b and not own:
            return (xa,)
        xb = xa if a is b and not own else estimate(1, X, Y, sx, sy)
        if mf is not None and any(m.shape != np.shape(xa) for m in mf):
            raise ValueError(f"the mean fields must be on the lattice of the estimates, with the shape {np.shape(xa)}")
        return (xa, xb) if mf is None else (xa - mf[0], xb - mf[1])

    Lc = []

    def bands(x):
        L, p = annular_power(x[0], box, edges, b=x[1] if len(x) > 1 else None, shift=shift)
        Lc[:] = [L]
        return p

    def power(X, Y, sx, sy):
        return _split_power(both, bands, X, Y, sx, sy) if splits else bands(both(X, Y, sx, sy))

    def store(X):
        # leg maps of one sky, by the lmax of the grid they are on (and the estimator, when the data maps differ)
        return None if not cache else [{} for _ in X] if splits else {}

    return power, store, lambda: Lc[0]


def mean_field_flat(rec, sims, box, norm="kappa", shift=0.5, nthreads=None, response=None, splits=False):
    """Monte Carlo mean field on a periodic box, the flat-sky counterpart of maps.mean_field: the means of the normalized
    estimates (qe_flat, normalize_flat) over the two halves of the simulations sims (T, E, B); splits=True: of the estimates
    from two different splits, each simulation a sequence of splits."""
    if not hasattr(rec, "est"):
        raise TypeError("mean_field_flat is for a Reconstruction: call it for each side of a cross-spectrum")
    response, grids = _resolve_response(response), {}

    def qe(s):
        n = next(np.shape(m)[0] for f in s if f is not None for m in (f if isinstance(f, (tuple, list)) else (f,)) if m is not None)
        if n not in grids:
            grids[n] = FlatGrid(n, box, rec.lmax, rec.Lmax, shift=shift, nthreads=nthreads)
        x = qe_flat(rec, *s, box, Lmax=rec.Lmax, shift=shift, nthreads=nthreads, grid=grids[n])
        return normalize_flat(rec, x, box, norm, shift, response)
    return _mean_halves(_split_mean(qe, s) if splits else qe(s) for s in sims)


def split_power_flat(rec, splits, box, edges, norm="kappa", shift=0.5, nthreads=None, cache=True, response=None,
                     mean_field=None):
    """Band powers of a reconstruction without noise bias, from at least 4 splits (T, E, B) of the data on a periodic box
    with independent noise, the flat-sky counterpart of maps.split_power (which has the details).  Returns the mean multipoles
    of the annuli and the band powers."""
    splits = list(splits)
    power, store, centres = _pair_power_flat(rec, box, edges, norm, shift, nthreads, cache, response, splits=True, mf=mean_field)
    s = store(splits)
    p = power(splits, splits, s, s)
    return centres(), p


def mc_rdn0_flat(rec, data, sims, box, edges, norm="kappa", shift=0.5, nthreads=None, cache=True, response=None,
                 splits=False):
    """Monte Carlo realization-dependent N0 on a periodic box, the flat-sky counterpart of maps.mc_rdn0: band powers
    (annular_power in the annuli `edges`) of 4 <C[d, S]> - 2 <C[S, S']>, where C[X, Y] is the power (for rec =
    a.cross(b) the cross-power) of the normalized symmetrized estimates of skies X and Y (qe_flat with fields2,
    normalize_flat).  rec: a Reconstruction or CrossReconstruction; data: the data (T, E, B), (n, n) Fourier arrays;
    sims: an iterable of pairs (S, S') of independent simulations (T, E, B) with the model spectra (e.g.
    gaussian_teb(rec.Ctot, n, box)).  Returns the mean multipoles of the annuli, the mean over pairs and its standard
    error. Compare with FlatSkyBiases.RDN0u using the same normalization and converged mode sampling.
    response is passed to normalize_flat.
    cache: keep the leg maps of the data and of the simulations of a pair over the three products (as maps.mc_rdn0).
    splits=True: the RDN0 of split_power_flat: the data and every simulation are sequences of the same number of splits."""
    if splits:
        data = list(data)
    power, store, centres = _pair_power_flat(rec, box, edges, norm, shift, nthreads, cache, response, splits)

    mean, err = _mean_err(_rdn0_samples(power, store, data, sims, splits))
    return centres(), mean, err


def mc_n1_flat(rec, same, diff, box, edges, norm="kappa", shift=0.5, nthreads=None, cache=True, group=1, response=None):
    """Monte Carlo N1 on a periodic box, the flat-sky counterpart of maps.mc_n1: band powers (annular_power in the
    annuli `edges`) of 2 <C[S_phi, S'_phi]> - 2 <C[S, S']>, with C[X, Y] as in mc_rdn0_flat.  same: an iterable of
    pairs (S_phi, S'_phi) of simulations (T, E, B), (n, n) Fourier arrays, lensed by the same phi with independent
    unlensed CMB and noise; diff: as many pairs with independent lenses as well; group: the number of consecutive
    pairs of each list that give one estimate and share the leg maps of skies passed as the same objects (2 when
    X_ak = lens(u_k, phi_a) + n_k are paired as same = (X_11, X_12), (X_21, X_22), diff = (X_11, X_22),
    (X_21, X_12), which cancels the Gaussian part of the power).  Returns the mean multipoles of the annuli, the
    mean over groups and its standard error. response is passed to normalize_flat. A continuum comparison needs
    the same normalization, flat N1 and the pair bias at second order. rec.N1() uses spherical low-L rows."""
    power, store, centres = _pair_power_flat(rec, box, edges, norm, shift, nthreads, cache, response)
    mean, err = _mean_err(_n1_samples(power, store, same, diff, group))
    return centres(), mean, err
