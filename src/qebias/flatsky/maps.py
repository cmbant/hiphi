"""
Map-level evaluation of separable quadratic estimators (estimators.Estimator) on a periodic flat-sky box, with FFTs:
the flat-sky counterpart of qebias.maps.qe_alm, in the conventions of FlatSkyBiases (flatsky.biases).

Box of side `box` (radians) with n x n pixels of side dx = box / n; Fourier modes l = 2 pi k / box (numpy FFT
ordering, axes (x, y)); coefficients X(l) = dx^2 sum_n X(n) exp(-i l.n), so that <X(l) conj(X(l'))> = box^2
delta_ll' C_l and X(n) = box^-2 sum_l X(l) exp(i l.n).  Sky spin components _0X = T, _{+-2}X = -(E +- i B), and the
spin-s harmonic _sE_l(n) = i^{-s} exp(i s phi_l) exp(i l.n).  A full-sky multipole l is the wavenumber |l| = l +
shift (shift = 1/2), with spectra interpolated linearly in l and a band [l0, l1] of nonzero values covering
|l| in [l0 - 1/2 + shift, l1 + 1/2 + shift) (as FlatSkyBiases).

  leg A(n) = box^-2 sum_l sum_b cW^b_A(|l|) X_b(l) _sE_l(n)          (cW = leg weights times the filter, Estimator.cW)
  term d(L) = dx^2 sum_n conj(_SE_L(n)) A(n) B(n),  S = s_A + s_B,   xbar(L) = sum_terms h(|L|) d(L).

With <xbar(L) conj(ybar(L))> = box^2 N_L for the unnormalized power N_L of FlatSkyBiases (N0u, response, ...).
Products are evaluated on a grid fine enough to avoid aliasing into |L| <= Lmax.
"""
import numpy as np
import ducc0

from .. import config
from ..estimators import COMPS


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


def spin_components(T, E, B):
    """Fourier coefficients of the spin components {0: T, 2: -(E + iB), -2: -(E - iB)}."""
    return {0: np.asarray(T, complex), 2: -(np.asarray(E) + 1j * np.asarray(B)),
            -2: -(np.asarray(E) - 1j * np.asarray(B))}


def gaussian_teb(C, n, box, rng=None, shift=0.5):
    """Fourier coefficients (T, E, B), (n, n) arrays in the module conventions, of a Gaussian realization on a
    periodic box of side `box` radians of the TEB spectra C ((lmax + 1, 3, 3), e.g. Reconstruction.Ctot), zero above
    lmax; rng: a numpy Generator or seed."""
    rng = np.random.default_rng(rng)
    C = np.asarray(C, float)
    lx, ly = lgrid(n, box)
    t = np.hypot(lx, ly) - shift
    M = np.empty((n, n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            M[..., i, j] = M[..., j, i] = _interp(np.append(C[:, i, j], 0.0), t, band=False) * (t < len(C) - 0.5)
    w, v = np.linalg.eigh(M)
    S = np.einsum("...ik,...k,...jk->...ij", v, np.sqrt(np.clip(w, 0, None)), v)      # symmetric square root
    W = np.stack([np.fft.fft2(rng.normal(size=(n, n))) for _ in range(3)], axis=-1) * (box / n)   # <|W|^2> = box^2
    X = np.einsum("...ij,...j->...i", S, W)
    return X[..., 0], X[..., 1], X[..., 2]


def annular_power(a, box, edges, b=None, shift=0.5):
    """Band powers box^-2 <Re a conj(b)> (b = a by default) of Fourier arrays in annuli edges[i] <= |l| - shift <
    edges[i + 1]: returns (mean multipole of each annulus, band power); annular_average gives the prediction from a
    spectrum (e.g. FlatSkyBiases.N0u on a grid of multipoles)."""
    n = np.shape(a)[0]
    lx, ly = lgrid(n, box)
    t = (np.hypot(lx, ly) - shift).ravel()
    p = (np.asarray(a) * np.conj(a if b is None else b)).real.ravel() / box ** 2
    k = np.digitize(t, edges) - 1
    ok = (k >= 0) & (k < len(edges) - 1)
    cnt = np.bincount(k[ok], minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.bincount(k[ok], t[ok], len(edges) - 1) / cnt, np.bincount(k[ok], p[ok], len(edges) - 1) / cnt)


def annular_average(spec, n, box, edges, shift=0.5):
    """Band averages over the modes of the annuli of annular_power of the real part of a spectrum given at the
    multipoles 0, 1, ... (linear interpolation in |l| - shift): the prediction for the band powers of annular_power."""
    lx, ly = lgrid(n, box)
    t = (np.hypot(lx, ly) - shift).ravel()
    spec = np.asarray(spec)
    v = np.interp(t, np.arange(len(spec)), spec.real)
    k = np.digitize(t, edges) - 1
    ok = (k >= 0) & (k < len(edges) - 1)
    cnt = np.bincount(k[ok], minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(k[ok], v[ok], len(edges) - 1) / cnt


def qe_flat(est, T, E, B, box, Lmax=None, shift=0.5, nthreads=None, fields2=None):
    """Unnormalized estimator xbar(L) of `est` (an Estimator or a Reconstruction) for the Fourier coefficients T, E,
    B ((n, n) arrays, module docstring; unused fields may be None) of a box of side `box` radians.  fields2 =
    (T2, E2, B2): the symmetrized estimator of two different skies X, Y (each term h [A(X) B(Y) + A(Y) B(X)] / 2),
    the usual one for Y = X.  `est` may be a list of estimators with the same lmax (then a list is returned; leg
    maps and identical products are shared, e.g. lensing gradient and curl).
    Returns xbar on the same (n, n) Fourier grid, zero for |L| >= Lmax + 0.5 + shift (default: the estimator's
    Lmax, the length of its h_L)."""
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
    nt = nthreads or config.NTHREADS
    skies = [(T, E, B)]
    if fields2 is not None:
        if len(fields2) != 3:
            raise ValueError("fields2 must be (T2, E2, B2)")
        skies.append(tuple(fields2))
    shapes = {np.shape(a) for sky in skies for a in sky if a is not None}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2 or len(set(next(iter(shapes)))) != 1:
        raise ValueError("T, E, B (and fields2) must be (n, n) arrays (or None)")
    n = next(iter(shapes))[0]
    skies = [tuple(np.zeros((n, n), complex) if a is None else a for a in sky) for sky in skies]
    dk = 2 * np.pi / box
    # grid for the products: Nyquist above (2 (lmax + shift + 1) + Lmax + shift) / 2 so that no product mode aliases
    # into |L| <= Lmax + shift, and at least the input grid
    need = int(np.ceil((2 * (lmax + shift + 1) + Lmax + shift + 1) / dk)) + 1
    m = 2 * ducc0.fft.good_size((max(n, need) + 1) // 2)        # even and FFT-friendly
    lx, ly = lgrid(m, box)
    ll = np.hypot(lx, ly)
    t = ll - shift
    e = np.where(ll > 0, (lx + 1j * ly) / np.where(ll > 0, ll, 1.0), 1.0)
    # embed the input modes in the product grid
    kin = np.fft.fftfreq(n, 1.0 / n).astype(int) % m
    Xs = []
    for sky in skies:
        X = {}
        for c, a in spin_components(*sky).items():
            Xm = np.zeros((m, m), complex)
            Xm[np.ix_(kin, kin)] = a
            if n % 2 == 0:              # the Nyquist row/column of the input is ambiguous in sign: drop it
                Xm[(n // 2) % m, :] = Xm[(-n // 2) % m, :] = 0
                Xm[:, (n // 2) % m] = Xm[:, (-n // 2) % m] = 0
            X[c] = Xm
        Xs.append(X)
    dx = box / m
    cache_w, maps_, prods = {}, {}, {}

    def wl(spec):
        k = np.asarray(spec).tobytes()
        if k not in cache_w:
            cache_w[k] = _interp(spec, t)
        return cache_w[k]

    def leg_key(e_, leg):
        return (leg.s,) + tuple((b, np.asarray(w).tobytes()) for b, w in sorted(e_.cW(leg).items()))

    def leg_map(e_, leg, i=0):
        k = (i,) + leg_key(e_, leg)
        if k not in maps_:
            a = sum(wl(w) * Xs[i][b] for b, w in e_.cW(leg).items()) if e_.cW(leg) else np.zeros((m, m), complex)
            a = a * (1j ** (-leg.s)) * e ** leg.s
            maps_[k] = ducc0.fft.c2c(a, axes=(0, 1), forward=False, inorm=0, nthreads=nt) / box ** 2
        return maps_[k]

    def product(e_, tm):
        if len(Xs) == 1:
            return leg_map(e_, tm.A) * leg_map(e_, tm.B)
        return 0.5 * (leg_map(e_, tm.A, 0) * leg_map(e_, tm.B, 1) + leg_map(e_, tm.A, 1) * leg_map(e_, tm.B, 0))

    # terms with the same spin S and h are summed before one FFT; identical groups of different estimators share it
    outs = []
    for e_ in ests:
        groups = {}
        for tm in e_.terms:
            h_arr = np.asarray(tm.h)[:Lmax + 1]
            if len(h_arr) == 0:
                continue
            groups.setdefault((tm.S, h_arr.tobytes()), [h_arr, []])[1].append(tm)
        out = np.zeros((m, m), complex)
        for (S, _), (h_arr, terms) in groups.items():
            k = (S, tuple(sorted((leg_key(e_, tm.A), leg_key(e_, tm.B)) for tm in terms)))
            if k not in prods:
                P = ducc0.fft.c2c(sum(product(e_, tm) for tm in terms), axes=(0, 1), forward=True, nthreads=nt)
                prods[k] = P * dx ** 2 * (1j ** S) * np.conj(e) ** S
            h = _interp(h_arr, t, band=False)
            out += np.where(t < len(h_arr) - 0.5, h, 0) * prods[k]
        outs.append(out[np.ix_(kin, kin)])
    return outs if many else outs[0]
