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


def qe_flat(est, T, E, B, box, Lmax=None, shift=0.5, nthreads=None):
    """Unnormalized estimator xbar(L) of `est` for the Fourier coefficients T, E, B ((n, n) arrays, module docstring;
    unused fields may be zeros) of a box of side `box` radians.  `est` may be a list of estimators with the same
    lmax (then a list is returned; leg maps and identical products are shared, e.g. lensing gradient and curl).
    Returns xbar on the same (n, n) Fourier grid, zero for |L| > Lmax + shift (default Lmax = 2 lmax)."""
    many = isinstance(est, (list, tuple))
    ests = list(est) if many else [est]
    lmax = ests[0].lmax
    if any(e.lmax != lmax for e in ests):
        raise ValueError("the estimators must have the same lmax")
    Lmax = 2 * lmax if Lmax is None else int(Lmax)
    nt = nthreads or config.NTHREADS
    n = np.shape(T)[0]
    if np.shape(T) != (n, n) or np.shape(E) != (n, n) or np.shape(B) != (n, n):
        raise ValueError("T, E, B must be (n, n) arrays")
    dk = 2 * np.pi / box
    # grid for the products: Nyquist above (2 (lmax + shift + 1) + Lmax + shift) / 2 so that no product mode aliases
    # into |L| <= Lmax + shift, and at least the input grid
    need = int(np.ceil((2 * (lmax + shift + 1) + Lmax + shift + 1) / dk)) + 1
    m = max(n, ducc0.fft.good_size(need))
    m += m % 2
    lx, ly = lgrid(m, box)
    ll = np.hypot(lx, ly)
    t = ll - shift
    e = np.where(ll > 0, (lx + 1j * ly) / np.where(ll > 0, ll, 1.0), 1.0)
    # embed the input modes in the product grid
    kin = np.fft.fftfreq(n, 1.0 / n).astype(int) % m
    X = {}
    for c, a in spin_components(T, E, B).items():
        Xm = np.zeros((m, m), complex)
        Xm[np.ix_(kin, kin)] = a
        if n % 2 == 0:              # the Nyquist row/column of the input is ambiguous in sign: drop it
            Xm[(n // 2) % m, :] = Xm[(-n // 2) % m, :] = 0
            Xm[:, (n // 2) % m] = Xm[:, (-n // 2) % m] = 0
        X[c] = Xm
    dx = box / m
    cache_w, maps_, prods = {}, {}, {}

    def wl(spec):
        k = np.asarray(spec).tobytes()
        if k not in cache_w:
            cache_w[k] = _interp(spec, t)
        return cache_w[k]

    def leg_key(e_, leg):
        return (leg.s,) + tuple((b, np.asarray(w).tobytes()) for b, w in sorted(e_.cW(leg).items()))

    def leg_map(e_, leg):
        k = leg_key(e_, leg)
        if k not in maps_:
            a = sum(wl(w) * X[b] for b, w in e_.cW(leg).items()) if e_.cW(leg) else np.zeros((m, m), complex)
            a = a * (1j ** (-leg.s)) * e ** leg.s
            maps_[k] = ducc0.fft.c2c(a, axes=(0, 1), forward=False, inorm=0, nthreads=nt) / box ** 2
        return maps_[k]

    keep = t < Lmax + 0.5
    outs = []
    for e_ in ests:
        out = np.zeros((m, m), complex)
        for tm in e_.terms:
            k = (tm.S, leg_key(e_, tm.A), leg_key(e_, tm.B))
            if k not in prods:
                P = ducc0.fft.c2c(leg_map(e_, tm.A) * leg_map(e_, tm.B), axes=(0, 1), forward=True, nthreads=nt)
                prods[k] = P * dx ** 2 * (1j ** tm.S) * np.conj(e) ** tm.S
            h = _interp(np.asarray(tm.h)[:Lmax + 1], t, band=False)
            out += np.where(keep, h, 0) * prods[k]
        outs.append(out[np.ix_(kin, kin)])
    return outs if many else outs[0]
