"""Derivatives of the flat-sky N1 with respect to the CMB response spectra at every multipole.

At one multipole L, N1 is a sum over l1 and l3 of (function of l1) x (function of l3) x L'_i L'_j C^phiphi(|L' = l1 -
l3|) (biases.FlatSkyBiases), of second order in the vectors A_i(l) = l_i C(l) + (l_perp)_i C_perp(l).  Its derivative in
A_i(l1) is a convolution of the functions of l3 with the lens kernel, evaluated at l1.  So a fixed number of FFTs for
each L (8 for each pair of sky components: 4 for T, 16 for EB and 36 for TEB, in units of a complex one) has the
derivatives in all the spectra at all the multipoles, as sums over the points of the grid with the weights of the linear
interpolation of the spectra.  It is the exact derivative of FlatSkyBiases.N1u_points."""
from concurrent.futures import ThreadPoolExecutor

import ducc0
import numpy as np
from scipy.interpolate import CubicSpline

from ..estimators import _TEB_INDEX as SPECTRA
from ..estimators import COMPS, _check_spectra_keys, _spin_basis, lens_lmax


def _fields(fb, L, p1, p2, perm, est, A2):
    """G (na, na, npts) of the estimator est symmetrized in its two legs, and sum_b G^{cb} A2_j^{bd}, j = x, y"""
    G = fb._G(est, L, p1, p2)
    G = 0.5 * (G + np.swapaxes(fb._G(est, L, p2, p1) if perm is None else G[:, :, perm], 0, 1))
    return G, np.einsum("cbp,jbdp->jcdp", G, A2)


class _Convolution:
    """Convolution of functions on the grid points idx with the lens kernel K (3, n, n), using that the points fill only
    part of the rows."""

    def __init__(self, K, idx, n, nt):
        self.K, self.idx, self.n, self.nt = K, idx, n, nt
        rows = np.unique(idx // n)
        lo, hi = rows[rows <= n // 2], rows[rows > n // 2]
        self.rows = [slice(r[0], r[-1] + 1) for r in (lo, hi) if len(r)]

    def _rows(self, a, forward):
        for r in self.rows:
            ducc0.fft.c2c(a[:, r], axes=(2,), forward=forward, nthreads=self.nt, out=a[:, r])

    def __call__(self, f, real):
        """W_ij * f_0 and sum_j W_ij * f_j, at the points: ((3, npts), (2, npts)) for f = (f_0, f_x, f_y)"""
        n, K, nt = self.n, self.K, self.nt
        a = np.zeros((3, n, n), float if real else complex)
        a.reshape(3, -1)[:, self.idx] = f
        if real:
            a = ducc0.fft.r2c(a, axes=(1, 2), forward=True, nthreads=nt)
            K = K[:, :, :n // 2 + 1]
        else:
            self._rows(a, True)
            ducc0.fft.c2c(a, axes=(1,), forward=True, nthreads=nt, out=a)
        b = np.empty((5,) + a.shape[1:], complex)
        for i in range(3):
            np.multiply(K[i], a[0], out=b[i])
        for i in range(2):
            np.multiply(K[i], a[1], out=b[3 + i])
            b[3 + i] += K[i + 1] * a[2]
        if real:
            b = ducc0.fft.c2r(b, axes=(1, 2), lastsize=n, forward=False, nthreads=nt)
        else:
            ducc0.fft.c2c(b, axes=(1,), forward=False, nthreads=nt, out=b)
            self._rows(b, False)
        b = b.reshape(5, -1)[:, self.idx]
        return b[:3], b[3:]


def n1_points(fb, Ls, clpp, dl=10.0, Lpmax=None, spectra=tuple(SPECTRA), bins=None, eps=1e-7):
    """Unnormalized N1 of the FlatSkyBiases fb at the multipoles Ls, and its derivatives with respect to C_l of the
    response spectra, l = 0..lmax: (N1 (len(Ls),), array (len(spectra), len(Ls), lmax + 1)), real for an auto-spectrum.
    The perpendicular spectra are held fixed.  Rows are sums over the points of a grid of spacing dl: single elements
    are noisy where a ring of unit width has few of them (l < dl^2), but not their sums with smooth changes of the
    spectra.  bins: a function that sums an array (n, lmax + 1) over l in bins, for the last axis."""
    from .biases import _refl2d, _spin_conj_sign
    if not np.isfinite(dl) or dl <= 0:
        raise ValueError("dl must be positive and finite")
    spectra = _check_spectra_keys(spectra)
    bins = bins or (lambda a: a)
    Ls = fb._check_out(Ls, fb.x, fb.y)
    Lp = lens_lmax(clpp, Lpmax, fb.lmax)
    cl = np.array(clpp[:Lp + 1], float)
    cl[0] = 0.0                                              # a lens monopole does not deflect
    same = fb.x is fb.y
    nl, na, act = fb.lmax + 1, len(fb.act), fb.act
    N1 = np.zeros(len(Ls), complex)
    out = np.zeros((len(spectra), len(Ls), bins(np.zeros((1, nl))).shape[1]), complex)
    if na == 0 or len(Ls) == 0:
        return N1.real if same else N1, out.real if same else out
    n = fb._grid_size(dl, Lp)
    K = fb._lens_kernel(cl, n, dl, eps=eps).real
    K = 0.5 * (K + _refl2d(K))                               # (in the Nyquist rows it is not even, as assumed here)
    norm = (dl ** 2 / (2 * np.pi) ** 2) ** 2
    neg, conj, self_pairs, canon = fb._n1_sym_info()
    all_pairs = [(c, d) for c in range(na) for d in range(na)]
    # TEB spectra to the spin basis
    M = [m[np.ix_(act, act)] for m in _spin_basis(spectra)]
    perp = fb.Cp is not None and np.any(fb.Cp[:, act][:, :, act])

    def side(gx, mx, gy, my, l1, u1, u2, conv, sig):
        """s_k[b, c] = l_i dN1/dA_i[b, c] of the fields of the first estimator, l the two vectors of l1 (l and
        l_perp)"""
        s = np.zeros((len(l1), na, na, gx.shape[-1]), complex)
        for half, prs in (((False, self_pairs), (True, canon)) if sig else ((False, all_pairs),)):
            t = np.zeros_like(s) if half else s
            for c, d in prs:
                ph = u1[c] * u2[d]
                f = np.stack([ph * gy[c, d], ph * my[0, c, d], ph * my[1, c, d]])
                if not np.any(f):
                    continue
                if sig and not half:                         # real, or imaginary
                    re = np.abs(f.real).max() >= np.abs(f.imag).max()
                    w, v = conv(f.real if re else f.imag, True)
                    ph = ph if re else -1j * ph              # (of the conjugate of 1j f)
                else:
                    w, v = (np.conj(x) for x in conv(f, False))
                for k, (lx, ly) in enumerate(l1):
                    w0, w1, v0 = ph * (lx * w[0] + ly * w[1]), ph * (lx * w[1] + ly * w[2]), ph * (lx * v[0] + ly * v[1])
                    for b in range(na):
                        t[k, b, c] += mx[0, b, d] * w0 + mx[1, b, d] * w1 - gx[b, d] * v0
            if half:
                s += t + sig * np.conj(t[:, neg][:, :, neg])
        return -4 * norm * s                                 # (the derivative in A(l2) is the same)

    workers = max(1, min(fb.nt, len(Ls), 8))                 # threads over L (few: each has its grids), then over FFTs

    def one(iL):
        L = Ls[iL]
        idx, p1, p2 = fb._points(L, dl, n)
        if len(idx) == 0:
            return
        ix, iy = idx // n, idx % n
        pos = np.full(n * n, -1, dtype=np.int64)
        pos[idx] = np.arange(len(idx))
        perm = pos[((-ix) % n) * n + ((-iy) % n)]            # the reflection l1 <-> l2
        if np.any(perm < 0) or (n % 2 == 0 and (np.any(ix == n // 2) or np.any(iy == n // 2))):
            perm = None
        C1 = fb._C(fb.Cg, p1)
        Cp1 = fb._C(fb.Cp, p1) if perp else None
        l1 = [(p1["x"], p1["y"])] + ([] if Cp1 is None else [(-p1["y"], p1["x"])])
        A = lambda C, Cp, p: (np.array([p["x"] * C, p["y"] * C])
                              + (0 if Cp is None else np.array([-p["y"] * Cp, p["x"] * Cp])))
        if perm is not None:
            A2 = A(C1, Cp1, p1)[..., perm]
        else:
            A2 = A(fb._C(fb.Cg, p2), None if Cp1 is None else fb._C(fb.Cp, p2), p2)
        gx, mx = _fields(fb, L, p1, p2, perm, fb.x, A2)
        gy, my = (gx, mx) if same else _fields(fb, L, p1, p2, perm, fb.y, A2)
        del A2
        if not np.any(gx) or not np.any(gy):
            return
        u1 = [np.conj(p1["e"]) ** COMPS[b] for b in act]
        u2 = [np.conj(p2["e"]) ** COMPS[b] for b in act] if perm is None else [u[perm] for u in u1]
        sig = 0
        if conj:
            sx = _spin_conj_sign(gx, neg)
            sy = sx if same else _spin_conj_sign(gy, neg)
            sig = sx * sy if sx is not None and sy is not None else 0
        conv = _Convolution(K, idx, n, max(1, fb.nt // workers))
        # N1 is quadratic in A: the sum of A dN1/dA is 2 N1
        total = lambda s: np.sum(C1 * s[0] + (0 if Cp1 is None else Cp1 * s[1])) / 2
        s = side(gx, mx, gy, my, l1, u1, u2, conv, sig)
        r = s if same else side(gy, my, gx, mx, l1, u1, u2, conv, sig)                                  # the fields of y
        N1[iL] = total(s) + np.conj(total(r))
        s = s[0] + np.conj(r[0])                             # (M is real)
        # weights of the interpolation of the spectra at |l1|
        t = np.clip(p1["t"], 0, nl - 1)
        i = np.minimum(np.floor(t).astype(np.int64), max(nl - 2, 0))
        f = t - i
        i1 = np.minimum(i + 1, nl - 1)
        for k, m in enumerate(M):
            v = np.einsum("bc,bcp->p", m, s)
            for part, fac in ((v.real, 1.0), (v.imag, 1j)):
                if fac == 1.0 or not same:
                    out[k, iL] += fac * bins((np.bincount(i, part * (1 - f), nl) + np.bincount(i1, part * f, nl))[None])[0]

    with ThreadPoolExecutor(workers) as ex:                  # (each L writes its own elements)
        list(ex.map(one, range(len(Ls))))
    return (N1.real, out.real) if same else (N1, out)


def n1_cmb(fb, clpp, Lmax, n1=None, dl=None, step=None, spectra=tuple(SPECTRA), bins=None, windows=None, changes=None, **kw):
    """The derivatives of n1_points for L = 0..Lmax: calculated at multipoles in steps of 12%, and at most `step`
    (default 40, or lmax / 50 if smaller), and joined by a cubic spline in units of a model of N0.  dl: spacing of the
    grid, by default lmax / 150, and from 2.5 to 10.  n1: the unnormalized N1 (L = 0..Lmax), for example of the full
    sky: each row is then multiplied by its ratio to the N1 of the grid (so that the derivatives obey the Euler relation
    of a quadratic function), where it is not small from cancellations. windows: optional weights (bands, Lmax + 1)
    for the sums over L. changes: a dict of changes (lmax + 1, nb) of the raw spectra, to return the resulting changes of
    N1, (Lmax + 1, nb), instead of the derivatives. Other keywords: n1_points."""
    from ..hybrid import l_nodes
    dl = min(10.0, max(fb.lmax / 150, 2.5)) if dl is None else dl
    if step is not None and (not np.isfinite(step) or step < 1):
        raise ValueError("step must be at least 1 and finite")
    step = max(int(min(fb.lmax / 50, 40) if step is None else step), 1)
    spectra = _check_spectra_keys(spectra)
    bins = bins or (lambda a: a)
    if windows is not None:
        windows = np.asarray(windows)
        if windows.ndim != 2 or windows.shape[1] != Lmax + 1:
            raise ValueError(f"windows must have shape (bands, {Lmax + 1})")
    scale = fb._n0_model(Lmax)
    L = np.flatnonzero(scale > 0)
    kn = L
    if len(L):
        kn = l_nodes(L[0], L[-1], ratio=1.12, step=step)
        kn = np.intersect1d(np.concatenate([kn, L[-1] - 2 ** np.arange(5)]), L)
    # Use the same cancellation test whatever the requested spectra and bins. Only store the unbinned
    # derivatives at the spline knots. All four spectra come from the same convolutions.
    v, d = n1_points(fb, kn, clpp, dl=dl, **kw)
    if changes is not None:
        total = sum(d[tuple(SPECTRA).index(k)] @ np.asarray(changes[k])[:fb.lmax + 1] for k in spectra)
    nb = bins(np.zeros((1, fb.lmax + 1))).shape[1] if changes is None else total.shape[1]
    shape = (len(spectra) if changes is None else 1, Lmax + 1 if windows is None else len(windows), nb)
    out = np.zeros(shape, d.dtype if windows is None else np.result_type(d, windows))
    if not len(L):
        return out if changes is None else out[0]

    def join(a):
        a = a / scale[kn, None]
        return (CubicSpline(np.log(kn + 1.0), a)(np.log(L + 1.0)) if len(kn) > 1 else a) * scale[L, None]

    f = np.ones(len(L))
    if n1 is not None:
        n1 = n1 if np.iscomplexobj(d) else np.real(n1)
        l = np.arange(fb.lmax + 1.0)
        # L1 norm in D_l units, excluding the CMB monopole and dipole.
        size = np.abs(d[:, :, 2:]).sum(axis=0) @ (1 / (l[2:] * (l[2:] + 1)))
        grid = join(v[:, None])[:, 0]
        spread = np.abs(v) / np.maximum(size, 1e-300)
        ok = np.abs(grid) > 0.1 * np.median(spread) * np.abs(join(size[:, None])[:, 0])
        f = np.divide(n1[L], grid, out=np.ones(len(L), np.result_type(n1, grid)), where=ok)
    if windows is not None:
        # The spline is linear in its values. Apply the windows to its basis once for all spectra and l.
        W = windows[:, L] * f
        if len(kn) < len(L):
            W = W @ join(np.eye(len(kn)))
    for k, a in enumerate((bins(d[tuple(SPECTRA).index(key)]) for key in spectra) if changes is None else (total,)):
        if windows is None:
            out[k, L] = join(a) * f[:, None]
        else:
            out[k] = W @ a
    return out if changes is None else out[0]
