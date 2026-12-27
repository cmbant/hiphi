"""Ring-block preconditioner of the curved-sky Wiener filters: the exact inverse, order by order in m, for weights that depend
only on the angle from an axis."""
import ducc0
import numpy as np

from ..wigner import gl_nodes
from . import _clib
from ._threads import _blas_single_thread, _get_ring_pool, _map_ranges
from .harmonic import _active_fields, _auto_l_mb_fields, _CurvedPrecond, _te_mixing
from .hodlr import (_apply_2x2, _call_hodlr_forest, _hodlr_apply_Linv, _hodlr_factor, _hodlr_nbytes, _hodlr_solve,
                    _pack_hodlr_forest)
from .holes import _HoleWoodbury, _ring_sums, _should_build_spin2_holes, _smooth_rings
from .legendre import _spin0_leg_chunk, _spin2_leg_chunk
from .maskshape import _find_mask_axis, _mean_ninv_P, _pixel_vectors
from .operators import _alm_l, _cut


def _m_layout(lmax):
    """The first coefficient of each order m in the packed layout, and (first multipole, number) of those at l >= 2"""
    return (np.concatenate([[0], np.cumsum(lmax + 1 - np.arange(lmax + 1))]),
            [(max(m, 2), lmax + 1 - max(m, 2)) for m in range(lmax + 1)])


def _gl_rings_about(V, ax, lmax):
    """Gauss-Legendre rings about the axis ax for products of functions to lmax: their angles from it, their areas, and the
    nearest ring to each of the unit vectors V."""
    n = 2 * lmax + 4
    theta, wg = gl_nodes(n)
    th = np.arccos(np.clip(V @ ax, -1.0, 1.0))
    i = np.clip(np.searchsorted(theta, th), 0, n - 1)
    prev = np.maximum(i - 1, 0)
    return theta, 2.0 * np.pi * wg, np.where(np.abs(th - theta[prev]) < np.abs(th - theta[i]), prev, i)


def _binned_rings(noise, ninv, area, ring, use=slice(None), floor=0.0, fill=True):
    """Weights of rings of the given areas: the mean density of ninv in the pixels `use` of each (ring: the ring of each
    pixel), at least `floor` times its largest one.  Rings without these pixels: interpolated between the others (fill), or 0."""
    n = len(area)
    s_w, s_n = (np.bincount(ring[use], weights=x[use], minlength=n) for x in (noise.wpix, ninv))
    good = np.flatnonzero(s_w > 0)
    dens = np.zeros(n)
    dens[good] = s_n[good] / s_w[good]
    if fill and 0 < len(good) < n:
        dens = np.interp(np.arange(n), good, dens[good])
    if floor:
        top = np.zeros(n)
        np.maximum.at(top, ring, ninv / noise.wpix)
        dens = np.maximum(dens, floor * top)
    return dens * area


def _fold_rings(theta, W, tol):
    """(colatitudes, weights, True) with the two hemispheres added, if the rings are symmetric about the equator and all the
    weights W = {field: ring weights} to the fraction tol: even and odd l - m then decouple.  Otherwise unchanged, with False."""
    n, out = len(theta), {}
    if np.max(np.abs(theta + theta[::-1] - np.pi)) >= 1e-12:
        return theta, W, False
    nh = (n + 1) // 2
    for f, w in W.items():
        north, south = w[:nh].copy(), w[::-1][:nh].copy()
        if n % 2:
            north[-1] *= 0.5
            south[-1] *= 0.5
        if np.max(np.abs(north - south)) > tol * max(np.max(np.abs(north + south)), 1e-30):
            return theta, W, False
        out[f] = north + south
    return theta[:nh], out, True


class _FieldBlocks:
    """The factored matrices 1 + sum F F^T of T, E or B for each m, with F = amp_l lambda_lm(ring) W_ring^(1/2), to the
    highest multipole lmax of the field.  Above it and up to l_mb of the preconditioner, the diagonal `tail`."""

    def __init__(self, lmax, l_mb, amp, snr, tail, ns_sym, deep, n0):
        self.lmax, self.amp, self.snr, self.tail, self.ns_sym = lmax, amp[:lmax + 1], snr[:lmax + 1], tail, ns_sym
        self.sub = _alm_l(l_mb) <= lmax if lmax < l_mb else None
        self.m_starts, self.m_dims = _m_layout(lmax)
        # Tight HODLR tolerance when a hole Woodbury will be built (deep; since K = I - U^T M_ring U has small
        # eigenvalues on resolved holes); 1e-4 otherwise.  Double r_max when N-S asymmetric (even+odd coupled).
        self._hodlr = dict(n0=int(n0) if n0 is not None else 256 if lmax <= 512 else 160 if lmax <= 1500 else 112,
                           r_max=(28 if deep else 18) * (1 if ns_sym else 2), sigma_tol=1e-7 if deep else 1e-4)
        self.factors = [None] * (lmax + 1)             # for each m, those of the slices `parts` of l; None: 1
        self.forest = None                             # or, after pack(), for the C kernels
        self.parts = (slice(0, None, 2), slice(1, None, 2)) if ns_sym else (slice(None),)

    def factor(self, m, legs, sw, rng):
        """legs: the Legendre functions (l from max(m, 2), rings); sw: square roots of the ring weights."""
        l0, nl = self.m_dims[m]
        if nl > 0:
            amp, snr = self.amp[l0:, None], self.snr[l0:]
            self.factors[m] = [_hodlr_factor([(amp[k] * f[k]) * sw[None, :] for f in legs], snr[k], rng=rng, **self._hodlr)
                               for k in self.parts[:nl]]

    def pack(self):
        """Contiguous factors for the C kernels, releasing the dense Python leaf arrays"""
        self.forest = _pack_hodlr_forest([(fac, self.m_starts[m] + self.m_dims[m][0] - m + (k.start or 0), k.step or 1, m == 0)
                                          for m, facs in enumerate(self.factors) for fac, k in zip(facs or (), self.parts)])
        self.factors = None

    def nbytes(self):
        if self.forest is not None:
            return self.forest["nbytes"]
        return sum(_hodlr_nbytes(fac) for facs in self.factors for fac in facs or ())

    def apply_Linv(self, m, x):
        """L^-1 x for the matrix L L^T of order m (the rows of even l first, where they decouple)"""
        facs = self.factors[m]
        return x if facs is None else np.vstack([_hodlr_apply_Linv(fac, x[k]) for fac, k in zip(facs, self.parts)])

    def solve(self, X, dll, nthreads):
        """The inverse applied to X (K, nalm), coefficients to l_mb"""
        x = X if self.sub is None else _cut(X, self.lmax)
        x = _call_hodlr_forest(dll, self.forest, x, nthreads) if self.forest is not None else self._solve_python(x, nthreads)
        if self.sub is None:
            return x
        out = X * self.tail
        out[:, self.sub] = x
        return out

    def _solve_python(self, X, nthreads):
        out, K = X.copy(), len(X)

        def work(start, end):
            for m in range(start, end):
                l0, nl = self.m_dims[m]
                s = slice(self.m_starts[m] + l0 - m, self.m_starts[m] + l0 - m + nl)
                for fac, k in zip(self.factors[m] or (), self.parts):
                    x = X[:, s][:, k]
                    if m == 0:
                        out[:, s][:, k] = _hodlr_solve(fac, np.ascontiguousarray(x.real.T)).T
                    else:
                        y = _hodlr_solve(fac, np.hstack([x.real.T, x.imag.T])).T
                        out[:, s][:, k] = y[:K] + 1j * y[K:]
        with _blas_single_thread():
            list(_map_ranges(work, self.lmax + 1, nthreads, self.lmax >= 256, 32))
        return out


class _RingBlockPrecond(_CurvedPrecond):
    """Strictly symmetric positive-definite per-m ring-block preconditioner for masked curved-sky whitened
    systems A_0 = I + S B^T P^T N_pix^-1 P B S (T, EB, TEB; HEALPix, Gauss-Legendre or custom rings).

    For each active field (T, E, B), automatically chooses its own multipole cap l_mb_fields <= lmax_dat covering
    all multipoles where peak C_l N_inv,max(l) > 2 (saving memory and set-up when E reaches C/N = 2 below T),
    factors the azimuthally-averaged ring coupling matrix per field exploiting half-hemisphere parity (exact
    decoupling of even/odd l - m when ring weights are North-South symmetric to within 3%), using exact dense
    Cholesky (storing L^{-1}) on blocks N <= n0 and an approximate-upper-bound HODLR factorization
    (M_hodlr >~ A_ring, O(N log N) memory and setup per m) on larger blocks.  Decouples T and E in X-space via
    exact per-l 2x2 S^{-1} S_diag congruence (kappa <= (1+rho)/(1-rho) ~ 3.5 for TEB at all C/N), automatically
    aligns tilted masks with the z-axis via unitary ducc0.sht.rotate_alm, and adds exact low-rank Woodbury
    corrections (holes.py) for compact point-source holes inside observed rings (spin-0 for T, and spin-2 for P when holes
    are deep and resolved at the cap of E).

    _ring_override: (theta, ring weights {"T": ..., "E": ...}, Euler angles of the rotation to the axis of the rings or None)"""

    def __init__(self, op, noise, C, fields, M_iso=None, l_mb_max=None, auto_rotate=True,
                 hole_correction=True, max_hole_modes=1500, max_hole_modes_P=1000, ns_sym_tol=0.03,
                 hole_cache_mb=64.0, hodlr_n0=None, _ring_override=None):
        C = self._setup(op, noise, C, fields, M_iso)
        self.l_mb_fields = caps = _auto_l_mb_fields(noise, C, fields, self.ld, l_mb_max)
        self.l_mb = self.l_low = lmb = max(caps.values())
        self.active = lmb >= 2 and not getattr(noise, "is_uniform", False) and bool(_active_fields(C[:lmb + 1], fields))
        if not self.active:
            return
        self._lidx_mb = _alm_l(lmb)
        self._nt = max(1, int(noise.nthreads))
        self._clib = None
        self._te = None                                # T_l of _te_mixing for each coefficient
        if fields == "TEB" and np.any(C[:lmb + 1, 0, 1] != 0):
            self._te = np.ascontiguousarray(_te_mixing(self.S.table, C, lmb)[self._lidx_mb].reshape(-1, 4).T)

        Npeak, Nfull = noise.max_Ninv_spec(lmb), noise.mean_Ninv_spec("full")
        cl = {f: np.maximum(C[:lmb + 1, i, i], 0.0) for i, f in enumerate("TEB")}
        snr = {f: C[:lmb + 1, i, i] * Npeak[:lmb + 1, i, i] for i, f in enumerate("TEB")}
        holes = {}                                     # pixels of the holes, for "T" and "E" (Q and U)
        self.euler = None
        rot = _find_mask_axis(noise) if _ring_override is None and auto_rotate else None
        ninv = {f: noise.ninv_T if f == "T" else _mean_ninv_P(noise) for f in "TE" if f in fields}
        if _ring_override is not None:
            theta, W, self.euler = _ring_override
        elif rot is not None:
            self.euler, ax = rot
            theta, area, ring = _gl_rings_about(_pixel_vectors(noise), ax, lmb)
            W = {f: _binned_rings(noise, x, area, ring) for f, x in ninv.items()}
        else:
            theta = noise.geom["theta"]
            W = {f: _ring_sums(noise, x) for f, x in ninv.items()}
            for f in W if hole_correction else ():
                smooth = _smooth_rings(noise, ninv[f]) if caps[f] >= 2 else None
                if smooth is not None and (f == "T" or _should_build_spin2_holes(
                        noise, smooth[1], caps["E"], float(np.max(snr["E"][:caps["E"] + 1])), int(max_hole_modes_P),
                        force=hole_correction == "force")):
                    W[f], holes[f] = smooth
        th, Wf, ns_sym = _fold_rings(theta, W, float(ns_sym_tol))
        on = np.any([w > 0 for w in Wf.values()], axis=0)
        th, sw = th[on], {f: np.sqrt(np.maximum(w[on], 0.0)) for f, w in Wf.items()}

        self.blocks = {}
        for i, f in enumerate("TEB"):
            if f in fields and caps[f] >= 2:
                self.blocks[f] = _FieldBlocks(
                    caps[f], lmb, np.sqrt(cl[f]) * (noise.beam_T if f == "T" else noise.beam_P)[:lmb + 1], snr[f],
                    # Per-field isotropic tail weights on cap < l <= lmb (keeps T diag(M_T, M_E) T^T strictly SPD!)
                    (1.0 / (1.0 + C[:lmb + 1, i, i] * Nfull[:lmb + 1, i, i]))[self._lidx_mb] if caps[f] < lmb else None,
                    ns_sym, ("T" if f == "T" else "E") in holes, hodlr_n0)
        self._factor(th, sw)

        self.holes = {}
        for f, pix in holes.items():
            # Must use the exact ring weights factored into the blocks (N-S symmetrized when ns_sym is True)
            # so M_ring - U U^T >= I and the Woodbury capacitance K = I - U^T M_ring^-1 U stays SPD (up to the
            # HODLR approximation, hence the eigenvalue floor on K).
            self.holes[f] = _HoleWoodbury(self, noise, f, 0.5 * (W[f] + W[f][::-1]) if ns_sym else W[f], pix,
                                          int(max_hole_modes if f == "T" else max_hole_modes_P),
                                          cache_mb=float(hole_cache_mb) if f == "T" else 0.0)
        self._clib = _clib.lib()
        if self._clib is not None:
            for b in self.blocks.values():
                b.pack()

    def _factor(self, theta, sw):
        """Factor the blocks for the rings at theta with the square roots sw of the weights of "T" and "E" (Q and U)."""
        lmb, sin_th = self.l_mb, np.sin(theta)
        l_T, l_P = (max([self.blocks[f].lmax for f in fs if f in self.blocks], default=-1) for fs in ("T", "EB"))
        chunk = 32 if lmb >= 256 else 64

        def work(m0):
            mvals = np.arange(m0, min(lmb + 1, m0 + chunk))
            # Conservative turning-point pruning: Y_{l,m}(theta) decays exponentially for sin(theta) < m/lmax
            margin = 6.0 * (m0 ** (1.0 / 3.0)) + 40.0
            keep = sin_th >= (max(0.0, (m0 - margin) / max(lmb, 1)) if m0 > 80 else 0.0)
            if not np.any(keep):                       # these orders do not reach the observed rings
                return
            legs = {}
            if m0 <= l_P:
                L0, *spin2 = _spin2_leg_chunk(l_P, theta[keep], mvals[mvals <= l_P])
                legs = {"E": spin2, "B": spin2}
            if m0 <= l_T:
                legs["T"] = [L0 if l_T <= l_P else _spin0_leg_chunk(l_T, theta[keep], mvals[mvals <= l_T])]
            rng = np.random.default_rng(10007 + m0)
            for j, m in enumerate(mvals):
                for f, b in self.blocks.items():
                    if m <= b.lmax:
                        b.factor(m, [x[max(m, 2) - m0:b.lmax + 1 - m0, :, j] for x in legs[f]],
                                 sw["T" if f == "T" else "E"][keep], rng)
        chunks = range(0, lmb + 1, chunk)
        with _blas_single_thread():
            if self._nt > 1 and lmb >= 128:
                list(_get_ring_pool(self._nt).map(work, chunks))
            else:
                for m0 in chunks:
                    work(m0)

    def factor_nbytes(self):
        """Total bytes of stored HODLR factors (packed C forests if active, else Python trees)."""
        return sum(b.nbytes() for b in self.blocks.values()) if self.active else 0

    def _rotate(self, X, euler):
        if euler is None:
            return X
        x = np.ascontiguousarray(X).reshape(-1, X.shape[-1])
        return ducc0.sht.rotate_alm(x, self.l_mb, *euler, nthreads=self._nt).reshape(X.shape)

    def _mix(self, X, transpose):
        """T X, or T^T X, for the mixing T of T and E; X (nf, K, nalm)"""
        if self._te is None:
            return X
        out = np.empty_like(X)
        out[0], out[1] = _apply_2x2(self._clib, self._te, X[0], X[1], self._nt, transpose=transpose)
        out[2:] = X[2:]
        return out

    def _apply_mblock_batch(self, R, only=None):
        """The preconditioner without the correction for holes, for R (K, nf, nalm); only: the single field ("T" or "E") that
        T^T R has, or None"""
        X = self._rotate(self._mix(np.ascontiguousarray(np.swapaxes(R, 0, 1)), True), self.euler)
        out = np.empty_like(X)
        for k, f in enumerate(self.fields):
            if only is not None and f != only:
                out[k] = 0.0
            else:
                out[k] = self.blocks[f].solve(X[k], self._clib, self._nt) if f in self.blocks else X[k]
        out = self._mix(self._rotate(out, None if self.euler is None else [-a for a in self.euler[::-1]]), False)
        return np.ascontiguousarray(np.swapaxes(out, 0, 1))

    def _solve(self, R):
        X = self._apply_mblock_batch(R)
        out = X
        corr = {f: np.stack([h.correction(x) for x in X]) for f, h in self.holes.items()}
        for f in [f for f, h in self.holes.items() if h.dense is not None]:
            out = out + corr.pop(f)
        if corr:
            # Exploit exact decoupling under the T-E mixing: T-only holes are identically zero on E/B in decoupled space,
            # and P-only holes are identically zero on T in decoupled space!
            out = out + self._apply_mblock_batch(sum(corr.values()), only=next(iter(corr)) if len(corr) == 1 else None)
        return out
