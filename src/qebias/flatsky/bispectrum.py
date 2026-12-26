"""
Flat-sky kernels of the biases of reconstruction bispectra (and of other higher-order statistics) for general
quadratic estimators (estimators.Estimator), in the conventions of FlatSkyBiases (module docstring of biases.py):
spin components X_b, b in (0, +2, -2), <X_b(l) X_b'(l')> = (2 pi)^2 delta(l + l') C^{b,-b'}_l, a full-sky
multipole l is the wavenumber |l| = l + shift, and the unnormalized estimator at the wavevector L is

  xbar(L) = int_l G^{bb'}(l, L - l) X_b(l) X_b'(L - l),     int_l = int d^2l / (2 pi)^2,
  G^{bb'}(l1, l2) = sum_terms h(|L|) exp(-i S phi_L) exp(i (s_A phi_1 + s_B phi_2)) W^b_A(l1) W^b'_B(l2)

(the weights of FlatSkyBiases._G for L along x, rotated; h interpolated linearly in |L| - shift).  G is used
symmetrized in its legs.  The lensed CMB at fixed lenses has

  <X_b(l1) X_b'(l2)> = (2 pi)^2 delta(l1 + l2) C^{b,-b'}(l1) + f^{bb'}(l1, l2) phi(l1 + l2)
                       + (1/2) int_q f2^{bb'}(l1, l2; q, l1 + l2 - q) phi(q) phi(l1 + l2 - q) + ...,

with the first-order response (Cg the response spectra, Cp the perpendicular ones, e12 = exp(i (phi_1 - phi_2)),
l_perp = (-l_y, l_x))

  f^{bb'}(l1, l2) = (Q.l1) Cg^{b,-b'}(l1) e12^{b'} + (Q.l2) Cg^{b,-b'}(l2) e12^{-b} + (Q.l1_perp) Cp^{b,-b'}(l1) e12^{b'}
                    + (Q.l2_perp) Cp^{b,-b'}(l2) e12^{-b},          Q = l1 + l2

(for a mode of the curl potential Q is replaced by (-Q_y, Q_x), as FlatSkyBiases.response: the curl potential of
this package is minus that of Robertson & Lewis 2023), and the second-order response f2 of flatsky.n2 (sum over the
subsets of the two lens modes; exact with CAMB's gradient-gradient spectra).
The other fields respond linearly (FlatSkyBiases._response_linear).

Kernels (unnormalized; divide by the responses R_L of the estimators, e.g. FlatSkyBiases.response, for normalized
estimators, and multiply by L(L+1)/2 per lensing leg for the convergence):

  R2u(L1; q1, q3)  second-order mean response, q1 + q3 = L1:  <xbar(L1)> contains
                   (1/2) int_q R2u(L1; q, L1 - q) phi(q) phi(L1 - q);  R2u = int_l G_x f2
  Su(L1, L2)       first-order response of the pair cumulant: <xbar(L1) ybar(L2)>_c contains Su phi(L1 + L2) (or the
                   field `field`);  Su = 4 int_l G_x(l, L1 - l) G_y(-l, L2 + l) C(l) f(L1 - l, L2 + l)
  T0u(L1, L2)      triple cumulant <xbar(L1) ybar(L2) zbar(L3)> of an isotropic Gaussian CMB, L3 = -L1 - L2:
                   8 int_l G_x(l, L1 - l) G_y(-l, L2 + l) G_z(-L2 - l, l - L1) C(l) C(L2 + l) C(L1 - l)

The integrals use a polar grid in l (Gauss-Legendre in |l|, uniform in angle) by default, or a Cartesian grid (`grid="cart"`).

The normalized kernels on a triangle of multipoles (L1, L2, L3) (wavevectors of lengths L_i + shift summing to zero
with v1 along +x and v2 in the upper half-plane, `vectors`), with n(L) = L(L+1)/2 for a lensing or curl field in the
normalization "kappa" (sqrt(L(L+1)) for "deflection", 1 for "phi" and for other fields), are

  R(L1, L2, L3)  = n_x(L1) R2u(v1; -v2, -v3) / [R_x(L1) n_a(L2) n_b(L3)]     N^(2)_{xhat a' b'} = R C^{a a'}_{L2} C^{b b'}_{L3}
  S(L1, L2, L3)  = n_x(L1) n_y(L2) Su(v1, v2) / [R_x(L1) R_y(L2) n_f(L3)]    N^(1)_{xhat yhat a} = S C^{field, a}_{L3}
  T0(L1, L2, L3) = n_x n_y n_z T0u(v1, v2) / (R_x R_y R_z)                   N^(0)_{xhat yhat zhat}
  T1(L1, L2, L3) = n_x n_y n_z T2loop(v1, v2) / (R_x R_y R_z)                N^(1)_{T, xhat yhat zhat}
  pair_kernels(L1, L2, L3, clpp)  normalized (qv, wq, K, Q) from pair_loops  N^(2)_P = Q C^{kappa a}_{L3}
  rings(L1, L2, L3, clpp)         8 Tr[G_x D G_y D G_z D] at the order of the signal (6-D quasi-Monte Carlo)
  terms(L1, L2, L3, clpp)         all the terms of the bispectrum of reconstructions, or of reconstructions and tracers
  N2_M(Ls, clpp)                  second-order mean-squared power bias       (1/2) int_q R2_x conj(R2_y) C^pp C^pp
  N32_M(Ls, B)                    mean term of the N^(3/2) power bias of a lens bispectrum B (pair term: flatsky.n32)
  N32_cross(Ls, B)                N^(3/2) bias of the cross-spectrum with an external field

For parity-odd combinations (e.g. one or three curl/rotation legs), an odd permutation of (L1, L2, L3) reverses the
orientation of `vectors` and negates the kernel.  Validated against an independent flat-sky code at lmax = 1000 for T,
EB and TEB: 0.1-0.3% (both f2 forms), except about 2% at strongly squeezed triangles, where the quadrature of both codes converges slowly.

Band edges: a leg weight cut to l = i0..i1 covers [i0 - 1/2, i1 + 1/2] in |l| - shift (the full-sky sum, as
FlatSkyBiases), with the edges smoothed over `edge` multipoles.  The default polar grid (nr = 384, nphi = 256) puts
the edges of the legs at l on panel boundaries, but those of the legs at L - l cut across its cells, so the kernels
are accurate to about 1% (0.3% at 768 x 512); grid="cart" (cells of side dl, edges smoothed over a cell) converges
smoothly as dl^2: about 1% at dl = 2 and 0.3% at dl = 1 for lmax = 500.
"""
import copy
import ctypes
import warnings

import numpy as np

from .. import config
from ..estimators import COMPS, MODULATIONS, _U, _UI, cov_to_spin
from ._clib import EstDataC, EstDataRealC, SpecDataC, SpecDataRealC, call as _bispec_call
from .n2 import gradgrad_frame

NEG = [0, 2, 1]          # index of the component -b
LOOP_GRID = (128, 96)    # default (nr, nphi) of the normalized loop kernels, whose integrands are averaged over lens modes
N2M_QMAX_MARGIN = 2000   # N2_M: default lens modes to max(2 lmax, lmax + this), response spectra to lmax + this
_B = np.array(COMPS)
_FIELD_CODE = {"lens": 0, "curl": 1, "amp": 2, "tau": 3, "rot": 4, "src": 5}


def _ang(v):
    return np.arctan2(v[..., 1], v[..., 0])


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]


def _interp(a, t):
    """Linear interpolation of the spectrum a (index = multipole) at t, continued by the end values over one cell
    (t in [-1, 0) and (n, n + 1], n = len(a) - 1: the half cells about the end multipoles), zero beyond."""
    a = np.atleast_1d(a)
    n = len(a) - 1
    tc = np.clip(t, 0, n)
    i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
    f = tc - i
    v = a[i] * (1 - f) + a[np.minimum(i + 1, n)] * f
    return np.where((t >= -1) & (t <= n + 1), v, 0.0)


def _band(a, t, width=1.0):
    """Leg weight a at t: linear interpolation inside the band [i0, i1] of its nonzero values, continued by the edge
    values, times the fraction of a cell of the given width about t inside [i0 - 1/2, i1 + 1/2] (the full-sky sum
    over l = i0..i1; FlatSkyBiases._at with the edges smoothed over one cell)."""
    a = np.asarray(a)
    nz = np.flatnonzero(a)
    if len(nz) == 0:
        return np.zeros(np.shape(t), a.dtype)
    i0, i1 = nz[0], nz[-1]
    tc = np.clip(t, i0, i1)
    i = np.minimum(np.floor(tc).astype(np.int64), max(i1 - 1, i0))
    f = tc - i
    v = a[i] * (1 - f) + a[np.minimum(i + 1, i1)] * f
    cov = np.clip(np.minimum(t + width / 2, i1 + 0.5) - np.maximum(t - width / 2, i0 - 0.5), 0, None) / width
    return v * np.minimum(cov, 1.0)


def _parse_resp(resp):
    """Validate and normalize `resp` into None or a 3-tuple of (1D array or None)."""
    if resp is None:
        return None
    if isinstance(resp, np.ndarray):
        if resp.ndim == 1:
            return (resp,) * 3
        if resp.ndim == 2 and resp.shape[0] == 3:
            return tuple(resp)
        raise ValueError("resp must be (R_x, R_y, R_z) (arrays indexed by L, or None) or one 1D array")
    if isinstance(resp, (tuple, list)):
        if len(resp) == 3 and any(r is None or np.ndim(r) > 0 for r in resp):
            out = []
            for r in resp:
                if r is not None:
                    r = np.asarray(r)
                    if r.ndim != 1:
                        raise ValueError("each entry of resp must be a 1D array indexed by L, or None")
                out.append(r)
            return tuple(out)
        arr = np.asarray(resp)
        if arr.ndim == 1:
            return (arr,) * 3
        raise ValueError("resp must be (R_x, R_y, R_z) (arrays indexed by L, or None) or one 1D array")
    raise ValueError("resp must be (R_x, R_y, R_z) (arrays indexed by L, or None) or one 1D array")


def _check_kinds(kinds, allowed):
    if isinstance(kinds, str) or len(kinds) != 2:
        raise ValueError(f"kinds must be a pair of fields, not {kinds!r}")
    for k in kinds:
        if k not in allowed:
            raise ValueError(f"kinds entries must be in {allowed}, not {k!r}")


def _odd_negligible(off, d1, d2, row):
    """True if the entries off (per multipole) are negligible against sqrt(|d1 d2|) at the same multipole (1e-12, with
    a 1e-15 floor relative to the largest entry of the matrix there, for round-off): an EB or TB coupling must be
    small compared with its own EE, BB, TT diagonal, not with the largest spectrum anywhere."""
    return bool(np.all(np.abs(off) <= 1e-12 * np.sqrt(np.abs(d1 * d2)) + 1e-15 * row))


class FlatKernels:
    """Kernels of reconstruction-bispectrum biases for the estimators x (at L1), y (at L2) and z (at L3), default
    y = x, z = y.  Ctot: (lmax + 1, 3, 3) TEB matrix of the observed spectra; Cresp: response (lensed gradient) spectra,
    to lr >= lmax (the intermediate momenta of f2 go beyond lmax; zero past the end); Cperp: perpendicular gradient
    spectra (optional, first-order lens response); Clen: lensed spectra (for the responses to the modulation fields);
    gradgrad: CAMB's gradient-gradient spectra for the exact f2 (default: the response spectra, the
    gradient-spectrum approximation).  shift: |l| = l + shift; grid: "polar" (nr radial Gauss-Legendre points in
    panels, nphi angles) or "cart" (cells of side dl, default lmax / 250); edge: smoothing width of the band edges
    (default 1 for polar, dl for cart).  By default nr = 384, nphi = 256 for R, S, T0 and the unnormalized kernels, and
    the coarser LOOP_GRID = (128, 96) for the normalized loop kernels pair_kernels, T1 and N2_M, 5-10 times faster and
    within about 0.5% (1% for T1 on squeezed triangles); nr or nphi given are used for everything.  nthreads: OpenMP threads (default config.NTHREADS).
    The second-order response f2 has no perpendicular-gradient term in the gradient form (gradgrad=None), while the
    first-order f and the responses include Cperp when given.  An estimator without a field (field=None) is
    normalized by its lensing response and not rescaled by norm.
    resp: optional responses (R_x, R_y, R_z) (or one array for all three) indexed by multipole (None entries: this
    grid's response) used by the normalized kernels R, S and T0; by default they use the response on this grid,
    which cancels most of the quadrature error."""

    # Real TEB-basis kernels (_bispec.c *_real_c) are used automatically when the spectra are parity even and every
    # estimator folds into real TEB weights (all the package's estimators); otherwise, or with real_fast = False (on
    # the class or an instance, e.g. for validation), the general complex spin-basis kernels.  Both agree to round-off.
    real_fast = True

    def __init__(self, x, y=None, z=None, *, Ctot, Cresp, Cperp=None, Clen=None, gradgrad=None, shift=0.5, nr=None,
                 nphi=None, resp=None, grid="polar", dl=None, edge=None, nthreads=None):
        self.x, self.y, self.z = x, y or x, z or y or x
        self.resp = _parse_resp(resp)
        self._Rc = {}
        if nthreads is not None and int(nthreads) < 1:
            raise ValueError("nthreads must be >= 1")
        self._nt = nthreads
        self._spec_cache = {}
        self._est_cache = {}
        self._act_cache = {}
        self._spec_real_cache = {}
        self._est_real_cache = {}
        if (edge is not None and not edge > 0) or (dl is not None and not dl > 0) or not all(
                n is None or n > 0 for n in (nr, nphi)):
            raise ValueError("edge, dl, nr and nphi must be positive")
        lm = {e.lmax for e in (self.x, self.y, self.z)}
        if len(lm) != 1:
            raise ValueError("the estimators must have the same lmax (pad them with estimators.pad)")
        self.lmax = lmax = lm.pop()
        self.shift = float(shift)
        for name, a in (("Ctot", Ctot), ("Cresp", Cresp), ("Cperp", Cperp), ("Clen", Clen)):
            if a is not None and len(a) < lmax + 1:
                raise ValueError(f"{name} ends at {len(a) - 1} < lmax = {lmax}")
        self.Ct = cov_to_spin(np.asarray(Ctot)[:lmax + 1])
        self.Cg = cov_to_spin(np.asarray(Cresp))
        self.Cp = None if Cperp is None or not np.any(Cperp) else cov_to_spin(np.asarray(Cperp))
        self.Cl = None if Clen is None else cov_to_spin(np.asarray(Clen))
        self.Ht = None
        if gradgrad is not None:
            T = gradgrad_frame(gradgrad)                                   # H_ab / p^2 in the frame of p, TEB
            if len(T) < lmax + 1:
                raise ValueError(f"gradgrad ends at {len(T) - 1} < lmax = {lmax}")
            self.Ht = np.einsum("ij,labjk,mk->labim", _U, T, _U.conj())    # spin basis
        # the l grid.  polar: Gauss-Legendre panels in |l| split at the smoothed band edges of the leg weights,
        # uniform in angle; cart: square cells of side dl.  The band edges are smoothed over `edge` multipoles.
        self.grid = grid
        self._loop_grid = None
        if grid == "polar":
            self.edge = 1.0 if edge is None else float(edge)
            self.lv, self.w = self._polar(int(nr or 384), int(nphi or 256))
            if nr is None and nphi is None:
                self._loop_grid = self._polar(*LOOP_GRID), {}
        elif grid == "cart":
            dl = float(dl if dl is not None else max(1.0, lmax / 250))
            self.edge = dl if edge is None else float(edge)
            rmax = self._rmax() + self.edge / 2
            k = dl * (np.arange(-int(rmax / dl) - 1, int(rmax / dl) + 2) + 0.5)
            X, Y = np.meshgrid(k, k, indexing="ij")
            keep = np.hypot(X, Y) <= rmax + dl
            self.lv = np.ascontiguousarray(np.stack([X[keep], Y[keep]], -1), float)
            self.w = np.ascontiguousarray(np.full(len(self.lv), dl ** 2 / (2 * np.pi) ** 2), float)
        else:
            raise ValueError(f"grid must be 'polar' or 'cart', not {grid!r}")

    def _polar(self, nr, nphi):
        r, wr = self._radial(nr)
        th = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        R, TH = np.meshgrid(r, th, indexing="ij")
        return (np.ascontiguousarray(np.stack([R * np.cos(TH), R * np.sin(TH)], -1).reshape(-1, 2), float),
                np.ascontiguousarray((np.outer(wr * r, np.full(nphi, 2 * np.pi / nphi)) / (2 * np.pi) ** 2).ravel(), float))

    def _loops(self):
        """These kernels on the grid of the normalized loop kernels (self unless the grid is the default one): the
        response that normalizes them is on the same grid, which cancels most of the quadrature error."""
        if self._loop_grid is None:
            return self
        k = copy.copy(self)                                  # (shares the spectra and estimator caches)
        (k.lv, k.w), k._Rc = self._loop_grid
        k._loop_grid = None
        return k

    @property
    def nt(self):
        return self._nt or config.NTHREADS

    def _edges(self):
        out = set()
        for est in {id(e): e for e in (self.x, self.y, self.z)}.values():
            for t in est.terms:
                for leg in (t.A, t.B):
                    for w in est.cW(leg).values():
                        nz = np.flatnonzero(w)
                        if len(nz):
                            out.update((nz[0] - 0.5, nz[-1] + 0.5))
        return out

    def _rmax(self):
        e = self._edges()
        if not e:
            raise ValueError("the estimators have no nonzero leg weights")
        return max(e) + self.shift

    def _radial(self, nr):
        h = self.edge / 2
        edges = {0.0}
        for e in self._edges():
            edges.update((e + self.shift - h, e + self.shift + h))
        rmax = self._rmax() + h
        edges = np.array(sorted(e for e in edges if 0 <= e <= rmax))
        lens = np.diff(edges)
        keep = lens > 1e-9
        a, b, lens = edges[:-1][keep], edges[1:][keep], lens[keep]
        n = np.maximum(4, np.round(nr * lens / lens.sum()).astype(int))
        rs, ws = [], []
        for a_, b_, n_ in zip(a, b, n):
            x_, w_ = np.polynomial.legendre.leggauss(int(n_))
            rs.append(a_ + 0.5 * (b_ - a_) * (x_ + 1))
            ws.append(0.5 * (b_ - a_) * w_)
        return np.concatenate(rs), np.concatenate(ws)

    def _lens_modes(self, clpp, nq, qmin, qmax, q):
        """Lens modes and weights of the loop kernels: qgrid(nq, qmin, qmax), or q = (modes, weights).  C^phiphi must
        reach the largest mode (as for N1 and N2: a shorter clpp raises rather than silently dropping lens modes)."""
        clpp = np.asarray(clpp)
        if clpp.ndim != 1 or np.iscomplexobj(clpp):
            raise ValueError("clpp must be a real one-dimensional array")
        if q is None:
            qv, wq = self.qgrid(nq, qmin, qmax)
        else:
            if qmax is not None:
                raise ValueError("give either the lens modes q = (modes, weights) or qmax, not both")
            qv, wq = self._vec(q[0]).reshape(-1, 2), np.atleast_1d(np.asarray(q[1], float))
            if not np.all(np.isfinite(wq)) or wq.shape != (len(qv),):
                raise ValueError(f"q = (modes, weights) needs one weight per mode, not {wq.shape} for {len(qv)} modes")
        top = float(np.max(np.hypot(qv[:, 0], qv[:, 1]))) - self.shift if len(qv) else 0.0
        if top > len(clpp) - 1:
            raise ValueError(f"clpp ends at L' = {len(clpp) - 1} < the largest lens mode {top:.0f}: give C^phiphi to "
                             "there (or a smaller qmax to truncate the lens modes deliberately)")
        return qv, wq

    # ---- C kernel helpers (active-component packing & caching) -------------------------------------------------
    def _active(self, *ests):
        """Indices of the spin components any leg of the estimators uses (cached per estimator, which is kept alive
        in the cache so that its id is not reused)."""
        out = set()
        for est in ests:
            hit = self._act_cache.get(id(est))
            if hit is None or hit[0] is not est:
                hit = (est, frozenset(COMPS.index(b) for t in est.terms for leg in (t.A, t.B)
                                      for b, w in est.cW(leg).items() if np.any(w != 0)))
                self._act_cache[id(est)] = hit
            out |= hit[1]
        return tuple(sorted(out))

    def _spec_c(self, act):
        """Build/cache SpecDataC and backing arrays for the active component subset `act`."""
        sig = (act, id(self.Ct), id(self.Cg), id(self.Cp), id(self.Cl), id(self.Ht), self.shift, self.edge)
        cached = self._spec_cache.get(act)
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2]
        na = len(act)
        act_l = list(act)
        neg_l = [NEG[i] for i in act_l]
        def pair_tab(C):
            if C is None:
                return None, 0
            arr = np.ascontiguousarray(C[:, act_l][:, :, neg_l], dtype=np.complex128)
            return arr, len(arr)
        Ct_p, n_ct = pair_tab(self.Ct)
        Cg_p, n_cg = pair_tab(self.Cg)
        Cp_p, n_cp = pair_tab(self.Cp)
        Cl_p, n_cl = pair_tab(self.Cl)
        if self.Ht is not None:
            # symmetric tensor components (xx, xy, yy), shape (n_ht, 3, na, na)
            H3 = np.stack([self.Ht[:, 0, 0], self.Ht[:, 0, 1], self.Ht[:, 1, 1]], axis=1)
            Ht_p = np.ascontiguousarray(H3[:, :, act_l][:, :, :, neg_l], dtype=np.complex128)
            n_ht = len(Ht_p)
        else:
            Ht_p, n_ht = None, 0
        sd = SpecDataC()
        sd.na = na
        for i in range(3):
            sd.b_vals[i] = COMPS[act_l[i]] if i < na else 0
        sd.shift = self.shift
        sd.edge = self.edge
        sd.n_ct, sd.Ct_pair = n_ct, (Ct_p.ctypes.data if Ct_p is not None else 0)
        sd.n_cg, sd.Cg_pair = n_cg, (Cg_p.ctypes.data if Cg_p is not None else 0)
        sd.n_cp, sd.Cp_pair = n_cp, (Cp_p.ctypes.data if Cp_p is not None else 0)
        sd.n_cl, sd.Cl_pair = n_cl, (Cl_p.ctypes.data if Cl_p is not None else 0)
        sd.n_ht, sd.Ht_pair = n_ht, (Ht_p.ctypes.data if Ht_p is not None else 0)
        keep = (Ct_p, Cg_p, Cp_p, Cl_p, Ht_p)
        self._spec_cache[act] = (sig, sd, keep)
        return sd, keep

    def _est_static(self, est, act):
        """Cache transposed leg weight table and unique bands of `est` restricted to `act`."""
        key = (id(est), act)
        hit = self._est_cache.get(key)
        if hit is not None and hit[0] is est:              # the entry keeps est alive, so its id is not reused
            return hit[1]
        na = len(act)
        act_map = {COMPS[i]: ia for ia, i in enumerate(act)}
        lmax_p1 = est.lmax + 1
        legs, leg_idx = [], {}
        leg_s = []
        bands, band_map = [], {}
        ent_leg, ent_ia, ent_band, ent_cols = [], [], [], []
        def add_leg(leg):
            lid = id(leg)
            if lid in leg_idx:
                return leg_idx[lid]
            u = len(legs)
            leg_idx[lid] = u
            legs.append(leg)
            leg_s.append(int(leg.s))
            cw = est.cW(leg)
            for b, w in cw.items():
                if b in act_map:
                    ia = act_map[b]
                    nz = np.flatnonzero(w)
                    if len(nz):
                        bpair = (int(nz[0]), int(nz[-1]))
                        if bpair not in band_map:
                            band_map[bpair] = len(bands)
                            bands.append(bpair)
                        ent_leg.append(u)
                        ent_ia.append(ia)
                        ent_band.append(band_map[bpair])
                        col = np.zeros(lmax_p1, dtype=np.complex128)
                        col[:len(w)] = w[:lmax_p1]
                        ent_cols.append(col)
            return u
        term_A, term_B, term_h_arrs, term_S = [], [], [], []
        for t in est.terms:
            uA = add_leg(t.A)
            uB = add_leg(t.B)
            term_A.append(uA)
            term_B.append(uB)
            term_h_arrs.append(np.atleast_1d(t.h))
            term_S.append(int(t.S))
        n_ent, n_bands = len(ent_leg), len(bands)
        leg_s_a = np.ascontiguousarray(leg_s, dtype=np.int32)
        band_i0_a = np.ascontiguousarray([b[0] for b in bands], dtype=np.int32)
        band_i1_a = np.ascontiguousarray([b[1] for b in bands], dtype=np.int32)
        ent_leg_a = np.ascontiguousarray(ent_leg, dtype=np.int32)
        ent_ia_a = np.ascontiguousarray(ent_ia, dtype=np.int32)
        ent_band_a = np.ascontiguousarray(ent_band, dtype=np.int32)
        # Transposed layout (lmax + 1, n_ent) so all leg weights at multipole l are contiguous in L1 cache
        leg_w_a = np.ascontiguousarray(np.column_stack(ent_cols) if ent_cols else np.zeros((lmax_p1, 0), np.complex128),
                                       dtype=np.complex128)
        if n_bands:
            i0_min, i1_max = int(band_i0_a.min()), int(band_i1_a.max())
        else:
            i0_min, i1_max = 1, -1
        res = (na, len(legs), n_ent, n_bands, leg_s_a, band_i0_a, band_i1_a, ent_leg_a, ent_ia_a, ent_band_a, leg_w_a,
               term_A, term_B, term_h_arrs, term_S, i0_min, i1_max)
        self._est_cache[key] = (est, res)
        return res

    def _pack_est(self, est, L, act):
        """Build EstDataC for `est` at fixed external wavevector L = (Lx, Ly)."""
        (na, nlegs, n_ent, n_bands, leg_s_a, band_i0_a, band_i1_a, ent_leg_a, ent_ia_a, ent_band_a, leg_w_a,
         term_A, term_B, term_h_arrs, term_S, i0_min, i1_max) = self._est_static(est, act)
        tL = float(np.hypot(L[0], L[1])) - self.shift
        aL = float(np.arctan2(L[1], L[0]))
        tA, tB, th = [], [], []
        for uA, uB, harr, S in zip(term_A, term_B, term_h_arrs, term_S):
            hv = complex(_interp(harr, tL))
            if hv != 0.0:
                tA.append(uA)
                tB.append(uB)
                th.append(hv * np.exp(-1j * S * aL))
        tA_a = np.ascontiguousarray(tA, dtype=np.int32)
        tB_a = np.ascontiguousarray(tB, dtype=np.int32)
        th_a = np.ascontiguousarray(th, dtype=np.complex128)
        ed = EstDataC()
        ed.na = na
        ed.nlegs = nlegs
        ed.n_ent = n_ent
        ed.n_bands = n_bands
        ed.leg_s = leg_s_a.ctypes.data
        ed.band_i0 = band_i0_a.ctypes.data
        ed.band_i1 = band_i1_a.ctypes.data
        ed.ent_leg = ent_leg_a.ctypes.data
        ed.ent_ia = ent_ia_a.ctypes.data
        ed.ent_band = ent_band_a.ctypes.data
        ed.leg_w = leg_w_a.ctypes.data
        ed.nterms = len(tA)
        ed.term_A = tA_a.ctypes.data
        ed.term_B = tB_a.ctypes.data
        ed.term_h = th_a.ctypes.data
        if i0_min <= i1_max:
            rmin = max(0.0, i0_min - 0.5 - 0.5 * self.edge + self.shift - 1e-12)
            rmax = i1_max + 0.5 + 0.5 * self.edge + self.shift + 1e-12
            ed.rmin2 = 0.0 if rmin <= 0.0 else rmin * rmin
            ed.rmax2 = rmax * rmax
        else:
            ed.rmin2, ed.rmax2 = 1.0, 0.0
        keep = (leg_s_a, band_i0_a, band_i1_a, ent_leg_a, ent_ia_a, ent_band_a, leg_w_a, tA_a, tB_a, th_a)
        return ed, keep

    def _eval_Gw_nz(self, est, L, act):
        """Evaluate nonzero (lv, G(est, l, L - l) * w) on self.lv in active components `act`."""
        lv = np.ascontiguousarray(self.lv, dtype=np.float64)
        w = np.ascontiguousarray(self.w, dtype=np.float64)
        nl = len(lv)
        na = len(act)
        ed, ekeep = self._pack_est(est, L, act)
        if ed.nterms == 0:
            return np.zeros((0, 2), float), np.zeros((0, na, na), np.complex128)
        G = np.empty((nl, na, na), dtype=np.complex128)
        nz = np.empty(nl, dtype=np.int32)
        _bispec_call("eval_G_grid_c",
            ctypes.c_int(nl), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
            ctypes.c_double(float(L[0])), ctypes.c_double(float(L[1])),
            ctypes.c_double(self.shift), ctypes.c_double(self.edge),
            ctypes.byref(ed), ctypes.c_void_p(G.ctypes.data), ctypes.c_void_p(nz.ctypes.data),
            ctypes.c_int(self.nt))
        idx = np.flatnonzero(nz)
        return np.ascontiguousarray(lv[idx], dtype=np.float64), np.ascontiguousarray(G[idx], dtype=np.complex128)

    # ---- Real-TEB fast-path packing & caching -------------------------------------------------------------------
    @staticmethod
    def _ratio_if_prop(a, b, tol=1e-12):
        na = float(np.max(np.abs(a), initial=0.0))
        nb = float(np.max(np.abs(b), initial=0.0))
        if na == 0.0 and nb == 0.0:
            return 1.0
        if na == 0.0 or nb == 0.0:
            return None
        idx = np.unravel_index(int(np.argmax(np.abs(b))), b.shape)
        c = a[idx] / b[idx]
        return c if float(np.max(np.abs(a - c * b))) <= tol * na else None

    @staticmethod
    def _h_conj_match(h2, h1, c, tol=1e-12):
        if len(h2) != len(h1):
            return False
        nh = float(np.max(np.abs(h1), initial=0.0))
        return float(np.max(np.abs(h2 * c - np.conj(h1)), initial=0.0)) <= tol * max(nh, 1e-300)

    def _spec_real_c(self, act):
        """Build/cache SpecDataRealC for parity-symmetric real TEB spectra, or (None, None) to fall back."""
        if not self.real_fast or act not in ((0,), (1, 2), (0, 1, 2)):
            return None, None
        sig = (act, id(self.Ct), id(self.Cg), id(self.Cp), id(self.Cl), id(self.Ht), self.shift, self.edge)
        cached = self._spec_real_cache.get(act)
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2]

        def fail():
            self._spec_real_cache[act] = (sig, None, None)
            return None, None

        def pack_even(C):
            if C is None:
                return None, 0
            T = np.einsum("ia,lab,jb->lij", _UI, C, _UI.conj())
            sc = float(np.max(np.abs(T), initial=0.0))
            if sc > 0.0:
                if float(np.max(np.abs(T.imag))) > 1e-12 * sc:
                    return False, 0
                Tr = T.real
                if float(np.max(np.abs(Tr - Tr.swapaxes(-1, -2)))) > 1e-12 * sc:
                    return False, 0
                row_tb = np.maximum(np.abs(Tr[:, 0, 1]), np.abs(Tr[:, 0, 2]))
                row_eb = np.maximum.reduce([np.abs(Tr[:, 1, 1]), np.abs(Tr[:, 2, 2]), np.abs(Tr[:, 1, 2])])
                if not (_odd_negligible(Tr[:, 0, 2], Tr[:, 0, 0], Tr[:, 2, 2], row_tb)
                        and _odd_negligible(Tr[:, 1, 2], Tr[:, 1, 1], Tr[:, 2, 2], row_eb)):
                    return False, 0
            else:
                Tr = T.real
            arr = np.ascontiguousarray(np.column_stack([Tr[:, 0, 0], Tr[:, 1, 1], Tr[:, 2, 2], Tr[:, 0, 1]]),
                                       dtype=np.float64)
            return arr, len(arr)

        Ct_r, n_ct = pack_even(self.Ct)
        if Ct_r is False:
            return fail()
        Cg_r, n_cg = pack_even(self.Cg)
        if Cg_r is False:
            return fail()
        Cg_sd = None
        Cg_sd_soa = None
        if Cg_r is not None:
            Cg_sd = np.ascontiguousarray(np.column_stack([
                Cg_r[:, 0], 0.5 * (Cg_r[:, 1] + Cg_r[:, 2]), 0.5 * (Cg_r[:, 1] - Cg_r[:, 2]), Cg_r[:, 3]
            ]), dtype=np.float64)
            Cg_sd_soa = np.ascontiguousarray(
                np.vstack([Cg_sd, Cg_sd[-1:]]).T if n_cg > 0 else np.zeros((4, 1), np.float64), dtype=np.float64)
        Cl_r, n_cl = pack_even(self.Cl)
        if Cl_r is False:
            return fail()

        Cp_r, n_cp = None, 0
        if self.Cp is not None:
            T = np.einsum("ia,lab,jb->lij", _UI, self.Cp, _UI.conj())
            sc = float(np.max(np.abs(T), initial=0.0))
            if sc > 0.0:
                if float(np.max(np.abs(T.imag))) > 1e-12 * sc:
                    return fail()
                Tr = T.real
                if float(np.max(np.abs(Tr - Tr.swapaxes(-1, -2)))) > 1e-12 * sc:
                    return fail()
                # the even part of Cperp would add to Cresp (Cg +- i Cperp): negligible against its diagonal
                n = min(len(Tr), n_cg)
                g = Cg_r[:n] if Cg_r is not None else np.zeros((n, 4))
                if n < len(Tr) and float(np.max(np.abs(Tr[n:][:, [0, 1, 2, 0], [0, 1, 2, 1]]), initial=0.0)) > 0.0:
                    return fail()
                r00 = np.abs(g[:, 0]) + np.abs(Tr[:n, 0, 0])
                r01 = np.maximum(np.abs(g[:, 3]), np.maximum(np.abs(Tr[:n, 0, 1]), np.abs(Tr[:n, 0, 2])))
                rpol = np.maximum.reduce([np.abs(g[:, 1]), np.abs(g[:, 2]),
                                          np.abs(Tr[:n, 1, 1]), np.abs(Tr[:n, 2, 2]), np.abs(Tr[:n, 1, 2])])
                if not (_odd_negligible(Tr[:n, 0, 0], g[:, 0], g[:, 0], r00)
                        and _odd_negligible(Tr[:n, 1, 1], g[:, 1], g[:, 1], rpol)
                        and _odd_negligible(Tr[:n, 2, 2], g[:, 2], g[:, 2], rpol)
                        and _odd_negligible(Tr[:n, 0, 1], g[:, 0], g[:, 1], r01)):
                    return fail()
            else:
                Tr = T.real
            Cp_r = np.ascontiguousarray(np.column_stack([Tr[:, 0, 2], Tr[:, 1, 2]]), dtype=np.float64)
            n_cp = len(Cp_r)

        Ht_r, n_ht = None, 0
        if self.Ht is not None:
            H = np.einsum("ia,lcdab,jb->lcdij", _UI, self.Ht, _UI.conj())
            sc = float(np.max(np.abs(H), initial=0.0))
            if sc > 0.0:
                if float(np.max(np.abs(H.imag))) > 1e-12 * sc:
                    return fail()
                Hr = H.real
                if float(np.max(np.abs(Hr - Hr.swapaxes(-1, -2)))) > 1e-12 * sc:
                    return fail()
                if float(np.max(np.abs(Hr[:, 0, 1] - Hr[:, 1, 0]))) > 1e-12 * sc:
                    return fail()
                Hxx, Hyy, Hxy = Hr[:, 0, 0], Hr[:, 1, 1], Hr[:, 0, 1]
                ok = True
                for Hd in (Hxx, Hyy):
                    rtb = np.maximum(np.abs(Hd[:, 0, 1]), np.abs(Hd[:, 0, 2]))
                    reb = np.maximum.reduce([np.abs(Hd[:, 1, 1]), np.abs(Hd[:, 2, 2]), np.abs(Hd[:, 1, 2])])
                    ok = ok and _odd_negligible(Hd[:, 0, 2], Hd[:, 0, 0], Hd[:, 2, 2], rtb)
                    ok = ok and _odd_negligible(Hd[:, 1, 2], Hd[:, 1, 1], Hd[:, 2, 2], reb)
                r00 = np.maximum(np.abs(Hxx[:, 0, 0]), np.abs(Hyy[:, 0, 0]))
                r01 = np.maximum.reduce([np.abs(Hxx[:, 0, 1]), np.abs(Hyy[:, 0, 1]),
                                         np.abs(Hxy[:, 0, 1]), np.abs(Hxy[:, 0, 2])])
                rpol = np.maximum.reduce([np.abs(Hxx[:, 1, 1]), np.abs(Hxx[:, 2, 2]),
                                          np.abs(Hyy[:, 1, 1]), np.abs(Hyy[:, 2, 2]),
                                          np.abs(Hxy[:, 1, 1]), np.abs(Hxy[:, 2, 2]), np.abs(Hxy[:, 1, 2])])
                ok = ok and (_odd_negligible(Hxy[:, 0, 0], Hxx[:, 0, 0], Hyy[:, 0, 0], r00)
                             and _odd_negligible(Hxy[:, 1, 1], Hxx[:, 1, 1], Hyy[:, 1, 1], rpol)
                             and _odd_negligible(Hxy[:, 2, 2], Hxx[:, 2, 2], Hyy[:, 2, 2], rpol)
                             and _odd_negligible(Hxy[:, 0, 1], Hxx[:, 0, 0], Hyy[:, 1, 1], r01))
                if not ok:
                    return fail()
            else:
                Hr = H.real
                Hxx, Hyy, Hxy = Hr[:, 0, 0], Hr[:, 1, 1], Hr[:, 0, 1]
            Ht_r = np.ascontiguousarray(np.column_stack([
                Hxx[:, 0, 0], 0.5 * (Hxx[:, 1, 1] + Hxx[:, 2, 2]), 0.5 * (Hxx[:, 1, 1] - Hxx[:, 2, 2]), Hxx[:, 0, 1],
                Hyy[:, 0, 0], 0.5 * (Hyy[:, 1, 1] + Hyy[:, 2, 2]), 0.5 * (Hyy[:, 1, 1] - Hyy[:, 2, 2]), Hyy[:, 0, 1],
                Hxy[:, 0, 2], Hxy[:, 1, 2],
            ]), dtype=np.float64)
            n_ht = len(Ht_r)
        Ht_soa = (np.ascontiguousarray(np.vstack([Ht_r, Ht_r[-1:]]).T, dtype=np.float64)
                  if (Ht_r is not None and n_ht > 0) else None)

        sd = SpecDataRealC()
        sd.na = len(act)
        sd.shift = self.shift
        sd.edge = self.edge
        sd.inv_edge = 1.0 / self.edge
        sd.n_ct, sd.Ct_teb = n_ct, (Ct_r.ctypes.data if Ct_r is not None else 0)
        sd.n_cg, sd.Cg_teb = n_cg, (Cg_r.ctypes.data if Cg_r is not None else 0)
        sd.Cg_sd = Cg_sd.ctypes.data if Cg_sd is not None else 0
        sd.Cg_sd_soa = Cg_sd_soa.ctypes.data if Cg_sd_soa is not None else 0
        sd.n_cp, sd.Cp_teb = n_cp, (Cp_r.ctypes.data if Cp_r is not None else 0)
        sd.n_cl, sd.Cl_teb = n_cl, (Cl_r.ctypes.data if Cl_r is not None else 0)
        sd.n_ht, sd.Ht_teb = n_ht, (Ht_r.ctypes.data if Ht_r is not None else 0)
        sd.Ht_teb_soa = Ht_soa.ctypes.data if Ht_soa is not None else 0
        keep = (Ct_r, Cg_r, Cg_sd, Cg_sd_soa, Cp_r, Cl_r, Ht_r, Ht_soa)
        self._spec_real_cache[act] = (sig, sd, keep)
        return sd, keep

    def _est_real_static(self, est, act):
        """Fold conjugate pairs of `est` in TEB basis, deduplicate legs, and group terms by leg A.
        Returns None if `est` cannot be represented in the real-TEB fast path."""
        if act not in ((0,), (1, 2), (0, 1, 2)):
            return None
        key = (id(est), act)
        hit = self._est_real_cache.get(key)
        if hit is not None and hit[0] is est:
            return hit[1]

        na = len(act)
        act_l = list(act)
        blocks = [c for c in ([ia for ia, j in enumerate(act_l) if j == 0],
                              [ia for ia, j in enumerate(act_l) if j in (1, 2)]) if c]
        lmax_p1 = est.lmax + 1

        def leg_teb(leg):
            W_spin = np.zeros((lmax_p1, 3), dtype=np.complex128)
            for b, w in est.cW(leg).items():
                W_spin[:, COMPS.index(b)] = w[:lmax_p1]
            # Track spin-basis polarization band of (+2, -2) so E and B with different cuts match the spin-basis path
            nz_p = np.flatnonzero(W_spin[:, 1])
            nz_m = np.flatnonzero(W_spin[:, 2])
            bp = (int(nz_p[0]), int(nz_p[-1])) if len(nz_p) else None
            bm = (int(nz_m[0]), int(nz_m[-1])) if len(nz_m) else None
            if bp is not None and bm is not None and bp != bm:
                p_band = "mismatch"
            else:
                p_band = bp if bp is not None else bm
            V = W_spin @ _U
            return V[:, act_l], p_band

        raw = []
        for t in est.terms:
            VA, pA = leg_teb(t.A)
            VB, pB = leg_teb(t.B)
            h = np.atleast_1d(np.asarray(t.h, dtype=np.complex128))
            if np.any(VA != 0) and np.any(VB != 0) and np.any(h != 0):
                if pA == "mismatch" or pB == "mismatch":
                    self._est_real_cache[key] = (est, None)
                    return None
                raw.append((int(t.A.s), int(t.B.s), int(t.S), VA, VB, h, pA, pB))

        used = [False] * len(raw)
        folded = []
        for i, (sA, sB, S, VA, VB, h, pA, pB) in enumerate(raw):
            if used[i]:
                continue
            if sA == 0 and sB == 0 and S == 0:
                cA = self._ratio_if_prop(VA, np.conj(VA))
                cB = self._ratio_if_prop(VB, np.conj(VB))
                if cA is not None and cB is not None and self._h_conj_match(h, h, cA * cB):
                    used[i] = True
                    folded.append((sA, sB, S, VA, VB, h, pA, pB, 0.5))
                    continue
            found = False
            for j in range(i + 1, len(raw)):
                if used[j]:
                    continue
                sA2, sB2, S2, VA2, VB2, h2, pA2, pB2 = raw[j]
                if sA2 == -sA and sB2 == -sB and S2 == -S and pA2 == pA and pB2 == pB:
                    cA = self._ratio_if_prop(VA2, np.conj(VA))
                    cB = self._ratio_if_prop(VB2, np.conj(VB))
                    if cA is not None and cB is not None and self._h_conj_match(h2, h, cA * cB):
                        used[i] = used[j] = True
                        folded.append((sA, sB, S, VA, VB, h, pA, pB, 1.0))
                        found = True
                        break
                if sA2 == -sB and sB2 == -sA and S2 == -S and pA2 == pB and pB2 == pA:
                    cA = self._ratio_if_prop(VA2, np.conj(VB))
                    cB = self._ratio_if_prop(VB2, np.conj(VA))
                    if cA is not None and cB is not None and self._h_conj_match(h2, h, cA * cB):
                        used[i] = used[j] = True
                        folded.append((sA, sB, S, VA, VB, h, pA, pB, 1.0))
                        found = True
                        break
            if not found:
                self._est_real_cache[key] = (est, None)
                return None

        # Deduplicate legs by (s, p_band, V values)
        legs_s, legs_V, legs_pb = [], [], []
        def add_leg(s, V, pb):
            # the same leg to round-off, compared per block (T, and E/B together) so a weak block is not ignored
            def same(Vu):
                for cols in blocks:
                    nv = float(np.max(np.abs(V[:, cols]), initial=0.0))
                    if float(np.max(np.abs(V[:, cols] - Vu[:, cols]), initial=0.0)) > 1e-15 * max(nv, 1e-300):
                        return False
                return True
            for u, (su, Vu, pbu) in enumerate(zip(legs_s, legs_V, legs_pb)):
                if su == s and pbu == pb and same(Vu):
                    return u
            u = len(legs_s)
            legs_s.append(s)
            legs_V.append(V)
            legs_pb.append(pb)
            return u

        f_terms = []
        for sA, sB, S, VA, VB, h, pA, pB, mult in folded:
            uA = add_leg(sA, VA, pA)
            uB = add_leg(sB, VB, pB)
            f_terms.append((uA, uB, h, S, mult))

        # Extract nonzero real/imag entries per leg: T has no basis-transform mixing (col_tol = 0); (E, B) drops
        # <=1e-14 roundoff relative to the polarization block only, and uses the spin-basis polarization band p_band
        pol_ia = [ia for ia, idx in enumerate(act_l) if idx in (1, 2)]
        bands, band_map = [], {}
        raw_ents = []  # (band_idx, slot, leg_u, is_im, col)
        for u, (V, pb) in enumerate(zip(legs_V, legs_pb)):
            pol_tol = 1e-14 * float(np.max(np.abs(V[:, pol_ia]), initial=0.0)) if pol_ia else 0.0
            for is_im, part in ((0, V.real), (1, V.imag)):
                for ia in range(na):
                    is_pol = act_l[ia] in (1, 2)
                    col = part[:, ia]
                    tol = pol_tol if is_pol else 0.0
                    if float(np.max(np.abs(col), initial=0.0)) <= tol:
                        continue
                    nz = np.flatnonzero(np.abs(col) > tol)
                    if len(nz):
                        bpair = pb if (is_pol and pb is not None) else (int(nz[0]), int(nz[-1]))
                        if bpair not in band_map:
                            band_map[bpair] = len(bands)
                            bands.append(bpair)
                        bidx = band_map[bpair]
                        slot = u * (2 * na) + is_im * na + ia
                        raw_ents.append((bidx, slot, u, is_im, col))

        n_bands = len(bands)
        nlegs = len(legs_s)
        leg_bmask = np.zeros(nlegs, dtype=np.uint32)
        leg_has_im = np.zeros(nlegs, dtype=np.int32)
        for bidx, slot, u, is_im, col in raw_ents:
            leg_bmask[u] |= np.uint32(1 << bidx) if n_bands <= 32 else np.uint32(1)
            if is_im:
                leg_has_im[u] = 1

        raw_ents.sort(key=lambda x: (x[0], x[1]))
        band_off = [0]
        cur = 0
        for b in range(n_bands):
            while cur < len(raw_ents) and raw_ents[cur][0] == b:
                cur += 1
            band_off.append(cur)

        n_ent = len(raw_ents)
        ent_slot_a = np.ascontiguousarray([x[1] for x in raw_ents], dtype=np.int32)
        band_i0_a = np.ascontiguousarray([b[0] for b in bands], dtype=np.int32)
        band_i1_a = np.ascontiguousarray([b[1] for b in bands], dtype=np.int32)
        band_off_a = np.ascontiguousarray(band_off, dtype=np.int32)
        leg_s_a = np.ascontiguousarray(legs_s, dtype=np.int32)
        leg_w_a = np.ascontiguousarray(
            np.column_stack([x[4] for x in raw_ents]) if raw_ents else np.zeros((lmax_p1, 0), np.float64),
            dtype=np.float64)
        max_abs_s = max((abs(s) for s in legs_s), default=0)

        # Group folded terms by uA
        grp_map = {}
        grp_order = []
        for uA, uB, h, S, mult in f_terms:
            if uA not in grp_map:
                grp_map[uA] = []
                grp_order.append(uA)
            grp_map[uA].append((uB, h, S, mult))

        if n_bands:
            i0_min, i1_max = int(band_i0_a.min()), int(band_i1_a.max())
        else:
            i0_min, i1_max = 1, -1

        res = (na, nlegs, n_ent, n_bands, max_abs_s, leg_s_a, leg_bmask, leg_has_im, band_i0_a, band_i1_a,
               band_off_a, ent_slot_a, leg_w_a, grp_order, grp_map, i0_min, i1_max)
        self._est_real_cache[key] = (est, res)
        return res

    def _pack_est_real(self, est, L, act):
        """Build EstDataRealC for `est` at fixed L, or (None, None) if not real-TEB."""
        st = self._est_real_static(est, act)
        if st is None:
            return None, None
        (na, nlegs, n_ent, n_bands, max_abs_s, leg_s_a, leg_bmask, leg_has_im, band_i0_a, band_i1_a,
         band_off_a, ent_slot_a, leg_w_a, grp_order, grp_map, i0_min, i1_max) = st
        tL = float(np.hypot(L[0], L[1])) - self.shift
        aL = float(np.arctan2(L[1], L[0]))
        grp_A, grp_off, tB, thr, thi = [], [0], [], [], []
        for uA in grp_order:
            start = len(tB)
            for uB, harr, S, mult in grp_map[uA]:
                hv = complex(_interp(harr, tL)) * mult
                if hv != 0.0:
                    z = hv * np.exp(-1j * S * aL)
                    tB.append(uB)
                    thr.append(z.real)
                    thi.append(z.imag)
            if len(tB) > start:
                grp_A.append(uA)
                grp_off.append(len(tB))

        grp_A_a = np.ascontiguousarray(grp_A, dtype=np.int32)
        grp_off_a = np.ascontiguousarray(grp_off, dtype=np.int32)
        tB_a = np.ascontiguousarray(tB, dtype=np.int32)
        thr_a = np.ascontiguousarray(thr, dtype=np.float64)
        thi_a = np.ascontiguousarray(thi, dtype=np.float64)

        ed = EstDataRealC()
        ed.na = na
        ed.nlegs = nlegs
        ed.n_ent = n_ent
        ed.n_bands = n_bands
        ed.max_abs_s = max_abs_s
        ed.leg_s = leg_s_a.ctypes.data
        ed.leg_bmask = leg_bmask.ctypes.data
        ed.leg_has_im = leg_has_im.ctypes.data
        ed.band_i0 = band_i0_a.ctypes.data
        ed.band_i1 = band_i1_a.ctypes.data
        ed.band_off = band_off_a.ctypes.data
        ed.ent_slot = ent_slot_a.ctypes.data
        ed.leg_w = leg_w_a.ctypes.data
        ed.ngroups = len(grp_A)
        ed.grp_A = grp_A_a.ctypes.data
        ed.grp_off = grp_off_a.ctypes.data
        ed.nterms = len(tB)
        ed.term_B = tB_a.ctypes.data
        ed.term_hr = thr_a.ctypes.data
        ed.term_hi = thi_a.ctypes.data
        if i0_min <= i1_max:
            rmin = max(0.0, i0_min - 0.5 - 0.5 * self.edge + self.shift - 1e-12)
            rmax = i1_max + 0.5 + 0.5 * self.edge + self.shift + 1e-12
            ed.rmin2 = 0.0 if rmin <= 0.0 else rmin * rmin
            ed.rmax2 = rmax * rmax
        else:
            ed.rmin2, ed.rmax2 = 1.0, 0.0
        keep = (leg_s_a, leg_bmask, leg_has_im, band_i0_a, band_i1_a, band_off_a,
                ent_slot_a, leg_w_a, grp_A_a, grp_off_a, tB_a, thr_a, thi_a)
        return ed, keep

    def _eval_Gw_nz_real(self, ed_r, L, act):
        """Evaluate nonzero (lv, G_TEB * w) on self.lv in real TEB basis."""
        lv = np.ascontiguousarray(self.lv, dtype=np.float64)
        w = np.ascontiguousarray(self.w, dtype=np.float64)
        nl = len(lv)
        na = len(act)
        if ed_r.nterms == 0:
            return np.zeros((0, 2), float), np.zeros((0, na, na), np.float64)
        G = np.empty((nl, na, na), dtype=np.float64)
        nz = np.empty(nl, dtype=np.int32)
        _bispec_call("eval_G_grid_real_c",
            ctypes.c_int(nl), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
            ctypes.c_double(float(L[0])), ctypes.c_double(float(L[1])),
            ctypes.c_double(self.shift), ctypes.c_double(self.edge),
            ctypes.byref(ed_r), ctypes.c_void_p(G.ctypes.data), ctypes.c_void_p(nz.ctypes.data),
            ctypes.c_int(self.nt))
        idx = np.flatnonzero(nz)
        return np.ascontiguousarray(lv[idx], dtype=np.float64), np.ascontiguousarray(G[idx], dtype=np.float64)

    def _field_code(self, field):
        if field not in _FIELD_CODE:
            raise ValueError(f"unknown field {field!r}")
        if field in MODULATIONS and self.Cl is None:
            raise ValueError(f"the response to {field} needs the lensed spectra Clen")
        return _FIELD_CODE[field]

    # ---- building blocks at arbitrary wavevectors (arrays (..., 2) -> (..., 3, 3) over COMPS) -------------------
    def _t(self, v):
        return np.hypot(v[..., 0], v[..., 1]) - self.shift

    def spec(self, C, v):
        """Spectra matrix C^{bc} (spin basis) at the wavevectors v (no phases: isotropic)."""
        t = self._t(v)
        out = np.zeros(np.shape(t) + (3, 3), complex)
        for i in range(3):
            for j in range(3):
                if np.any(C[:, i, j]):
                    out[..., i, j] = _interp(C[:, i, j], t)
        return out

    def pair(self, C, v):
        """<X_b(v) X_b'(-v)> = C^{b,-b'}(v)."""
        return self.spec(C, v)[..., NEG]

    def G(self, est, l1, l2, sym=True):
        """Weights G^{bb'}(l1, l2) of est (module docstring), symmetrized in the legs (sym=True)."""
        if sym:
            return 0.5 * (self.G(est, l1, l2, False) + np.swapaxes(self.G(est, l2, l1, False), -1, -2))
        L = l1 + l2
        tL, t1, t2 = self._t(L), self._t(l1), self._t(l2)
        aL, a1, a2 = _ang(L), _ang(l1), _ang(l2)
        out = np.zeros(np.shape(tL) + (3, 3), complex)
        cache = {}
        for t in est.terms:
            h = _interp(np.atleast_1d(t.h), tL)
            if not np.any(h):
                continue
            ph = h * np.exp(1j * (t.A.s * a1 + t.B.s * a2 - t.S * aL))
            for leg, tt, k in ((t.A, t1, 0), (t.B, t2, 1)):
                if (id(leg), k) not in cache:
                    cache[id(leg), k] = {COMPS.index(b): _band(w, tt, self.edge) for b, w in est.cW(leg).items()}
            WA, WB = cache[id(t.A), 0], cache[id(t.B), 1]
            for ib, wa in WA.items():
                for ibp, wb in WB.items():
                    out[..., ib, ibp] += ph * wa * wb
        return out

    def f(self, l1, l2, field="lens"):
        """First-order response f^{bb'}(l1, l2) of <X_b(l1) X_b'(l2)> to field(l1 + l2): "lens" (phi, with Cperp if
        given), "curl" (the curl potential), a modulation (MODULATIONS: amp, tau, rot, with Clen) or "src"."""
        e12 = np.exp(1j * (_ang(l1) - _ang(l2)))
        P1, P2 = e12[..., None, None] ** _B[None, :], e12[..., None, None] ** (-_B[:, None])    # e12^{b'}, e12^{-b}
        if field in ("lens", "curl"):
            Q = l1 + l2
            if field == "curl":
                Q = np.stack([-Q[..., 1], Q[..., 0]], -1)
            perp = lambda v: np.stack([-v[..., 1], v[..., 0]], -1)  # noqa: E731
            out = (_dot(Q, l1)[..., None, None] * self.pair(self.Cg, l1) * P1
                   + _dot(Q, l2)[..., None, None] * self.pair(self.Cg, l2) * P2)
            if self.Cp is not None:
                out = out + (_dot(Q, perp(l1))[..., None, None] * self.pair(self.Cp, l1) * P1
                             + _dot(Q, perp(l2))[..., None, None] * self.pair(self.Cp, l2) * P2)
            return out
        if field == "src":
            out = np.zeros(np.shape(e12) + (3, 3), complex)
            out[..., 0, 0] = 1.0
            return out
        if field not in MODULATIONS:
            raise ValueError(f"unknown field {field!r}")
        if self.Cl is None:
            raise ValueError(f"the response to {field} needs the lensed spectra Clen")
        m = np.array([MODULATIONS[field][b] for b in COMPS])
        C1, C2 = self.pair(self.Cl, l1), self.pair(self.Cl, l2)
        return m[None, :] * C1 * P1 + m[:, None] * C2 * P2

    def _H(self, p, v1, v2):
        """v1_a v2_b H_ab(p) in the fixed frame, spin basis with the phases of p: conj(u_b(p)) [.] u_c(p),
        u_b = exp(-i b phi_p); H_ab = p_a p_b Cg(p) without gradgrad."""
        u = np.exp(-1j * _ang(p)[..., None] * _B)
        ph = np.conj(u)[..., :, None] * u[..., None, :]
        if self.Ht is None:
            return (_dot(v1, p) * _dot(v2, p))[..., None, None] * self.spec(self.Cg, p) * ph
        r = np.hypot(p[..., 0], p[..., 1])
        a = _ang(p)
        c, s = np.cos(a), np.sin(a)
        w1 = np.stack([c * v1[..., 0] + s * v1[..., 1], c * v1[..., 1] - s * v1[..., 0]], -1)    # frame of p
        w2 = np.stack([c * v2[..., 0] + s * v2[..., 1], c * v2[..., 1] - s * v2[..., 0]], -1)
        t = r - self.shift
        Hf = np.zeros(np.shape(t) + (2, 2, 3, 3), complex)
        for a_ in range(2):
            for b_ in range(a_, 2):
                for i in range(3):
                    for j in range(3):
                        col = self.Ht[:, a_, b_, i, j]
                        if np.any(col):
                            Hf[..., a_, b_, i, j] = _interp(col, t) * r ** 2
                            if b_ != a_:
                                Hf[..., b_, a_, i, j] = Hf[..., a_, b_, i, j]
        return np.einsum("...a,...b,...abij->...ij", w1, w2, Hf) * ph

    def f2(self, l1, l2, q1, q2, kinds=("lens", "lens")):
        """Second-order response f2^{bb'}(l1, l2; q1, q2) of <X_b(l1) X_b'(l2)> (q1 + q2 = l1 + l2); kinds: "lens"
        or "curl" for each lens mode."""
        _check_kinds(kinds, ("lens", "curl"))
        vs = [q if k == "lens" else np.stack([-q[..., 1], q[..., 0]], -1) for q, k in zip((q1, q2), kinds)]
        l3 = -l2                      # pair form: f2^{bb'}(l1, l2) = f2conj^{b,-b'}(l1, -l2)
        ul = np.exp(-1j * _ang(l1)[..., None] * _B)
        ul3 = np.exp(-1j * _ang(l3)[..., None] * _B)
        out = 0.0
        for S, sg in (((), 1.0), ((0,), -1.0), ((1,), -1.0), ((0, 1), 1.0)):
            p = l1 - sum((q1, q2)[k] for k in S) if S else l1
            if len(S) == 2:
                p = l3 + 0.0 * p
            out = out + sg * (ul[..., :, None] * self._H(p, vs[0], vs[1]) * np.conj(ul3)[..., None, :])
        return out[..., NEG]

    # ---- kernels ----------------------------------------------------------------------------------------------
    def _vec(self, v):
        v = np.asarray(v, float)
        if not np.all(np.isfinite(v)):
            raise ValueError("wavevectors must be finite")
        if v.ndim == 0 or v.shape[-1] != 2:
            raise ValueError("wavevectors must have a last axis of length 2")
        return v

    def R2u(self, L1, q1, q3=None, kinds=("lens", "lens"), est=None):
        """Second-order mean response R2u(L1; q1, q3) of est (default x), q3 = L1 - q1 (vectors; q1 may be an array
        of shape (n, 2))."""
        est = est or self.x
        _check_kinds(kinds, ("lens", "curl"))
        L1, q1 = self._vec(L1), self._vec(q1)
        q3 = L1 - q1 if q3 is None else self._vec(q3)
        if not np.allclose(q1 + q3, L1):
            raise ValueError("need q1 + q3 = L1")
        q1s = np.ascontiguousarray(np.atleast_2d(q1), dtype=np.float64)
        q3s = np.atleast_2d(q3)
        if q3s.shape != q1s.shape:
            if len(q3s) != 1:
                raise ValueError("q3 must have the shape of q1 (or be a single vector)")
            q3s = np.broadcast_to(q3s, q1s.shape)
        q3s = np.ascontiguousarray(q3s, dtype=np.float64)
        nq_ = len(q1s)
        act = self._active(est)
        if not act or nq_ == 0:
            out = np.zeros(nq_, complex)
            return out if np.ndim(q1) > 1 else out[0]
        sd_r, srkeep = self._spec_real_c(act)
        ed_r, erkeep = (self._pack_est_real(est, L1, act) if sd_r is not None else (None, None))
        if sd_r is not None and ed_r is not None:
            if ed_r.nterms == 0:
                return np.zeros(nq_, complex) if np.ndim(q1) > 1 else 0.0j
            lv_nz, Gw = self._eval_Gw_nz_real(ed_r, L1, act)
            if len(lv_nz) == 0:
                out = np.zeros(nq_, complex)
                return out if np.ndim(q1) > 1 else out[0]
            out_r = np.empty(nq_, dtype=np.float64)
            _bispec_call("r2u_real_c",
                ctypes.c_int(len(lv_nz)), ctypes.c_void_p(lv_nz.ctypes.data), ctypes.c_void_p(Gw.ctypes.data),
                ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
                ctypes.c_int(nq_), ctypes.c_void_p(q1s.ctypes.data), ctypes.c_void_p(q3s.ctypes.data),
                ctypes.c_int(_FIELD_CODE[kinds[0]]), ctypes.c_int(_FIELD_CODE[kinds[1]]),
                ctypes.byref(sd_r), ctypes.c_void_p(out_r.ctypes.data), ctypes.c_int(self.nt))
            out = out_r.astype(np.complex128)
            return out if np.ndim(q1) > 1 else out[0]
        sd, skeep = self._spec_c(act)
        if nq_ == 1:
            ed, ekeep = self._pack_est(est, L1, act)
            if ed.nterms == 0:
                return np.zeros(1, complex) if np.ndim(q1) > 1 else 0.0j
            lv = np.ascontiguousarray(self.lv, dtype=np.float64)
            w = np.ascontiguousarray(self.w, dtype=np.float64)
            re, im = ctypes.c_double(0.0), ctypes.c_double(0.0)
            _bispec_call("r2u_single_c",
                ctypes.c_int(len(lv)), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
                ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
                ctypes.c_double(float(q1s[0, 0])), ctypes.c_double(float(q1s[0, 1])),
                ctypes.c_double(float(q3s[0, 0])), ctypes.c_double(float(q3s[0, 1])),
                ctypes.c_int(_FIELD_CODE[kinds[0]]), ctypes.c_int(_FIELD_CODE[kinds[1]]),
                ctypes.byref(ed), ctypes.byref(sd), ctypes.byref(re), ctypes.byref(im), ctypes.c_int(self.nt))
            val = complex(re.value, im.value)
            return np.array([val], complex) if np.ndim(q1) > 1 else val
        lv_nz, Gw = self._eval_Gw_nz(est, L1, act)
        if len(lv_nz) == 0:
            out = np.zeros(nq_, complex)
            return out if np.ndim(q1) > 1 else out[0]
        out = np.empty(nq_, dtype=np.complex128)
        _bispec_call("r2u_c",
            ctypes.c_int(len(lv_nz)), ctypes.c_void_p(lv_nz.ctypes.data),
            ctypes.c_void_p(Gw.ctypes.data),
            ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
            ctypes.c_int(nq_), ctypes.c_void_p(q1s.ctypes.data), ctypes.c_void_p(q3s.ctypes.data),
            ctypes.c_int(_FIELD_CODE[kinds[0]]), ctypes.c_int(_FIELD_CODE[kinds[1]]),
            ctypes.byref(sd), ctypes.c_void_p(out.ctypes.data), ctypes.c_int(self.nt))
        return out if np.ndim(q1) > 1 else out[0]

    def Su(self, L1, L2, field="lens"):
        """First-order response of the pair cumulant <xbar(L1) ybar(L2)>_c to field(L1 + L2)."""
        L1, L2 = self._vec(L1), self._vec(L2)
        fcode = self._field_code(field)
        act = self._active(self.x, self.y)
        if not act:
            return 0.0j
        sd_r, srkeep = self._spec_real_c(act)
        if sd_r is not None:
            ex_r, ekx_r = self._pack_est_real(self.x, L1, act)
            ey_r, eky_r = (self._pack_est_real(self.y, L2, act) if ex_r is not None else (None, None))
            if ex_r is not None and ey_r is not None:
                if ex_r.nterms == 0 or ey_r.nterms == 0:
                    return 0.0j
                lv = np.ascontiguousarray(self.lv, dtype=np.float64)
                w = np.ascontiguousarray(self.w, dtype=np.float64)
                re = ctypes.c_double(0.0)
                _bispec_call("su_real_c",
                    ctypes.c_int(len(lv)), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
                    ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
                    ctypes.c_double(float(L2[0])), ctypes.c_double(float(L2[1])),
                    ctypes.c_int(fcode), ctypes.byref(ex_r), ctypes.byref(ey_r), ctypes.byref(sd_r),
                    ctypes.byref(re), ctypes.c_int(self.nt))
                return complex(re.value, 0.0)
        sd, skeep = self._spec_c(act)
        ex, ekx = self._pack_est(self.x, L1, act)
        ey, eky = self._pack_est(self.y, L2, act)
        if ex.nterms == 0 or ey.nterms == 0:
            return 0.0j
        lv = np.ascontiguousarray(self.lv, dtype=np.float64)
        w = np.ascontiguousarray(self.w, dtype=np.float64)
        re, im = ctypes.c_double(0.0), ctypes.c_double(0.0)
        _bispec_call("su_c",
            ctypes.c_int(len(lv)), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
            ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
            ctypes.c_double(float(L2[0])), ctypes.c_double(float(L2[1])),
            ctypes.c_int(fcode), ctypes.byref(ex), ctypes.byref(ey), ctypes.byref(sd),
            ctypes.byref(re), ctypes.byref(im), ctypes.c_int(self.nt))
        return complex(re.value, im.value)

    def T0u(self, L1, L2):
        """Triple cumulant <xbar(L1) ybar(L2) zbar(L3)>, L3 = -L1 - L2, for an isotropic Gaussian CMB."""
        L1, L2 = self._vec(L1), self._vec(L2)
        L3 = -L1 - L2
        act = self._active(self.x, self.y, self.z)
        if not act:
            return 0.0j
        sd_r, srkeep = self._spec_real_c(act)
        if sd_r is not None:
            ex_r, ekx_r = self._pack_est_real(self.x, L1, act)
            ey_r, eky_r = (self._pack_est_real(self.y, L2, act) if ex_r is not None else (None, None))
            ez_r, ekz_r = (self._pack_est_real(self.z, L3, act) if ey_r is not None else (None, None))
            if ex_r is not None and ey_r is not None and ez_r is not None:
                if ex_r.nterms == 0 or ey_r.nterms == 0 or ez_r.nterms == 0:
                    return 0.0j
                lv = np.ascontiguousarray(self.lv, dtype=np.float64)
                w = np.ascontiguousarray(self.w, dtype=np.float64)
                re = ctypes.c_double(0.0)
                _bispec_call("t0u_real_c",
                    ctypes.c_int(len(lv)), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
                    ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
                    ctypes.c_double(float(L2[0])), ctypes.c_double(float(L2[1])),
                    ctypes.byref(ex_r), ctypes.byref(ey_r), ctypes.byref(ez_r), ctypes.byref(sd_r),
                    ctypes.byref(re), ctypes.c_int(self.nt))
                return complex(re.value, 0.0)
        sd, skeep = self._spec_c(act)
        ex, ekx = self._pack_est(self.x, L1, act)
        ey, eky = self._pack_est(self.y, L2, act)
        ez, ekz = self._pack_est(self.z, L3, act)
        if ex.nterms == 0 or ey.nterms == 0 or ez.nterms == 0:
            return 0.0j
        lv = np.ascontiguousarray(self.lv, dtype=np.float64)
        w = np.ascontiguousarray(self.w, dtype=np.float64)
        re, im = ctypes.c_double(0.0), ctypes.c_double(0.0)
        _bispec_call("t0u_c",
            ctypes.c_int(len(lv)), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
            ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
            ctypes.c_double(float(L2[0])), ctypes.c_double(float(L2[1])),
            ctypes.byref(ex), ctypes.byref(ey), ctypes.byref(ez), ctypes.byref(sd),
            ctypes.byref(re), ctypes.byref(im), ctypes.c_int(self.nt))
        return complex(re.value, im.value)

    def response(self, L, est=None, field=None):
        """Flat-sky response of est (default x) at the wavevector L to field (default est.field or lens), on this
        grid: int_l G f (for checks; FlatSkyBiases.response is the accurate one)."""
        est = est or self.x
        field = field or getattr(est, "field", None) or "lens"
        fcode = self._field_code(field)
        L = self._vec(L)
        act = self._active(est)
        if not act:
            return 0.0j
        sd_r, srkeep = self._spec_real_c(act)
        if sd_r is not None:
            ed_r, ek_r = self._pack_est_real(est, L, act)
            if ed_r is not None:
                if ed_r.nterms == 0:
                    return 0.0j
                lv = np.ascontiguousarray(self.lv, dtype=np.float64)
                w = np.ascontiguousarray(self.w, dtype=np.float64)
                re = ctypes.c_double(0.0)
                _bispec_call("response_real_c",
                    ctypes.c_int(len(lv)), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
                    ctypes.c_double(float(L[0])), ctypes.c_double(float(L[1])),
                    ctypes.c_int(fcode), ctypes.byref(ed_r), ctypes.byref(sd_r),
                    ctypes.byref(re), ctypes.c_int(self.nt))
                return complex(re.value, 0.0)
        sd, skeep = self._spec_c(act)
        ed, ek = self._pack_est(est, L, act)
        if ed.nterms == 0:
            return 0.0j
        lv = np.ascontiguousarray(self.lv, dtype=np.float64)
        w = np.ascontiguousarray(self.w, dtype=np.float64)
        re, im = ctypes.c_double(0.0), ctypes.c_double(0.0)
        _bispec_call("response_c",
            ctypes.c_int(len(lv)), ctypes.c_void_p(lv.ctypes.data), ctypes.c_void_p(w.ctypes.data),
            ctypes.c_double(float(L[0])), ctypes.c_double(float(L[1])),
            ctypes.c_int(fcode), ctypes.byref(ed), ctypes.byref(sd),
            ctypes.byref(re), ctypes.byref(im), ctypes.c_int(self.nt))
        return complex(re.value, im.value)

    def N0u(self, L):
        """Gaussian noise <xbar(L) ybar(-L)> / delta on this grid (for checks)."""
        L = self._vec(L)
        l = self.lv
        Gx = self.G(self.x, l, L - l)
        Gy = self.G(self.y, -l, -L + l)
        return 2 * np.einsum("nij,npq,nip,njq,n->", Gx, Gy, self.pair(self.Ct, l), self.pair(self.Ct, L - l), self.w)

    # ---- loop terms (third order in the lenses) ---------------------------------------------------------------
    def qgrid(self, nq=(48, 32), qmin=2.0, qmax=None):
        """Log-polar grid of lens modes q: nq = (radial Gauss-Legendre points in ln q, angles) from qmin to qmax
        (default 2 lmax).  Returns the modes (n, 2) and weights w, int d^2q/(2 pi)^2 F(q) = sum(w F)."""
        qmax = 2 * self.lmax if qmax is None else qmax
        if not 0 < qmin < qmax:
            raise ValueError(f"need 0 < qmin < qmax, not qmin = {qmin}, qmax = {qmax}")
        x, w = np.polynomial.legendre.leggauss(int(nq[0]))
        a, b = np.log(qmin), np.log(qmax)
        r = np.exp(0.5 * (b - a) * (x + 1) + a)
        wr = 0.5 * (b - a) * w * r
        th = (np.arange(int(nq[1])) + 0.5) * 2 * np.pi / int(nq[1])
        R, TH = np.meshgrid(r, th, indexing="ij")
        qv = np.stack([R * np.cos(TH), R * np.sin(TH)], -1).reshape(-1, 2)
        return qv, (np.outer(wr * r, np.full(int(nq[1]), 2 * np.pi / int(nq[1]))) / (2 * np.pi) ** 2).ravel()

    def _chunks(self, nq, chunk):
        m = max(1, int(chunk) // nq)
        for i in range(0, len(self.lv), m):
            yield slice(i, i + m)

    def pair_loops(self, L1, L2, clpp, nq=(48, 32), qmin=2.0, chunk=200000, kinds=("lens", "lens"), q=None,
                   qmax=None):
        """Terms of the pair cumulant <xbar(L1) ybar(L2)>_CMB,c with no isotropic link, to third order in the lenses
        (unnormalized; L1, L2 wavevectors, L3 = -L1 - L2):

          2 Tr[G_x D1 G_y D1] = int_q Ku(q) phi(q) phi(L1 + L2 - q)             (the kernel of N1 off the diagonal),
          4 Tr[G_x D1 G_y D2] -> S3u phi(-L3), the lens of D1 contracted with one lens of D2:
              S3u = 4 int_q C^phiphi_q int_l G_x(l, L1 - l) f(L1 - l, l') G_y(l', L2 - l') f2(L2 - l', l; -q, -L3),

        l' = q - L1 + l.  clpp: C^phiphi indexed by multipole (interpolated at |q| - shift).  Returns the lens modes
        q of qgrid(nq, qmin, qmax) (or q = (modes, weights)), their weights, Ku(q) and S3u; divide by R_x(L1)
        R_y(L2) (and apply field_norm per lensing/curl leg: n_x(L1) n_y(L2) for Ku, n_x(L1) n_y(L2) / n_lens(L3) for
        S3u) to normalize.  kinds: the fields of the two first-order links of Ku ("lens", "curl", ...; S3u is always
        for lensing).  chunk: retained for API compatibility (unused by the C/OpenMP kernel).  At L2 = -L1, int_q Ku
        C^phiphi_q is the flat-sky N1 (unnormalized).  The response spectra should reach
        lmax + min(|L3|, max(|L1|, |L2|)) for S3u (at most 2 lmax for |L1|, |L2| <= lmax; zero beyond, with a warning when
        the band reaches further)."""
        _check_kinds(kinds, tuple(_FIELD_CODE))
        k0, k1 = self._field_code(kinds[0]), self._field_code(kinds[1])
        L1, L2 = self._vec(L1), self._vec(L2)
        qv, wq = self._lens_modes(clpp, nq, qmin, qmax, q)
        # f2 has the CMB at l + L3 and l + q = -(L3 + L2 - l'), with l and L1 - l, and l' and L2 - l', in the band
        need = 0
        for Li in (L1, L2):
            in_band = np.hypot(*(Li - self.lv).T) <= self._rmax()
            if np.any(in_band):
                need = max(need, int(np.hypot(*(self.lv[in_band] - L1 - L2).T).max() - self.shift))
        have = min(len(self.Cg), len(self.Ht) if self.Ht is not None else len(self.Cg)) - 1
        if have < need:
            warnings.warn(f"the response spectra end at {have} < {need}: S3u (Q of pair_kernels) lacks the CMB modes beyond; "
                          "pass a larger spec_lmax (the kernel K is not affected)", UserWarning, stacklevel=2)
        qv_c = np.ascontiguousarray(qv, dtype=np.float64)
        nq_ = len(qv_c)
        act = self._active(self.x, self.y)
        K = np.zeros(nq_, dtype=np.complex128)
        S = np.zeros(nq_, dtype=np.complex128)
        if act and nq_ > 0:
            sd_r, srkeep = self._spec_real_c(act)
            ex_r, ekx_r = (self._pack_est_real(self.x, L1, act) if sd_r is not None else (None, None))
            ey_r, eky_r = (self._pack_est_real(self.y, L2, act) if ex_r is not None else (None, None))
            if sd_r is not None and ex_r is not None and ey_r is not None:
                if ex_r.nterms > 0 and ey_r.nterms > 0:
                    lv_nz, Gw = self._eval_Gw_nz_real(ex_r, L1, act)
                    if len(lv_nz) > 0:
                        Kr = np.zeros(nq_, dtype=np.float64)
                        Sr = np.zeros(nq_, dtype=np.float64)
                        _bispec_call("pair_loops_real_c",
                            ctypes.c_int(len(lv_nz)), ctypes.c_void_p(lv_nz.ctypes.data),
                            ctypes.c_void_p(Gw.ctypes.data),
                            ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
                            ctypes.c_double(float(L2[0])), ctypes.c_double(float(L2[1])),
                            ctypes.c_int(nq_), ctypes.c_void_p(qv_c.ctypes.data),
                            ctypes.c_int(k0), ctypes.c_int(k1), ctypes.byref(ey_r), ctypes.byref(sd_r),
                            ctypes.c_void_p(Kr.ctypes.data), ctypes.c_void_p(Sr.ctypes.data), ctypes.c_int(self.nt))
                        K = Kr.astype(np.complex128)
                        S = Sr.astype(np.complex128)
            else:
                lv_nz, Gw = self._eval_Gw_nz(self.x, L1, act)
                ey, eky = self._pack_est(self.y, L2, act)
                if len(lv_nz) > 0 and ey.nterms > 0:
                    sd, skeep = self._spec_c(act)
                    _bispec_call("pair_loops_c",
                        ctypes.c_int(len(lv_nz)), ctypes.c_void_p(lv_nz.ctypes.data), ctypes.c_void_p(Gw.ctypes.data),
                        ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
                        ctypes.c_double(float(L2[0])), ctypes.c_double(float(L2[1])),
                        ctypes.c_int(nq_), ctypes.c_void_p(qv_c.ctypes.data),
                        ctypes.c_int(k0), ctypes.c_int(k1), ctypes.byref(ey), ctypes.byref(sd),
                        ctypes.c_void_p(K.ctypes.data), ctypes.c_void_p(S.ctypes.data), ctypes.c_int(self.nt))
        cl = _interp(np.asarray(clpp, float), self._t(qv))
        return qv, wq, 2 * K, 4 * np.sum(wq * cl * S)

    def _ring110(self, L1, L2, L3, ests, qv, wq, chunk):
        """Isotropic link between estimators 2 and 3; estimator 1 has first-order links to both, with lens modes q
        and -q (legs: 1 (l, L1 - l); 2 (l', L2 - l'); 3 (l' - L2, -L1 - l'); l' = q - l)."""
        e1, e2, e3 = ests
        act = self._active(e1, e2, e3)
        qv_c = np.ascontiguousarray(qv, dtype=np.float64)
        wq_c = np.ascontiguousarray(wq, dtype=np.float64)
        if not act or len(qv_c) == 0:
            return 0.0j
        sd_r, srkeep = self._spec_real_c(act)
        if sd_r is not None:
            e1_r, ek1_r = self._pack_est_real(e1, L1, act)
            e2_r, ek2_r = (self._pack_est_real(e2, L2, act) if e1_r is not None else (None, None))
            e3_r, ek3_r = (self._pack_est_real(e3, L3, act) if e2_r is not None else (None, None))
            if e1_r is not None and e2_r is not None and e3_r is not None:
                if e1_r.nterms == 0 or e2_r.nterms == 0 or e3_r.nterms == 0:
                    return 0.0j
                lv_nz, G1w = self._eval_Gw_nz_real(e1_r, L1, act)
                if len(lv_nz) == 0:
                    return 0.0j
                re = ctypes.c_double(0.0)
                _bispec_call("ring110_real_c",
                    ctypes.c_int(len(lv_nz)), ctypes.c_void_p(lv_nz.ctypes.data), ctypes.c_void_p(G1w.ctypes.data),
                    ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
                    ctypes.c_double(float(L2[0])), ctypes.c_double(float(L2[1])),
                    ctypes.c_int(len(qv_c)), ctypes.c_void_p(qv_c.ctypes.data), ctypes.c_void_p(wq_c.ctypes.data),
                    ctypes.byref(e2_r), ctypes.byref(e3_r), ctypes.byref(sd_r),
                    ctypes.byref(re), ctypes.c_int(self.nt))
                return complex(re.value, 0.0)
        lv_nz, G1w = self._eval_Gw_nz(e1, L1, act)
        if len(lv_nz) == 0:
            return 0.0j
        e2c, ek2 = self._pack_est(e2, L2, act)
        e3c, ek3 = self._pack_est(e3, L3, act)
        if e2c.nterms == 0 or e3c.nterms == 0:
            return 0.0j
        sd, skeep = self._spec_c(act)
        re, im = ctypes.c_double(0.0), ctypes.c_double(0.0)
        _bispec_call("ring110_c",
            ctypes.c_int(len(lv_nz)), ctypes.c_void_p(lv_nz.ctypes.data), ctypes.c_void_p(G1w.ctypes.data),
            ctypes.c_double(float(L1[0])), ctypes.c_double(float(L1[1])),
            ctypes.c_double(float(L2[0])), ctypes.c_double(float(L2[1])),
            ctypes.c_int(len(qv_c)), ctypes.c_void_p(qv_c.ctypes.data), ctypes.c_void_p(wq_c.ctypes.data),
            ctypes.byref(e2c), ctypes.byref(e3c), ctypes.byref(sd),
            ctypes.byref(re), ctypes.byref(im), ctypes.c_int(self.nt))
        return complex(re.value, im.value)

    def T2loop(self, L1, L2, clpp, nq=(80, 32), qmin=2.0, chunk=400000, q=None, qmax=None):
        """Coupled first-order (N1-type) term of the triple cumulant <xbar(L1) ybar(L2) zbar(L3)>, L3 = -L1 - L2
        (unnormalized): rings of the three estimators with one isotropic link and two first-order links
        whose lens modes are contracted with C^phiphi, summed over the estimator with the two lens links.  Divide by
        R_x(L1) R_y(L2) R_z(L3) and multiply by field_norm per lensing/curl leg to normalize.  Lens modes as
        pair_loops (qgrid(nq, qmin, qmax), default qmax 2 lmax, or q).  chunk: retained for API compatibility (unused
        by the C/OpenMP kernel)."""
        L1, L2 = self._vec(L1), self._vec(L2)
        L3 = -L1 - L2
        qv, wq = self._lens_modes(clpp, nq, qmin, qmax, q)
        wq = wq * _interp(np.asarray(clpp, float), self._t(qv))
        x, y, z = self.x, self.y, self.z
        return sum(self._ring110(a, b, c, e, qv, wq, chunk) for a, b, c, e in
                   ((L1, L2, L3, (x, y, z)), (L2, L1, L3, (y, x, z)), (L3, L2, L1, (z, y, x))))

    # ---- normalized kernels on triangles of multipoles ------------------------------------------------------------
    def vectors(self, L1, L2, L3):
        """Wavevectors of lengths L_i + shift summing to zero for the multipoles L1, L2, L3 (triangle)."""
        s = self.shift
        return triangle(L1 + s, L2 + s, L3 + s)

    def _check_L(self, Ls, ests, minimum=1):
        """Multipoles of the kernels: minimum <= L, and within the estimator's h_L."""
        for L, e in zip(Ls, ests):
            if np.ndim(L) != 0:
                raise ValueError("the multipoles must be scalars (only R takes arrays of L2 and L3)")
            if not np.isfinite(L) or L < minimum:
                raise ValueError(f"the multipoles must be finite and >= {minimum}, not {L}")
            if e is not None:
                Lh = max((len(np.atleast_1d(t_.h)) - 1 for t_ in e.terms), default=-1)
                if L > Lh:
                    raise ValueError(f"L = {L} is beyond the estimator's Lmax = {Lh}")

    def R_of(self, est, L):
        """Response of est to its own field at the multipole L on this grid (the default normalization)."""
        key = (id(est), float(L))
        hit = self._Rc.get(key)
        if hit is None or hit[0] is not est:
            hit = self._Rc[key] = (est, self.response(np.array([float(L) + self.shift, 0.0]), est))
        return hit[1]

    def _norm(self, i, est, L):
        if self.resp is not None and self.resp[i] is not None:
            r = np.asarray(self.resp[i])
            if L > len(r) - 1:
                raise ValueError(f"resp[{i}] ends at L = {len(r) - 1} < {L}")
            return np.interp(L, np.arange(len(r)), r.real) + 1j * np.interp(L, np.arange(len(r)), r.imag)
        return self.R_of(est, L)

    def R(self, L1, L2, L3, norm="kappa", kinds=("lens", "lens")):
        """Second-order mean-response kernel of x at L1 for the lens fields kinds = (a, b) at L2, L3 (dimensionless
        for lensing/curl estimators in the same normalization): N^(2)_{xhat a' b'} = R C^{a a'}_{L2} C^{b b'}_{L3}
        (fields in the normalization norm, "kappa" for lensing and curl).  L1 is a scalar multipole; L2
        and L3 may be scalars (returning a scalar) or 1D arrays of equal length (evaluated in a single batched C
        call via R2u, returning a 1D array).  Returns 0.0 (or zeros) if the normalizing response at L1 vanishes;
        parity-odd combinations flip sign under L2 <-> L3 (orientation of `vectors`)."""
        if np.ndim(L1) != 0:
            raise ValueError("L1 must be a scalar multipole (L2 and L3 may be 1D arrays)")
        _check_kinds(kinds, ("lens", "curl"))
        scalar = np.ndim(L2) == 0 and np.ndim(L3) == 0
        if scalar:
            self._check_L((L1, L2, L3), (self.x, None, None))
            need = self.lmax + max(L2, L3)
        else:
            L2, L3 = np.broadcast_arrays(np.asarray(L2, float), np.asarray(L3, float))
            if L2.ndim != 1:
                raise ValueError("L2 and L3 must be scalars or 1D arrays")
            self._check_L((L1,), (self.x,))
            if len(L2) == 0:
                return np.zeros(0, float)
            if not (np.all(np.isfinite(L2)) and np.all(np.isfinite(L3))):
                raise ValueError("multipoles must be finite")
            self._check_L((float(np.min(L2)), float(np.min(L3))), (None, None))
            need = self.lmax + max(float(np.max(L2)), float(np.max(L3)))
        for name, n in (("response spectra (Cresp)", len(self.Cg) - 1),
                        ("gradgrad", None if self.Ht is None else len(self.Ht) - 1)):
            if n is not None and n < need:
                raise ValueError(f"the {name} end at {n} < lmax + max(L2, L3) = {need}, reached by f2")
        denom = self._norm(0, self.x, L1)
        v1, v2, v3 = self.vectors(L1, L2, L3)
        if denom == 0:
            return 0.0 if scalar else np.zeros(len(L2), float)
        r2 = self.R2u(v1, -v2, -v3, kinds=kinds)
        n = _fnorm(L1, norm, self.x.field) / (_fnorm(L2, norm, kinds[0]) * _fnorm(L3, norm, kinds[1]))
        val = n * r2 / denom
        return _real(val) if scalar else _real_arr(val)

    def S(self, L1, L2, L3, norm="kappa", field="lens"):
        """First-order kernel of the pair cumulant: N^(1)_{xhat yhat a} = S C^{field, a}_{L3}.  Returns
        0.0 if a normalizing response vanishes; parity-odd combinations flip sign under odd permutations of
        (L1, L2, L3) (orientation of `vectors`)."""
        self._check_L((L1, L2, L3), (self.x, self.y, None))
        denom = self._norm(0, self.x, L1) * self._norm(1, self.y, L2)
        v1, v2, v3 = self.vectors(L1, L2, L3)
        if denom == 0:
            return 0.0
        su = self.Su(v1, v2, field)
        n = _fnorm(L1, norm, self.x.field) * _fnorm(L2, norm, self.y.field) / _fnorm(L3, norm, field)
        return _real(n * su / denom)

    def T0(self, L1, L2, L3, norm="kappa"):
        """Gaussian (N^(0)) bispectrum of the normalized estimators x, y, z at L1, L2, L3.  Returns 0.0
        if a normalizing response vanishes; parity-odd combinations flip sign under odd permutations of (L1, L2, L3)
        (orientation of `vectors`)."""
        self._check_L((L1, L2, L3), (self.x, self.y, self.z))
        denom = self._norm(0, self.x, L1) * self._norm(1, self.y, L2) * self._norm(2, self.z, L3)
        v1, v2, v3 = self.vectors(L1, L2, L3)
        if denom == 0:
            return 0.0
        t0 = self.T0u(v1, v2)
        n = _fnorm(L1, norm, self.x.field) * _fnorm(L2, norm, self.y.field) * _fnorm(L3, norm, self.z.field)
        return _real(n * t0 / denom)

    def pair_kernels(self, L1, L2, L3, clpp, norm="kappa", nq=(48, 32), qmin=2.0, kinds=("lens", "lens"), q=None,
                     qmax=None):
        """Normalized third-order pair-loop kernels on the triangle (L1, L2, L3) (estimators x at L1, y at L2, third
        leg L3; wrapper around pair_loops): returns (qv, wq, K, Q) where

          K(q) = n_x(L1) n_y(L2) Ku(q) / [R_x(L1) R_y(L2)],          N^(3/2)_P = int_q K(q) B^{phi phi a}(q, -v3 - q, L3),
          Q    = n_x(L1) n_y(L2) S3u / [R_x(L1) R_y(L2) n_lens(L3)], N^(2)_P   = Q C^{kappa a}_{L3}  (norm="kappa"),

        with v1, v2, v3 = vectors(L1, L2, L3) so that the two internal lens modes have wavevectors q and -v3 - q
        (K stays in phi normalization on the internal lens legs, so sum(wq * clpp_q * K) = N1 in the power-spectrum
        limit v2 = -v1).  With the default grids Q is within 1% on ordinary triangles and a few per cent on
        squeezed ones (two long legs and a short one), where the integral over the lens modes partly cancels; it can be
        tens of per cent off where the long legs are deep in the noise-dominated range (check with a finer nq).
        Returns zeros if a normalizing response vanishes (pass resp= for the full-sky responses, whose zeros the
        grid response lacks); parity-odd combinations flip sign under
        odd permutations of (L1, L2, L3)."""
        self._check_L((L1, L2, L3), (self.x, self.y, None))
        _check_kinds(kinds, tuple(_FIELD_CODE))
        v1, v2, v3 = self.vectors(L1, L2, L3)
        self = self._loops()
        denom = self._norm(0, self.x, L1) * self._norm(1, self.y, L2)
        if denom == 0:
            qv, wq = self._lens_modes(clpp, nq, qmin, qmax, q)
            return qv, wq, np.zeros(len(qv), float), 0.0
        qv, wq, Ku, S3u = self.pair_loops(v1, v2, clpp, nq=nq, qmin=qmin, kinds=kinds, q=q, qmax=qmax)
        nxy = _fnorm(L1, norm, self.x.field) * _fnorm(L2, norm, self.y.field)
        K = _real_arr(nxy * Ku / denom)
        Q = _real(nxy / _fnorm(L3, norm, "lens") * S3u / denom)
        return qv, wq, K, Q

    def T1(self, L1, L2, L3, clpp, norm="kappa", nq=(80, 32), qmin=2.0, q=None, qmax=None):
        """Normalized coupled first-order (N1-type) triple cumulant N^(1)_T of estimators x, y, z on the triangle
        (L1, L2, L3) (wrapper around T2loop, parallel to T0).  For squeezed triangles the three rings nearly cancel
        and need the 80 radial lens modes of the default nq (40 are up to 40% off).  Returns 0.0 if a normalizing response vanishes;
        parity-odd combinations flip sign under odd permutations of (L1, L2, L3)."""
        self._check_L((L1, L2, L3), (self.x, self.y, self.z))
        v1, v2, v3 = self.vectors(L1, L2, L3)
        self = self._loops()
        denom = self._norm(0, self.x, L1) * self._norm(1, self.y, L2) * self._norm(2, self.z, L3)
        if denom == 0:
            return 0.0
        t2 = self.T2loop(v1, v2, clpp, nq=nq, qmin=qmin, q=q, qmax=qmax)
        n = _fnorm(L1, norm, self.x.field) * _fnorm(L2, norm, self.y.field) * _fnorm(L3, norm, self.z.field)
        return _real(n * t2 / denom)

    T2 = T1                # earlier name (T2 of terms and rings has three lens-induced covariances)

    # ---- rings of three lens-induced covariances -------------------------------------------------------------------
    def _ring_values(self, v, l, q, p, bisp):
        """Sum over the placements of the second-order link of Tr[G f G f G f2], and Tr[G f G f G f] (if bisp), at the points
        l, q, p (arrays (n, 2)): one CMB mode, and the lens modes of the first two links (_bispec.c, ring_lensed_c)."""
        l, q, p, v = (np.ascontiguousarray(a, dtype=np.float64) for a in (l, q, p, v))
        ests = self.x, self.y, self.z
        g, b = np.zeros(len(l)), np.zeros(len(l)) if bisp else None
        act = self._active(*ests)
        if not act:
            return g, b
        name, (sd, keep) = "ring_lensed_real_c", self._spec_real_c(act)
        eds = [self._pack_est_real(e, x, act) for e, x in zip(ests, v)] if sd is not None else [(None, None)]
        if any(e[0] is None for e in eds):
            name, (sd, keep) = "ring_lensed_c", self._spec_c(act)
            eds = [self._pack_est(e, x, act) for e, x in zip(ests, v)]
        if any(e[0].nterms == 0 for e in eds):
            return g, b
        ptr = lambda a: ctypes.c_void_p(None if a is None else a.ctypes.data)  # noqa: E731
        _bispec_call(name, ctypes.c_long(len(l)), ptr(l), ptr(q), ptr(p), ptr(v), (ctypes.c_void_p * 3)(*(ctypes.addressof(e[0]) for e in eds)),
                     ctypes.byref(sd), ptr(g), ptr(b), ctypes.c_int(self.nt))
        return g, b

    def rings(self, L1, L2, L3, clpp, bispectrum=None, norm="kappa", n=2 ** 16, nrep=8, qmin=2.0, qmax=None, seed=0):
        """Rings of three lens-induced covariances in the third cumulant of the normalized estimators x, y, z,
        8 Tr[G_x D G_y D G_z D], at the order of the signal: (T2) two first-order links and one of second order, whose lens modes are
        contracted with those of the other two by clpp (three placements), and (T32) three first-order links with the bispectrum
        of the lenses (as in terms; None: 0).  They are not removed by realization-dependent subtraction.

        The integrals over one CMB mode and two lens modes in [qmin, qmax] (default 2 lmax) use nrep independently scrambled Sobol
        sequences of n points (a power of two), with the density of the moduli adapted to the integrands in short first runs.
        Returns (T2, T32), and their standard errors from the scatter of the sequences: with the defaults (about a second) typically
        0.5-2% of T2, more where the placements cancel (some squeezed triangles).  The response spectra should reach lmax + min(qmax, 2000), as for the means of terms."""
        from scipy.stats import qmc

        from .n32 import phi_bispectrum
        ests = self.x, self.y, self.z
        self._check_L((L1, L2, L3), ests)
        if int(nrep) < 2:
            raise ValueError("nrep must be at least 2")
        qmax = 2.0 * self.lmax if qmax is None else float(qmax)
        if not 0 < qmin < qmax:
            raise ValueError(f"need 0 < qmin < qmax, not qmin = {qmin}, qmax = {qmax}")
        clpp = np.asarray(clpp, float)
        if clpp.ndim != 1 or qmax - self.shift > len(clpp) - 1:
            raise ValueError(f"clpp must be a one-dimensional array to qmax = {qmax:g}")
        have = min(len(self.Cg), len(self.Cg if self.Ht is None else self.Ht)) - 1
        need = self.lmax + min(int(np.ceil(qmax)), N2M_QMAX_MARGIN)
        if have < need:
            raise ValueError(f"the response spectra end at {have} < lmax + min(qmax, {N2M_QMAX_MARGIN}) = {need}, needed for "
                             "the second-order response (Cresp / gradgrad, or spec_lmax)")
        v = self.vectors(L1, L2, L3)
        nrm = 8 * np.prod([self._mean_norm(i, e, L, norm) for i, (e, L) in enumerate(zip(ests, (L1, L2, L3)))])
        b = None if bispectrum is None else phi_bispectrum(bispectrum, norm, self.shift, qmin, qmax)

        def run(n, seed, maps, bisp=False):
            """The integrands at the points of one sequence, and the moduli (l, ln q, ln p); maps: nodes and cell densities."""
            u = qmc.Sobol(6, seed=seed).random(n)
            x, k, w = [], [], 1 / (2 * np.pi) ** 3
            for j, (t, d) in enumerate(maps):
                c = np.concatenate([[0.0], np.cumsum(d * np.diff(t))])
                i = np.clip(np.searchsorted(c, u[:, 2 * j], side="right") - 1, 0, len(d) - 1)
                x.append(t[i] + (u[:, 2 * j] - c[i]) / d[i])
                r = np.exp(x[j]) if j else x[j]
                w = w * r ** (2 if j else 1) / d[i]
                a = 2 * np.pi * u[:, 2 * j + 1]
                k.append(np.stack([r * np.cos(a), r * np.sin(a)], -1))
            g, h = self._ring_values(v, *k, bisp)
            _, q, p = k
            g = g * w * _interp(clpp, self._t(q)) * _interp(clpp, self._t(p))
            if bisp:
                ok = np.flatnonzero(h)
                h[ok] *= w[ok] * b(*(np.hypot(*m[ok].T) for m in (q, p, q + p)))
            return x, g, h

        nodes = [np.linspace(0, self._rmax() + self.edge / 2, 25)] + [np.linspace(np.log(qmin), np.log(qmax), 25)] * 2
        maps = [(t, np.full(24, 1 / (t[-1] - t[0]))) for t in nodes]
        rng = np.random.SeedSequence(seed).generate_state(int(nrep) + 2)
        for s in rng[:2]:              # density proportional to the rms of the (normalized) integrands over the other variables
            x, *gh = run(2 ** 14, s, maps, b is not None)
            w = sum(y ** 2 / np.sum(y ** 2) for y in gh if y is not None and np.any(y))
            if not np.any(w):
                return np.zeros(2), np.zeros(2)
            rms2 = [np.histogram(y, t, weights=w)[0] * d for y, (t, d) in zip(x, maps)]
            rms2[1] = rms2[2] = rms2[1] + rms2[2]
            maps = []
            for t, y in zip(nodes, rms2):
                y = np.sqrt(np.convolve(np.pad(y, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid"))
                maps.append((t, 0.9 * y / np.sum(y * np.diff(t)) + 0.1 / (t[-1] - t[0])))
        val = np.array([[np.mean(g), 0.0 if h is None else np.mean(h)] for _, g, h in (run(int(n), s, maps, b is not None) for s in rng[2:])])
        val = np.real(nrm * val)
        return val.mean(0), val.std(0, ddof=1) / np.sqrt(len(val))

    # ---- all the terms of a reconstruction bispectrum ---------------------------------------------------------------
    def _rotated(self, i):
        """These kernels with the estimators (x, y, z) replaced by the cyclic permutation that starts with the i-th."""
        k = copy.copy(self)
        o = [(i + j) % 3 for j in range(3)]
        k.x, k.y, k.z = ((self.x, self.y, self.z)[j] for j in o)
        k.resp = None if self.resp is None else tuple(self.resp[j] for j in o)
        return k

    def terms(self, L1, L2, L3, clpp, tracers=(), bispectrum=None, norm="kappa", nq=(48, 32), nq_T2=(80, 32), qmin=2.0,
              qmax=None, n_rings=2 ** 16):
        """Terms of the bispectrum of three reconstructions (x, y, z), of two and a tracer a (tracers = [C^{kappa a}]) or
        of one and two tracers (tracers = [C^{kappa a}, C^{kappa b}]), at the multipoles L1, L2, L3 with the tracers last.
        clpp: the lensing power spectrum; the tracer spectra are arrays from L = 0 in the normalization norm of the lenses.
        bispectrum: optional B(L1, L2, L3) of the lenses (and tracers), a function of arrays of multipoles in the
        normalization norm; tabulate a slow one (TabulatedBispectrum), as the rings evaluate it at 10^5 to 10^6 triangles.  Returns
        a dictionary with

          signal  the bispectrum (with bispectrum)
          M       second-order means, R C C for each reconstruction
          P1      response of the noise to a lens, S C for each pair of reconstructions
          T0, T1  Gaussian bispectrum of the noise, and its part of first order in clpp (three reconstructions)
          P2      pairs with both covariances induced by lenses: response of N1 to a lens, Q C, and the N1 kernel
                  with the second-order mean of the third reconstruction
          P32     the N1 kernel with the bispectrum of the lenses (with bispectrum)
          T2, T32 rings of three lens-induced covariances (three reconstructions): of second order in clpp, and with the
                  bispectrum of the lenses (with bispectrum); see rings, which also gives their Monte Carlo errors
          raw     sum of all of these
          rd      the sum after realization-dependent subtraction (maps.rd_bispectrum): signal + M + P2 + P32 + T2 + T32

        qmax is the largest lens mode of the loops, default 2 lmax.  n_rings: points per sequence of rings (0: leave T2 and T32 out).
        For the second-order mean in P2 the response spectra and gradgrad must reach lmax + min(qmax, 2000), and lens modes
        beyond their range are left out."""
        if len(tracers) > 2:
            raise ValueError("tracers must have at most two spectra")
        L = (L1, L2, L3)
        n = 3 - len(tracers)
        legs = (self.x, self.y, self.z)[:n]
        self._check_L(L, legs + (None,) * len(tracers))
        clpp = np.asarray(clpp, float)
        r = [(_fnorm(L[i], norm, e.field) / _fnorm(L[i], norm, "lens") if self._norm(i, e, L[i]) != 0 else 0.0)
             if e.field in ("lens", None) else
             self._mean_norm(i, e, L[i], norm) * self.response(np.array([L[i] + self.shift, 0.0]), e, "lens")
             / _fnorm(L[i], norm, "lens") for i, e in enumerate(legs)]                    # 1 for lensing estimators
        for name, c, top in [("clpp", clpp, max(L[:n]))] + [("tracers", np.asarray(c), x) for c, x in zip(tracers, L[n:])]:
            if len(c) - 1 < top:
                raise ValueError(f"{name} ends at L = {len(c) - 1} < {top}")
        P = [r[i] * _fnorm(L[i], norm, "lens") ** 2 * _interp(clpp, L[i]) for i in range(n)]
        P += [_interp(np.asarray(c, float), x) for c, x in zip(tracers, L[n:])]
        o = dict.fromkeys(("M", "P1", "T0", "T1", "P2"), 0.0)
        b = None
        if bispectrum is not None:
            from .n32 import phi_bispectrum
            b = phi_bispectrum(bispectrum, norm, self.shift)
            o["signal"] = np.prod(r) * float(np.asarray(bispectrum(*(np.array([float(x)]) for x in L)))[0])
            o["P32"] = 0.0
        qm = 2 * self.lmax if qmax is None else float(qmax)
        if n == 3:
            have = min(len(self.Cg), len(self.Cg if self.Ht is None else self.Ht)) - 1
            need = self.lmax + min(int(np.ceil(qm)), N2M_QMAX_MARGIN)
            if have < need:
                raise ValueError(f"the response spectra end at {have} < lmax + min(qmax, {N2M_QMAX_MARGIN}) = {need}, needed for "
                                 "the second-order response (Cresp / gradgrad, or spec_lmax)")
            o["T0"] = self.T0(*L, norm=norm)
            o["T1"] = self.T1(*L, clpp, norm=norm, nq=nq_T2, qmin=qmin, qmax=qm)
            if n_rings:
                (o["T2"], t), _ = self.rings(*L, clpp, bispectrum, norm=norm, n=n_rings, qmin=qmin, qmax=qm)
                if bispectrum is not None:
                    o["T32"] = t
        for i in range(n):
            j, m = (i + 1) % 3, (i + 2) % 3
            k = self._rotated(i)
            t = L[i], L[j], L[m]
            o["M"] += k.R(*t, norm=norm) * P[j] * P[m]
            if j >= n:                                                                   # (not a pair of reconstructions)
                continue
            o["P1"] += k.S(*t, norm=norm) * P[m]
            qv, wq, K, Q = k.pair_kernels(*t, clpp, norm=norm, nq=nq, qmin=qmin, qmax=qm)
            o["P2"] += Q * P[m]
            v3 = k.vectors(*t)[2]
            q, p = np.hypot(*qv.T), np.hypot(*(v3 + qv).T)
            ok = (p >= qmin) & (p <= qm)
            w = np.where(ok, 2 * p ** 4 / (q ** 4 + p ** 4) * wq * K, 0.0)               # (K is symmetric in the two modes)
            if b is not None:
                o["P32"] += (r[m] if m < n else 1.0) * _fnorm(L[m], norm, "lens") * np.sum(
                    w * b(q, p, np.full(len(q), L[m] + self.shift)))
            if m < n:
                lo = k._loops()
                r2 = np.zeros(len(q), complex)
                ok &= np.maximum(q, p) <= have - self.lmax
                r2[ok] = lo.R2u(v3, -qv[ok], est=k.z) * lo._mean_norm(2, k.z, L[m], norm)
                o["P2"] += np.sum(w * r2 * _interp(clpp, q - self.shift) * _interp(clpp, p - self.shift))
        o = {a: _real(v) for a, v in o.items()}
        o["raw"] = sum(o.values())
        o["rd"] = sum(o.get(a, 0.0) for a in ("signal", "M", "P2", "P32", "T2", "T32"))
        return o

    # ---- second-order mean-squared power-spectrum bias N^(2)_M ----------------------------------------------------
    def N2_Mu(self, Ls, clpp, nq=(40, 32), qmin=2.0, qmax=None, mirror=True):
        """Unnormalized second-order mean-squared power-spectrum bias of estimators x and y at the multipoles Ls
        (flat sky; the counterpart of the pair bias FlatN2.N2u):

          N^(2)u_{M,xy}(L) = (1/2) int_q R2u_x(L; q, L - q) conj(R2u_y(L; q, L - q)) C^phiphi_q C^phiphi_|L - q|.

        Uses the symmetry q <-> L - q with the partition of unity |L - q|^4 / (|q|^4 + |L - q|^4) on the log-polar
        grid qgrid(nq, qmin, qmax), cutting both lens radii to [qmin, qmax].  qmax defaults to
        max(2 lmax, lmax + 2000), at least the lmax + 2000 of FlatN2 (the lens modes of the second-order response are not bounded by 2 lmax:
        stopping there is 5-20% low for lmax of a few hundred); clpp must reach qmax and the response spectra
        lmax + min(qmax, 2000) (both raise otherwise; R2u treats the response spectra as zero beyond their end, where
        the lens modes carry negligible weight).  mirror: compute only the lens modes on one side of L and take the
        others from the reflection symmetry of the kernels (checked for each L; an even number of angles nq[1]).
        Divide by R_x(L) conj(R_y(L)) and apply field_norm per leg to normalize (or call N2_M)."""
        Ls = np.atleast_1d(np.asarray(Ls, float))
        if Ls.ndim != 1:
            raise ValueError("Ls must be a 1D sequence of multipoles")
        if np.any(Ls < 0) or not np.all(np.isfinite(Ls)):
            raise ValueError("multipoles Ls must be finite and non-negative")
        if np.iscomplexobj(clpp) or np.ndim(clpp) != 1:
            raise ValueError("clpp must be a real one-dimensional array")
        clpp = np.asarray(clpp, float)
        qm = max(2 * self.lmax, self.lmax + N2M_QMAX_MARGIN) if qmax is None else float(qmax)
        if qm > len(clpp) - 1:
            what = f"qmax = {qm:g}"
            if qmax is None:
                what = f"the default qmax = max(2 lmax, lmax + {N2M_QMAX_MARGIN}) = {qm}"
            raise ValueError(f"clpp ends at L' = {len(clpp) - 1} < {what}: give C^phiphi to there (or a smaller "
                             "qmax to truncate the lens modes deliberately)")
        need = self.lmax + min(int(np.ceil(qm)), N2M_QMAX_MARGIN)
        have = min(len(self.Cg), len(self.Ht) if self.Ht is not None else len(self.Cg)) - 1
        if have < need:
            raise ValueError(f"the response spectra end at {have} < lmax + min(qmax, {N2M_QMAX_MARGIN}) = {need}, "
                             "needed for the second-order response of N2_M (Cresp / gradgrad, or spec_lmax)")
        if not 0 < float(qmin) < float(qm):
            raise ValueError(f"need 0 < qmin < qmax, not qmin = {qmin}, qmax = {qm}")
        if len(Ls) == 0:
            return np.zeros(0, float)
        qv, wq = self.qgrid(nq, qmin=float(qmin), qmax=float(qm))
        qn = np.hypot(qv[:, 0], qv[:, 1])
        cl_q = _interp(clpp, qn - self.shift)
        qn4 = qn ** 4
        out = np.zeros(len(Ls), complex)
        same = self.y is self.x
        # With L along x the kernels of estimators of definite parity obey R2u(L; q reflected in the x axis) =
        # +- conj(R2u(L; q)) (+ lensing-like, - curl-like), so half of the lens modes suffice: the relation is
        # checked on a subset of the reflected modes for each L and estimator, and the rest are computed when it
        # does not hold (estimators of mixed parity).
        nth = int(nq[1])
        up = mir = probe = None
        if mirror and nth % 2 == 0 and nth >= 4:
            j = np.arange(len(qv)) % nth
            up = np.flatnonzero(j < nth // 2)
            mir = up + (nth - 1 - 2 * j[up])                                 # the reflected modes, theta -> -theta
            probe = np.arange(0, len(up), nth // 2 + 1)                      # one per ring, cycling in angle

        def r2(Lv, est):
            if up is None:
                return self.R2u(Lv, qv, est=est)
            r = np.empty(len(qv), complex)
            both = self.R2u(Lv, qv[np.concatenate([up, mir[probe]])], est=est)
            r[up] = both[:len(up)]
            a, b = both[len(up):], np.conj(r[up[probe]])
            tol = 1e-9 * max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
            if np.all(np.abs(a - b) <= tol):
                r[mir] = np.conj(r[up])
            elif np.all(np.abs(a + b) <= tol):
                r[mir] = -np.conj(r[up])
            else:
                r[mir] = self.R2u(Lv, qv[mir], est=est)
            return r

        for i, L in enumerate(Ls):
            Lv = np.array([float(L) + self.shift, 0.0])
            d = np.hypot(Lv[0] - qv[:, 0], -qv[:, 1])
            d4 = d ** 4
            w_pou = d4 / np.maximum(qn4 + d4, 1e-300)
            cl_d = np.where((qmin <= d) & (d <= qm), _interp(clpp, d - self.shift), 0.0)
            rx = r2(Lv, self.x)
            ry = rx if same else r2(Lv, self.y)
            out[i] = np.sum(w_pou * wq * rx * np.conj(ry) * cl_q * cl_d)
        return _real_arr(out)

    def N2_M(self, Ls, clpp, norm="kappa", nq=(40, 32), qmin=2.0, qmax=None, mirror=True):
        """Normalized second-order mean-squared power-spectrum bias N^(2)_M of estimators x and y at the multipoles
        Ls (flat sky; returns 0 for lens/curl at L < 1 and where a normalizing response vanishes: the grid response
        does not vanish where the full-sky one does, e.g. temperature curl at L = 1, so pass resp= or use
        Reconstruction.N2_M).  Close to L = 2 lmax the default nq is not enough (15% low at 1.93 lmax for lmax 3000; within
        1% for L <= 1.7 lmax)."""
        Ls = np.atleast_1d(np.asarray(Ls, float))
        if Ls.ndim != 1:
            raise ValueError("Ls must be a 1D sequence of multipoles")
        if np.any(Ls < 0) or not np.all(np.isfinite(Ls)):
            raise ValueError("multipoles Ls must be finite and non-negative")
        # L = 0 is a physical mode of fields other than lens/curl (amp, tau, rot, src), as in N2
        lmin_L = 1 if (self.x.field in ("lens", "curl") or self.y.field in ("lens", "curl")) else 0
        pos = Ls >= lmin_L
        if np.any(pos):
            self._check_L((float(np.max(Ls[pos])),) * 2, (self.x, self.y), minimum=lmin_L)
        out = np.zeros(len(Ls), complex)
        if not np.any(pos):
            return out.real
        self = self._loops()
        Lp = Ls[pos]
        nu = self.N2_Mu(Lp, clpp, nq=nq, qmin=qmin, qmax=qmax, mirror=mirror)
        den = np.array([self._norm(0, self.x, L) * np.conj(self._norm(1, self.y, L)) for L in Lp])
        nf = _fnorm(Lp, norm, self.x.field) * _fnorm(Lp, norm, self.y.field)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[pos] = np.where(np.abs(den) > 0, nf * nu / np.where(np.abs(den) > 0, den, 1.0), 0.0)
        return _real_arr(out)

    def N1(self, Ls, cl, field="lens", norm="kappa", nq=(48, 32), qmin=2.0, qmax=None):
        """N1 of the estimators x and y at the multipoles Ls from the power of any field that changes the CMB at first order:
        the lenses ("lens", cl = C^phiphi: close to Reconstruction.N1, which is faster and has the full sky), or another
        ("curl": field rotation from post-Born lensing or gravitational waves, cl = C^omegaomega of the curl potential;
        "rot": anisotropic birefringence; "tau", "amp", or "src": modulations and sources), e.g. the bias of a lensing power
        spectrum by rotation, or of a birefringence estimate by itself.  cl: the power spectrum indexed by multipole, to qmax
        (default 2 lmax, where the kernel vanishes beyond; pass a smaller qmax to truncate the lens modes).  norm: of the
        output, for lensing and curl estimators.  Correlations of the field with the unlensed CMB are not included."""
        Ls = np.atleast_1d(np.asarray(Ls, float))
        if Ls.ndim != 1:
            raise ValueError("Ls must be a 1D sequence of multipoles")
        if np.any(Ls < 0) or not np.all(np.isfinite(Ls)):
            raise ValueError("multipoles Ls must be finite and non-negative")
        lmin_L = 1 if (self.x.field in ("lens", "curl") or self.y.field in ("lens", "curl")) else 0
        pos = Ls >= lmin_L
        if np.any(pos):
            self._check_L((float(np.max(Ls[pos])),) * 2, (self.x, self.y), minimum=lmin_L)
        out = np.zeros(len(Ls), complex)
        if not np.any(pos):
            return out.real
        self = self._loops()
        cl = np.asarray(cl, float)
        for i in np.flatnonzero(pos):
            L = Ls[i]
            v = np.array([L + self.shift, 0.0])
            with warnings.catch_warnings():                      # (S3u is not used)
                warnings.filterwarnings("ignore", message="the response spectra end")
                qv, wq, Ku, _ = self.pair_loops(v, -v, cl, nq=nq, qmin=qmin, qmax=qmax, kinds=(field, field))
            c = np.interp(np.hypot(*qv.T) - self.shift, np.arange(len(cl)), cl)
            out[i] = np.sum(wq * Ku * c) * self._mean_norm(0, self.x, L, norm) * np.conj(self._mean_norm(1, self.y, L, norm))
        return _real_arr(out)

    # ---- bispectrum of the lenses: N^(3/2) ------------------------------------------------------------------------
    def mean2u(self, Ls, b, est=None, nq=(40, 32), qmin=2.0, qmax=None):
        """Mean of the unnormalized estimator est (default x) at second order in the lenses, correlated with a third field
        a: (1/2) int_q R2u(L; q, L - q) b(|q|, |L - q|, |L|) at the multipoles Ls, for the bispectrum b(q1, q2, q3) of phi, phi
        and a at three wavenumbers (arrays), real and symmetric in the first two (flatsky.n32.phi_bispectrum).  Lens modes as
        N2_Mu, on the grid qgrid(nq, qmin, qmax) with q the smaller of the two."""
        Ls = np.atleast_1d(np.asarray(Ls, float))
        if Ls.ndim != 1 or np.any(Ls < 0) or not np.all(np.isfinite(Ls)):
            raise ValueError("Ls must be a 1D sequence of finite non-negative multipoles")
        qm = max(2 * self.lmax, self.lmax + N2M_QMAX_MARGIN) if qmax is None else float(qmax)
        need = self.lmax + min(int(np.ceil(qm)), N2M_QMAX_MARGIN)
        have = min(len(self.Cg), len(self.Ht) if self.Ht is not None else len(self.Cg)) - 1
        if have < need:
            raise ValueError(f"the response spectra end at {have} < lmax + min(qmax, {N2M_QMAX_MARGIN}) = {need}, needed for "
                             "the second-order response (Cresp / gradgrad, or spec_lmax)")
        qv, wq = self.qgrid(nq, qmin=float(qmin), qmax=float(qm))
        qn = np.hypot(*qv.T)
        out = np.zeros(len(Ls), complex)
        for i, L in enumerate(Ls):
            Lv = np.array([L + self.shift, 0.0])
            d = np.hypot(*(Lv - qv).T)
            w = 2 * d ** 4 / (qn ** 4 + d ** 4)                             # (symmetric in q and L - q)
            w = w * np.where((d >= qmin) & (d <= qm), 1.0, 0.0)
            out[i] = 0.5 * np.sum(wq * w * self.R2u(Lv, qv, est=est) * b(qn, d, np.full(len(qn), Lv[0])))
        return out

    def _mean_norm(self, i, est, L, norm):
        den = self._norm(i, est, L)
        return 0.0 if den == 0 else _fnorm(L, norm, est.field) / den

    def N32_M(self, Ls, bispectrum, norm="kappa", bnorm="kappa", nq=(40, 32), qmin=2.0, qmax=None):
        """Mean term of the N^(3/2) bias of the power spectrum of x and y at the multipoles Ls, with one estimator at first and
        one at second order in the lenses: R_x conj(m_y) + m_x conj(R_y), m = mean2u, normalized.  bispectrum: B(L1, L2, L3) of
        the lenses, a symmetric function of arrays of multipoles, in the normalization bnorm (convergence by default).  The
        pair term is flatsky.n32.FlatN32; see Reconstruction.N32 for the sum.  R_x is the response of x to the lenses: zero for
        a curl estimator."""
        from .n32 import phi_bispectrum
        b = phi_bispectrum(bispectrum, bnorm, self.shift)
        Ls = np.atleast_1d(np.asarray(Ls, float))
        self = self._loops()
        kw = dict(nq=nq, qmin=qmin, qmax=qmax)
        mx = self.mean2u(Ls, b, self.x, **kw)
        my = mx if self.y is self.x else self.mean2u(Ls, b, self.y, **kw)
        out = np.zeros(len(Ls), complex)
        for i, L in enumerate(Ls):
            Lv = np.array([L + self.shift, 0.0])
            nx, ny = self._mean_norm(0, self.x, L, norm), self._mean_norm(1, self.y, L, norm)
            rx, ry = (self._norm(j, e, L) if e.field in ("lens", None) else self.response(Lv, e, "lens")
                      for j, e in enumerate((self.x, self.y)))
            out[i] = nx * np.conj(ny) * (rx * np.conj(my[i]) + mx[i] * np.conj(ry))
        return _real_arr(out)

    def N32_cross(self, Ls, bispectrum, norm="kappa", bnorm="kappa", nq=(40, 32), qmin=2.0, qmax=None):
        """N^(3/2) bias of the cross-spectrum of x with an external field a (galaxies, or the lenses themselves) at the
        multipoles Ls: (1/2) int_q R(L; q, L - q) B(q, |L - q|, L), with bispectrum B(L1, L2, L3) that of two lens modes (L1 and L2, each in
        the normalization bnorm, symmetric) and a (L3, as it is), a function of arrays of multipoles.  Not removed by RDN0
        or the cross-correlation; the only bias of this order (Fabbian, Lewis & Beck 2019)."""
        from .n32 import phi_bispectrum
        Ls = np.atleast_1d(np.asarray(Ls, float))
        _fnorm(1.0, bnorm, "lens")
        b3 = lambda a, b, c: bispectrum(a, b, c) * _fnorm(c, bnorm, "lens")              # noqa: E731 (the third leg as given)
        b = phi_bispectrum(b3, bnorm, self.shift)
        self = self._loops()
        m = self.mean2u(Ls, b, self.x, nq, qmin, qmax)
        return _real_arr(np.array([m[i] * self._mean_norm(0, self.x, L, norm) for i, L in enumerate(Ls)], complex))


def _fnorm(L, norm, field):
    from ..reconstruction import field_norm
    v = field_norm(L, norm, field)
    return float(v) if np.ndim(L) == 0 else v


def _real(z):
    z = complex(z)
    return z.real if abs(z.imag) <= 1e-8 * abs(z) else z


def _real_arr(z):
    z = np.asarray(z)
    if not np.iscomplexobj(z):
        return z
    sc = float(np.max(np.abs(z), initial=0.0))
    return z.real.copy() if (sc == 0.0 or float(np.max(np.abs(z.imag), initial=0.0)) <= 1e-8 * sc) else z


def triangle(L1, L2, L3):
    """Wavevectors with lengths L1, L2, L3 summing to zero (v1 along x, v2 in the upper half plane).  With scalar
    L1 and 1D arrays L2, L3, returns v1 of shape (2,) and v2, v3 of shape (n, 2)."""
    if np.ndim(L2) == 0 and np.ndim(L3) == 0:
        if min(L1, L2, L3) <= 0 or max(L1, L2, L3) > 0.5 * (L1 + L2 + L3) * (1 + 1e-12):
            raise ValueError(f"({L1}, {L2}, {L3}) is not a triangle")
        c = (L3 ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
        c = np.clip(c, -1, 1)
        s = np.sqrt(1 - c ** 2)
        v1 = np.array([L1, 0.0])
        v2 = L2 * np.array([c, s])
        return v1, v2, -v1 - v2
    L2, L3 = np.broadcast_arrays(np.asarray(L2, float), np.asarray(L3, float))
    if np.ndim(L1) != 0 or L2.ndim != 1:
        raise ValueError("triangle expects scalar L1 and scalar or 1D arrays L2, L3")
    L1 = float(L1)
    bad = (L1 <= 0) | (L2 <= 0) | (L3 <= 0) | (np.maximum(L1, np.maximum(L2, L3)) > 0.5 * (L1 + L2 + L3) * (1 + 1e-12))
    if np.any(bad):
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"({L1}, {L2[i]}, {L3[i]}) is not a triangle")
    c = np.clip((L3 ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1.0, 1.0)
    s = np.sqrt(1.0 - c ** 2)
    v1 = np.array([L1, 0.0])
    v2 = np.column_stack([L2 * c, L2 * s])
    return v1, v2, -v1[None, :] - v2
