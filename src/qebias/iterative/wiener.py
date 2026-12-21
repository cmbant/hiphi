"""
Wiener filter of lensed CMB data at fixed lensing potential (method note, "Iterative reconstruction from maps").

With data d = P B D(phi) X + n, X ~ N(0, C) (unlensed, or partially delensed, CMB to lmax_unl) and a noise model
(IsotropicNoise with diagonal harmonic inverse noise Ninv, or CurvedPixelNoise / FlatPixelNoise with masks, beams
and anisotropic pixel inverse noise N_pix^-1), the Wiener-filtered unlensed CMB and inverse-variance-filtered lensed
residual in harmonic space are

    X_WF = C D^T Xbar,   Xbar = B^T P^T N_pix^-1 (d - P B D X_WF),   Cov = P B D C D^T B^T P^T + N_pix.

Supported conjugate-gradient formulations:
  * "whitened": solves (I + C^1/2 D^T B^T P^T N_pix^-1 P B D C^1/2) u = C^1/2 D^T B^T P^T N_pix^-1 d,
    X_WF = C^1/2 u (works for both isotropic and masked/anisotropic pixel noise, and for singular C such as C^BB = 0).
    Preconditioned by the isotropic harmonic diagonal (I + C^1/2 Ninv_mean C^1/2)^-1 (prec="iso") or by a symmetric
    positive-definite two-level preconditioner replacing l <= l_c with an exact coarse-grid Cholesky inverse at phi = 0
    (prec="twolevel", default for non-uniform/masked pixel noise).
  * "data": for isotropic noise, solves Cov Xbar = d directly in harmonic data space with (C_lensed + N)^-1; for
    masked/anisotropic pixel noise, solves the noise-whitened pixel-space dual
    (I + W P B D C D^T B^T P^T W) y = W d (W = N_pix^-1/2, Xbar = B^T P^T W y), preconditioned by a strictly linear
    SPD peak-depth Woodbury preconditioner M_D3s (prec="iso") or its symmetric two-level low-l-Woodbury extension
    M_low^1/2 M_D3s(C_hi) M_low^1/2 (prec="twolevel"/"auto").
  * "delens": for isotropic noise, solves Cov Xbar = d in harmonic data space with the Jacobian-weighted delensing
    preconditioner M_J = M_|J| D Q_unl D^T M_|J|; for pixel noise, solves the pixel-space dual with the SPD
    Jacobian-weighted delensing Woodbury preconditioner (wrapped in M_low^1/2 on curved skies to remove the low-l
    high-SNR plateau).
  * "dual_fcg" (pixel noise): truncated Flexible CG (Notay 2000) on the pixel-space dual A_dual(phi) y = W d,
    preconditioned by a capped inner PCG solve of the cheap phi = 0 lensed-covariance dual operator A0_dual(Clen)
    (no lensing transforms in the inner loop; ideal for high-SNR T and TEB).

Spectra are (lmax + 1, 3, 3) TEB matrices (estimators.teb_matrix); harmonic vectors are stacked arrays of the used
fields ("T", "EB" or "TEB") in the coefficient layout of the operator (packed coefficients, or n x n Fourier grids).
"""
import time

import numpy as np
import scipy.linalg
import ducc0

from ..flatsky.maps import _interp
from ..maps import GLGrid, packed_index
from .operators import _alm_l, _cut

FIELDS = {"T": (0,), "EB": (1, 2), "TEB": (0, 1, 2)}


class _DualTagged(np.ndarray):
    """Harmonic whitened vector u carrying the pixel-space dual solution y for zero-overhead warm starts."""

    def __new__(cls, u, dual_y=None, dual_fcg_bnorm=None, dual_b_sig=None):
        out = np.asarray(u).view(cls)
        out._dual_y = dual_y
        out._dual_fcg_bnorm = dual_fcg_bnorm
        out._dual_b_sig = dual_b_sig
        return out

    def __array_finalize__(self, obj):
        self._dual_y = getattr(obj, "_dual_y", None)
        self._dual_fcg_bnorm = getattr(obj, "_dual_fcg_bnorm", None)
        self._dual_b_sig = getattr(obj, "_dual_b_sig", None)


def compact_warm_start(u):
    """Copy of a solve() result u for storage as a later warm start, with any pixel-space dual solution y in single
    precision (it is only a starting point, the residual being recomputed; this halves the memory of the
    per-simulation warm starts kept by Monte Carlo mean fields, at the cost of a few extra iterations below ~1e-7)."""
    dy = getattr(u, "_dual_y", None)
    if dy is None:
        return u
    return _DualTagged(np.asarray(u), dual_y=tuple(np.asarray(a, dtype=np.float32) for a in dy),
                       dual_fcg_bnorm=u._dual_fcg_bnorm, dual_b_sig=u._dual_b_sig)


class PerMode:
    """Isotropic linear map (lmax + 1, 3, 3) restricted to `fields`, on the coefficients of one space of an operator:
    per multipole on the curved sky; on the flat sky interpolated linearly in |l| - shift (each spectrum zero outside
    [l0 - 1/2, l1 + 1/2) of its nonzero values, as flatsky.maps), with matrix functions taken per mode."""

    def __init__(self, op, M, space, fields):
        idx = FIELDS[fields]
        M = np.asarray(M, float)[:, idx][:, :, idx]
        ell = op.ells(space)
        lmax = op.lmax_dat if space == "dat" else op.lmax_unl
        nf = len(idx)
        if np.issubdtype(ell.dtype, np.integer):
            Mt = np.zeros((int(lmax) + 1, nf, nf))
            k = min(len(M), int(lmax) + 1)
            Mt[:k] = M[:k]
            self.table, self.idx = Mt, ell
        else:
            band = op.band_dat if space == "dat" else op.band_unl
            Mt = np.zeros(ell.shape + (nf, nf))
            for i in range(nf):
                for j in range(nf):
                    a = M[:int(np.floor(lmax)) + 1, i, j]
                    Mt[..., i, j] = np.where(band, _interp(a, ell), 0)
            self.table, self.idx = Mt.reshape(-1, nf, nf), np.arange(ell.size).reshape(ell.shape)
        self.nf = nf

    def _new(self, table):
        out = object.__new__(PerMode)
        out.table, out.idx, out.nf = table, self.idx, self.nf
        return out

    def _entries(self):
        """Nonzero entries (i, j, per-coefficient values) of the map, computed once: the flat-sky table is already
        per mode (kept as contiguous copies of its columns, made once: do not change `table` afterwards); the
        curved-sky spectra are gathered at each call instead (keeping the memory at
        one spectrum rather than nf^2 coefficient arrays)."""
        ent = self.__dict__.get("_ent")
        if ent is None:
            flat = self.idx.ndim == 2
            ent = []
            for i in range(self.nf):
                for j in range(self.nf):
                    c = self.table[:, i, j]
                    if np.any(c):
                        ent.append((i, j, np.ascontiguousarray(c.reshape(self.idx.shape)) if flat else c, flat))
            self._ent = ent
        return ent

    def sqrt(self):
        """Symmetric positive semi-definite square root (negative eigenvalues of round-off clipped)."""
        w, v = np.linalg.eigh(self.table)
        return self._new(np.einsum("kij,kj,klj->kil", v, np.sqrt(np.clip(w, 0, None)), v))

    def pinv(self, rcond=1e-12):
        """Per-mode pseudo-inverse (zero rows and columns, e.g. of cut components, stay zero), using diagonal
        equilibration so large dynamic ranges between decoupled components (e.g. T vs B or 1/f N_T vs white N_P)
        do not drop small active modes."""
        t = self.table
        d = np.einsum("kii->ki", t)
        active = d > 0
        s = np.where(active, 1.0 / np.sqrt(np.where(active, d, 1.0)), 0.0)
        ts = t * s[:, :, None] * s[:, None, :]
        inv_s = np.linalg.pinv(ts, rcond=rcond, hermitian=True)
        return self._new(inv_s * s[:, :, None] * s[:, None, :])

    def __add__(self, other):
        return self._new(self.table + other.table)

    def one_plus_inv(self, other):
        """(I + self other self)^-1."""
        A = np.einsum("kij,kjl,klm->kim", self.table, other.table, self.table)
        return self._new(np.linalg.inv(np.eye(self.nf) + A))

    def __call__(self, x):
        out = np.empty(np.shape(x), complex)
        done = [False] * self.nf
        for i, j, c, direct in self._entries():
            c = c if direct else c[self.idx]
            if done[i]:
                out[i] += c * x[j]
            else:
                np.multiply(c, x[j], out=out[i])
                done[i] = True
        for i in range(self.nf):
            if not done[i]:
                out[i] = 0.0
        return out


def _apply_D(op, st, x, fields, adjoint=False, weight=None, epsilon=None, single_prec=False, grad_only_P=False):
    if (st is None or st.get("is_zero", False)) and weight is None:
        # Exact D(0) = I (truncated/padded between lmax_unl and lmax_dat); avoids non-uniform transforms at phi = 0
        if np.issubdtype(op.ells("dat").dtype, np.integer):
            lout = int(op.lmax_unl if adjoint else op.lmax_dat)
            out = np.stack([_cut(a, lout) for a in x])
            if adjoint and grad_only_P and "E" in fields:
                out[-1] = 0.0
            return out
        band = op.band_unl if adjoint else op.band_dat
        return x * band
    args = [None, None, None]
    for k, i in enumerate(FIELDS[fields]):
        args[i] = x[k]
    fn = op.adjoint if adjoint else op.forward
    kw = {}
    if weight is not None:
        kw["weight"] = weight
    if epsilon is not None:
        kw["epsilon"] = epsilon
    if single_prec:
        kw["single_prec"] = True
    if grad_only_P and getattr(op, "grad_only_ok", False):
        kw["grad_only_P"] = True
    out = fn(st, *args, **kw) if kw else fn(st, *args)
    return np.stack([out[i] for i in FIELDS[fields]])


def _dot(op, a, b):
    return sum(op.dot(x, y) for x, y in zip(a, b))


def _extrapolate_noise(Ninv, lu, fields):
    """Smooth positive noise spectrum (lu + 1, 3, 3) on 0..lu from Ninv ((ld + 1, 3, 3)): clamps below lmin,
    log-linearly interpolates any interior gaps, and extrapolates log N(l) linearly in l(l+1) above lmax_dat."""
    Ninv = np.asarray(Ninv, float)
    out = np.zeros((lu + 1, 3, 3))
    l_all = np.arange(lu + 1, dtype=float)
    x_all = l_all * (l_all + 1.0)
    for i in FIELDS[fields]:
        nz = np.flatnonzero(Ninv[:, i, i] > 0)
        if len(nz) == 0:
            continue
        vals = 1.0 / Ninv[nz, i, i]
        logv = np.log(vals)
        arr = np.interp(l_all, nz.astype(float), logv)
        if lu > nz[-1] and len(nz) >= 2:
            tail = nz[-min(20, len(nz)):]
            xt = tail.astype(float) * (tail.astype(float) + 1.0)
            yt = np.log(1.0 / Ninv[tail, i, i])
            dx = xt[-1] - xt[0]
            slope = max(0.0, (yt[-1] - yt[0]) / dx) if dx > 0 else 0.0
            extra = np.minimum(slope * (x_all[nz[-1] + 1:] - xt[-1]), 50.0)
            arr[nz[-1] + 1:] = yt[-1] + extra
        out[:, i, i] = np.exp(arr)
    return out


class _TwoLevelPrecond:
    """Strictly symmetric positive-definite two-level preconditioner for the whitened system
    A_0 = I + S B^T P^T N_pix^-1 P B S: exact coarse-grid Cholesky inverse on low multipoles l <= l_c
    (capped at `chol_max` real degrees of freedom) and isotropic diagonal M_iso on l > l_c."""

    def __init__(self, op, noise, C, fields, M_iso, chol_max=400):
        self.op = op
        self.M_iso = M_iso
        self.fields = fields
        idx = list(FIELDS[fields])
        nf = len(idx)
        C_arr = np.asarray(C, float)
        active_c = [k for k, i in enumerate(idx) if np.any(C_arr[:, i, i] > 0)]
        self.curved = np.issubdtype(op.ells("dat").dtype, np.integer)
        self.active = False
        if not active_c or chol_max < 10:
            return
        if self.curved:
            self._init_curved(op, noise, C_arr, idx, nf, active_c, int(chol_max))
        else:
            self._init_flat(op, noise, C_arr, idx, nf, active_c, int(chol_max))

    def _init_curved(self, op, noise, C_arr, idx, nf, active_c, chol_max):
        ld = int(op.lmax_dat)
        # Pick largest lc <= min(ld, 24) with ((lc + 1)^2 - 4) * len(active_c) <= chol_max
        max_modes_per_f = chol_max // len(active_c)
        lc = min(ld, 24, int(np.floor(np.sqrt(max_modes_per_f + 4) - 1)))
        if lc < 4:
            return
        nm_c = noise.degrade(lc)
        li, mi = packed_index(lc)
        # Per-l symmetric square root of C on 0..lc (no GLGrid needed at phi = 0)
        C_sub = C_arr[:lc + 1][:, idx][:, :, idx]
        w, v = np.linalg.eigh(C_sub)
        S_tab = np.einsum("kij,kj,klj->kil", v, np.sqrt(np.clip(w, 0.0, None)), v)

        def apply_S(x):
            out = np.zeros_like(x)
            for i in range(nf):
                for j in range(nf):
                    c = S_tab[:, i, j]
                    if np.any(c):
                        out[i] += c[li] * x[j]
            return out

        basis = []
        for f in active_c:
            for k in range(len(li)):
                if li[k] < 2:
                    continue
                for ph in ((1.0,) if mi[k] == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
                    basis.append((f, k, ph))
        if not basis:
            return
        m = len(basis)
        f_arr = np.array([b[0] for b in basis])
        k_arr = np.array([b[1] for b in basis])
        ph_arr = np.array([b[2] for b in basis])
        w_arr = np.where(mi[k_arr] == 0, 1.0, 2.0)

        def to_coords(arr):
            return w_arr * np.real(np.conj(ph_arr) * arr[f_arr, k_arr])

        cols = np.empty((m, m))
        for c, (f, k, ph) in enumerate(basis):
            v_alm = np.zeros((nf, len(li)), complex)
            v_alm[f, k] = ph
            Av = v_alm + apply_S(nm_c.apply_Ninv(apply_S(v_alm)))
            cols[:, c] = to_coords(Av)
        self.chol = scipy.linalg.cho_factor(0.5 * (cols + cols.T))
        self.f_arr, self.k_arr, self.ph_arr, self.to_coords = f_arr, k_arr, ph_arr, to_coords
        self.keep = _alm_l(int(op.lmax_unl)) <= lc
        self.lc = lc
        self.m = m
        self.active = True

    def _init_flat(self, op, noise, C_arr, idx, nf, active_c, chol_max):
        n = op.n
        ld = int(np.floor(op.lmax_dat))
        dk = 2.0 * np.pi / op.box
        # Pick largest coarse cutoff lc such that active real modes in |l| - shift < lc + 0.5 <= chol_max
        max_per_f = chol_max // len(active_c)
        r_max = np.sqrt(max(max_per_f, 1) / np.pi) * dk
        lc = min(ld, max(int(np.floor(r_max - op.shift - 0.5)), 0))
        if lc < 2:
            return
        # Find smallest divisor nc of n (power-of-2 reduction when possible) that resolves lc without aliasing
        need_nc = max(8, 2 * int(np.ceil((lc + op.shift + 1.0) / dk)) + 2)
        nc = n
        while nc % 2 == 0 and nc // 2 >= need_nc:
            nc //= 2
        nm_c = noise if nc == n and lc == ld else noise.degrade(nc, lc)
        from .operators import FlatLensingOp
        op_c = FlatLensingOp(nc, op.box, lc, lc, band=2 * lc, epsilon=1e-5, nthreads=op.nthreads)
        S_c = PerMode(op_c, C_arr[:lc + 1], "unl", self.fields).sqrt()
        box = op.box
        basis, seen = [], set()
        for i in range(nc):
            for j in range(nc):
                if not op_c.band_dat[i, j]:
                    continue
                ni, nj = (-i) % nc, (-j) % nc
                if (ni, nj) in seen:
                    continue
                seen.add((i, j))
                if (i, j) == (ni, nj):
                    for f in active_c:
                        basis.append((f, i, j, ni, nj, True, 1.0 + 0.0j))
                else:
                    for f in active_c:
                        for ph in (1.0 + 0.0j, 1.0j):
                            basis.append((f, i, j, ni, nj, False, ph))
        if not basis or len(basis) > int(1.5 * chol_max):
            return
        m = len(basis)
        f_arr = np.array([b[0] for b in basis])
        i_arr = np.array([b[1] for b in basis])
        j_arr = np.array([b[2] for b in basis])
        ni_arr = np.array([b[3] for b in basis])
        nj_arr = np.array([b[4] for b in basis])
        self_arr = np.array([b[5] for b in basis], dtype=bool)
        ph_arr = np.array([b[6] for b in basis], dtype=np.complex128)
        scale_c = np.where(self_arr, 1.0 / box, np.sqrt(2.0) / box)
        scale_p = np.where(self_arr, box, box / np.sqrt(2.0))
        nonself = ~self_arr

        def to_coords(arr):
            return scale_c * np.real(np.conj(ph_arr) * arr[f_arr, i_arr, j_arr])

        cols = np.empty((m, m))
        for c in range(m):
            v = np.zeros((nf, nc, nc), complex)
            f, i, j, ni, nj = f_arr[c], i_arr[c], j_arr[c], ni_arr[c], nj_arr[c]
            val = ph_arr[c] * scale_p[c]
            v[f, i, j] = val
            if not self_arr[c]:
                v[f, ni, nj] = np.conj(val)
            Av = v + S_c(nm_c.apply_Ninv(S_c(v)))
            cols[:, c] = to_coords(Av)
        self.chol = scipy.linalg.cho_factor(0.5 * (cols + cols.T))
        self._flat_idx = (f_arr, i_arr, j_arr, ni_arr[nonself], nj_arr[nonself],
                          f_arr[nonself], ph_arr, scale_p, nonself)
        self.to_coords = to_coords
        self.nc, self.pc, self.qc = nc, (nc + 1) // 2, nc // 2
        self.box = box
        self.mask_c = op_c.band_dat
        m_big = np.zeros((n, n), bool)
        FlatLensingOp._copy_quads(m_big, self.mask_c, self.pc, self.qc)
        self.mask_big = m_big
        self.lc = lc
        self.m = m
        self.active = True

    def __call__(self, r):
        out = self.M_iso(r)
        if not self.active:
            return out
        if self.curved:
            rc = r[:, self.keep]
            sol = scipy.linalg.cho_solve(self.chol, self.to_coords(rc))
            uc = rc.copy()
            uc[self.f_arr, self.k_arr] = 0.0
            np.add.at(uc, (self.f_arr, self.k_arr), sol * self.ph_arr)
            out[:, self.keep] = uc
            return out
        from .operators import FlatLensingOp
        nc, pc, qc = self.nc, self.pc, self.qc
        rc = np.empty((r.shape[0], nc, nc), complex)
        for i in range(r.shape[0]):
            FlatLensingOp._copy_quads(rc[i], r[i], pc, qc)
        sol = scipy.linalg.cho_solve(self.chol, self.to_coords(rc))
        f_a, i_a, j_a, ni_ns, nj_ns, f_ns, ph_a, sc_p, ns = self._flat_idx
        vals = sol * sc_p * ph_a
        uc = np.zeros_like(rc)
        np.add.at(uc, (f_a, i_a, j_a), vals)
        np.add.at(uc, (f_ns, ni_ns, nj_ns), np.conj(vals[ns]))
        n = self.op.n
        for i in range(r.shape[0]):
            sub = np.zeros((n, n), complex)
            FlatLensingOp._copy_quads(sub, uc[i] * self.mask_c, pc, qc)
            out[i] = np.where(self.mask_big, sub, out[i])
        return out


class _MultigridPrecond:
    """Strictly symmetric positive-definite harmonic multigrid preconditioner (Smith, Zahn & Dore 2007 Eq. A.4
    block-LDU congruence V-cycle) for the whitened system A_0 = I + S B^T P^T N_pix^-1 P B S.

    Recursively splits l <= l_k into coarse (l <= l_k/2 on a degraded pixel grid) and fine (l > l_k/2 with
    diagonal M_iso), terminating in an exact dense Cholesky inverse on l <= l_c (capped at chol_max modes).
    Strictly linear and SPD by congruence M = L^T diag(M_cc, M_ff) L (no nested CG)."""

    def __init__(self, op, noise, C, fields, M_iso=None, chol_max=400):
        self.op = op
        self.noise = noise
        self.fields = fields
        C_arr = np.asarray(C, float)
        self.curved = np.issubdtype(op.ells("dat").dtype, np.integer)
        lu = int(op.lmax_unl)
        ld = int(op.lmax_dat)
        self.lu, self.ld = lu, ld
        self.S = PerMode(op, C_arr[:lu + 1], "unl", fields).sqrt()
        if M_iso is None:
            M_iso = self.S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "unl", fields))
        self.M_iso = M_iso
        idx = list(FIELDS[fields])
        active_c = [k for k, i in enumerate(idx) if np.any(C_arr[:ld + 1, i, i] > 0)]
        self.active = bool(active_c) and chol_max >= 10 and not getattr(noise, "is_uniform", False)
        if not self.active:
            self.is_coarsest = True
            self.chol = None
            return
        if self.curved:
            max_per_f = int(chol_max) // len(active_c)
            lc_chol = min(ld, 24, int(np.floor(np.sqrt(max_per_f + 4) - 1)))
            self.is_coarsest = (ld <= max(lc_chol, 24))
            if self.is_coarsest:
                self.chol = _TwoLevelPrecond(op, noise, C_arr, fields, M_iso, chol_max=chol_max)
                return
            lc = max(ld // 2, lc_chol)
            noise_c = noise.degrade(lc)

            class _CurvedLightOp:
                def __init__(self, lmax):
                    self.lmax_dat = lmax
                    self.lmax_unl = lmax
                    self.nthreads = op.nthreads

                def ells(self, space):
                    return _alm_l(self.lmax_dat)

                def dot(self, a, b):
                    return op.dot(a, b)

            op_c = _CurvedLightOp(lc)
            self.coarse = _MultigridPrecond(op_c, noise_c, C_arr[:lc + 1], fields, chol_max=chol_max)
            self.lc = lc
            self.keep_c = _alm_l(lu) <= lc
            self.keep_hi = ~self.keep_c
        else:
            dk = 2.0 * np.pi / op.box
            max_per_f = int(chol_max) // len(active_c)
            lc_chol = min(ld, max(int(np.floor(np.sqrt(max(max_per_f, 1) / np.pi) * dk - op.shift - 0.5)), 0))
            lc = max(ld // 2, lc_chol)
            need_nc = max(8, 2 * int(np.ceil((lc + op.shift + 1.0) / dk)) + 2)
            nc = op.n
            while nc % 2 == 0 and nc // 2 >= need_nc:
                nc //= 2
            self.is_coarsest = (ld <= lc_chol) or (nc == op.n and lc >= ld) or (lc_chol < 2)
            if self.is_coarsest:
                self.chol = _TwoLevelPrecond(op, noise, C_arr, fields, M_iso, chol_max=chol_max)
                return
            from .operators import FlatLensingOp
            noise_c = noise if (nc == op.n and lc == ld) else noise.degrade(nc, lc)
            op_c = FlatLensingOp(nc, op.box, lc, lc, band=2 * lc, epsilon=1e-5, nthreads=op.nthreads)
            self.coarse = _MultigridPrecond(op_c, noise_c, C_arr[:lc + 1], fields, chol_max=chol_max)
            self.lc = lc
            self.nc, self.pc, self.qc = nc, (nc + 1) // 2, nc // 2
            self.mask_c = op_c.band_dat
            m_big = np.zeros((op.n, op.n), bool)
            FlatLensingOp._copy_quads(m_big, self.mask_c, self.pc, self.qc)
            self.mask_big = m_big

    def _apply_A0(self, u):
        Su = self.S(u)
        if self.curved:
            Sd = Su if self.lu == self.ld else np.stack([_cut(a, self.ld) for a in Su])
            NSu = self.noise.apply_Ninv(Sd)
            Nu = NSu if self.lu == self.ld else np.stack([_cut(a, self.lu) for a in NSu])
            return u + self.S(Nu)
        return u + self.S(self.noise.apply_Ninv(Su * self.op.band_dat))

    def _restrict(self, r):
        if self.curved:
            return r[:, self.keep_c]
        from .operators import FlatLensingOp
        rc = np.empty((r.shape[0], self.nc, self.nc), complex)
        for i in range(r.shape[0]):
            FlatLensingOp._copy_quads(rc[i], r[i], self.pc, self.qc)
            rc[i] *= self.mask_c
        return rc

    def _prolongate(self, xc):
        if self.curved:
            out = np.zeros((xc.shape[0], len(self.keep_c)), complex)
            out[:, self.keep_c] = xc
            return out
        from .operators import FlatLensingOp
        n = self.op.n
        out = np.zeros((xc.shape[0], n, n), complex)
        for i in range(xc.shape[0]):
            FlatLensingOp._copy_quads(out[i], xc[i] * self.mask_c, self.pc, self.qc)
        return out

    def __call__(self, r):
        if not self.active:
            return self.M_iso(r)
        if self.is_coarsest:
            return self.chol(r)
        hi = self.keep_hi[None, :] if self.curved else (~self.mask_big)[None, :, :]
        r_hi = np.where(hi, r, 0.0)
        xf1 = np.where(hi, self.M_iso(r_hi), 0.0)
        rc = self._restrict(r - self._apply_A0(xf1))
        xc_big = self._prolongate(self.coarse(rc))
        # Exact symmetric congruence: xf2 = M_ff (r_f - A_fc x_c) = xf1 - M_ff (A x_c)_f
        Axc_hi = np.where(hi, self._apply_A0(xc_big), 0.0)
        xf2 = xf1 - np.where(hi, self.M_iso(Axc_hi), 0.0)
        return xc_big + xf2


def _find_mask_axis(noise):
    """Find best symmetry axis (Euler angles (psi, theta, phi) for ducc0.sht.rotate_alm and unit vector)
    for a curved-sky pixel inverse-noise map.  Returns None if the native z-axis is already best.  Cached on the
    noise object (it allocates several (npix, 3) arrays, ~GB at nside 2048, and is needed by each preconditioner)."""
    if "_mask_axis_cache" in noise.__dict__:
        return noise._mask_axis_cache
    noise._mask_axis_cache = _find_mask_axis_uncached(noise)
    return noise._mask_axis_cache


def _find_mask_axis_uncached(noise):
    th_p = np.repeat(noise.geom["theta"], noise.geom["nphi"].astype(int))
    ph_p = np.concatenate([p0 + np.arange(int(np_), dtype=float) * (2.0 * np.pi / int(np_))
                           for p0, np_ in zip(noise.geom["phi0"], noise.geom["nphi"])])
    if noise.ninv_T is not None:
        w = noise.ninv_T / noise.wpix
    else:
        w = 0.5 * (noise.ninv_P[0] + noise.ninv_P[2]) / noise.wpix
    wmax = float(np.max(w))
    if wmax <= 0.0:
        return None
    # Use binary mask indicator when masked pixels exist so azimuthal depth anisotropy cannot pull the axis
    masked = w <= 1e-6 * wmax
    has_mask = bool(np.any(masked))
    q = (masked.astype(float) if has_mask else (1.0 - w / wmax)) * noise.wpix
    V = np.column_stack([np.sin(th_p) * np.cos(ph_p), np.sin(th_p) * np.sin(ph_p), np.cos(th_p)])
    I_mat = (V * q[:, None]).T @ V
    _, evecs = np.linalg.eigh(I_mat)
    wn = (~masked).astype(float) if has_mask else (w / wmax)

    def az_var(axis):
        z_new = V @ axis
        bins = np.clip(((z_new + 1.0) * 16.0).astype(int), 0, 31)
        tot = np.bincount(bins, weights=noise.wpix, minlength=32)
        mean_b = np.bincount(bins, weights=wn * noise.wpix, minlength=32) / np.maximum(tot, 1e-30)
        resid = wn - mean_b[bins]
        return float(np.sum(noise.wpix * resid * resid))

    v_z = az_var(np.array([0.0, 0.0, 1.0]))
    best_v = v_z
    best_ax = None
    for idx in (0, 2):
        ax = evecs[:, idx]
        if ax[2] < 0:
            ax = -ax
        v_c = az_var(ax)
        if v_c < 0.7 * best_v:
            best_v = v_c
            best_ax = ax
    if best_ax is None:
        return None
    beta = float(np.arccos(np.clip(best_ax[2], -1.0, 1.0)))
    if beta < np.radians(1.0):
        return None
    alpha = float(np.arctan2(best_ax[1], best_ax[0]))
    return (-alpha, -beta, 0.0), best_ax


def _is_mask_sharp(noise):
    """Return True if the curved pixel mask has sharp (binary) edges rather than smooth apodization."""
    w = (noise.ninv_T if noise.ninv_T is not None else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) / noise.wpix
    wmax = float(np.max(w))
    if wmax <= 0.0:
        return True
    obs = w > 1e-6 * wmax
    if not np.any(obs):
        return True
    w_med = float(np.median(w[obs]))
    frac_taper = float(np.mean((w > 1e-4 * w_med) & (w < 0.4 * w_med)))
    return frac_taper < 0.02


def _detect_mask_axes(noise, max_axes=3):
    """Detect dominant axisymmetric component axes of a curved-sky mask via two-pass boundary-tangent RANSAC:
    on any small or great circle about axis `a`, the boundary tangent t = n x grad(m) satisfies t . a = 0.
    Cached on `noise`."""
    cache = noise.__dict__.setdefault("_mask_axes_cache", {})
    if max_axes not in cache:
        cache[max_axes] = _detect_mask_axes_uncached(noise, max_axes=max_axes)
    return cache[max_axes]


def _detect_mask_axes_uncached(noise, max_axes=3):
    if noise.ninv_T is not None:
        w = noise.ninv_T / noise.wpix
    else:
        w = 0.5 * (noise.ninv_P[0] + noise.ninv_P[2]) / noise.wpix
    wmax = float(np.max(w))
    if wmax <= 0.0:
        return []
    obs = w > 1e-6 * wmax
    if np.all(obs) or not np.any(obs):
        return []
    w_med = float(np.median(w[obs]))
    m = (w > 0.25 * w_med).astype(np.float64)
    lg = min(96, int(noise.lmax_dat))
    if lg < 8:
        return []
    alm_m = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(m * noise.wpix)[None], spin=0, lmax=lg,
                                        nthreads=noise.nthreads, **noise.geom)[0]
    l_g = _alm_l(lg)
    alm_sm = alm_m * np.exp(-0.5 * (l_g / (0.45 * lg)) ** 2)
    d1 = ducc0.sht.synthesis_deriv1(alm=np.ascontiguousarray(alm_sm)[None], lmax=lg,
                                    nthreads=noise.nthreads, **noise.geom)
    g_th, g_ph = d1[0], d1[1]
    gnorm = np.hypot(g_th, g_ph)
    gmax = float(np.max(gnorm))
    if gmax <= 0.0:
        return []
    sel = gnorm > 0.45 * gmax
    if int(np.sum(sel)) < 20:
        return []
    th_p = np.repeat(noise.geom["theta"], noise.geom["nphi"].astype(int))[sel]
    ph_p = np.concatenate([p0 + np.arange(int(np_), dtype=float) * (2.0 * np.pi / int(np_))
                           for p0, np_ in zip(noise.geom["phi0"], noise.geom["nphi"])])[sel]
    gt, gp = g_th[sel] / gnorm[sel], g_ph[sel] / gnorm[sel]
    ct, st_ = np.cos(th_p), np.sin(th_p)
    cp, sp_ = np.cos(ph_p), np.sin(ph_p)
    e_th = np.column_stack([ct * cp, ct * sp_, -st_])
    e_ph = np.column_stack([-sp_, cp, np.zeros_like(cp)])
    T = -gp[:, None] * e_th + gt[:, None] * e_ph
    rng = np.random.default_rng(123)
    rem = np.ones(len(T), dtype=bool)
    tol_sin = np.sin(np.radians(4.0))
    axes = []
    for _ in range(int(max_axes)):
        idx = np.flatnonzero(rem)
        if len(idx) < max(20, int(0.08 * len(T))):
            break
        Tr = T[idx]
        n_pairs = min(500, len(idx) * (len(idx) - 1) // 2)
        i1 = rng.integers(0, len(idx), size=n_pairs)
        i2 = rng.integers(0, len(idx), size=n_pairs)
        cands = np.cross(Tr[i1], Tr[i2])
        cn = np.linalg.norm(cands, axis=1)
        ok = cn > 0.1
        if np.any(ok):
            cands = np.vstack([np.array([[0.0, 0.0, 1.0]]), cands[ok] / cn[ok, None]])
        else:
            cands = np.array([[0.0, 0.0, 1.0]])
        dots = np.abs(Tr @ cands.T)
        counts = np.sum(dots < tol_sin, axis=0)
        best = int(np.argmax(counts))
        if counts[best] < max(20, int(0.12 * len(T))):
            break
        inl = dots[:, best] < tol_sin
        _, _, vt = np.linalg.svd(Tr[inl], full_matrices=False)
        ax = vt[-1]
        inl2 = np.abs(Tr @ ax) < np.sin(np.radians(2.0))
        if int(np.sum(inl2)) >= 15:
            _, _, vt = np.linalg.svd(Tr[inl2], full_matrices=False)
            ax = vt[-1]
        if ax[2] < 0:
            ax = -ax
        if np.arccos(np.clip(ax[2], -1.0, 1.0)) < np.radians(1.0):
            ax = np.array([0.0, 0.0, 1.0])
        if all(abs(float(ax @ a0)) < np.cos(np.radians(15.0)) for a0 in axes):
            axes.append(ax)
        rem[idx[np.abs(Tr @ ax) < np.sin(np.radians(6.0))]] = False
    return axes


def _detect_mask_corners(noise, axes):
    """Find corner points where the boundary circles of the first two detected axes intersect on S^2."""
    if len(axes) < 2:
        return []
    w = (noise.ninv_T if noise.ninv_T is not None else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) / noise.wpix
    obs = w > 1e-6 * float(np.max(w))
    th_p = np.repeat(noise.geom["theta"], noise.geom["nphi"].astype(int))
    ph_p = np.concatenate([p0 + np.arange(int(np_), dtype=float) * (2.0 * np.pi / int(np_))
                           for p0, np_ in zip(noise.geom["phi0"], noise.geom["nphi"])])
    V = np.column_stack([np.sin(th_p) * np.cos(ph_p), np.sin(th_p) * np.sin(ph_p), np.cos(th_p)])
    nbin = min(90, max(36, 2 * (noise.nside or 32)))
    edges = np.linspace(-1.0, 1.0, nbin + 1)
    c_lists = []
    for ax in axes[:2]:
        z_r = np.clip(V @ ax, -1.0, 1.0)
        b = np.clip(np.searchsorted(edges, z_r) - 1, 0, nbin - 1)
        cnt = np.bincount(b, minlength=nbin)
        has_obs = np.bincount(b, weights=obs.astype(float), minlength=nbin) > 0
        valid = cnt > 0
        if not np.all(valid):
            has_obs = np.interp(np.arange(nbin), np.flatnonzero(valid), has_obs[valid].astype(float)) > 0.5
        trans = np.flatnonzero(has_obs[:-1] != has_obs[1:])
        c_lists.append([float(edges[t + 1]) for t in trans])
    a1, a2 = axes[0], axes[1]
    d = float(a1 @ a2)
    denom = 1.0 - d * d
    if denom < 0.05:
        return []
    cross = np.cross(a1, a2)
    corners = []
    for c1 in c_lists[0]:
        for c2 in c_lists[1]:
            al = (c1 - d * c2) / denom
            be = (c2 - d * c1) / denom
            rem = 1.0 - (al * al + be * be + 2.0 * d * al * be)
            if rem <= 1e-6:
                continue
            gam = np.sqrt(rem / denom)
            for sgn in (+1.0, -1.0):
                pt = al * a1 + be * a2 + sgn * gam * cross
                pt /= np.linalg.norm(pt)
                near = (V @ pt) > np.cos(np.radians(10.0))
                if np.any(obs[near]) and np.any(~obs[near]):
                    if all(float(pt @ q) < np.cos(np.radians(10.0)) for q in corners):
                        corners.append(pt)
    return corners


def _detect_disjoint_caps(noise):
    """Detect if a HEALPix mask consists of 2..6 disconnected observed patches that are each approximately
    axisymmetric about their own binary-mask centroid (e.g. separate survey caps).  Returns a list of
    (component_bool_mask, centroid_axis) or None.  Cached on `noise`."""
    if "_disjoint_caps_cache" in noise.__dict__:
        return noise._disjoint_caps_cache
    res = _detect_disjoint_caps_uncached(noise)
    noise._disjoint_caps_cache = res
    return res


def _detect_disjoint_caps_uncached(noise):
    if noise.nside is None:
        return None
    wsum = np.zeros(noise.npix)
    if noise.ninv_T is not None:
        wsum += noise.ninv_T / np.max(noise.ninv_T) if np.max(noise.ninv_T) > 0 else 0.0
    if noise.ninv_P is not None:
        wP = 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])
        wsum += wP / np.max(wP) if np.max(wP) > 0 else 0.0
    # observed in T or P: every observed pixel must belong to some patch, else the block-Jacobi M is singular there
    obs = (wsum / noise.wpix) > 1e-6 * float(np.max(wsum / noise.wpix)) if np.max(wsum) > 0 else None
    if obs is None or np.all(obs) or not np.any(obs):
        return None
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    hb = ducc0.healpix.Healpix_Base(noise.nside, "RING")
    idx = np.flatnonzero(obs)
    pos = np.full(noise.npix, -1, dtype=np.int64)
    pos[idx] = np.arange(len(idx))
    nb = hb.neighbors(idx).reshape(len(idx), -1)
    ii = np.repeat(np.arange(len(idx)), nb.shape[1])
    jj = nb.ravel()
    ok = jj >= 0
    ok[ok] = obs[jj[ok]]
    graph = coo_matrix((np.ones(int(ok.sum()), dtype=np.int8), (ii[ok], pos[jj[ok]])), shape=(len(idx), len(idx)))
    ncomp, lab = connected_components(graph, directed=False)
    if not (2 <= ncomp <= 6):
        return None
    comps = []
    for c_i in range(ncomp):
        cm = np.zeros(noise.npix, dtype=bool)
        cm[idx[lab == c_i]] = True
        # every component must be a significant patch (>= 1% of sky); small islands would be left unpreconditioned
        if float(np.sum(noise.wpix[cm])) < 0.01 * 4.0 * np.pi:
            return None
        comps.append(cm)
    th_p, ph_p = hb.pix2ang(np.arange(noise.npix)).T
    V = np.column_stack([np.sin(th_p) * np.cos(ph_p), np.sin(th_p) * np.sin(ph_p), np.cos(th_p)])

    # bins in cos(angle from the axis): 64, and finer ones while they still hold >= 12 pixels.  A bin that straddles a
    # sharp edge counts as non-azimuthal variance even for an exactly axisymmetric cap (9% for a 35 degree polar cap
    # at nside 16 with 64 bins, which made the classification depend on nside), so take the smallest value
    nbins = [nb for nb in (64, 128, 256) if nb == 64 or noise.npix >= 12 * nb]

    def az_frac(f, axis):
        """Fraction of the variance of the indicator f that is not azimuthal about `axis`."""
        z_c = V @ axis
        fs = float(np.sum(noise.wpix * f))
        best = np.inf
        for nb in nbins:
            bins = np.clip(((z_c + 1.0) * (nb / 2.0)).astype(int), 0, nb - 1)
            tot = np.bincount(bins, weights=noise.wpix, minlength=nb)
            mean_b = np.bincount(bins, weights=f * noise.wpix, minlength=nb) / np.maximum(tot, 1e-30)
            best = min(best, float(np.sum(noise.wpix * (f - mean_b[bins]) ** 2)))
        return best / max(fs * (1.0 - fs / (4.0 * np.pi)), 1e-30)

    out = []
    for cm in comps:
        cent = np.sum(V[cm] * noise.wpix[cm, None], axis=0)
        nc = float(np.linalg.norm(cent))
        if nc < 0.2 * float(np.sum(noise.wpix[cm])):
            return None
        cent /= nc
        if az_frac(cm.astype(float), cent) > 0.08:
            return None
        out.append((cm, cent))
    # Reject coaxial patches (e.g. North + South caps of a Galactic cut, possibly with holes shifting the centroids):
    # a single rotated ring-block axis (plus hole Woodbury) already handles those.
    cents = [c for _, c in out]
    if all(abs(float(a @ b)) > np.cos(np.radians(25.0)) for k, a in enumerate(cents) for b in cents[k + 1:]):
        return None
    # Reject if the union is already close to axisymmetric about any candidate axis
    of = obs.astype(float)
    cand = cents + [np.array([0.0, 0.0, 1.0])]
    fa = _find_mask_axis(noise)
    if fa is not None:
        cand.append(np.asarray(fa[1], float))
    if any(az_frac(of, a) <= 0.08 for a in cand):
        return None
    return out


def _cap_slepian_modes_z(lmax, R_rad, thresh=0.30):
    """Exact spherical-cap Slepian functions (concentrated in theta <= R_rad around +z) via per-m GL quadrature."""
    n_gl = int(lmax) + 10
    xg, wg = np.polynomial.legendre.leggauss(n_gl)
    cR = np.cos(R_rad)
    mu = 0.5 * (1.0 - cR) * xg + 0.5 * (1.0 + cR)
    w_mu = 0.5 * (1.0 - cR) * wg * (2.0 * np.pi)
    th = np.arccos(np.clip(mu, -1.0, 1.0))
    m_max = min(int(lmax), int(np.ceil(lmax * np.sin(R_rad))) + 8)
    mvals = np.arange(0, m_max + 1, dtype=int)
    L0 = _spin0_leg_chunk(int(lmax), th, mvals)
    modes = []
    for j, m in enumerate(mvals):
        l_start = max(int(m), 2)
        nl = int(lmax) + 1 - l_start
        if nl <= 0:
            continue
        Y = L0[l_start:int(lmax) + 1, :, j]
        G = (Y * w_mu[None, :]) @ Y.T
        G = 0.5 * (G + G.T)
        ev, V = np.linalg.eigh(G)
        for idx in np.flatnonzero(ev > thresh)[::-1]:
            modes.append((int(m), float(ev[idx]), V[:, idx]))
    return modes


def _slepian_modes_to_alms(modes, lmax, center_vec, nthreads=1):
    """Rotate north-pole cap Slepian modes into real orthonormal packed alm vectors centered at `center_vec`."""
    li, _ = packed_index(int(lmax))
    nalm = len(li)
    m_starts = np.zeros(int(lmax) + 2, dtype=int)
    for m in range(int(lmax) + 1):
        m_starts[m + 1] = m_starts[m] + (int(lmax) + 1 - m)
    c = np.asarray(center_vec, float)
    c = c / np.linalg.norm(c)
    beta = float(np.arccos(np.clip(c[2], -1.0, 1.0)))
    alpha = float(np.arctan2(c[1], c[0]))
    need_rot = beta > 1e-10
    alms = []
    for m, _, vl in modes:
        l_start = max(m, 2)
        s0 = m_starts[m] + (l_start - m)
        s1 = s0 + len(vl)
        for ph in ((1.0,) if m == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
            a = np.zeros(nalm, dtype=np.complex128)
            a[s0:s1] = ph * vl
            if need_rot:
                a = ducc0.sht.rotate_alm(np.ascontiguousarray(a), int(lmax), 0.0, beta, alpha, nthreads=nthreads)
            alms.append(a)
    return alms


def _spin0_leg_chunk(lmax, theta, mvals):
    """Normalized associated Legendre functions Y_{lm}(theta, 0) for spin 0 on rings `theta`
    via stable upward 3-term recurrence in float64.  Returns shape (lmax + 1 - m0, nring, len(mvals))."""
    x = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    nring = len(theta)
    mvals = np.asarray(mvals, dtype=int)
    m0 = int(mvals[0])
    nm = len(mvals)
    out = np.zeros((lmax + 1 - m0, nring, nm), dtype=np.float64)

    m_all = np.arange(mvals[-1] + 1, dtype=np.float64)
    log_c = np.zeros(len(m_all))
    if len(m_all) > 1:
        k = np.arange(1, len(m_all), dtype=np.float64)
        log_c[1:] = 0.5 * np.cumsum(np.log((2.0 * k - 1.0) / (2.0 * k)))
    log_s = np.log(np.maximum(s, 1e-300))
    mv = mvals[None, :].astype(np.float64)
    pref = np.sqrt((2.0 * mv + 1.0) / (4.0 * np.pi))
    sgn = np.where((mvals % 2) == 1, -1.0, 1.0)[None, :]
    p_mm = sgn * pref * np.exp(log_c[mvals][None, :] + mv * log_s)

    p_prev2 = np.zeros((nring, nm), dtype=np.float64)
    p_prev1 = np.zeros((nring, nm), dtype=np.float64)
    for l in range(m0, lmax + 1):
        act = mvals <= l
        is_mm = (mvals == l)
        if np.any(is_mm):
            out[l - m0, :, is_mm] = p_mm[:, is_mm].T
            p_prev1[:, is_mm] = p_mm[:, is_mm]
        step = act & (~is_mm)
        if np.any(step):
            ms = mvals[step].astype(np.float64)
            c1 = np.sqrt((4.0 * l * l - 1.0) / (l * l - ms * ms))
            lm1 = l - 1.0
            denom = np.where(lm1 > ms, lm1 * lm1 - ms * ms, 1.0)
            denom_4 = np.where(lm1 > ms, 4.0 * lm1 * lm1 - 1.0, 1.0)
            inv_c_prev = np.where(lm1 > ms, np.sqrt(denom / denom_4), 0.0)
            cur = c1[None, :] * (x * p_prev1[:, step] - inv_c_prev * p_prev2[:, step])
            out[l - m0, :, step] = cur.T
            p_prev2[:, step] = p_prev1[:, step]
            p_prev1[:, step] = cur
    return out


def _spin2_leg_chunk(lmax, theta, mvals):
    """Spin-0 Y_{lm} and spin-2 Legendre functions (F_+, F_-) on rings `theta` for `mvals`."""
    L0 = _spin0_leg_chunk(lmax, theta, mvals)
    mvals = np.asarray(mvals, dtype=int)
    m0 = int(mvals[0])
    c_th = np.cos(theta)[:, None]
    inv_s2 = 1.0 / np.maximum(np.sin(theta) ** 2, 1e-300)[:, None]
    Fp = np.zeros_like(L0)
    Fm = np.zeros_like(L0)
    for l in range(max(m0, 2), lmax + 1):
        act = mvals <= l
        if not np.any(act):
            continue
        ms = mvals[act].astype(np.float64)[None, :]
        norm = 1.0 / np.sqrt((l - 1.0) * l * (l + 1.0) * (l + 2.0))
        Y_l = L0[l - m0][:, act]
        Y_lm1 = L0[l - 1 - m0][:, act] if l - 1 >= m0 else np.zeros_like(Y_l)
        c_lm1 = np.sqrt(((2.0 * l + 1.0) / (2.0 * l - 1.0)) * np.maximum(l * l - ms * ms, 0.0))
        fp = norm * ((2.0 * (ms * ms - l) * inv_s2 - l * (l - 1.0)) * Y_l + 2.0 * c_lm1 * (c_th * inv_s2) * Y_lm1)
        fm = norm * (2.0 * ms * inv_s2) * ((l - 1.0) * c_th * Y_l - c_lm1 * Y_lm1)
        Fp[l - m0, :, act] = fp.T
        Fm[l - m0, :, act] = fm.T
    # rings at the poles (e.g. Clenshaw-Curtis grids): the 1/sin^2 form is singular there; dropping them only
    # changes the preconditioner, which stays SPD
    pole = np.sin(theta) < 1e-6
    if np.any(pole):
        Fp[:, pole, :] = 0.0
        Fm[:, pole, :] = 0.0
    return L0, Fp, Fm


class _RingBlockPrecond:
    """Strictly symmetric positive-definite per-m ring-block Cholesky preconditioner for masked curved-sky
    whitened systems A_0 = I + S B^T P^T N_pix^-1 P B S (T, EB, TEB; HEALPix, Gauss-Legendre or custom rings).

    For each m <= l_mb (l_mb = min(lmax_dat, l_mb_max)), factors the exact azimuthally-averaged ring coupling
    matrix per field in O(l_mb^3) exploiting half-hemisphere parity (exact decoupling of even/odd l - m when
    the ring weights are North-South symmetric to within 3%), decouples T and E in X-space via exact per-l
    2x2 S^{-1} S_diag congruence (kappa <= (1+rho)/(1-rho) ~ 3.5 for TEB at all C/N), automatically aligns
    tilted masks with the z-axis via unitary ducc0.sht.rotate_alm, and adds an exact low-rank Woodbury
    correction for compact point-source holes inside observed rings (cached in RAM for small l_mb, matrix-free
    via ducc0.sht.synthesis_general / adjoint_synthesis_general on only the hole pixels for large l_mb)."""

    def __init__(self, op, noise, C, fields, M_iso=None, l_mb_max=600, auto_rotate=True,
                 hole_correction=True, max_hole_modes=1500, ns_sym_tol=0.03, hole_cache_mb=64.0):
        self.op, self.noise, self.fields = op, noise, fields
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        self.ld, self.lu = ld, lu
        # Slightly lower cap for TEB to keep memory bounded (~400 MB worst case)
        cap = int(l_mb_max) if fields == "T" else min(int(l_mb_max), 520)
        self.l_mb = min(ld, cap)
        lmb = self.l_mb
        idx = list(FIELDS[fields])
        nf = len(idx)
        self.nf = nf
        C_arr = np.asarray(C, float)
        self.S = PerMode(op, C_arr[:lu + 1], "unl", fields).sqrt()
        if M_iso is None:
            M_iso = self.S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "unl", fields))
        self.M_iso = M_iso
        active_c = [k for k, i in enumerate(idx) if np.any(C_arr[:lmb + 1, i, i] > 0)]
        self.active = bool(active_c) and (lmb >= 2) and not getattr(noise, "is_uniform", False)
        if not self.active:
            return
        self.has_B = ("E" in fields) and bool(np.any(C_arr[:lmb + 1, 2, 2] > 0))
        self.has_TE = (fields == "TEB") and bool(np.any(C_arr[:lmb + 1, 0, 1] != 0))
        if self.has_TE:
            S_sub = self.S.table[:lmb + 1, :2, :2]
            s_diag = np.sqrt(np.maximum(np.stack([C_arr[:lmb + 1, 0, 0], C_arr[:lmb + 1, 1, 1]], axis=1), 0.0))
            T_mat = np.zeros((lmb + 1, 2, 2), dtype=np.float64)
            T_mat[:2] = np.eye(2)
            for l in range(2, lmb + 1):
                det = S_sub[l, 0, 0] * S_sub[l, 1, 1] - S_sub[l, 0, 1] ** 2
                tr = S_sub[l, 0, 0] + S_sub[l, 1, 1]
                if s_diag[l, 0] > 0 and s_diag[l, 1] > 0 and det > 1e-24 * tr * tr:
                    T_mat[l] = np.linalg.solve(S_sub[l], np.diag(s_diag[l]))
                else:
                    T_mat[l] = np.eye(2)
            self._T_mat = T_mat
            self._lidx_mb = _alm_l(lmb)

        self.euler = None
        if auto_rotate:
            rot = _find_mask_axis(noise)
            if rot is not None:
                self.euler, best_ax = rot

        if self.euler is None:
            theta = noise.geom["theta"]
            nphi = noise.geom["nphi"].astype(int)
            rs = noise.geom["ringstart"].astype(int)
            nring = len(theta)

            def get_ring_w(ninv):
                out = np.empty(nring, dtype=np.float64)
                for r in range(nring):
                    out[r] = float(np.sum(ninv[rs[r]:rs[r] + nphi[r]]))
                return out

            W_T = get_ring_w(noise.ninv_T) if "T" in fields else None
            W_P = get_ring_w(0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) if "E" in fields else None
        else:
            gl = GLGrid(4 * lmb, 2 * lmb, nthreads=noise.nthreads)
            order = np.argsort(gl.geom["theta"])
            theta = gl.geom["theta"][order]
            gl_rs = gl.geom["ringstart"].astype(int)[order]
            gl_nphi = gl.geom["nphi"].astype(int)[order]
            nring = len(theta)
            gl_ring_w = np.array([float(np.sum(gl.wpix[gl_rs[r]:gl_rs[r] + gl_nphi[r]])) for r in range(nring)])
            th_p = np.repeat(noise.geom["theta"], noise.geom["nphi"].astype(int))
            ph_p = np.concatenate([p0 + np.arange(int(np_), dtype=float) * (2.0 * np.pi / int(np_))
                                   for p0, np_ in zip(noise.geom["phi0"], noise.geom["nphi"])])
            V = np.column_stack([np.sin(th_p) * np.cos(ph_p), np.sin(th_p) * np.sin(ph_p), np.cos(th_p)])
            th_rot = np.arccos(np.clip(V @ best_ax, -1.0, 1.0))
            r_idx = np.clip(np.searchsorted(theta, th_rot), 0, nring - 1)
            r_prev = np.maximum(r_idx - 1, 0)
            r_idx = np.where(np.abs(th_rot - theta[r_prev]) < np.abs(th_rot - theta[r_idx]), r_prev, r_idx)
            wp = noise.wpix
            s_w = np.bincount(r_idx, weights=wp, minlength=nring)

            def get_rot_ring_w(ninv):
                s_n = np.bincount(r_idx, weights=ninv, minlength=nring)
                dens = np.where(s_w > 0, s_n / np.where(s_w > 0, s_w, 1.0), np.nan)
                if np.any(np.isnan(dens)):
                    good = np.flatnonzero(~np.isnan(dens))
                    dens = np.interp(np.arange(nring), good, dens[good]) if len(good) else np.zeros(nring)
                return np.maximum(dens, 0.0) * gl_ring_w

            W_T = get_rot_ring_w(noise.ninv_T) if "T" in fields else None
            W_P = get_rot_ring_w(0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) if "E" in fields else None

        sym_th = np.max(np.abs(theta + theta[::-1] - np.pi)) < 1e-12
        if sym_th:
            nh = (nring + 1) // 2
            th_eval = theta[:nh]

            def split_ns(W):
                if W is None:
                    return None, None, True
                wn = W[:nh].copy()
                ws = W[::-1][:nh].copy()
                if nring % 2 == 1:
                    wn[-1] *= 0.5
                    ws[-1] *= 0.5
                wp_ = wn + ws
                wm_ = wn - ws
                is_sym = np.max(np.abs(wm_)) <= float(ns_sym_tol) * max(np.max(np.abs(wp_)), 1e-30)
                return wp_, wm_, is_sym

            WT_p, WT_m, sym_T = split_ns(W_T)
            WP_p, WP_m, sym_P = split_ns(W_P)
        else:
            th_eval = theta
            sym_T = sym_P = False

        self._m_starts = np.zeros(lmb + 2, dtype=int)
        for m in range(lmb + 1):
            self._m_starts[m + 1] = self._m_starts[m] + (lmb + 1 - m)

        sT = np.sqrt(np.maximum(C_arr[:lmb + 1, 0, 0], 0.0)) * noise.beam_T[:lmb + 1]
        sE = np.sqrt(np.maximum(C_arr[:lmb + 1, 1, 1], 0.0)) * noise.beam_P[:lmb + 1]
        sB = np.sqrt(np.maximum(C_arr[:lmb + 1, 2, 2], 0.0)) * noise.beam_P[:lmb + 1] if self.has_B else None

        self.chols_T = [] if "T" in fields else None
        self.chols_E = [] if "E" in fields else None
        self.chols_B = [] if self.has_B else None
        self.ns_sym_T = sym_th and sym_T
        self.ns_sym_P = sym_th and sym_P
        self.m_dims = []

        def factor_blocks(H_ev, H_od, H_eo, s_vec, is_sym):
            nl = len(s_vec)
            ev = np.arange(0, nl, 2)
            od = np.arange(1, nl, 2)
            if is_sym:
                se = s_vec[ev]
                A_ee = se[:, None] * H_ev * se[None, :]
                A_ee[np.diag_indices(len(ev))] += 1.0
                cf_e = scipy.linalg.cho_factor(0.5 * (A_ee + A_ee.T))
                if len(od):
                    so = s_vec[od]
                    A_oo = so[:, None] * H_od * so[None, :]
                    A_oo[np.diag_indices(len(od))] += 1.0
                    cf_o = scipy.linalg.cho_factor(0.5 * (A_oo + A_oo.T))
                else:
                    cf_o = None
                return (cf_e, cf_o)
            H = np.empty((nl, nl), dtype=np.float64)
            H[np.ix_(ev, ev)] = H_ev
            if len(od):
                H[np.ix_(od, od)] = H_od
                H[np.ix_(ev, od)] = H_eo
                H[np.ix_(od, ev)] = H_eo.T
            A = s_vec[:, None] * H * s_vec[None, :]
            A[np.diag_indices(nl)] += 1.0
            return scipy.linalg.cho_factor(0.5 * (A + A.T))

        chunk = 64
        for m0 in range(0, lmb + 1, chunk):
            m1 = min(lmb + 1, m0 + chunk)
            mvals = np.arange(m0, m1, dtype=int)
            if "E" in fields:
                L0, Fp, Fm = _spin2_leg_chunk(lmb, th_eval, mvals)
            else:
                L0 = _spin0_leg_chunk(lmb, th_eval, mvals)
            for j, m in enumerate(range(m0, m1)):
                l_start = max(m, 2)
                nl = lmb + 1 - l_start
                self.m_dims.append((l_start, nl))
                if nl <= 0:
                    if self.chols_T is not None:
                        self.chols_T.append(None)
                    if self.chols_E is not None:
                        self.chols_E.append(None)
                    if self.chols_B is not None:
                        self.chols_B.append(None)
                    continue
                sl = slice(l_start - m0, lmb + 1 - m0)
                ev = np.arange(0, nl, 2)
                od = np.arange(1, nl, 2)
                if self.chols_T is not None:
                    A0 = L0[sl, :, j]
                    if sym_th:
                        A_ev, A_od = A0[ev], A0[od]
                        H_ev = (A_ev * WT_p[None, :]) @ A_ev.T
                        H_od = (A_od * WT_p[None, :]) @ A_od.T if len(od) else None
                        H_eo = (A_ev * WT_m[None, :]) @ A_od.T if (not sym_T and len(od)) else None
                        self.chols_T.append(factor_blocks(H_ev, H_od, H_eo, sT[l_start:lmb + 1], sym_T))
                    else:
                        HT = (A0 * W_T[None, :]) @ A0.T
                        A = sT[l_start:lmb + 1, None] * HT * sT[None, l_start:lmb + 1]
                        A[np.diag_indices(nl)] += 1.0
                        self.chols_T.append(scipy.linalg.cho_factor(0.5 * (A + A.T)))
                if self.chols_E is not None:
                    ep_all, em_all = Fp[sl, :, j], Fm[sl, :, j]
                    if sym_th:
                        ep_ev, ep_od = ep_all[ev], ep_all[od]
                        em_ev, em_od = em_all[ev], em_all[od]
                        H_ev = (ep_ev * WP_p[None, :]) @ ep_ev.T + (em_ev * WP_p[None, :]) @ em_ev.T
                        H_od = ((ep_od * WP_p[None, :]) @ ep_od.T + (em_od * WP_p[None, :]) @ em_od.T) if len(od) else None
                        H_eo = ((ep_ev * WP_m[None, :]) @ ep_od.T + (em_ev * WP_m[None, :]) @ em_od.T) if (not sym_P and len(od)) else None
                        self.chols_E.append(factor_blocks(H_ev, H_od, H_eo, sE[l_start:lmb + 1], sym_P))
                        if self.has_B:
                            self.chols_B.append(factor_blocks(H_ev, H_od, H_eo, sB[l_start:lmb + 1], sym_P))
                    else:
                        HP = (ep_all * W_P[None, :]) @ ep_all.T + (em_all * W_P[None, :]) @ em_all.T
                        AE = sE[l_start:lmb + 1, None] * HP * sE[None, l_start:lmb + 1]
                        AE[np.diag_indices(nl)] += 1.0
                        self.chols_E.append(scipy.linalg.cho_factor(0.5 * (AE + AE.T)))
                        if self.has_B:
                            AB = sB[l_start:lmb + 1, None] * HP * sB[None, l_start:lmb + 1]
                            AB[np.diag_indices(nl)] += 1.0
                            self.chols_B.append(scipy.linalg.cho_factor(0.5 * (AB + AB.T)))

        self._hole_mode = None
        if hole_correction and "T" in fields and self.euler is None:
            # Must use the exact ring weights factored into chols_T (N-S symmetrized when ns_sym_T is True)
            # so A_ring - U U^T >= I and the Woodbury capacitance K = I - U^T A_ring^-1 U stays strictly SPD.
            W_T_used = 0.5 * (W_T + W_T[::-1]) if self.ns_sym_T else W_T
            self._build_hole_woodbury(noise, W_T_used, sT, int(max_hole_modes), float(hole_cache_mb))

    def _solve_chols_batch(self, chols, ns_sym, X_batch):
        K = X_batch.shape[0]
        out = X_batch.copy()
        for m in range(self.l_mb + 1):
            l_start, nl = self.m_dims[m]
            if nl <= 0:
                continue
            cf = chols[m]
            s0 = self._m_starts[m] + (l_start - m)
            s1 = s0 + nl
            rhs = X_batch[:, s0:s1].T
            if ns_sym:
                cf_e, cf_o = cf
                ev = np.arange(0, nl, 2)
                od = np.arange(1, nl, 2)
                if m == 0:
                    out[:, s0 + ev] = scipy.linalg.cho_solve(cf_e, rhs[ev].real.copy(), overwrite_b=True, check_finite=False).T
                    if cf_o is not None:
                        out[:, s0 + od] = scipy.linalg.cho_solve(cf_o, rhs[od].real.copy(), overwrite_b=True, check_finite=False).T
                else:
                    re = scipy.linalg.cho_solve(cf_e, np.hstack([rhs[ev].real, rhs[ev].imag]), overwrite_b=True, check_finite=False)
                    out[:, s0 + ev] = (re[:, :K] + 1j * re[:, K:]).T
                    if cf_o is not None:
                        ro = scipy.linalg.cho_solve(cf_o, np.hstack([rhs[od].real, rhs[od].imag]), overwrite_b=True, check_finite=False)
                        out[:, s0 + od] = (ro[:, :K] + 1j * ro[:, K:]).T
            else:
                if m == 0:
                    out[:, s0:s1] = scipy.linalg.cho_solve(cf, rhs.real.copy(), overwrite_b=True, check_finite=False).T
                else:
                    r2 = scipy.linalg.cho_solve(cf, np.hstack([rhs.real, rhs.imag]), overwrite_b=True, check_finite=False)
                    out[:, s0:s1] = (r2[:, :K] + 1j * r2[:, K:]).T
        return out

    def _apply_mblock_batch(self, R_batch):
        if self.has_TE:
            T = self._T_mat
            li = self._lidx_mb
            X = R_batch.copy()
            X[:, 0] = T[:, 0, 0][li] * R_batch[:, 0] + T[:, 1, 0][li] * R_batch[:, 1]
            X[:, 1] = T[:, 0, 1][li] * R_batch[:, 0] + T[:, 1, 1][li] * R_batch[:, 1]
        else:
            X = R_batch
        if self.euler is not None:
            psi, th, ph = self.euler
            X = np.stack([ducc0.sht.rotate_alm(np.ascontiguousarray(x), self.l_mb, psi, th, ph,
                                               nthreads=self.noise.nthreads) for x in X])
        sol = X.copy()
        iE = 1 if "T" in self.fields else 0
        if self.chols_T is not None:
            sol[:, 0] = self._solve_chols_batch(self.chols_T, self.ns_sym_T, X[:, 0])
        if self.chols_E is not None:
            sol[:, iE] = self._solve_chols_batch(self.chols_E, self.ns_sym_P, X[:, iE])
        if self.chols_B is not None:
            sol[:, iE + 1] = self._solve_chols_batch(self.chols_B, self.ns_sym_P, X[:, iE + 1])
        if self.euler is not None:
            psi, th, ph = self.euler
            sol = np.stack([ducc0.sht.rotate_alm(np.ascontiguousarray(x), self.l_mb, -ph, -th, -psi,
                                                 nthreads=self.noise.nthreads) for x in sol])
        if self.has_TE:
            T = self._T_mat
            li = self._lidx_mb
            out = sol.copy()
            out[:, 0] = T[:, 0, 0][li] * sol[:, 0] + T[:, 0, 1][li] * sol[:, 1]
            out[:, 1] = T[:, 1, 0][li] * sol[:, 0] + T[:, 1, 1][li] * sol[:, 1]
            return out
        return sol

    def _build_hole_woodbury(self, noise, W_T, sT, max_hole_modes, hole_cache_mb=64.0):
        """Low-rank Woodbury correction for compact point-source holes inside observed rings.
        Uses cached dense basis when <= hole_cache_mb, and matrix-free sparse-location SHTs (with fast exact
        per-m BLAS dsyrk assembly of K = I - U^T M_ring U) for larger problems."""
        nphi = noise.geom["nphi"].astype(int)
        rs = noise.geom["ringstart"].astype(int)
        w_ring_pix = np.empty(noise.npix, dtype=np.float64)
        for r in range(len(nphi)):
            w_ring_pix[rs[r]:rs[r] + nphi[r]] = W_T[r] / nphi[r]
        hole_pix = np.flatnonzero((noise.ninv_T <= 1e-6 * w_ring_pix) & (w_ring_pix > 0))
        f_hole = float(np.sum(noise.wpix[hole_pix])) / (4.0 * np.pi)
        if len(hole_pix) == 0 or f_hole > 0.10 or len(hole_pix) > 80000:
            return
        groups = []
        if len(hole_pix) <= max_hole_modes:
            for p in hole_pix:
                groups.append(np.array([p]))
        elif noise.nside is not None:
            hb = ducc0.healpix.Healpix_Base(noise.nside, "RING")
            nest = hb.ring2nest(hole_pix)
            shift = 2
            while True:
                keys = nest >> shift
                uniq = np.unique(keys)
                if len(uniq) <= max_hole_modes or shift >= 14:
                    break
                shift += 2
            for u in uniq:
                groups.append(hole_pix[keys == u])
        else:
            # Non-HEALPix (e.g. GL): group contiguous hole pixels evenly into <= max_hole_modes groups
            for g in np.array_split(hole_pix, max_hole_modes):
                if len(g):
                    groups.append(g)
        mh = len(groups)
        if noise.nside is not None:
            ang = ducc0.healpix.Healpix_Base(noise.nside, "RING").pix2ang(hole_pix)
        else:
            th_all = np.repeat(noise.geom["theta"], noise.geom["nphi"].astype(int))
            ph_all = np.concatenate([p0 + np.arange(int(np_), dtype=float) * (2.0 * np.pi / int(np_))
                                     for p0, np_ in zip(noise.geom["phi0"], noise.geom["nphi"])])
            ang = np.column_stack([th_all[hole_pix], ph_all[hole_pix]])
        ang = np.ascontiguousarray(ang, dtype=np.float64)
        loc_map = np.full(noise.npix, -1, dtype=int)
        loc_map[hole_pix] = np.arange(len(hole_pix))
        lmb, nt = self.l_mb, noise.nthreads
        lidx_mb = _alm_l(lmb)
        bT_mb = noise.beam_T[:lmb + 1][lidx_mb]
        S_mb = self.S.table[:lmb + 1]
        nalm_mb = len(lidx_mb)
        delta_w = np.maximum(w_ring_pix - noise.ninv_T, 0.0)

        # Group index and per-hole-pixel weight for vectorized U^T and U
        grp_id = np.empty(len(hole_pix), dtype=int)
        pix_wt = np.empty(len(hole_pix), dtype=np.float64)
        for j, g in enumerate(groups):
            li_g = loc_map[g]
            grp_id[li_g] = j
            pix_wt[li_g] = np.sqrt(delta_w[g]) / np.sqrt(len(g))

        # Choose cached vs matrix-free mode based on memory footprint
        cache_dense = (mh * self.nf * nalm_mb * 16) <= (hole_cache_mb * 1024.0 * 1024.0)
        if cache_dense:
            U_batch = np.zeros((mh, self.nf, nalm_mb), dtype=np.complex128)
            for j, g in enumerate(groups):
                li_g = loc_map[g]
                alm_g = ducc0.sht.adjoint_synthesis_general(
                    map=np.ascontiguousarray(pix_wt[li_g][None, :], dtype=np.float64),
                    spin=0, lmax=lmb, loc=np.ascontiguousarray(ang[li_g], dtype=np.float64),
                    epsilon=1e-11, nthreads=nt,
                )[0] * bT_mb
                for i in range(self.nf):
                    c = S_mb[:, i, 0]
                    if np.any(c):
                        U_batch[j, i] = c[lidx_mb] * alm_g
            MU_batch = self._apply_mblock_batch(U_batch)
            _, mi = packed_index(lmb)
            wt_f = np.tile(np.sqrt(np.where(mi == 0, 1.0, 2.0)), self.nf)
            U_flat = U_batch.reshape(mh, -1)
            MU_flat = MU_batch.reshape(mh, -1)
            U_real = np.ascontiguousarray(np.hstack([U_flat.real * wt_f[None, :], U_flat.imag * wt_f[None, :]]))
            MU_real = np.ascontiguousarray(np.hstack([MU_flat.real * wt_f[None, :], MU_flat.imag * wt_f[None, :]]))
            K = np.eye(mh) - U_real @ MU_real.T
            K = 0.5 * (K + K.T)
            wK, vK = np.linalg.eigh(K)
            if wK[0] <= 1e-8:
                K_inv = (vK * (1.0 / np.maximum(wK, 1e-4))[None, :]) @ vK.T
                cf = None
            else:
                cf = scipy.linalg.cho_factor(K)
                K_inv = None
            self._hole_mode = "dense"
            self._hole_data = (U_real, np.ascontiguousarray(MU_flat), wt_f, cf, K_inv)
        else:
            # Matrix-free: assemble K = I - U^T M_ring U per-m using exact real Legendre recurrence + BLAS dsyrk.
            # Because T^T S [b_l P_lm, 0, 0]^T = [sT_l P_lm, 0, 0]^T identically even for TEB, only chols_T enters K!
            from scipy.special import gammaln
            S_t_cols = [S_mb[:, i, 0][lidx_mb] if np.any(S_mb[:, i, 0]) else None for i in range(self.nf)]

            def apply_U_T(x_mb):
                t_alm = np.zeros(nalm_mb, dtype=np.complex128)
                for i, sc in enumerate(S_t_cols):
                    if sc is not None:
                        t_alm += sc * x_mb[i]
                t_alm *= bT_mb
                m_h = ducc0.sht.synthesis_general(
                    alm=t_alm[None], spin=0, lmax=lmb, loc=ang, epsilon=1e-11, nthreads=nt
                )[0]
                return np.bincount(grp_id, weights=pix_wt * m_h, minlength=mh)

            def apply_U(sol):
                pix_h = sol[grp_id] * pix_wt
                alm_h = ducc0.sht.adjoint_synthesis_general(
                    map=np.ascontiguousarray(pix_h[None, :], dtype=np.float64),
                    spin=0, lmax=lmb, loc=ang, epsilon=1e-11, nthreads=nt,
                )[0] * bT_mb
                out = np.zeros((self.nf, nalm_mb), dtype=np.complex128)
                for i, sc in enumerate(S_t_cols):
                    if sc is not None:
                        out[i] = sc * alm_h
                return out

            th_h, ph_h = ang[:, 0], ang[:, 1]
            nhp = len(hole_pix)
            grouped = mh < nhp
            # Deduplicate identical ring colatitudes: all hole pixels on a ring share the same Y_lm(theta),
            # cutting the Legendre recurrence and triangular solves by 10-80x for large holes on ring grids.
            th_u, inv_th = np.unique(th_h, return_inverse=True)
            nu = len(th_u)
            x = np.cos(th_u)
            sinth = np.sqrt(np.maximum(1.0 - x * x, 1e-300))
            log_sin = np.log(sinth)
            c_ph, s_ph = np.cos(ph_h), np.sin(ph_h)
            cm = np.ones(nhp, dtype=np.float64)
            sm = np.zeros(nhp, dtype=np.float64)
            m_arr = np.arange(lmb + 1, dtype=np.float64)
            log_pref = 0.5 * (
                np.log((2.0 * m_arr + 1.0) / (4.0 * np.pi))
                + gammaln(m_arr + 0.5) - 0.5 * np.log(np.pi) - gammaln(m_arr + 1.0)
            )
            K = np.asfortranarray(np.eye(mh))
            dsyrk = scipy.linalg.blas.dsyrk

            def _solve_T_m(m_i, rhs_m):
                if self.ns_sym_T:
                    ce, co = self.chols_T[m_i]
                    Ye = scipy.linalg.solve_triangular(ce[0], rhs_m[0::2], trans="T", lower=ce[1], check_finite=False)
                    if co is not None:
                        Yo = scipy.linalg.solve_triangular(co[0], rhs_m[1::2], trans="T", lower=co[1], check_finite=False)
                        return np.vstack([Ye, Yo])
                    return Ye
                c0 = self.chols_T[m_i]
                return scipy.linalg.solve_triangular(c0[0], rhs_m, trans="T", lower=c0[1], check_finite=False)

            for m in range(lmb + 1):
                l_start, nl = self.m_dims[m]
                if m > 0:
                    cm_new = cm * c_ph - sm * s_ph
                    sm = sm * c_ph + cm * s_ph
                    cm = cm_new
                if nl <= 0:
                    continue
                lp = log_pref[m] + m * log_sin
                need_sc = bool(np.any(lp < -650.0))
                if need_sc:
                    sc = np.clip(-500.0 - lp, 0.0, 680.0)
                    p0 = np.where(lp > -1180.0, np.exp(np.maximum(lp + sc, -700.0)), 0.0)
                    exp_nsc = np.exp(-sc)
                else:
                    p0 = np.exp(lp)
                V_full = np.empty((lmb - m + 1, nu), dtype=np.float64)
                V_full[0] = p0
                if lmb > m:
                    V_full[1] = x * np.sqrt(2.0 * m + 3.0) * p0
                    for k in range(2, lmb - m + 1):
                        l = m + k
                        a = np.sqrt((4.0 * l * l - 1.0) / (l * l - m * m))
                        b = np.sqrt(((l - 1.0) ** 2 - m * m) / (4.0 * (l - 1.0) ** 2 - 1.0))
                        V_full[k] = a * (x * V_full[k - 1] - b * V_full[k - 2])
                Vu = V_full[l_start - m:] * sT[l_start:lmb + 1, None]
                Yu = _solve_T_m(m, Vu)
                w_p = (pix_wt * exp_nsc[inv_th]) if need_sc else pix_wt
                if not grouped:
                    if m == 0:
                        Y = Yu[:, inv_th] * w_p[None, :]
                        K = dsyrk(-1.0, Y, beta=1.0, c=K, trans=1, lower=0, overwrite_c=True)
                    else:
                        Yc = Yu[:, inv_th] * (w_p * cm)[None, :]
                        Ys = Yu[:, inv_th] * (w_p * sm)[None, :]
                        K = dsyrk(-2.0, Yc, beta=1.0, c=K, trans=1, lower=0, overwrite_c=True)
                        K = dsyrk(-2.0, Ys, beta=1.0, c=K, trans=1, lower=0, overwrite_c=True)
                else:
                    if m == 0:
                        W0 = np.zeros((nu, mh), dtype=np.float64)
                        np.add.at(W0, (inv_th, grp_id), w_p)
                        Y = Yu @ W0
                        K = dsyrk(-1.0, Y, beta=1.0, c=K, trans=1, lower=0, overwrite_c=True)
                    else:
                        Wc = np.zeros((nu, mh), dtype=np.float64)
                        Ws = np.zeros((nu, mh), dtype=np.float64)
                        np.add.at(Wc, (inv_th, grp_id), w_p * cm)
                        np.add.at(Ws, (inv_th, grp_id), w_p * sm)
                        Yc = Yu @ Wc
                        Ys = Yu @ Ws
                        K = dsyrk(-2.0, Yc, beta=1.0, c=K, trans=1, lower=0, overwrite_c=True)
                        K = dsyrk(-2.0, Ys, beta=1.0, c=K, trans=1, lower=0, overwrite_c=True)

            iu = np.triu_indices(mh, 1)
            K[iu[1], iu[0]] = K[iu]
            K = 0.5 * (K + K.T)
            wK, vK = np.linalg.eigh(K)
            if wK[0] <= 1e-8:
                K_inv = (vK * (1.0 / np.maximum(wK, 1e-4))[None, :]) @ vK.T
                cf = None
            else:
                cf = scipy.linalg.cho_factor(K)
                K_inv = None
            self._hole_mode = "matfree"
            self._hole_data = (apply_U_T, apply_U, cf, K_inv)

    def _apply_lmb(self, rmb):
        x_mb = self._apply_mblock_batch(rmb[None])[0]
        if self._hole_mode == "dense":
            U_real, MU_flat, wt_f, cf, K_inv = self._hole_data
            xf = x_mb.ravel()
            xr = np.concatenate([xf.real * wt_f, xf.imag * wt_f])
            rhs = U_real @ xr
            sol = scipy.linalg.cho_solve(cf, rhs) if cf is not None else (K_inv @ rhs)
            x_mb = x_mb + (sol @ MU_flat).reshape(x_mb.shape)
        elif self._hole_mode == "matfree":
            apply_U_T, apply_U, cf, K_inv = self._hole_data
            rhs = apply_U_T(x_mb)
            sol = scipy.linalg.cho_solve(cf, rhs) if cf is not None else (K_inv @ rhs)
            x_mb = x_mb + self._apply_mblock_batch(apply_U(sol)[None])[0]
        return x_mb

    def apply_dat(self, r_dat, M_iso_dat=None):
        """Apply preconditioner to a harmonic vector at lmax_dat (used by congruence sharing without padding)."""
        if not self.active:
            return M_iso_dat(r_dat) if M_iso_dat is not None else r_dat
        rmb = r_dat if self.ld == self.l_mb else np.stack([_cut(a, self.l_mb) for a in r_dat])
        x_mb = self._apply_lmb(rmb)
        if self.ld == self.l_mb:
            return x_mb
        out = M_iso_dat(r_dat) if M_iso_dat is not None else r_dat.copy()
        keep_mb = _alm_l(self.ld) <= self.l_mb
        out[:, keep_mb] = x_mb
        return out

    def __call__(self, r):
        if not self.active:
            return self.M_iso(r)
        rmb = r if self.lu == self.l_mb else np.stack([_cut(a, self.l_mb) for a in r])
        x_mb = self._apply_lmb(rmb)
        if self.lu == self.l_mb:
            return x_mb
        out = self.M_iso(r)
        keep_mb = _alm_l(self.lu) <= self.l_mb
        out[:, keep_mb] = x_mb
        return out


class _CurvedDatOp:
    """Lightweight lmax_dat-only harmonic operator view for phi = 0 curved-sky solves."""

    def __init__(self, base_op):
        self._op = base_op
        self.lmax_dat = int(base_op.lmax_dat)
        self.lmax_unl = int(base_op.lmax_dat)
        self.nthreads = base_op.nthreads

    def ells(self, space):
        return _alm_l(self.lmax_dat)

    def dot(self, a, b):
        return self._op.dot(a, b)


def _est_lmax_BA(op, A, B, shape, niter=15):
    """Estimate the largest eigenvalue of B A (A, B SPD) by power iteration with the A-inner-product Rayleigh
    quotient <Av, B Av> / <v, Av>, which is a lower bound converging monotonically to lambda_max (BA is
    self-adjoint in the A-inner product).  One application of A and B per step."""
    rng = np.random.default_rng(7)
    v = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    Av = A(v)
    lam = 0.0
    for _ in range(int(niter)):
        vAv = _dot(op, v, Av)
        if not vAv > 0:
            break
        w = B(Av)
        lam = max(lam, _dot(op, Av, w) / vAv)
        Aw = A(w)
        nw = np.sqrt(max(_dot(op, w, Aw), 1e-300))
        v, Av = w / nw, Aw / nw
    return float(lam)


class _MultiAxisRingPrecond:
    """Multi-axis ring-block Schwarz preconditioner for curved-sky masks made of two intersecting circular cuts
    (e.g. a Galactic cut intersected with a tilted declination band).

    Combines damped per-axis _RingBlockPrecond solves (ring weights averaged about each detected cut axis over
    pixels not masked by the other cut) with a Galerkin projection B_c onto corner-centred Slepian functions plus
    l <= 12 multipoles, in the symmetric multiplicative sweep B_0 -> B_1 -> B_c -> B_1 -> B_0 (SPD while each
    omega_k lambda_max(B_k A0) < 2)."""

    is_multi_axis = True

    def __init__(self, op, noise, C, fields, M_iso=None, axes=None, l_mb_max=600):
        self.op, self.noise, self.fields = op, noise, fields
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        self.ld, self.lu = ld, lu
        cap = int(l_mb_max) if fields == "T" else min(int(l_mb_max), 520)
        self.l_mb = min(ld, cap)
        lmb = self.l_mb
        C_arr = np.asarray(C, float)
        self.S = PerMode(op, C_arr[:lu + 1], "unl", fields).sqrt()
        if M_iso is None:
            M_iso = self.S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "unl", fields))
        self.M_iso = M_iso
        self.op_d = _CurvedDatOp(op)
        self.S_d = PerMode(self.op_d, C_arr[:ld + 1], "dat", fields).sqrt()
        self.M_iso_d = self.S_d.one_plus_inv(PerMode(self.op_d, noise.mean_Ninv_spec("full"), "dat", fields))
        self.axes = list(_detect_mask_axes(noise) if axes is None else axes)[:2]
        self.active = (len(self.axes) >= 2) and (lmb >= 2) and not getattr(noise, "is_uniform", False)
        if not self.active:
            return

        # Build blended conditional azimuthal ring-block preconditioner for each axis
        sharp = _is_mask_sharp(noise)
        ff = 0.50 if sharp else 0.40
        th_p = np.repeat(noise.geom["theta"], noise.geom["nphi"].astype(int))
        ph_p = np.concatenate([p0 + np.arange(int(np_), dtype=float) * (2.0 * np.pi / int(np_))
                               for p0, np_ in zip(noise.geom["phi0"], noise.geom["nphi"])])
        Vp = np.column_stack([np.sin(th_p) * np.cos(ph_p), np.sin(th_p) * np.sin(ph_p), np.cos(th_p)])
        w_ref = (noise.ninv_T if "T" in fields else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) / noise.wpix
        w_pos = w_ref[w_ref > 1e-6 * float(np.max(w_ref))]
        interior = w_ref > 0.4 * float(np.median(w_pos)) if len(w_pos) else np.zeros(noise.npix, dtype=bool)

        gl = GLGrid(4 * lmb, 2 * lmb, nthreads=noise.nthreads)
        order = np.argsort(gl.geom["theta"])
        theta_gl = gl.geom["theta"][order]
        nring_gl = len(theta_gl)
        gl_nphi = gl.geom["nphi"].astype(int)
        gl_rs = gl.geom["ringstart"].astype(int)

        nbin_m = min(128, max(32, 2 * (noise.nside or 64)))
        edges_m = np.linspace(0.0, np.pi, nbin_m + 1)
        m_int = []
        for ax in self.axes:
            th_r = np.arccos(np.clip(Vp @ ax, -1.0, 1.0))
            b_idx = np.clip(np.searchsorted(edges_m, th_r) - 1, 0, nbin_m - 1)
            has_int = np.bincount(b_idx, weights=interior.astype(float), minlength=nbin_m) > 0
            m_int.append(has_int[b_idx])

        self.Bs = []
        from .noise import CurvedPixelNoise
        for k, ax in enumerate(self.axes):
            other_ok = np.ones(noise.npix, dtype=bool)
            for j in range(len(self.axes)):
                if j != k:
                    other_ok &= m_int[j]
            beta = float(np.arccos(np.clip(ax[2], -1.0, 1.0)))
            if beta < np.radians(0.5):
                nphi = noise.geom["nphi"].astype(int)
                rs = noise.geom["ringstart"].astype(int)

                def make_z(ninv):
                    dens = ninv / noise.wpix
                    out = np.empty_like(ninv)
                    for r in range(len(nphi)):
                        sl = slice(rs[r], rs[r] + nphi[r])
                        sel = other_ok[sl]
                        val_avg = float(np.sum(ninv[sl][sel]) / np.sum(noise.wpix[sl][sel])) if np.any(sel) else 0.0
                        val_max = float(np.max(dens[sl]))
                        out[sl] = max(val_avg, ff * val_max) * noise.wpix[sl]
                    return out

                nT_k = make_z(noise.ninv_T) if "T" in fields else None
                nP_k = make_z(0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) if "E" in fields else None
                nm_k = CurvedPixelNoise(noise.geom, ld, ninv_T=nT_k, ninv_P=nP_k,
                                        beam_T=noise.beam_T if "T" in fields else None,
                                        beam_P=noise.beam_P if "E" in fields else None,
                                        fields=fields, wpix=noise.wpix, nthreads=noise.nthreads, nside=noise.nside)
                self.Bs.append(_RingBlockPrecond(self.op_d, nm_k, C_arr[:ld + 1], fields, self.M_iso_d,
                                                 l_mb_max=lmb, auto_rotate=False, hole_correction=False))
            else:
                th_r = np.arccos(np.clip(Vp @ ax, -1.0, 1.0))
                r_idx = np.clip(np.searchsorted(theta_gl, th_r), 0, nring_gl - 1)
                r_prev = np.maximum(r_idx - 1, 0)
                r_idx = np.where(np.abs(th_r - theta_gl[r_prev]) < np.abs(th_r - theta_gl[r_idx]), r_prev, r_idx)

                def make_gl(ninv):
                    dens = ninv / noise.wpix
                    sw = np.bincount(r_idx[other_ok], weights=noise.wpix[other_ok], minlength=nring_gl)
                    sn = np.bincount(r_idx[other_ok], weights=ninv[other_ok], minlength=nring_gl)
                    val_avg = np.where(sw > 0, sn / np.maximum(sw, 1e-30), np.nan)
                    if np.any(np.isnan(val_avg)):
                        good = np.flatnonzero(~np.isnan(val_avg))
                        val_avg = np.interp(np.arange(nring_gl), good, val_avg[good]) if len(good) else np.zeros(nring_gl)
                    val_max = np.zeros(nring_gl, dtype=np.float64)
                    np.maximum.at(val_max, r_idx, dens)
                    val = np.maximum(np.maximum(val_avg, 0.0), ff * val_max)
                    val_uns = np.empty(nring_gl, dtype=np.float64)
                    val_uns[order] = val
                    out = np.empty(len(gl.wpix), dtype=np.float64)
                    for r in range(nring_gl):
                        sl = slice(gl_rs[r], gl_rs[r] + gl_nphi[r])
                        out[sl] = val_uns[r] * gl.wpix[sl]
                    return out

                nT_k = make_gl(noise.ninv_T) if "T" in fields else None
                nP_k = make_gl(0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) if "E" in fields else None
                nm_k = CurvedPixelNoise(gl.geom, ld, ninv_T=nT_k, ninv_P=nP_k,
                                        beam_T=noise.beam_T if "T" in fields else None,
                                        beam_P=noise.beam_P if "E" in fields else None,
                                        fields=fields, wpix=gl.wpix, nthreads=noise.nthreads)
                Mk = _RingBlockPrecond(self.op_d, nm_k, C_arr[:ld + 1], fields, self.M_iso_d,
                                       l_mb_max=lmb, auto_rotate=False, hole_correction=False)
                alpha = float(np.arctan2(ax[1], ax[0]))
                Mk.euler = (-alpha, -beta, 0.0)
                self.Bs.append(Mk)

        def A0_d(u_v):
            return u_v + self.S_d(noise.apply_Ninv(self.S_d(u_v)))
        self._A0_d = A0_d

        # Per-axis damping omega_k (see below)
        sh_d = (len(FIELDS[fields]), len(_alm_l(ld)))
        self.omegas = []
        for Bk in self.Bs:
            lm = _est_lmax_BA(self.op_d, A0_d, Bk, sh_d, niter=15)
            # omega * lambda_max(B A0) < 2 keeps the symmetric sweep SPD; 1.4 leaves margin for the lower-bound estimate
            self.omegas.append(min(1.0, 1.40 / max(lm, 1e-12)))

        # Joint pure-T Corner-Slepian + coarse low-l Galerkin subspace (for high-SNR T / TEB)
        self._Bc = None
        self.k_corner = 0
        if "T" in fields:
            Ninv_peak = noise.max_Ninv_spec(ld)
            nz = Ninv_peak[:, 0, 0] > 0
            snr_T = float(np.max(C_arr[:ld + 1][nz, 0, 0] * Ninv_peak[nz, 0, 0])) if np.any(nz) else 0.0
            if snr_T > 1e4:
                corners = _detect_mask_corners(noise, self.axes)
                if corners:
                    self._Bc, self.k_corner = self._build_corner_subspace(C_arr, corners)

    def _build_corner_subspace(self, C_arr, corners):
        noise, fields, ld, lmb = self.noise, self.fields, self.ld, self.l_mb
        # Cap corner Slepian l_max at 256 so assembly and RAM stay compact even at lmax_dat=500..3000
        l_c = min(lmb, 256)
        li, mi = packed_index(l_c)
        nalm_c = len(li)
        nf = len(FIELDS[fields])
        S_sub = self.S_d.table[:l_c + 1]
        inv_S_col0 = np.zeros((l_c + 1, nf), dtype=np.float64)
        for l in range(2, l_c + 1):
            bT = noise.beam_T[l]
            if bT <= 0:
                continue
            if nf == 1:
                if S_sub[l, 0, 0] > 0:
                    inv_S_col0[l, 0] = 1.0 / (S_sub[l, 0, 0] * bT)
            else:
                S2 = S_sub[l, :2, :2]
                det = S2[0, 0] * S2[1, 1] - S2[0, 1] ** 2
                tr = S2[0, 0] + S2[1, 1]
                if det > 1e-24 * tr * tr:
                    inv_S_col0[l, 0] = S2[1, 1] / (det * bT)
                    inv_S_col0[l, 1] = -S2[1, 0] / (det * bT)
                elif S2[0, 0] > 0:
                    inv_S_col0[l, 0] = 1.0 / (S2[0, 0] * bT)

        # Pick corner radius scaling ~800/l_c deg, shrunk if needed so total modes <= 650
        lc_coarse = min(12, l_c)
        max_corner_total = 500
        nc = len(corners)
        R_deg = float(np.clip(800.0 / max(l_c, 16), 1.5, 12.0))
        modes_z = _cap_slepian_modes_z(l_c, np.radians(R_deg), thresh=0.30)
        # Count real modes per corner
        n_per_c = sum(1 if m == 0 else 2 for m, _, _ in modes_z)
        while n_per_c * nc > max_corner_total and R_deg > 1.5:
            R_deg *= 0.8
            modes_z = _cap_slepian_modes_z(l_c, np.radians(R_deg), thresh=0.30)
            n_per_c = sum(1 if m == 0 else 2 for m, _, _ in modes_z)

        A_alms = []
        if lc_coarse >= 2:
            for k in range(nalm_c):
                if 2 <= li[k] <= lc_coarse:
                    for ph in ((1.0,) if mi[k] == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
                        a = np.zeros(nalm_c, dtype=np.complex128)
                        a[k] = ph
                        A_alms.append(a)
        for c_vec in corners:
            for a in _slepian_modes_to_alms(modes_z, l_c, c_vec, nthreads=noise.nthreads):
                if lc_coarse >= 2:
                    a = a.copy()
                    a[li <= lc_coarse] = 0.0
                if np.any(a):
                    A_alms.append(a)
        if not A_alms:
            return None, 0

        wt1 = np.sqrt(np.where(mi == 0, 1.0, 2.0))
        inv_wt1 = 1.0 / wt1
        inv_S_li = [inv_S_col0[li, f_i] if np.any(inv_S_col0[:, f_i]) else None for f_i in range(nf)]
        s2_norm = np.sum(inv_S_col0 ** 2, axis=1)[li]
        w_s2 = np.concatenate([s2_norm, s2_norm])

        A_rows, A_scaled = [], []
        for a in A_alms:
            ar = np.concatenate([a.real * wt1, a.imag * wt1])
            nu = float(np.sqrt(np.dot(ar * ar, w_s2)))
            if nu > 1e-12:
                A_rows.append(ar / nu)
                A_scaled.append(a / nu)
        if not A_rows:
            return None, 0

        A_mat = np.ascontiguousarray(np.vstack(A_rows))
        del A_rows, A_alms
        Ac = (A_mat * w_s2[None, :]) @ A_mat.T
        for j, a in enumerate(A_scaled):
            m_p = ducc0.sht.synthesis(alm=np.ascontiguousarray(a)[None], spin=0, lmax=l_c,
                                      nthreads=noise.nthreads, **noise.geom)[0]
            h_j = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(noise.ninv_T * m_p)[None], spin=0, lmax=l_c,
                                              nthreads=noise.nthreads, **noise.geom)[0]
            Ac[:, j] += A_mat @ np.concatenate([h_j.real * wt1, h_j.imag * wt1])
        del A_scaled
        Ac = 0.5 * (Ac + Ac.T)
        ev, V = np.linalg.eigh(Ac)
        keep = ev > 1e-10 * ev[-1]
        Ac_pinv = np.ascontiguousarray((V[:, keep] * (1.0 / ev[keep])[None, :]) @ V[:, keep].T)
        need_cut = (l_c < ld)
        keep_lc = (_alm_l(ld) <= l_c) if need_cut else None

        def apply_Bc(r_dat):
            rc = np.stack([_cut(a, l_c) for a in r_dat]) if need_cut else r_dat
            r_proj = np.zeros(nalm_c, dtype=np.complex128)
            for f_i, col in enumerate(inv_S_li):
                if col is not None:
                    r_proj += col * rc[f_i]
            rr = np.concatenate([r_proj.real * wt1, r_proj.imag * wt1])
            out_a = (Ac_pinv @ (A_mat @ rr)) @ A_mat
            ac = (out_a[:nalm_c] * inv_wt1) + 1j * (out_a[nalm_c:] * inv_wt1)
            xc = np.zeros((nf, nalm_c), dtype=np.complex128)
            for f_i, col in enumerate(inv_S_li):
                if col is not None:
                    xc[f_i] = col * ac
            if not need_cut:
                return xc
            out = np.zeros_like(r_dat)
            out[:, keep_lc] = xc
            return out

        return apply_Bc, int(np.sum(keep))

    def apply_dat(self, r_dat, M_iso_dat=None):
        """Apply symmetric multiplicative Schwarz on lmax_dat."""
        if not self.active:
            return M_iso_dat(r_dat) if M_iso_dat is not None else self.M_iso_d(r_dat)
        A0 = self._A0_d
        Bs, ws = self.Bs, self.omegas
        x = ws[0] * Bs[0](r_dat)
        for B, w in zip(Bs[1:], ws[1:]):
            x = x + w * B(r_dat - A0(x))
        if self._Bc is not None:
            x = x + self._Bc(r_dat - A0(x))
            for B, w in zip(reversed(Bs[1:]), reversed(ws[1:])):
                x = x + w * B(r_dat - A0(x))
        else:
            for B, w in zip(reversed(Bs[1:-1]), reversed(ws[1:-1])):
                x = x + w * B(r_dat - A0(x))
        x = x + ws[0] * Bs[0](r_dat - A0(x))
        return x

    def __call__(self, r):
        if not self.active:
            return self.M_iso(r)
        if self.lu == self.ld:
            return self.apply_dat(r)
        r_d = np.stack([_cut(a, self.ld) for a in r])
        x_d = self.apply_dat(r_d)
        out = self.M_iso(r)
        out[:, _alm_l(self.lu) <= self.ld] = x_d
        return out


class _DisjointCapPrecond:
    """Dual Block-Jacobi CG-Woodbury preconditioner for curved-sky masks consisting of 2..6 disconnected
    approximately axisymmetric patches (e.g. separate survey caps), where each patch uses a rotated
    _RingBlockPrecond aligned to its binary-mask centroid."""

    is_disjoint = True

    def __init__(self, op, noise, C, fields, M_iso=None, comps=None, l_mb_max=600):
        self.op, self.noise, self.fields = op, noise, fields
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        self.ld, self.lu = ld, lu
        cap = int(l_mb_max) if fields == "T" else min(int(l_mb_max), 520)
        self.l_mb = min(ld, cap)
        lmb = self.l_mb
        C_arr = np.asarray(C, float)
        self.S = PerMode(op, C_arr[:lu + 1], "unl", fields).sqrt()
        if M_iso is None:
            M_iso = self.S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "unl", fields))
        self.M_iso = M_iso
        self.op_d = _CurvedDatOp(op)
        self.S_d = PerMode(self.op_d, C_arr[:ld + 1], "dat", fields).sqrt()
        self.comps = _detect_disjoint_caps(noise) if comps is None else comps
        self.active = bool(self.comps) and (lmb >= 2)
        if not self.active:
            return

        from .noise import CurvedPixelNoise
        self.patches = []
        for cm, cent in self.comps:
            nT_c = np.where(cm, noise.ninv_T, 0.0) if "T" in fields else None
            if "E" in fields:
                qq, qu, uu = noise.ninv_P
                if qu is None and qq is uu:
                    nP_c = np.where(cm, qq, 0.0)
                elif qu is None:
                    nP_c = (np.where(cm, qq, 0.0), np.where(cm, uu, 0.0))
                else:
                    nP_c = (np.where(cm, qq, 0.0), np.where(cm, qu, 0.0), np.where(cm, uu, 0.0))
            else:
                nP_c = None
            nm_c = CurvedPixelNoise(noise.geom, ld, ninv_T=nT_c, ninv_P=nP_c,
                                    beam_T=noise.beam_T if "T" in fields else None,
                                    beam_P=noise.beam_P if "E" in fields else None,
                                    fields=fields, wpix=noise.wpix, nthreads=noise.nthreads, nside=noise.nside)
            # Align directly to the binary-mask centroid of this patch
            ax = -cent if cent[2] < 0 else cent
            beta = float(np.arccos(np.clip(ax[2], -1.0, 1.0)))
            if beta >= np.radians(1.0):
                alpha = float(np.arctan2(ax[1], ax[0]))
                nm_c._mask_axis_cache = ((-alpha, -beta, 0.0), ax)
            else:
                nm_c._mask_axis_cache = None
            M_c = _RingBlockPrecond(self.op_d, nm_c, C_arr[:ld + 1], fields, l_mb_max=lmb,
                                    auto_rotate=True, hole_correction=False)
            self.patches.append((cm, nm_c, M_c))

    def apply_dual_bj(self, r_pix, S_use, tol_in, maxiter_in=150, cong_fn=None):
        """Strictly SPD Dual Block-Jacobi CG-Woodbury preconditioner across disjoint patches."""
        out = [np.zeros_like(x) for x in r_pix]
        for cm, nm_c, M_c in self.patches:
            r_c = tuple(np.where(cm, x, 0.0) for x in r_pix)
            kt_r = S_use(nm_c.adj_beam(nm_c.apply_ninv_sqrt_pix(r_c)))
            A_c = lambda u_v, nm_c=nm_c: u_v + S_use(nm_c.apply_Ninv(S_use(u_v)))
            M_use = cong_fn(M_c) if cong_fn is not None else M_c
            v, _, res_c = _solve_harm_pcg_energy(self.op_d, A_c, M_use, kt_r, tol=tol_in, maxiter=maxiter_in,
                                                 both_norms=False)
            if not res_c[-1] <= tol_in:
                vGv = _dot(self.op_d, v, A_c(v))
                cv = _dot(self.op_d, kt_r, v)
                v = v * (cv / vGv) if vGv > 0 else np.zeros_like(v)
            Kv = nm_c.apply_ninv_sqrt_pix(nm_c.signal_to_data(S_use(v)))
            for j in range(len(out)):
                out[j] += np.where(cm, r_c[j] - Kv[j], 0.0)
        return tuple(out)

    def apply_dat(self, r_dat, M_iso_dat=None):
        if not self.active:
            return M_iso_dat(r_dat) if M_iso_dat is not None else r_dat
        out = np.zeros_like(r_dat)
        for _, _, M_c in self.patches:
            out += M_c.apply_dat(r_dat, M_iso_dat=M_iso_dat)
        return out * (1.0 / len(self.patches))

    def __call__(self, r):
        if not self.active:
            return self.M_iso(r)
        if self.lu == self.ld:
            return self.apply_dat(r)
        r_d = np.stack([_cut(a, self.ld) for a in r])
        x_d = self.apply_dat(r_d)
        out = self.M_iso(r)
        out[:, _alm_l(self.lu) <= self.ld] = x_d
        return out


class _CongruenceRingPrecond:
    """Per-ell congruence T M_unl T^T (T = S_len^{-1} S_unl) reusing an unlensed curved-sky ring preconditioner
    M_unl for the lensed-covariance A0_wh(Clen) (CG-Woodbury inner solve and wf_qe) without a second factorization.
    SPD; equal to A0_len^{-1} where the signal dominates, differing by ~C_unl/C_len where the noise dominates."""

    def __init__(self, M_unl, op_d, noise, C_unl_dat, C_len_dat, fields):
        self.M_unl = M_unl
        self.op_d = op_d
        self.ld = int(op_d.lmax_dat)
        self.lu = self.ld
        self.fields = fields
        self.is_multi_axis = getattr(M_unl, "is_multi_axis", False)
        self.is_disjoint = getattr(M_unl, "is_disjoint", False)
        S_u = PerMode(op_d, C_unl_dat[:self.ld + 1], "dat", fields).sqrt()
        S_l = PerMode(op_d, C_len_dat[:self.ld + 1], "dat", fields).sqrt()
        self.S = S_l
        self.M_iso_d = S_l.one_plus_inv(PerMode(op_d, noise.mean_Ninv_spec("full"), "dat", fields))
        nf = S_u.nf
        D_tab = np.zeros((self.ld + 1, nf, nf), dtype=np.float64)
        self._zero_B_unl = ("E" in fields) and not np.any(C_unl_dat[:self.ld + 1, 2, 2] > 0) and bool(np.any(C_len_dat[:self.ld + 1, 2, 2] > 0))
        for l in range(self.ld + 1):
            Su, Sl = S_u.table[l], S_l.table[l]
            D_tab[l] = np.eye(nf)
            if nf == 1:
                if Su[0, 0] > 0 and Sl[0, 0] > 0:
                    D_tab[l, 0, 0] = Su[0, 0] / Sl[0, 0]
            else:
                idx_act = [i for i in range(nf) if Su[i, i] > 0 and Sl[i, i] > 0]
                if idx_act:
                    D_tab[l][np.ix_(idx_act, idx_act)] = Su[np.ix_(idx_act, idx_act)] @ np.linalg.pinv(
                        Sl[np.ix_(idx_act, idx_act)], rcond=1e-12
                    )
        # Since Su, Sl are symmetric, T = S_l^{-1} S_u = (S_u S_l^{-1})^T = D^T
        self._D = S_u._new(D_tab)
        self._T = S_u._new(np.swapaxes(D_tab, 1, 2))
        if self._zero_B_unl:
            self._m_iso_B = self.M_iso_d.table[:, -1, -1][_alm_l(self.ld)]

    def apply_dat(self, r_dat, M_iso_dat=None):
        y = self._T(self.M_unl.apply_dat(self._D(r_dat), M_iso_dat=self.M_iso_d))
        if self._zero_B_unl:
            y = y.copy()
            y[-1] = self._m_iso_B * r_dat[-1]
        return y

    def __call__(self, r):
        if len(r[0]) == len(_alm_l(self.ld)):
            return self.apply_dat(r)
        # Called from a higher-lmax space (e.g. MAPLensing.wf_qe with lmax_unl > lmax_dat where C_len_u = 0 above ld)
        r_d = np.stack([_cut(a, self.ld) for a in r])
        x_d = self.apply_dat(r_d)
        out = r.copy()
        out[:, _alm_l(int(np.round(np.sqrt(2 * len(r[0]) + 0.25) - 1.5))) <= self.ld] = x_d
        return out


def _make_curved_ring_precond(op, noise, C, fields, M_iso=None):
    """Select the appropriate curved-sky ring-block preconditioner for `noise`:
    - _DisjointCapPrecond for 2..6 disconnected axisymmetric survey caps;
    - _MultiAxisRingPrecond for non-axisymmetric intersections (e.g. Galactic cut + declination band);
    - _RingBlockPrecond for axisymmetric masks (including tilted cuts and point-source holes)."""
    if getattr(noise, "is_uniform", False):
        return _RingBlockPrecond(op, noise, C, fields, M_iso)
    comps = _detect_disjoint_caps(noise)
    if comps is not None:
        return _DisjointCapPrecond(op, noise, C, fields, M_iso, comps=comps)
    axes = _detect_mask_axes(noise)
    if len(axes) >= 2:
        return _MultiAxisRingPrecond(op, noise, C, fields, M_iso, axes=axes)
    return _RingBlockPrecond(op, noise, C, fields, M_iso)


class _DualLowLSqrt:
    """Memory-free exact symmetric square-root low-l Woodbury factor for the pixel-space dual system:

        M_low^{1/2} = (I + K_low K_low^T)^{-1/2} = I - K_low E_{1/2} K_low^T,

    with K_low = W P B S_{l <= lc} and H = K_low^T K_low = V diag(sigma) V^T assembled to machine precision (~1e-14)
    via a tiny exact Gauss-Legendre spin-0/spin-4 projection (curved sky) or exact Fourier truncation (flat sky),
    requiring only m_c x m_c storage regardless of fine-grid resolution."""

    def __init__(self, op, noise, C_dat, fields, chol_max=400, lc_max_curved=20):
        self.op = op
        self.noise = noise
        self.fields = fields
        self.curved = np.issubdtype(op.ells("dat").dtype, np.integer)
        idx = list(FIELDS[fields])
        nf = len(idx)
        ld = int(op.lmax_dat)
        C_arr = np.asarray(C_dat, float)[:ld + 1].copy()
        active_c = [k for k, i in enumerate(idx) if np.any(C_arr[:, i, i] > 0)]
        self.active = False
        self.lc = 0
        self.m = 0
        self.mask_big = None
        if not active_c or chol_max < 10 or getattr(noise, "is_uniform", False):
            return
        if self.curved:
            self._init_curved(noise, C_arr, idx, nf, active_c, int(chol_max), int(lc_max_curved))
        else:
            self._init_flat(op, noise, C_arr, idx, nf, active_c, int(chol_max))

    def _init_curved(self, noise, C_arr, idx, nf, active_c, chol_max, lc_max_curved):
        ld = int(noise.lmax_dat)
        max_per_f = chol_max // len(active_c)
        lc = min(ld, lc_max_curved, int(np.floor(np.sqrt(max_per_f + 4) - 1)))
        if lc < 4:
            return
        gl = GLGrid(4 * lc, 2 * lc, nthreads=noise.nthreads)
        nt = noise.nthreads

        def proj0(a):
            alm = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(a, dtype=np.float64)[None], spin=0,
                                              lmax=2 * lc, nthreads=nt, **noise.geom)[0]
            return ducc0.sht.synthesis(alm=alm[None], spin=0, lmax=2 * lc, nthreads=nt, **gl.geom)[0] * gl.wpix

        def proj4(a, b):
            alm = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(np.stack([a, b]), dtype=np.float64), spin=4,
                                              lmax=2 * lc, nthreads=nt, **noise.geom)
            out = ducc0.sht.synthesis(alm=alm, spin=4, lmax=2 * lc, nthreads=nt, **gl.geom)
            return out[0] * gl.wpix, out[1] * gl.wpix

        wT_gl = proj0(noise.ninv_T) if "T" in self.fields else None
        if "E" in self.fields:
            qq, qu, uu = noise.ninv_P
            if qu is None and qq is uu:
                wp0 = proj0(qq)
                wP_gl = (wp0, None, wp0)
            else:
                w_plus = proj0(0.5 * (qq + uu))
                w_diff, w_qu = proj4(0.5 * (qq - uu), np.zeros_like(qq) if qu is None else qu)
                wP_gl = (w_plus + w_diff, w_qu, w_plus - w_diff)
        else:
            wP_gl = None

        li, mi = packed_index(lc)
        C_sub = C_arr[:lc + 1][:, idx][:, :, idx]
        w, v = np.linalg.eigh(C_sub)
        S_tab = np.einsum("kij,kj,klj->kil", v, np.sqrt(np.clip(w, 0.0, None)), v)
        self._S_tab, self._li, self._nf = S_tab, li, nf
        self._bT_c = noise.beam_T[:lc + 1][li] if "T" in self.fields else None
        self._bP_c = noise.beam_P[:lc + 1][li] if "E" in self.fields else None

        def apply_S(x):
            out = np.zeros_like(x)
            for i in range(nf):
                for j in range(nf):
                    c = S_tab[:, i, j]
                    if np.any(c):
                        out[i] += c[li] * x[j]
            return out
        self._apply_S = apply_S

        def apply_Ninv_gl(x):
            parts = []
            k = 0
            if "T" in self.fields:
                ta = np.ascontiguousarray(self._bT_c * x[k], dtype=np.complex128)[None]
                m = ducc0.sht.synthesis(alm=ta, spin=0, lmax=lc, nthreads=nt, **gl.geom)[0]
                t_out = ducc0.sht.adjoint_synthesis(map=(wT_gl * m)[None], spin=0, lmax=lc,
                                                    nthreads=nt, **gl.geom)[0]
                parts.append(self._bT_c * t_out)
                k += 1
            if "E" in self.fields:
                eb = np.ascontiguousarray(np.stack([self._bP_c * x[k], self._bP_c * x[k + 1]]), dtype=np.complex128)
                qu_m = ducc0.sht.synthesis(alm=eb, spin=2, lmax=lc, nthreads=nt, **gl.geom)
                qq_g, qu_g, uu_g = wP_gl
                if qu_g is None:
                    q_w, u_w = qq_g * qu_m[0], uu_g * qu_m[1]
                else:
                    q_w = qq_g * qu_m[0] + qu_g * qu_m[1]
                    u_w = qu_g * qu_m[0] + uu_g * qu_m[1]
                eb_out = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(np.stack([q_w, u_w]), dtype=np.float64),
                                                     spin=2, lmax=lc, nthreads=nt, **gl.geom)
                parts.extend([self._bP_c * eb_out[0], self._bP_c * eb_out[1]])
            return np.stack(parts)

        basis = []
        for f in active_c:
            for k in range(len(li)):
                if li[k] < 2:
                    continue
                for ph in ((1.0,) if mi[k] == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
                    basis.append((f, k, ph))
        if not basis:
            return
        m = len(basis)
        f_arr = np.array([b[0] for b in basis])
        k_arr = np.array([b[1] for b in basis])
        ph_arr = np.array([b[2] for b in basis])
        w_arr = np.where(mi[k_arr] == 0, 1.0, 2.0)

        def to_coords(arr):
            return w_arr * np.real(np.conj(ph_arr) * arr[f_arr, k_arr])

        def from_coords(vec):
            out = np.zeros((nf, len(li)), complex)
            np.add.at(out, (f_arr, k_arr), vec * ph_arr)
            return out

        H = np.empty((m, m))
        for c, (f, k, ph) in enumerate(basis):
            v_alm = np.zeros((nf, len(li)), complex)
            v_alm[f, k] = ph
            Hv = apply_S(apply_Ninv_gl(apply_S(v_alm)))
            H[:, c] = to_coords(Hv)
        H = 0.5 * (H + H.T)
        sig, V = np.linalg.eigh(H)
        sig = np.maximum(sig, 0.0)
        sq = np.sqrt(1.0 + sig)
        f_sig = 1.0 / (sq * (sq + 1.0))
        self.E_half = np.ascontiguousarray((V * f_sig[None, :]) @ V.T)
        self._to_coords, self._from_coords = to_coords, from_coords
        self.lc = lc
        self.m = m
        self.active = True

    def _init_flat(self, op, noise, C_arr, idx, nf, active_c, chol_max):
        n, box = op.n, op.box
        ld = int(np.floor(op.lmax_dat))
        dk = 2.0 * np.pi / box
        max_per_f = chol_max // len(active_c)
        r_max = np.sqrt(max(max_per_f, 1) / np.pi) * dk
        lc = min(ld, max(int(np.floor(r_max - op.shift - 0.5)), 0))
        if lc < 2:
            return
        need_nc = max(8, 2 * int(np.ceil((lc + op.shift + 1.0) / dk)) + 2)
        nc = n
        while nc % 2 == 0 and nc // 2 >= need_nc:
            nc //= 2
        from .operators import FlatLensingOp
        op_c = FlatLensingOp(nc, box, lc, lc, band=2 * lc, epsilon=1e-5, nthreads=op.nthreads)
        S_c = PerMode(op_c, C_arr[:lc + 1], "dat", self.fields).sqrt()
        # Only include coarse modes that have nonzero signal
        s_active = np.any(np.abs(S_c.table) > 0, axis=(1, 2)).reshape(nc, nc)
        mask_c = op_c.band_dat & s_active
        basis, seen = [], set()
        kmax = 0
        for i in range(nc):
            for j in range(nc):
                if not mask_c[i, j]:
                    continue
                ni, nj = (-i) % nc, (-j) % nc
                if (ni, nj) in seen:
                    continue
                seen.add((i, j))
                kmax = max(kmax, min(i, nc - i), min(j, nc - j))
                for f in active_c:
                    if (i, j) == (ni, nj):
                        basis.append((f, i, j, ni, nj, True, 1.0 + 0.0j))
                    else:
                        basis.append((f, i, j, ni, nj, False, 1.0 + 0.0j))
                        basis.append((f, i, j, ni, nj, False, 1.0j))
        if not basis or len(basis) > int(1.5 * chol_max):
            return
        m = len(basis)
        f_a = np.array([b[0] for b in basis])
        i_a = np.array([b[1] for b in basis])
        j_a = np.array([b[2] for b in basis])
        ni_a = np.array([b[3] for b in basis])
        nj_a = np.array([b[4] for b in basis])
        self_a = np.array([b[5] for b in basis], dtype=bool)
        ph_a = np.array([b[6] for b in basis], dtype=np.complex128)
        scale_c = np.where(self_a, 1.0 / box, np.sqrt(2.0) / box)
        scale_p = np.where(self_a, box, box / np.sqrt(2.0))
        ns = ~self_a

        def to_coords(arr):
            return scale_c * np.real(np.conj(ph_a) * arr[f_a, i_a, j_a])

        def from_coords(vec):
            v = np.zeros((nf, nc, nc), complex)
            vals = vec * scale_p * ph_a
            np.add.at(v, (f_a, i_a, j_a), vals)
            np.add.at(v, (f_a[ns], ni_a[ns], nj_a[ns]), np.conj(vals[ns]))
            return v

        pc, qc = (nc + 1) // 2, nc // 2
        # Exact Fourier projection of ninv onto (nc2, nc2): keeping |q| <= 2 * kmax with nc2 >= 4 * kmax + 2
        # ensures |q + k1 + k2| <= 4 * kmax < nc2 (zero wrap-around aliasing, ~1e-15 exact).
        nc2 = min(n, max(nc, 4 * kmax + 2))
        if nc2 < n and nc2 % 2 == 1:
            nc2 = min(n, nc2 + 1)
        p2, q2 = (nc2 + 1) // 2, nc2 // 2
        nt = noise.nthreads
        if nc2 < n:
            fq2 = np.abs(np.fft.fftfreq(nc2, 1.0 / nc2))
            q_keep = (fq2[:, None] <= 2 * kmax + 0.5) & (fq2[None, :] <= 2 * kmax + 0.5)
        else:
            q_keep = None

        def proj_flat(arr):
            if nc2 == n:
                return arr
            nh = ducc0.fft.c2c(np.ascontiguousarray(arr, dtype=np.complex128), axes=(0, 1),
                               forward=True, inorm=0, nthreads=nt)
            nh_c = np.zeros((nc2, nc2), dtype=np.complex128)
            FlatLensingOp._copy_quads(nh_c, nh, p2, q2)
            nh_c *= q_keep
            return ducc0.fft.c2c(nh_c, axes=(0, 1), forward=False, inorm=0, nthreads=nt).real / (nc2 * nc2)

        wT_2 = proj_flat(noise.ninv_T) if "T" in self.fields else None
        if "E" in self.fields:
            qq, qu, uu = noise.ninv_P
            if qu is None and qq is uu:
                wq = proj_flat(qq)
                wP_2 = (wq, None, wq)
            elif qu is None:
                wP_2 = (proj_flat(qq), None, proj_flat(uu))
            else:
                wP_2 = (proj_flat(qq), proj_flat(qu), proj_flat(uu))
        else:
            wP_2 = None

        # Copy fine beam and e2 onto (nc2, nc2) for exact match with noise.signal_to_data / adj_beam
        bT_2 = np.zeros((nc2, nc2), dtype=np.float64)
        bP_2 = np.zeros((nc2, nc2), dtype=np.float64)
        e2_2 = np.ones((nc2, nc2), dtype=np.complex128)
        FlatLensingOp._copy_quads(bT_2, noise._bT, p2, q2)
        FlatLensingOp._copy_quads(bP_2, noise._bP, p2, q2)
        FlatLensingOp._copy_quads(e2_2, noise.e2, p2, q2)
        neg_2 = (-np.arange(nc2)) % nc2
        inv_box2 = 1.0 / (box * box)

        def apply_Ninv_2(xc):
            # Embed xc (nf, nc, nc) into (nf, nc2, nc2), apply exact P^T w_2 P, restrict back to (nf, nc, nc)
            out_c = np.empty_like(xc)
            k = 0
            if "T" in self.fields:
                a2 = np.zeros((nc2, nc2), dtype=np.complex128)
                FlatLensingOp._copy_quads(a2, xc[k] * mask_c, pc, qc)
                a2 *= bT_2
                m = ducc0.fft.c2c(a2, axes=(0, 1), forward=False, inorm=0, nthreads=nt).real * inv_box2
                h2 = ducc0.fft.c2c(np.ascontiguousarray(wT_2 * m, dtype=np.complex128), axes=(0, 1),
                                   forward=True, inorm=0, nthreads=nt) * bT_2
                FlatLensingOp._copy_quads(out_c[k], h2, pc, qc)
                out_c[k] *= mask_c
                k += 1
            if "E" in self.fields:
                e2_in = np.zeros((nc2, nc2), dtype=np.complex128)
                b2_in = np.zeros((nc2, nc2), dtype=np.complex128)
                FlatLensingOp._copy_quads(e2_in, xc[k] * mask_c, pc, qc)
                FlatLensingOp._copy_quads(b2_in, xc[k + 1] * mask_c, pc, qc)
                P2 = (bP_2 * e2_in + 1j * bP_2 * b2_in) * e2_2
                m = ducc0.fft.c2c(P2, axes=(0, 1), forward=False, inorm=0, nthreads=nt) * inv_box2
                qq_2, qu_2, uu_2 = wP_2
                if qu_2 is None:
                    qw, uw = qq_2 * m.real, uu_2 * m.imag
                else:
                    qw = qq_2 * m.real + qu_2 * m.imag
                    uw = qu_2 * m.real + uu_2 * m.imag
                Ph = ducc0.fft.c2c(np.ascontiguousarray(qw + 1j * uw, dtype=np.complex128), axes=(0, 1),
                                   forward=True, inorm=0, nthreads=nt)
                Pm = np.conj(Ph[neg_2][:, neg_2])
                aa, cc = np.conj(e2_2) * Ph, e2_2 * Pm
                eo = bP_2 * (0.5 * (aa + cc))
                bo = bP_2 * (-0.5j * (aa - cc))
                FlatLensingOp._copy_quads(out_c[k], eo, pc, qc)
                FlatLensingOp._copy_quads(out_c[k + 1], bo, pc, qc)
                out_c[k] *= mask_c
                out_c[k + 1] *= mask_c
            return out_c

        H = np.empty((m, m))
        for c in range(m):
            e_c = np.zeros(m)
            e_c[c] = 1.0
            v = from_coords(e_c)
            Hv = S_c(apply_Ninv_2(S_c(v)))
            H[:, c] = to_coords(Hv)
        H = 0.5 * (H + H.T)
        sig, V = np.linalg.eigh(H)
        sig = np.maximum(sig, 0.0)
        sq = np.sqrt(1.0 + sig)
        f_sig = 1.0 / (sq * (sq + 1.0))
        self.E_half = np.ascontiguousarray((V * f_sig[None, :]) @ V.T)
        self._to_coords, self._from_coords = to_coords, from_coords
        self._S_c = S_c
        self._nc, self._pc, self._qc = nc, pc, qc
        self._mask_c = mask_c
        m_big = np.zeros((n, n), bool)
        FlatLensingOp._copy_quads(m_big, mask_c, pc, qc)
        self.mask_big = m_big
        self.lc = lc
        self.m = m
        self.active = True

    def _K_low_T(self, pix):
        Wp = self.noise.apply_ninv_sqrt_pix(pix)
        if self.curved:
            lc, nt = self.lc, self.noise.nthreads
            parts = []
            k = 0
            if "T" in self.fields:
                t = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(Wp[k], dtype=np.float64)[None], spin=0,
                                                lmax=lc, nthreads=nt, **self.noise.geom)[0]
                parts.append(self._bT_c * t)
                k += 1
            if "E" in self.fields:
                qu = np.ascontiguousarray(np.stack([Wp[k], Wp[k + 1]]), dtype=np.float64)
                eb = ducc0.sht.adjoint_synthesis(map=qu, spin=2, lmax=lc, nthreads=nt, **self.noise.geom)
                parts.extend([self._bP_c * eb[0], self._bP_c * eb[1]])
            return self._to_coords(self._apply_S(np.stack(parts)))
        from .operators import FlatLensingOp
        h = self.noise.adj_beam(Wp)
        hc = np.empty((h.shape[0], self._nc, self._nc), complex)
        for i in range(h.shape[0]):
            FlatLensingOp._copy_quads(hc[i], h[i], self._pc, self._qc)
            hc[i] *= self._mask_c
        return self._to_coords(self._S_c(hc))

    def _K_low(self, vec):
        if self.curved:
            lc, nt = self.lc, self.noise.nthreads
            x = self._apply_S(self._from_coords(vec))
            out = []
            k = 0
            if "T" in self.fields:
                ta = np.ascontiguousarray(self._bT_c * x[k], dtype=np.complex128)[None]
                out.append(ducc0.sht.synthesis(alm=ta, spin=0, lmax=lc, nthreads=nt, **self.noise.geom)[0])
                k += 1
            if "E" in self.fields:
                eb = np.ascontiguousarray(np.stack([self._bP_c * x[k], self._bP_c * x[k + 1]]), dtype=np.complex128)
                qu = ducc0.sht.synthesis(alm=eb, spin=2, lmax=lc, nthreads=nt, **self.noise.geom)
                out.extend([qu[0], qu[1]])
            return self.noise.apply_ninv_sqrt_pix(tuple(out))
        from .operators import FlatLensingOp
        xc = self._S_c(self._from_coords(vec))
        n = self.op.n
        x_big = np.zeros((xc.shape[0], n, n), complex)
        for i in range(xc.shape[0]):
            FlatLensingOp._copy_quads(x_big[i], xc[i] * self._mask_c, self._pc, self._qc)
        return self.noise.apply_ninv_sqrt_pix(self.noise.signal_to_data(x_big))

    def __call__(self, r):
        if not self.active:
            return r
        kt_r = self._K_low_T(r)
        corr = self._K_low(self.E_half @ kt_r)
        return tuple(ri - ci for ri, ci in zip(r, corr))


def _healpix_quad_ramp(noise):
    """Per-ell taper <= 1 on dat space limiting the HEALPix quadrature Gram norm ||sqrt(wpix) P diag(ramp)^{1/2}||^2
    when lmax_dat > 2 * nside, where aliasing makes it large; the remaining excess over 1 is divided out with
    noise.dual_quad_norm.  Returns None when lmax_dat <= 2 nside."""
    nside = getattr(noise, "nside", None)
    if nside is None or int(noise.lmax_dat) <= 2 * int(nside):
        return None
    ell = np.arange(int(noise.lmax_dat) + 1, dtype=np.float64)
    return np.clip(1.0 - 0.65 * (ell - 1.7 * nside) / (0.5 * nside), 0.35, 1.0)


def _make_dual_woodbury_static(op, noise, C_dat, fields, M_low=None):
    """Strictly linear SPD peak-depth Woodbury preconditioner for pixel-space dual A_dual:
        M(r) = M_low^{1/2} (I - alpha_w P Q_hi P^T alpha_w) M_low^{1/2} r,
    where alpha_w = W / sqrt(w_max) and Q_hi = I - (I + W_max^{1/2} C_hi W_max^{1/2})^{-1}."""
    ld = int(op.lmax_dat)
    C_hi_pm = PerMode(op, np.asarray(C_dat, float)[:ld + 1], "dat", fields)
    use_low = M_low is not None and M_low.active
    if use_low:
        tbl = C_hi_pm.table.copy()
        if M_low.curved:
            tbl[:M_low.lc + 1] = 0.0
        else:
            tbl[M_low.mask_big.ravel()] = 0.0
        C_hi_pm = C_hi_pm._new(tbl)
    N_max_pm = PerMode(op, noise.max_Ninv_spec(ld), "dat", fields)
    eye = np.eye(C_hi_pm.nf)
    # With lam >= ||sqrt(wpix) P R^1/2||^2 (pixel quadrature Gram norm), X = lam N_max C >= K^T K for K = W P R^1/2 C^1/2,
    # so M = I - K (I + X)^-1 K^T >= (I + K K^T)^-1 > 0 (the Woodbury form with an over-estimated K^T K)
    ramp = _healpix_quad_ramp(noise)
    lam = noise.dual_quad_norm(ramp)
    w_s = np.sqrt(lam * np.clip(np.einsum("kii->ki", N_max_pm.table), 0.0, None))
    A_s = eye + w_s[:, :, None] * C_hi_pm.table * w_s[:, None, :]
    Q_tab = (eye - np.linalg.inv(A_s)) / lam
    if ramp is not None:
        Q_tab = Q_tab * ramp[:, None, None]
    Q_h = C_hi_pm._new(Q_tab)

    def M(r):
        x = M_low(r) if use_low else r
        ar = noise.apply_dual_alpha_pix(x)
        qh = Q_h(noise.unbeamed_adj(ar))
        aq = noise.apply_dual_alpha_pix(noise.unbeamed_synth(qh))
        y = tuple(xi - aqi for xi, aqi in zip(x, aq))
        return M_low(y) if use_low else y

    return M


def _make_dual_woodbury_delens(op, noise, C_unl, st, fields, M_low=None, prec_epsilon=1e-2, grad_only_P=False):
    """Strictly linear SPD Jacobian-weighted delensing Woodbury preconditioner for pixel-space dual A_dual(phi):
        M(r) = M_low^{1/2} (I - alpha_w P D_sqrtJ Q_unl D_sqrtJ^T P^T alpha_w) M_low^{1/2} r.
    On curved skies, M_low^{1/2} removes the high-SNR l <= l_c plateau; on flat skies, M_low is omitted."""
    lu = int(op.lmax_unl)
    C_hi_pm = PerMode(op, np.asarray(C_unl, float)[:lu + 1], "unl", fields)
    curved = np.issubdtype(op.ells("dat").dtype, np.integer)
    use_low = curved and M_low is not None and M_low.active
    if use_low:
        tbl = C_hi_pm.table.copy()
        tbl[:M_low.lc + 1] = 0.0
        C_hi_pm = C_hi_pm._new(tbl)
    N_max_u = PerMode(op, noise.max_Ninv_spec(lu), "unl", fields)
    eye = np.eye(C_hi_pm.nf)
    ramp = _healpix_quad_ramp(noise)
    lam = noise.dual_quad_norm(ramp)
    wu_s = np.sqrt(lam * np.clip(np.einsum("kii->ki", N_max_u.table), 0.0, None))
    Au_s = eye + wu_s[:, :, None] * C_hi_pm.table * wu_s[:, None, :]
    Qu_h = C_hi_pm._new((eye - np.linalg.inv(Au_s)) / lam)
    sqrt_ramp = None if ramp is None else np.sqrt(ramp)[_alm_l(int(op.lmax_dat))][None, :]
    is_zero = (st is None) or bool(st.get("is_zero", False))
    sqrtJ = None if is_zero else np.sqrt(op.jacobian(st))
    # On curved skies, eps_p <= 1e-4 in float64 preserves strict positivity of I - K Q K^T
    eps_p = min(float(prec_epsilon), 1e-4) if curved else float(prec_epsilon)
    eps_p = max(eps_p, float(op.epsilon))

    def M(r):
        x = M_low(r) if use_low else r
        ar = noise.apply_dual_alpha_pix(x)
        h = noise.unbeamed_adj(ar)
        if sqrt_ramp is not None:
            h = h * sqrt_ramp
        y_u = _apply_D(op, st, h, fields, adjoint=True, weight=sqrtJ, epsilon=eps_p, grad_only_P=grad_only_P)
        q_u = Qu_h(y_u)
        q_d = _apply_D(op, st, q_u, fields, weight=sqrtJ, epsilon=eps_p, grad_only_P=grad_only_P)
        if sqrt_ramp is not None:
            q_d = q_d * sqrt_ramp
        aq = noise.apply_dual_alpha_pix(noise.unbeamed_synth(q_d))
        y = tuple(xi - aqi for xi, aqi in zip(x, aq))
        return M_low(y) if use_low else y

    return M


def _solve_dual_pcg(A, M, b, noise, y0=None, tol=1e-6, maxiter=200):
    """Preconditioned CG for pixel-space dual SPD system A y = b.

    Monitors the M-energy residual norm sqrt(<r, M r> / <b, M b>) ~ sqrt((||du||^2 + ||dy||^2) / (||u||^2 + ||y||^2)),
    which weights high-SNR signal modes and noise modes equally even when C/N >> 1."""
    Mb = M(b)
    bMb = noise.pix_dot(b, Mb)
    bnorm = np.sqrt(max(bMb, 0.0))
    if y0 is None:
        y = tuple(np.zeros_like(x) for x in b)
        r = tuple(x.copy() for x in b)
        z = Mb
        rz = bMb
    else:
        y = tuple(x.copy() for x in y0)
        Ay = A(y)
        r = tuple(bi - Ayi for bi, Ayi in zip(b, Ay))
        z = M(r)
        rz = noise.pix_dot(r, z)
    if noise.pix_dot(b, b) == 0.0:
        return tuple(np.zeros_like(x) for x in b), tuple(np.zeros_like(x) for x in b), 0, [0.0]
    if bMb <= 0.0 or rz < 0.0:
        return y, r, 0, [np.inf]                      # indefinite preconditioner: report breakdown, not convergence
    res = [np.sqrt(rz) / bnorm]
    it = 0
    if res[-1] > tol:
        p = tuple(x.copy() for x in z)
        for it in range(1, maxiter + 1):
            Ap = A(p)
            pAp = noise.pix_dot(p, Ap)
            if pAp <= 0:
                break
            alpha = rz / pAp
            y = tuple(yi + alpha * pi for yi, pi in zip(y, p))
            r = tuple(ri - alpha * Api for ri, Api in zip(r, Ap))
            z = M(r)
            rz_new = noise.pix_dot(r, z)
            if rz_new < 0:
                break
            res.append(np.sqrt(rz_new) / bnorm if bnorm > 0 else 0.0)
            if res[-1] < tol:
                break
            if rz <= 0:
                break
            beta = rz_new / rz
            p = tuple(zi + beta * pi for zi, pi in zip(z, p))
            rz = rz_new
    return y, r, it, res


def _solve_dual_fcg(A, M, b, noise, y0=None, tol=1e-6, maxiter=200, m_trunc=6, bnorm_cached=None):
    """Truncated Flexible CG (Notay 2000) for pixel-space dual SPD system A y = b with nonlinear/inner-CG M,
    monitoring the M-energy residual norm sqrt(<r, M r> / <b, M b>)."""
    if noise.pix_dot(b, b) == 0.0:
        zero = tuple(np.zeros_like(x) for x in b)
        return zero, zero, 0, [0.0], 0.0
    if y0 is None:
        y = tuple(np.zeros_like(x) for x in b)
        r = tuple(x.copy() for x in b)
        z = M(r)
        rz = noise.pix_dot(r, z)
        bnorm = np.sqrt(max(rz, 0.0))
    else:
        y = tuple(x.copy() for x in y0)
        Ay = A(y)
        r = tuple(bi - Ayi for bi, Ayi in zip(b, Ay))
        z = M(r)
        rz = noise.pix_dot(r, z)
        if bnorm_cached is not None and bnorm_cached > 0:
            bnorm = float(bnorm_cached)
        else:
            Mb = M(b)
            bnorm = np.sqrt(max(noise.pix_dot(b, Mb), 0.0))
    if bnorm <= 0.0 or rz < 0.0:
        return y, r, 0, [np.inf], bnorm               # indefinite preconditioner: report breakdown, not convergence
    res = [np.sqrt(rz) / bnorm]
    it = 0
    if res[-1] > tol:
        Dh, ADh, dAdh = [], [], []
        for it in range(1, maxiter + 1):
            d_v = tuple(x.copy() for x in z)
            for dk, Adk, dAdk in zip(Dh, ADh, dAdh):
                beta = -noise.pix_dot(z, Adk) / dAdk
                d_v = tuple(a + beta * b_ for a, b_ in zip(d_v, dk))
            Ad = A(d_v)
            dAd = noise.pix_dot(d_v, Ad)
            if dAd <= 0:
                break
            alpha = noise.pix_dot(d_v, r) / dAd
            y = tuple(yi + alpha * di for yi, di in zip(y, d_v))
            r = tuple(ri - alpha * Adi for ri, Adi in zip(r, Ad))
            Dh.append(d_v)
            ADh.append(Ad)
            dAdh.append(dAd)
            if len(Dh) > m_trunc:
                Dh.pop(0)
                ADh.pop(0)
                dAdh.pop(0)
            z = M(r)
            rz_raw = noise.pix_dot(r, z)
            if rz_raw <= 0:
                break
            res.append(np.sqrt(rz_raw) / bnorm if bnorm > 0 else 0.0)
            if res[-1] < tol:
                break
    return y, r, it, res, bnorm


def _solve_harm_pcg_energy(op, A, M, b, u0=None, tol=1e-6, maxiter=100, both_norms=True):
    """Harmonic-space PCG monitoring the M-energy norm sqrt(<r, M r> / <b, M b>) and, when both_norms=True,
    also the preconditioned residual |M r| / |M b| and the whitened-residual xbar proxy |r| / |u| (since
    S D^T (Xbar - Xbar*) = (u - u*) + r, controlling |r| / |u| ensures equal accuracy in Xbar as well as u
    at high C/N without stalling on float64 roundoff)."""
    bb = _dot(op, b, b)
    if bb == 0.0:
        return np.zeros_like(b), 0, [0.0]
    Mb = M(b)
    bMb = _dot(op, b, Mb)
    en_b = np.sqrt(max(bMb, 0.0))
    l2_b = np.sqrt(_dot(op, Mb, Mb)) if both_norms else 0.0
    if u0 is None:
        u = np.zeros_like(b)
        r = b.copy()
        z = Mb
        rz = bMb
    else:
        u = np.array(u0, complex)
        r = b - A(u)
        z = M(r)
        rz = _dot(op, r, z)
    if bMb <= 0.0 or rz < 0.0:
        return u, 0, [np.inf]

    def _err(u_v, r_v, z_v, rz_v):
        e = np.sqrt(rz_v) / en_b if en_b > 0.0 else 0.0
        if both_norms:
            if l2_b > 0.0:
                e = max(e, np.sqrt(_dot(op, z_v, z_v)) / l2_b)
            uu = _dot(op, u_v, u_v)
            if uu > 0.0:
                # |r| / |u| is ~2..8x larger than relative Xbar error; subtract float64 roundoff floor
                e_xb = 0.2 * np.sqrt(_dot(op, r_v, r_v) / uu) - 1e-13 * np.sqrt(bb / uu)
                if e_xb > e:
                    e = e_xb
        return e

    res = [_err(u, r, z, rz)]
    it = 0
    refreshed = False
    if res[-1] > tol:
        p = z.copy()
        for it in range(1, maxiter + 1):
            Ap = A(p)
            pAp = _dot(op, p, Ap)
            if pAp <= 0.0:
                break
            alpha = rz / pAp
            u += alpha * p
            r -= alpha * Ap
            z = M(r)
            rz_new = _dot(op, r, z)
            if rz_new < 0.0:
                break
            e_cur = _err(u, r, z, rz_new)
            # At extreme C/N (tol < 1e-8), refresh r = b - A(u) once upon reaching tol to eliminate float64 drift
            if e_cur < tol and not both_norms and tol < 1e-8 and not refreshed:
                refreshed = True
                r = b - A(u)
                z = M(r)
                rz_new = _dot(op, r, z)
                if rz_new < 0.0:
                    break
                e_cur = _err(u, r, z, rz_new)
                if e_cur >= tol:
                    res.append(e_cur)
                    p = z.copy()
                    rz = rz_new
                    continue
            res.append(e_cur)
            if res[-1] < tol:
                break
            if rz <= 0.0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
    return u, it, res


class WienerFilter:
    """Wiener filter for operator `op` (CurvedLensingOp or FlatLensingOp), unlensed-frame covariance C ((lmax_unl + 1,
    3, 3), may be singular) and either isotropic inverse noise `Ninv` ((lmax_dat + 1, 3, 3), zero outside the cuts) or
    a `noise` model (IsotropicNoise, CurvedPixelNoise or FlatPixelNoise).  The per-mode matrices (and preconditioner,
    when used) are computed once; call solve() for each deflection state.

    Clen: optional lensed covariance ((lmax_dat + 1, 3, 3)) for the diagonal data-space preconditioner (method="data",
    isotropic noise) and pixel-space dual preconditioners (method="data" / "dual_fcg", falling back to C if omitted).
    N_unl: optional noise spectrum ((lmax_unl + 1, 3, 3)) on the unlensed band for the Jacobian-weighted delensing
    preconditioner (method="delens", isotropic noise); extrapolated smoothly from Ninv if omitted.
    prec_epsilon: accuracy of the non-uniform transforms inside the delensing preconditioner (default 1e-2).
    prec: preconditioner mode, "iso" (sky-averaged isotropic harmonic diagonal / single-level dual Woodbury),
    "twolevel" (exact coarse-grid Cholesky on l <= l_c plus isotropic diagonal above, or symmetric two-level dual
    Woodbury), "multigrid" / "ring" (on curved pixel noise: strictly linear SPD per-m ring-block Cholesky with
    automatic SO(3) axis alignment and low-rank hole Woodbury; on flat pixel noise: Smith-Zahn-Dore block-LDU V-cycle
    harmonic multigrid), or "auto" (default: "iso" for isotropic noise or a uniform depth on an exact quadrature (Gauss-Legendre, not
    HEALPix), "twolevel" for masked or anisotropic pixel noise; MAPLensing picks the ring-block one for curved
    T / TEB at high S/N).
    chol_max: maximum real degrees of freedom in the coarse low-l block of prec="twolevel" (default 400)."""

    def __init__(self, op, C, Ninv=None, fields=None, Clen=None, N_unl=None, prec_epsilon=1e-2, noise=None,
                 prec="auto", chol_max=400, _shared_M=None):
        if noise is None:
            if Ninv is None:
                raise ValueError("need either Ninv or noise")
            fields = "TEB" if fields is None else fields
            if fields not in FIELDS:
                raise ValueError(f"fields must be one of {list(FIELDS)}")
            from .noise import IsotropicNoise
            noise = IsotropicNoise(op, Ninv, fields)
        else:
            if fields is not None and fields != noise.fields:
                raise ValueError(f"fields={fields!r} does not match noise.fields={noise.fields!r}")
            fields = noise.fields
        self.op, self.fields, self.noise = op, fields, noise
        lu = int(op.lmax_unl)
        ld = int(op.lmax_dat)
        C_arr = np.asarray(C, float)
        if len(C_arr) < lu + 1:
            raise ValueError(f"C ends at l = {len(C_arr) - 1} < lmax_unl = {op.lmax_unl}")
        self._C_arr = C_arr[:lu + 1].copy()
        self._Clen_arr = None
        if Clen is not None:
            if len(Clen) < ld + 1:
                raise ValueError(f"Clen ends at l = {len(Clen) - 1} < lmax_dat = {op.lmax_dat}")
            self._Clen_arr = np.asarray(Clen, float)[:ld + 1].copy()
        self._chol_max = int(chol_max)
        self.C = PerMode(op, C_arr, "unl", fields)
        self.S = self.C.sqrt()
        # Safe GRAD_ONLY fast path when unlensed B is identically decoupled/zero
        self._zero_B = ("E" in fields) and not (np.any(C_arr[:lu + 1, :, 2]) or np.any(C_arr[:lu + 1, 2, :]))
        Ninv_mean = noise.mean_Ninv_spec("full")
        self.M_iso = self.S.one_plus_inv(PerMode(op, Ninv_mean, "unl", fields))
        if prec not in ("auto", "iso", "twolevel", "multigrid", "ring"):
            raise ValueError("prec must be 'auto', 'iso', 'twolevel', 'multigrid' or 'ring'")
        curved = np.issubdtype(op.ells("dat").dtype, np.integer)
        if prec in ("multigrid", "ring") and not noise.is_isotropic and not getattr(noise, "is_uniform", False):
            self.prec_mode = "ring" if (prec == "ring" and curved) else "multigrid"
            if _shared_M is not None:
                self.M = _shared_M
            elif curved:
                self.M = _make_curved_ring_precond(op, noise, C_arr, fields, self.M_iso)
            else:
                self.M = _MultigridPrecond(op, noise, C_arr, fields, self.M_iso, chol_max=chol_max)
        else:
            use_2lvl = (prec in ("twolevel", "multigrid", "ring") and not noise.is_isotropic) or (
                prec == "auto" and not noise.is_isotropic and not getattr(noise, "is_uniform", False)
            )
            self.prec_mode = "twolevel" if use_2lvl else "iso"
            self.M = _TwoLevelPrecond(op, noise, C_arr, fields, self.M_iso, chol_max=chol_max) if use_2lvl else self.M_iso
        # Isotropic-only attributes (kept identical for backwards compatibility with existing callers/tests)
        self.Ninv = PerMode(op, Ninv_mean, "dat", fields)
        self.N = self.Ninv.pinv()
        keep = (np.abs(np.einsum("kii->ki", self.Ninv.table)) > 0).astype(float)
        self._mask = keep.T[:, self.Ninv.idx]
        # Match self.C on dat modes (on flat sky, self.C interpolates across lmax_dat < t < lmax_dat + 0.5)
        if curved:
            Cd_tab = self.C.table[:ld + 1]
        else:
            Cd_tab = self.C.table * op.band_dat.ravel()[:, None, None]
        eye = np.eye(self.Ninv.nf)
        Ft = np.einsum("kij,kjl->kil", self.Ninv.table,
                       np.linalg.inv(eye + np.einsum("kij,kjl->kil", Cd_tab, self.Ninv.table)))
        self.F0 = self.Ninv._new(Ft)
        self.prec_epsilon = max(float(prec_epsilon), float(op.epsilon))
        self.Q_unl = None
        self.P = None
        self._dual_cache = None
        self._ring_unl_cache = None
        self._ring_len_cache = None
        if noise.is_isotropic:
            if N_unl is None:
                N_unl = _extrapolate_noise(Ninv_mean, lu, fields)
            else:
                N_unl = np.asarray(N_unl, float)[:lu + 1]
            C_plus_N = C_arr[:lu + 1] + N_unl
            C_plus_N[:2] = 0.0
            self.Q_unl = PerMode(op, C_plus_N, "unl", fields).pinv()
            if Clen is not None:
                Cl = PerMode(op, Clen, "dat", fields).table * keep[:, :, None] * keep[:, None, :]
                self.P = self.N._new(Cl + self.N.table).pinv()

    def _ensure_dual_cache(self):
        """Lazily construct pixel-space dual preconditioner components (only when a dual method is invoked)."""
        if self._dual_cache is not None:
            return self._dual_cache
        op, noise, fields = self.op, self.noise, self.fields
        ld = int(op.lmax_dat)
        C_len_dat = self._Clen_arr if self._Clen_arr is not None else self._C_arr[:ld + 1]
        C_unl_dat = self._C_arr[:ld + 1]
        # Low-l Woodbury helps wherever there is a strong low-l SNR peak (curved skies, or flat T/TEB);
        # on flat pure EB (blue C_EE, no l <= 20 reionization bump), splitting at lc ~ 300 hurts conditioning.
        curved = np.issubdtype(op.ells("dat").dtype, np.integer)
        use_2lvl = (self.prec_mode in ("twolevel", "multigrid", "ring")) and (curved or ("T" in fields))
        M_low_len = _DualLowLSqrt(op, noise, C_len_dat, fields, chol_max=self._chol_max) if use_2lvl else None
        if self._Clen_arr is None:
            M_low_unl = M_low_len
        else:
            M_low_unl = _DualLowLSqrt(op, noise, C_unl_dat, fields, chol_max=self._chol_max) if use_2lvl else None
        M_static_len = _make_dual_woodbury_static(op, noise, C_len_dat, fields, M_low=M_low_len)
        M_static_unl = (M_static_len if self._Clen_arr is None
                        else _make_dual_woodbury_static(op, noise, C_unl_dat, fields, M_low=M_low_unl))
        C_len_pm = PerMode(op, C_len_dat, "dat", fields)

        def A0_dual_len(y):
            Wy = noise.apply_ninv_sqrt_pix(y)
            s = noise.signal_to_data(C_len_pm(noise.adj_beam(Wy)))
            return tuple(yi + wi for yi, wi in zip(y, noise.apply_ninv_sqrt_pix(s)))

        self._dual_cache = dict(
            M_low_len=M_low_len,
            M_low_unl=M_low_unl,
            M_static_len=M_static_len,
            M_static_unl=M_static_unl,
            A0_dual_len=A0_dual_len,
        )
        return self._dual_cache

    def _get_ring_unl(self):
        if isinstance(self.M, (_RingBlockPrecond, _MultiAxisRingPrecond, _DisjointCapPrecond, _CongruenceRingPrecond)):
            return self.M
        if self._ring_unl_cache is None:
            self._ring_unl_cache = _make_curved_ring_precond(self.op, self.noise, self._C_arr, self.fields, self.M_iso)
        return self._ring_unl_cache

    def _get_ring_len(self):
        """Lazily build (op_dat, M_ring_len, S_len, tol_in, snr_max) for CG-Woodbury curved dual_fcg,
        sharing the unlensed ring-block factorization through a per-ell congruence where possible."""
        if self._ring_len_cache is not None:
            return self._ring_len_cache
        op, noise, fields = self.op, self.noise, self.fields
        ld = int(op.lmax_dat)
        C_len_dat = self._Clen_arr if self._Clen_arr is not None else self._C_arr[:ld + 1]
        op_d = _CurvedDatOp(op)

        Ninv_peak = noise.max_Ninv_spec(ld)
        snr_max = 1.0
        for i in FIELDS[fields]:
            nz = Ninv_peak[:, i, i] > 0
            if np.any(nz):
                snr_max = max(snr_max, float(np.max(C_len_dat[nz, i, i] * Ninv_peak[nz, i, i])))
        # Check whether lensed B is too high-S/N to share a C_unl^BB = 0 preconditioner
        snr_B_len = 0.0
        if "E" in fields and not np.any(self._C_arr[:ld + 1, 2, 2] > 0) and np.any(C_len_dat[:, 2, 2] > 0):
            nzB = Ninv_peak[:, 2, 2] > 0
            if np.any(nzB):
                snr_B_len = float(np.max(C_len_dat[nzB, 2, 2] * Ninv_peak[nzB, 2, 2]))

        M_unl = self._get_ring_unl()
        if self._Clen_arr is None and int(op.lmax_unl) == ld:
            M_ring_len = M_unl
        elif isinstance(M_unl, _DisjointCapPrecond):
            M_ring_len = M_unl
        elif isinstance(M_unl, (_RingBlockPrecond, _MultiAxisRingPrecond)) and snr_B_len <= 30.0:
            # reuse the unlensed ring-block factorization through the per-ell congruence (no extra memory or set-up)
            M_ring_len = _CongruenceRingPrecond(M_unl, op_d, noise, self._C_arr[:ld + 1], C_len_dat, fields)
        else:
            M_ring_len = _make_curved_ring_precond(op_d, noise, C_len_dat, fields)

        S_len = PerMode(op_d, C_len_dat, "dat", fields).sqrt()
        # Choose inner PCG tolerance so inner Woodbury error e^T A0 e <= 1e-6 * r^T (I + K K^T)^{-1} r
        tol_in = float(np.clip(1e-3 / np.sqrt(snr_max), 1e-11, 1e-3))
        self._ring_len_cache = (op_d, M_ring_len, S_len, tol_in, snr_max)
        return self._ring_len_cache

    def stack(self, t=None, e=None, b=None):
        """Stacked harmonic vector of the used fields from (T, E, B) (unused ones may be None)."""
        return np.stack([np.asarray((t, e, b)[i], complex) for i in FIELDS[self.fields]])

    def unstack(self, x):
        out = [None, None, None]
        for k, i in enumerate(FIELDS[self.fields]):
            out[i] = x[k]
        return tuple(out)

    def solve_zero(self, d):
        """Exact analytic solution (xwf, xbar) at phi = 0 (D(0) = I) for isotropic noise, with zero CG iterations."""
        if not self.noise.is_isotropic:
            raise ValueError("analytic solve_zero is only exact for isotropic noise; use solve(None, d) for pixel noise")
        xbar = self.F0(d)
        if np.issubdtype(self.op.ells("dat").dtype, np.integer):
            lu = int(self.op.lmax_unl)
            xbar_u = np.stack([_cut(x, lu) for x in xbar])
        else:
            xbar_u = xbar
        xwf = self.C(xbar_u)
        return xwf, xbar

    def _solve_pixel_dual(self, st, d, u0, tol, maxiter, method, t0):
        """Solve the pixel-space dual system (I + W P B D C D^T B^T P^T W) y = W d."""
        op, fields, noise = self.op, self.fields, self.noise
        go = self._zero_B
        is_zero = (st is None) or bool(st.get("is_zero", False))
        st_eff = None if is_zero else st
        curved = np.issubdtype(op.ells("dat").dtype, np.integer)
        use_curved_cgw = (
            method == "dual_fcg"
            and curved
            and not getattr(noise, "is_uniform", False)
            and self.prec_mode != "iso"
        )
        b = noise.apply_ninv_sqrt_pix(d)
        b_sig = (noise.pix_dot(b, b), len(b))

        # Fast phi = 0 path for curved dual_fcg: solve harmonic A_0(C_unl) directly with _RingBlockPrecond
        # or _MultiAxisRingPrecond (no lmax_unl > lmax_dat nullspace at phi = 0), then attach dual y!
        # For disjoint axisymmetric caps (_DisjointCapPrecond), stay in dual space and use Dual Block-Jacobi FCG!
        if is_zero and use_curved_cgw:
            M_ring = self._get_ring_unl()
            if not getattr(M_ring, "is_disjoint", False):
                S = self.S

                def A0_wh(u_v):
                    Dx = _apply_D(op, None, S(u_v), fields, grad_only_P=go)
                    return u_v + S(_apply_D(op, None, noise.apply_Ninv(Dx), fields, adjoint=True, grad_only_P=go))

                b_wh = S(_apply_D(op, None, noise.data_to_harm(d), fields, adjoint=True, grad_only_P=go))
                u0_wh = np.asarray(u0, complex) if (u0 is not None and np.asarray(u0).shape == b_wh.shape) else None
                maxit0 = max(maxiter, min(1000, 6 * maxiter))
                u_wh, it, res = _solve_harm_pcg_energy(op, A0_wh, M_ring, b_wh, u0=u0_wh, tol=tol, maxiter=maxit0)
                xwf = S(u_wh)
                Dx = _apply_D(op, None, xwf, fields, grad_only_P=go)
                sig = noise.signal_to_data(Dx)
                res_pix = tuple(di - si for di, si in zip(d, sig))
                y = noise.apply_ninv_sqrt_pix(res_pix)
                xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
                r_ninv_r = noise.pix_dot(y, y)
                u = _DualTagged(u_wh, dual_y=y, dual_b_sig=b_sig)
                info = dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=time.time() - t0, r_ninv_r=r_ninv_r)
                return xwf, xbar, u, info

        dc = None if use_curved_cgw else self._ensure_dual_cache()

        def A_dual(y):
            Wy = noise.apply_ninv_sqrt_pix(y)
            h = noise.adj_beam(Wy)
            Dt_h = _apply_D(op, st_eff, h, fields, adjoint=True, grad_only_P=go)
            D_C_Dt_h = _apply_D(op, st_eff, self.C(Dt_h), fields, grad_only_P=go)
            return tuple(yi + wi for yi, wi in zip(y, noise.apply_ninv_sqrt_pix(noise.signal_to_data(D_C_Dt_h))))

        # Extract dual warm start y0 (if available)
        y0 = None
        bnorm_cached = None
        if u0 is not None:
            dy = getattr(u0, "_dual_y", None)
            if dy is not None and len(dy) == len(b):
                y0 = tuple(np.asarray(a, dtype=np.float64) for a in dy)
                if getattr(u0, "_dual_b_sig", None) == b_sig:
                    bnorm_cached = getattr(u0, "_dual_fcg_bnorm", None)
            else:
                # Convert a whitened harmonic u0 to the corresponding pixel residual y0 = W (d - P B D S u0)
                Dx0 = _apply_D(op, st_eff, self.S(np.asarray(u0, complex)), fields, grad_only_P=go)
                sig0 = noise.signal_to_data(Dx0)
                y0 = noise.apply_ninv_sqrt_pix(tuple(di - si for di, si in zip(d, sig0)))

        # At phi = 0, A_dual(0) == A0_dual(C) has no lensing transforms: use single-level PCG with M_static_unl
        # (except disjoint-cap curved dual_fcg, which uses Dual Block-Jacobi FCG directly at phi = 0 too)
        fcg_bnorm = None
        if is_zero and not use_curved_cgw:
            M = dc["M_static_unl"]
            # For dual_fcg, each outer lensed step does up to 15 cheap inner PCG steps: allow as many at phi = 0; on
            # the flat sky these iterations are FFTs alone (20 times cheaper than lensed ones), for every method
            maxit0 = max(maxiter, min(1500, 15 * maxiter)) if (method == "dual_fcg" or not curved) else maxiter
            y, r, it, res = _solve_dual_pcg(A_dual, M, b, noise, y0=y0, tol=tol, maxiter=maxit0)
        elif method == "data":
            M = dc["M_static_len"]
            y, r, it, res = _solve_dual_pcg(A_dual, M, b, noise, y0=y0, tol=tol, maxiter=maxiter)
        elif method == "delens":
            M = _make_dual_woodbury_delens(op, noise, self._C_arr, st_eff, fields,
                                           M_low=dc["M_low_unl"], prec_epsilon=self.prec_epsilon, grad_only_P=go)
            y, r, it, res = _solve_dual_pcg(A_dual, M, b, noise, y0=y0, tol=tol, maxiter=maxiter)
            if res[-1] > tol and it < maxiter:
                # Breakdown (r.M r <= 0): the delensing Woodbury form is SPD only while the Jacobian-weighted remap
                # has norm <= 1, which very large deflections can violate; continue with the static preconditioner
                y, r, it2, res2 = _solve_dual_pcg(A_dual, dc["M_static_len"], b, noise, y0=y, tol=tol,
                                                  maxiter=maxiter - it)
                it, res = it + it2, res + res2
        elif method == "dual_fcg":
            if use_curved_cgw:
                # Unconditionally SPD CG-Woodbury inner preconditioner: M(r) = r - K * PCG(A0_wh(Clen), M_ring, K^T r)
                op_d, M_ring_len, S_len, tol_in, snr_max = self._get_ring_len()
                if getattr(M_ring_len, "is_disjoint", False):
                    # Disjoint axisymmetric caps: Dual Block-Jacobi CG-Woodbury (exact at phi=0 and lensed phi!=0)
                    ld_i = int(op.lmax_dat)
                    S_use = PerMode(op_d, self._C_arr[:ld_i + 1], "dat", fields).sqrt() if is_zero else S_len
                    cong_fn = None
                    if not is_zero and self._Clen_arr is not None:
                        C_u_d = self._C_arr[:ld_i + 1]
                        C_l_d = self._Clen_arr
                        cong_cache = {}

                        def cong_fn(M_c):
                            # build each patch's congruence wrapper once per solve, not at every FCG iteration
                            if id(M_c) not in cong_cache:
                                cong_cache[id(M_c)] = _CongruenceRingPrecond(M_c, op_d, noise, C_u_d, C_l_d, fields)
                            return cong_cache[id(M_c)]

                    def M_fcg(r_pix):
                        return M_ring_len.apply_dual_bj(r_pix, S_use, tol_in, maxiter_in=250, cong_fn=cong_fn)
                else:
                    def A0_wh_len(u_v):
                        return u_v + S_len(noise.apply_Ninv(S_len(u_v)))

                    is_multi = getattr(M_ring_len, "is_multi_axis", False)
                    maxiter_in = 250 if is_multi else (120 if snr_max > 1e9 else 60)

                    def M_fcg(r_pix):
                        Wr = noise.apply_ninv_sqrt_pix(r_pix)
                        kt_r = S_len(noise.adj_beam(Wr))
                        v, _, res_in = _solve_harm_pcg_energy(op_d, A0_wh_len, M_ring_len, kt_r, tol=tol_in,
                                                              maxiter=maxiter_in, both_norms=False)
                        if not res_in[-1] <= tol_in:
                            # Unconverged inner solve: r.M(r) = |r|^2 - c.v can lose positivity to cancellation at high
                            # C/N; rescaling v by (c.v)/(v.G v), G = I + K^T K, gives r.M(r) >= r.(I + K K^T)^-1 r for any v
                            vGv = _dot(op_d, v, A0_wh_len(v))
                            cv = _dot(op_d, kt_r, v)
                            v = v * (cv / vGv) if vGv > 0 else np.zeros_like(v)
                        Kv = noise.apply_ninv_sqrt_pix(noise.signal_to_data(S_len(v)))
                        return tuple(ri - ki for ri, ki in zip(r_pix, Kv))

                y, r, it, res, fcg_bnorm = _solve_dual_fcg(
                    A_dual, M_fcg, b, noise, y0=y0, tol=tol, maxiter=maxiter, m_trunc=8, bnorm_cached=bnorm_cached
                )
                if res[-1] > tol and it < maxiter:
                    # Breakdown or stagnation of the CG-Woodbury FCG: continue from the current iterate with the
                    # static dual Woodbury inner preconditioner (always SPD with dual_quad_norm)
                    dc = self._ensure_dual_cache()
                    A0_len, M_in_prec = dc["A0_dual_len"], dc["M_static_len"]

                    def M_fcg2(r_pix):
                        return _solve_dual_pcg(A0_len, M_in_prec, r_pix, noise, tol=0.1, maxiter=15)[0]

                    # (the cached |b|_M stays that of the primary preconditioner, which warm starts reuse)
                    y, r, it2, res2, _ = _solve_dual_fcg(A_dual, M_fcg2, b, noise, y0=y, tol=tol,
                                                         maxiter=maxiter - it, m_trunc=6)
                    it, res = it + it2, res + res2
            else:
                A0_len = dc["A0_dual_len"]
                M_in_prec = dc["M_static_len"]

                def M_fcg(r_pix):
                    return _solve_dual_pcg(A0_len, M_in_prec, r_pix, noise, tol=0.1, maxiter=15)[0]

                y, r, it, res, fcg_bnorm = _solve_dual_fcg(
                    A_dual, M_fcg, b, noise, y0=y0, tol=tol, maxiter=maxiter, m_trunc=6, bnorm_cached=bnorm_cached
                )
        else:
            raise ValueError("method must be 'whitened', 'data', 'delens' or 'dual_fcg'")

        if method in ("data", "delens") and not is_zero and not res[-1] <= tol:
            # The static and delensing preconditioners can stall at a lensed phi (sharp masks at high S/N) where the
            # flexible CG with inner unlensed solves converges: continue with it from the current iterate
            A0_len, M_in_prec = dc["A0_dual_len"], dc["M_static_len"]

            def M_fcg(r_pix):
                return _solve_dual_pcg(A0_len, M_in_prec, r_pix, noise, tol=0.1, maxiter=15)[0]

            y, r, it2, res2, _ = _solve_dual_fcg(A_dual, M_fcg, b, noise, y0=y, tol=tol, maxiter=maxiter, m_trunc=6)
            it, res = it + it2, res + res2

        xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
        u_wh = self.S(_apply_D(op, st_eff, xbar, fields, adjoint=True, grad_only_P=go))
        xwf = self.S(u_wh)
        # Exact dual variational identity: J_data = b.y - 0.5 y.A_dual y = 0.5*(|y|^2 + 2 y.r + |u|^2)
        # = 0.5*d^T Cov^-1 d - 0.5*e_y^T A_dual e_y (error O(tol^2 J), avoiding the +0.5*|r|^2 = O(SNR_max tol^2 J)
        # blowup of |y + r|^2 at high C/N!)
        r_ninv_r = noise.pix_dot(y, tuple(yi + 2.0 * ri for yi, ri in zip(y, r)))
        u = _DualTagged(u_wh, dual_y=y, dual_fcg_bnorm=fcg_bnorm, dual_b_sig=b_sig)
        info = dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=time.time() - t0, r_ninv_r=r_ninv_r)
        return xwf, xbar, u, info

    def solve(self, st, d, u0=None, tol=1e-6, maxiter=100, method=None):
        """X_WF (unl space), Xbar (dat space), u and info for data d at deflection state st (pass st=None for
        phi = 0, skipping the lensing transforms).

        tol: relative preconditioned residual (|M r| / |M b| for isotropic noise, and for pixel-noise whitened
        with polarization alone unless the preconditioner is a ring-block one, where the relative error of Xbar is
        up to about 50 tol;
        M-energy residual sqrt(<r, M r> / <b, M b>) for all pixel dual solvers; for the other pixel-noise whitened
        solves the largest of the two and of 0.2 |r| / |u|, an upper estimate of the error of Xbar); u0: starting
        guess (u of a
        previous solution with a compatible method); method: "whitened", "data", "delens", or (pixel noise)
        "dual_fcg".  For pixel noise, info also carries r_ninv_r = r_pix^T N_pix^-1 r_pix; at phi = 0 "dual_fcg"
        (and every dual method on the flat sky) runs single-level PCG (no lensing transforms) with up to min(1500,
        15 maxiter) iterations (min(1000, 6 maxiter) with the ring-block preconditioners of the sphere); "data" and "delens"
        that do not reach tol at a lensed phi continue as "dual_fcg" for up to maxiter more iterations."""
        op, fields, noise = self.op, self.fields, self.noise
        t0 = time.time()
        if method is None:
            method = "data" if (noise.is_isotropic and self.P is not None) else "whitened"
        if not noise.is_isotropic and method in ("data", "delens", "dual_fcg"):
            return self._solve_pixel_dual(st, d, u0, tol, maxiter, method, t0)
        if noise.is_isotropic and method == "dual_fcg":
            raise ValueError("method='dual_fcg' is only for pixel noise; isotropic noise uses 'whitened', 'data' or 'delens'")
        if method in ("data", "delens"):
            C, N, mask = self.C, self.N, self._mask
            if method == "data":
                if self.P is None:
                    raise ValueError("method='data' needs Clen")
                M = self.P
            else:
                J = op.jacobian(st)
                Q = self.Q_unl
                eps_p = self.prec_epsilon
                sp = getattr(op, "single_prec_ok", False) and tol >= 1e-6

                def M(r):
                    rm = r * mask
                    y = _apply_D(op, st, rm, fields, adjoint=True, weight=J, epsilon=eps_p, single_prec=sp)
                    return _apply_D(op, st, Q(y), fields, weight=J, epsilon=eps_p, single_prec=sp) * mask

            def A(x):
                return _apply_D(op, st, C(_apply_D(op, st, x, fields, adjoint=True)), fields) * mask + N(x)

            b = d * mask
        elif method == "whitened":
            S, M = self.S, self.M
            go = self._zero_B

            def A(u):
                Dx = _apply_D(op, st, S(u), fields, grad_only_P=go)
                return u + S(_apply_D(op, st, noise.apply_Ninv(Dx), fields, adjoint=True, grad_only_P=go))

            b = S(_apply_D(op, st, noise.data_to_harm(d), fields, adjoint=True, grad_only_P=go))
        else:
            raise ValueError("method must be 'data', 'delens', 'whitened' or 'dual_fcg'")
        # Pixel noise: at high C/N, |M r| / |M b| alone can be small while xbar is wrong at the 10% level, so with
        # temperature (C/N of 1e6 and more) and with the ring-block preconditioners stop on the energy norm and the
        # xbar estimate as well.  Polarization alone with the other preconditioners (two-level, iso, multigrid)
        # keeps the plain criterion: the error of xbar is then at most about 50 tol, and the stricter one triples
        # the iterations
        use_energy = method == "whitened" and not noise.is_isotropic and (
            "T" in fields
            or isinstance(M, (_RingBlockPrecond, _MultiAxisRingPrecond, _DisjointCapPrecond, _CongruenceRingPrecond)))
        if use_energy:
            u, it, res = _solve_harm_pcg_energy(op, A, M, b, u0=u0, tol=tol, maxiter=maxiter)
        else:
            Mb = M(b)
            bnorm = np.sqrt(_dot(op, Mb, Mb))
            if u0 is None:
                u = np.zeros_like(b)
                r = b.copy()
                z = Mb
            else:
                u = np.array(u0, complex) * (self._mask if method in ("data", "delens") else 1.0)
                r = b - A(u)
                z = M(r)
            res = [np.sqrt(_dot(op, z, z)) / bnorm if bnorm > 0 else 0.0]
            it = 0
            if res[-1] > tol:
                p = z.copy()
                rz = _dot(op, r, z)
                for it in range(1, maxiter + 1):
                    Ap = A(p)
                    pAp = _dot(op, p, Ap)
                    if pAp <= 0:
                        break
                    alpha = rz / pAp
                    u += alpha * p
                    r -= alpha * Ap
                    z = M(r)
                    res.append(np.sqrt(_dot(op, z, z)) / bnorm)
                    if res[-1] < tol:
                        break
                    rz_new = _dot(op, r, z)
                    p = z + (rz_new / rz) * p
                    rz = rz_new
        r_ninv_r = None
        if method in ("data", "delens"):
            xbar = u
            xwf = self.C(_apply_D(op, st, xbar, fields, adjoint=True))
        else:
            xwf = self.S(u)
            Dx = _apply_D(op, st, xwf, fields, grad_only_P=self._zero_B)
            xbar, r_ninv_r = noise.residual_xbar(d, Dx)
        info = dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=time.time() - t0)
        if r_ninv_r is not None:
            info["r_ninv_r"] = r_ninv_r
        if noise.is_isotropic:
            # 1/2 d.xbar is first order in the CG error; with this term it is the variational value of the quadratic
            # form (b.u - u.A u / 2 at the iterate), second order in the error: a warm start that already meets tol
            # would otherwise leave J unchanged along a line search
            info["j_corr"] = (0.5 if method in ("data", "delens") else -0.5) * _dot(op, u, r)
        return xwf, xbar, u, info
