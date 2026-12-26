"""
Wiener filter of lensed CMB data at fixed lensing potential.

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
import contextlib
import ctypes
import hashlib
import os
import threading
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.linalg
import ducc0

from ..flatsky.maps import _interp
from ..maps import GLGrid, packed_index
from ..wigner import gl_nodes, gl_unit
from .operators import _alm_l, _cut, _pixel_angles

FIELDS = {"T": (0,), "EB": (1, 2), "TEB": (0, 1, 2)}


class _DualTagged(np.ndarray):
    """Harmonic whitened vector u carrying the pixel-space dual solution y (and perturbation FGMRES iterate
    _pert_eta) for zero-overhead warm starts."""

    def __new__(cls, u, dual_y=None, dual_fcg_bnorm=None, dual_b_sig=None, pert_eta=None):
        out = np.asarray(u).view(cls)
        out._dual_y = dual_y
        out._dual_fcg_bnorm = dual_fcg_bnorm
        out._dual_b_sig = dual_b_sig
        out._pert_eta = pert_eta
        return out

    def __array_finalize__(self, obj):
        self._dual_y = getattr(obj, "_dual_y", None)
        self._dual_fcg_bnorm = getattr(obj, "_dual_fcg_bnorm", None)
        self._dual_b_sig = getattr(obj, "_dual_b_sig", None)
        self._pert_eta = getattr(obj, "_pert_eta", None)


def compact_warm_start(u):
    """Copy of a solve() result u for storage as a later warm start, with any pixel-space dual solution y in single
    precision (it is only a starting point, the residual being recomputed; this halves the memory of the
    per-simulation warm starts kept by Monte Carlo mean fields, at the cost of a few extra iterations below ~1e-7)."""
    dy = getattr(u, "_dual_y", None)
    if dy is None:
        return u
    return _DualTagged(np.asarray(u), dual_y=tuple(np.asarray(a, dtype=np.float32) for a in dy),
                       dual_fcg_bnorm=u._dual_fcg_bnorm, dual_b_sig=u._dual_b_sig,
                       pert_eta=getattr(u, "_pert_eta", None))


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
            self.table, self.idx = np.ascontiguousarray(Mt, dtype=np.float64), ell
            self._curved_lmax = int(lmax) if len(ell) == (int(lmax) + 1) * (int(lmax) + 2) // 2 else None
        else:
            band = op.band_dat if space == "dat" else op.band_unl
            Mt = np.zeros(ell.shape + (nf, nf))
            for i in range(nf):
                for j in range(nf):
                    a = M[:int(np.floor(lmax)) + 1, i, j]
                    Mt[..., i, j] = np.where(band, _interp(a, ell), 0)
            self.table, self.idx = Mt.reshape(-1, nf, nf), np.arange(ell.size).reshape(ell.shape)
            self._curved_lmax = None
            self._band = op.B_dat if space == "dat" else op.B_unl
        self.nf = nf

    _band = None                         # flat sky: the modes to which the map is restricted (flatband.Band)

    def _new(self, table):
        out = object.__new__(PerMode)
        out.table = np.ascontiguousarray(table, dtype=np.float64)
        out.idx, out.nf = self.idx, self.nf
        out._curved_lmax, out._band = self._curved_lmax, self._band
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
        # Zero-RAM C fast path for curved-sky packed alm (reads small (lmax+1, nf, nf) table from L1 cache,
        # avoiding O(lmax^2) per-instance float64 cache arrays).
        lmax = getattr(self, "_curved_lmax", None)
        if lmax is not None and x.ndim == 2 and x.shape[0] == self.nf and x.shape[1] == len(self.idx):
            from . import _clib as _hodlr_clib
            dll = _hodlr_clib.lib()
            if dll is not None:
                tab = np.ascontiguousarray(self.table, dtype=np.float64)
                x_c = np.ascontiguousarray(x, dtype=np.complex128)
                out = np.empty_like(x_c)
                p_f64 = ctypes.POINTER(ctypes.c_double)
                dll.apply_permode_curved(
                    int(lmax), int(self.nf),
                    tab.ctypes.data_as(p_f64),
                    x_c.view(np.float64).ctypes.data_as(p_f64),
                    out.view(np.float64).ctypes.data_as(p_f64),
                )
                return out
        if self._band is not None and np.ndim(x) == 3:
            return self._band.permode([e[:3] for e in self._entries()], x, self.nf)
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
    out = [out[i] for i in FIELDS[fields]]
    both = out[-1].base
    if fields == "EB" and both is not None and both is out[0].base and both.shape == (2,) + out[0].shape:
        return both                                                             # (the flat operator makes E and B as one array)
    return out[0][None] if len(out) == 1 else np.stack(out)


def _dot(op, a, b):
    band = getattr(op, "B_unl", None)                 # (flat sky: the vectors of the solvers are zero outside the wider band)
    if band is not None:
        return (band if op.lmax_unl >= op.lmax_dat else op.B_dat).dot(a, b) / op.box ** 2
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


class _MaskShape:
    """The weights of a HEALPix noise model at nside 256, for finding the shape of the mask."""

    def __init__(self, noise, nside=256):
        from .curvedtiles import _rebin
        hb = ducc0.healpix.Healpix_Base(nside, "RING")
        self.nside, self.npix, self.geom = nside, hb.npix(), hb.sht_info()
        self.wpix = np.full(self.npix, 4 * np.pi / self.npix)
        self.lmax_dat, self.nthreads = noise.lmax_dat, noise.nthreads
        self.ninv_T = None if noise.ninv_T is None else _rebin(noise.ninv_T, noise.nside, nside)
        self.ninv_P = None
        if noise.ninv_P is not None:
            w = _rebin(0.5 * (noise.ninv_P[0] + noise.ninv_P[2]), noise.nside, nside)
            self.ninv_P = (w, None, w)


def _mask_shape(noise):
    """noise itself, or its weights on a coarser grid: the shape of the mask does not need small pixels, for which the
    searches below would take tens of GB."""
    if noise.nside is None or noise.nside <= 256 or noise.nside & (noise.nside - 1):
        return noise
    if "_mask_shape_cache" not in noise.__dict__:
        noise._mask_shape_cache = _MaskShape(noise)
    return noise._mask_shape_cache


def _find_mask_axis(noise):
    """Find best symmetry axis (Euler angles (psi, theta, phi) for ducc0.sht.rotate_alm and unit vector)
    for a curved-sky pixel inverse-noise map.  Returns None if the native z-axis is already best.  Cached on the
    noise object (it allocates several (npix, 3) arrays, ~GB at nside 2048, and is needed by each preconditioner)."""
    if "_mask_axis_cache" in noise.__dict__:
        return noise._mask_axis_cache
    noise._mask_axis_cache = _find_mask_axis_uncached(_mask_shape(noise))
    return noise._mask_axis_cache


def _find_mask_axis_uncached(noise):
    th_p, ph_p = _pixel_angles(noise.geom)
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
        cache[max_axes] = _detect_mask_axes_uncached(_mask_shape(noise), max_axes=max_axes)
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
    th_p, ph_p = (x[sel] for x in _pixel_angles(noise.geom))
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
    th_p, ph_p = _pixel_angles(noise.geom)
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


def _detect_disjoint_caps(noise, coaxial=False):
    """Detect if a HEALPix mask consists of 2..6 disconnected observed patches that are each approximately
    axisymmetric about their own binary-mask centroid (e.g. separate survey caps).  Returns a list of
    (component_bool_mask, centroid_axis) or None; None also if they share an axis to about 10 degrees, unless coaxial.
    Cached on `noise`."""
    cache = noise.__dict__.setdefault("_disjoint_caps_cache", {})
    if coaxial not in cache:
        shape = _mask_shape(noise)
        res = _detect_disjoint_caps_uncached(shape, coaxial)
        if res is not None and shape is not noise:
            res = _detect_disjoint_caps_uncached(noise, coaxial)
        cache[coaxial] = res
    return cache[coaxial]


def _detect_disjoint_caps_uncached(noise, coaxial=False):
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
    # a single ring-block axis already handles those.
    # (_make_curved_ring_precond comes back for them where that axis is not close enough for the band)
    cents = [c for _, c in out]
    if coaxial:
        return out
    if all(abs(float(a @ b)) > np.cos(np.radians(10.0)) for k, a in enumerate(cents) for b in cents[k + 1:]):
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
    xg, wg = gl_unit(n_gl)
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
    via stable upward 3-term recurrence, rescaled where sin(theta)^m underflows.  Returns shape
    (lmax + 1 - m0, nring, len(mvals))."""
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
    log_scale = log_c[mvals][None, :] + mv * log_s            # the recurrence is for P / exp(log_scale)
    log_scale = np.where(log_scale > -500, 0, log_scale)
    p_mm = sgn * pref * np.exp(log_c[mvals][None, :] + mv * log_s - log_scale)
    scaled = np.any(log_scale < 0)
    big = 200 * np.log(10)

    p_prev2 = np.zeros((nring, nm), dtype=np.float64)
    p_prev1 = np.zeros((nring, nm), dtype=np.float64)
    for l in range(m0, lmax + 1):
        act = mvals <= l
        is_mm = (mvals == l)
        if np.any(is_mm):
            out[l - m0, :, is_mm] = (p_mm * np.exp(log_scale))[:, is_mm].T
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
            out[l - m0, :, step] = (cur * np.exp(log_scale[:, step]) if scaled else cur).T
            p_prev2[:, step] = p_prev1[:, step]
            p_prev1[:, step] = cur
            if scaled:
                grown = (log_scale < 0) & (np.abs(p_prev1) > 1e200)
                p_prev1[grown] *= 1e-200
                p_prev2[grown] *= 1e-200
                log_scale[grown] += big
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


_OPENBLAS_HANDLES = None


def _get_openblas_handles():
    global _OPENBLAS_HANDLES
    if _OPENBLAS_HANDLES is not None:
        return _OPENBLAS_HANDLES
    handles = []
    try:
        with open("/proc/self/maps") as f:
            paths = []
            for line in f:
                if "openblas" in line and ".so" in line:
                    p = line.strip().split()[-1]
                    if p not in paths:
                        paths.append(p)
        for p in paths:
            lib = ctypes.CDLL(p)
            for get_n, set_n in (
                ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
                ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
                ("openblas_get_num_threads", "openblas_set_num_threads"),
            ):
                if hasattr(lib, get_n) and hasattr(lib, set_n):
                    handles.append((getattr(lib, get_n), getattr(lib, set_n)))
                    break
    except Exception:
        pass
    _OPENBLAS_HANDLES = handles
    return handles


def _hole_nest_keys(nside, hole_pix):
    """NEST indices of RING pixels `hole_pix` at nside, for grouping hole pixels into hierarchical super-pixels, and
    the NEST base pixel area.  NEST ordering needs a power-of-two nside, so for other nside the pixel centres are
    assigned to the NEST pixels of the next power of two."""
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    if nside & (nside - 1) == 0:
        return hb.ring2nest(hole_pix), 4.0 * np.pi / (12.0 * nside * nside)
    nside_h = 1 << int(np.ceil(np.log2(nside)))
    nest = ducc0.healpix.Healpix_Base(nside_h, "NEST").ang2pix(hb.pix2ang(hole_pix))
    return nest, 4.0 * np.pi / (12.0 * nside_h * nside_h)


_RING_POOLS = {}
_BLAS_GUARD_LOCK = threading.Lock()
_BLAS_GUARD_STATE = {"depth": 0, "prev": []}


def _reset_after_fork():
    # worker threads do not survive fork: a child process builds its own pools and starts with a fresh guard
    global _BLAS_GUARD_LOCK
    _RING_POOLS.clear()
    _BLAS_GUARD_LOCK = threading.Lock()
    _BLAS_GUARD_STATE.update(depth=0, prev=[])


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _get_ring_pool(nt, use="solver"):
    """A pool of nt threads; tasks must not wait for tasks of the same pool (`use`: the name of the pool)."""
    with _BLAS_GUARD_LOCK:
        return _get_ring_pool_locked(nt, use)


def _get_ring_pool_locked(nt, use):
    pool = _RING_POOLS.get((nt, use))
    if pool is None:
        import atexit
        pool = ThreadPoolExecutor(max_workers=nt)
        _RING_POOLS[nt, use] = pool
        atexit.register(pool.shutdown, False)
    return pool


@contextlib.contextmanager
def _blas_single_thread():
    """Temporarily set OpenBLAS to 1 thread to prevent spin-wait contention during batched small-matrix work
    and outer ThreadPoolExecutor parallelism across m."""
    # Prefer direct cached OpenBLAS C handles (microsecond overhead vs threadpoolctl scanning loaded libs every call)
    handles = _get_openblas_handles()
    if handles:
        # the thread count is process-global: only the outermost of overlapping (possibly concurrent) uses saves
        # and restores it, so interleaved exits cannot leave OpenBLAS stuck at one thread
        with _BLAS_GUARD_LOCK:
            if _BLAS_GUARD_STATE["depth"] == 0:
                _BLAS_GUARD_STATE["prev"] = [g() for g, _ in handles]
                for _, s in handles:
                    s(1)
            _BLAS_GUARD_STATE["depth"] += 1
        try:
            yield
        finally:
            with _BLAS_GUARD_LOCK:
                _BLAS_GUARD_STATE["depth"] -= 1
                if _BLAS_GUARD_STATE["depth"] == 0:
                    for (_, s), n in zip(handles, _BLAS_GUARD_STATE["prev"]):
                        s(n)
        return
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        threadpool_limits = None
    if threadpool_limits is not None:
        with _BLAS_GUARD_LOCK:
            if _BLAS_GUARD_STATE["depth"] == 0:
                _BLAS_GUARD_STATE["ctx"] = threadpool_limits(limits=1, user_api="blas")
            _BLAS_GUARD_STATE["depth"] += 1
        try:
            yield
        finally:
            with _BLAS_GUARD_LOCK:
                _BLAS_GUARD_STATE["depth"] -= 1
                if _BLAS_GUARD_STATE["depth"] == 0:
                    _BLAS_GUARD_STATE.pop("ctx").restore_original_limits()
        return
    yield


def _hodlr_factor(F_list, snr_vec, n0=160, r_max=28, sigma_tol=1e-7, oversample=6, n_power=1, rng=None):
    """SPD hierarchical (HODLR) approximation of A = I + sum_c F_c F_c^T, built to be an approximate upper bound.

    For leaf blocks (N <= n0), stores exact lower-triangular L^{-1} directly (contiguous float64) so application is
    a single BLAS dgemm.  For internal splits, compresses K_12 = L_1^{-1} A_12 L_2^{-T} by randomized SVD with
    n_power subspace iterations and scales the dropped orthogonal complement by alpha = 1 + 1.2 sigma_drop, so
    that M_hodlr >= A and ||K_12||_2 < 1 hold approximately (sigma_drop comes from the randomized range and can be
    underestimated; the result is SPD in any case)."""
    if rng is None:
        rng = np.random.default_rng(1234)
    N = F_list[0].shape[0]
    if N <= n0:
        A = np.eye(N, dtype=np.float64)
        for F in F_list:
            A = scipy.linalg.blas.dsyrk(1.0, F, beta=1.0, c=A, lower=1, overwrite_c=True)
        L = scipy.linalg.cholesky(A, lower=True, overwrite_a=True, check_finite=False)
        L_inv = scipy.linalg.solve_triangular(L, np.eye(N, dtype=np.float64), lower=True, check_finite=False)
        return ("leaf", np.ascontiguousarray(L_inv, dtype=np.float64))

    mid = N // 2
    F1 = [F[:mid] for F in F_list]
    F2 = [F[mid:] for F in F_list]
    f1 = _hodlr_factor(F1, snr_vec[:mid], n0=n0, r_max=r_max, sigma_tol=sigma_tol,
                       oversample=oversample, n_power=n_power, rng=rng)
    f2 = _hodlr_factor(F2, snr_vec[mid:], n0=n0, r_max=r_max, sigma_tol=sigma_tol,
                       oversample=oversample, n_power=n_power, rng=rng)

    loc_snr = float(np.max(snr_vec)) if len(snr_vec) else 0.0
    stol_use = sigma_tol if loc_snr > 1e3 else (min(1e-5, max(sigma_tol, 1e-6)) if loc_snr > 1e2 else max(sigma_tol, 1e-4))
    rmax_use = r_max if loc_snr > 1e2 else max(18, r_max // 2)

    def apply_K12(X):
        Z = _hodlr_apply_LTinv(f2, X)
        acc = F1[0] @ (F2[0].T @ Z)
        for a, b in zip(F1[1:], F2[1:]):
            acc += a @ (b.T @ Z)
        return _hodlr_apply_Linv(f1, acc)

    def apply_K12T(X):
        Z = _hodlr_apply_LTinv(f1, X)
        acc = F2[0] @ (F1[0].T @ Z)
        for a, b in zip(F1[1:], F2[1:]):
            acc += b @ (a.T @ Z)
        return _hodlr_apply_Linv(f2, acc)

    q = min(rmax_use + oversample, mid, N - mid)
    Om = rng.standard_normal((N - mid, q))
    Q, _ = np.linalg.qr(apply_K12(Om), mode="reduced")
    for _ in range(n_power):
        Qz, _ = np.linalg.qr(apply_K12T(Q), mode="reduced")
        Q, _ = np.linalg.qr(apply_K12(Qz), mode="reduced")
    B = apply_K12T(Q).T
    Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    s = np.minimum(s, 1.0 - 1e-12)
    keep = min(rmax_use, int(np.sum(s > stol_use)))
    s_drop = float(s[keep]) if keep < len(s) else 0.0
    alpha = 1.0 + min(max(1.2 * s_drop, 0.0), 0.5)
    sqrt_a = float(np.sqrt(alpha))
    U_r = np.ascontiguousarray(U[:, :keep])
    V_r = np.ascontiguousarray(Vt[:keep, :].T)
    s_r = np.ascontiguousarray(s[:keep])
    c_r = np.sqrt(np.maximum(1.0 - s_r * s_r, 1e-24))
    return ("node", mid, f1, f2, U_r, V_r, s_r, c_r, sqrt_a)


def _hodlr_apply_Linv(fac, X):
    """Apply L_h^{-1} to 2D matrix X (N, K) where M_hodlr = L_h L_h^T >= A."""
    if fac[0] == "leaf":
        return fac[1] @ X
    _, mid, f1, f2, U, V, s, c, sqrt_a = fac
    inv_sa = 1.0 / sqrt_a
    x1 = _hodlr_apply_Linv(f1, X[:mid])
    x2 = _hodlr_apply_Linv(f2, X[mid:])
    if len(s) > 0:
        ux1 = U.T @ x1
        y1 = inv_sa * x1 + U @ ((1.0 - inv_sa) * ux1)
        vx2 = V.T @ x2
        vrhs2 = vx2 - s[:, None] * ux1
        y2 = inv_sa * x2 + V @ (vrhs2 / c[:, None] - inv_sa * vx2)
    else:
        y1 = inv_sa * x1
        y2 = inv_sa * x2
    return np.vstack([y1, y2])


def _hodlr_apply_LTinv(fac, X):
    """Apply L_h^{-T} to 2D matrix X (N, K)."""
    if fac[0] == "leaf":
        return fac[1].T @ X
    _, mid, f1, f2, U, V, s, c, sqrt_a = fac
    inv_sa = 1.0 / sqrt_a
    y1 = X[:mid]
    y2 = X[mid:]
    if len(s) > 0:
        vy2 = V.T @ y2
        vz2 = vy2 / c[:, None]
        z2 = inv_sa * y2 + V @ (vz2 - inv_sa * vy2)
        uy1 = U.T @ y1
        z1 = inv_sa * y1 + U @ ((uy1 - s[:, None] * vz2) - inv_sa * uy1)
    else:
        z1 = inv_sa * y1
        z2 = inv_sa * y2
    x1 = _hodlr_apply_LTinv(f1, z1)
    x2 = _hodlr_apply_LTinv(f2, z2)
    return np.vstack([x1, x2])


def _hodlr_solve(fac, X):
    """Apply M_hodlr^{-1} = L_h^{-T} L_h^{-1} to 2D matrix X (N, K)."""
    return _hodlr_apply_LTinv(fac, _hodlr_apply_Linv(fac, X))


def _hodlr_skeleton(cf, ns_sym):
    """Lightweight structural skeleton of a HODLR entry (preserving cf[0]=='node'/'leaf' for tests)
    once arrays have been packed into the contiguous C forest."""
    if cf is None:
        return None
    if ns_sym:
        fe, fo = cf
        return ((fe[0],) if fe is not None else None, (fo[0],) if fo is not None else None)
    return (cf[0],)


_TRIL_IDX_CACHE = {}


def _tril_idx(n):
    res = _TRIL_IDX_CACHE.get(n)
    if res is None:
        res = np.tril_indices(n)
        _TRIL_IDX_CACHE[n] = res
    return res


def _pack_hodlr_forest(chols, ns_sym, m_dims, m_starts):
    """Pack a per-m list of HODLR trees into contiguous flat arrays (lower-triangular packed L_inv,
    transposed U^T/V^T) for the OpenMP C solver _hodlr.c (halving leaf memory and eliminating Python GIL)."""
    node_type, node_n, node_mid, node_left, node_right, node_rank = [], [], [], [], [], []
    leaf_off, u_off, v_off, sc_off, node_inv_sa = [], [], [], [], []
    leaf_list, uv_list, sc_list = [], [], []
    lf_cur = uv_cur = sc_cur = 0
    max_n = max_r = 0

    def add_tree(fac):
        nonlocal lf_cur, uv_cur, sc_cur, max_n, max_r
        idx = len(node_type)
        if fac[0] == "leaf":
            L = fac[1]
            n = L.shape[0]
            max_n = max(max_n, n)
            ii, jj = _tril_idx(n)
            p64 = np.ascontiguousarray(L[ii, jj], dtype=np.float64)
            node_type.append(0)
            node_n.append(n)
            node_mid.append(0)
            node_left.append(-1)
            node_right.append(-1)
            node_rank.append(0)
            leaf_off.append(lf_cur)
            u_off.append(0)
            v_off.append(0)
            sc_off.append(0)
            node_inv_sa.append(1.0)
            leaf_list.append(p64)
            lf_cur += len(p64)
            return idx
        _, mid, f1, f2, U, V, s, c, sqrt_a = fac
        n = U.shape[0] + V.shape[0]
        r = len(s)
        max_n = max(max_n, n)
        max_r = max(max_r, r)
        node_type.append(1)
        node_n.append(n)
        node_mid.append(mid)
        node_left.append(-1)
        node_right.append(-1)
        node_rank.append(r)
        leaf_off.append(0)
        Ut = np.ascontiguousarray(U.T, dtype=np.float64).ravel()
        Vt = np.ascontiguousarray(V.T, dtype=np.float64).ravel()
        u_off.append(uv_cur)
        uv_list.append(Ut)
        uv_cur += Ut.size
        v_off.append(uv_cur)
        uv_list.append(Vt)
        uv_cur += Vt.size
        sc_off.append(sc_cur)
        sc_list.append(np.ascontiguousarray(np.concatenate([s, c]), dtype=np.float64))
        sc_cur += 2 * r
        node_inv_sa.append(1.0 / float(sqrt_a))
        node_left[idx] = add_tree(f1)
        node_right[idx] = add_tree(f2)
        return idx

    task_root, task_s0, task_stride, task_m0 = [], [], [], []
    for m, cf in enumerate(chols):
        if cf is None:                                        # nothing to do, e.g. for orders that do not reach the observed rings
            continue
        l_start, nl = m_dims[m]
        if nl <= 0:
            continue
        s0 = m_starts[m] + (l_start - m)
        if ns_sym:
            fe, fo = cf
            if fe is not None:
                task_root.append(add_tree(fe))
                task_s0.append(s0)
                task_stride.append(2)
                task_m0.append(1 if m == 0 else 0)
            if fo is not None:
                task_root.append(add_tree(fo))
                task_s0.append(s0 + 1)
                task_stride.append(2)
                task_m0.append(1 if m == 0 else 0)
        else:
            task_root.append(add_tree(cf))
            task_s0.append(s0)
            task_stride.append(1)
            task_m0.append(1 if m == 0 else 0)

    leaf_f64 = np.concatenate(leaf_list) if leaf_list else np.zeros(1, dtype=np.float64)
    uv_f64 = np.concatenate(uv_list) if uv_list else np.zeros(1, dtype=np.float64)
    sc_f64 = np.concatenate(sc_list) if sc_list else np.zeros(1, dtype=np.float64)
    covers_all = all((cf is not None) or (m_dims[m][1] <= 0) for m, cf in enumerate(chols))
    forest = dict(
        n_tasks=len(task_root),
        max_n=max(max_n, 1),
        max_r=max_r,
        covers_all_ge2=covers_all,
        task_root=np.ascontiguousarray(task_root, dtype=np.int32),
        task_s0=np.ascontiguousarray(task_s0, dtype=np.int32),
        task_stride=np.ascontiguousarray(task_stride, dtype=np.int32),
        task_m0=np.ascontiguousarray(task_m0, dtype=np.int32),
        node_type=np.ascontiguousarray(node_type, dtype=np.int32),
        node_n=np.ascontiguousarray(node_n, dtype=np.int32),
        node_mid=np.ascontiguousarray(node_mid, dtype=np.int32),
        node_left=np.ascontiguousarray(node_left, dtype=np.int32),
        node_right=np.ascontiguousarray(node_right, dtype=np.int32),
        node_rank=np.ascontiguousarray(node_rank, dtype=np.int32),
        leaf_off=np.ascontiguousarray(leaf_off, dtype=np.int64),
        u_off=np.ascontiguousarray(u_off, dtype=np.int64),
        v_off=np.ascontiguousarray(v_off, dtype=np.int64),
        sc_off=np.ascontiguousarray(sc_off, dtype=np.int64),
        node_inv_sa=np.ascontiguousarray(node_inv_sa, dtype=np.float64),
        leaf_f64=leaf_f64,
        uv_f64=uv_f64,
        sc_f64=sc_f64,
        nbytes=leaf_f64.nbytes + uv_f64.nbytes + sc_f64.nbytes,
    )
    return forest


def _call_hodlr_forest(dll, forest, X_in, nthreads, l_f=None):
    """Apply packed HODLR forest to complex128 array X_in of shape (K, nalm) via OpenMP C kernel."""
    K, nalm = X_in.shape
    X_c = np.ascontiguousarray(X_in, dtype=np.complex128)
    if forest["n_tasks"] == 0:
        return X_c.copy()
    if l_f is not None and forest.get("covers_all_ge2", False):
        X_out = np.empty_like(X_c)
        # Copy the untouched l < 2 modes (m=0: l=0,1 at 0,1; m=1: l=1 at l_f+1)
        if nalm > 0:
            X_out[:, 0] = X_c[:, 0]
        if nalm > 1:
            X_out[:, 1] = X_c[:, 1]
        if l_f >= 1 and l_f + 1 < nalm:
            X_out[:, l_f + 1] = X_c[:, l_f + 1]
    else:
        X_out = X_c.copy()
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_i64 = ctypes.POINTER(ctypes.c_int64)
    p_f64 = ctypes.POINTER(ctypes.c_double)
    rc = dll.hodlr_solve_forest(
        int(forest["n_tasks"]), int(K), int(nalm), int(forest["max_n"]), int(forest["max_r"]), int(nthreads),
        forest["task_root"].ctypes.data_as(p_i32),
        forest["task_s0"].ctypes.data_as(p_i32),
        forest["task_stride"].ctypes.data_as(p_i32),
        forest["task_m0"].ctypes.data_as(p_i32),
        forest["node_type"].ctypes.data_as(p_i32),
        forest["node_n"].ctypes.data_as(p_i32),
        forest["node_mid"].ctypes.data_as(p_i32),
        forest["node_left"].ctypes.data_as(p_i32),
        forest["node_right"].ctypes.data_as(p_i32),
        forest["node_rank"].ctypes.data_as(p_i32),
        forest["leaf_off"].ctypes.data_as(p_i64),
        forest["u_off"].ctypes.data_as(p_i64),
        forest["v_off"].ctypes.data_as(p_i64),
        forest["sc_off"].ctypes.data_as(p_i64),
        forest["node_inv_sa"].ctypes.data_as(p_f64),
        forest["leaf_f64"].ctypes.data_as(p_f64),
        forest["uv_f64"].ctypes.data_as(p_f64),
        forest["sc_f64"].ctypes.data_as(p_f64),
        X_c.view(np.float64).ctypes.data_as(p_f64),
        X_out.view(np.float64).ctypes.data_as(p_f64),
    )
    if rc != 0:
        raise MemoryError("hodlr_solve_forest failed to allocate thread scratch buffers")
    return X_out


def _call_apply_2x2(dll, a00, a01, a10, a11, x0, x1, nthreads):
    """Apply per-mode 2x2 real transform to complex128 (K, nalm) or (nalm,) pair (x0, x1) -> (y0, y1)."""
    x0_c = np.ascontiguousarray(x0, dtype=np.complex128)
    x1_c = np.ascontiguousarray(x1, dtype=np.complex128)
    if x0_c.ndim not in (1, 2) or x1_c.shape != x0_c.shape:
        raise ValueError(f"Expected matching 1D or 2D arrays for x0, x1; got {x0_c.shape} and {x1_c.shape}")
    K, nalm = (1, x0_c.shape[0]) if x0_c.ndim == 1 else x0_c.shape
    c00 = np.ascontiguousarray(a00, dtype=np.float64)
    c01 = np.ascontiguousarray(a01, dtype=np.float64)
    c10 = np.ascontiguousarray(a10, dtype=np.float64)
    c11 = np.ascontiguousarray(a11, dtype=np.float64)
    if any(c.ndim != 1 or c.shape[0] != nalm for c in (c00, c01, c10, c11)):
        raise ValueError(f"2x2 coefficient arrays must be 1D of length {nalm}")
    y0 = np.empty_like(x0_c)
    y1 = np.empty_like(x1_c)
    p_f64 = ctypes.POINTER(ctypes.c_double)
    dll.apply_2x2_complex(
        int(K), int(nalm), int(nthreads),
        c00.ctypes.data_as(p_f64), c01.ctypes.data_as(p_f64),
        c10.ctypes.data_as(p_f64), c11.ctypes.data_as(p_f64),
        x0_c.view(np.float64).ctypes.data_as(p_f64),
        x1_c.view(np.float64).ctypes.data_as(p_f64),
        y0.view(np.float64).ctypes.data_as(p_f64),
        y1.view(np.float64).ctypes.data_as(p_f64),
    )
    return y0, y1


def _parse_l_mb_caps(l_mb_max):
    """Parse ring_lmax / l_mb_max into per-field caps (T, E, B), each None or int."""
    if l_mb_max is None:
        return {"T": None, "E": None, "B": None}
    if isinstance(l_mb_max, dict):
        return {
            "T": None if l_mb_max.get("T") is None else int(l_mb_max["T"]),
            "E": None if l_mb_max.get("E", l_mb_max.get("P")) is None else int(l_mb_max.get("E", l_mb_max.get("P"))),
            "B": None if l_mb_max.get("B", l_mb_max.get("P")) is None else int(l_mb_max.get("B", l_mb_max.get("P"))),
        }
    if isinstance(l_mb_max, (tuple, list)) and len(l_mb_max) == 2:
        cT = None if l_mb_max[0] is None else int(l_mb_max[0])
        cP = None if l_mb_max[1] is None else int(l_mb_max[1])
        return {"T": cT, "E": cP, "B": cP}
    c = int(l_mb_max)
    return {"T": c, "E": c, "B": c}


def _auto_l_mb_fields(noise, C_arr, fields, ld, l_mb_max):
    """Select per-field ring-block multipole caps {T, E, B} <= ld: for each active field with nonzero signal,
    cover all multipoles where peak C_l N_inv,max(l) > 2 (floored at min(ld, 256) so small problems stay exact),
    capped by l_mb_max (None, int, (l_T, l_P) tuple, or dict)."""
    ld = int(ld)
    caps_in = _parse_l_mb_caps(l_mb_max)
    Npeak = noise.max_Ninv_spec(ld)
    out = {"T": 0, "E": 0, "B": 0}
    for name, i in (("T", 0), ("E", 1), ("B", 2)):
        if i not in FIELDS[fields]:
            continue
        if not np.any(C_arr[:ld + 1, i, i] > 0):
            continue
        cap = caps_in[name]
        if cap is not None:
            out[name] = min(ld, max(0, int(cap)))
        else:
            snr_l = C_arr[:ld + 1, i, i] * Npeak[:ld + 1, i, i]
            nz = np.flatnonzero(snr_l > 2.0)
            l_need = int(nz[-1]) if len(nz) else 0
            out[name] = min(ld, max(min(ld, 256), l_need))
    return out


def _auto_l_mb(noise, C_arr, fields, ld, l_mb_max):
    """Select maximum ring-block multipole cap l_mb <= ld across active fields."""
    caps = _auto_l_mb_fields(noise, C_arr, fields, ld, l_mb_max)
    return max(caps.values()) if caps else 0


def _compact(ns, low, seed, nthreads=1, share=0.1):
    """The connected regions of low on a HEALPix grid that have at least the fraction `share` of their pixels in seed, and
    the pixels of seed in the others (a hole in a region of low depth)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pix = np.flatnonzero(low)
    if not len(pix):
        return low
    nb = ducc0.healpix.Healpix_Base(ns, "RING").neighbors(pix, nthreads=nthreads)
    i, j = np.nonzero((nb >= 0) & low[nb])
    g = coo_matrix((np.ones(len(i), np.int8), (i, np.searchsorted(pix, nb[i, j]))), shape=(len(pix),) * 2)
    lab = connected_components(g, directed=False)[1]
    out = low & seed
    out[pix] |= (np.bincount(lab, seed[pix]) >= share * np.bincount(lab))[lab]
    return out


def _hole_pixels(noise, ninv, edge=0.3, empty=0.03):
    """(hole, dens): the pixels of compact holes, with their apodized edges, and the mean weight per solid angle of the
    other pixels of each ring.  A hole is a connected region of less than `edge` of the median weight of the ring that
    has at least 10% of its pixels below `empty` of it, so that variations of the depth are not holes (of a larger such region
    only the pixels below `empty` count).  In rings where such
    regions cover 35% or more, and on grids other than HEALPix or rings of equal length, only unobserved pixels count,
    and in these rings the mean is that of all pixels."""
    rs, nphi = noise.geom["ringstart"].astype(int), noise.geom["nphi"].astype(int)
    low, seed, some, full = np.zeros(noise.npix, bool), np.zeros(noise.npix, bool), False, np.zeros(len(rs), bool)
    for i, (a, n) in enumerate(zip(rs, nphi)):
        w = ninv[a:a + n]
        on = w > 0
        if not np.any(on) or np.all(on) and w.min() == w.max():
            continue
        med = np.median(w[on])
        lo = w < edge * med
        if np.mean(lo) < 0.35:
            low[a:a + n], seed[a:a + n] = lo, w <= empty * med
            some = some or np.any(seed[a:a + n])
        else:
            low[a:a + n] = seed[a:a + n] = ~on
            full[i] = True
            some = some or not np.all(on)
    if some:
        if noise.nside is not None:
            low = _compact(noise.nside, low, seed, noise.nthreads)
        elif np.all(nphi == nphi[0]):
            from scipy.ndimage import label
            order = np.argsort(noise.geom["theta"])
            # Align longitudes before joining adjacent rings. The first pixel
            # of a custom grid need not have the same longitude on every ring.
            phi = np.asarray(noise.geom["phi0"])[order]
            shift = np.rint((phi - phi[0]) * nphi[0] / (2 * np.pi)).astype(int)
            idx = rs[order, None] + (np.arange(nphi[0])[None] - shift[:, None]) % nphi[0]
            lab = label(low[idx], np.ones((3, 3)))[0]
            up = np.arange(lab.max() + 1)                                   # join across phi = 0
            for d in (-1, 0, 1):
                a, b = lab[max(d, 0):len(lab) + min(d, 0), 0], lab[max(-d, 0):len(lab) + min(-d, 0), -1]
                for x, y in set(zip(a[(a > 0) & (b > 0)].tolist(), b[(a > 0) & (b > 0)].tolist())):
                    up[up == up[x]] = up[y]
            lab = up[lab]
            keep = np.bincount(lab.ravel(), seed[idx].ravel()) >= 0.1 * np.bincount(lab.ravel())
            keep[0] = False
            low[idx] = keep[lab] | (low & seed)[idx]
        else:
            low &= ninv <= 0
    else:
        low[:] = False
    use = [np.arange(a, a + n)[full[i] | ~low[a:a + n]] for i, (a, n) in enumerate(zip(rs, nphi))]
    dens = np.array([np.sum(ninv[u]) / max(np.sum(noise.wpix[u]), 1e-300) for u in use])
    return low, dens


def _build_kl_hole_basis(noise, hole_pix, delta_w_ref, w_ring_pix, cb2_arr, l_mb,
                         eig_thresh=0.5, max_k=400, max_comp_pix=4000, max_modes=1500):
    """Build an orthonormal per-hole low-rank Karhunen-Loeve (preconditioned Slepian) basis on HEALPix.

    For each 8-connected hole component h, forms the tiny local preconditioned Gram matrix
        G_h(p, q) = sqrt(dw_p dw_q) * sum_{l=2}^{l_mb} (2l+1)/(4pi) * [cb2_l / (1 + cb2_l * w_r)] P_l(v_p . v_q)
    and keeps eigenvectors with eigenvalue > eig_thresh (raising the threshold adaptively if total modes would
    exceed max_modes).  Returns None if any single component exceeds max_comp_pix (caller falls back to
    super-pixels)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    hb = ducc0.healpix.Healpix_Base(noise.nside, "RING")
    pos = np.full(noise.npix, -1, dtype=np.int64)
    pos[hole_pix] = np.arange(len(hole_pix))
    nb = hb.neighbors(hole_pix).reshape(len(hole_pix), -1)
    ii = np.repeat(np.arange(len(hole_pix)), nb.shape[1])
    jj = nb.ravel()
    ok = jj >= 0
    ok[ok] = pos[jj[ok]] >= 0
    graph = coo_matrix((np.ones(int(ok.sum()), dtype=np.int8), (ii[ok], pos[jj[ok]])),
                       shape=(len(hole_pix), len(hole_pix)))
    ncomp, lab = connected_components(graph, directed=False)
    comp_locs = []
    for c_i in range(ncomp):
        loc = np.flatnonzero(lab == c_i)
        if len(loc) == 0:
            continue
        if len(loc) > max_comp_pix:
            return None
        comp_locs.append(loc)
    if not comp_locs:
        return None
    ang = np.ascontiguousarray(hb.pix2ang(hole_pix), dtype=np.float64)
    th, ph = ang[:, 0], ang[:, 1]
    V = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    sw = np.sqrt(np.maximum(delta_w_ref[hole_pix], 0.0))
    wp = noise.wpix[hole_pix]
    w_dens_med = float(np.median(w_ring_pix[hole_pix] / np.maximum(wp, 1e-300)))
    ell = np.arange(l_mb + 1, dtype=np.float64)
    cb2 = np.maximum(np.asarray(cb2_arr[:l_mb + 1], dtype=np.float64), 0.0).copy()
    cb2[:2] = 0.0
    spec_w = ((2.0 * ell + 1.0) / (4.0 * np.pi)) * (cb2 / (1.0 + cb2 * w_dens_med))

    max_cos_min = 1.0
    for loc in comp_locs:
        if len(loc) > 1:
            dots = V[loc] @ V[loc].T
            max_cos_min = min(max_cos_min, float(np.min(dots)))
    max_ang = np.arccos(np.clip(max_cos_min, -1.0, 1.0)) * 1.02 + 1e-6

    n_tab = 2048
    x_tab = np.linspace(np.cos(max_ang), 1.0, n_tab)
    xi_tab = np.zeros(n_tab, dtype=np.float64)
    p0 = np.ones(n_tab, dtype=np.float64)
    p1 = x_tab.copy()
    for l in range(2, l_mb + 1):
        p2 = ((2.0 * l - 1.0) * x_tab * p1 - (l - 1.0) * p0) / l
        if spec_w[l] != 0.0:
            xi_tab += spec_w[l] * p2
        p0, p1 = p1, p2

    comp_eigs = []
    extra_ev = []
    for loc in comp_locs:
        n_h = len(loc)
        if n_h == 1:
            ev = np.array([1.0], dtype=np.float64)
            U = np.ones((1, 1), dtype=np.float64)
        else:
            Vh = V[loc]
            dots = np.clip(Vh @ Vh.T, x_tab[0], 1.0)
            Xi = np.interp(dots, x_tab, xi_tab)
            swh = sw[loc]
            Gh = (swh[:, None] * Xi) * swh[None, :]
            Gh = 0.5 * (Gh + Gh.T)
            ev, U = np.linalg.eigh(Gh)
            ev = ev[::-1]
            U = U[:, ::-1]
        k_cap = min(max_k, n_h)
        comp_eigs.append((loc, ev[:k_cap], U[:, :k_cap]))
        if k_cap > 1:
            extra_ev.append(ev[1:k_cap])

    eff_thr = float(eig_thresh)
    n_base = sum(max(1, int(np.sum(ev > eff_thr))) for _, ev, _ in comp_eigs)
    if max_modes is not None and n_base > max_modes and extra_ev:
        flat = np.sort(np.concatenate(extra_ev))[::-1]
        budget = max(0, int(max_modes) - len(comp_eigs))
        if budget < len(flat):
            eff_thr = max(eff_thr, float(flat[budget]))

    holes = []
    tot_modes = 0
    for loc, ev, U in comp_eigs:
        k = max(1, int(np.sum(ev > eff_thr)))
        Q_h = np.ascontiguousarray(U[:, :k], dtype=np.float64)
        holes.append((loc, Q_h))
        tot_modes += k
    return holes, tot_modes, ang


def _group_holes_by_ring_overlap(holes, ang, ns_sym, max_single_cluster=600):
    """Order holes into contiguous colatitude-overlap clusters so every pair of holes sharing rings (or
    N-S mirror rings when ns_sym is True) stays fully coupled in the capacitance K_C = I - U_C^T M_ring U_C.
    When total modes <= max_single_cluster, merges all holes into one fully coupled cluster."""
    tot_modes = sum(Q_h.shape[1] for _, Q_h in holes)
    if tot_modes <= max_single_cluster or len(holes) <= 1:
        return holes, [(0, tot_modes)]
    th = ang[:, 0]
    th_fold = np.minimum(th, np.pi - th) if ns_sym else th
    th_u = np.unique(th_fold)
    dth = float(np.median(np.diff(th_u))) if len(th_u) > 1 else 0.0
    margin = max(2.0 * dth, np.radians(0.25))
    spans = []
    for idx_h, (loc, _) in enumerate(holes):
        t_h = th_fold[loc]
        spans.append((float(np.min(t_h)) - margin, float(np.max(t_h)) + margin, idx_h))
    spans.sort(key=lambda s: s[0])
    ordered_holes = []
    cluster_ranges = []
    c_start = 0
    c_end_th = spans[0][1]
    cur_off = 0
    for t0, t1, idx_h in spans:
        if t0 > c_end_th and cur_off > c_start:
            cluster_ranges.append((c_start, cur_off))
            c_start = cur_off
            c_end_th = t1
        else:
            c_end_th = max(c_end_th, t1)
        ordered_holes.append(holes[idx_h])
        cur_off += holes[idx_h][1].shape[1]
    if cur_off > c_start:
        cluster_ranges.append((c_start, cur_off))
    return ordered_holes, cluster_ranges


def _invert_hole_K(K):
    """Safely factor/invert a symmetric hole capacitance block K = I - U^T M_ring U.
    Uses exact Cholesky when w_min > 1e-8; otherwise floors tiny positive modes at 1e-4 and zeroes truly
    negative invalid modes (w <= -1e-3) so K^+ stays PSD and never amplifies an invalid direction by 10^4."""
    K = 0.5 * (K + K.T)
    wK, vK = np.linalg.eigh(K)
    if wK[0] > 1e-8:
        return scipy.linalg.cho_factor(K), None
    inv_w = np.where(wK > -1e-3, 1.0 / np.maximum(wK, 1e-4), 0.0)
    return None, np.ascontiguousarray((vK * inv_w[None, :]) @ vK.T, dtype=np.float64)


def _build_hole_sparse_proj(hole_list, tq_idx, inv_th, nu, mh):
    """Precompute fixed (mode, ring) CSR sparsity pattern for fast GIL-free sparse-dense projection in
    per-m hole capacitance assembly."""
    rows_l, cols_l, pix_l, val_l = [], [], [], []
    for item in hole_list:
        loc, o0, o1 = item[0], item[1], item[2]
        tQ = item[tq_idx]
        k_h = o1 - o0
        n_h = len(loc)
        ith_h = inv_th[loc]
        rows_l.append(np.repeat(ith_h, k_h))
        cols_l.append(np.tile(np.arange(o0, o1, dtype=np.int32), n_h))
        pix_l.append(np.repeat(loc, k_h))
        val_l.append(tQ.ravel())
    rows = np.concatenate(rows_l)
    cols = np.concatenate(cols_l)
    pixs = np.concatenate(pix_l)
    vals = np.concatenate(val_l)
    keys = cols.astype(np.int64) * nu + rows.astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    pixs_s = np.ascontiguousarray(pixs[order], dtype=np.int32)
    vals_s = np.ascontiguousarray(vals[order], dtype=np.float64)
    u_keys, red_idx = np.unique(keys_s, return_index=True)
    u_cols = (u_keys // nu).astype(np.int32)
    u_rows = (u_keys % nu).astype(np.int32)
    indptr = np.zeros(mh + 1, dtype=np.int32)
    np.add.at(indptr[1:], u_cols, 1)
    np.cumsum(indptr, out=indptr)
    indices = np.ascontiguousarray(u_rows, dtype=np.int32)
    return pixs_s, vals_s, red_idx, indptr, indices


def _should_build_spin2_holes(noise, hole_pix, l_mb_E, max_snr_E, max_hole_modes_P, force=False):
    """Return True when polarization point-source holes are deep and resolved enough at l_mb_E that a spin-2
    hole Woodbury correction pays off (saving 3-5x iterations on resolved holes while avoiding setup overhead
    on tiny sub-resolution holes)."""
    if len(hole_pix) == 0 or l_mb_E < 2:
        return False
    f_hole = float(np.sum(noise.wpix[hole_pix])) / (4.0 * np.pi)
    if len(hole_pix) > 80000 or f_hole > 0.10:
        return False
    if force:
        return True
    if max_snr_E <= 200.0:
        return False
    wp_mean = float(np.mean(noise.wpix[hole_pix]))
    if noise.nside is not None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        hb = ducc0.healpix.Healpix_Base(noise.nside, "RING")
        pos = np.full(noise.npix, -1, dtype=np.int64)
        pos[hole_pix] = np.arange(len(hole_pix))
        nb = hb.neighbors(hole_pix).reshape(len(hole_pix), -1)
        ii = np.repeat(np.arange(len(hole_pix)), nb.shape[1])
        jj = nb.ravel()
        ok = jj >= 0
        ok[ok] = pos[jj[ok]] >= 0
        graph = coo_matrix((np.ones(int(ok.sum()), dtype=np.int8), (ii[ok], pos[jj[ok]])),
                           shape=(len(hole_pix), len(hole_pix)))
        ncomp, _ = connected_components(graph, directed=False)
        avg_pix = len(hole_pix) / max(int(ncomp), 1)
        r_eff = np.sqrt(avg_pix * wp_mean / np.pi)
        if l_mb_E * r_eff < 5.0:
            return False
        # Per-hole KL basis handles > max_hole_modes_P cleanly on compact hole masks (<= 500 components);
        # only check super-pixel coarseness when max_hole_modes_P < 100 disables the KL path.
        if len(hole_pix) > max_hole_modes_P:
            if max_hole_modes_P >= 100:
                return int(ncomp) <= 500
            nest, wp_nest = _hole_nest_keys(noise.nside, hole_pix)
            shift = 2
            while shift < 14 and len(np.unique(nest >> shift)) > max_hole_modes_P:
                shift += 2
            sp_rad = np.sqrt((4 ** (shift // 2)) * wp_nest / np.pi)
            if sp_rad > 0.7 * r_eff or l_mb_E * sp_rad > 2.0:
                return False
        return True
    return len(hole_pix) <= max_hole_modes_P and f_hole > 1e-4


class _RingBlockPrecond:
    """Strictly symmetric positive-definite per-m ring-block preconditioner for masked curved-sky whitened
    systems A_0 = I + S B^T P^T N_pix^-1 P B S (T, EB, TEB; HEALPix, Gauss-Legendre or custom rings).

    For each active field (T, E, B), automatically chooses its own multipole cap l_mb_f <= lmax_dat covering
    all multipoles where peak C_l N_inv,max(l) > 2 (saving memory and set-up when E reaches C/N = 2 below T),
    factors the azimuthally-averaged ring coupling matrix per field exploiting half-hemisphere parity (exact
    decoupling of even/odd l - m when ring weights are North-South symmetric to within 3%), using exact dense
    Cholesky (storing L^{-1}) on blocks N <= n0 and an approximate-upper-bound HODLR factorization
    (M_hodlr >~ A_ring, O(N log N) memory and setup per m) on larger blocks.  Decouples T and E in X-space via
    exact per-l 2x2 S^{-1} S_diag congruence (kappa <= (1+rho)/(1-rho) ~ 3.5 for TEB at all C/N), automatically
    aligns tilted masks with the z-axis via unitary ducc0.sht.rotate_alm, and adds exact low-rank Woodbury
    corrections for compact point-source holes inside observed rings (spin-0 for T, and spin-2 for P when holes
    are deep and resolved at l_mb_E)."""

    def __init__(self, op, noise, C, fields, M_iso=None, l_mb_max=None, auto_rotate=True,
                 hole_correction=True, max_hole_modes=1500, max_hole_modes_P=1000, ns_sym_tol=0.03,
                 hole_cache_mb=64.0, hodlr_n0=None, _ring_override=None):
        self.op, self.noise, self.fields = op, noise, fields
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        self.ld, self.lu = ld, lu
        idx = list(FIELDS[fields])
        nf = len(idx)
        self.nf = nf
        C_arr = np.asarray(C, float)
        self.S = PerMode(op, C_arr[:lu + 1], "unl", fields).sqrt()
        if M_iso is None:
            M_iso = self.S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "unl", fields))
        self.M_iso = M_iso
        caps = _auto_l_mb_fields(noise, C_arr, fields, ld, l_mb_max)
        self.l_mb_T = caps["T"]
        self.l_mb_E = caps["E"]
        self.l_mb_B = caps["B"]
        self.l_mb = max(self.l_mb_T, self.l_mb_E, self.l_mb_B)
        lmb = self.l_mb
        active_c = [k for k, i in enumerate(idx) if np.any(C_arr[:lmb + 1, i, i] > 0)]
        self.active = bool(active_c) and (lmb >= 2) and not getattr(noise, "is_uniform", False)
        if not self.active:
            return
        self.has_B = ("E" in fields) and (self.l_mb_B >= 2)
        self.has_TE = (fields == "TEB") and bool(np.any(C_arr[:lmb + 1, 0, 1] != 0))
        self._lidx_mb = _alm_l(lmb)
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
            self._T00 = np.ascontiguousarray(T_mat[:, 0, 0][self._lidx_mb], dtype=np.float64)
            self._T01 = np.ascontiguousarray(T_mat[:, 0, 1][self._lidx_mb], dtype=np.float64)
            self._T10 = np.ascontiguousarray(T_mat[:, 1, 0][self._lidx_mb], dtype=np.float64)
            self._T11 = np.ascontiguousarray(T_mat[:, 1, 1][self._lidx_mb], dtype=np.float64)

        # Per-field isotropic tail weights on l_mb_f < l <= lmb (keeps T diag(M_T, M_E) T^T strictly SPD!)
        Ninv_full = noise.mean_Ninv_spec("full")
        self._iso_tail_T = (1.0 / (1.0 + C_arr[:lmb + 1, 0, 0] * Ninv_full[:lmb + 1, 0, 0]))[self._lidx_mb] if (
            0 < self.l_mb_T < lmb) else None
        self._iso_tail_E = (1.0 / (1.0 + C_arr[:lmb + 1, 1, 1] * Ninv_full[:lmb + 1, 1, 1]))[self._lidx_mb] if (
            0 < self.l_mb_E < lmb) else None
        self._iso_tail_B = (1.0 / (1.0 + C_arr[:lmb + 1, 2, 2] * Ninv_full[:lmb + 1, 2, 2]))[self._lidx_mb] if (
            self.has_B and 0 < self.l_mb_B < lmb) else None

        self.euler = None
        if _ring_override is None and auto_rotate:
            rot = _find_mask_axis(noise)
            if rot is not None:
                self.euler, best_ax = rot

        Npeak = noise.max_Ninv_spec(lmb)
        snr_T = C_arr[:lmb + 1, 0, 0] * Npeak[:lmb + 1, 0, 0] if "T" in fields else np.zeros(lmb + 1)
        snr_E = C_arr[:lmb + 1, 1, 1] * Npeak[:lmb + 1, 1, 1] if "E" in fields else np.zeros(lmb + 1)
        snr_B = C_arr[:lmb + 1, 2, 2] * Npeak[:lmb + 1, 2, 2] if self.has_B else np.zeros(lmb + 1)
        force_holes = (hole_correction == "force")
        do_holes = bool(hole_correction)

        has_compact_holes_T = False
        has_compact_holes_P = False
        if _ring_override is not None:
            theta, W_T, W_P = _ring_override
            nring = len(theta)
        elif self.euler is None:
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
            tr_P = 0.5 * (noise.ninv_P[0] + noise.ninv_P[2]) if "E" in fields else None
            W_P = get_ring_w(tr_P) if tr_P is not None else None

            def smooth_ring_holes(ninv_arr):
                """Ring weights without the holes, and the pixels of the holes."""
                hole, dens = _hole_pixels(noise, ninv_arr)
                if not np.any(hole):
                    return None, np.zeros(0, dtype=int)
                W_sm = dens * np.array([np.sum(noise.wpix[a:a + n]) for a, n in zip(rs, nphi)])
                return W_sm, np.flatnonzero(hole)

            # The weights of the pixels outside the holes for the whole ring, so the ring operator stays smooth and
            # low-rank for HODLR while _build_hole_woodbury subtracts delta_w = W_T_sm/nphi - ninv_T >= 0.
            if do_holes and W_T is not None:
                W_T_sm, hp_T = smooth_ring_holes(noise.ninv_T)
                if W_T_sm is not None and 0 < len(hp_T) <= 80000 and float(np.sum(noise.wpix[hp_T])) / (4.0 * np.pi) <= 0.10:
                    W_T = W_T_sm
                    has_compact_holes_T = True
            if do_holes and W_P is not None and self.l_mb_E >= 2:
                W_P_sm, hp_P = smooth_ring_holes(tr_P)
                max_snr_E = float(np.max(snr_E[:self.l_mb_E + 1])) if self.l_mb_E >= 2 else 0.0
                if W_P_sm is not None and _should_build_spin2_holes(
                    noise, hp_P, self.l_mb_E, max_snr_E, int(max_hole_modes_P), force=force_holes
                ):
                    W_P = W_P_sm
                    has_compact_holes_P = True
        else:
            # 1D Gauss-Legendre quadrature rings (2*lmb + 4 points, ~50 KB instead of a full 2D GLGrid)
            nring = 2 * lmb + 4
            theta, wg = gl_nodes(nring)
            gl_ring_w = 2.0 * np.pi * wg
            th_p, ph_p = _pixel_angles(noise.geom)
            V = np.column_stack([np.sin(th_p) * np.cos(ph_p), np.sin(th_p) * np.sin(ph_p), np.cos(th_p)])
            th_rot = np.arccos(np.clip(V @ best_ax, -1.0, 1.0))
            del th_p, ph_p, V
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

            WT_p, _, sym_T = split_ns(W_T)
            WP_p, _, sym_P = split_ns(W_P)
        else:
            th_eval = theta
            sym_T = sym_P = False

        # If either active field is N-S asymmetric on a symmetric grid, evaluate both on the full sphere
        if sym_th and ((W_T is not None and not sym_T) or (W_P is not None and not sym_P)):
            self.ns_sym_T = False
            self.ns_sym_P = False
            nz_mask = np.zeros(nring, dtype=bool)
            if W_T is not None:
                nz_mask |= W_T > 0
            if W_P is not None:
                nz_mask |= W_P > 0
            th_nz = theta[nz_mask]
            swT_nz = np.sqrt(np.maximum(W_T[nz_mask], 0.0)) if W_T is not None else None
            swP_nz = np.sqrt(np.maximum(W_P[nz_mask], 0.0)) if W_P is not None else None
        else:
            self.ns_sym_T = sym_th and sym_T
            self.ns_sym_P = sym_th and sym_P
            nz_mask = np.zeros(len(th_eval), dtype=bool)
            if W_T is not None:
                nz_mask |= (WT_p > 0) if sym_th else (W_T > 0)
            if W_P is not None:
                nz_mask |= (WP_p > 0) if sym_th else (W_P > 0)
            th_nz = th_eval[nz_mask]
            swT_nz = np.sqrt(np.maximum((WT_p if sym_th else W_T)[nz_mask], 0.0)) if W_T is not None else None
            swP_nz = np.sqrt(np.maximum((WP_p if sym_th else W_P)[nz_mask], 0.0)) if W_P is not None else None
        sin_nz = np.sin(th_nz)

        def _make_m_layout(lf):
            ms = np.zeros(lf + 2, dtype=int)
            for m in range(lf + 1):
                ms[m + 1] = ms[m] + (lf + 1 - m)
            dims = [(max(m, 2), lf + 1 - max(m, 2)) for m in range(lf + 1)]
            return ms, dims

        self._m_starts, self.m_dims = _make_m_layout(lmb)
        self._m_starts_T, self.m_dims_T = _make_m_layout(self.l_mb_T) if self.l_mb_T >= 2 else (None, None)
        self._m_starts_E, self.m_dims_E = _make_m_layout(self.l_mb_E) if self.l_mb_E >= 2 else (None, None)
        self._m_starts_B, self.m_dims_B = _make_m_layout(self.l_mb_B) if self.has_B else (None, None)

        sT = np.sqrt(np.maximum(C_arr[:lmb + 1, 0, 0], 0.0)) * noise.beam_T[:lmb + 1]
        sE = np.sqrt(np.maximum(C_arr[:lmb + 1, 1, 1], 0.0)) * noise.beam_P[:lmb + 1]
        sB = np.sqrt(np.maximum(C_arr[:lmb + 1, 2, 2], 0.0)) * noise.beam_P[:lmb + 1] if self.has_B else None

        def _pick_n0(lf):
            if hodlr_n0 is not None:
                return int(hodlr_n0)
            if lf <= 512:
                return 256
            if lf <= 1500:
                return 160
            return 112

        n0_T = _pick_n0(self.l_mb_T)
        n0_E = _pick_n0(self.l_mb_E)
        n0_B = _pick_n0(self.l_mb_B)
        # Tight HODLR tolerance on T / P when hole Woodbury will be built (since K = I - U^T M_ring U has small
        # eigenvalues on resolved holes); 1e-4 otherwise.  Double r_max when N-S asymmetric (even+odd coupled).
        stol_T = 1e-7 if has_compact_holes_T else 1e-4
        rmax_T = (28 if has_compact_holes_T else 18) * (1 if self.ns_sym_T else 2)
        stol_P = 1e-7 if has_compact_holes_P else 1e-4
        rmax_P = (28 if has_compact_holes_P else 18) * (1 if self.ns_sym_P else 2)

        l_T, l_E, l_B = self.l_mb_T, self.l_mb_E, self.l_mb_B
        l_P = max(l_E, l_B)
        self.chols_T = [None] * (l_T + 1) if ("T" in fields and l_T >= 2) else None
        self.chols_E = [None] * (l_E + 1) if ("E" in fields and l_E >= 2) else None
        self.chols_B = [None] * (l_B + 1) if self.has_B else None

        chunk = 32 if lmb >= 256 else 64
        chunks = [(m0, min(lmb + 1, m0 + chunk)) for m0 in range(0, lmb + 1, chunk)]

        def build_chunk(m0, m1):
            mvals = np.arange(m0, m1, dtype=int)
            # Conservative turning-point pruning: Y_{l,m}(theta) decays exponentially for sin(theta) < m/lmax
            margin = 6.0 * (m0 ** (1.0 / 3.0)) + 40.0
            s_cut = max(0.0, (m0 - margin) / max(lmb, 1)) if m0 > 80 else 0.0
            keep_r = sin_nz >= s_cut
            res_T, res_E, res_B = [], [], []
            if not np.any(keep_r):                            # these orders do not reach the observed rings
                if self.chols_T is not None:
                    res_T = [None] * len(range(m0, min(m1, l_T + 1)))
                if self.chols_E is not None:
                    res_E = [None] * len(range(m0, min(m1, l_E + 1)))
                if self.has_B:
                    res_B = [None] * len(range(m0, min(m1, l_B + 1)))
                return m0, m1, res_T, res_E, res_B

            th_c = th_nz[keep_r]
            swT_c = swT_nz[keep_r] if swT_nz is not None else None
            swP_c = swP_nz[keep_r] if swP_nz is not None else None
            need_T = (self.chols_T is not None) and (m0 <= l_T)
            need_P = ("E" in fields) and (l_P >= 2) and (m0 <= l_P)
            L0_T = Fp = Fm = None
            if need_P:
                mvals_P = mvals[mvals <= l_P]
                L0_P, Fp, Fm = _spin2_leg_chunk(l_P, th_c, mvals_P)
                if need_T and l_T <= l_P and m1 - 1 <= l_P:
                    L0_T = L0_P
                elif need_T:
                    L0_T = _spin0_leg_chunk(l_T, th_c, mvals[mvals <= l_T])
            elif need_T:
                L0_T = _spin0_leg_chunk(l_T, th_c, mvals[mvals <= l_T])

            rng_c = np.random.default_rng(10007 + m0)
            for j, m in enumerate(range(m0, m1)):
                if self.chols_T is not None and m <= l_T:
                    l_start, nl = self.m_dims_T[m]
                    if nl <= 0:
                        res_T.append(None)
                    else:
                        sl = slice(l_start - m0, l_T + 1 - m0)
                        A0 = L0_T[sl, :, j]
                        sm = sT[l_start:l_T + 1]
                        snm = snr_T[l_start:l_T + 1]
                        if self.ns_sym_T:
                            ev = np.arange(0, nl, 2)
                            od = np.arange(1, nl, 2)
                            fe = _hodlr_factor([(sm[ev, None] * A0[ev]) * swT_c[None, :]], snm[ev],
                                               n0=n0_T, r_max=rmax_T, sigma_tol=stol_T, rng=rng_c)
                            fo = _hodlr_factor([(sm[od, None] * A0[od]) * swT_c[None, :]], snm[od],
                                               n0=n0_T, r_max=rmax_T, sigma_tol=stol_T, rng=rng_c) if len(od) else None
                            res_T.append((fe, fo))
                        else:
                            res_T.append(_hodlr_factor([(sm[:, None] * A0) * swT_c[None, :]], snm,
                                                       n0=n0_T, r_max=rmax_T, sigma_tol=stol_T, rng=rng_c))
                if self.chols_E is not None and m <= l_E:
                    l_start, nl = self.m_dims_E[m]
                    if nl <= 0:
                        res_E.append(None)
                    else:
                        sl = slice(l_start - m0, l_E + 1 - m0)
                        fp_m, fm_m = Fp[sl, :, j], Fm[sl, :, j]
                        sm = sE[l_start:l_E + 1]
                        snm = snr_E[l_start:l_E + 1]
                        if self.ns_sym_P:
                            ev = np.arange(0, nl, 2)
                            od = np.arange(1, nl, 2)
                            fe = _hodlr_factor([(sm[ev, None] * fp_m[ev]) * swP_c[None, :],
                                                (sm[ev, None] * fm_m[ev]) * swP_c[None, :]], snm[ev],
                                               n0=n0_E, r_max=rmax_P, sigma_tol=stol_P, rng=rng_c)
                            fo = _hodlr_factor([(sm[od, None] * fp_m[od]) * swP_c[None, :],
                                                (sm[od, None] * fm_m[od]) * swP_c[None, :]], snm[od],
                                               n0=n0_E, r_max=rmax_P, sigma_tol=stol_P, rng=rng_c) if len(od) else None
                            res_E.append((fe, fo))
                        else:
                            res_E.append(_hodlr_factor([(sm[:, None] * fp_m) * swP_c[None, :],
                                                        (sm[:, None] * fm_m) * swP_c[None, :]], snm,
                                                       n0=n0_E, r_max=rmax_P, sigma_tol=stol_P, rng=rng_c))
                if self.has_B and m <= l_B:
                    l_start, nl = self.m_dims_B[m]
                    if nl <= 0:
                        res_B.append(None)
                    else:
                        sl = slice(l_start - m0, l_B + 1 - m0)
                        fp_m, fm_m = Fp[sl, :, j], Fm[sl, :, j]
                        smb = sB[l_start:l_B + 1]
                        snb = snr_B[l_start:l_B + 1]
                        if self.ns_sym_P:
                            ev = np.arange(0, nl, 2)
                            od = np.arange(1, nl, 2)
                            fbe = _hodlr_factor([(smb[ev, None] * fp_m[ev]) * swP_c[None, :],
                                                 (smb[ev, None] * fm_m[ev]) * swP_c[None, :]], snb[ev],
                                                n0=n0_B, r_max=rmax_P, sigma_tol=stol_P, rng=rng_c)
                            fbo = _hodlr_factor([(smb[od, None] * fp_m[od]) * swP_c[None, :],
                                                 (smb[od, None] * fm_m[od]) * swP_c[None, :]], snb[od],
                                                n0=n0_B, r_max=rmax_P, sigma_tol=stol_P, rng=rng_c) if len(od) else None
                            res_B.append((fbe, fbo))
                        else:
                            res_B.append(_hodlr_factor([(smb[:, None] * fp_m) * swP_c[None, :],
                                                        (smb[:, None] * fm_m) * swP_c[None, :]], snb,
                                                       n0=n0_B, r_max=rmax_P, sigma_tol=stol_P, rng=rng_c))
            return m0, m1, res_T, res_E, res_B

        nt = max(1, int(noise.nthreads))
        with _blas_single_thread():
            if nt > 1 and len(chunks) > 1 and lmb >= 128:
                pool = _get_ring_pool(nt)
                for m0, m1, rT, rE, rB in pool.map(lambda c: build_chunk(c[0], c[1]), chunks):
                    if self.chols_T is not None and rT:
                        self.chols_T[m0:m0 + len(rT)] = rT
                    if self.chols_E is not None and rE:
                        self.chols_E[m0:m0 + len(rE)] = rE
                    if self.chols_B is not None and rB:
                        self.chols_B[m0:m0 + len(rB)] = rB
            else:
                for m0, m1 in chunks:
                    m0, m1, rT, rE, rB = build_chunk(m0, m1)
                    if self.chols_T is not None and rT:
                        self.chols_T[m0:m0 + len(rT)] = rT
                    if self.chols_E is not None and rE:
                        self.chols_E[m0:m0 + len(rE)] = rE
                    if self.chols_B is not None and rB:
                        self.chols_B[m0:m0 + len(rB)] = rB

        self._hole_mode = None
        self._hole_P_data = None
        self._forest_T = None
        self._forest_E = None
        self._forest_B = None
        self._clib = None
        if do_holes and "T" in fields and self.l_mb_T >= 2 and self.euler is None and _ring_override is None:
            # Must use the exact ring weights factored into chols_T (N-S symmetrized when ns_sym_T is True)
            # so M_ring - U U^T >= I and the Woodbury capacitance K = I - U^T M_ring^-1 U stays SPD (up to the
            # HODLR approximation, hence the eigenvalue floor on K).
            W_T_used = 0.5 * (W_T + W_T[::-1]) if self.ns_sym_T else W_T
            self._build_hole_woodbury(noise, W_T_used, sT, int(max_hole_modes), float(hole_cache_mb))
        if has_compact_holes_P and self.euler is None and _ring_override is None:
            W_P_used = 0.5 * (W_P + W_P[::-1]) if self.ns_sym_P else W_P
            self._build_hole_woodbury_P(noise, W_P_used, sE, sB, int(max_hole_modes_P))

        # Pack HODLR trees into contiguous lower-triangular C forests (halving leaf memory and enabling
        # lock-free OpenMP apply across m), releasing the dense Python leaf arrays once packed.
        from . import _clib as _hodlr_clib
        dll = _hodlr_clib.lib()
        if dll is not None:
            self._clib = dll
            if self.chols_T is not None:
                self._forest_T = _pack_hodlr_forest(self.chols_T, self.ns_sym_T, self.m_dims_T, self._m_starts_T)
                self.chols_T = [_hodlr_skeleton(cf, self.ns_sym_T) for cf in self.chols_T]
            if self.chols_E is not None:
                self._forest_E = _pack_hodlr_forest(self.chols_E, self.ns_sym_P, self.m_dims_E, self._m_starts_E)
                self.chols_E = [_hodlr_skeleton(cf, self.ns_sym_P) for cf in self.chols_E]
            if self.chols_B is not None:
                self._forest_B = _pack_hodlr_forest(self.chols_B, self.ns_sym_P, self.m_dims_B, self._m_starts_B)
                self.chols_B = [_hodlr_skeleton(cf, self.ns_sym_P) for cf in self.chols_B]

    def factor_nbytes(self):
        """Total bytes of stored HODLR factors (packed C forests if active, else Python trees)."""
        if not getattr(self, "active", False):
            return 0
        if getattr(self, "_clib", None) is not None:
            return sum(f["nbytes"] for f in (self._forest_T, self._forest_E, self._forest_B) if f is not None)
        def _tree_nb(fac):
            if fac is None:
                return 0
            if isinstance(fac, tuple) and len(fac) == 2 and not isinstance(fac[0], str):
                return _tree_nb(fac[0]) + _tree_nb(fac[1])
            if fac[0] == "leaf":
                return fac[1].nbytes
            _, _, f1, f2, U, V, s, c, _ = fac
            return _tree_nb(f1) + _tree_nb(f2) + U.nbytes + V.nbytes + s.nbytes + c.nbytes
        return sum(sum(_tree_nb(x) for x in lst) for lst in (self.chols_T, self.chols_E, self.chols_B) if lst is not None)

    def _solve_chols_batch(self, chols, ns_sym, X_batch, l_f=None, m_dims_f=None, m_starts_f=None,
                           iso_tail=None, forest=None):
        if l_f is None:
            l_f, m_dims_f, m_starts_f = self.l_mb, self.m_dims, self._m_starts
        sub = (l_f < self.l_mb)
        X_in = np.stack([_cut(x, l_f) for x in X_batch]) if sub else X_batch
        nt = max(1, int(self.noise.nthreads))
        if forest is not None and self._clib is not None:
            out = _call_hodlr_forest(self._clib, forest, X_in, nt, l_f=l_f)
            if not sub:
                return out
            full_out = X_batch * iso_tail[None, :] if iso_tail is not None else X_batch.copy()
            full_out[:, self._lidx_mb <= l_f] = out
            return full_out
        K = X_in.shape[0]
        out = X_in.copy()

        def work(m0, m1):
            for m in range(m0, m1):
                l_start, nl = m_dims_f[m]
                if nl <= 0:
                    continue
                cf = chols[m]
                if cf is None:
                    continue
                s0 = m_starts_f[m] + (l_start - m)
                s1 = s0 + nl
                if K == 1:
                    v_r = X_in[0, s0:s1].view(np.float64).reshape(nl, 2)
                    o_r = out[0, s0:s1].view(np.float64).reshape(nl, 2)
                    if ns_sym:
                        fe, fo = cf
                        if m == 0:
                            o_r[0::2, 0] = _hodlr_solve(fe, v_r[0::2, :1])[:, 0]
                            o_r[0::2, 1] = 0.0
                            if fo is not None:
                                o_r[1::2, 0] = _hodlr_solve(fo, v_r[1::2, :1])[:, 0]
                                o_r[1::2, 1] = 0.0
                        else:
                            o_r[0::2] = _hodlr_solve(fe, v_r[0::2])
                            if fo is not None:
                                o_r[1::2] = _hodlr_solve(fo, v_r[1::2])
                    else:
                        if m == 0:
                            o_r[:, 0] = _hodlr_solve(cf, v_r[:, :1])[:, 0]
                            o_r[:, 1] = 0.0
                        else:
                            o_r[:] = _hodlr_solve(cf, v_r)
                else:
                    rhs = X_in[:, s0:s1].T
                    if ns_sym:
                        fe, fo = cf
                        if m == 0:
                            out[:, s0:s1:2] = _hodlr_solve(fe, np.ascontiguousarray(rhs[0::2].real)).T
                            if fo is not None:
                                out[:, s0 + 1:s1:2] = _hodlr_solve(fo, np.ascontiguousarray(rhs[1::2].real)).T
                        else:
                            re = _hodlr_solve(fe, np.hstack([rhs[0::2].real, rhs[0::2].imag]))
                            out[:, s0:s1:2] = (re[:, :K] + 1j * re[:, K:]).T
                            if fo is not None:
                                ro = _hodlr_solve(fo, np.hstack([rhs[1::2].real, rhs[1::2].imag]))
                                out[:, s0 + 1:s1:2] = (ro[:, :K] + 1j * ro[:, K:]).T
                    else:
                        if m == 0:
                            out[:, s0:s1] = _hodlr_solve(cf, np.ascontiguousarray(rhs.real)).T
                        else:
                            r2 = _hodlr_solve(cf, np.hstack([rhs.real, rhs.imag]))
                            out[:, s0:s1] = (r2[:, :K] + 1j * r2[:, K:]).T

        with _blas_single_thread():
            if nt > 1 and l_f >= 256:
                blk = max(32, (l_f + 1) // (4 * nt))
                ranges = [(s, min(l_f + 1, s + blk)) for s in range(0, l_f + 1, blk)]
                list(_get_ring_pool(nt).map(lambda r: work(r[0], r[1]), ranges))
            else:
                work(0, l_f + 1)
        if not sub:
            return out
        full_out = X_batch * iso_tail[None, :] if iso_tail is not None else X_batch.copy()
        full_out[:, self._lidx_mb <= l_f] = out
        return full_out

    def _apply_mblock_batch(self, R_batch, active_fields=None):
        do_T = (self.chols_T is not None) and (active_fields is None or "T" in active_fields)
        do_E = (self.chols_E is not None) and (active_fields is None or "E" in active_fields)
        do_B = (self.chols_B is not None) and (active_fields is None or "B" in active_fields)
        nt = max(1, int(self.noise.nthreads))
        K, nf, nalm = R_batch.shape
        iE = 1 if "T" in self.fields else 0
        # Work in field-major (nf, K, nalm) layout when K > 1 so each field slice is contiguous (zero extra copies).
        if K == 1:
            if self.has_TE:
                if self._clib is not None:
                    X = np.empty_like(R_batch)
                    X[0, 0], X[0, 1] = _call_apply_2x2(self._clib, self._T00, self._T10, self._T01, self._T11,
                                                       R_batch[0, 0], R_batch[0, 1], nt)
                    if nf > 2:
                        X[0, 2] = R_batch[0, 2]
                else:
                    X = R_batch.copy()
                    X[0, 0] = self._T00 * R_batch[0, 0] + self._T10 * R_batch[0, 1]
                    X[0, 1] = self._T01 * R_batch[0, 0] + self._T11 * R_batch[0, 1]
            else:
                X = R_batch
            if self.euler is not None:
                psi, th, ph = self.euler
                X = np.stack([ducc0.sht.rotate_alm(np.ascontiguousarray(x), self.l_mb, psi, th, ph,
                                                   nthreads=nt) for x in X])
            sol = np.zeros_like(X) if active_fields is not None else np.empty_like(X)
            if active_fields is None:
                if "T" in self.fields and not do_T:
                    sol[0, 0] = X[0, 0]
                if "E" in self.fields and not do_E:
                    sol[0, iE] = X[0, iE]
                if "E" in self.fields and not do_B:
                    sol[0, iE + 1] = X[0, iE + 1]
            if do_T:
                sol[0, 0] = self._solve_chols_batch(self.chols_T, self.ns_sym_T, X[:, 0],
                                                    self.l_mb_T, self.m_dims_T, self._m_starts_T,
                                                    self._iso_tail_T, forest=self._forest_T)[0]
            if do_E:
                sol[0, iE] = self._solve_chols_batch(self.chols_E, self.ns_sym_P, X[:, iE],
                                                     self.l_mb_E, self.m_dims_E, self._m_starts_E,
                                                     self._iso_tail_E, forest=self._forest_E)[0]
            if do_B:
                sol[0, iE + 1] = self._solve_chols_batch(self.chols_B, self.ns_sym_P, X[:, iE + 1],
                                                         self.l_mb_B, self.m_dims_B, self._m_starts_B,
                                                         self._iso_tail_B, forest=self._forest_B)[0]
            if self.euler is not None:
                psi, th, ph = self.euler
                sol = np.stack([ducc0.sht.rotate_alm(np.ascontiguousarray(x), self.l_mb, -ph, -th, -psi,
                                                     nthreads=nt) for x in sol])
            if self.has_TE:
                if self._clib is not None:
                    out = np.empty_like(sol)
                    out[0, 0], out[0, 1] = _call_apply_2x2(self._clib, self._T00, self._T01, self._T10, self._T11,
                                                           sol[0, 0], sol[0, 1], nt)
                    if nf > 2:
                        out[0, 2] = sol[0, 2]
                    return out
                out = sol.copy()
                out[0, 0] = self._T00 * sol[0, 0] + self._T01 * sol[0, 1]
                out[0, 1] = self._T10 * sol[0, 0] + self._T11 * sol[0, 1]
                return out
            return sol

        # K > 1: transpose once to contiguous (nf, K, nalm)
        Xf = np.ascontiguousarray(np.swapaxes(R_batch, 0, 1))
        if self.has_TE:
            if self._clib is not None:
                x0, x1 = _call_apply_2x2(self._clib, self._T00, self._T10, self._T01, self._T11, Xf[0], Xf[1], nt)
                Xf[0], Xf[1] = x0, x1
            else:
                x0 = self._T00[None, :] * Xf[0] + self._T10[None, :] * Xf[1]
                x1 = self._T01[None, :] * Xf[0] + self._T11[None, :] * Xf[1]
                Xf[0], Xf[1] = x0, x1
        if self.euler is not None:
            psi, th, ph = self.euler
            Xr = np.swapaxes(Xf, 0, 1)
            Xr = np.stack([ducc0.sht.rotate_alm(np.ascontiguousarray(x), self.l_mb, psi, th, ph,
                                                nthreads=nt) for x in Xr])
            Xf = np.ascontiguousarray(np.swapaxes(Xr, 0, 1))
        Sf = np.zeros_like(Xf) if active_fields is not None else Xf.copy()
        if do_T:
            Sf[0] = self._solve_chols_batch(self.chols_T, self.ns_sym_T, Xf[0],
                                            self.l_mb_T, self.m_dims_T, self._m_starts_T,
                                            self._iso_tail_T, forest=self._forest_T)
        if do_E:
            Sf[iE] = self._solve_chols_batch(self.chols_E, self.ns_sym_P, Xf[iE],
                                             self.l_mb_E, self.m_dims_E, self._m_starts_E,
                                             self._iso_tail_E, forest=self._forest_E)
        if do_B:
            Sf[iE + 1] = self._solve_chols_batch(self.chols_B, self.ns_sym_P, Xf[iE + 1],
                                                 self.l_mb_B, self.m_dims_B, self._m_starts_B,
                                                 self._iso_tail_B, forest=self._forest_B)
        if self.euler is not None:
            psi, th, ph = self.euler
            Sr = np.swapaxes(Sf, 0, 1)
            Sr = np.stack([ducc0.sht.rotate_alm(np.ascontiguousarray(x), self.l_mb, -ph, -th, -psi,
                                                nthreads=nt) for x in Sr])
            Sf = np.ascontiguousarray(np.swapaxes(Sr, 0, 1))
        if self.has_TE:
            if self._clib is not None:
                y0, y1 = _call_apply_2x2(self._clib, self._T00, self._T01, self._T10, self._T11, Sf[0], Sf[1], nt)
                Sf[0], Sf[1] = y0, y1
            else:
                y0 = self._T00[None, :] * Sf[0] + self._T01[None, :] * Sf[1]
                y1 = self._T10[None, :] * Sf[0] + self._T11[None, :] * Sf[1]
                Sf[0], Sf[1] = y0, y1
        return np.ascontiguousarray(np.swapaxes(Sf, 0, 1))

    def _build_hole_woodbury(self, noise, W_T, sT, max_hole_modes, hole_cache_mb=64.0):
        """Low-rank Woodbury correction for compact point-source holes inside observed rings (spin-0 T).
        Uses cached dense basis when <= hole_cache_mb, and matrix-free sparse-location SHTs (with fast exact
        per-m BLAS dsyrk assembly of K = I - U^T M_ring U) for larger problems."""
        nphi = noise.geom["nphi"].astype(int)
        rs = noise.geom["ringstart"].astype(int)
        w_ring_pix = np.empty(noise.npix, dtype=np.float64)
        for r in range(len(nphi)):
            w_ring_pix[rs[r]:rs[r] + nphi[r]] = W_T[r] / nphi[r]
        hole_pix = np.flatnonzero(_hole_pixels(noise, noise.ninv_T)[0] & (w_ring_pix > 0))
        f_hole = float(np.sum(noise.wpix[hole_pix])) / (4.0 * np.pi)
        if len(hole_pix) == 0 or f_hole > 0.10 or len(hole_pix) > 80000:
            return
        # Above max_hole_modes on HEALPix, replace coarse super-pixel grouping with an orthonormal per-hole
        # Karhunen-Loeve low-rank basis and colatitude-overlap coupled capacitance clusters K_C = I - U_C^T M_ring U_C.
        if noise.nside is not None and len(hole_pix) > max_hole_modes and max_hole_modes >= 100:
            delta_w = np.maximum(w_ring_pix - noise.ninv_T, 0.0)
            kl = _build_kl_hole_basis(noise, hole_pix, delta_w, w_ring_pix, sT ** 2, self.l_mb_T,
                                      max_modes=max_hole_modes)
            if kl is not None:
                self._build_hole_woodbury_kl_T(noise, hole_pix, delta_w, sT, kl)
                return
        groups = []
        if len(hole_pix) <= max_hole_modes:
            for p in hole_pix:
                groups.append(np.array([p]))
        elif noise.nside is not None:
            nest = _hole_nest_keys(noise.nside, hole_pix)[0]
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
            th_all, ph_all = _pixel_angles(noise.geom)
            ang = np.column_stack([th_all[hole_pix], ph_all[hole_pix]])
        ang = np.ascontiguousarray(ang, dtype=np.float64)
        loc_map = np.full(noise.npix, -1, dtype=int)
        loc_map[hole_pix] = np.arange(len(hole_pix))
        lmb_T, lmb, nt = self.l_mb_T, self.l_mb, noise.nthreads
        lidx_T = _alm_l(lmb_T)
        bT_T = noise.beam_T[:lmb_T + 1][lidx_T]
        S_T = self.S.table[:lmb_T + 1]
        nalm_T = len(lidx_T)
        delta_w = np.maximum(w_ring_pix - noise.ninv_T, 0.0)

        # Group index and per-hole-pixel weight for vectorized U^T and U
        grp_id = np.empty(len(hole_pix), dtype=int)
        pix_wt = np.empty(len(hole_pix), dtype=np.float64)
        for j, g in enumerate(groups):
            li_g = loc_map[g]
            grp_id[li_g] = j
            pix_wt[li_g] = np.sqrt(delta_w[g]) / np.sqrt(len(g))

        # Choose cached vs matrix-free mode based on memory footprint (dense only when l_mb_T == l_mb)
        cache_dense = (lmb_T == lmb) and ((mh * self.nf * nalm_T * 16) <= (hole_cache_mb * 1024.0 * 1024.0))
        if cache_dense:
            U_batch = np.zeros((mh, self.nf, nalm_T), dtype=np.complex128)
            for j, g in enumerate(groups):
                li_g = loc_map[g]
                alm_g = ducc0.sht.adjoint_synthesis_general(
                    map=np.ascontiguousarray(pix_wt[li_g][None, :], dtype=np.float64),
                    spin=0, lmax=lmb_T, loc=np.ascontiguousarray(ang[li_g], dtype=np.float64),
                    epsilon=1e-11, nthreads=nt,
                )[0] * bT_T
                for i in range(self.nf):
                    c = S_T[:, i, 0]
                    if np.any(c):
                        U_batch[j, i] = c[lidx_T] * alm_g
            MU_batch = self._apply_mblock_batch(U_batch)
            _, mi = packed_index(lmb_T)
            wt_f = np.tile(np.sqrt(np.where(mi == 0, 1.0, 2.0)), self.nf)
            U_flat = U_batch.reshape(mh, -1)
            MU_flat = MU_batch.reshape(mh, -1)
            U_real = np.ascontiguousarray(np.hstack([U_flat.real * wt_f[None, :], U_flat.imag * wt_f[None, :]]))
            MU_real = np.ascontiguousarray(np.hstack([MU_flat.real * wt_f[None, :], MU_flat.imag * wt_f[None, :]]))
            K = np.eye(mh) - U_real @ MU_real.T
            cf, K_inv = _invert_hole_K(K)
            self._hole_mode = "dense"
            self._hole_data = (U_real, np.ascontiguousarray(MU_flat), wt_f, cf, K_inv)
        else:
            # Matrix-free: assemble K = I - U^T M_ring U per-m using exact real Legendre recurrence + BLAS dsyrk.
            # Because T^T S [b_l P_lm, 0, 0]^T = [sT_l P_lm, 0, 0]^T identically even for TEB, only chols_T enters K!
            from scipy.special import gammaln
            S_t_cols = [S_T[:, i, 0][lidx_T] if np.any(S_T[:, i, 0]) else None for i in range(self.nf)]
            sub_T = (lmb_T < lmb)
            keep_T = (self._lidx_mb <= lmb_T) if sub_T else None

            def apply_U_T(x_mb):
                t_alm = np.zeros(nalm_T, dtype=np.complex128)
                for i, sc in enumerate(S_t_cols):
                    if sc is not None:
                        xi = x_mb[i, keep_T] if sub_T else x_mb[i]
                        t_alm += sc * xi
                t_alm *= bT_T
                m_h = ducc0.sht.synthesis_general(
                    alm=t_alm[None], spin=0, lmax=lmb_T, loc=ang, epsilon=1e-11, nthreads=nt
                )[0]
                return np.bincount(grp_id, weights=pix_wt * m_h, minlength=mh)

            def apply_U(sol):
                pix_h = sol[grp_id] * pix_wt
                alm_h = ducc0.sht.adjoint_synthesis_general(
                    map=np.ascontiguousarray(pix_h[None, :], dtype=np.float64),
                    spin=0, lmax=lmb_T, loc=ang, epsilon=1e-11, nthreads=nt,
                )[0] * bT_T
                out = np.zeros((self.nf, len(self._lidx_mb)), dtype=np.complex128)
                for i, sc in enumerate(S_t_cols):
                    if sc is not None:
                        if sub_T:
                            out[i, keep_T] = sc * alm_h
                        else:
                            out[i] = sc * alm_h
                return out

            th_h, ph_h = ang[:, 0], ang[:, 1]
            nhp = len(hole_pix)
            grouped = mh < nhp
            th_u, inv_th = np.unique(th_h, return_inverse=True)
            nu = len(th_u)
            x = np.cos(th_u)
            sinth = np.sqrt(np.maximum(1.0 - x * x, 1e-300))
            log_sin = np.log(sinth)
            c_ph, s_ph = np.cos(ph_h), np.sin(ph_h)
            m_arr = np.arange(lmb_T + 1, dtype=np.float64)
            log_pref = 0.5 * (
                np.log((2.0 * m_arr + 1.0) / (4.0 * np.pi))
                + gammaln(m_arr + 0.5) - 0.5 * np.log(np.pi) - gammaln(m_arr + 1.0)
            )
            K = np.eye(mh, dtype=np.float64)
            dsyrk = scipy.linalg.blas.dsyrk

            def _solve_T_m(m_i, rhs_m):
                cf = self.chols_T[m_i]
                if cf is None:
                    return rhs_m
                if self.ns_sym_T:
                    fe, fo = cf
                    Ye = _hodlr_apply_Linv(fe, rhs_m[0::2])
                    if fo is not None:
                        Yo = _hodlr_apply_Linv(fo, rhs_m[1::2])
                        return np.vstack([Ye, Yo])
                    return Ye
                return _hodlr_apply_Linv(cf, rhs_m)

            def _hole_worker(m_start, m_end):
                K_loc = np.asfortranarray(np.zeros((mh, mh), dtype=np.float64))
                cm_w = np.cos(m_start * ph_h)
                sm_w = np.sin(m_start * ph_h)
                c_sz = 32
                xv = x[:, None]
                for m0 in range(m_start, m_end, c_sz):
                    m1 = min(m_end, m0 + c_sz)
                    mvals = np.arange(m0, m1, dtype=int)
                    nm = len(mvals)
                    lp = log_pref[mvals][None, :] + log_sin[:, None] * mvals[None, :]
                    sc = np.where(lp < -650.0, np.clip(-500.0 - lp, 0.0, 680.0), 0.0)
                    p_mm = np.where(lp > -1180.0, np.exp(np.maximum(lp + sc, -700.0)), 0.0)
                    exp_nsc = np.exp(-sc)
                    V_chunk = np.zeros((lmb_T + 1 - m0, nu, nm), dtype=np.float64)
                    p_prev2 = np.zeros((nu, nm), dtype=np.float64)
                    p_prev1 = np.zeros((nu, nm), dtype=np.float64)
                    for l in range(m0, lmb_T + 1):
                        act = mvals <= l
                        is_mm = (mvals == l)
                        if np.any(is_mm):
                            V_chunk[l - m0, :, is_mm] = p_mm[:, is_mm].T
                            p_prev1[:, is_mm] = p_mm[:, is_mm]
                        step = act & (~is_mm)
                        if np.any(step):
                            ms = mvals[step].astype(np.float64)
                            c1 = np.sqrt((4.0 * l * l - 1.0) / (l * l - ms * ms))
                            lm1 = l - 1.0
                            denom = np.where(lm1 > ms, lm1 * lm1 - ms * ms, 1.0)
                            denom_4 = np.where(lm1 > ms, 4.0 * lm1 * lm1 - 1.0, 1.0)
                            inv_c_prev = np.where(lm1 > ms, np.sqrt(denom / denom_4), 0.0)
                            cur = c1[None, :] * (xv * p_prev1[:, step] - inv_c_prev * p_prev2[:, step])
                            V_chunk[l - m0, :, step] = cur.T
                            p_prev2[:, step] = p_prev1[:, step]
                            p_prev1[:, step] = cur
                    for j, m in enumerate(range(m0, m1)):
                        l_start, nl = self.m_dims_T[m]
                        if m > m_start:
                            cm_new = cm_w * c_ph - sm_w * s_ph
                            sm_w = sm_w * c_ph + cm_w * s_ph
                            cm_w = cm_new
                        if nl <= 0:
                            continue
                        Vu = V_chunk[l_start - m0:lmb_T + 1 - m0, :, j] * sT[l_start:lmb_T + 1, None]
                        Yu = _solve_T_m(m, Vu)
                        w_p = pix_wt * exp_nsc[inv_th, j]
                        if not grouped:
                            if m == 0:
                                Y = Yu[:, inv_th] * w_p[None, :]
                                K_loc = dsyrk(-1.0, Y, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
                            else:
                                Yc = Yu[:, inv_th] * (w_p * cm_w)[None, :]
                                Ys = Yu[:, inv_th] * (w_p * sm_w)[None, :]
                                K_loc = dsyrk(-2.0, Yc, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
                                K_loc = dsyrk(-2.0, Ys, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
                        else:
                            if m == 0:
                                W0 = np.zeros((nu, mh), dtype=np.float64)
                                np.add.at(W0, (inv_th, grp_id), w_p)
                                Y = Yu @ W0
                                K_loc = dsyrk(-1.0, Y, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
                            else:
                                Wc = np.zeros((nu, mh), dtype=np.float64)
                                Ws = np.zeros((nu, mh), dtype=np.float64)
                                np.add.at(Wc, (inv_th, grp_id), w_p * cm_w)
                                np.add.at(Ws, (inv_th, grp_id), w_p * sm_w)
                                Yc = Yu @ Wc
                                Ys = Yu @ Ws
                                K_loc = dsyrk(-2.0, Yc, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
                                K_loc = dsyrk(-2.0, Ys, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
                return K_loc

            n_w = max(1, int(nt))
            with _blas_single_thread():
                if n_w > 1 and lmb_T >= 32:
                    blk = max(16, (lmb_T + 1) // (4 * n_w))
                    ranges = [(s, min(lmb_T + 1, s + blk)) for s in range(0, lmb_T + 1, blk)]
                    for Kl in _get_ring_pool(n_w).map(lambda r: _hole_worker(r[0], r[1]), ranges):
                        K += Kl
                else:
                    K += _hole_worker(0, lmb_T + 1)

            iu = np.triu_indices(mh, 1)
            K[iu[1], iu[0]] = K[iu]
            cf, K_inv = _invert_hole_K(K)
            self._hole_mode = "matfree"
            self._hole_data = (apply_U_T, apply_U, cf, K_inv)

    def _build_hole_woodbury_kl_T(self, noise, hole_pix, delta_w, sT, kl):
        """Per-hole Karhunen-Loeve low-rank spin-0 T Woodbury with colatitude-overlap coupled SPD clusters K_C."""
        from scipy.special import gammaln
        from scipy.sparse import csr_matrix
        holes, mh, ang = kl
        holes, cluster_ranges = _group_holes_by_ring_overlap(holes, ang, self.ns_sym_T)
        lmb_T, lmb, nt = self.l_mb_T, self.l_mb, max(1, int(noise.nthreads))
        sw = np.sqrt(delta_w[hole_pix])
        hole_data = []
        off = 0
        for loc, Q_h in holes:
            k_h = Q_h.shape[1]
            tQ = np.ascontiguousarray(sw[loc, None] * Q_h, dtype=np.float64)
            hole_data.append((loc, off, off + k_h, tQ))
            off += k_h

        lidx_T = _alm_l(lmb_T)
        bT_T = noise.beam_T[:lmb_T + 1][lidx_T]
        S_T = self.S.table[:lmb_T + 1]
        nalm_T = len(lidx_T)
        S_t_cols = [S_T[:, i, 0][lidx_T] if np.any(S_T[:, i, 0]) else None for i in range(self.nf)]
        sub_T = (lmb_T < lmb)
        keep_T = (self._lidx_mb <= lmb_T) if sub_T else None

        def apply_U_T(x_mb):
            t_alm = np.zeros(nalm_T, dtype=np.complex128)
            for i, sc in enumerate(S_t_cols):
                if sc is not None:
                    t_alm += sc * (x_mb[i, keep_T] if sub_T else x_mb[i])
            t_alm *= bT_T
            m_h = ducc0.sht.synthesis_general(
                alm=t_alm[None], spin=0, lmax=lmb_T, loc=ang, epsilon=1e-11, nthreads=nt
            )[0]
            rhs = np.empty(mh, dtype=np.float64)
            for loc, o0, o1, tQ in hole_data:
                rhs[o0:o1] = tQ.T @ m_h[loc]
            return rhs

        def apply_U(sol):
            pix_h = np.zeros(len(hole_pix), dtype=np.float64)
            for loc, o0, o1, tQ in hole_data:
                pix_h[loc] = tQ @ sol[o0:o1]
            alm_h = ducc0.sht.adjoint_synthesis_general(
                map=np.ascontiguousarray(pix_h[None, :], dtype=np.float64),
                spin=0, lmax=lmb_T, loc=ang, epsilon=1e-11, nthreads=nt,
            )[0] * bT_T
            out = np.zeros((self.nf, len(self._lidx_mb)), dtype=np.complex128)
            for i, sc in enumerate(S_t_cols):
                if sc is not None:
                    if sub_T:
                        out[i, keep_T] = sc * alm_h
                    else:
                        out[i] = sc * alm_h
            return out

        th_h, ph_h = ang[:, 0], ang[:, 1]
        th_u, inv_th = np.unique(th_h, return_inverse=True)
        nu = len(th_u)
        x = np.cos(th_u)
        sinth = np.sqrt(np.maximum(1.0 - x * x, 1e-300))
        log_sin = np.log(sinth)
        c_ph, s_ph = np.cos(ph_h), np.sin(ph_h)
        m_arr = np.arange(lmb_T + 1, dtype=np.float64)
        log_pref = 0.5 * (
            np.log((2.0 * m_arr + 1.0) / (4.0 * np.pi))
            + gammaln(m_arr + 0.5) - 0.5 * np.log(np.pi) - gammaln(m_arr + 1.0)
        )
        sp_T = _build_hole_sparse_proj(hole_data, 3, inv_th, nu, mh)
        dsyrk = scipy.linalg.blas.dsyrk

        def _solve_T_m(m_i, rhs_m):
            cf = self.chols_T[m_i]
            if cf is None:
                return rhs_m
            if self.ns_sym_T:
                fe, fo = cf
                Ye = _hodlr_apply_Linv(fe, rhs_m[0::2])
                if fo is not None:
                    Yo = _hodlr_apply_Linv(fo, rhs_m[1::2])
                    return np.vstack([Ye, Yo])
                return Ye
            return _hodlr_apply_Linv(cf, rhs_m)

        def _worker(m_start, m_end):
            K_blks = [np.asfortranarray(np.zeros((c1 - c0, c1 - c0), dtype=np.float64))
                      for c0, c1 in cluster_ranges]
            cm_w = np.cos(m_start * ph_h)
            sm_w = np.sin(m_start * ph_h)
            c_sz = 32
            xv = x[:, None]
            pixs_s, vals_s, red_idx, indptr, indices = sp_T
            for m0 in range(m_start, m_end, c_sz):
                m1 = min(m_end, m0 + c_sz)
                mvals = np.arange(m0, m1, dtype=int)
                nm = len(mvals)
                lp = log_pref[mvals][None, :] + log_sin[:, None] * mvals[None, :]
                sc = np.where(lp < -650.0, np.clip(-500.0 - lp, 0.0, 680.0), 0.0)
                p_mm = np.where(lp > -1180.0, np.exp(np.maximum(lp + sc, -700.0)), 0.0)
                exp_nsc = np.exp(-sc)
                V_chunk = np.zeros((lmb_T + 1 - m0, nu, nm), dtype=np.float64)
                p_prev2 = np.zeros((nu, nm), dtype=np.float64)
                p_prev1 = np.zeros((nu, nm), dtype=np.float64)
                for l in range(m0, lmb_T + 1):
                    act = mvals <= l
                    is_mm = (mvals == l)
                    if np.any(is_mm):
                        V_chunk[l - m0, :, is_mm] = p_mm[:, is_mm].T
                        p_prev1[:, is_mm] = p_mm[:, is_mm]
                    step = act & (~is_mm)
                    if np.any(step):
                        ms = mvals[step].astype(np.float64)
                        c1 = np.sqrt((4.0 * l * l - 1.0) / (l * l - ms * ms))
                        lm1 = l - 1.0
                        denom = np.where(lm1 > ms, lm1 * lm1 - ms * ms, 1.0)
                        denom_4 = np.where(lm1 > ms, 4.0 * lm1 * lm1 - 1.0, 1.0)
                        inv_c_prev = np.where(lm1 > ms, np.sqrt(denom / denom_4), 0.0)
                        cur = c1[None, :] * (xv * p_prev1[:, step] - inv_c_prev * p_prev2[:, step])
                        V_chunk[l - m0, :, step] = cur.T
                        p_prev2[:, step] = p_prev1[:, step]
                        p_prev1[:, step] = cur
                for j, m in enumerate(range(m0, m1)):
                    l_start, nl = self.m_dims_T[m]
                    if m > m_start:
                        cm_new = cm_w * c_ph - sm_w * s_ph
                        sm_w = sm_w * c_ph + cm_w * s_ph
                        cm_w = cm_new
                    if nl <= 0:
                        continue
                    Vu = V_chunk[l_start - m0:lmb_T + 1 - m0, :, j] * sT[l_start:lmb_T + 1, None]
                    Yu = _solve_T_m(m, Vu)
                    YuT = np.ascontiguousarray(Yu.T)
                    esc = exp_nsc[inv_th, j]
                    if m == 0:
                        d0 = np.add.reduceat(esc[pixs_s] * vals_s, red_idx)
                        YT = csr_matrix((d0, indices, indptr), shape=(mh, nu)) @ YuT
                        for bi, (c0, c1) in enumerate(cluster_ranges):
                            yb = np.ascontiguousarray(YT[c0:c1].T)
                            K_blks[bi] = dsyrk(-1.0, yb, beta=1.0, c=K_blks[bi], trans=1, lower=0, overwrite_c=True)
                    else:
                        ec = esc * cm_w
                        es = esc * sm_w
                        dc = np.add.reduceat(ec[pixs_s] * vals_s, red_idx)
                        ds = np.add.reduceat(es[pixs_s] * vals_s, red_idx)
                        YcT = csr_matrix((dc, indices, indptr), shape=(mh, nu)) @ YuT
                        YsT = csr_matrix((ds, indices, indptr), shape=(mh, nu)) @ YuT
                        for bi, (c0, c1) in enumerate(cluster_ranges):
                            yc = np.ascontiguousarray(YcT[c0:c1].T)
                            ys = np.ascontiguousarray(YsT[c0:c1].T)
                            K_blks[bi] = dsyrk(-2.0, yc, beta=1.0, c=K_blks[bi], trans=1, lower=0, overwrite_c=True)
                            K_blks[bi] = dsyrk(-2.0, ys, beta=1.0, c=K_blks[bi], trans=1, lower=0, overwrite_c=True)
            return K_blks

        K_blks = [np.eye(c1 - c0, dtype=np.float64) for c0, c1 in cluster_ranges]
        with _blas_single_thread():
            if nt > 1 and lmb_T >= 32:
                blk = max(16, (lmb_T + 1) // (4 * nt))
                ranges = [(s, min(lmb_T + 1, s + blk)) for s in range(0, lmb_T + 1, blk)]
                for K_loc in _get_ring_pool(nt).map(lambda r: _worker(r[0], r[1]), ranges):
                    for bi in range(len(K_blks)):
                        K_blks[bi] += K_loc[bi]
            else:
                K_loc = _worker(0, lmb_T + 1)
                for bi in range(len(K_blks)):
                    K_blks[bi] += K_loc[bi]

        K_solvers = []
        for (c0, c1), Kb in zip(cluster_ranges, K_blks):
            iu = np.triu_indices(c1 - c0, 1)
            Kb[iu[1], iu[0]] = Kb[iu]
            cf_b, ki_b = _invert_hole_K(Kb)
            K_solvers.append((c0, c1, cf_b, ki_b))

        def apply_Kinv(rhs):
            out = np.empty_like(rhs)
            for c0, c1, cf_b, ki_b in K_solvers:
                r_c = rhs[c0:c1]
                out[c0:c1] = scipy.linalg.cho_solve(cf_b, r_c) if cf_b is not None else (ki_b @ r_c)
            return out

        self._hole_mode = "matfree"
        self._hole_data = (apply_U_T, apply_U, None, apply_Kinv)

    def _build_hole_woodbury_P(self, noise, W_P, sE, sB, max_hole_modes_P=1000):
        """Low-rank spin-2 (Q, U) Woodbury correction for resolved compact point-source holes inside observed rings.
        Orthogonal to the spin-0 T hole correction under T_mat (U_T^T M_ring U_P == 0 identically even for TEB),
        so K_P (size 2*mh_P x 2*mh_P) is assembled independently per-m via BLAS dsyrk up to l_mb_E."""
        from scipy.special import gammaln
        nphi = noise.geom["nphi"].astype(int)
        rs = noise.geom["ringstart"].astype(int)
        w_ring_pix = np.empty(noise.npix, dtype=np.float64)
        for r in range(len(nphi)):
            w_ring_pix[rs[r]:rs[r] + nphi[r]] = W_P[r] / nphi[r]
        trP = 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])
        hole_pix = np.flatnonzero(_hole_pixels(noise, trP)[0] & (w_ring_pix > 0))
        f_hole = float(np.sum(noise.wpix[hole_pix])) / (4.0 * np.pi)
        if len(hole_pix) == 0 or f_hole > 0.10 or len(hole_pix) > 80000:
            return
        if noise.nside is not None and len(hole_pix) > max_hole_modes_P and max_hole_modes_P >= 100:
            dwQ = np.maximum(w_ring_pix - noise.ninv_P[0], 0.0)
            dwU = np.maximum(w_ring_pix - noise.ninv_P[2], 0.0)
            kl = _build_kl_hole_basis(noise, hole_pix, 0.5 * (dwQ + dwU), w_ring_pix, sE ** 2, self.l_mb_E,
                                      max_modes=max_hole_modes_P)
            if kl is not None:
                self._build_hole_woodbury_kl_P(noise, hole_pix, dwQ, dwU, sE, sB, kl)
                return
        groups = []
        if len(hole_pix) <= max_hole_modes_P:
            for p in hole_pix:
                groups.append(np.array([p]))
        elif noise.nside is not None:
            nest = _hole_nest_keys(noise.nside, hole_pix)[0]
            shift = 2
            while True:
                keys = nest >> shift
                uniq = np.unique(keys)
                if len(uniq) <= max_hole_modes_P or shift >= 14:
                    break
                shift += 2
            for u in uniq:
                groups.append(hole_pix[keys == u])
        else:
            for g in np.array_split(hole_pix, max_hole_modes_P):
                if len(g):
                    groups.append(g)
        mh = len(groups)
        if noise.nside is not None:
            ang = ducc0.healpix.Healpix_Base(noise.nside, "RING").pix2ang(hole_pix)
        else:
            th_all, ph_all = _pixel_angles(noise.geom)
            ang = np.column_stack([th_all[hole_pix], ph_all[hole_pix]])
        ang = np.ascontiguousarray(ang, dtype=np.float64)
        loc_map = np.full(noise.npix, -1, dtype=int)
        loc_map[hole_pix] = np.arange(len(hole_pix))
        # Restrict spin-2 hole Woodbury to E (GRAD_ONLY): because _RingBlockPrecond drops the E-B off-diagonal
        # ring coupling A_EB, coupling B into U_P makes I - U_P^T diag(A_EE^-1, A_BB^-1) U_P indefinite when C^BB > 0;
        # pure-E U_E satisfies U_E U_E^T <= A_EE - I identically, guaranteeing K_P > 0 always.
        l_E, lmb, nt = self.l_mb_E, self.l_mb, noise.nthreads
        lmb_P = l_E
        lidx_P = _alm_l(lmb_P)
        bP_P = noise.beam_P[:lmb_P + 1][lidx_P]
        S_P = self.S.table[:lmb_P + 1]
        nalm_P = len(lidx_P)
        iE = 1 if "T" in self.fields else 0
        delta_w_Q = np.maximum(w_ring_pix - noise.ninv_P[0], 0.0)
        delta_w_U = np.maximum(w_ring_pix - noise.ninv_P[2], 0.0)
        grp_id = np.empty(len(hole_pix), dtype=int)
        pix_wt_Q = np.empty(len(hole_pix), dtype=np.float64)
        pix_wt_U = np.empty(len(hole_pix), dtype=np.float64)
        for j, g in enumerate(groups):
            li_g = loc_map[g]
            grp_id[li_g] = j
            inv_sq = 1.0 / np.sqrt(len(g))
            pix_wt_Q[li_g] = np.sqrt(delta_w_Q[g]) * inv_sq
            pix_wt_U[li_g] = np.sqrt(delta_w_U[g]) * inv_sq

        S_e_cols = [S_P[:, i, iE][lidx_P] if np.any(S_P[:, i, iE]) else None for i in range(self.nf)]
        sub_P = (lmb_P < lmb)
        keep_P = (self._lidx_mb <= lmb_P) if sub_P else None

        def apply_UP_T(x_mb):
            e_alm = np.zeros(nalm_P, dtype=np.complex128)
            for i, sc in enumerate(S_e_cols):
                if sc is not None:
                    xi = x_mb[i, keep_P] if sub_P else x_mb[i]
                    e_alm += sc * xi
            e_alm *= bP_P
            qu_h = ducc0.sht.synthesis_general(
                alm=np.ascontiguousarray(e_alm[None], dtype=np.complex128),
                spin=2, lmax=lmb_P, loc=ang, epsilon=1e-11, nthreads=nt, mode="GRAD_ONLY",
            )
            rQ = np.bincount(grp_id, weights=pix_wt_Q * qu_h[0], minlength=mh)
            rU = np.bincount(grp_id, weights=pix_wt_U * qu_h[1], minlength=mh)
            return np.concatenate([rQ, rU])

        def apply_UP(sol):
            pix_Q = sol[:mh][grp_id] * pix_wt_Q
            pix_U = sol[mh:][grp_id] * pix_wt_U
            qu_in = np.ascontiguousarray(np.stack([pix_Q, pix_U]), dtype=np.float64)
            e_h = ducc0.sht.adjoint_synthesis_general(
                map=qu_in, spin=2, lmax=lmb_P, loc=ang, epsilon=1e-11, nthreads=nt, mode="GRAD_ONLY",
            )[0] * bP_P
            out = np.zeros((self.nf, len(self._lidx_mb)), dtype=np.complex128)
            for i, sc in enumerate(S_e_cols):
                if sc is not None:
                    if sub_P:
                        out[i, keep_P] += sc * e_h
                    else:
                        out[i] += sc * e_h
            return out

        th_h, ph_h = ang[:, 0], ang[:, 1]
        nhp = len(hole_pix)
        grouped = mh < nhp
        th_u, inv_th = np.unique(th_h, return_inverse=True)
        nu = len(th_u)
        x = np.cos(th_u)
        sinth = np.sqrt(np.maximum(1.0 - x * x, 1e-300))
        inv_s2 = 1.0 / np.maximum(sinth * sinth, 1e-300)
        log_sin = np.log(sinth)
        c_ph, s_ph = np.cos(ph_h), np.sin(ph_h)
        m_arr = np.arange(lmb_P + 1, dtype=np.float64)
        log_pref = 0.5 * (
            np.log((2.0 * m_arr + 1.0) / (4.0 * np.pi))
            + gammaln(m_arr + 0.5) - 0.5 * np.log(np.pi) - gammaln(m_arr + 1.0)
        )
        K = np.eye(2 * mh, dtype=np.float64)
        dsyrk = scipy.linalg.blas.dsyrk

        def _solve_P_m(chols, m_i, rhs_m):
            cf = chols[m_i]
            if cf is None:
                return rhs_m
            if self.ns_sym_P:
                fe, fo = cf
                Ye = _hodlr_apply_Linv(fe, rhs_m[0::2])
                if fo is not None:
                    Yo = _hodlr_apply_Linv(fo, rhs_m[1::2])
                    return np.vstack([Ye, Yo])
                return Ye
            return _hodlr_apply_Linv(cf, rhs_m)

        def _hole_worker_P(m_start, m_end):
            K_loc = np.asfortranarray(np.zeros((2 * mh, 2 * mh), dtype=np.float64))
            cm_w = np.cos(m_start * ph_h)
            sm_w = np.sin(m_start * ph_h)
            c_sz = 32
            xv = x[:, None]
            inv_s2_v = inv_s2[:, None]
            for m0 in range(m_start, m_end, c_sz):
                m1 = min(m_end, m0 + c_sz)
                mvals = np.arange(m0, m1, dtype=int)
                nm = len(mvals)
                lp = log_pref[mvals][None, :] + log_sin[:, None] * mvals[None, :]
                sc = np.where(lp < -650.0, np.clip(-500.0 - lp, 0.0, 680.0), 0.0)
                p_mm = np.where(lp > -1180.0, np.exp(np.maximum(lp + sc, -700.0)), 0.0)
                sgn = np.where((mvals % 2) == 1, -1.0, 1.0)[None, :]
                p_mm = sgn * p_mm
                exp_nsc = np.exp(-sc)
                L0 = np.zeros((lmb_P + 1 - m0, nu, nm), dtype=np.float64)
                p_prev2 = np.zeros((nu, nm), dtype=np.float64)
                p_prev1 = np.zeros((nu, nm), dtype=np.float64)
                for l in range(m0, lmb_P + 1):
                    act = mvals <= l
                    is_mm = (mvals == l)
                    if np.any(is_mm):
                        L0[l - m0, :, is_mm] = p_mm[:, is_mm].T
                        p_prev1[:, is_mm] = p_mm[:, is_mm]
                    step = act & (~is_mm)
                    if np.any(step):
                        ms = mvals[step].astype(np.float64)
                        c1 = np.sqrt((4.0 * l * l - 1.0) / (l * l - ms * ms))
                        lm1 = l - 1.0
                        denom = np.where(lm1 > ms, lm1 * lm1 - ms * ms, 1.0)
                        denom_4 = np.where(lm1 > ms, 4.0 * lm1 * lm1 - 1.0, 1.0)
                        inv_c_prev = np.where(lm1 > ms, np.sqrt(denom / denom_4), 0.0)
                        cur = c1[None, :] * (xv * p_prev1[:, step] - inv_c_prev * p_prev2[:, step])
                        L0[l - m0, :, step] = cur.T
                        p_prev2[:, step] = p_prev1[:, step]
                        p_prev1[:, step] = cur
                Fp = np.zeros_like(L0)
                Fm = np.zeros_like(L0)
                for l in range(max(m0, 2), lmb_P + 1):
                    act = mvals <= l
                    if not np.any(act):
                        continue
                    ms = mvals[act].astype(np.float64)[None, :]
                    norm = 1.0 / np.sqrt((l - 1.0) * l * (l + 1.0) * (l + 2.0))
                    Y_l = L0[l - m0][:, act]
                    Y_lm1 = L0[l - 1 - m0][:, act] if l - 1 >= m0 else np.zeros_like(Y_l)
                    c_lm1 = np.sqrt(((2.0 * l + 1.0) / (2.0 * l - 1.0)) * np.maximum(l * l - ms * ms, 0.0))
                    fp = norm * ((2.0 * (ms * ms - l) * inv_s2_v - l * (l - 1.0)) * Y_l + 2.0 * c_lm1 * (xv * inv_s2_v) * Y_lm1)
                    fm = norm * (2.0 * ms * inv_s2_v) * ((l - 1.0) * xv * Y_l - c_lm1 * Y_lm1)
                    Fp[l - m0, :, act] = fp.T
                    Fm[l - m0, :, act] = fm.T

                for j, m in enumerate(range(m0, m1)):
                    if m > m_start:
                        cm_new = cm_w * c_ph - sm_w * s_ph
                        sm_w = sm_w * c_ph + cm_w * s_ph
                        cm_w = cm_new
                    e_sc = exp_nsc[inv_th, j]
                    wq = pix_wt_Q * e_sc
                    wu = pix_wt_U * e_sc
                    if grouped:
                        if m == 0:
                            W0q = np.zeros((nu, mh), dtype=np.float64)
                            np.add.at(W0q, (inv_th, grp_id), wq)
                        else:
                            Wqc = np.zeros((nu, mh), dtype=np.float64)
                            Wqs = np.zeros((nu, mh), dtype=np.float64)
                            Wuc = np.zeros((nu, mh), dtype=np.float64)
                            Wus = np.zeros((nu, mh), dtype=np.float64)
                            np.add.at(Wqc, (inv_th, grp_id), wq * cm_w)
                            np.add.at(Wqs, (inv_th, grp_id), wq * sm_w)
                            np.add.at(Wuc, (inv_th, grp_id), wu * cm_w)
                            np.add.at(Wus, (inv_th, grp_id), wu * sm_w)

                    # ducc0 spin-2 signs (GRAD_ONLY / pure E): Q = -E*Fp, U = +E*Fm_s
                    if m <= l_E:
                        l_start, nl = self.m_dims_E[m]
                        if nl > 0:
                            sl = slice(l_start - m0, l_E + 1 - m0)
                            Yp = _solve_P_m(self.chols_E, m, Fp[sl, :, j] * sE[l_start:l_E + 1, None])
                            if m == 0:
                                Y0 = np.zeros((Yp.shape[0], 2 * mh), dtype=np.float64)
                                Y0[:, :mh] = (Yp @ W0q) if grouped else (Yp[:, inv_th] * wq[None, :])
                                K_loc = dsyrk(-1.0, Y0, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
                            else:
                                Ym = _solve_P_m(self.chols_E, m, Fm[sl, :, j] * sE[l_start:l_E + 1, None])
                                Y1 = np.empty((Yp.shape[0], 2 * mh), dtype=np.float64)
                                Y2 = np.empty((Yp.shape[0], 2 * mh), dtype=np.float64)
                                if grouped:
                                    Y1[:, :mh] = Yp @ Wqc
                                    Y1[:, mh:] = -(Ym @ Wus)
                                    Y2[:, :mh] = -(Yp @ Wqs)
                                    Y2[:, mh:] = -(Ym @ Wuc)
                                else:
                                    Y1[:, :mh] = Yp[:, inv_th] * (wq * cm_w)[None, :]
                                    Y1[:, mh:] = -(Ym[:, inv_th] * (wu * sm_w)[None, :])
                                    Y2[:, :mh] = -(Yp[:, inv_th] * (wq * sm_w)[None, :])
                                    Y2[:, mh:] = -(Ym[:, inv_th] * (wu * cm_w)[None, :])
                                K_loc = dsyrk(-2.0, Y1, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
                                K_loc = dsyrk(-2.0, Y2, beta=1.0, c=K_loc, trans=1, lower=0, overwrite_c=True)
            return K_loc

        n_w = max(1, int(nt))
        with _blas_single_thread():
            if n_w > 1 and lmb_P >= 32:
                blk = max(16, (lmb_P + 1) // (4 * n_w))
                ranges = [(s, min(lmb_P + 1, s + blk)) for s in range(0, lmb_P + 1, blk)]
                for Kl in _get_ring_pool(n_w).map(lambda r: _hole_worker_P(r[0], r[1]), ranges):
                    K += Kl
            else:
                K += _hole_worker_P(0, lmb_P + 1)

        iu = np.triu_indices(2 * mh, 1)
        K[iu[1], iu[0]] = K[iu]
        cf, K_inv = _invert_hole_K(K)
        self._hole_P_data = (apply_UP_T, apply_UP, cf, K_inv)

    def _build_hole_woodbury_kl_P(self, noise, hole_pix, dwQ, dwU, sE, sB, kl):
        """Per-hole Karhunen-Loeve low-rank pure-E spin-2 (Q, U) Woodbury with colatitude-overlap coupled SPD clusters."""
        from scipy.special import gammaln
        from scipy.sparse import csr_matrix
        holes, mhP, ang = kl
        holes, cluster_ranges = _group_holes_by_ring_overlap(holes, ang, self.ns_sym_P)
        l_E, lmb, nt = self.l_mb_E, self.l_mb, max(1, int(noise.nthreads))
        lmb_P = l_E
        swQ = np.sqrt(dwQ[hole_pix])
        swU = np.sqrt(dwU[hole_pix])
        hole_dataP = []
        off = 0
        for loc, Q_h in holes:
            k_h = Q_h.shape[1]
            tQQ = np.ascontiguousarray(swQ[loc, None] * Q_h, dtype=np.float64)
            tQU = np.ascontiguousarray(swU[loc, None] * Q_h, dtype=np.float64)
            hole_dataP.append((loc, off, off + k_h, tQQ, tQU))
            off += k_h

        lidx_P = _alm_l(lmb_P)
        bP_P = noise.beam_P[:lmb_P + 1][lidx_P]
        S_P = self.S.table[:lmb_P + 1]
        nalm_P = len(lidx_P)
        iE = 1 if "T" in self.fields else 0
        S_e_cols = [S_P[:, i, iE][lidx_P] if np.any(S_P[:, i, iE]) else None for i in range(self.nf)]
        sub_P = (lmb_P < lmb)
        keep_P = (self._lidx_mb <= lmb_P) if sub_P else None

        def apply_UP_T(x_mb):
            e_alm = np.zeros(nalm_P, dtype=np.complex128)
            for i, sc in enumerate(S_e_cols):
                if sc is not None:
                    e_alm += sc * (x_mb[i, keep_P] if sub_P else x_mb[i])
            e_alm *= bP_P
            qu_h = ducc0.sht.synthesis_general(
                alm=np.ascontiguousarray(e_alm[None], dtype=np.complex128),
                spin=2, lmax=lmb_P, loc=ang, epsilon=1e-11, nthreads=nt, mode="GRAD_ONLY",
            )
            rhs = np.empty(2 * mhP, dtype=np.float64)
            for loc, o0, o1, tQQ, tQU in hole_dataP:
                rhs[o0:o1] = tQQ.T @ qu_h[0, loc]
                rhs[mhP + o0:mhP + o1] = tQU.T @ qu_h[1, loc]
            return rhs

        def apply_UP(sol):
            pix_Q = np.zeros(len(hole_pix), dtype=np.float64)
            pix_U = np.zeros(len(hole_pix), dtype=np.float64)
            for loc, o0, o1, tQQ, tQU in hole_dataP:
                pix_Q[loc] = tQQ @ sol[o0:o1]
                pix_U[loc] = tQU @ sol[mhP + o0:mhP + o1]
            qu_in = np.ascontiguousarray(np.stack([pix_Q, pix_U]), dtype=np.float64)
            e_h = ducc0.sht.adjoint_synthesis_general(
                map=qu_in, spin=2, lmax=lmb_P, loc=ang, epsilon=1e-11, nthreads=nt, mode="GRAD_ONLY",
            )[0] * bP_P
            out = np.zeros((self.nf, len(self._lidx_mb)), dtype=np.complex128)
            for i, sc in enumerate(S_e_cols):
                if sc is not None:
                    if sub_P:
                        out[i, keep_P] += sc * e_h
                    else:
                        out[i] += sc * e_h
            return out

        th_h, ph_h = ang[:, 0], ang[:, 1]
        th_u, inv_th = np.unique(th_h, return_inverse=True)
        nu = len(th_u)
        x = np.cos(th_u)
        sinth = np.sqrt(np.maximum(1.0 - x * x, 1e-300))
        inv_s2 = 1.0 / np.maximum(sinth * sinth, 1e-300)
        log_sin = np.log(sinth)
        c_ph, s_ph = np.cos(ph_h), np.sin(ph_h)
        m_arr = np.arange(lmb_P + 1, dtype=np.float64)
        log_pref = 0.5 * (
            np.log((2.0 * m_arr + 1.0) / (4.0 * np.pi))
            + gammaln(m_arr + 0.5) - 0.5 * np.log(np.pi) - gammaln(m_arr + 1.0)
        )
        sp_PQ = _build_hole_sparse_proj(hole_dataP, 3, inv_th, nu, mhP)
        sp_PU = _build_hole_sparse_proj(hole_dataP, 4, inv_th, nu, mhP)
        dsyrk = scipy.linalg.blas.dsyrk

        def _solve_P_m(chols, m_i, rhs_m):
            cf = chols[m_i]
            if cf is None:
                return rhs_m
            if self.ns_sym_P:
                fe, fo = cf
                Ye = _hodlr_apply_Linv(fe, rhs_m[0::2])
                if fo is not None:
                    Yo = _hodlr_apply_Linv(fo, rhs_m[1::2])
                    return np.vstack([Ye, Yo])
                return Ye
            return _hodlr_apply_Linv(cf, rhs_m)

        def _workerP(m_start, m_end):
            K_blks = [np.asfortranarray(np.zeros((2 * (c1 - c0), 2 * (c1 - c0)), dtype=np.float64))
                      for c0, c1 in cluster_ranges]
            cm_w = np.cos(m_start * ph_h)
            sm_w = np.sin(m_start * ph_h)
            c_sz = 32
            xv = x[:, None]
            inv_s2_v = inv_s2[:, None]
            pq, vq, rq, ipq, ixq = sp_PQ
            pu, vu, ru, ipu, ixu = sp_PU
            for m0 in range(m_start, m_end, c_sz):
                m1 = min(m_end, m0 + c_sz)
                mvals = np.arange(m0, m1, dtype=int)
                nm = len(mvals)
                lp = log_pref[mvals][None, :] + log_sin[:, None] * mvals[None, :]
                sc = np.where(lp < -650.0, np.clip(-500.0 - lp, 0.0, 680.0), 0.0)
                p_mm = np.where(lp > -1180.0, np.exp(np.maximum(lp + sc, -700.0)), 0.0)
                sgn = np.where((mvals % 2) == 1, -1.0, 1.0)[None, :]
                p_mm = sgn * p_mm
                exp_nsc = np.exp(-sc)
                L0 = np.zeros((lmb_P + 1 - m0, nu, nm), dtype=np.float64)
                p_prev2 = np.zeros((nu, nm), dtype=np.float64)
                p_prev1 = np.zeros((nu, nm), dtype=np.float64)
                for l in range(m0, lmb_P + 1):
                    act = mvals <= l
                    is_mm = (mvals == l)
                    if np.any(is_mm):
                        L0[l - m0, :, is_mm] = p_mm[:, is_mm].T
                        p_prev1[:, is_mm] = p_mm[:, is_mm]
                    step = act & (~is_mm)
                    if np.any(step):
                        ms = mvals[step].astype(np.float64)
                        c1 = np.sqrt((4.0 * l * l - 1.0) / (l * l - ms * ms))
                        lm1 = l - 1.0
                        denom = np.where(lm1 > ms, lm1 * lm1 - ms * ms, 1.0)
                        denom_4 = np.where(lm1 > ms, 4.0 * lm1 * lm1 - 1.0, 1.0)
                        inv_c_prev = np.where(lm1 > ms, np.sqrt(denom / denom_4), 0.0)
                        cur = c1[None, :] * (xv * p_prev1[:, step] - inv_c_prev * p_prev2[:, step])
                        L0[l - m0, :, step] = cur.T
                        p_prev2[:, step] = p_prev1[:, step]
                        p_prev1[:, step] = cur
                Fp = np.zeros_like(L0)
                Fm = np.zeros_like(L0)
                for l in range(max(m0, 2), lmb_P + 1):
                    act = mvals <= l
                    if not np.any(act):
                        continue
                    ms = mvals[act].astype(np.float64)[None, :]
                    norm = 1.0 / np.sqrt((l - 1.0) * l * (l + 1.0) * (l + 2.0))
                    Y_l = L0[l - m0][:, act]
                    Y_lm1 = L0[l - 1 - m0][:, act] if l - 1 >= m0 else np.zeros_like(Y_l)
                    c_lm1 = np.sqrt(((2.0 * l + 1.0) / (2.0 * l - 1.0)) * np.maximum(l * l - ms * ms, 0.0))
                    fp = norm * ((2.0 * (ms * ms - l) * inv_s2_v - l * (l - 1.0)) * Y_l + 2.0 * c_lm1 * (xv * inv_s2_v) * Y_lm1)
                    fm = norm * (2.0 * ms * inv_s2_v) * ((l - 1.0) * xv * Y_l - c_lm1 * Y_lm1)
                    Fp[l - m0, :, act] = fp.T
                    Fm[l - m0, :, act] = fm.T
                for j, m in enumerate(range(m0, m1)):
                    if m > m_start:
                        cm_new = cm_w * c_ph - sm_w * s_ph
                        sm_w = sm_w * c_ph + cm_w * s_ph
                        cm_w = cm_new
                    esc = exp_nsc[inv_th, j]
                    l_start, nl = self.m_dims_E[m]
                    if nl <= 0:
                        continue
                    sl = slice(l_start - m0, l_E + 1 - m0)
                    Yp = _solve_P_m(self.chols_E, m, Fp[sl, :, j] * sE[l_start:l_E + 1, None])
                    YpT = np.ascontiguousarray(Yp.T)
                    if m == 0:
                        W0qT = csr_matrix((np.add.reduceat(esc[pq] * vq, rq), ixq, ipq), shape=(mhP, nu))
                        Y0T = W0qT @ YpT
                        for bi, (c0, c1) in enumerate(cluster_ranges):
                            nc = c1 - c0
                            Y0c = np.zeros((Yp.shape[0], 2 * nc), dtype=np.float64)
                            Y0c[:, :nc] = Y0T[c0:c1].T
                            K_blks[bi] = dsyrk(-1.0, Y0c, beta=1.0, c=K_blks[bi], trans=1, lower=0, overwrite_c=True)
                    else:
                        Ym = _solve_P_m(self.chols_E, m, Fm[sl, :, j] * sE[l_start:l_E + 1, None])
                        YmT = np.ascontiguousarray(Ym.T)
                        ec = esc * cm_w
                        es = esc * sm_w
                        Yqc = csr_matrix((np.add.reduceat(ec[pq] * vq, rq), ixq, ipq), shape=(mhP, nu)) @ YpT
                        Yqs = csr_matrix((np.add.reduceat(es[pq] * vq, rq), ixq, ipq), shape=(mhP, nu)) @ YpT
                        Yuc = csr_matrix((np.add.reduceat(ec[pu] * vu, ru), ixu, ipu), shape=(mhP, nu)) @ YmT
                        Yus = csr_matrix((np.add.reduceat(es[pu] * vu, ru), ixu, ipu), shape=(mhP, nu)) @ YmT
                        for bi, (c0, c1) in enumerate(cluster_ranges):
                            nc = c1 - c0
                            Y1c = np.empty((Yp.shape[0], 2 * nc), dtype=np.float64)
                            Y2c = np.empty((Yp.shape[0], 2 * nc), dtype=np.float64)
                            Y1c[:, :nc] = Yqc[c0:c1].T
                            Y1c[:, nc:] = -(Yus[c0:c1].T)
                            Y2c[:, :nc] = -(Yqs[c0:c1].T)
                            Y2c[:, nc:] = -(Yuc[c0:c1].T)
                            K_blks[bi] = dsyrk(-2.0, Y1c, beta=1.0, c=K_blks[bi], trans=1, lower=0, overwrite_c=True)
                            K_blks[bi] = dsyrk(-2.0, Y2c, beta=1.0, c=K_blks[bi], trans=1, lower=0, overwrite_c=True)
            return K_blks

        K_blksP = [np.eye(2 * (c1 - c0), dtype=np.float64) for c0, c1 in cluster_ranges]
        with _blas_single_thread():
            if nt > 1 and lmb_P >= 32:
                blk = max(16, (lmb_P + 1) // (4 * nt))
                ranges = [(s, min(lmb_P + 1, s + blk)) for s in range(0, lmb_P + 1, blk)]
                for K_loc in _get_ring_pool(nt).map(lambda r: _workerP(r[0], r[1]), ranges):
                    for bi in range(len(K_blksP)):
                        K_blksP[bi] += K_loc[bi]
            else:
                K_loc = _workerP(0, lmb_P + 1)
                for bi in range(len(K_blksP)):
                    K_blksP[bi] += K_loc[bi]

        K_solversP = []
        for (c0, c1), Kb in zip(cluster_ranges, K_blksP):
            dk = 2 * (c1 - c0)
            iu = np.triu_indices(dk, 1)
            Kb[iu[1], iu[0]] = Kb[iu]
            cf_b, ki_b = _invert_hole_K(Kb)
            K_solversP.append((c0, c1, cf_b, ki_b))

        def apply_KinvP(rhs):
            out = np.empty_like(rhs)
            for c0, c1, cf_b, ki_b in K_solversP:
                nc = c1 - c0
                rc = np.concatenate([rhs[c0:c1], rhs[mhP + c0:mhP + c1]])
                sc_ = scipy.linalg.cho_solve(cf_b, rc) if cf_b is not None else (ki_b @ rc)
                out[c0:c1] = sc_[:nc]
                out[mhP + c0:mhP + c1] = sc_[nc:]
            return out

        self._hole_P_data = (apply_UP_T, apply_UP, None, apply_KinvP)

    def _apply_lmb_batch(self, R_mb):
        """Apply ring-block + hole Woodbury preconditioner to a batch R_mb of shape (K, nf, nalm_mb)."""
        K = R_mb.shape[0]
        X0 = self._apply_mblock_batch(R_mb)
        X_out = X0
        has_T_mf = (self._hole_mode == "matfree")
        has_P_h = (self._hole_P_data is not None)
        if self._hole_mode == "dense":
            U_real, MU_flat, wt_f, cf, K_inv = self._hole_data
            X_out = X0.copy()
            for k in range(K):
                xf = X0[k].ravel()
                xr = np.concatenate([xf.real * wt_f, xf.imag * wt_f])
                rhs = U_real @ xr
                sol = scipy.linalg.cho_solve(cf, rhs) if cf is not None else (K_inv @ rhs)
                X_out[k] += (sol @ MU_flat).reshape(X0[k].shape)
        if has_T_mf or has_P_h:
            corr_batch = np.zeros_like(X0)
            if has_T_mf:
                apply_U_T, apply_U, cf, K_inv = self._hole_data
                for k in range(K):
                    rhs = apply_U_T(X0[k])
                    if cf is not None:
                        sol = scipy.linalg.cho_solve(cf, rhs)
                    elif callable(K_inv):
                        sol = K_inv(rhs)
                    else:
                        sol = K_inv @ rhs
                    corr_batch[k] += apply_U(sol)
            if has_P_h:
                apply_UP_T, apply_UP, cf_P, K_P_inv = self._hole_P_data
                for k in range(K):
                    rhs_p = apply_UP_T(X0[k])
                    if cf_P is not None:
                        sol_p = scipy.linalg.cho_solve(cf_P, rhs_p)
                    elif callable(K_P_inv):
                        sol_p = K_P_inv(rhs_p)
                    else:
                        sol_p = K_P_inv @ rhs_p
                    corr_batch[k] += apply_UP(sol_p)
            # Exploit exact decoupling under T_mat: T-only holes are identically zero on E/B in decoupled space,
            # and P-only holes are identically zero on T in decoupled space!
            act = None
            if has_T_mf and not has_P_h:
                act = ("T",)
            elif has_P_h and not has_T_mf:
                act = ("E",)
            X_out = X_out + self._apply_mblock_batch(corr_batch, active_fields=act)
        return X_out

    def _apply_lmb(self, rmb):
        return self._apply_lmb_batch(rmb[None])[0]

    def apply_dat_batch(self, R_dat, M_iso_dat=None):
        """Apply preconditioner to a batch of harmonic vectors R_dat (K, nf, nalm_dat)."""
        if not self.active:
            return np.stack([M_iso_dat(r) if M_iso_dat is not None else r for r in R_dat])
        if self.ld == self.l_mb:
            return self._apply_lmb_batch(R_dat)
        R_mb = np.stack([np.stack([_cut(a, self.l_mb) for a in r]) for r in R_dat])
        X_mb = self._apply_lmb_batch(R_mb)
        out = np.stack([M_iso_dat(r) if M_iso_dat is not None else r.copy() for r in R_dat])
        keep_mb = _alm_l(self.ld) <= self.l_mb
        out[:, :, keep_mb] = X_mb
        return out

    def apply_batch(self, R_batch):
        """Apply preconditioner to a batch R_batch (K, nf, nalm_unl) in a single batched HODLR pass."""
        if not self.active:
            return np.stack([self.M_iso(r) for r in R_batch])
        if self.lu == self.l_mb:
            return self._apply_lmb_batch(R_batch)
        R_mb = np.stack([np.stack([_cut(a, self.l_mb) for a in r]) for r in R_batch])
        X_mb = self._apply_lmb_batch(R_mb)
        out = np.stack([self.M_iso(r) for r in R_batch])
        keep_mb = _alm_l(self.lu) <= self.l_mb
        out[:, :, keep_mb] = X_mb
        return out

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

    def __init__(self, op, noise, C, fields, M_iso=None, axes=None, l_mb_max=None):
        self.op, self.noise, self.fields = op, noise, fields
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        self.ld, self.lu = ld, lu
        C_arr = np.asarray(C, float)
        self.l_mb = _auto_l_mb(noise, C_arr, fields, ld, l_mb_max)
        lmb = self.l_mb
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

        # Build blended conditional azimuthal ring-block preconditioner for each axis using 1D ring weights
        sharp = _is_mask_sharp(noise)
        ff = 0.50 if sharp else 0.40
        th_p, ph_p = _pixel_angles(noise.geom)
        Vp = np.column_stack([np.sin(th_p) * np.cos(ph_p), np.sin(th_p) * np.sin(ph_p), np.cos(th_p)])
        del th_p, ph_p
        w_ref = (noise.ninv_T if "T" in fields else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) / noise.wpix
        w_pos = w_ref[w_ref > 1e-6 * float(np.max(w_ref))]
        interior = w_ref > 0.4 * float(np.median(w_pos)) if len(w_pos) else np.zeros(noise.npix, dtype=bool)

        nring_gl = 2 * lmb + 4
        theta_gl, wg_gl = gl_nodes(nring_gl)
        gl_ring_w = 2.0 * np.pi * wg_gl

        nbin_m = min(128, max(32, 2 * (noise.nside or 64)))
        edges_m = np.linspace(0.0, np.pi, nbin_m + 1)
        m_int = []
        for ax in self.axes:
            th_r = np.arccos(np.clip(Vp @ ax, -1.0, 1.0))
            b_idx = np.clip(np.searchsorted(edges_m, th_r) - 1, 0, nbin_m - 1)
            has_int = np.bincount(b_idx, weights=interior.astype(float), minlength=nbin_m) > 0
            m_int.append(has_int[b_idx])

        self.Bs = []
        for k, ax in enumerate(self.axes):
            other_ok = np.ones(noise.npix, dtype=bool)
            for j in range(len(self.axes)):
                if j != k:
                    other_ok &= m_int[j]
            beta = float(np.arccos(np.clip(ax[2], -1.0, 1.0)))
            if beta < np.radians(0.5):
                theta_z = noise.geom["theta"]
                nphi = noise.geom["nphi"].astype(int)
                rs = noise.geom["ringstart"].astype(int)

                def make_z_rings(ninv):
                    dens = ninv / noise.wpix
                    out = np.empty(len(nphi), dtype=np.float64)
                    for r in range(len(nphi)):
                        sl = slice(rs[r], rs[r] + nphi[r])
                        sel = other_ok[sl]
                        val_avg = float(np.sum(ninv[sl][sel]) / np.sum(noise.wpix[sl][sel])) if np.any(sel) else 0.0
                        val_max = float(np.max(dens[sl]))
                        out[r] = max(val_avg, ff * val_max) * float(np.sum(noise.wpix[sl]))
                    return out

                WT_k = make_z_rings(noise.ninv_T) if "T" in fields else None
                WP_k = make_z_rings(0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) if "E" in fields else None
                self.Bs.append(_RingBlockPrecond(
                    self.op_d, noise, C_arr[:ld + 1], fields, self.M_iso_d,
                    l_mb_max=l_mb_max, auto_rotate=False, hole_correction=False,
                    _ring_override=(theta_z, WT_k, WP_k),
                ))
            else:
                th_r = np.arccos(np.clip(Vp @ ax, -1.0, 1.0))
                r_idx = np.clip(np.searchsorted(theta_gl, th_r), 0, nring_gl - 1)
                r_prev = np.maximum(r_idx - 1, 0)
                r_idx = np.where(np.abs(th_r - theta_gl[r_prev]) < np.abs(th_r - theta_gl[r_idx]), r_prev, r_idx)

                def make_gl_rings(ninv):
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
                    return val * gl_ring_w

                WT_k = make_gl_rings(noise.ninv_T) if "T" in fields else None
                WP_k = make_gl_rings(0.5 * (noise.ninv_P[0] + noise.ninv_P[2])) if "E" in fields else None
                Mk = _RingBlockPrecond(
                    self.op_d, noise, C_arr[:ld + 1], fields, self.M_iso_d,
                    l_mb_max=l_mb_max, auto_rotate=False, hole_correction=False,
                    _ring_override=(theta_gl, WT_k, WP_k),
                )
                alpha = float(np.arctan2(ax[1], ax[0]))
                Mk.euler = (-alpha, -beta, 0.0)
                self.Bs.append(Mk)
        del Vp, m_int, interior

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
        nt = noise.nthreads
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
        n_per_c = sum(1 if m == 0 else 2 for m, _, _ in modes_z)
        while n_per_c * nc > max_corner_total and R_deg > 1.5:
            R_deg *= 0.8
            modes_z = _cap_slepian_modes_z(l_c, np.radians(R_deg), thresh=0.30)
            n_per_c = sum(1 if m == 0 else 2 for m, _, _ in modes_z)

        s2_l = np.sum(inv_S_col0 ** 2, axis=1)
        m_starts = np.zeros(l_c + 2, dtype=int)
        for m in range(l_c + 1):
            m_starts[m + 1] = m_starts[m] + (l_c + 1 - m)

        # 1. Coarse low-l modes (2 <= l <= lc_coarse)
        coarse_info = []
        if lc_coarse >= 2:
            for k in range(nalm_c):
                if 2 <= li[k] <= lc_coarse:
                    nu = float(np.sqrt(s2_l[li[k]]))
                    if nu > 1e-12:
                        for ph in ((1.0,) if mi[k] == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
                            coarse_info.append((k, ph, 1.0 / nu))
        n_coarse = len(coarse_info)

        # 2. North-pole corner Slepian modes (zeroing l <= lc_coarse and normalizing by s2_l is rotationally invariant)
        z_modes_norm = []
        for m, _, vl in modes_z:
            l_start = max(m, 2)
            vl_c = vl.copy()
            if lc_coarse >= l_start:
                vl_c[:lc_coarse + 1 - l_start] = 0.0
            nu = float(np.sqrt(np.dot(vl_c * vl_c, s2_l[l_start:l_c + 1])))
            if nu > 1e-12:
                z_modes_norm.append((m, l_start, vl_c / nu))
        n_per_corner = sum(1 if m == 0 else 2 for m, _, _ in z_modes_norm)
        n_tot = n_coarse + nc * n_per_corner
        if n_tot == 0:
            return None, 0

        corner_angles = []
        for c_vec in corners:
            c = np.asarray(c_vec, float)
            c = c / np.linalg.norm(c)
            beta = float(np.arccos(np.clip(c[2], -1.0, 1.0)))
            alpha = float(np.arctan2(c[1], c[0]))
            corner_angles.append((alpha, beta, beta > 1e-10))

        # 3. Project noise.ninv_T once onto exact GL(4*l_c, 2*l_c) when fine grid is larger (nside-independent assembly)
        n_gl_est = (2 * l_c + 1) * (4 * l_c + 1)
        if noise.npix <= n_gl_est:
            eval_geom = noise.geom
            w_eval = noise.ninv_T
        else:
            gl = GLGrid(4 * l_c, 2 * l_c, nthreads=nt)
            alm_w = ducc0.sht.adjoint_synthesis(
                map=np.ascontiguousarray(noise.ninv_T, dtype=np.float64)[None],
                spin=0, lmax=2 * l_c, nthreads=nt, **noise.geom,
            )[0]
            w_eval = ducc0.sht.synthesis(alm=alm_w[None], spin=0, lmax=2 * l_c, nthreads=nt, **gl.geom)[0] * gl.wpix
            eval_geom = gl.geom

        # 4. Assemble Ac corner-by-corner (< 60 MB temp RAM, ~2 MB persistent RAM via matrix-free apply_Bc)
        Ac = np.zeros((n_tot, n_tot), dtype=np.float64)
        wt1 = np.sqrt(np.where(mi == 0, 1.0, 2.0))
        w_s2 = np.concatenate([s2_l[li], s2_l[li]])

        if n_coarse > 0:
            Ac[np.arange(n_coarse), np.arange(n_coarse)] = 1.0
            nalm_s = (lc_coarse + 1) * (lc_coarse + 2) // 2
            k_small_arr = np.empty(n_coarse, dtype=int)
            ph_c_arr = np.empty(n_coarse, dtype=np.complex128)
            inv_nu_arr = np.empty(n_coarse, dtype=np.float64)
            wm_c_arr = np.empty(n_coarse, dtype=np.float64)
            for j, (k, ph, inv_nu) in enumerate(coarse_info):
                l_k, m_k = int(li[k]), int(mi[k])
                k_small_arr[j] = m_k * (lc_coarse + 1) - m_k * (m_k - 1) // 2 + (l_k - m_k)
                ph_c_arr[j] = ph
                inv_nu_arr[j] = inv_nu
                wm_c_arr[j] = 1.0 if m_k == 0 else 2.0
            gl_s = GLGrid(4 * lc_coarse, 2 * lc_coarse, nthreads=nt)
            alm_ws = ducc0.sht.adjoint_synthesis(
                map=np.ascontiguousarray(w_eval, dtype=np.float64)[None],
                spin=0, lmax=2 * lc_coarse, nthreads=nt, **eval_geom,
            )[0]
            w_s = ducc0.sht.synthesis(alm=alm_ws[None], spin=0, lmax=2 * lc_coarse, nthreads=nt, **gl_s.geom)[0] * gl_s.wpix
            for j in range(n_coarse):
                a_s = np.zeros(nalm_s, dtype=np.complex128)
                a_s[k_small_arr[j]] = ph_c_arr[j] * inv_nu_arr[j]
                m_p = ducc0.sht.synthesis(alm=a_s[None], spin=0, lmax=lc_coarse, nthreads=nt, **gl_s.geom)[0]
                h_s = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(w_s * m_p)[None], spin=0, lmax=lc_coarse,
                                                  nthreads=nt, **gl_s.geom)[0]
                Ac[:n_coarse, j] += wm_c_arr * inv_nu_arr * np.real(np.conj(ph_c_arr) * h_s[k_small_arr])
            c_k_idx = np.array([x[0] for x in coarse_info], dtype=int)
        else:
            c_k_idx = np.zeros(0, dtype=int)
            ph_c_arr = np.zeros(0, dtype=np.complex128)
            inv_nu_arr = np.zeros(0, dtype=np.float64)
            wm_c_arr = np.zeros(0, dtype=np.float64)

        def build_corner_A(c_i):
            alpha, beta, need_rot = corner_angles[c_i]
            A_ci = np.empty((n_per_corner, 2 * nalm_c), dtype=np.float64)
            alms = []
            row = 0
            for m, l_start, vl_s in z_modes_norm:
                s0 = m_starts[m] + (l_start - m)
                for ph in ((1.0,) if m == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
                    a = np.zeros(nalm_c, dtype=np.complex128)
                    a[s0:s0 + len(vl_s)] = ph * vl_s
                    if need_rot:
                        a = ducc0.sht.rotate_alm(np.ascontiguousarray(a), l_c, 0.0, beta, alpha, nthreads=nt)
                    A_ci[row, :nalm_c] = a.real * wt1
                    A_ci[row, nalm_c:] = a.imag * wt1
                    alms.append(a)
                    row += 1
            return A_ci, alms

        for c_i in range(nc):
            r0 = n_coarse + c_i * n_per_corner
            r1 = r0 + n_per_corner
            A_ci, alms_i = build_corner_A(c_i)
            H_ci = A_ci * w_s2[None, :]
            for j, a in enumerate(alms_i):
                m_p = ducc0.sht.synthesis(alm=a[None], spin=0, lmax=l_c, nthreads=nt, **eval_geom)[0]
                h_j = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(w_eval * m_p)[None], spin=0, lmax=l_c,
                                                  nthreads=nt, **eval_geom)[0]
                H_ci[j, :nalm_c] += h_j.real * wt1
                H_ci[j, nalm_c:] += h_j.imag * wt1
                if n_coarse > 0:
                    Ac[:n_coarse, r0 + j] = wm_c_arr * inv_nu_arr * np.real(np.conj(ph_c_arr) * h_j[c_k_idx])
            del alms_i
            Ac[r0:r1, r0:r1] = A_ci @ H_ci.T
            del A_ci
            if n_coarse > 0:
                Ac[r0:r1, :n_coarse] = Ac[:n_coarse, r0:r1].T
            for c_j in range(c_i):
                q0 = n_coarse + c_j * n_per_corner
                q1 = q0 + n_per_corner
                A_cj, _ = build_corner_A(c_j)
                blk = A_cj @ H_ci.T
                Ac[q0:q1, r0:r1] = blk
                Ac[r0:r1, q0:q1] = blk.T
                del A_cj
            del H_ci

        Ac = 0.5 * (Ac + Ac.T)
        ev, V = np.linalg.eigh(Ac)
        keep = ev > 1e-10 * ev[-1]
        Ac_pinv = np.ascontiguousarray((V[:, keep] * (1.0 / ev[keep])[None, :]) @ V[:, keep].T)
        need_cut = (l_c < ld)
        keep_lc = (_alm_l(ld) <= l_c) if need_cut else None
        inv_S_li = [inv_S_col0[li, f_i] if np.any(inv_S_col0[:, f_i]) else None for f_i in range(nf)]
        sq2 = np.sqrt(2.0)
        inv_sq2 = 1.0 / sq2

        def apply_Bc(r_dat):
            rc = np.stack([_cut(a, l_c) for a in r_dat]) if need_cut else r_dat
            r_proj = np.zeros(nalm_c, dtype=np.complex128)
            for f_i, col in enumerate(inv_S_li):
                if col is not None:
                    r_proj += col * rc[f_i]
            proj = np.empty(n_tot, dtype=np.float64)
            if n_coarse > 0:
                proj[:n_coarse] = wm_c_arr * inv_nu_arr * np.real(np.conj(ph_c_arr) * r_proj[c_k_idx])
            pos = n_coarse
            for alpha, beta, need_rot in corner_angles:
                hr = (ducc0.sht.rotate_alm(np.ascontiguousarray(r_proj), l_c, -alpha, -beta, 0.0, nthreads=nt)
                      if need_rot else r_proj)
                for m, l_start, vl_s in z_modes_norm:
                    s0 = m_starts[m] + (l_start - m)
                    sl = hr[s0:s0 + len(vl_s)]
                    if m == 0:
                        proj[pos] = float(np.dot(vl_s, sl.real))
                        pos += 1
                    else:
                        proj[pos] = sq2 * float(np.dot(vl_s, sl.real))
                        proj[pos + 1] = sq2 * float(np.dot(vl_s, sl.imag))
                        pos += 2
            coeffs = Ac_pinv @ proj
            ac = np.zeros(nalm_c, dtype=np.complex128)
            if n_coarse > 0:
                np.add.at(ac, c_k_idx, coeffs[:n_coarse] * inv_nu_arr * ph_c_arr)
            pos = n_coarse
            for alpha, beta, need_rot in corner_angles:
                a_loc = np.zeros(nalm_c, dtype=np.complex128)
                for m, l_start, vl_s in z_modes_norm:
                    s0 = m_starts[m] + (l_start - m)
                    if m == 0:
                        a_loc[s0:s0 + len(vl_s)] += coeffs[pos] * vl_s
                        pos += 1
                    else:
                        a_loc[s0:s0 + len(vl_s)] += ((coeffs[pos] + 1j * coeffs[pos + 1]) * inv_sq2) * vl_s
                        pos += 2
                if need_rot:
                    a_loc = ducc0.sht.rotate_alm(np.ascontiguousarray(a_loc), l_c, 0.0, beta, alpha, nthreads=nt)
                ac += a_loc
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

    def apply_dat_batch(self, R_dat, M_iso_dat=None):
        """Batched symmetric multiplicative Schwarz on lmax_dat."""
        if not self.active:
            return np.stack([M_iso_dat(r) if M_iso_dat is not None else self.M_iso_d(r) for r in R_dat])
        K = R_dat.shape[0]
        nt = max(1, int(self.noise.nthreads))

        def A0_batch(X):
            SX = [self.S_d(X[i]) for i in range(K)]
            if nt > 1 and K >= 2:
                NSX = list(_get_ring_pool(nt).map(lambda x_: self.noise.apply_Ninv(x_, nthreads=1), SX))
            else:
                NSX = [self.noise.apply_Ninv(x_, nthreads=nt) for x_ in SX]
            return np.stack([X[i] + self.S_d(NSX[i]) for i in range(K)])

        Bs, ws = self.Bs, self.omegas
        X = ws[0] * Bs[0].apply_dat_batch(R_dat)
        for B, w in zip(Bs[1:], ws[1:]):
            X = X + w * B.apply_dat_batch(R_dat - A0_batch(X))
        if self._Bc is not None:
            res = R_dat - A0_batch(X)
            X = X + np.stack([self._Bc(res[i]) for i in range(K)])
            for B, w in zip(reversed(Bs[1:]), reversed(ws[1:])):
                X = X + w * B.apply_dat_batch(R_dat - A0_batch(X))
        else:
            for B, w in zip(reversed(Bs[1:-1]), reversed(ws[1:-1])):
                X = X + w * B.apply_dat_batch(R_dat - A0_batch(X))
        X = X + ws[0] * Bs[0].apply_dat_batch(R_dat - A0_batch(X))
        return X

    def apply_batch(self, R_batch):
        if not self.active:
            return np.stack([self.M_iso(r) for r in R_batch])
        if self.lu == self.ld:
            return self.apply_dat_batch(R_batch)
        keep_ld = _alm_l(self.lu) <= self.ld
        R_d = R_batch[:, :, keep_ld]
        X_d = self.apply_dat_batch(R_d)
        out = np.stack([self.M_iso(r) for r in R_batch])
        out[:, :, keep_ld] = X_d
        return out

    def factor_nbytes(self):
        return sum(Bk.factor_nbytes() for Bk in getattr(self, "Bs", ()))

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

    def __init__(self, op, noise, C, fields, M_iso=None, comps=None, l_mb_max=None):
        self.op, self.noise, self.fields = op, noise, fields
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        self.ld, self.lu = ld, lu
        C_arr = np.asarray(C, float)
        # per-field caps from the full noise, shared by every patch so all patches use the same l ranges
        self.l_mb_fields = _auto_l_mb_fields(noise, C_arr, fields, ld, l_mb_max)
        self.l_mb = max(self.l_mb_fields.values())
        lmb = self.l_mb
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
            M_c = _RingBlockPrecond(self.op_d, nm_c, C_arr[:ld + 1], fields, l_mb_max=dict(self.l_mb_fields),
                                    auto_rotate=True, hole_correction=False)
            self.patches.append((cm, nm_c, M_c))

    def factor_nbytes(self):
        return sum(M_c.factor_nbytes() for _, _, M_c in self.patches) if self.active else 0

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
        self._nthreads = max(1, int(noise.nthreads))
        li_d = _alm_l(self.ld)
        self._D_clib = getattr(M_unl, "_clib", None)
        self._has_B_cross = (nf == 3) and bool(np.any(D_tab[:, :2, 2] != 0) or np.any(D_tab[:, 2, :2] != 0))
        self._has_EB_cross = (fields == "EB") and bool(np.any(D_tab[:, 0, 1] != 0) or np.any(D_tab[:, 1, 0] != 0))
        if fields == "TEB" and not self._has_B_cross:
            self._D00 = np.ascontiguousarray(D_tab[:, 0, 0][li_d], dtype=np.float64)
            self._D01 = np.ascontiguousarray(D_tab[:, 0, 1][li_d], dtype=np.float64)
            self._D10 = np.ascontiguousarray(D_tab[:, 1, 0][li_d], dtype=np.float64)
            self._D11 = np.ascontiguousarray(D_tab[:, 1, 1][li_d], dtype=np.float64)
            self._D22 = np.ascontiguousarray(D_tab[:, 2, 2][li_d], dtype=np.float64)
        elif fields == "EB" and not self._has_EB_cross:
            self._dE = np.ascontiguousarray(D_tab[:, 0, 0][li_d], dtype=np.float64)
            self._dB = np.ascontiguousarray(D_tab[:, 1, 1][li_d], dtype=np.float64)
        if self._zero_B_unl:
            self._m_iso_B = np.ascontiguousarray(self.M_iso_d.table[:, -1, -1][li_d], dtype=np.float64)

    def _apply_D_fast(self, R_batch):
        K = R_batch.shape[0]
        if self.fields == "TEB" and self._D_clib is not None and not self._has_B_cross:
            if K == 1:
                out = np.empty_like(R_batch)
                out[0, 0], out[0, 1] = _call_apply_2x2(self._D_clib, self._D00, self._D01, self._D10, self._D11,
                                                       R_batch[0, 0], R_batch[0, 1], self._nthreads)
                out[0, 2] = 0.0 if self._zero_B_unl else (self._D22 * R_batch[0, 2])
                return out
            Rf = np.ascontiguousarray(np.swapaxes(R_batch, 0, 1))
            out_f = np.empty_like(Rf)
            out_f[0], out_f[1] = _call_apply_2x2(self._D_clib, self._D00, self._D01, self._D10, self._D11,
                                                 Rf[0], Rf[1], self._nthreads)
            out_f[2] = 0.0 if self._zero_B_unl else (self._D22[None, :] * Rf[2])
            return np.ascontiguousarray(np.swapaxes(out_f, 0, 1))
        if self.fields == "EB" and not self._has_EB_cross:
            out = np.empty_like(R_batch)
            out[:, 0] = self._dE[None, :] * R_batch[:, 0]
            out[:, 1] = 0.0 if self._zero_B_unl else (self._dB[None, :] * R_batch[:, 1])
            return out
        return np.stack([self._D(r) for r in R_batch])

    def _apply_T_fast(self, Y_batch, R_in):
        K = Y_batch.shape[0]
        if self.fields == "TEB" and self._D_clib is not None and not self._has_B_cross:
            if K == 1:
                out = np.empty_like(Y_batch)
                out[0, 0], out[0, 1] = _call_apply_2x2(self._D_clib, self._D00, self._D10, self._D01, self._D11,
                                                       Y_batch[0, 0], Y_batch[0, 1], self._nthreads)
                out[0, 2] = (self._m_iso_B * R_in[0, 2]) if self._zero_B_unl else (self._D22 * Y_batch[0, 2])
                return out
            Yf = np.ascontiguousarray(np.swapaxes(Y_batch, 0, 1))
            out_f = np.empty_like(Yf)
            out_f[0], out_f[1] = _call_apply_2x2(self._D_clib, self._D00, self._D10, self._D01, self._D11,
                                                 Yf[0], Yf[1], self._nthreads)
            out_f[2] = (self._m_iso_B[None, :] * R_in[:, 2]) if self._zero_B_unl else (self._D22[None, :] * Yf[2])
            return np.ascontiguousarray(np.swapaxes(out_f, 0, 1))
        if self.fields == "EB" and not self._has_EB_cross:
            out = np.empty_like(Y_batch)
            out[:, 0] = self._dE[None, :] * Y_batch[:, 0]
            out[:, 1] = (self._m_iso_B[None, :] * R_in[:, 1]) if self._zero_B_unl else (self._dB[None, :] * Y_batch[:, 1])
            return out
        out = np.stack([self._T(y) for y in Y_batch])
        if self._zero_B_unl:
            out[:, -1] = self._m_iso_B[None, :] * R_in[:, -1]
        return out

    def apply_dat(self, r_dat, M_iso_dat=None):
        if hasattr(self.M_unl, "apply_dat_batch"):
            return self.apply_dat_batch(r_dat[None], M_iso_dat=M_iso_dat)[0]
        y = self._T(self.M_unl.apply_dat(self._D(r_dat), M_iso_dat=self.M_iso_d))
        if self._zero_B_unl:
            y = y.copy()
            y[-1] = self._m_iso_B * r_dat[-1]
        return y

    def apply_dat_batch(self, R_dat, M_iso_dat=None):
        if hasattr(self.M_unl, "apply_dat_batch"):
            Dr = self._apply_D_fast(R_dat)
            Y = self.M_unl.apply_dat_batch(Dr, M_iso_dat=self.M_iso_d)
            return self._apply_T_fast(Y, R_dat)
        return np.stack([self.apply_dat(r, M_iso_dat=M_iso_dat) for r in R_dat])

    def apply_batch(self, R_batch):
        nalm_in = R_batch.shape[-1]
        if nalm_in == len(_alm_l(self.ld)):
            return self.apply_dat_batch(R_batch)
        l_in = int(np.round(np.sqrt(2 * nalm_in + 0.25) - 1.5))
        keep_ld = _alm_l(l_in) <= self.ld
        R_d = R_batch[:, :, keep_ld]
        X_d = self.apply_dat_batch(R_d)
        out = R_batch.copy()
        out[:, :, keep_ld] = X_d
        return out

    def factor_nbytes(self):
        return self.M_unl.factor_nbytes() if hasattr(self.M_unl, "factor_nbytes") else 0

    def __call__(self, r):
        if len(r[0]) == len(_alm_l(self.ld)):
            return self.apply_dat(r)
        # Called from a higher-lmax space (e.g. MAPLensing.wf_qe with lmax_unl > lmax_dat where C_len_u = 0 above ld)
        r_d = np.stack([_cut(a, self.ld) for a in r])
        x_d = self.apply_dat(r_d)
        out = r.copy()
        out[:, _alm_l(int(np.round(np.sqrt(2 * len(r[0]) + 0.25) - 1.5))) <= self.ld] = x_d
        return out


def _tile_class():
    from .curvedtiles import TilePrecond
    return TilePrecond


def _curved_preconds():
    return _RingBlockPrecond, _MultiAxisRingPrecond, _DisjointCapPrecond, _CongruenceRingPrecond, _tile_class()


def _ring_blocks_fail(noise, caps, axes=None, comps=None, limit=1.0):
    """Whether the mask has masked regions that the ring blocks do not describe and that can hide modes of the signal, so
    that they would converge slowly.  Described are, with one axis, rings that are masked completely, and if it is the z
    axis of the map, as holes, the masked parts of rings that cover less than 35% of them; with two axes, what either cut
    masks; with the disconnected patches comps of _detect_disjoint_caps, the outside of the caps.  Any other region fails
    that contains a circle of radius limit * pi / lmax.  Holes fail above 14 pi / lmax or 4000 pixels, the limits of
    _build_kl_hole_basis, or 3000 modes in all.  caps: highest multipole of the blocks for each field."""
    from scipy.spatial import cKDTree

    from .curvedtiles import _healpix_weights
    for spin, w, lmax in ((0, noise.ninv_T, caps["T"]), (2, noise.ninv_P, max(caps["E"], caps["B"]))):
        if w is None or lmax < 2:
            continue
        ns = 1 << int(np.ceil(np.log2(max(0.8 * lmax, 16))))
        ns = min(ns, 1024 if noise.nside is None else min(1024, 1 << int(np.log2(noise.nside))))
        w = _healpix_weights(noise, spin, ns)
        if not np.any(w > 0):
            continue
        masked = w < 0.03 * np.percentile(w[w > 0], 90)
        if not np.any(masked):
            continue
        hb = ducc0.healpix.Healpix_Base(ns, "RING")
        v = hb.pix2vec(np.arange(hb.npix()), nthreads=noise.nthreads)
        unit = np.pi / lmax

        def ring(ax):
            """Index of the ring about ax, about a pixel wide, that contains each pixel."""
            return (np.arccos(np.clip(v @ np.asarray(ax), -1, 1)) / (np.pi / (2 * ns))).astype(np.int32)

        def fraction(ax):
            """Masked fraction of the ring about ax that contains each pixel."""
            k = ring(ax)
            return (np.bincount(k, masked, 2 * ns + 1) / np.maximum(np.bincount(k, minlength=2 * ns + 1), 1))[k]

        def radius(p, inside):
            """Distance of the centres of the pixels p, all those inside a region, to its edge."""
            nb = hb.neighbors(p, nthreads=noise.nthreads)
            rim = np.unique(nb[(nb >= 0) & ~inside[nb]])
            if not len(rim):
                return np.full(len(p), np.pi)
            return cKDTree(v[rim]).query(v[p], workers=noise.nthreads)[0] - 0.5 * np.sqrt(4 * np.pi / len(v))
        if comps is not None:
            hc = ducc0.healpix.Healpix_Base(noise.nside, "RING")
            miss = np.zeros(len(v), bool)
            for pix, ax in comps:
                miss |= masked & (v @ ax > np.percentile(hc.pix2vec(np.flatnonzero(pix)) @ ax, 1))
        elif len(axes) == 1:
            k = ring(axes[0])                                               # (relative to the ring: not its depth)
            typ = (np.bincount(k, w) / np.maximum(np.bincount(k, w > 0), 1))[k]
            masked &= w < 0.03 * typ
            f, native = fraction(axes[0]), abs(axes[0][2]) > np.cos(np.radians(1.0))
            miss, hole = masked & (f >= (0.35 if native else 0)) & (f < 0.98), masked & (f < 0.35) & native
            p = np.flatnonzero(hole)
            if len(p):
                low = _compact(ns, w < 0.3 * typ, hole, noise.nthreads)     # with the apodized edge, as _hole_pixels
                rad = radius(np.flatnonzero(low), low)[hole[low]]
                big = 14 * unit if noise.nside is None else min(14 * unit, 34 / noise.nside)
                if np.max(rad) > big or np.count_nonzero(rad > 0.5 * unit) * lmax ** 2 / len(v) > 3000:
                    return True
        else:
            miss = masked & np.all([fraction(ax) < 0.98 for ax in axes], axis=0)
        p = np.flatnonzero(miss)
        if len(p) and np.max(radius(p, miss)) > limit * unit:
            return True
    return False


def _make_curved_ring_precond(op, noise, C, fields, M_iso=None, l_mb_max=None, kind="auto"):
    """Select the curved-sky preconditioner for `noise`:
    - _DisjointCapPrecond for 2..6 disconnected axisymmetric survey caps;
    - _MultiAxisRingPrecond for non-axisymmetric intersections (e.g. Galactic cut + declination band);
    - TilePrecond (curvedtiles.py) for masks that differ from these shapes, or with kind="tiles" (never with kind="ring");
    - _RingBlockPrecond for axisymmetric masks (including tilted cuts and point-source holes)."""
    if getattr(noise, "is_uniform", False):
        return _RingBlockPrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
    from .curvedtiles import TilePrecond
    tiles = kind != "ring" and TilePrecond.supported(noise, C, fields, l_mb_max)
    if kind == "tiles":
        if not tiles:
            raise ValueError("prec='tiles' cannot be used: " + TilePrecond.REQUIRES)
        return TilePrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
    caps = _auto_l_mb_fields(noise, C, fields, noise.lmax_dat, l_mb_max)
    comps = _detect_disjoint_caps(noise)
    # signal to noise at the highest multipoles of the blocks: the tiles are slow where it is high
    Ninv = noise.mean_Ninv_spec("obs")
    snr = max(float(C[caps[f], i, i] * Ninv[caps[f], i, i]) for i, f in enumerate("TEB"))

    def no_tiles():
        warnings.warn("the mask has an irregular shape, for which the ring-block preconditioner converges slowly, "
                      "and the tile preconditioner cannot be used: " + TilePrecond.REQUIRES, RuntimeWarning, stacklevel=3)
    if comps is None and kind != "ring" and (snr > 1000 or not tiles):
        # round patches about nearly the same axis, but not to pi / l: ring blocks for each, unless they cover most of the
        # sky (the two sides of a slightly tilted cut: these are coupled more, and the tiles are faster).  At lower S/N the
        # tiles are nearly as fast and need a third of the memory
        axis = _find_mask_axis(noise)
        if _ring_blocks_fail(noise, caps, [(0.0, 0.0, 1.0) if axis is None else axis[1]]):
            near = _detect_disjoint_caps(noise, coaxial=True)
            if (near is not None and sum(np.sum(noise.wpix[cm]) for cm, _ in near) < 2 * np.pi
                    and not _ring_blocks_fail(noise, caps, comps=near)):
                comps = near
    if comps is not None:
        if kind != "ring" and _ring_blocks_fail(noise, caps, comps=comps):
            if tiles:
                return TilePrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
            no_tiles()
        return _DisjointCapPrecond(op, noise, C, fields, M_iso, comps=comps, l_mb_max=l_mb_max)
    axes = _detect_mask_axes(noise)
    if kind != "ring":
        axis = _find_mask_axis(noise)
        two = len(axes) >= 2
        deep = snr > 3000                                   # (where the sweep over two axes is not slow, as the tiles are)
        # that sweep is slow for T with sharp edges, and needs much memory (7 GB for EB at lmax = 1000)
        if tiles and two and not deep and (max(caps.values()) >= 1000 or ("T" in fields and _is_mask_sharp(noise))):
            return TilePrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
        if _ring_blocks_fail(noise, caps, axes[:2] if two else [(0.0, 0.0, 1.0) if axis is None else axis[1]],
                             limit=2.0 if (two or axis is not None) and (deep or "T" not in fields) else 1.0):
            if tiles:
                return TilePrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
            no_tiles()
    if len(axes) >= 2:
        return _MultiAxisRingPrecond(op, noise, C, fields, M_iso, axes=axes, l_mb_max=l_mb_max)
    return _RingBlockPrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)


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
    if noise.pix_dot(b, b) == 0.0:
        zero = tuple(np.zeros_like(x) for x in b)
        return zero, zero, 0, [0.0]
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
    if not (np.isfinite(bMb) and bMb > 0.0 and np.isfinite(rz) and rz >= 0.0) or (rz == 0.0 and noise.pix_dot(r, r) > 0.0):
        return y, r, 0, [np.inf]                      # indefinite or singular preconditioner: report breakdown, not convergence
    res = [np.sqrt(rz) / bnorm]
    it = 0
    if res[-1] > tol:
        p = tuple(x.copy() for x in z)
        for it in range(1, maxiter + 1):
            Ap = A(p)
            pAp = noise.pix_dot(p, Ap)
            if not pAp > 0:
                break
            alpha = rz / pAp
            y = tuple(yi + alpha * pi for yi, pi in zip(y, p))
            r = tuple(ri - alpha * Api for ri, Api in zip(r, Ap))
            z = M(r)
            rz_new = noise.pix_dot(r, z)
            if not rz_new > 0:
                if noise.pix_dot(r, r) == 0:                 # (solved exactly)
                    res.append(0.0)
                break
            res.append(np.sqrt(rz_new) / bnorm)
            if res[-1] < tol:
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
    if not (np.isfinite(rz) and bnorm > 0.0 and rz >= 0.0) or (rz == 0.0 and noise.pix_dot(r, r) > 0.0):
        return y, r, 0, [np.inf], bnorm               # indefinite or singular preconditioner: report breakdown, not convergence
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
            if not dAd > 0:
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
            if not rz_raw > 0:
                if noise.pix_dot(r, r) == 0:                 # (solved exactly)
                    res.append(0.0)
                break
            res.append(np.sqrt(rz_raw) / bnorm)
            if res[-1] < tol:
                break
    return y, r, it, res, bnorm


def _solve_harm_pcg_energy(op, A, M, b, u0=None, tol=1e-6, maxiter=100, both_norms=True, return_residual=False):
    """Harmonic-space PCG monitoring the M-energy norm sqrt(<r, M r> / <b, M b>) and, when both_norms=True,
    also the preconditioned residual |M r| / |M b| and the whitened-residual xbar proxy |r| / |u| (since
    S D^T (Xbar - Xbar*) = (u - u*) + r, controlling |r| / |u| ensures equal accuracy in Xbar as well as u
    at high C/N without stalling on float64 roundoff)."""
    # Keep OpenBLAS single-threaded during PCG so BLAS worker threads do not spin-wait against ducc0 / OpenMP.
    with _blas_single_thread():
        return _solve_harm_pcg_energy_impl(op, A, M, b, u0=u0, tol=tol, maxiter=maxiter,
                                           both_norms=both_norms, return_residual=return_residual)


def _solve_harm_pcg_energy_impl(op, A, M, b, u0=None, tol=1e-6, maxiter=100, both_norms=True, return_residual=False):
    bb = _dot(op, b, b)
    if bb == 0.0:
        z0 = np.zeros_like(b)
        return (z0, 0, [0.0], z0) if return_residual else (z0, 0, [0.0])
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
    if not (np.isfinite(bMb) and bMb > 0.0 and rz >= 0.0):      # (also not converged with NaN)
        return (u, 0, [np.inf], r) if return_residual else (u, 0, [np.inf])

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
    return (u, it, res, r) if return_residual else (u, it, res)


def _solve_harm_pcg_energy_batch(op, A_batch, M_batch, b_batch, tol=1e-6, maxiter=100, both_norms=True):
    """Solve K independent harmonic SPD systems A u_k = b_k simultaneously with batched preconditioner M_batch
    and batched operator A_batch, using the exact same per-RHS stopping criterion as _solve_harm_pcg_energy.
    Converged RHS drop out of the active set immediately so no extra work is performed on them."""
    K = b_batch.shape[0]
    if K == 0:
        return b_batch.copy(), [], []
    with _blas_single_thread():
        U = np.zeros_like(b_batch)
        R = b_batch.copy()
        bb = np.array([_dot(op, b_batch[k], b_batch[k]) for k in range(K)], dtype=np.float64)
        Mb = M_batch(b_batch)
        bMb = np.array([_dot(op, b_batch[k], Mb[k]) for k in range(K)], dtype=np.float64)
        en_b = np.sqrt(np.maximum(bMb, 0.0))
        l2_b = np.array([np.sqrt(_dot(op, Mb[k], Mb[k])) for k in range(K)], dtype=np.float64) if both_norms else np.zeros(K)
        Z = Mb
        P = Z.copy()
        rz = bMb.copy()
        iters = [0] * K
        res_hist = []
        active = []
        for k in range(K):
            if bb[k] == 0.0:
                res_hist.append([0.0])
            elif not (np.isfinite(bMb[k]) and bMb[k] > 0.0):
                res_hist.append([np.inf])
            else:
                e0 = np.sqrt(rz[k]) / en_b[k] if en_b[k] > 0.0 else 0.0
                if both_norms and l2_b[k] > 0.0:
                    e0 = max(e0, np.sqrt(_dot(op, Z[k], Z[k])) / l2_b[k])
                res_hist.append([e0])
                if e0 > tol:
                    active.append(k)
        for it in range(1, maxiter + 1):
            if not active:
                break
            AP_act = A_batch(P[active])
            still = []
            for idx_a, k in enumerate(active):
                Ap = AP_act[idx_a]
                pAp = _dot(op, P[k], Ap)
                if pAp <= 0.0:
                    continue
                alpha = rz[k] / pAp
                U[k] += alpha * P[k]
                R[k] -= alpha * Ap
                iters[k] = it
                still.append(k)
            if not still:
                break
            Z_still = M_batch(R[still])
            next_active = []
            for idx_s, k in enumerate(still):
                zk = Z_still[idx_s]
                Z[k] = zk
                rz_new = _dot(op, R[k], zk)
                if rz_new < 0.0:
                    continue
                e = np.sqrt(rz_new) / en_b[k] if en_b[k] > 0.0 else 0.0
                if both_norms:
                    if l2_b[k] > 0.0:
                        e = max(e, np.sqrt(_dot(op, zk, zk)) / l2_b[k])
                    uu = _dot(op, U[k], U[k])
                    if uu > 0.0:
                        e_xb = 0.2 * np.sqrt(_dot(op, R[k], R[k]) / uu) - 1e-13 * np.sqrt(bb[k] / uu)
                        if e_xb > e:
                            e = e_xb
                res_hist[k].append(e)
                if e >= tol and rz[k] > 0.0:
                    P[k] = zk + (rz_new / rz[k]) * P[k]
                    rz[k] = rz_new
                    next_active.append(k)
            active = next_active
    return U, iters, res_hist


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
    automatic SO(3) axis alignment and low-rank hole Woodbury, where "multigrid" changes to "tiles" for masks far from
    any product of axisymmetric cuts; on flat pixel noise: Smith-Zahn-Dore block-LDU V-cycle harmonic multigrid),
    "tiles" (curved only: the multilevel tile preconditioner of curvedtiles.py, for masks of any shape), or "auto" (default: "iso" for isotropic noise or a uniform depth on an exact quadrature (Gauss-Legendre, not
    HEALPix), "twolevel" for masked or anisotropic pixel noise; MAPLensing picks "multigrid" on the sphere
    at high S/N).  On flat pixel noise method="dual_fcg" uses the strip-block and tile preconditioners
    of flatstrip.py unless prec="iso".
    "cap" (with a CapLensingOp and method="dual_fcg") is for small patches around the pole of the sphere: the same system on a
    plane (capflat.py) or the matrices between the rings (caprings.py), whichever suits (caprings.cap_preconditioner).
    chol_max: maximum real degrees of freedom in the coarse low-l block of prec="twolevel" (default 400).
    ring_lmax: highest multipole of the curved-sky ring blocks or tiles (default None: all multipoles up to
    lmax_dat where the peak C_l/N_l exceeds 2; set it to bound set-up time and memory at high lmax)."""

    default_method = None   # solver used for method=None; MAPLensing sets it to its cg_method

    def __init__(self, op, C, Ninv=None, fields=None, Clen=None, N_unl=None, prec_epsilon=1e-2, noise=None,
                 prec="auto", chol_max=400, ring_lmax=None, _shared_M=None):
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
        self._requested_prec = prec
        self._ring_lmax = None if ring_lmax is None else (
            int(ring_lmax) if isinstance(ring_lmax, (int, np.integer)) else ring_lmax
        )
        self.C = PerMode(op, C_arr, "unl", fields)
        self.S = self.C.sqrt()
        # Safe GRAD_ONLY fast path when unlensed B is identically decoupled/zero
        self._zero_B = ("E" in fields) and not (np.any(C_arr[:lu + 1, :, 2]) or np.any(C_arr[:lu + 1, 2, :]))
        Ninv_mean = noise.mean_Ninv_spec("full")
        self.M_iso = self.S.one_plus_inv(PerMode(op, Ninv_mean, "unl", fields))
        self._M_iso_len, self._N_unl_arg = None, N_unl
        if prec not in ("auto", "iso", "twolevel", "multigrid", "ring", "tiles", "cap"):
            raise ValueError("prec must be 'auto', 'iso', 'twolevel', 'multigrid', 'ring', 'tiles' or 'cap'")
        if prec == "cap" and (noise.is_isotropic or not hasattr(op, "_cap")):
            raise ValueError("prec='cap' is for pixel noise in a patch around the pole (CapLensingOp)")
        curved = np.issubdtype(op.ells("dat").dtype, np.integer)
        if prec in ("ring", "tiles") and not curved:
            raise ValueError(f"prec='{prec}' is for the curved sky; the flat-sky solver chooses its strip blocks and tiles "
                             "automatically")
        self._ring_kind = prec if prec in ("ring", "tiles") else "auto"
        if prec == "cap":
            self.prec_mode, self.M = "cap", self.M_iso           # (the preconditioner for "dual_fcg" is made when first used)
        elif prec in ("multigrid", "ring", "tiles") and not noise.is_isotropic and not getattr(noise, "is_uniform", False):
            self.prec_mode = prec if (prec in ("ring", "tiles") and curved) else "multigrid"
            if _shared_M is not None:
                self.M = _shared_M
            elif curved:
                self.M = _make_curved_ring_precond(op, noise, C_arr, fields, self.M_iso, l_mb_max=self._ring_lmax,
                                                   kind=self._ring_kind)
            else:
                self.M = _MultigridPrecond(op, noise, C_arr, fields, self.M_iso, chol_max=chol_max)
        else:
            use_2lvl = (prec in ("twolevel", "multigrid", "ring", "tiles") and not noise.is_isotropic) or (
                prec == "auto" and not noise.is_isotropic and not getattr(noise, "is_uniform", False)
            )
            self.prec_mode = "twolevel" if use_2lvl else "iso"
            self.M = _TwoLevelPrecond(op, noise, C_arr, fields, self.M_iso, chol_max=chol_max) if use_2lvl else self.M_iso
        # For the mean inverse noise, isotropic (exact for isotropic noise, otherwise an approximation)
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
        self._phi0_pert_cache = {}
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

    def __getstate__(self):
        """Pickle the model and rebuild numerical preconditioners and solve caches on load."""
        return dict(op=self.op, C=self._C_arr, fields=self.fields, Clen=self._Clen_arr,
                    N_unl=self._N_unl_arg, prec_epsilon=self.prec_epsilon, noise=self.noise,
                    prec=self._requested_prec, chol_max=self._chol_max, ring_lmax=self._ring_lmax)

    def __setstate__(self, state):
        self.__init__(**state)

    def _get_M_iso_len(self):
        """Isotropic preconditioner of "whitened" at a lensed phi: as M_iso, with the inverse noise of each field
        continued from its last multipole to lmax_unl, since lensing couples those modes to the data (at phi = 0 they
        have none, and M_iso is exact)."""
        if self._M_iso_len is None:
            lu, fields = int(self.op.lmax_unl), self.fields
            Ninv = self.noise.mean_Ninv_spec("full")
            N = _extrapolate_noise(Ninv, lu, fields)
            if self._N_unl_arg is not None:
                N = np.where(np.asarray(self._N_unl_arg, float)[:lu + 1] > 0, np.asarray(self._N_unl_arg, float)[:lu + 1], N)
            out = np.zeros((lu + 1, 3, 3))
            out[:len(Ninv)] = Ninv
            for i in FIELDS[fields]:
                nz = np.flatnonzero(Ninv[:, i, i] > 0)
                if len(nz):
                    out[nz[-1] + 1:, i, i] = 1.0 / N[nz[-1] + 1:, i, i]
            self._M_iso_len = self.S.one_plus_inv(PerMode(self.op, out, "unl", fields))
        return self._M_iso_len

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
        use_2lvl = (self.prec_mode in ("twolevel", "multigrid", "ring", "tiles")) and (curved or ("T" in fields))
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

    def _get_cap_prec(self):
        """The preconditioner of a patch around the pole for phi = 0 (see caprings.cap_preconditioner)"""
        if self._ring_unl_cache is None:
            from .caprings import cap_preconditioner
            C = self._Clen_arr if self._Clen_arr is not None else self._C_arr[:int(self.op.lmax_dat) + 1]
            self._ring_unl_cache = cap_preconditioner(self.noise, C, self.fields, force=True)
        return self._ring_unl_cache

    def _get_cap_plane_unl(self, base):
        """Cached unlensed CapFlatPrecond for phi = 0 solves when C_unl^BB = 0 (reused over MC mean-field sims)."""
        cache = self.__dict__.get("_cap_plane_unl_cache")
        if cache is None or cache[0] is not base:
            from .capflat import CapFlatPrecond
            ld = int(self.op.lmax_dat)
            cache = (base, CapFlatPrecond(base.noise, None, self._C_arr[:ld + 1], self.fields))
            self._cap_plane_unl_cache = cache
        return cache[1]

    def _get_ring_unl(self):
        if self.prec_mode == "cap":
            return self._get_cap_prec()
        if isinstance(self.M, _curved_preconds()):
            return self.M
        if self._ring_unl_cache is None:
            self._ring_unl_cache = _make_curved_ring_precond(self.op, self.noise, self._C_arr, self.fields, self.M_iso,
                                                             l_mb_max=self._ring_lmax, kind=self._ring_kind)
        return self._ring_unl_cache

    def _get_flat_strip(self, which):
        """(S, M) on the flat data band for the whitened phi = 0 operator I + S B^T P^T N^-1 P B S: S the square
        root of the unlensed (which="unl": self.C restricted to the data band, the covariance of D(0) C D(0)^T) or
        lensed ("len") covariance, M the preconditioner of flatstrip.py (strip blocks, tiles or both), or the
        isotropic one when neither is needed.  The noise model refers (weakly) to M, so that existing filters with the
        same covariance (the quadratic-estimator and MAP filters of MAPLensing) share it; its weights must not be
        changed after the first use."""
        cache = self.__dict__.setdefault("_flat_strip_cache", {})
        if which not in cache:
            from .flatstrip import make_flat_strip_precond
            op, noise, fields = self.op, self.noise, self.fields
            if which == "unl" or self._Clen_arr is None:
                S = self.S._new(self.S.table * op.band_dat.ravel()[:, None, None])
            else:
                S = PerMode(op, self._Clen_arr, "dat", fields).sqrt()
            shared = noise.__dict__.setdefault("_flat_strip_shared", [])
            shared[:] = [x for x in shared if x[2]() is not None]
            M = next((m() for nt, tab, m in shared if nt == noise.nthreads and tab.shape == S.table.shape
                      and np.allclose(tab, S.table, rtol=1e-10, atol=1e-14 * np.max(np.abs(tab)))), None)
            if M is None:
                M = make_flat_strip_precond(op, noise, S, fields)
                if M is None:
                    M = S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "dat", fields))
                shared.append((noise.nthreads, S.table, weakref.ref(M)))
            cache[which] = (S, M)
        return cache[which]

    def _get_ring_len(self):
        """Lazily build (op_dat, M_ring_len, S_len, tol_in, snr_max) for CG-Woodbury dual_fcg (curved: sharing the
        unlensed ring-block factorization through a per-ell congruence where possible; flat: strip blocks)."""
        if self._ring_len_cache is not None:
            return self._ring_len_cache
        op, noise, fields = self.op, self.noise, self.fields
        ld = int(op.lmax_dat)
        C_len_dat = self._Clen_arr if self._Clen_arr is not None else self._C_arr[:ld + 1]
        if not np.issubdtype(op.ells("dat").dtype, np.integer):
            S_len, M_len = self._get_flat_strip("len")
            Ninv_peak = noise.max_Ninv_spec(ld)
            snr_max = 1.0
            for i in FIELDS[fields]:
                nz = Ninv_peak[:, i, i] > 0
                if np.any(nz):
                    snr_max = max(snr_max, float(np.max(C_len_dat[:ld + 1][nz, i, i] * Ninv_peak[nz, i, i])))
            tol_in = float(np.clip(1e-3 / np.sqrt(snr_max), 1e-11, 1e-3))
            self._ring_len_cache = (op, M_len, S_len, tol_in, snr_max)
            return self._ring_len_cache
        op_d = _CurvedDatOp(op)
        if self.prec_mode == "cap":
            self._ring_len_cache = (op_d, self._get_cap_prec(), None, 1e-3, 1.0)
            return self._ring_len_cache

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
        elif isinstance(M_unl, (_RingBlockPrecond, _MultiAxisRingPrecond, _tile_class())) and snr_B_len <= 30.0:
            # reuse the unlensed ring-block factorization through the per-ell congruence (no extra memory or set-up)
            M_ring_len = _CongruenceRingPrecond(M_unl, op_d, noise, self._C_arr[:ld + 1], C_len_dat, fields)
        else:
            M_ring_len = _make_curved_ring_precond(op_d, noise, C_len_dat, fields, l_mb_max=self._ring_lmax,
                                                   kind=self._ring_kind)

        S_len = PerMode(op_d, C_len_dat, "dat", fields).sqrt()
        # Choose inner PCG tolerance so inner Woodbury error e^T A0 e <= 1e-6 * r^T (I + K K^T)^{-1} r
        tol_in = float(np.clip(1e-3 / np.sqrt(snr_max), 1e-11, 1e-3))
        self._ring_len_cache = (op_d, M_ring_len, S_len, tol_in, snr_max)
        return self._ring_len_cache

    @staticmethod
    def _phi0_data_key(d):
        """Content hash of pixel data tuple `d` used to key the phi = 0 perturbation FGMRES cache."""
        hsh = hashlib.blake2b(digest_size=16)
        for xi in d:
            hsh.update(np.ascontiguousarray(xi).view(np.uint8))
        return (len(d), hsh.hexdigest())

    def _cache_phi0_pert(self, d, u0_len, xbar0):
        """Store a converged phi = 0 lensed-covariance solution (u0_len, xbar0) in the bounded LRU cache
        (e.g. from MAPLensing.qe_start so the first lensed solve avoids recomputing phi = 0)."""
        if np.issubdtype(self.op.ells("dat").dtype, np.integer):
            ld_i = int(self.op.lmax_dat)
            u0_d = np.stack([_cut(a, ld_i) for a in u0_len])
            xb_d = np.stack([_cut(a, ld_i) for a in xbar0])
        else:
            u0_d, xb_d = np.asarray(u0_len) * self.op.band_dat, np.array(xbar0)
        d_sig = self._phi0_data_key(d)
        self._phi0_pert_cache.pop(d_sig, None)
        n_keep = int(max(1, min(32, 1e9 // max(u0_d.nbytes + xb_d.nbytes, 1))))
        while len(self._phi0_pert_cache) >= n_keep:
            self._phi0_pert_cache.pop(next(iter(self._phi0_pert_cache)))
        self._phi0_pert_cache[d_sig] = (u0_d, xb_d)

    def stack(self, t=None, e=None, b=None):
        """Stacked harmonic vector of the used fields from (T, E, B) (unused ones may be None)."""
        return np.stack([np.asarray((t, e, b)[i], complex) for i in FIELDS[self.fields]])

    def unstack(self, x):
        out = [None, None, None]
        for k, i in enumerate(FIELDS[self.fields]):
            out[i] = x[k]
        return tuple(out)

    def can_batch_zero(self, method=None):
        """Return True if phi = 0 solves can use the batched/parallel path."""
        method = self.default_method if method is None else method
        if self.noise.is_isotropic or getattr(self.noise, "is_uniform", False):
            return False
        if not np.issubdtype(self.op.ells("dat").dtype, np.integer):
            # flat: batched strip-block (or isotropic) harmonic PCG, as solve() uses for "dual_fcg"
            return method == "dual_fcg" and self.prec_mode != "iso"
        if method is None:
            method = "whitened"
        if method not in ("dual_fcg", "whitened"):
            return False
        if method == "dual_fcg" and self.prec_mode == "iso":
            return False
        if self.prec_mode == "cap" and method == "dual_fcg":
            return int(self.noise.nthreads) > 1
        M_ring = self._get_ring_unl() if method == "dual_fcg" else self.M
        return hasattr(M_ring, "apply_batch") and not getattr(M_ring, "is_disjoint", False)

    def _solve_zero_batch_cap(self, rhs_list, is_harm_signal, tol, maxiter, t0):
        """Solve K independent phi = 0 cap dual systems in parallel across self.noise.nthreads (1 thread per worker,
        each with its own NUFFT plans for thread safety)."""
        from .capflat import CapFlatPrecond
        from .caprings import CapDual
        op, fields = self.op, self.fields
        noise_obs, sel = self.noise.observed_rings()
        noise_obs._ensure_sqrt_cache()
        base = self._get_cap_prec()
        base_zero = self._get_cap_plane_unl(base) if (isinstance(base, CapFlatPrecond) and self._zero_B) else base
        K = len(rhs_list)
        nt = min(max(1, int(self.noise.nthreads)), K)
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        same_l = lu == ld
        go = self._zero_B

        workers = [base_zero.clone_for_worker(1) for _ in range(nt)]
        caps = [CapDual(self, w, None, nthreads=1) for w in workers]

        def solve_chunk(args):
            cap_w, items = args
            out = []
            for item in items:
                if is_harm_signal:
                    d_w = noise_obs.signal_to_data(item, nthreads=1)
                else:
                    d_w = item if sel is None else tuple(x[sel] for x in item)
                b = noise_obs.apply_ninv_sqrt_pix(d_w)
                b_sig = (noise_obs.pix_dot(b, b), len(b))
                y, r, it, res, fcg_bnorm = _solve_dual_fcg(
                    cap_w.A, cap_w.M, b, noise_obs, tol=tol, maxiter=maxiter, m_trunc=8
                )
                if not res[-1] <= tol and it < maxiter:       # (breakdown: continue with the other one, as solve() does)
                    y, r, it2, res2, _ = _solve_dual_fcg(cap_w.A, base.clone_for_worker(1).apply_dual_bj, b, noise_obs, y0=y, tol=tol,
                                                         maxiter=maxiter - it, m_trunc=6)
                    it, res = it + it2, res + res2
                xbar = noise_obs.adj_beam(noise_obs.apply_ninv_sqrt_pix(y), nthreads=1)
                xbar_u = xbar if same_l else np.stack([_cut(a, lu) for a in xbar])
                if go and "E" in fields:
                    xbar_u = xbar_u.copy()
                    xbar_u[-1] = 0.0
                u_wh = self.S(xbar_u)
                xwf = self.S(u_wh)
                r_ninv_r = noise_obs.pix_dot(y, tuple(yi + 2.0 * ri for yi, ri in zip(y, r)))
                u = _DualTagged(u_wh, dual_y=y, dual_fcg_bnorm=fcg_bnorm, dual_b_sig=b_sig)
                info = dict(iters=it, residuals=res, converged=res[-1] <= tol,
                            seconds=(time.time() - t0) / K, r_ninv_r=r_ninv_r)
                out.append((xwf, xbar, u, info))
            return out

        chunks = [(caps[i], rhs_list[i::nt]) for i in range(nt)]
        with _blas_single_thread():
            chunk_res = list(_get_ring_pool(nt).map(solve_chunk, chunks))
        results = [None] * K
        for i, cres in enumerate(chunk_res):
            results[i::nt] = cres
        return results

    def solve_zero_batch(self, rhs_list, is_harm_signal=False, tol=1e-6, maxiter=200, method=None, batch_size=8):
        """Solve a list of K phi = 0 Wiener-filter problems simultaneously on l <= lmax_dat using batched
        ring-block applies and parallel per-RHS SHTs across self.noise.nthreads.

        rhs_list: if is_harm_signal=True, list of harmonic dat-space signal arrays Dx (for signal-only
          mean-field simulations d_sim = P B Dx, avoiding pixel-map allocation and full-sky synthesis);
          otherwise, list of pixel data tuples d.
        Returns list of (xwf, xbar, u, info) tuples matching solve(None, d, ...)."""
        op, fields, noise = self.op, self.fields, self.noise
        t0 = time.time()
        K = len(rhs_list)
        if K == 0:
            return []
        method = self.default_method if method is None else method
        if method is None:
            method = "whitened"
        if self.prec_mode == "cap" and method == "dual_fcg":
            return self._solve_zero_batch_cap(rhs_list, is_harm_signal, tol, maxiter, t0)
        nt = max(1, int(noise.nthreads))
        ld = int(op.lmax_dat)
        lu = int(op.lmax_unl)
        nf = len(FIELDS[fields])
        if not np.issubdtype(op.ells("dat").dtype, np.integer):
            # flat: data and unlensed coefficients share the (n, n) grid; S_d is zero outside the data band
            same_l, keep_ld, nalm_u = True, None, 0
            op_d = op
            S_d, M_flat = self._get_flat_strip("unl")
            if hasattr(M_flat, "apply_dat_batch"):
                M_batch_d = M_flat.apply_dat_batch
            else:
                def M_batch_d(R_d):
                    return np.stack([M_flat(r) for r in R_d])
        else:
            M_ring = self._get_ring_unl() if method == "dual_fcg" else self.M
            same_l = (lu == ld)
            # At phi = 0, A_0 = I and b = 0 identically on l > lmax_dat, so solve purely on l <= lmax_dat
            # (eliminates _cut and lmax_unl padding on every PCG step!) and zero-pad u once at exit.
            op_d = _CurvedDatOp(op)
            S_d = self.S if same_l else PerMode(op_d, self._C_arr[:ld + 1], "dat", fields).sqrt()
            M_iso_d = self.M_iso if same_l else S_d.one_plus_inv(PerMode(op_d, noise.mean_Ninv_spec("full"), "dat", fields))
            M_batch_d = (lambda R_d: M_ring.apply_dat_batch(R_d, M_iso_dat=M_iso_d)) if hasattr(M_ring, "apply_dat_batch") else M_ring.apply_batch
            keep_ld = None if same_l else (_alm_l(lu) <= ld)
            nalm_u = len(_alm_l(lu))
        maxit0 = max(maxiter, min(1000, 6 * maxiter)) if method == "dual_fcg" else maxiter

        def par_map(fn, items):
            n_it = len(items)
            if nt > 1 and n_it >= 2:
                return list(_get_ring_pool(nt).map(lambda x: fn(x, 1), items))
            return [fn(x, nt) for x in items]

        def A0_batch(P_act):
            n_a = P_act.shape[0]
            SP = [S_d(P_act[i]) for i in range(n_a)]
            NSP = par_map(lambda x, t_: noise.apply_Ninv(x, nthreads=t_), SP)
            out = np.empty_like(P_act)
            for i in range(n_a):
                out[i] = P_act[i] + S_d(NSP[i])
            return out

        results = []
        bs = max(1, int(batch_size))
        with _blas_single_thread():
            for start in range(0, K, bs):
                chunk = rhs_list[start:start + bs]
                nc = len(chunk)
                if is_harm_signal:
                    N_dx = par_map(lambda dx, t_: noise.apply_Ninv(dx, nthreads=t_), chunk)
                else:
                    N_dx = par_map(lambda d_, t_: noise.data_to_harm(d_, nthreads=t_), chunk)
                b_batch = np.stack([S_d(x) for x in N_dx], axis=0)
                U_d, it_list, res_list = _solve_harm_pcg_energy_batch(
                    op_d, A0_batch, M_batch_d, b_batch, tol=tol, maxiter=maxit0, both_norms=True
                )
                xwfs_d = [S_d(U_d[i]) for i in range(nc)]
                if is_harm_signal:
                    diffs = [chunk[i] - xwfs_d[i] for i in range(nc)]
                    xbars = par_map(lambda df, t_: noise.apply_Ninv(df, nthreads=t_), diffs)
                    r_ninv_rs = [None] * nc
                else:
                    res_pairs = par_map(lambda pair, t_: noise.residual_xbar(pair[0], pair[1], nthreads=t_),
                                        list(zip(chunk, xwfs_d)))
                    xbars = [p[0] for p in res_pairs]
                    r_ninv_rs = [p[1] for p in res_pairs]
                elapsed = time.time() - t0
                for i in range(nc):
                    if same_l:
                        u_i = U_d[i]
                        xwf_i = xwfs_d[i]
                    else:
                        u_i = np.zeros((nf, nalm_u), dtype=np.complex128)
                        u_i[:, keep_ld] = U_d[i]
                        xwf_i = np.zeros((nf, nalm_u), dtype=np.complex128)
                        xwf_i[:, keep_ld] = xwfs_d[i]
                    info_i = dict(iters=it_list[i], residuals=res_list[i],
                                  converged=res_list[i][-1] <= tol, seconds=elapsed / K)
                    if r_ninv_rs[i] is not None:
                        info_i["r_ninv_r"] = r_ninv_rs[i]
                    results.append((xwf_i, xbars[i], u_i, info_i))
        return results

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
        if self.prec_mode == "cap" and method == "dual_fcg":
            noise, sel = noise.observed_rings()
            d = d if sel is None else tuple(x[sel] for x in d)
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
        if is_zero and use_curved_cgw:
            self._get_ring_unl()                                      # (set up before the large maps below are made)
        b = noise.apply_ninv_sqrt_pix(d)
        b_sig = (noise.pix_dot(b, b), len(b))

        # Fast phi = 0 path for curved dual_fcg: solve harmonic A_0(C_unl) directly with _RingBlockPrecond
        # or _MultiAxisRingPrecond (no lmax_unl > lmax_dat nullspace at phi = 0), then attach dual y!
        # For disjoint axisymmetric caps (_DisjointCapPrecond), stay in dual space and use Dual Block-Jacobi FCG!
        if is_zero and use_curved_cgw:
            M_ring = self._get_ring_unl()
            if not getattr(M_ring, "is_disjoint", False):
                ld = int(op.lmax_dat)
                lu = int(op.lmax_unl)
                same_l = (lu == ld)
                op_d = _CurvedDatOp(op)
                S_d = self.S if same_l else PerMode(op_d, self._C_arr[:ld + 1], "dat", fields).sqrt()
                M_iso_d = self.M_iso if same_l else S_d.one_plus_inv(
                    PerMode(op_d, noise.mean_Ninv_spec("full"), "dat", fields)
                )
                M_d = (lambda r_d: M_ring.apply_dat(r_d, M_iso_dat=M_iso_d)) if hasattr(M_ring, "apply_dat") else M_ring

                def A0_wh_d(u_v):
                    return u_v + S_d(noise.apply_Ninv(S_d(u_v)))

                b = None
                if len(d[0]) > 1e7:
                    noise.release_sqrt_cache()                        # large maps not needed in the harmonic solve
                b_wh_d = S_d(noise.data_to_harm(d))
                u0_wh_d = None
                if u0 is not None:
                    u0_a = np.asarray(u0, complex)
                    if u0_a.shape == b_wh_d.shape:
                        u0_wh_d = u0_a
                    elif u0_a.shape[0] == b_wh_d.shape[0]:
                        u0_wh_d = np.stack([_cut(a, ld) for a in u0_a])
                maxit0 = max(maxiter, min(1000, 6 * maxiter))
                u_wh_d, it, res = _solve_harm_pcg_energy(op_d, A0_wh_d, M_d, b_wh_d, u0=u0_wh_d, tol=tol, maxiter=maxit0)
                xwf_d = S_d(u_wh_d)
                if same_l:
                    u_wh, xwf = u_wh_d, xwf_d
                else:
                    keep_ld = _alm_l(lu) <= ld
                    u_wh = np.zeros((len(FIELDS[fields]), len(_alm_l(lu))), dtype=np.complex128)
                    u_wh[:, keep_ld] = u_wh_d
                    xwf = np.zeros_like(u_wh)
                    xwf[:, keep_ld] = xwf_d
                sig = noise.signal_to_data(xwf_d)
                for di, si in zip(d, sig):                            # in place: these are large at high resolution
                    np.subtract(di, si, out=si)
                y = noise.apply_ninv_sqrt_pix(sig)
                del sig, si
                xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
                r_ninv_r = noise.pix_dot(y, y)
                u = _DualTagged(u_wh, dual_y=y, dual_b_sig=b_sig)
                info = dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=time.time() - t0, r_ninv_r=r_ninv_r)
                return xwf, xbar, u, info

        # Flat dual_fcg: strip-block and tile (or, without a patch edge, isotropic) harmonic preconditioner
        use_flat_strip = (
            method == "dual_fcg"
            and not curved
            and not getattr(noise, "is_uniform", False)
            and self.prec_mode != "iso"
        )
        if is_zero and use_flat_strip:
            S_d, M_d = self._get_flat_strip("unl")

            def A0_wh_d(u_v):
                return u_v + S_d(noise.apply_Ninv(S_d(u_v)))

            b_wh_d = S_d(noise.data_to_harm(d))
            u0_wh_d = None
            if u0 is not None and np.shape(u0) == b_wh_d.shape:
                u0_wh_d = np.asarray(u0, complex) * op.band_dat
            maxit0 = max(maxiter, min(1000, 6 * maxiter))
            u_wh, it, res = _solve_harm_pcg_energy(op, A0_wh_d, M_d, b_wh_d, u0=u0_wh_d, tol=tol, maxiter=maxit0)
            xwf = S_d(u_wh)
            sig = noise.signal_to_data(xwf)
            y = noise.apply_ninv_sqrt_pix(tuple(di - si for di, si in zip(d, sig)))
            xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
            r_ninv_r = noise.pix_dot(y, y)
            u = _DualTagged(u_wh, dual_y=y, dual_b_sig=b_sig)
            info = dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=time.time() - t0, r_ninv_r=r_ninv_r)
            return xwf, xbar, u, info
        use_curved_cgw = use_curved_cgw or use_flat_strip

        dc = None if use_curved_cgw else self._ensure_dual_cache()

        cap = None
        if self.prec_mode == "cap" and method == "dual_fcg":
            from .caprings import CapDual
            cap = CapDual(self, self._get_cap_prec(), st_eff)

        def A_dual(y):
            if cap is not None:
                return cap.A(y)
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
            if dy is not None and [len(x) for x in dy] == [len(x) for x in b]:      # (prec="cap" leaves out unobserved rings)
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
                if self.prec_mode == "cap":
                    M_fcg = cap.M
                    run_cgw_fcg = True
                elif getattr(M_ring_len, "is_disjoint", False):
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
                    run_cgw_fcg = True
                else:
                    def A0_wh_len(u_v):
                        return u_v + S_len(noise.apply_Ninv(S_len(u_v)))

                    is_multi = getattr(M_ring_len, "is_multi_axis", False)
                    maxiter_in = 250 if is_multi else (120 if snr_max > 1e9 else 60)

                    # Zero-cancellation phi = 0 perturbation FGMRES (when S_len is full-rank on 2..ld):
                    # Write y(phi) = (b - K_0 u_0) + K_0 eta in harmonic dat space.  Then for ANY u_0,
                    #   A_dual(phi) y = b  <==>  (I + R(phi) H_0) eta = u_0 - R(phi)(S_len Xbar_0),
                    # with H_0 = S_len N_eff^-1 S_len = G - I and R(phi) = S_len^-1 D C_unl D^T S_len^-1 ~ I.
                    # Right-preconditioning by G^-1 inside FGMRES evaluates w + R(phi)(H_0 w) with ZERO
                    # subtraction (no sqrt(C/N) cancellation), allowing loose inner PCG tolerances (~5e-3)
                    # and caching (u_0, Xbar_0) across all phi for the same data map d.
                    ld_i = int(op.lmax_dat)
                    if curved:
                        ev_s = np.linalg.eigvalsh(S_len.table[2:]) if ld_i >= 2 else np.zeros(0)
                    else:
                        # flat: the modes the data see (in the band, with a beam response)
                        seen = np.zeros(op.band_dat.shape, bool)
                        if "T" in fields:
                            seen |= noise._bT != 0
                        if "E" in fields:
                            seen |= noise._bP != 0
                        ev_s = np.linalg.eigvalsh(S_len.table[seen.ravel()])
                    s_max_v = float(np.max(ev_s)) if ev_s.size else 0.0
                    can_pert = (s_max_v > 0.0) and bool(np.all(ev_s > 1e-12 * s_max_v))
                    # the identity needs S_len^-1 S_len = 1 on everything the data see: no beam response at l < 2
                    if "T" in fields and np.any(noise.beam_T[:2] != 0):
                        can_pert = False
                    if "E" in fields and np.any(noise.beam_P[:2] != 0):
                        can_pert = False
                    if can_pert and b_sig[0] != 0.0:
                        # (u_0, Xbar_0) at phi = 0, cached per data map; key on the exact data bytes, since a
                        # stale entry from another map would give a wrong y
                        d_sig = self._phi0_data_key(d)
                        cached_p0 = self._phi0_pert_cache.pop(d_sig, None)
                        if cached_p0 is None:
                            b_wh0 = S_len(noise.data_to_harm(d))
                            maxit0 = 400 if is_multi else 150
                            u0_len, _, res0 = _solve_harm_pcg_energy(
                                op_d, A0_wh_len, M_ring_len, b_wh0, tol=1e-4, maxiter=maxit0, both_norms=True
                            )
                            if res0[-1] <= 1e-4:
                                sig0_p = noise.signal_to_data(S_len(u0_len))
                                y0_p = noise.apply_ninv_sqrt_pix(tuple(di - si for di, si in zip(d, sig0_p)))
                                cached_p0 = (u0_len, noise.adj_beam(noise.apply_ninv_sqrt_pix(y0_p)))
                            else:
                                # an inaccurate u_0 inflates the perturbation; use CG-Woodbury instead
                                can_pert = False
                        if cached_p0 is not None:
                            u0_len, xbar0 = cached_p0
                            # bounded LRU cache: at most 32 maps and about 1 GB of harmonic vectors
                            n_keep = int(max(1, min(32, 1e9 // max(u0_len.nbytes + xbar0.nbytes, 1))))
                            while len(self._phi0_pert_cache) >= n_keep:
                                self._phi0_pert_cache.pop(next(iter(self._phi0_pert_cache)))
                            self._phi0_pert_cache[d_sig] = cached_p0
                    run_cgw_fcg = not can_pert

                    if can_pert:
                        if b_sig[0] == 0.0:
                            shp_u = (len(_alm_l(int(op.lmax_unl))),) if curved else op.band_dat.shape
                            shp_x = (len(_alm_l(ld_i)),) if curved else op.band_dat.shape
                            z_u = np.zeros((len(FIELDS[fields]),) + shp_u, dtype=np.complex128)
                            z_x = np.zeros((len(FIELDS[fields]),) + shp_x, dtype=np.complex128)
                            z_y = tuple(np.zeros_like(xi) for xi in b)
                            u = _DualTagged(z_u, dual_y=z_y, dual_b_sig=b_sig, pert_eta=z_x)
                            info = dict(iters=0, residuals=[0.0], converged=True,
                                        seconds=time.time() - t0, r_ninv_r=0.0)
                            return z_u.copy(), z_x, u, info

                        S_len_inv = S_len.pinv(rcond=1e-12)

                        def apply_R(x_v):
                            sx = S_len_inv(x_v)
                            dt = _apply_D(op, st_eff, sx, fields, adjoint=True, grad_only_P=go)
                            dc_v = _apply_D(op, st_eff, self.C(dt), fields, grad_only_P=go)
                            return S_len_inv(dc_v)

                        def apply_B(x_v):
                            return x_v + apply_R(S_len(noise.apply_Ninv(S_len(x_v))))

                        def hnorm(a_v):
                            return np.sqrt(max(_dot(op_d, a_v, a_v), 0.0))

                        # Deep polarization delensing correction inside perturbation FGMRES:
                        # When C_unl^BB << C_len^BB and observed-sky lensed-B S/N > 0.3, the isotropic G^-1
                        # preconditioner misses the O(1) lensed-B and E-B covariance of D C_unl D^T.
                        # Apply a mask-localized Jacobian-weighted delensing correction:
                        #   w0 = G^-1 v, q = N_eff^-1 S_len w0 (strictly zero inside the mask),
                        #   fs = (C_len + N_obs) q, md = M_J D (C_unl + N_unl)^-1 D^T M_J fs,
                        #   delta = S_len^-1 ((C_len + N_obs) md - fs),  w = w0 + G^-1 delta.
                        use_pol_delens = False
                        snr_B_obs = 0.0
                        if "E" in fields and self._Clen_arr is not None:
                            Ninv_obs_d = noise.mean_Ninv_spec("obs")
                            cB_len = self._Clen_arr[:ld_i + 1, 2, 2]
                            cB_unl = self._C_arr[:ld_i + 1, 2, 2]
                            nzB_o = Ninv_obs_d[:, 2, 2] > 0
                            if np.any(nzB_o) and float(np.max(cB_unl)) < 0.5 * float(np.max(cB_len)):
                                snr_B_obs = float(np.max(cB_len[nzB_o] * Ninv_obs_d[nzB_o, 2, 2]))
                                use_pol_delens = (snr_B_obs > 0.3)
                        if use_pol_delens:
                            lu_i = int(op.lmax_unl)
                            Ninv_obs_pm = PerMode(op_d, Ninv_obs_d, "dat", fields)
                            CpN_obs = PerMode(op_d, self._Clen_arr, "dat", fields) + Ninv_obs_pm.pinv()
                            active_m = (np.einsum("kii->ki", Ninv_obs_pm.table) > 0).astype(float).T[:, Ninv_obs_pm.idx]
                            N_unl_obs = _extrapolate_noise(Ninv_obs_d, lu_i, fields)
                            CpN_u = self._C_arr[:lu_i + 1] + N_unl_obs
                            CpN_u[:2] = 0.0
                            Q_obs_unl = PerMode(op, CpN_u, "unl", fields).pinv()
                            J_del = op.jacobian(st_eff)
                            eps_del = max(min(float(self.prec_epsilon), 1e-2), float(op.epsilon))
                            sp_del = bool(getattr(op, "single_prec_ok", False))

                        sx0 = S_len(xbar0)
                        rhs = u0_len - apply_R(sx0)
                        # u_0 sets the scale of the solution; |rhs| (the residual of the phi = 0 solve plus the lensing
                        # change) must not enter, or an inaccurate u_0 would loosen the stopping test
                        ref_scale = max(hnorm(u0_len), 1e-300)

                        eta0 = None
                        if u0 is not None and getattr(u0, "_dual_b_sig", None) == b_sig:
                            pe = getattr(u0, "_pert_eta", None)
                            if pe is not None and np.asarray(pe).shape == u0_len.shape:
                                eta0 = np.asarray(pe, dtype=np.complex128)

                        if eta0 is None:
                            eta = np.zeros_like(rhs)
                            r_p = rhs.copy()
                        else:
                            eta = eta0.copy()
                            r_p = rhs - apply_B(eta)

                        tol_out = 0.5 * tol
                        tol_in_fg = float(np.clip(5e-3 if tol >= 1e-7 else min(5e-3, 1e4 * tol), 1e-6, 5e-3))
                        # With absorbed-residual delensing (G w1 = delta + r0), errors in q_d = N_eff^-1 S_len w0
                        # are amplified by (1 + snr_B_obs) in CpN_obs; scale inner tolerances inversely with
                        # (1 + snr_B_obs) so moderate-depth runs (snr_B ~ 2) stay fast while ultra-deep B-mode
                        # runs (snr_B > 5) tighten automatically.  Only use float32 spin-2 SHTs inside inner PCG
                        # when float32 rounding (snr_E_peak * 1e-7) stays safely below tol_in_w0.
                        if use_pol_delens and tol >= 1e-7:
                            tol_in_w0 = float(np.clip(3e-2 / (1.0 + snr_B_obs), 1e-3, 1e-2))
                            tol_in_w1 = float(np.clip(6e-2 / (1.0 + snr_B_obs), 2e-3, 2e-2))
                        else:
                            tol_in_w0 = tol_in_fg
                            tol_in_w1 = tol_in_fg if snr_B_obs > 5.0 else min(2e-2, 4.0 * tol_in_fg)
                        snr_E_peak = 0.0
                        if use_pol_delens and "E" in fields and self._Clen_arr is not None:
                            Npk_d = noise.max_Ninv_spec(ld_i)
                            nzE_p = Npk_d[:, 1, 1] > 0
                            if np.any(nzE_p):
                                snr_E_peak = float(np.max(self._Clen_arr[:ld_i + 1][nzE_p, 1, 1] * Npk_d[nzE_p, 1, 1]))
                        use_f32_P = (curved and use_pol_delens and (tol >= 1e-7) and ("E" in fields)
                                     and (snr_E_peak * 1e-7 <= 0.5 * tol_in_w0))
                        if use_f32_P:
                            def A0_wh_len_in(u_v):
                                return u_v + S_len(noise.apply_Ninv(S_len(u_v), single_prec_P=True))
                        else:
                            A0_wh_len_in = A0_wh_len
                        res = [hnorm(r_p) / ref_scale]
                        it = 0
                        m_rs = 40      # restart length (bounds the stored Krylov basis)
                        stalled = False
                        res_true_prev = np.inf
                        with _blas_single_thread():
                            while True:
                                while res[-1] > tol_out and it < maxiter and not stalled:
                                    beta = hnorm(r_p)
                                    res_cycle0 = res[-1]
                                    m_cur = min(m_rs, maxiter - it)
                                    V_fg = [r_p / beta]
                                    Z_fg = []
                                    H_fg = np.zeros((m_cur + 1, m_cur), dtype=np.float64)
                                    c_ls = np.zeros(0)
                                    for j in range(m_cur):
                                        w_fg, _, _, r_w0 = _solve_harm_pcg_energy(
                                            op_d, A0_wh_len_in, M_ring_len, V_fg[j], tol=tol_in_w0,
                                            maxiter=maxiter_in, both_norms=False, return_residual=True
                                        )
                                        if not hnorm(w_fg) > 0.0:
                                            stalled = True      # inner breakdown: stop and fall back below
                                            break
                                        if use_pol_delens:
                                            # Since r_w0 = V_fg[j] - (w_fg + S_len N_eff^-1 S_len w_fg),
                                            # q_d = N_eff^-1 S_len w_fg = S_len^-1 (V_fg[j] - w_fg - r_w0) for free!
                                            q_d = S_len_inv(V_fg[j] - w_fg - r_w0)
                                            fs_d = CpN_obs(q_d) * active_m
                                            y_d = _apply_D(op, st_eff, fs_d, fields, adjoint=True, weight=J_del,
                                                           epsilon=eps_del, single_prec=sp_del, grad_only_P=False)
                                            md_d = _apply_D(op, st_eff, Q_obs_unl(y_d), fields, weight=J_del,
                                                            epsilon=eps_del, single_prec=sp_del, grad_only_P=False)
                                            delta_d = S_len_inv((CpN_obs(md_d) - fs_d) * active_m)
                                            w_d, _, _ = _solve_harm_pcg_energy(
                                                op_d, A0_wh_len_in, M_ring_len, delta_d + r_w0, tol=tol_in_w1,
                                                maxiter=maxiter_in, both_norms=False
                                            )
                                            w_fg = w_fg + w_d
                                        it += 1
                                        Z_fg.append(w_fg)
                                        u_vec = apply_B(w_fg)
                                        for _ in range(2):
                                            for i_g in range(j + 1):
                                                hij = _dot(op_d, u_vec, V_fg[i_g])
                                                H_fg[i_g, j] += hij
                                                u_vec = u_vec - hij * V_fg[i_g]
                                        h_next = hnorm(u_vec)
                                        H_fg[j + 1, j] = h_next
                                        V_fg.append(u_vec / h_next if h_next > 1e-15 * beta else np.zeros_like(r_p))
                                        e1 = np.zeros(j + 2, dtype=np.float64)
                                        e1[0] = beta
                                        c_ls, _, _, _ = np.linalg.lstsq(H_fg[:j + 2, :j + 1], e1, rcond=None)
                                        res.append(float(np.linalg.norm(e1 - H_fg[:j + 2, :j + 1] @ c_ls)) / ref_scale)
                                        if res[-1] <= tol_out or not h_next > 1e-15 * beta:
                                            break
                                    for ci, zi in zip(c_ls, Z_fg):
                                        eta = eta + ci * zi
                                    if res[-1] > tol_out and it < maxiter and not stalled:
                                        r_p = rhs - apply_B(eta)       # true residual for the restart
                                        res.append(hnorm(r_p) / ref_scale)
                                        stalled = res[-1] > 0.9 * res_cycle0

                                sig_eta = noise.signal_to_data(S_len(u0_len - eta))
                                y = noise.apply_ninv_sqrt_pix(tuple(di - si for di, si in zip(d, sig_eta)))
                                xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
                                u_wh = self.S(_apply_D(op, st_eff, xbar, fields, adjoint=True, grad_only_P=go))
                                xwf = self.S(u_wh)
                                # Exact algebraic residual: r_dual = K_0 r_B with r_B = u_0 - eta - S_len^-1 D(phi) X_wf
                                r_B = u0_len - eta - S_len_inv(_apply_D(op, st_eff, xwf, fields, grad_only_P=go))
                                r_ninv_r = noise.pix_dot(y, y) + 2.0 * _dot(op_d, S_len(xbar), r_B)
                                # report the recomputed residual r_B (= rhs - B eta in exact arithmetic)
                                res.append(hnorm(r_B) / ref_scale)
                                # stop when the recomputed residual meets tol; otherwise restart from it while it improves
                                if res[-1] <= tol or it >= maxiter or stalled or res[-1] > 0.5 * res_true_prev:
                                    break
                                res_true_prev = res[-1]
                                r_p = r_B
                        if res[-1] <= tol or it >= maxiter:
                            u = _DualTagged(u_wh, dual_y=y, dual_b_sig=b_sig, pert_eta=eta)
                            info = dict(iters=it, residuals=res, converged=res[-1] <= tol,
                                        seconds=time.time() - t0, r_ninv_r=r_ninv_r)
                            return xwf, xbar, u, info
                        # Unconverged with budget remaining: fall through to static dual FCG from current y
                        y0 = y
                        dc = self._ensure_dual_cache()
                        A0_len, M_in_prec = dc["A0_dual_len"], dc["M_static_len"]

                        def M_fcg2(r_pix):
                            return _solve_dual_pcg(A0_len, M_in_prec, r_pix, noise, tol=0.1, maxiter=15)[0]

                        # |b| in the norm of this static fallback preconditioner is not cached: a later warm start
                        # with the CG-Woodbury preconditioner must not reuse it for its stopping test
                        y, r, it2, res2, _ = _solve_dual_fcg(
                            A_dual, M_fcg2, b, noise, y0=y0, tol=tol, maxiter=maxiter - it, m_trunc=6
                        )
                        it, res = it + it2, res + res2
                    else:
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

                if run_cgw_fcg:
                    y, r, it, res, fcg_bnorm = _solve_dual_fcg(
                        A_dual, M_fcg, b, noise, y0=y0, tol=tol, maxiter=maxiter, m_trunc=8, bnorm_cached=bnorm_cached
                    )
                    if res[-1] > tol and it < maxiter:
                        # Breakdown or stagnation of the CG-Woodbury FCG: continue from the current iterate with the
                        # static dual Woodbury inner preconditioner (always SPD with dual_quad_norm)
                        if cap is None:
                            dc = self._ensure_dual_cache()
                            A0_len, M_in_prec = dc["A0_dual_len"], dc["M_static_len"]

                        def M_fcg2(r_pix):
                            if cap is not None:
                                return M_ring_len.apply_dual_bj(r_pix)    # (without the delensing part)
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

        tol: relative residual.  Isotropic noise, and pixel-noise "whitened" with polarization alone unless the
        preconditioner is a ring-block one: |M r| / |M b| (the relative error of Xbar is then up to about 50 tol for
        the pixel noise).  Other "whitened" solves, isotropic ones at a lensed phi with lmax_unl > lmax_dat included, and
        "dual_fcg" at phi = 0 on the flat sky: the largest of that, of the M-energy residual
        sqrt(<r, M r> / <b, M b>) and of 0.2 |r| / |u|, an upper estimate of the error of Xbar.  "data" and "delens"
        with pixel noise: the M-energy residual.  Perturbation solves of "dual_fcg" at a lensed phi: the residual
        relative to the phi = 0 solution.  u0: starting guess (u of a
        previous solution with a compatible method); method: "whitened", "data", "delens", or (pixel noise)
        "dual_fcg"; None: default_method if set, as in the filters of MAPLensing.  For pixel noise, info also carries r_ninv_r = r_pix^T N_pix^-1 r_pix; at phi = 0 "dual_fcg"
        (and every dual method on the flat sky) runs single-level PCG (no lensing transforms) with up to min(1500,
        15 maxiter) iterations (min(1000, 6 maxiter) with ring blocks, strip blocks or tiles); "data" and "delens"
        that do not reach tol at a lensed phi continue as "dual_fcg" for up to maxiter more iterations."""
        op, fields, noise = self.op, self.fields, self.noise
        t0 = time.time()
        method = self.default_method if method is None else method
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
                J = None if st is None else op.jacobian(st)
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
            extended = M is self.M_iso and int(op.lmax_unl) > int(op.lmax_dat) and not (
                st is None or bool(st.get("is_zero", False)))
            if extended:
                M = self._get_M_iso_len()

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
        # the iterations.  The extended isotropic preconditioner is small on modes above lmax_dat that lensing leaves
        # uncoupled, where |M r| hides the error of a warm start: it needs |r| / |u| as well
        use_energy = method == "whitened" and (extended or not noise.is_isotropic and (
            "T" in fields
            or isinstance(M, _curved_preconds())))
        if use_energy:
            u, it, res, r = _solve_harm_pcg_energy(op, A, M, b, u0=u0, tol=tol, maxiter=maxiter, return_residual=True)
        else:
            Mb = M(b)
            bnorm = np.sqrt(_dot(op, Mb, Mb))
            if not np.isfinite(bnorm) or (bnorm == 0 and np.any(b)):
                raise FloatingPointError("invalid preconditioned RHS norm")
            if u0 is None or bnorm == 0:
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
