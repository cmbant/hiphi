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
        out = np.zeros_like(x, dtype=complex)
        for i in range(self.nf):
            for j in range(self.nf):
                c = self.table[:, i, j]
                if np.any(c):
                    out[i] += c[self.idx] * x[j]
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


class WienerFilter:
    """Wiener filter for operator `op` (CurvedLensingOp or FlatLensingOp), unlensed-frame covariance C ((lmax_unl + 1,
    3, 3), may be singular) and either isotropic inverse noise `Ninv` ((lmax_dat + 1, 3, 3), zero outside the cuts) or
    a `noise` model (IsotropicNoise, CurvedPixelNoise or FlatPixelNoise).  The per-mode matrices (and two-level coarse
    preconditioner, when used) are computed once; call solve() for each deflection state.

    Clen: optional lensed covariance ((lmax_dat + 1, 3, 3)) for the diagonal data-space preconditioner (method="data",
    isotropic noise) and pixel-space dual preconditioners (method="data" / "dual_fcg", falling back to C if omitted).
    N_unl: optional noise spectrum ((lmax_unl + 1, 3, 3)) on the unlensed band for the Jacobian-weighted delensing
    preconditioner (method="delens", isotropic noise); extrapolated smoothly from Ninv if omitted.
    prec_epsilon: accuracy of the non-uniform transforms inside the delensing preconditioner (default 1e-2).
    prec: preconditioner mode, "iso" (sky-averaged isotropic harmonic diagonal / single-level dual Woodbury),
    "twolevel" (exact coarse-grid Cholesky on l <= l_c plus isotropic diagonal above, or symmetric two-level dual
    Woodbury), "multigrid" (strictly linear SPD Smith-Zahn-Dore block-LDU V-cycle harmonic multigrid for whitened CG),
    or "auto" (default: "iso" for isotropic or uniform noise, "twolevel" for masked or anisotropic pixel noise).
    chol_max: maximum real degrees of freedom in the coarse low-l block of prec="twolevel" (default 400)."""

    def __init__(self, op, C, Ninv=None, fields=None, Clen=None, N_unl=None, prec_epsilon=1e-2, noise=None,
                 prec="auto", chol_max=400):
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
        if prec not in ("auto", "iso", "twolevel", "multigrid"):
            raise ValueError("prec must be 'auto', 'iso', 'twolevel' or 'multigrid'")
        if prec == "multigrid" and not noise.is_isotropic and not getattr(noise, "is_uniform", False):
            self.prec_mode = "multigrid"
            self.M = _MultigridPrecond(op, noise, C_arr, fields, self.M_iso, chol_max=chol_max)
        else:
            use_2lvl = (prec in ("twolevel", "multigrid") and not noise.is_isotropic) or (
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
        if np.issubdtype(op.ells("dat").dtype, np.integer):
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
        use_2lvl = (self.prec_mode in ("twolevel", "multigrid")) and (curved or ("T" in fields))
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
        dc = self._ensure_dual_cache()
        b = noise.apply_ninv_sqrt_pix(d)
        b_sig = (noise.pix_dot(b, b), len(b))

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
        fcg_bnorm = None
        if is_zero:
            M = dc["M_static_unl"]
            # For dual_fcg, each outer lensed step does up to 15 cheap inner PCG steps, so scale maxiter at phi = 0
            maxit0 = max(maxiter, min(1000, 6 * maxiter)) if method == "dual_fcg" else maxiter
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
            A0_len = dc["A0_dual_len"]
            M_in_prec = dc["M_static_len"]

            def M_fcg(r_pix):
                return _solve_dual_pcg(A0_len, M_in_prec, r_pix, noise, tol=0.1, maxiter=15)[0]

            y, r, it, res, fcg_bnorm = _solve_dual_fcg(
                A_dual, M_fcg, b, noise, y0=y0, tol=tol, maxiter=maxiter, m_trunc=6, bnorm_cached=bnorm_cached
            )
        else:
            raise ValueError("method must be 'whitened', 'data', 'delens' or 'dual_fcg'")

        xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
        u_wh = self.S(_apply_D(op, st_eff, xbar, fields, adjoint=True, grad_only_P=go))
        xwf = self.S(u_wh)
        # Exact variational identity: W (d - P B D X_WF) = y + (b - A_dual y) = y + r
        y_plus_r = tuple(yi + ri for yi, ri in zip(y, r))
        r_ninv_r = noise.pix_dot(y_plus_r, y_plus_r)
        u = _DualTagged(u_wh, dual_y=y, dual_fcg_bnorm=fcg_bnorm, dual_b_sig=b_sig)
        info = dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=time.time() - t0, r_ninv_r=r_ninv_r)
        return xwf, xbar, u, info

    def solve(self, st, d, u0=None, tol=1e-6, maxiter=100, method=None):
        """X_WF (unl space), Xbar (dat space), u and info for data d at deflection state st (pass st=None for
        phi = 0, skipping the lensing transforms).

        tol: relative preconditioned residual |M r| / |M b| (~ relative error of the solution); u0: starting guess (u
        of a previous solution with a compatible method); method: "whitened", "data", "delens", or (pixel noise)
        "dual_fcg".  For pixel noise, the dual methods monitor the M-energy residual sqrt(<r, M r> / <b, M b>), info
        also carries r_ninv_r = r_pix^T N_pix^-1 r_pix, and at phi = 0 "dual_fcg" runs plain PCG with up to
        min(1000, 6 maxiter) cheap iterations (no lensing transforms), so info["iters"] can exceed maxiter there."""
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
        return xwf, xbar, u, info
