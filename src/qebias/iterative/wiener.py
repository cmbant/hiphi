"""
Wiener filter of lensed CMB data at fixed lensing potential (method note, "Iterative reconstruction from maps").

With data d = P B D(phi) X + n, X ~ N(0, C) (unlensed, or partially delensed, CMB to lmax_unl) and a noise model
(IsotropicNoise with diagonal harmonic inverse noise Ninv, or CurvedPixelNoise / FlatPixelNoise with masks, beams
and anisotropic pixel inverse noise N_pix^-1), the Wiener-filtered unlensed CMB and inverse-variance-filtered lensed
residual in harmonic space are

    X_WF = C D^T Xbar,   Xbar = B^T P^T N_pix^-1 (d - P B D X_WF),   Cov = P B D C D^T B^T P^T + N_pix.

Three conjugate-gradient formulations are supported:
  * "whitened": solves (I + C^1/2 D^T B^T P^T N_pix^-1 P B D C^1/2) u = C^1/2 D^T B^T P^T N_pix^-1 d,
    X_WF = C^1/2 u (works for both isotropic and masked/anisotropic pixel noise, and for singular C such as C^BB = 0).
    Preconditioned by the isotropic harmonic diagonal (I + C^1/2 Ninv_mean C^1/2)^-1 (prec="iso") or by a symmetric
    positive-definite two-level preconditioner replacing l <= l_c with an exact coarse-grid Cholesky inverse at phi = 0
    (prec="twolevel", default for non-uniform/masked pixel noise).
  * "data" (isotropic noise only): solves Cov Xbar = d directly in data space, preconditioned by the isotropic
    (C_lensed + N)^-1 on active modes.
  * "delens" (isotropic noise only): solves Cov Xbar = d in data space with the symmetric positive-definite
    Jacobian-weighted delensing preconditioner M_J = M_|J| D Q_unl D^T M_|J|.

Spectra are (lmax + 1, 3, 3) TEB matrices (estimators.teb_matrix); harmonic vectors are stacked arrays of the used
fields ("T", "EB" or "TEB") in the coefficient layout of the operator (packed coefficients, or n x n Fourier grids).
"""
import time

import numpy as np
import scipy.linalg

from ..flatsky.maps import _interp
from ..maps import packed_index
from .operators import _alm_l, _cut

FIELDS = {"T": (0,), "EB": (1, 2), "TEB": (0, 1, 2)}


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
            if not adjoint and grad_only_P and "E" in fields:
                pass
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
        # Each mode count in a disk of radius R is ~ pi * (R / dk)^2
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


class WienerFilter:
    """Wiener filter for operator `op` (CurvedLensingOp or FlatLensingOp), unlensed-frame covariance C ((lmax_unl + 1,
    3, 3), may be singular) and either isotropic inverse noise `Ninv` ((lmax_dat + 1, 3, 3), zero outside the cuts) or
    a `noise` model (IsotropicNoise, CurvedPixelNoise or FlatPixelNoise).  The per-mode matrices (and two-level coarse
    preconditioner, when used) are computed once; call solve() for each deflection state.

    Clen: optional lensed covariance ((lmax_dat + 1, 3, 3)) for the diagonal data-space preconditioner (method="data",
    isotropic noise only).
    N_unl: optional noise spectrum ((lmax_unl + 1, 3, 3)) on the unlensed band for the Jacobian-weighted delensing
    preconditioner (method="delens", isotropic noise only); extrapolated smoothly from Ninv if omitted.
    prec_epsilon: accuracy of the non-uniform transforms inside the delensing preconditioner (default 1e-2).
    prec: whitened-CG preconditioner, "iso" (sky-averaged isotropic harmonic diagonal), "twolevel" (exact coarse-grid
    Cholesky on l <= l_c plus isotropic diagonal above) or "auto" (default: "iso" for isotropic or uniform noise,
    "twolevel" for masked or anisotropic pixel noise).
    chol_max: maximum real degrees of freedom in the coarse Cholesky block of prec="twolevel" (default 400)."""

    def __init__(self, op, C, Ninv=None, fields="TEB", Clen=None, N_unl=None, prec_epsilon=1e-2, noise=None,
                 prec="auto", chol_max=400):
        if noise is None:
            if Ninv is None:
                raise ValueError("need either Ninv or noise")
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
        C_arr = np.asarray(C, float)
        if len(C_arr) < lu + 1:
            raise ValueError(f"C ends at l = {len(C_arr) - 1} < lmax_unl = {op.lmax_unl}")
        self.C = PerMode(op, C_arr, "unl", fields)
        self.S = self.C.sqrt()
        # Safe GRAD_ONLY fast path when unlensed B is identically decoupled/zero
        self._zero_B = ("E" in fields) and not (np.any(C_arr[:lu + 1, :, 2]) or np.any(C_arr[:lu + 1, 2, :]))
        Ninv_mean = noise.mean_Ninv_spec("full")
        self.M_iso = self.S.one_plus_inv(PerMode(op, Ninv_mean, "unl", fields))
        if prec not in ("auto", "iso", "twolevel"):
            raise ValueError("prec must be 'auto', 'iso' or 'twolevel'")
        use_2lvl = (prec == "twolevel" and not noise.is_isotropic) or (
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
            Cd_tab = self.C.table[:int(op.lmax_dat) + 1]
        else:
            Cd_tab = self.C.table * op.band_dat.ravel()[:, None, None]
        eye = np.eye(self.Ninv.nf)
        Ft = np.einsum("kij,kjl->kil", self.Ninv.table,
                       np.linalg.inv(eye + np.einsum("kij,kjl->kil", Cd_tab, self.Ninv.table)))
        self.F0 = self.Ninv._new(Ft)
        self.prec_epsilon = max(float(prec_epsilon), float(op.epsilon))
        self.Q_unl = None
        self.P = None
        if noise.is_isotropic:
            if N_unl is None:
                N_unl = _extrapolate_noise(Ninv_mean, lu, fields)
            else:
                N_unl = np.asarray(N_unl, float)[:lu + 1]
            C_plus_N = C_arr[:lu + 1] + N_unl
            C_plus_N[:2] = 0.0
            self.Q_unl = PerMode(op, C_plus_N, "unl", fields).pinv()
            if Clen is not None:
                if len(Clen) < int(op.lmax_dat) + 1:
                    raise ValueError(f"Clen ends at l = {len(Clen) - 1} < lmax_dat = {op.lmax_dat}")
                Cl = PerMode(op, Clen, "dat", fields).table * keep[:, :, None] * keep[:, None, :]
                self.P = self.N._new(Cl + self.N.table).pinv()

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

    def solve(self, st, d, u0=None, tol=1e-6, maxiter=100, method=None):
        """X_WF (unl space), Xbar (dat space), u and info for data d at deflection state st (pass st=None for
        phi = 0, skipping the lensing transforms).

        tol: relative preconditioned residual |M r| / |M b| (~ relative error of the solution); u0: starting guess (u
        of a previous solution with a compatible method: the whitened variable for "whitened", or Xbar for "data" and
        "delens"); method: "whitened" (default for pixel noise, or when Clen was not given), "data" or "delens"
        (isotropic noise only).  For pixel noise, info also carries r_ninv_r = r_pix^T N_pix^-1 r_pix."""
        op, fields, noise = self.op, self.fields, self.noise
        t0 = time.time()
        if method is None:
            method = "data" if (noise.is_isotropic and self.P is not None) else "whitened"
        if not noise.is_isotropic and method != "whitened":
            raise ValueError(f"cg_method={method!r} requires isotropic harmonic noise; pixel noise uses 'whitened'")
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
            raise ValueError("method must be 'data', 'delens' or 'whitened'")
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
