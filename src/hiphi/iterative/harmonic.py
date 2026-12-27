"""Isotropic maps on harmonic coefficients, lensing at phi = 0 or not, inner products and the choice of multipoles: what the
Wiener filters (wiener.py) and all their preconditioners share.

Spectra are (lmax + 1, 3, 3) TEB matrices (estimators.teb_matrix); harmonic vectors are stacked arrays of the used
fields ("T", "EB" or "TEB") in the coefficient layout of the operator (packed coefficients, or n x n Fourier grids)."""
import ctypes

import numpy as np

from ..flatsky.maps import _interp
from . import _clib
from .operators import _alm_l, _cut

FIELDS = {"T": (0,), "EB": (1, 2), "TEB": (0, 1, 2)}


def _is_curved(op):
    return np.issubdtype(op.ells("dat").dtype, np.integer)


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
        curved-sky spectra are gathered at each call instead (keeping the memory at one spectrum rather than nf^2
        coefficient arrays)."""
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
            dll = _clib.lib()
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


class _CurvedDatOp:
    """View of a curved-sky operator with coefficients to lmax (default: lmax_dat) alone, for phi = 0."""

    def __init__(self, base_op, lmax=None):
        self._op = base_op
        self.lmax_dat = self.lmax_unl = int(base_op.lmax_dat if lmax is None else lmax)
        self.nthreads = base_op.nthreads

    def ells(self, space):
        return _alm_l(self.lmax_dat)

    def dot(self, a, b):
        return self._op.dot(a, b)


def _whitened(noise, S, **kw):
    """The matrix 1 + S B^T P^T N^-1 P B S at phi = 0."""
    return lambda u: u + S(noise.apply_Ninv(S(u), **kw))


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


def _parse_l_mb_caps(l_mb_max):
    """Parse ring_lmax / l_mb_max into per-field caps (T, E, B), each None or int."""
    if l_mb_max is None:
        return {"T": None, "E": None, "B": None}
    if isinstance(l_mb_max, dict):
        if not set(l_mb_max) <= set("TEBP"):
            raise ValueError(f"the keys of ring_lmax are T, E, B or P (E and B), not {sorted(set(l_mb_max) - set('TEBP'), key=str)}")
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


def _active_fields(C, fields):
    """Indices of the fields with signal"""
    return [k for k, i in enumerate(FIELDS[fields]) if np.any(C[:, i, i] > 0)]


def _peak_snr(C, Ninv, comps):
    """Largest C_l / N_l of the components comps (indices in TEB) over the multipoles with data (0 without any)."""
    out = 0.0
    for i in comps:
        nz = Ninv[:, i, i] > 0
        if np.any(nz):
            out = max(out, float(np.max(C[:len(Ninv)][nz, i, i] * Ninv[nz, i, i])))
    return out


def _te_mixing(S, C, lmax):
    """T_l = S_l^-1 d_l of (T, E) with d_l = diag(C_l)^(1/2), for l <= lmax (1 where S_l is singular), from the per-l symmetric
    square roots S.  T (1 + d N^-1 d)^-1 T^T, the inverse of (T T^T)^-1 + S N^-1 S, needs only the separate blocks of T and E."""
    out = np.tile(np.eye(2), (lmax + 1, 1, 1))
    s = np.sqrt(np.maximum(C[:lmax + 1][:, [0, 1], [0, 1]], 0.0))
    for l in range(2, lmax + 1):
        S2 = S[l, :2, :2]
        if np.all(s[l] > 0) and S2[0, 0] * S2[1, 1] - S2[0, 1] ** 2 > 1e-24 * (S2[0, 0] + S2[1, 1]) ** 2:
            out[l] = np.linalg.solve(S2, np.diag(s[l]))
    return out


def _on_low_l(x, l_low, lmax, low, rest):
    """Packed coefficients x (to lmax) with low(x to l_low) at l <= l_low and rest(x), a new array, above."""
    if l_low == lmax:
        return low(x)
    out = rest(x)
    out[..., _alm_l(lmax) <= l_low] = low(_cut(x, l_low))
    return out


class _CurvedPrecond:
    """Base of the curved-sky preconditioners of 1 + S B^T P^T N^-1 P B S.  A subclass sets `active`, `l_low` and _solve(R),
    the preconditioner on a batch R (K, nf, nalm) of vectors to l_low; the multipoles above get an isotropic one."""

    is_multi_axis = False
    is_disjoint = False
    M_iso_d = None                       # default above l_low for vectors to lmax_dat (None: the identity)

    def _setup(self, op, noise, C, fields, M_iso):
        self.op, self.noise, self.fields, self.nf = op, noise, fields, len(FIELDS[fields])
        self.ld, self.lu = int(op.lmax_dat), int(op.lmax_unl)
        C = np.asarray(C, float)
        self.S = PerMode(op, C[:self.lu + 1], "unl", fields).sqrt()
        self.M_iso = M_iso if M_iso is not None else self.S.one_plus_inv(
            PerMode(op, noise.mean_Ninv_spec("full"), "unl", fields))
        return C

    def _setup_dat(self, C):
        """The same at lmax_dat"""
        self.op_d = _CurvedDatOp(self.op)
        self.S_d = PerMode(self.op_d, C[:self.ld + 1], "dat", self.fields).sqrt()
        self.M_iso_d = self.S_d.one_plus_inv(PerMode(self.op_d, self.noise.mean_Ninv_spec("full"), "dat", self.fields))

    def _apply(self, R, lmax, M_iso):
        def rest(X):
            return X.copy() if M_iso is None else np.stack([M_iso(x) for x in X])
        return _on_low_l(R, self.l_low, lmax, self._solve, rest) if self.active else rest(R)

    def apply_dat_batch(self, R_dat, M_iso_dat=None):
        """For a batch (K, nf, nalm) of vectors to lmax_dat; M_iso_dat: the isotropic preconditioner above l_low."""
        return self._apply(R_dat, self.ld, self.M_iso_d if M_iso_dat is None else M_iso_dat)

    def apply_dat(self, r_dat, M_iso_dat=None):
        return self.apply_dat_batch(r_dat[None], M_iso_dat)[0]

    def apply_batch(self, R):
        """For a batch (K, nf, nalm) of vectors to lmax_unl"""
        return self._apply(R, self.lu, self.M_iso)

    def __call__(self, r):
        return self.apply_batch(r[None])[0]
