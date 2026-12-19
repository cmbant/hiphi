"""
Wiener filter of lensed CMB data at fixed lensing potential (method note, "Iterative reconstruction from maps").

With data d = D(phi) X + n, X ~ N(0, C) (unlensed, or partially delensed, CMB to lmax_unl) and isotropic noise of
inverse spectrum Ninv (zero outside the multipole cuts and for unused fields), the Wiener-filtered unlensed CMB and the
inverse-variance-filtered lensed residual are

    X_WF = C D^T Cov^-1 d,   Xbar = Cov^-1 d = Ninv (d - D X_WF),   Cov = D C D^T + N.

Three conjugate-gradient formulations are supported:
  * "whitened": solves (I + C^1/2 D^T Ninv D C^1/2) u = C^1/2 D^T Ninv d, X_WF = C^1/2 u, preconditioned by
    (I + C^1/2 Ninv C^1/2)^-1 (exact at phi = 0; positive definite even where C is singular, e.g. C^BB = 0).
  * "data": solves Cov Xbar = d directly in data space, preconditioned by the isotropic (C_lensed + N)^-1 on active
    modes (conditioning does not degrade at high S/N at the data cut when lmax_unl > lmax_dat).
  * "delens": solves Cov Xbar = d in data space with the symmetric positive-definite Jacobian-weighted delensing
    preconditioner M_J = M_|J| D Q_unl D^T M_|J|, where Q_unl = (C + N_ext)^-1 on l >= 2 and |J| = det(I + grad alpha).
    Because D^T M_|J| = D^-1 up to band-edge truncation, M_J captures the exact realization-dependent E -> B lensing
    covariance to all orders in phi without C/N amplification of E -> B leakage, reducing TEB and high-S/N EB iteration
    counts by an order of magnitude.

Spectra are (lmax + 1, 3, 3) TEB matrices (estimators.teb_matrix); vectors are stacked arrays of the used fields
("T", "EB" or "TEB") in the coefficient layout of the operator (packed coefficients, or n x n Fourier grids).
"""
import time

import numpy as np

from ..flatsky.maps import _interp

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


def _apply_D(op, st, x, fields, adjoint=False, weight=None, epsilon=None, single_prec=False):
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
        # Interpolate inside [nz[0], nz[-1]], clamp below nz[0]
        arr = np.interp(l_all, nz.astype(float), logv)
        # Above nz[-1]: fit non-negative slope in l(l+1) over the top multipoles (beam deconvolution)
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


class WienerFilter:
    """Wiener filter for operator `op` (CurvedLensingOp or FlatLensingOp), unlensed-frame covariance C ((lmax_unl + 1,
    3, 3), may be singular) and inverse noise Ninv ((lmax_dat + 1, 3, 3), zero outside the cuts) of the used fields.
    The per-mode matrices are computed once; call solve() for each deflection state.

    Clen: optional lensed covariance ((lmax_dat + 1, 3, 3)) for the diagonal data-space preconditioner (method="data").
    N_unl: optional noise spectrum ((lmax_unl + 1, 3, 3)) on the unlensed band for the Jacobian-weighted delensing
    preconditioner (method="delens"); extrapolated smoothly from Ninv if omitted.
    prec_epsilon: accuracy of the non-uniform transforms inside the delensing preconditioner (default 1e-2; the exact
    system still uses op.epsilon)."""

    def __init__(self, op, C, Ninv, fields="TEB", Clen=None, N_unl=None, prec_epsilon=1e-2):
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        self.op, self.fields = op, fields
        lu = int(op.lmax_unl)
        if len(C) < lu + 1:
            raise ValueError(f"C ends at l = {len(C) - 1} < lmax_unl = {op.lmax_unl}")
        self.C = PerMode(op, C, "unl", fields)
        self.S = self.C.sqrt()
        self.Ninv = PerMode(op, Ninv, "dat", fields)
        self.M = self.S.one_plus_inv(PerMode(op, Ninv, "unl", fields))
        self.N = self.Ninv.pinv()
        keep = (np.abs(np.einsum("kii->ki", self.Ninv.table)) > 0).astype(float)
        self._mask = keep.T[:, self.Ninv.idx]           # data modes with Ninv > 0, layout of the stacked data
        # Exact phi = 0 inverse covariance F0 = Ninv (I + C_dat Ninv)^-1 on active modes
        Cd = PerMode(op, C, "dat", fields)
        eye = np.eye(self.Ninv.nf)
        Ft = np.einsum("kij,kjl->kil", self.Ninv.table,
                       np.linalg.inv(eye + np.einsum("kij,kjl->kil", Cd.table, self.Ninv.table)))
        self.F0 = self.Ninv._new(Ft)
        # Unlensed-frame inverse covariance Q_unl = (C + N_unl)^-1 on l >= 2 for method="delens"
        if N_unl is None:
            N_unl = _extrapolate_noise(Ninv, lu, fields)
        else:
            N_unl = np.asarray(N_unl, float)[:lu + 1]
        C_plus_N = np.asarray(C, float)[:lu + 1] + N_unl
        C_plus_N[:2] = 0.0
        self.Q_unl = PerMode(op, C_plus_N, "unl", fields).pinv()
        self.prec_epsilon = max(float(prec_epsilon), float(op.epsilon))
        self.P = None
        if Clen is not None:
            if len(Clen) < int(op.lmax_dat) + 1:
                raise ValueError(f"Clen ends at l = {len(Clen) - 1} < lmax_dat = {op.lmax_dat}")
            Cl = PerMode(op, Clen, "dat", fields).table * keep[:, :, None] * keep[:, None, :]
            self.P = self.N._new(Cl + self.N.table).pinv()

    def stack(self, t=None, e=None, b=None):
        """Stacked vector of the used fields from (T, E, B) (unused ones may be None)."""
        return np.stack([np.asarray((t, e, b)[i], complex) for i in FIELDS[self.fields]])

    def unstack(self, x):
        out = [None, None, None]
        for k, i in enumerate(FIELDS[self.fields]):
            out[i] = x[k]
        return tuple(out)

    def solve_zero(self, d):
        """Exact analytic solution (xwf, xbar) at phi = 0 (D(0) = I), with zero CG iterations."""
        xbar = self.F0(d)
        # Embed xbar (dat) into unl space (padded with zeros for l > lmax_dat on curved sky)
        if np.issubdtype(self.op.ells("dat").dtype, np.integer):
            from .operators import _cut
            lu = int(self.op.lmax_unl)
            xbar_u = np.stack([_cut(x, lu) for x in xbar])
        else:
            xbar_u = xbar
        xwf = self.C(xbar_u)
        return xwf, xbar

    def solve(self, st, d, u0=None, tol=1e-6, maxiter=100, method=None):
        """X_WF (unl space), Xbar (dat space), u and info for the stacked data d at the deflection state st.

        tol: relative preconditioned residual |M r| / |M b| (~ relative error of the solution); u0: starting guess (u
        of a previous solution with a compatible method: the whitened variable for "whitened", or Xbar for "data" and
        "delens"); method: "data" (default when Clen was given), "delens" (data space with Jacobian-weighted delensing
        preconditioner) or "whitened"."""
        op, fields = self.op, self.fields
        t0 = time.time()
        if method is None:
            method = "data" if self.P is not None else "whitened"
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
                sp = getattr(op, "single_prec_ok", False) and tol >= 1e-6     # float32 preconditioner transforms (sphere)

                def M(r):
                    rm = r * mask
                    y = _apply_D(op, st, rm, fields, adjoint=True, weight=J, epsilon=eps_p, single_prec=sp)
                    return _apply_D(op, st, Q(y), fields, weight=J, epsilon=eps_p, single_prec=sp) * mask

            def A(x):
                return _apply_D(op, st, C(_apply_D(op, st, x, fields, adjoint=True)), fields) * mask + N(x)

            b = d * mask
        elif method == "whitened":
            S, Ninv, M = self.S, self.Ninv, self.M

            def A(u):
                return u + S(_apply_D(op, st, Ninv(_apply_D(op, st, S(u), fields)), fields, adjoint=True))

            b = S(_apply_D(op, st, Ninv(d), fields, adjoint=True))
        else:
            raise ValueError("method must be 'data', 'delens' or 'whitened'")
        # stop on the preconditioned residual |M r| / |M b| (~ relative error of u): the plain residual is dominated
        # by the modes of high signal to noise and leaves the others inaccurate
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
                alpha = rz / _dot(op, p, Ap)
                u += alpha * p
                r -= alpha * Ap
                z = M(r)
                res.append(np.sqrt(_dot(op, z, z)) / bnorm)
                if res[-1] < tol:
                    break
                rz_new = _dot(op, r, z)
                p = z + (rz_new / rz) * p
                rz = rz_new
        if method in ("data", "delens"):
            xbar = u
            xwf = self.C(_apply_D(op, st, xbar, fields, adjoint=True))
        else:
            xwf = self.S(u)
            xbar = self.Ninv(d - _apply_D(op, st, xwf, fields))
        return xwf, xbar, u, dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=time.time() - t0)
