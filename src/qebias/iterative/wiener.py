"""
Wiener filter of lensed CMB data at fixed lensing potential (qebias/dev/iterative_map_plan.md, Sec. 2.2).

With data d = D(phi) X + n, X ~ N(0, C) (unlensed, or partially delensed, CMB to lmax_unl) and isotropic noise of
inverse spectrum Ninv (zero outside the multipole cuts and for unused fields), the Wiener-filtered unlensed CMB and the
inverse-variance-filtered lensed residual are

    X_WF = C D^T Cov^-1 d,   Xbar = Cov^-1 d = Ninv (d - D X_WF),   Cov = D C D^T + N.

X_WF = C^1/2 u solves the whitened system (I + C^1/2 D^T Ninv D C^1/2) u = C^1/2 D^T Ninv d, which is positive definite
even where C is singular (C^BB = 0, l < 2); it is solved by conjugate gradients with the isotropic preconditioner
(I + C^1/2 Ninv C^1/2)^-1, exact at phi = 0.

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
        """Per-mode pseudo-inverse (zero rows and columns, e.g. of cut components, stay zero)."""
        return self._new(np.linalg.pinv(self.table, rcond=rcond, hermitian=True))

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


def _apply_D(op, st, x, fields, adjoint=False):
    args = [None, None, None]
    for k, i in enumerate(FIELDS[fields]):
        args[i] = x[k]
    out = (op.adjoint if adjoint else op.forward)(st, *args)
    return np.stack([out[i] for i in FIELDS[fields]])


def _dot(op, a, b):
    return sum(op.dot(x, y) for x, y in zip(a, b))


class WienerFilter:
    """Wiener filter for operator `op` (CurvedLensingOp or FlatLensingOp), unlensed-frame covariance C ((lmax_unl + 1,
    3, 3), may be singular) and inverse noise Ninv ((lmax_dat + 1, 3, 3), zero outside the cuts) of the used fields.
    The per-mode matrices are computed once; call solve() for each deflection state.

    Clen: optional lensed covariance ((lmax_dat + 1, 3, 3)) for the data-space solver (method="data"): conjugate
    gradients on Cov Xbar = d, Cov = D C D^T + N, preconditioned by (Clen + N)^-1 on the modes with Ninv > 0.  Unlike
    the whitened system its conditioning does not degrade with the signal to noise, and it captures the power lensed
    in from l > lmax_dat that leaves the whitened system ill-conditioned when lmax_unl > lmax_dat."""

    def __init__(self, op, C, Ninv, fields="TEB", Clen=None):
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        self.op, self.fields = op, fields
        if len(C) < int(op.lmax_unl) + 1:
            raise ValueError(f"C ends at l = {len(C) - 1} < lmax_unl = {op.lmax_unl}")
        self.C = PerMode(op, C, "unl", fields)
        self.S = self.C.sqrt()
        self.Ninv = PerMode(op, Ninv, "dat", fields)
        self.M = self.S.one_plus_inv(PerMode(op, Ninv, "unl", fields))
        self.N = self.Ninv.pinv()
        self.P = None
        if Clen is not None:
            if len(Clen) < int(op.lmax_dat) + 1:
                raise ValueError(f"Clen ends at l = {len(Clen) - 1} < lmax_dat = {op.lmax_dat}")
            keep = (np.abs(np.einsum("kii->ki", self.Ninv.table)) > 0).astype(float)
            self._mask = keep.T[:, self.Ninv.idx]           # data modes with Ninv > 0, layout of the stacked data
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

    def solve(self, st, d, u0=None, tol=1e-6, maxiter=100, method=None):
        """X_WF (unl space), Xbar (dat space), u and info for the stacked data d at the deflection state st.

        tol: relative preconditioned residual |M r| / |M b| (~ relative error of the solution); u0: starting guess (u
        of a previous solution with the same method: the whitened variable, or Xbar for method="data"); method:
        "data" (default when Clen was given) or "whitened"."""
        op, fields = self.op, self.fields
        t0 = time.time()
        if method is None:
            method = "data" if self.P is not None else "whitened"
        if method == "data":
            if self.P is None:
                raise ValueError("method='data' needs Clen")
            C, N, M = self.C, self.N, self.P

            def A(x):
                return _apply_D(op, st, C(_apply_D(op, st, x, fields, adjoint=True)), fields) * self._mask + N(x)

            b = d * self._mask
        elif method == "whitened":
            S, Ninv, M = self.S, self.Ninv, self.M

            def A(u):
                return u + S(_apply_D(op, st, Ninv(_apply_D(op, st, S(u), fields)), fields, adjoint=True))

            b = S(_apply_D(op, st, Ninv(d), fields, adjoint=True))
        else:
            raise ValueError("method must be 'data' or 'whitened'")
        # stop on the preconditioned residual |M r| / |M b| (~ relative error of u): the plain residual is dominated
        # by the modes of high signal to noise and leaves the others inaccurate
        Mb = M(b)
        bnorm = np.sqrt(_dot(op, Mb, Mb))
        u = np.zeros_like(b) if u0 is None else np.array(u0, complex)
        r = b - A(u) if u0 is not None else b.copy()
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
        if method == "data":
            xbar = u
            xwf = self.C(_apply_D(op, st, xbar, fields, adjoint=True))
        else:
            xwf = self.S(u)
            xbar = self.Ninv(d - _apply_D(op, st, xwf, fields))
        return xwf, xbar, u, dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=time.time() - t0)
