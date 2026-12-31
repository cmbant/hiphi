"""Conjugate-gradient solvers of the Wiener filters, for harmonic vectors and for tuples of pixel maps."""
import numpy as np

from ._threads import _blas_single_thread
from .harmonic import _dot


def _axpy(x, c, y):
    """x + c y for tuples of maps"""
    return tuple(a + c * b for a, b in zip(x, y))


def _start_dual(A, M, b, noise, y0, bnorm=None):
    """The state (y, r, z = M r, <r, z>, |b|_M) of a solver of A y = b from the starting guess y0, and whether M is positive
    there (otherwise: a breakdown, not convergence)."""
    if y0 is None:
        y, r = tuple(np.zeros_like(x) for x in b), tuple(x.copy() for x in b)
    else:
        y = tuple(x.copy() for x in y0)
        r = _axpy(b, -1.0, A(y))
    z = M(r)
    rz = noise.pix_dot(r, z)
    if y0 is None:
        bnorm = np.sqrt(max(rz, 0.0))
    elif bnorm is None or not bnorm > 0:
        bnorm = np.sqrt(max(noise.pix_dot(b, M(b)), 0.0))
    ok = np.isfinite(rz) and np.isfinite(bnorm) and bnorm > 0.0 and rz >= 0.0 and (rz > 0.0 or noise.pix_dot(r, r) == 0.0)
    return y, r, z, rz, float(bnorm), ok


def _solve_dual_pcg(A, M, b, noise, y0=None, tol=1e-6, maxiter=200):
    """Preconditioned CG for pixel-space dual SPD system A y = b; returns y, r, iterations, residuals.

    Monitors the M-energy residual norm sqrt(<r, M r> / <b, M b>) ~ sqrt((||du||^2 + ||dy||^2) / (||u||^2 + ||y||^2)),
    with equality for M = A^-1. Its accuracy as an error estimate depends on the preconditioner."""
    return _solve_dual(A, M, b, noise, y0, tol, maxiter, 0)[:4]


def _solve_dual_fcg(A, M, b, noise, y0=None, tol=1e-6, maxiter=200, m_trunc=6, bnorm_cached=None):
    """Truncated Flexible CG (Notay 2000) for pixel-space dual SPD system A y = b with nonlinear/inner-CG M; as _solve_dual_pcg,
    and returns |b|_M last, which can be given as bnorm_cached."""
    return _solve_dual(A, M, b, noise, y0, tol, maxiter, m_trunc, bnorm_cached)


def _solve_dual(A, M, b, noise, y0, tol, maxiter, m_trunc, bnorm=None):
    """CG (m_trunc = 0), or flexible CG that keeps the directions conjugate to the last m_trunc ones explicitly"""
    if noise.pix_dot(b, b) == 0.0:
        zero = tuple(np.zeros_like(x) for x in b)
        return zero, zero, 0, [0.0], 0.0
    y, r, z, rz, bnorm, ok = _start_dual(A, M, b, noise, y0, bnorm)
    if not ok:
        return y, r, 0, [np.inf], bnorm
    res = [np.sqrt(rz) / bnorm]
    it = 0
    if res[-1] > tol:
        last = []                                                     # (direction d, A d, <d, A d>)
        p = z
        for it in range(1, maxiter + 1):
            if m_trunc:
                p = z
                for d, Ad, dAd in last:
                    p = _axpy(p, -noise.pix_dot(z, Ad) / dAd, d)
            Ap = A(p)
            pAp = noise.pix_dot(p, Ap)
            if not 0 < pAp < np.inf:                                  # (the last iterate and its residual stay)
                break
            alpha = (noise.pix_dot(p, r) if m_trunc else rz) / pAp
            y, r = _axpy(y, alpha, p), _axpy(r, -alpha, Ap)
            if m_trunc:
                last = (last + [(p, Ap, pAp)])[-m_trunc:]
            z = M(r)
            rz_new = noise.pix_dot(r, z)
            if not 0 < rz_new < np.inf:
                res.append(0.0 if noise.pix_dot(r, r) == 0 else np.inf)  # (0: solved exactly)
                break
            res.append(np.sqrt(rz_new) / bnorm)
            if res[-1] <= tol:
                break
            if not m_trunc:
                p = _axpy(z, rz_new / rz, p)
            rz = rz_new
    return y, r, it, res, bnorm


class _HarmonicError:
    """The error measure of the harmonic solvers for A u = b, given z = M b (see _solve_harm_pcg_energy)"""

    def __init__(self, op, b, Mb, both_norms):
        self.op, self.both, self.bb, self.bMb = op, both_norms, _dot(op, b, b), _dot(op, b, Mb)
        self.en_b = np.sqrt(max(self.bMb, 0.0))
        self.l2_b = np.sqrt(_dot(op, Mb, Mb)) if both_norms else 0.0

    def __call__(self, u, r, z, rz):
        op = self.op
        e = np.sqrt(rz) / self.en_b if self.en_b > 0.0 else 0.0
        if self.both:
            if self.l2_b > 0.0:
                e = max(e, np.sqrt(_dot(op, z, z)) / self.l2_b)
            uu = _dot(op, u, u)
            if uu > 0.0:
                # |r| / |u| is ~2..8x larger than relative Xbar error; subtract float64 roundoff floor
                e = max(e, 0.2 * np.sqrt(_dot(op, r, r) / uu) - 1e-13 * np.sqrt(self.bb / uu))
        return e


def _solve_harm_pcg_energy(op, A, M, b, u0=None, tol=1e-6, maxiter=100, both_norms=True, return_residual=False):
    """Harmonic-space PCG monitoring the M-energy norm sqrt(<r, M r> / <b, M b>) and, when both_norms=True,
    also the preconditioned residual |M r| / |M b| and the whitened-residual xbar proxy |r| / |u| (since
    S D^T (Xbar - Xbar*) = (u - u*) + r). The last test helps catch errors hidden by M at high C/N.
    Returns u, iterations, residuals (and r)."""
    # Keep OpenBLAS single-threaded during PCG so BLAS worker threads do not spin-wait against ducc0 / OpenMP.
    with _blas_single_thread():
        out = _harm_pcg_energy(op, A, M, b, u0, tol, maxiter, both_norms)
    return out if return_residual else out[:3]


def _norm_ok(op, r, rz):
    """Whether rz = <r, M r> can be from a positive-definite M: zero only for r = 0.  False for NaN."""
    return 0 < rz < np.inf or (rz == 0 and _dot(op, r, r) == 0)


def _harm_pcg_energy(op, A, M, b, u0, tol, maxiter, both_norms):
    if _dot(op, b, b) == 0.0:
        return np.zeros_like(b), 0, [0.0], np.zeros_like(b)
    z = M(b)
    err = _HarmonicError(op, b, z, both_norms)
    if u0 is None:
        u, r, rz = np.zeros_like(b), b.copy(), err.bMb
    else:
        u = np.array(u0, complex)
        r = b - A(u)
        z = M(r)
        rz = _dot(op, r, z)
    if not (0 < err.bMb < np.inf and _norm_ok(op, r, rz)):             # (also not converged with NaN)
        return u, 0, [np.inf], r
    res = [err(u, r, z, rz)]
    it = 0
    refreshed = False
    if res[-1] > tol:
        p = z.copy()
        for it in range(1, maxiter + 1):
            Ap = A(p)
            pAp = _dot(op, p, Ap)
            if not 0 < pAp < np.inf:                                  # (the last iterate and its residual stay)
                break
            alpha = rz / pAp
            u += alpha * p
            r -= alpha * Ap
            z = M(r)
            rz_new = _dot(op, r, z)
            if not _norm_ok(op, r, rz_new):
                res.append(np.inf)
                break
            e_cur = err(u, r, z, rz_new)
            # At extreme C/N (tol < 1e-8), refresh r = b - A(u) once upon reaching tol to eliminate float64 drift
            if e_cur <= tol and tol < 1e-8 and not refreshed:
                refreshed = True
                r = b - A(u)
                z = M(r)
                rz_new = _dot(op, r, z)
                if not _norm_ok(op, r, rz_new):
                    res.append(np.inf)
                    break
                e_cur = err(u, r, z, rz_new)
                if e_cur > tol:
                    res.append(e_cur)
                    p = z.copy()
                    rz = rz_new
                    continue
            res.append(e_cur)
            if res[-1] <= tol:
                break
            if not rz > 0.0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
    return u, it, res, r


def _solve_harm_pcg_energy_batch(op, A_batch, M_batch, b_batch, tol=1e-6, maxiter=100, both_norms=True):
    """Solve K independent harmonic SPD systems A u_k = b_k simultaneously with batched preconditioner M_batch
    and batched operator A_batch, with the stopping criterion of _solve_harm_pcg_energy for each RHS (but without its
    recomputed residual at tol < 1e-8).
    Converged RHS drop out of the active set immediately so no extra work is performed on them."""
    K = len(b_batch)
    if K == 0:
        return b_batch.copy(), [], []
    with _blas_single_thread():
        U, R = np.zeros_like(b_batch), b_batch.copy()
        P = np.array(M_batch(b_batch))
        errs = [_HarmonicError(op, b, z, both_norms) for b, z in zip(b_batch, P)]
        rz = [e.bMb for e in errs]
        res = [[0.0] if e.bb == 0.0 else [e(u, r, z, e.bMb)] if np.isfinite(e.bMb) and e.bMb > 0.0 else [np.inf]
               for e, u, r, z in zip(errs, U, R, P)]
        iters = [0] * K
        active = [k for k in range(K) if tol < res[k][-1] < np.inf]
        for it in range(1, maxiter + 1):
            if not active:
                break
            still = []
            for k, Ap in zip(active, A_batch(P[active])):
                pAp = _dot(op, P[k], Ap)
                if not 0 < pAp < np.inf:
                    continue
                alpha = rz[k] / pAp
                U[k] += alpha * P[k]
                R[k] -= alpha * Ap
                iters[k] = it
                still.append(k)
            if not still:
                break
            active = []
            for k, z in zip(still, M_batch(R[still])):
                rz_new = _dot(op, R[k], z)
                if not _norm_ok(op, R[k], rz_new):
                    res[k].append(np.inf)
                    continue
                res[k].append(errs[k](U[k], R[k], z, rz_new))
                if res[k][-1] > tol and rz[k] > 0.0:
                    P[k] = z + (rz_new / rz[k]) * P[k]
                    rz[k] = rz_new
                    active.append(k)
    return U, iters, res


def _solve_harm_pcg(op, A, M, b, u0=None, tol=1e-6, maxiter=100):
    """PCG with the preconditioned residual |M r| / |M b| alone; returns u, iterations, residuals and r."""
    z = M(b)
    bnorm = np.sqrt(_dot(op, z, z))
    rz = _dot(op, b, z)
    if not np.isfinite(bnorm) or (bnorm == 0 and np.any(b)) or not _norm_ok(op, b, rz):
        raise FloatingPointError("invalid preconditioned RHS norm")
    if u0 is None or bnorm == 0:
        u, r = np.zeros_like(b), b.copy()
    else:
        u = np.array(u0, complex)
        r = b - A(u)
        z = M(r)
        rz = _dot(op, r, z)
        if not _norm_ok(op, r, rz):
            return u, 0, [np.inf], r
    res = [np.sqrt(_dot(op, z, z)) / bnorm if bnorm > 0 else 0.0]
    it = 0
    if res[-1] > tol:
        p = z.copy()
        for it in range(1, maxiter + 1):
            Ap = A(p)
            pAp = _dot(op, p, Ap)
            if not 0 < pAp < np.inf:                                  # (the last iterate and its residual stay)
                break
            alpha = rz / pAp
            u += alpha * p
            r -= alpha * Ap
            z = M(r)
            rz_new = _dot(op, r, z)
            if not _norm_ok(op, r, rz_new):
                res.append(np.inf)
                break
            res.append(np.sqrt(_dot(op, z, z)) / bnorm)
            if res[-1] <= tol:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
    return u, it, res, r
