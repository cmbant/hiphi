"""Hierarchical (HODLR) low-rank factorization of the ring-block matrices of ringblocks.py, and the interface to its C kernels
(_hodlr.c)."""
import ctypes

import numpy as np
import scipy.linalg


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


def _hodlr_nbytes(fac):
    """Memory of the arrays of a factor"""
    if fac[0] == "leaf":
        return fac[1].nbytes
    _, _, f1, f2, U, V, s, c, _ = fac
    return _hodlr_nbytes(f1) + _hodlr_nbytes(f2) + U.nbytes + V.nbytes + s.nbytes + c.nbytes


_NODE_INTS = ("node_type", "node_n", "node_mid", "node_left", "node_right", "node_rank")
_NODE_OFFSETS = ("leaf_off", "u_off", "v_off", "sc_off")
_TASK_INTS = ("task_root", "task_s0", "task_stride", "task_m0")


def _pack_hodlr_forest(factors):
    """Pack the trees factors = [(factor, first coefficient, stride, m == 0), ...] into contiguous flat arrays (lower-triangular
    packed L_inv, transposed U^T/V^T) for the OpenMP C solver _hodlr.c (halving leaf memory and eliminating Python GIL)."""
    out = {k: [] for k in _TASK_INTS + _NODE_INTS + _NODE_OFFSETS + ("node_inv_sa",)}
    data = {"leaf_f64": [], "uv_f64": [], "sc_f64": []}
    size = dict.fromkeys(data, 0)
    tril = {}

    def store(name, a):
        """Append the array a to the data `name`; returns its offset."""
        off = size[name]
        data[name].append(np.ascontiguousarray(a, dtype=np.float64).ravel())
        size[name] += a.size
        return off

    def add_node(**kw):
        for k in _NODE_INTS + _NODE_OFFSETS + ("node_inv_sa",):
            out[k].append(kw.get(k, 0))
        return len(out["node_n"]) - 1

    def add_tree(fac):
        if fac[0] == "leaf":
            n = len(fac[1])
            if n not in tril:
                tril[n] = np.tril_indices(n)
            return add_node(node_n=n, node_left=-1, node_right=-1, node_inv_sa=1.0,
                            leaf_off=store("leaf_f64", fac[1][tril[n]]))
        _, mid, f1, f2, U, V, s, c, sqrt_a = fac
        i = add_node(node_type=1, node_n=len(U) + len(V), node_mid=mid, node_rank=len(s), u_off=store("uv_f64", U.T),
                     v_off=store("uv_f64", V.T), sc_off=store("sc_f64", np.concatenate([s, c])), node_inv_sa=1.0 / float(sqrt_a))
        out["node_left"][i] = add_tree(f1)
        out["node_right"][i] = add_tree(f2)
        return i

    for fac, *task in factors:
        for k, x in zip(_TASK_INTS, [add_tree(fac)] + task):
            out[k].append(x)
    forest = {k: np.array(v, dtype=np.float64 if k == "node_inv_sa" else np.int64 if k in _NODE_OFFSETS else np.int32)
              for k, v in out.items()}
    forest.update({k: np.concatenate(v) if v else np.zeros(1) for k, v in data.items()})
    forest.update(n_tasks=len(factors), max_n=max(out["node_n"], default=1), max_r=max(out["node_rank"], default=0),
                  nbytes=sum(forest[k].nbytes for k in data))
    data.clear()                                  # add_tree refers to itself, which would keep these until a garbage collection
    tril.clear()
    return forest


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _call_hodlr_forest(dll, forest, X, nthreads):
    """Apply packed HODLR forest to complex128 array X of shape (K, nalm) via OpenMP C kernel (coefficients in no tree are
    unchanged)."""
    X = np.ascontiguousarray(X, dtype=np.complex128)
    out = X.copy()
    if forest["n_tasks"] == 0:
        return out
    arrays = _TASK_INTS + _NODE_INTS + _NODE_OFFSETS + ("node_inv_sa", "leaf_f64", "uv_f64", "sc_f64")
    rc = dll.hodlr_solve_forest(forest["n_tasks"], len(X), X.shape[1], forest["max_n"], forest["max_r"], int(nthreads),
                                *[_ptr(forest[k]) for k in arrays], _ptr(X), _ptr(out))
    if rc != 0:
        raise MemoryError("hodlr_solve_forest failed to allocate thread scratch buffers")
    return out


def _apply_2x2(dll, T, x0, x1, nthreads, transpose=False):
    """(T00 x0 + T01 x1, T10 x0 + T11 x1) for complex x0, x1 of shape (..., nalm) and T = (T00, T01, T10, T11) of nalm real
    values each (transpose: with T01 and T10 exchanged); dll: the C kernels, or None"""
    a, b, c, d = T
    if transpose:
        b, c = c, b
    nalm = np.shape(x0)[-1]
    if np.shape(x1) != np.shape(x0) or any(np.shape(t) != (nalm,) for t in (a, b, c, d)):
        raise ValueError(f"the shapes {np.shape(x0)} of x0, {np.shape(x1)} of x1 and {[np.shape(t) for t in T]} of T do "
                         "not match")
    if dll is None:
        return a * x0 + b * x1, c * x0 + d * x1
    x0, x1 = (np.ascontiguousarray(x, dtype=np.complex128) for x in (x0, x1))
    T = [np.ascontiguousarray(t, dtype=np.float64) for t in (a, b, c, d)]
    y0, y1 = np.empty_like(x0), np.empty_like(x1)
    dll.apply_2x2_complex(x0.size // max(nalm, 1), nalm, int(nthreads), *[_ptr(x) for x in (*T, x0, x1, y0, y1)])
    return y0, y1
