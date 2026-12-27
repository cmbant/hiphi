"""Bessel functions J_n of integer order on many arguments: all orders 0..nmax by Miller's downward recurrence
(jn_upto), and a few low orders by upward recurrence from J_0, J_1 (j_small_orders)."""
import numpy as np
import scipy.special as sps


def jn_upto(nmax, z):
    """J_0 .. J_nmax at z >= 0 (array): array (nmax + 1, *z.shape), from Miller's downward recurrence normalized by
    J_0 + 2 sum_k J_2k = 1 (absolute error ~1e-14)."""
    z = np.asarray(z, float)
    zf = z.ravel()
    out = np.zeros((nmax + 1, zf.size))
    if zf.size == 0:
        return out.reshape((nmax + 1,) + z.shape)
    small = zf < 1e-12
    zz = np.where(small, 1.0, zf)
    top = max(nmax, zf.max())
    N = int(top + 30 + 3 * np.sqrt(top + 1))
    N += N % 2
    jp1 = np.zeros_like(zz)
    j = np.full_like(zz, 1e-300)
    norm = np.zeros_like(zz)
    inv = 2.0 / zz
    for k in range(N, 0, -1):
        jm1 = k * inv * j - jp1            # J_{k-1} (unnormalized)
        if k - 1 <= nmax:
            out[k - 1] = jm1
        if (k - 1) % 2 == 0 and k > 1:
            norm += 2 * jm1
        jp1, j = j, jm1
        big = np.abs(j) > 1e200
        if big.any():
            j[big] *= 1e-200
            jp1[big] *= 1e-200
            norm[big] *= 1e-200
            out[:, big] *= 1e-200
    norm += j
    out /= norm
    out[:, small] = 0.0
    out[0, small] = 1.0
    return out.reshape((nmax + 1,) + z.shape)


def j_small_orders(nmax, z):
    """J_0 .. J_nmax (small nmax >= 1) at z >= 0: upward recurrence from J_0, J_1 where z > 2 nmax + 2 (stable
    there), scipy's jv elsewhere.  Array (nmax + 1, *z.shape)."""
    z = np.asarray(z, float)
    nmax = max(int(nmax), 1)
    out = np.empty((nmax + 1,) + z.shape)
    out[0] = sps.j0(z)
    out[1] = sps.j1(z)
    low = z <= 2 * nmax + 2
    zs = np.where(low, np.inf, z)                                  # (these are replaced below)
    for n in range(1, nmax):
        out[n + 1] = 2 * n / zs * out[n] - out[n - 1]
    if low.any():
        for n in range(2, nmax + 1):
            out[n][low] = sps.jv(n, z[low])
    return out
