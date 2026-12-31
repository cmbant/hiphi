"""
One-dimensional spin correlation functions and two-point spin kernels on the sphere (ducc0).

Conventions.  Spin-s harmonics as in ducc0/healpy; the spin-s coefficient of a spin-s function is
f_lm = int d^2n conj(sY_lm(n)) f(n).  The two-point kernel of a spectrum c_l is

    K^{s s'}[c](n1, n2) = sum_lm c_l  sY_lm(n1) conj(s'Y_lm(n2))
                        = exp(i s psi1) exp(-i s' psi2) sum_l (2l+1)/(4 pi) c_l d^l_{s s'}(beta),

with beta the angle between the points, and psi1 (psi2) the angle at n1 (n2), measured from e_theta towards e_phi,
of the direction of the great circle from n1 to n2 (at n2: continuing away from n1).  [Checked numerically against
ducc0 in tests/test_wigner.py.]
"""
from math import comb

import ducc0
import numpy as np

from . import config

_U = lambda *a: np.array(a, dtype=np.uint64)


def gl_unit(n):
    """Gauss-Legendre nodes (increasing) and weights on [-1, 1] (as numpy.polynomial.legendre.leggauss, faster)."""
    th, w = gl_nodes(n)
    return -np.cos(th), w


def gl_nodes(n):
    """Gauss-Legendre colatitudes (increasing) and weights in cos(theta)."""
    th = ducc0.misc.GL_thetas(n)
    w = ducc0.misc.GL_weights(n, 1) / (2 * np.pi)
    o = np.argsort(th)
    return th[o].copy(), w[o].copy()


def wig(cl, theta, s1, s2):
    """sum_l (2l+1)/(4 pi) cl_l d^l_{s1 s2}(theta), for real or complex cl."""
    cl = np.asarray(cl)
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 1:
        return wig(cl, theta.ravel(), s1, s2).reshape(theta.shape)
    if np.iscomplexobj(cl):
        if not np.any(cl.imag):
            return wig(cl.real, theta, s1, s2)
        if not np.any(cl.real):
            return 1j * wig(cl.imag, theta, s1, s2)
        return wig(cl.real, theta, s1, s2) + 1j * wig(cl.imag, theta, s1, s2)
    if len(cl) - 1 < max(abs(s1), abs(s2)):
        return np.zeros(theta.shape)
    # d^l_{s1 s2} = (-1)^(s1-s2) d^l_{s2 s1} = d^l_{-s2,-s1};  use m = |.| >= 0 as the ducc "m" and the other as spin
    if abs(s1) < abs(s2):
        return (-1) ** (s1 - s2) * wig(cl, theta, s2, s1)
    if s1 < 0:
        return (-1) ** (s1 - s2) * wig(cl, theta, -s1, -s2)
    lmax = len(cl) - 1
    theta = np.ascontiguousarray(theta, dtype=float)
    pref = np.sqrt((2 * np.arange(lmax + 1) + 1) / (4 * np.pi))
    if s2 == 0:
        alm = (pref * cl).astype(complex)[None, :]
        leg = ducc0.sht.alm2leg(alm=alm, spin=0, lmax=lmax, mval=_U(s1), mstart=_U(0), theta=theta,
                                nthreads=config.NTHREADS)[0, :, 0].real
        # Y_{l m}(theta, 0) = sqrt((2l+1)/4pi) d^l_{m 0}(theta)
        return leg
    alm = np.zeros((2, lmax + 1), complex)
    alm[0] = pref * cl
    leg = ducc0.sht.alm2leg(alm=alm, spin=abs(s2), lmax=lmax, mval=_U(s1), mstart=_U(0), theta=theta,
                            nthreads=config.NTHREADS)[:, :, 0]
    # with G = c, C = 0:  (Q + iU)(theta, phi=0) for the m-component = -c sY_lm,  (Q - iU) = -(-1)^s c (-s)Y_lm,
    # and sY_lm(theta, 0) = (-1)^s sqrt((2l+1)/4pi) d^l_{m,-s}(theta)   [sign fixed in tests]
    s = abs(s2)
    plus = leg[0] + 1j * leg[1]      # -sum c sY_lm
    minus = leg[0] - 1j * leg[1]     # -(-1)^s sum c (-s)Y_lm
    d_m_minus_s = (-1) ** s * (-plus.real)          # sum c pref d^l_{m,-s}
    d_m_plus_s = (-minus.real)                      # (-s)Y_lm = (-1)^s pref d^l_{m,s} -> -(-1)^s (-1)^s = -1
    return d_m_plus_s if s2 > 0 else d_m_minus_s


def d_table(lmax, theta, s1, s2):
    """d^l_{s1 s2}(theta), l = 0..lmax: (lmax + 1, len(theta)), from the recurrence in l (stable for the small spins
    used here)."""
    theta = np.asarray(theta, float)
    out = np.zeros((lmax + 1, len(theta)))
    l0 = max(abs(s1), abs(s2))
    if l0 > lmax:
        return out
    # the first one in closed form (accurate relative to its size at small angles), with the sign of wig
    a, b = abs(s1 + s2), abs(s1 - s2)
    out[l0] = comb(2 * l0, l0 + min(abs(s1), abs(s2))) ** 0.5 * np.cos(theta / 2) ** a * np.sin(theta / 2) ** b
    if s1 > s2 and (s1 - s2) % 2:          # each raising step in exp(-i theta J_y) has a minus sign
        out[l0] *= -1
    x = np.cos(theta)
    r = lambda l: np.sqrt((l * l - s1 * s1) * float(l * l - s2 * s2))
    for l in range(l0, lmax):
        if l == 0:
            out[1] = x
            continue
        out[l + 1] = ((2 * l + 1) * (l * (l + 1) * x - s1 * s2) * out[l] - (l + 1) * r(l) * out[l - 1]) / (l * r(l + 1))
    return out


def wig_pairs(cl, theta, m, s):
    """[wig(cl_i, theta, m_i, s), wig(cl_i, theta, m_i, -s)] for real cl (number of m, lmax + 1) and different m_i >= s > 0, from one
    transform for each m: (2, number of m, len(theta))."""
    cl = np.asarray(cl, float)
    if cl.shape[1] <= max(m):
        cl = np.pad(cl, ((0, 0), (0, max(m) + 1 - cl.shape[1])))
    nm, lmax = len(cl), cl.shape[1] - 1
    alm = np.zeros((2, nm * (lmax + 1)), complex)
    alm[0] = (cl * np.sqrt((2 * np.arange(lmax + 1) + 1) / (4 * np.pi))).ravel()
    leg = ducc0.sht.alm2leg(alm=alm, spin=s, lmax=lmax, mval=_U(*m), mstart=_U(*(i * (lmax + 1) for i in range(nm))),
                            theta=np.ascontiguousarray(theta, float), nthreads=config.NTHREADS)
    a, b = leg[0].real.T, leg[1].imag.T                                             # (see wig)
    return np.stack([-a - b, (-1) ** s * (b - a)])


def geometry(tc, pc, ty, py):
    """Angle beta between centre c = (tc, pc) and points y = (ty, py), and the angles psi_c, psi_y at c and at y of
    the great circle from c to y (from e_theta towards e_phi; at y continuing away from c)."""
    sc, cc, sy, cy = np.sin(tc), np.cos(tc), np.sin(ty), np.cos(ty)
    dp = py - pc
    sd, cd = np.sin(dp), np.cos(dp)
    # tangent at c towards y: components along e_theta(c), e_phi(c)
    at, ap = cc * sy * cd - sc * cy, sy * sd
    # tangent at y pointing away from c: -(direction towards c)
    bt, bp = -(cy * sc * cd - sy * cc), sc * sd
    # stable angle
    cosb = cc * cy + sc * sy * cd
    sinb = np.hypot(at, ap)
    beta, psc, psy = np.arctan2(sinb, cosb), np.arctan2(ap, at), np.arctan2(bp, bt)
    # coincident and antipodal points: the limits along the meridian of c (the kernels depend only on
    # psi_c - psi_y at beta = 0 and on psi_c + psi_y at beta = pi)
    co, anti = sinb == 0, (sinb == 0) & (cosb < 0)
    psc = np.where(co, 0.0, psc)
    psy = np.where(anti, np.pi, np.where(co, 0.0, psy))
    return beta, psc, psy


def wigc(xi, theta, s1, s2, lmax):
    """Adjoint of `wig`: sum_i xi_i d^l_{s1 s2}(theta_i) for l = 0..lmax (xi includes any quadrature weights)."""
    xi = np.asarray(xi)
    if np.iscomplexobj(xi):
        if not np.any(xi.imag):
            return wigc(xi.real, theta, s1, s2, lmax)
        if not np.any(xi.real):
            return 1j * wigc(xi.imag, theta, s1, s2, lmax)
        return wigc(xi.real, theta, s1, s2, lmax) + 1j * wigc(xi.imag, theta, s1, s2, lmax)
    if lmax < max(abs(s1), abs(s2)):
        return np.zeros(lmax + 1)
    if abs(s1) < abs(s2):
        return (-1) ** (s1 - s2) * wigc(xi, theta, s2, s1, lmax)
    if s1 < 0:
        return (-1) ** (s1 - s2) * wigc(xi, theta, -s1, -s2, lmax)
    theta = np.ascontiguousarray(theta, dtype=float)
    fac = np.sqrt(4 * np.pi / (2 * np.arange(lmax + 1) + 1))
    if s2 == 0:
        leg = xi.astype(complex).reshape(1, -1, 1)
        out = ducc0.sht.leg2alm(leg=leg, spin=0, lmax=lmax, mval=_U(s1), mstart=_U(0), theta=theta,
                                nthreads=config.NTHREADS)[0].real
    else:
        s = abs(s2)
        # adjoint of: plus = leg0 + i leg1 with alm = (c, 0);  d_{m,+s} = -Re(leg0 - i leg1), d_{m,-s} = -(-1)^s Re(..)
        sg = -1.0 if s2 > 0 else -(-1.0) ** s
        leg = np.zeros((2, len(theta), 1), complex)
        leg[0, :, 0] = sg * xi
        leg[1, :, 0] = (1j if s2 > 0 else -1j) * sg * xi
        out = ducc0.sht.leg2alm(leg=leg, spin=s, lmax=lmax, mval=_U(s1), mstart=_U(0), theta=theta,
                                nthreads=config.NTHREADS)[0].real
    out[:max(abs(s1), abs(s2))] = 0
    return out * fac


def _jobs(jobs, n_of):
    """Split (vector, m, s) jobs into real parts grouped by (|s|, n) -> m >= 0 -> {+1: [...], -1: [...]}
    using d^l_{m s} = (-1)^(m-s) d^l_{s m} = (-1)^(m-s) d^l_{-m,-s} (keeping |m| >= |s|, as wig: more accurate):
    entries are (job index, factor, real vector, its size) by the sign of s."""
    groups = {}
    for k, (v, m, s) in enumerate(jobs):
        v = np.asarray(v)
        if v.size == 0:
            continue
        f = 1.0
        if abs(m) < abs(s):
            m, s, f = s, m, (-1.0) ** (m - s)
        if m < 0:
            m, s, f = -m, -s, f * (-1.0) ** (m - s)
        parts = ((v.real, f), (v.imag, 1j * f)) if np.iscomplexobj(v) else ((v, f),)
        for x, fx in parts:
            sc = float(np.abs(x).max())
            if sc > 0:
                # unit-normalized on pack, so that packing vectors of very different size loses no precision
                by_m = groups.setdefault((abs(s), n_of(v)), {})
                g = by_m.setdefault(m, {1: [], -1: []})
                g[1 if s >= 0 else -1].append((k, fx * sc, x, sc))
    return groups


def _pairs(a):
    return [a[i:i + 2] for i in range(0, len(a), 2)]


def _pack(items, n):
    """Complex vector carrying up to two real vectors (real and imaginary parts)."""
    if not items:
        return np.zeros(n, complex)
    _, _, x0, sc0 = items[0]
    if len(items) == 1:
        return np.asarray(x0, dtype=float) / sc0
    _, _, x1, sc1 = items[1]
    out = np.empty(n, complex)
    out.real = np.asarray(x0, dtype=float) / sc0
    out.imag = np.asarray(x1, dtype=float) / sc1
    return out


def wig_many(jobs, theta, nthreads=None, out=None):
    """[wig(cl, theta, m, s) for (cl, m, s) in jobs], packing four real transforms (real and imaginary parts, spins
    +s and -s) per m and batching distinct m values into each spin-s ducc0 call (two per m for spin-0).
    If `out` is given (array of shape (len(jobs), len(theta))), results are written into it in-place and `out` is returned."""
    theta = np.ascontiguousarray(theta, dtype=float)
    nt = len(theta)
    if out is None:
        out = [np.zeros(nt, complex if np.iscomplexobj(v) else float) for v, _, _ in jobs]
    else:
        out.fill(0)
    if nt == 0 or not jobs:
        return out
    nthr = config.NTHREADS if nthreads is None else int(nthreads)
    for (s, n), by_m in _jobs(jobs, len).items():
        lmax = n - 1
        if lmax < s:
            continue
        pref = np.sqrt((2 * np.arange(n) + 1) / (4 * np.pi))
        # Build per-m slot lists; each slot batches all active distinct m values into one ducc0 call
        slots = {}
        for m, g in by_m.items():
            if lmax < m:
                continue
            if s == 0:
                for i, it in enumerate(_pairs(g[1])):
                    slots.setdefault(i, []).append((m, it, []))
            else:
                P, M = _pairs(g[1]), _pairs(g[-1])
                for i in range(max(len(P), len(M))):
                    slots.setdefault(i, []).append((m, P[i] if i < len(P) else [], M[i] if i < len(M) else []))
        for batch in slots.values():
            nb = len(batch)
            mval = np.array([b[0] for b in batch], dtype=np.uint64)
            mstart = (np.arange(nb, dtype=np.uint64) * np.uint64(n))
            kw = dict(lmax=lmax, mval=mval, mstart=mstart, theta=theta, nthreads=nthr)
            if s == 0:
                alm = np.empty((1, nb * n), complex)
                for j, (_, ip, _) in enumerate(batch):
                    alm[0, j * n:(j + 1) * n] = pref * _pack(ip, n)
                leg = ducc0.sht.alm2leg(alm=alm, spin=0, **kw)[0]
                for j, (_, ip, _) in enumerate(batch):
                    lj = leg[:, j]
                    res = (lj.real, lj.imag)
                    for p, (k, f, _, _) in enumerate(ip):
                        if np.iscomplexobj(f):
                            out[k].imag += f.imag * res[p]
                        else:
                            out[k].real += f * res[p]
            else:
                alm = np.empty((2, nb * n), complex)
                for j, (_, ip, im) in enumerate(batch):
                    v, u = _pack(ip, n), _pack(im, n)            # spin +s from v, spin -s from u
                    alm[0, j * n:(j + 1) * n] = pref * (u + v) * 0.5
                    alm[1, j * n:(j + 1) * n] = pref * (u - v) * (-0.5j)
                leg = ducc0.sht.alm2leg(alm=alm, spin=s, **kw)
                sgn = (-1) ** (s + 1)
                for j, (_, ip, im) in enumerate(batch):
                    l0, l1 = leg[0, :, j], leg[1, :, j]
                    if ip:
                        res = (-l0.real - l1.imag, l1.real - l0.imag)
                        for p, (k, f, _, _) in enumerate(ip):
                            if np.iscomplexobj(f):
                                out[k].imag += f.imag * res[p]
                            else:
                                out[k].real += f * res[p]
                    if im:
                        res = (sgn * (l0.real - l1.imag), sgn * (l0.imag + l1.real))
                        for p, (k, f, _, _) in enumerate(im):
                            if np.iscomplexobj(f):
                                out[k].imag += f.imag * res[p]
                            else:
                                out[k].real += f * res[p]
    return out


def wigc_many(jobs, theta, lmax, nthreads=None, out=None):
    """[wigc(xi, theta, m, s, lmax) for (xi, m, s) in jobs], packed and m-batched as in wig_many.
    If `out` is given (array of shape (len(jobs), lmax + 1)), results are written into it in-place and `out` is returned."""
    theta = np.ascontiguousarray(theta, dtype=float)
    nt = len(theta)
    if out is None:
        out = [np.zeros(lmax + 1, complex if np.iscomplexobj(v) else float) for v, _, _ in jobs]
    else:
        out.fill(0)
    if nt == 0 or not jobs:
        return out
    nthr = config.NTHREADS if nthreads is None else int(nthreads)
    n = lmax + 1
    fac = np.sqrt(4 * np.pi / (2 * np.arange(n) + 1))
    for (s, _), by_m in _jobs(jobs, lambda v: 0).items():
        if lmax < s:
            continue
        slots = {}
        for m, g in by_m.items():
            if lmax < m:
                continue
            if s == 0:
                for i, it in enumerate(_pairs(g[1])):
                    slots.setdefault(i, []).append((m, it, []))
            else:
                P, M = _pairs(g[1]), _pairs(g[-1])
                for i in range(max(len(P), len(M))):
                    slots.setdefault(i, []).append((m, P[i] if i < len(P) else [], M[i] if i < len(M) else []))
        sp, sm = -1.0, -(-1.0) ** s
        for batch in slots.values():
            nb = len(batch)
            mval = np.array([b[0] for b in batch], dtype=np.uint64)
            mstart = (np.arange(nb, dtype=np.uint64) * np.uint64(n))
            kw = dict(lmax=lmax, mval=mval, mstart=mstart, theta=theta, nthreads=nthr)
            if s == 0:
                leg = np.empty((1, nt, nb), complex)
                for j, (_, ip, _) in enumerate(batch):
                    leg[0, :, j] = _pack(ip, nt)
                alm = ducc0.sht.leg2alm(leg=leg, spin=0, **kw)[0].reshape(nb, n)
                for j, (m, ip, _) in enumerate(batch):
                    am = alm[j, m:] * fac[m:]              # entries l < m of alm are undefined
                    res = (am.real, am.imag)
                    for p, (k, f, _, _) in enumerate(ip):
                        if np.iscomplexobj(f):
                            out[k][m:].imag += f.imag * res[p]
                        else:
                            out[k][m:].real += f * res[p]
            else:
                leg = np.empty((2, nt, nb), complex)
                for j, (_, ip, im) in enumerate(batch):
                    x, y = _pack(ip, nt), _pack(im, nt)          # spin +s from x, spin -s from y
                    leg[0, :, j] = sp * x + sm * y
                    leg[1, :, j] = 1j * sp * x - 1j * sm * y
                GC = ducc0.sht.leg2alm(leg=leg, spin=s, **kw).reshape(2, nb, n)
                for j, (m, ip, im) in enumerate(batch):
                    cut = max(m, s)                        # entries l < cut are undefined
                    G, C = GC[0, j, cut:] * fac[cut:], GC[1, j, cut:] * fac[cut:]
                    if ip:
                        res = ((G.real + C.imag) * 0.5, (G.imag - C.real) * 0.5)
                        for p, (k, f, _, _) in enumerate(ip):
                            if np.iscomplexobj(f):
                                out[k][cut:].imag += f.imag * res[p]
                            else:
                                out[k][cut:].real += f * res[p]
                    if im:
                        res = ((G.real - C.imag) * 0.5, (G.imag + C.real) * 0.5)
                        for p, (k, f, _, _) in enumerate(im):
                            if np.iscomplexobj(f):
                                out[k][cut:].imag += f.imag * res[p]
                            else:
                                out[k][cut:].real += f * res[p]
    return out


def wigc_pairs(xp, xm, theta, m, s, lmax):
    """Adjoint of `wig_pairs`: wigc(xp_i, theta, m_i, s, lmax) + wigc(xm_i, theta, m_i, -s, lmax) for real xp, xm (number of m, len(theta))."""
    xp, xm = np.atleast_2d(xp), (-1) ** s * np.atleast_2d(xm)
    if lmax < max(m):
        return wigc_pairs(xp, (-1) ** s * xm, theta, m, s, max(m))[:, :lmax + 1]
    nm = len(xp)
    leg = np.stack([-(xp + xm), 1j * (xm - xp)]).transpose(0, 2, 1).astype(complex)
    out = ducc0.sht.leg2alm(leg=np.ascontiguousarray(leg), spin=s, lmax=lmax, mval=_U(*m), mstart=_U(*(i * (lmax + 1) for i in range(nm))),
                            theta=np.ascontiguousarray(theta, float), nthreads=config.NTHREADS)[0].real.reshape(nm, -1).copy()
    for o, mi in zip(out, m):
        o[:max(mi, s)] = 0
    return out * np.sqrt(4 * np.pi / (2 * np.arange(lmax + 1) + 1))
