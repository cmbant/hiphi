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
import numpy as np
import ducc0

from . import config
_U = lambda *a: np.array(a, dtype=np.uint64)  # noqa: E731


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
    if lmax_ok := (len(cl) - 1 < max(abs(s1), abs(s2))):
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
    """Split (vector, m, s) jobs into real parts grouped by (m >= 0, |s|, length) with d^l_{m s} = (-1)^(m-s)
    d^l_{-m,-s}: dict (m, |s|, n) -> {+1: [...], -1: [...]} of (job index, factor, real vector) by the sign of s."""
    groups = {}
    for k, (v, m, s) in enumerate(jobs):
        v = np.asarray(v)
        f = 1.0
        if m < 0:
            m, s, f = -m, -s, (-1.0) ** (m - s)
        parts = ((v.real, f), (v.imag, 1j * f)) if np.iscomplexobj(v) else ((v, f),)
        for x, fx in parts:
            sc = np.abs(x).max()
            if sc > 0:
                # unit-normalized, so that packing vectors of very different size loses no precision
                g = groups.setdefault((m, abs(s), n_of(v)), {1: [], -1: []})
                g[1 if s >= 0 else -1].append((k, fx * sc, np.ascontiguousarray(x / sc, dtype=float)))
    return groups


def _pairs(a):
    return [a[i:i + 2] for i in range(0, len(a), 2)]


def _pack(items, n):
    """Complex vector carrying up to two real vectors (real and imaginary parts)."""
    out = np.zeros(n, complex)
    for p, (_, _, x) in enumerate(items):
        out += (1j if p else 1) * x
    return out


def wig_many(jobs, theta):
    """[wig(cl, theta, m, s) for (cl, m, s) in jobs], packing four real transforms (real and imaginary parts, spins
    +s and -s) into each spin-s ducc0 call and two into each spin-0 call."""
    theta = np.ascontiguousarray(theta, dtype=float)
    nt = len(theta)
    out = [np.zeros(nt, complex if np.iscomplexobj(v) else float) for v, _, _ in jobs]
    for (m, s, n), g in _jobs(jobs, len).items():
        lmax = n - 1
        if lmax < max(m, s):
            continue
        pref = np.sqrt((2 * np.arange(n) + 1) / (4 * np.pi))
        kw = dict(lmax=lmax, mval=_U(m), mstart=_U(0), theta=theta, nthreads=config.NTHREADS)
        if s == 0:
            for it in _pairs(g[1]):
                leg = ducc0.sht.alm2leg(alm=(pref * _pack(it, n))[None, :], spin=0, **kw)[0, :, 0]
                res = [leg.real, leg.imag]
                for p, (k, f, _) in enumerate(it):
                    out[k] = out[k] + f * res[p]
            continue
        P, M = _pairs(g[1]), _pairs(g[-1])
        for i in range(max(len(P), len(M))):
            ip, im = (P[i] if i < len(P) else []), (M[i] if i < len(M) else [])
            v, u = _pack(ip, n), _pack(im, n)            # spin +s from v, spin -s from u
            alm = np.array([pref * (u + v) / 2, pref * (u - v) / 2j])
            leg = ducc0.sht.alm2leg(alm=alm, spin=s, **kw)[:, :, 0]
            tp, tm = -(leg[0] - 1j * leg[1]), (-1) ** (s + 1) * (leg[0] + 1j * leg[1])
            for it, t in ((ip, tp), (im, tm)):
                res = [t.real, t.imag]
                for p, (k, f, _) in enumerate(it):
                    out[k] = out[k] + f * res[p]
    return out


def wigc_many(jobs, theta, lmax):
    """[wigc(xi, theta, m, s, lmax) for (xi, m, s) in jobs], packed as in wig_many."""
    theta = np.ascontiguousarray(theta, dtype=float)
    out = [np.zeros(lmax + 1, complex if np.iscomplexobj(v) else float) for v, _, _ in jobs]
    fac = np.sqrt(4 * np.pi / (2 * np.arange(lmax + 1) + 1))
    for (m, s, _), g in _jobs(jobs, lambda v: 0).items():
        if lmax < max(m, s):
            continue
        kw = dict(lmax=lmax, mval=_U(m), mstart=_U(0), theta=theta, nthreads=config.NTHREADS)
        nt = len(theta)
        if s == 0:
            for it in _pairs(g[1]):
                a = ducc0.sht.leg2alm(leg=_pack(it, nt).reshape(1, -1, 1), spin=0, **kw)[0] * fac
                a[:m] = 0
                res = [a.real, a.imag]
                for p, (k, f, _) in enumerate(it):
                    out[k] = out[k] + f * res[p]
            continue
        P, M = _pairs(g[1]), _pairs(g[-1])
        sp, sm = -1.0, -(-1.0) ** s
        for i in range(max(len(P), len(M))):
            ip, im = (P[i] if i < len(P) else []), (M[i] if i < len(M) else [])
            x, y = _pack(ip, nt), _pack(im, nt)          # spin +s from x, spin -s from y
            leg = np.array([sp * x + sm * y, 1j * sp * x - 1j * sm * y]).reshape(2, -1, 1)
            G, C = ducc0.sht.leg2alm(leg=leg, spin=s, **kw) * fac
            wp, wm = (G - 1j * C) / 2, (G + 1j * C) / 2
            for it, w in ((ip, wp), (im, wm)):
                w[:max(m, s)] = 0
                res = [w.real, w.imag]
                for p, (k, f, _) in enumerate(it):
                    out[k] = out[k] + f * res[p]
    return out
