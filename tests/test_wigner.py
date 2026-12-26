"""Checks of hiphi.wigner against brute-force sums with ducc0 harmonics."""
import numpy as np
import ducc0

from hiphi import wigner as corr

U = lambda *a: np.array(a, dtype=np.uint64)  # noqa: E731


def sYlm(s, lmax, theta, phi):
    """Dict (l, m) -> sY_lm(theta, phi) from ducc0 syntheses of unit coefficients (all m, both signs)."""
    out = {}
    nalm = (lmax + 1) * (lmax + 2) // 2
    idx = lambda l, m: m * (2 * lmax + 1 - m) // 2 + l  # noqa: E731
    kw = dict(theta=np.array([theta]), nphi=U(1), phi0=np.array([phi]), ringstart=U(0), lmax=lmax, spin=abs(s))
    for l in range(abs(s), lmax + 1):
        for m in range(0, l + 1):
            vals = []
            for c in (1.0, 1j):
                alm = np.zeros((1 if s == 0 else 2, nalm), complex)
                alm[0, idx(l, m)] = c
                mp = ducc0.sht.synthesis(alm=alm, **kw)
                if s == 0:
                    vals.append(mp[0, 0] + 0j)      # real field: c Y_lm + conj
                else:
                    f = mp[0, 0] + 1j * mp[1, 0] if s > 0 else mp[0, 0] - 1j * mp[1, 0]
                    vals.append(f)
            a, b = vals
            if s == 0:
                # a = Y_lm + (-1)^m Y_l-m (m>0) or Y_l0;  b = i Y_lm - i (-1)^m Y_l-m
                if m == 0:
                    out[l, 0] = a
                else:
                    out[l, m] = 0.5 * (a - 1j * b)
                    out[l, -m] = (-1) ** m * 0.5 * (a + 1j * b)
            else:
                sg = -1.0 if s > 0 else -(-1.0) ** s
                # spin +s: f = -[G_lm sY_lm + G_l-m sY_l-m], G_l-m = (-1)^m conj(G_lm);  spin -s: sg' with G - iC
                if m == 0:
                    out[l, 0] = a / sg
                else:
                    out[l, m] = 0.5 * (a - 1j * b) / sg
                    out[l, -m] = (-1) ** m * 0.5 * (a + 1j * b) / sg
    return out


def jacobi_d(l, m, mp, beta):
    """Wigner d^l_{m mp}(beta) from the explicit sum."""
    from math import factorial as f
    tot = 0.0
    for k in range(max(0, mp - m), min(l + mp, l - m) + 1):
        tot += ((-1) ** (k - mp + m) * np.sqrt(float(f(l + mp) * f(l - mp) * f(l + m) * f(l - m)))
                / (f(l + mp - k) * f(k) * f(l - k - m) * f(k - mp + m))
                * np.cos(beta / 2) ** (2 * l - 2 * k + mp - m) * np.sin(beta / 2) ** (2 * k - mp + m))
    return tot


def test_wig():
    rng = np.random.default_rng(1)
    lmax = 12
    cl = rng.standard_normal(lmax + 1)
    th = np.array([0.3, 1.1, 2.0, 2.9])
    for s1 in range(-3, 4):
        for s2 in range(-3, 4):
            c = cl.copy()
            c[:max(abs(s1), abs(s2))] = 0
            ref = sum((2 * l + 1) / (4 * np.pi) * c[l] * jacobi_d(l, s1, s2, th) for l in range(lmax + 1))
            got = corr.wig(c, th, s1, s2)
            assert np.allclose(got, ref, rtol=1e-10, atol=1e-12), (s1, s2, got, ref)


def test_kernel():
    rng = np.random.default_rng(2)
    lmax = 8
    cl = rng.standard_normal(lmax + 1)
    for trial in range(6):
        t1, t2 = rng.uniform(0.2, 2.9, 2)
        p1, p2 = rng.uniform(0, 2 * np.pi, 2)
        beta, psi1, psi2 = corr.geometry(t1, p1, t2, p2)
        for s in (-3, -2, -1, 0, 1, 2, 3):
            Y1 = sYlm(s, lmax, t1, p1)
            for sp in (-2, -1, 0, 1, 2):
                Y2 = sYlm(sp, lmax, t2, p2)
                c = cl.copy()
                c[:max(abs(s), abs(sp))] = 0
                ref = sum(c[l] * Y1[l, m] * np.conj(Y2[l, m]) for (l, m) in Y1 if (l, m) in Y2)
                got = np.exp(1j * (s * psi1 - sp * psi2)) * corr.wig(c, np.array([beta]), s, sp)[0]
                assert np.allclose(got, ref, rtol=1e-9, atol=1e-11), (trial, s, sp, got, ref)


def test_wigc():
    rng = np.random.default_rng(3)
    lmax, n = 20, 37
    th = np.sort(rng.uniform(0.05, 3.1, n))
    xi = rng.standard_normal(n)
    for s1 in range(-3, 4):
        for s2 in range(-3, 4):
            got = corr.wigc(xi, th, s1, s2, lmax)
            for l in (max(abs(s1), abs(s2)), 7, 20):
                c = np.zeros(lmax + 1)
                c[l] = 4 * np.pi / (2 * l + 1)
                assert np.allclose(got[l], np.sum(xi * corr.wig(c, th, s1, s2)), rtol=1e-10, atol=1e-12), (s1, s2, l)


def test_many():
    """wig_many / wigc_many (packed ducc0 calls) against wig / wigc, with real, complex, purely imaginary and zero
    inputs, negative m and m < |s|."""
    rng = np.random.default_rng(5)
    lmax = 40
    th, _ = corr.gl_nodes(45)
    jobs = []
    for k in range(48):
        m, s = int(rng.integers(-6, 7)), int(rng.integers(-4, 5))
        v = rng.standard_normal(lmax + 1)
        v = v + 1j * rng.standard_normal(lmax + 1) if k % 3 == 0 else (1j * v if k % 7 == 0 else v)
        jobs.append((v, m, s))
    jobs.append((np.zeros(lmax + 1), 2, 1))
    for got, (v, m, s) in zip(corr.wig_many(jobs, th), jobs):
        ref = corr.wig(v, th, m, s)
        assert np.allclose(got, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max()), (m, s)
    cj = [(rng.standard_normal(len(th)) * (1 + 1j * (k % 4 == 0)), m, s) for k, (_, m, s) in enumerate(jobs)]
    for got, (v, m, s) in zip(corr.wigc_many(cj, th, lmax), cj):
        ref = corr.wigc(v, th, m, s, lmax)
        assert np.allclose(got, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max()), (m, s)
    # In-place `out=` and explicit `nthreads=1` match list return for both real and complex arrays
    out_w = np.empty((len(jobs), len(th)), complex)
    assert corr.wig_many(jobs, th, nthreads=1, out=out_w) is out_w
    assert np.allclose(out_w, np.array(corr.wig_many(jobs, th)), rtol=1e-13, atol=1e-13)
    out_c = np.empty((len(cj), lmax + 1), complex)
    assert corr.wigc_many(cj, th, lmax, nthreads=1, out=out_c) is out_c
    assert np.allclose(out_c, np.array(corr.wigc_many(cj, th, lmax)), rtol=1e-13, atol=1e-13)
    rjobs = [(v.real, m, s) for v, m, s in jobs]
    out_wr = np.empty((len(rjobs), len(th)), float)
    corr.wig_many(rjobs, th, nthreads=1, out=out_wr)
    assert np.allclose(out_wr, np.array(corr.wig_many(rjobs, th)), rtol=1e-13, atol=1e-13)
    rcj = [(v.real, m, s) for v, m, s in cj]
    out_cr = np.empty((len(rcj), lmax + 1), float)
    corr.wigc_many(rcj, th, lmax, nthreads=1, out=out_cr)
    assert np.allclose(out_cr, np.array(corr.wigc_many(rcj, th, lmax)), rtol=1e-13, atol=1e-13)


if __name__ == "__main__":
    test_many()
    print("wig_many, wigc_many ok")
    test_wigc()
    print("wigc ok")
    test_wig()
    print("wig ok")
    test_kernel()
    print("kernel ok")


def test_many_dynamic_range():
    """Packed transforms of vectors of very different size keep full relative precision on each."""
    th = np.linspace(0.1, 3.0, 50)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=40), 1e12 * rng.normal(size=40)
    r = corr.wig_many([(a, 0, 2), (b, 0, -2)], th)
    ref = corr.wig(a, th, 0, 2)
    assert np.abs(r[0] - ref).max() < 1e-12 * np.abs(ref).max()
    with np.errstate(over="raise", invalid="raise"):        # (the inverse of a subnormal size overflows)
        r = corr.wig_many([(a, 0, 2), (1e-310 * a, 0, -2)], th)
    assert np.allclose(r[1] * 1e300 * 1e10, corr.wig(a, th, 0, -2), rtol=1e-6)


def test_many_empty():
    """Empty vectors or empty theta do not crash wig_many / wigc_many."""
    r1 = corr.wig_many([(np.zeros(0), 0, 0)], np.array([0.5, 1.0]))
    assert len(r1) == 1 and r1[0].shape == (2,) and np.all(r1[0] == 0)
    r2 = corr.wigc_many([(np.zeros(0), 0, 0)], np.zeros(0), 5)
    assert len(r2) == 1 and r2[0].shape == (6,) and np.all(r2[0] == 0)


def test_pairs():
    """wig_pairs and wigc_pairs are wig and wigc for the spins s and -s."""
    rng = np.random.default_rng(3)
    lmax, theta = 30, np.sort(rng.uniform(0, np.pi, 40))
    cl, x = rng.standard_normal((2, lmax + 1)), rng.standard_normal((2, 2, len(theta)))
    for m, s in (((1, 3), 1), ((2, 4), 2), ((3, 5), 3)):
        ref = [[corr.wig(c, theta, mi, t) for c, mi in zip(cl, m)] for t in (s, -s)]
        assert np.allclose(corr.wig_pairs(cl, theta, m, s), ref, rtol=0, atol=1e-12)
        ref = [corr.wigc(p, theta, mi, s, lmax) + corr.wigc(q, theta, mi, -s, lmax) for p, q, mi in zip(*x, m)]
        assert np.allclose(corr.wigc_pairs(*x, theta, m, s, lmax), ref, rtol=0, atol=1e-12)
    for lmax in (0, 1, 2):                                                       # below the larger spin
        ref = [[corr.wig(c[:lmax + 1], theta, mi, t) for c, mi in zip(cl, (1, 3))] for t in (1, -1)]
        assert np.allclose(corr.wig_pairs(cl[:, :lmax + 1], theta, (1, 3), 1), ref, rtol=0, atol=1e-12)
        ref = [corr.wigc(p, theta, mi, 1, lmax) + corr.wigc(q, theta, mi, -1, lmax) for p, q, mi in zip(*x, (1, 3))]
        assert np.allclose(corr.wigc_pairs(*x, theta, (1, 3), 1, lmax), ref, rtol=0, atol=1e-12)


def test_w3j_1():
    """The 3j symbols (1, l, l + d; m, m1, -m - m1) against the sum of Racah."""
    from math import factorial as f, sqrt
    from hiphi.fullsky.biases import _w3j_1

    def racah(a, b, c, al, be, ga):
        if min(a, b, c) < 0 or not abs(a - b) <= c <= a + b or abs(al) > a or abs(be) > b or abs(ga) > c:
            return 0.0
        k0, k1 = max(0, b - c - al, a - c + be), min(a + b - c, a - al, b + be)
        s = sum((-1) ** k / (f(k) * f(a + b - c - k) * f(a - al - k) * f(b + be - k) * f(c - b + al + k) * f(c - a - be + k))
                for k in range(k0, k1 + 1))
        t = f(a + b - c) * f(a - b + c) * f(b + c - a) / f(a + b + c + 1)
        return (-1) ** (a - b - ga) * sqrt(t * f(a + al) * f(a - al) * f(b + be) * f(b - be) * f(c + ga) * f(c - ga)) * s

    for m in (-1, 0, 1):
        for m1 in range(-3, 4):
            for d in (-1, 0, 1):
                ref = [racah(1, n, n + d, m, m1, -m - m1) for n in range(21)]
                assert np.allclose(_w3j_1(m, m1, d, 20), ref, rtol=0, atol=1e-13)


def test_many_abs_m_lt_abs_s():
    """wig_many and wigc_many swap |m| < |s| to match wig and wigc to round-off."""
    th, w = corr.gl_nodes(250)
    rng = np.random.default_rng(7)
    cl = rng.standard_normal(121) / (np.arange(121) + 1.0)
    xi = w * rng.standard_normal(len(th))
    pairs = [(0, 2), (0, -2), (1, 2), (1, -2), (1, 3), (-1, 3), (-1, -3)]
    got = corr.wig_many([(cl, m, s) for m, s in pairs], th)
    for (m, s), a in zip(pairs, got):
        ref = corr.wig(cl, th, m, s)
        assert np.allclose(a, ref, rtol=0, atol=1e-14 * np.abs(ref).max())
    got_c = corr.wigc_many([(xi, m, s) for m, s in pairs], th, 120)
    for (m, s), a in zip(pairs, got_c):
        ref = corr.wigc(xi, th, m, s, 120)
        assert np.allclose(a, ref, rtol=0, atol=1e-14 * np.abs(ref).max())
