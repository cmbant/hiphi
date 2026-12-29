"""The post-Born bispectrum of the field rotation and two convergences, LensBispectrum.curl: sign and couplings from the deflections
by two lens planes, flat and on the sphere, against the rotation power spectrum of CAMB, and the forecasts of Robertson & Lewis
(arXiv:2303.13313)."""
import numpy as np
import pytest

import hiphi

camb = pytest.importorskip("camb")
pytest.importorskip("scipy")


@pytest.fixture(scope="module")
def pars():
    p = camb.set_params(H0=67.74, ombh2=0.0223, omch2=0.1188, mnu=0.06, As=2.14e-9, ns=0.967, tau=0.066)
    p.set_for_lmax(4000)
    return p


@pytest.fixture(scope="module")
def model(pars):
    return hiphi.LensBispectrum(pars, nchi=100, kmax=100.0)


def two_planes(B, Ls, G):
    """<omega kappa kappa> for a rotation omega(l1) = G(2, 3) psi_far(-l2) psi_near(-l3) + G(3, 2) psi_far(-l3) psi_near(-l2),
    where psi = 2 kappa / L^2 are the lensing potentials of two planes and the near one deflects the ray that reaches the far one."""
    P, _, C = zip(*(B._leg_data(np.array([float(L)]), "GM", False, True) for L in Ls))
    M = lambda j, m: (P[j] * C[m])[0] @ (B.W ** 2 / B.r ** 2 * B.dchi)
    return 4 / np.prod([L * (L + 1.0) for L in Ls[1:]]) * (G[0] * M(1, 2) + G[1] * M(2, 1))


def test_sign_and_symmetry(model):
    """Rays through two planes with one wave each, on a periodic grid, and the curl potential of the package."""
    n, f, eps = 32, 2000, 1e-3
    x, y = np.meshgrid(*[np.arange(n) * 2 * np.pi / n] * 2, indexing="ij")
    # the deflection of the curl potential cos(3 x + 2 y), in the conventions of the simulations and the MAP estimator
    op = hiphi.iterative.FlatLensingOp(n, 2 * np.pi, 12)
    Om = np.fft.fft2(np.cos(3 * x + 2 * y)) * (2 * np.pi / n) ** 2
    s = np.sin(3 * x + 2 * y).ravel()
    al = op.deflection(0 * Om, Om)["alpha"]
    assert al.shape[0] == n * n and np.allclose(al, np.stack([2 * s, -3 * s], -1), atol=1e-10)                      # (-d_y, d_x)

    def G(q, p):
        """omega(q + p) of alpha = grad psi_far(x + grad psi_near(x)) + grad psi_near(x), at first order in both"""
        def alpha(a, b):
            d = [-b * c * np.sin(p[0] * x + p[1] * y) for c in p]
            return np.array([-a * c * np.sin(q[0] * (x + d[0]) + q[1] * (y + d[1])) + e for c, e in zip(q, d)])
        a = sum(i * j * alpha(i * eps, j * eps) for i in (1, -1) for j in (1, -1)) / (4 * eps ** 2)
        L = np.add(q, p)
        ax, ay = 4 * np.fft.fft2(a)[:, L[0] % n, L[1] % n] / n ** 2                  # for psi = exp(i l.x) instead of cos
        o = 1j * (L[1] * ax - L[0] * ay) / (L @ L)                                   # of (ax, ay) = (-i L_y, i L_x) Omega + i L phi
        assert abs(o.imag) < 1e-6 * abs(o.real)
        return o.real * (L @ L) / 2 * f ** 4

    l2, l3 = np.array([5, 1]), np.array([-2, 7])
    assert l2[0] * l3[1] - l2[1] * l3[0] > 0
    Ls = [f * np.hypot(*v) for v in (l2 + l3, l2, l3)]
    v = hiphi.flatsky.bispectrum.triangle(*Ls)
    assert v[1][0] * v[2][1] - v[1][1] * v[2][0] > 0                                 # the orientation of FlatKernels.vectors
    b = model.curl(*Ls)
    assert np.isclose(two_planes(model, Ls, (G(-l2, -l3), G(-l3, -l2))), b, rtol=1e-3, atol=0)       # 1 / L corrections
    assert np.isclose(model.curl(Ls[0], Ls[2], Ls[1]), -b, rtol=1e-12, atol=0)
    # shapes, zero sides, equal legs, dipole lenses, non-triangles, choice of the power spectrum, arguments
    pair = model.curl(Ls[0], np.array([[Ls[1]], [Ls[2]]]), np.array([Ls[2], Ls[1]]))
    assert pair.shape == (2, 2) and np.allclose(np.diag(pair), [b, -b], rtol=1e-12, atol=0)
    assert model.curl(100.0, 300.0, 300.0) == 0 and np.all(model.curl(np.array([0.0, 100.0]), 200.0, 0.0) == 0)
    assert model.curl(10.0, 1.0, 10.0, definition="magnification") == 0 and model.curl(10.0, 1.0, 10.0) != 0
    assert np.isclose(model.curl(Ls[0], Ls[2], Ls[1], definition="magnification"),
                      -model.curl(*Ls, definition="magnification"), rtol=1e-12, atol=0)
    assert model.curl(1000.0, 100.0, 200.0) == 0.0
    assert model.curl(*Ls, fit="tree") == b == model.select("lss", "SC").curl(*Ls) != model.curl(*Ls, fit="linear")
    for kw in (dict(definition="rotation"), dict(fit="curl")):
        with pytest.raises(ValueError):
            model.curl(*Ls, **kw)
    with pytest.raises(ValueError):
        model.select("curl")
    with pytest.raises(ValueError):
        hiphi.flatsky.n32.phi_bispectrum(model.curl)
    with pytest.raises(ValueError):
        hiphi.TabulatedBispectrum(model.curl, 500)


def test_curl_is_not_a_lens_bispectrum(cmb, model):
    rec = hiphi.Reconstruction(hiphi.Experiment(6.0, 1.4, lmin=30, lmax_T=100, lmax_P=100), "T", spec=cmb, Lmax=100)
    for f in (lambda: rec.N32([40], model.curl), lambda: rec.N32_cross([40], model.curl),
              lambda: rec.bispectrum().terms(30, 40, 50, cmb["pp"], bispectrum=model.curl)):
        with pytest.raises(ValueError, match="rotation"):
            f()


def test_full_sky(model):
    """The relation of docs/bispectra.md to the full-sky bispectrum, for harmonics with m = +-L or m = L - 1."""
    from ducc0.misc import wigner3j_int
    x, w = np.polynomial.legendre.leggauss(40)
    th = np.arccos(x)
    s, c = np.sin(th), x

    def Y(l, m):
        """d/dtheta, (1/sin) d/dphi and the covariant second derivatives of Y_lm at phi = 0 (m = +-l, or m = l - 1)"""
        a = abs(m)
        if a == l:
            f, d, e = s ** l, l * s ** (l - 1) * c, l * (l - 1) * s ** (l - 2) * c ** 2 - l * s ** l
        else:
            f, d, e = c * s ** a, a * s ** (a - 1) * c ** 2 - s ** l, c * (a * (a - 1) * s ** (a - 2) * c ** 2 - a * s ** a - 2 * a * s ** a - s ** a)
        N = (-1) ** max(m, 0) / np.sqrt(2 * np.pi * np.sum(w * f ** 2))
        return [N * z for z in (d, 1j * m * f / s, e, 1j * m * (d / s - c * f / s ** 2), -m * m * f / s ** 2 + c / s * d)]

    def G(L, far, near):
        f, g = Y(*far), Y(*near)
        at, ap = f[2] * g[0] + f[3] * g[1], f[3] * g[0] + f[4] * g[1]                              # grad_a grad_b psi_far grad^b psi_near
        dt, dp = np.conj(Y(L, far[1] + near[1])[:2])
        return 2 * np.pi * np.sum(w * (-dp * at + dt * ap)) / 2                  # alpha = (-(1/sin) d_phi Omega, d_theta Omega), L(L+1) Omega / 2

    def w3j(a, b, c, ma, mb):
        lo, v = wigner3j_int(a, b, ma, mb)
        return v[c - int(lo)]

    # verify CurvedLensingOp curl deflection sign matches alpha = (-(1/sin theta) d_phi Omega, d_theta Omega)
    op = hiphi.iterative.CurvedLensingOp(12, 12, band=24, thin=False)
    l_idx, m_idx = hiphi.maps.packed_index(4)
    olm = np.zeros(len(l_idx), complex)
    olm[(l_idx == 3) & (m_idx == 2)] = 1e-4 * (0.7 + 0.3j)
    d1 = op.deflection(np.zeros_like(olm), olm)["d1"]
    grad = hiphi.maps.ring_synthesis(olm[None], 1, 4, op._geom, mode="DERIV1")
    assert np.allclose(d1[0], -grad[1], atol=1e-14) and np.allclose(d1[1], grad[0], atol=1e-14)

    for L2, L3 in ((6, 4), (5, 2), (9, 3)):
        m1 = L2 - L3
        L1 = m1 + 1
        Ls, a = (L1, L2, L3), [L * (L + 1.0) for L in (L1, L2, L3)]
        # omega_{L1 m1} from the lens modes (L2, L2) and (L3, -L3), so the bispectrum with m = (m1, -L2, L3)
        full = (-1) ** m1 * two_planes(model, Ls, (G(L1, (L2, L2), (L3, -L3)), G(L1, (L3, -L3), (L2, L2))))
        d = (a[0] - a[1] - a[2]) / 2
        cross = np.sqrt(a[1] * a[2] - d ** 2)
        b = model.curl(*map(float, Ls), definition="magnification") * d / (d + 1)                  # without radial gradient
        want = 1j * np.sqrt((2 * L1 + 1) * (2 * L2 + 1) * (2 * L3 + 1) / (4 * np.pi)) * w3j(L2, L3, L1, 1, -1) * w3j(L2, L3, L1, -L2, L3)
        assert np.isclose(full, want * np.sqrt(a[1] * a[2]) * b / cross, rtol=1e-9, atol=0)


class Slices(hiphi.LensBispectrum):
    """The model with unit matter power at one distance only for each leg, different for each triangle."""

    def _leg_data(self, L, fit, need_abc, need_C):
        self.leg = 1 - self.leg                                                      # L2 (far), L3 (near)
        P = np.eye(len(self.chi))[self.pairs[self.leg]]
        return P, None, (P * (self.W / self.r ** 2 * self.dchi)) @ self._Ws.T


@pytest.mark.parametrize("definition, omk", [("curl", 0.0), ("magnification", 0.0), ("curl", -0.05), ("curl", 0.05)])
def test_camb_rotation_power(pars, definition, omk):
    """The response of the rotation to two slices of matter, from the bispectrum, gives the full-sky spectrum of CAMB."""
    from camb.postborn import get_field_rotation_power
    from ducc0.misc import wigner3j_int
    from scipy.interpolate import CubicSpline
    L, n = 3, 60
    if omk:
        pars = pars.copy()
        pars.set_cosmology(H0=67.74, ombh2=0.0223, omch2=0.1188, mnu=0.06, omk=omk)
    B = hiphi.LensBispectrum(pars, nchi=n, kmax=100.0)
    power = lambda l: B._power(np.array([[l + 0.5]]) / B.r, "GM")[0]
    far, near = np.tril_indices(n)
    B.__class__, B.leg, B.pairs = Slices, 1, (far, near)
    ls, tot, one = np.unique(np.geomspace(1, 10000, 45).round()), 0.0, np.ones(len(far))
    for o in (-2, 0, 2):                                                             # L + l + l' odd, |l - l'| <= L
        y = []
        for l, lp in zip(ls, ls + o):
            if lp < 1 or l + lp < L:
                y.append(0.0)
                continue
            a, ap = l * (l + 1), lp * (lp + 1)
            d = (L * (L + 1) - a - ap) / 2
            b = B.curl(L * one, l * one, lp * one, definition=definition)
            var = (b * B.r[far] * B.r[near] / (B.W[far] * B.W[near] * B.dchi)) ** 2 * power(l)[far] * power(lp)[near]
            var *= (a * ap) ** 2 / ((l + 0.5) * (lp + 0.5)) ** 4                       # CAMB: 1 / k^2 with k = (l + 1/2) / r
            lo, w = wigner3j_int(int(l), int(lp), 1, -1)
            y.append((2 * l + 1) * (2 * lp + 1) / (4 * np.pi) * w[L - int(lo)] ** 2 * a * ap / (a * ap - d ** 2) * var.sum())
        x = np.arange(ls[0], ls[-1] + 1)
        tot += np.sum(CubicSpline(np.log(ls), ls * y)(np.log(x)) / x)
    want = get_field_rotation_power(pars, lsamp=[L], definition=definition)[1][0]
    assert np.isclose(tot, want, rtol=5e-3 if omk else 2e-3, atol=0), (tot, want)     # (matter, not Weyl power)


def test_robertson_lewis(pars, model):
    """S/N of the bispectrum for CMB-S4 in Table III of Robertson & Lewis, 1.8, with the noise read from their figures."""
    L = np.array([30, 60, 120, 250, 500, 1000, 2000, 3000, 4000.0])
    Nk = np.array([9.26, 9.52, 10.58, 14.40, 17.26, 25.33, 48.50, 95.2, 212.0]) * 1e-9
    Nw = np.array([6.06, 6.11, 6.29, 7.00, 8.78, 14.39, 36.5, 76.7, 194.0]) * 1e-9
    noise = lambda x, N: np.exp(np.interp(np.log(x), np.log(L), np.log(N)))
    x, w = np.polynomial.legendre.leggauss(40)
    h = np.log(4000 / 30) / 2
    l = 30 * np.exp(h * (1 + x))
    c = (model._power((l[:, None] + 0.5) / model.r, "GM") @ (model.W ** 2 / model.r ** 2 * model.dchi)) + noise(l, Nk)
    ph = (np.arange(48) + 0.5) * np.pi / 48
    i, j, p = (a.ravel() for a in np.meshgrid(np.arange(40), np.arange(40), ph, indexing="ij"))
    L1 = np.sqrt(l[i] ** 2 + l[j] ** 2 + 2 * l[i] * l[j] * np.cos(p))
    ok = (L1 >= 30) & (L1 <= 4000)
    i, j, L1 = i[ok], j[ok], L1[ok]
    b = model.curl(L1, l[i], l[j])
    F = np.sum((w * h * l ** 2)[i] * (w * h * l ** 2)[j] * np.pi / 48 * 2 * b ** 2 / (2 * c[i] * c[j] * noise(L1, Nw)))
    assert abs(np.sqrt(0.4 / (2 * np.pi ** 2) * F) - 1.8) < 0.06, np.sqrt(0.4 / (2 * np.pi ** 2) * F)
