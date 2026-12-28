"""MAPLensing against the exact posterior on a small flat patch, where Cov(phi) of the data modes is a dense matrix: the data term and its
gradient, the determinant and mean field, and the maximum."""
import numpy as np
import pytest
import scipy.linalg as sl

import hiphi
from hiphi.iterative import MAPLensing, mc_mean_field
from hiphi.iterative.harmonic import PerMode


class Dense:
    """The posterior of a flat MAPLensing with a dense Cov(phi) in a real orthonormal basis of its data modes."""

    def __init__(self, mp, d):
        self.mp, self.n, self.box = mp, mp.op.n, mp.op.box
        F, C, n = mp.noise.Ninv_pm, PerMode(mp.op, mp.C, "unl", mp.fields), self.n
        self.idx = [{"T": 0, "E": 1, "B": 2}[f] for f in mp.fields]
        self.C = C.table[C.idx]                                                    # per mode, (n, n, nf, nf)
        Ninv = F.table[F.idx]
        k = [(f, i, j) for f in range(len(self.idx)) for i, j in np.argwhere(Ninv[..., f, f] > 0) if (i, j) < (-i % n, -j % n)]
        f, i, j = (np.repeat(x, 2) for x in np.array(k).T)
        self.k, self.kc, self.c = (f, i, j), (f, -i % n, -j % n), np.tile([1.0, 1j], len(k))
        self.N = 1 / Ninv[i, j, f, f]
        self.d = self.coef(d)

    def coef(self, v):
        return np.real(np.conj(self.c) * v[self.k]) * np.sqrt(2) / self.box

    def grid(self, c):
        v = np.zeros((len(self.idx), self.n, self.n), complex)
        np.add.at(v, self.k, c * self.c * self.box / np.sqrt(2))
        np.add.at(v, self.kc, c * np.conj(self.c) * self.box / np.sqrt(2))
        return v

    def split(self, v):
        out = [None] * 3
        for a, x in zip(self.idx, v):
            out[a] = x
        return out

    def wiener(self, st, v):
        """C D^T v as (T, E, B)"""
        u = self.mp.op.adjoint(st, *self.split(v))
        return self.split(np.einsum("xyab,bxy->axy", self.C, np.array([u[a] for a in self.idx])))

    def g_qd(self, st, c):
        v = self.grid(c)
        return np.where(self.mp.keep, self.mp.op.grad_qd(st, self.split(v), self.wiener(st, v), self.mp.Lmax)[0], 0)

    def __call__(self, phi, mean_field=True):
        """(data term, half the log determinant, g_QD, mean field)"""
        mp, M = self.mp, len(self.d)
        st = mp.op.deflection(phi)
        A = np.empty((M, M))
        for m, e in enumerate(np.eye(M)):
            out = mp.op.forward(st, *self.wiener(st, self.grid(e)))
            A[:, m] = self.coef(np.array([out[a] for a in self.idx]))
        A = 0.5 * (A + A.T) + np.diag(self.N)
        R = np.linalg.cholesky(A)
        x = sl.cho_solve((R, True), self.d)
        # the mean of g_QD over data of this covariance
        g = sum(self.g_qd(st, r) for r in sl.solve_triangular(R, np.eye(M), lower=True)) if mean_field else None
        return 0.5 * self.d @ x, np.sum(np.log(np.diag(R))), self.g_qd(st, x), g


@pytest.mark.medium
def test_against_exact_posterior(cmb):
    exp = hiphi.Experiment(delta_T=3.0, fwhm=1.0, lmin=30, lmax_T=300, lmax_P=300)
    mp = MAPLensing(exp, "TEB", spec=cmb, sky="flat", n=36, box=np.radians(9.0), lmax_unl=600)
    data, phi_in = mp.simulate(rng=1)
    d = mp.data(*data)
    ex, zero = Dense(mp, d), mp._zero_phi()
    norm = lambda g: np.sqrt(mp.dot(g, mp.H0inv * g))                              # noqa: E731
    res = mp.run(*data, cg_tol=1e-9, grad_tol=1e-6)
    x = res.phi[-1]
    Jd0, D0, gq0, gm0 = ex(zero)
    Jd, D, gq, gm = ex(x)
    # data term, gradient, and no mean field at phi = 0
    Pf, gf, _ = mp._mf_analytic(x)
    J, G, _ = mp.evaluate(x, d, cg_tol=1e-10)
    np.testing.assert_allclose(J - Pf - 0.5 * mp.dot(x, mp.prior * x), Jd, rtol=1e-7)
    assert norm(mp.prior * x + gf - G - gq) < 1e-6 * norm(gq)
    assert norm(gm0) < 1e-4 * norm(gm)
    # the mean field is the gradient of the determinant, and the analytic one is close to it
    e = 1e-3 * np.where(mp.keep, phi_in, 0)
    np.testing.assert_allclose((ex(x + e, False)[1] - ex(x - e, False)[1]) / 2, mp.dot(gm, e), rtol=1e-3)
    np.testing.assert_allclose(Pf, D - D0, rtol=0.05)
    assert norm(gm - gf) < 0.2 * norm(gm)
    # its error moves the lenses by little compared with their posterior width, and one simulation of the mean field by more
    sigma = lambda g: norm(np.where(mp.keep, g, 0)) / np.sqrt(np.sum(mp.keep))     # noqa: E731
    assert sigma(gf - gm) < 0.08
    st = mp.op.deflection(x)
    one = [sigma(mc_mean_field(mp.op, mp.wf, st, mp.Lmax, n_sims=1, seed=s, cg_method=mp.cg_method)[0] - gm) for s in range(3)]
    assert min(one) > 2 * sigma(gf - gm)
    # one maximum, from any start
    for init in ("zero", np.where(mp.keep, phi_in, 0)):
        z = mp.run(*data, init=init, cg_tol=1e-9, grad_tol=1e-6).phi[-1]
        assert mp.dot(z - x, mp.prior * (z - x)) < 1e-8 * mp.dot(x, mp.prior * x)
    # the maximum: exact gradient there, and the exact maximum from the solver with the difference of the mean fields
    assert norm(mp.prior * x + gm - gq) < 0.05 * norm(gq0)
    hyb = MAPLensing(exp, "TEB", spec=cmb, sky="flat", n=36, box=np.radians(9.0), lmax_unl=600, mf="hybrid")
    y = x
    for _ in range(4):
        y = hyb.run(*data, init=y, mf0=gm - hyb._mf_analytic(y)[1], cg_tol=1e-9, grad_tol=1e-6).phi[-1]
        _, _, gq, gm = ex(y)
    assert norm(mp.prior * y + gm - gq) < 1e-3 * norm(gq0)
    assert mp.dot(x - y, mp.prior * (x - y)) < 0.05 ** 2 * mp.dot(y, mp.prior * y)
