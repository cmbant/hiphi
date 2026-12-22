"""
Exact brute-force (dense linear algebra) reference for the response, N0 and N1 of quadratic estimators at low lmax,
independent of the real-space derivation of qebias.fullsky, and comparison with FullSkyBiases.

Sky: real DOFs x of the T, E, B harmonic coefficients (l <= lmax; E, B only l >= 2), orthonormal:
    a_l0 = x_(l,0,re),   a_lm = (x_(l,m,re) + i x_(l,m,im)) / sqrt(2)  (m > 0),   a_l,-m = (-1)^m conj(a_lm);
so <x x^T> = C (block diagonal, the 3x3 TEB spectrum matrix C_l on each (l, m, re/im) block).
Lenses: phi = sum_alpha p_alpha Y_alpha with the same real DOFs alpha = (L', M', re/im), <p p^T> = C^phiphi_L'.

  * Q^{LM}: xbar_LM(x) = x^T Q^{LM} x, from qebias.maps.qe_alm by polarization on basis vectors (complex symmetric).
  * D_alpha: matrix of x -> grad Y_alpha . grad X (covariant on spin 2), map level:
        delta _sX = (1/2) [eth phi ethbar _sX + ethbar phi eth _sX],
    eth sY_lm = sqrt((l-s)(l+s+1)) (s+1)Y_lm, ethbar sY_lm = -sqrt((l+s)(l-s+1)) (s-1)Y_lm  [checked here by finite
    differences against eth = -(d_theta + i/sin d_phi - s cot) on ducc0 harmonics, and element-wise against the
    harmonic (Gaunt / 3j) form, which uses only grad phi . grad X = (1/2)[lap(phi X) - phi lap X - X lap phi]].
  * R_alpha = D_alpha C_resp + C_resp D_alpha^T  (first-order change of the sky covariance).

Formulas (Gaussian x at fixed phi with covariance C(phi) = C + sum_alpha p_alpha R_alpha + O(p^2), Q symmetric):
  <xbar_LM> = Tr(Q^{LM} C(phi))  =>  Tr(Q^{LM} R_alpha) = R_L c^{LM}_alpha,  c^{LM}_alpha = d phi_LM / d p_alpha;
      R_L = sum_alpha conj(c_alpha) Tr(Q R_alpha)  (sum |c|^2 = 1), residual checks the form and isotropy;
  <xbar conj(ybar)>_connected = 2 Tr(Q_x C conj(Q_y) C)                         ->  N0u_L (each M);
  O(C^phiphi) secondary-contraction term: 2 sum_alpha C^phiphi_L'(alpha) Tr(Q_x R_alpha conj(Q_y) R_alpha) -> N1u_L.
(The other O(C^phiphi) terms are the primary R_L^2 C^phiphi_L and the second-order covariance with C, not N1.)
"""
import os
import sys
import time

import numpy as np
import pytest

from qebias import estimators as legs
from qebias import maps as qm
from qebias import FullSkyBiases as Biases

FIELDS = "TEB"


def up(l, s):
    return np.sqrt(np.maximum((l - s) * (l + s + 1.0), 0))


def dn(l, s):
    return -np.sqrt(np.maximum((l + s) * (l - s + 1.0), 0))


class DOFs:
    """Real degrees of freedom of fields `fields` (subset of T, E, B) at l <= lmax (E, B: l >= 2)."""

    def __init__(self, lmax, fields=FIELDS, lmin_pol=2, lmin=0):
        self.lmax = lmax
        self.items = []
        for f in fields:
            l0 = max(lmin, lmin_pol if f in "EB" else 0)
            for l in range(l0, lmax + 1):
                for m in range(l + 1):
                    for p in ((0,) if m == 0 else (0, 1)):
                        self.items.append((f, l, m, p))
        self.n = len(self.items)
        self.f = np.array(["TEB".index(it[0]) for it in self.items])
        self.l = np.array([it[1] for it in self.items])
        self.m = np.array([it[2] for it in self.items])
        self.p = np.array([it[3] for it in self.items])
        # complex coefficient of a_{l, +m} per unit DOF
        self.coef = np.where(self.m == 0, 1.0 + 0j, np.where(self.p == 0, 1, 1j) / np.sqrt(2))

    def full_basis(self, field):
        """(lmax + 1, 2 lmax + 1, n) full coefficients of `field` (0, 1, 2) for each basis vector."""
        L = self.lmax
        out = np.zeros((L + 1, 2 * L + 1, self.n), complex)
        for i in np.nonzero(self.f == field)[0]:
            l, m, c = self.l[i], self.m[i], self.coef[i]
            out[l, L + m, i] += c
            if m > 0:
                out[l, L - m, i] += (-1) ** m * np.conj(c)
        return out

    def from_full(self, alms):
        """DOF vectors (n, k) from full coefficients alms[field] of shape (lmax + 1, 2 lmax + 1, k) (real fields)."""
        L = self.lmax
        a = np.stack([alms[fi][self.l[i], L + self.m[i]] for i, fi in enumerate(self.f)])
        return np.where((self.m == 0)[:, None], a.real,
                        np.where((self.p == 0)[:, None], np.sqrt(2) * a.real, np.sqrt(2) * a.imag))

    def packed(self, x):
        """ducc-layout (tlm, elm, blm) of a DOF vector."""
        L = self.lmax
        out = [np.zeros((L + 1) * (L + 2) // 2, complex) for _ in range(3)]
        for i in np.nonzero(x)[0]:
            l, m = self.l[i], self.m[i]
            out[self.f[i]][m * (2 * L + 1 - m) // 2 + l] += x[i] * self.coef[i]
        return out

    def cov(self, C):
        """(n, n) DOF covariance for the (lmax + 1, 3, 3) TEB matrix C."""
        same = (self.l[:, None] == self.l[None]) & (self.m[:, None] == self.m[None]) & (self.p[:, None] == self.p[None])
        return np.where(same, np.asarray(C)[self.l[:, None], self.f[:, None], self.f[None]], 0.0)


def phi_dofs(Lp):
    """Lens DOFs alpha = (L', M', p), L' = 1..Lp, with full coefficients phi[L', Lp + M'] and c^{LM}_alpha."""
    out = []
    for L in range(1, Lp + 1):
        for M in range(L + 1):
            for p in ((0,) if M == 0 else (0, 1)):
                c = 1.0 + 0j if M == 0 else (1 if p == 0 else 1j) / np.sqrt(2)
                a = np.zeros((Lp + 1, 2 * Lp + 1), complex)
                a[L, Lp + M] += c
                if M > 0:
                    a[L, Lp - M] += (-1) ** M * np.conj(c)
                out.append(((L, M, p), a))
    return out


# ---------------------------------------------------------------- lensing operator
def lens_full(grid, phi, X, s, lout):
    """delta _sX coefficients (l <= lout, spin s) for full complex phi (spin 0) and _sX coefficients, map level."""
    Lp, lx = phi.shape[0] - 1, X.shape[0] - 1
    e_phi = grid.synth(up(np.arange(Lp + 1), 0)[:, None] * phi, 1)
    eb_phi = grid.synth(dn(np.arange(Lp + 1), 0)[:, None] * phi, -1)
    lx_ = np.arange(lx + 1)
    e_X = grid.synth(up(lx_, s)[:, None] * X, s + 1)
    eb_X = grid.synth(dn(lx_, s)[:, None] * X, s - 1)
    return grid.coeffs(0.5 * (e_phi * eb_X + eb_phi * e_X), s, lout)


def harmonic_matrices(grid, lmax, spins):
    """Y[s]: (npix, (lmax + 1)(2 lmax + 1)) matrix of sY_lm on the grid (full index l * (2 lmax + 1) + lmax + m)."""
    nf = (lmax + 1) * (2 * lmax + 1)
    out = {}
    for s in spins:
        cols = []
        for k in range(nf):
            a = np.zeros(nf, complex)
            a[k] = 1
            cols.append(grid.synth(a.reshape(lmax + 1, 2 * lmax + 1), s))
        out[s] = np.stack(cols, axis=1)
    return out


def D_matrices(dofs, Lp, curl=False):
    """D_alpha (n_alpha, n, n) in the DOF basis, plus the list of lens DOFs.  curl=True: the lens modes are of the
    curl potential Omega (eth phi -> i eth Omega, ethbar phi -> -i ethbar Omega)."""
    lmax = dofs.lmax
    grid = qm.GLGrid(2 * lmax + Lp, max(lmax, Lp))
    Y = harmonic_matrices(grid, lmax, (-3, -2, -1, 0, 1, 2, 3))
    l = np.arange(lmax + 1)
    T, E, B = (dofs.full_basis(i) for i in range(3))
    X = {0: T, 2: -(E + 1j * B), -2: -(E - 1j * B)}
    flat = lambda a: a.reshape((lmax + 1) * (2 * lmax + 1), -1)  # noqa: E731
    eX = {s: Y[s + 1] @ flat(up(l, s)[:, None, None] * X[s]) for s in X}
    ebX = {s: Y[s - 1] @ flat(dn(l, s)[:, None, None] * X[s]) for s in X}
    ana = {s: (np.conj(Y[s]) * grid.wpix[:, None]).T for s in X}
    phis = phi_dofs(Lp)
    lp = np.arange(Lp + 1)
    Ds = []
    for _, phi in phis:
        e_phi = grid.synth(up(lp, 0)[:, None] * phi, 1)[:, None] * (1j if curl else 1)
        eb_phi = grid.synth(dn(lp, 0)[:, None] * phi, -1)[:, None] * (-1j if curl else 1)
        d = {s: (ana[s] @ (0.5 * (e_phi * ebX[s] + eb_phi * eX[s]))).reshape(lmax + 1, 2 * lmax + 1, -1) for s in X}
        alms = [d[0], -0.5 * (d[2] + d[-2]), 0.5j * (d[2] - d[-2])]
        Ds.append(dofs.from_full(alms))
    return np.array(Ds), phis


# ---------------------------------------------------------------- checks of the lensing operator
def check_eth(lmax=6, seed=3):
    """Finite-difference check of the spin raising/lowering relations used, on ducc0 harmonics."""
    rng = np.random.default_rng(seed)
    th0, ph0, h = 1.1, 0.7, 1e-5
    worst = 0.0

    def at(a, s, th, ph):
        g = qm.GLGrid(4, 4)
        g.geom = dict(theta=np.array([th]), nphi=qm._u64([1]), phi0=np.array([ph]), ringstart=qm._u64([0]))
        g.wpix = np.ones(1)
        return g.synth(a, s)[0]
    l = np.arange(lmax + 1)
    for s in (0, 2, -2, 1, -1):
        a = rng.normal(size=(lmax + 1, 2 * lmax + 1)) + 1j * rng.normal(size=(lmax + 1, 2 * lmax + 1))
        for ll in range(lmax + 1):
            a[ll, :lmax - ll] = a[ll, lmax + ll + 1:] = 0
        a[:abs(s)] = 0
        f = at(a, s, th0, ph0)
        dth = (at(a, s, th0 + h, ph0) - at(a, s, th0 - h, ph0)) / (2 * h)
        dph = (at(a, s, th0, ph0 + h) - at(a, s, th0, ph0 - h)) / (2 * h)
        eth = -(dth + 1j / np.sin(th0) * dph - s / np.tan(th0) * f)
        ethb = -(dth - 1j / np.sin(th0) * dph + s / np.tan(th0) * f)
        e1 = at(up(l, s)[:, None] * a, s + 1, th0, ph0)
        e2 = at(dn(l, s)[:, None] * a, s - 1, th0, ph0)
        worst = max(worst, abs(eth - e1) / abs(e1), abs(ethb - e2) / abs(e2))
    return worst


def check_gaunt(n=12, lmax=5, Lp=6, seed=4):
    """delta[_sX]_lm for unit phi_LM and unit [_sX]_l'm' (complex, all m), map level vs
    (1/2)[L(L+1) + l'(l'+1) - l(l+1)] int conj(sY_lm) Y_LM sY_l'm', the integral from Wigner 3j symbols:
    (-1)^(m+s) sqrt((2l+1)(2L+1)(2l'+1)/4pi) (l L l'; -m M m')(l L l'; s 0 -s)."""
    from sympy.physics.wigner import wigner_3j
    rng = np.random.default_rng(seed)
    grid = qm.GLGrid(2 * lmax + Lp + 2, max(lmax, Lp))
    worst, cnt = 0.0, 0
    while cnt < n:
        s = int(rng.choice([0, 2, -2]))
        L, lp_ = int(rng.integers(1, Lp + 1)), int(rng.integers(abs(s), lmax + 1))
        M, mp = int(rng.integers(-L, L + 1)), int(rng.integers(-lp_, lp_ + 1))
        m = M + mp
        ls = [l for l in range(max(abs(s), abs(m), abs(L - lp_)), min(lmax, L + lp_) + 1)]
        if not ls:
            continue
        phi = np.zeros((Lp + 1, 2 * Lp + 1), complex)
        phi[L, Lp + M] = 1
        X = np.zeros((lmax + 1, 2 * lmax + 1), complex)
        X[lp_, lmax + mp] = 1
        d = lens_full(grid, phi, X, s, lmax)
        for l in ls:
            g = ((-1) ** (m + s) * np.sqrt((2 * l + 1) * (2 * L + 1) * (2 * lp_ + 1) / (4 * np.pi))
                 * float(wigner_3j(l, L, lp_, -m, M, mp)) * float(wigner_3j(l, L, lp_, s, 0, -s)))
            ref = 0.5 * (L * (L + 1) + lp_ * (lp_ + 1) - l * (l + 1)) * g
            got = d[l, lmax + m]
            if abs(ref) > 1e-12 or abs(got) > 1e-12:
                worst = max(worst, abs(got - ref) / max(abs(ref), 1e-3))
                cnt += 1
        # also: no output at other m
        mask = np.ones_like(d, bool)
        mask[:, lmax + m] = False
        worst = max(worst, np.abs(d[mask]).max())
    return worst


# ---------------------------------------------------------------- quadratic forms
def Q_matrices(est, dofs, Lmax):
    """Q[L, Lmax + M] (n, n) with xbar_LM = x^T Q x, by polarization of qebias.maps.qe_alm on DOF basis vectors."""
    n = dofs.n
    grid = qm.GLGrid(2 * est.lmax + Lmax, max(est.lmax, Lmax) + 4, nthreads=1)
    e = np.eye(n)
    q1 = np.array([qm.qe_alm(est, *dofs.packed(e[i]), Lmax=Lmax, grid=grid) for i in range(n)])
    Q = np.zeros((Lmax + 1, 2 * Lmax + 1, n, n), complex)
    for i in range(n):
        Q[:, :, i, i] = q1[i]
        for j in range(i + 1, n):
            qij = qm.qe_alm(est, *dofs.packed(e[i] + e[j]), Lmax=Lmax, grid=grid)
            Q[:, :, i, j] = Q[:, :, j, i] = 0.5 * (qij - q1[i] - q1[j])
    # consistency on a random vector
    x = np.random.default_rng(0).normal(size=n)
    direct = qm.qe_alm(est, *dofs.packed(x), Lmax=Lmax, grid=grid)
    err = np.abs(np.einsum("i,lmij,j->lm", x, Q, x) - direct).max() / np.abs(direct).max()
    return Q, err


class Dense:
    def __init__(self, lmax, Ctot, Cresp, Lp):
        self.lmax, self.Lmax, self.Lp = lmax, 2 * lmax, Lp
        self.dofs = DOFs(lmax)
        t0 = time.time()
        self.D, self.phis = D_matrices(self.dofs, Lp)
        self.Ct = self.dofs.cov(Ctot)
        Cr = self.dofs.cov(Cresp)
        self.R = self.D @ Cr + Cr @ np.transpose(self.D, (0, 2, 1))
        Dc = D_matrices(self.dofs, Lp, curl=True)[0]
        self.Rc = Dc @ Cr + Cr @ np.transpose(Dc, (0, 2, 1))
        self.Lalpha = np.array([a[0][0] for a in self.phis])
        self.tD = time.time() - t0
        self._Q = {}

    def Q(self, est):
        if id(est) not in self._Q:
            self._Q[id(est)] = Q_matrices(est, self.dofs, self.Lmax)
        return self._Q[id(est)][0]

    def response(self, est, curl=False):
        """R_L (from all M) and the max relative residual |Tr(Q R_alpha) - R_L c_alpha| over L, M, alpha;
        curl=True: the response to the curl potential."""
        Q = self.Q(est)
        Lmax = self.Lmax
        T = np.einsum("lmij,aji->lma", Q, self.Rc if curl else self.R)
        R = np.full((Lmax + 1, 2 * Lmax + 1), np.nan + 0j)
        resid = np.zeros(Lmax + 1)
        for L in range(1, min(Lmax, self.Lp) + 1):
            for M in range(-L, L + 1):
                c = np.zeros(len(self.phis), complex)
                for ia, ((La, Ma, p), _) in enumerate(self.phis):
                    if La == L and Ma == abs(M):
                        cc = 1.0 if Ma == 0 else (1 if p == 0 else 1j) / np.sqrt(2)
                        c[ia] = cc if M >= 0 else (-1) ** Ma * np.conj(cc)
                R[L, Lmax + M] = np.vdot(c, T[L, Lmax + M])
                resid[L] = max(resid[L], np.abs(T[L, Lmax + M] - R[L, Lmax + M] * c).max())
        return R, resid

    def N0u(self, x, y):
        Qx, Qy = self.Q(x), self.Q(y)
        C = self.Ct
        return 2 * np.einsum("lmij,jk,lmkn,ni->lm", Qx, C, np.conj(Qy), C, optimize=True)

    def N1u(self, x, y, clpp, Ms=None):
        Qx, Qy = self.Q(x), self.Q(y)
        w = np.asarray(clpp)[self.Lalpha]
        Lmax = self.Lmax
        out = np.full((Lmax + 1, 2 * Lmax + 1), np.nan + 0j)
        na, n = self.R.shape[:2]
        Rcat = self.R.transpose(1, 0, 2).reshape(n, na * n)     # [R_1 R_2 ...] side by side: one gemm per (L, M)
        blocks = lambda P: (P @ Rcat).reshape(n, na, n).transpose(1, 0, 2)  # noqa: E731
        for L in range(Lmax + 1):
            for M in (range(-L, L + 1) if Ms is None else sorted({m for m in Ms(L)})):
                A = blocks(Qx[L, Lmax + M])
                B = blocks(np.conj(Qy[L, Lmax + M]))
                out[L, Lmax + M] = 2 * np.sum(w * np.einsum("aij,aji->a", A, B))
        return out


def m_stats(a, Lmax):
    """Mean over M (ignoring nan) and max relative spread over M per L."""
    mean = np.zeros(Lmax + 1, complex)
    spread = np.zeros(Lmax + 1)
    for L in range(Lmax + 1):
        v = a[L, Lmax - L:Lmax + L + 1]
        v = v[~np.isnan(v)]
        if len(v) == 0:
            mean[L] = np.nan
            continue
        mean[L] = v.mean()
        spread[L] = np.abs(v - mean[L]).max() / max(np.abs(mean[L]), 1e-300)
    return mean, spread


# ---------------------------------------------------------------- spectra
def rand_teb(lmax, rng, amp=(1.0, 0.3, 0.1), rho=0.5):
    """Smooth random positive-definite TEB matrix with TE correlation and BB > 0."""
    l = np.arange(lmax + 1.0)
    out = []
    for a in amp:
        out.append(a * (1 + l) ** (-rng.uniform(0.5, 1.5)) * (1 + 0.3 * np.sin(rng.uniform(0.3, 1.0) * l
                                                                             + rng.uniform(0, 6))))
    tt, ee, bb = out
    r = rho * np.sin(rng.uniform(0.2, 0.6) * l + rng.uniform(0, 6))
    return legs.teb_matrix(lmax, TT=tt, EE=ee, BB=bb, TE=r * np.sqrt(tt * ee))


def rel(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(a - b) / np.maximum(np.abs(b), 1e-300)


def random_estimator(lmax, F, rng, nterms=3, smax=3):
    """Separable estimator with random spins (|s| <= smax), complex weights on random spin components, complex h."""
    Lmax = 2 * lmax
    l, L = np.arange(lmax + 1.0), np.arange(Lmax + 1.0)
    smooth = lambda x, n: (rng.normal() + 1j * rng.normal()) * np.cos(rng.uniform(0.1, 0.7) * x + rng.uniform(0, 6)) \
        + (rng.normal() + 1j * rng.normal()) * (1 + x) ** rng.uniform(-1, 1)  # noqa: E731

    def leg():
        comps = rng.choice(legs.COMPS, size=int(rng.integers(1, 4)), replace=False)
        return legs.Leg(int(rng.integers(-smax, smax + 1)), {int(c): smooth(l, lmax) for c in comps})
    return legs.Estimator([legs.Term(leg(), leg(), smooth(L, Lmax)) for _ in range(nterms)], F)


def run(lmax=5, extra=3, seed=7):
    rng = np.random.default_rng(seed)
    Lp = lmax + extra
    Ctot, Cresp, Cw, Cf = (rand_teb(lmax, rng) for _ in range(4))
    lpp = np.arange(Lp + 1.0)
    clpp = np.where(lpp > 0, 1.0 / (lpp + 1) ** 2 * (1 + 0.3 * np.cos(lpp)), 0.0)
    Fd = legs.inverse_filter(Cf, 2, lmax, lmax, joint=False)
    Fj = legs.inverse_filter(Cf, 2, lmax, lmax, joint=True)
    est = {
        "T/diag": legs.lensing(lmax, Cw, Fd, "T"),
        "EB/diag": legs.lensing(lmax, Cw, Fd, "EB"),
        "T/joint": legs.lensing(lmax, Cw, Fj, "T"),
        "EB/joint": legs.lensing(lmax, Cw, Fj, "EB"),
        "TEB/joint": legs.lensing(lmax, Cw, Fj, "TEB"),
        "TEBcurl/joint": legs.lensing(lmax, Cw, Fj, "TEB", curl=True),
        "rand1/joint": random_estimator(lmax, Fj, rng),
        "rand2/joint": random_estimator(lmax, Fj, rng),
    }
    cases = [("T/diag", "T/diag"), ("EB/diag", "EB/diag"), ("TEB/joint", "TEB/joint"), ("T/diag", "EB/diag"),
             ("T/joint", "EB/joint"), ("TEB/joint", "EB/joint"), ("TEBcurl/joint", "TEBcurl/joint"),
             ("TEB/joint", "TEBcurl/joint"), ("rand1/joint", "rand1/joint"), ("rand1/joint", "rand2/joint"),
             ("rand2/joint", "TEB/joint")]
    curl = {"TEBcurl/joint"}
    # N1 for a subset of M at larger lmax (cost), all M otherwise
    Ms = None if lmax <= 4 else (lambda L: [m for m in (-L, -1, 0, 1, 2, L) if abs(m) <= L])
    print(f"lmax={lmax}  Lmax={2 * lmax}  L'max={Lp}   (N1 dense: {'all M' if Ms is None else 'M in -L,-1,0,1,2,L'})")
    print(f"eth finite-difference check (rel): {check_eth():.1e}")
    print(f"map-level lensing operator vs Gaunt/3j (rel): {check_gaunt():.1e}")
    dense = Dense(lmax, Ctot, Cresp, Lp)
    print(f"n_dof={dense.dofs.n}, n_lens={len(dense.phis)}, D matrices {dense.tD:.1f}s")
    Lmax = dense.Lmax
    for name in est:
        t0 = time.time()
        dense.Q(est[name])
        print(f"Q[{name}] {time.time() - t0:.1f}s, polarization consistency {dense._Q[id(est[name])][1]:.1e}")
    Rscale = np.abs(m_stats(dense.response(est["TEB/joint"])[0], Lmax)[0][1:min(Lmax, Lp) + 1]).max()
    auto = {}

    def dense_all(xn, yn):
        if (xn, yn) not in auto:
            x, y = est[xn], est[yn]
            auto[xn, yn] = (m_stats(dense.N0u(x, y), Lmax), m_stats(dense.N1u(x, y, clpp, Ms), Lmax))
        return auto[xn, yn]
    summary = []
    for xn, yn in cases:
        x, y = est[xn], est[yn]
        b = Biases(x, y, Ctot, Cresp)
        t0 = time.time()
        Rn, N0n, N1n = b.response(x, curl=False), b.N0u(), b.N1u_exact(clpp)
        N1l = b.N1u_lowL(clpp, 2 * lmax)
        try:       # production routine without truncation (needs real, parity-conserving kernels)
            N1f = b.N1u(clpp, beta_max=np.pi, taper=0, margin=10 ** 6, os_=64)
        except ValueError:
            N1f = None
        tn = time.time() - t0
        t0 = time.time()
        Rd_all, resid = dense.response(x)
        Rd, Rsp = m_stats(Rd_all, Lmax)
        (N0d, N0sp), (N1d, N1sp) = dense_all(xn, yn)
        td = time.time() - t0
        zeroR = xn in curl
        zeroN = (xn in curl) != (yn in curl)
        if zeroN:   # parity: x-y cross vanishes; compare absolutely against sqrt(xx yy)
            (N0x, _), (N1x, _) = dense_all(xn, xn)
            (N0y, _), (N1y, _) = dense_all(yn, yn)
            s0, s1 = np.sqrt(np.abs(N0x * N0y)), np.sqrt(np.abs(N1x * N1y))
        print(f"\n=== x={xn}  y={yn}   (qebias {tn:.1f}s, dense {td:.1f}s)"
              + ("   [R expected 0: |R|/R_phi scale]" if zeroR else "")
              + ("   [N0, N1 expected 0: |.|/sqrt(xx yy)]" if zeroN else ""))
        print("  L         R_dense            rel(R)  Mspr(R) resid(R) |          N0u_dense         rel(N0) Mspr(N0) |"
              "          N1u_dense         rel(N1) Mspr(N1)")
        Rs = Rscale if zeroR else np.abs(Rd[1:min(Lmax, Lp) + 1]).max()
        worst = [0, 0, 0, 0 if N1f is not None else np.nan, 0]
        for L in range(1, Lmax + 1):
            if L <= Lp:
                rr = max(abs(Rn[L]), abs(Rd[L])) / Rs if zeroR else rel(Rn[L], Rd[L])
                rs = (f"{Rd[L].real:+.8e}{Rd[L].imag:+.1e}j {rr:8.1e} "
                      f"{Rsp[L] if not zeroR else np.nan:8.1e} {resid[L] / Rs:8.1e}")
                worst[0] = max(worst[0], rr)
            else:
                rs = " " * 56
            if zeroN:
                r0 = max(abs(N0n[L]), abs(N0d[L])) / s0[L]
                r1 = max(abs(N1n[L]), abs(N1d[L])) / s1[L]
                sp0 = sp1 = np.nan
            else:
                r0, r1, sp0, sp1 = rel(N0n[L], N0d[L]), rel(N1n[L], N1d[L]), N0sp[L], N1sp[L]
            worst[1], worst[2] = max(worst[1], r0), max(worst[2], r1)
            worst[4] = max(worst[4], max(abs(N1l[L]), abs(N1d[L])) / s1[L] if zeroN else rel(N1l[L], N1d[L]))
            if N1f is not None:
                worst[3] = max(worst[3], max(abs(N1f[L]), abs(N1d[L])) / s1[L] if zeroN else rel(N1f[L], N1d[L]))
            print(f"{L:3d} {rs} | {N0d[L].real:+.8e}{N0d[L].imag:+.1e}j {r0:8.1e} {sp0:8.1e} |"
                  f" {N1d[L].real:+.8e}{N1d[L].imag:+.1e}j {r1:8.1e} {sp1:8.1e}")
        summary.append((xn, yn, *worst))
    print("\nresponse to the curl potential, qebias vs dense (worst relative difference over L):")
    curl_worst = 0.0
    for name in est:
        if name.startswith("rand"):
            continue
        Rd = m_stats(dense.response(est[name], curl=True)[0], Lmax)[0]
        Rn = Biases(est[name], est[name], Ctot, Cresp).response(curl=True)
        Ls = range(1, min(Lmax, Lp) + 1)
        sc = max(abs(Rd[L]) for L in Ls)
        if name in curl:     # includes L = 1: a curl dipole rotates the polarization, so it is not zero here
            r = max(rel(Rn[L], Rd[L]) for L in Ls)
            print(f"  {name:>14s}  {r:.1e}")
        else:      # gradient estimators: zero response to the curl potential
            r = max(max(abs(Rn[L]), abs(Rd[L])) for L in Ls) / Rscale
            print(f"  {name:>14s}  {r:.1e} (expected 0; scale R_phi)")
        curl_worst = max(curl_worst, r)
    summary.append(("curl response", "", curl_worst, 0, 0, 0, 0))
    print("\nworst relative differences vs dense over L = 1..2 lmax (R, N0u, N1u_exact, N1u without truncation, "
          "N1u_lowL):")
    for s in summary:
        print(f"  {s[0]:>14s} x {s[1]:<14s}  {s[2]:.1e}  {s[3]:.1e}  {s[4]:.1e}  {s[5]:.1e}  {s[6]:.1e}")
    return summary


def test_dense(tol=1e-8):
    """All quantities against the dense reference at lmax 3 (about 20 s)."""
    pytest.importorskip("sympy")
    for row in run(3, 3):
        assert np.nanmax(row[2:]) < tol, row


if __name__ == "__main__":
    # usage: python test_dense.py [lmax=5] [extra=3]   (L'max = lmax + extra; about 2.5 minutes at lmax 5)
    # python test_dense.py 3 3 has separations that coincide with grid rings (y = n' exactly on the grid).
    lm = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    ex = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    run(lm, ex)
