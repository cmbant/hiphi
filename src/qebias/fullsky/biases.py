"""
Full-sky response, N0 and N1 of quadratic estimators by the two-centre real-space method (see the package README and the method note).

For estimator terms t = (A, B) of x at n and t' = (C, D) of y at n', separation beta:

  N^{tt'}_L = 2 pi int dcos(beta) d^L_{S S'}(beta) Xi_{tt'}(beta),      Xi = <A B conj(C D)>(n, n'),
  N0:  Xi = xi^{AC} xi^{BD} + xi^{AD} xi^{BC},   xi^{AC} = <A(n) conj(C(n'))>,
  N1:  Xi = sum_L' C^phiphi_L' L'(L'+1)/4 sum_M' (-1)^M' [ j^{AC}_{L',-M'} j^{BD}_{L'M'} + j^{AD}_{L',-M'} j^{BC}_{L'M'} ],

where the first-order response of a leg pair to the lenses is
  delta<A(n) conj(C(n'))> = (1/2) int d^2y [ eth phi J_-(y) + ethbar phi J_+(y) ],
  J_+ = sum_b [ W^b_A conj(ethbar eta^b_C) + conj(W^b_C) eth eta^b_A ],
  J_- = sum_b [ W^b_A conj(eth eta^b_C)    + conj(W^b_C) ethbar eta^b_A ],
with W^b_A(n, y) the kernel of leg A on the sky component b at y, eta^b_A(y) = <A(n) conj(_bX(y))>, and
j_LM = [_1 J_+]_LM - [_{-1} J_-]_LM.
"""
import ctypes
import time

import numpy as np
import ducc0

from .. import config
from .. import wigner
from ..estimators import COMPS, conj_leg, cov_to_spin
from ._clib import lib as _clib

_U = lambda a: np.asarray(a, dtype=np.uint64)  # noqa: E731


def _resp_spectra(cW, Cg_spin, ic):
    """Response spectra of a leg on the sky component COMPS[ic] for its two derivative kernels, (e_dn, e_up):
    Cg_spin is the spin-basis gradient matrix, or a pair (C_dn, C_up) of matrices when the perpendicular spectra are
    included (FullSkyBiases)."""
    Cd, Cu = Cg_spin if isinstance(Cg_spin, tuple) else (Cg_spin, Cg_spin)
    ed = sum(v * Cd[:, COMPS.index(b), ic] for b, v in cW.items())
    eu = ed if Cu is Cd else sum(v * Cu[:, COMPS.index(b), ic] for b, v in cW.items())
    return ed, eu


def _nl(Cg_spin):
    return len(Cg_spin[0] if isinstance(Cg_spin, tuple) else Cg_spin) - 1


class LegKernels:
    """Spectra of the three kernels (W, eth eta, ethbar eta) of a leg, per sky spin component."""

    def __init__(self, s, cW, Cg_spin):
        self.s = s
        lmax = _nl(Cg_spin)
        l = np.arange(lmax + 1.0)
        self.items = []          # (b, [(spectrum, spin at y, sign)] for W, eth eta, ethbar eta)
        for ic, c in enumerate(COMPS):
            ed, eu = _resp_spectra(cW, Cg_spin, ic)
            w = cW.get(c)
            if w is None and not (np.any(ed != 0) or np.any(eu != 0)):
                continue
            w = np.zeros(lmax + 1) if w is None else w
            up = np.sqrt(np.maximum((l - c) * (l + c + 1), 0))
            dn = np.sqrt(np.maximum((l + c) * (l - c + 1), 0))
            self.items.append((c, w, -ed * dn, eu * up))

    def maps(self, beta, phase_c, phase_y, prof=None):
        """Kernels at points at angle beta from the centre; phase_c = exp(i psi_c), phase_y = exp(i psi_y).
        Returns dict b -> (W, eth eta, ethbar eta)."""
        prof = prof or wigner.wig
        s = self.s
        pc = phase_c ** s
        out = {}
        for c, w, ep, em in self.items:
            out[c] = (pc * phase_y ** (-c) * prof(w, beta, s, c),
                      pc * phase_y ** (-(c - 1)) * prof(ep, beta, s, c - 1),
                      pc * phase_y ** (-(c + 1)) * prof(em, beta, s, c + 1))
        return out


def _shape(mA, mC, shape):
    if shape is None:
        shape = next((m[0].shape for m in list(mA.values()) + list(mC.values())), None)
    if shape is None:
        raise ValueError("two legs with no kernel maps: give the grid shape")
    return shape


def J_maps(mA, mC, shape=None):
    """J_+ and J_- for a leg A (kernel maps mA, centred at n) and a conjugated leg C (maps mC, centred at n');
    shape: that of the grid (needed only if both legs vanish)."""
    shape = _shape(mA, mC, shape)
    Jp, Jm = np.zeros(shape, complex), np.zeros(shape, complex)
    for b in mA.keys() & mC.keys():
        WA, pA, mA_ = mA[b]
        WC, pC, mC_ = mC[b]
        Jp = Jp + WA * np.conj(mC_) + np.conj(WC) * pA
        Jm = Jm + WA * np.conj(pC) + np.conj(WC) * mA_
    return Jp, Jm


class LegS:
    """Spectra of the six kernels (W, Lap eta, eth W, ethbar W, eth eta, ethbar eta) of a leg per sky spin
    component b; derivatives act on the sky point y.  W^b(n, y) = K^{s b}[w], eta^b = K^{s b}[e], e = w Cresp."""

    def __init__(self, s, cW, Cg_spin):
        self.s = s
        lmax = _nl(Cg_spin)
        l = np.arange(lmax + 1.0)
        self.items = []          # (b, [(spin at y, spectrum)] * 6)
        for ic, c in enumerate(COMPS):
            ed, eu = _resp_spectra(cW, Cg_spin, ic)
            w = cW.get(c)
            if w is None and not (np.any(ed != 0) or np.any(eu != 0)):
                continue
            w = np.zeros(lmax + 1) if w is None else w
            up = np.sqrt(np.maximum((l - c) * (l + c + 1), 0))
            dn = np.sqrt(np.maximum((l + c) * (l - c + 1), 0))
            self.items.append((c, [(c, w), (c, -(ed * dn ** 2 + eu * up ** 2)), (c - 1, -w * dn), (c + 1, w * up),
                                   (c - 1, -ed * dn), (c + 1, eu * up)]))

    def maps(self, beta, phase_c, phase_y, prof=None):
        """dict b -> array (6, ...) of the kernels at points at angle beta from the centre."""
        prof = prof or wigner.wig
        pc = phase_c ** self.s
        return {c: np.array([pc * phase_y ** (-sy) * prof(spec, beta, self.s, sy) for sy, spec in lst])
                for c, lst in self.items}


def S_map(mA, mC, shape=None):
    """Scalar response kernel S(y) = delta <A(n) conj(C(n'))> / delta phi(y) = -(1/2)(ethbar J_+ + eth J_-)."""
    S = np.zeros(_shape(mA, mC, shape), complex)
    for b in mA.keys() & mC.keys():
        a, c = mA[b], mC[b]
        S = S + (a[0] * np.conj(c[1]) + np.conj(c[0]) * a[1] + a[3] * np.conj(c[5]) + a[2] * np.conj(c[4])
                 + np.conj(c[2]) * a[4] + np.conj(c[3]) * a[5])
    return -0.5 * S


class Grid:
    """Gauss-Legendre rings (optionally only those within theta_max of the pole) with uniform azimuth."""

    def __init__(self, nring, nphi, theta_max=np.pi):
        th, w = wigner.gl_nodes(nring)
        sel = th <= theta_max
        self.th, self.w = th[sel], w[sel]
        self.nphi = nphi
        self.phi = 2 * np.pi * np.arange(nphi) / nphi
        self.TH, self.PH = np.meshgrid(self.th, self.phi, indexing="ij")
        nr = len(self.th)
        self.geom = dict(theta=self.th, nphi=_U(np.full(nr, nphi)), phi0=np.zeros(nr),
                         ringstart=_U(np.arange(nr) * nphi))
        self.pixw = (self.w * 2 * np.pi / nphi)[:, None]

    def analysis_spin1(self, f, lmax, mmax=None):
        """(G, C) coefficients of the complex spin-1 field f on the grid."""
        m = np.stack([(f.real * self.pixw).ravel(), (f.imag * self.pixw).ravel()])
        return ducc0.sht.adjoint_synthesis(map=m, spin=1, lmax=lmax, mmax=lmax if mmax is None else mmax,
                                           nthreads=config.NTHREADS, **self.geom)

    def sub(self, nr):
        """The first nr rings."""
        g = object.__new__(Grid)
        g.th, g.w, g.nphi, g.phi = self.th[:nr], self.w[:nr], self.nphi, self.phi
        g.geom = dict(theta=g.th, nphi=_U(np.full(nr, g.nphi)), phi0=np.zeros(nr), ringstart=_U(np.arange(nr) * g.nphi))
        g.pixw = self.pixw[:nr]
        return g

    def analysis(self, f, lmax, mmax=None):
        """Coefficients int conj(Y_lm) f of a real scalar map (zero outside the grid)."""
        return ducc0.sht.adjoint_synthesis(map=(f * self.pixw).reshape(1, -1), spin=0, lmax=lmax,
                                           mmax=lmax if mmax is None else mmax, nthreads=config.NTHREADS,
                                           **self.geom)[0]

    def analysis_c(self, f, lmax, mmax=None):
        """(coefficients of Re f, coefficients of Im f) for a complex scalar map."""
        return self.analysis(f.real, lmax, mmax), self.analysis(f.imag, lmax, mmax)


def j_alm(grid, Jp, Jm, lmax, mmax=None):
    """Real-field coefficients (E, B) with j_LM = E_LM + i B_LM."""
    g1 = grid.analysis_spin1(Jp, lmax, mmax)
    g2 = grid.analysis_spin1(np.conj(Jm), lmax, mmax)
    return -(g1[0] + g2[0]), -(g1[1] - g2[1])


def xspec(a, b, lmax, mmax=None):
    """sum over all M of conj(a_LM) b_LM for real-field coefficients (ducc ordering), for L = 0..lmax."""
    mmax = lmax if mmax is None else mmax
    out = np.zeros(lmax + 1)
    ofs = 0
    for m in range(mmax + 1):
        n = lmax + 1 - m
        out[m:] += (1 if m == 0 else 2) * (np.conj(a[ofs:ofs + n]) * b[ofs:ofs + n]).real
        ofs += n
    return out


def jj(j1, j2, lmax, mmax=None):
    """sum_M (-1)^M j1_{L,-M} j2_{L M} for j = E + iB."""
    (E1, B1), (E2, B2) = j1, j2
    x = lambda a, b: xspec(a, b, lmax, mmax)  # noqa: E731
    return x(E1, E2) - x(B1, B2) + 1j * (x(B1, E2) + x(E1, B2))


class FullSkyBiases:
    """Response, N0 and N1 for a pair of estimators x, y (estimators.Estimator) on the full sky.

    Ctot, Cresp: (lmax + 1, 3, 3) TEB matrices of the observed spectra and of the (gradient) response spectra;
    Cperp: optional TEB matrix of the perpendicular gradient spectra (spectra.matrices), which enter the lens response
    with Cresp (in the response and N1; N0 does not depend on them)."""

    def __init__(self, x, y, Ctot, Cresp, Lmax=None, Cperp=None):
        self.x, self.y = x, y
        if x.lmax != y.lmax:
            raise ValueError("the two estimators must have the same lmax (pad the filter with zeros)")
        self.lmax = x.lmax
        self.Lmax = 2 * self.lmax if Lmax is None else Lmax
        self.Ct, self.Cg = cov_to_spin(np.asarray(Ctot)[:self.lmax + 1]), cov_to_spin(np.asarray(Cresp)[:self.lmax + 1])
        if Cperp is not None and np.any(Cperp):
            # the lowering and raising kernels see C_par +/- i C_perp (spin basis); the sign is fixed by the flat-sky
            # limit (tests/test_perp.py), whose convention is checked against lensed maps
            ip = 1j * cov_to_spin(np.asarray(Cperp)[:self.lmax + 1])
            self.Cg = (self.Cg + ip, self.Cg - ip)

    # ---- one-dimensional quantities ------------------------------------------------------
    def _beta_nodes(self, n=None):
        return wigner.gl_nodes(n or (3 * self.lmax + self.Lmax) // 2 + 2)

    def response(self, est=None, curl=False):
        """R_L with <xbar_LM> = R_L phi_LM; with curl=True the response to the curl potential Omega_LM
        (deflection grad phi + curl Omega: eth phi -> eth (phi + i Omega), ethbar phi -> ethbar (phi - i Omega))."""
        est = est or self.x
        th, w = self._beta_nodes()
        one = np.ones_like(th)
        L = np.arange(self.Lmax + 1.0)
        aL = np.sqrt(L * (L + 1))
        R = np.zeros(self.Lmax + 1, complex)
        for t in est.terms:
            kA = LegKernels(t.A.s, est.cW(t.A), self.Cg).maps(th, one, one)
            kB = LegKernels(*conj_leg(t.B.s, est.cW(t.B)), self.Cg).maps(th, one, one)
            Jp, Jm = J_maps(kA, kB, th.shape)
            rm, rp = wigner.wigc(w * Jm, th, t.S, 1, self.Lmax), wigner.wigc(w * Jp, th, t.S, -1, self.Lmax)
            R += _h(t, self.Lmax + 1) * aL / 2 * 2 * np.pi * (1j * (rm + rp) if curl else rm - rp)
        return R

    def _xi(self, estA, A, estC, C, th):
        cA, cC = estA.cW(A), estC.cW(C)
        spec = sum((va * self.Ct[:, COMPS.index(b), COMPS.index(c)] * np.conj(vc)
                    for b, va in cA.items() for c, vc in cC.items()), np.zeros(self.lmax + 1, complex))
        return wigner.wig(spec, th, A.s, C.s)

    def N0u(self):
        """Unnormalized Gaussian power <xbar_LM conj(ybar_LM)>."""
        th, w = self._beta_nodes()
        out = np.zeros(self.Lmax + 1, complex)
        x, y = self.x, self.y
        for t in x.terms:
            for u in y.terms:
                Xi = (self._xi(x, t.A, y, u.A, th) * self._xi(x, t.B, y, u.B, th)
                      + self._xi(x, t.A, y, u.B, th) * self._xi(x, t.B, y, u.A, th))
                out += (_h(t, self.Lmax + 1) * np.conj(_h(u, self.Lmax + 1)) * 2 * np.pi
                        * wigner.wigc(w * Xi, th, t.S, u.S, self.Lmax))
        return out

    # ---- N1 ------------------------------------------------------------------------------
    def N1u_exact(self, clpp, Lpmax=None, nbeta=None, matrix=False):
        """Unnormalized N1, no truncation: full-sphere transforms for every Gauss-Legendre separation.
        Cost O(lmax^4): for validation at low lmax only."""
        lmax, Lmax = self.lmax, self.Lmax
        Lp = len(clpp) - 1 if Lpmax is None else Lpmax
        grid = Grid((2 * lmax + Lp) // 2 + 3, ducc0.fft.good_size(2 * lmax + Lp + 3))
        bth, bw = wigner.gl_nodes(nbeta or (2 * lmax + Lmax) // 2 + 3)
        x, y = self.x, self.y
        if Lp < 1:                  # a lens monopole does not deflect
            return np.zeros((Lmax + 1,) + ((Lp + 1,) if matrix else ()), complex)
        lp = np.arange(Lp + 1.0)
        wl = lp * (lp + 1) / 4 * (np.asarray(clpp)[:Lp + 1] if not matrix else 1.0)
        # kernels centred at the pole (n): beta = theta, psi_c = phi, psi_y = 0
        legsx = {id(l): l for t in x.terms for l in (t.A, t.B)}
        legsy = {id(l): l for t in y.terms for l in (t.A, t.B)}
        kx = {k: LegKernels(l.s, x.cW(l), self.Cg) for k, l in legsx.items()}
        ky = {k: LegKernels(l.s, y.cW(l), self.Cg) for k, l in legsy.items()}
        e_pc = np.exp(1j * grid.PH)
        mx = {k: v.maps(grid.TH, e_pc, np.ones_like(e_pc)) for k, v in kx.items()}
        pairs = [(t, u) for t in x.terms for u in y.terms]
        shape = (len(pairs), len(bth)) + ((Lp + 1,) if matrix else ())
        Xi = np.zeros(shape, complex)
        for ib, beta in enumerate(bth):
            b, psc, psy = wigner.geometry(beta, 0.0, grid.TH, grid.PH)
            my = {k: v.maps(b, np.exp(1j * psc), np.exp(1j * psy)) for k, v in ky.items()}
            jcache = {}

            def j(a, c):
                if (a, c) not in jcache:
                    jcache[a, c] = j_alm(grid, *J_maps(mx[a], my[c], grid.TH.shape), Lp)
                return jcache[a, c]

            for ip, (t, u) in enumerate(pairs):
                A, B, C, D = id(t.A), id(t.B), id(u.A), id(u.B)
                v = wl * (jj(j(A, C), j(B, D), Lp) + jj(j(A, D), j(B, C), Lp))
                Xi[ip, ib] = v if matrix else v.sum()
        out = np.zeros((Lmax + 1,) + ((Lp + 1,) if matrix else ()), complex)
        for ip, (t, u) in enumerate(pairs):
            hh = _h(t, Lmax + 1) * np.conj(_h(u, Lmax + 1)) * 2 * np.pi
            if matrix:
                for k in range(Lp + 1):
                    out[:, k] += hh * wigner.wigc(bw * Xi[ip, :, k], bth, t.S, u.S, Lmax)
            else:
                out += hh * wigner.wigc(bw * Xi[ip], bth, t.S, u.S, Lmax)
        return out

    def N1u_exact_S(self, clpp, Lpmax=None, nbeta=None):
        """As N1u_exact, with the scalar kernels S and the pole at the midpoint of n and n' (n at (beta/2, pi),
        n' at (beta/2, 0)); an independent arrangement of the same calculation."""
        lmax, Lmax = self.lmax, self.Lmax
        Lp = len(clpp) - 1 if Lpmax is None else Lpmax
        nphi = ducc0.fft.good_size(2 * lmax + Lp + 3)
        nphi += nphi % 2
        grid = Grid((2 * lmax + Lp) // 2 + 3, nphi)
        bth, bw = wigner.gl_nodes(nbeta or (2 * lmax + Lmax) // 2 + 3)
        x, y = self.x, self.y
        cl = np.asarray(clpp)[:Lp + 1]
        legsx = {id(l): l for t in x.terms for l in (t.A, t.B)}
        legsy = {id(l): l for t in y.terms for l in (t.A, t.B)}
        kx = {k: LegS(l.s, x.cW(l), self.Cg) for k, l in legsx.items()}
        ky = {k: LegS(l.s, y.cW(l), self.Cg) for k, l in legsy.items()}
        pairs = [(t, u) for t in x.terms for u in y.terms]
        Xi = np.zeros((len(pairs), len(bth)), complex)
        for ib, beta in enumerate(bth):
            b, psc, psy = wigner.geometry(beta / 2, 0.0, grid.TH, grid.PH)
            epc, epy = np.exp(1j * psc), np.exp(1j * psy)
            my = {k: v.maps(b, epc, epy) for k, v in ky.items()}
            roll = lambda d: {c: np.roll(a, nphi // 2, axis=-1) for c, a in d.items()}  # noqa: E731
            mx = {k: roll(v.maps(b, epc, epy)) for k, v in kx.items()}
            cache = {}

            def S(a, c):
                if (a, c) not in cache:
                    cache[a, c] = grid.analysis_c(S_map(mx[a], my[c], grid.TH.shape), Lp)
                return cache[a, c]

            for ip, (t, u) in enumerate(pairs):
                A, B, C, D = id(t.A), id(t.B), id(u.A), id(u.B)
                Xi[ip, ib] = (-1) ** t.S * np.sum(cl * (jj(S(A, C), S(B, D), Lp) + jj(S(A, D), S(B, C), Lp)))
        out = np.zeros(Lmax + 1, complex)
        for ip, (t, u) in enumerate(pairs):
            out += (_h(t, Lmax + 1) * np.conj(_h(u, Lmax + 1)) * 2 * np.pi
                    * wigner.wigc(bw * Xi[ip], bth, t.S, u.S, Lmax))
        return out

    def N1u_lowL(self, clpp, Lmax_low, Lpmax=None, matrix=False, Lmin=1, nth=None, ngam=None, msym=None):
        """Exact unnormalized N1 (and its matrix) for L = Lmin..Lmax_low from one-dimensional Wigner transforms;
        the cost grows as Lmax_low^2 lmax^2, so it suits the low L.

        With S^{AC} = -(1/2)(ethbar J_+ + eth J_-) and two integrations by parts, the N1 covariance is
          sum_M <xbar_LM conj(ybar_LM)> = 1/4 sum_tu h_t h_u^* sum_{a,b = +,-} int dy dy' D_ab(y, y') Q^tu_ab(y, y'),
        D_++ = ethbar ethbar' C^phi etc. (C^phi(y, y') = sum C_L' Y_L'M'(y) conj(Y_L'M'(y'))), and
          Q_ab = sum_M sum_(X1,X2)=(A,B),(B,A) sum P^{X1 X2}_{(c,i),(c',j)} conj(P^{CD}_{(c,i'),(c',j')}),
        over the kernel pairs (i, i') of J_a (X1 with C at y) and (j, j') of J_b (X2 with D at y'), with
          P^{X1 X2}_{(c,i),(c',j)}(y, y') = int dn conj(SY_LM(n)) x1^c_i(n, y) x2^c'_j(n, y').
        With y at the pole and y' at angle gamma, x1_i(n, pole) has azimuthal number -sigma_i, so the n integral
        is one Wigner transform in theta_n and one in gamma, and the matrix row in L' is a spin-1 transform of Q.
        (The equivalent form with the scalar kernels S loses precision as (lmax / L')^2: Lap eta ~ l^2.)
        msym: use that the contribution of -M is that of M with all spins flipped (a, b -> -a, -b), halving the
        cost; None (default) checks it at every M of the first two non-vanishing rows L >= 2 and uses it if it holds (it does for the
        lensing and curl estimators, T, polarization and GMV, auto and cross; not for general estimators)."""
        lmax = self.lmax
        Lp = len(clpp) - 1 if Lpmax is None else min(Lpmax, len(clpp) - 1)
        cl = np.asarray(clpp)[:Lp + 1]
        th, wth = wigner.gl_nodes(nth or (2 * lmax + Lmax_low) // 2 + 3)
        gam, wg = wigner.gl_nodes(ngam or (2 * lmax + Lp) // 2 + 3)
        x, y = self.x, self.y
        kern = {}

        def K(est, leg):
            """[(c, [(i, spin at y, spectrum, profile in theta)])] of a leg; i = 0, 1, 2 for W, eth eta, ethbar eta
            (kernels that vanish are left out)."""
            key = (id(est), id(leg))
            if key not in kern:
                kern[key] = [(c, [(i, sy, sp, wigner.wig(sp, th, leg.s, sy))
                                  for i, (sy, sp) in enumerate(((c, w), (c - 1, ep), (c + 1, em))) if np.any(sp != 0)])
                             for c, w, ep, em in LegKernels(leg.s, est.cW(leg), self.Cg).items]
            return kern[key]

        sig = lambda c, i: c + (0, -1, 1)[i]  # noqa: E731
        jpairs = {"+": ((0, 2), (1, 0)), "-": ((0, 1), (2, 0))}         # J_+ = W conj(C_2) + conj(W_C) A_1, ...
        # D_ab(gamma) = sign * sum_L' C_L' L'(L'+1) (2L'+1)/(4 pi) d^L'_{s1 s2}(gamma)
        dspin = {("+", "+"): (-1, 1, -1), ("+", "-"): (-1, -1, 1), ("-", "+"): (1, 1, 1), ("-", "-"): (1, -1, -1)}
        flip = {(a, b): ("-+"[a == "-"], "-+"[b == "-"]) for a, b in dspin}
        lp = np.arange(Lp + 1.0)
        rows = np.zeros((Lmax_low + 1, Lp + 1), complex)
        n_ok = 0
        auto = y is x
        for L in range(max(Lmin, 1), Lmax_low + 1):
            dL = np.zeros(L + 1)
            dL[L] = 4 * np.pi / (2 * L + 1)
            pref = 2 * np.pi * np.sqrt((2 * L + 1) / (4 * np.pi))
            Q = {ab: np.zeros(len(gam), complex) for ab in dspin}
            def dQ(M):
                """The contribution of one M to Q_ab."""
                def keys(est, orders):
                    return {(c, i, c2, j) for _, X1, X2, _ in orders for c, l1 in K(est, X1) for i, *_ in l1
                            for c2, l2 in K(est, X2) for j, *_ in l2}

                def plan(est, orders, need):
                    """The G transforms needed and, per key (c, i, c2, j), the list of (G key, factor h * spectrum)
                    to sum: h_t depends only on L, so the terms are summed in the coefficients."""
                    gj, terms = {}, {}
                    for h, X1, X2, S in orders:
                        for c, l1 in K(est, X1):
                            for i, s1, _, F1 in l1:
                                gk = (id(X1), c, i, X2.s, S)
                                for c2, l2 in K(est, X2):
                                    for j, s2, sp2, _ in l2:
                                        key = (c, i, c2, j)
                                        if key in need:
                                            gj.setdefault(gk, (F1, M + s1, -X2.s, S))
                                            terms.setdefault(key, []).append((gk, h * sp2))
                    return gj, terms
                ox = [(_h(t, L + 1)[L], A, B, t.S) for t in x.terms for A, B in ((t.A, t.B), (t.B, t.A))]
                # for an auto spectrum both leg orders on the y side too (twice the sum, halved below): the y
                # coefficients are then those of x, and their transforms the conjugates of the x ones
                oy = ox if auto else [(_h(u, L + 1)[L], u.A, u.B, u.S) for u in y.terms]
                kx = keys(x, ox)
                ky = kx if auto else keys(y, oy)
                # the contractions: x key (c, i, c2, j) with y key (c, i1, c2, j1) for (i, i1) in J_a, (j, j1) in J_b
                links = [((c, i, c2, j), (c, i1, c2, j1), (a, b)) for (c, i, c2, j) in kx
                         for a, pa in jpairs.items() for i0, i1 in pa if i0 == i
                         for b, pb in jpairs.items() for j0, j1 in pb if j0 == j and (c, i1, c2, j1) in ky]
                if auto:
                    gall, tx = plan(x, ox, {l[0] for l in links} | {l[1] for l in links})
                    ty = {}
                else:
                    gx, tx = plan(x, ox, {l[0] for l in links})
                    gy, ty = plan(y, oy, {l[1] for l in links})
                    gall = {**gx, **{("y",) + k: v for k, v in gy.items()}}
                Ss = {v[3] for v in gall.values()}
                dms = dict(zip(Ss, wigner.wig_many([(dL, M, -S) for S in Ss], th)))
                gk = list(gall)
                Gs = dict(zip(gk, wigner.wigc_many([(wth * gall[k][0] * dms[gall[k][3]], gall[k][1], gall[k][2])
                                                  for k in gk], th, lmax)))
                cx = {k: pref * sum(f * Gs[g] for g, f in v) for k, v in tx.items()}
                cy = {k: pref * sum(f * Gs[("y",) + g] for g, f in v) for k, v in ty.items()}
                jobs = [(v, M + sig(k[0], k[1]), -sig(k[2], k[3])) for k, v in list(cx.items()) + list(cy.items())]
                res = wigner.wig_many(jobs, gam)
                px = dict(zip(cx, res[:len(cx)]))
                py = {k: np.conj(r) for k, r in zip(cx if auto else cy, res[:len(cx)] if auto else res[len(cx):])}
                q = {ab: 0 for ab in dspin}
                for kx, ky, ab in links:
                    q[ab] = q[ab] + px[kx] * py[ky]
                return {ab: v / 2 for ab, v in q.items()} if auto else q

            # For the estimators met in practice (lensing and curl, T/pol./GMV, auto and cross) the contribution of
            # -M is that of M with a, b -> -a, -b (the conjugation that flips all spins); not for general estimators.
            # With msym=None it is checked at every M of each non-vanishing row (L = 1 can only reject it) and used
            # once two rows L >= 2 have passed.
            if msym is None:
                qs = {M: dQ(M) for M in range(-L, L + 1)}
                sc = max(np.abs(v).max() for q in qs.values() for v in q.values())
                ok = all(np.abs(qs[-M][ab] - qs[M][flip[ab]]).max() < 1e-6 * sc   # round-off ~1e-9; else O(1)
                         for M in range(1, L + 1) for ab in dspin)
                q = {ab: sum(qs[M][ab] for M in qs) for ab in dspin}
                if sc > 0:                     # a row that vanishes (e.g. h_L = 0) decides nothing
                    if not ok:
                        msym = False
                    elif L >= 2:
                        n_ok += 1
                        msym = True if n_ok == 2 else None
            else:
                q = {ab: 0 for ab in dspin}
                for M in (range(0, L + 1) if msym else range(-L, L + 1)):
                    qm = dQ(M)
                    for ab in dspin:
                        q[ab] = q[ab] + (qm[ab] + qm[flip[ab]] if msym and M > 0 else qm[ab])
            for ab in dspin:
                Q[ab] += q[ab]
            for ab, (s1, s2, sgn) in dspin.items():
                rows[L] += (sgn * 0.25 * lp * (lp + 1) * (2 * lp + 1) * 2 * np.pi / (2 * L + 1)
                            * wigner.wigc(wg * Q[ab], gam, s1, s2, Lp))
        rows[:, 0] = 0.0
        return (rows @ cl, rows) if matrix else rows @ cl

    def N1u(self, clpp, beta_max=np.radians(8.0), Lsplit=None, rk=np.radians(6.0), Lpmax=None, os_=32, taper=0.2,
            margin=40, cap_taper=0.5, beta_hi=None, Lmax=None, matrix=False, verbose=False, ring_fac=3.0,
            per_beta=False, beta_extra=2.0):
        """Unnormalized N1 by the two-centre method.

        For each separation beta of the two estimator points (Gauss-Legendre nodes up to beta_max, weights tapered
        to zero over the last `taper` fraction) the response kernels S(y) of the leg pairs are analysed in the
        lens position y.  Lens multipoles L' <= Lsplit use the whole sphere; those above use only the polar cap
        of radius beta/2 + rk about the midpoint, tapered to zero over its outer cap_taper * rk
        (Lsplit=None: whole sphere for all L').  The low multipoles
        cannot be truncated: their response is a cancellation over the whole kernel.
        Lpmax: largest lens multipole; os_: oversampling of the kernel tables (spacing pi / (os_ lmax); the
        response to the lowest lens multipoles is a cancellation to one part in ~(lmax / L')^2 of the kernels,
        and with os_=16 the interpolation error reaches several per cent of it for L' < 15 at L < 5);
        margin: allowance beyond the classical azimuthal band 2 lmax sin(beta/2) of S;
        matrix: also return the unnormalized derivative with respect to C^phiphi_L' (array (Lmax + 1, Lpmax + 1)).
        beta_hi: largest separation for the cap pass (default beta_max), tapered in the same way; rk=None means
        no cap; the cap weights go continuously to 1 as rk grows (they are 1 everywhere once
        beta/2 + (1 - cap_taper) rk >= pi);
        Lmax: largest estimator multipole wanted (default self.Lmax; fewer separations are needed for a smaller one).
        beta_max=pi, taper=0, Lsplit=None is the exact calculation.
        beta_extra: extra separations for the taper, in units of pi / (taper beta_max) nodes on [0, pi].
        per_beta (not with matrix): also return the separations and the contribution of each to N1u_L, an array
        (separations, Lmax + 1), for diagnostics.
        Requires parity-conserving, real kernel spectra in the spin basis (no TB, EB; real leg weights; the
        perpendicular spectra qualify, as i Cperp is real there)."""
        lmax = self.lmax
        Lmax = self.Lmax if Lmax is None else min(Lmax, self.Lmax)
        Lp = len(clpp) - 1 if Lpmax is None else min(Lpmax, len(clpp) - 1)
        x, y = self.x, self.y
        cl = np.asarray(clpp, dtype=float)[:Lp + 1]
        ps = _pairs(x, y, self.Cg)
        legs, K, canon, plist, tpairs = ps.legs, ps.K, ps.canon, ps.plist, ps.tpairs
        dx = np.pi / (os_ * lmax)
        pad = 4
        ngrid = int(np.pi / dx) + 2 * pad + 2
        # tables on a uniform grid that runs a few points beyond 0 and pi, continued analytically:
        # d^l_{s s'}(-x) = (-1)^(s - s') d^l_{s s'}(x),  d^l_{s s'}(2 pi - x) = (-1)^(s + s') d^l_{s s'}(x)
        xg = np.abs((np.arange(ngrid) - pad) * dx)
        neg = (np.arange(ngrid) - pad) < 0
        over = xg > np.pi
        xg[over] = 2 * np.pi - xg[over]
        tabs, psc, psy, ofs, comp = [], [], [], [], []
        for k in K:
            ofs.append(len(tabs))
            c3 = [-1, -1, -1]
            for j, (c, lst) in enumerate(k.items):
                c3[COMPS.index(c)] = j
                for sy, spec in lst:
                    if np.iscomplexobj(spec):
                        if np.abs(np.imag(spec)).max() > 1e-12 * np.abs(spec).max():
                            raise ValueError("N1u requires real kernel spectra")
                        spec = np.real(spec)
                    T = wigner.wig(spec, xg, k.s, sy)
                    T[neg] *= (-1) ** (k.s - sy)
                    T[over] *= (-1) ** (k.s + sy)
                    tabs.append(T)
                    psc.append(k.s)
                    psy.append(sy)
            comp.append(c3)
        if not tabs or not plist:                  # no kernels (e.g. a zero filter): N1 vanishes
            out = np.zeros((Lmax + 1, Lp + 1)) if matrix else np.zeros(Lmax + 1)
            return (out @ cl, out) if matrix else out
        tab = np.ascontiguousarray(tabs)
        iarr = lambda a: np.ascontiguousarray(a, dtype=np.int32)  # noqa: E731
        psc, psy, ofs, comp = iarr(psc), iarr(psy), iarr(ofs), iarr(comp)
        if np.abs(psc).max() > 4 or np.abs(psy).max() > 6:
            raise ValueError("N1u supports leg spins |s| <= 4 (smaps.c)")
        pa, pcc = iarr([p[0] for p in plist]), iarr([p[1] for p in plist])
        # ---- separations and passes -----------------------------------------------------------
        # Gauss-Legendre separations: exact for the band 2 lmax of Xi times d^L, plus room for the band
        # ~ pi / (taper beta) added by the separation taper (otherwise it aliases into L near Lmax)
        two = Lsplit is not None and Lsplit < Lp
        windows = [beta_max] + ([beta_hi or beta_max] if two else [])
        if taper <= 0 and min(windows) < np.pi:
            raise ValueError("taper=0 (a sharp cut in the separation) is only allowed with beta_max = beta_hi = pi")
        bmax = max(windows)
        extra = 0 if taper <= 0 else int(beta_extra * np.pi / (max(taper, 0.05) * min(windows)))
        bth, bw = wigner.gl_nodes((2 * lmax + Lmax) // 2 + 2 + extra)
        sel = bth <= bmax
        bth, bw = bth[sel], bw[sel]
        if len(bth) == 0:
            raise ValueError("no separations below beta_max")

        def tapered(bmax):
            if taper <= 0:
                return (bth <= bmax).astype(float)
            return np.sin(0.5 * np.pi * np.clip((bmax - bth) / (taper * bmax), 0, 1)) ** 2
        # passes: (largest L', smallest L' used, cap radius beyond beta/2, weight of each separation)
        if not two:
            passes = [(Lp, 0, np.inf, tapered(beta_max))]
        else:
            passes = [(Lsplit, 0, np.inf, tapered(beta_max)),
                      (Lp, Lsplit + 1, np.inf if rk is None else rk, tapered(beta_hi or beta_max))]
        if any(not np.any(p[3] > 0) for p in passes):
            raise ValueError("a pass has no separations with nonzero weight (beta_max or beta_hi too small)")
        lib = _clib()
        dp, ip_ = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        P = lambda a, t=dp: a.ctypes.data_as(t)  # noqa: E731
        groups = {}
        for it, (t, u) in enumerate(tpairs):
            groups.setdefault((t.S, u.S), []).append(it)
        Xi = np.zeros((len(tpairs), len(bth)) + ((Lp + 1,) if matrix else ()))
        tk = ts = tc_ = 0.0
        for Ls, Lfirst, rcap, bwt in passes:
            # rings: exact for the product of S (band 2 lmax) and the harmonics on the whole sphere; on a cap the
            # edge taper widens the band of S, and what the rings do not resolve aliases to L' ~ 2 n - 2 lmax
            extra = 0 if not np.isfinite(rcap) else int(ring_fac * np.pi / (max(cap_taper, 0.1) * rcap))
            th, w = wigner.gl_nodes((2 * lmax + Ls) // 2 + 2 + extra)
            mtop = int(min(Ls, 2 * lmax * np.sin(min(bth[-1], np.pi) / 2) + margin))
            lof, mof = _l_of(Ls, mtop), _m_of(Ls, mtop)
            wgt = np.where(mof == 0, 1.0, 2.0) * (lof >= Lfirst) * (1.0 if matrix else cl[lof])
            wodd = wgt * (1 - 2 * (mof % 2))
            if verbose:
                print(f"N1u pass L' {Lfirst}..{Ls}: {len(plist)} kernel maps, {len(bth)} separations to "
                      f"{np.degrees(bth[-1]):.1f} deg, {len(th)} rings, cap {np.degrees(min(rcap, np.pi)):.0f} deg",
                      flush=True)
            for ib, beta in enumerate(bth):
                if bwt[ib] == 0:
                    continue
                tcap = min(np.pi, beta / 2 + rcap)
                nr = max(1, int(np.searchsorted(th, tcap, side="right")))
                scap = np.sin(min(th[nr - 1], np.pi / 2))
                mb = int(min(2 * lmax, min(2 * lmax * np.sin(beta / 2), 2 * lmax * scap) + margin))  # band of S
                mmax = int(min(Ls, mb, Ls * scap + margin))
                nphi = ducc0.fft.good_size((mb + mmax) // 2 + 2) * 2
                t0 = time.time()
                F = np.empty((len(plist), nr, nphi))
                wr = np.ascontiguousarray(w[:nr] * (2 * np.pi / nphi))
                if np.isfinite(rcap):
                    # taper from the unclipped edge beta/2 + rcap, so that the weights are continuous in beta and rk
                    if cap_taper > 0:
                        wr *= np.sin(0.5 * np.pi * np.clip((beta / 2 + rcap - th[:nr]) / (cap_taper * rcap), 0, 1)) ** 2
                    else:
                        wr *= th[:nr] <= tcap
                lib.s_maps_r(ctypes.c_int(nr), P(th), P(wr), ctypes.c_int(nphi), ctypes.c_double(beta / 2),
                             ctypes.c_int(len(tab)), ctypes.c_long(ngrid), ctypes.c_double(dx), ctypes.c_int(pad),
                             P(tab), P(psc, ip_), P(psy, ip_), P(ofs, ip_), P(comp, ip_), ctypes.c_int(len(plist)),
                             P(pa, ip_), P(pcc, ip_), P(F))
                t1 = time.time()
                geom = dict(theta=th[:nr], nphi=_U(np.full(nr, nphi)), phi0=np.zeros(nr),
                            ringstart=_U(np.arange(nr) * nphi))
                na = len(_slice_m(Ls, mmax))
                wg, wo, lo = wgt[:na], wodd[:na], lof[:na]
                alm = {}
                for q, p in enumerate(plist):
                    a = ducc0.sht.adjoint_synthesis(map=F[q].reshape(1, -1), spin=0, lmax=Ls, mmax=mmax,
                                                    nthreads=config.NTHREADS, **geom)[0]
                    alm[p] = (np.ascontiguousarray(a.real), np.ascontiguousarray(a.imag))
                del F
                t2 = time.time()
                wc, xc = {}, {}

                def weighted(p, k, odd):
                    key = (p, k, odd)
                    if key not in wc:
                        wc[key] = alm[p][k] * (wo if odd else wg)
                    return wc[key]

                def xs(p1, p2, k, odd):
                    """sum over M >= 0 (weights 1, 2; times (-1)^M if odd) of the products of the Re (k=0) or
                    Im (k=1) coefficient arrays of maps p1, p2: a number, or per L' in matrix mode."""
                    key = (min(p1, p2), max(p1, p2), k, odd)
                    if key not in xc:
                        if matrix:
                            v = np.bincount(lo, alm[p1][k] * weighted(p2, k, odd), Ls + 1)
                            xc[key] = np.pad(v, (0, Lp - Ls))
                        else:
                            xc[key] = np.dot(alm[p1][k], weighted(p2, k, odd))
                    return xc[key]

                def jjs(a1, c1, a2, c2):
                    """sum_L' C_L' sum_M (-1)^M S1_{L',-M} S2_{L'M} for S1 = S(a1, c1), S2 = S(a2, c2).  A map
                    obtained from its representative by conjugation or by the swap n <-> n' has the coefficients
                    of its imaginary part negated (each), and for the swap all coefficients times (-1)^M."""
                    p1, (cj1, sw1) = canon(a1, c1)
                    p2, (cj2, sw2) = canon(a2, c2)
                    odd = (sw1 + sw2) % 2
                    return xs(p1, p2, 0, odd) - (-1) ** (cj1 + sw1 + cj2 + sw2) * xs(p1, p2, 1, odd)

                for it, (t, u) in enumerate(tpairs):
                    A, B, C, D = ps.tidx[it]
                    Xi[it, ib] += bwt[ib] * (-1) ** t.S * (jjs(A, C, B, D) + jjs(A, D, B, C))
                tk += t1 - t0
                ts += t2 - t1
                tc_ += time.time() - t2
        if verbose:
            print(f"N1u: kernels {tk:.1f}s, transforms {ts:.1f}s, contractions {tc_:.1f}s", flush=True)
        out = np.zeros((Lmax + 1,) + ((Lp + 1,) if matrix else ()), complex)
        contrib = np.zeros((len(bth), Lmax + 1), complex) if per_beta else None
        for (S1, S2), its in groups.items():
            # terms with the same spins and the same h h* can share one transform
            hh = {}
            for it in its:
                t, u = tpairs[it]
                h = _h(t, Lmax + 1) * np.conj(_h(u, Lmax + 1))
                key = h.tobytes()
                if key in hh:
                    hh[key][1] += Xi[it]
                else:
                    hh[key] = [h, Xi[it].copy()]
            if matrix:
                # the transform is linear in the separation profile: one matrix (Lmax + 1, separations) for all L'
                eye = np.eye(len(bth))
                D = np.array(wigner.wigc_many([(eye[i], S1, S2) for i in range(len(bth))], bth, Lmax)).T
            for h, X in hh.values():
                if matrix:
                    out += (h * 2 * np.pi)[:, None] * (D @ (bw[:, None] * X))
                else:
                    out += h * 2 * np.pi * wigner.wigc(bw * X, bth, S1, S2, Lmax)
                    if per_beta:
                        for ib in np.nonzero(X)[0]:
                            contrib[ib] += h * 2 * np.pi * bw[ib] * X[ib] * wigner.wigc(np.ones(1), bth[ib:ib + 1],
                                                                                    S1, S2, Lmax)
        if matrix:
            return out @ cl, out
        if per_beta:
            return out, bth, contrib
        return out


def _h(t, n):
    """The weight h_L of a term for L < n (zero beyond its length)."""
    h = np.asarray(t.h)[:n]
    return np.pad(h, (0, n - len(h))) if len(h) < n else h


def _slice_m(lmax, mmax):
    """range of the coefficients with m <= mmax in the ducc ordering for (lmax, mmax' >= mmax)."""
    return range((mmax + 1) * (2 * lmax + 2 - mmax) // 2)


class _Pairs:
    pass


def _same_spectra(c1, c2, tol=1e-11):
    """Equal kernel spectra (dicts b -> array), to tol times the largest value of each.  The legs of a joint
    (GMV) filter that are conjugates of each other agree only to ~1e-12 (rounding in the filter inverse); legs
    that differ by more than tol are kept apart, so an estimator that is a small difference of two legs is not
    erased."""
    return c1.keys() == c2.keys() and all(
        np.max(np.abs(c1[b] - c2[b]), initial=0.0) <= tol * np.max(np.abs(c1[b]), initial=0.0) for b in c1)


def _pairs(x, y, Cg):
    """Distinct legs of the estimators x, y (estimators.Estimator; legs with the same spin and kernel spectra, which
    include the filter, are one leg), their kernels, and the leg pairs (a at n, c at n') whose response kernels S
    are needed for N1, reduced by the conjugation and n <-> n' symmetries.  tidx[i] holds the leg indices
    (A, B, C, D) of the term pair tpairs[i]; canon(a, c) gives the representative pair and the (conjugated,
    swapped) flags."""
    legs, cWs = [], []

    def add(leg, est):
        cW = est.cW(leg)
        for i, (m, c) in enumerate(zip(legs, cWs)):
            if m.s == leg.s and _same_spectra(c, cW):
                return i
        legs.append(leg)
        cWs.append(cW)
        return len(legs) - 1

    ix = [(add(t.A, x), add(t.B, x)) for t in x.terms]
    iy = ix if y is x else [(add(u.A, y), add(u.B, y)) for u in y.terms]
    tpairs = [(t, u) for t in x.terms for u in y.terms]
    tidx = [a + c for a in ix for c in iy]

    def conj_of(i):
        s, c = conj_leg(legs[i].s, cWs[i])
        return next((j for j in range(len(legs)) if legs[j].s == s and _same_spectra(c, cWs[j])), None)
    cj = [conj_of(i) for i in range(len(legs))]

    def canon(a, c):
        """Representative pair and (conjugated, swapped) flags.  S(c, a)(theta, phi) = conj S(a, c)(theta, phi + pi)
        (rotation by pi about the pole) holds for any two legs."""
        opts = [((a, c), (0, 0)), ((c, a), (0, 1))]
        if cj[a] is not None and cj[c] is not None:
            opts += [((cj[a], cj[c]), (1, 0)), ((cj[c], cj[a]), (1, 1))]
        return min(opts)

    need = {}
    for A, B, C, D in tidx:
        for a, c in ((A, C), (B, D), (A, D), (B, C)):
            need.setdefault(canon(a, c)[0], len(need))
    ps = _Pairs()
    ps.legs, ps.cWs, ps.canon, ps.tpairs, ps.tidx = legs, cWs, canon, tpairs, tidx
    ps.K = [LegS(l.s, c, Cg) for l, c in zip(legs, cWs)]
    ps.plist = sorted(need, key=need.get)
    return ps


def _l_of(lmax, mmax):
    return np.concatenate([np.arange(m, lmax + 1) for m in range(mmax + 1)])


def _m_of(lmax, mmax):
    return np.concatenate([np.full(lmax + 1 - m, m) for m in range(mmax + 1)])
