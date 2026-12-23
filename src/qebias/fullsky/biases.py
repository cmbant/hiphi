"""
Full-sky response, N0 and N1 of quadratic estimators by the two-centre real-space method (see the package README).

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
from ..estimators import COMPS, MODULATIONS, _check_field, _cov_blocks, _is_source, _output_lmax, _source_profile, conj_leg, cov_to_spin, lens_lmax
from ._clib import check_alloc, lib as _clib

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
    component b; derivatives act on the sky point y.  W^b(n, y) = K^{s b}[w], eta^b = K^{s b}[e], e = w Cresp.
    shift: flat-sky kernels, whose raising and lowering factors are the wavenumber l + shift."""

    def __init__(self, s, cW, Cg_spin, shift=None):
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
            if shift is None:
                up = np.sqrt(np.maximum((l - c) * (l + c + 1), 0))
                dn = np.sqrt(np.maximum((l + c) * (l - c + 1), 0))
            else:
                up = dn = l + shift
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


def _spin_blocks(blocks, lmax, post=lambda a: a):
    """post(cov_to_spin) of the blocks [i][j] of _cov_blocks (made once for blocks that are the same array)."""
    done = {}
    for row in blocks:
        for C in row:
            if id(C) not in done:
                done[id(C)] = post(cov_to_spin(np.asarray(C)[:lmax + 1]))
    return [[done[id(C)] for C in row] for row in blocks]


class FullSkyBiases:
    """Response, N0 and N1 for a pair of estimators x, y (estimators.Estimator) on the full sky.

    Ctot, Cresp: (lmax + 1, 3, 3) TEB matrices of the observed spectra and of the (gradient) response spectra (Ctot of
    shape (nx, ny, lmax + 1, 3, 3), the covariances <X_i Y_j^dagger> of the data maps i of x and j of y, for estimators
    of several maps, or of different maps);
    Cperp: optional TEB matrix of the perpendicular gradient spectra (spectra.matrices), which enter the lens response
    with Cresp (in the response and N1; N0 does not depend on them).  Clen: TEB matrix of the lensed spectra, for the
    (linear) responses to the modulation fields (estimators.MODULATIONS); N1 is always the lensing N1."""

    def __init__(self, x, y, Ctot, Cresp, Lmax=None, Cperp=None, Clen=None):
        self.x, self.y = x, y
        if x.lmax != y.lmax:
            raise ValueError("the two estimators must have the same lmax (pad the filter with zeros)")
        self.lmax = x.lmax
        self.Lmax = _output_lmax(self.lmax, x, y) if Lmax is None else Lmax
        Ctot = _cov_blocks(Ctot, x, y)
        for name, arr in (("Ctot", Ctot[0][0]), ("Cresp", Cresp), ("Cperp", Cperp), ("Clen", Clen)):
            if arr is not None and len(arr) < self.lmax + 1:
                raise ValueError(f"{name} ends at {len(arr) - 1} < lmax = {self.lmax}")
        self.Clen = None if Clen is None else cov_to_spin(np.asarray(Clen)[:self.lmax + 1])
        self._Cresp_teb = np.asarray(Cresp)[:self.lmax + 1]
        self._Cperp_teb = None if Cperp is None or not np.any(Cperp) else np.asarray(Cperp)[:self.lmax + 1]
        self.Ct = _spin_blocks(Ctot, self.lmax)
        self.Cg = cov_to_spin(np.asarray(Cresp)[:self.lmax + 1])
        if Cperp is not None and np.any(Cperp):
            # the lowering and raising kernels see C_par +/- i C_perp (spin basis); the sign is fixed by the flat-sky
            # limit (tests/test_perp.py), whose convention is checked against lensed maps
            ip = 1j * cov_to_spin(np.asarray(Cperp)[:self.lmax + 1])
            self.Cg = (self.Cg + ip, self.Cg - ip)

    # ---- one-dimensional quantities ------------------------------------------------------
    def _beta_nodes(self, n=None):
        return wigner.gl_nodes(n or (3 * self.lmax + self.Lmax) // 2 + 2)

    def response(self, est=None, curl=None, field=None):
        """R_L with <xbar_LM> = R_L x_LM for the field x: curl=True the curl potential, curl=False phi, otherwise
        `field` (estimators.FIELDS), by default est.field (phi for a general estimator).  Lensing: non-perturbative (Cresp and Cperp); with curl the response to the curl
        potential Omega_LM (deflection grad phi + curl Omega: eth phi -> eth (phi + i Omega), ethbar phi -> ethbar (phi
        - i Omega)).  Modulations delta _sX = m_s x _sX: linear, with the lensed spectra Clen.  src: response to the
        point-source power S, delta <T(n) T(n')> = S(n) delta(n, n') (or a source of the shape of an estimators.Profile).  A response to another field than the
        estimator's own (e.g. of a lensing estimator to sources) is the cross-response used for bias hardening."""
        est = est or self.x
        if est.lmax != self.lmax:
            raise ValueError(f"estimator lmax = {est.lmax} does not match FullSkyBiases lmax = {self.lmax}")
        if curl is not None:
            if field is not None and field != ("curl" if curl else "lens"):
                raise ValueError(f"curl={curl} with field={field!r}")
            field = "curl" if curl else "lens"
        field = field or getattr(est, "field", None) or "lens"
        _check_field(field)
        if field not in ("lens", "curl"):
            return self._response_linear(est, field)
        curl = field == "curl"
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
        if self.Lmax >= 1:
            # L = 1 by the exact harmonic sum: the quadrature leaves roundoff of ~1e-7 of the L = 2 response there,
            # which matters where the dipole response is small or zero (lensing TB; curl T, E-E, B-B, for which a
            # curl dipole is a rigid rotation; for polarization a curl dipole also rotates the polarization)
            # That roundoff is made at separations far below 1 / L, where d^L_{SS'} -> delta_{SS'}: it is proportional
            # to L (L + 1), 2e-3 of the response at L = 2 for l = 300-4500, and is removed with its value at L = 1.
            R1 = self._response_L1(est, curl)
            if all(abs(t.S) == 1 for t in est.terms):
                h = np.array([_h(t, self.Lmax + 1) for t in est.terms])
                on = np.any(h != 0, axis=0)                  # (h_L may be cut to a range of L)
                if on[1] and np.allclose((h * aL[1])[:, on], (h[:, 1:2] * aL)[:, on], rtol=1e-12, atol=0):
                    R += np.where(on, (R1 - R[1]) * (aL / aL[1]) ** 2, 0)
            R[1] = R1
        R[getattr(est, "sky_top", 2 * est.lmax) + 1:] = 0
        return R

    def _response_L1(self, est, curl):
        """Lensing (or curl) response at L = 1 by the direct harmonic Wigner-3j sum over l1 and l2 = l1 - 1, l1,
        l1 + 1 (the harmonic form of the real-space integral, checked against dense and 3j references in the tests)."""
        lmax = self.lmax
        l = np.arange(lmax + 1)
        Cg, Cp = self._Cresp_teb, self._Cperp_teb
        aL = np.sqrt(2.0) / 2
        up = lambda ll, s: np.sqrt(np.maximum((ll - s) * (ll + s + 1.0), 0.0))  # noqa: E731
        dn = lambda ll, s: -np.sqrt(np.maximum((ll + s) * (ll - s + 1.0), 0.0))  # noqa: E731
        R, R_abs = 0.0j, 0.0
        for t in est.terms:
            h1 = _h(t, 2)[1]
            if h1 == 0:
                continue
            sA, S = t.A.s, t.S
            if abs(S) > 1:         # the 3j symbol (1 l1 l2; S, -sA, -sB) needs |S| <= 1
                continue
            cWA, cWB = est.cW(t.A), est.cW(t.B)
            for d in (-1, 0, 1):
                l1 = l[max(0, -d):lmax + 1 - max(0, d)]
                l2 = l1 + d
                gs = (-1.0) ** S * _w3j_1(S, -sA, d, lmax)[l1]
                if not np.any(gs):
                    continue
                par = (-1.0) ** (1 + l1 + l2)
                val = np.zeros(len(l1), complex)
                for a, wa in cWA.items():
                    for b, wb in cWB.items():
                        wab = np.asarray(wa)[l1] * np.asarray(wb)[l2]
                        if not np.any(wab):
                            continue
                        cm1, cp1 = _c_mp(a, b, Cg, Cp, l2)
                        mm1 = aL * _w3j_1(-1, a, d, lmax)[l1] * dn(l2, a)
                        mp1 = aL * _w3j_1(1, a, d, lmax)[l1] * up(l2, a)
                        d1 = 1j * (mm1 * cm1 + mp1 * cp1) if curl else mm1 * cm1 - mp1 * cp1
                        cm2, cp2 = _c_mp(b, a, Cg, Cp, l1)
                        mm2 = aL * _w3j_1(-1, b, -d, lmax)[l2] * dn(l1, b)
                        mp2 = aL * _w3j_1(1, b, -d, lmax)[l2] * up(l1, b)
                        d2 = 1j * (mm2 * cm2 + mp2 * cp2) if curl else mm2 * cm2 - mp2 * cp2
                        val += wab * (par * d1 + d2)
                c = h1 * (2 * l1 + 1) * (2 * l2 + 1) / (4 * np.pi) * gs * val
                R += np.sum(c)
                R_abs += np.sum(np.abs(c))
        # a response that vanishes by symmetry (curl T, E-E, B-B) leaves roundoff, which must not be normalized by
        return 0.0j if abs(R) <= 1e-13 * R_abs else R

    def _mod_maps(self, s, cW, th):
        """dict c -> (W, eta) kernel profiles of a leg (spin s, kernel spectra cW) on the sky component c: W its kernel,
        eta = <leg conj(_cX)> with the lensed spectra."""
        out = {}
        for ic, c in enumerate(COMPS):
            e = sum((v * self.Clen[:, COMPS.index(b), ic] for b, v in cW.items()), np.zeros(self.lmax + 1, complex))
            w = cW.get(c)
            if w is None and not np.any(e != 0):
                continue
            w = np.zeros(self.lmax + 1) if w is None else w
            out[c] = (wigner.wig(w, th, s, c), wigner.wig(e, th, s, c))
        return out

    def _response_linear(self, est, field):
        src = _is_source(field)
        u = _source_profile(field, self.lmax) if src else None
        if not src and self.Clen is None:
            raise ValueError(f"the response to {field} needs the lensed spectra: FullSkyBiases(..., Clen=...)")
        th, w = self._beta_nodes()
        R = np.zeros(self.Lmax + 1, complex)
        # Exact harmonic evaluation for S = 0 terms at L = 0, 1 (avoids quadrature roundoff leaving nonzero
        # ~1e-12 values at parity-forbidden L = 0, 1 such as amp/tau EB, TB and rot TE, EE, BB).
        r0_l = np.zeros(self.lmax + 1, complex)
        r0_abs = 0.0
        r1_d = np.zeros(self.lmax + 1, complex)
        r1_o = np.zeros(self.lmax, complex)
        r1_abs = 0.0
        has_s0 = False
        for t in est.terms:
            cA = est.cW(t.A)
            sC, cC = conj_leg(t.B.s, est.cW(t.B))
            if src:
                if 0 not in cA or 0 not in cC:
                    continue
                cA, cC = {0: cA[0] * u}, {0: cC[0] * u}
                K = wigner.wig(cA[0], th, t.A.s, 0) * np.conj(wigner.wig(cC[0], th, sC, 0))
            else:
                m = MODULATIONS[field]
                kA, kC = self._mod_maps(t.A.s, cA, th), self._mod_maps(sC, cC, th)
                K = np.zeros(th.shape, complex)
                for c in kA.keys() & kC.keys():
                    (WA, eA), (WC, eC) = kA[c], kC[c]
                    K = K + m[c] * WA * np.conj(eC) + np.conj(m[c]) * np.conj(WC) * eA
            ht = _h(t, self.Lmax + 1)
            contrib = ht * 2 * np.pi * wigner.wigc(w * K, th, t.S, 0, self.Lmax)
            if t.S == 0 and t.A.s == sC:
                has_s0 = True
                contrib[:min(2, self.Lmax + 1)] = 0.0
                h0 = ht[0]
                h1 = ht[1] if self.Lmax >= 1 else 0.0
                s = t.A.s
                lmax = self.lmax
                if h0 != 0 or h1 != 0:
                    def _acc(a, b, c, coef):
                        nonlocal r0_abs, r1_abs
                        lm = max(abs(s), abs(c))
                        if lm > lmax:
                            return
                        if h0 != 0:
                            idx = np.arange(lm, lmax + 1)
                            v0 = (h0 * coef) * (2 * idx + 1) / (4 * np.pi) * a[idx] * np.conj(b[idx])
                            r0_l[idx] += v0
                            r0_abs += float(np.sum(np.abs(v0)))
                        if h1 != 0:
                            i1 = np.arange(max(1, lm), lmax + 1)
                            if len(i1):
                                v1d = ((h1 * coef) * (2 * i1 + 1) / (4 * np.pi)
                                       * (s * c) / (i1 * (i1 + 1.0)) * a[i1] * np.conj(b[i1]))
                                r1_d[i1] += v1d
                                r1_abs += float(np.sum(np.abs(v1d)))
                            i2 = np.arange(lm, lmax)
                            if len(i2):
                                lp = i2 + 1.0
                                fac = np.sqrt((lp * lp - s * s) * (lp * lp - c * c)) / (4 * np.pi * lp)
                                v1o = (h1 * coef) * fac * (a[i2] * np.conj(b[i2 + 1]) + a[i2 + 1] * np.conj(b[i2]))
                                r1_o[i2] += v1o
                                r1_abs += float(np.sum(np.abs(v1o)))
                    if src:
                        if 0 in cA and 0 in cC:
                            _acc(cA[0], cC[0], 0, 1.0)
                    else:
                        mv = MODULATIONS[field]
                        for ic, c in enumerate(COMPS):
                            eA = sum((v * self.Clen[:, COMPS.index(b), ic] for b, v in cA.items()),
                                     np.zeros(lmax + 1, complex))
                            eC = sum((v * self.Clen[:, COMPS.index(b), ic] for b, v in cC.items()),
                                     np.zeros(lmax + 1, complex))
                            wA = cA.get(c, np.zeros(lmax + 1))
                            wC = cC.get(c, np.zeros(lmax + 1))
                            _acc(wA, eC, c, mv[c])
                            _acc(eA, wC, c, np.conj(mv[c]))
            R += contrib
        if has_s0:
            v0_tot = np.sum(r0_l)
            R[0] += 0.0 if abs(v0_tot) <= 1e-13 * r0_abs else v0_tot
            if self.Lmax >= 1:
                v1_tot = np.sum(r1_d) + np.sum(r1_o)
                R[1] += 0.0 if abs(v1_tot) <= 1e-13 * r1_abs else v1_tot
        R[getattr(est, "sky_top", 2 * est.lmax) + 1:] = 0
        return R

    def _xi_spec(self, estA, A, estC, C):
        cA, cC, Ct = estA.cW(A), estC.cW(C), self.Ct[A.data][C.data]
        return sum((va * Ct[:, COMPS.index(b), COMPS.index(c)] * np.conj(vc)
                   for b, va in cA.items() for c, vc in cC.items()), np.zeros(self.lmax + 1, complex))

    def _xi(self, estA, A, estC, C, th):
        return wigner.wig(self._xi_spec(estA, A, estC, C), th, A.s, C.s)

    def _n0_L1(self, t, u):
        """The integral over cos(beta) of N0u at L = 1 for the terms t of x and u of y, by the exact sum over l1 and
        l2 = l1 - 1, l1, l1 + 1: int d^l1_{s1 s1'} d^l2_{s2 s2'} d^L_{S S'} is a product of two 3j symbols."""
        lmax, out = self.lmax, 0.0j
        l = np.arange(lmax + 1)
        for C, D in ((u.A, u.B), (u.B, u.A)):
            a, b = self._xi_spec(self.x, t.A, self.y, C), self._xi_spec(self.x, t.B, self.y, D)
            for d in (-1, 0, 1):
                l1 = l[max(0, -d):lmax + 1 - max(0, d)]
                w3 = _w3j_1(-t.S, t.A.s, d, lmax)[l1] * _w3j_1(-u.S, C.s, d, lmax)[l1]
                out += np.sum((2 * l1 + 1) * (2 * (l1 + d) + 1) * w3 * a[l1] * b[l1 + d])
        return 2 * (-1.0) ** (t.S - u.S) * out / (4 * np.pi) ** 2

    def N0u(self):
        """Unnormalized Gaussian power <xbar_LM conj(ybar_LM)>.

        Each distinct correlation function is transformed once, and the products for the pairs of terms (t, u) with the same spins
        and the same h_t conj(h_u), up to a sign and with d^L_{-S -S'} = (-1)^(S - S') d^L_{S S'}, are added before the transform
        to L.  For an auto spectrum the pairs (t, u) and (u, t) give complex conjugates."""
        th, w = self._beta_nodes()
        x, y, n = self.x, self.y, self.Lmax + 1
        same = x is y
        hx = [_h(t, n) for t in x.terms]
        hy = hx if same else [_h(u, n) for u in y.terms]
        jobs, index, groups = [], {}, {}

        def xi(A, C):
            """The number in jobs of the correlation function of the legs A and C"""
            spec = self._xi_spec(x, A, y, C)
            key = (A.s, C.s, spec.tobytes())
            if key not in index:
                index[key] = len(jobs)
                jobs.append((spec if np.any(spec.imag) else spec.real, A.s, C.s))
            return index[key]
        for i, t in enumerate(x.terms):
            for j in range(i if same else 0, len(y.terms)):
                u = y.terms[j]
                hh = hx[i] * np.conj(hy[j])
                nz = np.flatnonzero(hh)
                if not len(nz):
                    continue
                S1, S2, sign = t.S, u.S, 1.0
                if S1 < 0 or (S1 == 0 and S2 < 0):
                    S1, S2, sign = -S1, -S2, (-1.0) ** (S1 - S2)
                first = hh[nz[0]]
                if first.real < 0 or (first.real == 0 and first.imag < 0):
                    hh, sign = -hh, -sign
                g = groups.setdefault((S1, S2, same and j > i, (hh + 0.0).tobytes()), [hh, []])       # (+ 0.0: no -0.0)
                g[1].append((sign, t, u, xi(t.A, u.A), xi(t.B, u.B), xi(t.A, u.B), xi(t.B, u.A)))
        cf = wigner.wig_many(jobs, th)
        keys = list(groups)
        sums = wigner.wigc_many([(w * sum(s * (cf[a] * cf[b] + cf[c] * cf[d]) for s, _, _, a, b, c, d in groups[k][1]), k[0], k[1])
                                 for k in keys], th, self.Lmax)
        out = np.zeros(n, complex)
        for k, I in zip(keys, sums):
            (S1, S2, twice, _), (hh, pairs) = k, groups[k]
            I = I.astype(complex)
            if S1 == S2 == 1 and n > 1:
                I[1:] += sum(s * self._n0_L1(t, u) for s, t, u, *_ in pairs) - I[1]    # roundoff at small separations, as in `response`
            I = hh * 2 * np.pi * I
            out += 2 * I.real if twice else I
        out[min(getattr(e, "sky_top", 2 * e.lmax) for e in (x, y)) + 1:] = 0
        return out

    # ---- N1 ------------------------------------------------------------------------------
    def N1u_exact(self, clpp, Lpmax=None, nbeta=None, matrix=False):
        """Unnormalized N1, no truncation: full-sphere transforms for every Gauss-Legendre separation.
        Cost O(lmax^4): for validation at low lmax only."""
        lmax, Lmax = self.lmax, self.Lmax
        Lp = lens_lmax(clpp, Lpmax, lmax)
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
        Lp = lens_lmax(clpp, Lpmax, lmax)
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
        cost; None (default) checks it, for estimators built by estimators.quadratic, at every M of the first two
        non-vanishing rows L >= 2 and uses it if it holds (it does for
        lensing x lensing and curl x curl estimators, T, polarization and GMV, auto and cross; not for lensing x curl or general estimators)."""
        lmax = self.lmax
        Lp = lens_lmax(clpp, Lpmax, lmax)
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
                raw = [(c, i, sy, sp)
                       for c, w, ep, em in LegKernels(leg.s, est.cW(leg), self.Cg).items
                       for i, (sy, sp) in enumerate(((c, w), (c - 1, ep), (c + 1, em))) if np.any(sp != 0)]
                profs = wigner.wig_many([(sp, leg.s, sy) for _, _, sy, sp in raw], th) if raw else []
                by_c = {}
                for (c, i, sy, sp), pr in zip(raw, profs):
                    by_c.setdefault(c, []).append((i, sy, sp, pr))
                kern[key] = list(by_c.items())
            return kern[key]

        sig = lambda c, i: c + (0, -1, 1)[i]  # noqa: E731
        jpairs = {"+": ((0, 2), (1, 0)), "-": ((0, 1), (2, 0))}         # J_+ = W conj(C_2) + conj(W_C) A_1, ...
        # D_ab(gamma) = sign * sum_L' C_L' L'(L'+1) (2L'+1)/(4 pi) d^L'_{s1 s2}(gamma)
        dspin = {("+", "+"): (-1, 1, -1), ("+", "-"): (-1, -1, 1), ("-", "+"): (1, 1, 1), ("-", "-"): (1, -1, -1)}
        dspin_items = list(dspin.items())
        flip = {(a, b): ("-+"[a == "-"], "-+"[b == "-"]) for a, b in dspin}
        lp = np.arange(Lp + 1.0)
        rows = np.zeros((Lmax_low + 1, Lp + 1), complex)
        if msym is None and not all(getattr(e, "standard", False) or getattr(e, "real_field", False) for e in (x, y)):
            msym = False    # general h_L: a symmetry seen in two rows need not hold in the others
        n_ok = 0
        auto = y is x

        # Static topology across all L and M: leg orders, kernel keys, contractions, and G-transform templates
        ox_base = [(t, A, B, t.S) for t in x.terms for A, B in ((t.A, t.B), (t.B, t.A))]
        # for an auto spectrum both leg orders on the y side too (twice the sum, halved below): the y
        # coefficients are then those of x, and their transforms the conjugates of the x ones
        oy_base = ox_base if auto else [(u, u.A, u.B, u.S) for u in y.terms]

        def keys_of(est, orders):
            return {(c, i, c2, j) for _, X1, X2, _ in orders for c, l1 in K(est, X1) for i, *_ in l1
                    for c2, l2 in K(est, X2) for j, *_ in l2}

        def plan_base(est, orders, need):
            """Static G-transform specs and per-key term lists: (gk -> (F1, s1, -X2.s, S)), (key -> [(gk, term, sp2)])."""
            gj, terms = {}, {}
            for t, X1, X2, S in orders:
                for c, l1 in K(est, X1):
                    for i, s1, _, F1 in l1:
                        gk = (id(X1), c, i, X2.s, S)
                        for c2, l2 in K(est, X2):
                            for j, s2, sp2, _ in l2:
                                key = (c, i, c2, j)
                                if key in need:
                                    gj.setdefault(gk, (wth * F1, s1, -X2.s, S))
                                    terms.setdefault(key, []).append((gk, t, sp2))
            return gj, terms

        kx_set = keys_of(x, ox_base)
        ky_set = kx_set if auto else keys_of(y, oy_base)
        links = [((c, i, c2, j), (c, i1, c2, j1), (a, b)) for (c, i, c2, j) in kx_set
                 for a, pa in jpairs.items() for i0, i1 in pa if i0 == i
                 for b, pb in jpairs.items() for j0, j1 in pb if j0 == j and (c, i1, c2, j1) in ky_set]
        if not links:
            return (rows @ cl, rows) if matrix else rows @ cl
        if auto:
            gall, tx_base = plan_base(x, ox_base, {l[0] for l in links} | {l[1] for l in links})
            ty_base = {}
        else:
            gx, tx_base = plan_base(x, ox_base, {l[0] for l in links})
            gy, ty_base = plan_base(y, oy_base, {l[1] for l in links})
            gall = {**gx, **{("y",) + k: v for k, v in gy.items()}}
        Ss = sorted({v[3] for v in gall.values()})
        g_list = list(gall.items())
        tx_keys = list(tx_base.keys())
        ty_keys = list(ty_base.keys())
        # Precompute (sig1, -sig2) for each key in tx_keys / ty_keys
        tx_sigs = [(sig(k[0], k[1]), -sig(k[2], k[3])) for k in tx_keys]
        ty_sigs = [(sig(k[0], k[1]), -sig(k[2], k[3])) for k in ty_keys]

        for L in range(max(Lmin, 0), Lmax_low + 1):
            hx = {id(t): _h(t, L + 1)[L] for t in x.terms}
            hy = hx if auto else {id(u): _h(u, L + 1)[L] for u in y.terms}
            if not any(v != 0 for v in hx.values()) or not any(v != 0 for v in hy.values()):
                continue
            dL = np.zeros(L + 1)
            dL[L] = 4 * np.pi / (2 * L + 1)
            pref = 2 * np.pi * np.sqrt((2 * L + 1) / (4 * np.pi))
            tx_L = {k: [(g, (pref * hx[id(t)]) * sp2) for g, t, sp2 in tx_base[k] if hx[id(t)] != 0]
                    for k in tx_keys}
            ty_L = {k: [(("y",) + g, (pref * hy[id(t)]) * sp2) for g, t, sp2 in ty_base[k] if hy[id(t)] != 0]
                    for k in ty_keys}
            Ms = list(range(0, L + 1)) if msym else list(range(-L, L + 1))

            # Batch all M of this L into multi-m Wigner transforms
            dm_jobs = [(dL, M, -S) for M in Ms for S in Ss]
            dm_res = wigner.wig_many(dm_jobs, th)
            dms = {}
            idx_dm = 0
            for M in Ms:
                for S in Ss:
                    dms[(M, S)] = dm_res[idx_dm]
                    idx_dm += 1

            g_jobs = [(wF1 * dms[(M, S)], M + s1, neg_s2)
                      for M in Ms for _, (wF1, s1, neg_s2, S) in g_list]
            g_res = wigner.wigc_many(g_jobs, th, lmax)
            ng = len(g_list)
            g_idx = {k: i for i, (k, _) in enumerate(g_list)}

            p_jobs = []
            for iM, M in enumerate(Ms):
                base = iM * ng
                for k, (s1k, ns2k) in zip(tx_keys, tx_sigs):
                    items = tx_L[k]
                    if not items:
                        v = np.zeros(lmax + 1)
                    else:
                        g0, f0 = items[0]
                        v = f0 * g_res[base + g_idx[g0]]
                        for g1, f1 in items[1:]:
                            v = v + f1 * g_res[base + g_idx[g1]]
                    p_jobs.append((v, M + s1k, ns2k))
                for k, (s1k, ns2k) in zip(ty_keys, ty_sigs):
                    items = ty_L[k]
                    if not items:
                        v = np.zeros(lmax + 1)
                    else:
                        g0, f0 = items[0]
                        v = f0 * g_res[base + g_idx[g0]]
                        for g1, f1 in items[1:]:
                            v = v + f1 * g_res[base + g_idx[g1]]
                    p_jobs.append((v, M + s1k, ns2k))
            p_res = wigner.wig_many(p_jobs, gam)
            nxk, nyk = len(tx_keys), len(ty_keys)
            nmk = nxk + nyk

            # For the estimators met in practice (lensing x lensing and curl x curl, T/pol./GMV, auto and cross)
            # the contribution of -M is that of M with a, b -> -a, -b (the conjugation that flips all spins);
            # not for lensing x curl or general estimators.  With msym=None it is checked at every M of each
            # non-vanishing row (L = 1 can only reject it) and used once two rows L >= 2 have passed.
            Q = {ab: np.zeros(len(gam), complex) for ab in dspin}
            if msym is None:
                qs = {}
                for iM, M in enumerate(Ms):
                    off = iM * nmk
                    px = dict(zip(tx_keys, p_res[off:off + nxk]))
                    py = ({k: np.conj(r) for k, r in px.items()} if auto
                          else {k: np.conj(r) for k, r in zip(ty_keys, p_res[off + nxk:off + nmk])})
                    qm = {ab: np.zeros(len(gam), complex) for ab in dspin}
                    for k1, k2, ab in links:
                        qm[ab] += px[k1] * py[k2]
                    if auto:
                        for ab in dspin:
                            qm[ab] *= 0.5
                    qs[M] = qm
                sc = max(np.abs(v).max() for q in qs.values() for v in q.values())
                ok = all(np.abs(qs[-M][ab] - qs[M][flip[ab]]).max() < 1e-6 * sc   # round-off ~1e-9; else O(1)
                         for M in range(1, L + 1) for ab in dspin)
                for qm in qs.values():
                    for ab in dspin:
                        Q[ab] += qm[ab]
                if sc > 0:                     # a row that vanishes (e.g. h_L = 0) decides nothing
                    if not ok:
                        msym = False
                    elif L >= 2:
                        n_ok += 1
                        msym = True if n_ok == 2 else None
            else:
                for iM, M in enumerate(Ms):
                    off = iM * nmk
                    px = dict(zip(tx_keys, p_res[off:off + nxk]))
                    py = ({k: np.conj(r) for k, r in px.items()} if auto
                          else {k: np.conj(r) for k, r in zip(ty_keys, p_res[off + nxk:off + nmk])})
                    fac_m = 0.5 if auto else 1.0
                    if msym and M > 0:
                        for k1, k2, ab in links:
                            pr = fac_m * (px[k1] * py[k2])
                            Q[ab] += pr
                            Q[flip[ab]] += pr
                    else:
                        for k1, k2, ab in links:
                            Q[ab] += fac_m * (px[k1] * py[k2])

            w_res = wigner.wigc_many([(wg * Q[ab], s1, s2) for ab, (s1, s2, _) in dspin_items], gam, Lp)
            pref_lp = 0.25 * lp * (lp + 1) * (2 * lp + 1) * 2 * np.pi / (2 * L + 1)
            for (_, (_, _, sgn)), wv in zip(dspin_items, w_res):
                rows[L] += sgn * pref_lp * wv
        rows[:, 0] = 0.0
        rows[min(getattr(e, "sky_top", 2 * e.lmax) for e in (x, y)) + 1:] = 0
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
        Lp = lens_lmax(clpp, Lpmax, lmax)
        if matrix and per_beta:
            raise ValueError("per_beta cannot be combined with matrix=True")
        if beta_max <= 0:
            raise ValueError(f"beta_max must be positive, not {beta_max}")
        if beta_hi is not None and beta_hi <= 0:
            raise ValueError(f"beta_hi must be positive, not {beta_hi}")
        if Lsplit is not None and Lsplit < 0:
            raise ValueError(f"Lsplit must be non-negative, not {Lsplit}")
        if rk is not None and rk <= 0:
            raise ValueError(f"rk must be positive (or None), not {rk}")
        x, y = self.x, self.y
        cl = np.asarray(clpp, dtype=float)[:Lp + 1]
        ps = _pairs(x, y, self.Cg)
        K, canon, plist, tpairs = ps.K, ps.canon, ps.plist, ps.tpairs
        dx = np.pi / (os_ * max(lmax, 1))
        pad = 4
        ngrid = int(np.pi / dx) + 2 * pad + 2
        # tables on a uniform grid that runs a few points beyond 0 and pi, continued analytically:
        # d^l_{s s'}(-x) = (-1)^(s - s') d^l_{s s'}(x),  d^l_{s s'}(2 pi - x) = (-1)^(s + s') d^l_{s s'}(x)
        xg = np.abs((np.arange(ngrid) - pad) * dx)
        neg = (np.arange(ngrid) - pad) < 0
        over = xg > np.pi
        xg[over] = 2 * np.pi - xg[over]
        tab_jobs, psc, psy, ofs, comp = [], [], [], [], []
        for k in K:
            ofs.append(len(tab_jobs))
            c3 = [-1, -1, -1]
            for j, (c, lst) in enumerate(k.items):
                c3[COMPS.index(c)] = j
                for sy, spec in lst:
                    if np.iscomplexobj(spec):
                        if np.abs(np.imag(spec)).max() > 1e-12 * np.abs(spec).max():
                            raise ValueError("N1u requires real kernel spectra")
                        spec = np.real(spec)
                    tab_jobs.append((spec, k.s, sy))
                    psc.append(k.s)
                    psy.append(sy)
            comp.append(c3)
        if not tab_jobs or not plist:                  # no kernels (e.g. a zero filter): N1 vanishes
            out = np.zeros((Lmax + 1, Lp + 1), complex) if matrix else np.zeros(Lmax + 1, complex)
            if matrix:
                return out @ cl, out
            if per_beta:
                return out, np.zeros(0), np.zeros((0, Lmax + 1), complex)
            return out
        tabs = wigner.wig_many(tab_jobs, xg)
        for T, s_c, s_y in zip(tabs, psc, psy):
            T[neg] *= (-1) ** (s_c - s_y)
            T[over] *= (-1) ** (s_c + s_y)
        tab = np.ascontiguousarray(np.asarray(tabs).T)          # (ngrid, nprof), see s_maps_r
        iarr = lambda a: np.ascontiguousarray(a, dtype=np.int32)  # noqa: E731
        psc, psy, ofs, comp = iarr(psc), iarr(psy), iarr(ofs), iarr(comp)
        if np.abs(psc).max() > 4 or np.abs(psy).max() > 6:
            raise ValueError("N1u supports leg spins |s| <= 4 (smaps.c)")
        pa, pcc = iarr([p[0] for p in plist]), iarr([p[1] for p in plist])
        # ---- separations and passes -----------------------------------------------------------
        # Gauss-Legendre separations: exact for the band 2 lmax of Xi times d^L, plus room for the band
        # ~ pi / (taper beta) added by the separation taper (otherwise it aliases into L near Lmax)
        two = Lsplit is not None and Lsplit < Lp
        b_hi = beta_max if beta_hi is None else beta_hi
        windows = [beta_max] + ([b_hi] if two else [])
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
                      (Lp, Lsplit + 1, np.inf if rk is None else rk, tapered(b_hi))]
        if any(not np.any(p[3] > 0) for p in passes):
            raise ValueError("a pass has no separations with nonzero weight (beta_max or beta_hi too small)")
        lib = _clib()
        dp, ip_ = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        P = lambda a, t=dp: a.ctypes.data_as(t)  # noqa: E731
        groups = {}
        for it, (t, u) in enumerate(tpairs):
            groups.setdefault((t.S, u.S), []).append(it)
        # Precompute canonical pair indices and signs for every term pair once outside the beta loop
        pidx = {p: i for i, p in enumerate(plist)}
        t_terms = []
        unique_pairs = []
        upair_idx = {}
        for it, (t, _) in enumerate(tpairs):
            A, B, C, D = ps.tidx[it]
            ent = []
            for (a1, c1), (a2, c2) in (((A, C), (B, D)), ((A, D), (B, C))):
                p1, (cj1, sw1) = canon(a1, c1)
                p2, (cj2, sw2) = canon(a2, c2)
                i1, i2 = pidx[p1], pidx[p2]
                if i1 > i2:
                    i1, i2 = i2, i1
                odd = (sw1 + sw2) % 2
                s1 = 1 if (cj1 + sw1 + cj2 + sw2) % 2 == 0 else -1
                pk = (i1, i2, odd, s1)
                if pk not in upair_idx:
                    upair_idx[pk] = len(unique_pairs)
                    unique_pairs.append(pk)
                ent.append(upair_idx[pk])
            t_terms.append((it, (-1.0) ** t.S, ent[0], ent[1]))
        npair = len(plist)
        ui1, ui2, uodd, usig = (iarr([p[k] for p in unique_pairs]) for k in range(4))
        ut1, ut2 = (np.array([t[k] for t in t_terms]) for k in (2, 3))
        tsign = np.array([t[1] for t in t_terms])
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
            wgt[(lof == 0) | (lof > 2 * lmax)] = 0      # no lens monopole; nothing beyond the band
            wodd = wgt * (1 - 2 * (mof % 2))
            if verbose:
                print(f"N1u pass L' {Lfirst}..{Ls}: {npair} kernel maps, {len(bth)} separations to "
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
                F = np.empty((npair, nr, nphi))
                wr = np.ascontiguousarray(w[:nr] * (2 * np.pi / nphi))
                if np.isfinite(rcap):
                    # taper from the unclipped edge beta/2 + rcap, so that the weights are continuous in beta and rk
                    if cap_taper > 0:
                        wr *= np.sin(0.5 * np.pi * np.clip((beta / 2 + rcap - th[:nr]) / (cap_taper * rcap), 0, 1)) ** 2
                    else:
                        wr *= th[:nr] <= tcap
                check_alloc(lib.s_maps_r(ctypes.c_int(nr), P(th), P(wr), ctypes.c_int(nphi), ctypes.c_double(beta / 2),
                             ctypes.c_int(tab.shape[1]), ctypes.c_long(ngrid), ctypes.c_double(dx), ctypes.c_int(pad),
                             P(tab), P(psc, ip_), P(ofs, ip_), P(comp, ip_), ctypes.c_int(npair),
                             P(pa, ip_), P(pcc, ip_), P(F), ctypes.c_int(config.NTHREADS)), "s_maps_r")
                t1 = time.time()
                geom = dict(theta=th[:nr], nphi=_U(np.full(nr, nphi)), phi0=np.zeros(nr),
                            ringstart=_U(np.arange(nr) * nphi))
                na = len(_slice_m(Ls, mmax))
                wg, wo = wgt[:na], wodd[:na]
                A = ducc0.sht.adjoint_synthesis(map=F.reshape(npair, 1, -1), spin=0, lmax=Ls, mmax=mmax,
                                                nthreads=config.NTHREADS, **geom)[:, 0, :]
                del F
                t2 = time.time()
                bw_ib = bwt[ib]
                A = np.ascontiguousarray(A)
                w_arr = np.ascontiguousarray([wg, wo])
                if not matrix:
                    # in C, not np.dot: the BLAS thread pool competes with the OpenMP and ducc0 threads around it
                    xv = np.empty(len(unique_pairs))
                    check_alloc(lib.contract_s(ctypes.c_long(na), P(A.view(float)), P(w_arr),
                                               ctypes.c_int(len(unique_pairs)), P(ui1, ip_), P(ui2, ip_),
                                               P(uodd, ip_), P(usig, ip_), P(xv),
                                               ctypes.c_int(config.NTHREADS)), "contract_s")
                    Xi[:, ib] += bw_ib * tsign * (xv[ut1] + xv[ut2])
                else:
                    xv = np.empty((len(unique_pairs), Ls + 1))
                    check_alloc(lib.contract_l(ctypes.c_int(Ls), ctypes.c_int(mmax), ctypes.c_long(na),
                                               P(A.view(float)), P(w_arr), ctypes.c_int(len(unique_pairs)),
                                               P(ui1, ip_), P(ui2, ip_), P(uodd, ip_), P(usig, ip_), P(xv),
                                               ctypes.c_int(config.NTHREADS)), "contract_l")
                    Xi[:, ib, :Ls + 1] += (bw_ib * tsign)[:, None] * (xv[ut1] + xv[ut2])
                del A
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
        stop = min(getattr(e, "sky_top", 2 * e.lmax) for e in (self.x, self.y)) + 1
        out[stop:] = 0
        if per_beta:
            contrib[:, stop:] = 0
        if matrix:
            return out @ cl, out
        if per_beta:
            return out, bth, contrib
        return out


_W3J1 = {}


def _w3j_1(m, m1, d, lmax):
    """Wigner 3j symbols (1, l, l + d; m, m1, -m - m1) for l = 0..lmax (zero where they do not exist), cached."""
    key = (m, m1, d, lmax)
    if key not in _W3J1:
        if len(_W3J1) >= 512:               # (a few tens of entries per lmax: keep the cache bounded)
            _W3J1.clear()
        out = np.zeros(lmax + 1)
        for ll in range(max(abs(m1), abs(m + m1) - d, 0), lmax + 1):
            l2 = ll + d
            if l2 < abs(m + m1) or l2 < 0:
                continue
            lo, v = ducc0.misc.wigner3j_int(1, ll, m, m1)     # (j 1 ll; -m-m1, m, m1) for j = lo, ...
            i = l2 - lo
            if 0 <= i < len(v):
                out[ll] = v[i]                                 # cyclic: (1 ll j; m m1 -m-m1)
        out.setflags(write=False)           # (shared: read-only)
        _W3J1[key] = out
    return _W3J1[key]


def _c_mp(s, t, Cg, Cp, l):
    """(C^-(s, t), C^+(s, t)) at multipoles l of the lowering and raising response spectra between sky spin
    components s and t (TEB matrices Cg of the gradient spectra and Cp of the perpendicular ones, or None)."""
    tt, ee, bb, te = Cg[l, 0, 0], Cg[l, 1, 1], Cg[l, 2, 2], Cg[l, 0, 1]
    eb_p = Cp[l, 1, 2] if Cp is not None else 0.0
    tb_p = Cp[l, 0, 2] if Cp is not None else 0.0
    if (s, t) == (0, 0):
        cpar, cperp = tt, 0.0
    elif (s, t) in ((2, -2), (-2, 2)):
        cpar, cperp = ee + bb, 0.0
    elif (s, t) == (2, 2):
        cpar, cperp = ee - bb, 2.0 * eb_p
    elif (s, t) == (-2, -2):
        cpar, cperp = ee - bb, -2.0 * eb_p
    elif (s, t) in ((2, 0), (0, 2)):
        cpar, cperp = te, tb_p
    else:
        cpar, cperp = te, -tb_p
    sgn = -1.0 if ((s == 0) != (t == 0)) else 1.0
    return sgn * (cpar + cperp), sgn * (cpar - cperp)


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


def _pairs(x, y, Cg, shift=None):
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
    ps.K = [LegS(l.s, c, Cg, shift) for l, c in zip(legs, cWs)]
    ps.plist = sorted(need, key=need.get)
    return ps


def _l_of(lmax, mmax):
    return np.concatenate([np.arange(m, lmax + 1) for m in range(mmax + 1)])


def _m_of(lmax, mmax):
    return np.concatenate([np.full(lmax + 1 - m, m) for m in range(mmax + 1)])
