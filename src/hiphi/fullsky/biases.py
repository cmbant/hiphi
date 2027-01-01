"""
Full-sky response, N0 and N1 of quadratic estimators by the two-centre real-space method (docs/biases.md).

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
from concurrent.futures import ThreadPoolExecutor

import ducc0
import numpy as np

from .. import config, wigner
from ..estimators import (
    COMPS,
    MODULATIONS,
    _check_field,
    _check_spectra_keys,
    _cov_blocks,
    _is_source,
    _output_lmax,
    _source_profile,
    _spin_basis,
    _up_to_sign,
    conj_leg,
    cov_to_spin,
    lens_lmax,
    n1_angles,
)
from ._clib import check_alloc
from ._clib import lib as _clib

_U = lambda a: np.asarray(a, dtype=np.uint64)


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

    def maps(self, beta, phase_c, phase_y):
        """Kernels at points at angle beta from the centre; phase_c = exp(i psi_c), phase_y = exp(i psi_y).
        Returns dict b -> (W, eth eta, ethbar eta)."""
        prof = wigner.wig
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
    x = lambda a, b: xspec(a, b, lmax, mmax)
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
        L = np.arange(self.Lmax + 1.0)
        aL = np.sqrt(L * (L + 1))
        R = np.zeros(self.Lmax + 1, complex)
        for h, rm, rp in self._response_J(est):
            R += h * aL / 2 * 2 * np.pi * (1j * (rm + rp) if curl else rm - rp)
        if self.Lmax >= 1:
            # L = 1 by the exact harmonic sum: the quadrature leaves roundoff of ~1e-7 of the L = 2 response there,
            # which matters where the dipole response is small or zero (lensing TB; curl T, E-E, B-B, for which a
            # curl dipole is a rigid rotation; for polarization a curl dipole also rotates the polarization)
            # That roundoff is made at separations far below 1 / L, where d^L_{SS'} -> delta_{SS'}: it is proportional
            # to L (L + 1), 2e-3 of the response at L = 2 for l = 300-4500, and is removed with its value at L = 1.
            R1 = self._response_L1(est, curl)
            R += (R1 - R[1]) * self._dipole_scale(est, aL)
            R[1] = R1
        R[getattr(est, "sky_top", 2 * est.lmax) + 1:] = 0
        return R

    def _response_J(self, est):
        """For the terms of est of each spin and weight h_L: h and the transforms to L of the sums of their J_- and J_+.  Every distinct
        kernel profile is calculated once."""
        th, w = self._beta_nodes()
        jobs, index, groups = [], {}, {}

        def leg(s, cW):
            out = {}
            for c, W, ep, em in LegKernels(s, cW, self.Cg).items:
                ids = []
                for spec, sy in ((W, c), (ep, c - 1), (em, c + 1)):
                    key = (s, sy, spec.dtype.char, spec.tobytes())
                    if key not in index:
                        index[key] = len(jobs)
                        jobs.append((spec, s, sy))
                    ids.append(index[key])
                out[c] = ids
            return out
        legs = [(leg(t.A.s, est.cW(t.A)), leg(*conj_leg(t.B.s, est.cW(t.B)))) for t in est.terms]
        prof = wigner.wig_many(jobs, th)
        for t, (kA, kC) in zip(est.terms, legs):
            Jp, Jm = J_maps(*({c: [prof[i] for i in ids] for c, ids in k.items()} for k in (kA, kC)), th.shape)
            h = _h(t, self.Lmax + 1)
            g = groups.setdefault((t.S, h.tobytes()), [h, 0.0, 0.0])
            g[1] = g[1] + Jm
            g[2] = g[2] + Jp
        r = wigner.wigc_many([(w * J, S, s) for (S, _), (_, Jm, Jp) in groups.items() for J, s in ((Jm, 1), (Jp, -1))], th, self.Lmax)
        return [(g[0], r[2 * i], r[2 * i + 1]) for i, g in enumerate(groups.values())]

    def _dipole_scale(self, est, aL):
        """L dependence of the correction from the exact dipole. Correct only L = 1 for general h_L."""
        if est.terms and all(abs(t.S) == 1 for t in est.terms):
            h = np.array([_h(t, self.Lmax + 1) for t in est.terms])
            on = np.any(h != 0, axis=0)
            if on[1] and np.allclose((h * aL[1])[:, on], (h[:, 1:2] * aL)[:, on], rtol=1e-12, atol=0):
                on[getattr(est, "sky_top", 2 * est.lmax) + 1:] = False
                return np.where(on, (aL / aL[1]) ** 2, 0)
        return np.arange(self.Lmax + 1) == 1

    def _response_L1(self, est, curl, basis=None):
        """Lensing (or curl) response at L = 1 by the direct harmonic Wigner-3j sum over l1 and l2 = l1 - 1, l1,
        l1 + 1. With basis, return its derivatives by retaining the coefficient of each spectrum and multipole."""
        lmax = self.lmax
        l = np.arange(lmax + 1)
        Cd, Cu = self.Cg if isinstance(self.Cg, tuple) else (self.Cg, self.Cg)

        def coupling(s, t, ell):
            i, j = COMPS.index(s), COMPS.index(-t)
            return Cu[ell, i, j], Cd[ell, i, j]

        aL = np.sqrt(2.0) / 2
        up = lambda ll, s: np.sqrt(np.maximum((ll - s) * (ll + s + 1.0), 0.0))
        dn = lambda ll, s: -np.sqrt(np.maximum((ll + s) * (ll - s + 1.0), 0.0))
        R, R_abs = 0.0j, 0.0
        if basis is not None:
            M = np.zeros((len(basis), lmax + 1), complex)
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
                weight = h1 * (2 * l1 + 1) * (2 * l2 + 1) / (4 * np.pi) * gs
                val = np.zeros(len(l1), complex)
                for a, wa in cWA.items():
                    for b, wb in cWB.items():
                        wab = np.asarray(wa)[l1] * np.asarray(wb)[l2]
                        if not np.any(wab):
                            continue
                        mm1 = aL * _w3j_1(-1, a, d, lmax)[l1] * dn(l2, a)
                        mp1 = aL * _w3j_1(1, a, d, lmax)[l1] * up(l2, a)
                        mm2 = aL * _w3j_1(-1, b, -d, lmax)[l2] * dn(l1, b)
                        mp2 = aL * _w3j_1(1, b, -d, lmax)[l2] * up(l1, b)
                        if basis is not None:
                            # Both helicities change equally when the perpendicular spectra stay fixed.
                            w = weight * wab
                            x = w * par * (1j * (mm1 + mp1) if curl else mm1 - mp1)
                            y = w * (1j * (mm2 + mp2) if curl else mm2 - mp2)
                            for k, u in enumerate(basis):
                                M[k, l2] += u[COMPS.index(a), COMPS.index(-b)] * x
                                M[k, l1] += u[COMPS.index(b), COMPS.index(-a)] * y
                            continue
                        cm1, cp1 = coupling(a, b, l2)
                        cm2, cp2 = coupling(b, a, l1)
                        d1 = 1j * (mm1 * cm1 + mp1 * cp1) if curl else mm1 * cm1 - mp1 * cp1
                        d2 = 1j * (mm2 * cm2 + mp2 * cp2) if curl else mm2 * cm2 - mp2 * cp2
                        val += wab * (par * d1 + d2)
                c = weight * val
                R += np.sum(c)
                R_abs += np.sum(np.abs(c))
        if basis is not None:
            return M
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

    def response_matrix(self, spectra, est=None, field=None, bins=None, windows=None):
        """dR_L / dC_l of the response R_L (as `response`) to each of the spectra ("TT", "EE", "BB", "TE") that it is
        linear in: the gradient spectra for lensing and curl (the perpendicular spectra are not varied), the lensed
        spectra for a modulation; zero for sources. Array (len(spectra), Lmax + 1, lmax + 1), or with bins, a function
        that sums an array (n, lmax + 1) over l in bins, (len(spectra), Lmax + 1, number of bins).
        windows: optionally left multiply each matrix by these weights (bands, Lmax + 1) over L. For a few bands
        this takes O(bands lmax^2) work instead of O(Lmax lmax^2)."""
        est = est or self.x
        if est.lmax != self.lmax:
            raise ValueError(f"estimator lmax = {est.lmax} does not match FullSkyBiases lmax = {self.lmax}")
        spectra = _check_spectra_keys(spectra)
        field = field or getattr(est, "field", None) or "lens"
        _check_field(field)
        bins = bins or (lambda a: a)
        lmax, th, w = self.lmax, *self._beta_nodes()
        nb = bins(np.zeros((1, lmax + 1))).shape[1]
        nL = self.Lmax + 1
        if windows is not None:
            windows = np.asarray(windows)
            if windows.ndim != 2 or windows.shape[1] != nL:
                raise ValueError(f"windows must have shape (bands, {nL})")
        out = np.zeros((len(spectra), nL if windows is None else len(windows), nb), complex)
        if _is_source(field):
            return out
        l, L = np.arange(lmax + 1.0), np.arange(self.Lmax + 1.0)
        U = _spin_basis(spectra)
        up = {c: np.sqrt(np.maximum((l - c) * (l + c + 1), 0)) for c in COMPS}
        dn = {c: np.sqrt(np.maximum((l + c) * (l - c + 1), 0)) for c in COMPS}
        mod = MODULATIONS.get(field)
        dipole = mod is None and self.Lmax >= 1
        if dipole:
            scale = self._dipole_scale(est, np.sqrt(L * (L + 1)))
            R1 = bins(self._response_L1(est, field == "curl", U))
            if windows is not None:
                # W @ (R + scale * (R1 - R[1])) with the quadrature dipole subtracted from W.
                w1 = windows @ scale
                windows = windows.astype(np.result_type(windows, float))
                windows[:, 1] -= w1
                out += w1[None, :, None] * R1[:, None, :]
        # R_L = sum of  h_L int dcos(beta) d^L_{S S'} f(beta) sum_l g_l C_l d^l_{s s'}:  the functions f, summed over equal h, g and spins
        sums, vecs = {}, {}

        def add(k, S, Sp, h, f, s, sp, g):
            if not np.any(g) or not np.any(h):
                return
            if (S, Sp) < (-S, -Sp):                          # d^l_{m n} = (-1)^(m - n) d^l_{-m -n}
                S, Sp, f = -S, -Sp, f * (-1.0) ** (S - Sp)
            if (s, sp) < (-s, -sp):
                s, sp, f = -s, -sp, f * (-1.0) ** (s - sp)
            ids = []
            for v in (h, g):
                v = np.asarray(v, complex) + 0.0             # (no -0)
                sg = -1.0 if v[np.argmax(np.abs(v))].real < 0 else 1.0
                v, f = v * sg + 0.0, f * sg
                ids.append(v.tobytes())
                vecs[ids[-1]] = v
            key = (s, sp), (S, Sp), ids[0], ids[1], k
            sums[key] = sums.get(key, 0.0) + f

        prof = {}

        def W(s, c, v):
            key = (s, c, v.dtype.char, v.tobytes())
            if key not in prof:
                prof[key] = wigner.wig(v, th, s, c)
            return prof[key]
        for t in est.terms:
            cA, (sC, cC) = est.cW(t.A), conj_leg(t.B.s, est.cW(t.B))
            h = _h(t, nL) * 2 * np.pi
            h[getattr(est, "sky_top", 2 * est.lmax) + 1:] = 0
            if mod is None:
                h = h * np.sqrt(L * (L + 1)) / 2
            # (the leg with the response spectra, the other one, whether the first is conjugated)
            for s, cW, s0, c0, cj in ((t.A.s, cA, sC, cC, False), (sC, cC, t.A.s, cA, True)):
                for c, v in c0.items():
                    f = w * (W(s0, c, np.asarray(v)) if cj else np.conj(W(s0, c, np.asarray(v))))
                    ic = COMPS.index(c)
                    for k, m in enumerate(U):
                        g = sum(m[COMPS.index(b), ic] * np.asarray(x) for b, x in cW.items()) * (2 * l + 1) / (4 * np.pi)
                        g = np.conj(g) if cj else g
                        if mod is not None:
                            add(k, t.S, 0, h, f * (mod[c] if cj else np.conj(mod[c])), s, c, g)
                            continue
                        # J_-: conj(eth eta_C) and ethbar eta_A; J_+: conj(ethbar eta_C) and eth eta_A
                        fp = 1j if field == "curl" else -1.0
                        fm = 1j if field == "curl" else 1.0
                        add(k, t.S, 1 if cj else -1, h, f * (fm if cj else fp), s, c - 1, -g * dn[c])
                        add(k, t.S, -1 if cj else 1, h, f * (fp if cj else fm), s, c + 1, g * up[c])
        # the terms with the same spins, h and function f (to a factor) need one matrix product
        groups = {}
        for (ss, SS, h, g, k), f in sums.items():
            i = np.argmax(np.abs(f))
            if f[i] == 0:
                continue
            lst = groups.setdefault(ss, {}).setdefault((SS, h), [])
            f1 = f / f[i]
            for f0, items in lst:
                if np.allclose(f0, f1, rtol=0, atol=1e-13):
                    break
            else:
                items = []
                lst.append((f1, items))
            items.append((k, f[i] * vecs[g]))
        dL, acc = {}, {}
        for ss, by_L in groups.items():
            dl = wigner.d_table(lmax, th, *ss).T
            for (SS, h), lst in by_L.items():
                # Sum over L before the much larger product with dl for a bandpower likelihood.
                key = SS if windows is None else (SS, h)
                if key not in dL:
                    D = wigner.d_table(self.Lmax, th, *SS)
                    if windows is not None:
                        wL = windows * vecs[h]
                        D = (wL if np.any(wL.imag) else wL.real) @ D
                    dL[key] = D
                for f, items in lst:
                    if windows is not None:
                        P = (dL[key] * (f if np.any(f.imag) else f.real)) @ dl
                        for k, g in items:
                            out[k] += bins(P * g)
                        continue
                    for fr, ff in ((np.real(f), 1.0), (np.imag(f), 1j)):
                        if not np.any(np.abs(fr) > 1e-15):
                            continue
                        P = (dL[key] * fr) @ dl
                        for k, g in items:
                            g = g * ff
                            for part, gr in enumerate((g.real, g.imag)):
                                if np.any(gr):
                                    if (k, h, part) not in acc:
                                        acc[k, h, part] = np.zeros_like(P)
                                    acc[k, h, part] += P * gr
        for (k, h, part), x in acc.items():
            out[k] += (vecs[h] * (1j if part else 1.0))[:, None] * bins(x)
        if dipole and windows is None:
            for m, exact in zip(out, R1):
                m += scale[:, None] * (exact - m[1])
                m[1] = exact
        return out

    def _xi_spec(self, A, cA, C, cC):
        """Spectrum of the correlation of the legs A of x and C of y, with kernel spectra (Estimator.cW) cA and cC"""
        Ct = self.Ct[A.data][C.data]
        return sum((va * Ct[:, COMPS.index(b), COMPS.index(c)] * np.conj(vc)
                   for b, va in cA.items() for c, vc in cC.items()), np.zeros(self.lmax + 1, complex))

    def _n0_L1(self, t, u, spec):
        """The integral over cos(beta) of N0u at L = 1 for the terms t of x and u of y, by the exact sum over l1 and
        l2 = l1 - 1, l1, l1 + 1 (spec(A, C): _xi_spec of two legs): int d^l1_{s1 s1'} d^l2_{s2 s2'} d^L_{S S'} is a product of two 3j symbols."""
        lmax, out = self.lmax, 0.0j
        l = np.arange(lmax + 1)
        for C, D in ((u.A, u.B), (u.B, u.A)):
            a, b = spec(t.A, C), spec(t.B, D)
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
        groups, cf, xi_spec, _ = self._n0_terms()
        th, w = self._beta_nodes()
        keys, n = list(groups), self.Lmax + 1
        sums = wigner.wigc_many([(w * sum(s * (cf[a] * cf[b] + cf[c] * cf[d]) for s, _, _, a, b, c, d in groups[k][1]), k[0], k[1])
                                 for k in keys], th, self.Lmax)
        out = np.zeros(n, complex)
        for k, I in zip(keys, sums):
            (S1, S2, twice, _), (hh, pairs) = k, groups[k]
            I = I.astype(complex)
            if S1 == S2 == 1 and n > 1:
                I[1:] += sum(s * self._n0_L1(t, u, xi_spec) for s, t, u, *_ in pairs) - I[1]    # roundoff at small separations, as in `response`
            I = hh * 2 * np.pi * I
            out += 2 * I.real if twice else I
        out[min(getattr(e, "sky_top", 2 * e.lmax) for e in (self.x, self.y)) + 1:] = 0
        return out

    def _n0_terms(self):
        """For N0u: the pairs of terms with the same spins and the same h_t conj(h_u), {(S, S', twice, _): (h_t conj(h_u), [(sign, t, u,
        four indices)])}, the correlation functions of the legs (t.A, u.A), (t.B, u.B), (t.A, u.B) and (t.B, u.A) for the indices, and the
        function for the spectrum of two legs, and whether N0u is that of an auto-spectrum"""
        th = self._beta_nodes()[0]
        x, y, n = self.x, self.y, self.Lmax + 1
        same = x is y and all(np.array_equal(c, self.Ct[j][i].conj().swapaxes(-1, -2))
                              for i, row in enumerate(self.Ct) for j, c in enumerate(row))
        hx = [_h(t, n) for t in x.terms]
        hy = hx if same else [_h(u, n) for u in y.terms]
        jobs, index, groups = [], {}, {}
        cx, cy = ({id(leg): e.cW(leg) for t in e.terms for leg in (t.A, t.B)} for e in (x, y))

        def xi_spec(A, C):
            return self._xi_spec(A, cx[id(A)], C, cy[id(C)])

        def xi(A, C):
            """The number in jobs of the correlation function of the legs A and C"""
            spec = xi_spec(A, C)
            key = (A.s, C.s, spec.tobytes())
            if key not in index:
                index[key] = len(jobs)
                jobs.append((spec if np.any(spec.imag) else spec.real, A.s, C.s))
            return index[key]
        for i, t in enumerate(x.terms):
            for j in range(i if same else 0, len(y.terms)):
                u = y.terms[j]
                hh = hx[i] * np.conj(hy[j])
                if not np.any(hh):
                    continue
                S1, S2, sign = t.S, u.S, 1.0
                if S1 < 0 or (S1 == 0 and S2 < 0):
                    S1, S2, sign = -S1, -S2, (-1.0) ** (S1 - S2)
                s, hh = _up_to_sign(hh)
                g = groups.setdefault((S1, S2, same and j > i, hh.tobytes()), [hh, []])
                g[1].append((s * sign, t, u, xi(t.A, u.A), xi(t.B, u.B), xi(t.A, u.B), xi(t.B, u.A)))
        return groups, wigner.wig_many(jobs, th), xi_spec, same

    def N0_matrix(self, spectra, windows):
        """windows @ dN0u_L / dC_l for the total spectra C_l of the maps ("TT", "EE", "BB", "TE"), with windows (bands, Lmax + 1) over L:
        an array (len(spectra), bands, lmax + 1).  The correction of N0u for the roundoff at
        small separations is left out: it is 3e-5 of N0 at L = 2 for lmax 3000, and 1e-6 at L = 10."""
        windows = np.asarray(windows, float)
        if windows.ndim != 2 or windows.shape[1] != self.Lmax + 1:
            raise ValueError(f"windows must have shape (bands, {self.Lmax + 1})")
        x, y, n_b, (th, w), (groups, cf, _, same) = self.x, self.y, len(windows), self._beta_nodes(), self._n0_terms()
        U = _spin_basis(_check_spectra_keys(spectra))
        if not len(U) or not n_b:
            return np.zeros((len(U), n_b, self.lmax + 1))
        cx, cy = ({id(leg): e.cW(leg) for t in e.terms for leg in (t.A, t.B)} for e in (x, y))
        legs, kinds, F = {}, {}, {}

        def kind(A, C):
            """The derivative of the spectrum of two legs: the key of one in kinds, (spins, derivative), that is the same up to a factor, and this factor"""
            key = id(A), id(C)
            if key not in legs:
                c = np.zeros((len(U), self.lmax + 1), complex)
                for a, va in cx[key[0]].items():
                    for b, vb in cy[key[1]].items():
                        c += np.array([u[COMPS.index(a), COMPS.index(b)] for u in U])[:, None] * (va * np.conj(vb))
                m, n, e = A.s, C.s, (-1.0) ** (A.s - C.s)                           # d^l_{m n} = d^l_{-n -m} = e d^l_{-m -n} = e d^l_{n m}
                m, n, e = max((m, n, 1.0), (-n, -m, 1.0), (-m, -n, e), (n, m, e))
                f = c.flat[np.argmax(np.abs(c))]
                c = c / f if f else c
                k = m, n, (np.round(c, 11) + 0.0).tobytes()
                kinds.setdefault(k, (m, n, c))
                legs[key] = k, e * f
            return legs[key]
        windows = np.where(np.arange(self.Lmax + 1) > min(getattr(e, "sky_top", 2 * e.lmax) for e in (x, y)), 0, windows)
        pre = 8 * np.pi ** 2 / (2 * np.arange(self.Lmax + 1.0) + 1)
        D = wigner.wig_many([(pre * h * hh, S1, S2) for (S1, S2, *_), (hh, _) in groups.items() for h in windows], th)
        for i, ((_, _, twice, _), (_, pairs)) in enumerate(groups.items()):
            G = {}
            for s, t, u, *c in pairs:
                for A, C, j in ((t.A, u.A, c[1]), (t.B, u.B, c[0]), (t.A, u.B, c[3]), (t.B, u.A, c[2])):
                    k, f = kind(A, C)
                    if f:
                        G[k] = G.get(k, 0) + s * f * (1 + twice) * cf[j]
            for k, v in G.items():
                F[k] = F.get(k, 0) + np.asarray(D[i * n_b:(i + 1) * n_b]) * (w * v)
        out = np.zeros((len(U), n_b, self.lmax + 1), complex)
        I = wigner.wigc_many([(f, *k[:2]) for k, v in F.items() for f in v], th, self.lmax)
        for i, k in enumerate(F):
            out += kinds[k][2][:, None] * np.asarray(I[i * n_b:(i + 1) * n_b])
        out *= (2 * np.arange(self.lmax + 1) + 1) / (4 * np.pi)
        return out.real if same else out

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
        ngam_len = len(gam)
        x, y = self.x, self.y

        def dedup_est(est):
            """Deduplicate legs of `est` by (spin, cW) and compute each distinct leg's theta profiles once."""
            legs, cWs, k_list = [], [], []

            def get_id(leg):
                cW = est.cW(leg)
                for idx, (m, c) in enumerate(zip(legs, cWs)):
                    if m.s == leg.s and _same_spectra(c, cW):
                        return idx
                idx = len(legs)
                legs.append(leg)
                cWs.append(cW)
                raw = [(c, i, sy, sp)
                       for c, w, ep, em in LegKernels(leg.s, cW, self.Cg).items
                       for i, (sy, sp) in enumerate(((c, w), (c - 1, ep), (c + 1, em))) if np.any(sp != 0)]
                profs = wigner.wig_many([(sp, leg.s, sy) for _, _, sy, sp in raw], th) if raw else []
                by_c = {}
                for (c, i, sy, sp), pr in zip(raw, profs):
                    sp_r = sp.real.copy() if (np.iscomplexobj(sp) and not np.any(sp.imag)) else sp
                    pr_r = pr.real.copy() if (np.iscomplexobj(pr) and not np.any(pr.imag)) else pr
                    by_c.setdefault(c, []).append((i, sy, sp_r, pr_r))
                k_list.append(list(by_c.items()))
                return idx
            term_ids = [(it, get_id(t.A), get_id(t.B), t.S) for it, t in enumerate(est.terms)]
            return legs, k_list, term_ids

        sig = lambda c, i: c + (0, -1, 1)[i]
        jpairs = {"+": ((0, 2), (1, 0)), "-": ((0, 1), (2, 0))}         # J_+ = W conj(C_2) + conj(W_C) A_1, ...
        # D_ab(gamma) = sign * sum_L' C_L' L'(L'+1) (2L'+1)/(4 pi) d^L'_{s1 s2}(gamma)
        dspin = {("+", "+"): (-1, 1, -1), ("+", "-"): (-1, -1, 1), ("-", "+"): (1, 1, 1), ("-", "-"): (1, -1, -1)}
        dspin_items = list(dspin.items())
        ab_idx = {ab: ia for ia, (ab, _) in enumerate(dspin_items)}
        flip = {(a, b): ("-+"[a == "-"], "-+"[b == "-"]) for a, b in dspin}
        lp = np.arange(Lp + 1.0)
        rows = np.zeros((Lmax_low + 1, Lp + 1), complex)
        if msym is None and not all(getattr(e, "standard", False) or getattr(e, "real_field", False) for e in (x, y)):
            msym = False    # general h_L: a symmetry seen in two rows need not hold in the others
        n_ok = 0
        auto = y is x

        # Deduplicate legs and build static leg-order topology
        x_legs, x_K, x_tids = dedup_est(x)
        ox_base = [(it, idA, idB, S) for it, idA, idB, S in x_tids for idA, idB in ((idA, idB), (idB, idA))]
        if auto:
            y_legs, y_K, oy_base = x_legs, x_K, ox_base
        else:
            y_legs, y_K, y_tids = dedup_est(y)
            oy_base = y_tids

        def keys_of(k_list, orders):
            return {(c, i, c2, j) for _, id1, id2, _ in orders for c, l1 in k_list[id1] for i, *_ in l1
                    for c2, l2 in k_list[id2] for j, *_ in l2}

        def plan_fused(side, legs, k_list, orders, need):
            """Fuse G-transform inputs sharing (X2 leg, c, i) BEFORE leg2alm by linearity:
            terms with the same X2 (e.g. swapped orders of S=+1 and S=-1) share both (-X2.s, s1) and sp2,
            cutting leg2alm work by 25% for standard estimators and more for multi-term estimators."""
            gj, terms, seen_gk = {}, {}, {}
            for it, id1, id2, S in orders:
                s2_spin = legs[id2].s
                for c, l1 in k_list[id1]:
                    for i, s1, _, F1 in l1:
                        active_k = [(c2, j, sp2) for c2, l2 in k_list[id2] for j, _, sp2, _ in l2
                                    if (c, i, c2, j) in need]
                        if not active_k:
                            continue
                        gk = (side, id2, c, i)
                        entry = gj.get(gk)
                        if entry is None:
                            entry = (side, s1, -s2_spin, [])
                            gj[gk] = entry
                        entry[3].append((it, S, wth * F1))
                        for c2, j, sp2 in active_k:
                            key = (c, i, c2, j)
                            sk = (key, gk)
                            if sk not in seen_gk:
                                seen_gk[sk] = True
                                terms.setdefault(key, []).append((gk, sp2))
            return gj, terms

        kx_set = keys_of(x_K, ox_base)
        ky_set = kx_set if auto else keys_of(y_K, oy_base)
        links = [((c, i, c2, j), (c, i1, c2, j1), (a, b)) for (c, i, c2, j) in kx_set
                 for a, pa in jpairs.items() for i0, i1 in pa if i0 == i
                 for b, pb in jpairs.items() for j0, j1 in pb if j0 == j and (c, i1, c2, j1) in ky_set]
        if not links:
            return (rows @ cl, rows) if matrix else rows @ cl
        if auto:
            gall, tx_base = plan_fused(0, x_legs, x_K, ox_base, {l[0] for l in links} | {l[1] for l in links})
            ty_base = {}
        else:
            gx, tx_base = plan_fused(0, x_legs, x_K, ox_base, {l[0] for l in links})
            gy, ty_base = plan_fused(1, y_legs, y_K, oy_base, {l[1] for l in links})
            gall = {**gx, **gy}
        Ss = sorted({S for v in gall.values() for _, S, _ in v[3]})
        g_list = list(gall.items())
        g_idx = {gk: ig for ig, (gk, _) in enumerate(g_list)}
        ng = len(g_list)
        tx_keys = list(tx_base.keys())
        ty_keys = list(ty_base.keys())
        nxk, nyk = len(tx_keys), len(ty_keys)
        nmk = nxk + nyk
        tx_idx = {k: i for i, k in enumerate(tx_keys)}
        ty_idx = tx_idx if auto else {k: i for i, k in enumerate(ty_keys)}
        tx_sigs = [(sig(k[0], k[1]), -sig(k[2], k[3])) for k in tx_keys]
        ty_sigs = [(sig(k[0], k[1]), -sig(k[2], k[3])) for k in ty_keys]
        tx_items = [[(g_idx[gk], sp2) for gk, sp2 in tx_base[k]] for k in tx_keys]
        ty_items = [[(g_idx[gk], sp2) for gk, sp2 in ty_base[k]] for k in ty_keys]
        # Precompute integer link tables for the C accumulator
        iarr = lambda a: np.ascontiguousarray(a, dtype=np.int32)
        lk1 = iarr([tx_idx[k1] for k1, _, _ in links])
        lk2 = iarr([ty_idx[k2] for _, k2, _ in links])
        lab = iarr([ab_idx[ab] for _, _, ab in links])
        lflip = iarr([ab_idx[flip[ab]] for _, _, ab in links])
        nlinks = len(links)
        kern_real = (all(not np.iscomplexobj(wF1) for _, (_, _, _, lst) in g_list for _, _, wF1 in lst)
                     and all(not np.iscomplexobj(sp2) for lst in tx_items + ty_items for _, sp2 in lst))
        lib = _clib()
        dp, ip_ = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        P_ptr = lambda a, t=dp: a.ctypes.data_as(t)

        def compute_L(L, use_msym, nthr):
            hx = [_h(t, L + 1)[L] for t in x.terms]
            hy = hx if auto else [_h(u, L + 1)[L] for u in y.terms]
            if not any(v != 0 for v in hx) or not any(v != 0 for v in hy):
                return None, None, 0.0
            # Purely imaginary auto h (e.g. curl): divide out 1j so all transforms stay real (|1j|^2 = 1)
            all_h = hx if auto else (hx + hy)
            h_real = all(not np.iscomplexobj(v) or v.imag == 0 for v in all_h)
            if not h_real and auto and all(complex(v).real == 0 for v in hx):
                hx = [complex(v).imag for v in hx]
                hy = hx
                h_real = True
            elif h_real:
                hx = [float(np.real(v)) for v in hx]
                hy = hx if auto else [float(np.real(v)) for v in hy]
            else:
                hx = [complex(v) for v in hx]
                hy = hx if auto else [complex(v) for v in hy]
            use_real = kern_real and h_real
            dt = float if use_real else complex
            dL = np.zeros(L + 1)
            dL[L] = 4 * np.pi / (2 * L + 1)
            pref = 2 * np.pi * np.sqrt((2 * L + 1) / (4 * np.pi))
            Ms = list(range(L + 1)) if use_msym else list(range(-L, L + 1))
            nM = len(Ms)

            dm_jobs = [(dL, M, -S) for M in Ms for S in Ss]
            dm_res = wigner.wig_many(dm_jobs, th, nthreads=nthr)
            dm_by_S = {S: np.empty((nM, len(th)), float) for S in Ss}
            nS = len(Ss)
            for iM in range(nM):
                for iS, S in enumerate(Ss):
                    dm_by_S[S][iM] = dm_res[iM * nS + iS]

            # Build fused G-transform inputs vectorized across M, writing leg2alm directly into G
            g_jobs = []
            g_active = []
            for ig, (_, (side, s1, neg_s2, items)) in enumerate(g_list):
                hs = hx if side == 0 else hy
                acc = None
                for it, S, wF1 in items:
                    hv = hs[it]
                    if hv == 0:
                        continue
                    term = (hv * dm_by_S[S]) * wF1[None, :]
                    acc = term if acc is None else (acc + term)
                if acc is None:
                    continue
                g_active.append(ig)
                for iM, M in enumerate(Ms):
                    g_jobs.append((acc[iM], M + s1, neg_s2))
            if len(g_active) == ng:
                G_flat = np.empty((ng * nM, lmax + 1), dt)
                wigner.wigc_many(g_jobs, th, lmax, nthreads=nthr, out=G_flat)
                G = G_flat.reshape(ng, nM, lmax + 1)
            else:
                G_sub = np.empty((len(g_active) * nM, lmax + 1), dt)
                wigner.wigc_many(g_jobs, th, lmax, nthreads=nthr, out=G_sub)
                G = np.zeros((ng, nM, lmax + 1), dt)
                G[g_active] = G_sub.reshape(len(g_active), nM, lmax + 1)
                del G_sub
            del g_jobs

            # Build P-transform inputs vectorized across M, writing alm2leg directly into P_all (nM, nmk, ngam)
            p_jobs = []
            p_in = np.zeros((nmk, nM, lmax + 1), dt)
            for ik, ((s1k, ns2k), items) in enumerate(zip(tx_sigs, tx_items)):
                v = p_in[ik]
                for ig, sp2 in items:
                    v += G[ig] * (pref * sp2)[None, :]
            for ik, ((s1k, ns2k), items) in enumerate(zip(ty_sigs, ty_items)):
                v = p_in[nxk + ik]
                for ig, sp2 in items:
                    v += G[ig] * (pref * sp2)[None, :]
            del G
            for iM, M in enumerate(Ms):
                for ik, (s1k, ns2k) in enumerate(tx_sigs):
                    p_jobs.append((p_in[ik, iM], M + s1k, ns2k))
                for ik, (s1k, ns2k) in enumerate(ty_sigs):
                    p_jobs.append((p_in[nxk + ik, iM], M + s1k, ns2k))
            P_all = np.empty((nM * nmk, ngam_len), dt)
            wigner.wig_many(p_jobs, gam, nthreads=nthr, out=P_all)
            del p_jobs, p_in
            P_all = P_all.reshape(nM, nmk, ngam_len)
            Px = P_all if auto else np.ascontiguousarray(P_all[:, :nxk, :])
            Py = None if auto else np.ascontiguousarray(P_all[:, nxk:, :])
            del P_all

            ok_sym = None
            sc_sym = 0.0
            Q = np.zeros((4, ngam_len), dt)
            if use_msym is None:
                # Per-M Q for symmetry verification across M = -L..L
                Qm = np.zeros((nM, 4, ngam_len), dt)
                for iM in range(nM):
                    px_i = Px[iM:iM + 1]
                    py_i = None if auto else Py[iM:iM + 1]
                    lib.accum_lowL_q(
                        ctypes.c_int(1), ctypes.c_int(nxk), ctypes.c_int(nyk), ctypes.c_int(ngam_len),
                        ctypes.c_int(nlinks), ctypes.c_int(0 if use_real else 1), ctypes.c_int(1 if auto else 0),
                        ctypes.c_int(0), P_ptr(lk1, ip_), P_ptr(lk2, ip_), P_ptr(lab, ip_), P_ptr(lflip, ip_),
                        P_ptr(px_i.view(float)), None if py_i is None else P_ptr(py_i.view(float)),
                        P_ptr(Qm[iM].view(float)))
                sc_sym = float(np.abs(Qm).max())
                ok_sym = True
                for M in range(1, L + 1):
                    # Ms = [-L..L], so index of +M is L + M and index of -M is L - M
                    for ia, (ab, _) in enumerate(dspin_items):
                        if np.abs(Qm[L - M, ia] - Qm[L + M, ab_idx[flip[ab]]]).max() >= 1e-6 * sc_sym:
                            ok_sym = False
                            break
                    if not ok_sym:
                        break
                Q = Qm.sum(axis=0)
            else:
                lib.accum_lowL_q(
                    ctypes.c_int(nM), ctypes.c_int(nxk), ctypes.c_int(nyk), ctypes.c_int(ngam_len),
                    ctypes.c_int(nlinks), ctypes.c_int(0 if use_real else 1), ctypes.c_int(1 if auto else 0),
                    ctypes.c_int(1 if use_msym else 0), P_ptr(lk1, ip_), P_ptr(lk2, ip_), P_ptr(lab, ip_),
                    P_ptr(lflip, ip_), P_ptr(Px.view(float)), None if Py is None else P_ptr(Py.view(float)),
                    P_ptr(Q.view(float)))

            w_res = wigner.wigc_many([(wg * Q[ia], s1, s2) for ia, (_, (s1, s2, _)) in enumerate(dspin_items)],
                                     gam, Lp, nthreads=nthr)
            pref_lp = 0.25 * lp * (lp + 1) * (2 * lp + 1) * 2 * np.pi / (2 * L + 1)
            row = np.zeros(Lp + 1, complex)
            for (_, (_, _, sgn)), wv in zip(dspin_items, w_res):
                row += sgn * pref_lp * wv
            return row, ok_sym, sc_sym

        # Determine msym sequentially on the first two non-vanishing rows L >= 2 (if msym is None)
        L_start = max(Lmin, 0)
        L_cur = L_start
        while msym is None and L_cur <= Lmax_low:
            row, ok_sym, sc_sym = compute_L(L_cur, None, config.NTHREADS)
            if row is not None:
                rows[L_cur] = row
                if sc_sym > 0:
                    if not ok_sym:
                        msym = False
                    elif L_cur >= 2:
                        n_ok += 1
                        if n_ok == 2:
                            msym = True
            L_cur += 1

        Ls_rem = list(range(L_cur, Lmax_low + 1))
        if Ls_rem:
            n_workers = min(config.NTHREADS, len(Ls_rem))
            if n_workers > 1:
                # Largest L first for balanced scheduling across threads
                Ls_desc = Ls_rem[::-1]
                with ThreadPoolExecutor(n_workers) as pool:
                    for L, (row, _, _) in zip(Ls_desc, pool.map(lambda L: compute_L(L, msym, 1), Ls_desc)):
                        if row is not None:
                            rows[L] = row
            else:
                for L in Ls_rem:
                    row, _, _ = compute_L(L, msym, config.NTHREADS)
                    if row is not None:
                        rows[L] = row
        rows[:, 0] = 0.0
        if Lp > 2 * lmax:
            rows[:, 2 * lmax + 1:] = 0.0
        rows[min(getattr(e, "sky_top", 2 * e.lmax) for e in (x, y)) + 1:] = 0
        return (rows @ cl, rows) if matrix else rows @ cl

    def N1u(self, clpp, beta_max=None, Lsplit=None, rk="auto", Lpmax=None, os_=32, taper=0.2,
            margin=40, cap_taper=0.5, beta_hi=None, Lmax=None, matrix=False, verbose=False, ring_fac=3.0,
            per_beta=False, beta_extra=2.0):
        """Unnormalized N1 by the two-centre method, for L above about 30: at lower L it is a cancellation in the separation,
        so use N1u_lowL (exact), or LensingBiases.N1u, which combines the two.

        For each separation beta of the two estimator points (Gauss-Legendre nodes up to beta_max, by default
        that of estimators.n1_angles, as rk; weights tapered to zero over the last `taper` fraction) the response kernels S(y) of
        the leg pairs are analysed in the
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
        if beta_max is None:
            beta_max = n1_angles(lmax)[0]
        if isinstance(rk, str):
            if rk != "auto":
                raise ValueError(f"rk must be an angle, None or 'auto', not {rk!r}")
            rk = n1_angles(lmax)[1]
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
        iarr = lambda a: np.ascontiguousarray(a, dtype=np.int32)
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
        elif Lsplit == 0:
            passes = [(Lp, 1, np.inf if rk is None else rk, tapered(b_hi))]
        else:
            passes = [(Lsplit, 0, np.inf, tapered(beta_max)),
                      (Lp, Lsplit + 1, np.inf if rk is None else rk, tapered(b_hi))]
        if any(not np.any(p[3] > 0) for p in passes):
            raise ValueError("a pass has no separations with nonzero weight (beta_max or beta_hi too small)")
        lib = _clib()
        dp, ip_ = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        P = lambda a, t=dp: a.ctypes.data_as(t)
        groups = {}
        # Precompute canonical pair indices and deduplicate term-pair quads once outside the beta loop
        pidx = {p: i for i, p in enumerate(plist)}
        unique_pairs, upair_idx = [], {}
        quad_map, quad_pairs, tq, tsign = {}, [], [], []
        for it, (t, u) in enumerate(tpairs):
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
            qkey = (ent[0], ent[1]) if ent[0] <= ent[1] else (ent[1], ent[0])
            iq = quad_map.get(qkey)
            if iq is None:
                iq = len(quad_pairs)
                quad_map[qkey] = iq
                quad_pairs.append(qkey)
            tq.append(iq)
            tsign.append((-1.0) ** t.S)
            S1, S2, sgn_s = t.S, u.S, 1.0
            if S1 < 0 or (S1 == 0 and S2 < 0):
                S1, S2, sgn_s = -S1, -S2, (-1.0) ** (S1 - S2)
            groups.setdefault((S1, S2), []).append((it, sgn_s))
        npair = len(plist)
        nquad = len(quad_pairs)
        ui1, ui2, uodd, usig = (iarr([p[k] for p in unique_pairs]) for k in range(4))
        qu1, qu2 = (np.array([q[k] for q in quad_pairs]) for k in (0, 1))
        Xi = np.zeros((nquad, len(bth)) + ((Lp + 1,) if matrix else ()))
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
            # Precompute active separation geometries so F and A buffers can be reused across separations
            # without repeated large mmap/munmap page faults.
            steps = []
            max_fn = max_na = 0
            for ib, beta in enumerate(bth):
                if bwt[ib] == 0:
                    continue
                tcap = min(np.pi, beta / 2 + rcap)
                nr = max(1, int(np.searchsorted(th, tcap, side="right")))
                scap = np.sin(min(th[nr - 1], np.pi / 2))
                mb = int(min(2 * lmax, min(2 * lmax * np.sin(beta / 2), 2 * lmax * scap) + margin))  # band of S
                mmax = int(min(Ls, mb, Ls * scap + margin))
                nphi = ducc0.fft.good_size((mb + mmax) // 2 + 2) * 2
                na = (mmax + 1) * (2 * Ls + 2 - mmax) // 2
                steps.append((ib, beta, tcap, nr, mmax, nphi, na))
                max_fn = max(max_fn, nr * nphi)
                max_na = max(max_na, na)
            F_pool = np.empty(npair * max_fn, float)
            A_pool = np.empty(npair * max_na, complex)
            w_buf = np.empty(2 * max_na, float)
            xv = np.empty((len(unique_pairs), Ls + 1) if matrix else len(unique_pairs), float)
            for ib, beta, tcap, nr, mmax, nphi, na in steps:
                t0 = time.time()
                F = F_pool[:npair * nr * nphi].reshape(npair, nr, nphi)
                wr = np.ascontiguousarray(w[:nr] * (2 * np.pi / nphi))
                if np.isfinite(rcap):
                    # taper from the unclipped edge beta/2 + rcap, so that the weights are continuous in beta and rk
                    if cap_taper > 0:
                        wr *= np.sin(0.5 * np.pi * np.clip((beta / 2 + rcap - th[:nr]) / (cap_taper * rcap), 0, 1)) ** 2
                    else:
                        wr *= th[:nr] <= tcap
                check_alloc(lib.s_maps_r(ctypes.c_int(nr), P(th), P(wr), ctypes.c_int(nphi), ctypes.c_double(beta / 2),
                             ctypes.c_int(tab.shape[1]), ctypes.c_int64(ngrid), ctypes.c_double(dx), ctypes.c_int(pad),
                             P(tab), P(psc, ip_), P(ofs, ip_), P(comp, ip_), ctypes.c_int(npair),
                             P(pa, ip_), P(pcc, ip_), P(F), ctypes.c_int(config.NTHREADS)), "s_maps_r")
                t1 = time.time()
                geom = dict(theta=th[:nr], nphi=_U(np.full(nr, nphi)), phi0=np.zeros(nr),
                            ringstart=_U(np.arange(nr) * nphi))
                A_3d = A_pool[:npair * na].reshape(npair, 1, na)
                ducc0.sht.adjoint_synthesis(map=F.reshape(npair, 1, -1), spin=0, lmax=Ls, mmax=mmax,
                                            alm=A_3d, nthreads=config.NTHREADS, **geom)
                A = A_3d[:, 0, :]
                t2 = time.time()
                bw_ib = bwt[ib]
                w_arr = w_buf[:2 * na].reshape(2, na)
                w_arr[0] = wgt[:na]
                w_arr[1] = wodd[:na]
                if not matrix:
                    # in C, not np.dot: the BLAS thread pool competes with the OpenMP and ducc0 threads around it
                    check_alloc(lib.contract_s(ctypes.c_int64(na), P(A.view(float)), P(w_arr),
                                               ctypes.c_int(len(unique_pairs)), P(ui1, ip_), P(ui2, ip_),
                                               P(uodd, ip_), P(usig, ip_), P(xv),
                                               ctypes.c_int(config.NTHREADS)), "contract_s")
                    Xi[:, ib] += bw_ib * (xv[qu1] + xv[qu2])
                else:
                    check_alloc(lib.contract_l(ctypes.c_int(Ls), ctypes.c_int(mmax), ctypes.c_int64(na),
                                               P(A.view(float)), P(w_arr), ctypes.c_int(len(unique_pairs)),
                                               P(ui1, ip_), P(ui2, ip_), P(uodd, ip_), P(usig, ip_), P(xv),
                                               ctypes.c_int(config.NTHREADS)), "contract_l")
                    Xi[:, ib, :Ls + 1] += bw_ib * (xv[qu1] + xv[qu2])
                tk += t1 - t0
                ts += t2 - t1
                tc_ += time.time() - t2
            del F_pool, A_pool, w_buf, xv
        if verbose:
            print(f"N1u: kernels {tk:.1f}s, transforms {ts:.1f}s, contractions {tc_:.1f}s", flush=True)
        out = np.zeros((Lmax + 1,) + ((Lp + 1,) if matrix else ()), complex)
        contrib = np.zeros((len(bth), Lmax + 1), complex) if per_beta else None
        for (S1, S2), its in groups.items():
            # terms with the same canonical (S1, S2) and the same h h* (up to a sign) share one transform
            hh = {}
            for it, sgn_s in its:
                t, u = tpairs[it]
                h = _h(t, Lmax + 1) * np.conj(_h(u, Lmax + 1))
                if not np.any(h):
                    continue
                s_h, h = _up_to_sign(h)
                fac = s_h * sgn_s * tsign[it]
                key = h.tobytes()
                if key in hh:
                    hh[key][1] += fac * Xi[tq[it]]
                else:
                    hh[key] = [h, fac * Xi[tq[it]]]
            if not hh:
                continue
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
    """Wigner 3j symbols (1, l, l + d; m, m1, -m - m1), m and d in (-1, 0, 1), for l = 0..lmax (zero where they do not exist), cached."""
    key = (m, m1, d, lmax)
    out = _W3J1.get(key)
    if out is not None:
        return out
    l, M = np.arange(lmax + 1.0), m + m1
    # Clebsch-Gordan coefficients <l m1; 1 m | l + d, M>
    if d == 1:
        num, den = ((l - M) * (l - M + 1), 2 * (l - M + 1) * (l + M + 1), (l + M) * (l + M + 1))[m + 1], (2 * l + 1) * (2 * l + 2)
        sign = 1.0
    elif d == 0:
        num, den = ((l - M) * (l + M + 1), 2.0 * M ** 2 + 0 * l, (l + M) * (l - M + 1))[m + 1], 2 * l * (l + 1)
        sign = (1.0, np.sign(M), -1.0)[m + 1]
    else:
        num, den = ((l + M + 1) * (l + M), 2 * (l - M) * (l + M), (l - M) * (l - M + 1))[m + 1], 2 * l * (2 * l + 1)
        sign = (1.0, -1.0, 1.0)[m + 1]
    ok = (l >= abs(m1)) & (l + d >= abs(M)) & (2 * l + d >= 1)
    out = np.zeros(lmax + 1)
    out[ok] = (-1.0) ** (l[ok] + M + d) * sign * np.sqrt(num[ok] / den[ok] / (2 * (l[ok] + d) + 1))
    out.setflags(write=False)               # (shared: read-only)
    if len(_W3J1) >= 512:                   # (a few tens of entries per lmax: keep the cache bounded)
        _W3J1.clear()
    _W3J1[key] = out
    return out


def _h(t, n):
    """The weight h_L of a term for L < n (zero beyond its length)."""
    h = np.asarray(t.h)[:n]
    return np.pad(h, (0, n - len(h))) if len(h) < n else h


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
