"""
Quadratic estimators as lists of products of spin-weighted, filtered maps ("legs").

Sky fields X^a, a in (T, E, B); spin components _0X = T, _{+-2}X = -(E +- iB) (so that _{+-2}X(n) = Q +- iU).
Filtered fields Xbar = F_l X with F_l any 3x3 matrix per multipole (TEB basis), zero outside the multipole cuts.

  Leg(s, w):      A(n) = sum_a sum_lm w^a_l [_a Xbar]_lm  sY_lm(n)   any integer s; w = {a: w^a_l}, a in (0, 2, -2),
                                                                    w^a_l real or complex
  Term(A, B, h):  the spin S = s_A + s_B product map A(n) B(n), with spin-S coefficients
                  d_LM = int d^2n conj(SY_LM(n)) A(n) B(n), contributes h_L d_LM
  Estimator:      xbar_LM = sum_terms h_L d_LM  (unnormalized);  xhat = xbar / R_L.

All the standard lensing estimators (and anything else with separable weights) are of this form.
"""
from dataclasses import dataclass

import numpy as np

COMPS = (0, 2, -2)
_U = np.array([[1, 0, 0], [0, -1, -1j], [0, -1, 1j]])
_UI = np.array([[1, 0, 0], [0, -0.5, -0.5], [0, 0.5j, -0.5j]])   # inverse of _U, exact


def op_to_spin(M):
    """(nl, 3, 3) operator in the TEB basis -> spin basis (0, +2, -2)."""
    return np.einsum("ab,lbc,cd->lad", _U, M, _UI)


def cov_to_spin(C):
    """(nl, 3, 3) covariance <X X^dagger> in the TEB basis -> spin basis."""
    return np.einsum("ab,lbc,dc->lad", _U, C, _U.conj())


def teb_matrix(lmax, TT=None, EE=None, BB=None, TE=None):
    """(lmax + 1, 3, 3) symmetric matrix from spectra (missing ones are zero)."""
    M = np.zeros((lmax + 1, 3, 3))
    for (i, j), c in (((0, 0), TT), ((1, 1), EE), ((2, 2), BB), ((0, 1), TE)):
        if c is not None:
            M[:, i, j] = M[:, j, i] = np.asarray(c)[:lmax + 1]
    return M


@dataclass
class Leg:
    s: int
    w: dict


@dataclass
class Term:
    A: Leg
    B: Leg
    h: np.ndarray

    @property
    def S(self):
        return self.A.s + self.B.s


class Estimator:
    def __init__(self, terms, F):
        """terms: list of Term; F: (lmax + 1, 3, 3) filter in the TEB basis."""
        self.terms = list(terms)
        self.F = np.asarray(F)
        self.lmax = len(self.F) - 1
        self.Fs = op_to_spin(self.F)

    def cW(self, leg):
        """Kernel spectra of a leg on the unfiltered sky spin components: dict b -> w_l F^{a b}_l."""
        out = {}
        for ib, b in enumerate(COMPS):
            c = sum(np.asarray(w)[:self.lmax + 1] * self.Fs[:, COMPS.index(a), ib] for a, w in leg.w.items())
            if np.any(c != 0):
                out[b] = c
        return out


def conj_leg(s, cW):
    """Kernel spectra of the complex conjugate of a leg map: spin -s, components -c with (-1)^(c+s) conj."""
    return -s, {-c: (-1) ** (c + s) * np.conj(v) for c, v in cW.items()}


def lensing(lmax, Cw, F, fields="TEB", Lmax=None, curl=False, Cperp=None):
    """Estimator of the lensing potential (curl=True: of the curl potential) from the fields in `fields`
    ("T", "EB" = polarization, "TEB"), with weight spectra Cw ((lmax + 1, 3, 3), TEB basis; normally the gradient
    spectra) and filter F:

        xbar_LM = (a_L / 2) ([_1 V_+]_LM - [_-1 V_-]_LM),      a_L = sqrt(L(L+1)),
        V_+- = Tbar eth^+- T^w + (1/2) [conj(_2 Pbar) eth^+- _2 P^w + conj(_-2 Pbar) eth^+- _-2 P^w],   X^w = Cw Xbar,

    i.e. xbar = -div(sum_fields Xbar grad X^w) in harmonic space; with F the inverse covariance this is the GMV
    estimator, with diagonal F and fields restricted it is a Hu-Okamoto one.  For the curl potential the
    combination is -i (a_L / 2) ([_1 V_+]_LM + [_-1 V_-]_LM).

    Cperp: TEB matrix of perpendicular gradient spectra (spectra.matrices) to include in the weights, so that the
    weights match the non-perturbative response of FullSkyBiases(..., Cperp=Cperp): eth^+ and eth^- then act on
    X^w with Cw + i Cperp and Cw - i Cperp respectively (spin basis), for which N0 equals the response."""
    if fields not in ("T", "EB", "TEB"):
        raise ValueError(f"fields must be 'T', 'EB' or 'TEB', not {fields!r}")
    Lmax = 2 * lmax if Lmax is None else Lmax
    l = np.arange(lmax + 1.0)
    Cw = np.asarray(Cw)[:lmax + 1]
    tt, ee, bb, te = Cw[:, 0, 0], Cw[:, 1, 1], Cw[:, 2, 2], Cw[:, 0, 1]
    useT, useP = "T" in fields, "E" in fields
    one = np.ones(lmax + 1)
    # spin components of X^w = Cw Xbar as combinations of the components of Xbar
    Xw = {0: {0: tt * useT, 2: -0.5 * te * useP, -2: -0.5 * te * useP},
          2: {2: 0.5 * (ee + bb), -2: 0.5 * (ee - bb), 0: -te * useT},
          -2: {-2: 0.5 * (ee + bb), 2: 0.5 * (ee - bb), 0: -te * useT}}
    Xws = {1: Xw, -1: Xw}
    if Cperp is not None and np.any(Cperp):
        # X^w_s = sum_a [cov_to_spin(C) diag(1, 1/2, 1/2)]_{s a} Xbar_a; the perpendicular part enters with +i (eth^+) and -i (eth^-)
        mask = np.array([useT, useP, useP], float)
        Cp = cov_to_spin(np.asarray(Cperp)[:lmax + 1] * mask[:, None] * mask[None, :]) * np.array([1, 0.5, 0.5])
        Xws = {sg: {s: {a: Xw[s].get(a, 0) + sg * 1j * Cp[:, COMPS.index(s), COMPS.index(a)]
                        for a in COMPS} for s in COMPS} for sg in (1, -1)}
    aL = np.sqrt(np.arange(Lmax + 1.0) * np.arange(1, Lmax + 2.0))
    terms = []
    for sgn in (1, -1):
        h = (0.5 * aL if sgn == 1 else -0.5 * aL) if not curl else -0.5j * aL
        for s in ((0,) if useT else ()) + ((2, -2) if useP else ()):
            # eth  sY = sqrt((l-s)(l+s+1)) (s+1)Y;   ethbar sY = -sqrt((l+s)(l-s+1)) (s-1)Y
            d = np.sqrt(np.maximum((l - s) * (l + s + 1), 0)) if sgn == 1 else -np.sqrt(np.maximum((l + s) * (l - s + 1), 0))
            A = Leg(-s, {-s: one * (1.0 if s == 0 else 0.5)})        # conj(_s Xbar(n)) = _-s Xbar(n)
            B = Leg(s + sgn, {a: w * d for a, w in Xws[sgn][s].items() if np.any(w != 0)})
            terms.append(Term(A, B, h))
    return Estimator(terms, F)


def lensing_TT(lmax, cl_weight, F, Lmax=None):
    """Temperature estimator of the lensing potential (F: (lmax + 1, 3, 3) filter)."""
    return lensing(lmax, teb_matrix(lmax, TT=cl_weight), F, "T", Lmax)


def inverse_filter(Ctot, lmin, lmax_T, lmax_P, joint=True):
    """Inverse-covariance filter (lmax + 1, 3, 3) with multipole cuts: joint=True inverts the TEB matrix (GMV),
    joint=False filters T, E, B separately (Hu-Okamoto)."""
    Ctot = np.asarray(Ctot)
    n = len(Ctot)
    l = np.arange(n)
    okT, okP = (l >= lmin) & (l <= lmax_T), (l >= max(lmin, 2)) & (l <= lmax_P)
    F = np.zeros((n, 3, 3))
    tt, ee, bb, te = Ctot[:, 0, 0], Ctot[:, 1, 1], Ctot[:, 2, 2], Ctot[:, 0, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        both = okT & okP & joint & (tt * ee - te ** 2 > 0)
        det = np.where(both, tt * ee - te ** 2, 1.0)
        F[:, 0, 0] = np.where(both, ee / det, np.where(okT, 1 / tt, 0.0))
        F[:, 1, 1] = np.where(both, tt / det, np.where(okP, 1 / ee, 0.0))
        F[:, 0, 1] = F[:, 1, 0] = np.where(both, -te / det, 0.0)
        F[:, 2, 2] = np.where(okP, 1 / bb, 0.0)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)       # vanishing spectra: mode not used
