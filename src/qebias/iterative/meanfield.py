"""
Mean field of the MAP lensing posterior (qebias/dev/iterative_map_plan.md, Sec. 2.4).

The posterior gradient contains g^MF(phi) = grad (1/2) ln det Cov(phi), Cov = D(phi) C D(phi)^T + N.  On the full sky
(or a periodic box) with isotropic noise it vanishes at phi = 0, and to linear order in phi

    g^MF_LM = R^MF_L phi_LM,   R^MF_L = T2_L - R^F_L,

with R^F_L = (1/2) Tr(Cov0^-1 dCov Cov0^-1 dCov) per mode the Fisher information (the unnormalized response of the
optimal quadratic estimator with unlensed weights) and T2_L = (1/(2L+1)) Tr(Cov0^-1 dC~/dC^pp_L) the contraction of
the inverse covariance (on the observed multipoles) with the first-order change of the lensed covariance per unit
C^pp_L (unlensed multipoles to lmax_unl):

    dC~^{ss'}/dC^pp_L = conv - (L(L+1)(2L+1) / 16 pi) (2 l(l+1) - s^2 - s'^2) C^{ss'}_l,
    conv^{ss'}(beta) = (1/4) [a11 (xi^{s+1,s'+1}[u u C] + xi^{s-1,s'-1}[v v C]) - a1-1 (xi^{s+1,s'-1}[u v C] + ...)],

in spin components (s = 0, +-2; u_s(l) = sqrt((l - s)(l + s + 1)), v_s(l) = -sqrt((l + s)(l - s + 1)) the eth and
ethbar factors, a11, a1-1 the deflection correlation functions of a unit C^pp_L), evaluated as one Wigner transform.
"""
import numpy as np

from .. import wigner
from .wiener import FIELDS

# spin components (T, _2X, _-2X) = M (T, E, B):  _2X = -(E + iB)
_M = np.array([[1, 0, 0], [0, -1, -1j], [0, -1, 1j]])
_SPINS = (0, 2, -2)


def _to_spin(C):
    """(l, 3, 3) TEB covariance -> spin covariance <_sX _s'X*> = M C M^dag."""
    return np.einsum("ia,lab,jb->lij", _M, C, np.conj(_M))


def _inv_to_spin(F):
    """(l, 3, 3) TEB inverse-covariance-like weight -> F' with tr(F' C_spin) = tr(F C):  F' = M^-dag F M^-1."""
    Mi = np.linalg.inv(_M)
    return np.einsum("ai,lab,bj->lij", np.conj(Mi), F, Mi)


def _eth(l, s):
    return np.sqrt(np.maximum((l - s) * (l + s + 1.0), 0.0))


def _ethbar(l, s):
    return -np.sqrt(np.maximum((l + s) * (l - s + 1.0), 0.0))


def T2_curved(C, F, Lmax, fields="TEB", ntheta=None):
    """T2_L, L = 0..Lmax, for unlensed covariance C ((lmax_unl + 1, 3, 3) TEB) and inverse covariance F ((lmax_dat + 1,
    3, 3), zero outside the observed multipoles and fields)."""
    idx = list(FIELDS[fields])
    C = np.zeros((len(C), 3, 3)) + _restrict(np.asarray(C, float), idx)
    F = np.zeros((len(F), 3, 3)) + _restrict(np.asarray(F, float), idx)
    lu, ld = len(C) - 1, len(F) - 1
    Cs, Fs = _to_spin(C), _inv_to_spin(F)
    lC, lF = np.arange(lu + 1.0), np.arange(ld + 1.0)
    n = ntheta or (lu + ld + Lmax) // 2 + 2
    mu, w = wigner.gl_unit(n)
    th = np.arccos(mu)
    G1 = np.zeros(n, complex)
    G2 = np.zeros(n, complex)
    diag = 0.0
    for i, s in enumerate(_SPINS):
        for j, sp in enumerate(_SPINS):
            f = Fs[:, j, i]                           # F'^{s' s}
            c = Cs[:, i, j]
            if not (np.any(f) and np.any(c)):
                continue
            xf = wigner.wig(f, th, s, sp)
            us, vs = _eth(lC, s), _ethbar(lC, s)
            usp, vsp = _eth(lC, sp), _ethbar(lC, sp)
            G1 += xf * (wigner.wig(us * usp * c, th, s + 1, sp + 1) + wigner.wig(vs * vsp * c, th, s - 1, sp - 1))
            G2 += xf * (wigner.wig(us * vsp * c, th, s + 1, sp - 1) + wigner.wig(vs * usp * c, th, s - 1, sp + 1))
            m = min(ld, lu)
            ll = lF[:m + 1]
            diag += np.sum((2 * ll + 1) * f[:m + 1] * c[:m + 1] * (2 * ll * (ll + 1) - s * s - sp * sp))
    L = np.arange(Lmax + 1.0)
    conv = (np.pi / 2) * L * (L + 1) * (wigner.wigc(w * G1, th, 1, 1, Lmax) - wigner.wigc(w * G2, th, 1, -1, Lmax))
    out = conv - L * (L + 1) / (16 * np.pi) * diag
    return np.real(out)


def _restrict(M, idx):
    out = np.zeros_like(M)
    for i in idx:
        for j in idx:
            out[:, i, j] = M[:, i, j]
    return out
