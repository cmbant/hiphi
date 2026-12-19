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


def mf_response_curved(C, F, Lmax, fields="TEB", ntheta=None):
    """(R^MF_L, T2_L, R^F_L), L = 0..Lmax, on the full sky: C the unlensed covariance ((lmax_unl + 1, 3, 3) TEB), F the
    inverse data covariance at phi = 0 ((lmax_dat + 1, 3, 3), zero outside the observed multipoles and fields).
    R^F is the response of the lensing estimator with weights C and filter F (FullSkyBiases)."""
    from .. import estimators as es
    from ..fullsky.biases import FullSkyBiases
    C = np.asarray(C, float)
    F = np.asarray(F, float)
    ld = len(F) - 1
    T2 = T2_curved(C, F, Lmax, fields, ntheta)
    x = es.lensing(ld, C[:ld + 1], F, fields, Lmax=Lmax)
    RF = np.zeros(Lmax + 1)
    r = np.real(np.asarray(FullSkyBiases(x, x, C[:ld + 1], C).response()))[:Lmax + 1]
    RF[:len(r)] = r
    return T2 - RF, T2, RF


# ---- flat sky: exact lattice sums by FFT correlations ----------------------------------------------------------

def _rot_parts():
    """R(D) = R0 + exp(2iD) Rp + exp(-2iD) Rm: rotation of (T, E, B) by the angle difference D (E + iB -> e^-2iD)."""
    R0 = np.diag([1.0, 0, 0]).astype(complex)
    Q = np.zeros((3, 3), complex)
    Q[1:, 1:] = 0.5 * np.array([[1, -1j], [1j, 1]])
    return ((0, R0), (2, Q), (-2, np.conj(Q)))


def _corr(A, B, n):
    """sum_k A(k) B(k - L) for all lattice L (n x n FFT ordering), A, B band-limited inside the n grid."""
    N = 2 * n
    idx = np.fft.fftfreq(n, 1.0 / n).astype(int) % N
    Ap = np.zeros((N, N), complex)
    Bp = np.zeros((N, N), complex)
    Ap[np.ix_(idx, idx)] = A
    Bp[np.ix_((-idx) % N, (-idx) % N)] = B                    # B~(q) = B(-q)
    c = np.fft.fft2(np.fft.ifft2(Ap) * np.fft.ifft2(Bp)) * N ** 2
    return c[np.ix_(idx, idx)]


def corr_trace(op, P, Q, poly):
    """sum_l1 tr[P(l1) R(phi_1 - phi_2) Q(l2) R^T] poly(L, l1, l2), l2 = l1 - L, for every lattice L of the flat operator
    `op`: P, Q per-mode (n, n, 3, 3) arrays, poly one of "11", "22", "12" for (L.l1)^2, (L.l2)^2, (L.l1)(L.l2)."""
    n = op.n
    lx, ly = op.lx, op.ly
    phi = np.arctan2(ly, lx)
    comps = (lx, ly)
    out = np.zeros((n, n), complex)
    parts = _rot_parts()
    for k, Rk in parts:
        for kp, Rkp in parts:
            # tr[P R_k Q R_k'^dag] e^{i(k - k')(phi1 - phi2)} = sum_cd (R_k'^dag P R_k)_dc Q_cd
            A = np.einsum("ji,xyjk,kl->xyil", np.conj(Rkp), P, Rk)       # R_k'^dag P R_k
            if not np.any(A) or not np.any(Q):
                continue
            ph1 = np.exp(1j * (k - kp) * phi)
            ph2 = np.exp(-1j * (k - kp) * phi)
            for c in range(3):
                for d in range(3):
                    a = A[..., d, c] * ph1
                    b = Q[..., c, d] * ph2
                    if not (np.any(a) and np.any(b)):
                        continue
                    for i in range(2):
                        for j in range(i, 2):
                            w = 1.0 if i == j else 2.0
                            Li, Lj = comps[i], comps[j]
                            if poly == "11":
                                out += w * Li * Lj * _corr(a * comps[i] * comps[j], b, n)
                            elif poly == "22":
                                out += w * Li * Lj * _corr(a, b * comps[i] * comps[j], n)
                            else:
                                out += 0.5 * w * Li * Lj * (_corr(a * comps[i], b * comps[j], n)
                                                            + _corr(a * comps[j], b * comps[i], n))
    return out


def mf_response_flat(op, C, F, fields="TEB"):
    """(R^MF, T2, R^F) on the lattice of the flat operator `op` (n x n arrays over L, FFT ordering): C the unlensed
    covariance ((lmax_unl + 1, 3, 3)), F the inverse data covariance at phi = 0 ((lmax_dat + 1, 3, 3)); spectra on the
    lattice as in wiener.PerMode.  Exact for the lattice sums (no interpolation in L), symmetrized over +-L."""
    from .wiener import PerMode
    idx = list(FIELDS[fields])
    def full(M, space):
        pm = PerMode(op, M, space, fields)
        t = pm.table[pm.idx]                                      # (n, n, nf, nf)
        out = np.zeros((op.n, op.n, 3, 3))
        out[np.ix_(np.arange(op.n), np.arange(op.n), idx, idx)] = t
        return out
    Cu, Fd, Cd = full(C, "unl"), full(F, "dat"), full(C, "dat")
    box2 = op.box ** 2
    lx, ly = op.lx, op.ly
    conv = corr_trace(op, Fd, Cu, "22")
    trFC = np.einsum("xyij,xyji->xy", Fd, Cd)
    Sxx, Sxy, Syy = (np.sum(trFC * a) for a in (lx * lx, lx * ly, ly * ly))
    diag = lx * lx * Sxx + 2 * lx * ly * Sxy + ly * ly * Syy
    T2 = (conv - diag) / box2
    CFC = np.einsum("xyij,xyjk,xykl->xyil", Cd, Fd, Cd)
    CF, FC = np.einsum("xyij,xyjk->xyik", Cd, Fd), np.einsum("xyij,xyjk->xyik", Fd, Cd)
    RF = 0.5 * (corr_trace(op, CFC, Fd, "11") + corr_trace(op, Fd, CFC, "22")
                - corr_trace(op, FC, FC, "12") - corr_trace(op, CF, CF, "12")) / box2
    sym = lambda a: 0.5 * (a + a[(-np.arange(op.n)) % op.n][:, (-np.arange(op.n)) % op.n])
    T2, RF = sym(T2).real, sym(RF).real
    return T2 - RF, T2, RF
