"""
Mean field of the MAP lensing posterior (Hirata & Seljak 2003; Carron & Lewis 2017).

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

This is the mean field near phi = 0 only.  The best linear approximation of g^MF in the mean square over an ensemble
of phi is R_L = <g_L phi_L^*> / <|phi_L|^2>; for Gaussian phi (Stein's lemma) it is the ensemble mean of the Hessian of
(1/2) ln det Cov(phi), or R_L = 2/(2L+1) dPhi/dC^pp_L with Phi[C^pp] = <(1/2) ln det Cov(phi)>.  Conversely, the
gradient of Phi evaluated at the power spectrum of phi itself is R_L phi_LM, so Phi is a rotationally invariant
objective that needs no assumed amplitude of phi (MeanFieldFunctional).

Cov(phi) is the covariance at KNOWN phi: lensing B modes predictable from the measured E are not noise.  For E -> B
the average is the deterministic equivalent of ln det(N + M C M^T) for a known random matrix M of variance profile
K_ll' (E at l' scattered into B at l by the lenses, linear in C^pp):

    Phi_B = (1/2) sum_l' (2l'+1) ln det[1 + C (N^-1 + s)]_l' + (1/2) sum_l (2l+1) [ln(1 + b_l/N^B_l) - b_l/(N^B_l + b_l)],
    b_l   = sum_l' K_ll' C^res_l'                     (lensing B modes not predictable from the data),
    s_l'  = sum_l (2l+1)/(2l'+1) K_ll' / (N^B_l + b_l)     (information on E in the B data),
    C^res = [C^-1 + N^-1 + s]^-1                      (T, E given all the data; N^-1 = 0 beyond lmax),

After substituting s(b, K), Phi_B is stationary in b at the fixed point. The explicit derivative through K gives
dPhi_B/dC^pp. E -> E and T -> T scattering and the lensing of an unlensed B spectrum are left at quadratic order.
"""
import ducc0
import numpy as np

from .. import wigner
from .harmonic import FIELDS, PerMode, _apply_D
from .wiener import compact_warm_start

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


def T2_curved(C, F, Lmax, fields="TEB", ntheta=None, curl=False):
    """T2_L, L = 0..Lmax, for unlensed covariance C ((lmax_unl + 1, 3, 3) TEB) and inverse covariance F ((lmax_dat + 1,
    3, 3), zero outside the observed multipoles and fields); curl=True computes the curl potential Omega counterpart."""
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
    # When TB = BT = EB = BE = 0 (standard TEB), spin-conjugate pairs (s, sp) and (-s, -sp) give identical
    # contributions, halving the Wigner transforms.
    standard = not (np.any(C[:, 0, 2]) or np.any(C[:, 2, 0]) or np.any(C[:, 1, 2]) or np.any(C[:, 2, 1])
                    or np.any(F[:, 0, 2]) or np.any(F[:, 2, 0]) or np.any(F[:, 1, 2]) or np.any(F[:, 2, 1]))
    pairs = [((0, 0), 1.0), ((1, 1), 2.0), ((1, 2), 2.0), ((0, 1), 2.0), ((1, 0), 2.0)] if standard else [
        ((i, j), 1.0) for i in range(3) for j in range(3)
    ]
    for (i, j), mult in pairs:
        s, sp = _SPINS[i], _SPINS[j]
        f = Fs[:, j, i]                               # F'^{s' s}
        c = Cs[:, i, j]
        if not (np.any(f) and np.any(c)):
            continue
        xf = wigner.wig(f, th, s, sp)
        us, vs = _eth(lC, s), _ethbar(lC, s)
        usp, vsp = _eth(lC, sp), _ethbar(lC, sp)
        G1 += mult * xf * (wigner.wig(us * usp * c, th, s + 1, sp + 1) + wigner.wig(vs * vsp * c, th, s - 1, sp - 1))
        G2 += mult * xf * (wigner.wig(us * vsp * c, th, s + 1, sp - 1) + wigner.wig(vs * usp * c, th, s - 1, sp + 1))
        m = min(ld, lu)
        ll = lF[:m + 1]
        diag += mult * np.sum((2 * ll + 1) * f[:m + 1] * c[:m + 1] * (2 * ll * (ll + 1) - s * s - sp * sp))
    L = np.arange(Lmax + 1.0)
    sg = 1.0 if curl else -1.0
    conv = (np.pi / 2) * L * (L + 1) * (wigner.wigc(w * G1, th, 1, 1, Lmax) + sg * wigner.wigc(w * G2, th, 1, -1, Lmax))
    out = conv - L * (L + 1) / (16 * np.pi) * diag
    return np.real(out)


def _restrict(M, idx):
    out = np.zeros_like(M)
    for i in idx:
        for j in idx:
            out[:, i, j] = M[:, i, j]
    return out


def mf_response_curved(C, F, Lmax, fields="TEB", ntheta=None, curl=False):
    """(R^MF_L, T2_L, R^F_L), L = 0..Lmax, on the full sky: C the unlensed covariance ((lmax_unl + 1, 3, 3) TEB), F the
    inverse data covariance at phi = 0 ((lmax_dat + 1, 3, 3), zero outside the observed multipoles and fields).
    R^F is the response of the lensing (or curl when curl=True) estimator with weights C and filter F (FullSkyBiases)."""
    from .. import estimators as es
    from ..fullsky.biases import FullSkyBiases
    C = np.asarray(C, float)
    F = np.asarray(F, float)
    ld = len(F) - 1
    T2 = T2_curved(C, F, Lmax, fields, ntheta, curl=curl)
    x = es.lensing(ld, C[:ld + 1], F, fields, Lmax=Lmax, curl=curl)
    RF = np.zeros(Lmax + 1)
    r = np.real(np.asarray(FullSkyBiases(x, x, C[:ld + 1], C, Lmax=Lmax).response(
        field="curl" if curl else "lens")))[:Lmax + 1]
    RF[:len(r)] = r
    return T2 - RF, T2, RF


class _ScatterEB:
    """First-order lensing scattering of E at l' <= lu into B at l <= ld by lenses of spectrum clpp (and curl cloo),
    a = lenses(clpp, cloo): forward(C, a)_l = sum_l' K_ll' C_l' and its transpose adjoint(f, a)_l' =
    sum_l (2l+1)/(2l'+1) K_ll' f_l, as Wigner transforms (transposes of each other to round-off)."""

    def __init__(self, ld, lu, Lmax):
        self.ld, self.lu, self.Lmax = int(ld), int(lu), int(Lmax)
        mu, self.w = wigner.gl_unit((self.lu + self.ld + self.Lmax) // 2 + 2)
        self.th = np.arccos(mu)
        # C^BB = (C^{2,2} - C^{2,-2}) / 2 for E alone; the l factors of the spins 2 + 1 and 2 - 1 of E, squared and multiplied
        l = np.arange(self.lu + 1.0)
        u, v = _eth(l, 2), _ethbar(l, 2)
        self.u2, self.v2, self.uv = u * u, v * v, 2 * u * v

    def lenses(self, clpp, cloo=None):
        """The correlation functions of the deflection components (returned, not kept: threads may share self)."""
        L = np.arange(self.Lmax + 1.0)
        f = L * (L + 1)
        c = [np.asarray(clpp, float), 0.0 if cloo is None else np.asarray(cloo, float)]
        return (wigner.wig(f * (c[0] + c[1]), self.th, 1, 1), wigner.wig(f * (c[0] - c[1]), self.th, 1, -1))

    def forward(self, C, a):
        (d11, d31), (d1m, d3m) = wigner.wig_pairs([self.v2 * C, self.uv * C], self.th, (1, 3), 1)
        (d33,), (d33m,) = wigner.wig_pairs([self.u2 * C], self.th, (3,), 3)
        return np.pi / 4 * wigner.wigc_pairs(self.w * (a[0] * (d33 + d11) - a[1] * d31), self.w * (a[0] * d3m - a[1] * (d33m + d1m)),
                                             self.th, (2,), 2, self.ld)[0]

    def adjoint(self, F, a):
        (x,), (y,) = self.w * wigner.wig_pairs([np.asarray(F, float)], self.th, (2,), 2)
        c11, c31 = wigner.wigc_pairs([a[0] * x, -a[1] * x], [-a[1] * y, a[0] * y], self.th, (1, 3), 1, self.lu)
        c33, = wigner.wigc_pairs(a[0] * x, -a[1] * y, self.th, (3,), 3, self.lu)
        return np.pi / 4 * (self.u2 * c33 + self.v2 * c11 + self.uv * c31)


class MeanFieldError(RuntimeError):
    """The finite-phi mean field has no solution that converges (lenses that are far too large)"""


class MeanFieldFunctional:
    """Phi_B[C^pp] (module docstring) beyond quadratic order in phi: the correction to (1/2) phi^T R^MF phi, with
    R^MF the phi = 0 response of mf_response_curved, for lenses of finite amplitude.

    C: unlensed covariance ((lmax_unl + 1, 3, 3) TEB); Ninv: inverse noise ((lmax_dat + 1, 3, 3)); Lmax: band of the
    lenses.  Calling it with the power spectra C^pp (and C^oo of a curl potential) returns (dPhi, dR, dR_curl):
    dPhi = Phi_B[C^pp] - Phi_B[0] - (1/2) sum_L (2L+1) R_B[0]_L C^pp_L and dR_L = R_B[C^pp]_L - R_B[0]_L =
    (2/(2L+1)) d dPhi / dC^pp_L (dR_curl the same for C^oo, None without it).  active is False, and the correction
    zero, unless both E and B are observed."""

    def __init__(self, C, Ninv, Lmax, fields="TEB"):
        idx = list(FIELDS[fields])
        C, Ninv = _restrict(np.asarray(C, float), idx), _restrict(np.asarray(Ninv, float), idx)
        self.Lmax, lu, ld = int(Lmax), len(C) - 1, len(Ninv) - 1
        self.active = "E" in fields and "B" in fields and bool(np.any(Ninv[:, 2, 2] > 0))
        if not self.active:
            return
        if np.any(C[:, :2, 2]) or np.any(Ninv[:, :2, 2]):
            raise ValueError("the finite-phi mean field needs a parity-invariant model (TB = EB = 0)")
        self.nb = Ninv[:, 2, 2] / (1 + C[:ld + 1, 2, 2] * Ninv[:, 2, 2])  # an unlensed B spectrum adds to the noise
        self.C2 = C[:, :2, :2]
        self.te = np.zeros((lu + 1, 2, 2))
        self.te[:ld + 1] = Ninv[:, :2, :2]
        self.wd, self.wu = 2 * np.arange(ld + 1.0) + 1, 2 * np.arange(lu + 1.0) + 1
        self.K = _ScatterEB(ld, lu, Lmax)
        self._R0 = {}
        self._ld0 = self._logdet(np.zeros(lu + 1))
        self._res0 = self._cres(np.zeros(lu + 1))

    def _m(self, s):
        A = self.te.copy()
        A[:, 1, 1] += s
        return np.eye(2) + A @ self.C2

    def _cres(self, s):
        return (self.C2 @ np.linalg.inv(self._m(s)))[:, 1, 1]

    def _logdet(self, s):
        return np.linalg.slogdet(self._m(s))[1]

    def _response(self, cres, inv_r, curl):
        C, F = np.zeros((len(cres), 3, 3)), np.zeros((len(inv_r), 3, 3))
        C[:, 1, 1], F[:, 2, 2] = cres, inv_r
        return T2_curved(C, F, self.Lmax, "EB", curl=curl)

    def _response0(self, curl):
        if curl not in self._R0:
            self._R0[curl] = self._response(self._res0, self.nb, curl)
        return self._R0[curl]

    def __call__(self, clpp, cloo=None, tol=1e-9, maxiter=500):
        zero = np.zeros(self.Lmax + 1)
        if not self.active:
            return 0.0, zero, None if cloo is None else zero.copy()
        a = self.K.lenses(clpp, cloo)
        s, nb = np.zeros(len(self.C2)), self.nb
        for _ in range(int(maxiter)):
            b = np.maximum(self.K.forward(self._cres(s), a), 0)
            new = np.maximum(self.K.adjoint(nb / (1 + nb * b), a), 0)
            err = np.max(np.abs(new - s) * self.C2[:, 1, 1] / (1 + new * self.C2[:, 1, 1]))
            s = new                                                  # an increasing map: monotonic convergence from s = 0
            if err < tol:
                break
        else:
            raise MeanFieldError("the finite-phi mean-field equations did not converge")
        cres = self._cres(s)
        b = np.maximum(self.K.forward(cres, a), 0)
        inv_r = nb / (1 + nb * b)
        phi = 0.5 * np.sum(self.wu * (self._logdet(s) - self._ld0)) + 0.5 * np.sum(
            self.wd * (np.log1p(nb * b) - inv_r * b))
        w = 0.5 * (2 * np.arange(self.Lmax + 1.0) + 1)
        R0 = self._response0(False)
        dR = self._response(cres, inv_r, False) - R0
        phi -= np.sum(w * R0 * clpp)
        if cloo is None:
            return phi, dR, None
        R0c = self._response0(True)
        return phi - np.sum(w * R0c * cloo), dR, self._response(cres, inv_r, True) - R0c


# ---- flat sky: exact lattice sums by FFT correlations ----------------------------------------------------------

def _rot_parts():
    """R(D) = R0 + exp(2iD) Rp + exp(-2iD) Rm: rotation of (T, E, B) by the angle difference D (E + iB -> e^-2iD)."""
    R0 = np.diag([1.0, 0, 0]).astype(complex)
    Q = np.zeros((3, 3), complex)
    Q[1:, 1:] = 0.5 * np.array([[1, -1j], [1j, 1]])
    return ((0, R0), (2, Q), (-2, np.conj(Q)))


def _pad_ifft(A, N, n, p, q, nthreads, flip=False):
    """Zero-pad (n, n) FFT array A into (N, N) (optionally k -> -k) and return N^2 * ifft2(A) via ducc0."""
    buf = np.zeros((N, N), np.complex128)
    if not flip:
        buf[:p, :p] = A[:p, :p]
        if q:
            buf[:p, -q:] = A[:p, -q:]
            buf[-q:, :p] = A[-q:, :p]
            buf[-q:, -q:] = A[-q:, -q:]
    else:
        nidx = (-np.fft.fftfreq(n, 1.0 / n).astype(int)) % N
        buf[np.ix_(nidx, nidx)] = A
    return ducc0.fft.c2c(buf, axes=(0, 1), forward=False, inorm=0, nthreads=nthreads)


def _gather_r2c(Rh, n, N, p, q):
    """Extract (n, n) modes from an (N, N//2 + 1) r2c transform of a real map (N >= 2n)."""
    out = np.empty((n, n), np.complex128)
    out[:p, :p] = Rh[:p, :p]
    if q:
        out[-q:, :p] = Rh[-q:, :p]
        neg_pos = (-np.arange(p)) % N
        neg_neg = (-np.arange(N - q, N)) % N
        ky_pos = np.arange(q, 0, -1)
        out[:p, -q:] = np.conj(Rh[neg_pos][:, ky_pos])
        out[-q:, -q:] = np.conj(Rh[neg_neg][:, ky_pos])
    return out


def _corr(A, B, n, nthreads=1):
    """sum_k A(k) B(k - L) for all lattice L (n x n FFT ordering), A, B band-limited inside the n grid."""
    N = 2 * n
    p, q = (n + 1) // 2, n // 2
    fa = _pad_ifft(A, N, n, p, q, nthreads, flip=False)
    fb = _pad_ifft(B, N, n, p, q, nthreads, flip=True)
    c = ducc0.fft.c2c(fa * fb, axes=(0, 1), forward=True, inorm=0, nthreads=nthreads) / (N * N)
    out = np.empty((n, n), np.complex128)
    out[:p, :p] = c[:p, :p]
    if q:
        out[:p, -q:] = c[:p, -q:]
        out[-q:, :p] = c[-q:, :p]
        out[-q:, -q:] = c[-q:, -q:]
    return out


def corr_trace(op, P, Q, poly, curl=False):
    """sum_l1 tr[P(l1) R(phi_1 - phi_2) Q(l2) R^T] poly(L, l1, l2), l2 = l1 - L, for every lattice L of the flat operator
    `op`: P, Q per-mode (n, n, 3, 3) arrays, poly one of "11", "22", "12" for (L.l1)^2, (L.l2)^2, (L.l1)(L.l2)
    (with L replaced by L_perp = (-Ly, Lx) when curl=True)."""
    n = op.n
    N = 2 * n
    p, q = (n + 1) // 2, n // 2
    nt = op.nthreads
    lx, ly = op.lx, op.ly
    phi = np.arctan2(ly, lx)
    comps = (lx, ly)
    Lcomps = (-ly, lx) if curl else (lx, ly)
    # Fast spin-basis path when P, Q are real and have no TB/BT/EB/BE entries (the standard TEB case):
    # tr[P R Q R^T] = P_TT Q_TT + (1/2)(P_EE + P_BB)(Q_EE + Q_BB)
    #               + Re[(P_TE Q_ET + P_ET Q_TE) e^{2i(phi1-phi2)}]
    #               + (1/2) Re[(P_EE - P_BB)(Q_EE - Q_BB) e^{4i(phi1-phi2)}],
    # accumulated in real space into 3 real buffers (only 3 final r2c FFTs).
    standard = (not (np.iscomplexobj(P) or np.iscomplexobj(Q))
                and not (np.any(P[..., 0, 2]) or np.any(P[..., 2, 0]) or np.any(P[..., 1, 2]) or np.any(P[..., 2, 1])
                         or np.any(Q[..., 0, 2]) or np.any(Q[..., 2, 0]) or np.any(Q[..., 1, 2]) or np.any(Q[..., 2, 1])))
    if standard:
        e2 = np.exp(2j * phi)
        e4 = e2 * e2
        pairs = []
        if np.any(P[..., 0, 0]) and np.any(Q[..., 0, 0]):
            pairs.append((P[..., 0, 0], Q[..., 0, 0], 1.0))
        p_plus, q_plus = P[..., 1, 1] + P[..., 2, 2], Q[..., 1, 1] + Q[..., 2, 2]
        if np.any(p_plus) and np.any(q_plus):
            pairs.append((p_plus, q_plus, 0.5))
        p_minus, q_minus = P[..., 1, 1] - P[..., 2, 2], Q[..., 1, 1] - Q[..., 2, 2]
        if np.any(p_minus) and np.any(q_minus):
            pairs.append((p_minus * e4, q_minus * np.conj(e4), 0.5))
        if np.any(P[..., 0, 1]) and np.any(Q[..., 1, 0]):
            pairs.append((P[..., 0, 1] * e2, Q[..., 1, 0] * np.conj(e2), 1.0))
        if np.any(P[..., 1, 0]) and np.any(Q[..., 0, 1]):
            pairs.append((P[..., 1, 0] * e2, Q[..., 0, 1] * np.conj(e2), 1.0))
        acc = [np.zeros((N, N), np.float64) for _ in range(3)]
        ij_list = ((0, 0), (0, 1), (1, 1))
        for a, b, scale in pairs:
            if poly == "22":
                fa = _pad_ifft(a, N, n, p, q, nt, flip=False)
                for idx_ij, (i, j) in enumerate(ij_list):
                    fb = _pad_ifft(b * comps[i] * comps[j], N, n, p, q, nt, flip=True)
                    acc[idx_ij] += scale * np.real(fa * fb)
            elif poly == "11":
                fb = _pad_ifft(b, N, n, p, q, nt, flip=True)
                for idx_ij, (i, j) in enumerate(ij_list):
                    fa = _pad_ifft(a * comps[i] * comps[j], N, n, p, q, nt, flip=False)
                    acc[idx_ij] += scale * np.real(fa * fb)
            else:
                fax = _pad_ifft(a * lx, N, n, p, q, nt, flip=False)
                fay = _pad_ifft(a * ly, N, n, p, q, nt, flip=False)
                fbx = _pad_ifft(b * lx, N, n, p, q, nt, flip=True)
                fby = _pad_ifft(b * ly, N, n, p, q, nt, flip=True)
                acc[0] += scale * np.real(fax * fbx)
                acc[1] += 0.5 * scale * np.real(fax * fby + fay * fbx)
                acc[2] += scale * np.real(fay * fby)
        out = np.zeros((n, n), np.complex128)
        invN2 = 1.0 / (N * N)
        wLs = (ly * ly, -2.0 * lx * ly, lx * lx) if curl else (lx * lx, 2.0 * lx * ly, ly * ly)
        for idx_ij, wL in enumerate(wLs):
            Rh = ducc0.fft.r2c(acc[idx_ij], axes=(0, 1), forward=True, inorm=0, nthreads=nt)
            out += wL * _gather_r2c(Rh, n, N, p, q) * invN2
        return out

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
                            Li, Lj = Lcomps[i], Lcomps[j]
                            if poly == "11":
                                out += w * Li * Lj * _corr(a * comps[i] * comps[j], b, n, nt)
                            elif poly == "22":
                                out += w * Li * Lj * _corr(a, b * comps[i] * comps[j], n, nt)
                            else:
                                out += 0.5 * w * Li * Lj * (_corr(a * comps[i], b * comps[j], n, nt)
                                                            + _corr(a * comps[j], b * comps[i], n, nt))
    return out


def mf_response_flat(op, C, F, fields="TEB", Ninv=None, curl=False):
    """(R^MF, T2, R^F) on the lattice of the flat operator `op` (n x n arrays over L, FFT ordering): C the unlensed
    covariance ((lmax_unl + 1, 3, 3)), F the inverse data covariance at phi = 0 ((lmax_dat + 1, 3, 3), or an (n, n, 3,
    3) per-mode lattice array); spectra on the lattice as in harmonic.PerMode.  When `Ninv` ((lmax_dat + 1, 3, 3)) is
    given, the per-mode inverse covariance F on the lattice is formed directly from the interpolated C and Ninv
    (matching WienerFilter exactly even across step discontinuities where lmin_P != lmin or lmax_T != lmax_P).  Exact
    for the lattice sums (no interpolation in L), symmetrized over +-L.  curl=True computes the curl potential Omega
    counterpart."""
    idx = list(FIELDS[fields])

    def full(M, space):
        pm = PerMode(op, M, space, fields)
        t = pm.table[pm.idx]                                      # (n, n, nf, nf)
        out = np.zeros((op.n, op.n, 3, 3))
        out[np.ix_(np.arange(op.n), np.arange(op.n), idx, idx)] = t
        return out
    Cu = full(C, "unl")
    Cd = Cu * op.band_dat[..., None, None]
    if Ninv is not None:
        pm_c = PerMode(op, C, "unl", fields)
        pm_n = PerMode(op, Ninv, "dat", fields)
        # F_k = Ninv_k (I + C_k Ninv_k)^-1 per lattice mode (exact on cut modes and across T/P cut boundaries)
        eye = np.eye(pm_c.nf)
        Ft = np.einsum("kij,kjl->kil", pm_n.table,
                       np.linalg.inv(eye + np.einsum("kij,kjl->kil", pm_c.table, pm_n.table)))
        Fd = np.zeros((op.n, op.n, 3, 3))
        Fd[np.ix_(np.arange(op.n), np.arange(op.n), idx, idx)] = Ft[pm_c.idx]
    elif np.asarray(F).ndim == 4:
        Fd = np.asarray(F, float)
    else:
        Fd = full(F, "dat")
    box2 = op.box ** 2
    lx, ly = op.lx, op.ly
    conv = corr_trace(op, Fd, Cu, "22", curl=curl)
    trFC = np.einsum("xyij,xyji->xy", Fd, Cd)
    Sxx, Sxy, Syy = (np.sum(trFC * a) for a in (lx * lx, lx * ly, ly * ly))
    if curl:
        diag = ly * ly * Sxx - 2 * lx * ly * Sxy + lx * lx * Syy
    else:
        diag = lx * lx * Sxx + 2 * lx * ly * Sxy + ly * ly * Syy
    T2 = (conv - diag) / box2
    CFC = np.einsum("xyij,xyjk,xykl->xyil", Cd, Fd, Cd)
    FC = np.einsum("xyij,xyjk->xyik", Fd, Cd)
    # For symmetric isotropic C and F: corr_trace(CFC, Fd, "11") == corr_trace(Fd, CFC, "22")
    # and corr_trace(CF, CF, "12") == corr_trace(FC, FC, "12") by l1 <-> -l2.
    RF = (corr_trace(op, Fd, CFC, "22", curl=curl) - corr_trace(op, FC, FC, "12", curl=curl)) / box2
    sym = lambda a: 0.5 * (a + a[(-np.arange(op.n)) % op.n][:, (-np.arange(op.n)) % op.n])
    T2, RF = sym(T2).real, sym(RF).real
    return T2 - RF, T2, RF


# ---- Monte Carlo mean field (for masked / anisotropic noise, and validation of the analytic response) ----------

def _draw_white_unl(op, nf, rng):
    """Unit-variance Gaussian white harmonic vector z (<z, z'> = I for op.dot) in the unlensed space of `op`."""
    if np.issubdtype(op.ells("unl").dtype, np.integer):
        from ..maps import packed_index
        _, m = packed_index(int(op.lmax_unl))
        z = rng.standard_normal((nf, len(m))) + 1j * rng.standard_normal((nf, len(m)))
        z = np.where(m == 0, np.sqrt(2.0) * z.real, z) / np.sqrt(2.0)
        return z
    return _draw_white_flat(op, nf, rng) * op.band_unl


def _draw_white_flat(op, nf, rng):
    """White Fourier modes on the box before projecting to a specific space."""
    from ..flatsky.maps import _unfold_r2c
    n, box = op.n, op.box
    raw = rng.standard_normal((nf, n, n))
    half = ducc0.fft.r2c(raw, axes=(-2, -1), forward=True, inorm=0, nthreads=op.nthreads) * (box / n)
    return _unfold_r2c(half, n)


def _iso_f0_obs(wf):
    """Isotropic phi = 0 inverse covariance PerMode at the observed-sky noise density of wf.noise."""
    op, fields = wf.op, wf.fields
    spec = wf.noise.mean_Ninv_spec("obs")
    if hasattr(op, "box") and not wf.noise.is_isotropic:
        # FlatPixelNoise interpolates the beam before applying it twice. Its mean precision is diagonal.
        root = PerMode(op, np.sqrt(spec), "dat", fields)
        Ninv_obs = root._new(root.table ** 2)
    else:
        Ninv_obs = PerMode(op, spec, "dat", fields)
    # Extract C on dat space from wf.C
    if np.issubdtype(op.ells("dat").dtype, np.integer):
        Cd_tab = wf.C.table[:int(op.lmax_dat) + 1]
    else:
        Cd_tab = wf.C.table * op.band_dat.ravel()[:, None, None]
    eye = np.eye(Ninv_obs.nf)
    Ft = np.einsum("kij,kjl->kil", Ninv_obs.table,
                   np.linalg.inv(eye + np.einsum("kij,kjl->kil", Cd_tab, Ninv_obs.table)))
    return Ninv_obs._new(Ft)


def _stream(seed, tag):
    """The random numbers of one purpose (tag) for a seed, independent of those of the same seed for others (e.g. simulate, which has no
    tag).  A Generator or BitGenerator is used as it is, and advanced."""
    if isinstance(seed, np.random.SeedSequence):
        seed = np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, tag), pool_size=seed.pool_size)
    elif seed is not None and not isinstance(seed, (np.random.Generator, np.random.BitGenerator)):
        seed = [*np.atleast_1d(seed), tag]
    return np.random.default_rng(seed)


class MCMeanField:
    """Monte Carlo mean-field evaluator with common random numbers across deflections.

    Supported estimators (all strictly unbiased for g^MF(phi) = grad (1/2) ln det Cov(phi)):
      * "sig_cv" (default): signal-only Carron & Lewis estimator g^QD(phi; Xbar(M X), X) minus the zero-mean
        isotropic control variate g^QD(0; f_sky F0_obs X, X); eliminates B-mode noise variance, cuts the
        variance from a mask by 2-4, and vanishes up to solve accuracy at phi = 0 when the reference matches
        the observation (uniform depth, isotropic Stokes weights and exact quadrature). For temperature alone
        "std" has less noise at low L.
      * "sig": signal-only g^QD(phi; Xbar(M X), X) without control variate.
      * "std": standard full-data g^QD(phi; Xbar(M X + n), X_WF(M X + n)).
      * "noi": noise-only g^QD(phi; B^T P^T N_pix^-1 n, X_WF(n))."""

    def __init__(self, op, wf, Lmax, n_sims=20, seed=0, method="sig_cv", curl=False):
        if method not in ("sig_cv", "sig", "std", "noi"):
            raise ValueError("method must be 'sig_cv', 'sig', 'std' or 'noi'")
        if int(n_sims) < 1:
            raise ValueError("n_sims must be >= 1")
        self.op = op
        self.wf = wf
        self.Lmax = int(Lmax)
        self.n_sims = int(n_sims)
        self.method = method
        self.curl = bool(curl)
        self.curved = np.issubdtype(op.ells("dat").dtype, np.integer)
        rng = _stream(seed, 0x6d66)
        nf = len(FIELDS[wf.fields])
        self.Xs = [wf.S(_draw_white_unl(op, nf, rng)) for _ in range(self.n_sims)] if method != "noi" else None
        self.ns = [wf.noise.simulate_noise(rng) for _ in range(self.n_sims)] if method in ("std", "noi") else None
        self.u_list = [None] * self.n_sims
        # Zero-deflection state and cached isotropic control-variate gradients (independent of phi)
        if self.curved:
            self._st0 = op.deflection(np.zeros((self.Lmax + 1) * (self.Lmax + 2) // 2, complex))
        else:
            self._st0 = op.deflection(np.zeros((op.n, op.n), complex))
        self._F0_obs = _iso_f0_obs(wf) if method == "sig_cv" else None
        self._g_cvs = None

    def _x_dat(self, x_unl):
        if self.curved:
            from .operators import _cut
            ld = int(self.op.lmax_dat)
            return np.stack([_cut(a, ld) for a in x_unl])
        return x_unl * self.op.band_dat

    def _cv_xbar(self, X):
        return self.wf.noise.fsky * self._F0_obs(self._x_dat(X))

    def _ensure_g_cvs(self):
        if self._g_cvs is None:
            self._g_cvs = [self.op.grad_qd(self._st0, self.wf.unstack(self._cv_xbar(X)),
                                           self.wf.unstack(X), self.Lmax) for X in self.Xs]
        return self._g_cvs

    def evaluate(self, st=None, cg_tol=1e-6, cg_maxiter=200, cg_method=None, warm_start=True):
        """Return (g_mf, info) at deflection state `st` (pass st=None for phi = 0).  When curl=True, g_mf is the
        tuple (g_mf_phi, g_mf_Omega); info['split'] carries the means of two equal halves (the first 2 (n_sims // 2) simulations) when n_sims >= 2."""
        import time
        t0 = time.time()
        op, wf, noise = self.op, self.wf, self.wf.noise
        is_zero = (st is None) or bool(st.get("is_zero", False))
        st_grad = self._st0 if is_zero else st
        st_wf = None if is_zero else st
        gs, gcs = [], []
        cg_iters = []
        cg_bad = 0

        def _record(gp_gc):
            gs.append(gp_gc[0])
            if self.curl:
                gcs.append(gp_gc[1])

        # Fast batched phi = 0 path for curved pixel noise with ring-block preconditioners:
        # solves all n_sims right-hand sides through batched HODLR applies + parallel SHTs,
        # and for signal-only estimators ("sig", "sig_cv") avoids allocating pixel maps d_sim.
        if is_zero and self.n_sims > 1 and wf.can_batch_zero(cg_method):
            if self.method in ("sig", "sig_cv"):
                dx_list = [_apply_D(op, None, X, wf.fields, grad_only_P=wf._zero_B) for X in self.Xs]
                sols = wf.solve_zero_batch(dx_list, is_harm_signal=True, tol=cg_tol, maxiter=cg_maxiter,
                                           method=cg_method)
                for k, (X, (_, xbar, u, info)) in enumerate(zip(self.Xs, sols)):
                    if self.method == "sig_cv":
                        g = op.grad_qd(st_grad, wf.unstack(xbar - self._cv_xbar(X)), wf.unstack(X), self.Lmax)
                    else:
                        g = op.grad_qd(st_grad, wf.unstack(xbar), wf.unstack(X), self.Lmax)
                    if warm_start and u is not None:
                        self.u_list[k] = compact_warm_start(u)
                    cg_iters.append(info["iters"])
                    if not info["converged"]:
                        cg_bad += 1
                    _record(g)
            elif self.method == "std":
                d_list = []
                for X, n_sim in zip(self.Xs, self.ns):
                    Dx = _apply_D(op, None, X, wf.fields, grad_only_P=wf._zero_B)
                    sig = noise.signal_to_data(Dx)
                    d_list.append(tuple(a + b for a, b in zip(sig, n_sim)))
                sols = wf.solve_zero_batch(d_list, is_harm_signal=False, tol=cg_tol, maxiter=cg_maxiter,
                                           method=cg_method)
                for k, (xwf, xbar, u, info) in enumerate(sols):
                    g = op.grad_qd(st_grad, wf.unstack(xbar), wf.unstack(xwf), self.Lmax)
                    if warm_start and u is not None:
                        self.u_list[k] = compact_warm_start(u)
                    cg_iters.append(info["iters"])
                    if not info["converged"]:
                        cg_bad += 1
                    _record(g)
            else:  # "noi"
                sols = wf.solve_zero_batch(self.ns, is_harm_signal=False, tol=cg_tol, maxiter=cg_maxiter,
                                           method=cg_method)
                for k, (n_sim, (xwf, _, u, info)) in enumerate(zip(self.ns, sols)):
                    ntilde = noise.data_to_harm(n_sim)
                    g = op.grad_qd(st_grad, wf.unstack(ntilde), wf.unstack(xwf), self.Lmax)
                    if warm_start and u is not None:
                        self.u_list[k] = compact_warm_start(u)
                    cg_iters.append(info["iters"])
                    if not info["converged"]:
                        cg_bad += 1
                    _record(g)
        else:
            if self.method == "sig_cv" and not is_zero:
                g_cvs = self._ensure_g_cvs()
            for k in range(self.n_sims):
                u0 = self.u_list[k] if warm_start else None
                if self.method in ("sig", "sig_cv"):
                    X = self.Xs[k]
                    Dx = _apply_D(op, st_wf, X, wf.fields, grad_only_P=wf._zero_B)
                    d_sim = noise.signal_to_data(Dx)
                    if is_zero and noise.is_isotropic:
                        _, xbar = wf.solve_zero(d_sim)
                        u, info = None, dict(iters=0, converged=True)
                    else:
                        _, xbar, u, info = wf.solve(st_wf, d_sim, u0=u0, tol=cg_tol, maxiter=cg_maxiter, method=cg_method)
                    if self.method == "sig_cv" and is_zero:
                        # Combine legs into a single grad_qd call at phi = 0
                        g = op.grad_qd(st_grad, wf.unstack(xbar - self._cv_xbar(X)), wf.unstack(X), self.Lmax)
                    else:
                        g = op.grad_qd(st_grad, wf.unstack(xbar), wf.unstack(X), self.Lmax)
                        if self.method == "sig_cv":
                            g = (g[0] - g_cvs[k][0], g[1] - g_cvs[k][1])
                elif self.method == "std":
                    X, n_sim = self.Xs[k], self.ns[k]
                    Dx = _apply_D(op, st_wf, X, wf.fields, grad_only_P=wf._zero_B)
                    sig = noise.signal_to_data(Dx)
                    d_sim = (sig + n_sim) if noise.is_isotropic else tuple(a + b for a, b in zip(sig, n_sim))
                    if is_zero and noise.is_isotropic:
                        xwf, xbar = wf.solve_zero(d_sim)
                        u, info = None, dict(iters=0, converged=True)
                    else:
                        xwf, xbar, u, info = wf.solve(st_wf, d_sim, u0=u0, tol=cg_tol, maxiter=cg_maxiter, method=cg_method)
                    g = op.grad_qd(st_grad, wf.unstack(xbar), wf.unstack(xwf), self.Lmax)
                else:  # "noi"
                    n_sim = self.ns[k]
                    if is_zero and noise.is_isotropic:
                        xwf, _ = wf.solve_zero(n_sim)
                        u, info = None, dict(iters=0, converged=True)
                    else:
                        xwf, _, u, info = wf.solve(st_wf, n_sim, u0=u0, tol=cg_tol, maxiter=cg_maxiter, method=cg_method)
                    ntilde = noise.data_to_harm(n_sim)
                    g = op.grad_qd(st_grad, wf.unstack(ntilde), wf.unstack(xwf), self.Lmax)
                if warm_start and u is not None:
                    self.u_list[k] = compact_warm_start(u)
                cg_iters.append(info["iters"])
                if not info["converged"]:
                    cg_bad += 1
                _record(g)
        arr = np.stack(gs, axis=0)
        mean = arr.mean(axis=0)
        half = self.n_sims // 2
        if self.curl:
            arrc = np.stack(gcs, axis=0)
            meanc = arrc.mean(axis=0)
            if self.n_sims > 1:
                diffs = arr - mean[None]
                diffsc = arrc - meanc[None]
                var_norm = float(np.mean([op.dot(d, d) + op.dot(dc, dc) for d, dc in zip(diffs, diffsc)])) * (
                    self.n_sims / (self.n_sims - 1))
                se_norm = float(np.sqrt(var_norm / self.n_sims))
                split = ((arr[:half].mean(axis=0), arrc[:half].mean(axis=0)),
                         (arr[half:2 * half].mean(axis=0), arrc[half:2 * half].mean(axis=0)))
            else:
                se_norm = float("nan")
                split = None
            return (mean, meanc), dict(n_sims=self.n_sims, cg_iters=cg_iters, cg_bad=cg_bad, se_norm=se_norm,
                                       split=split, seconds=time.time() - t0)
        if self.n_sims > 1:
            diffs = arr - mean[None]
            var_norm = float(np.mean([op.dot(d, d) for d in diffs])) * (self.n_sims / (self.n_sims - 1))
            se_norm = float(np.sqrt(var_norm / self.n_sims))
            split = (arr[:half].mean(axis=0), arr[half:2 * half].mean(axis=0))
        else:
            se_norm = float("nan")
            split = None
        return mean, dict(n_sims=self.n_sims, cg_iters=cg_iters, cg_bad=cg_bad, se_norm=se_norm,
                          split=split, seconds=time.time() - t0)


def mc_mean_field(op, wf, st, Lmax, n_sims=20, seed=0, method="sig_cv", cg_tol=1e-6, cg_maxiter=200, cg_method=None,
                  curl=False):
    """Monte Carlo estimate of the mean-field gradient g^MF(phi) at deflection state `st` (pass st=None for phi = 0).
    Returns (g_mf, info); when curl=True, g_mf is (g_mf_phi, g_mf_Omega).  See MCMeanField for variance-reduction
    methods."""
    return MCMeanField(op, wf, Lmax, n_sims=n_sims, seed=seed, method=method, curl=curl).evaluate(
        st, cg_tol=cg_tol, cg_maxiter=cg_maxiter, cg_method=cg_method, warm_start=False
    )
