"""
Flat-sky second-order pair bias N2 of the cross spectrum of two quadratic estimators x, y (estimators.Estimator):
the ring of two second-order links whose lens legs are contracted with each other,

  N2u_L = int_{l1} int_{l3} int_q C^pp_q C^pp_|P-q| G_x^{bb'}(l1, l2) conj(Gbar_y^{cc'}(l3, l4))
                                       f2^{bc}(l1, l3; q, P - q) f2^{b'c'}(l2, l4; -q, q - P),

l2 = L - l1, l4 = L - l3, P = l1 - l3, int_l = int d^2l / (2 pi)^2; G is the flat-sky weight of FlatSkyBiases._G and
Gbar_y its symmetrization in the two legs (which accounts for the second pairing of the legs).  N2u is unnormalized:
the bias of the normalized cross spectrum is N2u / (R^x conj(R^y)), times [L(L+1)/2]^2 for two lens or curl legs in kappa units.

Second-order response of the sky covariance (spin basis, u_b(l) = exp(-i b phi_l); flat-sky remapping of each spin
component, with the response spectra C, e.g. lensed gradient spectra):
  <X_b(l1) conj(X_c(l3))> contains (1/2) int_q f2^{bc}(l1, l3; q, l1 - l3 - q) phi(q) phi(l1 - l3 - q),
  f2^{bc}(l, l'; q1, q2) = sum_{S subset of {1, 2}} (-1)^|S| (q1.p_S)(q2.p_S) u_b(l) conj(u_b(p_S)) C^{bc}(p_S) u_c(p_S)
                           conj(u_c(l')),          p_S = l - sum_{k in S} q_k,
which is the spin-basis form of the second-order TEB response (Lewis, Challinor & Hanson 2011 for the gradient
spectra).  With the gradient-gradient spectra (gradgrad: CAMB's get_lensed_gradient_gradient_cls) the
exact second-order response replaces (q1.p_S)(q2.p_S) C(p_S) by q1_a q2_b H_ab(p_S), with H_ab the lens-averaged
second-derivative tensor of the correlations (gradgrad_frame; p_a p_b C(p) without lensing).

Method.  With l1 = L/2 + s, l3 = L/2 + t on a lattice of
spacing dl, the second lens mode of both links is +-(d - q), d = s - t, and every subset term of f2 is (d - q)_beta
times a product of a function of s and one of t.  At fixed q the (s, t) sum is then a sum of lattice correlations
sum_{s,t} X(s) Y(t) W_{beta delta}(s - t) with kernels W_{beta delta}(d) = (d - q)_beta (d - q)_delta C^pp_{|d - q|},
done with FFTs (16 na^2 per (L, q) for na sky components, plus 3 real ones per q shared by all L; ring_ref).  ring
reduces this exactly: the cross kernel W_xy enters once (14 na^2); for an auto spectrum (gx = conj(gy)) the y-side
transforms are reflections and conjugates of the x-side ones (7 na^2); and when the response spectra and both
weights are symmetric under (b, b') -> (-b, -b') up to conjugation and a sign (lensing and curl estimators), only
half of the spin pairs are transformed, the self-conjugate one with real FFTs (3.5, 14 and 31.5 complex FFTs for
T, EB and TEB auto spectra).  Both weights are symmetrized in their legs, which leaves the estimators unchanged and
makes the integrand even in q.  The lens mode q is integrated in polar coordinates (Gauss-Legendre in sqrt(q),
uniform in angle over the half circle).

The integrand is symmetric in the two lens modes q and d - q, so the kernel is weighted by 2 a^4 / (a^4 + q^4),
a = |d - q| (partition=4): the lattice then carries mainly the larger lens mode, where C^pp varies slowly, and the
quadrature in q the smaller one.  This leaves the integral unchanged and makes the q quadrature converge much
faster.  Convergence (T, lmax 600, 5 muK-arcmin, L = 300 and 800): nq = (32, 16) agrees with (64, 16) and
(32, 32) to 1e-4.  The lattice must resolve the structure of the weights, so its spacing scales with lmax (default
lmax / 100, at most 30; dl = 30 would be 4-7% off at lmax 500 and 20% at lmax 100).  Every subset term
stays linear in (d - q) with the exact tensor, so the method is the same.
"""
import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import ducc0

from .. import config, wigner
from ..estimators import COMPS, _U, cov_to_spin
from .biases import NEG, FlatSkyBiases, _check_Ls, _refl2d, _spin_conj_sign


def _interp(a, t):
    """Linear interpolation of the spectrum a (index = multipole; complex allowed) at t >= -1, zero beyond the end."""
    n = len(a) - 1
    tc = np.clip(t, 0, n)
    i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
    f = tc - i
    v = a[i] * (1 - f) + a[np.minimum(i + 1, n)] * f
    return np.where(t <= n, v, 0.0)


# Columns of CAMB's get_lensed_gradient_gradient_cls (flat sky): spin channels (u, v) of the remapped derivatives on
# both legs, -> TT, TT, EE+BB (x3), EE-BB (x3), TE (x4) without lensing
GRADGRAD_COLUMNS = ("TT_11", "TT_1m1", "PP_m1m1", "PP_m3m3", "PP_m1m3", "PPc_m11", "PPc_m13", "PPc_m33",
                    "TE_m1m1", "TE_m11", "TE_m3m1", "TE_m31")


def _rot(a):
    """TQU rotation matrices by angle a (TEB -> TQU in the frame at angle a)."""
    c, s = np.cos(2 * a), np.sin(2 * a)
    R = np.zeros(np.shape(a) + (3, 3))
    R[..., 0, 0] = 1
    R[..., 1, 1] = R[..., 2, 2] = c
    R[..., 1, 2] = s
    R[..., 2, 1] = -s
    return R


def gradgrad_frame(gg):
    """Lens-averaged second-derivative tensor of the CMB correlations, H_ab(p) / p^2, in the frame with p along x
    (where the TQU basis is the TEB basis), from CAMB's lensed gradient-gradient spectra gg ((lr + 1, 12),
    columns GRADGRAD_COLUMNS, raw C_l): (lr + 1, 2, 2, 3, 3), real, symmetric in the vector indices a, b.  Without
    lensing H_ab(p) = p_a p_b C^TQU(p), i.e. the table is C_l in its xx entry and zero in the others.

    On the flat sky the channel (u, v) is the lensed generalized spectrum of the angular harmonic m = |v - u| of
    the unlensed input k_a k_b rot(a_k)^T C_k rot(a_k) (with no unlensed B modes the EE+BB and EE-BB channels carry
    the EE harmonics, and the B part of m = 2 is their half difference); summing the harmonics in the frame of p
    gives the tensor.  Full-sky spectra are used in the same way, with the mean of the columns that are equal on the flat
    sky (2 and 3, 9 and 10)."""
    gg = np.asarray(gg, dtype=float)
    if gg.ndim != 2 or gg.shape[1] != 12:
        raise ValueError(f"gradgrad spectra must have shape (lr + 1, 12), not {gg.shape}")
    c = gg.T
    z = np.zeros(len(gg))
    spec = {(0, "TT"): c[0], (2, "TT"): c[1],
            (0, "EE"): 0.5 * (c[2] + c[3]), (2, "EE"): 0.5 * (c[4] + c[5]), (2, "BB"): 0.5 * (c[4] - c[5]),
            (4, "EE"): c[6], (6, "EE"): c[7],
            (0, "TE"): c[8], (2, "TE"): 0.5 * (c[9] + c[10]), (4, "TE"): c[11]}
    # harmonics of khat_a khat_b rot(a)^T M_spec rot(a) = sum_m alpha_m e^{i m a}; in the frame a_p = 0
    nphi = 32
    a = 2 * np.pi * np.arange(nphi) / nphi
    khat = np.stack([np.cos(a), np.sin(a)], -1)
    ms = np.fft.fftfreq(nphi, 1 / nphi).astype(int)
    out = np.zeros((len(gg), 2, 2, 3, 3))
    for name, (i, j) in (("TT", (0, 0)), ("EE", (1, 1)), ("BB", (2, 2)), ("TE", (0, 1))):
        M = np.zeros((3, 3))
        M[i, j] = M[j, i] = 1
        u = np.einsum("pa,pb,pij->pabij", khat, khat, _rot(a).transpose(0, 2, 1) @ M @ _rot(a))
        coef = np.fft.fft(u, axis=0) / nphi
        for k, m in enumerate(ms):
            if np.max(np.abs(coef[k])) > 1e-12:
                out += np.real(spec.get((abs(m), name), z)[:, None, None, None, None] * coef[k][None])
    # zero by reflection symmetry (y -> -y, B -> -B), so remove the round-off
    odd = np.array([0, 0, 1])
    parity = np.add.outer(np.add.outer(np.arange(2), np.arange(2)), np.add.outer(odd, odd)) % 2
    out[:, parity == 1] = 0
    return out


class FlatN2:
    """N2 pair bias of estimators x, y on the flat sky.

    Cresp: (lr + 1, 3, 3) TEB response spectra to any lr >= lmax (the intermediate momenta of f2 exceed the CMB
    multipoles; zero beyond lr); clpp: C^phiphi_L.  dl: lattice spacing (default
    lmax / 100, at most 30); shift: a full-sky multipole l is the
    flat-sky wavenumber |l| = l + shift (as FlatSkyBiases); qmax: largest lens mode (default lmax + 2000;
    clpp must reach it) and qmin: smallest (both applied to both lens modes; N2u can override qmin).
    Accuracy of the defaults with nq = (32, 16) (temperature, 6 muK-arcmin, L = 100 to 2000, against qmax = 8900 and
    128 radial nodes): 2e-4 of N2 at lmax 2000, 2e-3 at lmax 3000.  The radial nodes are uniform in sqrt(q) up to
    qmax, so a larger qmax needs more of them: qmax = lmax + 3000 with nq = (64, 16) gives 2e-4 at lmax 3000 for
    twice the cost (with 32 nodes it is worse than the default).
    gradgrad: CAMB's lensed gradient-gradient spectra ((lr' + 1, 12), raw C_l, lr' >= lmax) for the exact
    second-order response; None uses the response spectra Cresp in its place (gradient-spectrum approximation)."""

    def __init__(self, x, y, Cresp, clpp, dl=None, shift=0.5, qmax=None, nthreads=None, partition=4, qmin=2.0,
                 gradgrad=None):
        self.x, self.y = x, y
        self.lmax = x.lmax
        dl = min(30.0, self.lmax / 100) if dl is None else float(dl)
        if not dl > 0:
            raise ValueError("dl must be positive")
        Cresp = np.asarray(Cresp)
        if len(Cresp) < self.lmax + 1:
            raise ValueError(f"Cresp ends at {len(Cresp) - 1} < lmax = {self.lmax}")
        self.fb = FlatSkyBiases(x, y, np.zeros_like(Cresp[:self.lmax + 1]), Cresp[:self.lmax + 1], shift=shift)
        self.act = self.fb.act
        self.ca = [COMPS[i] for i in self.act]
        self.Cs = cov_to_spin(Cresp)[:, self.act][:, :, self.act]          # (lr + 1, na, na)
        self._Hs = None
        self._Hs_u = None
        if gradgrad is not None:
            T = gradgrad_frame(gradgrad)
            if len(T) < self.lmax + 1:
                raise ValueError(f"gradgrad ends at {len(T) - 1} < lmax = {self.lmax}")
            Hs = np.einsum("ij,labjk,mk->labim", _U, T, _U.conj())             # (lr + 1, 2, 2, 3, 3), spin basis
            Hs = Hs[:, :, :, self.act][:, :, :, :, self.act]
            # the xx, xy (= yx) and yy components as contiguous rows (lr + 1, 3 na^2)
            self._Hs = np.ascontiguousarray(np.stack([Hs[:, 0, 0], Hs[:, 0, 1], Hs[:, 1, 1]], 1).reshape(len(Hs), -1))
            # De-duplicate real/imaginary parts across the 3 na^2 columns (up to sign, dropping ~zero columns),
            # and group identical/conjugate (i, j) spin pairs so _Htab only rotates unique pairs:
            # 3/12/27 complex columns -> 2/5/10 unique float64 columns and 1/2/4 unique (i, j) pairs for T/EB/TEB
            sc_h = float(np.max(np.abs(self._Hs))) if self._Hs.size else 0.0
            tol_h = 1e-13 * sc_h
            na = len(self.act)
            basis = []
            def add_part(part):
                if np.max(np.abs(part)) <= tol_h:
                    return None
                for bidx, b in enumerate(basis):
                    if np.max(np.abs(part - b)) <= tol_h:
                        return (bidx, 1.0)
                    if np.max(np.abs(part + b)) <= tol_h:
                        return (bidx, -1.0)
                basis.append(part.copy())
                return (len(basis) - 1, 1.0)
            H3 = self._Hs.reshape(len(Hs), 3, na, na)
            # For each (i, j), record the basis spec of (T0, T1, T2) as ((re_spec, im_spec) x 3)
            self._Hs_pairs = []
            for i in range(na):
                for j in range(na):
                    specs = tuple((add_part(H3[:, a, i, j].real), add_part(H3[:, a, i, j].imag)) for a in range(3))
                    self._Hs_pairs.append((i, j, specs))
            self._Hs_u = np.ascontiguousarray(np.column_stack(basis) if basis else np.zeros((len(Hs), 0), float),
                                              dtype=float)
        self.clpp = np.asarray(clpp, dtype=float)
        self.qmax = float(self.lmax + 2000.0 if qmax is None else qmax)
        if len(self.clpp) - 1 < self.qmax - shift:
            raise ValueError(f"clpp ends at L = {len(self.clpp) - 1} < qmax = {self.qmax:g}, the largest lens mode (default "
                             "lmax + 2000): give C^phiphi to there, or a smaller qmax")
        self.shift, self.dl = shift, dl
        self.partition = partition
        self.qmin = float(qmin)
        if not 0 <= self.qmin < self.qmax:
            raise ValueError(f"need 0 <= qmin < qmax, not qmin = {qmin}, qmax = {self.qmax}")
        self._nt = nthreads
        # both weights vanish unless |s|, |t| <= lmax + 1, so |d_x|, |d_y| <= dmax; a period above 2 dmax avoids aliasing
        self.dmax = 2 * (self.lmax + 1 + shift) + dl
        n = ducc0.fft.good_size(int(np.ceil(2 * self.dmax / dl)) + 2)
        self.n = n
        k = np.fft.fftfreq(n, 1.0 / n) * dl
        self.dx, self.dy = np.meshgrid(k, k, indexing="ij")
        self.box = (np.abs(self.dx) <= self.dmax) & (np.abs(self.dy) <= self.dmax)
        na = len(self.act)
        sc = np.abs(self.Cs).max(initial=0.0)
        self.cs_herm = np.abs(self.Cs - np.conj(np.swapaxes(self.Cs, 1, 2))).max(initial=0.0) <= 1e-12 * sc
        if self._Hs is not None:
            H3 = self._Hs.reshape(len(self._Hs), 3, na, na)
            sh = np.abs(H3).max(initial=0.0)
            self.cs_herm = self.cs_herm and (
                np.abs(H3 - np.conj(np.swapaxes(H3, 2, 3))).max(initial=0.0) <= 1e-12 * sh)
        if all(NEG[a] in self.act for a in self.act):
            self.neg_act = [self.act.index(NEG[a]) for a in self.act]
            Cs_flip = self.Cs[:, self.neg_act][:, :, self.neg_act]
            sc = np.max(np.abs(self.Cs), initial=0.0)
            self.cs_conj = (sc == 0.0) or (np.max(np.abs(Cs_flip - np.conj(self.Cs))) <= 1e-11 * sc)
            if self._Hs is not None:
                Hf = H3[:, :, self.neg_act][:, :, :, self.neg_act]
                self.cs_conj = self.cs_conj and (sh == 0.0 or np.abs(Hf - np.conj(H3)).max() <= 1e-11 * sh)
        else:
            self.neg_act = None
            self.cs_conj = False

        # Partition all (i, j) pairs into self-conjugate pairs and canonical conjugate pairs (i, j) < (ni, nj)
        self.self_pairs = []
        self.canon_pairs = []
        self.conj_map = {}
        if self.neg_act is not None:
            for i in range(na):
                for j in range(na):
                    ni, nj = self.neg_act[i], self.neg_act[j]
                    self.conj_map[(i, j)] = (ni, nj)
                    if (i, j) == (ni, nj):
                        self.self_pairs.append((i, j))
                    elif (i, j) < (ni, nj):
                        self.canon_pairs.append((i, j))

        # Precompute unique nonzero spectra of Cs for fast _M interpolation
        self._cs_unique = []       # list of (spec_1d, list of (i, j))
        used = set()
        for i in range(na):
            for j in range(na):
                if (i, j) in used or not np.any(self.Cs[:, i, j]):
                    continue
                s = self.Cs[:, i, j]
                grp = [(i, j)]
                used.add((i, j))
                for i2 in range(na):
                    for j2 in range(na):
                        if (i2, j2) not in used and np.array_equal(self.Cs[:, i2, j2], s):
                            grp.append((i2, j2))
                            used.add((i2, j2))
                self._cs_unique.append((s, grp))

        # Half-plane r2c quadrature weights along ky
        nh = self.n // 2 + 1
        wt = np.full(nh, 2.0)
        wt[0] = 1.0
        if self.n % 2 == 0:
            wt[-1] = 1.0
        self._r2c_wt = wt
        # Reusable work buffers (lazily sized)
        self._buf_c = {}
        self._buf_r = {}


    @property
    def nt(self):
        return self._nt or config.NTHREADS

    # ---- spectra and phases at arbitrary wavevectors ------------------------------------------------------------

    def _pp(self, r):
        """C^phiphi at the wavenumbers r (cut outside [qmin, qmax])."""
        return np.where((r <= self.qmax) & (r >= self.qmin), _interp(self.clpp, r - self.shift), 0.0)

    def _ppw(self, a, b):
        """C^phiphi_a times the lens-mode partition weight 2 a^k / (a^k + b^k) (see kernels)."""
        c = self._pp(a)
        if self.partition:
            c = c * 2 / (1 + (b / np.maximum(a, 1e-30)) ** self.partition)
        return c

    def _u(self, px, py):
        """u_b = exp(-i b phi_p) for the active components: (na, npts)."""
        r = np.hypot(px, py)
        e = np.where(r > 0, (px - 1j * py) / np.where(r > 0, r, 1.0), 1.0)
        return np.array([e ** b for b in self.ca])

    def _M(self, px, py):
        """Faster _M: interpolates each unique nonzero spectrum in Cs only once."""
        t = np.hypot(px, py) - self.shift
        na = len(self.act)
        C = np.zeros((na, na, len(t)), self.Cs.dtype)
        for s, grp in self._cs_unique:
            v = _interp(s, t)
            for i, j in grp:
                C[i, j] = v
        u = self._u(px, py)
        return np.conj(u)[:, None] * C * u[None, :]

    def _Htab(self, p):
        """What _QH needs at the wavevectors p (2, npts), independent of the lens mode."""
        if self._Hs is None:
            return ("grad", p, self._M(*p))
        r = np.hypot(*p)
        pos = r > 0
        rr = np.where(pos, r, 1.0)
        c, s = np.where(pos, p[0] / rr, 1.0), np.where(pos, p[1] / rr, 0.0)
        t = r - self.shift
        n = len(self._Hs) - 1
        tc = np.clip(t, 0, n)
        i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
        f = tc - i
        sc = np.where(t <= n, r ** 2, 0.0)
        w0 = ((1.0 - f) * sc)[:, None]
        w1 = (f * sc)[:, None]
        na = len(self.act)
        npts = len(r)
        if self._Hs_u.shape[1]:
            U = (self._Hs_u[i] * w0 + self._Hs_u[np.minimum(i + 1, n)] * w1).T    # (n_uniq, npts) float64
        else:
            U = np.empty((0, npts), float)
        cc, ss, cs = c * c, s * s, c * s
        c2, s2 = cc - ss, 2.0 * cs
        L00 = np.zeros((na, na, npts), np.complex128)
        L01 = np.zeros((na, na, npts), np.complex128)
        L11 = np.zeros((na, na, npts), np.complex128)
        u = self._u(*p) if any(b != 0 for b in self.ca) else None
        done = {}   # (i, j) -> (L00_ij, L01_ij, L11_ij)

        def get_t(spec):
            re_s, im_s = spec
            vr = None if re_s is None else (U[re_s[0]] if re_s[1] > 0 else -U[re_s[0]])
            vi = None if im_s is None else (U[im_s[0]] if im_s[1] > 0 else -U[im_s[0]])
            if vr is None and vi is None:
                return None
            if vi is None:
                return vr
            if vr is None:
                return 1j * vi
            return vr + 1j * vi

        for ii, jj, specs in self._Hs_pairs:
            # Reuse Hermitian partner (j, i) = conj(i, j) or spin-conjugate partner (ni, nj) = conj(i, j)
            if self.cs_herm and (jj, ii) in done:
                a0, a1, a2 = done[(jj, ii)]
                L00[ii, jj] = np.conj(a0)
                L01[ii, jj] = np.conj(a1)
                L11[ii, jj] = np.conj(a2)
                done[(ii, jj)] = (L00[ii, jj], L01[ii, jj], L11[ii, jj])
                continue
            if self.cs_conj and (self.neg_act[ii], self.neg_act[jj]) in done:
                a0, a1, a2 = done[(self.neg_act[ii], self.neg_act[jj])]
                L00[ii, jj] = np.conj(a0)
                L01[ii, jj] = np.conj(a1)
                L11[ii, jj] = np.conj(a2)
                done[(ii, jj)] = (L00[ii, jj], L01[ii, jj], L11[ii, jj])
                continue
            t0, t1, t2 = get_t(specs[0]), get_t(specs[1]), get_t(specs[2])
            if t0 is None and t1 is None and t2 is None:
                continue
            r00 = (0.0 if t0 is None else cc * t0) + (0.0 if t2 is None else ss * t2)
            r11 = (0.0 if t0 is None else ss * t0) + (0.0 if t2 is None else cc * t2)
            r01 = 0.0 if (t0 is None and t2 is None) else cs * ((0.0 if t0 is None else t0) - (0.0 if t2 is None else t2))
            if t1 is not None:
                s2t1 = s2 * t1
                r00 = r00 - s2t1
                r11 = r11 + s2t1
                r01 = r01 + c2 * t1
            if u is not None and ii != jj:
                ph = np.conj(u[ii]) * u[jj]
                r00 = r00 * ph
                r01 = r01 * ph
                r11 = r11 * ph
            L00[ii, jj] = r00
            L01[ii, jj] = r01
            L11[ii, jj] = r11
            done[(ii, jj)] = (r00, r01, r11)
        return ("exact", L00, L01, L11)

    def _QH(self, tab, q):
        """q_a H_ab(p) (b in the fixed frame; spin basis with the phases of p, as _M) for the lens mode q (a 2-vector
        or (2, npts)), from _Htab(p): (2, na, na, npts).  With the gradient spectra H_ab(p) = p_a p_b C(p); with
        gradgrad, the lens-averaged second-derivative tensor (gradgrad_frame)."""
        q = np.asarray(q, float)
        if q.ndim == 1:
            q = q[:, None]
        if tab[0] == "grad":
            _, p, M = tab
            return ((q[0] * p[0] + q[1] * p[1]) * p)[:, None, None, :] * M[None]
        _, L00, L01, L11 = tab
        return np.stack([q[0] * L00 + q[1] * L01, q[0] * L01 + q[1] * L11])

    def f2(self, l, lp, q1, q2):
        """f2^{bc}(l, l'; q1, q2) (vectors of shape (2, npts), q1 + q2 = l - l'), for tests: (na, na, npts)."""
        out = 0.0
        ul, ulp = self._u(*l), self._u(*lp)
        for S in ((), (0,), (1,), (0, 1)):
            p = l - sum((q1, q2)[k] for k in S) if S else l
            v = np.einsum("bn,bijn->ijn", q2, self._QH(self._Htab(p), q1))
            out = out + (-1.0) ** len(S) * ul[:, None] * v * np.conj(ulp)[None, :]
        return out

    # ---- per-L set-up -----------------------------------------------------------------------------------------
    def _prep(self, L):
        fb, n, dl = self.fb, self.n, self.dl
        idx, p1, p2 = fb._points(L, dl, n)
        Gx = fb._G(self.x, L, p1, p2)
        Gxs = fb._G(self.x, L, p2, p1)
        gx_sym = 0.5 * (Gx + np.swapaxes(Gxs, 0, 1))
        if self.x is self.y:
            gy = np.conj(gx_sym)
            auto = True
        else:
            Gy = fb._G(self.y, L, p1, p2)
            Gys = fb._G(self.y, L, p2, p1)
            gy = np.conj(0.5 * (Gy + np.swapaxes(Gys, 0, 1)))
            auto = np.max(np.abs(gx_sym - np.conj(gy)), initial=0.0) <= 1e-12 * np.max(np.abs(gx_sym), initial=0.0)
        auto = auto and self.cs_herm                # the y side is the conjugate of the x side only then
        keep = np.flatnonzero(np.abs(gx_sym).sum((0, 1)) + np.abs(gy).sum((0, 1)) > 0)
        P = dict(idx=idx[keep], gx=gx_sym[..., keep], gy=gy[..., keep], auto=auto)
        l1 = np.array([p1["x"][keep], p1["y"][keep]])
        l2 = np.array([p2["x"][keep], p2["y"][keep]])
        P.update(l1=l1, l2=l2, u1=self._u(*l1), u2=self._u(*l2), M1=self._Htab(l1), M2=self._Htab(l2))
        sig_x = _spin_conj_sign(P["gx"], self.neg_act) if self.cs_conj else None
        sig_y = sig_x if auto else (_spin_conj_sign(P["gy"], self.neg_act) if self.cs_conj else None)
        P["sig_x"], P["sig_y"] = sig_x, sig_y
        P["use_spin_red"] = (sig_x is not None and sig_y is not None)

        # Pre-transform X4 and Y1 in the exact layout needed by ring()
        X4 = P["gx"] * P["u1"][:, None] * P["u2"][None, :]
        if P["use_spin_red"]:
            # Store self_pairs as r2c half-plane and canon_pairs as c2c full-plane (copies, since _prep is cached)
            if self.self_pairs:
                sp = np.stack([X4[i, j] for i, j in self.self_pairs], axis=0)
                xh = self._r2c_half(P["idx"], sp.real if sig_x == 1 else sp.imag, inverse=True, tag="px_r").copy()
                if sig_x == -1:
                    xh *= 1j
                P["X4h_self"] = xh
            if self.canon_pairs:
                cp = np.stack([X4[i, j] for i, j in self.canon_pairs], axis=0)
                P["X4h_canon"] = self._c2c_inplace(P["idx"], cp, inverse=True, tag="px_c").copy()
            if auto:
                if self.self_pairs:
                    P["Y1h_self"] = np.conj(P["X4h_self"])
                if self.canon_pairs:
                    P["Y1h_canon"] = np.conj(P["X4h_canon"])
            else:
                Y1 = P["gy"] * np.conj(P["u1"])[:, None] * np.conj(P["u2"])[None, :]
                if self.self_pairs:
                    sp = np.stack([Y1[i, j] for i, j in self.self_pairs], axis=0)
                    yh = self._r2c_half(P["idx"], sp.real if sig_y == 1 else sp.imag, inverse=False, tag="py_r").copy()
                    if sig_y == -1:
                        yh *= 1j
                    P["Y1h_self"] = yh
                if self.canon_pairs:
                    cp = np.stack([Y1[i, j] for i, j in self.canon_pairs], axis=0)
                    P["Y1h_canon"] = self._c2c_inplace(P["idx"], cp, inverse=False, tag="py_c").copy()
        else:
            na = len(self.act)
            P["X4h"] = self._c2c_inplace(P["idx"], X4.reshape(na * na, -1), inverse=True, tag="px_g").reshape(na, na, n, n).copy()
            if auto:
                P["Y1h"] = np.conj(P["X4h"])
            else:
                Y1 = P["gy"] * np.conj(P["u1"])[:, None] * np.conj(P["u2"])[None, :]
                P["Y1h"] = self._c2c_inplace(P["idx"], Y1.reshape(na * na, -1), inverse=False, tag="py_g").reshape(na, na, n, n).copy()
        return P

    def _fft(self, idx, a, inverse=False):
        """Values (k, na, na, npts) on the points idx -> their 2D FFTs (k, na, na, n, n); inverse=True gives
        sum_s a(s) exp(+i k.s) (for the x side of the correlations)."""
        n = self.n
        sh = a.shape[:-1]
        out = np.zeros(sh + (n * n,), complex)
        out[..., idx] = a
        out = out.reshape(sh + (n, n))
        return ducc0.fft.c2c(out, axes=(-2, -1), forward=not inverse, nthreads=self.nt, inorm=0)

    def _c2c_inplace(self, idx, arr, inverse=False, tag="x"):
        """Scatter arr (m, npts) into a reusable (m, n, n) complex buffer and run in-place ducc0 c2c FFT."""
        n = self.n
        m = arr.shape[0]
        key = (tag, m)
        buf = self._buf_c.get(key)
        if buf is None:
            buf = np.empty((m, n, n), complex)
            self._buf_c[key] = buf
        buf.fill(0.0)
        buf.reshape(m, n * n)[:, idx] = arr
        ducc0.fft.c2c(buf, axes=(-2, -1), forward=not inverse, nthreads=self.nt, inorm=0, out=buf)
        return buf

    def _r2c_half(self, idx, arr_real, inverse=False, tag="r"):
        """Scatter REAL arr_real (m, npts) into a reusable (m, n, n) float buffer and run ducc0 r2c FFT -> (m, n, nh)."""
        n = self.n
        m = arr_real.shape[0]
        key = (tag, m)
        buf = self._buf_r.get(key)
        if buf is None:
            buf = np.empty((m, n, n), float)
            self._buf_r[key] = buf
        buf.fill(0.0)
        buf.reshape(m, n * n)[:, idx] = arr_real
        half = ducc0.fft.r2c(buf, axes=(-2, -1), forward=True, nthreads=self.nt, inorm=0)
        if inverse:
            np.conj(half, out=half)
        return half

    def kernels(self, q):
        """Real-to-complex FFTs of W_xx, W_xy, W_yy; returns (full (3, n, n), half (3, n, nh))."""
        ex, ey = self.dx - q[0], self.dy - q[1]
        c = np.where(self.box, self._ppw(np.hypot(ex, ey), np.hypot(*q)), 0.0)
        W = np.stack([ex * ex * c, ex * ey * c, ey * ey * c])
        half = ducc0.fft.r2c(W, axes=(-2, -1), forward=True, nthreads=self.nt, inorm=0)
        n = self.n
        nh = n // 2 + 1
        full = np.empty((3, n, n), complex)
        full[:, :, :nh] = half
        n_rem = n - nh
        if n_rem > 0:
            src = np.conj(half[:, :, n_rem:0:-1])
            full[:, 0, nh:] = src[:, 0, :]
            full[:, 1:, nh:] = src[:, :0:-1, :]
        return full, half

    def _sides(self, P, q, sgn):
        """F_beta (s side) and H_beta (t side) of one link as (2, na, na, npts) arrays: link A (sgn = +1:
        f2(l1, l3; q, d - q)) or link B (sgn = -1: f2(l2, l4; -q, q - d)); l3, l4 run over the same points as l1, l2."""
        la, Ma, ua = (P["l1"], P["M1"], P["u1"]) if sgn > 0 else (P["l2"], P["M2"], P["u2"])
        qv = np.asarray(q, float)[:, None]
        # s side: p = la (S = {}, +) and p = la - sgn q (S = {1}, -);  t side: p = lb + sgn q (S = {2}, -), p = lb (+)
        H0 = self._QH(Ma, q)
        F = H0 - self._QH(self._Htab(la - sgn * qv), q)
        F = ua[None, :, None, :] * F
        H = H0 - self._QH(self._Htab(la + sgn * qv), q)
        H = H * np.conj(ua)[None, None, :, :]
        return F, H

    def _sides_F_only(self, P, q, sgn):
        """Only F_beta (s side) — skips HA, HB completely in auto-spectrum mode."""
        la, Ma, ua = (P["l1"], P["M1"], P["u1"]) if sgn > 0 else (P["l2"], P["M2"], P["u2"])
        p1 = la - sgn * np.asarray(q, float)[:, None]
        F = self._QH(Ma, q) - self._QH(self._Htab(p1), q)
        return ua[None, :, None, :] * F

    def _contract_X(self, gx, u1, u2, FA, FB):
        """Compute [X1_00, X1_01+10, X1_11, X2_0, X2_1, X3_0, X3_1] of shape (7, na, na, npts) via contiguous 1D ops."""
        na, npts = gx.shape[0], gx.shape[2]
        out = np.empty((7, na, na, npts), complex)
        GA = np.empty((2, na, na, npts), complex)
        # GA[b, c, j] = sum_i FA[b, i, c] * gx[i, j];  X2[b, c, j] = GA[b, c, j] * u2[j]
        for b in range(2):
            for c in range(na):
                for j in range(na):
                    v = FA[b, 0, c] * gx[0, j]
                    for i in range(1, na):
                        v = v + FA[b, i, c] * gx[i, j]
                    GA[b, c, j] = v
                    out[3 + b, c, j] = v * u2[j]
        # X1[00, 01+10, 11, c, k] = sum_j GA[b, c, j] * FB[d, j, k]
        for c in range(na):
            for k in range(na):
                g0, g1 = GA[0, c, 0], GA[1, c, 0]
                f0, f1 = FB[0, 0, k], FB[1, 0, k]
                z0 = g0 * f0
                z1 = g0 * f1 + g1 * f0
                z2 = g1 * f1
                for j in range(1, na):
                    g0, g1 = GA[0, c, j], GA[1, c, j]
                    f0, f1 = FB[0, j, k], FB[1, j, k]
                    z0 = z0 + g0 * f0
                    z1 = z1 + g0 * f1 + g1 * f0
                    z2 = z2 + g1 * f1
                out[0, c, k] = z0
                out[1, c, k] = z1
                out[2, c, k] = z2
        # X3[d, i, k] = u1[i] * sum_j gx[i, j] * FB[d, j, k]
        for d in range(2):
            for i in range(na):
                for k in range(na):
                    v = gx[i, 0] * FB[d, 0, k]
                    for j in range(1, na):
                        v = v + gx[i, j] * FB[d, j, k]
                    out[5 + d, i, k] = v * u1[i]
        return out

    def _contract_Y(self, gy, cu1, cu2, HA, HB):
        """Compute [Y4_00, Y4_01+10, Y4_11, Y2_0, Y2_1, Y3_0, Y3_1] of shape (7, na, na, npts) via contiguous 1D ops."""
        na, npts = gy.shape[0], gy.shape[2]
        out = np.empty((7, na, na, npts), complex)
        HBy = np.empty((2, na, na, npts), complex)
        # HBy[d, c, j] = sum_k gy[c, k] * HB[d, j, k];  Y2[d, c, j] = cu1[c] * HBy[d, c, j]
        for d in range(2):
            for c in range(na):
                for j in range(na):
                    v = gy[c, 0] * HB[d, j, 0]
                    for k in range(1, na):
                        v = v + gy[c, k] * HB[d, j, k]
                    HBy[d, c, j] = v
                    out[3 + d, c, j] = cu1[c] * v
        # Y4[00, 01+10, 11, i, j] = sum_c HA[b, i, c] * HBy[d, c, j]
        for i in range(na):
            for j in range(na):
                h0, h1 = HA[0, i, 0], HA[1, i, 0]
                b0, b1 = HBy[0, 0, j], HBy[1, 0, j]
                z0 = h0 * b0
                z1 = h0 * b1 + h1 * b0
                z2 = h1 * b1
                for c in range(1, na):
                    h0, h1 = HA[0, i, c], HA[1, i, c]
                    b0, b1 = HBy[0, c, j], HBy[1, c, j]
                    z0 = z0 + h0 * b0
                    z1 = z1 + h0 * b1 + h1 * b0
                    z2 = z2 + h1 * b1
                out[0, i, j] = z0
                out[1, i, j] = z1
                out[2, i, j] = z2
        # Y3[b, i, k] = (sum_c HA[b, i, c] * gy[c, k]) * cu2[k]
        for b in range(2):
            for i in range(na):
                for k in range(na):
                    v = HA[b, i, 0] * gy[0, k]
                    for c in range(1, na):
                        v = v + HA[b, i, c] * gy[c, k]
                    out[5 + b, i, k] = v * cu2[k]
        return out

    def ring(self, L, q, P=None, Wh=None):
        """Sum over the lattice points s, t of the integrand at the lens mode q (without the measure); even in q.
        Wh: kernels(q) (computed if None), shared by all L."""
        if not self.act:
            return 0j
        P = P or self._prep(L)
        if Wh is None:
            Wh_full, Wh_half = self.kernels(q)
        elif isinstance(Wh, tuple):
            Wh_full, Wh_half = Wh
        else:
            Wh_full = Wh
            Wh_half = Wh[:, :, :self.n // 2 + 1]

        auto = P["auto"]
        gx, u1, u2, idx = P["gx"], P["u1"], P["u2"], P["idx"]
        n = self.n

        if auto:
            FA = self._sides_F_only(P, q, 1)
            FB = self._sides_F_only(P, q, -1)
        else:
            FA, HA = self._sides(P, q, 1)
            FB, HB = self._sides(P, q, -1)

        Xall = self._contract_X(gx, u1, u2, FA, FB)      # (7, na, na, npts)

        if P["use_spin_red"]:
            return self._ring_spin_reduced(P, Xall, None if auto else (HA, HB), Wh_full, Wh_half)

        # Fallback for estimators without spin-conjugation symmetry (combined W_xy and auto-spectrum reductions only)
        na = len(self.act)
        cX = self._c2c_inplace(idx, Xall.reshape(7 * na * na, -1), inverse=True, tag="x_g").reshape(7, na, na, n, n)
        cX1, cX2, cX3 = cX[:3], cX[3:5], cX[5:7]
        if auto:
            Y1h = P["Y1h"]
            val14 = 2.0 * np.sum(Wh_full * np.sum(cX1 * Y1h[None], axis=(1, 2))).real
            hY2 = np.conj(_refl2d(np.swapaxes(cX2, 1, 2)))
            hY3 = np.conj(_refl2d(np.swapaxes(cX3, 1, 2)))
            acc0 = np.sum(cX2[0] * hY2[0] + cX3[0] * hY3[0], axis=(0, 1))
            acc1 = np.sum(cX2[0] * hY2[1] + cX2[1] * hY2[0] + cX3[1] * hY3[0] + cX3[0] * hY3[1], axis=(0, 1))
            acc2 = np.sum(cX2[1] * hY2[1] + cX3[1] * hY3[1], axis=(0, 1))
            val23 = np.sum(Wh_full[0] * acc0 + Wh_full[1] * acc1 + Wh_full[2] * acc2)
            return complex(val14 + val23) / n ** 2
        else:
            Yall = self._contract_Y(P["gy"], np.conj(u1), np.conj(u2), HA, HB)
            hY = self._c2c_inplace(idx, Yall.reshape(7 * na * na, -1), inverse=False, tag="y_g").reshape(7, na, na, n, n)
            hY4, hY2, hY3 = hY[:3], hY[3:5], hY[5:7]
            X4h, Y1h = P["X4h"], P["Y1h"]
            acc0 = np.sum(cX1[0] * Y1h + cX2[0] * hY2[0] + cX3[0] * hY3[0] + X4h * hY4[0], axis=(0, 1))
            acc1 = np.sum(cX1[1] * Y1h + cX2[0] * hY2[1] + cX2[1] * hY2[0]
                          + cX3[1] * hY3[0] + cX3[0] * hY3[1] + X4h * hY4[1], axis=(0, 1))
            acc2 = np.sum(cX1[2] * Y1h + cX2[1] * hY2[1] + cX3[1] * hY3[1] + X4h * hY4[2], axis=(0, 1))
            tot = Wh_full[0] * acc0 + Wh_full[1] * acc1 + Wh_full[2] * acc2
            return complex(tot.sum()) / n ** 2

    def _ring_spin_reduced(self, P, Xall, H_pair, Wh_full, Wh_half):
        """
        Zero-expansion spin-conjugation-reduced FFT & contraction:
        - self_pairs ((0,0)): half-plane r2c FFT, contracted on the half plane;
        - canon_pairs (half of remaining pairs): in-place batched c2c FFT, contracted on canonical pairs ONLY,
          the partner contributes (sig_x sig_y) conj(canonical contribution).
        """
        idx = P["idx"]
        n = self.n
        nh = n // 2 + 1
        wt = self._r2c_wt
        auto = P["auto"]
        sx, sy = P["sig_x"], P["sig_y"]
        sxy = sx * sy
        n_self = len(self.self_pairs)
        n_can = len(self.canon_pairs)

        # ---- 1. Transform X on self_pairs (r2c) and canon_pairs (c2c) ----
        cX_self = None
        if n_self:
            sp = np.stack([Xall[:, i, j, :] for i, j in self.self_pairs], axis=1).reshape(7 * n_self, -1)
            cX_self = self._r2c_half(idx, sp.real if sx == 1 else sp.imag, inverse=True, tag="x_r").reshape(7, n_self, n, nh)
            if sx == -1:
                cX_self *= 1j

        cX_can = None
        if n_can:
            cp = np.stack([Xall[:, i, j, :] for i, j in self.canon_pairs], axis=1).reshape(7 * n_can, -1)
            cX_can = self._c2c_inplace(idx, cp, inverse=True, tag="x_c").reshape(7, n_can, n, n)

        total = 0.0 + 0.0j

        if auto:
            # ---- auto spectrum: no y-side FFTs, term 4 = conj(term 1) ----
            # A. self-conjugate pair(s) (0, 0) on the half plane
            if n_self:
                Y1s = P["Y1h_self"]                                  # (n_self, n, nh)
                # Term 1 + Term 4 = 2 * Re(Wh * cX1 * Y1h); Term 2, 3: hY2 = sx * cX2, hY3 = sx * cX3
                t1 = np.sum(cX_self[:3] * Y1s[None], axis=1)         # (3, n, nh)
                x20, x21 = cX_self[3], cX_self[4]
                x30, x31 = cX_self[5], cX_self[6]
                a0 = 2.0 * t1[0] + sx * np.sum(x20 * x20 + x30 * x30, axis=0)
                a1 = 2.0 * t1[1] + sx * np.sum(2.0 * x20 * x21 + 2.0 * x30 * x31, axis=0)
                a2 = 2.0 * t1[2] + sx * np.sum(x21 * x21 + x31 * x31, axis=0)
                total += np.sum(((Wh_half[0] * a0 + Wh_half[1] * a1 + Wh_half[2] * a2).real) * wt[None, :])

            # B. Canonical pairs on full plane (each pair + its conjugate partner = 2 * Re(...))
            if n_can:
                Y1c = P["Y1h_canon"]                                 # (n_can, n, n)
                # Term 1 + Term 4 for canonical pairs + their conjugate partners:
                # For each canon pair: Term1 + Term4 = 2*Re(val), and conjugate partner adds another 2*Re(val) -> 4 Re
                t1_c = np.sum(cX_can[:3] * Y1c[None], axis=1)        # (3, n, n)
                total += 4.0 * np.sum(Wh_full * t1_c).real

                # Term 2 + Term 3 for canonical pairs:
                # Classify each canon pair p = (i, j) by its transpose (j, i):
                #   Case 1: (j, i) == conj(i, j)  [e.g. (+2, -2)]: hY2[d, i, j] = sx * cX2[d, i, j] (no reflection)
                #   Case 2: (j, i) == (i, j)      [e.g. (+2, +2)]: hY2[d, i, j] = conj(refl(cX2[d, i, j]))
                #   Case 3: (j, i) is another canon pair q > p [e.g. (0, +2) and (+2, 0)]:
                #           pair p and pair q are complex conjugates after Wh sum -> do p once with weight 4 Re
                can_idx = {pair: idx_p for idx_p, pair in enumerate(self.canon_pairs)}
                W0, W1, W2 = Wh_full[0], Wh_full[1], Wh_full[2]
                done_t = set()
                rbuf = self._buf_c.get(("refl", 4))
                if rbuf is None:
                    rbuf = np.empty((4, n, n), complex)
                    self._buf_c[("refl", 4)] = rbuf
                for p, (i, j) in enumerate(self.canon_pairs):
                    if p in done_t:
                        continue
                    x20, x21, x30, x31 = cX_can[3, p], cX_can[4, p], cX_can[5, p], cX_can[6, p]
                    if (j, i) == self.conj_map[(i, j)]:
                        # Case 1: (+2, -2): hY2 = sx * cX2, hY3 = sx * cX3 (no reflection)
                        a0 = sx * (x20 * x20 + x30 * x30)
                        a1 = sx * (2.0 * x20 * x21 + 2.0 * x30 * x31)
                        a2 = sx * (x21 * x21 + x31 * x31)
                        total += 2.0 * np.sum(W0 * a0 + W1 * a1 + W2 * a2).real
                    elif (j, i) == (i, j):
                        # Case 2: (+2, +2): self-transpose (reflection of p only)
                        _refl2d(cX_can[3:7, p], out=rbuf)
                        np.conj(rbuf, out=rbuf)
                        y20, y21, y30, y31 = rbuf[0], rbuf[1], rbuf[2], rbuf[3]
                        a0 = x20 * y20 + x30 * y30
                        a1 = x20 * y21 + x21 * y20 + x31 * y30 + x30 * y31
                        a2 = x21 * y21 + x31 * y31
                        total += 2.0 * np.sum(W0 * a0 + W1 * a1 + W2 * a2).real
                    else:
                        # Case 3: (j, i) is another canon pair q (or its conjugate)
                        if (j, i) in can_idx:
                            q = can_idx[(j, i)]
                            done_t.add(q)
                            _refl2d(cX_can[3:7, q], out=rbuf)
                            np.conj(rbuf, out=rbuf)
                            y20, y21, y30, y31 = rbuf[0], rbuf[1], rbuf[2], rbuf[3]
                            a0 = x20 * y20 + x30 * y30
                            a1 = x20 * y21 + x21 * y20 + x31 * y30 + x30 * y31
                            a2 = x21 * y21 + x31 * y31
                            # p + q (= conj of p) + conj_partner(p) + conj_partner(q) = 4 Re
                            total += 4.0 * np.sum(W0 * a0 + W1 * a1 + W2 * a2).real
                        else:
                            # (j, i) = conj(q) for some canon pair q -> hY2[d, i, j] = sx * cX2[d, q] (no reflection)
                            q = can_idx[self.conj_map[(j, i)]]
                            done_t.add(q)
                            y20, y21, y30, y31 = cX_can[3, q], cX_can[4, q], cX_can[5, q], cX_can[6, q]
                            a0 = sx * (x20 * y20 + x30 * y30)
                            a1 = sx * (x20 * y21 + x21 * y20 + x31 * y30 + x30 * y31)
                            a2 = sx * (x21 * y21 + x31 * y31)
                            total += 4.0 * np.sum(W0 * a0 + W1 * a1 + W2 * a2).real
            return complex(total) / n ** 2

        # ---- Cross-spectrum with spin-conjugation symmetry ----
        HA, HB = H_pair
        Yall = self._contract_Y(P["gy"], np.conj(P["u1"]), np.conj(P["u2"]), HA, HB)

        # A. Self-conjugate pair(s) on half-plane (r2c)
        if n_self:
            sp = np.stack([Yall[:, i, j, :] for i, j in self.self_pairs], axis=1).reshape(7 * n_self, -1)
            hY_self = self._r2c_half(idx, sp.real if sy == 1 else sp.imag, inverse=False, tag="y_r").reshape(7, n_self, n, nh)
            if sy == -1:
                hY_self *= 1j
            X4s, Y1s = P["X4h_self"], P["Y1h_self"]
            a0 = np.sum(cX_self[0] * Y1s + cX_self[3] * hY_self[3] + cX_self[5] * hY_self[5] + X4s * hY_self[0], axis=0)
            a1 = np.sum(cX_self[1] * Y1s + cX_self[3] * hY_self[4] + cX_self[4] * hY_self[3]
                        + cX_self[6] * hY_self[5] + cX_self[5] * hY_self[6] + X4s * hY_self[1], axis=0)
            a2 = np.sum(cX_self[2] * Y1s + cX_self[4] * hY_self[4] + cX_self[6] * hY_self[6] + X4s * hY_self[2], axis=0)
            prod = Wh_half[0] * a0 + Wh_half[1] * a1 + Wh_half[2] * a2
            if sxy == 1:
                total += np.sum(prod.real * wt[None, :])
            else:
                total += 1j * np.sum(prod.imag * wt[None, :])

        # B. Canonical pairs on full plane (c2c; partner = sxy conj(canonical))
        if n_can:
            cp = np.stack([Yall[:, i, j, :] for i, j in self.canon_pairs], axis=1).reshape(7 * n_can, -1)
            hY_can = self._c2c_inplace(idx, cp, inverse=False, tag="y_c").reshape(7, n_can, n, n)
            X4c, Y1c = P["X4h_canon"], P["Y1h_canon"]
            a0 = np.sum(cX_can[0] * Y1c + cX_can[3] * hY_can[3] + cX_can[5] * hY_can[5] + X4c * hY_can[0], axis=0)
            a1 = np.sum(cX_can[1] * Y1c + cX_can[3] * hY_can[4] + cX_can[4] * hY_can[3]
                        + cX_can[6] * hY_can[5] + cX_can[5] * hY_can[6] + X4c * hY_can[1], axis=0)
            a2 = np.sum(cX_can[2] * Y1c + cX_can[4] * hY_can[4] + cX_can[6] * hY_can[6] + X4c * hY_can[2], axis=0)
            v = np.sum(Wh_full[0] * a0 + Wh_full[1] * a1 + Wh_full[2] * a2)
            total += (2.0 * v.real) if sxy == 1 else (2j * v.imag)

        return complex(total) / n ** 2

    def ring_ref(self, L, q, P=None, Wh=None):
        """Reference (unreduced) ring for tests: the same value as ring with 16 na^2 FFTs."""
        if not self.act:
            return 0j
        P = P or self._prep(L)
        Wh = self.kernels(q)[0] if Wh is None else (Wh[0] if isinstance(Wh, tuple) else Wh)
        FA, HA = self._sides(P, q, 1)
        FB, HB = self._sides(P, q, -1)
        gx, gy, u1, u2 = P["gx"], P["gy"], P["u1"], P["u2"]
        cu1, cu2 = np.conj(u1), np.conj(u2)
        ein = np.einsum
        # X1_{bd, cc'} = sum gx^{bb'} FA_{b,bc} FB_{d,b'c'}           Y1_{cc'} = gy^{cc'} cu_c(l3) cu_c'(l4)
        X1 = ein("ijn,bicn,djkn->bdckn", gx, FA, FB).reshape(4, *gx.shape)
        # X2_{b, cb'} = sum_b gx^{bb'} FA_{b,bc} u_b'(l2)              Y2_{d, cb'} = sum_c' gy^{cc'} cu_c(l3) HB_{d,b'c'}
        X2 = ein("ijn,bicn,jn->bcjn", gx, FA, u2)
        Y2 = ein("ckn,cn,djkn->dcjn", gy, cu1, HB)
        # X3_{d, bc'} = sum_b' gx^{bb'} u_b(l1) FB_{d,b'c'}           Y3_{b, bc'} = sum_c gy^{cc'} HA_{b,bc} cu_c'(l4)
        X3 = ein("ijn,in,djkn->dikn", gx, u1, FB)
        Y3 = ein("ckn,bicn,kn->bikn", gy, HA, cu2)
        # X4_{bb'} = gx^{bb'} u_b(l1) u_b'(l2)                          Y4_{bd, bb'} = sum gy^{cc'} HA_{b,bc} HB_{d,b'c'}
        Y4 = ein("ckn,bicn,djkn->bdijn", gy, HA, HB).reshape(4, *gy.shape)
        idx = P["idx"]
        cX1 = self._fft(idx, X1, inverse=True)
        cX2, cX3 = self._fft(idx, X2, inverse=True), self._fft(idx, X3, inverse=True)
        hY2, hY3, hY4 = self._fft(idx, Y2), self._fft(idx, Y3), self._fft(idx, Y4)
        X4h = self._fft(idx, (gx * u1[:, None] * u2[None, :])[None], inverse=True)[0]
        Y1h = self._fft(idx, (gy * cu1[:, None] * cu2[None, :])[None])[0]
        acc = {}
        for b in range(2):
            for d in range(2):
                acc[b, d] = ((cX1[2 * b + d] * Y1h).sum((0, 1)) + (cX2[b] * hY2[d]).sum((0, 1))
                             + (cX3[d] * hY3[b]).sum((0, 1)) + (X4h * hY4[2 * b + d]).sum((0, 1)))
        tot = Wh[0] * acc[0, 0] + Wh[1] * (acc[0, 1] + acc[1, 0]) + Wh[2] * acc[1, 1]
        return complex(tot.sum()) / self.n ** 2

    def ring_direct(self, L, q):
        """Brute-force double sum over the lattice points (small lattices only), with f2 from FlatN2.f2."""
        if not self.act:
            return 0j
        P = self._prep(L)
        l1, l2, gx, gy = P["l1"], P["l2"], P["gx"], P["gy"]
        q = np.asarray(q, float)
        tot = 0.0
        for i in range(l1.shape[1]):
            s1, s2 = l1[:, i:i + 1], l2[:, i:i + 1]
            d = s1 - l1                                             # P = l1 - l3 for all l3
            qq = np.broadcast_to(q[:, None], d.shape)
            fa = self.f2(np.broadcast_to(s1, d.shape), l1, qq, d - qq)
            fb = self.f2(np.broadcast_to(s2, d.shape), l2, -qq, qq - d)
            c = self._ppw(np.hypot(*(d - qq)), np.hypot(*q))
            tot += np.einsum("ij,ckn,icn,jkn,n->", gx[:, :, i], gy, fa, fb, c)
        return complex(tot)

    def N2u(self, Ls, nq=(32, 16), qmin=None, quadrant=None, verbose=False, batch=8):
        """Unnormalized N2 at the integer multipoles Ls (complex array).  nq: (radial Gauss-Legendre nodes in sqrt(q),
        angular nodes over the full circle, a multiple of 4); qmin: lower cut of both lens modes (default the
        instance's; with qmax the upper).  The symmetrized weights make the integrand even in q, so only the half circle is evaluated.
        quadrant: integrate one quadrant using also the reflection q_y -> -q_y, which holds for parity-even or
        parity-odd pairs of estimators of the same kind (e.g. lensing x lensing, curl x curl); None checks it at
        one q per L.  batch: number of L done together, which share the lens-mode kernels but are all held in memory
        (at lmax 3000 about 10 MB each for T and 50 MB for TEB).  The lens modes are distributed over the threads."""
        Ls = _check_Ls(Ls)
        if qmin is not None and float(qmin) != self.qmin:
            if not 0 <= float(qmin) < self.qmax:
                raise ValueError(f"need 0 <= qmin < qmax, not qmin = {qmin}, qmax = {self.qmax}")
            m = copy.copy(self)                    # this instance keeps its qmin
            m.qmin = float(qmin)
            return m.N2u(Ls, nq, None, quadrant, verbose, batch)
        if len(Ls) == 0 or not self.act:
            return np.zeros(len(Ls), complex)
        if int(batch) < 1:
            raise ValueError("batch must be at least 1")
        if len(Ls) > batch:
            return np.concatenate([self.N2u(Ls[i:i + int(batch)], nq, None, quadrant, verbose, batch)
                                   for i in range(0, len(Ls), int(batch))])
        qmin = self.qmin
        nr, nphi = nq
        if nphi % 4:
            raise ValueError("the angular node count must be a multiple of 4")
        xg, wg = wigner.gl_unit(nr)
        a, b = np.sqrt(qmin), np.sqrt(self.qmax)
        tq = 0.5 * (b - a) * (xg + 1) + a
        rq, wr = tq ** 2, 0.5 * (b - a) * wg * 2 * tq ** 3
        phis = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        preps = {L: self._prep(L) for L in Ls}
        quad = {}
        for L in Ls:
            if quadrant is None:
                r0 = rq[nr // 2]
                qs = [r0 * np.array([np.cos(p), np.sin(p)]) for p in (0.37, -0.37)]
                v = [self.ring(L, qv, preps[L]) for qv in qs]
                quad[L] = abs(v[1] - v[0]) <= 1e-8 * abs(v[0])        # (also when the integrand vanishes)
            else:
                quad[L] = bool(quadrant)
        modes = [(r, w * self._pp(r), ph) for r, w in zip(rq, wr) for ph in phis[phis < np.pi]
                 if self._pp(r) != 0 and (ph < np.pi / 2 or not all(quad.values()))]
        if verbose:
            print(f"N2u: L = {Ls[0]}..{Ls[-1]}, {len(modes)} lens modes", flush=True)

        def ring(m, mode):
            r, w, ph = mode
            qv = r * np.array([np.cos(ph), np.sin(ph)])
            Wh = m.kernels(qv)
            return [0.0 if quad[L] and ph > np.pi / 2 else
                    (4 if quad[L] else 2) * w * (2 * np.pi / nphi) * m.ring(L, qv, preps[L], Wh) for L in Ls]

        def work(modes_):
            m = copy.copy(self)                        # its own work buffers; the rest is only read
            m._buf_c, m._buf_r, m._nt = {}, {}, 1
            return [ring(m, mode) for mode in modes_]
        nt = min(self.nt, len(modes))
        if nt > 1:
            with ThreadPoolExecutor(nt) as pool:
                parts = list(pool.map(work, [modes[i::nt] for i in range(nt)]))
        else:
            parts = [[ring(self, mode) for mode in modes]]
        out = np.sum([v for part in parts for v in part] or [[0.0] * len(Ls)], axis=0).astype(complex)
        return out * (self.dl ** 2 / (2 * np.pi) ** 2) ** 2 / (2 * np.pi) ** 2
