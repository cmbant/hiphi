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
import ctypes
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import ducc0

from .. import config, wigner
from ..estimators import COMPS, _U, cov_to_spin
from ._clib import EstDataC, call
from .biases import NEG, FlatSkyBiases, _spin_conj_sign


def _interp(a, t):
    """Linear interpolation of the spectrum a (index = multipole; complex allowed) at t >= -1, zero beyond the end."""
    n = len(a) - 1
    tc = np.clip(t, 0, n)
    i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
    f = tc - i
    v = a[i] * (1 - f) + a[np.minimum(i + 1, n)] * f
    return np.where(t <= n, v, 0.0)


def _interp_cell(a, t):
    """Linear interpolation of the spectrum a (index = multipole) at t, continued by the end values over one cell
    (t in [-1, 0) and (n, n + 1], n = len(a) - 1: the half cells about the end multipoles), zero beyond."""
    a = np.atleast_1d(a)
    n = len(a) - 1
    tc = np.clip(t, 0, n)
    i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
    f = tc - i
    v = a[i] * (1 - f) + a[np.minimum(i + 1, n)] * f
    return np.where((t >= -1) & (t <= n + 1), v, 0.0)


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)              # (keeps a reference to a, which may be a temporary)


def _sums(W, terms1, terms4):
    """Sums over the lattice of FFT modes (the last two axes) sharing W = (W_xx, W_xy, W_yy) (3, n, m):
    of (W_xx X_0 + W_xy X_1 + W_yy X_2) Y for each (X (3, n, m), Y (n, m)) of terms1, and
    of W_bd (X2_b Y2_d + X3_d Y3_b) for each (X, Y, refl) of terms4, X, Y = (X2_x, X2_y, X3_x, X3_y); refl: conj(Y(-k)) in
    place of Y(k).  Returns two complex arrays."""
    arrays = [W] + [a for t in (*terms1, *terms4) for a in t[:2]]
    assert all(a.dtype == W.dtype and a.flags.c_contiguous for a in arrays)
    ptrs = lambda v: (ctypes.c_void_p * len(v))(*(a.ctypes.data for a in v))  # noqa: E731
    out1, out4 = np.zeros(len(terms1), complex), np.zeros(len(terms4), complex)
    refl = np.array([t[2] for t in terms4], dtype=np.int32)
    call("n2_sum_f" if W.dtype == np.complex64 else "n2_sum_d", *(ctypes.c_long(n) for n in W.shape[1:]), _ptr(W),
         ctypes.c_int(len(terms1)), ptrs([t[0] for t in terms1]), ptrs([t[1] for t in terms1]), _ptr(out1),
         ctypes.c_int(len(terms4)), ptrs([t[0] for t in terms4]), ptrs([t[1] for t in terms4]), _ptr(refl), _ptr(out4))
    return out1, out4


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


class PackedEstimators:
    """Estimators in the form used by the C kernels (EstData), with the weights of the legs cached.  Uses self.shift, self.edge (the
    width of the edges of the bands of multipoles) and the dict self._est_cache."""

    def _est_static(self, est, act):
        """Cache transposed leg weight table and unique bands of `est` restricted to `act`."""
        key = (id(est), act)
        hit = self._est_cache.get(key)
        if hit is not None and hit[0] is est:              # the entry keeps est alive, so its id is not reused
            return hit[1]
        na = len(act)
        act_map = {COMPS[i]: ia for ia, i in enumerate(act)}
        lmax_p1 = est.lmax + 1
        legs, leg_idx = [], {}
        leg_s = []
        bands, band_map = [], {}
        ent_leg, ent_ia, ent_band, ent_cols = [], [], [], []
        def add_leg(leg):
            lid = id(leg)
            if lid in leg_idx:
                return leg_idx[lid]
            u = len(legs)
            leg_idx[lid] = u
            legs.append(leg)
            leg_s.append(int(leg.s))
            cw = est.cW(leg)
            for b, w in cw.items():
                if b in act_map:
                    ia = act_map[b]
                    nz = np.flatnonzero(w)
                    if len(nz):
                        bpair = (int(nz[0]), int(nz[-1]))
                        if bpair not in band_map:
                            band_map[bpair] = len(bands)
                            bands.append(bpair)
                        ent_leg.append(u)
                        ent_ia.append(ia)
                        ent_band.append(band_map[bpair])
                        col = np.zeros(lmax_p1, dtype=np.complex128)
                        col[:len(w)] = w[:lmax_p1]
                        ent_cols.append(col)
            return u
        term_A, term_B, term_h_arrs, term_S = [], [], [], []
        for t in est.terms:
            uA = add_leg(t.A)
            uB = add_leg(t.B)
            term_A.append(uA)
            term_B.append(uB)
            term_h_arrs.append(np.atleast_1d(t.h))
            term_S.append(int(t.S))
        n_ent, n_bands = len(ent_leg), len(bands)
        leg_s_a = np.ascontiguousarray(leg_s, dtype=np.int32)
        band_i0_a = np.ascontiguousarray([b[0] for b in bands], dtype=np.int32)
        band_i1_a = np.ascontiguousarray([b[1] for b in bands], dtype=np.int32)
        ent_leg_a = np.ascontiguousarray(ent_leg, dtype=np.int32)
        ent_ia_a = np.ascontiguousarray(ent_ia, dtype=np.int32)
        ent_band_a = np.ascontiguousarray(ent_band, dtype=np.int32)
        # Transposed layout (lmax + 1, n_ent) so all leg weights at multipole l are contiguous in L1 cache
        leg_w_a = np.ascontiguousarray(np.column_stack(ent_cols) if ent_cols else np.zeros((lmax_p1, 0), np.complex128),
                                       dtype=np.complex128)
        if n_bands:
            i0_min, i1_max = int(band_i0_a.min()), int(band_i1_a.max())
        else:
            i0_min, i1_max = 1, -1
        res = (na, len(legs), n_ent, n_bands, leg_s_a, band_i0_a, band_i1_a, ent_leg_a, ent_ia_a, ent_band_a, leg_w_a,
               term_A, term_B, term_h_arrs, term_S, i0_min, i1_max)
        self._est_cache[key] = (est, res)
        return res

    def _pack_est(self, est, L, act):
        """Build EstDataC for `est` at fixed external wavevector L = (Lx, Ly), or exact integer multipole L (along x)."""
        (na, nlegs, n_ent, n_bands, leg_s_a, band_i0_a, band_i1_a, ent_leg_a, ent_ia_a, ent_band_a, leg_w_a,
         term_A, term_B, term_h_arrs, term_S, i0_min, i1_max) = self._est_static(est, act)
        tA, tB, th = [], [], []
        if np.ndim(L) == 0:
            Li = int(L)
            for uA, uB, harr, S in zip(term_A, term_B, term_h_arrs, term_S):
                if 0 <= Li < len(harr) and harr[Li] != 0:
                    tA.append(uA)
                    tB.append(uB)
                    th.append(complex(harr[Li]))
        else:
            tL = float(np.hypot(L[0], L[1])) - self.shift
            aL = float(np.arctan2(L[1], L[0]))
            for uA, uB, harr, S in zip(term_A, term_B, term_h_arrs, term_S):
                hv = complex(_interp_cell(harr, tL))
                if hv != 0.0:
                    tA.append(uA)
                    tB.append(uB)
                    th.append(hv * np.exp(-1j * S * aL))
        tA_a = np.ascontiguousarray(tA, dtype=np.int32)
        tB_a = np.ascontiguousarray(tB, dtype=np.int32)
        th_a = np.ascontiguousarray(th, dtype=np.complex128)
        ed = EstDataC()
        ed.na = na
        ed.nlegs = nlegs
        ed.n_ent = n_ent
        ed.n_bands = n_bands
        ed.leg_s = leg_s_a.ctypes.data
        ed.band_i0 = band_i0_a.ctypes.data
        ed.band_i1 = band_i1_a.ctypes.data
        ed.ent_leg = ent_leg_a.ctypes.data
        ed.ent_ia = ent_ia_a.ctypes.data
        ed.ent_band = ent_band_a.ctypes.data
        ed.leg_w = leg_w_a.ctypes.data
        ed.nterms = len(tA)
        ed.term_A = tA_a.ctypes.data
        ed.term_B = tB_a.ctypes.data
        ed.term_h = th_a.ctypes.data
        if i0_min <= i1_max:
            rmin = max(0.0, i0_min - 0.5 - 0.5 * self.edge + self.shift - 1e-12)
            rmax = i1_max + 0.5 + 0.5 * self.edge + self.shift + 1e-12
            ed.rmin2 = 0.0 if rmin <= 0.0 else rmin * rmin
            ed.rmax2 = rmax * rmax
        else:
            ed.rmin2, ed.rmax2 = 1.0, 0.0
        keep = (leg_s_a, band_i0_a, band_i1_a, ent_leg_a, ent_ia_a, ent_band_a, leg_w_a, tA_a, tB_a, th_a)
        return ed, keep


class FlatN2(PackedEstimators):
    """N2 pair bias of estimators x, y on the flat sky.

    Cresp: (lr + 1, 3, 3) TEB response spectra to any lr >= lmax (the intermediate momenta of f2 exceed the CMB
    multipoles; taken as zero beyond lr, so give them to well above lmax: Reconstruction uses all of its spectra);
    clpp: C^phiphi_L.  dl: lattice spacing (default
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
        # for the C kernels: the gradient spectra, or H_xx, H_xy, H_yy over p^2 in the frame of p
        na = len(self.act)
        self._H = np.ascontiguousarray(self.Cs if self._Hs is None else self._Hs.reshape(-1, 3, na, na), dtype=complex)
        self.clpp = np.asarray(clpp, dtype=float)
        self.qmax = float(self.lmax + 2000.0 if qmax is None else qmax)
        if len(self.clpp) - 1 < self.qmax - shift:
            raise ValueError(f"clpp ends at L = {len(self.clpp) - 1} < qmax = {self.qmax:g}, the largest lens mode (default "
                             "lmax + 2000): give C^phiphi to there, or a smaller qmax")
        self.shift, self.dl, self.edge = shift, dl, dl
        self._est_cache = {}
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
        # the canonical pairs (p, k, reflected, multiplicity) of terms 2 and 3 of an auto-spectrum: see ring
        can_idx = {pair: p for p, pair in enumerate(self.canon_pairs)}
        self._can_auto_pairs = []
        for p, (i, j) in enumerate(self.canon_pairs):
            direct = (j, i) in can_idx
            k = can_idx[(j, i) if direct else self.conj_map[(j, i)]]
            if k >= p:
                self._can_auto_pairs.append((p, k, direct, 2 if k == p else 4))
        self._bufs = {}                                   # reusable work arrays, see _buf

    def _buf(self, name, shape, dtype):
        """An uninitialized work array, reused by later calls with the same name, shape and type."""
        key = (name, shape, np.dtype(dtype).char)
        if key not in self._bufs:
            self._bufs[key] = np.empty(shape, dtype)
        return self._bufs[key]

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
        c = lambda a, t=complex: np.ascontiguousarray(a, dtype=t)  # noqa: E731
        l1, l2 = (c([p["x"][keep], p["y"][keep]], float) for p in (p1, p2))
        P = dict(idx=idx[keep], gx=c(gx_sym[..., keep]), gy=c(gy[..., keep]), auto=auto, l1=l1, l2=l2,
                 u1=c(self._u(*l1)), u2=c(self._u(*l2)))
        # the parts of the links that do not depend on the lens mode
        na, grad = len(self.act), self._Hs is None
        P["H12"] = np.empty((len(keep), 2, (1 if grad else 3) * na ** 2), complex)
        call("n2_prep_h_c", ctypes.c_long(len(keep)), ctypes.c_int(na), _ptr(c(self.ca, np.int32)), _ptr(l1), _ptr(l2),
             ctypes.c_double(self.shift), ctypes.c_long(len(self._H) - 1), _ptr(self._H), ctypes.c_int(grad), _ptr(P["H12"]))
        sig_x = _spin_conj_sign(P["gx"], self.neg_act) if self.cs_conj else None
        sig_y = sig_x if auto else (_spin_conj_sign(P["gy"], self.neg_act) if self.cs_conj else None)
        P["sig_x"], P["sig_y"] = sig_x, sig_y
        P["use_spin_red"] = (sig_x is not None and sig_y is not None)

        # Pre-transform X4 and Y1 in the exact layout needed by ring()
        X4 = P["gx"] * P["u1"][:, None] * P["u2"][None, :]
        if P["use_spin_red"]:
            # Store self_pairs as r2c half-plane and canon_pairs as c2c full-plane (copies: these are work arrays)
            if self.self_pairs:
                sp = np.stack([X4[i, j] for i, j in self.self_pairs], axis=0)
                xh = self._r2c(P["idx"], sp.real if sig_x == 1 else sp.imag, inverse=True, tag="px_r").copy()
                if sig_x == -1:
                    xh *= 1j
                P["X4h_self"] = xh
            if self.canon_pairs:
                cp = np.stack([X4[i, j] for i, j in self.canon_pairs], axis=0)
                P["X4h_canon"] = self._c2c(P["idx"], cp, inverse=True, tag="px_c").copy()
            if auto:
                if self.self_pairs:
                    P["Y1h_self"] = np.conj(P["X4h_self"])
                if self.canon_pairs:
                    P["Y1h_canon"] = np.conj(P["X4h_canon"])
            else:
                Y1 = P["gy"] * np.conj(P["u1"])[:, None] * np.conj(P["u2"])[None, :]
                if self.self_pairs:
                    sp = np.stack([Y1[i, j] for i, j in self.self_pairs], axis=0)
                    yh = self._r2c(P["idx"], sp.real if sig_y == 1 else sp.imag, inverse=False, tag="py_r").copy()
                    if sig_y == -1:
                        yh *= 1j
                    P["Y1h_self"] = yh
                if self.canon_pairs:
                    cp = np.stack([Y1[i, j] for i, j in self.canon_pairs], axis=0)
                    P["Y1h_canon"] = self._c2c(P["idx"], cp, inverse=False, tag="py_c").copy()
        else:
            na = len(self.act)
            P["X4h"] = self._c2c(P["idx"], X4.reshape(na * na, -1), inverse=True, tag="px_g").reshape(na, na, n, n).copy()
            if auto:
                P["Y1h"] = np.conj(P["X4h"])
            else:
                Y1 = P["gy"] * np.conj(P["u1"])[:, None] * np.conj(P["u2"])[None, :]
                P["Y1h"] = self._c2c(P["idx"], Y1.reshape(na * na, -1), inverse=False, tag="py_g").reshape(na, na, n, n).copy()
        return P

    def _worker(self, nthreads=1):
        """A copy for one thread, with its own work arrays; the rest is shared and only read."""
        m = copy.copy(self)
        m._bufs, m._nt = {}, nthreads
        return m

    @staticmethod
    def _reflects(f, radii, empty=False, tol=1e-8):
        """Whether f(q) is the same at q and its reflection q_y -> -q_y, checked at the first of a few of the radii where it does
        not vanish (empty: the answer if it vanishes at all of them)."""
        n = len(radii) - 1
        for r in dict.fromkeys(radii[int(t * n)] for t in (0.5, 0.25, 0.75, 0, 1)) if n >= 0 else ():
            v = [f(r * np.array([np.cos(p), np.sin(p)])) for p in (0.37, -0.37)]
            if any(v):
                return bool(abs(v[1] - v[0]) <= tol * max(np.abs(v)))
        return empty

    def _fft(self, idx, a, inverse=False):
        """2D FFTs (..., n, n) of the values a (..., npts) at the points idx; inverse=True gives sum_s a(s) exp(+i k.s) (for
        the x side of the correlations)."""
        return self._c2c(idx, a.reshape(int(np.prod(a.shape[:-1])), a.shape[-1]), inverse, tag="fft").reshape(*a.shape[:-1], self.n, self.n).copy()

    def _rows(self, idx):
        """The row slices with lattice points idx, about half of the rows: 0..a and b..n - 1 (or all, if not of that form)."""
        used = np.zeros(self.n, bool)
        used[idx // self.n] = True
        gap = np.flatnonzero(~used)
        if len(gap) and not used[gap[0]:gap[-1]].any():
            return [r for r in (slice(0, gap[0]), slice(gap[-1] + 1, self.n)) if r.stop > r.start]
        return [slice(0, self.n)]

    def _fft2(self, b, rows, inverse):
        """In-place 2D FFT of b (n, n), nonzero in the given rows only: the first of the two transforms is done only for these."""
        kw = dict(forward=not inverse, nthreads=self.nt, inorm=0)
        for r in rows:
            ducc0.fft.c2c(b[r], axes=(1,), out=b[r], **kw)
        ducc0.fft.c2c(b, axes=(0,), out=b, **kw)

    def _c2c(self, idx, arr, inverse=False, tag="x", dtype=complex):
        """2D FFTs (m, n, n) of the values arr (m, npts) at the points idx, in a work array."""
        n = self.n
        buf = self._buf(tag, (len(arr), n, n), dtype)
        rows = self._rows(idx)
        for b, a in zip(buf, arr):
            b.fill(0.0)
            b.reshape(-1)[idx] = a
            self._fft2(b, rows, inverse)
        return buf

    def _r2c(self, idx, arr, inverse=False, tag="r", dtype=float):
        """Half-plane 2D FFTs (m, n, n // 2 + 1) of the real values arr (m, npts) at the points idx, in a work array."""
        n = self.n
        half = self._buf(tag, (len(arr), n, n // 2 + 1), np.result_type(dtype, np.complex64))
        b = self._buf("real", (n, n), dtype)
        kw = dict(forward=True, nthreads=self.nt, inorm=0)
        rows = self._rows(idx)
        for h, a in zip(half, arr):
            h.fill(0.0)
            for r in rows:
                b[r] = 0.0
            b.reshape(-1)[idx] = a
            for r in rows:
                ducc0.fft.r2c(b[r], axes=(1,), out=h[r], **kw)
            ducc0.fft.c2c(h, axes=(0,), out=h, **kw)
            if inverse:
                np.conj(h, out=h)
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
        f2(l1, l3; q, d - q)) or link B (sgn = -1: f2(l2, l4; -q, q - d)); l3, l4 run over the same points as l1, l2.
        P["M1"], P["M2"]: _Htab at l1 and l2."""
        la, Ma, ua = (P["l1"], P["M1"], P["u1"]) if sgn > 0 else (P["l2"], P["M2"], P["u2"])
        qv = np.asarray(q, float)[:, None]
        # s side: p = la (S = {}, +) and p = la - sgn q (S = {1}, -);  t side: p = lb + sgn q (S = {2}, -), p = lb (+)
        H0 = self._QH(Ma, q)
        F = H0 - self._QH(self._Htab(la - sgn * qv), q)
        F = ua[None, :, None, :] * F
        H = H0 - self._QH(self._Htab(la + sgn * qv), q)
        H = H * np.conj(ua)[None, None, :, :]
        return F, H

    def _links(self, P, q, yside, self_pairs, pairs, sig=1, dtype=complex):
        """The products of the weight and the links with a common lattice point, [X1_xx, X1_xy+yx, X1_yy, X2_x, X2_y, X3_x, X3_y]
        (or Y4, Y2, Y3 for yside; see ring_ref), as work arrays (spin pairs, 7, npts): for self_pairs the real (sig = 1) or
        imaginary (-1) part, and for pairs the complex values; dtype: complex, or complex64 for single precision."""
        npts = P["l1"].shape[1]
        single = np.dtype(dtype) == np.complex64
        out = (self._buf(f"links_s{yside}", (len(self_pairs), 7, npts), np.float32 if single else float),
               self._buf(f"links_c{yside}", (len(pairs), 7, npts), dtype))
        i32 = lambda v: np.ascontiguousarray(v, dtype=np.int32)  # noqa: E731
        ij = [i32([p[k] for p in prs]) for prs in (self_pairs, pairs) for k in (0, 1)]
        ca, q = i32(self.ca), np.ascontiguousarray(q, dtype=float)
        call("n2_links_c", ctypes.c_long(npts), ctypes.c_int(len(self.act)), _ptr(ca),
             *(_ptr(P[k]) for k in ("l1", "l2", "u1", "u2", "gy" if yside else "gx")), _ptr(q), ctypes.c_double(self.shift),
             ctypes.c_long(len(self._H) - 1), _ptr(self._H), ctypes.c_int(self._Hs is None), _ptr(P["H12"]), ctypes.c_int(yside),
             ctypes.c_int(len(self_pairs)), _ptr(ij[0]), _ptr(ij[1]), ctypes.c_int(sig), _ptr(out[0]),
             ctypes.c_int(len(pairs)), _ptr(ij[2]), _ptr(ij[3]), _ptr(out[1]), ctypes.c_int(single))
        return out

    def ring(self, L, q, P=None, Wh=None):
        """Sum over the lattice points s, t of the integrand at the lens mode q (without the measure); even in q.
        Wh: kernels(q) (computed if None), shared by all L."""
        if not self.act:
            return 0j
        P = P or self._prep(L)
        if len(P["idx"]) == 0:
            return 0j
        if Wh is None:
            Wh_full, Wh_half = self.kernels(q)
        elif isinstance(Wh, tuple):
            Wh_full, Wh_half = Wh
        else:
            Wh_full = Wh
            Wh_half = Wh[:, :, :self.n // 2 + 1]

        auto = P["auto"]
        idx, n, nh = P["idx"], self.n, self.n // 2 + 1
        dt = Wh_full.dtype                               # of the transforms (complex64 in N2u)
        rdt = Wh_full.real.dtype
        total = 0.0 + 0.0j

        if not P["use_spin_red"]:
            # estimators without spin-conjugation symmetry (combined W_xy and auto-spectrum reductions only)
            na = len(self.act)
            pairs = [(i, j) for i in range(na) for j in range(na)]

            def full(yside):
                _, v = self._links(P, q, yside, [], pairs, dtype=dt)
                return self._c2c(idx, v.reshape(7 * na * na, -1), inverse=not yside, tag="y_g" if yside else "x_g",
                                 dtype=dt).reshape(na * na, 7, n, n)
            cX = full(0)
            t1 = [(cX[p, :3], P["Y1h"][ij]) for p, ij in enumerate(pairs)]
            if auto:
                r1, r4 = _sums(Wh_full, t1, [(cX[p, 3:], cX[j * na + i, 3:], True) for p, (i, j) in enumerate(pairs)])
                total = 2 * np.sum(r1.real) + np.sum(r4)
            else:
                hY = full(1)
                r1, r4 = _sums(Wh_full, t1 + [(hY[p, :3], P["X4h"][ij]) for p, ij in enumerate(pairs)],
                               [(cX[p, 3:], hY[p, 3:], False) for p in range(na * na)])
                total = np.sum(r1) + np.sum(r4)
            return complex(total) / n ** 2

        # Spin-conjugation-reduced sums: the self-conjugate pairs ((0, 0)) with half-plane r2c FFTs, and half of the other pairs
        sx, sy = P["sig_x"], P["sig_y"]
        part = (lambda v: v.real) if sx * sy == 1 else (lambda v: 1j * v.imag)
        n_self, n_can = len(self.self_pairs), len(self.canon_pairs)
        xs, xc = self._links(P, q, 0, self.self_pairs, self.canon_pairs, sx, dt)
        ys, yc = (None, None) if auto else self._links(P, q, 1, self.self_pairs, self.canon_pairs, sy, dt)

        if n_self:
            def half(v, sig, inverse, tag):
                h = self._r2c(idx, v.reshape(7 * n_self, -1), inverse=inverse, tag=tag, dtype=rdt).reshape(n_self, 7, n, nh)
                if sig == -1:
                    h *= 1j
                return h
            W = Wh_half * self._r2c_wt.astype(rdt)
            cX = half(xs, sx, True, "x_r")
            t1 = [(cX[p, :3], P["Y1h_self"][p]) for p in range(n_self)]
            if auto:                                            # term 4 = conj(term 1), hY2 = sx cX2, hY3 = sx cX3
                r1, r4 = _sums(W, t1, [(cX[p, 3:], cX[p, 3:], False) for p in range(n_self)])
                total += part(2 * np.sum(r1) + sx * np.sum(r4))
            else:
                hY = half(ys, sy, False, "y_r")
                r1, r4 = _sums(W, t1 + [(hY[p, :3], P["X4h_self"][p]) for p in range(n_self)],
                               [(cX[p, 3:], hY[p, 3:], False) for p in range(n_self)])
                total += part(np.sum(r1) + np.sum(r4))

        if n_can:
            def full(v, inverse, tag):
                return self._c2c(idx, v.reshape(7 * n_can, -1), inverse=inverse, tag=tag, dtype=dt).reshape(n_can, 7, n, n)
            cX = full(xc, True, "x_c")
            t1 = [(cX[p, :3], P["Y1h_canon"][p]) for p in range(n_can)]
            if auto:
                # term 4 = conj(term 1), and the conjugate partner of the pair: 4 times the real part of term 1.
                # terms 2 and 3: hY2[i, j] = conj(refl(cX2[j, i])), which is sx cX2 of the conjugate pair of (j, i).  The
                # contributions of (i, j) and (j, i) are conjugate: if both (or their conjugates) are in the list only the
                # first is done, with twice the weight
                r1, r4 = _sums(Wh_full, t1, [(cX[p, 3:], cX[k, 3:], direct) for p, k, direct, _ in self._can_auto_pairs])
                total += 4 * np.sum(r1.real)
                total += sum(mult * (1 if direct else sx) * v.real for v, (_, _, direct, mult) in zip(r4, self._can_auto_pairs))
            else:
                hY = full(yc, False, "y_c")
                r1, r4 = _sums(Wh_full, t1 + [(hY[p, :3], P["X4h_canon"][p]) for p in range(n_can)],
                               [(cX[p, 3:], hY[p, 3:], False) for p in range(n_can)])
                total += 2 * part(np.sum(r1) + np.sum(r4))
        return complex(total) / n ** 2

    def ring_ref(self, L, q, P=None, Wh=None):
        """Reference (unreduced) ring for tests: the same value as ring with 16 na^2 FFTs."""
        if not self.act:
            return 0j
        P = dict(P or self._prep(L))
        P.update(M1=self._Htab(P["l1"]), M2=self._Htab(P["l2"]))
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

    def N2u(self, Ls, nq=(32, 16), qmin=None, quadrant=None, verbose=False, batch=8, single=True):
        """Unnormalized N2 at the integer multipoles Ls (complex array).  nq: (radial Gauss-Legendre nodes in sqrt(q),
        angular nodes over the full circle, a multiple of 4); qmin: lower cut of both lens modes (default the
        instance's; with qmax the upper).  The symmetrized weights make the integrand even in q, so only the half circle is evaluated.
        quadrant: integrate one quadrant using also the reflection q_y -> -q_y, which holds for parity-even or
        parity-odd pairs of estimators of the same kind (e.g. lensing x lensing, curl x curl); None checks it at
        one q per L.  batch: number of L done together, which share the lens-mode kernels but are all held in memory
        (at lmax 3000 about 10 MB each for T and 50 MB for TEB).  The lens modes are distributed over the threads.
        single: transforms and lattice sums in single precision, which changes N2 by less than about 1e-5 of its size."""
        Ls = self.fb._check_out(Ls, self.x, self.y)
        if qmin is not None and float(qmin) != self.qmin:
            if not 0 <= float(qmin) < self.qmax:
                raise ValueError(f"need 0 <= qmin < qmax, not qmin = {qmin}, qmax = {self.qmax}")
            m = copy.copy(self)                    # this instance keeps its qmin
            m.qmin = float(qmin)
            return m.N2u(Ls, nq, None, quadrant, verbose, batch, single)
        if len(Ls) == 0 or not self.act:
            return np.zeros(len(Ls), complex)
        if int(batch) < 1:
            raise ValueError("batch must be at least 1")
        if len(Ls) > batch:
            return np.concatenate([self.N2u(Ls[i:i + int(batch)], nq, None, quadrant, verbose, batch, single)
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
        active = [r for r in rq if self._pp(r) != 0]
        quad = {L: self._reflects(lambda q: self.ring(L, q, P), active, len(P["idx"]) == 0) if quadrant is None else bool(quadrant)
                for L, P in preps.items()}
        modes = [(r, w * self._pp(r), ph) for r, w in zip(rq, wr) for ph in phis[phis < np.pi]
                 if self._pp(r) != 0 and (ph < np.pi / 2 or not all(quad.values()))]
        if verbose:
            print(f"N2u: L = {Ls[0]}..{Ls[-1]}, {len(modes)} lens modes", flush=True)

        # in single precision everything is scaled to about 1, against overflow and underflow
        scale = dict.fromkeys(Ls, 1.0)
        H = self._H
        top = lambda a: float(np.max(np.abs(a), initial=0.0)) or 1.0  # noqa: E731
        if single:
            hs = top(H)
            H = H / hs
            for L, P in preps.items():
                sc = {"X": top(P["gx"]), "Y": top(P["gy"])}
                scale[L] = sc["X"] * sc["Y"] * hs ** 2
                P.update(gx=P["gx"] / sc["X"], gy=P["gy"] / sc["Y"], H12=P["H12"] / hs)
                P.update({k: (v / sc[k[0]]).astype(np.complex64) for k, v in P.items() if k[:3] in ("X4h", "Y1h")})

        def ring(m, mode):
            r, w, ph = mode
            qv = r * np.array([np.cos(ph), np.sin(ph)])
            Wh = m.kernels(qv)
            w = w * 2 * np.pi / nphi
            if single:
                ws = top(Wh[1])
                Wh = tuple((a / ws).astype(np.complex64) for a in Wh)
                w = w * ws
            return [0.0 if quad[L] and ph > np.pi / 2 else
                    (4 if quad[L] else 2) * w * scale[L] * m.ring(L, qv, preps[L], Wh) for L in Ls]

        def work(modes_, nthreads=1):
            m = self._worker(nthreads)
            m._H = H
            return [ring(m, mode) for mode in modes_]
        nt = min(self.nt, len(modes))
        if nt > 1:
            with ThreadPoolExecutor(nt) as pool:
                parts = list(pool.map(work, [modes[i::nt] for i in range(nt)]))
        else:
            parts = [work(modes, self._nt)]
        out = np.sum([v for part in parts for v in part] or [[0.0] * len(Ls)], axis=0).astype(complex)
        return out * (self.dl ** 2 / (2 * np.pi) ** 2) ** 2 / (2 * np.pi) ** 2
