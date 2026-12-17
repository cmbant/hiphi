"""Independent check of FlatN2.ring on a small periodic box, sharing no code with FlatN2, f2, the spin basis or
FlatSkyBiases._G: the estimator matrix comes from probing a real-space Stokes (T, Q, U) estimator
-div(Xbar grad X^w) (and its curl) on unit modes, the second-order covariance response from the Stokes form of the
remapping, itself checked against pixel-grid Taylor operators and against a non-perturbative remapping f(x + grad phi)
by finite differences.  (Adapted from an agy review; a Gaussian-phi Monte Carlo of the same box confirmed the N2
normalization to 3%.)"""
import numpy as np

from qebias import Estimator, FlatN2, Leg, Term, spectra

def make_flatsky_lensing(lmax, Cw, F, fields="TEB", Lmax=None, curl=False):
    """Exact flat-sky limit of qebias.lensing(): d_+- = +-l (instead of +-sqrt((l-+s)(l+-s+1))),
    h_L = +-L/2 (instead of +-sqrt(L(L+1))/2), matching real-space -div(Xbar grad X^w) identically."""
    Lmax = 2 * lmax if Lmax is None else Lmax
    l = np.arange(lmax + 1.0)
    Cw = np.asarray(Cw)[:lmax + 1]
    tt, ee, bb, te = Cw[:, 0, 0], Cw[:, 1, 1], Cw[:, 2, 2], Cw[:, 0, 1]
    useT, useP = "T" in fields, "E" in fields
    one = np.ones(lmax + 1)
    Xw = {0: {0: tt * useT, 2: -0.5 * te * useP, -2: -0.5 * te * useP},
          2: {2: 0.5 * (ee + bb), -2: 0.5 * (ee - bb), 0: -te * useT},
          -2: {-2: 0.5 * (ee + bb), 2: 0.5 * (ee - bb), 0: -te * useT}}
    aL = np.arange(Lmax + 1.0)  # flat-sky |L| = L (with shift=0)
    terms = []
    for sgn in (1, -1):
        h = (0.5 * aL if sgn == 1 else -0.5 * aL) if not curl else -0.5j * aL
        for s in ((0,) if useT else ()) + ((2, -2) if useP else ()):
            d = l if sgn == 1 else -l
            A = Leg(-s, {-s: one * (1.0 if s == 0 else 0.5)})
            B = Leg(s + sgn, {a: w * d for a, w in Xw[s].items() if np.any(w != 0)})
            terms.append(Term(A, B, h))
    return Estimator(terms, F)


class PeriodicFlatBox:
    """Completely independent 2D periodic-box Stokes (T, Q, U) engine (no spin basis, no f2, no _G)."""

    def __init__(self, N, dl, lmax, Cresp, Cw, F, fields="TEB", curl=False):
        self.N = N
        self.dl = dl
        self.lmax = lmax
        self.fields = fields
        self.curl = curl
        k1d = np.fft.fftfreq(N, 1.0 / N) * dl
        self.kx, self.ky = np.meshgrid(k1d, k1d, indexing="ij")
        self.kmag = np.hypot(self.kx, self.ky)
        self.phi_k = np.arctan2(self.ky, self.kx)
        self.c2 = np.cos(2.0 * self.phi_k)
        self.s2 = np.sin(2.0 * self.phi_k)
        # Note: at k = (0, 0), atan2(0, 0) = 0 -> c2 = 1, s2 = 0 (consistent with _u(0,0)=1)

        # Interpolate spectra linearly at |k| (shift=0), matching exact continuum C_l
        def interp_mat(M, zero_outside=True):
            n = len(M) - 1
            t = self.kmag
            tc = np.clip(t, 0.0, n)
            i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
            f = tc - i
            v = M[i] * (1.0 - f)[..., None, None] + M[np.minimum(i + 1, n)] * f[..., None, None]
            if zero_outside:
                v = np.where((t <= n)[..., None, None], v, 0.0)
            return v

        self.Cresp_k = interp_mat(Cresp, zero_outside=True)      # (N, N, 3, 3) TEB
        self.F_k = interp_mat(F, zero_outside=True)              # (N, N, 3, 3) TEB
        if callable(Cw):
            self.Cw_k = Cw(self.kmag)
        else:
            self.Cw_k = interp_mat(Cw, zero_outside=True)        # (N, N, 3, 3) TEB
        # Mask fields not used
        useT, useP = "T" in fields, "E" in fields
        fmask = np.array([useT, useP, useP], float)
        self.F_k = self.F_k * fmask[None, None, :, None]
        self.Cw_k = self.Cw_k * fmask[None, None, :, None] * fmask[None, None, None, :]

    def teb_to_tqu_k(self, teb_k):
        """Convert (3, N, N) Fourier (T, E, B) -> (3, N, N) Fourier (T, Q, U)."""
        T, E, B = teb_k[0], teb_k[1], teb_k[2]
        Q = E * self.c2 - B * self.s2
        U = E * self.s2 + B * self.c2
        return np.stack([T, Q, U], axis=0)

    def tqu_to_teb_k(self, tqu_k):
        """Convert (3, N, N) Fourier (T, Q, U) -> (3, N, N) Fourier (T, E, B)."""
        T, Q, U = tqu_k[0], tqu_k[1], tqu_k[2]
        E = Q * self.c2 + U * self.s2
        B = -Q * self.s2 + U * self.c2
        return np.stack([T, E, B], axis=0)

    def to_real(self, fk):
        """Fourier array (..., N, N) -> real space with convention f(x) = (dl/2pi)^2 sum_k f(k) e^{i k.x}
        (up to a fixed normalization; we keep numpy ifft2 * N^2 = sum_k f(k) e^{i k.x}, tracking (dl/2pi)^2 explicitly)."""
        return np.fft.ifft2(fk, axes=(-2, -1)) * (self.N ** 2)

    def to_fourier(self, fx):
        """Inverse of to_real: f_k = (1/N^2) sum_x f(x) e^{-i k.x}."""
        return np.fft.fft2(fx, axes=(-2, -1)) / (self.N ** 2)

    def qe_realspace(self, tqu1_k, tqu2_k, ixL, iyL):
        """Evaluate real-space bilinear QE on two (3, N, N) TQU Fourier maps at mode (ixL, iyL):
           xbar(L) = -i (L or L_perp) . FT[ Xbar_1(x) grad Xw_2(x) ](L),
        returns the Fourier coefficient (without the (dl/2pi)^2 measure)."""
        # Filter map 1 -> Xbar_1 in TQU
        teb1 = self.tqu_to_teb_k(tqu1_k)
        bar_teb1 = np.einsum("xyab,bxy->axy", self.F_k, teb1)
        bar_tqu1 = self.teb_to_tqu_k(bar_teb1)
        # Filter + weight map 2 -> Xw_2 in TQU
        teb2 = self.tqu_to_teb_k(tqu2_k)
        bar_teb2 = np.einsum("xyab,bxy->axy", self.F_k, teb2)
        w_teb2 = np.einsum("xyab,bxy->axy", self.Cw_k, bar_teb2)
        w_tqu2 = self.teb_to_tqu_k(w_teb2)
        # Real-space maps and gradients (grad -> i k)
        m1 = self.to_real(bar_tqu1)                              # (3, N, N)
        gx2 = self.to_real(1j * self.kx * w_tqu2)
        gy2 = self.to_real(1j * self.ky * w_tqu2)
        vx = np.sum(m1 * gx2, axis=0)                            # sum over T, Q, U
        vy = np.sum(m1 * gy2, axis=0)
        Vx_k = self.to_fourier(vx)
        Vy_k = self.to_fourier(vy)
        Lx, Ly = self.kx[ixL, iyL], self.ky[ixL, iyL]
        if self.curl:
            return -1j * (-Ly * Vx_k[ixL, iyL] + Lx * Vy_k[ixL, iyL])
        return -1j * (Lx * Vx_k[ixL, iyL] + Ly * Vy_k[ixL, iyL])

    def build_Q_matrix(self, ixL, iyL, active_modes):
        """Extract exact symmetric quadratic estimator matrix Q[(m1,a1), (m2,a2)] in TQU basis
        directly by probing qe_realspace on unit TQU basis modes! Zero _G used."""
        M = len(active_modes)
        dim = 3 * M
        Q = np.zeros((dim, dim), complex)
        # Only pairs with k1 + k2 == L contribute; probe directly using qe_realspace
        mode_to_idx = {m: idx for idx, m in enumerate(active_modes)}
        for i1, (ix1, iy1) in enumerate(active_modes):
            ix2, iy2 = (ixL - ix1) % self.N, (iyL - iy1) % self.N
            if (ix2, iy2) not in mode_to_idx:
                continue
            i2 = mode_to_idx[(ix2, iy2)]
            for a1 in range(3):
                m1 = np.zeros((3, self.N, self.N), complex)
                m1[a1, ix1, iy1] = 1.0
                for a2 in range(3):
                    m2 = np.zeros((3, self.N, self.N), complex)
                    m2[a2, ix2, iy2] = 1.0
                    val = self.qe_realspace(m1, m2, ixL, iyL)
                    # Symmetrize Q because X_1 X_2 commutes
                    Q[3 * i1 + a1, 3 * i2 + a2] += 0.5 * val
                    Q[3 * i2 + a2, 3 * i1 + a1] += 0.5 * val
        return Q

    def lens_1st_tqu(self, tqu_k, qx, qy):
        """Real-space 1st-order Taylor remapping by phi(x) = exp(i q.x): grad_a(e^{i q.x}) grad_a f(x)
        applied to T, Q, U independently on the pixel grid."""
        # Pixel coordinates x = 2pi * j / (N * dl) -> q.x = 2pi * (q/dl) . j / N
        j = np.arange(self.N)
        X, Y = np.meshgrid(j, j, indexing="ij")
        phase = np.exp(1j * (2.0 * np.pi / (self.N * self.dl)) * (qx * X + qy * Y))
        grad_phi_x = 1j * qx * phase
        grad_phi_y = 1j * qy * phase
        dfx = self.to_real(1j * self.kx * tqu_k)
        dfy = self.to_real(1j * self.ky * tqu_k)
        return self.to_fourier(grad_phi_x * dfx + grad_phi_y * dfy)

    def lens_2nd_tqu(self, tqu_k, q1x, q1y, q2x, q2y):
        """Real-space 2nd-order cross-derivative d^2/dphi(q1)dphi(q2) [ (1/2) grad_a phi grad_b phi grad_a grad_b f ]:
        = grad_a(e^{i q1.x}) grad_b(e^{i q2.x}) grad_a grad_b f(x), applied to T, Q, U on the pixel grid."""
        j = np.arange(self.N)
        X, Y = np.meshgrid(j, j, indexing="ij")
        scale = 2.0 * np.pi / (self.N * self.dl)
        ph12 = np.exp(1j * scale * ((q1x + q2x) * X + (q1y + q2y) * Y))
        dxx = self.to_real(-self.kx * self.kx * tqu_k)
        dxy = self.to_real(-self.kx * self.ky * tqu_k)
        dyy = self.to_real(-self.ky * self.ky * tqu_k)
        # (i q1a)(i q2b) = - q1a q2b
        out_x = ph12 * (-(q1x * q2x) * dxx - (q1x * q2y + q1y * q2x) * dxy - (q1y * q2y) * dyy)
        return self.to_fourier(out_x)

    def C_tqu_at(self, px, py):
        """3x3 TQU covariance matrix <X_TQU(p) X_TQU(p)^dagger> at arbitrary 2D wavevector p (no grid aliasing)."""
        r = np.hypot(px, py)
        n = len(self._Cresp_1d) - 1
        if r > n:
            return np.zeros((3, 3), complex)
        i = min(int(np.floor(r)), max(n - 1, 0))
        f = r - i
        C_teb = self._Cresp_1d[i] * (1.0 - f) + self._Cresp_1d[min(i + 1, n)] * f
        ph = np.arctan2(py, px)
        c2, s2 = np.cos(2.0 * ph), np.sin(2.0 * ph)
        R = np.array([[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]])
        return R @ C_teb @ R.T

    def verify_pixel_taylor_vs_stokes_formula(self, Cresp_1d, ix1, iy1, ix2, iy2, iq1x, iq1y):
        """Directly verify on the N x N pixel grid that real-space FFT Taylor operators lens_1st_tqu and
        lens_2nd_tqu reproduce the 4-term Stokes TQU covariance shift to machine precision!"""
        self._Cresp_1d = Cresp_1d
        q1 = np.array([self.kx[iq1x, iq1y], self.ky[iq1x, iq1y]])
        k1 = np.array([self.kx[ix1, iy1], self.ky[ix1, iy1]])
        k2 = np.array([self.kx[ix2, iy2], self.ky[ix2, iy2]])
        q2 = k1 - k2 - q1
        # Find grid index of q2
        iq2x = int(round(q2[0] / self.dl)) % self.N
        iq2y = int(round(q2[1] / self.dl)) % self.N
        # Build exact pixel-grid covariance shift by summing over ALL unlensed modes p on the N x N grid
        # (only the 4 modes p in {k1, k2, k1-q1, k1-q2} can land on k1 and k2):
        D_pix = np.zeros((3, 3), complex)
        for ipx, ipy in {(ix1, iy1), (ix2, iy2), ((ix1 - iq1x) % self.N, (iy1 - iq1y) % self.N),
                         ((ix1 - iq2x) % self.N, (iy1 - iq2y) % self.N)}:
            Cp = self.C_tqu_at(self.kx[ipx, ipy], self.ky[ipx, ipy])
            # Factor Cp = sum_r v_r v_r^dagger via eigen-decomposition (or just sum over columns a, b of Cp)
            # For unit basis modes e_a at p: <X_a(p) X_b^*(p)> = Cp[a, b]
            for a in range(3):
                ea = np.zeros((3, self.N, self.N), complex)
                ea[a, ipx, ipy] = 1.0
                l0a = ea
                l1a_q1 = self.lens_1st_tqu(ea, q1[0], q1[1])
                l1a_q2 = self.lens_1st_tqu(ea, q2[0], q2[1])
                l2a = self.lens_2nd_tqu(ea, q1[0], q1[1], q2[0], q2[1])
                for b in range(3):
                    if Cp[a, b] == 0:
                        continue
                    eb = np.zeros((3, self.N, self.N), complex)
                    eb[b, ipx, ipy] = 1.0
                    # Remember <X~(k1) X~^*(k2)>: the conjugated field X~^*(k2) uses (-q1, -q2)
                    # Wait: phi(x) is REAL, so (phi(q) e^{i q.x})^* = phi(-q) e^{-i q.x}; differentiating w.r.t. phi(q1), phi(q2)
                    # means the bra X~^*(k2) gets the complex conjugate of L(-q1), L(-q2)
                    l0b = eb
                    l1b_mq1 = self.lens_1st_tqu(eb, -q1[0], -q1[1])
                    l1b_mq2 = self.lens_1st_tqu(eb, -q2[0], -q2[1])
                    l2b = self.lens_2nd_tqu(eb, -q1[0], -q1[1], -q2[0], -q2[1])
                    D_pix += Cp[a, b] * (
                        np.outer(l2a[:, ix1, iy1], np.conj(l0b[:, ix2, iy2]))
                        + np.outer(l0a[:, ix1, iy1], np.conj(l2b[:, ix2, iy2]))
                        + np.outer(l1a_q1[:, ix1, iy1], np.conj(l1b_mq2[:, ix2, iy2]))
                        + np.outer(l1a_q2[:, ix1, iy1], np.conj(l1b_mq1[:, ix2, iy2]))
                    )
        # Compare with 4-term Stokes formula:
        D_st = np.zeros((3, 3), complex)
        for sgn, p in ((1.0, k1), (-1.0, k1 - q1), (-1.0, k1 - q2), (1.0, k2)):
            D_st += sgn * np.dot(q1, p) * np.dot(q2, p) * self.C_tqu_at(p[0], p[1])
        return D_pix, D_st

    def remap_nonpert_tqu(self, tqu_k, ax, ay):
        """Exact non-perturbative remapping f~(x) = f(x + alpha(x)) on the N x N periodic box via exact
        trigonometric evaluation f(x + alpha) = sum_p f_p exp(i p . (x + alpha(x))) (zero Taylor formula, zero spline error)."""
        j = np.arange(self.N, dtype=float)
        X, Y = np.meshgrid(j, j, indexing="ij")
        dx = 2.0 * np.pi / (self.N * self.dl)
        xd = X * dx + ax                                         # (N, N) displaced x coordinates
        yd = Y * dx + ay                                         # (N, N) displaced y coordinates
        # Only sum over nonzero Fourier modes of tqu_k
        nz = np.argwhere(np.any(tqu_k != 0, axis=0))
        out_x = np.zeros((3, self.N, self.N), complex)
        for ix, iy in nz:
            ph = np.exp(1j * (self.kx[ix, iy] * xd + self.ky[ix, iy] * yd))
            out_x += tqu_k[:, ix, iy][:, None, None] * ph[None]
        return self.to_fourier(out_x)

    def verify_nonpert_remapping(self, Cresp_1d, ix1, iy1, ix2, iy2, iq1x, iq1y, eps=1e-4):
        """Verify non-perturbative remapping f(x + grad phi) (zero Taylor expansion) via 4-point central
        finite difference in (eps1, eps2) against the 4-term Stokes covariance shift."""
        self._Cresp_1d = Cresp_1d
        q1 = np.array([self.kx[iq1x, iq1y], self.ky[iq1x, iq1y]])
        k1 = np.array([self.kx[ix1, iy1], self.ky[ix1, iy1]])
        k2 = np.array([self.kx[ix2, iy2], self.ky[ix2, iy2]])
        q2 = k1 - k2 - q1
        iq2x = int(round(q2[0] / self.dl)) % self.N
        iq2y = int(round(q2[1] / self.dl)) % self.N
        # Build real-space grad phi for single complex plane waves phi_1 = e^{i q1.x}, phi_2 = e^{i q2.x}
        # Wait: for complex plane waves, x + alpha is complex, which works identically in exp(i p.(x+alpha))
        # Even better: use REAL deflections alpha_1 = grad(e^{i q1.x} + e^{-i q1.x}) = 2 Re(i q1 e^{i q1.x})
        j = np.arange(self.N, dtype=float)
        X, Y = np.meshgrid(j, j, indexing="ij")
        dx = 2.0 * np.pi / (self.N * self.dl)
        ph1 = np.exp(1j * (q1[0] * X * dx + q1[1] * Y * dx))
        ph2 = np.exp(1j * (q2[0] * X * dx + q2[1] * Y * dx))
        # Real-valued deflections for phi_1(x) = 2 cos(q1.x) and phi_2(x) = 2 cos(q2.x)
        # Note: since q1 != +-q2 and k1 - k2 = q1 + q2 (unique matching sign combination),
        # d^2 / (d eps1 d eps2) of <f~(k1) f~^*(k2)> isolates EXACTLY the (+q1, +q2) term
        a1x, a1y = (1j * q1[0] * ph1).real * 2.0, (1j * q1[1] * ph1).real * 2.0
        a2x, a2y = (1j * q2[0] * ph2).real * 2.0, (1j * q2[1] * ph2).real * 2.0

        def cov_at(e1, e2):
            ax = e1 * a1x + e2 * a2x
            ay = e1 * a1y + e2 * a2y
            # Sum over all unlensed modes p in {k1, k2, k1+-q1, k1+-q2, k2+-q1, k2+-q2}
            p_set = set()
            for (ix, iy) in ((ix1, iy1), (ix2, iy2)):
                for s1 in (-1, 0, 1):
                    for s2 in (-1, 0, 1):
                        p_set.add(((ix + s1 * iq1x + s2 * iq2x) % self.N, (iy + s1 * iq1y + s2 * iq2y) % self.N))
            S = np.zeros((3, 3), complex)
            for ipx, ipy in p_set:
                Cp = self.C_tqu_at(self.kx[ipx, ipy], self.ky[ipx, ipy])
                if not np.any(Cp):
                    continue
                # Remap scalar plane wave e^{i p.x} once -> remapped Fourier coeffs at k1 and k2
                e0 = np.zeros((3, self.N, self.N), complex)
                e0[0, ipx, ipy] = 1.0
                rem = self.remap_nonpert_tqu(e0, ax, ay)[0]      # scalar remapping is identical for T, Q, U
                S += Cp * (rem[ix1, iy1] * np.conj(rem[ix2, iy2]))
            return S

        D_rem = (cov_at(eps, eps) - cov_at(eps, -eps) - cov_at(-eps, eps) + cov_at(-eps, -eps)) / (4.0 * eps * eps)
        D_st = np.zeros((3, 3), complex)
        for sgn, p in ((1.0, k1), (-1.0, k1 - q1), (-1.0, k1 - q2), (1.0, k2)):
            D_st += sgn * np.dot(q1, p) * np.dot(q2, p) * self.C_tqu_at(p[0], p[1])
        return D_rem, D_st



def test_n2_stokes_box(cmb):
    """FlatN2.ring against the real-space Stokes trace for T, EB, TEB, lensing and curl, auto and cross."""
    dl = 40.0
    N = 32  # kmax = 16 * 40 = 640 > lmax + 2 qmax: no aliasing
    _, Cr = spectra.matrices(cmb, 1500)
    # Cw(l) = C0 60 / l varies with l (so the T curl response is non-zero) while Cw(l) l is constant, so the linear
    # interpolation of the leg weights in FlatSkyBiases._G is exact; the filter is tapered to zero at l = 110 and
    # has tiny sentinels at l = 1 and 160 so that the band-edge cell coverage is 1 at every lattice point used;
    # the response spectra and C^phiphi are the CAMB ones.
    lmax_box = 160
    l_arr = np.arange(lmax_box + 1, dtype=float)
    C0_mat = np.array([[2.0, 0.35, 0.0],
                       [0.35, 0.8, 0.0],
                       [0.0, 0.0, 0.25]])
    F0_mat = np.linalg.inv(C0_mat + np.diag([0.5, 0.4, 0.4]))
    Cw_func = lambda r: np.where(r > 0, 60.0 / np.where(r > 0, r, 1.0), 0.0)[..., None, None] * C0_mat
    Cg_b = Cw_func(l_arr)
    prof = np.clip((110.0 - l_arr) / 20.0, 0.0, 1.0)  # 1.0 for l <= 90, 0.0 for l >= 110
    prof[l_arr < 30] = 0.0                            # zero at k = (0, 0)
    prof[1] = 1e-300                                  # forces _cover(1, 160) == 1.0 for all |k| in [21, 140]
    prof[lmax_box] = 1e-300
    F_teb_pad = prof[:, None, None] * F0_mat[None]
    F_eb_pad = np.zeros_like(F_teb_pad)
    F_eb_pad[:, 1:, 1:] = prof[:, None, None] * np.linalg.inv(C0_mat[1:, 1:] + 0.4 * np.eye(2))[None]
    F_t_pad = np.zeros_like(F_teb_pad)
    F_t_pad[:, 0, 0] = prof / (C0_mat[0, 0] + 0.5)

    clpp = np.asarray(cmb["pp"], float)
    qmax = 200.0

    # Step 1: Verify real-space pixel-grid FFT Taylor operators AND non-perturbative remapping f(x + grad phi)
    box0 = PeriodicFlatBox(N, dl, lmax_box, Cr, Cw_func, F_teb_pad, "TEB", False)
    D_pix, D_st = box0.verify_pixel_taylor_vs_stokes_formula(Cr, ix1=2, iy1=1, ix2=1, iy2=31, iq1x=1, iq1y=1)
    rel_pix = np.abs(D_pix - D_st).max() / np.abs(D_st).max()
    assert rel_pix < 1e-13
    D_rem, D_st2 = box0.verify_nonpert_remapping(Cr, ix1=2, iy1=1, ix2=1, iy2=31, iq1x=1, iq1y=1, eps=1e-7)
    rel_rem = np.abs(D_rem - D_st2).max() / np.abs(D_st2).max()
    assert rel_rem < 1e-5

    # Step 2: Check FlatN2.ring(L, q) against exact Stokes map-level trace across T, EB, TEB, grad, curl, cross
    L = 80  # ixL = 2, iyL = 0
    ixL, iyL = int(round(L / dl)), 0
    k1d = np.fft.fftfreq(N, 1.0 / N) * dl
    active_modes = []
    for ix in range(N):
        for iy in range(N):
            k1m = np.hypot(k1d[ix], k1d[iy])
            k2m = np.hypot(L - k1d[ix], -k1d[iy])
            if k1m <= 115 and k2m <= 115:
                active_modes.append((ix, iy))

    def stokes_ring(box_x, box_y, q_vec, qmin=0.0):
        Qx = box_x.build_Q_matrix(ixL, iyL, active_modes)
        Qy = Qx if box_y is box_x else box_y.build_Q_matrix(ixL, iyL, active_modes)
        box_x._Cresp_1d = Cr
        M = len(active_modes)
        ks = np.array([[box_x.kx[ix, iy], box_x.ky[ix, iy]] for ix, iy in active_modes])
        mode_to_idx = {m: idx for idx, m in enumerate(active_modes)}
        partner = [mode_to_idx[((ixL - ix) % N, (iyL - iy) % N)] for ix, iy in active_modes]

        def pp_at(r):
            if r < qmin or r > qmax:
                return 0.0
            i = min(int(np.floor(r)), len(clpp) - 2)
            f = r - i
            return clpp[i] * (1.0 - f) + clpp[i + 1] * f

        def delta2_block(k_a, k_b, q_a, q_b):
            D = np.zeros((3, 3), complex)
            for sgn, p in ((1.0, k_a), (-1.0, k_a - q_a), (-1.0, k_a - q_b), (1.0, k_b)):
                D += sgn * np.dot(q_a, p) * np.dot(q_b, p) * box_x.C_tqu_at(p[0], p[1])
            return D

        tot = 0.0 + 0.0j
        for i1 in range(M):
            i2 = partner[i1]
            Qx_blk = Qx[3 * i1:3 * i1 + 3, 3 * i2:3 * i2 + 3]
            if not np.any(Qx_blk):
                continue
            for i3 in range(M):
                i4 = partner[i3]
                Qy_blk = Qy[3 * i3:3 * i3 + 3, 3 * i4:3 * i4 + 3]
                if not np.any(Qy_blk):
                    continue
                q2 = ks[i1] - ks[i3] - q_vec
                cq2 = pp_at(np.hypot(*q2))
                if cq2 == 0.0:
                    continue
                Da = delta2_block(ks[i1], ks[i3], q_vec, q2)
                Db = delta2_block(ks[i2], ks[i4], -q_vec, -q2)
                tot += cq2 * np.einsum("ab,cd,ac,bd->", Qx_blk, np.conj(Qy_blk), Da, Db)
        return complex(tot)

    # Build estimators and PeriodicFlatBox objects
    est_map = {
        "T": (make_flatsky_lensing(lmax_box, Cg_b, F_t_pad, "T", curl=False),
              PeriodicFlatBox(N, dl, lmax_box, Cr, Cw_func, F_t_pad, "T", False)),
        "EB": (make_flatsky_lensing(lmax_box, Cg_b, F_eb_pad, "EB", curl=False),
               PeriodicFlatBox(N, dl, lmax_box, Cr, Cw_func, F_eb_pad, "EB", False)),
        "TEB": (make_flatsky_lensing(lmax_box, Cg_b, F_teb_pad, "TEB", curl=False),
                PeriodicFlatBox(N, dl, lmax_box, Cr, Cw_func, F_teb_pad, "TEB", False)),
        "T_c": (make_flatsky_lensing(lmax_box, Cg_b, F_t_pad, "T", curl=True),
                PeriodicFlatBox(N, dl, lmax_box, Cr, Cw_func, F_t_pad, "T", True)),
        "EB_c": (make_flatsky_lensing(lmax_box, Cg_b, F_eb_pad, "EB", curl=True),
                 PeriodicFlatBox(N, dl, lmax_box, Cr, Cw_func, F_eb_pad, "EB", True)),
        "TEB_c": (make_flatsky_lensing(lmax_box, Cg_b, F_teb_pad, "TEB", curl=True),
                  PeriodicFlatBox(N, dl, lmax_box, Cr, Cw_func, F_teb_pad, "TEB", True)),
    }

    q_test = np.array([40.0, 80.0])  # on-lattice q (so lens_1st/2nd also exact on grid)
    for nx, ny in [("T", "T"), ("EB", "EB"), ("TEB", "TEB"),
                   ("T_c", "T_c"), ("EB_c", "EB_c"), ("TEB_c", "TEB_c"),
                   ("T", "EB"), ("EB", "TEB"), ("TEB", "TEB_c")]:
        ex, bx = est_map[nx]
        ey, by = est_map[ny]
        m = FlatN2(ex, ey, Cr, clpp, dl=dl, shift=0.0, qmax=qmax, partition=0)
        val_n2 = m.ring(L, q_test)
        val_st = stokes_ring(bx, by, q_test)
        rel = abs(val_n2 - val_st) / (abs(val_st) or 1.0)
        assert rel < 1e-12

