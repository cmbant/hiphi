"""
Lensing operators for map-level iterative (maximum a posteriori) lensing reconstruction (qebias/dev/iterative_map_plan.md).

D(phi) maps unlensed harmonic coefficients (to lmax_unl) to the harmonic coefficients of the lensed sky (to lmax_dat),
X~(n) = X(n') with n' the point reached from n along the deflection alpha = grad phi + curl part; D^T is its exact
adjoint for the real inner products `alm_dot` (curved) and `flat_dot` (flat).

Curved sky: deflection alpha_theta + i alpha_phi = -eth(phi + i Omega) = sum a_L (phi + i Omega)_LM _1Y_LM up to the
sign conventions of ducc0 (the spin-1 synthesis of [a_L phi, a_L Omega], a_L = sqrt(L(L+1)), as lenspyx), deflected
angles and the spin-2 parallel-transport rotation from ducc0.misc.get_deflected_angles, the lensed values from
ducc0.sht synthesis_general at the deflected points, projected with Gauss-Legendre weights (adjoint: the transposes,
adjoint_synthesis_general).  Matches lenspyx (which uses the same ducc0 primitives) with single_prec=False.

Flat sky: the conventions of flatsky.maps (box of side `box`, n x n Fourier coefficients X(l), X(n) = box^-2
sum_l X(l) exp(i l.n), Q + iU = box^-2 sum_l (E + iB)(l) exp(2 i phi_l) exp(i l.n)), deflection alpha = grad phi +
(-d_y, d_x) Omega; the lensed values at the deflected points of an m x m grid with ducc0.nufft (type 2), projected
with an FFT (adjoint: inverse FFT and type 1).
"""
import numpy as np
import ducc0

from .. import config
from ..maps import GLGrid, packed_index


def _lmax(n):
    lmax = int(round((np.sqrt(8 * n + 1) - 3) / 2))
    if (lmax + 1) * (lmax + 2) // 2 != n:
        raise ValueError(f"{n} coefficients is not a packed real-field layout with mmax = lmax")
    return lmax

try:                                  # newer ducc0 has these in ducc0.sht
    from ducc0.sht import synthesis_general, adjoint_synthesis_general
except ImportError:                   # pragma: no cover
    from ducc0.sht.experimental import synthesis_general, adjoint_synthesis_general


def alm_dot(a, b):
    """Real inner product sum_{l, m=-l..l} conj(a_lm) b_lm of packed real-field coefficients (m > 0 counted twice);
    a, b may carry leading axes (summed too)."""
    a, b = np.asarray(a), np.asarray(b)
    _, m = packed_index(_lmax(a.shape[-1]))
    w = np.where(m == 0, 1.0, 2.0)
    return float(np.sum(w * np.real(np.conj(a) * b)))


def flat_dot(a, b, box):
    """Real inner product box^-2 sum_l Re(conj(a(l)) b(l)) of flat-sky Fourier coefficients (= int d^2n a(n) b(n) for
    real fields)."""
    return float(np.sum(np.real(np.conj(np.asarray(a)) * np.asarray(b)))) / box ** 2


def _alm_l(lmax):
    return packed_index(lmax)[0]


def _cut(a, lmax):
    """Packed coefficients cut (or zero-padded) to lmax."""
    a = np.asarray(a)
    lin = _lmax(a.shape[-1])
    if lin == lmax:
        return a
    l_in, m_in = packed_index(lin)
    l_out, m_out = packed_index(lmax)
    out = np.zeros(a.shape[:-1] + (len(l_out),), complex)
    keep_in = (l_in <= lmax)
    keep_out = (l_out <= lin)
    out[..., keep_out] = a[..., keep_in]
    return out


class CurvedLensingOp:
    """D(phi) and D^T on the full sky (module docstring).  lmax_dat: lensed (data) band; lmax_unl: unlensed band;
    band: the Gauss-Legendre grid integrates band-limited products to `band` exactly (default lmax_unl + lmax_dat,
    so that D(0) is the identity on l <= min(lmax_dat, lmax_unl)); epsilon: accuracy of the non-uniform transforms."""

    def __init__(self, lmax_dat, lmax_unl=None, band=None, epsilon=1e-7, nthreads=None):
        self.lmax_dat = int(lmax_dat)
        self.lmax_unl = self.lmax_dat if lmax_unl is None else int(lmax_unl)
        self.band = self.lmax_unl + self.lmax_dat if band is None else int(band)
        self.epsilon = float(epsilon)
        self.nthreads = nthreads or config.NTHREADS
        self.grid = GLGrid(self.band, max(self.lmax_unl, self.lmax_dat), nthreads=self.nthreads)
        g = self.grid.geom
        self._geom = dict(theta=g["theta"], nphi=g["nphi"], phi0=g["phi0"], ringstart=g["ringstart"])

    # ---- deflection ---------------------------------------------------------------------------------------------
    def deflection(self, plm, olm=None):
        """State for the lensing potential plm (packed, any lmax) and optionally the curl potential olm: the deflected
        (theta, phi) of the grid points and the spin-2 rotation angle."""
        plm = np.asarray(plm, complex)
        lphi = _lmax(len(plm))
        if olm is not None:
            olm = _cut(np.asarray(olm, complex), lphi)
        aL = np.sqrt(np.arange(lphi + 1.0) * np.arange(1.0, lphi + 2.0))[_alm_l(lphi)]
        alm = (aL * plm)[None] if olm is None else np.stack([aL * plm, aL * olm])
        d1 = ducc0.sht.synthesis(alm=alm, spin=1, lmax=lphi, nthreads=self.nthreads,
                                 mode="STANDARD" if olm is not None else "GRAD_ONLY", **self._geom)
        pg = ducc0.misc.get_deflected_angles(deflect=np.ascontiguousarray(d1.T), calc_rotation=True,
                                             nthreads=self.nthreads, theta=self._geom["theta"],
                                             phi0=self._geom["phi0"], nphi=self._geom["nphi"],
                                             ringstart=self._geom["ringstart"])
        return dict(loc=np.ascontiguousarray(pg[:, :2]), gamma=np.ascontiguousarray(pg[:, 2]), d1=d1, lphi=lphi)

    # ---- transforms -----------------------------------------------------------------------------------------------
    def _synth_gen(self, alm, spin, lmax, st):
        alm = np.atleast_2d(np.asarray(alm, complex))
        if spin == 0:
            return synthesis_general(alm=alm, spin=0, lmax=lmax, loc=st["loc"], epsilon=self.epsilon,
                                     nthreads=self.nthreads)[0]
        qu = synthesis_general(alm=alm, spin=spin, lmax=lmax, loc=st["loc"], epsilon=self.epsilon,
                               nthreads=self.nthreads)
        p = np.ascontiguousarray(qu[0] + 1j * qu[1])
        ducc0.misc.lensing_rotate(p, st["gamma"], spin, self.nthreads)
        return p

    def _adj_gen(self, m, spin, lmax, st):
        if spin == 0:
            return adjoint_synthesis_general(map=np.ascontiguousarray(m.real)[None], spin=0, lmax=lmax, loc=st["loc"],
                                             epsilon=self.epsilon, nthreads=self.nthreads)[0]
        p = np.ascontiguousarray(m, complex)
        ducc0.misc.lensing_rotate(p, st["gamma"], -spin, self.nthreads)
        qu = np.ascontiguousarray(np.stack([p.real, p.imag]))
        return adjoint_synthesis_general(map=qu, spin=spin, lmax=lmax, loc=st["loc"], epsilon=self.epsilon,
                                         nthreads=self.nthreads)

    def _synth(self, alm, spin, lmax):
        alm = np.atleast_2d(np.asarray(alm, complex))
        out = ducc0.sht.synthesis(alm=alm, spin=spin, lmax=lmax, nthreads=self.nthreads, **self._geom)
        return out[0] if spin == 0 else out[0] + 1j * out[1]

    def _adj(self, m, spin, lmax):
        w = self.grid.wpix
        mm = (m.real * w)[None] if spin == 0 else np.ascontiguousarray(np.stack([m.real * w, m.imag * w]))
        out = ducc0.sht.adjoint_synthesis(map=mm, spin=spin, lmax=lmax, nthreads=self.nthreads, **self._geom)
        return out[0] if spin == 0 else out

    def forward(self, st, tlm=None, elm=None, blm=None):
        """D(phi) (T, E, B): unlensed packed coefficients to lmax_unl (or None) -> lensed coefficients to lmax_dat
        (None where the input is None; B is produced from E and B)."""
        lu, ld = self.lmax_unl, self.lmax_dat
        t = None if tlm is None else self._adj(self._synth_gen(_cut(tlm, lu), 0, lu, st), 0, ld)
        if elm is None and blm is None:
            return t, None, None
        e = np.zeros_like(_cut(elm if elm is not None else blm, lu)) if elm is None else _cut(elm, lu)
        b = np.zeros_like(e) if blm is None else _cut(blm, lu)
        p = self._synth_gen(np.stack([e, b]), 2, lu, st)
        eb = self._adj(p, 2, ld)
        return t, eb[0], eb[1]

    def adjoint(self, st, tlm=None, elm=None, blm=None):
        """D(phi)^T: lensed-frame packed coefficients to lmax_dat -> unlensed-frame coefficients to lmax_unl."""
        lu, ld = self.lmax_unl, self.lmax_dat
        w = self.grid.wpix
        t = None if tlm is None else self._adj_gen(self._synth(_cut(tlm, ld), 0, ld) * w, 0, lu, st)
        if elm is None and blm is None:
            return t, None, None
        e = np.zeros_like(_cut(elm if elm is not None else blm, ld)) if elm is None else _cut(elm, ld)
        b = np.zeros_like(e) if blm is None else _cut(blm, ld)
        p = self._synth(np.stack([e, b]), 2, ld) * w
        eb = self._adj_gen(p, 2, lu, st)
        return t, eb[0], eb[1]


    # ---- helpers shared with the Wiener filter ------------------------------------------------------------------
    def ells(self, space):
        """Multipole of each coefficient of the "dat" or "unl" space."""
        return _alm_l(self.lmax_dat if space == "dat" else self.lmax_unl)

    def dot(self, a, b):
        return alm_dot(a, b)

    # ---- quadratic gradient -------------------------------------------------------------------------------------
    def grad_qd(self, st, xbar, xwf, Lmax, exact_geodesic=True):
        """Gradient (g_phi, g_Omega) (packed, to Lmax) of Q = <xbar, D(phi, Omega) xwf> with respect to the lensing and
        curl potentials at the state st (from self.deflection), in the Riesz sense dQ = alm_dot(g, d phi): the
        quadratic part g^QD of the posterior gradient, for xbar = (T, E, B) the inverse-variance filtered lensed
        residual (to lmax_dat) and xwf the Wiener-filtered unlensed CMB (to lmax_unl); None for unused fields.  At
        phi = 0 it is the unnormalized estimator of maps.qe_alm with weights xwf = Cw xbar.  exact_geodesic includes the
        deviation of neighbouring geodesics (sin(alpha)/alpha) and the change of the spin-2 parallel transport across
        the deflection, so that the gradient is exact for finite deflections.  The grid should have band >= lmax_dat +
        lmax_unl + Lmax (as the products are then integrated exactly)."""
        lu, ld = self.lmax_unl, self.lmax_dat
        tb, eb_, bb = xbar
        tw, ew, bw = xwf
        npix = len(self.grid.wpix)
        V = np.zeros(npix, complex)
        if tb is not None and tw is not None:
            Tbar = self._synth(_cut(tb, ld), 0, ld)
            dT = synthesis_general(alm=np.atleast_2d(_cut(tw, lu).astype(complex)), spin=1, lmax=lu, loc=st["loc"],
                                   epsilon=self.epsilon, nthreads=self.nthreads, mode="DERIV1")
            dT = np.ascontiguousarray(dT[0] + 1j * dT[1])
            ducc0.misc.lensing_rotate(dT, st["gamma"], 1, self.nthreads)
            V += Tbar * (-dT)                                           # DERIV1 gives -eth T
        pol = (eb_ is not None or bb is not None) and (ew is not None or bw is not None)
        if pol:
            zd, zu = np.zeros(len(_alm_l(ld)), complex), np.zeros(len(_alm_l(lu)), complex)
            Pbar = self._synth(np.stack([zd if eb_ is None else _cut(eb_, ld), zd if bb is None else _cut(bb, ld)]),
                               2, ld)
            EBw = np.stack([zu if ew is None else _cut(ew, lu), zu if bw is None else _cut(bw, lu)])
            lw = _alm_l(lu).astype(float)
            s_up = np.sqrt(np.maximum((lw - 2) * (lw + 3), 0.0))
            s_dn = -np.sqrt(np.maximum((lw + 2) * (lw - 1), 0.0))
            p3 = self._synth_gen(EBw * s_up, 3, lu, st)                  # eth _2X (spin 3)
            p1 = self._synth_gen(EBw * s_dn, 1, lu, st)                  # ethbar _2X (spin 1)
            V += 0.5 * (np.conj(Pbar) * p3 + Pbar * np.conj(p1))
        if exact_geodesic:
            d = st["d1"][0] + 1j * st["d1"][1]
            alpha = np.abs(d)
            nz = alpha > 1e-12
            safe = np.where(nz, alpha, 1.0)
            u = np.where(nz, d / safe, 1.0)
            vr = -V * np.conj(u)
            sinc = np.where(nz, np.sin(alpha) / safe, 1.0)
            vperp = sinc * vr.imag
            if pol:
                P = self._synth_gen(EBw, 2, lu, st)
                vperp = vperp - 2.0 * np.imag(np.conj(Pbar) * P) * np.where(nz, (1.0 - np.cos(alpha)) / safe, 0.0)
            V = -(vr.real + 1j * vperp) * u
        w = self.grid.wpix
        G, C = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(np.stack([V.real * w, V.imag * w])), spin=1,
                                           lmax=int(Lmax), nthreads=self.nthreads, **self._geom)
        aL = np.sqrt(np.arange(Lmax + 1.0) * np.arange(1.0, Lmax + 2.0))[_alm_l(int(Lmax))]
        return -aL * G, -aL * C


class FlatLensingOp:
    """D(phi) and D^T on a periodic flat box of side `box` (radians) with n x n Fourier coefficients (conventions of
    flatsky.maps).  lmax_dat, lmax_unl: bands of the lensed output and unlensed input in |l| - shift (shift = 1/2,
    as the rest of the package; a band lmax keeps the modes |l| - shift < lmax + 1/2); band: the real-space grid of the
    deflected points (side m) resolves products to |l| = band + 1 (default lmax_unl + lmax_dat, so that D(0) is the
    identity; lmax_unl + lmax_dat + Lmax keeps the remapped field free of aliasing); epsilon: NUFFT accuracy.  T, E
    and B are the coefficients of real fields (Hermitian grids), as everywhere in flatsky.maps."""

    def __init__(self, n, box, lmax_dat, lmax_unl=None, band=None, m=None, epsilon=1e-7, shift=0.5, nthreads=None):
        self.n, self.box, self.shift = int(n), float(box), float(shift)
        self.lmax_dat = float(lmax_dat)
        self.lmax_unl = self.lmax_dat if lmax_unl is None else float(lmax_unl)
        self.epsilon = float(epsilon)
        self.nthreads = nthreads or config.NTHREADS
        dk = 2 * np.pi / self.box
        self.band = self.lmax_unl + self.lmax_dat if band is None else float(band)
        need = int(np.ceil((self.band + 2 * self.shift + 2) / dk)) + 1
        self.m = max(self.n, ducc0.fft.good_size(need)) if m is None else int(m)
        k = 2 * np.pi * np.fft.fftfreq(self.n, 1.0 / self.n) / self.box
        self.lx, self.ly = np.meshgrid(k, k, indexing="ij")
        r = np.hypot(self.lx, self.ly)
        self.e2 = np.where(r > 0, ((self.lx + 1j * self.ly) / np.where(r > 0, r, 1.0)) ** 2, 1.0)
        t = r - self.shift
        self.t = t
        self.band_dat = t < self.lmax_dat + 0.5
        self.band_unl = t < self.lmax_unl + 0.5
        nyq = np.zeros((self.n, self.n), bool)
        if self.n % 2 == 0:
            nyq[self.n // 2, :] = nyq[:, self.n // 2] = True
        self.band_dat &= ~nyq
        self.band_unl &= ~nyq
        self.nyq = nyq
        x = np.arange(self.m) * self.box / self.m
        X, Y = np.meshgrid(x, x, indexing="ij")
        self._grid = np.stack([X.ravel(), Y.ravel()], -1)
        self._idx = np.fft.fftfreq(self.n, 1.0 / self.n).astype(int) % self.m      # n-grid modes inside the m grid

    # ---- helpers -----------------------------------------------------------------------------------------------
    def _to_m(self, a):
        """n x n Fourier coefficients -> m x m (zero padded, FFT ordering)."""
        out = np.zeros((self.m, self.m), complex)
        out[np.ix_(self._idx, self._idx)] = a
        return out

    def _from_m(self, A):
        return A[np.ix_(self._idx, self._idx)]

    def _real(self, a):
        """Values on the m x m grid of the field with n x n coefficients a: box^-2 sum_l a(l) exp(i l.n)."""
        return np.fft.ifft2(self._to_m(a)) * (self.m / self.box) ** 2

    def _fourier(self, v):
        """Coefficients (n x n) of values v on the m x m grid: dx^2 sum_n v(n) exp(-i l.n)."""
        return self._from_m(np.fft.fft2(v.reshape(self.m, self.m))) * (self.box / self.m) ** 2

    def _p_from_eb(self, e, b):
        return (e + 1j * b) * self.e2

    def _eb_from_p(self, P):
        """(E, B) from the coefficients P(l) of Q + iU: E + iB = conj(e2) P(l), E - iB = e2 conj(P(-l))."""
        Pm = np.conj(P[(-np.arange(self.n)) % self.n][:, (-np.arange(self.n)) % self.n])
        a, c = np.conj(self.e2) * P, self.e2 * Pm
        return 0.5 * (a + c), -0.5j * (a - c)

    # ---- deflection ---------------------------------------------------------------------------------------------
    def deflection(self, phi, omega=None):
        """State for the potential phi (n x n coefficients) and optionally the curl potential omega: the deflected
        points of the m x m grid (wrapped into the box)."""
        ax = 1j * self.lx * phi
        ay = 1j * self.ly * phi
        if omega is not None:
            ax = ax - 1j * self.ly * omega
            ay = ay + 1j * self.lx * omega
        a = np.stack([self._real(ax).real.ravel(), self._real(ay).real.ravel()], -1)
        return dict(coord=np.ascontiguousarray(np.mod(self._grid + a, self.box)), alpha=a)

    def _u2nu(self, c, st):
        return ducc0.nufft.u2nu(grid=np.ascontiguousarray(c, complex), coord=st["coord"], forward=False,
                                epsilon=self.epsilon, nthreads=self.nthreads, periodicity=self.box,
                                fft_order=True) / self.box ** 2

    def _nu2u(self, v, st):
        out = np.zeros((self.n, self.n), complex)
        ducc0.nufft.nu2u(points=np.ascontiguousarray(v, complex), coord=st["coord"], forward=True,
                         epsilon=self.epsilon, nthreads=self.nthreads, periodicity=self.box, fft_order=True,
                         out=out)
        return out * (self.box / self.m) ** 2

    # ---- transforms -----------------------------------------------------------------------------------------------
    def forward(self, st, T=None, E=None, B=None):
        """D(phi) (T, E, B): unlensed n x n coefficients (band lmax_unl) -> lensed coefficients (band lmax_dat)."""
        t = None
        if T is not None:
            t = np.where(self.band_dat, self._fourier(self._u2nu(np.where(self.band_unl, T, 0), st)), 0)
        if E is None and B is None:
            return t, None, None
        e = np.zeros((self.n, self.n), complex) if E is None else np.where(self.band_unl, E, 0)
        b = np.zeros((self.n, self.n), complex) if B is None else np.where(self.band_unl, B, 0)
        P = self._fourier(self._u2nu(self._p_from_eb(e, b), st))
        eo, bo = self._eb_from_p(P)
        return t, np.where(self.band_dat, eo, 0), np.where(self.band_dat, bo, 0)

    def adjoint(self, st, T=None, E=None, B=None):
        """D(phi)^T: lensed-frame n x n coefficients (band lmax_dat) -> unlensed frame (band lmax_unl)."""
        t = None
        if T is not None:
            t = np.where(self.band_unl, self._nu2u(self._real(np.where(self.band_dat, T, 0)).ravel(), st), 0)
        if E is None and B is None:
            return t, None, None
        e = np.zeros((self.n, self.n), complex) if E is None else np.where(self.band_dat, E, 0)
        b = np.zeros((self.n, self.n), complex) if B is None else np.where(self.band_dat, B, 0)
        P = self._nu2u(self._real(self._p_from_eb(e, b)).ravel(), st)
        eo, bo = self._eb_from_p(P)
        return t, np.where(self.band_unl, eo, 0), np.where(self.band_unl, bo, 0)

    # ---- helpers shared with the Wiener filter ------------------------------------------------------------------
    def ells(self, space):
        """|l| - shift of each coefficient (n x n)."""
        return self.t

    def dot(self, a, b):
        return flat_dot(a, b, self.box)

    def band_phi(self, Lmax):
        """Modes of the potentials kept to Lmax."""
        return (self.t < Lmax + 0.5) & ~self.nyq & (self.t > -self.shift)

    # ---- quadratic gradient -------------------------------------------------------------------------------------
    def grad_qd(self, st, xbar, xwf, Lmax):
        """Gradient (g_phi, g_Omega) (n x n, modes to Lmax) of Q = <xbar, D(phi, Omega) xwf> in the Riesz sense
        dQ = flat_dot(g, d phi) (CurvedLensingOp.grad_qd); the m x m grid should resolve lmax_dat + lmax_unl + Lmax
        (band)."""
        tb, eb_, bb = xbar
        tw, ew, bw = xwf
        vx = np.zeros(self.m * self.m)
        vy = np.zeros(self.m * self.m)
        zero = np.zeros((self.n, self.n), complex)
        if tb is not None and tw is not None:
            Tbar = self._real(np.where(self.band_dat, tb, 0)).real.ravel()
            T = np.where(self.band_unl, tw, 0)
            vx += Tbar * self._u2nu(1j * self.lx * T, st).real
            vy += Tbar * self._u2nu(1j * self.ly * T, st).real
        if (eb_ is not None or bb is not None) and (ew is not None or bw is not None):
            Pbar = self._real(self._p_from_eb(np.where(self.band_dat, zero if eb_ is None else eb_, 0),
                                              np.where(self.band_dat, zero if bb is None else bb, 0))).ravel()
            P = self._p_from_eb(np.where(self.band_unl, zero if ew is None else ew, 0),
                                np.where(self.band_unl, zero if bw is None else bw, 0))
            vx += np.real(np.conj(Pbar) * self._u2nu(1j * self.lx * P, st))
            vy += np.real(np.conj(Pbar) * self._u2nu(1j * self.ly * P, st))
        Vx, Vy = self._fourier(vx), self._fourier(vy)
        keep = self.band_phi(Lmax)
        gp = np.where(keep, -1j * (self.lx * Vx + self.ly * Vy), 0)
        gc = np.where(keep, -1j * (-self.ly * Vx + self.lx * Vy), 0)
        return gp, gc
