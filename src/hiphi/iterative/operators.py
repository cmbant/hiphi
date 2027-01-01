"""
Lensing operators for map-level iterative (maximum a posteriori) lensing reconstruction.

D(phi) maps unlensed harmonic coefficients (to lmax_unl) to the harmonic coefficients of the lensed sky (to lmax_dat),
X~(n) = X(n') with n' the point reached from n along the deflection alpha = grad phi + curl part; D^T is its exact
adjoint for the real inner products `alm_dot` (curved) and `flat_dot` (flat).

Curved sky: deflection alpha_theta + i alpha_phi = -eth(phi + i Omega) = sum a_L (phi + i Omega)_LM _1Y_LM up to the
sign conventions of ducc0 (the spin-1 synthesis of [a_L phi, a_L Omega], a_L = sqrt(L(L+1)), as lenspyx), deflected
angles and the spin-2 parallel-transport rotation from ducc0.misc.get_deflected_angles, the lensed values from
ducc0.sht synthesis_general at the deflected points, projected with Gauss-Legendre weights (adjoint: the transposes,
adjoint_synthesis_general).  Matches lenspyx (which uses the same ducc0 primitives) with single_prec=False.

Flat sky: the conventions of flatsky.maps (box of side `box`, n x n Fourier coefficients X(l), X(n) = box^-2
sum_l X(l) exp(i l.n), Q + iU = box^-2 sum_l (E + iB)(l) exp(2 i phi_l) exp(i l.n), up to an overall sign that cancels here), deflection alpha = grad phi +
(-d_y, d_x) Omega; the lensed values at the deflected points of an m x m grid with ducc0.nufft (type 2), projected
with an FFT (adjoint: inverse FFT and type 1).
"""
from functools import lru_cache

import ducc0
import numpy as np

from .. import config
from ..maps import CapGrid, CapTransform, GLGrid, nalm, packed_index, ring_adjoint, ring_synthesis
from .flatband import Band


def _lmax(n):
    lmax = round((np.sqrt(8 * n + 1) - 3) / 2)
    if (lmax + 1) * (lmax + 2) // 2 != n:
        raise ValueError(f"{n} coefficients is not a packed real-field layout with mmax = lmax")
    return lmax


try:                                  # newer ducc0 has these in ducc0.sht
    from ducc0.sht import adjoint_synthesis_general, synthesis_general
except ImportError:                   # pragma: no cover
    from ducc0.sht.experimental import adjoint_synthesis_general, synthesis_general


def rdot(a, b):
    """sum Re(conj(a) b) over all elements, without BLAS: the solvers take hundreds of inner products of arrays of
    1e5 to 1e7 coefficients between ducc0 transforms, and the BLAS thread pool then competes with the ducc0 threads
    (np.vdot costs ten times more there and slows the transforms that follow)."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.dtype == b.dtype and a.shape == b.shape and a.dtype.kind in "cf":
        if a.dtype.kind == "c":
            fl = np.float32 if a.dtype == np.complex64 else np.float64
            a, b = a.view(fl), b.view(fl)
        return float(np.einsum("i,i->", a.reshape(-1), b.reshape(-1)))
    return float(np.sum(np.real(np.conj(a) * b)))


def alm_dot(a, b):
    """Real inner product sum_{l, m=-l..l} conj(a_lm) b_lm of packed real-field coefficients (m > 0 counted twice);
    a, b may carry leading axes (summed too)."""
    a, b = np.asarray(a), np.asarray(b)
    lmax = _lmax(a.shape[-1])
    if a.shape == b.shape:
        # m == 0 occupies the first lmax + 1 entries of the packed ducc0/healpy layout
        return 2.0 * rdot(a, b) - rdot(a[..., :lmax + 1], b[..., :lmax + 1])
    _, m = packed_index(lmax)
    w = np.where(m == 0, 1.0, 2.0)
    return float(np.sum(w * np.real(np.conj(a) * b)))


def flat_dot(a, b, box):
    """Real inner product box^-2 sum_l Re(conj(a(l)) b(l)) of flat-sky Fourier coefficients (= int d^2n a(n) b(n) for
    real fields)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape == b.shape:
        return rdot(a, b) / box ** 2
    return float(np.sum(np.real(np.conj(a) * b))) / box ** 2


def _frozen(a):
    a.setflags(write=False)                 # cached arrays are shared: read-only
    return a


def _pixel_angles(geom):
    """Colatitude and longitude of the pixels of a ring geometry, whose rings may be stored in any order."""
    n = np.asarray(geom["nphi"]).astype(np.int64)
    first = np.cumsum(n) - n
    j = np.arange(int(n.sum())) - np.repeat(first, n)
    theta = np.repeat(geom["theta"], n)
    phi = np.repeat(geom["phi0"], n) + j * np.repeat(2 * np.pi / n, n)
    start = np.asarray(geom["ringstart"]).astype(np.int64)
    if np.array_equal(start, first):
        return theta, phi
    out = np.empty((2, len(j)))
    out[:, np.repeat(start, n) + j] = theta, phi
    return out[0], out[1]


# (these index arrays have about lmax^2 / 2 entries each, so only a few are kept)
@lru_cache(maxsize=8)
def _alm_l(lmax):
    return _frozen(packed_index(lmax)[0])


@lru_cache(maxsize=8)
def _cut_indices(lin, lmax):
    l_in = _alm_l(lin)
    l_out = _alm_l(lmax)
    return _frozen(np.flatnonzero(l_in <= lmax)), _frozen(np.flatnonzero(l_out <= lin)), len(l_out)


def _cut(a, lmax):
    """Packed coefficients cut (or zero-padded) to lmax."""
    a = np.asarray(a)
    lin = _lmax(a.shape[-1])
    if lin == lmax:
        return a
    idx_in, idx_out, n_out = _cut_indices(lin, lmax)
    if lmax < lin:
        return np.take(a, idx_in, axis=-1)                    # (contiguous)
    out = np.zeros(a.shape[:-1] + (n_out,), complex)
    out[..., idx_out] = a
    return out


class CurvedLensingOp:
    """D(phi) and D^T on the full sky (module docstring).  lmax_dat: lensed (data) band; lmax_unl: unlensed band;
    band: the Gauss-Legendre grid integrates band-limited products to `band` exactly (default lmax_unl + lmax_dat,
    so that D(0) is the identity on l <= min(lmax_dat, lmax_unl)); epsilon: accuracy of the non-uniform transforms.
    The remapped field is not band limited (order k in the deflection reaches lmax_unl + k Lmax(phi)), so the
    projection onto lmax_dat aliases unless band covers it: for accurate lensed coefficients (simulations) use
    band >= lmax_dat + lmax_unl + Lmax(phi), as MAPLensing does (with lmax_dat 1000, lmax_unl 1500 and phi to 1000
    the relative rms errors of the lensed T, E, B coefficients are then 1.5e-4, 3e-4 and 5e-3, against 1%, 2% and 30%
    for the default band, which is enough only for D and D^T as a consistent pair of operators).
    thin: thin the rings of the grid towards the poles (maps.GLGrid; default True: about a third fewer points to
    interpolate, with the same quadrature to round-off)."""

    single_prec_ok = True     # forward / adjoint accept single_prec=True (float32 transforms, for preconditioners)
    grad_only_ok = True       # forward / adjoint accept grad_only_P=True (skip unlensed B when C^BB = 0)

    def __init__(self, lmax_dat, lmax_unl=None, band=None, epsilon=1e-7, nthreads=None, thin=True):
        self.lmax_dat = int(lmax_dat)
        self.lmax_unl = self.lmax_dat if lmax_unl is None else int(lmax_unl)
        self.band = self.lmax_unl + self.lmax_dat if band is None else int(band)
        self.epsilon = float(epsilon)
        self.nthreads = nthreads or config.NTHREADS
        self.grid = self._make_grid(thin)
        g = self.grid.geom
        self._geom = dict(theta=g["theta"], nphi=g["nphi"], phi0=g["phi0"], ringstart=g["ringstart"])

    def _make_grid(self, thin):
        return GLGrid(self.band, max(self.lmax_unl, self.lmax_dat), nthreads=self.nthreads, thin=thin)

    # ---- deflection ---------------------------------------------------------------------------------------------
    def deflection(self, plm, olm=None):
        """State for the lensing potential plm (packed, any lmax) and optionally the curl potential olm (the sign of lenspyx, see
        the top of this module): the deflected (theta, phi) of the grid points and the spin-2 rotation angle."""
        plm = np.asarray(plm, complex)
        lphi = _lmax(len(plm))
        if olm is not None:
            olm = np.asarray(olm, complex)
            lphi = max(lphi, _lmax(len(olm)))
            plm = _cut(plm, lphi)
            olm = _cut(olm, lphi)
        is_zero = lphi == 0 or (not np.any(plm) and (olm is None or not np.any(olm)))
        if is_zero:
            d1 = np.zeros((2, len(self.grid.wpix)))
        else:
            aL = np.sqrt(np.arange(lphi + 1.0) * np.arange(1.0, lphi + 2.0))[_alm_l(lphi)]
            alm = (aL * plm)[None] if olm is None else np.stack([aL * plm, aL * olm])
            d1 = ring_synthesis(alm, 1, lphi, self._geom, nthreads=self.nthreads,
                                mode="STANDARD" if olm is not None else "GRAD_ONLY")
        pg = ducc0.misc.get_deflected_angles(deflect=np.ascontiguousarray(d1.T), calc_rotation=True,
                                             nthreads=self.nthreads, theta=self._geom["theta"],
                                             phi0=self._geom["phi0"], nphi=self._geom["nphi"],
                                             ringstart=self._geom["ringstart"])
        return dict(loc=np.ascontiguousarray(pg[:, :2]), gamma=np.ascontiguousarray(pg[:, 2]), d1=d1, lphi=lphi,
                    is_zero=is_zero, _plm=plm, _olm=olm)

    def jacobian(self, st):
        """Area Jacobian of the geodesic remapping on the unit sphere, clamped to [0.2, 5.0] for
        preconditioning. Without clipping, a one-to-one remapping preserves the integral weighted
        by this Jacobian in the continuum. The projected discrete remap need not be isometric."""
        if "_J" in st:
            return st["_J"]
        plm, olm, lphi = st.get("_plm"), st.get("_olm"), st["lphi"]
        if plm is None or lphi == 0 or (not np.any(plm) and (olm is None or not np.any(olm))):
            J = np.ones(len(self.grid.wpix))
        else:
            l = _alm_l(lphi).astype(float)
            J = self._synth(-0.5 * l * (l + 1.0) * plm, 0, lphi)   # half the divergence, overwritten below
            omega = None if olm is None else self._synth(-0.5 * l * (l + 1.0) * olm, 0, lphi)
            qu = None
            if lphi >= 2:
                f2 = 0.5 * np.sqrt(np.maximum((l - 1.0) * l * (l + 1.0) * (l + 2.0), 0.0))
                alm2 = (f2 * plm)[None] if olm is None else np.stack([f2 * plm, f2 * olm])
                qu = ring_synthesis(np.ascontiguousarray(alm2, complex), 2, lphi, self._geom, nthreads=self.nthreads,
                                    mode="STANDARD" if olm is not None else "GRAD_ONLY")
            # In a parallel-transported frame along the deflection, the Jacobi fields give
            # diag(1, cos a) + diag(1, sin(a)/a) H, H the covariant derivative of the deflection.
            # The spin-2 synthesis gives minus the traceless symmetric part of H.
            for start in range(0, len(J), 65536):
                sl = slice(start, start + 65536)
                x, y = st["d1"][:, sl]
                a2 = x * x + y * y
                a = np.sqrt(a2)
                t = J[sl]
                det = t * t
                if omega is not None:
                    det += omega[sl] ** 2
                shear = 0.0
                if qu is not None:
                    q, u = qu[:, sl]
                    det -= q * q + u * u
                    shear = (q * (x * x - y * y) + 2 * u * x * y) / np.where(a2 > 0, a2, 1.0)
                J[sl] = np.cos(a) * (1 + t - shear) + np.sinc(a / np.pi) * (t + shear + det)
            np.clip(J, 0.2, 5.0, out=J)
        st["_J"] = J
        return J

    # ---- transforms -----------------------------------------------------------------------------------------------
    @staticmethod
    def _cbuf(npix, single_prec=False):
        """Complex buffer of npix values and its (2, npix) real view of the real and imaginary parts: ducc0 writes or
        reads the two components of a spin field through the view, so no copies are made between the two forms."""
        p = np.empty(npix, np.complex64 if single_prec else np.complex128)
        return p, p.view(np.float32 if single_prec else np.float64).reshape(npix, 2).T

    @staticmethod
    def _cview(p):
        """(2, npix) real view of a contiguous complex array."""
        return p.view(np.float32 if p.dtype == np.complex64 else np.float64).reshape(p.size, 2).T

    def _gamma(self, st, single_prec):
        if not single_prec:
            return st["gamma"]
        gam = st.get("_gamma32")
        if gam is None:
            gam = st["_gamma32"] = np.ascontiguousarray(st["gamma"], np.float32)
        return gam

    def _general(self, alm, spin, lmax, st, epsilon, mode="STANDARD", map=None):
        """ducc0.sht synthesis_general at the deflected points"""
        return synthesis_general(alm=alm, spin=spin, lmax=lmax, loc=st["loc"], epsilon=epsilon, nthreads=self.nthreads,
                                 mode=mode, map=map)

    def _general_adj(self, map, spin, lmax, st, epsilon, mode="STANDARD"):
        return adjoint_synthesis_general(map=map, spin=spin, lmax=lmax, loc=st["loc"], epsilon=epsilon,
                                         nthreads=self.nthreads, mode=mode)

    def _synth_gen(self, alm, spin, lmax, st, epsilon=None, single_prec=False, mode="STANDARD"):
        eps = self.epsilon if epsilon is None else float(epsilon)
        single_prec = bool(single_prec) and eps >= 1e-6
        cdtype = np.complex64 if single_prec else np.complex128
        alm = np.atleast_2d(np.ascontiguousarray(alm, cdtype))
        if spin == 0:
            return self._general(alm, 0, lmax, st, eps)[0]
        p, v = self._cbuf(len(st["loc"]), single_prec)
        self._general(alm, spin, lmax, st, eps, mode, v)
        ducc0.misc.lensing_rotate(p, self._gamma(st, single_prec), spin, self.nthreads)
        return p

    def _adj_gen(self, m, spin, lmax, st, epsilon=None, single_prec=False, mode="STANDARD", **kw):
        """Adjoint of _synth_gen; a complex m of the working precision is rotated in place."""
        eps = self.epsilon if epsilon is None else float(epsilon)
        single_prec = bool(single_prec) and eps >= 1e-6
        rdtype = np.float32 if single_prec else np.float64
        cdtype = np.complex64 if single_prec else np.complex128
        if spin == 0:
            return self._general_adj(np.ascontiguousarray(m.real, rdtype)[None], 0, lmax, st, eps, **kw)[0]
        p = np.ascontiguousarray(m, cdtype)
        ducc0.misc.lensing_rotate(p, self._gamma(st, single_prec), -spin, self.nthreads)
        return self._general_adj(self._cview(p), spin, lmax, st, eps, mode, **kw)

    def _synth(self, alm, spin, lmax, single_prec=False, mode="STANDARD"):
        cdtype = np.complex64 if single_prec else np.complex128
        alm = np.atleast_2d(np.ascontiguousarray(alm, cdtype))
        if spin == 0:
            return ring_synthesis(alm, 0, lmax, self._geom, nthreads=self.nthreads)[0]
        p, v = self._cbuf(len(self.grid.wpix), single_prec)
        ring_synthesis(alm, spin, lmax, self._geom, nthreads=self.nthreads, mode=mode, map=v)
        return p

    def _pix_weight(self, st, weight, single_prec):
        if weight is None:
            if not single_prec:
                return self.grid.wpix
            if not hasattr(self, "_wpix32"):
                self._wpix32 = np.ascontiguousarray(self.grid.wpix, np.float32)
            return self._wpix32
        if weight is st.get("_J"):
            key = "_wJ32" if single_prec else "_wJ"
            w = st.get(key)
            if w is None:
                w = self.grid.wpix * weight
                if single_prec:
                    w = np.ascontiguousarray(w, np.float32)
                st[key] = w
            return w
        w = self.grid.wpix * weight
        return np.ascontiguousarray(w, np.float32) if single_prec else w

    def _adj(self, m, spin, lmax, weight=None, single_prec=False, inplace=False, st=None, mtop=None, mode="STANDARD"):
        rdtype = np.float32 if single_prec else np.float64
        w = self._pix_weight(st, weight, single_prec) if st is not None else (
            np.asarray(self.grid.wpix if weight is None else self.grid.wpix * weight, rdtype))
        if spin == 0:
            if inplace and m.dtype == rdtype:
                m *= w
                mm = m[None]
            else:
                mm = np.ascontiguousarray(m.real * w, rdtype)[None]
            return ring_adjoint(mm, 0, lmax, self._geom, nthreads=self.nthreads, mode=mode, mtop=mtop)[0]
        cdtype = np.complex64 if single_prec else np.complex128
        if inplace and m.dtype == cdtype and m.flags.c_contiguous:
            m *= w
        else:
            m = np.multiply(m, w, dtype=cdtype)
        return ring_adjoint(self._cview(m), spin, lmax, self._geom, nthreads=self.nthreads, mode=mode, mtop=mtop)

    def forward(self, st, tlm=None, elm=None, blm=None, weight=None, epsilon=None, single_prec=False,
                grad_only_P=False):
        """D(phi) (T, E, B): unlensed packed coefficients to lmax_unl (or None) -> lensed coefficients to lmax_dat
        (None where the input is None; B is produced from E and B).  Optional real-space pixel `weight` (e.g.
        Jacobian) multiplies the deflected map before projection.  grad_only_P=True ignores blm (e.g. when C^BB = 0)."""
        lu, ld = self.lmax_unl, self.lmax_dat
        eps = self.epsilon if epsilon is None else float(epsilon)
        single_prec = bool(single_prec) and eps >= 1e-6
        t = None
        if tlm is not None:
            m = self._synth_gen(_cut(tlm, lu), 0, lu, st, epsilon, single_prec=single_prec)
            t = np.asarray(self._adj(m, 0, ld, weight, single_prec=single_prec, inplace=True, st=st), np.complex128)
        if elm is None and blm is None:
            return t, None, None
        e = np.zeros_like(_cut(elm if elm is not None else blm, lu)) if elm is None else _cut(elm, lu)
        if grad_only_P:
            p = self._synth_gen(e[None], 2, lu, st, epsilon, single_prec=single_prec, mode="GRAD_ONLY")
        else:
            b = np.zeros_like(e) if blm is None else _cut(blm, lu)
            p = self._synth_gen(np.stack([e, b]), 2, lu, st, epsilon, single_prec=single_prec)
        eb = self._adj(p, 2, ld, weight, single_prec=single_prec, inplace=True, st=st)
        return t, np.asarray(eb[0], np.complex128), np.asarray(eb[1], np.complex128)

    def adjoint(self, st, tlm=None, elm=None, blm=None, weight=None, epsilon=None, single_prec=False,
                grad_only_P=False):
        """D(phi)^T: lensed-frame packed coefficients to lmax_dat -> unlensed-frame coefficients to lmax_unl."""
        lu, ld = self.lmax_unl, self.lmax_dat
        eps = self.epsilon if epsilon is None else float(epsilon)
        single_prec = bool(single_prec) and eps >= 1e-6
        w = self._pix_weight(st, weight, single_prec)
        t = None
        if tlm is not None:
            m = self._synth(_cut(tlm, ld), 0, ld, single_prec=single_prec)
            m *= w
            t = np.asarray(self._adj_gen(m, 0, lu, st, epsilon, single_prec=single_prec), np.complex128)
        if elm is None and blm is None:
            return t, None, None
        e = np.zeros_like(_cut(elm if elm is not None else blm, ld)) if elm is None else _cut(elm, ld)
        b = np.zeros_like(e) if blm is None else _cut(blm, ld)
        p = self._synth(np.stack([e, b]), 2, ld, single_prec=single_prec)
        p *= w
        if grad_only_P:
            e_out = self._adj_gen(p, 2, lu, st, epsilon, single_prec=single_prec, mode="GRAD_ONLY")[0]
            e_out = np.asarray(e_out, np.complex128)
            return t, e_out, np.zeros_like(e_out)
        eb = self._adj_gen(p, 2, lu, st, epsilon, single_prec=single_prec)
        return t, np.asarray(eb[0], np.complex128), np.asarray(eb[1], np.complex128)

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
        the deflection, so that the gradient differentiates the discrete remapping at finite deflection.
        A grid with band >= lmax_dat + lmax_unl + Lmax integrates the products exactly at zero deflection.
        At nonzero deflection the remapped field has no strict band limit."""
        Lmax = int(Lmax)
        if Lmax == 0:
            return np.zeros(1, complex), np.zeros(1, complex)
        lu, ld = self.lmax_unl, self.lmax_dat
        tb, eb_, bb = xbar
        tw, ew, bw = xwf
        npix = len(self.grid.wpix)
        V = None
        is_zero = bool(st.get("is_zero", False))
        if tb is not None and tw is not None:
            V, v = self._cbuf(npix)
            tw_a = np.atleast_2d(np.ascontiguousarray(_cut(tw, lu), complex))
            if is_zero:                                                 # undeflected: exact grid derivative
                ring_synthesis(tw_a, 1, lu, self._geom, nthreads=self.nthreads, mode="DERIV1", map=v)
            else:
                self._general(tw_a, 1, lu, st, self.epsilon, "DERIV1", v)
                ducc0.misc.lensing_rotate(V, st["gamma"], 1, self.nthreads)
            V *= self._synth(_cut(tb, ld), 0, ld)
            np.negative(V, out=V)                                       # DERIV1 gives -eth T
        pol = (eb_ is not None or bb is not None) and (ew is not None or bw is not None)
        if pol:
            zd, zu = np.zeros(len(_alm_l(ld)), complex), np.zeros(len(_alm_l(lu)), complex)
            Pbar = self._synth(np.stack([zd if eb_ is None else _cut(eb_, ld), zd if bb is None else _cut(bb, ld)]),
                               2, ld)
            EBw = np.stack([zu if ew is None else _cut(ew, lu), zu if bw is None else _cut(bw, lu)])
            lw = _alm_l(lu).astype(float)
            s_up = np.sqrt(np.maximum((lw - 2) * (lw + 3), 0.0))
            s_dn = -np.sqrt(np.maximum((lw + 2) * (lw - 1), 0.0))
            if is_zero:
                p3 = self._synth(EBw * s_up, 3, lu)                      # eth _2X (spin 3)
                p1 = self._synth(EBw * s_dn, 1, lu)                      # ethbar _2X (spin 1)
            else:
                p3 = self._synth_gen(EBw * s_up, 3, lu, st)              # eth _2X (spin 3)
                p1 = self._synth_gen(EBw * s_dn, 1, lu, st)              # ethbar _2X (spin 1)
            # 0.5 (conj(Pbar) p3 + Pbar conj(p1)), in place
            np.conj(p1, out=p1)
            p1 *= Pbar
            np.conj(Pbar, out=Pbar)
            p3 *= Pbar
            p3 += p1
            p3 *= 0.5
            del p1
            V = p3 if V is None else np.add(V, p3, out=V)
        if V is None:
            V = np.zeros(npix, complex)
        if exact_geodesic and not is_zero:
            # with u the unit vector along the deflection, of length alpha: the component of V along u is unchanged,
            # that across it is scaled by sin(alpha) / alpha, plus the change of the spin-2 parallel transport
            alpha = np.hypot(st["d1"][0], st["d1"][1])
            u, uv = self._cbuf(npix)
            uv[0], uv[1] = st["d1"][0], st["d1"][1]
            nz = alpha > 1e-12
            np.divide(u, alpha, out=u, where=nz)
            u[~nz] = 1.0
            V *= np.conj(u)
            V.imag *= np.sinc(alpha / np.pi)                              # sin(alpha) / alpha
            if pol:
                P = self._synth_gen(EBw, 2, lu, st)
                P *= Pbar                                                 # Pbar is conjugated above
                alpha *= np.sinc(alpha / (2.0 * np.pi)) ** 2              # 2 (1 - cos(alpha)) / alpha
                V.imag += P.imag * alpha
                del P
            V *= u
        V *= self.grid.wpix
        G, C = ring_adjoint(self._cview(V), 1, Lmax, self._geom, nthreads=self.nthreads)
        aL = np.sqrt(np.arange(Lmax + 1.0) * np.arange(1.0, Lmax + 2.0))[_alm_l(Lmax)]
        return -aL * G, -aL * C


class CapLensingOp(CurvedLensingOp):
    """D(phi) and D^T for data in a cap of `radius` (radians) around the north pole (a small patch, rotated there with
    maps.rotate_alm): the field is lensed in the cap and left unlensed outside it, D x = P [x + w (lensed x - x)] with P the projection
    onto lmax_dat and w a window that falls from 1 to 0 over the outer `taper` of the cap.  Only the rings of the cap (maps.CapGrid) and
    the orders m that reach it are used, and the lensed values are from maps.CapTransform.  It has the methods and the
    coefficient layouts of CurvedLensingOp, and makes no flat-sky approximation: the lensed field inside the taper is the same,
    apart from what the cut at lmax_dat mixes in from the area outside, which is small if there is little power at the cut.  Take
    the radius of the observed area, plus a margin for this and for the width of the beam, plus the taper.  Data in the patch do not
    constrain the lenses outside it, for which the reconstruction returns the prior, as on the full sky."""

    def __init__(self, lmax_dat, radius, lmax_unl=None, band=None, epsilon=1e-7, nthreads=None, taper=0.0, thin=True):
        self.radius, self.taper = float(radius), float(taper)
        super().__init__(lmax_dat, lmax_unl, band, epsilon, nthreads, thin)

    def _make_grid(self, thin):
        return CapGrid(self.band, self.radius, max(self.lmax_unl, self.lmax_dat), nthreads=self.nthreads, taper=self.taper,
                       thin=thin)

    def _cap(self, st, lmax, epsilon):
        c = st.setdefault("_caps", {})
        if (lmax, epsilon) not in c:
            c[lmax, epsilon] = CapTransform(lmax, st["loc"], epsilon, nthreads=self.nthreads)
        return c[lmax, epsilon]

    def _general(self, alm, spin, lmax, st, epsilon, mode="STANDARD", map=None):
        return self._cap(st, lmax, epsilon).synthesis(alm, spin, mode, map)

    def _general_adj(self, map, spin, lmax, st, epsilon, mode="STANDARD", mtop=None):
        return self._cap(st, lmax, epsilon).adjoint(map, spin, mode, mtop)

    def _match(self, a, lmax):
        """Packed coefficients cut or zero-padded to lmax"""
        lm = _lmax(len(a))
        if lm >= lmax:
            return _cut(a, lmax)
        out = np.zeros((lmax + 1) * (lmax + 2) // 2, a.dtype)
        l, m = packed_index(lm)
        out[m * (2 * lmax + 1 - m) // 2 + l] = a
        return out

    def _diff(self, x, spin, st, weight, epsilon, single_prec, mode="STANDARD", mtop=None):
        """Project weight * lensed - unlensed with the cap window to order m = mtop (default lmax_dat)."""
        lu, ld = self.lmax_unl, self.lmax_dat
        if st.get("is_zero", False) and weight is None:
            n = nalm(ld, ld if mtop is None else mtop)
            cdtype = np.complex64 if single_prec else np.complex128
            return np.zeros(n, cdtype) if spin == 0 else np.zeros((2, n), cdtype)
        m = self._synth_gen(x, spin, lu, st, epsilon, single_prec=single_prec, mode=mode)
        if weight is not None:
            m *= weight
        m -= self._synth(x, spin, lu, single_prec=single_prec, mode=mode)
        return self._adj(m, spin, ld, single_prec=single_prec, inplace=True, st=st, mtop=mtop)

    def forward(self, st, tlm=None, elm=None, blm=None, weight=None, epsilon=None, single_prec=False, grad_only_P=False):
        """As CurvedLensingOp.forward"""
        lu, ld = self.lmax_unl, self.lmax_dat
        eps = self.epsilon if epsilon is None else float(epsilon)
        single_prec = bool(single_prec) and eps >= 1e-6
        t = None
        if tlm is not None:
            x = np.asarray(_cut(tlm, lu), complex)
            t = self._match(x, ld) + self._diff(x[None], 0, st, weight, epsilon, single_prec)
        if elm is None and blm is None:
            return t, None, None
        e = np.zeros_like(_cut(blm, lu)) if elm is None else np.asarray(_cut(elm, lu), complex)
        b = np.zeros_like(e) if blm is None or grad_only_P else np.asarray(_cut(blm, lu), complex)
        eb = self._diff(e[None] if grad_only_P else np.stack([e, b]), 2, st, weight, epsilon, single_prec,
                        "GRAD_ONLY" if grad_only_P else "STANDARD")
        return t, self._match(e, ld) + eb[0], self._match(b, ld) + eb[1]

    def _diff_adj(self, z, spin, st, weight, epsilon, single_prec, mode="STANDARD", mtop=None):
        """Transpose of _diff"""
        lu, ld = self.lmax_unl, self.lmax_dat
        if st.get("is_zero", False) and weight is None:
            n = nalm(lu, lu if mtop is None else mtop)
            cdtype = np.complex64 if single_prec else np.complex128
            return np.zeros(n, cdtype) if spin == 0 else np.zeros((1 if mode != "STANDARD" else 2, n), cdtype)
        m = self._synth(z, spin, ld, single_prec=single_prec)
        u = self._adj(m, spin, lu, single_prec=single_prec, st=st, mtop=mtop, mode=mode)
        m *= self._pix_weight(st, weight, single_prec)
        g = self._adj_gen(m, spin, lu, st, epsilon, single_prec=single_prec, mode=mode, mtop=mtop)
        return g - u if mode == "STANDARD" else g[:1] - u[:1]

    def adjoint(self, st, tlm=None, elm=None, blm=None, weight=None, epsilon=None, single_prec=False, grad_only_P=False):
        """As CurvedLensingOp.adjoint"""
        lu, ld = self.lmax_unl, self.lmax_dat
        eps = self.epsilon if epsilon is None else float(epsilon)
        single_prec = bool(single_prec) and eps >= 1e-6
        t = None
        if tlm is not None:
            z = np.asarray(_cut(tlm, ld), complex)
            t = self._match(z, lu) + self._diff_adj(z, 0, st, weight, epsilon, single_prec)
        if elm is None and blm is None:
            return t, None, None
        e = np.zeros_like(_cut(blm, ld)) if elm is None else np.asarray(_cut(elm, ld), complex)
        b = np.zeros_like(e) if blm is None else np.asarray(_cut(blm, ld), complex)
        eb = self._diff_adj(np.stack([e, b]), 2, st, weight, epsilon, single_prec, "GRAD_ONLY" if grad_only_P else "STANDARD")
        eb_ = self._match(e, lu) + eb[0]
        return t, eb_, np.zeros_like(eb_) if grad_only_P else self._match(b, lu) + eb[1]


class FlatLensingOp:
    """D(phi) and D^T on a periodic flat box of side `box` (radians) with n x n Fourier coefficients (conventions of
    flatsky.maps).  lmax_dat, lmax_unl: bands of the lensed output and unlensed input in |l| - shift (shift = 1/2,
    as the rest of the package; a band lmax keeps the modes |l| - shift < lmax + 1/2); band: the real-space grid of the
    deflected points (side m) resolves products to |l| = band + 1 (default lmax_unl + lmax_dat, so that D(0) is the
    identity; lmax_unl + lmax_dat + Lmax keeps the remapped field free of aliasing); epsilon: NUFFT accuracy.  T, E
    and B are the coefficients of real fields (Hermitian grids), as everywhere in flatsky.maps."""

    single_prec_ok = True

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
        # the modes in the bands and all but the Nyquist frequency, and the smallest grid for the transforms at the deflected points
        self.B_dat, self.B_unl, self._all = (Band(b, self.nthreads) for b in (self.band_dat, self.band_unl, ~nyq))
        self._nu = min(self.n, 2 * self.B_unl.kmax + 2)
        self._zero = np.zeros((self.n, self.n), complex)
        self._B_phi = {}                                                           # the modes of the undeflected gradients, for each Lmax

    # ---- helpers -----------------------------------------------------------------------------------------------
    @staticmethod
    def _copy_quads(dst, src, p, q):
        dst[:p, :p] = src[:p, :p]
        if q:
            dst[:p, -q:] = src[:p, -q:]
            dst[-q:, :p] = src[-q:, :p]
            dst[-q:, -q:] = src[-q:, -q:]
        return dst

    def _real(self, a):
        """Values on the m x m grid of the real field with n x n coefficients a: box^-2 sum_l a(l) exp(i l.n)."""
        return self._all.real(self.m, a, factor=1 / self.box ** 2)

    def _fourier(self, v, band=None):
        """Coefficients (n x n, in the band) of a real field v on the m x m grid: dx^2 sum_n v(n) exp(-i l.n)."""
        return (band or self._all).fourier(v.reshape(self.m, self.m), factor=(self.box / self.m) ** 2)

    # ---- deflection ---------------------------------------------------------------------------------------------
    def deflection(self, phi, Omega=None):
        """State for the potential phi (n x n coefficients) and optionally the curl potential Omega: the deflected
        points of the m x m grid (wrapped into the box).  Modes at the Nyquist frequency are left out."""
        ax = 1j * self.lx * phi
        ay = 1j * self.ly * phi
        if Omega is not None:
            ax = ax - 1j * self.ly * Omega
            ay = ay + 1j * self.lx * Omega
        is_zero = (not np.any(phi)) and (Omega is None or not np.any(Omega))
        a = np.stack([self._real(ax).ravel(), self._real(ay).ravel()], -1)
        return dict(coord=np.ascontiguousarray(np.mod(self._grid + a, self.box)), alpha=a,
                    is_zero=is_zero, _phi=phi, _Omega=Omega, _plans={})

    def jacobian(self, st):
        """Magnification Jacobian det(I + grad alpha) on the m x m grid (cached on st, clamped to [0.2, 5.0])."""
        if "_J" in st:
            return st["_J"]
        phi, Omega = st.get("_phi"), st.get("_Omega")
        if phi is None or (not np.any(phi) and (Omega is None or not np.any(Omega))):
            J = np.ones(self.m * self.m)
        else:
            axx = self._real(-self.lx * self.lx * phi).ravel()
            axy = self._real(-self.lx * self.ly * phi).ravel()
            ayy = self._real(-self.ly * self.ly * phi).ravel()
            ayx = axy
            if Omega is not None and np.any(Omega):
                oxy = self._real(self.lx * self.ly * Omega).ravel()
                axx = axx + oxy
                ayy = ayy - oxy
                axy = axy + self._real(self.ly * self.ly * Omega).ravel()
                ayx = ayx - self._real(self.lx * self.lx * Omega).ravel()
            J = np.clip((1.0 + axx) * (1.0 + ayy) - axy * ayx, 0.2, 5.0)
        st["_J"] = J
        return J

    @staticmethod
    def _coord(st, single_prec):
        return st["coord"].astype(np.float32) if single_prec else st["coord"]

    def _plans(self, st, eps, single_prec=False):
        plans = st.get("_plans")
        if plans is None:
            return None
        key = (eps, "single") if single_prec else eps
        pair = plans.get(key)
        if pair is None and hasattr(ducc0.nufft, "plan"):
            shape = (self._nu, self._nu)
            coord = self._coord(st, single_prec)
            p_u2nu = ducc0.nufft.plan(nu2u=False, coord=coord, grid_shape=shape, epsilon=eps,
                                      nthreads=self.nthreads, periodicity=self.box, fft_order=True)
            p_nu2u = ducc0.nufft.plan(nu2u=True, coord=coord, grid_shape=shape, epsilon=eps,
                                      nthreads=self.nthreads, periodicity=self.box, fft_order=True)
            pair = (p_u2nu, p_nu2u)
            plans[key] = pair
        return pair

    def _u2nu(self, st, a, b=None, w=None, e2=None, epsilon=None, single_prec=False):
        """box^-2 sum_l c(l) exp(i l.x) at the deflected points x, for l in the band lmax_unl and c = w a, or w e2 (a + i b)."""
        eps = self.epsilon if epsilon is None else float(epsilon)
        single_prec = single_prec and eps >= 1e-6                                 # (the limit of ducc0 for single precision)
        on_grid = st.get("is_zero", False) and self.m > 2 * self.B_unl.kmax
        sub = self.B_unl.scatter(self.m if on_grid else self._nu, a, b, w=w, e2=e2, factor=1 / self.box ** 2, single=single_prec)
        if on_grid:                                                               # undeflected: the points are those of the grid
            return ducc0.fft.c2c(sub, axes=(0, 1), forward=False, inorm=0, nthreads=self.nthreads, out=sub).ravel()
        pair = self._plans(st, eps, single_prec)
        if pair is not None:
            return pair[0].u2nu(grid=sub, forward=False)
        return ducc0.nufft.u2nu(grid=sub, coord=self._coord(st, single_prec), forward=False, epsilon=eps, nthreads=self.nthreads,
                                periodicity=self.box, fft_order=True)

    def _nu2u(self, st, v, e2=None, epsilon=None, single_prec=False):
        """dx^2 sum_x v(x) exp(-i l.x) for l in the band lmax_unl, or with e2 the E and B modes of v = Q + i U."""
        eps = self.epsilon if epsilon is None else float(epsilon)
        single_prec = single_prec and eps >= 1e-6                                 # (the limit of ducc0 for single precision)
        pts = np.ascontiguousarray(v, np.complex64 if single_prec else np.complex128)
        on_grid = st.get("is_zero", False) and self.m > 2 * self.B_unl.kmax
        pair = None if on_grid else self._plans(st, eps, single_prec)
        if on_grid:
            sub = ducc0.fft.c2c(pts.reshape(self.m, self.m), axes=(0, 1), forward=True, inorm=0, nthreads=self.nthreads)
        elif pair is not None:
            sub = pair[1].nu2u(points=pts, forward=True)
        else:
            sub = ducc0.nufft.nu2u(points=pts, coord=self._coord(st, single_prec), forward=True, epsilon=eps, nthreads=self.nthreads,
                                   periodicity=self.box, fft_order=True, out=np.zeros((self._nu, self._nu), pts.dtype))
        return self.B_unl.gather(sub, e2=e2, factor=(self.box / self.m) ** 2)

    # ---- transforms -----------------------------------------------------------------------------------------------
    def forward(self, st, T=None, E=None, B=None, weight=None, epsilon=None, single_prec=False):
        """D(phi) (T, E, B): unlensed n x n coefficients (band lmax_unl) -> lensed coefficients (band lmax_dat).
        Optional real-space `weight` (length m^2, e.g. Jacobian) multiplies the deflected map before projection.
        single_prec: single-precision transforms at the deflected points, if epsilon >= 1e-6."""
        out, kw = [None, None, None], dict(epsilon=epsilon, single_prec=single_prec)
        dA = (self.box / self.m) ** 2
        if T is not None:
            v = self._u2nu(st, T, **kw).real
            out[0] = self._fourier(v if weight is None else v * weight, self.B_dat)
        if E is not None or B is not None:
            v = self._u2nu(st, self._zero if E is None else E, B, e2=self.e2, **kw)
            if weight is not None:
                v = v * weight
            out[1:] = self.B_dat.fourier_pol(v.reshape(self.m, self.m), self.e2, factor=dA)
        return tuple(out)

    def adjoint(self, st, T=None, E=None, B=None, weight=None, epsilon=None, single_prec=False):
        """D(phi)^T: lensed-frame n x n coefficients (band lmax_dat) -> unlensed frame (band lmax_unl)."""
        out, kw = [None, None, None], dict(epsilon=epsilon, single_prec=single_prec)
        f = 1 / self.box ** 2
        if T is not None:
            v = self.B_dat.real(self.m, T, factor=f).ravel()
            out[0] = self._nu2u(st, v if weight is None else v * weight, **kw)
        if E is not None or B is not None:
            v = self.B_dat.real_pol(self.m, self._zero if E is None else E, B, self.e2, factor=f).ravel()
            if weight is not None:
                v *= weight
            out[1:] = self._nu2u(st, v, e2=self.e2, **kw)
        return tuple(out)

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
        keep, on_grid = self.band_phi(Lmax), st.get("is_zero", False) and self.m > 2 * self.B_unl.kmax
        B_phi, m = self._all, self.m
        if on_grid:                                                              # undeflected: a smaller grid resolves the products
            if Lmax not in self._B_phi:
                self._B_phi[Lmax] = Band(keep | ((self.lx == 0) & (self.ly == 0)), self.nthreads)
            B_phi = self._B_phi[Lmax]
            k = self.B_dat.kmax, self.B_unl.kmax, B_phi.kmax
            m = min(m, ducc0.fft.good_size(max(sum(k), 2 * max(k)) + 1, True))

        def grad(a, b=None, **kw):
            if not on_grid:
                return self._u2nu(st, a, b, **kw)
            x = self.B_unl.scatter(m, a, b, factor=f, **kw)
            return ducc0.fft.c2c(x, axes=(0, 1), forward=False, inorm=0, nthreads=self.nthreads, out=x).ravel()
        tb, eb_, bb = xbar
        tw, ew, bw = xwf
        vx, vy = np.zeros(m * m), np.zeros(m * m)
        f = 1 / self.box ** 2
        if tb is not None and tw is not None:
            Tbar = self.B_dat.real(m, tb, factor=f).ravel()
            g = grad(tw, e2=1j * self.lx - self.ly)                                  # dT/dx + i dT/dy
            vx += Tbar * g.real
            vy += Tbar * g.imag
        if (eb_ is not None or bb is not None) and (ew is not None or bw is not None):
            Pbar = self.B_dat.real_pol(m, self._zero if eb_ is None else eb_, bb, self.e2, factor=f).ravel()
            for v, l in ((vx, self.lx), (vy, self.ly)):
                g = grad(self._zero if ew is None else ew, bw, w=l, e2=self.e2)      # (without the factor i)
                v += Pbar.imag * g.real - Pbar.real * g.imag                         # Re(conj(Pbar) i g)
        Vx, Vy = (B_phi.fourier(v.reshape(m, m), factor=(self.box / m) ** 2) for v in (vx, vy))
        gp = np.where(keep, -1j * (self.lx * Vx + self.ly * Vy), 0)
        gc = np.where(keep, -1j * (-self.ly * Vx + self.lx * Vy), 0)
        return gp, gc
