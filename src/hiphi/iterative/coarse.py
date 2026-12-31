"""Two-level and multigrid preconditioners with a dense matrix for the largest scales, for the whitened harmonic system of a
Wiener filter and for its pixel-space dual."""
import copy

import ducc0
import numpy as np
import scipy.linalg

from ..maps import GLGrid, packed_index
from .harmonic import FIELDS, PerMode, _active_fields, _apply_D, _CurvedDatOp, _is_curved, _whitened
from .noise import _apply_ninv_P, _map_P
from .operators import FlatLensingOp, _alm_l


class _RealBasis:
    """Real coordinates, orthonormal for the inner product of the operator, of coefficient arrays: x[index] = scale phase c for
    the basis function c, and its complex conjugate at `conj` where given (flat sky)."""

    def __init__(self, shape, index, phase, weight, scale=1.0, conj=None):
        self.shape, self.index, self.conj, self.m = shape, index, conj, len(phase)
        self._phase, self._weight = scale * phase, weight * np.conj(phase)

    def coords(self, x):
        return np.real(self._weight * x[self.index])

    def add(self, out, c):
        """Add the functions with coordinates c to out"""
        v = self._phase * c
        np.add.at(out, self.index, v)
        if self.conj is not None:
            pair, index = self.conj
            np.add.at(out, index, np.conj(v[pair]))
        return out

    def expand(self, c):
        return self.add(np.zeros(self.shape, complex), c)

    def matrix(self, A):
        """The matrix of the symmetric operator A"""
        M = np.array([self.coords(A(self.expand(e))) for e in np.eye(self.m)]).T
        return 0.5 * (M + M.T)


def _alm_basis(lc, nf, active):
    """The packed coefficients at 2 <= l <= lc of the fields `active` (indices) of nf"""
    l, m = packed_index(lc)
    k = np.repeat(np.arange(len(l)), np.where(l < 2, 0, np.where(m == 0, 1, 2)))
    imag = np.r_[False, k[1:] == k[:-1]]
    f = np.repeat(active, len(k))
    phase = np.where(m[k] == 0, 1.0, np.where(imag, 1j, 1.0) / np.sqrt(2.0))
    k, phase = np.tile(k, len(active)), np.tile(phase, len(active))
    return _RealBasis((nf, len(l)), (f, k), phase, np.where(m[k] == 0, 1.0, 2.0))


def _coarse_lmax(lmax, chol_max, n_active):
    """Highest multipole on the sphere of a dense matrix of chol_max numbers for n_active fields"""
    return min(lmax, int(np.floor(np.sqrt(chol_max // n_active + 4) - 1)))


def _flat_coarse_lmax(op, chol_max, n_active):
    """As _coarse_lmax for the flat sky: chol_max real modes with |l| - shift < lc + 0.5"""
    r_max = np.sqrt(max(chol_max // n_active, 1) / np.pi) * 2.0 * np.pi / op.box
    return min(int(np.floor(op.lmax_dat)), max(int(np.floor(r_max - op.shift - 0.5)), 0))


class _CoarseGrid:
    """The modes to lc of the flat-sky operator op on the smallest grid (n divided by 2 repeatedly) that has them without
    aliasing.  S: the square root of the covariance C there."""

    def __init__(self, op, lc, C, fields):
        need = max(8, 2 * int(np.ceil((lc + op.shift + 1.0) * op.box / (2.0 * np.pi))) + 2)
        nc = op.n
        while nc % 2 == 0 and nc // 2 >= need:
            nc //= 2
        self.op_fine, self.n, self.lc, self.nf, self.C = op, nc, lc, len(FIELDS[fields]), C[:lc + 1]
        self.op = FlatLensingOp(nc, op.box, lc, lc, band=2 * lc, epsilon=1e-5, shift=op.shift, nthreads=op.nthreads)
        self.S = PerMode(self.op, self.C, "unl", fields).sqrt()
        self.set_mask(self.op.band_dat)

    def set_mask(self, mask):
        """Use the modes `mask`"""
        self.mask = mask
        self.mask_fine = _copy_modes(np.zeros((self.op_fine.n,) * 2, bool), mask)

    def noise(self, noise):
        fine = self.n == self.op_fine.n and self.lc == int(np.floor(self.op_fine.lmax_dat))
        return noise if fine else noise.degrade(self.n, self.lc)

    def restrict(self, x):
        return np.stack([_copy_modes(np.zeros((self.n,) * 2, complex), a) for a in x]) * self.mask

    def prolongate(self, x):
        return np.stack([_copy_modes(np.zeros((self.op_fine.n,) * 2, complex), a) for a in x * self.mask])

    def basis(self, active):
        """The real modes of the mask, for the fields `active` (indices)"""
        n, box = self.n, self.op.box
        i, j = np.nonzero(self.mask)
        ni, nj = -i % n, -j % n
        pair = (i != ni) | (j != nj)
        first = (i * n + j <= ni * n + nj) | ~self.mask[ni, nj]           # one mode of each pair
        i, j, ni, nj, pair = (np.concatenate([x[first], x[first & pair]]) for x in (i, j, ni, nj, pair))
        phase = np.where(np.arange(len(i)) < np.count_nonzero(first), 1.0 + 0j, 1j)
        f = np.repeat(active, len(i))
        i, j, ni, nj, pair, phase = (np.tile(x, len(active)) for x in (i, j, ni, nj, pair, phase))
        return _RealBasis((self.nf, n, n), (f, i, j), phase, np.where(pair, np.sqrt(2.0), 1.0) / box,
                          box / np.where(pair, np.sqrt(2.0), 1.0), (pair, (f[pair], ni[pair], nj[pair])))


def _copy_modes(dst, src):
    """Copy the modes that two square FFT grids have in common from src to dst; returns dst."""
    n = min(len(dst), len(src))
    return FlatLensingOp._copy_quads(dst, src, (n + 1) // 2, n // 2)


class _TwoLevelPrecond:
    """Strictly symmetric positive-definite two-level preconditioner for the whitened system
    A_0 = I + S B^T P^T N_pix^-1 P B S: exact coarse-grid Cholesky inverse on low multipoles l <= l_c
    (capped at `chol_max` real degrees of freedom) and isotropic diagonal M_iso on l > l_c."""

    def __init__(self, op, noise, C, fields, M_iso, chol_max=400):
        self.M_iso, self.curved, self.active = M_iso, _is_curved(op), False
        C, chol_max = np.asarray(C, float), int(chol_max)
        active = _active_fields(C, fields)
        if not active or chol_max < 10:
            return
        if self.curved:
            lc = min(24, _coarse_lmax(int(op.lmax_dat), chol_max, len(active)))
            if lc < 4:
                return
            self.basis = _alm_basis(lc, len(FIELDS[fields]), active)
            noise_c, S = noise.degrade(lc), PerMode(_CurvedDatOp(op, lc), C[:lc + 1], "dat", fields).sqrt()
            self.keep = _alm_l(int(op.lmax_unl)) <= lc
        else:
            lc = _flat_coarse_lmax(op, chol_max, len(active))
            if lc < 2:
                return
            self.grid = _CoarseGrid(op, lc, C, fields)
            self.basis = self.grid.basis(active)
            if not 0 < self.basis.m <= int(1.5 * chol_max):
                return
            self._active = active
            noise_c, S = self.grid.noise(noise), self.grid.S
        self.chol = scipy.linalg.cho_factor(self.basis.matrix(_whitened(noise_c, S)))
        self.active = True

    def with_M_iso(self, M_iso):
        """The same coarse matrix with another isotropic preconditioner"""
        out = copy.copy(self)
        out.M_iso = M_iso
        return out

    def __call__(self, r):
        out = self.M_iso(r)
        if not self.active:
            return out
        rc = r[:, self.keep] if self.curved else self.grid.restrict(r)
        c = scipy.linalg.cho_solve(self.chol, self.basis.coords(rc))
        if self.curved:
            uc = out[:, self.keep].copy()
            uc[self.basis.index] = 0.0                            # (l < 2 and fields without signal keep M_iso(r))
            out[:, self.keep] = self.basis.add(uc, c)
            return out
        uc = self.grid.prolongate(self.basis.expand(c))
        for f in self._active:
            out[f] = np.where(self.grid.mask_fine, uc[f], out[f])
        return out


class _MultigridPrecond:
    """Strictly symmetric positive-definite flat-sky harmonic multigrid preconditioner (Smith, Zahn & Dore 2007 Eq. A.4
    block-LDU congruence V-cycle) for the whitened system A_0 = I + S B^T P^T N_pix^-1 P B S.

    Recursively splits l <= l_k into coarse (l <= l_k/2 on a degraded pixel grid) and fine (l > l_k/2 with
    diagonal M_iso), terminating in an exact dense Cholesky inverse on l <= l_c (capped at chol_max modes).
    Strictly linear and SPD by congruence M = L^T diag(M_cc, M_ff) L (no nested CG)."""

    def __init__(self, op, noise, C, fields, M_iso=None, chol_max=400):
        self.op, self.noise = op, noise
        C = np.asarray(C, float)
        ld = int(op.lmax_dat)
        self.S = PerMode(op, C[:int(op.lmax_unl) + 1], "unl", fields).sqrt()
        if M_iso is None:
            M_iso = self.S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "unl", fields))
        self.M_iso = M_iso
        self.two_level = None                          # the coarsest level
        active = _active_fields(C[:ld + 1], fields)
        self.active = bool(active) and chol_max >= 10 and not getattr(noise, "is_uniform", False)
        if not self.active:
            return
        lc_chol = _flat_coarse_lmax(op, int(chol_max), len(active))
        if ld <= lc_chol or lc_chol < 2:
            self.two_level = _TwoLevelPrecond(op, noise, C, fields, M_iso, chol_max=chol_max)
            return
        lc = max(ld // 2, lc_chol)
        self.grid = _CoarseGrid(op, lc, C, fields)
        self.coarse = _MultigridPrecond(self.grid.op, self.grid.noise(noise), C[:lc + 1], fields, chol_max=chol_max)

    def with_M_iso(self, M_iso):
        """The same coarse level with another isotropic preconditioner"""
        out = copy.copy(self)
        out.M_iso = M_iso
        if self.two_level is not None:
            out.two_level = self.two_level.with_M_iso(M_iso)
        return out

    def _apply_A0(self, u):
        return u + self.S(self.noise.apply_Ninv(self.S(u) * self.op.band_dat))

    def __call__(self, r):
        if not self.active:
            return self.M_iso(r)
        if self.two_level is not None:
            return self.two_level(r)
        hi = ~self.grid.mask_fine
        xf1 = self.M_iso(r * hi) * hi
        xc = self.grid.prolongate(self.coarse(self.grid.restrict(r - self._apply_A0(xf1))))
        # Exact symmetric congruence: xf2 = M_ff (r_f - A_fc x_c) = xf1 - M_ff (A x_c)_f
        return xc + xf1 - self.M_iso(self._apply_A0(xc) * hi) * hi


class _DualLowLSqrt:
    """Memory-free exact symmetric square-root low-l Woodbury factor for the pixel-space dual system:

        M_low^{1/2} = (I + K_low K_low^T)^{-1/2} = I - K_low E_{1/2} K_low^T,

    with K_low = W P B S_{l <= lc} and H = K_low^T K_low = V diag(sigma) V^T assembled to machine precision (~1e-14)
    via a tiny exact Gauss-Legendre spin-0/spin-4 projection (curved sky) or exact Fourier truncation (flat sky),
    requiring only m_c x m_c storage regardless of fine-grid resolution."""

    def __init__(self, op, noise, C_dat, fields, chol_max=400, lc_max_curved=20):
        self.noise, self.fields, self.curved, self.active = noise, fields, _is_curved(op), False
        C, chol_max = np.asarray(C_dat, float)[:int(op.lmax_dat) + 1], int(chol_max)
        active = _active_fields(C, fields)
        if not active or chol_max < 10 or getattr(noise, "is_uniform", False):
            return
        if self.curved:
            self.lc = lc = min(int(lc_max_curved), _coarse_lmax(int(op.lmax_dat), chol_max, len(active)))
            if lc < 4:
                return
            self.basis = _alm_basis(lc, len(FIELDS[fields]), active)
            self.S = PerMode(_CurvedDatOp(op, lc), C[:lc + 1], "dat", fields).sqrt()
            l = _alm_l(lc)
            self._beams = [(spin, b[l]) for f, spin, b in (("T", 0, noise.beam_T), ("E", 2, noise.beam_P)) if f in fields]
            apply_Ninv = self._curved_Ninv()
        else:
            self.lc = lc = _flat_coarse_lmax(op, chol_max, len(active))
            if lc < 2:
                return
            self.grid = _CoarseGrid(op, lc, C, fields)
            self.S = self.grid.S
            # Only include coarse modes that have nonzero signal
            self.grid.set_mask(self.grid.mask & np.any(self.S.table != 0, axis=(1, 2)).reshape(self.grid.mask.shape))
            self.basis = self.grid.basis(active)
            if not 0 < self.basis.m <= int(1.5 * chol_max):
                return
            apply_Ninv = self._flat_Ninv()
        sig, V = np.linalg.eigh(self.basis.matrix(lambda x: self.S(apply_Ninv(self.S(x)))))
        sq = np.sqrt(1.0 + np.maximum(sig, 0.0))
        self.E_half = np.ascontiguousarray((V / (sq * (sq + 1.0))) @ V.T)
        self.active = True

    def _synth(self, x, geom):
        """The maps of B x for coefficients x to lc"""
        out, k = [], 0
        for spin, b in self._beams:
            n = 1 if spin == 0 else 2
            out.extend(ducc0.sht.synthesis(alm=np.ascontiguousarray(b * x[k:k + n], dtype=np.complex128), spin=spin, lmax=self.lc,
                                           nthreads=self.noise.nthreads, **geom))
            k += n
        return out

    def _adjoint(self, maps, geom):
        """The transpose of _synth"""
        out, k = [], 0
        for spin, b in self._beams:
            n = 1 if spin == 0 else 2
            out.extend(b * ducc0.sht.adjoint_synthesis(map=np.stack([np.asarray(m, dtype=np.float64) for m in maps[k:k + n]]),
                                                       spin=spin, lmax=self.lc, nthreads=self.noise.nthreads, **geom))
            k += n
        return np.stack(out)

    def _curved_Ninv(self):
        """B^T Y^T N^-1 Y B to lc, from the weights projected to the multipoles <= 2 lc that enter"""
        noise, lmax = self.noise, 2 * self.lc
        gl = GLGrid(2 * lmax, lmax, nthreads=noise.nthreads)

        def proj(spin, *maps):
            kw = dict(spin=spin, lmax=lmax, nthreads=noise.nthreads)
            alm = ducc0.sht.adjoint_synthesis(map=np.stack([np.asarray(a, dtype=np.float64) for a in maps]), **kw, **noise.geom)
            return ducc0.sht.synthesis(alm=alm, **kw, **gl.geom) * gl.wpix

        wT = proj(0, noise.ninv_T)[0] if "T" in self.fields else None
        if "E" in self.fields:
            qq, qu, uu = noise.ninv_P
            plus = proj(0, 0.5 * (qq + uu))[0]
            wP = (plus, None, plus)
            if qu is not None or qq is not uu:
                diff, cross = proj(4, 0.5 * (qq - uu), np.zeros_like(qq) if qu is None else qu)
                wP = (plus + diff, cross, plus - diff)

        def apply(x):
            m = self._synth(x, gl.geom)
            t = [wT * m[0]] if "T" in self.fields else []
            return self._adjoint(t + (list(_apply_ninv_P(wP, *m[-2:])) if "E" in self.fields else []), gl.geom)
        return apply

    def _flat_Ninv(self):
        """B^T N^-1 B on the modes of the coarse grid, from the Fourier modes of the weights that enter"""
        noise, grid, nt = self.noise, self.grid, self.noise.nthreads
        n, nc, box = noise.n, grid.n, grid.op.box
        k = np.minimum(np.arange(nc), nc - np.arange(nc))
        kmax = int(max(k[i].max() for i in np.nonzero(grid.mask)))
        # Exact Fourier projection of ninv onto (nc2, nc2): keeping |q| <= 2 * kmax with nc2 >= 4 * kmax + 2
        # ensures |q + k1 + k2| <= 4 * kmax < nc2 (zero wrap-around aliasing, ~1e-15 exact).
        nc2 = min(n, max(nc, 4 * kmax + 2))
        if nc2 < n and nc2 % 2 == 1:
            nc2 = min(n, nc2 + 1)

        def fft(a, forward):
            return ducc0.fft.c2c(np.ascontiguousarray(a, dtype=np.complex128), axes=(0, 1), forward=forward, inorm=0, nthreads=nt)

        def resize(a, size=nc2, fill=np.zeros):
            return _copy_modes(fill((size, size), dtype=a.dtype), a)

        def proj(w):
            if nc2 == n:
                return w
            q = np.abs(np.fft.fftfreq(nc2, 1.0 / nc2)) <= 2 * kmax + 0.5
            return fft(resize(fft(w, True)) * (q[:, None] & q), False).real / (nc2 * nc2)

        wT = proj(noise.ninv_T) if "T" in self.fields else None
        wP = _map_P(noise.ninv_P, proj) if "E" in self.fields else None
        # Copy fine beam and e2 onto (nc2, nc2) for exact match with noise.signal_to_data / adj_beam
        bT, bP, e2 = resize(noise._bT), resize(noise._bP), resize(noise.e2, fill=np.ones)
        neg = -np.arange(nc2) % nc2

        def apply(x):
            # Embed x (nf, nc, nc) into (nf, nc2, nc2), apply exact P^T w P, restrict back to (nf, nc, nc)
            x, out = [resize(a) for a in x * grid.mask], []
            if "T" in self.fields:
                out.append(bT * fft(wT * fft(bT * x[0], False).real / box ** 2, True))
            if "E" in self.fields:
                m = fft(bP * (x[-2] + 1j * x[-1]) * e2, False) / box ** 2
                qw, uw = _apply_ninv_P(wP, m.real, m.imag)
                P = fft(qw + 1j * uw, True)
                a, c = np.conj(e2) * P, e2 * np.conj(P[neg][:, neg])
                out += [bP * (0.5 * (a + c)), bP * (-0.5j * (a - c))]
            return np.stack([resize(a, nc) for a in out]) * grid.mask
        return apply

    def _K_low_T(self, pix):
        w = self.noise.apply_ninv_sqrt_pix(pix)
        return self.basis.coords(self.S(self._adjoint(w, self.noise.geom) if self.curved else
                                        self.grid.restrict(self.noise.adj_beam(w))))

    def _K_low(self, vec):
        x = self.S(self.basis.expand(vec))
        return self.noise.apply_ninv_sqrt_pix(tuple(self._synth(x, self.noise.geom)) if self.curved else
                                              self.noise.signal_to_data(self.grid.prolongate(x)))

    def without_low(self, C):
        """The PerMode map C without the modes of the low-l factor"""
        table = C.table.copy()
        if self.curved:
            table[:self.lc + 1] = 0.0
        else:
            table[self.grid.mask_fine.ravel()] = 0.0
        return C._new(table)

    def __call__(self, r):
        if not self.active:
            return r
        return tuple(a - b for a, b in zip(r, self._K_low(self.E_half @ self._K_low_T(r))))


def _healpix_quad_ramp(noise):
    """Per-ell taper <= 1 on dat space limiting the HEALPix quadrature Gram norm ||sqrt(wpix) P diag(ramp)^{1/2}||^2
    when lmax_dat > 2 * nside, where aliasing makes it large; the remaining excess over 1 is divided out with
    noise.dual_quad_norm.  Returns None when lmax_dat <= 2 nside."""
    nside = getattr(noise, "nside", None)
    if nside is None or int(noise.lmax_dat) <= 2 * int(nside):
        return None
    ell = np.arange(int(noise.lmax_dat) + 1, dtype=np.float64)
    return np.clip(1.0 - 0.65 * (ell - 1.7 * nside) / (0.5 * nside), 0.35, 1.0)


def _peak_depth_woodbury(op, noise, C, space, fields, M_low, middle):
    """M_low^{1/2} (I - alpha P middle(Q, ., lam) P^T alpha) M_low^{1/2} for the pixel dual.
    alpha = W / sqrt(w_max), lam bounds the pixel quadrature Gram norm. With w^2 the peak inverse noise
    spectrum times lam, Q = (I - (I + w C_hi w)^-1) / lam omits the modes of M_low."""
    lmax = int(op.lmax_dat if space == "dat" else op.lmax_unl)
    C_hi = PerMode(op, np.asarray(C, float)[:lmax + 1], space, fields)
    if M_low is not None and not M_low.active:
        M_low = None
    if M_low is not None:
        C_hi = M_low.without_low(C_hi)
    # Including the taper R in middle gives ||alpha P R^1/2||^2 <= lam. Hence a harmonic
    # correction strictly below I / lam before tapering leaves a positive definite preconditioner.
    lam = noise.dual_quad_norm(_healpix_quad_ramp(noise))
    w = np.sqrt(lam * np.clip(np.einsum("kii->ki", PerMode(op, noise.max_Ninv_spec(lmax), space, fields).table), 0.0, None))
    eye = np.eye(C_hi.nf)
    Q = C_hi._new((eye - np.linalg.inv(eye + w[:, :, None] * C_hi.table * w[:, None, :])) / lam)

    def M(r):
        x = r if M_low is None else M_low(r)
        h = middle(Q, noise.unbeamed_adj(noise.apply_dual_alpha_pix(x)), lam)
        y = tuple(a - b for a, b in zip(x, noise.apply_dual_alpha_pix(noise.unbeamed_synth(h))))
        return y if M_low is None else M_low(y)
    return M


def _make_dual_woodbury_static(op, noise, C_dat, fields, M_low=None):
    """Strictly linear SPD peak-depth Woodbury preconditioner for the pixel-space dual A_dual (_peak_depth_woodbury)."""
    ramp = _healpix_quad_ramp(noise)
    if ramp is not None:
        ramp = ramp[_alm_l(int(op.lmax_dat))]

    def middle(Q, x, lam):
        return Q(x) if ramp is None else Q(x) * ramp
    return _peak_depth_woodbury(op, noise, C_dat, "dat", fields, M_low, middle)


def _make_dual_woodbury_delens(op, noise, C_unl, st, fields, M_low=None, prec_epsilon=1e-2, grad_only_P=False):
    """Symmetric delensing preconditioner for the pixel dual. Let D include the sqrt(J) weight,
    F = lam Q and H = D F D^T. The discrete D need not be a contraction. Replace I - H by
        (I - H)^2 + D F (I - F) D^T = I - H - D F (I - D^T D) F D^T.
    This agrees for isometric D and is positive definite for any D: 0 <= F < I and a null
    vector of the second term has H x = 0. The correction costs one extra remapping pair."""
    curved = _is_curved(op)
    ramp = _healpix_quad_ramp(noise)
    taper = 1.0 if ramp is None else np.sqrt(ramp)[_alm_l(int(op.lmax_dat))]
    sqrtJ = None if st is None or st.get("is_zero", False) else np.sqrt(op.jacobian(st))
    eps_p = max(min(float(prec_epsilon), 1e-4) if curved else float(prec_epsilon), float(op.epsilon))
    kw = dict(weight=sqrtJ, epsilon=eps_p, grad_only_P=grad_only_P)

    def middle(Q, x, lam):
        q = Q(_apply_D(op, st, x * taper, fields, adjoint=True, **kw))
        h = _apply_D(op, st, q, fields, **kw)
        correction = lam * (q - _apply_D(op, st, h, fields, adjoint=True, **kw))
        return (h + _apply_D(op, st, Q(correction), fields, **kw)) * taper
    return _peak_depth_woodbury(op, noise, C_unl, "unl", fields, M_low if curved else None, middle)
