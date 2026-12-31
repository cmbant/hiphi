"""
Wiener filter of lensed CMB data at fixed lensing potential.

With data d = P B D(phi) X + n, X ~ N(0, C) (unlensed, or partially delensed, CMB to lmax_unl) and a noise model
(IsotropicNoise with diagonal harmonic inverse noise Ninv, or CurvedPixelNoise / FlatPixelNoise with masks, beams
and anisotropic pixel inverse noise N_pix^-1), the Wiener-filtered unlensed CMB and inverse-variance-filtered lensed
residual in harmonic space are

    X_WF = C D^T Xbar,   Xbar = B^T P^T N_pix^-1 (d - P B D X_WF),   Cov = P B D C D^T B^T P^T + N_pix.

Supported conjugate-gradient formulations:
  * "whitened": solves (I + C^1/2 D^T B^T P^T N_pix^-1 P B D C^1/2) u = C^1/2 D^T B^T P^T N_pix^-1 d,
    X_WF = C^1/2 u (works for both isotropic and masked/anisotropic pixel noise, and for singular C such as C^BB = 0).
    Preconditioned by the isotropic harmonic diagonal (I + C^1/2 Ninv_mean C^1/2)^-1 (prec="iso") or by a symmetric
    positive-definite two-level preconditioner replacing l <= l_c with an exact coarse-grid Cholesky inverse at phi = 0
    (prec="twolevel", default for non-uniform/masked pixel noise).
  * "data": for isotropic noise, solves Cov Xbar = d directly in harmonic data space with (C_lensed + N)^-1; for
    masked/anisotropic pixel noise, solves the noise-whitened pixel-space dual
    (I + W P B D C D^T B^T P^T W) y = W d (W = N_pix^-1/2, Xbar = B^T P^T W y), preconditioned by a strictly linear
    SPD peak-depth Woodbury preconditioner M_D3s (prec="iso") or its symmetric two-level low-l-Woodbury extension
    M_low^1/2 M_D3s(C_hi) M_low^1/2 (prec="twolevel"/"auto").
  * "delens": for isotropic noise, solves Cov Xbar = d in harmonic data space with the Jacobian-weighted delensing
    preconditioner D_J Q_unl D_J^T, where D_J weights the remapped samples by J before projection.
    For pixel noise, the corrected Woodbury preconditioner uses sqrt(J) and is SPD under the quadrature
    bound in coarse._peak_depth_woodbury. On curved skies it can include the low-l factor M_low^1/2.
  * "dual_fcg" (pixel noise): PCG in harmonic space at phi = 0, with the ring-block, strip-block or tile preconditioners, and at a
    lensed phi restarted flexible GMRES for the perturbation about that solution.  With prec="iso", and where these do not
    apply: truncated Flexible CG (Notay 2000) on the pixel-space dual A_dual(phi) y = W d, preconditioned by a capped inner PCG
    solve of the cheap phi = 0 lensed-covariance dual operator A0_dual(Clen) (no lensing transforms in the inner loop; ideal
    for high-SNR T and TEB).

Spectra are (lmax + 1, 3, 3) TEB matrices (estimators.teb_matrix); harmonic vectors are stacked arrays of the used
fields ("T", "EB" or "TEB") in the coefficient layout of the operator (packed coefficients, or n x n Fourier grids).

The filter is made of
  harmonic.py      isotropic maps, inner products and the base class of the preconditioners on the sphere
  cgsolvers.py     conjugate-gradient solvers;  perturbation.py: the flexible GMRES of "dual_fcg"
  coarse.py        two-level and multigrid preconditioners, and those of the pixel-space dual
  ringblocks.py    ring blocks on the sphere, with legendre.py, hodlr.py (factors of the blocks) and holes.py
  ringcombined.py  several ring blocks together, and the choice among them and the tiles of curvedtiles.py for a mask
  maskshape.py     the shape of a mask on the sphere: axes, caps, corners and holes
  flatstrip.py     strips and tiles on the flat sky;  caprings.py, capflat.py: patches around the pole
"""
import hashlib
import time
import weakref

import numpy as np

from ._threads import _blas_single_thread, _get_ring_pool
from .cgsolvers import _axpy, _solve_dual_fcg, _solve_dual_pcg, _solve_harm_pcg, _solve_harm_pcg_energy, _solve_harm_pcg_energy_batch
from .coarse import _DualLowLSqrt, _make_dual_woodbury_delens, _make_dual_woodbury_static, _MultigridPrecond, _TwoLevelPrecond
from .harmonic import FIELDS, PerMode, _apply_D, _CurvedDatOp, _CurvedPrecond, _dot, _extrapolate_noise, _is_curved, _peak_snr, _whitened
from .operators import _cut
from .perturbation import _PhiPerturbation
from .ringcombined import _CongruenceRingPrecond, _make_curved_ring_precond, _woodbury_correction


class _DualTagged(np.ndarray):
    """Harmonic whitened vector u carrying the pixel-space dual solution y (and perturbation FGMRES iterate
    _pert_eta) for zero-overhead warm starts."""

    def __new__(cls, u, dual_y=None, dual_fcg_bnorm=None, dual_b_sig=None, pert_eta=None):
        out = np.asarray(u).view(cls)
        out._dual_y = dual_y
        out._dual_fcg_bnorm = dual_fcg_bnorm
        out._dual_b_sig = dual_b_sig
        out._pert_eta = pert_eta
        return out

    def __array_finalize__(self, obj):
        self._dual_y = getattr(obj, "_dual_y", None)
        self._dual_fcg_bnorm = getattr(obj, "_dual_fcg_bnorm", None)
        self._dual_b_sig = getattr(obj, "_dual_b_sig", None)
        self._pert_eta = getattr(obj, "_pert_eta", None)


def compact_warm_start(u):
    """Copy of a solve() result u for storage as a later warm start, with any pixel-space dual solution y in single
    precision (it is only a starting point, the residual being recomputed; this halves the memory of the
    per-simulation warm starts kept by Monte Carlo mean fields, at the cost of a few extra iterations below ~1e-7)."""
    dy = getattr(u, "_dual_y", None)
    if dy is None:
        return u
    return _DualTagged(np.asarray(u), dual_y=tuple(np.asarray(a, dtype=np.float32) for a in dy),
                       dual_fcg_bnorm=u._dual_fcg_bnorm, dual_b_sig=u._dual_b_sig,
                       pert_eta=getattr(u, "_pert_eta", None))


class WienerFilter:
    """Wiener filter for operator `op` (CurvedLensingOp or FlatLensingOp), unlensed-frame covariance C ((lmax_unl + 1,
    3, 3), may be singular) and either isotropic inverse noise `Ninv` ((lmax_dat + 1, 3, 3), zero outside the cuts) or
    a `noise` model (IsotropicNoise, CurvedPixelNoise or FlatPixelNoise).  The per-mode matrices (and preconditioner,
    when used) are computed once; call solve() for each deflection state.

    Clen: optional lensed covariance ((lmax_dat + 1, 3, 3)) for the diagonal data-space preconditioner (method="data",
    isotropic noise) and pixel-space dual preconditioners (method="data" / "dual_fcg", falling back to C if omitted).
    N_unl: optional noise spectrum ((lmax_unl + 1, 3, 3)) on the unlensed band for the Jacobian-weighted delensing
    preconditioner (method="delens", isotropic noise); extrapolated smoothly from Ninv if omitted.
    prec_epsilon: accuracy of the non-uniform transforms inside the delensing preconditioner (default 1e-2).
    prec: preconditioner mode, "iso" (sky-averaged isotropic harmonic diagonal / single-level dual Woodbury), "twolevel"
    (exact coarse-grid Cholesky on l <= l_c plus isotropic diagonal above, or symmetric two-level dual Woodbury),
    "multigrid" / "ring" (on curved pixel noise: strictly linear SPD per-m ring-block Cholesky with automatic SO(3) axis
    alignment and low-rank hole Woodbury, where "multigrid" changes to "tiles" for masks far from any product of
    axisymmetric cuts; on flat pixel noise: Smith-Zahn-Dore block-LDU V-cycle harmonic multigrid), "tiles" (curved only:
    the multilevel tile preconditioner of curvedtiles.py, for masks of any shape), or "auto" (default: "iso" for
    isotropic noise or a uniform depth on an exact quadrature (Gauss-Legendre, not HEALPix), "twolevel" for masked or
    anisotropic pixel noise; MAPLensing picks "multigrid" on the sphere at high S/N). On flat pixel noise
    method="dual_fcg" uses the strip-block and tile preconditioners of flatstrip.py unless prec="iso". "cap" (with a
    CapLensingOp and method="dual_fcg") is for small patches around the pole of the sphere: the same system on a plane
    (capflat.py) or the matrices between the rings (caprings.py), whichever suits (caprings.cap_preconditioner).
    chol_max: maximum real degrees of freedom in the coarse low-l block of prec="twolevel" (default 400).
    ring_lmax: highest multipole of the curved-sky ring blocks or tiles (default None: all multipoles up to
    lmax_dat where the peak C_l/N_l exceeds 2; set it to bound set-up time and memory at high lmax)."""

    default_method = None   # solver used for method=None; MAPLensing sets it to its cg_method

    def __init__(self, op, C, Ninv=None, fields=None, Clen=None, N_unl=None, prec_epsilon=1e-2, noise=None,
                 prec="auto", chol_max=400, ring_lmax=None, _shared_M=None):
        if noise is None:
            if Ninv is None:
                raise ValueError("need either Ninv or noise")
            fields = "TEB" if fields is None else fields
            if fields not in FIELDS:
                raise ValueError(f"fields must be one of {list(FIELDS)}")
            from .noise import IsotropicNoise
            noise = IsotropicNoise(op, Ninv, fields)
        else:
            if fields is not None and fields != noise.fields:
                raise ValueError(f"fields={fields!r} does not match noise.fields={noise.fields!r}")
            fields = noise.fields
        self.op, self.fields, self.noise = op, fields, noise
        lu = int(op.lmax_unl)
        ld = int(op.lmax_dat)
        if lu < ld:
            raise ValueError(f"lmax_unl = {lu} of the operator is below lmax_dat = {ld}")
        ref = noise.op if noise.is_isotropic else noise
        if hasattr(op, "box") != hasattr(ref, "box"):
            raise ValueError(f"the noise model ({type(noise).__name__}) and the operator ({type(op).__name__}) are for "
                             "different skies")
        for k in ("n", "box", "shift", "lmax_dat"):
            if k == "lmax_dat" or hasattr(ref, "box"):
                a, b = getattr(op, k, None), getattr(ref, k, None)
                if not np.isclose(a, b, rtol=1e-12, atol=0):
                    raise ValueError(f"the noise model has {k} = {b}, and the operator {a}")
        C_arr = np.asarray(C, float)
        if len(C_arr) < lu + 1:
            raise ValueError(f"C ends at l = {len(C_arr) - 1} < lmax_unl = {op.lmax_unl}")
        self._C_arr = C_arr[:lu + 1].copy()
        self._Clen_arr = None
        if Clen is not None:
            if len(Clen) < ld + 1:
                raise ValueError(f"Clen ends at l = {len(Clen) - 1} < lmax_dat = {op.lmax_dat}")
            self._Clen_arr = np.asarray(Clen, float)[:ld + 1].copy()
        self._chol_max = int(chol_max)
        self._requested_prec = prec
        self._ring_lmax = None if ring_lmax is None else (
            int(ring_lmax) if isinstance(ring_lmax, (int, np.integer)) else ring_lmax
        )
        self.C = PerMode(op, C_arr, "unl", fields)
        self.S = self.C.sqrt()
        # Safe GRAD_ONLY fast path when unlensed B is identically decoupled/zero
        self._zero_B = ("E" in fields) and not (np.any(C_arr[:lu + 1, :, 2]) or np.any(C_arr[:lu + 1, 2, :]))
        Ninv_mean = noise.mean_Ninv_spec("full")
        self.M_iso = self.S.one_plus_inv(PerMode(op, Ninv_mean, "unl", fields))
        self._M_iso_len, self._N_unl_arg = None, N_unl
        if prec not in ("auto", "iso", "twolevel", "multigrid", "ring", "tiles", "cap"):
            raise ValueError("prec must be 'auto', 'iso', 'twolevel', 'multigrid', 'ring', 'tiles' or 'cap'")
        if prec == "cap" and (noise.is_isotropic or not hasattr(op, "_cap")):
            raise ValueError("prec='cap' is for pixel noise in a patch around the pole (CapLensingOp)")
        curved = _is_curved(op)
        if prec in ("ring", "tiles") and not curved:
            raise ValueError(f"prec='{prec}' is for the curved sky; the flat-sky solver chooses its strip blocks and tiles "
                             "automatically")
        self._ring_kind = prec if prec in ("ring", "tiles") else "auto"
        masked = not (noise.is_isotropic or getattr(noise, "is_uniform", False))
        if prec == "cap":
            self.prec_mode, self.M = "cap", self.M_iso           # (the preconditioner for "dual_fcg" is made when first used)
        elif masked and prec in ("multigrid", "ring", "tiles"):
            self.prec_mode = prec
            if _shared_M is not None:
                self.M = _shared_M
            elif curved:
                self.M = self._make_ring_precond(op, C_arr, self.M_iso)
            else:
                self.M = _MultigridPrecond(op, noise, C_arr, fields, self.M_iso, chol_max=chol_max)
        elif prec != "iso" and (masked or (prec != "auto" and not noise.is_isotropic)):
            self.prec_mode, self.M = "twolevel", _TwoLevelPrecond(op, noise, C_arr, fields, self.M_iso, chol_max=chol_max)
        else:
            self.prec_mode, self.M = "iso", self.M_iso
        # For the mean inverse noise, isotropic (exact for isotropic noise, otherwise an approximation)
        self.Ninv = PerMode(op, Ninv_mean, "dat", fields)
        self.N = self.Ninv.pinv()
        keep = (np.abs(np.einsum("kii->ki", self.Ninv.table)) > 0).astype(float)
        self._mask = keep.T[:, self.Ninv.idx]
        # Match self.C on dat modes (on flat sky, self.C interpolates across lmax_dat < t < lmax_dat + 0.5)
        if curved:
            Cd_tab = self.C.table[:ld + 1]
        else:
            Cd_tab = self.C.table * op.band_dat.ravel()[:, None, None]
        eye = np.eye(self.Ninv.nf)
        Ft = np.einsum("kij,kjl->kil", self.Ninv.table,
                       np.linalg.inv(eye + np.einsum("kij,kjl->kil", Cd_tab, self.Ninv.table)))
        self.F0 = self.Ninv._new(Ft)
        self.prec_epsilon = max(float(prec_epsilon), float(op.epsilon))
        self.Q_unl = None
        self.P = None
        self._dual_cache = None
        self._ring_unl_cache = self._ring_len_cache = self._cap_plane_unl_cache = None
        self._flat_strip_cache = {}
        self._phi0_pert_cache = {}
        self._warm_id = object()                         # a cached norm depends on this filter's preconditioner
        if noise.is_isotropic:
            if N_unl is None:
                N_unl = _extrapolate_noise(Ninv_mean, lu, fields)
            else:
                N_unl = np.asarray(N_unl, float)
                if len(N_unl) < lu + 1:
                    raise ValueError(f"N_unl ends at l = {len(N_unl) - 1} < lmax_unl = {op.lmax_unl}")
                N_unl = N_unl[:lu + 1]
            C_plus_N = C_arr[:lu + 1] + N_unl
            # Project out the usual low-l cut only where it is actually imposed. In particular the
            # monopole and dipole of T can have data even when their signal power is zero.
            C_plus_N[:2][~np.any(Ninv_mean[:2], axis=(1, 2))] = 0.0
            self.Q_unl = PerMode(op, C_plus_N, "unl", fields).pinv()
            if Clen is not None:
                Cl = PerMode(op, Clen, "dat", fields).table * keep[:, :, None] * keep[:, None, :]
                self.P = self.N._new(Cl + self.N.table).pinv()

    def __getstate__(self):
        """Pickle the model and rebuild numerical preconditioners and solve caches on load."""
        return dict(op=self.op, C=self._C_arr, fields=self.fields, Clen=self._Clen_arr, default_method=self.default_method,
                    N_unl=self._N_unl_arg, prec_epsilon=self.prec_epsilon, noise=self.noise,
                    prec=self._requested_prec, chol_max=self._chol_max, ring_lmax=self._ring_lmax)

    def __setstate__(self, state):
        self.default_method = state.pop("default_method", None)
        self.__init__(**state)

    def _get_M_iso_len(self):
        """Isotropic preconditioner of "whitened" at a lensed phi: as M_iso, with the inverse noise of each field
        continued from its last multipole to lmax_unl, since lensing couples those modes to the data (at phi = 0 they
        have none, and M_iso is exact)."""
        if self._M_iso_len is None:
            lu, fields = int(self.op.lmax_unl), self.fields
            Ninv = self.noise.mean_Ninv_spec("full")
            N = _extrapolate_noise(Ninv, lu, fields)
            if self._N_unl_arg is not None:
                N = np.where(np.asarray(self._N_unl_arg, float)[:lu + 1] > 0, np.asarray(self._N_unl_arg, float)[:lu + 1], N)
            out = np.zeros((lu + 1, 3, 3))
            out[:len(Ninv)] = Ninv
            for i in FIELDS[fields]:
                nz = np.flatnonzero(Ninv[:, i, i] > 0)
                if len(nz):
                    out[nz[-1] + 1:, i, i] = 1.0 / N[nz[-1] + 1:, i, i]
            self._M_iso_len = self.S.one_plus_inv(PerMode(self.op, out, "unl", fields))
        return self._M_iso_len

    def _make_ring_precond(self, op, C, M_iso=None):
        return _make_curved_ring_precond(op, self.noise, C, self.fields, M_iso, l_mb_max=self._ring_lmax, kind=self._ring_kind)

    @property
    def _C_len_dat(self):
        """The lensed covariance to lmax_dat, or the unlensed one without Clen"""
        return self._C_arr[:int(self.op.lmax_dat) + 1] if self._Clen_arr is None else self._Clen_arr

    def _ensure_dual_cache(self):
        """Lazily construct pixel-space dual preconditioner components (only when a dual method is invoked)."""
        if self._dual_cache is None:
            op, noise, fields = self.op, self.noise, self.fields
            # Low-l Woodbury helps wherever there is a strong low-l SNR peak (curved skies, or flat T/TEB);
            # on flat pure EB (blue C_EE, no l <= 20 reionization bump), splitting at lc ~ 300 hurts conditioning.
            use_low = self.prec_mode in ("twolevel", "multigrid", "ring", "tiles") and (_is_curved(op) or "T" in fields)

            def make(C):
                M_low = _DualLowLSqrt(op, noise, C, fields, chol_max=self._chol_max) if use_low else None
                return M_low, _make_dual_woodbury_static(op, noise, C, fields, M_low=M_low)

            M_low_len, M_static_len = make(self._C_len_dat)
            M_low_unl, M_static_unl = ((M_low_len, M_static_len) if self._Clen_arr is None else
                                       make(self._C_arr[:int(op.lmax_dat) + 1]))
            C_len = PerMode(op, self._C_len_dat, "dat", fields)

            def A0_dual_len(y):
                s = noise.signal_to_data(C_len(noise.adj_beam(noise.apply_ninv_sqrt_pix(y))))
                return _axpy(y, 1.0, noise.apply_ninv_sqrt_pix(s))

            self._dual_cache = dict(M_low_len=M_low_len, M_low_unl=M_low_unl, M_static_len=M_static_len,
                                    M_static_unl=M_static_unl, A0_dual_len=A0_dual_len)
        return self._dual_cache

    def _get_cap_prec(self):
        """The preconditioner of a patch around the pole for phi = 0 (see caprings.cap_preconditioner)"""
        if self._ring_unl_cache is None:
            from .caprings import cap_preconditioner
            self._ring_unl_cache = cap_preconditioner(self.noise, self._C_len_dat, self.fields, force=True)
        return self._ring_unl_cache

    def _get_cap_plane_unl(self, base):
        """Cached unlensed CapFlatPrecond for phi = 0 solves when C_unl^BB = 0 (reused over MC mean-field sims)."""
        cache = self._cap_plane_unl_cache
        if cache is None or cache[0] is not base:
            from .capflat import CapFlatPrecond
            C = self._C_arr[:int(self.op.lmax_dat) + 1]
            cache = self._cap_plane_unl_cache = (base, CapFlatPrecond(base.noise, None, C, self.fields))
        return cache[1]

    def _get_ring_unl(self):
        if self.prec_mode == "cap":
            return self._get_cap_prec()
        if isinstance(self.M, _CurvedPrecond):
            return self.M
        if self._ring_unl_cache is None:
            self._ring_unl_cache = self._make_ring_precond(self.op, self._C_arr, self.M_iso)
        return self._ring_unl_cache

    def _get_flat_strip(self, which):
        """(S, M) on the flat data band for the whitened phi = 0 operator I + S B^T P^T N^-1 P B S: S the square
        root of the unlensed (which="unl": self.C restricted to the data band, the covariance of D(0) C D(0)^T) or
        lensed ("len") covariance, M the preconditioner of flatstrip.py (strip blocks, tiles or both), or the
        isotropic one when neither is needed.  The noise model refers (weakly) to M, so that existing filters with the
        same covariance (the quadratic-estimator and MAP filters of MAPLensing) share it; its weights must not be
        changed after the first use."""
        cache = self._flat_strip_cache
        if which not in cache:
            from .flatstrip import make_flat_strip_precond
            op, noise, fields = self.op, self.noise, self.fields
            if which == "unl" or self._Clen_arr is None:
                S = self.S._new(self.S.table * op.band_dat.ravel()[:, None, None])
            else:
                S = PerMode(op, self._Clen_arr, "dat", fields).sqrt()
            shared = noise.__dict__.setdefault("_flat_strip_shared", [])
            shared[:] = [x for x in shared if x[2]() is not None]
            M = next((m() for nt, tab, m in shared if nt == noise.nthreads and tab.shape == S.table.shape
                      and np.allclose(tab, S.table, rtol=1e-10, atol=1e-14 * np.max(np.abs(tab)))), None)
            if M is None:
                M = make_flat_strip_precond(op, noise, S, fields)
                if M is None:
                    M = S.one_plus_inv(PerMode(op, noise.mean_Ninv_spec("full"), "dat", fields))
                shared.append((noise.nthreads, S.table, weakref.ref(M)))
            cache[which] = (S, M)
        return cache[which]

    def _get_ring_len(self):
        """Lazily build (op_dat, M_ring_len, S_len, tol_in, snr_max) for CG-Woodbury dual_fcg (curved: sharing the
        unlensed ring-block factorization through a per-ell congruence where possible; flat: strip blocks)."""
        if self._ring_len_cache is None:
            op, noise, fields = self.op, self.noise, self.fields
            curved = _is_curved(op)
            op_d = _CurvedDatOp(op) if curved else op
            if self.prec_mode == "cap":
                self._ring_len_cache = (op_d, self._get_cap_prec(), None, 1e-3, 1.0)
                return self._ring_len_cache
            C_len = self._C_len_dat
            Ninv_peak = noise.max_Ninv_spec(int(op.lmax_dat))
            snr_max = max(1.0, _peak_snr(C_len, Ninv_peak, FIELDS[fields]))
            if curved:
                S = PerMode(op_d, C_len, "dat", fields).sqrt()
                M = self._make_ring_len(op_d, Ninv_peak)
            else:
                S, M = self._get_flat_strip("len")
            # Choose inner PCG tolerance so inner Woodbury error e^T A0 e <= 1e-6 * r^T (I + K K^T)^{-1} r
            self._ring_len_cache = (op_d, M, S, float(np.clip(1e-3 / np.sqrt(snr_max), 1e-11, 1e-3)), snr_max)
        return self._ring_len_cache

    def _make_ring_len(self, op_d, Ninv_peak):
        ld, C_len = int(op_d.lmax_dat), self._C_len_dat
        M_unl = self._get_ring_unl()
        if M_unl.is_disjoint or (self._Clen_arr is None and int(self.op.lmax_unl) == ld):
            return M_unl
        C_unl = self._C_arr[:ld + 1]
        # a preconditioner without unlensed B modes cannot be shared if the S/N of the lensed ones is too high
        snr_B = 0.0 if np.any(C_unl[:, 2, 2] > 0) or "E" not in self.fields else _peak_snr(C_len, Ninv_peak, (2,))
        if snr_B <= 30.0 and not isinstance(M_unl, _CongruenceRingPrecond):
            # reuse the unlensed ring-block factorization through the per-ell congruence (no extra memory or set-up)
            return _CongruenceRingPrecond(M_unl, op_d, self.noise, C_unl, C_len, self.fields)
        return self._make_ring_precond(op_d, C_len)

    @staticmethod
    def _phi0_data_key(d):
        """Content hash for the phi = 0 perturbation solution and the flexible CG stopping norm."""
        hsh = hashlib.blake2b(digest_size=16)
        for xi in d:
            hsh.update(np.ascontiguousarray(xi).view(np.uint8))
        return tuple(np.asarray(x).dtype.str for x in d), hsh.digest()

    def _store_phi0(self, key, start):
        """Put start = (u, Xbar) at phi = 0 last in the LRU cache, of at most 32 maps and about 1 GB of harmonic vectors"""
        cache = self._phi0_pert_cache
        cache.pop(key, None)
        n_keep = int(max(1, min(32, 1e9 // max(sum(x.nbytes for x in start), 1))))
        while len(cache) >= n_keep:
            cache.pop(next(iter(cache)))
        cache[key] = start

    def _cache_phi0_pert(self, d, u0_len, xbar0):
        """Store a converged phi = 0 lensed-covariance solution (u0_len, xbar0) in the bounded LRU cache
        (e.g. from MAPLensing.qe_start so the first lensed solve avoids recomputing phi = 0)."""
        if _is_curved(self.op):
            ld = int(self.op.lmax_dat)
            start = tuple(np.array(_cut(np.asarray(x), ld)) for x in (u0_len, xbar0))
        else:
            start = np.asarray(u0_len) * self.op.band_dat, np.array(xbar0)
        self._store_phi0(self._phi0_data_key(d), start)

    def stack(self, t=None, e=None, b=None):
        """Stacked harmonic vector of the used fields from (T, E, B) (unused ones may be None)."""
        return np.stack([np.asarray((t, e, b)[i], complex) for i in FIELDS[self.fields]])

    def unstack(self, x):
        out = [None, None, None]
        for k, i in enumerate(FIELDS[self.fields]):
            out[i] = x[k]
        return tuple(out)

    def _to_unl(self, x):
        """Coefficients x on the data band, padded with zeros to the unlensed one"""
        return _cut(np.asarray(x), int(self.op.lmax_unl)) if _is_curved(self.op) else x

    def _phi0_system(self, method="dual_fcg"):
        """(operator for the inner product, S, M, M for a batch of vectors) of the whitened system at phi = 0 on l <= lmax_dat
        alone: above, D(0) = 1 gives u = 0, so that the solution is only padded with zeros (_to_unl)."""
        op = self.op
        if not _is_curved(op):               # data and unlensed coefficients share the grid; S is zero outside the data band
            S, M = self._get_flat_strip("unl")
            return op, S, M, getattr(M, "apply_dat_batch", None) or (lambda R: np.stack([M(r) for r in R]))
        ring = self._get_ring_unl() if method == "dual_fcg" else self.M
        op_d, S, M_iso, ld = _CurvedDatOp(op), self.S, self.M_iso, int(op.lmax_dat)
        if int(op.lmax_unl) > ld:
            S = PerMode(op_d, self._C_arr[:ld + 1], "dat", self.fields).sqrt()
            M_iso = S.one_plus_inv(PerMode(op_d, self.noise.mean_Ninv_spec("full"), "dat", self.fields))
        return op_d, S, lambda r: ring.apply_dat(r, M_iso_dat=M_iso), lambda R: ring.apply_dat_batch(R, M_iso_dat=M_iso)

    def can_batch_zero(self, method=None):
        """Return True if phi = 0 solves can use the batched/parallel path."""
        method = self.default_method if method is None else method
        if self.noise.is_isotropic or getattr(self.noise, "is_uniform", False):
            return False
        if not _is_curved(self.op):
            # flat: batched strip-block (or isotropic) harmonic PCG, as solve() uses for "dual_fcg"
            return method == "dual_fcg" and self.prec_mode != "iso"
        if method == "dual_fcg":
            if self.prec_mode in ("iso", "cap"):
                return self.prec_mode == "cap" and int(self.noise.nthreads) > 1
            return not self._get_ring_unl().is_disjoint
        return method in (None, "whitened") and isinstance(self.M, _CurvedPrecond) and not self.M.is_disjoint

    def _solve_zero_batch_cap(self, rhs_list, is_harm_signal, tol, maxiter, t0):
        """Solve K independent phi = 0 cap dual systems in parallel across self.noise.nthreads (1 thread per worker,
        each with its own NUFFT plans for thread safety)."""
        from .capflat import CapFlatPrecond
        from .caprings import CapDual
        noise, sel = self.noise.observed_rings()
        noise._ensure_sqrt_cache()
        base = self._get_cap_prec()
        base_zero = self._get_cap_plane_unl(base) if (isinstance(base, CapFlatPrecond) and self._zero_B) else base
        K = len(rhs_list)
        nt = min(max(1, int(self.noise.nthreads)), K)
        caps = [CapDual(self, base_zero.clone_for_worker(1), None, nthreads=1) for _ in range(nt)]

        def solve(cap, x):
            d = noise.signal_to_data(x, nthreads=1) if is_harm_signal else x if sel is None else tuple(a[sel] for a in x)
            b = noise.apply_ninv_sqrt_pix(d)
            out = _solve_dual_fcg(cap.A, cap.M, b, noise, tol=tol, maxiter=maxiter, m_trunc=8)
            if not out[3][-1] <= tol and out[2] < maxiter:       # (breakdown: continue with the other one, as solve() does)
                out = _continued(out, _solve_dual_fcg(cap.A, base.clone_for_worker(1).apply_dual_bj, b, noise, y0=out[0], tol=tol,
                                                      maxiter=maxiter - out[2], m_trunc=6))
            return self._dual_result(noise, None, None, out, tol, t0, K, nthreads=1)

        with _blas_single_thread():
            parts = list(_get_ring_pool(nt).map(lambda i: [solve(caps[i], x) for x in rhs_list[i::nt]], range(nt)))
        results = [None] * K
        for i, part in enumerate(parts):
            results[i::nt] = part
        return results

    def solve_zero_batch(self, rhs_list, is_harm_signal=False, tol=1e-6, maxiter=200, method=None, batch_size=8):
        """Solve a list of K phi = 0 Wiener-filter problems simultaneously on l <= lmax_dat using batched
        ring-block applies and parallel per-RHS SHTs across self.noise.nthreads.

        rhs_list: if is_harm_signal=True, list of harmonic dat-space signal arrays Dx (for signal-only
          mean-field simulations d_sim = P B Dx, avoiding pixel-map allocation and full-sky synthesis);
          otherwise, list of pixel data tuples d.
        Returns list of (xwf, xbar, u, info) tuples matching solve(None, d, ...), which is used where there is no batched
        solution (can_batch_zero)."""
        noise = self.noise
        t0 = time.time()
        K = len(rhs_list)
        if K == 0:
            return []
        method = self.default_method if method is None else method
        if not is_harm_signal and not noise.is_isotropic:
            for d in rhs_list:
                self._check_pixel_data(d)
        if self.prec_mode == "cap" and method == "dual_fcg":
            return self._solve_zero_batch_cap(rhs_list, is_harm_signal, tol, maxiter, t0)
        if not self.can_batch_zero(method):
            return [self.solve(None, noise.signal_to_data(x) if is_harm_signal else x, tol=tol, maxiter=maxiter, method=method)
                    for x in rhs_list]
        nt = max(1, int(noise.nthreads))
        op_d, S, _, M = self._phi0_system(method)

        def each(fn, *items):
            """fn(*item, nthreads=) for each item, in parallel"""
            if nt > 1 and len(items[0]) > 1:
                return list(_get_ring_pool(nt).map(lambda *x: fn(*x, nthreads=1), *items))
            return [fn(*x, nthreads=nt) for x in zip(*items)]

        def A(U):
            return np.stack([u + S(x) for u, x in zip(U, each(noise.apply_Ninv, [S(u) for u in U]))])

        results = []
        bs = max(1, int(batch_size))
        with _blas_single_thread():
            for start in range(0, K, bs):
                chunk = rhs_list[start:start + bs]
                b = np.stack([S(x) for x in each(noise.apply_Ninv if is_harm_signal else noise.data_to_harm, chunk)])
                U, iters, res = _solve_harm_pcg_energy_batch(op_d, A, M, b, tol=tol,
                                                             maxiter=_maxiter_phi0(maxiter) if method == "dual_fcg" else maxiter)
                X = [S(u) for u in U]
                if is_harm_signal:
                    pairs = [(x, None) for x in each(noise.apply_Ninv, [dx - x for dx, x in zip(chunk, X)])]
                else:
                    pairs = each(noise.residual_xbar, chunk, X)
                for u, x, (xbar, r_ninv_r), n, e in zip(U, X, pairs, iters, res):
                    results.append((self._to_unl(x), xbar, self._to_unl(u), _info(n, e, tol, t0, r_ninv_r, K)))
        return results

    def solve_zero(self, d):
        """Exact analytic solution (xwf, xbar) at phi = 0 (D(0) = I) for isotropic noise, with zero CG iterations."""
        if not self.noise.is_isotropic:
            raise ValueError("analytic solve_zero is only exact for isotropic noise; use solve(None, d) for pixel noise")
        xbar = self.F0(d)
        return self.C(self._to_unl(xbar)), xbar

    def _solve_phi0(self, d, u0, tol, maxiter, t0):
        """Solution at phi = 0 with the harmonic system, and the pixel-space dual y that goes with it"""
        op, noise = self.op, self.noise
        op_d, S, M, _ = self._phi0_system()
        if _is_curved(op) and len(d[0]) > 1e7:
            noise.release_sqrt_cache()                                # large maps not needed in the harmonic solve
        b = S(noise.data_to_harm(d))
        if u0 is not None:
            u0 = np.asarray(u0, complex)
            if _is_curved(op):
                u0 = _cut(u0, int(op.lmax_dat)) if u0.shape[0] == b.shape[0] else None
            else:
                u0 = u0 * op.band_dat if u0.shape == b.shape else None
        u, it, res = _solve_harm_pcg_energy(op_d, _whitened(noise, S), M, b, u0=u0, tol=tol, maxiter=_maxiter_phi0(maxiter))
        x = S(u)
        r = noise.signal_to_data(x)
        for di, ri in zip(d, r):                                      # in place: these are large at high resolution
            np.subtract(di, ri, out=ri)
        y = noise.apply_ninv_sqrt_pix(r)
        del r, ri
        xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
        return (self._to_unl(x), xbar, _DualTagged(self._to_unl(u), dual_y=y),
                _info(it, res, tol, t0, noise.pix_dot(y, y)))

    def _dual_result(self, noise, st, b_sig, solution, tol, t0, K=1, **kw):
        """The results of solve() from those of a dual solver"""
        y, r, it, res, bnorm = solution
        xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y), **kw)
        u = self.S(_apply_D(self.op, st, xbar, self.fields, adjoint=True, grad_only_P=self._zero_B))
        # Exact dual variational identity: J_data = b.y - 0.5 y.A_dual y = 0.5*(|y|^2 + 2 y.r + |u|^2)
        # = 0.5*d^T Cov^-1 d - 0.5*e_y^T A_dual e_y (error O(tol^2 J), avoiding the +0.5*|r|^2 = O(SNR_max tol^2 J)
        # blowup of |y + r|^2 at high C/N!)
        r_ninv_r = noise.pix_dot(y, _axpy(y, 2.0, r))
        return (self.S(u), xbar, _DualTagged(u, dual_y=y, dual_fcg_bnorm=bnorm if b_sig else None, dual_b_sig=b_sig),
                _info(it, res, tol, t0, r_ninv_r, K))

    def _dual_start(self, st, d, b, b_sig, u0, noise):
        """(y0, |b|_M if known) of a dual solver from the solution u0 of another solve"""
        if u0 is None:
            return None, None
        y = getattr(u0, "_dual_y", None)
        if y is not None and [len(x) for x in y] == [len(x) for x in b]:      # (prec="cap" leaves out unobserved rings)
            return (tuple(np.asarray(a, dtype=np.float64) for a in y),
                    getattr(u0, "_dual_fcg_bnorm", None) if b_sig and getattr(u0, "_dual_b_sig", None) == b_sig else None)
        # Convert a whitened harmonic u0 to the corresponding pixel residual y0 = W (d - P B D S u0)
        x = _apply_D(self.op, st, self.S(np.asarray(u0, complex)), self.fields, grad_only_P=self._zero_B)
        return noise.apply_ninv_sqrt_pix(_axpy(d, -1.0, noise.signal_to_data(x))), None

    def _woodbury_precond(self, is_zero):
        """Positive, generally nonlinear preconditioner M(r) = r - K * PCG(A0_wh(Clen), M_ring, K^T r)."""
        op_d, M, S, tol_in, _ = self._get_ring_len()
        if not getattr(M, "is_disjoint", False):
            return lambda r: _axpy(r, -1.0, _woodbury_correction(op_d, self.noise, S, M, r, tol_in, self._maxiter_in()))
        # Disjoint axisymmetric caps: Dual Block-Jacobi CG-Woodbury (exact at phi=0 and lensed phi!=0)
        C_unl, congruence = self._C_arr[:int(self.op.lmax_dat) + 1], None
        if is_zero:
            S = PerMode(op_d, C_unl, "dat", self.fields).sqrt()
        elif self._Clen_arr is not None:
            congruence = {id(p): _CongruenceRingPrecond(p, op_d, self.noise, C_unl, self._Clen_arr, self.fields)
                          for _, _, p in M.patches}
        return lambda r: M.apply_dual_bj(r, S, tol_in, maxiter_in=250,
                                         cong_fn=congruence and (lambda p: congruence[id(p)]))

    def _maxiter_in(self):
        """Limit of the iterations of the inner solutions at phi = 0"""
        _, M, _, _, snr_max = self._get_ring_len()
        return 250 if getattr(M, "is_multi_axis", False) else 120 if snr_max > 1e9 else 60

    def _solve_pixel_dual(self, st, d, u0, tol, maxiter, method, t0):
        """Solve the pixel-space dual system (I + W P B D C D^T B^T P^T W) y = W d."""
        op, fields, noise, go = self.op, self.fields, self.noise, self._zero_B
        is_zero = st is None or bool(st.get("is_zero", False))
        st = None if is_zero else st
        curved = _is_curved(op)
        cap = None
        if self.prec_mode == "cap" and method == "dual_fcg":
            from .caprings import CapDual
            noise, sel = noise.observed_rings()
            d = d if sel is None else tuple(x[sel] for x in d)
            cap = CapDual(self, self._get_cap_prec(), st)
        # with ring, strip or tile preconditioners: at phi = 0 the harmonic system, but the dual for disjoint patches
        blocks = method == "dual_fcg" and not getattr(noise, "is_uniform", False) and self.prec_mode != "iso"
        harmonic = is_zero and blocks and not (curved and self._get_ring_unl().is_disjoint)  # (set up before the large maps)
        if harmonic:
            return self._solve_phi0(d, u0, tol, maxiter, t0)
        b = noise.apply_ninv_sqrt_pix(d)
        # Only reuse |b|_M for the same data and filter. Disjoint patches can use different spectra at zero and nonzero
        # phi. The cap preconditioner depends on the deflection, but this norm hardly does (below 0.1%).
        b_sig = None
        if method == "dual_fcg":
            b_sig = self._warm_id, is_zero, self._phi0_data_key(d)

        def A(y):
            if cap is not None:
                return cap.A(y)
            h = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
            x = _apply_D(op, st, self.C(_apply_D(op, st, h, fields, adjoint=True, grad_only_P=go)), fields, grad_only_P=go)
            return _axpy(y, 1.0, noise.apply_ninv_sqrt_pix(noise.signal_to_data(x)))

        def pcg(M, y0, n):
            return _solve_dual_pcg(A, M, b, noise, y0=y0, tol=tol, maxiter=n) + (None,)

        def fcg(M, y0, n, m_trunc=6, bnorm=None):
            return _solve_dual_fcg(A, M, b, noise, y0=y0, tol=tol, maxiter=n, m_trunc=m_trunc, bnorm_cached=bnorm)

        def M_static(r):
            """Approximate inverse at phi = 0 by PCG with the static Woodbury preconditioner."""
            dc = self._ensure_dual_cache()
            return _solve_dual_pcg(dc["A0_dual_len"], dc["M_static_len"], r, noise, tol=0.1, maxiter=15)[0]

        y0, bnorm = self._dual_start(st, d, b, b_sig, u0, noise)
        if is_zero and not blocks:
            # At phi = 0, A == A0_dual(C) has no lensing transforms: use single-level PCG.  For dual_fcg, each outer lensed
            # step does up to 15 cheap inner PCG steps: allow as many at phi = 0; on the flat sky these iterations are FFTs
            # alone (20 times cheaper than lensed ones), for every method
            n = max(maxiter, min(1500, 15 * maxiter)) if (method == "dual_fcg" or not curved) else maxiter
            out = pcg(self._ensure_dual_cache()["M_static_unl"], y0, n)
        elif method in ("data", "delens"):
            dc = self._ensure_dual_cache()
            if method == "data":
                out = pcg(dc["M_static_len"], y0, maxiter)
            else:
                out = pcg(_make_dual_woodbury_delens(op, noise, self._C_arr, st, fields, M_low=dc["M_low_unl"],
                                                     prec_epsilon=self.prec_epsilon, grad_only_P=go), y0, maxiter)
                if not out[3][-1] <= tol and out[2] < maxiter:
                    # Numerical breakdown, e.g. from cancellation at extreme C/N: try the static preconditioner
                    out = _continued(out, pcg(dc["M_static_len"], out[0], maxiter - out[2]))
            if not is_zero and not out[3][-1] <= tol:
                # The static and delensing preconditioners can stall at a lensed phi (sharp masks at high S/N) where the
                # flexible CG with inner unlensed solves converges: continue with it from the current iterate
                out = _continued(out, fcg(M_static, out[0], maxiter))
        elif not blocks:
            out = fcg(M_static, y0, maxiter, bnorm=bnorm)
        else:
            if cap is None and not getattr(self._get_ring_len()[1], "is_disjoint", False) and any(np.any(x) for x in b):
                pert = _PhiPerturbation(self, st, self._maxiter_in())
                eta = getattr(u0, "_pert_eta", None) if b_sig and getattr(u0, "_dual_b_sig", None) == b_sig else None
                p = pert.solve(d, eta, tol, maxiter, key=b_sig[2]) if pert.applies() else None
                if p is not None:
                    it, res = p["iters"], p["residuals"]
                    if res[-1] <= tol or it >= maxiter:
                        return (p["xwf"], p["xbar"], _DualTagged(p["u"], dual_y=p["y"], dual_b_sig=b_sig, pert_eta=p["eta"]),
                                _info(it, res, tol, t0, p["r_ninv_r"]))
                    # |b| in the norm of this static fallback preconditioner is not cached: a later warm start
                    # with the CG-Woodbury preconditioner must not reuse it for its stopping test
                    out = _continued((p["y"], None, it, res, None), fcg(M_static, p["y"], maxiter - it))
                    return self._dual_result(noise, st, b_sig, out, tol, t0)
            out = fcg(self._woodbury_precond(is_zero) if cap is None else cap.M, y0, maxiter, m_trunc=8, bnorm=bnorm)
            if not out[3][-1] <= tol and out[2] < maxiter:
                # Breakdown or stagnation of the CG-Woodbury FCG: continue from the current iterate with the static
                # preconditioner (or, for a patch at the pole, without the delensing part)
                # (the cached |b|_M stays that of the primary preconditioner, which warm starts reuse)
                M = M_static if cap is None else self._get_cap_prec().apply_dual_bj
                out = _continued(out, fcg(M, out[0], maxiter - out[2]))
        return self._dual_result(noise, st, b_sig, out, tol, t0)

    def _check_pixel_data(self, d):
        nf = len(FIELDS[self.fields])
        shape = (self.noise.n,) * 2 if hasattr(self.noise, "box") else (self.noise.npix,)
        if len(d) != nf or any(np.shape(x) != shape for x in d):
            names = {"T": "T", "EB": "Q, U", "TEB": "T, Q, U"}[self.fields]
            raise ValueError(f"the data of fields={self.fields!r} are a tuple of {nf} maps ({names}) of shape {shape}")

    def solve(self, st, d, u0=None, tol=1e-6, maxiter=100, method=None):
        """X_WF (unl space), Xbar (dat space), u and info for data d at deflection state st (pass st=None for
        phi = 0, skipping the lensing transforms).

        method: "whitened", "data", "delens", or (pixel noise) "dual_fcg". None uses default_method if set
        (as by MAPLensing), otherwise "data" for nonsingular isotropic noise with Clen and "whitened" elsewhere.
        u0: starting guess (u of a previous solution with a compatible method).

        tol: relative residual, not a bound on the error in Xbar. Harmonic CG uses |M r| / |M b|. For pixel noise
        with T or curved blocks/tiles, extended whitened preconditioners and harmonic "dual_fcg" solves it also
        tests sqrt(<r, M r> / <b, M b>) and 0.2 |r| / |u| (with a roundoff allowance). Pixel dual CG tests the
        square root alone. Perturbation solves test the harmonic residual relative to the phi = 0 solution.
        For pixel noise info["r_ninv_r"] is the data term for noise.data_quad, including the dual residual
        correction for an inexact dual solve. See docs/wiener_filter.md for iteration limits and fallbacks."""
        op, fields, noise = self.op, self.fields, self.noise
        t0 = time.time()
        if not noise.is_isotropic:
            self._check_pixel_data(d)
        method = self.default_method if method is None else method
        if method is None:
            method = "data" if (noise.is_isotropic and self.P is not None and not noise.singular) else "whitened"
        if not noise.is_isotropic and method in ("data", "delens", "dual_fcg"):
            return self._solve_pixel_dual(st, d, u0, tol, maxiter, method, t0)
        if method == "dual_fcg":
            raise ValueError("method='dual_fcg' is only for pixel noise; isotropic noise uses 'whitened', 'data' or 'delens'")
        if method not in ("data", "delens", "whitened"):
            raise ValueError("method must be 'data', 'delens', 'whitened' or 'dual_fcg'")
        if method != "whitened" and noise.singular:
            raise ValueError(f"method={method!r} needs the inverse of Ninv, which is singular between the fields: use 'whitened'")
        r_ninv_r = None
        if method == "whitened":
            u, it, res, r = self._solve_whitened(st, d, u0, tol, maxiter)
            xwf = self.S(u)
            xbar, r_ninv_r = noise.residual_xbar(d, _apply_D(op, st, xwf, fields, grad_only_P=self._zero_B))
        else:
            u, it, res, r = self._solve_isotropic_dual(st, d, u0, tol, maxiter, method)
            xbar = u
            xwf = self.C(_apply_D(op, st, xbar, fields, adjoint=True, grad_only_P=self._zero_B))
        info = _info(it, res, tol, t0, r_ninv_r)
        if noise.is_isotropic:
            # 1/2 d.xbar is first order in the CG error; with this term it is the variational value of the quadratic
            # form (b.u - u.A u / 2 at the iterate), second order in the error: a warm start that already meets tol
            # would otherwise leave J unchanged along a line search
            info["j_corr"] = (-0.5 if method == "whitened" else 0.5) * _dot(op, u, r)
        return xwf, xbar, u, info

    def _solve_isotropic_dual(self, st, d, u0, tol, maxiter, method):
        """Cov Xbar = d for isotropic noise: Xbar, iterations, residuals and the last residual vector"""
        op, fields, mask = self.op, self.fields, self._mask
        if method == "data":
            if self.P is None:
                raise ValueError("method='data' needs Clen")
            M = self.P
        else:
            kw = dict(weight=None if st is None or st.get("is_zero", False) else op.jacobian(st),
                      epsilon=self.prec_epsilon, single_prec=getattr(op, "single_prec_ok", False) and tol >= 1e-6)

            def M(r):
                y = _apply_D(op, st, r * mask, fields, adjoint=True, **kw)
                return _apply_D(op, st, self.Q_unl(y), fields, **kw) * mask

        go = self._zero_B

        def A(x):
            return _apply_D(op, st, self.C(_apply_D(op, st, x, fields, adjoint=True, grad_only_P=go)),
                            fields, grad_only_P=go) * mask + self.N(x)

        return _solve_harm_pcg(op, A, M, d * mask, None if u0 is None else np.asarray(u0, complex) * mask, tol, maxiter)

    def _solve_whitened(self, st, d, u0, tol, maxiter):
        """The whitened system: u, iterations, residuals and the last residual vector"""
        op, fields, noise, S, M, go = self.op, self.fields, self.noise, self.S, self.M, self._zero_B
        flat_hi = isinstance(M, (_TwoLevelPrecond, _MultigridPrecond)) and not _is_curved(op)
        extended = (M is self.M_iso or flat_hi) and int(op.lmax_unl) > int(op.lmax_dat) and not (
            st is None or bool(st.get("is_zero", False)))
        if extended:
            M = M.with_M_iso(self._get_M_iso_len()) if flat_hi else self._get_M_iso_len()

        def A(u):
            Dx = _apply_D(op, st, S(u), fields, grad_only_P=go)
            return u + S(_apply_D(op, st, noise.apply_Ninv(Dx), fields, adjoint=True, grad_only_P=go))

        b = S(_apply_D(op, st, noise.data_to_harm(d), fields, adjoint=True, grad_only_P=go))
        # Pixel noise: at high C/N, |M r| / |M b| alone can be small while xbar is wrong at the 10% level, so with
        # temperature (C/N of 1e6 and more) and with the ring-block preconditioners stop on the energy norm and the
        # xbar estimate as well.  Polarization alone with the other preconditioners (two-level, iso, multigrid; not extended)
        # keeps the plain criterion: the error of xbar is then at most about 100 tol, and the stricter one triples
        # the iterations.  The extended preconditioners are small on modes above lmax_dat that lensing leaves
        # uncoupled, where |M r| hides the error of a warm start: it needs |r| / |u| as well
        if extended or (not noise.is_isotropic and ("T" in fields or isinstance(M, _CurvedPrecond))):
            return _solve_harm_pcg_energy(op, A, M, b, u0=u0, tol=tol, maxiter=maxiter, return_residual=True)
        return _solve_harm_pcg(op, A, M, b, u0, tol, maxiter)


def _maxiter_phi0(maxiter):
    """More iterations at phi = 0, where they are much cheaper"""
    return max(maxiter, min(1000, 6 * maxiter))


def _continued(first, second):
    """The results (y, r, iterations, residuals, |b|_M) of a dual solver after a second one has continued from y"""
    return second[0], second[1], first[2] + second[2], first[3] + second[3], first[4]


def _info(it, res, tol, t0, r_ninv_r=None, K=1):
    info = dict(iters=it, residuals=res, converged=res[-1] <= tol, seconds=(time.time() - t0) / K)
    if r_ninv_r is not None:
        info["r_ninv_r"] = r_ninv_r
    return info
