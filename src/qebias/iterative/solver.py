"""
Maximum a posteriori (MAP) lensing reconstruction (method note, "Iterative reconstruction from maps"): minimizes

    J(phi) = (1/2) d^T Cov(phi)^-1 d + (1/2) ln det Cov(phi) + (1/2) phi^T Cpp^-1 phi,

with Cov(phi) = P B D(phi) C D(phi)^T B^T P^T + N_pix and C the unlensed CMB covariance, on the full sky
(CurvedLensingOp) or a periodic flat box (FlatLensingOp), for either isotropic harmonic noise (IsotropicNoise,
default from Experiment) or masked/anisotropic pixel noise (CurvedPixelNoise / FlatPixelNoise).

Mean-field options for g^MF(phi) = grad (1/2) ln det Cov(phi):
  * "analytic" (default for isotropic noise): linear isotropic response R^MF phi (surrogate objective exact);
  * "hybrid" (default for pixel noise): Monte Carlo g^MF(0) computed once at phi = 0 (signal-only with isotropic
    control variate) plus the sky-averaged analytic linear response R^MF_full phi;
  * "mc0": constant Monte Carlo g^MF(0) alone;
  * "mc": exact phi-dependent Monte Carlo mean field at every iteration with common random numbers;
  * "none": zero mean field.

Minimized by L-BFGS with the isotropic initial inverse Hessian (R^F + Cpp^-1)^-1 (at the observed-sky noise density
for pixel noise) and backtracking line search; each evaluation is a warm-started Wiener filter (wiener.py) and one
quadratic gradient (operators.grad_qd).
"""
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from .. import config
from .. import spectra as _spectra
from ..flatsky import maps as _fm
from ..flatsky.maps import _interp, annular_power
from ..maps import alm_power, gaussian_alm, packed_index
from ..reconstruction import norm_factor
from .operators import CurvedLensingOp, FlatLensingOp
from .wiener import WienerFilter, FIELDS
from .meanfield import MCMeanField, mc_mean_field, mf_response_curved, mf_response_flat
from .noise import IsotropicNoise


class _Tagged(np.ndarray):
    """Wiener-filter solution tagged with the solver method, for warm starts."""

    def __new__(cls, a, method):
        out = np.asarray(a).view(cls)
        out.method = method
        out._dual_y = getattr(a, "_dual_y", None)
        out._dual_fcg_bnorm = getattr(a, "_dual_fcg_bnorm", None)
        out._dual_b_sig = getattr(a, "_dual_b_sig", None)
        out._pert_eta = getattr(a, "_pert_eta", None)
        return out

    def __array_finalize__(self, obj):
        self.method = getattr(obj, "method", None)
        self._dual_y = getattr(obj, "_dual_y", None)
        self._dual_fcg_bnorm = getattr(obj, "_dual_fcg_bnorm", None)
        self._dual_b_sig = getattr(obj, "_dual_b_sig", None)
        self._pert_eta = getattr(obj, "_pert_eta", None)


@dataclass
class MAPResult:
    """Result of MAPLensing.run:
      phi: list of estimates at each iteration (phi[0] = 0; with init="qe" or "newton", phi[1] is the starting point
        and phi[2:] are the L-BFGS iterates; with init="zero", phi[1:] are the L-BFGS iterates);
      xwf, xbar: final Wiener-filtered unlensed CMB and inverse-variance-filtered lensed residual (stacked used
        fields; unpack to (T, E, B) with solver.wf.unstack);
      info: per-iteration dicts with keys J, gnorm, cg, cg_converged, step, seconds, mf_cg_bad (unconverged
        mean-field simulation solves with mf="mc");
      mf0, mf_qe: phi = 0 MAP and QE mean-field estimates used (when applicable; may be passed to subsequent runs
        to avoid recomputing them)."""
    phi: list
    xwf: np.ndarray
    xbar: np.ndarray
    info: list = field(default_factory=list)
    solver: object = None
    mf0: np.ndarray = None
    mf_qe: np.ndarray = None

    def normalized(self, W, step=-1, norm="phi"):
        """phi[step] / W (W per multipole L, e.g. IterativeLensing.W, or the IterativeLensing itself; zero where
        W = 0): an estimate with unit response, whose error power is the reconstruction noise.  norm: "phi" (default),
        "kappa" (times L(L+1)/2, comparable to IterativeLensing.N0 / N1 defaults) or "deflection" (times sqrt(L(L+1)))."""
        out = self.solver._per_L_divide(self.phi[step], np.asarray(getattr(W, "W", W)))
        if norm != "phi":
            out = out * self.solver._norm_scale(norm)
        return out

    def b_template(self, step=-1):
        """Lensing B-mode template [D(phi) (0, E_WF, 0)]_B (packed coefficients or n x n grid to lmax of the data):
        the Wiener-filtered unlensed E modes of the final solution lensed by phi[step] (default the final phi).
        Subtracting it from the same B data that entered the reconstruction biases the residual B power low (internal
        delensing bias)."""
        mp = self.solver
        if "E" not in mp.fields:
            raise ValueError("the B template needs polarization data (fields 'EB' or 'TEB')")
        e = mp.wf.unstack(self.xwf)[1]
        return mp.op.forward(mp.op.deflection(self.phi[step]), None, e, None)[2]


def _warn_cg(what, n_bad, n, of="solves"):
    """Warn when n_bad of n conjugate-gradient solves stopped at cg_maxiter before reaching cg_tol."""
    if n_bad:
        warnings.warn(f"{what} did not reach cg_tol in {n_bad} of {n} {of}: raise cg_maxiter, or try another "
                      "cg_method / prec if they were set by hand (the README lists the regimes that do not "
                      "converge)", RuntimeWarning, stacklevel=3)


def _iso_inv_cov(C, Ninv, fields):
    idx = list(FIELDS[fields])
    F = np.zeros_like(Ninv)
    eye = np.eye(len(idx))
    for i in range(len(Ninv)):
        Ni = Ninv[i][np.ix_(idx, idx)]
        Cl = C[i][np.ix_(idx, idx)]
        F[i][np.ix_(idx, idx)] = Ni @ np.linalg.inv(eye + Cl @ Ni)
    return F


class MAPLensing:
    """MAP lensing reconstruction for an Experiment `exp` (or a pixel-space `noise` model) and the used `fields`
    ("T", "EB" or "TEB"; default "TEB" as Reconstruction and IterativeLensing, or the fields of `noise`).

    exp: spectra.Experiment (may be None when a pixel `noise` model is supplied);
    noise: optional NoiseModel (CurvedPixelNoise, FlatPixelNoise or IsotropicNoise); when omitted, built as
      IsotropicNoise from `exp`;
    spec: spectra dict (spectra.camb_spectra; unl_* to lmax_unl, len_* to lmax and pp to Lmax; grad_* also used by
      isotropic qe_start when present, falling back to len_* otherwise);
    Lmax: largest multipole of phi (default lmax of the data);
    lmax_unl: band of the unlensed CMB (default lmax + 500, within the spectra);
    sky: "full" (default when noise is omitted), or "flat" with n (pixels per side) and box (side in radians);
      inferred from `noise` when a pixel noise model is given;
    mf: mean-field mode: "auto" (default: "analytic" for isotropic noise, "hybrid" for pixel noise), "analytic",
      "hybrid" (MC g^MF(0) + analytic R^MF_full phi), "mc0" (constant MC g^MF(0)), "mc" (phi-dependent MC with common
      random numbers) or "none";
    band: band of the grid of the lensing operator (default lmax + lmax_unl + Lmax, which keeps the remapped field
      free of aliasing to first order in the deflection: see CurvedLensingOp);
    cg_method: Wiener-filter solver: "auto" (default), "whitened", "data", "delens", or (pixel noise) "dual_fcg";
    prec, chol_max: preconditioner mode ("auto", "iso", "twolevel", "multigrid" or "ring"; pixel noise only) and
    coarse low-l block cap (WienerFilter); ring_lmax: highest multipole of the curved-sky ring-block factorizations
    (WienerFilter; default all multipoles with peak C_l/N_l > 2)."""

    def __init__(self, exp=None, fields=None, spec=None, Lmax=None, lmax_unl=None, sky=None, n=None, box=None,
                 mf="auto", epsilon=1e-7, band=None, nthreads=None, cg_method="auto", noise=None, prec="auto",
                 chol_max=400, ring_lmax=None):
        if noise is not None:
            if fields is None:
                fields = noise.fields
            elif fields != noise.fields:
                raise ValueError(f"fields={fields!r} does not match noise.fields={noise.fields!r}")
        elif fields is None:
            fields = "TEB"
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        if mf not in ("auto", "analytic", "hybrid", "mc0", "mc", "none"):
            raise ValueError("mf must be 'auto', 'analytic', 'hybrid', 'mc0', 'mc' or 'none'")
        if noise is None and exp is None:
            raise ValueError("need either exp or a pixel noise model")
        if sky is None:
            sky = getattr(noise, "sky", "full") if noise is not None else "full"
        elif noise is not None and not noise.is_isotropic and getattr(noise, "sky", sky) != sky:
            raise ValueError(f"sky={sky!r} does not match noise.sky={noise.sky!r}")
        if sky == "flat" and noise is not None and not noise.is_isotropic:
            n = noise.n if n is None else int(n)
            box = noise.box if box is None else float(box)
            if n != noise.n or not np.isclose(box, noise.box, rtol=1e-12, atol=0.0):
                raise ValueError(f"(n, box)=({n}, {box}) does not match FlatPixelNoise ({noise.n}, {noise.box})")
        used_T, used_P = "T" in fields, "E" in fields
        if noise is not None:
            self.lmax = int(noise.lmax_dat)
        else:
            self.lmax = max(exp.lmax_T if used_T else 0, exp.lmax_P if used_P else 0)
        ld = self.lmax
        if spec is None:
            ls_need = max(ld + 2500, 2 * ld, int(Lmax or 0), int(lmax_unl or 0))
            spec = _spectra.camb_spectra(ls_need)
        self.spec = spec
        nspec = min(len(spec["unl_TT"]), len(spec["pp"])) - 1
        self.lmax_unl = int(lmax_unl) if lmax_unl is not None else min(ld + 500, nspec)
        self.Lmax = int(Lmax) if Lmax is not None else ld
        lu, Lmax = self.lmax_unl, self.Lmax
        if lu < ld or lu > nspec or Lmax > nspec:
            raise ValueError(f"need lmax <= lmax_unl <= {nspec} and Lmax <= {nspec}")
        self.exp, self.fields, self.sky = exp, fields, sky
        self.prec, self.chol_max = prec, int(chol_max)
        self.ring_lmax = ring_lmax
        self.nthreads = nthreads or config.NTHREADS
        self.C = _spectra.teb_matrix(lu, np.asarray(spec["unl_TT"], float)[:lu + 1],
                                     np.asarray(spec["unl_EE"], float)[:lu + 1],
                                     np.asarray(spec["unl_BB"], float)[:lu + 1] if "unl_BB" in spec else np.zeros(lu + 1),
                                     np.asarray(spec["unl_TE"], float)[:lu + 1])
        clpp = np.asarray(spec["pp"], float)[:Lmax + 1].copy()
        clpp[0] = 0.0                                              # monopole has no deflection
        if band is None:
            band = ld + lu + Lmax
        if sky == "full":
            self.op = CurvedLensingOp(ld, lu, band=band, epsilon=epsilon, nthreads=self.nthreads)
        elif sky == "flat":
            if n is None or box is None:
                raise ValueError("sky='flat' needs n and box")
            self.op = FlatLensingOp(n, box, ld, lu, band=band, epsilon=epsilon, nthreads=self.nthreads)
        else:
            raise ValueError("sky must be 'full' or 'flat'")

        # Build or attach NoiseModel
        self._noise_from_exp = noise is None
        if noise is None:
            NT, NP = exp.noise(ld, fields=fields)
            l = np.arange(ld + 1)
            Ninv = np.zeros((ld + 1, 3, 3))
            if used_T:
                ok = (l >= max(exp.lmin, 2)) & (l <= exp.lmax_T) & np.isfinite(NT) & (NT > 0)
                Ninv[ok, 0, 0] = 1 / NT[ok]
            if used_P:
                ok = (l >= max(exp.lmin_pol, 2)) & (l <= exp.lmax_P) & np.isfinite(NP) & (NP > 0)
                Ninv[ok, 1, 1] = Ninv[ok, 2, 2] = 1 / NP[ok]
            noise = IsotropicNoise(self.op, Ninv, fields)
        self.noise = noise
        if mf == "auto":
            mf = "analytic" if noise.is_isotropic else "hybrid"
        self.mf = mf

        Ninv_full = noise.mean_Ninv_spec("full")
        Ninv_obs = noise.mean_Ninv_spec("obs")
        self.Ninv = Ninv_full
        self.F0 = _iso_inv_cov(self.C, Ninv_full, fields)
        F0_obs = self.F0 if noise.is_isotropic else _iso_inv_cov(self.C, Ninv_obs, fields)

        if sky == "full":
            Rmf, _, RF_full = mf_response_curved(self.C, self.F0, Lmax, fields)
            RF = RF_full if noise.is_isotropic else mf_response_curved(self.C, F0_obs, Lmax, fields)[2]
            lidx = packed_index(Lmax)[0]
            keep = (lidx >= 1) & (clpp[lidx] > 0)
            per = lambda a: np.where(keep, np.asarray(a)[lidx], 0.0)     # noqa: E731
            self.dot = lambda a, b: self.op.dot(a, b)                      # noqa: E731
            self._lidx = lidx
        else:
            Rmf, _, RF_full = mf_response_flat(self.op, self.C, self.F0, fields, Ninv=Ninv_full)
            RF = RF_full if noise.is_isotropic else mf_response_flat(self.op, self.C, F0_obs, fields, Ninv=Ninv_obs)[2]
            t = self.op.t
            cpp_t = _interp(clpp, t, band=True)
            keep = self.op.band_phi(Lmax) & (t >= 0.5) & (cpp_t > 0)
            clpp_mode = cpp_t
            per = lambda a: np.where(keep, a, 0.0)                         # noqa: E731
            self.dot = lambda a, b: self.op.dot(a, b)                      # noqa: E731
        self.keep = keep
        cpp_mode = per(clpp) if sky == "full" else np.where(keep, clpp_mode, 0.0)
        self.prior = np.where(keep, 1.0 / np.where(keep, cpp_mode, 1.0), 0.0)
        self.RF = per(RF)
        self.Rmf = per(Rmf) if mf in ("analytic", "hybrid") else np.zeros_like(self.prior)
        # initial inverse Hessian: Fisher response, prior and the curvature R^MF of the analytic mean-field term (left
        # out, full L-BFGS steps overshoot where R^MF is comparable to R^F, e.g. deep polarization at high L), floored
        # at half the Fisher-plus-prior curvature where R^MF < 0
        H0 = self.RF + self.prior
        self.H0inv = np.where(keep, 1.0 / (np.maximum(H0 + self.Rmf, 0.5 * H0) + ~keep), 0.0)

        Clen = _spectra.matrices(spec, ld, response="len")[0]
        self._Clen_dat = Clen
        if not noise.is_isotropic:
            wf_prec = prec
            Ninv_peak = noise.max_Ninv_spec(ld)
            snrs_cut, snrs_max = [], []
            for used, i in ((used_T, 0), (used_P, 1)):
                nz = np.flatnonzero(Ninv_peak[:, i, i] > 0)
                if used and len(nz):
                    s = Clen[nz, i, i] * Ninv_peak[nz, i, i]
                    snrs_cut.append(float(s[-1]))
                    snrs_max.append(float(np.max(s)))
            snr_cut = max(snrs_cut) if snrs_cut else 0.0
            snr_max = max(snrs_max) if snrs_max else 0.0
            shallow = snr_cut <= 15.0 and snr_max <= 1e4
            if cg_method == "auto":
                healpix_over = getattr(noise, "nside", None) is not None and ld > 2 * int(noise.nside)
                if fields == "EB":
                    if healpix_over and lu == ld:
                        cg_method = "whitened"
                    elif (sky == "full" and not healpix_over and not getattr(noise, "is_uniform", False)
                          and (snr_cut > 15.0 or snr_max > 1e4)):
                        cg_method = "dual_fcg"
                        if wf_prec == "auto":
                            wf_prec = "multigrid"
                    else:
                        cg_method = "data" if snr_cut <= 15.0 else "delens"
                elif shallow:
                    cg_method = "data"
                else:
                    # T/TEB at high S/N: Flexible CG in the pixel dual; on the sphere its inner preconditioner is the
                    # CG-Woodbury form of the ring-block Cholesky (+ hole Woodbury), which handles the mask at all l.
                    # (The ring-block "whitened" CG is equivalent at phi = 0 but needs 100+ iterations, or fails, at
                    # a lensed phi even for beam-limited cuts.)
                    cg_method = "dual_fcg"
            if wf_prec == "auto" and sky == "full" and fields != "EB" and not shallow \
                    and cg_method in ("whitened", "dual_fcg") and not getattr(noise, "is_uniform", False):
                wf_prec = "multigrid"                              # the two-level preconditioner fails in this regime
            if cg_method not in ("whitened", "data", "delens", "dual_fcg"):
                raise ValueError("cg_method must be 'auto', 'whitened', 'data', 'delens' or 'dual_fcg'")
            if getattr(noise, "nside", None) is not None and fields != "EB" and not shallow and ld > 2.5 * noise.nside:
                warnings.warn(f"MAPLensing: lmax = {ld} > 2.5 nside = {2.5 * noise.nside:g}: the T / TEB Wiener filter "
                              "converges slowly or not at all on HEALPix maps this coarse at high S/N (the ring-block "
                              "preconditioner assumes lmax <~ 2 nside); use a finer map", RuntimeWarning, stacklevel=2)
            self.cg_method = cg_method
            self.prec = wf_prec
            self.wf = WienerFilter(self.op, self.C, fields=fields, Clen=Clen, noise=noise,
                                   prec=wf_prec, chol_max=chol_max, ring_lmax=ring_lmax)
        else:
            if cg_method == "auto":
                snrs = []
                if used_T:
                    nz = np.flatnonzero(Ninv_full[:, 0, 0] > 0)
                    if len(nz):
                        snrs.append(Clen[nz[-1], 0, 0] * Ninv_full[nz[-1], 0, 0])
                if used_P:
                    nz = np.flatnonzero(Ninv_full[:, 1, 1] > 0)
                    if len(nz):
                        snrs.append(Clen[nz[-1], 1, 1] * Ninv_full[nz[-1], 1, 1])
                snr = max(snrs) if snrs else 0.0
                if snr > 30:
                    cg_method = "delens" if used_P else "data"
                else:
                    cg_method = "whitened"
            if cg_method not in ("data", "delens", "whitened"):
                raise ValueError("cg_method must be 'auto', 'data', 'delens' or 'whitened'")
            self.cg_method = cg_method
            N_unl = None
            if exp is not None and (
                (not used_T or exp.N_T is None or len(exp.N_T) > lu)
                and (not used_P or exp.N_P is None or len(exp.N_P) > lu)
            ):
                NT_u, NP_u = exp.noise(lu, fields=fields)
                ok_T = (not used_T) or (np.all(np.isfinite(NT_u[2:])) and np.all(NT_u[2:] > 0))
                ok_P = (not used_P) or (np.all(np.isfinite(NP_u[2:])) and np.all(NP_u[2:] > 0))
                if ok_T and ok_P:
                    N_unl = np.zeros((lu + 1, 3, 3))
                    if used_T:
                        N_unl[2:, 0, 0] = NT_u[2:]
                    if used_P:
                        N_unl[2:, 1, 1] = N_unl[2:, 2, 2] = NP_u[2:]
            self.wf = WienerFilter(self.op, self.C, Ninv_full, fields, Clen=Clen, N_unl=N_unl, noise=noise,
                                   prec=prec, chol_max=chol_max, ring_lmax=ring_lmax)

    # ---- helpers ------------------------------------------------------------------------------------------------
    def _zero_phi(self):
        return np.zeros(self.keep.shape, complex)

    def _per_L_divide(self, phi, W):
        W = np.asarray(W, float)
        if self.sky == "full":
            w = np.zeros(self.Lmax + 1)
            w[:min(len(W), self.Lmax + 1)] = W[:self.Lmax + 1]
            w = w[self._lidx]
        else:
            w = _interp(W, self.op.t, band=True)
        return np.where(w != 0, phi / np.where(w != 0, w, 1.0), 0)

    def _norm_scale(self, norm):
        L = self._lidx.astype(float) if self.sky == "full" else np.maximum(self.op.t, 0.0)
        return np.sqrt(norm_factor(L, norm))

    def band_power(self, a, b=None, edges=None):
        """Band powers of lensing coefficients in the layout of this solver (packed alm to Lmax or n x n Fourier grid:
        estimates res.phi[i], res.normalized(...), the input of simulate): the cross-power of a and b (default the
        power of a) averaged over the modes with edges[i] <= L < edges[i + 1].  Returns (mean L of the modes of each
        band, band power), with nan in empty bands; on the full sky, edges=None gives (L, spectrum) at every
        multipole."""
        a = np.asarray(a)
        b = a if b is None else np.asarray(b)
        if a.shape != self.keep.shape or b.shape != self.keep.shape:
            raise ValueError(f"expected lensing coefficients of shape {self.keep.shape}, not {a.shape} and {b.shape}")
        if self.sky == "flat":
            if edges is None:
                raise ValueError("the flat sky needs band edges")
            return annular_power(a, self.op.box, np.asarray(edges, float), b=b, shift=self.op.shift)
        cl = alm_power(a, b)
        L = np.arange(self.Lmax + 1.0)
        if edges is None:
            return L, cl
        edges = np.asarray(edges, float)
        k = np.digitize(L, edges) - 1
        ok = (k >= 0) & (k < len(edges) - 1)
        w = 2 * L + 1
        cnt = np.bincount(k[ok], w[ok], len(edges) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.bincount(k[ok], (w * L)[ok], len(edges) - 1) / cnt,
                    np.bincount(k[ok], (w * cl)[ok], len(edges) - 1) / cnt)

    def correlation(self, a, b, edges):
        """Cross-correlation coefficient C^ab / sqrt(C^aa C^bb) of two sets of lensing coefficients in the bands of
        band_power, e.g. of an estimate with the input potential (independent of the normalization of either; its
        square compares with C^pp / (C^pp + N0 + N1) of forecast()).  Returns (mean L, coefficient)."""
        Lc, pab = self.band_power(a, b, edges)
        paa, pbb = self.band_power(a, None, edges)[1], self.band_power(b, None, edges)[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            return Lc, pab / np.sqrt(paa * pbb)

    @property
    def rec0(self):
        """Reconstruction (quadratic estimator with the lensed spectra and gradient weights, falling back to lensed
        weights when grad_* is absent from spec) used by isotropic qe_start."""
        if getattr(self, "_rec0", None) is None:
            if self.exp is None:
                raise ValueError("rec0 requires an Experiment")
            from ..reconstruction import Reconstruction
            if "grad_TT" in self.spec:
                self._rec0 = Reconstruction(self.exp, self.fields, spec=self.spec, Lmax=self.Lmax)
            else:
                sp = dict(self.spec)
                for k in ("TT", "EE", "BB", "TE"):
                    if f"len_{k}" in sp:
                        sp[f"grad_{k}"] = sp[f"len_{k}"]
                self._rec0 = Reconstruction(self.exp, self.fields, spec=sp, Lmax=self.Lmax,
                                            weights="len", perp=False)
        return self._rec0

    @property
    def wf_qe(self):
        """phi = 0 lensed-covariance Wiener filter used by masked pixel-noise qe_start (cached)."""
        if getattr(self, "_wf_qe", None) is None:
            C_len_u = np.zeros((self.lmax_unl + 1, 3, 3))
            C_len_u[:self.lmax + 1] = self._Clen_dat
            C_len_u[:2] = 0.0
            shared_M = None
            if (self.sky == "full" and not self.noise.is_isotropic
                    and not getattr(self.noise, "is_uniform", False)
                    and self.prec in ("multigrid", "ring")
                    and not getattr(self.wf.M, "is_disjoint", False)):
                # share only the congruence wrapper, which maps vectors at lmax_unl to its lmax_dat factorization
                M_len = self.wf._get_ring_len()[1]
                if type(M_len).__name__ == "_CongruenceRingPrecond":
                    shared_M = M_len
            self._wf_qe = WienerFilter(self.op, C_len_u, fields=self.fields, noise=self.noise,
                                       prec=self.prec, chol_max=self.chol_max,
                                       ring_lmax=self.ring_lmax, _shared_M=shared_M)
        return self._wf_qe

    def _qe_norm_inv(self):
        """(R^len_obs + 1/C^pp)^-1 per mode of phi, for observed-sky Wiener-filtered masked QE normalization."""
        if getattr(self, "_H_qe_inv", None) is None:
            Ninv_obs = self.noise.mean_Ninv_spec("obs")
            F_len = _iso_inv_cov(self._Clen_dat, Ninv_obs, self.fields)
            if self.sky == "full":
                R_len = mf_response_curved(self._Clen_dat, F_len, self.Lmax, self.fields)[2]
                R_mode = np.where(self.keep, np.asarray(R_len)[self._lidx], 0.0)
            else:
                # Pad Clen to lmax_unl with zeros (matches wf_qe)
                C_len_u = np.zeros((self.lmax_unl + 1, 3, 3))
                C_len_u[:self.lmax + 1] = self._Clen_dat
                R_len = mf_response_flat(self.op, C_len_u, F_len, self.fields, Ninv=Ninv_obs)[2]
                R_mode = np.where(self.keep, R_len, 0.0)
            self._H_qe_inv = np.where(self.keep, 1.0 / (R_mode + self.prior + ~self.keep), 0.0)
        return self._H_qe_inv

    def qe_start(self, t=None, e=None, b=None, *, q=None, u=None, mf_qe=None, mf_sims=20, mf_seed=0,
                 mf_method="sig_cv", cg_tol=1e-6, cg_maxiter=200, return_mf=False):
        """Wiener-filtered quadratic estimate of the lensing potential in the layout of phi.  For isotropic noise this
        is W_L xbar_LM / R_L of `rec0`; for masked/anisotropic pixel noise it solves the phi = 0 lensed-covariance
        Wiener filter, subtracts the masked QE mean field (computed by MC unless `mf_qe` is provided or mf='none'),
        and normalizes with the observed-sky response."""
        if self.noise.is_isotropic:
            if q is not None or u is not None:
                raise ValueError("isotropic noise expects harmonic coefficients (t, e, b), not pixel maps (q, u)")
            rec = self.rec0
            R = np.asarray(rec.response(), float)
            N0 = np.asarray(rec.N0(norm="phi"), float)
            cpp = np.asarray(self.spec["pp"], float)[:len(R)]
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where((R != 0) & (cpp + N0 > 0), cpp / (cpp + N0) / np.where(R != 0, R, 1.0), 0.0)
            used = FIELDS[self.fields]
            maps_ = tuple(a if i in used else None for i, a in enumerate((t, e, b)))
            if self.sky == "full":
                from ..maps import packed_from_full, qe_alm
                xb = packed_from_full(qe_alm(rec, *maps_, Lmax=self.Lmax))
                phi = xb * f[self._lidx]
            else:
                from ..flatsky.maps import qe_flat
                xb = qe_flat(rec, *maps_, self.op.box, Lmax=self.Lmax)
                phi = xb * _interp(f, self.op.t, band=True)
            phi = np.where(self.keep, phi, 0)
            return (phi, None) if return_mf else phi
        d = self.data(t, e, b, q=q, u=u)
        wf_qe = self.wf_qe
        st0 = self.op.deflection(self._zero_phi())
        qe_method = "whitened" if self.cg_method == "whitened" else (
            "dual_fcg" if (self.sky == "full" and self.cg_method == "dual_fcg") else "data"
        )
        xwf, xbar, u_qe, qinfo = wf_qe.solve(None, d, tol=cg_tol, maxiter=cg_maxiter, method=qe_method)
        _warn_cg("qe_start: the Wiener filter of the data", 0 if qinfo["converged"] else 1, 1)
        if (self.sky == "full" and self.cg_method == "dual_fcg" and qe_method == "dual_fcg"
                and qinfo["converged"] and cg_tol <= 1e-4 and self.wf._Clen_arr is not None
                and wf_qe.noise is self.wf.noise):
            # wf_qe solves the same phi = 0 lensed-covariance system the perturbation FGMRES caches per data map
            ld_c = len(self.wf._Clen_arr)
            if np.array_equal(wf_qe._C_arr[:ld_c], self.wf._Clen_arr):
                self.wf._cache_phi0_pert(d, u_qe, xbar)
        gqd, _ = self.op.grad_qd(st0, wf_qe.unstack(xbar), wf_qe.unstack(xwf), self.Lmax)
        if mf_qe is None and self.mf != "none":
            mf_qe, minfo = mc_mean_field(self.op, wf_qe, None, self.Lmax, n_sims=mf_sims, seed=mf_seed + 1000003,
                                         method=mf_method, cg_tol=cg_tol, cg_maxiter=cg_maxiter, cg_method=qe_method)
            _warn_cg("qe_start: the Wiener filter of the mean-field simulations", minfo["cg_bad"], minfo["n_sims"])
        if mf_qe is not None:
            gqd = gqd - np.asarray(mf_qe)
        phi = np.where(self.keep, self._qe_norm_inv() * gqd, 0)
        return (phi, mf_qe) if return_mf else phi

    def data(self, t=None, e=None, b=None, *, q=None, u=None):
        """Prepare data for the solver's noise model: stacked harmonic coefficients (t, e, b) for isotropic noise,
        or real pixel maps (t, q, u) for pixel noise (positional (t, q, u) is also accepted)."""
        if self.noise.is_isotropic:
            if q is not None or u is not None:
                raise ValueError("isotropic noise expects harmonic coefficients (t, e, b), not pixel maps (q, u)")
            return self.noise.prepare_data(t=t, e=e, b=b)
        if q is None and e is not None:
            if np.iscomplexobj(e):
                raise ValueError("pixel noise expects real pixel maps (t, q, u), not complex harmonic coefficients")
            q = e
        if u is None and b is not None:
            if np.iscomplexobj(b):
                raise ValueError("pixel noise expects real pixel maps (t, q, u), not complex harmonic coefficients")
            u = b
        return self.noise.prepare_data(t=t, q=q, u=u)

    def forecast(self, n_iter=6, **kw):
        """The IterativeLensing model of this reconstruction: the same experiment and fields, with the outputs and
        the delensing both to the solver's Lmax (IterativeLensing alone delenses to max(Lmax, 2 lmax), more than a
        solver with a smaller Lmax can).  Its W normalizes the estimate (MAPResult.normalized(it.W)), whose noise is
        then it.N0() + it.N1().  kw: IterativeLensing keywords (camb= or CAMB parameters when the solver's spectra
        are not those of the fiducial model).  For isotropic noise from an Experiment."""
        if self.exp is None or not self.noise.is_isotropic:
            raise ValueError("forecast needs the isotropic noise of an Experiment (exp=)")
        if not self._noise_from_exp:
            raise ValueError("forecast uses the noise of exp, but the solver was given a separate noise= model: "
                             "call qebias.IterativeLensing with the Experiment that describes that noise")
        from ..reconstruction import IterativeLensing
        return IterativeLensing(self.exp, self.fields, n_iter=n_iter, Lmax=self.Lmax, Lmax_delens=self.Lmax, **kw)

    def _lens_band(self, x, name):
        """A lensing or curl potential given to simulate as a complex array, and its band."""
        x = np.asarray(x, complex)
        if self.sky == "full":
            if x.ndim != 1:
                raise ValueError(f"{name} must be packed alm on the full sky")
            return x, int(round((np.sqrt(8 * len(x) + 1) - 3) / 2))
        if x.shape != (self.op.n, self.op.n):
            raise ValueError(f"{name} must be an ({self.op.n}, {self.op.n}) Fourier grid on the flat sky")
        nz = np.abs(x) > 0
        return x, float(np.max(self.op.t[nz])) if np.any(nz) else 0.0

    def simulate(self, rng=None, phi=None, lmax_sim=None, omega=None):
        """Simulated data for this solver: a Gaussian unlensed CMB of the solver's spectra to lmax_sim (default
        lmax_unl; larger values include the power lensed in from beyond the solver's unlensed band, within the
        spectra and, on the flat sky, the grid), lensed by `phi` (default: a Gaussian realization of C^phiphi to
        Lmax; or packed alm / an n x n Fourier grid) on a grid fine enough for the remapping (band at least
        lmax + lmax_sim + the band of phi), observed with the noise model (beam and pixels) plus a
        noise realization (pixels of zero weight keep the noiseless signal; the solver does not use them).  rng: a numpy Generator or seed.
        omega: an optional curl potential in the layout of phi, added to the deflection (for null tests and the
        response of curl estimators; phi = zeros for a curl deflection alone).  With the same seed and phi given,
        calls with different lenses share the unlensed CMB and the noise.

        Returns (data, phi): data = (t, e, b) harmonic coefficients for isotropic noise or (t, q, u) pixel maps for
        pixel noise, with None for the unused fields, so that run(*data) and qe_start(*data) take it directly; phi
        in the layout of the reconstruction (MAPResult.phi) when generated here."""
        rng = np.random.default_rng(rng)
        ld, lu, full = self.lmax, self.lmax_unl, self.sky == "full"
        C = self.C
        if lmax_sim is not None and int(lmax_sim) != lu:
            lu = int(lmax_sim)
            sp = self.spec
            if lu < ld or lu > len(sp["unl_TT"]) - 1:
                raise ValueError(f"need lmax = {ld} <= lmax_sim <= {len(sp['unl_TT']) - 1}, the end of the spectra")
            C = _spectra.teb_matrix(lu, *(np.asarray(sp[k], float)[:lu + 1] if k in sp else np.zeros(lu + 1)
                                          for k in ("unl_TT", "unl_EE", "unl_BB", "unl_TE")))
        if phi is None:
            Cp = np.zeros((self.Lmax + 1, 3, 3))
            Cp[1:, 0, 0] = np.asarray(self.spec["pp"], float)[1:self.Lmax + 1]
            if full:
                phi = gaussian_alm(Cp, rng=rng)[0]
            else:
                phi = _fm.gaussian_teb(Cp, self.op.n, self.op.box, rng=rng, shift=self.op.shift,
                                       nthreads=self.nthreads)[0]
            phi = np.where(self.keep, phi, 0)
            lphi = self.Lmax
        else:
            phi, lphi = self._lens_band(phi, "phi")
        if omega is not None:
            omega, lomega = self._lens_band(omega, "omega")
            lphi = max(lphi, lomega)
        band = ld + lu + lphi
        op = self.op
        if lu != self.lmax_unl or op.band < band:
            if full:
                op = CurvedLensingOp(ld, lu, band=int(np.ceil(band)), epsilon=op.epsilon, nthreads=self.nthreads)
            else:
                op = FlatLensingOp(op.n, op.box, ld, lu, band=band, epsilon=op.epsilon, shift=op.shift,
                                   nthreads=self.nthreads)
        if full:
            cmb = gaussian_alm(C, rng=rng)
        else:
            cmb = _fm.gaussian_teb(C, op.n, op.box, rng=rng, shift=op.shift, nthreads=self.nthreads)
        used = FIELDS[self.fields]
        cmb = [cmb[i] if i in used else None for i in range(3)]
        lensed = op.forward(op.deflection(phi) if omega is None else op.deflection(phi, omega), *cmb)
        sig = self.noise.signal_to_data(np.stack([lensed[i] for i in used]))
        nz = self.noise.simulate_noise(rng)
        out = [None, None, None]
        for k, i in enumerate(used):
            out[i] = sig[k] + nz[k]
        return tuple(out), phi

    def evaluate(self, phi, d, u0=None, cg_tol=1e-6, cg_maxiter=200, mf0=None, mc_mf=None, maxiter=None):
        """Objective J, its gradient (= -g_tot) and the Wiener-filter solution at phi, for data d = self.data(...);
        u0: warm start of the Wiener filter (aux["u"] of an earlier call); cg_tol, cg_maxiter: as run() (maxiter is
        accepted as another name of cg_maxiter).  Returns (J, gradient, aux) with aux a dict of xwf, xbar, u and the
        conjugate-gradient report cg."""
        maxiter = cg_maxiter if maxiter is None else maxiter
        st = self.op.deflection(phi)
        is_zero = not np.any(phi)
        if is_zero and self.noise.is_isotropic:
            xwf, xbar = self.wf.solve_zero(d)
            u = _Tagged(xbar, "data")
            info = dict(iters=0, residuals=[0.0], converged=True, seconds=0.0)
        else:
            method = self.cg_method
            space = "whitened" if method == "whitened" else ("data" if self.noise.is_isotropic else "dual")
            if u0 is not None and getattr(u0, "method", space) != space:
                u0 = None
            st_wf = None if is_zero else st
            xwf, xbar, u, info = self.wf.solve(st_wf, d, u0=u0, tol=cg_tol, maxiter=maxiter, method=method)
            u = _Tagged(u, space)
        xb, xw = self.wf.unstack(xbar), self.wf.unstack(xwf)
        gqd, _ = self.op.grad_qd(st, xb, xw, self.Lmax)
        gqd = np.where(self.keep, gqd, 0)
        if self.noise.is_isotropic:
            J_data = self.noise.data_quad(d, xbar) + info.get("j_corr", 0.0)
        else:
            J_data = self.noise.data_quad(d, xbar, r_ninv_r=info.get("r_ninv_r"), u=u, op=self.op)
        if self.mf == "mc":
            if mc_mf is None:
                raise ValueError("mf='mc' requires an MCMeanField instance `mc_mf`")
            g_mf, mf_info = mc_mf.evaluate(None if is_zero else st, cg_tol=cg_tol, cg_maxiter=maxiter,
                                           cg_method=self.cg_method)
            g_mf = np.where(self.keep, g_mf, 0)
            A = self.prior * phi
            J = J_data + 0.5 * self.dot(phi, A)
            return J, A + g_mf - gqd, dict(xwf=xwf, xbar=xbar, u=u, cg=info, mf=mf_info)
        A = (self.Rmf + self.prior) * phi
        if mf0 is not None and self.mf in ("hybrid", "mc0"):
            g_mf0 = np.where(self.keep, mf0, 0)
            J = J_data + self.dot(g_mf0, phi) + 0.5 * self.dot(phi, A)
            return J, A + g_mf0 - gqd, dict(xwf=xwf, xbar=xbar, u=u, cg=info)
        J = J_data + 0.5 * self.dot(phi, A)
        return J, A - gqd, dict(xwf=xwf, xbar=xbar, u=u, cg=info)

    def run(self, t=None, e=None, b=None, n_iter=10, init="qe", cg_tol=1e-6, cg_maxiter=200, lbfgs_m=6,
            grad_tol=1e-3, max_backtrack=8, verbose=False, *, q=None, u=None, mf_sims=20, mf_seed=0,
            mf_method="sig_cv", mf0=None, mf_qe=None, callback=None):
        """MAP estimate from the data (t, e, b) (isotropic harmonic) or (t, q, u) (pixel noise; unused fields may be
        None).  init: "qe" starts from the Wiener-filtered quadratic estimate (qe_start), "newton" from the first
        quasi-Newton step H0 g(0), "zero" at phi = 0, or an array in the layout of phi, e.g. res.phi[-1] of an earlier
        run to continue it.  For Monte Carlo mean-field modes ("hybrid", "mc0", "mc"), `mf_sims`, `mf_seed` and
        `mf_method` control the simulation ensemble, and precomputed `mf0` / `mf_qe` may be passed in to reuse across
        data realizations.  callback(phi, info): called after each accepted L-BFGS iteration with the estimate and its
        info dict (e.g. to save a checkpoint to continue from with init=); returning True stops the iteration.
        cg_tol, cg_maxiter: tolerance and iteration limit of each Wiener-filter solve (WienerFilter.solve; pixel-noise
        solves at phi = 0, which need no lensing transforms, may take up to min(1500, 15 cg_maxiter) iterations).
        Returns a MAPResult."""
        d = self.data(t, e, b, q=q, u=u)
        mc_mf = None
        if self.mf in ("hybrid", "mc0"):
            if mf0 is None:
                mf0, minfo = mc_mean_field(self.op, self.wf, None, self.Lmax, n_sims=mf_sims, seed=mf_seed,
                                           method=mf_method, cg_tol=cg_tol, cg_maxiter=cg_maxiter,
                                           cg_method=self.cg_method)
                _warn_cg("MAPLensing.run: the Wiener filter of the phi = 0 mean-field simulations", minfo["cg_bad"],
                         minfo["n_sims"])
            mf0 = np.where(self.keep, mf0, 0)
        elif self.mf == "mc":
            mc_mf = MCMeanField(self.op, self.wf, self.Lmax, n_sims=mf_sims, seed=mf_seed, method=mf_method)
        phi = self._zero_phi()
        t0 = time.time()
        J, G, aux = self.evaluate(phi, d, cg_tol=cg_tol, cg_maxiter=cg_maxiter, mf0=mf0, mc_mf=mc_mf)
        gn = np.sqrt(self.dot(G, self.H0inv * G))
        info = [dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_converged=aux["cg"]["converged"], step=0.0,
                     seconds=time.time() - t0, mf_cg_bad=aux.get("mf", {}).get("cg_bad", 0))]
        g0 = gn
        phis = [phi]
        start = not isinstance(init, str)
        if start:
            phi = np.asarray(init)
            if phi.shape != phis[0].shape:
                raise ValueError(f"init has shape {phi.shape}, not that of phi {phis[0].shape}")
            phi = np.where(self.keep, phi, 0).astype(phis[0].dtype)
        if start or init in ("qe", "newton"):
            if not start:
                if init == "qe":
                    phi, mf_qe = self.qe_start(t, e, b, q=q, u=u, mf_qe=mf_qe, mf_sims=mf_sims, mf_seed=mf_seed,
                                               mf_method=mf_method, cg_tol=cg_tol, cg_maxiter=cg_maxiter,
                                               return_mf=True)
                else:
                    phi = -self.H0inv * G
            J, G, aux = self.evaluate(phi, d, u0=None, cg_tol=cg_tol, cg_maxiter=cg_maxiter, mf0=mf0, mc_mf=mc_mf)
            gn = np.sqrt(self.dot(G, self.H0inv * G))
            info.append(dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_converged=aux["cg"]["converged"], step=1.0,
                             seconds=time.time() - t0, mf_cg_bad=aux.get("mf", {}).get("cg_bad", 0)))
            phis.append(phi)
        elif init != "zero":
            raise ValueError("init must be 'qe', 'newton', 'zero' or an array")
        S, Y = [], []
        has_exact_J = (self.mf != "mc")
        if g0 > 0 and gn > grad_tol * g0:
            for it in range(n_iter):
                q_vec = G.copy()
                alphas = []
                for s, y in zip(reversed(S), reversed(Y)):
                    rho = 1.0 / self.dot(y, s)
                    a = rho * self.dot(s, q_vec)
                    q_vec = q_vec - a * y
                    alphas.append((a, rho, s, y))
                r = self.H0inv * q_vec
                for a, rho, s, y in reversed(alphas):
                    bta = rho * self.dot(y, r)
                    r = r + (a - bta) * s
                p = -r
                slope = self.dot(G, p)
                if slope >= 0:
                    S, Y = [], []
                    p = -self.H0inv * G
                    slope = self.dot(G, p)
                accepted = False
                for attempt in range(2):
                    step = 1.0
                    for _ in range(max_backtrack):
                        phi_new = phi + step * p
                        J_new, G_new, aux_new = self.evaluate(phi_new, d, u0=aux["u"], cg_tol=cg_tol,
                                                              cg_maxiter=cg_maxiter, mf0=mf0, mc_mf=mc_mf)
                        if has_exact_J:
                            ok = (J_new <= J + 1e-4 * step * slope)
                        else:
                            gn_try = np.sqrt(self.dot(G_new, self.H0inv * G_new))
                            ok = (gn_try <= 1.2 * gn) or (step <= 0.25)
                        if ok:
                            accepted = True
                            break
                        step *= 0.5
                    if accepted or not S:
                        break
                    S, Y = [], []
                    p = -self.H0inv * G
                    slope = self.dot(G, p)
                if not accepted:
                    warnings.warn("MAPLensing.run: line search failed (inaccurate Wiener filter? check info['cg'] and "
                                  "cg_tol, or lower lmax_unl); stopping", RuntimeWarning, stacklevel=2)
                    break
                s_, y_ = phi_new - phi, G_new - G
                sy = self.dot(s_, y_)
                if sy > 1e-10 * np.sqrt(self.dot(s_, s_) * self.dot(y_, y_)):
                    S.append(s_)
                    Y.append(y_)
                    if len(S) > lbfgs_m:
                        S.pop(0)
                        Y.pop(0)
                phi, J, G, aux = phi_new, J_new, G_new, aux_new
                phis.append(phi)
                gn = np.sqrt(self.dot(G, self.H0inv * G))
                info.append(dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_converged=aux["cg"]["converged"], step=step,
                                 seconds=time.time() - t0, mf_cg_bad=aux.get("mf", {}).get("cg_bad", 0)))
                if verbose:
                    print(f"iter {it + 1}: J = {J:.10e}, |g| = {gn / g0:.3e}, step = {step}, cg = {aux['cg']['iters']}")
                if callback is not None and callback(phi, info[-1]) is True:
                    break
                if gn <= grad_tol * g0:
                    break
        _warn_cg("MAPLensing.run: the Wiener filter of the data", sum(not i["cg_converged"] for i in info),
                 len(info), "accepted evaluations (J and its gradient are then inaccurate)")
        if self.mf == "mc":
            _warn_cg("MAPLensing.run: the Wiener filter of the mean-field simulations",
                     sum(i.get("mf_cg_bad", 0) for i in info), len(info) * mc_mf.n_sims,
                     "simulation solves of accepted evaluations")
        return MAPResult(phi=phis, xwf=aux["xwf"], xbar=aux["xbar"], info=info, solver=self, mf0=mf0, mf_qe=mf_qe)
