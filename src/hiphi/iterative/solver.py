"""
Maximum a posteriori (MAP) lensing reconstruction (Hirata & Seljak 2003; Carron & Lewis 2017): minimizes

    J(phi) = (1/2) d^T Cov(phi)^-1 d + (1/2) ln det Cov(phi) + (1/2) phi^T Cpp^-1 phi,

(with other tracers of the lenses, phi in the prior becomes phi - mu and Cpp its conditional power: hiphi.tracers), with
Cov(phi) = P B D(phi) C D(phi)^T B^T P^T + N_pix and C the unlensed CMB covariance, on the full sky
(CurvedLensingOp) or a periodic flat box (FlatLensingOp), for either isotropic harmonic noise (IsotropicNoise,
default from Experiment) or masked/anisotropic pixel noise (CurvedPixelNoise / FlatPixelNoise).  With curl=True,
jointly optimizes the lensing gradient and curl potentials (phi, Omega) with an additional curl prior
(1/2) Omega^T Coo^-1 Omega and curl mean field.

Mean-field options for g^MF(phi) = grad (1/2) ln det Cov(phi):
  * "analytic" (default for isotropic noise): gradient of the average of (1/2) ln det Cov(phi) over lenses with the
    power spectrum of phi (meanfield.MeanFieldFunctional), which is R_L[C^phiphi of phi] phi_LM: exact to linear
    order in phi, and good to a few per cent of simulations at the phi of a MAP estimate;
  * "linear": R^MF phi with the phi = 0 response (plus g^MF(0) for pixel noise), several times too large at the true phi for deep polarization data;
  * "hybrid" (default for pixel noise): Monte Carlo g^MF(0) computed once at phi = 0 (signal-only with isotropic
    control variate) plus the "analytic" finite-phi term for the mean depth of the observed area and the power of phi
    per observed area;
  * "mc0": constant Monte Carlo g^MF(0) alone;
  * "mc": exact phi-dependent Monte Carlo mean field at every iteration with common random numbers;
  * "none": zero mean field.

Minimized by L-BFGS with a diagonal initial metric using R^F + Cpp^-1 + R^MF, floored at half
of R^F + Cpp^-1. Pixel noise uses the observed-sky Fisher and mean-field responses. The solver uses backtracking line search, and optional Eisenstat-Walker adaptive Wiener-filter tolerance
(loose early, tightened to cg_tol as the gradient norm drops); each evaluation is a warm-started Wiener filter
(wiener.py) and one quadratic gradient (operators.grad_qd).
"""
import copy
import os
import time
import warnings
import weakref
from dataclasses import dataclass, field

import numpy as np

from .. import config
from .. import spectra as _spectra
from ..estimators import _check_psd
from ..flatsky import maps as _fm
from ..flatsky.maps import _interp, _interp_matrix, annular_power
from ..maps import CapGrid, GLGrid, alm_power, gaussian_alm, packed_index, ring_adjoint, ring_synthesis, truncate_alm
from ..reconstruction import _check_input_spectra, norm_factor
from .flatband import Band
from .flatstrip import _depth_range, strip_axes, strip_footprint_ok
from .harmonic import FIELDS, PerMode
from .meanfield import MCMeanField, MeanFieldError, MeanFieldFunctional, _stream, mc_mean_field, mf_response_curved, mf_response_flat
from .noise import IsotropicNoise, PatchPixelNoise, enclosing_circle
from .operators import CapLensingOp, CurvedLensingOp, FlatLensingOp, _cut
from .saved import SavedSteps, _stored, _write_npz, check_signature
from .wiener import WienerFilter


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


def _is_default(seed):
    return isinstance(seed, str) and seed == "default"


def _same_seed(seed, old):
    """Whether simulations with `seed` (or by default) are those with the seed `old` of an earlier run"""
    if _is_default(seed):
        return True
    if any(s is None or isinstance(s, (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence)) for s in (seed, old)):
        return False                                               # (new random numbers, or not known)
    return np.array_equal(seed, old)


@dataclass
class MAPResult:
    """Result of MAPLensing.run:
      phi: list of estimates at each iteration (phi[0] = 0; with init="qe" or "newton", phi[1] is the starting point
        and phi[2:] are the L-BFGS iterates; with init="zero", phi[1:] are the L-BFGS iterates);
      xwf, xbar: final Wiener-filtered unlensed CMB and inverse-variance-filtered lensed residual (stacked used
        fields; unpack to (T, E, B) with solver.wf.unstack);
      info: per-iteration dicts with keys J, gnorm, cg, cg_tol, cg_converged, step, seconds, mf_cg_bad (unconverged
        mean-field simulation solves with mf="mc");
      mf0, mf_qe: phi = 0 MAP and QE mean-field estimates used (when applicable; may be passed to subsequent runs
        to avoid recomputing them);
      Omega: list of curl potential estimates per iteration when solver.curl=True (None otherwise);
      mf0_split: half-ensemble split (mf0_a, mf0_b) of the phi = 0 MC mean field when computed with mf_sims >= 2
        (enables zero-extra-solve mean-field noise bias subtraction in power spectra);
      mf0_n: number of simulations in mf0 when computed here (the halves of mf0_split use 2 (mf0_n // 2));
      converged: whether the gradient reached grad_tol times its value at phi = 0."""
    phi: list
    xwf: np.ndarray
    xbar: np.ndarray
    info: list = field(default_factory=list)
    solver: object = None
    mf0: np.ndarray = None
    mf_qe: np.ndarray = None
    Omega: list = None
    mf0_split: tuple = None
    mf0_n: int = None
    mf0_key: tuple = None                                          # (n_sims, seed, method, tolerance, cg_maxiter if it was reached) of the mean-field simulations
    converged: bool = None

    def save(self, file):
        """Write this result to file (.npz), for MAPLensing.load_result of the same solver, e.g. in another process (to
        calibrate, or to continue it with init=).  With run(keep_steps=False) only the last estimate is kept, and written."""
        out = dict(info=self.info, converged=self.converged, mf0_n=self.mf0_n, mf0_key=self.mf0_key, n_phi=len(self.phi))
        arrays = dict(xwf=self.xwf, xbar=self.xbar, mf0=self.mf0, mf_qe=self.mf_qe, mf0_split=self.mf0_split)
        for name, steps in (("phi", self.phi), ("Omega", self.Omega)):
            for i, a in enumerate(steps or []):
                arrays[f"{name}_{i}"] = a
        _write_npz(file, self.solver, "MAPResult", out, arrays)

    def mf_noise_fraction(self, edges):
        """Power of the Monte Carlo noise of the phi = 0 mean field in the final estimate, as a fraction of the power of the estimate, in
        the bands of MAPLensing.band_power, from the two halves of its simulations (mf0_split): (mean L, fraction), or None without
        them.  It is that of the first order in the noise with the diagonal Hessian of the solver, which can be too small
        below L of about 200 on a mask, and does not include errors of the noise model (for these compare the mean of the
        estimates of several simulations with their scatter).  See mf_noise_bias for the bias of a spectrum."""
        if self.mf0_split is None:
            return None
        mp = self.solver
        a, b = (m[0] if mp.curl else m for m in self.mf0_split)
        n = self.mf0_n or 2
        L, noise = mp.band_power(0.5 * np.sqrt(2 * (n // 2) / n) * mp.H0inv * (a - b), None, edges)
        with np.errstate(divide="ignore", invalid="ignore"):
            return L, noise / mp.band_power(self.phi[-1], None, edges)[1]

    def _estimate(self, step, curl=False):
        """phi[step], or Omega[step]"""
        a = (self.Omega if curl else self.phi)[step]
        if a is None:
            raise ValueError(f"the estimate of step {step} was not kept: run with keep_steps=True")
        return a

    def normalized(self, W=None, step=-1, norm="kappa", field="lens"):
        """phi[step] / W (or Omega[step] / W when field='curl'; W per multipole L, an object with W, or by default, for the
        last step only, MAPLensing.expected_response; zero where W = 0): an estimate with unit response, whose error power is the
        reconstruction noise.  The default is within a few per cent of the response measured in simulations for
        lmax >= 1500.  For EB at lmax 1000 with 1.4-4.2 muK-arcmin polarization noise the response is within 6% of it for
        L < 700 and 10% up to L = 1000 (0.7 muK-arcmin: 14% below it at L = 700-1000), and at lmax 500 within 10%: measure W on simulations if
        that is not enough (MAPLensing.empirical_response).
        It needs the isotropic noise of an Experiment; otherwise give W.
        These numbers are for the default mean field; see expected_response for others.
        norm: "kappa" (default: times L(L+1)/2, comparable to the defaults of IterativeLensing.N0 / N1), "phi" or
        "deflection" (times sqrt(L(L+1)))."""
        if field == "lens":
            arr = self._estimate(step)
        elif field == "curl":
            if self.Omega is None:
                raise ValueError("field='curl' requires a curl=True MAPLensing run (or use res.delensed_curl())")
            arr = self._estimate(step, curl=True)
        else:
            raise ValueError("field must be 'lens' or 'curl'")
        if W is None:
            if field == "curl":
                raise ValueError("the default W is that of the lensing potential: give W for the curl")
            if arr is not self.phi[-1]:
                raise ValueError("the default W is that of the final estimate: give W for other steps (for the quadratic "
                                 "estimator phi[1], MAPLensing.forecast().Ws[1])")
            if len(self.phi) < 3 and not self.converged:
                raise ValueError("the default W is that of a converged estimate, but this run has no MAP iterations (n_iter)")
            if self.solver._W is None:
                self.solver._W = self.solver.expected_response()
            W = self.solver._W
        out = self.solver._per_L_divide(arr, np.asarray(getattr(W, "W", W)))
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
        om = None if self.Omega is None else self._estimate(step, curl=True)
        return mp.op.forward(mp.op.deflection(self._estimate(step), om), None, e, None)[2]

    def delensed_curl(self, step=-1, R_curl=None, norm="kappa", it=None):
        """Single-step delensed curl estimate g^QD_Omega(phi[step]; xbar, xwf) / R_curl at the final step only, with no extra Wiener-filter
        cost (available for both curl=False and curl=True runs as a null test).  R_curl defaults to the analytic
        unlensed-filter curl response (note: at deep polarization, internal delensing suppresses the amplitude of
        this single-step curl gradient relative to a joint curl=True MAP run)."""
        if self.phi[step] is not self.phi[-1]:
            raise ValueError("only the final Wiener solution is retained, so use the final step")
        mp = self.solver
        om = None if self.Omega is None else self.Omega[step]
        st = mp.op.deflection(self.phi[step], om)
        _, gc = mp.op.grad_qd(st, mp.wf.unstack(self.xbar), mp.wf.unstack(self.xwf), mp.Lmax)
        if R_curl is None:
            from .debias import map_response
            R_curl = map_response(mp, it=it, curl=True, unl_filter=True)
        out = mp._per_L_divide(gc, np.asarray(R_curl, float))
        if norm != "phi":
            out = out * mp._norm_scale(norm)
        return out

    def rdn0(self, data=None, **kw):
        """Realization-dependent MAP noise bias for this MAPResult; delegates to solver.rdn0(self, data, **kw)."""
        return self.solver.rdn0(self, data=data, **kw)

    def split_half_mf(self, data, **kw):
        """Warm-started split-half MAP solves `(res_a, res_b)` from `self.mf0_split`; delegates to solver.split_half_mf."""
        return self.solver.split_half_mf(self, data, **kw)

    def mf_noise_bias(self, W=None, **kw):
        """Split-half MC mean-field noise bias for this MAPResult; delegates to solver.mf_noise_bias."""
        return self.solver.mf_noise_bias(self, W=W, **kw)

    def debiased_spectrum(self, W=None, rdn0=None, n1=None, mf_bias="auto", **kw):
        """Debiased lensing power spectrum from this MAPResult; delegates to solver.debiased_spectrum."""
        return self.solver.debiased_spectrum(self, W=W, rdn0=rdn0, n1=n1, mf_bias=mf_bias, **kw)


class _SavedMAPResult(MAPResult):
    """A MAPResult in a file of MAPResult.save, with its arrays read when they are used"""

    def __init__(self, file, solver):
        self._file, self.solver, self._held = os.path.abspath(file), solver, weakref.WeakValueDictionary()
        with np.load(self._file) as f:
            meta = check_signature(f, solver, "MAPResult", file)
            names = set(f.files)
        self.info, self.converged, self.mf0_n = meta["info"], meta["converged"], meta["mf0_n"]
        self.mf0_key = None if meta["mf0_key"] is None else tuple(meta["mf0_key"])
        self.phi = SavedSteps(self, "phi", meta["n_phi"], names)
        self.Omega = SavedSteps(self, "Omega", meta["n_phi"], names) if solver.curl else None

    def __repr__(self):
        return f"<MAPResult in {self._file}>"

    def __reduce__(self):
        return type(self), (self._file, self.solver)

    def _read(self, name):
        a = self._held.get(name)
        if a is None:
            with np.load(self._file) as f:
                a = _stored(f, name)
            if isinstance(a, np.ndarray):                          # (the same object while it is in use)
                self._held[name] = a
        return a

    xwf = property(lambda self: self._read("xwf"))
    xbar = property(lambda self: self._read("xbar"))
    mf0 = property(lambda self: self._read("mf0"))
    mf_qe = property(lambda self: self._read("mf_qe"))
    mf0_split = property(lambda self: self._read("mf0_split"))


def _warn_mf_noise(res):
    """Warn when the Monte Carlo noise of the mean field is more than 5% of the power of the estimate in a band at L >= 10 (or half
    of a smaller Lmax)"""
    top = res.solver.Lmax + 1
    edges = np.unique(np.append(np.geomspace(min(10, top / 2), top, 7).astype(int), top))
    r = res.mf_noise_fraction(edges)
    frac = np.zeros(1) if r is None else np.where(np.isfinite(r[1]), r[1], 0)       # (empty bands, or phi = 0)
    k = int(np.argmax(frac))
    if frac[k] <= 0.05:
        return
    warnings.warn(f"MAPLensing.run: the noise of the mean field from {res.mf0_n} simulations is {frac[k]:.0%} of the power "
                  f"of the estimate at L = {edges[k]}-{edges[k + 1] - 1}: raise mf_sims (the noise power goes as 1 / mf_sims)", RuntimeWarning, stacklevel=3)


def _warn_cg(what, n_bad, n, of="solves"):
    """Warn when n_bad of n conjugate-gradient solves stopped at cg_maxiter before reaching cg_tol."""
    if n_bad:
        warnings.warn(f"{what} did not reach cg_tol in {n_bad} of {n} {of}: raise cg_maxiter, or try another "
                      "cg_method / prec if they were set by hand (docs/wiener_filter.md lists the regimes that do not "
                      "converge)", RuntimeWarning, stacklevel=3)


def _lens_power(spec, Lmax):
    """A copy of C^phiphi to Lmax, checked at all L >= 1"""
    pp = np.array(spec["pp"], float)[:Lmax + 1]
    bad = np.flatnonzero(~(np.isfinite(pp) & (pp >= 0))[1:])
    if len(bad):
        raise ValueError(f"spec['pp'] is negative or not finite at L = {1 + bad[0]}")
    return pp


def _observed_weight(noise):
    """Weight M of the lenses in the analytic mean field, with M^2 the inverse variance relative to its mean over the observed
    area (_eff_ninv_and_fsky): 0 where there are no data, and 1 everywhere for a uniform depth.  The mean of M^2 is the
    effective sky fraction.  From the polarization where there is some, as the large negative mean-field responses are of its data."""
    ninv = None if noise.ninv_P is None else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])
    if ninv is None or not np.any(ninv > 0):
        ninv = noise.ninv_T
    area = noise.wpix if hasattr(noise, "wpix") else noise.dx2
    w = ninv / area
    return np.sqrt(w * np.sum(ninv) / np.sum(ninv * w))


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
    Lmax: largest multipole of phi (default lmax of the data).  Lenses beyond it are left out of the model and bias
      the estimate: about 5% in power at L = 200-400 for EB with lmax = Lmax = 1000, and more for smaller Lmax, so take
      Lmax of about 2000 for lmax of 1000 or less (simulate() draws lenses to Lmax only, and does not show it);
    lmax_unl: band of the unlensed CMB (default lmax + 500, within the spectra).  Polarization needs that margin: with
      lmax_unl = lmax the power is 1.4 times too large at L > lmax / 2 for EB at lmax 1000 (T changes by 2%);
    sky: "full" (default when noise is omitted), or "flat" with n (pixels per side) and box (side in radians);
      inferred from `noise` when a pixel noise model is given;
    mf: mean-field mode: "auto" (default: "analytic" for isotropic noise, "hybrid" for pixel noise), "analytic"
      (isotropic noise; finite-phi response), "linear" (phi = 0 response; for pixel noise with the MC g^MF(0)),
      "hybrid" (MC g^MF(0) + the finite-phi analytic term), "mc0" (constant MC g^MF(0)), "mc" (phi-dependent MC with common
      random numbers) or "none";
    band: band of the grid of the lensing operator (default lmax + lmax_unl + Lmax, which keeps the remapped field
      free of aliasing to first order in the deflection: see CurvedLensingOp);
    cg_method: Wiener-filter solver: "auto" (default), "whitened", "data", "delens", or (pixel noise) "dual_fcg";
    prec, chol_max: preconditioner mode ("auto", "iso", "twolevel", "multigrid", "ring", "tiles" or, for cap, "cap"; pixel noise only) and
    coarse low-l block cap (WienerFilter; on the flat sky prec does not change "dual_fcg", apart from "iso");
    ring_lmax: highest multipole of the curved-sky ring blocks or tiles
    (WienerFilter; default all multipoles with peak C_l/N_l > 2);
    curl: if True, jointly reconstruct the gradient and curl potentials (phi, Omega), for the deflection
      grad phi + (-d_y Omega, d_x Omega) (the sign convention of healpy and lenspyx: see estimators.quadratic);
    cloo: curl prior spectrum C^OmegaOmega_L when curl=True (1D array to Lmax, or scalar multiple of C^phiphi;
      default spec["oo"] if present and nonzero, else C^phiphi);
    cap: for a small patch around the north pole (full sky and a pixel noise model): True, or the radius (radians) of a cap that
      contains the observed pixels with a margin.  The lensing operator then works on that cap alone (CapLensingOp), which
      is much faster and gives the same reconstruction (no flat-sky approximation).  True takes the observed pixels and a margin for
      the width of the beam and the cut at lmax (3 degrees at lmax = 1000 and 1.5 at 2000 for a small beam);
    tracers: a hiphi.LensingTracers, the spectra of other tracers of the lenses (galaxies, CIB, an independent lensing reconstruction), whose
      maps are then given to run(tracer_maps=...).  The prior of the lenses becomes that given the tracers.  They must cover the area of the
      CMB data and be independent of the unlensed CMB and its noise."""

    def __init__(self, exp=None, fields=None, spec=None, Lmax=None, lmax_unl=None, sky=None, n=None, box=None,
                 mf="auto", epsilon=1e-7, band=None, nthreads=None, cg_method="auto", noise=None, prec="auto",
                 chol_max=400, ring_lmax=None, curl=False, cloo=None, cap=None, tracers=None):
        if noise is not None:
            if fields is None:
                fields = noise.fields
            elif fields != noise.fields:
                raise ValueError(f"fields={fields!r} does not match noise.fields={noise.fields!r}")
        elif fields is None:
            fields = "TEB"
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        if mf not in ("auto", "analytic", "linear", "hybrid", "mc0", "mc", "none"):
            raise ValueError("mf must be 'auto', 'analytic', 'linear', 'hybrid', 'mc0', 'mc' or 'none'")
        if noise is None and exp is None:
            raise ValueError("need either exp or a pixel noise model")
        if isinstance(noise, IsotropicNoise):
            expected = "flat" if isinstance(noise.op, FlatLensingOp) else "full"
            if sky is not None and sky != expected:
                raise ValueError("sky incompatible with IsotropicNoise")
            sky = expected
            if sky == "flat":
                if ((n is not None and n != noise.op.n) or (box is not None and box != noise.op.box)):
                    raise ValueError("flat geometry incompatible with IsotropicNoise")
                n, box = noise.op.n, noise.op.box
        if sky is None:
            sky = getattr(noise, "sky", "full") if noise is not None else "full"
        elif noise is not None and not noise.is_isotropic and getattr(noise, "sky", sky) != sky:
            raise ValueError(f"sky={sky!r} does not match noise.sky={noise.sky!r}")
        if sky == "flat" and noise is not None and not noise.is_isotropic:
            n = noise.n if n is None else int(n)
            box = noise.box if box is None else float(box)
            if n != noise.n or not np.isclose(box, noise.box, rtol=1e-12, atol=0.0):
                raise ValueError(f"(n, box)=({n}, {box}) does not match FlatPixelNoise ({noise.n}, {noise.box})")
        if sky == "full" and (n is not None or box is not None):
            raise ValueError("n and box are for a flat sky: give sky='flat'")
        if sky == "flat" and ring_lmax is not None:
            warnings.warn("ring_lmax has no effect on the flat sky", UserWarning, stacklevel=2)
        if sky == "flat" and getattr(getattr(noise, "op", noise), "shift", 0.5) != 0.5:
            raise ValueError("MAPLensing currently requires shift=0.5 throughout")
        used_T, used_P = "T" in fields, "E" in fields
        if noise is not None:
            self.lmax = int(noise.lmax_dat)
        else:
            self.lmax = max(exp.lmax_T if used_T else 0, exp.lmax_P if used_P else 0)
        ld = self.lmax
        if spec is None:
            ls_need = max(ld + 2500, 2 * ld, int(Lmax or 0), int(lmax_unl or 0))
            spec = _spectra.camb_spectra(ls_need)
        self.spec = spec = _check_input_spectra(spec, ld)
        keys = [p + k for p in ("unl_", "len_") for k in ("TT", "EE", "TE")] + ["pp"]     # (for any fields, as Reconstruction)
        if any(k not in spec for k in keys):
            raise KeyError(f"the spectra have no {', '.join(k for k in keys if k not in spec)}")
        ends = {k: np.size(spec[k]) - 1 for k in keys + [k for k in ("len_BB", "unl_BB") if k in spec]}
        nspec = min(v for k, v in ends.items() if k.startswith("unl_"))
        self.lmax_unl = int(lmax_unl) if lmax_unl is not None else min(ld + 500, nspec)
        if lmax_unl is None and used_P and nspec < ld + 500:
            warnings.warn(f"the spectra end at {nspec}: lmax_unl is cut from lmax + 500 = {ld + 500} to that, which biases "
                          "polarization reconstructions at high L (give longer spectra)", UserWarning, stacklevel=2)
        self.Lmax = int(Lmax) if Lmax is not None else ld
        lu, Lmax = self.lmax_unl, self.Lmax
        if lu < ld:
            raise ValueError(f"need lmax_unl = {lu} >= lmax = {ld}")
        for k, v in ends.items():
            need, name = (Lmax, "Lmax") if k == "pp" else (lu, "lmax_unl") if k.startswith("unl_") else (ld, "lmax")
            if v < need:
                raise ValueError(f"spec[{k!r}] ends at {v} < {name} = {need}")
        self.exp, self.fields, self.sky = exp, fields, sky
        self._mf_cache = {}
        self._file_signature = None
        self.prec, self.chol_max = prec, int(chol_max)
        self.ring_lmax = ring_lmax
        self.curl = bool(curl)
        self.nthreads = nthreads or config.NTHREADS
        self.C = _spectra.teb_matrix(lu, np.asarray(spec["unl_TT"], float)[:lu + 1],
                                     np.asarray(spec["unl_EE"], float)[:lu + 1],
                                     np.asarray(spec["unl_BB"], float)[:lu + 1] if "unl_BB" in spec else np.zeros(lu + 1),
                                     np.asarray(spec["unl_TE"], float)[:lu + 1])
        _check_psd(self.C[2:])
        clpp = _lens_power(spec, Lmax)
        clpp[0] = 0.0                                              # monopole has no deflection
        self.tracers = tracers
        rho2 = np.zeros(Lmax + 1) if tracers is None else tracers.rho2(clpp)
        if band is None:
            band = ld + lu + Lmax
        if cap is not None and cap is not False and sky != "full":
            raise ValueError("cap is for sky='full'")
        if sky == "full":
            radius, taper = self._cap_radius(cap, noise)
            if radius is None:
                self.op = CurvedLensingOp(ld, lu, band=band, epsilon=epsilon, nthreads=self.nthreads)
            else:
                self.op = CapLensingOp(ld, radius, lu, band=band, epsilon=epsilon, nthreads=self.nthreads, taper=taper)
        elif sky == "flat":
            if n is None or box is None:
                raise ValueError("sky='flat' needs n and box")
            self._check_grid(n, box, max(ld, lu, Lmax), "lmax, lmax_unl and Lmax")
            self.op = FlatLensingOp(n, box, ld, lu, band=band, epsilon=epsilon, nthreads=self.nthreads)
        else:
            raise ValueError("sky must be 'full' or 'flat'")

        # Build or attach NoiseModel
        self._noise_from_exp, self._W = noise is None, None
        if noise is None:
            NT, NP = exp.noise(ld, fields=fields)
            l = np.arange(ld + 1)
            Ninv = np.zeros((ld + 1, 3, 3))
            if used_T:
                ok = (l >= max(exp.lmin, 2)) & (l <= exp.lmax_T)
                if not np.all(NT[ok] > 0):
                    raise ValueError("MAP needs positive T noise on the data band")
                Ninv[ok, 0, 0] = 1 / NT[ok]
            if used_P:
                ok = (l >= max(exp.lmin_pol, 2)) & (l <= exp.lmax_P)
                if not np.all(NP[ok] > 0):
                    raise ValueError("MAP needs positive P noise on the data band")
                Ninv[ok, 1, 1] = Ninv[ok, 2, 2] = 1 / NP[ok]
            noise = IsotropicNoise(self.op, Ninv, fields)
        self.noise = noise
        if mf == "auto":
            mf = "analytic" if noise.is_isotropic else "hybrid"
        if mf == "analytic" and not noise.is_isotropic:
            raise ValueError("mf='analytic' needs isotropic noise; use 'hybrid', 'mc' or 'linear'")
        self.mf = mf
        # modes with a constant term, the mean field at phi = 0 of a mask or varying depth
        self._mf_const = mf in ("hybrid", "mc0") or (mf == "linear" and not noise.is_isotropic)

        Ninv_full = noise.mean_Ninv_spec("full")
        Ninv_obs = noise.mean_Ninv_spec("obs")
        self.Ninv = Ninv_full
        self.F0 = _iso_inv_cov(self.C, Ninv_full, fields)
        F0_obs = self.F0 if noise.is_isotropic else _iso_inv_cov(self.C, Ninv_obs, fields)
        # mean-field response of a potential confined to the observed area: the depth of that area, and the power of
        # phi per observed area (fsky_eff; a phi spread over the masked sky would respond as fsky_eff times this)
        if not noise.is_isotropic and mf in ("linear", "hybrid"):
            from .debias import _eff_ninv_and_fsky
            Ninv_mf, fsky_eff = _eff_ninv_and_fsky(noise)
            pol = Ninv_mf[:, 2, 2] > 0
            if np.any(pol):                                            # the finite-phi term is of the B data alone
                fsky_eff = float(np.max(Ninv_full[pol, 2, 2] / Ninv_mf[pol, 2, 2]))
            part = fsky_eff < 0.999
            if part:
                self._mf_fsky = fsky_eff
            else:
                Ninv_mf, self._mf_fsky = Ninv_full, 1.0
        else:
            part = False
            Ninv_mf, self._mf_fsky = Ninv_full, 1.0
        F0_mf = self.F0 if noise.is_isotropic else _iso_inv_cov(self.C, Ninv_mf, fields)

        if sky == "full":
            Rmf, _, RF_full = mf_response_curved(self.C, F0_mf, Lmax, fields)
            RF = RF_full if noise.is_isotropic else mf_response_curved(self.C, F0_obs, Lmax, fields)[2]
            lidx = packed_index(Lmax)[0]
            keep = (lidx >= 1) & (clpp[lidx] > 0)
            per = lambda a: np.where(keep, np.asarray(a)[lidx], 0.0)
            self._lidx = lidx
        else:
            Rmf, _, RF_full = mf_response_flat(self.op, self.C, F0_mf, fields, Ninv=Ninv_mf)
            RF = RF_full if noise.is_isotropic else mf_response_flat(self.op, self.C, F0_obs, fields, Ninv=Ninv_obs)[2]
            t = self.op.t
            cpp_t = _interp(clpp, t, band=True)
            keep = self.op.band_phi(Lmax) & (t >= 0.5) & (cpp_t > 0)
            per = lambda a: np.where(keep, a, 0.0)
        self.keep = keep
        self._tracer_model = None if tracers is None else self._tracer_matrices(clpp)
        if tracers is not None:                                    # power of the lenses given the tracers
            cpp_mode = self._tracer_modes(self._tracer_model["var"])
        else:
            cpp_mode = per(clpp) if sky == "full" else np.where(keep, cpp_t, 0.0)
        self.prior = np.where(keep, 1.0 / np.where(keep, cpp_mode, 1.0), 0.0)
        self.RF = per(RF)
        # Where part of the sky is not observed (or depth is non-uniform), the analytic mean field is that of the observed part
        # of kappa (_observed_part): in an unobserved or shallow area, where the data do not balance a negative R^MF, it can
        # exceed the prior (low L of deep polarization), and phi would grow without limit
        self._mf_mask = _observed_weight(noise) if part and mf in ("linear", "hybrid") else None
        self._mf_obs_band = (None if self._mf_mask is None or sky == "full"
                             else noise.band if self.Lmax <= noise.lmax_dat
                             else Band((self.op.t < self.Lmax + 0.5) & ~self.op.nyq, self.nthreads))
        self._mf_grid = None
        self.Rmf = per(Rmf) if mf in ("analytic", "linear", "hybrid") else np.zeros_like(self.prior)
        # finite-phi correction to R^MF (a functional of the power spectra of phi and Omega)
        self._mf_fun, Rh, Rh_c = None, self.Rmf, None
        if mf in ("analytic", "hybrid"):
            fun = MeanFieldFunctional(self.C, Ninv_mf, Lmax, fields)
            if fun.active:
                self._mf_fun = fun
                if sky == "flat":                                      # linear interpolation in t = |L| - shift
                    self._mf_band = self.op.band_phi(Lmax) & (self.op.t >= 0.5)
                    tc = np.clip(self.op.t[self._mf_band], 0, Lmax)
                    i = np.minimum(np.floor(tc).astype(np.int64), max(Lmax - 1, 0))
                    self._mf_interp = (i, tc - i)
                # response at the expected power W C^phiphi of the estimate, for the initial Hessian
                rf = RF_full if sky == "full" else mf_response_curved(self.C, F0_mf, Lmax, fields)[2]
                x = clpp * np.maximum(rf, 0) + rho2 / (1 - rho2)
                _, dR, Rh_c = fun(clpp * x / (1 + x), np.zeros(Lmax + 1) if curl else None)
                Rh = self.Rmf + self._mf_modes(dR)
        # initial inverse Hessian: Fisher response, prior and the curvature R^MF of the analytic mean-field term (left
        # out, full L-BFGS steps overshoot where R^MF is comparable to R^F, e.g. deep polarization at high L), floored
        # at half the Fisher-plus-prior curvature where R^MF < 0
        H0 = self.RF + self.prior
        self.H0inv = np.where(keep, 1.0 / (np.maximum(H0 + Rh, 0.5 * H0) + ~keep), 0.0)

        # Optional joint curl block
        if self.curl:
            if cloo is None:
                if "oo" in spec and np.any(np.asarray(spec["oo"], float)[1:Lmax + 1] > 0):
                    cloo_arr = np.asarray(spec["oo"], float)[:Lmax + 1].copy()
                else:
                    cloo_arr = clpp.copy()
            elif np.ndim(cloo) == 0:
                if float(cloo) <= 0:
                    raise ValueError("scalar cloo multiplier must be > 0")
                cloo_arr = float(cloo) * clpp
            else:
                cloo_arr = np.asarray(cloo, float)[:Lmax + 1].copy()
                if len(cloo_arr) < Lmax + 1:
                    raise ValueError(f"cloo ends at L = {len(cloo_arr) - 1} < Lmax = {Lmax}")
            if (cloo_arr.shape != (Lmax + 1,) or not np.all(np.isfinite(cloo_arr))
                    or np.any(cloo_arr < 0)):
                raise ValueError("need a finite, non-negative curl prior through Lmax")
            cloo_arr[0] = 0.0
            self.cloo = cloo_arr
            if sky == "full":
                Rmf_c, _, RF_c_full = mf_response_curved(self.C, F0_mf, Lmax, fields, curl=True)
                RF_c = RF_c_full if noise.is_isotropic else mf_response_curved(self.C, F0_obs, Lmax, fields, curl=True)[2]
                RF_c_mode = np.asarray(RF_c)[lidx]
                keep_c = (lidx >= 1) & (cloo_arr[lidx] > 0) & (RF_c_mode > 0)
                per_c = lambda a: np.where(keep_c, np.asarray(a)[lidx], 0.0)
                coo_mode = per_c(cloo_arr)
            else:
                Rmf_c, _, RF_c_full = mf_response_flat(self.op, self.C, F0_mf, fields, Ninv=Ninv_mf, curl=True)
                RF_c = RF_c_full if noise.is_isotropic else mf_response_flat(
                    self.op, self.C, F0_obs, fields, Ninv=Ninv_obs, curl=True)[2]
                coo_t = _interp(cloo_arr, self.op.t, band=True)
                keep_c = self.op.band_phi(Lmax) & (self.op.t >= 0.5) & (coo_t > 0) & (RF_c > 0)
                per_c = lambda a: np.where(keep_c, a, 0.0)
                coo_mode = np.where(keep_c, coo_t, 0.0)
            self.keep_curl = keep_c
            self.prior_curl = np.where(keep_c, 1.0 / np.where(keep_c, coo_mode, 1.0), 0.0)
            self.RF_curl = per_c(RF_c)
            self.Rmf_curl = per_c(Rmf_c) if mf in ("analytic", "linear", "hybrid") else np.zeros_like(self.prior_curl)
            H0c = self.RF_curl + self.prior_curl
            Rh_c = self.Rmf_curl + (0 if Rh_c is None else self._mf_modes(Rh_c, keep_c))
            self.H0inv_curl = np.where(keep_c, 1.0 / (np.maximum(H0c + Rh_c, 0.5 * H0c) + ~keep_c), 0.0)
        else:
            self.cloo = None
            self.keep_curl = self.prior_curl = self.RF_curl = self.Rmf_curl = self.H0inv_curl = None

        Clen = _spectra.matrices(spec, ld, response="len")[0]
        self._Clen_dat = Clen
        if not noise.is_isotropic:
            wf_prec = prec
            Ninv_peak = noise.max_Ninv_spec(ld)
            depth_low, top = _depth_range(noise)
            snrs_cut, snrs_max = [], []
            for used, i in ((used_T, 0), (used_P, 1)):
                nz = np.flatnonzero(Ninv_peak[:, i, i] > 0)
                if used and len(nz):
                    s = Clen[nz, i, i] * Ninv_peak[nz, i, i] * top[i]       # not that of a few much deeper pixels
                    snrs_cut.append(float(s[-1]))
                    snrs_max.append(float(np.max(s)))
            snr_cut = max(snrs_cut) if snrs_cut else 0.0
            snr_max = max(snrs_max) if snrs_max else 0.0
            shallow = snr_cut <= 15.0 and snr_max <= 1e4
            if isinstance(self.op, CapLensingOp) and prec == "auto" and cg_method in ("auto", "dual_fcg"):
                from .caprings import cap_preconditioner
                patch_prec = cap_preconditioner(noise, Clen, fields)       # (kept until the filter below takes the same object)
                if patch_prec is not None:
                    wf_prec = "cap"
            if wf_prec == "cap" and cg_method == "auto":
                cg_method = "dual_fcg"
            if isinstance(noise, PatchPixelNoise) and (wf_prec != "cap" or cg_method != "dual_fcg"):
                raise ValueError("PatchPixelNoise needs prec 'auto' or 'cap' and cg_method 'auto' or 'dual_fcg', and a patch within about "
                                 "25 degrees of its centre")
            if cg_method == "auto":
                healpix_over = getattr(noise, "nside", None) is not None and ld > 2 * int(noise.nside)
                if sky == "full" and prec in ("ring", "tiles") and not getattr(noise, "is_uniform", False):
                    cg_method = "dual_fcg"                                   # (the others do not use these blocks)
                elif fields == "EB":
                    if healpix_over and lu == ld:
                        cg_method = "whitened"
                    elif (sky == "full" and not healpix_over and not getattr(noise, "is_uniform", False)
                          and (snr_cut > 15.0 or snr_max > 1e4)):
                        cg_method = "dual_fcg"
                        if wf_prec == "auto":
                            wf_prec = "multigrid"
                    elif sky == "flat" and depth_low >= 0.01:
                        # every pixel observed, with depth varying by less than 100 in weight: the condition number
                        # with the isotropic preconditioner is at most that ratio (at phi = 0), at any S/N; 2 to 10
                        # times faster than "data" or "delens" in whole MAP runs
                        cg_method = "whitened"
                    elif (sky == "flat" and (snr_cut > 15.0 or snr_max > 1e5) and len(strip_axes(noise)) == 1
                          and strip_footprint_ok(noise, max_gap=2 * np.pi / ld / (box / n))):
                        cg_method = "dual_fcg"               # a cut along one direction: the strip blocks alone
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
                if noise.singular:
                    cg_method = "whitened"
            if cg_method not in ("data", "delens", "whitened"):
                raise ValueError("cg_method must be 'auto', 'data', 'delens' or 'whitened'")
            if noise.singular and cg_method != "whitened":
                raise ValueError("a combination of the fields is not measured: this needs cg_method 'auto' or 'whitened'")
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
        self.wf.default_method = self.cg_method

    # ---- helpers ------------------------------------------------------------------------------------------------
    def dot(self, a, b):
        """Real inner product on the solver's harmonic layout."""
        return self.op.dot(a, b)

    def _zero_phi(self):
        return np.zeros(self.keep.shape, complex)

    def _per_L_divide(self, phi, W):
        W = np.asarray(W, float)
        if W.ndim != 1 or len(W) < self.Lmax + 1 or not np.all(np.isfinite(W[:self.Lmax + 1])):
            raise ValueError(f"the response must be a one-dimensional array of finite values at all L = 0..Lmax = {self.Lmax} (zero where "
                             "modes are left out)")
        W = W[:self.Lmax + 1]
        if self.sky == "full":
            w = W[self._lidx]
        else:
            w = _interp(W, self.op.t, band=True)
        return np.where(w != 0, phi / np.where(w != 0, w, 1.0), 0)

    def _norm_scale(self, norm):
        L = self._lidx.astype(float) if self.sky == "full" else np.maximum(self.op.t, 0.0)
        return np.sqrt(norm_factor(L, norm))

    def band_power(self, a, b=None, edges=None):
        """Band powers of lensing coefficients in the layout of this solver (packed alm to Lmax or n x n Fourier grid:
        estimates res.phi[i], res.normalized(...), the input of simulate): the cross-power of a and b (default the
        power of a) averaged over the modes up to Lmax with edges[i] <= L < edges[i + 1].  Returns (mean L of the modes of each
        band, band power), with nan in empty bands (on an even flat grid without its Nyquist row and column); on the
        full sky, edges=None gives (L, spectrum) at every multipole."""
        a = np.asarray(a)
        b = a if b is None else np.asarray(b)
        if a.shape != self.keep.shape or b.shape != self.keep.shape:
            raise ValueError(f"expected lensing coefficients of shape {self.keep.shape}, not {a.shape} and {b.shape}")
        if self.sky == "flat":
            if edges is None:
                raise ValueError("the flat sky needs band edges")
            return annular_power(a, self.op.box, np.asarray(edges, float), b=b, shift=self.op.shift,
                                 lmax=self.Lmax)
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
        band_power, e.g. of an estimate with the input potential (its square compares with C^pp / (C^pp + N0 + N1) of forecast()).
        A normalization that varies with L changes the weights of the multipoles in a band: compare maps in the same one (e.g. both of
        phi, or both of kappa).  Returns (mean L, coefficient)."""
        Lc, pab = self.band_power(a, b, edges)
        paa, pbb = self.band_power(a, None, edges)[1], self.band_power(b, None, edges)[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            return Lc, pab / np.sqrt(paa * pbb)

    def _check_mf_layout(self, mf, name):
        """A precomputed mean field must match the solver: a (phi, Omega) pair when curl=True, else one array."""
        shape = self.keep.shape
        if self.curl:
            ok = isinstance(mf, (tuple, list)) and len(mf) == 2 and all(np.shape(m) == shape for m in mf)
        else:
            ok = np.shape(mf) == shape
        if not ok:
            raise ValueError(f"{name} does not match this solver (curl={self.curl}): expected "
                             + (f"a (phi, Omega) pair of arrays of shape {shape}" if self.curl else f"shape {shape}"))

    # Vector algebra over either phi (curl=False) or (phi, Omega) (curl=True)
    def _vdot(self, a, b):
        if self.curl:
            return self.dot(a[0], b[0]) + self.dot(a[1], b[1])
        return self.dot(a, b)

    def _vadd(self, a, b, scale=1.0):
        if self.curl:
            return (a[0] + scale * b[0], a[1] + scale * b[1])
        return a + scale * b

    def _vsub(self, a, b):
        if self.curl:
            return (a[0] - b[0], a[1] - b[1])
        return a - b

    def _vscale(self, a, scale):
        if self.curl:
            return (scale * a[0], scale * a[1])
        return scale * a

    def _vneg(self, a):
        return self._vscale(a, -1)

    def _vcopy(self, a):
        if self.curl:
            return (a[0].copy(), a[1].copy())
        return a.copy()

    def _vprecond(self, a):
        if self.curl:
            return (self.H0inv * a[0], self.H0inv_curl * a[1])
        return self.H0inv * a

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
    def rec0_curl(self):
        """Curl Reconstruction counterpart of rec0, used by isotropic qe_start when curl=True."""
        if getattr(self, "_rec0_curl", None) is None:
            if self.exp is None:
                raise ValueError("rec0_curl requires an Experiment")
            from ..reconstruction import Reconstruction
            if "grad_TT" in self.spec:
                self._rec0_curl = Reconstruction(self.exp, self.fields, curl=True, spec=self.spec, Lmax=self.Lmax)
            else:
                sp = dict(self.spec)
                for k in ("TT", "EE", "BB", "TE"):
                    if f"len_{k}" in sp:
                        sp[f"grad_{k}"] = sp[f"len_{k}"]
                self._rec0_curl = Reconstruction(self.exp, self.fields, curl=True, spec=sp, Lmax=self.Lmax,
                                                 weights="len", perp=False)
        return self._rec0_curl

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
                    and self.prec in ("multigrid", "ring", "tiles")
                    and not getattr(self.wf.M, "is_disjoint", False)):
                # share only the congruence wrapper, which maps vectors at lmax_unl to its lmax_dat factorization
                M_len = self.wf._get_ring_len()[1]
                if type(M_len).__name__ == "_CongruenceRingPrecond":
                    shared_M = M_len
            self._wf_qe = WienerFilter(self.op, C_len_u, fields=self.fields, noise=self.noise,
                                       prec=self.prec, chol_max=self.chol_max,
                                       ring_lmax=self.ring_lmax, _shared_M=shared_M)
            self._wf_qe.default_method = self._qe_method
        return self._wf_qe

    def _qe_norm_inv(self, curl=False):
        """(R^len_obs + 1/C^pp)^-1 per mode of phi (or curl when curl=True), for masked QE normalization."""
        attr = "_H_qe_inv_curl" if curl else "_H_qe_inv"
        if getattr(self, attr, None) is None:
            Ninv_obs = self.noise.mean_Ninv_spec("obs")
            F_len = _iso_inv_cov(self._Clen_dat, Ninv_obs, self.fields)
            keep_m = self.keep_curl if curl else self.keep
            prior_m = self.prior_curl if curl else self.prior
            if self.sky == "full":
                R_len = mf_response_curved(self._Clen_dat, F_len, self.Lmax, self.fields, curl=curl)[2]
                R_mode = np.where(keep_m, np.asarray(R_len)[self._lidx], 0.0)
            else:
                C_len_u = np.zeros((self.lmax_unl + 1, 3, 3))
                C_len_u[:self.lmax + 1] = self._Clen_dat
                R_len = mf_response_flat(self.op, C_len_u, F_len, self.fields, Ninv=Ninv_obs, curl=curl)[2]
                R_mode = np.where(keep_m, R_len, 0.0)
            setattr(self, attr, np.where(keep_m, 1.0 / (R_mode + prior_m + ~keep_m), 0.0))
        return getattr(self, attr)

    @staticmethod
    def _qe_seed(seed):
        """The seed of the QE mean-field simulations for `seed`, that of the MAP ones: other random numbers."""
        if seed is None or isinstance(seed, (np.random.Generator, np.random.BitGenerator)):
            return seed
        if isinstance(seed, (int, np.integer)) and seed >= 0:
            return int(seed) + 1000003
        s = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        return np.random.SeedSequence(s.entropy, spawn_key=(*s.spawn_key, 1000003), pool_size=s.pool_size)

    def _mean_field_at_0(self, kind, wf, n_sims, seed, method, cg_tol, cg_maxiter, cg_method):
        """mc_mean_field at phi = 0 with the filter wf ("map": self.wf, "qe": self.wf_qe).  It does not depend on the data: the
        last one of each kind is kept for the next run with the same options (and an integer seed)."""
        def new():
            return mc_mean_field(self.op, wf, None, self.Lmax, n_sims=n_sims, seed=seed, method=method, cg_tol=cg_tol,
                                 cg_maxiter=cg_maxiter, cg_method=cg_method, curl=self.curl)
        if not isinstance(seed, (int, np.integer)):
            return new()
        key = (n_sims, int(seed), method, cg_tol, cg_maxiter, cg_method)
        old = self._mf_cache.get(kind)
        if old is None or old[0] != key:
            old = self._mf_cache[kind] = (key, new())
        return copy.deepcopy(old[1])                              # (the caller may change the arrays)

    def mean_fields(self, file=None, mf_sims=20, mf_seed=0, mf_method="sig_cv", mf_cg_tol=None, cg_tol=1e-6, cg_maxiter=200):
        """Compute the Monte Carlo mean fields at phi = 0 of the MAP and of the quadratic estimate that it starts from ahead of the
        runs, and keep them for these.  Returns their options, to be passed on: opts = mp.mean_fields("mf.npz", mf_sims=200);
        mp.run(t=t, **opts), with the same cg_maxiter if it is not the default.  file: read them from this .npz
        file if it exists (ValueError if it is for another solver or other options), or else write it, e.g. for the runs of several
        processes.  The options are those of run; mf_seed must be an integer."""
        if not self._mf_const or self.noise.is_isotropic:
            raise ValueError(f"mean_fields is for the Monte Carlo mean field at phi = 0 of pixel noise, not mf={self.mf!r}")
        n, seed = int(mf_sims), (int(mf_seed) if isinstance(mf_seed, (int, np.integer)) else None)
        if seed is None:
            raise ValueError(f"mean_fields needs an integer mf_seed, not {mf_seed!r}")
        tol = {"map": self._mf_tol(mf_cg_tol, cg_tol, self.cg_method), "qe": self._mf_tol(mf_cg_tol, cg_tol, self._qe_method)}
        if tol["map"] != tol["qe"]:                                # (one mf_cg_tol for both, so that run finds them again)
            tol = dict.fromkeys(tol, min(tol.values()))
        args = {"map": (n, seed, mf_method, tol["map"], cg_maxiter, self.cg_method),
                "qe": (n, self._qe_seed(seed), mf_method, tol["qe"], cg_maxiter, self._qe_method)}
        opts = dict(mf_sims=n, mf_seed=seed, mf_method=mf_method, mf_cg_tol=tol["map"])
        if file is not None and os.path.exists(file):
            with np.load(file) as f:
                meta = check_signature(f, self, "mean fields", file)
                if meta["args"] != {k: list(a) for k, a in args.items()}:
                    raise ValueError(f"{file} has mean fields with other options: {meta['args']['map']} for the number of simulations, the "
                                     f"seed, the method, the tolerance, cg_maxiter and cg_method, not {list(args['map'])}")
                for k, a in args.items():
                    self._mf_cache[k] = (a, (_stored(f, f"{k}_mean"), {**meta["info"][k], "split": _stored(f, f"{k}_split")}))
            return opts
        out, arrays = dict(args={k: list(a) for k, a in args.items()}, info={}), {}
        for k, wf in (("map", self.wf), ("qe", self.wf_qe)):
            mean, info = self._mean_field_at_0(k, wf, *args[k])
            _warn_cg("mean_fields: the Wiener filter of the simulations", info["cg_bad"], info["n_sims"])
            arrays[f"{k}_mean"], arrays[f"{k}_split"] = mean, info.pop("split")
            out["info"][k] = info
        if file is not None:
            _write_npz(file, self, "mean fields", out, arrays)
        return opts

    @property
    def _qe_method(self):
        return self.cg_method if self.cg_method in ("whitened", "dual_fcg") else "data"

    @staticmethod
    def _mf_tol(mf_cg_tol, cg_tol, method):
        """Tolerance of the Wiener filters of the phi = 0 mean-field simulations.  The errors of these defaults are at most
        a few per cent of the noise of 10 simulations ("whitened" needs a lower one, see WienerFilter.solve)."""
        if mf_cg_tol is not None:
            return float(mf_cg_tol)
        return max(float(cg_tol), 1e-5 if method == "whitened" else 1e-3)

    def qe_start(self, t=None, e=None, b=None, *, q=None, u=None, mf_qe=None, mf_sims=20, mf_seed=0,
                 mf_method="sig_cv", mf_cg_tol=None, cg_tol=1e-6, cg_maxiter=200, return_mf=False, mu=None):
        """Wiener-filtered quadratic estimate of the lensing potential in the layout of phi (or (phi, Omega) when
        curl=True), combined with the prior mean mu of the tracers, if given (prior_mean).  For isotropic noise this is
        W_L xbar_LM / R_L of `rec0`; for masked/anisotropic pixel noise it solves the phi = 0 lensed-covariance Wiener filter, subtracts the masked QE mean field (computed by MC unless
        `mf_qe` is provided or mf='none'), and normalizes with the observed-sky response.  mf_cg_tol: as run()."""
        if self.noise.is_isotropic:
            if q is not None or u is not None:
                raise ValueError("isotropic noise expects harmonic coefficients (t, e, b), not pixel maps (q, u)")
            used = FIELDS[self.fields]
            maps_ = tuple(a if i in used else None for i, a in enumerate((t, e, b)))
            rec = self.rec0
            R = np.asarray(rec.response(), float)
            N0 = np.asarray(rec.N0(norm="phi"), float)
            cpp = np.asarray(self.spec["pp"], float)[:len(R)]
            if self.tracers is not None:
                cpp = cpp * (1 - self.tracers.rho2(cpp))
            with np.errstate(divide="ignore", invalid="ignore"):
                W = np.where((R != 0) & (cpp + N0 > 0), cpp / (cpp + N0), 0.0)
            f = W / np.where(R != 0, R, 1.0)
            # weight 1 - W of the prior mean
            per = (lambda a: a[self._lidx]) if self.sky == "full" else (lambda a: _interp(a, self.op.t, band=True))
            prior_part = 0.0 if mu is None else (1 - per(W)) * mu
            if self.curl:
                rec_c = self.rec0_curl
                Rc = np.asarray(rec_c.response(), float)
                N0c = np.asarray(rec_c.N0(norm="phi"), float)
                coo = self.cloo[:len(Rc)]
                with np.errstate(divide="ignore", invalid="ignore"):
                    fc = np.where((Rc != 0) & (coo + N0c > 0), coo / (coo + N0c) / np.where(Rc != 0, Rc, 1.0), 0.0)
                if self.sky == "full":
                    from ..maps import packed_from_full, qe_alm
                    xb, xbc = qe_alm([rec, rec_c], *maps_, Lmax=self.Lmax)
                    phi = np.where(self.keep, packed_from_full(xb) * f[self._lidx] + prior_part, 0)
                    om = np.where(self.keep_curl, packed_from_full(xbc) * fc[self._lidx], 0)
                else:
                    from ..flatsky.maps import qe_flat
                    xb, xbc = qe_flat([rec, rec_c], *maps_, self.op.box, Lmax=self.Lmax)
                    phi = np.where(self.keep, xb * _interp(f, self.op.t, band=True) + prior_part, 0)
                    om = np.where(self.keep_curl, xbc * _interp(fc, self.op.t, band=True), 0)
                return ((phi, om), None) if return_mf else (phi, om)
            if self.sky == "full":
                from ..maps import packed_from_full, qe_alm
                xb = packed_from_full(qe_alm(rec, *maps_, Lmax=self.Lmax))
                phi = xb * f[self._lidx]
            else:
                from ..flatsky.maps import qe_flat
                xb = qe_flat(rec, *maps_, self.op.box, Lmax=self.Lmax)
                phi = xb * _interp(f, self.op.t, band=True)
            phi = np.where(self.keep, phi + prior_part, 0)
            return (phi, None) if return_mf else phi
        d = self.data(t, e, b, q=q, u=u)
        wf_qe = self.wf_qe
        st0 = self.op.deflection(self._zero_phi())
        qe_method = self._qe_method
        xwf, xbar, u_qe, qinfo = wf_qe.solve(None, d, tol=cg_tol, maxiter=cg_maxiter, method=qe_method)
        _warn_cg("qe_start: the Wiener filter of the data", 0 if qinfo["converged"] else 1, 1)
        if (self.cg_method == "dual_fcg" and qe_method == "dual_fcg"
                and qinfo["converged"] and cg_tol <= 1e-4 and self.wf._Clen_arr is not None
                and wf_qe.noise is self.wf.noise):
            # wf_qe solves the same phi = 0 lensed-covariance system the perturbation FGMRES caches per data map
            ld_c = len(self.wf._Clen_arr)
            if np.array_equal(wf_qe._C_arr[:ld_c], self.wf._Clen_arr):
                self.wf._cache_phi0_pert(d, u_qe, xbar)
        gqd, gqd_c = self.op.grad_qd(st0, wf_qe.unstack(xbar), wf_qe.unstack(xwf), self.Lmax)
        if mf_qe is None and self.mf != "none":
            mf_qe, minfo = self._mean_field_at_0("qe", wf_qe, mf_sims, self._qe_seed(mf_seed), mf_method,
                                                  self._mf_tol(mf_cg_tol, cg_tol, qe_method), cg_maxiter, qe_method)
            _warn_cg("qe_start: the Wiener filter of the mean-field simulations", minfo["cg_bad"], minfo["n_sims"])
        if mf_qe is not None:
            self._check_mf_layout(mf_qe, "mf_qe")
        prior_g = 0.0 if mu is None else self.prior * mu
        if self.curl:
            if mf_qe is not None:
                gqd = gqd - np.asarray(mf_qe[0])
                gqd_c = gqd_c - np.asarray(mf_qe[1])
            phi = np.where(self.keep, self._qe_norm_inv(curl=False) * (gqd + prior_g), 0)
            om = np.where(self.keep_curl, self._qe_norm_inv(curl=True) * gqd_c, 0)
            return ((phi, om), mf_qe) if return_mf else (phi, om)
        if mf_qe is not None:
            gqd = gqd - np.asarray(mf_qe)
        phi = np.where(self.keep, self._qe_norm_inv() * (gqd + prior_g), 0)
        return (phi, mf_qe) if return_mf else phi

    def _check_amplitude(self, d):
        """Warn when the power of harmonic data is far from that of the lensed spectra plus noise (wrong units, or a beam
        that was not divided out): chi^2 per mode of the data with the isotropic covariance of the model."""
        if not self.noise.is_isotropic or not np.any(d):
            return
        F = PerMode(self.op, _iso_inv_cov(self._Clen_dat, self.Ninv, self.fields), "dat", self.fields)
        on = np.einsum("kii->ki", F.table) > 0
        if self.sky == "full":
            on = on * (2 * np.arange(len(on)) + 1)[:, None]
        ndof = np.sum(on)
        x = sum(self.op.dot(a, b) for a, b in zip(d, F(d))) / max(ndof, 1)
        if ndof and not 0.7 - 5 * np.sqrt(2 / ndof) < x < 1.5 + 5 * np.sqrt(2 / ndof):
            warnings.warn(f"the data have {x:.2g} times the power expected from the lensed spectra and the noise: check their "
                          "units (those of the spectra, muK) and that the beam and pixel window are divided out", UserWarning,
                          stacklevel=3)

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
        solver with a smaller Lmax can), whose N0() + N1() is the noise of the normalized estimate
        (MAPResult.normalized, by expected_response), to be combined with that of the tracers, if any (IterativeLensing.rho2).
        kw: IterativeLensing keywords (camb= or CAMB parameters when the solver's spectra
        are not those of the fiducial model).  For isotropic noise from an Experiment."""
        if self.exp is None or not self.noise.is_isotropic:
            raise ValueError("forecast, and the default W of normalized, need the isotropic noise of an Experiment (exp=); for "
                             "pixel noise measure W on simulations (empirical_response, calibrate_debias), or see map_wiener")
        if not self._noise_from_exp:
            raise ValueError("forecast uses the noise of exp, but the solver was given a separate noise= model: "
                             "call hiphi.IterativeLensing with the Experiment that describes that noise")
        from ..reconstruction import IterativeLensing
        kw.setdefault("tracers", self.tracers)
        it = IterativeLensing(self.exp, self.fields, n_iter=n_iter, Lmax=self.Lmax, Lmax_delens=self.Lmax, **kw)
        ref = {**it.spec, "pp": it.clpp}
        for k, top in [("pp", self.Lmax)] + [("unl_" + 2 * f, self.lmax) for f in "TE" if f in self.fields]:
            a, b = (np.asarray(s[k], float)[2:top + 1] for s in (ref, self.spec))
            if np.any(np.abs(a - b) > 0.05 * b):
                warnings.warn(f"the {'lensing' if k == 'pp' else 'unlensed ' + k[4:]} spectrum of the forecast's CAMB model differs "
                              "from the solver's by more than 5%: pass camb= or CAMB parameters for the model of the solver's spectra",
                              stacklevel=2)
        return it

    def describe(self):
        """One line on how the Wiener filter is solved: sky, fields, band, and the method and (for pixel noise) the
        preconditioner in use, with the memory of its factors where that is large (not for "multigrid" and "two levels",
        whose data are small).  The preconditioner is set up if it has not been yet, and is
        then kept for run."""
        nside = getattr(self.noise, "nside", None)
        grid = (f" on {self.op.n} x {self.op.n} pixels" if self.sky == "flat" else
                f" on HEALPix nside {nside}" if nside is not None else "")
        sky = "cap of the full" if hasattr(self.op, "_cap") else self.sky
        out = (f"{sky}-sky {self.fields}{grid}, data to l = {self.lmax}, unlensed CMB to {self.lmax_unl}, lenses to "
               f"{self.Lmax}: cg_method '{self.cg_method}'")
        if self.noise.is_isotropic:
            return out + ", isotropic noise"
        wf = self.wf
        if self.cg_method == "dual_fcg":
            if wf.prec_mode == "iso" or getattr(self.noise, "is_uniform", False):
                return out + ", isotropic preconditioner"                   # (strip and ring blocks are not used)
            # (the flat sky has one each for the unlensed and the lensed covariance; they can be the same object)
            Ms = [wf._get_flat_strip(k)[1] for k in ("len", "unl")] if self.sky == "flat" else [wf._get_ring_unl()]
        elif self.cg_method == "whitened":
            Ms = [wf.M]
        else:
            return out                                           # ("data" and "delens" have only one preconditioner each)
        M = Ms[0]
        kind = type(M).__name__
        name = {"_StripBlockPrecond": "strip blocks", "_StripSweepPrecond": "sweep over two sets of strip blocks",
                "_TileSchwarz": "tiles", "_RingBlockPrecond": "ring blocks", "_CongruenceRingPrecond": "ring blocks",
                "_MultiAxisRingPrecond": "sweep over ring blocks about two axes", "TilePrecond": "multilevel tiles",
                "_DisjointCapPrecond": "ring blocks of separate patches", "_MultigridPrecond": "multigrid",
                "_TwoLevelPrecond": "two levels", "CapRingPrecond": "matrices between the rings of the patch",
                "CapFlatPrecond": "the patch on a plane"}.get(kind, "isotropic")
        if kind == "_StripSweepPrecond" and M.tiles is not None:
            name = ("strip blocks" if len(M.Bs) == 1 else name) + " with tiles"
        out += f", preconditioner: {name}"
        if hasattr(M, "factor_nbytes"):
            size = sum(x.factor_nbytes() for x in {id(x): x for x in Ms}.values() if hasattr(x, "factor_nbytes"))
            out += f" ({size / 1e6:.3g} MB)"
        return out

    def expected_response(self, n_iter=6, **kw):
        """W_L, L = 0..Lmax, by which the MAP estimate is low: that of an iterated forecast (IterativeLensing) of the sky the
        solver assumes, without E modes above lmax_unl and lenses above Lmax, and with the E modes above the data band that the
        solver recovers from the lensed B modes.  It is what MAPResult.normalized uses by default.  The response hardly depends
        on whether the real sky has them, but its noise does: use forecast() for that.  kw as forecast.

        With mf="none" or "mc0" the response of the mean field to phi, R^MF, is missing from the gradient, and to first order
        in R^MF the estimate has the response W / (1 - R^MF C^phiphi (1 - W)): for temperature at lmax 3000-4000 lower by
        up to about 30%, but higher where R^MF > 0 (polarization at low lmax).  There the correction can be much too large,
        with a warning: measure W on simulations (empirical_response).  The response with mf="linear", which can differ by
        up to about 20% from that of the default for deep polarization, is not modelled."""
        W = self.forecast(n_iter=n_iter, solver_lmax_unl=self.lmax_unl, **kw).W[:self.Lmax + 1]
        if self.mf in ("none", "mc0"):
            clpp = np.asarray(self.spec["pp"], float)[:self.Lmax + 1]
            Rmf = mf_response_curved(self.C, self.F0, self.Lmax, self.fields)[0]
            fun = MeanFieldFunctional(self.C, self.Ninv, self.Lmax, self.fields)
            if fun.active:
                Rmf = Rmf + fun(clpp * W)[1]
            x = Rmf * clpp * (1 - W)                                   # C (1 - W): the posterior variance
            if np.max(x) > 0.1:
                warnings.warn(f'the response without the mean field (mf="{self.mf}") is up to {1 / (1 - min(np.max(x), 0.9)) - 1:.0%} '
                              "above that with it, too much for the linear model used here: measure W on simulations (empirical_response)",
                              stacklevel=2)
            W = W / (1 - np.minimum(x, 0.9))
        return W

    def _lens_band(self, x, name):
        """A lensing or curl potential given to simulate as a complex array, and its band."""
        x = np.asarray(x, complex)
        if self.sky == "full":
            if x.ndim != 1:
                raise ValueError(f"{name} must be packed alm on the full sky")
            return x, round((np.sqrt(8 * len(x) + 1) - 3) / 2)
        if x.shape != (self.op.n, self.op.n):
            raise ValueError(f"{name} must be an ({self.op.n}, {self.op.n}) Fourier grid on the flat sky")
        nz = np.abs(x) > 0
        return x, float(np.max(self.op.t[nz])) if np.any(nz) else 0.0

    def _sim_op(self, lu, lphi):
        """The solver's lensing operator, or one for an unlensed band lu and lenses to lphi that it does not hold."""
        op, band = self.op, self.lmax + lu + lphi
        if lu == self.lmax_unl and op.band >= band:
            return op
        if self.sky == "full":
            if isinstance(op, CapLensingOp):
                return CapLensingOp(self.lmax, op.radius, lu, band=int(np.ceil(band)), epsilon=op.epsilon,
                                    nthreads=self.nthreads, taper=op.taper)
            return CurvedLensingOp(self.lmax, lu, band=int(np.ceil(band)), epsilon=op.epsilon, nthreads=self.nthreads)
        return FlatLensingOp(op.n, op.box, self.lmax, lu, band=band, epsilon=op.epsilon, shift=op.shift,
                             nthreads=self.nthreads)

    def _cap_radius(self, cap, noise):
        """(radius, taper) of the cap of the lensing operator, or (None, 0) for the full sky"""
        if isinstance(noise, PatchPixelNoise):
            if cap is False:
                raise ValueError("PatchPixelNoise requires cap=True (or a cap radius in radians)")
            if cap is None:
                cap = True
        if cap is None or cap is False:
            return None, 0.0
        if noise is None or noise.is_isotropic:
            raise ValueError("cap needs a pixel noise model, zero outside the patch")
        obs = noise.observed()
        th, ph = (a[obs] for a in noise.angles())
        edge = float(th.max())
        lon, lat, around = enclosing_circle(th, ph)
        if edge > 1.2 * around + np.radians(1.0):
            if isinstance(noise, PatchPixelNoise):
                warnings.warn(f"cap: the observed area is not centred on the pole of the patch frame, so that this cap extends to "
                              f"{np.degrees(edge):.1f} degrees (it fits in a circle of {np.degrees(around):.1f} degrees): "
                              "omit centre when creating PatchPixelNoise / calling at_pole() to centre it automatically",
                              stacklevel=3)
            else:
                warnings.warn(f"cap: the observed area is not centred on the north pole, so that this cap extends to {np.degrees(edge):.1f} degrees. "
                              f"It fits in a circle of {np.degrees(around):.1f} degrees around longitude {np.degrees(lon) % 360:.1f}, "
                              f"latitude {np.degrees(lat):.1f} degrees: with noise=noise.at_pole(), which turns this point to the pole "
                              "(and results turned back by its to_sky), the filter is much faster", stacklevel=3)
        # margin: the filtered maps spread outside the pixels by the beam and, if it does not remove the power at lmax, by the
        # oscillations that the cut there makes (scale 1 / lmax)
        beam = np.max([b for f, b in (("T", noise.beam_T), ("E", noise.beam_P)) if f in noise.fields], 0)
        width = 1 / max(np.flatnonzero(beam > 0.6 * beam.max()).max(), 1)
        margin = max(np.radians(1.5), 6 * width, 50 * beam[-1] / beam.max() / self.lmax)
        radius = edge + margin if cap is True else float(cap)
        if radius <= edge:
            hint = ("use a larger cap radius or omit centre when creating PatchPixelNoise"
                    if isinstance(noise, PatchPixelNoise) else "turn the patch to the pole: noise.at_pole()")
            raise ValueError(f"pixels are observed to {np.degrees(edge):.2f} degrees from the north pole, outside the cap of radius "
                             f"{np.degrees(radius):.2f} degrees ({hint})")
        if radius > 0.6 * np.pi:
            return None, 0.0
        return radius, 0.5 * (radius - edge)

    @staticmethod
    def _check_grid(n, box, top, names):
        lat = ((n - 1) // 2) * 2 * np.pi / box
        if lat < top:
            warnings.warn(f"the {n} x {n} grid of the {np.degrees(box):.3g} degree box reaches |l| = {lat:.0f} along the axes, "
                          f"but {names} go up to {top}: the modes in between are missing, which forecasts and the "
                          f"mean-field response do not allow for (use n >= {2 * int(np.ceil(top * box / (2 * np.pi))) + 1}, or "
                          "lower multipoles)", UserWarning, stacklevel=3)

    def simulate(self, rng=None, phi=None, lmax_sim=None, Omega=None, Lmax_sim=None, splits=None, *, _scale=None):
        """Simulated data for this solver: a Gaussian unlensed CMB of the solver's spectra to lmax_sim (default
        lmax_unl; larger values include the power lensed in from beyond the solver's unlensed band, within the
        spectra and, on the flat sky, the grid), lensed by `phi` (default: a Gaussian realization of C^phiphi to
        Lmax_sim, default the solver's Lmax: use about 2 lmax for the full lensed power of a real sky, e.g. to
        calibrate; or packed alm / an n x n Fourier grid) on a grid fine enough for the remapping (band at least
        lmax + lmax_sim + the band of phi), observed with the noise model (beam and pixels) plus a
        noise realization (pixels of zero weight keep the noiseless signal; the solver does not use them).  rng: a numpy Generator or seed.
        Omega: an optional curl potential in the layout of phi, for the deflection
        grad phi + (-d_y Omega, d_x Omega) (for null tests and the response of curl estimators; phi = zeros for a
        curl deflection alone).  With the same seed and phi given,
        calls with different lenses share the unlensed CMB and the noise.
        splits: a number m of splits of the data, for which data is a list of m data sets of the same sky with independent noise
        of m times the variance, whose mean has that of the noise model.

        Returns (data, phi): data = (t, e, b) harmonic coefficients for isotropic noise or (t, q, u) pixel maps for
        pixel noise, with None for the unused fields, so that run(*data) and qe_start(*data) take it directly; phi
        in the layout of the reconstruction (MAPResult.phi), cut to Lmax, when generated here."""
        rng = np.random.default_rng(rng)
        if splits is not None and (int(splits) != splits or splits < 1):
            raise ValueError(f"splits must be a positive number of splits, not {splits!r}")
        splits = None if splits is None else int(splits)
        ld, lu, full = self.lmax, self.lmax_unl, self.sky == "full"
        C = self.C
        if lmax_sim is not None and int(lmax_sim) != lu:
            lu = int(lmax_sim)
            sp = self.spec
            if lu < ld or lu > len(sp["unl_TT"]) - 1:
                raise ValueError(f"need lmax = {ld} <= lmax_sim <= {len(sp['unl_TT']) - 1}, the end of the spectra")
            if not full:
                self._check_grid(self.op.n, self.op.box, lu, "the unlensed modes of lmax_sim")
            C = _spectra.teb_matrix(lu, *(np.asarray(sp[k], float)[:lu + 1] if k in sp else np.zeros(lu + 1)
                                          for k in ("unl_TT", "unl_EE", "unl_BB", "unl_TE")))
            _check_psd(C[2:])
        if phi is None:
            lphi = self.Lmax if Lmax_sim is None else int(Lmax_sim)
            pp = np.asarray(self.spec["pp"], float)
            top = len(pp) - 1 if full else min(len(pp) - 1, int(np.pi * self.op.n / self.op.box) - 1)
            if lphi != self.Lmax and not self.Lmax <= lphi <= top:
                raise ValueError(f"need Lmax = {self.Lmax} <= Lmax_sim <= {top}, the end of C^phiphi or of the grid")
            if not full and lphi > self.Lmax:
                self._check_grid(self.op.n, self.op.box, lphi, "the lenses of Lmax_sim")
            Cp = np.zeros((lphi + 1, 3, 3))
            Cp[1:, 0, 0] = _lens_power(self.spec, lphi)[1:]
            if full:
                phi = gaussian_alm(Cp, rng=rng)[0]
            else:
                white = rng.standard_normal((self.op.n, self.op.n))
                import ducc0
                phi = ducc0.fft.r2c(white, axes=(-2, -1), nthreads=self.nthreads)
                phi = _fm._unfold_r2c(phi, self.op.n) * (self.op.box / self.op.n)
                phi *= np.sqrt(_interp(Cp[:, 0, 0], self.op.t, band=True))
            if lphi == self.Lmax:
                phi = np.where(self.keep, phi, 0)
        else:
            if Lmax_sim is not None:
                raise ValueError("Lmax_sim applies to lenses drawn here, not to a given phi")
            phi, lphi = self._lens_band(phi, "phi")
        if Omega is not None:
            Omega, lOmega = self._lens_band(Omega, "Omega")
            lphi = max(lphi, lOmega)
        op = self._sim_op(lu, lphi)
        if full:
            cmb = gaussian_alm(C, rng=rng)
        else:
            from .meanfield import _draw_white_unl
            cmb = PerMode(op, C, "unl", "TEB").sqrt()(_draw_white_unl(op, 3, rng))
        used = FIELDS[self.fields]
        cmb = [cmb[i] if i in used else None for i in range(3)]
        lensed = op.forward(op.deflection(phi) if Omega is None else op.deflection(phi, Omega), *cmb)
        sig = self.noise.signal_to_data(np.stack([lensed[i] for i in used]))
        data = []
        for _ in range(1 if splits is None else splits):
            nz = self.noise.simulate_noise(rng)
            for a, b in ((1, 1 if splits is None else np.sqrt(splits)),) if _scale is None else _scale:
                out = [None, None, None]
                for k, i in enumerate(used):
                    out[i] = a * sig[k] + b * nz[k]
                data.append(tuple(out))
        if phi.shape != self.keep.shape and Lmax_sim is not None:
            phi = truncate_alm(phi, self.Lmax)
        return data[0] if splits is None and _scale is None else data, phi if Lmax_sim is None else np.where(self.keep, phi, 0)

    def _tracer_matrices(self, clpp):
        """The Gaussian model of the lenses and the tracers at each multipole (full sky) or |l| (flat sky) of the modes of phi, all from
        the joint covariance there: idx (that of each mode), var (the power of the lenses given the tracers), w (n, :) (the weights of
        the tracers in the mean mu), g (n, :) and chol (n, n, :) (of tracers = g phi + chol white noise)."""
        tr, n = self.tracers, self.tracers.n
        m = min(tr.lmax, self.Lmax) + 1
        J = np.zeros((self.Lmax + 1, n + 1, n + 1))
        J[:, 0, 0] = clpp
        use = tr.use[:, :m] & (clpp[:m] > 0)
        J[:m, 0, 1:] = J[:m, 1:, 0] = np.where(use, tr.clpt[:, :m], 0.0).T
        J[:m, 1:, 1:] = np.moveaxis(np.where(use[:, None] & use[None], tr.cltt[:, :, :m], 0.0), -1, 0)
        if self.sky == "full":
            idx = self._lidx[self.keep]
        else:                                                      # (before anything else: the parts are not linear in J)
            t, idx = np.unique(self.op.t[self.keep], return_inverse=True)
            J, idx = _interp_matrix(J, t), idx.ravel()
        s = np.sqrt(np.einsum("lii->li", J))
        on = s > 0
        s1 = np.where(on, s, 1.0)
        c = J / s1[:, :, None] / s1[:, None] + np.where(on, 0.0, 1.0)[:, :, None] * np.eye(n + 1)       # correlations
        c0, ct = c[:, 0, 1:], c[:, 1:, 1:]
        w = np.linalg.solve(ct, c0[..., None])[..., 0]
        chol = np.linalg.cholesky(ct - c0[:, :, None] * c0[:, None])
        st, both = s[:, 1:], on[:, 1:, None] & on[:, None, 1:]
        return dict(idx=idx, var=J[:, 0, 0] * (1 - np.sum(w * c0, 1)), w=(w * s[:, :1] / s1[:, 1:]).T, g=(c0 * st / s1[:, :1]).T,
                    chol=np.moveaxis(np.where(both, st[:, :, None] * chol, 0.0), 0, -1))

    def _tracer_modes(self, a):
        """A quantity a of _tracer_matrices on the modes of phi"""
        out = np.zeros(self.keep.shape)
        out[self.keep] = a[self._tracer_model["idx"]]
        return out

    def prior_mean(self, tracer_maps):
        """Mean mu of the lenses given the tracers (their Wiener filter), in the layout of phi.  tracer_maps: one array of harmonic
        coefficients per tracer (or the array itself for one tracer), in the layout of phi: packed alm covering that tracer's
        used multipoles (up to Lmax or more) on the full sky, or n x n Fourier grids on the flat sky."""
        if self.tracers is None:
            raise ValueError("tracer_maps needs a solver with the spectra of the tracers: MAPLensing(..., tracers=hiphi.LensingTracers(...))")
        n = self.tracers.n
        if isinstance(tracer_maps, np.ndarray) and tracer_maps.ndim == self.keep.ndim:
            tracer_maps = [tracer_maps]
        if len(tracer_maps) != n:
            raise ValueError(f"expected the maps of {n} tracers, not {len(tracer_maps)}")
        mu = self._zero_phi()
        for i, (w, a) in enumerate(zip(self._tracer_model["w"], tracer_maps)):
            a = np.asarray(a, complex)
            if self.sky == "full" and a.ndim == 1 and len(a) != len(mu):
                from .operators import _lmax
                try:
                    la = _lmax(len(a))
                except ValueError as e:
                    raise ValueError(f"the tracer maps need the layout of phi, shape {mu.shape}, not {a.shape}") from e
                nz = np.flatnonzero(w)
                need = int(nz[-1]) if len(nz) else 0
                if la < need:
                    raise ValueError(f"tracer map {i} ends at lmax = {la} < {need}, where its weights are nonzero")
                a = _cut(a, self.Lmax)
            if a.shape != mu.shape:
                raise ValueError(f"the tracer maps need the layout of phi, shape {mu.shape}, not {a.shape}")
            if not np.all(np.isfinite(a)):
                raise ValueError("the tracer maps have nan or infinite coefficients")
            mu += self._tracer_modes(w) * np.where(self.keep, a, 0)
        return mu

    def simulate_tracers(self, phi, rng=None):
        """Gaussian maps of the tracers for the lenses phi (as returned by simulate), a list to give to run(tracer_maps=...).
        rng: a numpy Generator, seed or SeedSequence; the same seed as in simulate gives independent noise."""
        if self.tracers is None:
            raise ValueError("simulate_tracers needs a solver with tracers")
        rng = _stream(rng, 0x7472)                                 # not the random numbers of simulate with this seed
        n, g, chol = self.tracers.n, self._tracer_model["g"], self._tracer_model["chol"]
        phi, _ = self._lens_band(phi, "phi")
        phi = np.where(self.keep, _cut(phi, self.Lmax) if self.sky == "full" else phi, 0)
        if self.sky == "full":
            one = np.zeros((self.Lmax + 1, 3, 3))
            one[:, 0, 0] = 1
            white = [gaussian_alm(one, rng=rng)[0] for _ in range(n)]
        else:
            from .meanfield import _draw_white_flat
            white = _draw_white_flat(self.op, n, rng)
        return [self._tracer_modes(g[i]) * phi + sum(self._tracer_modes(chol[i, j]) * white[j] for j in range(i + 1))
                for i in range(n)]

    def _mf_modes(self, R, keep=None):
        """A response R_L, L = 0..Lmax, on the modes of phi (or Omega, given its own keep)."""
        if self.sky == "full":
            out = np.asarray(R)[self._lidx]
        else:
            i, f = self._mf_interp
            out = np.zeros(self.keep.shape)
            out[self._mf_band] = R[i] * (1 - f) + R[np.minimum(i + 1, self.Lmax)] * f
        return np.where(self.keep if keep is None else keep, out, 0.0)

    def _mf_power(self, a):
        """Power spectrum of a potential, with sum_L (2L+1) R_L C_L (times box^2 / 4 pi on the flat sky) =
        dot(a, R a) for the interpolation of _mf_modes, so that the mean-field gradient is exact."""
        if self.sky == "full":
            return alm_power(a).real
        i, f = self._mf_interp
        p = np.abs(a[self._mf_band]) ** 2 / self.op.box ** 2
        S = np.bincount(i, (1 - f) * p, self.Lmax + 1) + np.bincount(np.minimum(i + 1, self.Lmax), f * p, self.Lmax + 1)
        return S * 4 * np.pi / self.op.box ** 2 / (2 * np.arange(self.Lmax + 1) + 1)

    def _mf_weight_grid(self):
        """Geometry, and M times the pixel weights, for lens modes beyond lmax_dat, which the pixels of the data may not resolve: the
        harmonics of M to lmax_dat, smoothed so that an edge does not ring, on a grid that integrates the products exactly"""
        if self._mf_grid is None:
            noise, ld = self.noise, self.noise.lmax_dat
            obs, sel = noise.observed_rings() if isinstance(self.op, CapLensingOp) else (noise, None)
            m = obs._adjoint((self._mf_mask if sel is None else self._mf_mask[sel])[None] * obs.wpix, 0, self.nthreads)[0]
            m = m * np.exp(-4.0 * (packed_index(ld)[0] / ld) ** 2)
            band = 2 * self.Lmax + ld
            if isinstance(noise, PatchPixelNoise):
                grid = CapGrid(band, min(noise._loc[:, 0].max() + 15.0 / ld, np.pi), max(self.Lmax, ld), nthreads=self.nthreads)
            elif isinstance(self.op, CapLensingOp):
                edge = float(noise.angles()[0][noise.observed()].max())
                grid = CapGrid(band, min(edge + 15.0 / ld, np.pi), max(self.Lmax, ld), nthreads=self.nthreads)
            else:
                grid = GLGrid(band, max(self.Lmax, ld), nthreads=self.nthreads, thin=True)
            self._mf_grid = grid.geom, grid.wpix * ring_synthesis(m[None], 0, ld, grid.geom, nthreads=self.nthreads)[0]
        return self._mf_grid

    def _observed_part(self, a, keep, transpose=False):
        """The potential whose convergence k a is multiplied by the mask M (_observed_weight), k^-1 P k a with P the multiplication
        of a map by M (transpose: k P k^-1 a); a itself without a mask."""
        if self._mf_mask is None:
            return a
        noise, M = self.noise, self._mf_mask
        l = self._lidx if self.sky == "full" else np.maximum(self.op.t, 0)
        k = np.where(keep, l * (l + 1.0), 1.0)
        x = a / k if transpose else k * a
        if self.sky == "full":
            if self.Lmax <= noise.lmax_dat:
                noise_use, sel = noise.observed_rings() if isinstance(self.op, CapLensingOp) else (noise, None)
                M_use = M if sel is None else M[sel]
                y = noise_use._synth(_cut(x, noise.lmax_dat)[None], 0, self.nthreads)
                x = _cut(noise_use._adjoint(M_use * noise_use.wpix * y, 0, self.nthreads)[0], self.Lmax)
            else:
                geom, w = self._mf_weight_grid()
                y = ring_synthesis(np.asarray(x, complex)[None], 0, self.Lmax, geom, nthreads=self.nthreads)
                x = ring_adjoint(w * y, 0, self.Lmax, geom, nthreads=self.nthreads)[0]
        else:
            y = self._mf_obs_band.real(noise.n, x, factor=1 / noise.box ** 2, nthreads=self.nthreads)
            x = self._mf_obs_band.fourier(M * y, factor=noise.dx2, nthreads=self.nthreads)
        return np.where(keep, k * x if transpose else x / k, 0)

    def _mf_analytic(self, phi, om=None):
        """Objective and gradients of the analytic mean field of the observed part of the lenses: the linear and finite-phi terms"""
        p = self._observed_part(phi, self.keep)
        o = None if om is None else self._observed_part(om, self.keep_curl)
        J, g, gc = self._mf_finite(p, o)
        a = self.Rmf * p
        J, g = J + 0.5 * self.dot(p, a), self._observed_part(a + g, self.keep, True)
        if om is not None:
            a = self.Rmf_curl * o
            J, gc = J + 0.5 * self.dot(o, a), self._observed_part(a + gc, self.keep_curl, True)
        return J, g, gc

    def _mf_finite(self, phi, om=None):
        """Objective and gradients of the finite-phi correction to the mean field (zero for the other modes than "analytic"
        and "hybrid")."""
        if self._mf_fun is None:
            return 0.0, 0.0, 0.0
        fs = self._mf_fsky
        P, dR, dRc = self._mf_fun(self._mf_power(phi) / fs, None if om is None else self._mf_power(om) / fs)
        f = fs if self.sky == "full" else fs * self.op.box ** 2 / (4 * np.pi)
        return f * P, self._mf_modes(dR) * phi, 0.0 if om is None else self._mf_modes(dRc, self.keep_curl) * om

    def evaluate(self, phi, d, u0=None, cg_tol=1e-6, cg_maxiter=200, mf0=None, mc_mf=None, maxiter=None, Omega=None, mu=None):
        """Objective J, its gradient (= -g_tot) and the Wiener-filter solution at phi, for data d = self.data(...);
        u0: warm start of the Wiener filter (aux["u"] of an earlier call); cg_tol, cg_maxiter: as run() (maxiter is
        accepted as another name of cg_maxiter).  With curl=True, Omega is the curl potential (default zero), phi
        may also be a tuple (phi, Omega), and the gradient is the tuple (G_phi, G_Omega).  Returns (J, gradient,
        aux) with aux a dict of xwf, xbar, u and the conjugate-gradient report cg. For mf="mc", J excludes
        the log determinant while the gradient includes its MC estimate. For hybrid and mc0 (and linear with pixel noise)
        supply mf0, the mean field at phi = 0 (MAPResult.mf0), which is otherwise left out.  mu: the prior mean of a solver with
        tracers, prior_mean(tracer_maps) (default zero)."""
        maxiter = cg_maxiter if maxiter is None else maxiter
        if self.mf == "mc" and mc_mf is None:
            raise ValueError("mf='mc' requires an MCMeanField instance `mc_mf`")
        if self.curl and isinstance(phi, tuple):
            phi, Omega = phi
        phi = np.where(self.keep, phi, 0)
        if self.curl:
            om = self._zero_phi() if Omega is None else np.where(self.keep_curl, Omega, 0)
            is_zero = (not np.any(phi)) and (not np.any(om))
        else:
            om = None
            is_zero = not np.any(phi)
        # Evaluate the analytic mean field before the Wiener filter so an oversized step fails fast on MeanFieldError
        if self.mf != "mc":
            Pf, gf, gf_c = self._mf_analytic(phi, om)
        st = self.op.deflection(phi, om) if self.curl else self.op.deflection(phi)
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
        gqd, gqd_c = self.op.grad_qd(st, xb, xw, self.Lmax)
        gqd = np.where(self.keep, gqd, 0)
        if self.curl:
            gqd_c = np.where(self.keep_curl, gqd_c, 0)
        if self.noise.is_isotropic:
            J_data = self.noise.data_quad(d, xbar) + info.get("j_corr", 0.0)
        else:
            J_data = self.noise.data_quad(d, xbar, r_ninv_r=info.get("r_ninv_r"), u=u, op=self.op)
        if self.mf == "mc":
            g_mf, mf_info = mc_mf.evaluate(None if is_zero else st, cg_tol=cg_tol, cg_maxiter=maxiter,
                                           cg_method=self.cg_method)
            if self.curl:
                g_mf_p = np.where(self.keep, g_mf[0], 0)
                g_mf_c = np.where(self.keep_curl, g_mf[1], 0)
                dphi = phi if mu is None else phi - mu
                Ap = self.prior * dphi
                Ac = self.prior_curl * om
                J = J_data + 0.5 * self.dot(dphi, Ap) + 0.5 * self.dot(om, Ac)
                return J, (Ap + g_mf_p - gqd, Ac + g_mf_c - gqd_c), dict(xwf=xwf, xbar=xbar, u=u, cg=info, mf=mf_info)
            g_mf = np.where(self.keep, g_mf, 0)
            dphi = phi if mu is None else phi - mu
            A = self.prior * dphi
            J = J_data + 0.5 * self.dot(dphi, A)
            return J, A + g_mf - gqd, dict(xwf=xwf, xbar=xbar, u=u, cg=info, mf=mf_info)
        aux = dict(xwf=xwf, xbar=xbar, u=u, cg=info)
        with_mf0 = mf0 is not None and self._mf_const
        dphi = phi if mu is None else phi - mu
        A = self.prior * dphi
        J = J_data + 0.5 * self.dot(dphi, A) + Pf
        G = A + gf - gqd
        if with_mf0:
            g0 = np.where(self.keep, mf0[0] if self.curl else mf0, 0)
            J += self.dot(g0, phi)
            G = G + g0
        if not self.curl:
            return J, G, aux
        Ac = self.prior_curl * om
        J += 0.5 * self.dot(om, Ac)
        Gc = Ac + gf_c - gqd_c
        if with_mf0:
            g0 = np.where(self.keep_curl, mf0[1], 0)
            J += self.dot(g0, om)
            Gc = Gc + g0
        return J, (G, Gc), aux

    def run(self, t=None, e=None, b=None, n_iter=None, init="qe", cg_tol=1e-6, cg_maxiter=200, lbfgs_m=6,
            grad_tol=1e-3, max_backtrack=8, verbose=False, *, q=None, u=None, mf_sims=None, mf_seed="default",
            mf_method=None, mf_cg_tol=None, mf0=None, mf_qe=None, callback=None, cg_tol_adapt=True, cg_tol_max=None,
            ew_gamma=2e-2, tracer_maps=None, keep_steps=True):
        """MAP estimate from the data (t, e, b) (isotropic harmonic) or (t, q, u) (pixel noise; unused fields may be
        None).  n_iter: largest number of L-BFGS iterations, which stop when the norm of the gradient is grad_tol times
        that of the CMB data at phi = 0 (MAPResult.converged).  The default is 60, with a warning when that is not enough: 3-10 suffice for
        most data, but polarization at 1 muK-arcmin and lmax 1000 takes 20-40 (there the correlation with the input is
        within 0.004 of its final value after 10-12, while phi itself is still 6-20% from the maximum).  init: "qe" starts from the Wiener-filtered quadratic estimate (qe_start), "newton" from the first
        quasi-Newton step H0 g(0), "zero" at phi = 0, or an array in the layout of phi (or `(phi, Omega)` tuple when
        curl=True), e.g. res.phi[-1] of an earlier run, or that MAPResult itself (with its Omega, mf0 and mf_qe), to
        continue it (with a new mf0 if options for it are given that differ).  "newton" saves the filter of "qe" and is often faster for masked maps.
        For Monte Carlo mean-field modes ("hybrid",
        "mc0", "mc", and "linear" with pixel noise), `mf_sims` (20), `mf_seed` (0; None for new random numbers) and `mf_method` ("sig_cv") control the simulation ensemble
        (when a MAPResult of this solver is continued their defaults, and that of mf_cg_tol, are those of its run, but the tolerance at most the default for the new cg_tol).
        Further runs of this solver with the same options use the same mean fields at phi = 0, whatever the data, and precomputed
        `mf0` / `mf_qe` may be passed in (20 simulations leave a noise of 10-25% of phi for a masked
        temperature map at lmax 1500; use a few hundred for a final result).  mf_cg_tol: Wiener-filter tolerance of the simulations at
        phi = 0; by default the looser of cg_tol and 1e-3 (1e-5 for cg_method "whitened"), which adds an error of at most a few
        per cent of the noise of 10 simulations (lower it for thousands of them; "mc" uses cg_tol).  With `cg_tol_adapt=True` (default), uses an
        Eisenstat-Walker adaptive Wiener-filter tolerance (loose early, tightened monotonically to `cg_tol` as the
        gradient norm drops, and always solving the final accepted iterate at exact `cg_tol`).  callback(phi, info):
        called after each accepted L-BFGS iteration with the estimate (the tuple (phi, Omega) when curl=True) and its
        info dict (e.g. to save a checkpoint to continue from with init=); returning True stops the iteration.  cg_tol, cg_maxiter: tolerance and iteration
        limit of each Wiener-filter solve (WienerFilter.solve; pixel-noise solves at phi = 0, which need no lensing
        transforms, may take up to min(1500, 15 cg_maxiter) iterations).  tracer_maps: the maps of the tracers of a solver with
        tracers (see prior_mean).  keep_steps=False: None in place of all the estimates of the result but the last, to save memory for
        many simulations.  Returns a MAPResult."""
        if self.tracers is not None and tracer_maps is None:
            raise ValueError("this solver has tracers: give their maps as tracer_maps=")
        mu = None if tracer_maps is None else self.prior_mean(tracer_maps)
        d = self.data(t, e, b, q=q, u=u)
        self._check_amplitude(d)
        default_iter = n_iter is None
        n_iter = 60 if default_iter else int(n_iter)
        mf0_split = mf0_n = mf0_key = None
        if isinstance(init, MAPResult):
            if init.solver is self:
                key = init.mf0_key
                if key is None:                                    # its mf0 was given: new simulations only if they are asked for
                    same = _is_default(mf_seed) and mf_sims is None and mf_method is None and mf_cg_tol is None
                else:
                    if mf_cg_tol is None:                          # (at least as accurate as that run, and as the default for cg_tol)
                        mf_cg_tol = min(key[3], self._mf_tol(None, cg_tol, self.cg_method))
                    same = _same_seed(mf_seed, key[1]) and mf_sims in (None, key[0]) and mf_method in (None, key[2])
                    same = same and mf_cg_tol == key[3] and (key[4] is None or cg_maxiter <= key[4])     # (it had converged, or would not do better)
                    mf_seed = key[1] if _is_default(mf_seed) else mf_seed
                    mf_sims, mf_method = (k if x is None else x for x, k in ((mf_sims, key[0]), (mf_method, key[2])))
                if mf0 is None and same:
                    mf0, mf0_split, mf0_n, mf0_key = init.mf0, init.mf0_split, init.mf0_n, key
                if mf_qe is None and same:
                    mf_qe = init.mf_qe
            # The arrays below can still seed a compatible new solver; its mean fields
            # belong to that solver and are computed separately.
            init = (init.phi[-1], init.Omega[-1]) if self.curl and init.Omega is not None else init.phi[-1]
            if self.curl and not isinstance(init, tuple):
                init = (init, self._zero_phi())
        if isinstance(init, str) and init == "qe" and self.noise.is_isotropic and not self._noise_from_exp:
            warnings.warn("explicit harmonic noise has no matching Experiment QE, using Newton start", stacklevel=2)
            init = "newton"
        mc_mf = None
        mf_sims = 20 if mf_sims is None else int(mf_sims)
        mf_seed = 0 if _is_default(mf_seed) else mf_seed
        mf_method = "sig_cv" if mf_method is None else mf_method
        if mf_method not in ("sig_cv", "sig", "std", "noi"):
            raise ValueError("mf_method must be 'sig_cv', 'sig', 'std' or 'noi'")
        mf_key = (mf_sims, mf_seed, mf_method, self._mf_tol(mf_cg_tol, cg_tol, self.cg_method))
        if self._mf_const:
            if mf0 is None:
                mf0, minfo = self._mean_field_at_0("map", self.wf, *mf_key, cg_maxiter, self.cg_method)
                _warn_cg("MAPLensing.run: the Wiener filter of the phi = 0 mean-field simulations", minfo["cg_bad"],
                         minfo["n_sims"])
                mf0_split = minfo.get("split")
                mf0_n = minfo.get("n_sims")
                mf0_key = (*mf_key, cg_maxiter if minfo["cg_bad"] else None)
            self._check_mf_layout(mf0, "mf0")
            if self.curl:
                mf0 = (np.where(self.keep, mf0[0], 0), np.where(self.keep_curl, mf0[1], 0))
            else:
                mf0 = np.where(self.keep, mf0, 0)
        elif self.mf == "mc":
            mc_mf = MCMeanField(self.op, self.wf, self.Lmax, n_sims=mf_sims, seed=mf_seed, method=mf_method,
                                curl=self.curl)
            mf0_key = (*mf_key, None)

        has_exact_J = (self.mf != "mc")
        use_adapt = bool(cg_tol_adapt) and has_exact_J and int(n_iter) >= 1
        if cg_tol_max is None:
            tol_max = (min(3e-4, max(float(cg_tol), 100.0 * float(cg_tol)))
                       if float(cg_tol) >= 1e-7 else float(cg_tol))
        else:
            tol_max = max(float(cg_tol), float(cg_tol_max))
        if tol_max <= float(cg_tol):
            use_adapt = False

        x = (self._zero_phi(), self._zero_phi()) if self.curl else self._zero_phi()
        t0 = time.time()
        only_norm = not isinstance(init, str) or init == "qe"         # (only the norm of the gradient at phi = 0 is used)
        tol_0 = min(tol_max, max(float(cg_tol), 1e-4)) if (use_adapt and only_norm and not self.noise.is_isotropic) else float(cg_tol)
        J, G, aux = self.evaluate(x, d, cg_tol=tol_0, cg_maxiter=cg_maxiter, mf0=mf0, mc_mf=mc_mf, mu=mu)
        gn = np.sqrt(self._vdot(G, self._vprecond(G)))
        info = [dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_tol=tol_0, cg_converged=aux["cg"]["converged"], step=0.0,
                     seconds=time.time() - t0, mf_cg_bad=aux.get("mf", {}).get("cg_bad", 0))]
        g0 = gn
        if mu is not None:                                         # without the pull of the tracers, which is large for rho near 1
            Gd = (G[0] + self.prior * mu, G[1]) if self.curl else G + self.prior * mu
            g0 = np.sqrt(self._vdot(Gd, self._vprecond(Gd)))
        phis = [x[0] if self.curl else x]
        oms = [x[1]] if self.curl else None

        start = not isinstance(init, str)
        if start:
            if self.curl:
                if not (isinstance(init, (tuple, list)) and len(init) == 2):
                    raise ValueError("with curl=True, init must be a tuple (phi, Omega) or a MAPResult")
                p0, o0 = np.asarray(init[0]), np.asarray(init[1])
                if p0.shape != phis[0].shape or o0.shape != phis[0].shape:
                    raise ValueError(f"init has shape ({p0.shape}, {o0.shape}), not {phis[0].shape}")
                x = (np.where(self.keep, p0, 0).astype(phis[0].dtype),
                     np.where(self.keep_curl, o0, 0).astype(phis[0].dtype))
            else:
                p0 = np.asarray(init)
                if p0.shape != phis[0].shape:
                    raise ValueError(f"init has shape {p0.shape}, not that of phi {phis[0].shape}")
                x = np.where(self.keep, p0, 0).astype(phis[0].dtype)

        tol_cur = float(cg_tol)
        if start or init in ("qe", "newton"):
            if not start:
                if init == "qe":
                    qe_tol = min(tol_max, max(float(cg_tol), 1e-4)) if use_adapt else float(cg_tol)
                    x, mf_qe = self.qe_start(t, e, b, q=q, u=u, mf_qe=mf_qe, mf_sims=mf_sims, mf_seed=mf_seed,
                                             mf_method=mf_method, mf_cg_tol=mf_cg_tol, cg_tol=qe_tol, cg_maxiter=cg_maxiter,
                                             return_mf=True, mu=mu)
                else:
                    x = self._vneg(self._vprecond(G))
            tol_cur = float(np.clip(ew_gamma * 0.5, cg_tol, tol_max)) if use_adapt else float(cg_tol)
            J, G, aux = self.evaluate(x, d, u0=None, cg_tol=tol_cur, cg_maxiter=cg_maxiter, mf0=mf0, mc_mf=mc_mf, mu=mu)
            gn = np.sqrt(self._vdot(G, self._vprecond(G)))
            info.append(dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_tol=tol_cur, cg_converged=aux["cg"]["converged"],
                             step=1.0, seconds=time.time() - t0, mf_cg_bad=aux.get("mf", {}).get("cg_bad", 0)))
            phis.append(x[0] if self.curl else x)
            if self.curl:
                oms.append(x[1])
        elif init != "zero":
            raise ValueError("init must be 'qe', 'newton', 'zero' or an array")
        elif use_adapt:
            tol_cur = tol_max

        S, Y = [], []
        if g0 == 0 and (start or mu is not None):
            g0 = gn
        if g0 > 0 and gn > grad_tol * g0:
            for it in range(n_iter):
                if use_adapt:
                    rel_g = gn / g0
                    tol_next = float(np.clip(ew_gamma * rel_g, cg_tol, tol_cur))
                    if rel_g <= 10.0 * grad_tol or it == n_iter - 1:
                        tol_next = float(cg_tol)
                else:
                    tol_next = float(cg_tol)

                q_vec = self._vcopy(G)
                alphas = []
                for s, y in zip(reversed(S), reversed(Y)):
                    rho = 1.0 / self._vdot(y, s)
                    a = rho * self._vdot(s, q_vec)
                    q_vec = self._vadd(q_vec, y, -a)
                    alphas.append((a, rho, s, y))
                r = self._vprecond(q_vec)
                # Scale the initial inverse Hessian: the isotropic one is up to about twice too large for deep
                # polarization, where full steps are rejected. Half of it at first, then the last measured curvature.
                gamma = 0.5
                if S:
                    yhy = self._vdot(Y[-1], self._vprecond(Y[-1]))
                    gamma = float(np.clip(self._vdot(S[-1], Y[-1]) / yhy, 0.1, 1.0))
                r = self._vscale(r, gamma)
                for a, rho, s, y in reversed(alphas):
                    bta = rho * self._vdot(y, r)
                    r = self._vadd(r, s, a - bta)
                p = self._vneg(r)
                slope = self._vdot(G, p)
                if slope >= 0:
                    S, Y = [], []
                    p = self._vscale(self._vprecond(G), -0.5)
                    slope = self._vdot(G, p)
                accepted = False
                for attempt in range(2):
                    step = 1.0
                    for _ in range(max_backtrack):
                        x_new = self._vadd(x, p, step)
                        try:
                            J_new, G_new, aux_new = self.evaluate(x_new, d, u0=aux["u"], cg_tol=tol_next,
                                                                  cg_maxiter=cg_maxiter, mf0=mf0, mc_mf=mc_mf, mu=mu)
                        except MeanFieldError:                      # (lenses that are far too large)
                            step *= 0.5
                            continue
                        gn_try = np.sqrt(self._vdot(G_new, self._vprecond(G_new)))
                        if has_exact_J:
                            ok = np.isfinite(J_new) and np.isfinite(gn_try) and J_new <= J + 1e-4 * step * slope
                        else:
                            ok = np.isfinite(J_new) and np.isfinite(gn_try) and gn_try <= 1.2 * gn
                        if ok:
                            accepted = True
                            break
                        step *= 0.5
                    if accepted:
                        break
                    if tol_next > float(cg_tol) or tol_cur > float(cg_tol):
                        # Tighten tolerance to requested cg_tol before declaring line-search failure
                        tol_next = tol_cur = float(cg_tol)
                        J, G, aux = self.evaluate(x, d, u0=aux["u"], cg_tol=cg_tol, cg_maxiter=cg_maxiter,
                                                  mf0=mf0, mc_mf=mc_mf, mu=mu)
                        gn = np.sqrt(self._vdot(G, self._vprecond(G)))
                        info[-1].update(J=J, gnorm=gn, cg_tol=tol_cur,
                                        cg=info[-1]["cg"] + aux["cg"]["iters"],
                                        cg_converged=aux["cg"]["converged"], seconds=time.time() - t0)
                        S, Y = [], []
                        p = self._vscale(self._vprecond(G), -0.5)
                        slope = self._vdot(G, p)
                    elif S:
                        S, Y = [], []
                        p = self._vscale(self._vprecond(G), -0.5)
                        slope = self._vdot(G, p)
                    else:
                        break
                if not accepted:
                    warnings.warn("MAPLensing.run: line search failed (inaccurate Wiener filter? check info['cg'] and "
                                  "cg_tol, or lower lmax_unl); stopping", RuntimeWarning, stacklevel=2)
                    break
                s_, y_ = self._vsub(x_new, x), self._vsub(G_new, G)
                sy = self._vdot(s_, y_)
                if sy > 1e-10 * np.sqrt(self._vdot(s_, s_) * self._vdot(y_, y_)):
                    S.append(s_)
                    Y.append(y_)
                    if len(S) > lbfgs_m:
                        S.pop(0)
                        Y.pop(0)
                x, J, G, aux = x_new, J_new, G_new, aux_new
                tol_cur = tol_next
                phis.append(x[0] if self.curl else x)
                if self.curl:
                    oms.append(x[1])
                gn = np.sqrt(self._vdot(G, self._vprecond(G)))
                info.append(dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_tol=tol_cur,
                                 cg_converged=aux["cg"]["converged"], step=step, seconds=time.time() - t0,
                                 mf_cg_bad=aux.get("mf", {}).get("cg_bad", 0)))
                if verbose:
                    print(f"iter {it + 1}: J = {J:.10e}, |g| = {gn / g0:.3e}, step = {step}, "
                          f"cg = {aux['cg']['iters']} (tol={tol_cur:.1e})")
                if callback is not None and callback(x, info[-1]) is True:
                    break
                if gn <= grad_tol * g0:
                    if tol_cur > float(cg_tol):
                        # Refine final Wiener filter at requested cg_tol
                        tol_cur = float(cg_tol)
                        J, G, aux = self.evaluate(x, d, u0=aux["u"], cg_tol=cg_tol, cg_maxiter=cg_maxiter,
                                                  mf0=mf0, mc_mf=mc_mf, mu=mu)
                        gn = np.sqrt(self._vdot(G, self._vprecond(G)))
                        info[-1]["J"] = J
                        info[-1]["gnorm"] = gn
                        info[-1]["cg"] += aux["cg"]["iters"]
                        info[-1]["cg_tol"] = tol_cur
                        info[-1]["cg_converged"] = info[-1]["cg_converged"] and aux["cg"]["converged"]
                        info[-1]["seconds"] = time.time() - t0
                        if gn <= grad_tol * g0:
                            break
                    else:
                        break
        # Ensure final xwf / xbar are solved at exact cg_tol if loop stopped early (e.g., already converged at init)
        if tol_cur > float(cg_tol) and len(phis) > 1:
            J, G, aux = self.evaluate(x, d, u0=aux["u"], cg_tol=cg_tol, cg_maxiter=cg_maxiter, mf0=mf0, mc_mf=mc_mf, mu=mu)
            gn = np.sqrt(self._vdot(G, self._vprecond(G)))
            info[-1]["J"] = J
            info[-1]["gnorm"] = gn
            info[-1]["cg"] += aux["cg"]["iters"]
            info[-1]["cg_tol"] = float(cg_tol)
            info[-1]["cg_converged"] = info[-1]["cg_converged"] and aux["cg"]["converged"]
            info[-1]["seconds"] = time.time() - t0

        _warn_cg("MAPLensing.run: the Wiener filter of the data", sum(not i["cg_converged"] for i in info),
                 len(info), "accepted evaluations (J and its gradient are then inaccurate)")
        if self.mf == "mc":
            _warn_cg("MAPLensing.run: the Wiener filter of the mean-field simulations",
                     sum(i.get("mf_cg_bad", 0) for i in info), len(info) * mc_mf.n_sims,
                     "simulation solves of accepted evaluations")
        reached_gradient = bool(np.isfinite(gn) and gn <= grad_tol * g0)
        converged = reached_gradient and bool(aux["cg"]["converged"]) and not aux.get("mf", {}).get("cg_bad", 0)
        if default_iter and not reached_gradient and len(info) > n_iter:
            warnings.warn(f"MAPLensing.run: |g| / |g(0)| = {gn / g0:.1e} > grad_tol = {grad_tol:g} after {n_iter} iterations; "
                          "continue with init=res, or raise n_iter", RuntimeWarning, stacklevel=2)
        if not keep_steps:
            phis, oms = ([None] * (len(a) - 1) + a[-1:] if a is not None else None for a in (phis, oms))
        res = MAPResult(phi=phis, xwf=aux["xwf"], xbar=aux["xbar"], info=info, solver=self, mf0=mf0, mf_qe=mf_qe,
                        Omega=oms, mf0_split=mf0_split, mf0_n=mf0_n, mf0_key=mf0_key, converged=converged)
        _warn_mf_noise(res)
        return res

    def load_result(self, file):
        """The MAPResult that MAPResult.save wrote to file, for this solver: one with the same sky, bands, spectra and noise.  Its
        arrays are read when they are used, and not kept, so that a list of many can be passed to calibrate_debias; the file
        must stay.  (dataclasses.replace does not apply to it.)"""
        return _SavedMAPResult(file, self)

    # ---- power-spectrum debiasing methods (delegating to debias.py) ---------------------------------------------
    def grad_qd_pair(self, st, xbar1, xwf1, xbar2, xwf2, curl=False):
        """Symmetrized quadratic gradient g^QD(phi; d_1, d_2) at fixed deflection state `st`."""
        from .debias import grad_qd_pair
        return grad_qd_pair(self, st, xbar1, xwf1, xbar2, xwf2, curl=curl)

    def map_response(self, it=None, spec_res=None, perp=True, curl=False, unl_filter=False):
        """Analytic isotropic response R_L at the observed-sky noise density (debias.map_response)."""
        from .debias import map_response
        return map_response(self, it=it, spec_res=spec_res, perp=perp, curl=curl, unl_filter=unl_filter)

    def map_n0(self, it=None, spec_res=None, perp=True, curl=False, norm="kappa", unl_filter=False, edges=None):
        """Analytic isotropic Gaussian noise bias N0_L = N0u_L / R_L^2 (debias.map_n0)."""
        from .debias import map_n0
        return map_n0(self, it=it, spec_res=spec_res, perp=perp, curl=curl, norm=norm, unl_filter=unl_filter,
                      edges=edges)

    def map_wiener(self, it=None, spec_res=None, perp=True, curl=False, unl_filter=False):
        """Analytic isotropic Wiener filter W_L = C_L / (C_L + N0_L) (debias.map_wiener)."""
        from .debias import map_wiener
        return map_wiener(self, it=it, spec_res=spec_res, perp=perp, curl=curl, unl_filter=unl_filter)

    def calibrate_debias(self, phis_hat, phis_in, phis_hat_b=None, **kw):
        """Simulation-calibrated MAP normalization and noise/RD-N0 model (debias.calibrate_debias)."""
        from .debias import calibrate_debias
        return calibrate_debias(self, phis_hat, phis_in, phis_hat_b=phis_hat_b, **kw)

    def rdn0_sims(self, seeds, **kw):
        """Simulations with another noise spectrum that calibrate the realization-dependent N0 (debias.rdn0_sims)."""
        from .debias import rdn0_sims
        return rdn0_sims(self, seeds, **kw)

    def rdn0(self, res=None, data=None, **kw):
        """Realization-dependent MAP noise bias (debias.map_rdn0); returns (rdn0, err)."""
        from .debias import map_rdn0
        return map_rdn0(self, res=res, data=data, **kw)

    def mc_n1(self, **kw):
        """Control-variate Monte Carlo N1 bias for the residual-lensed filter (debias.map_mc_n1); returns (n1, err)."""
        from .debias import map_mc_n1
        return map_mc_n1(self, **kw)

    def empirical_response(self, phis_hat, phis_in, **kw):
        """Empirical MAP transfer function W_cross / W_obs / R_pow_pair from simulations (debias.empirical_response)."""
        from .debias import empirical_response
        return empirical_response(self, phis_hat, phis_in, **kw)

    def split_half_mf(self, res, data, **kw):
        """Warm-started split-half MAP solves `(res_a, res_b)` from `res.mf0_split` (debias.split_half_mf)."""
        from .debias import split_half_mf
        return split_half_mf(self, res, data, **kw)

    def mf_noise_bias(self, res, W=None, **kw):
        """Split-half MC mean-field noise bias: linear effective-Hessian approximation or exact nonlinear with
        `res_split=` (debias.mf_noise_bias)."""
        from .debias import mf_noise_bias
        return mf_noise_bias(self, res, W=W, **kw)

    def debiased_spectrum(self, res, W=None, rdn0=None, n1=None, mf_bias="auto", **kw):
        """Debiased lensing power spectrum from a MAPResult (debias.debiased_spectrum)."""
        from .debias import debiased_spectrum
        return debiased_spectrum(self, res, W=W, rdn0=rdn0, n1=n1, mf_bias=mf_bias, **kw)
