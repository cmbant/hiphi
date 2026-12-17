"""
High-level interface: lensing (or curl) reconstruction for an experiment, with its normalization and biases.

    rec = Reconstruction(Experiment(delta_T=6, fwhm=1.4, lmin=30, lmax_T=3000, lmax_P=3000), fields="TEB")
    rec.response()       # true response R_L (full sky, non-perturbative: gradient + perpendicular spectra)
    rec.N0()             # Gaussian noise of the normalized estimator (kappa normalization by default)
    rec.N1()             # N1 (full sky at all L), rec.N1(matrix=True) also dN1_L / dC^phiphi_L'
    rec.N2(Ls)           # second-order pair bias (flat sky)

Spectra: a dict as returned by spectra.camb_spectra (keys len_*, grad_*, perp_*, pp), or None to compute them with
CAMB (camb_pars: a camb.CAMBparams, or keyword arguments for camb.set_params).  Weights: the lensed gradient spectra
by default (weights="grad"), "unl" or "len" for the unlensed or lensed spectra, perp_weights=True to include the
perpendicular spectra in the weights too.  The normalization always uses the true response, so N0 differs from 1/R
when the weights are not the response (e.g. the perpendicular spectra, present in the response but not in the
standard weights).  A custom estimator (estimators.Estimator, e.g. general separable weights) can be given as est.
"""
import warnings

import numpy as np

from . import spectra as _spectra
from .estimators import inverse_filter, lensing
from .flatsky import FlatSkyBiases, FlatN2
from .fullsky import FullSkyBiases
from .hybrid import LensingBiases


def norm_factor(L, norm):
    """Factor converting a power spectrum of phi (or the curl potential) to the normalization `norm`:
    "phi" (1), "kappa" ([L(L+1)]^2/4, also for omega), "deflection" (L(L+1))."""
    L = np.asarray(L, float)
    if norm == "phi":
        return np.ones_like(L)
    if norm == "kappa":
        return (L * (L + 1)) ** 2 / 4
    if norm == "deflection":
        return L * (L + 1)
    raise ValueError(f"norm must be 'phi', 'kappa' or 'deflection', not {norm!r}")


class Reconstruction:
    """Quadratic-estimator reconstruction of phi (curl=False) or of the curl potential for an experiment
    (spectra.Experiment).  fields: "T", "EB" (polarization) or "TEB" (GMV with joint=True, the default for TEB;
    joint=False filters T, E and B separately).  perp: include the perpendicular gradient spectra in the response
    (and so in the normalization and N1).  Lmax: largest reconstruction multipole (default 2 lmax, with lmax the
    largest multipole of the fields used, or est.lmax).  spec_lmax: multipole range of the CAMB spectra (default
    max(Lmax, lmax + 2500), as N1 needs C^phiphi to Lmax and N2 the response spectra to about lmax + 2000)."""

    def __init__(self, exp, fields="TEB", curl=False, spec=None, Lmax=None, perp=True, weights="grad",
                 perp_weights=False, joint=None, est=None, camb_pars=None, spec_lmax=None, **camb_kw):
        self.exp, self.fields, self.curl = exp, fields, curl
        if est is None and fields not in ("T", "EB", "TEB"):
            raise ValueError(f"fields must be 'T', 'EB' or 'TEB', not {fields!r}")
        if est is None and weights not in ("grad", "unl", "len"):
            raise ValueError(f"weights must be 'grad', 'unl' or 'len', not {weights!r}")
        if perp_weights and weights != "grad":
            raise ValueError("perp_weights adds the perpendicular gradient spectra to gradient weights (weights='grad')")
        if est is not None:
            lmax = est.lmax
        else:
            lmax = max(exp.lmax_T if "T" in fields else 0, exp.lmax_P if ("E" in fields or "B" in fields) else 0)
        self.lmax = lmax
        self.Lmax = 2 * lmax if Lmax is None else Lmax
        if spec is None:
            ls = spec_lmax or max(self.Lmax, lmax + 2500)
            if camb_pars is not None and camb_pars.max_l < ls + _spectra.CAMB_MARGIN:
                camb_pars = camb_pars.copy()
                camb_pars.set_for_lmax(ls)
            spec = _spectra.camb_spectra(ls, pars=camb_pars, **camb_kw)
        self.spec = spec
        if lmax > len(spec["len_TT"]) - 1:
            raise ValueError(f"the spectra end at {len(spec['len_TT']) - 1} < lmax = {lmax}")
        NT, NP = exp.noise(lmax)
        self.Ctot, self.Cresp, Cperp = _spectra.matrices(spec, lmax, NT, NP, perp=True)
        self.Cperp = Cperp if perp else None
        if est is None:
            if weights == "grad":
                Cw = self.Cresp
            elif weights == "unl":
                Cw = _spectra.matrices(spec, lmax, response="unl")[1]
            elif weights == "len":
                Cw = _spectra.matrices(spec, lmax, response="len")[1]
            joint = (fields == "TEB") if joint is None else joint
            F = inverse_filter(self.Ctot, exp.lmin, exp.lmax_T if "T" in fields else -1,
                               exp.lmax_P if "E" in fields else -1, joint=joint)
            est = lensing(lmax, Cw, F, fields, Lmax=self.Lmax, curl=curl,
                          Cperp=Cperp if perp_weights else None)
        self.est = est
        self._full = self._lb = self._flat = None
        self._R = None

    @property
    def clpp(self):
        """C^phiphi_L of the spectra (needed for N1 and N2)."""
        if "pp" not in self.spec:
            raise KeyError("the spectra have no 'pp' (C^phiphi), needed for N1 and N2")
        return np.asarray(self.spec["pp"], float)

    # ---- the calculations ----------------------------------------------------------------------------
    @property
    def full(self):
        """FullSkyBiases of the estimator with itself."""
        if self._full is None:
            self._full = FullSkyBiases(self.est, self.est, self.Ctot, self.Cresp, self.Lmax, Cperp=self.Cperp)
        return self._full

    @property
    def hybrid(self):
        """LensingBiases (full-sky N1 at all L with harmless truncations and exact low-L rows)."""
        if self._lb is None:
            self._lb = LensingBiases(self.est, self.est, self.Ctot, self.Cresp, self.Lmax, Cperp=self.Cperp)
        return self._lb

    @property
    def flat(self):
        if self._flat is None:
            self._flat = FlatSkyBiases(self.est, self.est, self.Ctot, self.Cresp, Cperp=self.Cperp)
        return self._flat

    # ---- normalized quantities -------------------------------------------------------------------------
    def response(self):
        """True response R_L, <xbar_LM> = R_L phi_LM (or the curl potential), L = 0..Lmax."""
        if self._R is None:
            self._R = self.full.response(curl=self.curl)
        return self._R

    def _normalize(self, Nu, L, norm):
        R = self.response()[L]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.abs(R) > 0, Nu / np.abs(R) ** 2, 0.0)
        return np.real_if_close(out * norm_factor(L, norm))

    def N0(self, norm="kappa"):
        """Gaussian reconstruction noise of the normalized estimator, L = 0..Lmax."""
        L = np.arange(self.Lmax + 1)
        return self._normalize(self.full.N0u(), L, norm)

    def N1(self, norm="kappa", matrix=False, **kw):
        """N1 bias (full sky, LensingBiases.N1u), L = 0..Lmax; matrix=True also returns dN1_L / dC^phiphi_L'
        (in the same normalization for N1, per unit C^phiphi_L')."""
        L = np.arange(self.Lmax + 1)
        res = self.hybrid.N1u(self.clpp, matrix=matrix, **kw)
        if not matrix:
            return self._normalize(res, L, norm)
        n1, mat = res
        R2 = np.abs(self.response()[L]) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(R2 > 0, norm_factor(L, norm) / R2, 0.0)
        return np.real_if_close(n1 * f), np.real_if_close(mat * f[:, None])

    def N2(self, Ls, norm="kappa", dl=30.0, nq=(32, 16), **kw):
        """Second-order pair bias N2 (flat sky, FlatN2) at the multipoles Ls, normalized with the full-sky
        response.  The response spectra must extend to about lmax + 2000 (spec_lmax).  kw: FlatN2 (shift, qmax,
        nthreads, partition) or FlatN2.N2u (qmin, quadrant, verbose) arguments."""
        Ls = np.atleast_1d(Ls).astype(int)
        if np.any((Ls < 0) | (Ls > self.Lmax)):
            raise ValueError(f"multipoles must be in 0..Lmax = {self.Lmax}")
        lr = len(self.spec["len_TT"]) - 1
        if lr < self.lmax + 1500:
            warnings.warn(f"the response spectra end at {lr}: N2 needs them to about lmax + 2000 = {self.lmax + 2000}")
        ukw = {k: kw.pop(k) for k in ("qmin", "quadrant", "verbose") if k in kw}
        _, Cr = _spectra.matrices(self.spec, lr)
        m = FlatN2(self.est, self.est, Cr, self.clpp, dl=dl, **kw)
        return self._normalize(m.N2u(Ls, nq=nq, **ukw), Ls, norm)

