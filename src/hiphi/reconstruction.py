"""
High-level interface: quadratic-estimator reconstruction (lensing, curl, or another field: amplitude modulation or
patchy tau, polarization rotation, point sources) for an experiment, with its normalization and biases.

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

Other fields (field="amp", "tau", "rot", "src"; estimators.quadratic): lensed-spectra weights by default, normalized by
the linear response to the field (with the lensed spectra), which is exact to first order in a field that vanishes
under the null hypothesis; their N0 and their lensing N1 are as for lensing (N1 non-perturbative in the lenses), and
response(field=...) gives cross-responses (e.g. of a lensing estimator to point sources, for bias hardening).
Hu-Okamoto estimators: pairs="TT,TE,EE,EB,TB" (a subset) with separately filtered fields.
"""
import itertools
import warnings
from copy import copy
from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline

from . import spectra as _spectra
from .estimators import (
    _TEB_INDEX,
    Estimator,
    Profile,
    Term,
    _check_field,
    _check_spectra_keys,
    _data_cov_maps,
    _is_source,
    _real_if_close,
    _real_per_L,
    _term_size,
    _used_fields,
    field_pairs,
    harden,
    inverse_filter,
    pad,
    pairs_fields,
    quadratic,
    squeezed,
    teb_matrix,
)
from .flatsky import FlatN2, FlatN32, FlatSkyBiases
from .flatsky.biases import _check_Ls
from .flatsky.derivatives import n1_cmb
from .flatsky.n32 import _check_table, tabulated
from .fullsky import FullSkyBiases
from .hybrid import LensingBiases
from .lens_bispectrum import LensBispectrum
from .moments import moment
from .spectra import _multipole

N2_RESP_MARGIN = 2000   # N2 needs the response spectra to lmax + N2_RESP_MARGIN (FlatN2 sets them to zero beyond)


_BB_NOTE = ("the estimator has BB pairs of a modulation field and the B modes in its band are up to {:.0%} lensing: "
            "its lensing bias then has a part of second order in C^phiphi from the BB pairs, comparable to N1 (0.1 N0 "
            "at L < 30 for polarization at 1 muK-arcmin), which N1 does not include: add the pair bias rec.N2(Ls) (and "
            "rec.N2_M(Ls) for the power of a single sky), or leave the BB pair out (e.g. pairs='EE,EB')")


def _bb_lensing_fraction(field, fields, pairs, exp, Ctot, Clen):
    """Largest fraction of lensing power in the observed B modes of the band, if the estimator of `field` (an
    amplitude modulation) has BB pairs; else 0."""
    if field not in ("amp", "tau") or (2, 2) not in field_pairs(fields, pairs):
        return 0.0
    ls = np.arange(max(getattr(exp, "lmin_pol", exp.lmin), 2), min(exp.lmax_P, len(Ctot) - 1) + 1)
    tot = Ctot[ls, 2, 2].real
    return float(np.max(np.where(tot > 0, Clen[ls, 2, 2].real / np.where(tot > 0, tot, 1.0), 0.0), initial=0.0))


def _lensing_field(field):
    return field in ("lens", "curl")


def _camb_pars_for(camb_pars, ls):
    """camb_pars (or None), copied and extended with set_for_lmax if it is not accurate to the multipole ls."""
    if camb_pars is None:
        return None
    if not camb_pars.DoLensing:
        raise ValueError("camb_pars.DoLensing must be True")
    need = max(ls, _spectra.CAMB_LMIN)
    if _spectra.camb_accurate_lmax(camb_pars) < need:
        nl = camb_pars.NonLinear
        camb_pars = camb_pars.copy()
        camb_pars.set_for_lmax(need, lens_output_margin=_spectra.CAMB_MARGIN)
        camb_pars.NonLinear = nl       # set_for_lmax switches on non-linear lensing
    return camb_pars


def field_norm(L, norm, field):
    """Square root of norm_factor for lensing and curl estimators, 1 for the other fields (left unscaled;
    field=None is treated as an unscaled custom field)."""
    if field is not None:
        _check_field(field)
    nf = norm_factor(L, norm)
    return np.sqrt(nf) if _lensing_field(field) else np.ones_like(nf)


def _check_input_spectra(spec, lmax):
    """Errors for spectra that are not finite (for 2 <= l <= lmax, or 2 lmax for C^phiphi) or auto-spectra that are negative,
    and warnings for those that look like D_l = l(l+1)C_l/2pi, or a lensing spectrum that is not raw C^phiphi.  Returns spec, or
    a copy with zeros in place of values at l < 2 that are not finite."""
    given = spec
    for k, C in given.items():
        if (k.startswith(("len_", "grad_", "perp_", "unl_")) or k == "pp") and np.ndim(C) == 1:
            top = 2 * lmax + 1 if k == "pp" else lmax + 1
            if not np.all(np.isfinite(np.asarray(C)[:2])):
                C = np.array(C, float)
                spec = {**spec, k: C}
                C[:2] = np.where(np.isfinite(C[:2]), C[:2], 0.0)
            C = np.asarray(C)[2:top]
            if not np.all(np.isfinite(C)):
                raise ValueError(f"spec[{k!r}] is not finite at l = {2 + np.flatnonzero(~np.isfinite(C))[0]}")
            if k in ("len_TT", "len_EE", "len_BB", "unl_TT", "unl_EE", "unl_BB", "pp") and np.any(C < 0):
                raise ValueError(f"spec[{k!r}] is negative at l = {2 + np.flatnonzero(C < 0)[0]}")
    for p in ("len_", "unl_"):
        tt, ee, te = (np.asarray(spec.get(p + k, 0.0)) for k in ("TT", "EE", "TE"))
        n = min(lmax + 1, *(np.size(x) for x in (tt, ee, te)))
        if n > 2 and np.any(bad := te[2:n] ** 2 > tt[2:n] * ee[2:n] * (1 + 1e-6)):
            raise ValueError(f"spec['{p}TE']^2 is larger than TT EE at l = {2 + np.flatnonzero(bad)[0]}")
    TT, pp = (np.asarray(spec[k]) if spec.get(k) is not None else np.zeros(0) for k in ("len_TT", "pp"))
    if len(TT) > 300 and 0 < TT[30] < 5 * TT[300]:                # C_30 / C_300 is about 20 for the CMB, D_30 / D_300 0.2
        warnings.warn("spec['len_TT'] falls too slowly with l for a CMB C_l: the spectra must be C_l, not "
                      "l(l+1)C_l/2pi", stacklevel=3)
    if len(pp) > 100 and pp[100] > 1e-10:                         # about 3e-15, against 1e-7 for [L(L+1)]^2 C_L / 2pi
        warnings.warn(f"spec['pp'][100] = {pp[100]:.1e} is far too large for C^phiphi_L: it must be the raw spectrum, not "
                      "[L(L+1)]^2 C_L/2pi or that of the convergence", stacklevel=3)
    return spec


def _flat_normalize(Nu, Ra, Rb, L, norm, fa, fb, full):
    """Nu / (Ra conj(Rb)) times the field normalizations: a flat-sky bias normalized by the flat-sky responses at the
    same multipoles (the ratio in which the curvature of the sky largely cancels at low L); zero where the full-sky
    response product `full` vanishes (e.g. temperature curl at L = 1), as the other normalized biases."""
    RR = np.where(np.abs(np.asarray(full)) > 0, np.asarray(Ra) * np.conj(np.asarray(Rb)), 0.0)
    nf = field_norm(L, norm, fa) * field_norm(L, norm, fb)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(RR) > 0, Nu * nf / np.where(np.abs(RR) > 0, RR, 1.0), 0.0)
    return _real_if_close(out)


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
    raise ValueError(f"norm must be 'phi', 'kappa' or 'deflection', not {norm!r}" + (
        "" if isinstance(norm, str) else " (N0, RDN0 and N1 are always at all L = 0..Lmax: index the result)"))


class Reconstruction:
    """Quadratic-estimator reconstruction of phi (curl=False) or of the curl potential for an experiment
    (spectra.Experiment), or of another field (field: estimators.FIELDS, "lens" by default, "curl" as curl=True).
    fields: "T", "EB" (polarization) or "TEB" (GMV with joint=True, the default for TEB; joint=False filters T, E and
    B separately); or pairs: Hu-Okamoto pairs (e.g. "EB" or "TT,TE,EE", separately filtered unless joint=True).  perp: include the perpendicular gradient spectra in the response
    (and so in the normalization and N1).  Lmax: largest reconstruction multipole (default 2 lmax, with lmax the
    largest multipole of the fields used, or est.lmax).  spec_lmax: multipole range of the CAMB spectra (default
    max(Lmax, 2 lmax, lmax + 2500): N1 needs C^phiphi to 2 lmax, N2 C^phiphi and the response spectra beyond
    lmax + 2000).

    weights: the CMB spectra in the weights: "grad" (lensed gradient spectra, the default for lensing and curl), "len" (lensed,
    the default for other fields) or "unl"; or, for fields="T", a part of the lensing information: "shear" or "dilation", the
    angular moments m = 2 and 0 of the full-sky weights (moments.moment, with options weights_kw, e.g. dict(sources="src")),
    or "squeezed-shear" or "squeezed-dilation", their approximation for lens multipoles much smaller than the CMB
    multipoles (estimators.squeezed).

    exp_grad: the Experiment (noise and multipole cuts) of a second data map from which the gradient leg (for the other fields
    the weighted leg) is made, e.g. a map cleaned of foregrounds, or cut at a lower lmax; exp is then the map of the other
    leg.  noise_cross: the noise common to the two maps: None: they are the same map, with different cuts (the noise
    must then be the same); 0: independent noise; or (N_T, N_P), cross-spectra of their noise from l = 0.
    symmetrize=True: the mean of the estimator and the one with the two maps exchanged; "optimal": their combination with the
    smallest N0 at each L, never noisier than either or the mean.  Each map has its own
    inverse-variance filter.  The maps enter the map-level functions as tuples (maps.qe_alm), and Ctot has the shape (2, 2,
    lmax + 1, 3, 3)."""

    def __init__(self, exp, fields="TEB", curl=False, spec=None, Lmax=None, perp=True, weights=None,
                 perp_weights=False, joint=None, est=None, camb_pars=None, spec_lmax=None, field=None, pairs=None,
                 exp_grad=None, noise_cross=None, symmetrize=False, weights_kw=None, **camb_kw):
        if curl is not None and not isinstance(curl, (bool, int, np.bool_, np.integer)):   # e.g. spectra as 3rd argument
            raise TypeError(f"curl must be True or False, not a {type(curl).__name__} (pass spectra as spec=)")
        if "lmax" in camb_kw:
            raise TypeError("Reconstruction has no lmax argument: the CMB multipoles are cut by the Experiment (lmax_T, "
                            "lmax_P), Lmax is the largest reconstruction multipole and spec_lmax the range of the CAMB "
                            "spectra")
        if field is None:
            field = "curl" if curl else (getattr(est, "field", None) or "lens")
        elif curl and field != "curl":
            raise ValueError(f"curl=True with field={field!r}")
        _check_field(field)
        self.field, self.curl = field, field == "curl"
        self.exp, self.fields, self.pairs, self.custom = exp, fields, pairs, est is not None
        self.exps = [exp] if exp_grad is None else [exp, exp_grad]
        if not (isinstance(symmetrize, (bool, int, np.bool_, np.integer)) or symmetrize == "optimal"):
            raise ValueError(f"symmetrize must be False, True or 'optimal', not {symmetrize!r}")
        if symmetrize == "optimal" and est is not None:
            raise ValueError("symmetrize='optimal' is for the estimators built here, not for est=")
        self.symmetrize = symmetrize if symmetrize == "optimal" else bool(symmetrize)
        if exp_grad is None and (noise_cross is not None or symmetrize):
            raise ValueError("noise_cross and symmetrize are for an estimator of two data maps (exp_grad)")
        if est is not None and est.nmaps != len(self.exps):
            raise ValueError(f"the estimator uses {est.nmaps} data maps, and {len(self.exps)} experiments are given "
                             "(exp and exp_grad)")
        lensing_field = _lensing_field(field)
        if weights is None:
            weights = "grad" if lensing_field else "len"
        if est is None:
            used = pairs_fields(field_pairs(fields, pairs))
        squeeze = weights in ("squeezed-shear", "squeezed-dilation")
        moments = weights in ("shear", "dilation")
        if est is None and not (squeeze or moments) and weights not in ("grad", "unl", "len"):
            raise ValueError("weights must be 'grad', 'unl', 'len', 'shear', 'dilation', 'squeezed-shear' or "
                             f"'squeezed-dilation', not {weights!r}")
        if weights_kw and not (moments and est is None):
            raise ValueError("weights_kw has options of weights='shear' and 'dilation'")
        if est is None and moments and exp_grad is not None:
            raise ValueError(f"weights={weights!r} is for one data map (weights='squeezed-{weights}' can use two)")
        if est is None and (squeeze or moments) and (field != "lens" or used != "T"):
            raise ValueError(f"weights={weights!r} is a temperature estimator of lensing (fields='T', field='lens')")
        if est is None and perp_weights and weights != "grad":
            raise ValueError("perp_weights adds the perpendicular gradient spectra to gradient weights (weights='grad')")
        if perp_weights and not lensing_field:
            raise ValueError("perp_weights is for lensing and curl estimators")
        if spec is not None and (camb_pars is not None or camb_kw):
            raise ValueError("pass either spec or CAMB parameters (camb_pars / keywords), not both")
        if est is not None:
            lmax = est.lmax
            used = "TEB"
        else:
            lmax = max(max(e.lmax_T if "T" in used else 0, e.lmax_P if ("E" in used or "B" in used) else 0)
                       for e in self.exps)
        self.lmax, self.used = lmax, used
        self.Lmax = 2 * lmax if Lmax is None else _multipole(Lmax, "Lmax")
        if spec is None:
            ls = spec_lmax or max(self.Lmax, 2 * lmax, lmax + 2500)   # lmax + 2500: N2 and N2_M for every field
            spec = _spectra.camb_spectra(ls, pars=_camb_pars_for(camb_pars, ls), **camb_kw)
        else:
            spec = _check_input_spectra(spec, lmax)
        self.spec = spec
        if lmax > len(spec["len_TT"]) - 1:
            raise ValueError(f"the spectra end at {len(spec['len_TT']) - 1} < lmax = {lmax}")
        noise = [e.noise(lmax, fields=used) for e in self.exps]
        self.Ctot, self.Cresp, Cperp = _spectra.matrices(spec, lmax, *noise[0], perp=True)
        Cmaps = [self.Ctot] + [_spectra.matrices(spec, lmax, *N)[0] for N in noise[1:]]
        self.Clen = _spectra.matrices(spec, lmax, response="len")[1]
        self.Cperp = Cperp if perp else None
        if est is None:
            if weights == "grad":
                Cw = self.Cresp
            else:
                Cw = _spectra.matrices(spec, lmax, response="unl")[1] if weights == "unl" else self.Clen
            joint = (fields == "TEB" and pairs is None) if joint is None else joint
            Fs = []
            for e, C in zip(self.exps, Cmaps):
                F = inverse_filter(C, e.lmin, e.lmax_T if "T" in used else -1,
                                   e.lmax_P if ("E" in used or "B" in used) else -1, joint=joint,
                                   lmin_P=getattr(e, "lmin_pol", None))
                if not np.any(F):
                    raise ValueError(f"no multipoles are used: check lmin = {e.lmin}, lmax_T = {e.lmax_T}, "
                                     f"lmax_P = {e.lmax_P} of the experiment")
                Fs.append(F)
            F = Fs[0] if len(Fs) == 1 else np.array(Fs)
            if squeeze:
                est = squeezed(lmax, self.Clen, F, weights.split("-")[1], Lmax=self.Lmax, symmetrize=bool(symmetrize))
            elif moments:
                est = moment(lmax, self.Cresp, F, weights, Lmax=self.Lmax, **(weights_kw or {}))
            else:
                est = quadratic(lmax, Cw, F, field, fields, pairs, Lmax=self.Lmax,
                                Cperp=Cperp if perp_weights else None, symmetrize=bool(symmetrize))
            self._bb_lens = max(_bb_lensing_fraction(field, fields, pairs, e, C, self.Clen)
                                for e, C in zip(self.exps, Cmaps))
        else:
            self._bb_lens = 0.0
        # Positive infinity marks missing data. Project out the missing
        # component after constructing the filter, before any spin transform.
        for d, (C, (NT, NP)) in enumerate(zip(Cmaps, noise)):
            for i, N in enumerate((NT, NP, NP)):
                missing = np.isposinf(N)
                if np.any(est.filter(d)[missing, :, i]):
                    raise ValueError("a filter uses a mode with infinite noise")
                C[missing, i, :] = 0
                C[missing, :, i] = 0
        if exp_grad is not None:
            C01 = _maps_cov(spec, lmax, exp, exp_grad, used, used, noise_cross)
            self.Ctot = np.array([[Cmaps[0], C01], [np.swapaxes(C01, 1, 2), Cmaps[1]]])
        self._noise = np.array([[_common_noise(lmax, e, g, used, used, None if i == j else noise_cross) for j, g in enumerate(self.exps)]
                                for i, e in enumerate(self.exps)])          # (map, map, T or P, l)
        self._uses = np.array([[est.filter(d)[:, :, i].any(axis=(1, 2)) for i in ([0], [1, 2])] for d in range(len(self.exps))])
        if est is not None:
            for e, u in zip(self.exps, self._uses):
                for N, k in ((e.N_T, 0), (e.N_P, 1)):
                    top = np.flatnonzero(u[k])
                    if N is not None and len(top) and top[-1] >= len(N):
                        raise ValueError(f"the filter of est uses multipoles to l = {top[-1]}, but N_{'TP'[k]} of the experiment ends "
                                         f"at {len(N) - 1}")
        if exp_grad is not None:
            _check_noise(self._noise, self._uses)
        self.one_map = exp_grad is None or noise_cross is None            # one data map (with one set of cuts or two)
        self.est = est
        self._full = self._lb = None
        self._R = None
        if self.symmetrize == "optimal":
            self._mean = est                                       # with equal weights (for hardened)
            self.est = self._weight_orders(self._order_weights(*(self._order(i).est for i in (0, 1))))

    def _order(self, i):
        """The reconstruction with one half of a symmetrized estimator: the gradient leg from map 1 (i = 0) or map 0"""
        n = len(self._mean.terms) // 2
        out = copy(self)
        out.est = copy(self._mean)
        out.est.terms = self._mean.terms[i * n:(i + 1) * n]
        out.symmetrize = True                                  # (for the source estimators of hardened)
        out._full = out._lb = out._R = None
        return out

    def _weight_orders(self, w):
        """The symmetrized estimator with its two halves multiplied by w[0]_L and w[1]_L"""
        n = len(self._mean.terms) // 2
        est = copy(self._mean)
        est.terms = [Term(t.A, t.B, np.asarray(t.h) * w[i // n]) for i, t in enumerate(self._mean.terms)]
        return est

    def _order_weights(self, a, b):
        """Weights (2, Lmax + 1) of the unnormalized estimators a and b in their minimum-variance combination, C^-1 R for their
        N0 matrix C and responses R (for a unit sum of |w|); equal where a and b are the same estimator."""
        def biases(x, y):
            return FullSkyBiases(x, y, self.Ctot, self.Cresp, self.Lmax, Cperp=self.Cperp, Clen=self.Clen)
        Ra, Rb = (np.real(biases(x, x).response(field=self.field)) for x in (a, b))
        Na, Nb, Nab = (np.real(biases(x, y).N0u()) for x, y in ((a, a), (b, b), (a, b)))
        w = np.array([Nb * Ra - Nab * Rb, Na * Rb - Nab * Ra]) * np.where(Ra + Rb < 0, -1.0, 1.0)
        size = np.abs(w).sum(axis=0)
        ok = (Na * Nb - Nab ** 2 > 1e-8 * Na * Nb) & (size > 0)
        return np.where(ok, w / np.where(ok, size, 1.0), 0.5)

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
            self._full = FullSkyBiases(self.est, self.est, self.Ctot, self.Cresp, self.Lmax, Cperp=self.Cperp,
                                       Clen=self.Clen)
        return self._full

    @property
    def hybrid(self):
        """LensingBiases (full-sky N1 at all L with harmless truncations and exact low-L rows)."""
        if self._lb is None:
            self._lb = LensingBiases(self.est, self.est, self.Ctot, self.Cresp, self.Lmax, Cperp=self.Cperp,
                                     Clen=self.Clen)
        return self._lb

    @property
    def flat(self):
        """FlatSkyBiases of the estimator with itself (flat-sky responses, N0, N1)."""
        return self.hybrid.flat

    # ---- normalized quantities -------------------------------------------------------------------------
    def response(self, field=None):
        """True response R_L, <xbar_LM> = R_L x_LM to the estimator's own field (phi, the curl potential, ...), L =
        0..Lmax (real unless the estimator has a complex response); field: the (unnormalized) cross-response to
        another field (FullSkyBiases.response), e.g. "src" for the point-source response of a lensing estimator."""
        if field is not None and field != self.field:
            return self._real(self.full.response(field=field))
        if self._R is None:
            self._R = self.full.response(field=self.field)
        return self._real(self._R)

    def _real(self, R):
        """The response R_L as a real array if it is one"""
        return _real_per_L(R, _term_size(self.est, len(R) - 1))

    def primary_lensing(self, norm="kappa"):
        """For an estimator of a field other than lensing: its first-order lensing bias from the response to the lenses,
        |R^phi_L / R_L|^2 C^phiphi_L (L = 0..Lmax), which adds to N1 (the lensing N1 of rec.N1()) at first order in
        C^phiphi.  Bias hardening removes it."""
        if _lensing_field(self.field):
            raise ValueError("for a lensing or curl estimator the primary term is the signal (or zero)")
        L = np.arange(self.Lmax + 1)
        if len(self.clpp) - 1 < self.Lmax:
            raise ValueError(f"clpp ends at L = {len(self.clpp) - 1} < Lmax = {self.Lmax}, needed for primary_lensing")
        Rp = self.full.response(field="lens")
        return self._normalize(np.abs(Rp) ** 2 * self.clpp[:self.Lmax + 1], L, norm)

    def normalize(self, xbar, norm="kappa"):
        """Normalized estimate from the unnormalized xbar of maps.qe_alm (xbar[L, Lmax + M], or any array whose
        first axis is L = 0..): xbar_LM / R_L, times L(L+1)/2 for norm="kappa" (the default, as for N0 and N1;
        sqrt(L(L+1)) for "deflection", 1 for "phi") for lensing and curl; zero where R_L = 0.  This does not subtract the mean field.
        Subtract it before taking the power, including the isotropic monopole for scalar modulations and sources.
        The disconnected variance is N0(norm). A lensed sky also contains connected biases."""
        xbar = np.asarray(xbar)
        if xbar.ndim < 1 or xbar.shape[0] == 0:
            raise ValueError("xbar must have at least one multipole along axis 0")
        L = np.arange(xbar.shape[0])
        if L[-1] > self.Lmax:
            raise ValueError(f"xbar extends to L = {L[-1]} > Lmax = {self.Lmax} (its first axis is L, as in the output "
                             "of maps.qe_alm)")
        R = self._response()[L]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(np.abs(R) > 0, field_norm(L, norm, self.field) / np.where(np.abs(R) > 0, R, 1.0), 0.0)
        return xbar * f.reshape((-1,) + (1,) * (xbar.ndim - 1))

    def _response(self):
        self.response()
        return self._R

    def _n2_response(self, Ls, shift):
        fb = FlatSkyBiases(self.est, self.est, self.Ctot, self.Cresp, shift=shift,
                           Cperp=self.Cperp, Clen=self.Clen, Lmax=self.Lmax)
        return fb.response(Ls, field=self.field)

    def _grad_matrix(self):
        """TEB matrices of the lensed gradient spectra, to the end of the shortest"""
        g = {n: np.asarray(self.spec[f"grad_{n}"]) for n in ("TT", "EE", "BB", "TE") if f"grad_{n}" in self.spec}
        lr = min(map(len, g.values())) - 1
        return teb_matrix(lr, *(g[n][:lr + 1] if n in g else None for n in ("TT", "EE", "BB", "TE")))

    def _n2_resp(self, qmax=None):
        """Response spectra for N2, to the end of the gradient spectra, which must reach lmax + margin."""
        if "grad_TT" not in self.spec:
            raise KeyError("the spectra have no grad_TT (needed for N2)")
        Cg = self._grad_matrix()
        lr = len(Cg) - 1
        margin = N2_RESP_MARGIN if qmax is None else min(N2_RESP_MARGIN, int(np.ceil(float(qmax))))
        if lr < self.lmax + margin:
            raise ValueError(f"the response spectra end at {lr} < lmax + {margin} = {self.lmax + margin}, "
                             "needed for N2 (spec_lmax)")
        return Cg

    def _n2_gradgrad(self, f2, lr):
        """Gradient-gradient spectra for FlatN2 to lr (f2 "exact"), or None for the gradient-spectrum form ("grad");
        f2=None: "exact" when the spectra have gradgrad."""
        if f2 is None:
            f2 = "exact" if "gradgrad" in self.spec else "grad"
        if f2 == "grad":
            return None
        if f2 != "exact":
            raise ValueError(f"f2 must be 'exact' or 'grad', not {f2!r}")
        if "gradgrad" not in self.spec:
            raise KeyError("f2='exact' needs the gradient-gradient spectra (spec['gradgrad'], as from "
                           "camb_spectra)")
        gg = np.asarray(self.spec["gradgrad"])
        if len(gg) - 1 < lr:
            raise ValueError(f"the gradient-gradient spectra end at {len(gg) - 1} < {lr}, the end of the response "
                             "spectra used for N2")
        return gg[:lr + 1]

    def likelihood_data(self, edges, fsky=1.0, weights="variance", bias=None, flat=True, *, dl=None, step=None):
        """The ingredients of a Gaussian likelihood of the lensing power spectrum in the bands edges[b] <= L < edges[b +
        1]: windows, fiducial spectra and biases, the linear dependence of the bands on C^kappakappa and on the lensed
        CMB spectra, and the Gaussian covariance: a likelihood.LikelihoodData, with methods for the data and the model
        (bandpowers, theory) and to write a dataset for Cobaya (save_cmblikes).

        fsky: the sky fraction, for the covariance.  weights: those of the multipoles in each band: "variance",
        C^kappakappa_L / Var(C_L), "uniform", or an array over L.  bias: other biases to subtract with N1, e.g. N2 and
        N32 interpolated to L = 0..Lmax (kappa). flat selects the fiducial N1 and its lensing matrix.
        dl and step affect only the grid and spline of the CMB derivatives (see cmb_derivatives)."""
        from .likelihood import LikelihoodData
        return LikelihoodData(self, edges, fsky, weights, bias, flat, dl=dl, step=step)

    def hardened(self, against=("src",), source_fields=None):
        """Bias-hardened reconstruction (Namikawa, Hanson & Takahashi 2013, generalized to any number of sources):
        the estimator xbar - sum_j a^j_L sbar^j, with the quadratic estimators s^j of the fields `against` (e.g.
        "src" for point sources, an estimators.Profile for sources of a given shape, "amp" or "tau" for a modulation) built with the same filter, and a_L chosen so that
        the response to every field in `against` vanishes (pass all the fields in one call: a hardened reconstruction
        cannot be hardened again).  source_fields: the fields of the source estimators
        (default: temperature for sources, else those of this reconstruction).  Returns a Reconstruction of the
        hardened estimator (normalized by its own true response; N0, N1 and the cross-responses then follow)."""
        against = (against,) if isinstance(against, (str, Profile)) else tuple(against)
        if getattr(self, "hardened_against", ()):       # the new sources would respond to the earlier fields again
            raise ValueError(f"already hardened against {self.hardened_against}: pass all the fields in one call")
        if self.field in against:
            raise ValueError(f"cannot harden a {self.field!r} estimator against its own field")
        if self.symmetrize == "optimal":                # the weights with the smallest N0 after the hardening
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                parts = [self._order(i).hardened(against, source_fields) for i in (0, 1)]
            for m, c in {str(c.message): c.category for c in caught}.items():
                if not m.startswith("null target"):     # (one order is enough, see below)
                    warnings.warn(m, c, stacklevel=2)
            null = np.array([r._response() == 0 for r in parts])
            w = self._order_weights(*(r.est for r in parts))
            w = np.where(null.any(axis=0) & ~null.all(axis=0), ~null, w)                            # only the order that has a response
            rec = copy(self)
            rec.est = copy(parts[0].est)                # (each half has no response to the fields, and so neither has any combination)
            rec.est.terms = [Term(t.A, t.B, np.asarray(t.h) * wi[:len(t.h)]) for r, wi in zip(parts, w) for t in r.est.terms]
            rec.est.real_field = all(r.est.real_field for r in parts)
            rec.hardened_against = against
            rec._full = rec._lb = rec._R = None
            rec._response()
            rec._R[null.all(axis=0)] = 0
            lost = null.all(axis=0) & (self._response() != 0)
            if np.any(lost):
                warnings.warn(f"null target response after hardening at L={np.flatnonzero(lost)}", stacklevel=2)
            return rec
        srcs = []
        for f in against:
            fl = source_fields or ("T" if _is_source(f) else self.fields)
            pr = None if (_is_source(f) or source_fields) else self.pairs
            Cw_s = self.Cresp if _lensing_field(f) else self.Clen
            srcs.append(quadratic(self.lmax, Cw_s, self.est.F, field=f, fields=fl, pairs=pr, Lmax=self.Lmax,
                                  symmetrize=self.symmetrize))

        def resp(e, k):
            return FullSkyBiases(e, e, self.Ctot, self.Cresp, self.Lmax, Cperp=self.Cperp,
                                 Clen=self.Clen).response(field=k)
        Rx = np.array([resp(self.est, k) for k in against])                     # (k, L)
        Rs = np.array([[resp(s, k) for k in against] for s in srcs])            # (j, k, L)
        n = len(against)
        a = np.zeros((n, self.Lmax + 1), complex)
        bad = []
        if n:
            for L in range(self.Lmax + 1):
                M = Rs[:, :, L].T                                               # M[k, j] = R^{s_j, k}
                rn = np.max(np.abs(M), axis=1)
                if np.all(rn > 0):
                    M1 = M / rn[:, None]
                    cn = np.max(np.abs(M1), axis=0)
                    if np.all(cn > 0):
                        Ms = M1 / cn[None, :]
                        if np.linalg.matrix_rank(Ms) == n:
                            a[:, L] = np.linalg.solve(Ms, Rx[:, L] / rn) / cn
                            continue
                # Retain consistent constraints even if another source is blind here.
                scale = np.where(rn > 0, rn, 1.0)
                M1 = M / scale[:, None]
                cn = np.max(np.abs(M1), axis=0)
                cn = np.where(cn > 0, cn, 1.0)
                Ms, rhs = M1 / cn, Rx[:, L] / scale
                sol = np.linalg.lstsq(Ms, rhs, rcond=1e-12)[0]
                if np.linalg.norm(Ms @ sol - rhs) <= 1e-10 * np.linalg.norm(rhs):
                    a[:, L] = sol / cn
                else:
                    bad.append(L)
        if bad:
            warnings.warn(f"hardening against {tuple(against)} is degenerate (dependent source responses) at "
                          f"{len(bad)} multipoles from L = {bad[0]}: left unhardened there", stacklevel=2)
        a = _real_if_close(a)
        est = harden(self.est, srcs, a)
        rec = copy(self)
        rec.est = est
        rec.hardened_against = against
        rec._full = rec._lb = rec._R = None
        if n:
            # Cancellation of the target itself leaves no stable normalization.
            parts = a * np.array([resp(s, self.field) for s in srcs])
            scale = np.abs(self._response()) + np.sum(np.abs(parts), axis=0)
            lost = (scale > 0) & (np.abs(rec._response()) <= 1e-8 * scale)            # (round-off can be 1e-9)
            rec._R[scale == 0] = 0
            # Near the end of the range of L there are few pairs of multipoles.  If there are no more of them than fields to which the
            # response is cancelled, the response to the target is cancelled too
            if not self.custom:
                pr = field_pairs(self.fields, self.pairs)
                for L in range(self.est.sky_top - 2 * n - 2, min(self.est.sky_top, self.Lmax) + 1):
                    if L > 0 and scale[L] > 0 and L not in bad:
                        respond = np.abs(Rx[:, L]) ** 2 > 1e-20 * np.abs(self._response()[L] * np.einsum("kk->k", Rs[:, :, L]))
                        lost[L] |= _count_pairs(self.est, pr, L, self.field in ("curl", "rot")) <= np.sum(respond)
            if np.any(lost):
                warnings.warn(f"null target response after hardening at L={np.flatnonzero(lost)}", stacklevel=2)
                rec._R[lost] = 0
        rec._bb_lens = self._bb_lens
        return rec

    def cross(self, other, noise_cross=None):
        """CrossReconstruction of this estimator with another Reconstruction's (same spectra; lmax and Lmax may differ).
        noise_cross: the noise common to the data maps of the two (CrossReconstruction): None when they are the same maps,
        0 for maps with independent noise (other experiments, or splits of the data)."""
        return CrossReconstruction(self, other, noise_cross)

    def _normalize(self, Nu, L, norm):
        R = self._response()[L]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.abs(R) > 0, Nu / np.abs(R) ** 2, 0.0)
        return _real_if_close(out * field_norm(L, norm, self.field) ** 2)

    def N0(self, norm="kappa", depth=None):
        """Gaussian reconstruction noise of the normalized estimator, L = 0..Lmax (norm: for lensing and curl
        estimators; other fields are not rescaled).  Zero, not infinite, where the estimator has no response (L = 0 and
        L > 2 lmax): leave those L out of sums over C / (C + N0).
        depth: (m1, m2) of maps.depth_moments, for a noise variance that varies over the observed area while the filter
        does not: the mean of the N0 of the local depth, with the noise of the model that measured from masked maps."""
        L = np.arange(self.Lmax + 1)
        Nu = self.full.N0u() if depth is None else _n0u_depth(self.est, self.est, self.Ctot, self.Clen, self.Cresp, self.Lmax, depth)
        return self._normalize(Nu, L, norm)

    def RDN0(self, cl_data, norm="kappa", cl_model=None, depth=None):
        """Semi-analytic realization-dependent N0, L = 0..Lmax: N0[Chat, C] + N0[C, Chat] - N0[C, C] = N0[Chat] -
        N0[Chat - C] (2 N0[Chat, C] - N0[C, C] when N0 is symmetric in its two covariance slots).  cl_data: the
        measured total spectra Chat of the data maps that enter the estimator (beam-deconvolved signal plus noise, as
        maps.alm_power of tlm, elm, blm), a dict with the active spectra from TT, EE, BB, TE and optionally TB, EB
        (each at least to the cut of its fields), or an (lmax + 1, 3, 3) TEB matrix; cl_model: the total spectra C of the simulations (same formats; default
        self.Ctot), when they differ from the filter model.  For an estimator of two data maps: a dict {(i, j): spectra} of the map i
        with the map j, (0, 0), (0, 1) and (1, 1), each in these formats, or an array like self.Ctot.  Subtracting it from the data
        power spectrum removes N0 to first order in Chat - C (the isotropic part of the Monte Carlo RDN0 with
        simulations of spectrum C); equal to N0 for Chat = C.
        depth: (m1, m2) of maps.depth_moments, for a noise variance that varies over the observed area while the filter does
        not (as N0), where the isotropic formula is too low by a few per cent of N0.  Chat - C is then taken to be noise with
        that variation; for a difference in the spectra of the sky the correction is wrong by a factor between m1 and m2 / m1."""
        L = np.arange(self.Lmax + 1)
        return self._normalize(_rdn0u(self.est, self.est, self.Ctot, cl_data, self.Cresp, self.Lmax, cl_model, depth, self.Clen), L,
                               norm)

    def N1(self, norm="kappa", matrix=False, clpp=None, flat=False, **kw):
        """N1 bias (full sky, LensingBiases.N1u), L = 0..Lmax; matrix=True also returns dN1_L / dC^phiphi_L'
        (in the same normalization for N1, per unit C^phiphi_L').  clpp: the lensing spectrum in the trispectrum
        (default the model's, self.clpp; e.g. a residual spectrum after delensing); flat=True: the flat-sky N1
        with exact full-sky rows for L <= Lswitch = 30 (LensingBiases.N1u_flat, same output, more than twice as fast, and much
        faster still for estimators of many terms).  kw: LensingBiases.N1u (or N1u_flat) arguments, e.g. Lmax.

        N1 is the bias of first order in C^phiphi (with the non-perturbative response spectra); the terms of second
        order are N2 (pair) and N2_M (mean).  For an amplitude estimator ("amp", "tau") with BB pairs N2 is
        comparable to N1 when the B modes are lensing dominated (the B modes are themselves of first order in the
        lenses): a warning is given when more than 30% of the B power in the band is lensing (not for a custom
        est=, whose pairs are not known)."""
        if self._bb_lens > 0.3:
            warnings.warn(_BB_NOTE.format(self._bb_lens), stacklevel=2)
        h = self.hybrid
        res = (h.N1u_flat if flat else h.N1u)(self.clpp if clpp is None else clpp, matrix=matrix, **kw)
        L = np.arange(len(res[0] if matrix else res))
        if not matrix:
            return self._normalize(res, L, norm)
        n1, mat = res
        R2 = np.abs(self._response()[L]) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(R2 > 0, field_norm(L, norm, self.field) ** 2 / R2, 0.0)
        return _real_if_close(n1 * f), _real_if_close(mat * f[:, None])

    def N2(self, Ls, norm="kappa", dl=None, nq=(32, 16), f2=None, clpp=None, **kw):
        """Second-order pair bias N^(2)_P (flat sky, FlatN2) at the multipoles Ls, normalized with the flat-sky
        response at the same multipoles (equal to the full-sky one to about 1e-4 above L ~ 100); see N2_M for the
        second-order mean-squared bias N^(2)_M.  For any field (the lensing bias of the other estimators); it is
        the second-order part of the Monte Carlo N1 of maps.mc_n1, whose skies share lenses but not the CMB.  The response spectra must extend to about lmax + 2000 (spec_lmax).  f2: the second-order
        response, "exact" (CAMB's lensed gradient-gradient spectra, spec["gradgrad"]; the default when present) or
        "grad" (the lensed gradient spectra in its place).  clpp: lens spectrum (default the model's, self.clpp; for an
        iterative estimator see IterativeLensing.N2).  dl: lattice spacing (default lmax / 100, at most 30).  kw: FlatN2 (shift,
        qmax, nthreads, partition) or FlatN2.N2u (qmin, quadrant, verbose, batch, single) arguments.  The flat sky misses the
        curvature of the sky at low L (at L = 1 the flat-sky response is 1.7 (T) to 35 (EB) times the full-sky one for
        lmax = 150, which is why the normalization is flat sky too), so N2 at L below about 10 is only indicative."""
        Ls = _check_Ls(Ls)
        if np.any(Ls > self.Lmax):
            raise ValueError(f"multipoles must be in 0..Lmax = {self.Lmax}")
        field_norm(Ls, norm, self.field)                      # (checks norm before the long calculation)
        ukw = {k: kw.pop(k) for k in ("quadrant", "verbose", "batch", "single") if k in kw}
        resp = self._n2_resp(kw.get("qmax"))
        gg = self._n2_gradgrad(f2, len(resp) - 1)
        m = FlatN2(self.est, self.est, resp, self.clpp if clpp is None else clpp, dl=dl, gradgrad=gg, **kw)
        R = self._n2_response(Ls, m.shift)
        return _flat_normalize(m.N2u(Ls, nq=nq, **ukw), R, R, Ls, norm,
                               self.field, self.field, self._response()[Ls])

    def N2_M(self, Ls, norm="kappa", f2=None, nq=(40, 32), qmin=2.0, qmax=None, clpp=None, **kw):
        """Second-order mean-squared power-spectrum bias N^(2)_M (flat sky, FlatKernels.N2_M) at the multipoles Ls:
        (1/2) int_q |R2(L; q, L - q)|^2 C^phiphi_q C^phiphi_|L - q| (the counterpart of the pair bias N2 = N^(2)_P).
        Normalized with the kernel-grid response (cancelling quadrature error)
        and zeroed where the full-sky response vanishes.  The response spectra must extend to about lmax + 2000
        (spec_lmax) and the lens modes run to qmax (default max(2 lmax, lmax + 2000), at least that of N2; C^phiphi must reach
        it).  f2: "exact" (spec["gradgrad"], default when present) or "grad"; clpp: lens spectrum (default the model's,
        self.clpp; for an iterative estimator see IterativeLensing.N2_M); nq: (radial, angular) points of the
        log-polar grid of lens modes; kw: FlatKernels grid options (shift, grid, nr, nphi, dl, edge, nthreads, resp;
        here dl is the cell of grid="cart" for the CMB modes, not the lens-mode step of N2) or mirror."""
        Ls = _check_Ls(Ls)
        if np.any(Ls > self.Lmax):
            raise ValueError(f"multipoles must be in 0..Lmax = {self.Lmax}")
        self._n2_resp(qmax)
        mkw = {k: kw.pop(k) for k in ("mirror",) if k in kw}
        k = self.bispectrum(f2=f2, _noise=False, **kw)     # (N2_M does not depend on the noise)
        out = k.N2_M(Ls, self.clpp if clpp is None else clpp, norm=norm, nq=nq, qmin=qmin, qmax=qmax, **mkw)
        return np.where(np.abs(self._response()[Ls]) > 0, out, 0.0)

    def N32(self, Ls, bispectrum, norm="kappa", bnorm="kappa", f2=None, tabulate=None, parts=False, dl=None, nq=(24, 12),
            nq_mean=(40, 32), qmin=2.0, qmax=None, nthreads=None, **kw):
        """N^(3/2) bias of the power spectrum at the multipoles Ls (flat sky): the terms of first order in the bispectrum of the
        lenses (large-scale structure and post-Born), which RDN0 does not remove (flatsky.n32): the mean term,
        FlatKernels.N32_M, plus the pair term, FlatN32.

        bispectrum: B(L1, L2, L3), a symmetric function of three one-dimensional arrays of (non-integer) multipoles, of the
        convergence (bnorm="kappa"; "phi" or "deflection" for these fields), e.g. a LensBispectrum.  tabulate=True
        interpolates it from a table (flatsky.n32.TabulatedBispectrum) from qmin - shift to qmax, worthwhile for a function
        slower than about a microsecond a triangle, as it is evaluated at 10^7-10^8 triangles; the function must then be
        defined to 2 qmax.  The default (None) does so for a LensBispectrum only, which keeps the table for the next call.
        parts=True returns (mean, pair) in place of the sum.  f2: the second-order response, as for N2.
        qmin, qmax: range of the lens modes (default to lmax + 2000).  dl, nq: lattice spacing (default lmax / 70, at most 40)
        and polar grid of the pair term, as N2; nq_mean: polar grid of the mean term.  kw: FlatN32 / FlatN32.N32u options
        (shift, half, batch, single, verbose) or mirror (for the mean term)."""
        return _n32(self, self, self, self.est, self.est, Ls, bispectrum, norm, bnorm, f2, tabulate, parts, dl, nq, nq_mean,
                    qmin, qmax, nthreads, kw)

    def N32_cross(self, Ls, bispectrum, norm="kappa", bnorm="kappa", f2=None, nq=(40, 32), qmin=2.0, qmax=None, **kw):
        """N^(3/2) bias of the cross-spectrum of this reconstruction with an external field a, e.g. galaxies, at the multipoles
        Ls (flat sky, FlatKernels.N32_cross).  bispectrum: B(L1, L2, L3) of two lens modes (L1 and L2, in the normalization bnorm) and a
        (L3), a function of arrays of multipoles; it is evaluated at only about 600 triangles for each L, so there is no table here
        (a TabulatedBispectrum is for functions symmetric in all three arguments alone).  kw: FlatKernels grid options or mirror."""
        Ls = _check_Ls(Ls)
        if np.any(Ls > self.Lmax):
            raise ValueError(f"multipoles must be in 0..Lmax = {self.Lmax}")
        field_norm(Ls, norm, self.field)
        field_norm(1.0, bnorm, "lens")
        qmax = self.lmax + 2000.0 if qmax is None else float(qmax)
        _check_table(bispectrum, qmax)
        self._n2_resp(qmax)
        mkw = {k: kw.pop(k) for k in ("mirror",) if k in kw}
        if len(Ls) == 0:
            return np.zeros(0, float)
        k = self.bispectrum(f2=f2, _noise=False, **kw)
        out = k.N32_cross(Ls, bispectrum, norm=norm, bnorm=bnorm, nq=nq, qmin=qmin, qmax=qmax, **mkw)
        return np.where(np.abs(self._response()[Ls]) > 0, out, 0.0)

    def bispectrum(self, y=None, z=None, f2=None, resp=None, _noise=True, **kw):
        """Flat-sky kernels of the bispectrum biases of this estimator (at L1) with the reconstructions y (at L2)
        and z (at L3) (default y = self, z = y; the same spectra and noise): flatsky.bispectrum.FlatKernels with
        this reconstruction's spectra, whose methods R, S, T0, pair_kernels and T1 give the normalized kernels on a
        triangle of multipoles (R2u, Su, T0u, pair_loops and T2loop at wavevectors for the unnormalized ones, and
        N2_M / N2_Mu for the second-order mean-squared power bias).  f2: the
        second-order response for R, pair_loops S3u and N2_M, "exact" (spec["gradgrad"], default when present) or "grad".
        resp: optional normalizing responses, either one 1D array indexed by L (e.g. rec.response()) or a 3-tuple
        (R_x, R_y, R_z) with None entries falling back to this grid's response; default: the responses on the kernel
        grid.  Note that R(L1, L2, L3) needs response spectra (and gradgrad) to lmax + max(L2, L3): pass a larger
        spec_lmax whenever max(L2, L3) exceeds spec_lmax - lmax (by default max(Lmax, 2 lmax, lmax + 2500) - lmax
        for all fields).  kw: FlatKernels grid options (shift, grid, nr,
        nphi, dl, edge, nthreads)."""
        from .flatsky.bispectrum import FlatKernels
        y = self if y is None else y
        z = y if z is None else z
        if any(isinstance(r.field, Profile) for r in (self, y, z)):
            raise NotImplementedError("the bispectrum kernels and N2_M are not available for the estimator of a source field "
                                      "with a profile (they are for estimators hardened against one)")
        if _noise and any(len(r.exps) > 1 for r in (self, y, z)):
            raise NotImplementedError("the bispectrum kernels are for estimators of a single data map")
        for a, b in ((self, y), (self, z), (y, z)):
            if a is not b:
                (_check_compatible if _noise else _check_spectra)(a, b)
        lmax = max(r.lmax for r in (self, y, z))
        padded = {}
        ests = []
        for r in (self, y, z):
            if id(r) not in padded:
                e = r.est if r.lmax == lmax else pad(r.est, lmax)
                if e.field != r.field:
                    # a custom estimator (est=) has no field of its own: the kernels normalize with the
                    # reconstruction's, as N0, N1 and N2 do
                    e2 = Estimator(e.terms, e.F, r.field)
                    e2.standard = getattr(e, "standard", False)
                    e = e2
                padded[id(r)] = e
            ests.append(padded[id(r)])
        rec = max((self, y, z), key=lambda r: r.lmax)
        Cresp = self._grad_matrix()
        lr = len(Cresp) - 1
        if lr < lmax:
            raise ValueError(f"the response spectra end at {lr} < lmax = {lmax}")
        gg = self._n2_gradgrad(f2, lr)
        return FlatKernels(*ests, Ctot=rec.Ctot if _noise else rec.Clen, Cresp=Cresp, Cperp=rec.Cperp, Clen=rec.Clen, gradgrad=gg,
                           resp=resp, **kw)


def _count_pairs(est, pairs, L, odd):
    """The number of different pairs of CMB modes (field, l1), (field, l2) that contribute at L to a quadratic estimator of these pairs
    of fields.  odd: for a field of odd parity (curl, rot).  For L near the end of its range, where there are few."""
    use = [[np.flatnonzero(est.filter(d)[:, i, i]) for i in range(3)] for d in (0, est.nmaps - 1)]
    out = set()
    for i, j in pairs:
        p = int(odd) ^ int((i == 2) != (j == 2))                 # the parity of l1 + l2 + L
        l1s, l2s = use[0][i], use[1][j]
        if len(l1s) == 0 or len(l2s) == 0:
            continue
        for l1 in l1s[l1s >= L - l2s[-1]].tolist():
            l2 = l2s[(l1 + l2s >= L) & (np.abs(l1 - l2s) <= L) & ((l1 + l2s + L) % 2 == p)]
            out.update(tuple(sorted([(i, l1), (j, x)])) for x in l2.tolist() if not (p and (i, l1) == (j, x)))
    return len(out)


def _common_noise(lmax, e1, e2, used1, used2, noise_cross=None):
    """(N_T, N_P), l = 0..lmax, the noise power common to the data maps of the Experiments e1 and e2 (noise_cross, see Reconstruction);
    zero where one of the two has infinite noise."""
    N1, N2 = e1.noise(lmax, fields=used1), e2.noise(lmax, fields=used2)
    if noise_cross is None:             # the same map: the noise must be the same where both use it
        N = [np.minimum(a, b) for a, b in zip(N1, N2)]
        for a, b, f, c in zip(N1, N2, ("T", "EB"), ("lmax_T", "lmax_P")):
            top = min(getattr(e1, c), getattr(e2, c), lmax) + 1
            lo = max(2, e1.lmin, e2.lmin) if f == "T" else max(2, e1.lmin_pol, e2.lmin_pol)
            if set(f) & set(used1) and set(f) & set(used2) and not np.allclose(a[lo:top], b[lo:top], rtol=1e-12, atol=0.0):
                raise ValueError("the data maps have different noise: give the noise that they have in common, "
                                 "noise_cross=0 (independent) or (N_T, N_P)")
    elif np.isscalar(noise_cross) or (isinstance(noise_cross, np.ndarray) and noise_cross.ndim == 0):
        if noise_cross != 0:
            raise ValueError("noise_cross must be None (the same map), 0 (independent noise) or (N_T, N_P)")
        N = (0.0, 0.0)
    else:
        if len(noise_cross) != 2:
            raise ValueError("noise_cross must be None (the same map), 0 (independent noise) or (N_T, N_P)")
        if any(np.iscomplexobj(x) for x in noise_cross):
            raise ValueError("noise_cross must be real")
        N = noise_cross
    out = []
    for n, a, b in zip(N, N1, N2):
        n = np.array(np.broadcast_to(n, (lmax + 1,)) if np.ndim(n) == 0 else np.asarray(n, float)[:lmax + 1], float)
        if len(n) <= lmax:
            raise ValueError(f"noise_cross must reach l = {lmax}")
        n[~(np.isfinite(a) & np.isfinite(b))] = 0
        if not np.all(np.isfinite(n[2:])):
            raise ValueError("noise_cross must be finite where the noise of the data maps is")
        out.append(np.where(np.isfinite(n), n, 0.0))
    return out


def _maps_cov(spec, lmax, e1, e2, used1, used2, noise_cross=None):
    """(lmax + 1, 3, 3) covariance of the data maps of the Experiments e1 and e2: the lensed spectra plus the noise that they
    have in common (noise_cross, see Reconstruction)."""
    C = _spectra.matrices(spec, lmax, *_common_noise(lmax, e1, e2, used1, used2, noise_cross))[0]
    N1, N2 = e1.noise(lmax, fields=used1), e2.noise(lmax, fields=used2)
    for i, k in enumerate((0, 1, 1)):                # infinite noise: modes that no filter uses, zero as in Ctot
        C[np.isposinf(N1[k]), i, :] = 0
        C[np.isposinf(N2[k]), :, i] = 0
    return np.where(np.isfinite(C), C, 0.0)


def _check_noise(N, uses):
    """Raise unless the noise N (map, map, T or P, l) of the data maps can be a covariance, at the multipoles that they use (map, T or P,
    l).  (The total can be non-negative definite when this is not, as the common CMB can hide a negative noise.)"""
    K = np.moveaxis(np.where(uses[:, None] & uses[None], N, 0.0), (0, 1), (-2, -1))
    d = np.einsum("...ii->...i", K)
    if np.any(d < 0):
        raise ValueError("the noise power of a data map is negative")
    s = np.sqrt(np.where(d > 0, d, 1.0))
    K = K / s[..., :, None] / s[..., None, :]                    # correlations (a map without noise has none)
    if np.any(np.abs(K[d == 0]) > 0) or np.min(np.linalg.eigvalsh(K)) < -1e-10:
        raise ValueError("noise_cross is not possible for data maps with this noise")


def _check_spectra(a, b):
    if a.spec is not b.spec:
        keys_a = {k for k in a.spec if k != "full_sky"}
        keys_b = {k for k in b.spec if k != "full_sky"}
        if keys_a != keys_b or not all(np.array_equal(np.asarray(a.spec[k]), np.asarray(b.spec[k])) for k in keys_a):
            raise ValueError("the two reconstructions must use the same spectra (pass spec=a.spec to the second)")
    n = min(a.lmax, b.lmax) + 1
    if (a.Cperp is None) != (b.Cperp is None) or (
            a.Cperp is not None and not np.allclose(a.Cperp[:n], b.Cperp[:n], rtol=1e-12, atol=0.0)):
        raise ValueError("the two reconstructions must have the same perp setting (Cperp)")


def _same_maps(a, b):
    """Whether the two reconstructions have the same data maps (the same noise)."""
    n = min(a.lmax, b.lmax) + 1
    return a.est.nmaps == b.est.nmaps and np.allclose(a.Ctot[..., :n, :, :], b.Ctot[..., :n, :, :], rtol=1e-12, atol=0.0)


def _check_compatible(a, b):
    """Two reconstructions must share the spectra, the observed covariance and the perp setting."""
    if not _same_maps(a, b):
        raise ValueError("the two reconstructions must have the same observed covariance Ctot (same Experiment noise/beam)")
    _check_spectra(a, b)


def _depth(depth):
    """The moments (m1, m2) of a varying depth, checked"""
    m = np.asarray(depth, float)
    if m.shape != (2,) or not np.all(np.isfinite(m)) or m[0] <= 0 or m[1] < m[0] ** 2 * (1 - 1e-9):
        raise ValueError(f"depth must be the two moments (m1, m2 >= m1^2) of maps.depth_moments, not {depth!r}")
    return m


def _n0u_depth(x, y, C, S, Cresp, Lmax, depth, D=None):
    """Unnormalized N0 for the spectra S + v (C - S) with a relative noise variance v of moments depth = (<v>, <v^2>) over the
    sky (N0u is bilinear in the observed spectra: N0[S + v N] = (1 - v) N0[S] + v N0[S + N] + (v^2 - v) N0[N]).  D: less
    the N0 of v D."""
    m1, m2 = _depth(depth)

    def n0(c):
        return FullSkyBiases(x, y, c, Cresp, Lmax).N0u()
    C = np.asarray(C)[..., :x.lmax + 1, :, :]
    S = np.broadcast_to(np.asarray(S)[:x.lmax + 1], C.shape)
    out = m1 * n0(C) + (m2 - m1) * n0(C - S)
    if m1 != 1:
        out = out + (1 - m1) * n0(S)
    return out if D is None else out - m2 * n0(D)


def _rdn0u(x, y, Ctot, cl_data, Cresp, Lmax, cl_model=None, depth=None, S=None):
    """Unnormalized semi-analytic RDN0 = N0u[Chat] - N0u[Chat - C] (N0u is bilinear in the observed spectra).  depth: the mean of
    this over the sky for a noise Chat - S and a difference Chat - C that vary as the depth (S: the spectra of the sky)."""
    C0 = np.asarray(Ctot)[..., :x.lmax + 1, :, :]
    C = C0 if cl_model is None else _data_cov_maps(cl_model, x, y, C0, name="cl_model")
    Ch = _data_cov_maps(cl_data, x, y, C)
    if depth is not None and np.allclose(C0, S[:x.lmax + 1], rtol=1e-12, atol=0):
        _depth(depth)                                              # (no noise in common: nothing varies)
    elif depth is not None:
        return _n0u_depth(x, y, Ch, S, Cresp, Lmax, depth, D=Ch - C)
    n_d = FullSkyBiases(x, y, Ch, Cresp, Lmax).N0u()
    n_dd = FullSkyBiases(x, y, Ch - C, Cresp, Lmax).N0u()
    return n_d - n_dd


def _n32(a, b, m, ea, eb, Ls, bispectrum, norm, bnorm, f2, tabulate, parts, dl, nq, nq_mean, qmin, qmax, nthreads, kw):
    """N^(3/2) of the reconstructions a, b (estimators ea, eb padded to the lmax of m): Reconstruction.N32."""
    Ls = _check_Ls(Ls)
    if np.any(Ls > min(a.Lmax, b.Lmax)):
        raise ValueError(f"multipoles must be in 0..Lmax = {min(a.Lmax, b.Lmax)}")
    for r in (a, b):
        field_norm(Ls, norm, r.field)
    field_norm(1.0, bnorm, "lens")
    kw = dict(kw)
    ukw = {k: kw.pop(k) for k in ("half", "batch", "single", "verbose") if k in kw}
    mkw = {k: kw.pop(k) for k in ("mirror",) if k in kw}
    shift = float(kw.pop("shift", 0.5))
    if kw:
        raise TypeError(f"unexpected keyword argument(s): {', '.join(sorted(kw))}")
    qmax = m.lmax + 2000.0 if qmax is None else float(qmax)
    resp = m._n2_resp(qmax)
    gg = m._n2_gradgrad(f2, len(resp) - 1)
    if len(Ls) == 0:
        z = np.zeros(0, float)
        return (z, z.copy()) if parts else z
    _check_table(bispectrum, qmax)
    if isinstance(bispectrum, LensBispectrum) if tabulate is None else tabulate:
        bispectrum = tabulated(bispectrum, bnorm, Ls, qmin, qmax, shift)
    bkw = dict(shift=shift)
    if nthreads is not None:
        bkw["nthreads"] = nthreads
    k = a.bispectrum(b, f2=f2, _noise=False, **bkw)
    mean = k.N32_M(Ls, bispectrum, norm=norm, bnorm=bnorm, nq=nq_mean, qmin=qmin, qmax=qmax, **mkw)
    p = FlatN32(ea, eb, resp, bispectrum, bnorm=bnorm, Cperp=m.Cperp, dl=dl, shift=shift, qmax=qmax, qmin=qmin,
                nthreads=nthreads, gradgrad=gg)
    RR = a._response()[Ls] * b._response()[Ls]
    pair = _flat_normalize(p.N32u(Ls, nq=nq, **ukw), a._n2_response(Ls, p.shift), b._n2_response(Ls, p.shift), Ls, norm,
                           a.field, b.field, RR)
    mean = np.where(np.abs(RR) > 0, mean, 0.0)
    return (mean, pair) if parts else mean + pair


def _check_edges(edges):
    """The edges of bands of multipoles, edges[b] <= l < edges[b + 1]"""
    edges = np.asarray(edges)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("edges must be a sequence of at least two multipoles")
    edges = np.array([_multipole(e, "edges") for e in edges])
    if np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be increasing multipoles (edges[b] <= l < edges[b + 1])")
    return edges


def _used_spectra(recs):
    """The CMB spectra of the fields used by the estimators of recs"""
    used = np.any([[np.any(u) for u in _used_fields([r.est])] for r in recs], axis=0)
    # Deflecting E generates B. In particular the TB response is proportional to TE.
    return [k for k, (i, j) in _TEB_INDEX.items() if used[i] and (used[j] or (k == "TE" and used[2]))]


def _n1_factor(rec, norm):
    """From unnormalized spectra of rec (a cross-spectrum or not), L = 0..Lmax, to the normalization norm"""
    L = np.arange(rec.Lmax + 1)
    if isinstance(rec, CrossReconstruction):
        return rec._normalize(np.ones(len(L)), L, norm)[0]
    R2 = np.abs(rec._response()) ** 2
    return np.divide(field_norm(L, norm, rec.field) ** 2, R2, out=np.zeros(len(L)), where=R2 > 0)


def cmb_derivatives(rec, edges=None, spectra=None, norm="kappa", n1=True, flat=True, clpp=None, *, dl=None, step=None):
    """Derivatives of the response and of N1 with respect to the CMB spectra, for a fixed estimator (weights, filter and
    normalization), as used to propagate the uncertainty of the CMB spectra to a measured lensing spectrum: for a true sky with
    D_l + dD_l, the mean spectrum of the reconstruction normalized with rec (after RDN0) is

        C_L (1 + sum_X,l dlnR[X][L, l] dD^X_l) + N1_L + sum_X,l dN1[X][L, l] dD^X_l

    to first order, D_l = l(l+1) C_l / 2pi, for every multipole l = 0..lmax, or with edges for bands, of constant dD^X
    in edges[b] <= l < edges[b + 1].  dlnR is the derivative of ln |R_L|^2 (of ln(R^a_L conj(R^b_L)) for a
    cross-spectrum, zero where either response vanishes), twice that of ln R_L.

    rec: a Reconstruction or CrossReconstruction. spectra: from TT, EE, BB, TE (default those of the fields of the
    estimators, including TE for TB).  returns (dlnR, dN1), dicts of arrays (Lmax + 1, lmax + 1 or number of bands), dN1 in the normalization
    norm (None for n1=False).  The spectra of dlnR are those of the response (the lensed gradient spectra for lensing,
    the lensed spectra for a modulation or rotation; zero for sources), and of dN1, which is always from lensing, the
    lensed gradient spectra; the small perpendicular gradient spectra are held fixed.

    dlnR is a full-sky integral. dN1 uses a flat-sky grid of spacing dl (default lmax / 150, from 2.5 to 10),
    joined by a spline in L with maximum step (default lmax / 50, from 1 to 40). Each row is multiplied by the
    ratio of rec.N1(flat=flat) to the grid N1 except near cancellations. Single columns can be noisy and errors at
    L = 2 can reach 10% even for smooth changes (docs/validation.md). clpp: the lensing spectrum of N1 (default
    the model's). The derivative of N1 in C^phiphi is rec.N1(matrix=True)."""
    return _cmb_derivatives(rec, edges, spectra, norm, n1, flat, clpp, dl=dl, step=step)


def _cmb_derivatives(rec, edges, spectra, norm, n1, flat, clpp, *, dl, step, N1=None, windows=None, clkk=None):
    """cmb_derivatives, optionally projected into likelihood bands (with clkk multiplying dlnR).
    N1: that of rec with norm="kappa", if it is known."""
    cross = isinstance(rec, CrossReconstruction)
    recs = (rec.a, rec.b) if cross else (rec,)
    m = rec._m if cross else rec
    spectra = _used_spectra(recs) if spectra is None else spectra
    spectra = _check_spectra_keys(spectra)
    edges = None if edges is None else _check_edges(edges)

    def bins(a):
        """From derivatives in C_l to those in D_l, summed over the bands"""
        l = np.arange(a.shape[1])
        a = a * np.where(l > 1, 2 * np.pi / np.maximum(l * (l + 1.0), 1), 0.0)        # (the lensed spectra start from l = 2)
        if edges is None:
            return a
        c = np.concatenate([np.zeros((len(a), 1)), np.cumsum(a, axis=1)], axis=1)
        e = np.minimum(edges, a.shape[1])
        return c[:, e[1:]] - c[:, e[:-1]]
    Lmax = rec.Lmax
    seen = np.all([r._response()[:Lmax + 1] != 0 for r in recs], axis=0)
    x = []
    for r in (recs[:1] if recs[0] is recs[-1] else recs):
        R0 = r._response()[:Lmax + 1]
        if windows is None:
            d = r.full.response_matrix(spectra, field=r.field, bins=bins)[:, :Lmax + 1]
            d = np.divide(d, R0[:, None], out=np.zeros_like(d), where=seen[:, None])
        else:
            w = windows * np.divide(clkk, R0, out=np.zeros_like(R0), where=seen)
            w = np.pad(w, ((0, 0), (0, r.Lmax - Lmax)))
            d = r.full.response_matrix(spectra, field=r.field, bins=bins, windows=w)
        if edges is None and d.shape[2] < rec.lmax + 1:      # (a cross-spectrum of estimators with different lmax)
            d = np.pad(d, ((0, 0), (0, 0), (0, rec.lmax + 1 - d.shape[2])))
        x.append(d)
    dlnR = {k: _real_if_close(x[0][i] + np.conj(x[-1][i])) for i, k in enumerate(spectra)}
    if not n1:
        return dlnR, None
    cl = m.clpp if clpp is None else clpp
    lb = rec.hybrid
    if N1 is None:
        N1u = (lb.N1u_flat if flat else lb.N1u)(cl)
    else:
        f = _n1_factor(rec, "kappa")
        N1u = np.divide(N1, f, out=np.zeros(Lmax + 1, np.result_type(N1, f)), where=f != 0)
    f = _n1_factor(rec, norm)
    w = None if windows is None else windows * f
    d = n1_cmb(lb.flat, cl, Lmax, N1u, spectra=spectra, bins=bins, windows=w, dl=dl, step=step)
    f = f[:, None] if windows is None else 1.0
    return dlnR, {k: _real_if_close(d[i] * f) for i, k in enumerate(spectra)}


def lensing_derivatives(rec, edges, norm="kappa", n1=True, flat=True, *, dl=None, step=None):
    """Total derivatives of the response and of N1 with respect to the lensing spectrum, for a fixed estimator (weights, filter
    and normalization): the counterpart of cmb_derivatives for a true sky with C^phiphi_L' (1 + a_b) in the band
    edges[b] <= L' < edges[b + 1].  The mean spectrum of the reconstruction normalized with rec (after RDN0) is, to first order,

        C_L (1 + a_b(L) + sum_b dlnR[L, b] a_b) + N1_L + sum_b dN1[L, b] a_b.

    dlnR is the derivative of ln |R_L|^2 (of ln(R^a_L conj(R^b_L)) for a cross-spectrum) from the lensing of the response spectra
    (the lensed gradient spectra for lensing).  dN1 has the direct dependence on C^phiphi (that of rec.N1(matrix=True)), and that
    of the response spectra.  Both second terms are of first order in the lenses relative to the first, so a likelihood that
    varies C^phiphi needs them at the same order as N2.

    rec: a Reconstruction or CrossReconstruction, for spectra with the unlensed ones (unl_*, as from camb_spectra), of a lensed
    CMB (not the steps of IterativeLensing);  returns (dlnR, dN1), arrays (Lmax + 1, number of bands), dN1 in the
    normalization norm (None for n1=False).  flat, dl, step: as for cmb_derivatives.  All the bands take one CAMB
    lensing calculation and about four N1. dN1 leaves out the lensing of the perpendicular gradient spectra."""
    cross = isinstance(rec, CrossReconstruction)
    recs = (rec.a, rec.b) if cross else (rec,)
    m = rec._m if cross else rec
    edges, Lmax = _check_edges(edges), rec.Lmax
    pp = np.asarray(m.clpp, float)
    ref = np.asarray(rec.spec["pp"], float)
    n = min(len(pp), len(ref))
    if not np.allclose(pp[2:n], ref[2:n], rtol=1e-2, atol=0):
        raise ValueError("the C^phiphi of rec is not that of its spectra")
    Lp = np.arange(max(len(ref), edges[-1]))
    W = np.array([(Lp >= a) & (Lp < b) for a, b in pairwise(edges)], float)
    d = _spectra.lensing_changes(rec.spec, rec.lmax, W)
    seen = np.all([r._response()[:Lmax + 1] != 0 for r in recs], axis=0)
    x = []
    for r in (recs[:1] if recs[0] is recs[-1] else recs):
        k, R0, dR = r.lmax + 1, r._response()[:Lmax + 1], []
        for b in range(len(W)):                               # (the response is linear in the spectra)
            s = {key: a[:, b] for key, a in d.items()}
            Clen, Cresp, Cperp = _spectra.matrices(s, k - 1, perp=True)
            dR.append(FullSkyBiases(r.est, r.est, r.Ctot, Cresp, Lmax, Cperp=None if r.Cperp is None else Cperp,
                                    Clen=Clen).response(field=r.field))
        x.append(np.divide(np.stack(dR, 1), R0[:, None], out=np.zeros((Lmax + 1, len(W)), complex), where=seen[:, None]))
    dlnR = _real_if_close(x[0] + np.conj(x[-1]))
    if not n1:
        return dlnR, None
    N1, M = rec.N1(norm=norm, matrix=True, flat=flat)
    k = min(M.shape[1], len(pp), W.shape[1])
    f, spectra = _n1_factor(rec, norm), _used_spectra(recs)
    N1u = np.divide(N1, f, out=np.zeros(Lmax + 1, np.result_type(N1, f)), where=f != 0)
    dN = n1_cmb(rec.hybrid.flat, pp, Lmax, N1u, spectra=spectra, changes={s: d["grad_" + s] for s in spectra}, dl=dl, step=step)
    return dlnR, _real_if_close(M[:, :k] @ (pp[:k, None] * W.T[:k]) + f[:, None] * dN)


class CrossReconstruction:
    """Biases of the cross-spectrum of two reconstructions a, b (Reconstruction objects with the same spectra;
    lmax and Lmax may differ: the cross-spectrum is to the smaller Lmax), e.g. temperature x polarization, or
    lensing x curl.  Each estimator is normalized by its own true
    response, so the biases are N_L / (R^a_L conj(R^b_L)).  Usually made with a.cross(b).

    noise_cross: the noise common to a data map of a and one of b, as in Reconstruction (None: the same maps; 0: independent;
    or (N_T, N_P)); for estimators of two maps also a dict {(i, j): ...} for the map i of a and j of b (pairs left out:
    None).  Only N0 and RDN0 depend on it.  Ctot is their covariance, of shape (nmaps_a, nmaps_b, lmax + 1, 3, 3) when the
    data maps are not the same (separate_maps); the map-level Monte Carlo functions then take each sky as a pair (sky
    for a, sky for b)."""

    def __init__(self, a, b, noise_cross=None):
        _check_spectra(a, b)
        self.a, self.b, self._n0 = a, b, None
        # different lmax: the estimator with the smaller one is padded with zeros (the same estimator), and the
        # spectra matrices are those of the larger; the cross-spectrum is to the smaller Lmax
        self.lmax, self.Lmax, self.spec = max(a.lmax, b.lmax), min(a.Lmax, b.Lmax), a.spec
        self._m = a if a.lmax >= b.lmax else b
        self.ea = pad(a.est, self.lmax)
        self.eb = self.ea if a is b and noise_cross is None else pad(b.est, self.lmax)
        single = len(a.exps) == len(b.exps) == 1
        if noise_cross is None and _same_maps(a, b):
            self.separate_maps, self.Ctot = False, self._m.Ctot
        elif noise_cross is None and single:            # (the same map, with noise that differs only where it is not used)
            self.separate_maps, self.Ctot = False, _maps_cov(self.spec, self.lmax, a.exp, b.exp, a.used, b.used)
        else:
            self.separate_maps = not (noise_cross is None and a.one_map and b.one_map)
            pairs = [(i, j) for i in range(len(a.exps)) for j in range(len(b.exps))]
            nc = noise_cross if isinstance(noise_cross, dict) else dict.fromkeys(pairs, noise_cross)
            if set(nc) - set(pairs):
                raise ValueError(f"noise_cross: the keys are pairs (map of the first, map of the second) from {pairs}, not "
                                 f"{sorted(set(nc) - set(pairs), key=str)}")
            self.Ctot = np.array([[_maps_cov(self.spec, self.lmax, e1, e2, a.used, b.used, nc.get((i, j)))
                                   for j, e2 in enumerate(b.exps)] for i, e1 in enumerate(a.exps)])
            n = min(a.lmax, b.lmax) + 1
            c = np.array([[_common_noise(n - 1, e1, e2, a.used, b.used, nc.get((i, j))) for j, e2 in enumerate(b.exps)]
                          for i, e1 in enumerate(a.exps)])
            _check_noise(np.block([[a._noise[..., :n].transpose(2, 3, 0, 1), c.transpose(2, 3, 0, 1)],
                                   [c.transpose(2, 3, 1, 0), b._noise[..., :n].transpose(2, 3, 0, 1)]]).transpose(2, 3, 0, 1),
                         np.concatenate([a._uses[..., :n], b._uses[..., :n]]))
        self._full = self._lb = None

    @property
    def full(self):
        if self._full is None:
            self._full = FullSkyBiases(self.ea, self.eb, self.Ctot, self._m.Cresp, self.Lmax, Cperp=self._m.Cperp,
                                       Clen=self._m.Clen)
        return self._full

    @property
    def hybrid(self):
        if self._lb is None:
            self._lb = LensingBiases(self.ea, self.eb, self.Ctot, self._m.Cresp, self.Lmax, Cperp=self._m.Cperp,
                                     Clen=self._m.Clen)
        return self._lb

    @property
    def flat(self):
        return self.hybrid.flat

    def primary_lensing(self, norm="kappa"):
        """First-order primary lensing cross-spectrum (R^{a,phi}_L / R^a_L) conj(R^{b,phi}_L / R^b_L) C^phiphi_L
        (L = 0..Lmax), in the normalization of each estimator."""
        if _lensing_field(self.a.field) and _lensing_field(self.b.field):
            raise ValueError("for two lensing or curl estimators the primary term is the signal (or zero)")
        L = np.arange(self.Lmax + 1)
        if len(self.a.clpp) - 1 < self.Lmax:
            raise ValueError(f"clpp ends at L = {len(self.a.clpp) - 1} < Lmax = {self.Lmax}, needed for primary_lensing")
        Ra = self.a.full.response(field="lens")[L]
        Rb = self.b.full.response(field="lens")[L]
        return self._normalize(Ra * np.conj(Rb) * self.a.clpp[:self.Lmax + 1], L, norm)[1]

    def _normalize(self, Nu, L, norm):
        RR = self.a._response()[L] * np.conj(self.b._response()[L])
        with np.errstate(divide="ignore", invalid="ignore"):
            nf = field_norm(L, norm, self.a.field) * field_norm(L, norm, self.b.field)
            f = np.where(np.abs(RR) > 0, nf / np.where(np.abs(RR) > 0, RR, 1.0), 0.0)
        return f, _real_if_close(Nu * f, self._scale(L, norm))

    def _scale(self, L, norm):
        """sqrt(N0_a N0_b) at L, to which cross-spectra that vanish by parity are round-off"""
        if self._n0 is None:
            self._n0 = [np.abs(r.N0(norm="phi")) for r in (self.a, self.b)]
        f = field_norm(L, norm, self.a.field) * field_norm(L, norm, self.b.field)
        return np.sqrt(self._n0[0][L] * self._n0[1][L]) * f

    def N0(self, norm="kappa", depth=None):
        """Gaussian noise cross-spectrum of the two normalized estimators, L = 0..Lmax.  depth: as Reconstruction.N0 (the same
        variation for all the maps)."""
        L = np.arange(self.Lmax + 1)
        Nu = self.full.N0u() if depth is None else _n0u_depth(self.ea, self.eb, self.Ctot, self._m.Clen, self._m.Cresp, self.Lmax, depth)
        return self._normalize(Nu, L, norm)[1]

    def RDN0(self, cl_data, norm="kappa", cl_model=None, depth=None):
        """Semi-analytic realization-dependent N0 of the cross-spectrum (Reconstruction.RDN0), L = 0..Lmax.  When the
        data maps differ (separate_maps), cl_data are the cross-spectra of the map of the first with that of the second (for
        several maps a dict {(i, j): spectra}).  depth: as Reconstruction.RDN0; without effect for noise_cross=0, where the spectra
        are of the sky alone."""
        L = np.arange(self.Lmax + 1)
        return self._normalize(_rdn0u(self.ea, self.eb, self.Ctot, cl_data, self._m.Cresp, self.Lmax, cl_model, depth, self._m.Clen),
                               L, norm)[1]

    def N1(self, norm="kappa", matrix=False, clpp=None, flat=False, **kw):
        """N1 of the cross-spectrum (full sky, LensingBiases.N1u); matrix=True also returns dN1_L / dC^phiphi_L';
        clpp and flat as Reconstruction.N1 (with its warning for BB pairs of a modulation field, when both
        estimators have them)."""
        if min(self.a._bb_lens, self.b._bb_lens) > 0.3:
            warnings.warn(_BB_NOTE.format(min(self.a._bb_lens, self.b._bb_lens)), stacklevel=2)
        h = self.hybrid
        res = (h.N1u_flat if flat else h.N1u)(self.a.clpp if clpp is None else clpp, matrix=matrix, **kw)
        L = np.arange(len(res[0] if matrix else res))
        if not matrix:
            return self._normalize(res, L, norm)[1]
        f, n1 = self._normalize(res[0], L, norm)
        c = np.zeros(res[1].shape[1])
        clpp = np.asarray(self.a.clpp if clpp is None else clpp)[:len(c)]
        c[:len(clpp)] = clpp
        c = np.where(c > 0, c, max(c.max(), np.finfo(float).tiny))
        return n1, _real_if_close(res[1] * f[:, None], self._scale(L, norm)[:, None] / c)

    def N2(self, Ls, norm="kappa", dl=None, nq=(32, 16), f2=None, clpp=None, **kw):
        """N2 (pair bias N^(2)_P) of the cross-spectrum (flat sky, FlatN2) at the multipoles Ls; arguments as
        Reconstruction.N2 (see N2_M for the mean-squared bias)."""
        Ls = _check_Ls(Ls)
        if np.any(Ls > self.Lmax):
            raise ValueError(f"multipoles must be in 0..Lmax = {self.Lmax}")
        field_norm(Ls, norm, self.a.field)
        ukw = {k: kw.pop(k) for k in ("quadrant", "verbose", "batch", "single") if k in kw}
        resp = self._m._n2_resp(kw.get("qmax"))
        gg = self._m._n2_gradgrad(f2, len(resp) - 1)
        m = FlatN2(self.ea, self.eb, resp, self.a.clpp if clpp is None else clpp, dl=dl, gradgrad=gg, **kw)
        return _flat_normalize(m.N2u(Ls, nq=nq, **ukw), self.a._n2_response(Ls, m.shift),
                               self.b._n2_response(Ls, m.shift), Ls, norm,
                               self.a.field, self.b.field, self.a._response()[Ls] * self.b._response()[Ls])

    def N32(self, Ls, bispectrum, norm="kappa", bnorm="kappa", f2=None, tabulate=None, parts=False, dl=None, nq=(24, 12),
            nq_mean=(40, 32), qmin=2.0, qmax=None, nthreads=None, **kw):
        """N^(3/2) bias of the cross-spectrum of the two reconstructions; arguments as Reconstruction.N32."""
        return _n32(self.a, self.b, self._m, self.ea, self.eb, Ls, bispectrum, norm, bnorm, f2, tabulate, parts, dl, nq,
                    nq_mean, qmin, qmax, nthreads, kw)

    def likelihood_data(self, edges, fsky=1.0, weights="variance", bias=None, flat=True, *, dl=None, step=None):
        """Reconstruction.likelihood_data, for the cross-spectrum"""
        from .likelihood import LikelihoodData
        return LikelihoodData(self, edges, fsky, weights, bias, flat, dl=dl, step=step)

    def bispectrum(self, z=None, **kw):
        """Flat-sky kernels of the bispectrum biases of the two estimators (at L1, L2) with the reconstruction z (at
        L3; default the second estimator): Reconstruction.bispectrum(b, z, **kw) of the first."""
        if self.separate_maps:
            raise NotImplementedError("the bispectrum kernels are for estimators of the same data map")
        return self.a.bispectrum(self.b, z, **kw)

    def N2_M(self, Ls, norm="kappa", f2=None, nq=(40, 32), qmin=2.0, qmax=None, clpp=None, **kw):
        """Second-order mean-squared bias N^(2)_M of the cross-spectrum (flat sky, FlatKernels.N2_M) at the
        multipoles Ls; arguments as Reconstruction.N2_M."""
        Ls = _check_Ls(Ls)
        if np.any(Ls > self.Lmax):
            raise ValueError(f"multipoles must be in 0..Lmax = {self.Lmax}")
        self._m._n2_resp(qmax)
        mkw = {k: kw.pop(k) for k in ("mirror",) if k in kw}
        k = self.a.bispectrum(self.b, f2=f2, _noise=False, **kw)
        out = k.N2_M(Ls, self.a.clpp if clpp is None else clpp, norm=norm, nq=nq, qmin=qmin, qmax=qmax, **mkw)
        RR = self.a._response()[Ls] * self.b._response()[Ls]
        return np.where(np.abs(RR) > 0, out, 0.0)


class _UnresolvedB:
    """B modes (l <= lmax_P) lensed from the part of E that the Wiener filter of the data (the `used` fields within
    the cuts of exp, unlensed spectra) does not recover, to first order in the lensing spectrum."""

    MARGIN = 2500           # E modes to lmax_P + MARGIN

    def __init__(self, exp, used, spec, Lmax_delens=None, lmax_unl=None):
        from .iterative.meanfield import _ScatterEB
        lb = exp.lmax_P
        n = min(len(spec["unl_EE"]) - 1, lb + self.MARGIN)
        Ld = len(spec["pp"]) - 1 if Lmax_delens is None else Lmax_delens
        Ld = min(Ld, len(spec["pp"]) - 1, lb + n)
        l = np.arange(n + 1)
        TT, EE, TE = (np.asarray(spec["unl_" + k], float)[:n + 1] for k in ("TT", "EE", "TE"))
        C = np.moveaxis(np.array([[TT, TE], [TE, EE]]), -1, 0)
        Ni = np.zeros((n + 1, 2, 2))
        for i, (f, N, lo, hi) in enumerate(zip("TE", exp.noise(exp.lmax, used), (exp.lmin, exp.lmin_pol),
                                               (exp.lmax_T, exp.lmax_P))):
            if f in used:
                ok = (l >= max(lo, 2)) & (l <= hi)
                den = np.maximum(np.asarray(N)[l[ok]], 1e-10 * C[ok, i, i])
                Ni[ok, i, i] = np.divide(1.0, den, out=np.zeros_like(den), where=den > 0)
        self.C, self.Ni = C, Ni
        self.E = self._unresolved(0.0)
        self.n, self.lb, self.K = n, lb, _ScatterEB(lb, n, Ld)
        self.EE = None
        if lmax_unl is not None:                                            # (no E above lmax_unl)
            if len(spec["unl_EE"]) - 1 < min(lmax_unl, lb + self.MARGIN):
                raise ValueError(f"the CAMB spectra end at l = {len(spec['unl_EE']) - 1} < solver_lmax_unl = {lmax_unl}")
            self.lu = int(min(lmax_unl, n))
            self.E[l > lmax_unl] = 0
            self.EE = np.where((l >= 2) & (l <= lmax_unl), EE, 0.0)
            self.exp, self.Ld, self.R = exp, Ld, 0.0
            NP = np.asarray(exp.noise(exp.lmax, used)[1], float)[:lb + 1]
            self.okB = (np.arange(lb + 1) >= max(exp.lmin_pol, 2)) & np.isfinite(NP)
            self.NB = np.where(self.okB, NP, 1.0)

    def _unresolved(self, s):
        """C - C (C + N)^-1 C = C (1 + N^-1 C)^-1 for E, the covariance of the unlensed E given the data, with s added to
        the inverse noise of E."""
        Ni = self.Ni.copy()
        Ni[:, 1, 1] += s
        E = np.linalg.solve(np.swapaxes(np.eye(2) + Ni @ self.C, 1, 2), np.swapaxes(self.C, 1, 2))[:, 1, 1]
        E[:2] = 0
        return E

    def solver_band(self, spec, clpp, clpp_res):
        """(spec with the residual B modes, R) of a map-level solver without E above lmax_unl, given reconstructed lenses
        of spectrum clpp and residual ones clpp_res.  Through the reconstructed lenses the B modes measure E, with inverse
        noise s_l' = sum_l (2l+1)/(2l'+1) K_ll' / (N_l + C^BB,res_l).  This lowers the unresolved E, and so C^BB,res (solved
        together with s), and the E modes above lmax_P, known only in this way, add R = the response of an EB estimator
        with their filter s / (1 + C^EE s) to that of the data."""
        from . import estimators as es
        from .fullsky.biases import FullSkyBiases
        a, ar = (self.K.lenses(np.append(c, np.zeros(self.K.Lmax + 1))[:self.K.Lmax + 1]) for c in (clpp, clpp_res))
        ok, lu, lb = self.okB, self.lu, self.lb
        inside = np.arange(self.n + 1) <= lu
        BB0, s = self.K.forward(self.EE, ar), np.zeros(self.n + 1)
        for _ in range(30):
            BB = BB0 + self.K.forward(np.where(inside, self._unresolved(s), 0.0), a)
            FB = np.where(ok, 1.0 / (self.NB + np.maximum(BB, 0.0)), 0.0)
            new = np.where(inside, np.maximum(self.K.adjoint(FB, a), 0.0), 0.0)
            done = np.max(np.abs(new - s) * self.EE / (1.0 + new * self.EE)) < 1e-6
            s = new
            if done:
                break
        out = np.array(spec["len_BB"], float)
        out[2:lb + 1] = BB[2:]
        spec = {**spec, "len_BB": out}
        if lu <= lb:
            return spec, 0.0
        Ctot, Cresp, Cperp = _spectra.matrices(spec, lu, response="grad", perp=True)
        F = np.zeros((lu + 1, 3, 3))
        F[lb + 1:, 1, 1] = s[lb + 1:lu + 1] / (1.0 + Ctot[lb + 1:, 1, 1] * s[lb + 1:lu + 1])
        F[:lb + 1, 2, 2] = FB
        x = es.lensing(lu, Cresp, F, "EB", pairs=("EB",), Lmax=self.Ld)
        R = np.real(np.asarray(FullSkyBiases(x, x, Ctot, Cresp, self.Ld, Cperp=Cperp).response()))[:self.Ld + 1]
        return spec, np.where(np.isfinite(R), R, 0.0)

    def add(self, BB, clpp):
        """BB plus the B modes made from the unresolved E by lenses of spectrum clpp."""
        out = np.array(BB, float)
        c = np.zeros(self.K.Lmax + 1)
        m = min(len(clpp), len(c))
        c[:m] = clpp[:m]
        out[2:self.lb + 1] += self.K.forward(self.E, self.K.lenses(c))[2:]
        return out


class _ScaledLenses:
    """The CambLensing `camb` for a sky with C^phiphi_L scale_L"""

    def __init__(self, camb, clpp, scale):
        self.camb, self.lmax, self.clpp = camb, camb.lmax, clpp * scale

    def spectra(self, clpp_res=None, gradgrad=True):
        cl = self.clpp if clpp_res is None else np.append(clpp_res, self.clpp[len(clpp_res):])
        return {**self.camb.spectra(cl, gradgrad=gradgrad), "pp": self.clpp}


class IterativeLensing:
    """Lensing reconstruction iterated on a partially delensed CMB, the usual analytic model of iterative (maximum a
    posteriori) lensing reconstruction: each step builds the estimator, its filter and response from the CMB spectra
    lensed only by the residual lenses, C^phiphi_L (1 - W_L), with W_L = C^phiphi_L / (C^phiphi_L + N0_L) the Wiener
    filter of the previous step's N0 (step 0 is the quadratic estimator).

    Lensing B modes can only be removed if the E modes they come from are measured.  With unresolved_E (default) the B
    modes that the reconstructed lenses W make from the part of E that a Wiener filter of the data does not recover
    (all of it outside the cuts of the experiment) are added to the residual spec["len_BB"] of each step, to first
    order in C^phiphi: a B-mode residual K[C^E, C^phiphi] - K[W^E C^E, W C^phiphi].  They matter for deep polarization
    with a low lmax (they raise N0 by 11-16% for EB at 1 muK-arcmin, 1.4 in polarization, and lmax 1000), and little when
    lmax reaches the noise.  False: the residual lenses act alone, as in other codes.  solver_lmax_unl: leave out all lenses above
    Lmax_delens from the spectra of the filter, take its residual B modes only from E up to this multipole, and include the
    E modes that the B modes measure through the reconstructed lenses, also above lmax_P.  This gives the W of a map-level
    solver of that band, rather than that of the quadratic estimators here on a real sky (N0, N1 and clpp_res are not
    changed otherwise).

    N0 + N1 predicts the correlation of the MAP estimate with the lenses, rho^2 = C / (C + N0 + N1).  W is only an
    approximation to the normalization of the MAP estimate: a solver assumes a sky without E modes above its lmax_unl and
    without lenses above its Lmax, and so a B-mode residual without those (solver_lmax_unl; MAPLensing.expected_response).

    tracers: a LensingTracers of other tracers of the lenses, combined with the CMB: they count as an estimate of the
    lenses with independent noise N^ext, so that W = C / (C + N) with 1 / N = 1 / N0 + 1 / N^ext.  N0 and N1 are still those
    of the CMB estimator, on the CMB delensed by both.  rho2() is the squared correlation of the estimate with the lenses.

    exp, fields and the Reconstruction keywords (perp, weights, perp_weights, joint, pairs) as Reconstruction
    (lensing).  Lmax: largest multipole of the outputs (N0, N1, response; default 2 lmax); Lmax_delens: largest
    multipole of the reconstructions that delens the CMB (default max(Lmax, 2 lmax): delensing with the lenses to
    only L = 400, say, would leave much of the lensing B modes).  camb: a spectra.CambLensing for the CMB model;
    by default one is made to spec_lmax (default max(Lmax_delens, 2 lmax, lmax + 2500)) for the fiducial model, or
    for camb_pars or CAMB parameter keywords as for Reconstruction.  Attributes: steps (the Reconstruction of each
    step, to Lmax_delens), rec (the last), N0s (their normalized N0, kappa normalization, L = 0..Lmax), clpp (the
    full C^phiphi), Ws (the Wiener filter that delensed each step, L = 0..Lmax_delens; zero for step 0), W = Ws[-1],
    spec (the partially delensed spectra of the last step, e.g. spec["len_BB"] the residual lensing B modes
    (with those from unmeasured E to l = lmax_P) and spec["pp_res"] the residual lensing spectrum, for n_iter > 0)."""

    def __init__(self, exp, fields="TEB", n_iter=4, camb=None, Lmax=None, spec_lmax=None, camb_pars=None,
                 Lmax_delens=None, unresolved_E=True, solver_lmax_unl=None, tracers=None, _crossed=None, **kw):
        # _crossed: relative changes (a_L, b_l) of the inverse noise and of the residual B power in each iteration (noise_correction)
        if n_iter < 0:
            raise ValueError(f"n_iter must be >= 0, not {n_iter}")
        if camb is not None and spec_lmax is not None:
            raise ValueError("spec_lmax is for the CAMB model made here: with camb= its own lmax applies")
        if kw.get("curl") or (kw.get("field") or "lens") != "lens":
            raise ValueError("iterative lensing is for the lensing (gradient) estimator")
        for k in ("est", "spec"):
            if k in kw:
                raise ValueError(f"{k} cannot be given: each step builds its own from the partially delensed spectra")
        if set(kw) & {"exp_grad", "noise_cross", "symmetrize"}:
            raise ValueError("iterative lensing is for a single data map (no exp_grad, noise_cross or symmetrize)")
        rec_keys = ("perp", "weights", "perp_weights", "joint", "pairs", "curl", "field", "weights_kw")
        rec_kw = {k: kw.pop(k) for k in rec_keys if k in kw}
        self._args = dict(exp=exp, fields=fields, unresolved_E=unresolved_E, solver_lmax_unl=solver_lmax_unl, **rec_kw)
        if camb is not None and (camb_pars is not None or kw):
            raise ValueError("pass either camb or CAMB parameters (camb_pars / keywords), not both")
        used = pairs_fields(field_pairs(fields, rec_kw.get("pairs")))
        eb = (1, 2) in field_pairs(fields, rec_kw.get("pairs"))
        lmax = max(exp.lmax_T if "T" in used else 0, exp.lmax_P if ("E" in used or "B" in used) else 0)
        Lmax = 2 * lmax if Lmax is None else int(Lmax)
        Ld = max(Lmax, 2 * lmax) if Lmax_delens is None else int(Lmax_delens)
        if Ld < Lmax:
            raise ValueError(f"Lmax_delens = {Ld} < Lmax = {Lmax}")
        if camb is None:
            ls = spec_lmax or max(Ld, 2 * lmax, lmax + 2500)
            camb = _spectra.CambLensing(ls, pars=_camb_pars_for(camb_pars, ls), **kw)
        self.camb = camb
        spec = camb.spectra(gradgrad=False)
        self.clpp = clpp = np.asarray(spec["pp"], float)
        if n_iter > 0 and len(clpp) - 1 < Ld:
            raise ValueError(f"the CAMB spectra end at L = {len(clpp) - 1} < Lmax_delens = {Ld}")
        L = np.arange(Ld + 1)
        nf = norm_factor(L[:Lmax + 1], "kappa")
        if solver_lmax_unl is not None and not unresolved_E:
            raise ValueError("solver_lmax_unl needs unresolved_E=True")
        self._unres = (_UnresolvedB(exp, used, spec, Ld, solver_lmax_unl)
                       if unresolved_E and n_iter > 0 and "B" in used else None)
        self.tracers = tracers
        # inverse noise (phi normalization) of the tracers
        self._Next_inv = 0.0 if tracers is None else 1.0 / tracers.noise(clpp, Ld, norm="phi")
        self.steps, self.N0s, R = [], [], 0.0
        self.Ws, self._camb_res = [np.zeros(Ld + 1)], [None]                  # (_camb_res: the lenses of the spectra of each step)
        for it in range(n_iter + 1):
            rec = Reconstruction(exp, fields, spec=spec, Lmax=Ld, **rec_kw)
            self.steps.append(rec)
            n0 = rec.N0(norm="phi").real
            self.N0s.append(n0[:Lmax + 1] * nf)
            if it == n_iter:
                break
            # inverse noise of the estimate with the E modes above lmax_P that a solver recovers (R), and the tracers
            with np.errstate(divide="ignore", invalid="ignore"):
                p = np.where(n0 > 0, (1.0 if _crossed is None else 1.0 + _crossed[0]) / n0, 0.0) + R + self._Next_inv
            W = clpp[:Ld + 1] * p / (1 + clpp[:Ld + 1] * p)
            W[L < 2] = 0
            self.Ws.append(W)
            res = clpp[:Ld + 1] * (1 - W)
            # (CAMB takes the full C^phiphi beyond the length of clpp_res: zeros leave those lenses out)
            self._camb_res.append(res if solver_lmax_unl is None else np.append(res, np.zeros(50000)))
            spec = camb.spectra(clpp_res=self._camb_res[-1], gradgrad=False)
            if self._unres is not None and solver_lmax_unl is None:
                spec = {**spec, "len_BB": self._unres.add(spec["len_BB"], clpp[:Ld + 1] * W)}
            elif self._unres is not None:
                spec, R = self._unres.solver_band(spec, clpp[:Ld + 1] * W, res)
                # Above lmax_P + n the extra EB pairs have no support.
                if not eb:
                    R = 0.0
                elif np.ndim(R) and len(R) < Ld + 1:
                    R = np.pad(R, (0, Ld + 1 - len(R)))
            if _crossed is not None:
                b = _crossed[1]
                spec = {**spec, "len_BB": spec["len_BB"] * np.append(1.0 + b, np.ones(len(spec["len_BB"]) - len(b)))}
        self.rec, self.spec, self.Lmax, self.Lmax_delens = self.steps[-1], spec, Lmax, Ld
        self.W = self.Ws[-1]

    @property
    def clpp_res(self):
        """The residual lensing spectrum C^phiphi_L (1 - W_L) of the last step, continued by the full C^phiphi above
        Lmax_delens."""
        return self._clpp_res(-1)

    def _clpp_res(self, step):
        cl = self.clpp.copy()
        W = self.Ws[step]
        n = min(len(cl), len(W))
        cl[:n] *= 1 - W[:n]
        return cl

    def N0(self, norm="kappa", step=-1):
        """Gaussian noise of step `step` (default the last), L = 0..Lmax."""
        return self.steps[step].N0(norm=norm)[:self.Lmax + 1]

    def rho2(self, step=-1, N1=True, flat=True, **kw):
        """Squared correlation coefficient C / (C + N) of the estimate of step `step` (default the last) with the lenses, L =
        0..Lmax, with N = N0 + N1 combined with the noise of the tracers, if any.  N1: False leaves it out, or a given N1 in
        the kappa normalization; flat and kw as in N1(), without Lmax and matrix."""
        if set(kw) & {"Lmax", "matrix"}:
            raise ValueError("rho2 is at L = 0..Lmax of the forecast: Lmax and matrix are for N1()")
        k = np.arange(self.Lmax + 1)
        n = np.real(self.N0(norm="phi", step=step))
        ok = n > 0
        if N1 is True:
            n = n + np.real(self.N1(norm="phi", flat=flat, step=step, **kw))
        elif N1 is not False:
            n1_arr = np.asarray(N1, float)
            if n1_arr.ndim != 1 or len(n1_arr) < self.Lmax + 1:
                raise ValueError(f"N1 must be a 1D array covering L = 0..{self.Lmax}, got shape {n1_arr.shape}")
            f = norm_factor(k, "kappa")
            n = n + np.divide(n1_arr[:self.Lmax + 1], f, out=np.zeros(len(k)), where=f > 0)
        C = self.clpp[:self.Lmax + 1]
        x = np.divide(C, n, out=np.zeros(len(k)), where=ok & (n > 0))
        if self.tracers is not None:
            x = x + C * self._Next_inv[:self.Lmax + 1]
        return np.where(k >= 2, x / (1 + x), 0.0)

    def response(self, step=-1):
        """Response of the estimator of step `step` (default the last, with the partially delensed spectra), L =
        0..Lmax."""
        return self.steps[step].response()[:self.Lmax + 1]

    def N1(self, norm="kappa", matrix=False, lenses="residual", flat=False, step=-1, **kw):
        """N1 of step `step` (default the last; 0 is the quadratic estimator), L = 0..Lmax: the quadratic-estimator
        N1 with that step's partially delensed spectra in the filter, weights and response and, with
        lenses="residual" (default, as in Legrand & Carron 2022), its residual lensing spectrum C^phiphi (1 - W) in
        the trispectrum; lenses="full" uses the full C^phiphi.  matrix=True also returns dN1_L / dC^phiphi_L' with
        respect to the full C^phiphi at fixed W (the residual-spectrum derivative times 1 - W_L'), so that its product with
        C^phiphi is N1.  This is not the change of N1 for a sky with another C^phiphi: see noise_derivatives.  flat=True: the
        flat-sky N1 (faster); kw: Reconstruction.N1 arguments."""
        if lenses not in ("residual", "full"):
            raise ValueError(f"lenses must be 'residual' or 'full', not {lenses!r}")
        cl = self._clpp_res(step) if lenses == "residual" else self.clpp
        Lmax_kw = kw.get("Lmax")
        kw["Lmax"] = self.Lmax if Lmax_kw is None else min(int(Lmax_kw), self.Lmax)
        res = self.steps[step].N1(norm=norm, matrix=matrix, clpp=cl, flat=flat, **kw)
        if not matrix or lenses == "full":
            return res
        n1, mat = res
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(self.clpp > 0, cl / self.clpp, 1.0)[:mat.shape[1]]
        return n1, mat * f[None, :]

    def noise_derivatives(self, edges, norm="kappa", step=0.05, n_iter=8, n1=True, **kw):
        """Derivatives of the noise N0 and N1 of the iterated estimate with respect to ln C^phiphi in the lens bands
        edges[b] <= L' < edges[b + 1], as arrays (Lmax + 1, number of bands) (None for N1 with n1=False).

        For lenses of another power C^phiphi (1 + a) than the solver assumes, the residual lenses change by (1 - W)^2 a C^phiphi,
        less than the 1 - W of N1(matrix=True), but also by W^2 dN0, as the noise of the estimate is that of maps with these
        residual lenses.  The derivatives are from iterating again for C^phiphi (1 +- step) in a band: the change of W has no
        effect at first order, as W is optimal.  The mean spectrum of a MAP estimate made with the fiducial spectra then changes by
        a C^phiphi + (dN0 + dN1) a, without a realization-dependent noise bias (which follows most of dN0 + dN1).

        n_iter: iterations of both models (more than for the noise itself, as derivatives converge more slowly); kw: as for N1().
        It takes 2 n_iter CAMB lensing calculations and N0 for each band."""
        if self.tracers is not None:
            raise ValueError("noise_derivatives is for the CMB without other tracers")
        if set(kw) & {"Lmax", "matrix", "lenses", "step"}:
            raise ValueError("Lmax, matrix, lenses and step are set by noise_derivatives")
        edges, given = np.asarray(edges, int), np.asarray(edges)
        if edges.ndim != 1 or len(edges) < 2 or np.any(edges != given) or np.any(np.diff(edges) <= 0) or edges[0] < 0 or edges[-1] > len(self.clpp):
            raise ValueError(f"edges must be increasing integer multipoles (edges[b] <= L < edges[b + 1]) to at most {len(self.clpp)}")
        if not 0 < step < 1:
            raise ValueError("step must be between 0 and 1")
        kw = {"flat": True, **kw}
        out = np.zeros((2, self.Lmax + 1, len(edges) - 1))
        for b, (lo, hi) in enumerate(itertools.pairwise(edges)):
            for sign in (1, -1):
                scale = np.ones(len(self.clpp))
                scale[lo:hi] += sign * step
                it = IterativeLensing(**self._args, n_iter=n_iter, camb=_ScaledLenses(self.camb, self.clpp, scale), Lmax=self.Lmax,
                                      Lmax_delens=self.Lmax_delens)
                out[0, :, b] += sign * np.real(it.N0(norm=norm)) / (2 * step)
                if n1:
                    out[1, :, b] += sign * np.real(it.N1(norm=norm, **kw)) / (2 * step)
        return out[0], out[1] if n1 else None

    def noise_correction(self, norm="kappa"):
        """(dN, dBB): the corrections of the noise N0 + N1 of the estimate, L = 0..Lmax, and of the residual lensing B modes spec["len_BB"],
        l = 0..lmax_P, because the lenses are measured from the CMB that they delens.  For converged iterations (it takes the feedback of
        at least 8) of estimators with EB pairs and the default weights, and small residual lenses.  It takes about a minute for EB at
        lmax 4000 on four cores.

        The model takes the residual lenses to be independent of the CMB.  But the lens modes to which the observed E modes respond
        weakly have the largest errors, and for the same reason they make few B modes.  So the residual B modes have less power than those
        of independent lenses with the same spectrum.  For known E modes, and B modes linear in the lenses, the inverse of the noise
        averages over the E modes: N0 has all the planar contractions of the E modes, and N1 is one of the two with one crossing.
        The other is the change of the residual B modes

            dBB_l = -d/dF_l [1/2 sum_L (2L + 1) C^phiphi,res_L N1_L / N0_L^2] / (2l + 1),    F the filter of the B modes.

        The noise of both changes the residual lenses, and that the B modes and N0 in turn, here to first order in the crossing:
        about 2.4% of N0 for EB at 1 muK-arcmin.  With N1 added to N0 in the iterations, but not dBB, the noise is too high.
        The noise is N0 + N1 + dN, for rho2(N1=it.N1(flat=True) + dN).  spec["len_BB"] + dBB is the power that enters the filter: B modes delensed
        with the same B modes that are used for the lenses also have the internal-delensing bias.  With T, N1 is that of all the
        pairs, and the changes of the residual T and E power (and from BB pairs) are left out."""
        if len(self.steps) == 1:
            raise ValueError("noise_correction is for the iterated estimate (n_iter > 0)")
        if self._args["solver_lmax_unl"] is not None:
            raise ValueError("noise_correction is for the model with all lenses, without solver_lmax_unl")
        if self._args.get("weights") not in (None, "grad"):
            raise ValueError("noise_correction is for the default weights")
        rec, lP = self.steps[-1], min(self._args["exp"].lmax_P, self.rec.lmax)
        b = self._crossed_BB()
        with np.errstate(divide="ignore", invalid="ignore"):
            N0 = np.real(rec.N0(norm="phi"))
            a = -np.where(N0 > 0, np.real(rec.N1(norm="phi", clpp=self.clpp_res, flat=True)) / N0, 0.0)
        # to first order in both, with more iterations than for the noise itself, as differences converge more slowly
        dN, dBB, step = 0.0, 0.0, 0.05
        for s in (step, -step):
            it = IterativeLensing(**self._args, n_iter=max(8, len(self.Ws)), camb=self.camb, Lmax=self.Lmax, Lmax_delens=self.Lmax_delens,
                                  tracers=self.tracers, _crossed=(s * a, s * b))
            dN = dN + np.real(it.N0(norm=norm)) / (2 * s)
            dBB = dBB + it.spec["len_BB"][:lP + 1] / (2 * s)
        return dN, dBB

    def _crossed_BB(self, n=10):
        """The dBB of noise_correction for the given residual lenses, relative to spec["len_BB"], at l = 0..lmax of the reconstruction: linear in
        l between n points to lmax_P, and constant below the first.  From the derivatives for hat functions of l, with N1 on a grid that
        resolves them."""
        pairs = field_pairs(self._args["fields"], self._args.get("pairs"))
        if (1, 2) not in pairs:
            raise ValueError("the noise correction needs EB pairs")
        rec, G, lP = self.steps[-1], self.clpp_res, min(self._args["exp"].lmax_P, self.rec.lmax)
        l_other = max(lP, self._args["exp"].lmax_T if (0, 2) in pairs else 0)
        top = min(lP + min(l_other, rec.lmax), len(G) - 1)                             # largest L where EB/TB has a response
        if rec.Lmax < top:                                                             # (also the lenses that are not reconstructed)
            kw = {k: v for k, v in self._args.items() if k not in ("unresolved_E", "solver_lmax_unl")}
            rec = Reconstruction(**kw, spec=rec.spec, Lmax=top)
        l, L = np.arange(rec.lmax + 1), np.unique(np.linspace(0, top, 25).astype(int))
        n = min(n, max(lP // 2, 1))
        hats, x = np.array([np.interp(l, np.linspace(lP / n, lP, n), e, right=0) for e in np.eye(n)]), []
        hats[:, :2] = 0
        Cperp = _spectra.matrices(rec.spec, rec.lmax, perp=True)[2] if self._args.get("perp_weights") else None
        for h in hats:
            F = rec.est.filter().copy()
            F[:, 2, 2] = h
            y = quadratic(rec.lmax, rec.Cresp, F, "lens", pairs=["EB"] + ["TB"] * ((0, 2) in pairs), Cperp=Cperp, Lmax=top)
            flat = FlatSkyBiases(rec.est, y, rec.Ctot, rec.Cresp, Cperp=rec.Cperp, Lmax=top, Clen=rec.Clen)
            n1 = np.append(np.real(flat.N1u_points(L[1:-1], G, dl=lP / 100)), 0)
            x.append(-CubicSpline(L, np.append(0, (2 * L[1:] + 1) * G[L[1:]] * n1)).integrate(0, L[-1]))
        return np.linalg.solve(hats * (2 * l + 1) * self.spec["len_BB"][:rec.lmax + 1] @ hats.T, x) @ hats

    def _ensure_gradgrad(self, step, f2):
        """Return (rec, clpp_res) for `step`, populating rec.spec['gradgrad'] via CAMB when f2 != 'grad'."""
        rec, cl = self.steps[step], self._clpp_res(step)
        if f2 != "grad" and "gradgrad" not in rec.spec:
            s = self.camb.spectra(clpp_res=self._camb_res[step])               # only gradgrad is taken from it
            rec.spec = {**rec.spec, "gradgrad": s["gradgrad"]}
        return rec, cl

    def N2(self, Ls, norm="kappa", lenses="residual", f2=None, step=-1, **kw):
        """Second-order pair bias N^(2)_P of step `step` (default the last) at the multipoles Ls (<= Lmax): that
        step's partially delensed spectra in the filter, weights and responses and, with lenses="residual" (default),
        its residual lensing spectrum; lenses and step as in N1.  f2: "exact" (the gradient-gradient spectra lensed by the
        residual lenses, computed here with CAMB; the default when it provides them) or "grad"; kw:
        Reconstruction.N2 arguments."""
        if lenses not in ("residual", "full"):
            raise ValueError(f"lenses must be 'residual' or 'full', not {lenses!r}")
        Ls = _check_Ls(Ls)
        if np.any(Ls > self.Lmax):
            raise ValueError(f"multipoles must be in 0..Lmax = {self.Lmax}")
        rec, cl = self._ensure_gradgrad(step, f2)
        return rec.N2(Ls, norm=norm, f2=f2, clpp=cl if lenses == "residual" else self.clpp, **kw)

    def N2_M(self, Ls, norm="kappa", lenses="residual", f2=None, step=-1, **kw):
        """Second-order mean-squared bias N^(2)_M of step `step` (default the last) at the multipoles Ls (<= Lmax): that
        step's partially delensed spectra in the filter, weights and responses and, with lenses="residual" (default),
        its residual lensing spectrum; lenses, f2 and step as in N2; kw: Reconstruction.N2_M arguments."""
        if lenses not in ("residual", "full"):
            raise ValueError(f"lenses must be 'residual' or 'full', not {lenses!r}")
        Ls = _check_Ls(Ls)
        if np.any(Ls > self.Lmax):
            raise ValueError(f"multipoles must be in 0..Lmax = {self.Lmax}")
        rec, cl = self._ensure_gradgrad(step, f2)
        return rec.N2_M(Ls, norm=norm, f2=f2, clpp=cl if lenses == "residual" else self.clpp, **kw)


def iterative_N0(exp, fields="TEB", n_iter=4, camb=None, Lmax=None, spec_lmax=None, **rec_kw):
    """The N0 of IterativeLensing (same arguments): returns (N0s, rec), the n_iter + 1 normalized N0 (kappa
    normalization, L = 0..Lmax) and the final Reconstruction, whose spectra (rec.spec) are the partially delensed
    ones (for n_iter > 0, rec.spec["pp_res"] the residual lensing spectrum, rec.spec["pp"] the full one).  For the
    N1 of the iterative estimator use IterativeLensing.N1."""
    it = IterativeLensing(exp, fields, n_iter, camb, Lmax, spec_lmax, **rec_kw)
    return it.N0s, it.rec
