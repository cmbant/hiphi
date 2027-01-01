"""The ingredients of a Gaussian likelihood for the lensing power spectrum of a quadratic estimator: windows of the
bands, fiducial spectra and biases, the dependence of the bands on C^kappakappa and the lensed CMB spectra, and
their covariance, Gaussian or from simulations.

The estimator (weights, filter and normalization) is fixed, and only the sky changes with the model.  The mean spectrum
less N0 (RDN0) and the fiducial N1 is, to first order in the changes d of the spectra from the fiducial model,

    C_L + sum_L' (dN1_L / dC_L') dC_L' + sum_X,l (C_L dln|R_L|^2 / dG^X_l + dN1_L / dG^X_l) dG^X_l,

C = C^kappakappa, evaluated at the fiducial model in the coefficient of dln|R|^2 (Re dln(R^a conj(R^b)) for a
cross-spectrum), and G^X_l = l(l+1) C_l / 2pi the lensed gradient spectra. The derivatives are partial, so the lensing of
the CMB is not counted twice. The changes of G are from those of the lensed spectra D and of C^kappakappa,

    dG^X = dD^X + sum_L' (dG^X / dC_L' - dD^X / dC_L') dC_L' for TT, EE, TE;    dG^BB = sum_L' (dG^BB / dC_L') dC_L',

with CAMB's derivatives for fixed unlensed spectra. This leaves out the difference of the changes in G and D from the
unlensed spectra, and the perpendicular gradient spectra. The largest terms of second order are the products of the change
of the response with that of C_L, and of the change of N1 from the CMB with that from the lenses (theory(order=2)).  See
docs/biases.md for tests.

For uneven depth (PatchReconstruction) the biases and the derivatives are their means over patches of homogeneous depth with the
weights of the patches in the measured spectrum, as in the likelihood of the Planck PR4 lensing (arXiv:2206.07773)."""
import os
import warnings
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline

from .estimators import _TEB_INDEX
from .hybrid import l_nodes
from .patches import PatchReconstruction
from .reconstruction import CrossReconstruction, _check_edges, _cmb_derivatives, _used_spectra
from .spectra import _multipole, lensing_changes

_PP = 2 / np.pi                                               # [L(L+1)]^2 C^phiphi / 2pi in units of C^kappakappa


def _Dl(spectra, k, n):
    """D_l, l < n, of the spectrum k ("TT") of a dict of raw C_l with keys "TT" or "len_TT" """
    c = spectra.get(k, spectra.get("len_" + k))
    if c is None:
        raise ValueError(f"the spectra have no {k} (keys {k} or len_{k})")
    if np.ndim(c) != 1:
        raise ValueError(f"the {k} spectrum must be one-dimensional")
    if len(c) < n:
        raise ValueError(f"the {k} spectrum ends at l = {len(c) - 1} < {n - 1}")
    l = np.arange(n)
    return l * (l + 1) / (2 * np.pi) * np.asarray(c, float)[:n]


def _cmb_noise(recs, lmax):
    """(2, lmax + 1): noise of T and P for the CMB spectra, of the least noisy of the data maps from which recs use the field"""
    active = np.full((2, lmax + 1), np.inf)
    available = active.copy()
    for r in recs:
        for e, uses in zip(r.exps, r._uses):
            # TE can matter even above one field's reconstruction cut (e.g. T x EB). Extend the noise
            # of each map used for that field, excluding zero padding beyond custom noise tables.
            for i, (used, noise, table) in enumerate(zip(uses, e.noise(lmax, fields=""), (e.N_T, e.N_P))):
                if not np.any(used):
                    continue
                if table is not None:
                    noise[len(table):] = np.inf
                available[i] = np.minimum(available[i], noise)
                ls = np.flatnonzero(used)
                active[i, ls] = np.minimum(active[i, ls], noise[ls])
    return np.where(np.isfinite(active), active, available)


def _gradient_dkk(spec, dgrads, clkk):
    """(bands, len(clkk)) for each of dgrads: the derivative of the bands in C^kappakappa_L through the lensed gradient spectra for
    fixed lensed ones (BB: through all of it), from those in l(l+1) C_l / 2pi of the gradient spectra, {"TT": (bands, lmax + 1), ...}.
    It is smooth in L, and joined by a spline."""
    kn = l_nodes(2, len(clkk) - 1, ratio=1.12, step=25)
    kn = kn[clkk[kn] > 0]
    w = np.zeros((len(kn), len(clkk)))
    w[np.arange(len(kn)), kn] = 1 / clkk[kn]
    l = np.arange(next(iter(dgrads[0].values())).shape[1])
    d = lensing_changes(spec, len(l) - 1, w)
    f = (l * (l + 1) / (2 * np.pi))[:, None]
    out = []
    for dgrad in dgrads:
        v = sum(a @ (f * (d["grad_" + k] - (d["len_" + k] if k != "BB" else 0))) for k, a in dgrad.items())
        out.append(np.zeros((len(v), len(clkk))))
        out[-1][:, 2:] = CubicSpline(np.log(kn), v, axis=1)(np.log(np.arange(2, len(clkk))))
    return out


@dataclass
class SimulatedCovariance:
    """Covariance of the bands of a lensing power spectrum from simulations, for LikelihoodData.save_cmblikes(cov=) and others.

    samples: (n_sims, bands) the debiased bands of each simulation, less its realization-dependent N0 and the fiducial N1.
    samples_same_sky: the same less the correction for its measured CMB spectra (LikelihoodData.cmb_correction), or None.
    gaussian: (bands, bands) the Gaussian covariance of the survey for fixed CMB spectra, LikelihoodData.cov.
    scale: (bands,) factors of the deviations of the samples from their mean, for the survey.

    cov: the covariance for the survey with the theory CMB spectra in the model, and cov_same_sky with those measured from the same
    maps.  Both are total covariances.  mean: that of the debiased bands, for a check of the biases.

    The errors (mean_error, error, amplitude_error) and hartlap are those of independent and nearly Gaussian samples.  The samples of
    QuadraticLensing.simulated_cov share simulations in their mean fields and RDN0, so there they are only a guide: repeat it for
    parts of the simulations."""
    samples: np.ndarray
    samples_same_sky: np.ndarray
    gaussian: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        if len(self.samples) < 3:
            raise ValueError("a covariance needs at least three simulations")
        if len(self.samples) < self.samples.shape[1] + 3:
            warnings.warn(f"{len(self.samples)} simulations for {self.samples.shape[1]} bands: their covariance has no usable inverse",
                          RuntimeWarning, stacklevel=3)

    def _cov(self, x):
        if x is None:
            raise ValueError("the covariance for measured CMB spectra needs those of the simulations")
        return np.atleast_2d(np.cov(x, rowvar=False)) * self.scale * self.scale[:, None]

    @property
    def n_sims(self):
        return len(self.samples)

    @property
    def mean(self):
        """Mean of the samples"""
        return self.samples.mean(axis=0)

    @property
    def mean_error(self):
        """Standard error of the mean"""
        return self.samples.std(axis=0, ddof=1) / np.sqrt(self.n_sims)

    @property
    def cov(self):
        return self._cov(self.samples)

    @property
    def cov_same_sky(self):
        return self._cov(self.samples_same_sky)

    def error(self, same_sky=False):
        """Standard error of each element of cov (or cov_same_sky) from the finite number of simulations"""
        c = self._cov(self.samples_same_sky if same_sky else self.samples)
        return np.sqrt((c ** 2 + np.outer(np.diag(c), np.diag(c))) / (self.n_sims - 1))

    @property
    def hartlap(self):
        """(n - bands - 2) / (n - 1), the factor of the inverse of cov for an unbiased inverse covariance (Hartlap et al. 2007)"""
        if self.n_sims < self.samples.shape[1] + 3:
            raise ValueError(f"{self.n_sims} simulations are too few for the inverse covariance of {self.samples.shape[1]} bands")
        return (self.n_sims - self.samples.shape[1] - 2) / (self.n_sims - 1)

    def amplitude_error(self, signal, same_sky=False):
        """(ratio, error): the scatter of the amplitude of the spectrum with the bands `signal`, e.g. d.bin(d.clkk), relative to
        that for the Gaussian covariance of the survey, with its inverse-variance weights.  It shows how much correlated bands
        matter."""
        g = self.gaussian
        w = np.linalg.solve(g, np.asarray(signal, float))
        r = np.sqrt(w @ self._cov(self.samples_same_sky if same_sky else self.samples) @ w / (w @ g @ w))
        return float(r), float(r / np.sqrt(2 * (self.n_sims - 1)))


class LikelihoodData:
    """Made by the method likelihood_data of Reconstruction, CrossReconstruction and PatchReconstruction.  Spectra are of kappa;
    arrays over L or l start from 0.

    edges, L: the bands edges[b] <= L < edges[b + 1], and their mean multipoles (with the windows)
    windows: (bands, Lmax + 1), the weights of the multipoles in each band, of sum 1; zero where the estimator has no
        response (L > 2 lmax), so that there is no reconstruction
    clkk, N0, N1, bias: fiducial C^kappakappa, noise and biases (bias: N1 and any other that was given), L = 0..Lmax
    variance: Gaussian variance of the measured spectrum at each L, inf where there is no response
    dkk: (bands, L' + 1), derivative of the bands in C^kappakappa_L' for fixed lensed CMB spectra, besides the signal
        itself: the sum of dN1_dkk (of N1 for fixed response spectra) and dgrad_dkk (of the response and N1 from the
        difference of the gradient and lensed spectra). clkk_n1: corresponding fiducial spectrum to the largest lens
        multipole of N1, usually beyond Lmax
    dcmb: {"TT": (bands, lmax + 1), ...}, derivative of the bands in D_l of the lensed CMB spectra,
        the sum of dprimary_dcmb (response term including fiducial C^kappakappa) and dN1_dcmb
    cov: Gaussian covariance of the bands for fixed CMB spectra, diagonal. Too small for wide bands or an amplitude, as the
        noise is weakly correlated between multipoles, and with theory CMB spectra, as the realized CMB changes the
        response (docs/biases.md)
    cov_cmb: covariance to add to marginalize over the CMB spectra, for spectra of the noise and sky area of these maps
        (each field from the least noisy of the maps used for it); cmb_covariance for others
    cov_cmb_same_sky: the part of cov_cmb that remains if the CMB spectra are measured from the same maps as the
        lensing (None if the estimators use different maps). The reconstruction responds to the realized CMB, which
        then cancels to leading order in bandpowers() - cmb_correction(measured spectra)"""

    def __init__(self, rec, edges, fsky=1.0, weights="variance", bias=None, flat=True, *, dl=None, step=None):
        cross, patches = isinstance(rec, CrossReconstruction), isinstance(rec, PatchReconstruction)
        parts = rec._parts() if patches else [(1.0, rec)]              # (share of the spectrum at each L, Reconstruction)
        recs = (rec.a, rec.b) if cross else tuple(r for _, r in parts)
        if any(r.field != "lens" for r in recs):
            raise ValueError("likelihood_data is for estimators of lensing (field='lens')")
        if "pp_res" in rec.spec:
            raise ValueError("likelihood_data is for quadratic estimators of the lensed CMB, not for the steps of "
                             "IterativeLensing: their response, N0 and N1 depend on C^phiphi through the residual lenses")
        self.edges = edges = _check_edges(edges)
        if edges[0] < 1 or edges[-1] > rec.Lmax + 1:
            raise ValueError(f"the edges must be from 1 to Lmax + 1 = {rec.Lmax + 1}")
        if not 0 < fsky <= 1:
            raise ValueError(f"fsky must be in (0, 1], not {fsky}")
        if patches:                                            # (of the modes, where the lenses have the most signal)
            f = rec.fsky_eff[min(40, rec.Lmax):min(90, rec.Lmax) + 1]
            f = f if np.any(f > 0) else rec.fsky_eff
            fsky = float(f[f > 0].mean())
        self.fsky, self.spec, self.rec, self.flat = fsky, rec.spec, rec, flat
        m = rec._m if cross else recs[0]
        n, L = rec.Lmax + 1, np.arange(rec.Lmax + 1)
        if bias is not None and np.shape(bias) != (n,):
            raise ValueError(f"bias must be an array over L = 0..Lmax = {rec.Lmax}")
        if isinstance(weights, str):
            if weights not in ("variance", "uniform"):
                raise ValueError(f"weights must be 'variance', 'uniform' or an array over L, not {weights!r}")
        else:
            weights = np.asarray(weights, float)
            if weights.shape != (n,) or not np.all(np.isfinite(weights)):
                raise ValueError(f"weights must be finite with length Lmax + 1 = {n}")
        Lp = np.arange(len(m.clpp))
        clkk = (Lp * (Lp + 1.0)) ** 2 / 4 * m.clpp                              # (beyond Lmax for N1)
        if len(Lp) < n:
            raise ValueError(f"C^phiphi ends at L = {len(Lp) - 1} < Lmax = {rec.Lmax}")
        self.clkk = clkk[:n]
        self.N0 = np.real(rec.N0())
        N1s, dN1s = rec._N1_nodes(flat, matrix=True) if patches else ([a] for a in rec.N1(matrix=True, flat=flat))
        self.N1 = np.real(sum(s * a for (s, _), a in zip(parts, N1s)))
        self.bias = self.N1.copy()
        if bias is not None:
            self.bias = self.bias + bias

        # Gaussian variance of the spectrum at each L
        if patches:
            var = rec.variance(0.0 if bias is None else bias, flat=flat)
        elif cross and (rec.a is not rec.b or rec.separate_maps):
            auto = [self.clkk + np.real(r.N0()[:n] + r.N1(flat=flat, Lmax=rec.Lmax))
                    for r in (recs[:1] if rec.a is rec.b else recs)]
            var = (auto[0] * auto[-1] + (self.clkk + self.N0 + self.bias) ** 2)
        else:
            var = 2 * (self.clkk + self.N0 + self.bias) ** 2
        if not patches:
            var = var / ((2 * L + 1) * fsky)
        # elsewhere the estimate is zero
        seen = np.isfinite(var) & (rec.area > 0 if patches else np.all([np.abs(r._response()[:n]) > 0 for r in recs], axis=0))
        var = np.where(seen, var, 0.0)
        self.variance = np.where(seen, var, np.inf)
        if isinstance(weights, str):
            w = np.divide(self.clkk, var, out=np.zeros(n), where=var > 0) if weights == "variance" else np.ones(n)
            w[~seen] = 0
        else:
            w = weights
            L0 = np.flatnonzero((w != 0) & ~seen & (L >= edges[0]) & (L < edges[-1]))
            if len(L0):
                raise ValueError(f"weights must be zero where the estimator has no response, as at L = {L0[0]}")
        self.windows = np.array([np.where((L >= a) & (L < b), w, 0.0) for a, b in pairwise(edges)])
        size = self.windows.sum(axis=1, keepdims=True)
        if not np.all(size > 0):
            raise ValueError("a band has no weight")
        self.windows /= size
        self.L = self.windows @ L
        self.cov = (self.windows * var) @ self.windows.T

        # linear dependence on the model
        k = np.arange(dN1s[0].shape[1])
        self.clkk_n1 = clkk[:len(k)]
        self.dN1_dkk = (sum((self.windows * s) @ a.real for (s, _), a in zip(parts, dN1s))
                        * np.divide(4.0, (k * (k + 1.0)) ** 2, out=np.zeros(len(k)), where=k > 0))
        del dN1s
        used = _used_spectra(recs)
        d = [_cmb_derivatives(r, None, used, "kappa", True, flat, None, N1=a, windows=self.windows * s, clkk=self.clkk, dl=dl, step=step)
             for (s, r), a in zip(parts, N1s)]
        dR, dN = ({x: sum(a[i][x] for a in d) for x in used} for i in (0, 1))
        self.dgrad_dkk, self._dprimary_dkk = _gradient_dkk(rec.spec, [{s: (dR[s] + dN[s]).real for s in used}, {s: dR[s].real for s in used}],
                                                           self.clkk_n1)                     # (the second of the response alone)
        self.dkk = self.dN1_dkk + self.dgrad_dkk
        spectra = [s for s in used if s != "BB"]             # (lensed BB is a poor proxy of the gradient spectrum)
        self.dprimary_dcmb = {s: dR[s].real for s in spectra}
        self.dN1_dcmb = {s: dN[s].real for s in spectra}
        self.dcmb = {s: self.dprimary_dcmb[s] + self.dN1_dcmb[s] for s in spectra}
        self._Dl = {s: _Dl(rec.spec, s, rec.lmax + 1) for s in spectra}
        if not spectra:
            self.cov_cmb = self.cov_cmb_same_sky = np.zeros_like(self.cov)
            return
        N = _cmb_noise((rec._mean_rec(),) if patches else recs, rec.lmax)
        for i, field in enumerate("TE"):
            missing = ~np.isfinite(N[i])
            if any(np.any(d[:, missing]) for k, d in self.dcmb.items() if field in k):
                warnings.warn(f"cov_cmb assumes zero noise where {field} noise is unavailable. Supply the measured "
                              "CMB covariance for marginalization.", RuntimeWarning, stacklevel=2)
            N[i, missing] = 0
        N = np.pad(N, ((0, 1), (0, 0)))[:, None] * np.eye(3)[..., None]                   # noise and total, (3, 3, l)
        C = np.real(m.Clen).transpose(1, 2, 0) + N
        l = np.arange(rec.lmax + 1)
        f = (l * (l + 1) / (2 * np.pi)) ** 2 / ((2 * l + 1) * fsky)
        index = [_TEB_INDEX[s] for s in spectra]

        def wick(A, B):
            """The covariance of the bands from D_l^ab and D_l^cd with <ac> of spectrum A and <bd> of B, or <ad> and <bc>"""
            return self.cmb_covariance([[f * (A[i, p] * B[j, q] + A[i, q] * B[j, p]) for p, q in index] for i, j in index])
        self.cov_cmb = wick(C, C)
        # With X = u + n, the bands respond to the realized X_a u_b, and the measured spectrum is X_a X_b: the difference
        # is -X_a n_b, taken as symmetric in a and b (for TE; the parts from lensing T and E differ slightly)
        same = all(r.one_map for r in recs) and not (cross and rec.separate_maps)
        self.cov_cmb_same_sky = (wick(C, N) + wick(N, C) + 2 * wick(N, N)) / 4 if same else None

    def __getstate__(self):
        """Without the reconstruction, which cannot be pickled and only simulated_cov needs"""
        return self.__dict__ | {"rec": None}

    def cmb_covariance(self, cov):
        """The covariance of the bands from that of the measured CMB spectra D_l, for the spectra in the order of
        self.dcmb: cov of shape (n, n, lmax + 1), without correlations between multipoles, or (n (lmax + 1), n (lmax +
        1))."""
        if not self.dcmb:
            return np.zeros_like(self.cov)
        cov, D = np.asarray(cov, float), np.array(list(self.dcmb.values()))
        n, nb, nl = D.shape
        if cov.shape == (n, n, nl):
            return np.einsum("ibl,ijl,jcl->bc", D, cov, D, optimize=True)
        if cov.shape != (n * nl, n * nl):
            raise ValueError(f"cov must have the shape {(n, n, nl)} or {(n * nl, n * nl)}")
        D = D.transpose(1, 0, 2).reshape(nb, -1)
        return D @ cov @ D.T

    def bin(self, cl):
        """Bands of a spectrum of kappa, L = 0..Lmax or more"""
        n = self.windows.shape[1]
        if np.ndim(cl) == 0:
            raise ValueError("cl must be an array over multipoles")
        if np.shape(cl)[-1] < n:
            raise ValueError(f"the spectrum ends at L = {np.shape(cl)[-1] - 1} < Lmax = {n - 1}")
        return np.asarray(cl)[..., :n] @ self.windows.T

    def bandpowers(self, cl, N0=None):
        """The data: bands of the measured power spectrum cl of the normalized reconstruction (kappa, L = 0..Lmax), less
        N0 (default the fiducial one; for data its realization-dependent version, rec.RDN0) and the fiducial biases"""
        return self.bin(cl) - self.bin(self.N0 if N0 is None else N0) - self.bin(self.bias)

    def theory(self, clkk=None, cmb=None, order=2):
        """The mean of bandpowers() for a model with C^kappakappa_L = clkk and the lensed CMB spectra cmb, a dict of raw
        C_l in muK^2 with the keys of self.dcmb (TT, EE, TE or len_TT, ...). Omit either argument to use its
        fiducial value. Give clkk to at least Lmax. Beyond its end the corrections use the fiducial spectrum
        (with a warning if that part of them is more than 0.5% of a band); the length of self.clkk_n1 has it all.

        order=1: linear in the changes of the spectra, as the dataset of save_cmblikes.  order=2 (the default) also has the products of
        the changes of C^kappakappa with those of the CMB, band by band, for a change of N1 with the CMB in proportion to that of the
        squared response: exact for these products if all the CMB spectra change by the same factor.  For 5% more A_s they are 0.7% of
        the bands.  The squares of the changes of the CMB are left out."""
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, not {order!r}")
        if clkk is not None and np.ndim(clkk) != 1:
            raise ValueError("clkk must be a one-dimensional spectrum")
        fid = self.bin(self.clkk)
        out = fid if clkk is None else self.bin(clkk)
        cmb_shift = 0.0 if cmb is None else self.cmb_correction(cmb)
        if clkk is None:
            return out + cmb_shift
        n = min(len(clkk), len(self.clkk_n1))
        fixed = self.dkk[:, n:] @ self.clkk_n1[n:]
        if np.any(np.abs(fixed) > 5e-3 * np.abs(fid)):
            warnings.warn(f"clkk ends at L = {n - 1}: the correction from the lenses at L = {n}-{len(self.clkk_n1) - 1}, up to "
                          f"{np.max(np.abs(fixed / fid)):.1%} of the bands, is that of the fiducial "
                          "spectrum", RuntimeWarning, stacklevel=2)
        dk = np.asarray(clkk, float)[:n] - self.clkk_n1[:n]
        if order == 2:
            if not hasattr(self, "_dprimary_dkk"):
                raise AttributeError("this LikelihoodData was saved by an earlier version, without the terms of order=2: make it again with "
                                     "likelihood_data, or use order=1")
            # 2 d ln R, times the changes of the signal and of the N1 of its lenses, which is quadratic in the CMB spectra as R^2 is
            dlnR2 = self._dprimary_dkk[:, :n] @ dk + (0 if cmb is None else self._shift(self.dprimary_dcmb, cmb))
            dlnR2 = np.divide(dlnR2, fid, out=np.zeros_like(fid), where=fid > 0)
            out = out + dlnR2 * (out - fid + self.dN1_dkk[:, :n] @ dk)
        return out + self.dkk[:, :n] @ dk + cmb_shift

    def _shift(self, d, cmb):
        """The bands for derivatives d and the change of the CMB spectra from the fiducial ones to cmb"""
        return sum((a @ (_Dl(cmb, k, a.shape[1]) - self._Dl[k]) for k, a in d.items()), np.zeros(len(self.L)))

    def cmb_correction(self, cmb):
        """Shift of the predicted bands for CMB spectra cmb (as in theory) relative to the fiducial ones."""
        return self._shift(self.dcmb, cmb)

    def simulated_cov(self, n_sims=400, *, box=None, seed=0, mask=None, depth=None, lmax_unl=None, nthreads=None):
        """The covariance of bandpowers() from n_sims flat-sky simulations of this estimator on a small periodic box, scaled to
        the survey: a SimulatedCovariance, with cov for theory CMB spectra in the model and cov_same_sky for those measured from
        the same maps, both total covariances to give to save_cmblikes(cov=).  It has what self.cov leaves out: the noise is not
        Gaussian, and it is correlated with the lenses and, through the realized CMB, between the bands.  Each simulation has its
        own RDN0 (the semi-analytic one, for its measured spectra).

        This is an approximation for a survey: the covariance is taken relative to the Gaussian one of the simulations, which was
        found to depend little on a mask and the variation of the depth (docs/validation.md), and multiplied by the Gaussian
        standard deviations of the survey, those of self.cov.  For a PatchReconstruction the simulations have the mean depth, and
        its matrices for the measured CMB spectra are those of the average over the patches.

        box: side in radians, by default 10 degrees, or up to 30 for a low first band.  mask, depth: periodic square maps on the
        box, of any resolution, to simulate them too, with the one isotropic filter: the mask that multiplies the maps (smooth on
        the scale of the CMB modes), and the relative noise variance, which is scaled to the mean 1 with the weights mask^2 (the noise
        of the estimator is that of the masked maps).  With a mask, the mean of the bands also has its mode coupling, which d
        leaves out.  lmax_unl: band of the unlensed CMB and the lenses, by default lmax + 500.  The error of the variances is
        sqrt(2 / n_sims).  A simulation takes a few tenths of a second on one core at lmax 4000."""
        from .flatsky.covariance import simulated_covariance
        rec = self.rec
        if rec is None:
            raise ValueError("simulated_cov needs the reconstruction, which a pickled or copied LikelihoodData does not have")
        cross, N1 = isinstance(rec, CrossReconstruction), self.N1
        if cross:
            raise ValueError("simulated_cov is for the auto-spectrum of a reconstruction")
        if isinstance(rec, PatchReconstruction):
            if mask is not None or depth is not None:
                raise ValueError("mask and depth are for a Reconstruction: those of a PatchReconstruction are in its Gaussian covariance")
            rec, N1 = rec._mean_rec(), rec._mean_N1(self.flat)
        if len(rec.exps) > 1:
            raise ValueError("simulated_cov is for estimators of one data map")
        return simulated_covariance(self, rec, N1, n_sims, box, seed, mask, depth, lmax_unl, nthreads)

    def sample_cov(self, cl, N0=None, cmb=None):
        """The covariance of bandpowers() from your own simulations, treated as the data (a SimulatedCovariance, not scaled)
        cl: (n_sims, Lmax + 1) the power spectra of the normalized reconstructions, or anything that bandpowers takes one by one.
        N0: that of each simulation, realization-dependent as for the data (rec.RDN0 of its measured spectra, or a Monte Carlo
        one), or one for all.
        cmb: a sequence of the measured signal spectra of each simulation, dicts as for cmb_correction, for cov_same_sky."""
        cl = list(cl)
        N0s = [N0] * len(cl) if N0 is None or np.ndim(N0) == 1 else list(N0)
        if len(N0s) != len(cl) or (cmb is not None and len(cmb) != len(cl)):
            raise ValueError("cl, N0 and cmb must have the same number of simulations")
        x = np.array([self.bandpowers(c, n) for c, n in zip(cl, N0s)])
        y = None if cmb is None else x - np.array([self.cmb_correction(c) for c in cmb])
        return SimulatedCovariance(x, y, self.cov, np.ones(len(self.L)))

    def save_cmblikes(self, root, bandpowers=None, cov=None, marginalize=False, lmax=None, calibration=None, *,
                      cmb=None, cmb_cov=None, same_sky=False):
        """Write a dataset for the CMBlikes likelihood of Cobaya (at least two bands): root.dataset and the
        files it refers to, in the directories root_window and root_correction.

        bandpowers: the data, from self.bandpowers (default: the fiducial C^kappakappa, for forecasts).
        cov: their total covariance, e.g. from simulations, used as it is (only cmb_cov is added to it, if given).  Simulations
        should be treated as the data: with measured CMB spectra, the covariance of bandpowers(cl, rdn0) - cmb_correction(cmb),
        all from the same simulation.  Default: self.cov, with marginalize=True plus the term of the CMB spectra.
        marginalize: leave out the dependence on the CMB spectra of the model (for lensing alone, or with same_sky to
        multiply by the likelihood of the CMB spectra of the same maps), and add self.cov_cmb to the default cov.  Then cmb is
        the measured CMB mean (as in theory, default fiducial), and cmb_cov its D_l covariance (as in cmb_covariance),
        in place of self.cov_cmb.  same_sky: cmb is measured from the same maps as the lensing, so add
        self.cov_cmb_same_sky to the default cov instead.
        lmax: the largest multipole of the model spectra (default:
        all that contribute, to twice the largest CMB multipole); beyond it they are fixed to the fiducial ones.
        calibration: name of a calibration parameter y of the maps, as A_planck: the CMB spectra of the model are divided
        by y^2 in the linear correction, which gives the 1/y^4 scaling of the signal and N1 to first order in y - 1 (not
        for BB alone, which has no correction)."""
        root = os.fspath(root)
        if calibration and (marginalize or not self.dcmb):
            raise ValueError("calibration is for a dataset that depends on the CMB spectra, not with marginalize=True "
                             "or for BB alone")
        name, nb = os.path.basename(root), len(self.L)
        if not marginalize and (cmb is not None or cmb_cov is not None):
            raise ValueError("cmb and cmb_cov require marginalize=True")
        if same_sky:
            if not marginalize or cmb_cov is not None:
                raise ValueError("same_sky requires marginalize=True, without cmb_cov")
            if bandpowers is not None and cmb is None:
                raise ValueError("same_sky requires the measured CMB spectra, cmb")
            if cov is None and self.cov_cmb_same_sky is None:
                raise ValueError("same_sky is for estimators of the same data maps, unless cov is given")
        if np.any(self.windows[:, :2]):                       # CMBlikes spectra start from L = 2
            raise ValueError("save_cmblikes needs bands without weight at L < 2: start the edges at 2")
        if nb < 2:                                           # CMBlikes indexes loadtxt output as 2D
            raise ValueError("Cobaya CMBlikes needs at least two bands")
        data = self.bin(self.clkk) if bandpowers is None else np.asarray(bandpowers, float)
        given = cov is not None                              # (the total covariance)
        cov = np.asarray(cov, float) if given else self.cov
        if data.shape != (nb,) or cov.shape != (nb, nb):
            raise ValueError(f"bandpowers and cov must be for the {nb} bands")
        if marginalize:
            if cmb_cov is not None:
                cov = cov + self.cmb_covariance(cmb_cov)
            elif not given:
                cov = cov + (self.cov_cmb_same_sky if same_sky else self.cov_cmb)
        top = max(self.dkk.shape[1], self.windows.shape[1]) - 1
        top = top if lmax is None else min(_multipole(lmax, "lmax"), top)
        if top < self.edges[-1] - 1:
            raise ValueError(f"lmax must be at least the end of the bands, {self.edges[-1] - 1}")
        corr = {} if marginalize else {k: (_PP * d, self._Dl[k]) for k, d in self.dcmb.items()}
        corr["PP"] = (self.dkk, _PP * self.clkk_n1)
        L = np.arange(2, top + 1)

        def table(a):
            """a[band, L] at L = 2..top"""
            return np.pad(a, ((0, 0), (0, max(top + 1 - a.shape[1], 0))))[:, 2:top + 1]
        win, tabs = table(self.windows), {k: table(d) for k, (d, _) in corr.items()}
        fid = sum(t @ np.pad(c, (0, max(top + 1 - len(c), 0)))[2:top + 1] for t, (_, c) in zip(tabs.values(), corr.values()))
        if cmb is not None:                                  # CMBlikes subtracts fid from the theory
            fid -= _PP * self.cmb_correction(cmb)
        for d, cols in (("window", [win]), ("correction", list(tabs.values()))):
            os.makedirs(f"{root}_{d}", exist_ok=True)
            for b in range(nb):
                np.savetxt(f"{root}_{d}/window{b + 1}.dat", np.column_stack([L] + [c[b] for c in cols]),
                           fmt=["%5d"] + ["%22.14e"] * len(cols))
        i = np.arange(1, nb + 1)
        lo, hi = self.edges[:-1], self.edges[1:] - 1
        np.savetxt(root + "_bandpowers.dat", np.column_stack([i, lo, hi, self.L, _PP * data, _PP * np.sqrt(np.diag(cov))]),
                   fmt=["%4d", "%5d", "%5d", "%9.2f", "%22.14e", "%22.14e"], header="bin L_min L_max L_av PP Error")
        np.savetxt(root + "_cov.dat", _PP ** 2 * cov, fmt="%22.14e")
        np.savetxt(root + "_fiducial_correction.dat", np.column_stack([i, fid]), fmt=["%4d", "%22.14e"], header="bin PP")
        fields = [f for f in "TE" if any(f in k for k in corr)] + ["P"]
        if calibration:
            with open(root + ".paramnames", "w", encoding="utf-8") as f:
                f.write(f"{calibration} {calibration}\n")
        with open(root + ".dataset", "w", encoding="utf-8") as f:
            f.write(f"""# lensing power spectrum, [L(L+1)]^2 C^phiphi_L / 2pi, from hiphi
like_approx = gaussian
fields_use = P
fields_required = {" ".join(fields)}
binned = T
nbins = {nb}
use_min = 1
use_max = {nb}
cl_lmin = 2
cl_lmax = {top}
cl_hat_file = {name}_bandpowers.dat
bin_window_files = {name}_window/window%u.dat
bin_window_in_order = PP
bin_window_out_order = PP
covmat_cl = PP
covmat_fiducial = {name}_cov.dat
linear_correction_fiducial_file = {name}_fiducial_correction.dat
linear_correction_bin_window_files = {name}_correction/window%u.dat
linear_correction_bin_window_in_order = {" ".join(corr)}
linear_correction_bin_window_out_order = {" ".join(["PP"] * len(corr))}
""" + (f"calibration_param = {name}.paramnames\n" if calibration else ""))
