"""The ingredients of a Gaussian likelihood for the lensing power spectrum of a quadratic estimator: windows of the
bands, fiducial spectra and biases, the linear dependence of the bands on C^kappakappa and the lensed CMB spectra, and
their Gaussian covariance.

The estimator (weights, filter and normalization) is fixed, and only the sky changes with the model.  The mean spectrum
less N0 (RDN0) and the fiducial N1 is, to first order in the changes d of the spectra from the fiducial model,

    C_L + sum_L' (dN1_L / dC_L') dC_L' + sum_X,l (C_L dln|R_L|^2 / dG^X_l + dN1_L / dG^X_l) dG^X_l,

C = C^kappakappa, evaluated at the fiducial model in the coefficient of dln|R|^2 (Re dln(R^a conj(R^b)) for a
cross-spectrum), and G^X_l = l(l+1) C_l / 2pi the lensed gradient spectra. The derivatives are partial, so the lensing of
the CMB is not counted twice. The changes of G are from those of the lensed spectra D and of C^kappakappa,

    dG^X = dD^X + sum_L' (dG^X / dC_L' - dD^X / dC_L') dC_L' for TT, EE, TE;    dG^BB = sum_L' (dG^BB / dC_L') dC_L',

with CAMB's derivatives for fixed unlensed spectra. This leaves out the difference of the changes in G and D from the
unlensed spectra, and the perpendicular gradient spectra. See docs/biases.md for tests."""
import os
import warnings
from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline

from .estimators import _TEB_INDEX
from .hybrid import l_nodes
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


def _gradient_dkk(spec, dgrad, clkk):
    """(bands, len(clkk)): the derivative of the bands in C^kappakappa_L through the lensed gradient spectra for fixed lensed
    ones (BB: through all of it), from those in l(l+1) C_l / 2pi of the gradient spectra, {"TT": (bands, lmax + 1), ...}.
    It is smooth in L, and joined by a spline."""
    kn = l_nodes(2, len(clkk) - 1, ratio=1.12, step=25)
    kn = kn[clkk[kn] > 0]
    w = np.zeros((len(kn), len(clkk)))
    w[np.arange(len(kn)), kn] = 1 / clkk[kn]
    l = np.arange(next(iter(dgrad.values())).shape[1])
    d = lensing_changes(spec, len(l) - 1, w)
    f = (l * (l + 1) / (2 * np.pi))[:, None]
    v = sum(a @ (f * (d["grad_" + k] - (d["len_" + k] if k != "BB" else 0))) for k, a in dgrad.items())
    out = np.zeros((len(v), len(clkk)))
    out[:, 2:] = CubicSpline(np.log(kn), v, axis=1)(np.log(np.arange(2, len(clkk))))
    return out


class LikelihoodData:
    """Made by Reconstruction.likelihood_data and CrossReconstruction.likelihood_data.  Spectra are of kappa; arrays
    over L or l start from 0.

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
        cross = isinstance(rec, CrossReconstruction)
        recs = (rec.a, rec.b) if cross else (rec,)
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
        self.fsky, self.spec = fsky, rec.spec
        m = rec._m if cross else rec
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
        N1, dN1 = rec.N1(matrix=True, flat=flat)
        self.N1 = np.real(N1)
        self.bias = self.N1.copy()
        if bias is not None:
            self.bias = self.bias + bias

        # Gaussian variance of the spectrum at each L
        if cross and (rec.a is not rec.b or rec.separate_maps):
            auto = [self.clkk + np.real(r.N0()[:n] + r.N1(flat=flat, Lmax=rec.Lmax))
                    for r in (recs[:1] if rec.a is rec.b else recs)]
            var = (auto[0] * auto[-1] + (self.clkk + self.N0 + self.bias) ** 2)
        else:
            var = 2 * (self.clkk + self.N0 + self.bias) ** 2
        var = var / ((2 * L + 1) * fsky)
        seen = np.all([np.abs(r._response()[:n]) > 0 for r in recs], axis=0)          # there the estimate is zero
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
        self.clkk_n1 = clkk[:dN1.shape[1]]
        k = np.arange(dN1.shape[1])
        self.dN1_dkk = (self.windows @ dN1.real) * np.divide(4.0, (k * (k + 1.0)) ** 2, out=np.zeros(len(k)), where=k > 0)
        del dN1
        used = _used_spectra(recs)
        dR, dN = _cmb_derivatives(rec, None, used, "kappa", True, flat, None, N1=N1,
                                  windows=self.windows, clkk=self.clkk, dl=dl, step=step)
        self.dgrad_dkk = _gradient_dkk(rec.spec, {s: (dR[s] + dN[s]).real for s in used}, self.clkk_n1)
        self.dkk = self.dN1_dkk + self.dgrad_dkk
        spectra = [s for s in used if s != "BB"]             # (lensed BB is a poor proxy of the gradient spectrum)
        self.dprimary_dcmb = {s: dR[s].real for s in spectra}
        self.dN1_dcmb = {s: dN[s].real for s in spectra}
        self.dcmb = {s: self.dprimary_dcmb[s] + self.dN1_dcmb[s] for s in spectra}
        self._Dl = {s: _Dl(rec.spec, s, rec.lmax + 1) for s in spectra}
        if not spectra:
            self.cov_cmb = self.cov_cmb_same_sky = np.zeros_like(self.cov)
            return
        N = _cmb_noise(recs, rec.lmax)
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

    def theory(self, clkk=None, cmb=None):
        """The mean of bandpowers() for a model with C^kappakappa_L = clkk and the lensed CMB spectra cmb, a dict of raw
        C_l in muK^2 with the keys of self.dcmb (TT, EE, TE or len_TT, ...). Omit either argument to use its
        fiducial value. Give clkk to at least Lmax. Beyond its end the corrections use the fiducial spectrum
        (with a warning if that part of them is more than 0.5% of a band); the length of self.clkk_n1 has it all."""
        if clkk is not None and np.ndim(clkk) != 1:
            raise ValueError("clkk must be a one-dimensional spectrum")
        out = self.bin(self.clkk if clkk is None else clkk)
        if clkk is not None:
            n = min(len(clkk), len(self.clkk_n1))
            fixed = self.dkk[:, n:] @ self.clkk_n1[n:]
            if np.any(np.abs(fixed) > 5e-3 * np.abs(self.bin(self.clkk))):
                warnings.warn(f"clkk ends at L = {n - 1}: the correction from the lenses at L = {n}-{len(self.clkk_n1) - 1}, up to "
                              f"{np.max(np.abs(fixed / self.bin(self.clkk))):.1%} of the bands, is that of the fiducial "
                              "spectrum", RuntimeWarning, stacklevel=2)
            out = out + self.dkk[:, :n] @ (np.asarray(clkk, float)[:n] - self.clkk_n1[:n])
        return out if cmb is None else out + self.cmb_correction(cmb)

    def cmb_correction(self, cmb):
        """Shift of the predicted bands for CMB spectra cmb (as in theory) relative to the fiducial ones."""
        return sum((d @ (_Dl(cmb, k, d.shape[1]) - self._Dl[k]) for k, d in self.dcmb.items()), np.zeros(len(self.L)))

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
