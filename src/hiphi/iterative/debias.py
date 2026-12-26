"""
Power-spectrum debiasing for map-level iterative (MAP) lensing reconstruction on both the curved sky and the flat
periodic box, for isotropic harmonic noise and masked/anisotropic pixel noise.

Two-tier debiasing scheme (keeping normalization and N0/N1 strictly matched):
  1. Analytic iterative model (zero MAP simulations):
     * `map_response`, `map_n0`, `map_wiener`: observed-sky response R_L, Gaussian noise N0_L = N0u_L / R_L^2, and
       Wiener filter W_L = C_L / (C_L + N0_L) using the residual-lensed filter F_res = (C_res + N_obs)^-1 (matching
       `IterativeLensing` on isotropic skies and extending to masked skies via inverse-variance-weighted noise density).
     * `map_rdn0` (with `cal=None`, isotropic skies) and `map_mc_n1`: residual-lensed-filter semi-analytic RD-N0 and
       control-variate MC-N1 matching `map_wiener(it=it)`.
     Accurate to a few percent at moderate noise (>= 5 uK') and on signal-dominated bands, but at deep polarization
     (1 uK' EB) in noise-dominated bands (N0 >~ C^phiphi) internal delensing and unlensed-filter effects cause ~7-12%
     N0 errors and 15-50% high-L W errors, and a scalar fsky fails on masks with strongly varying depth.
  2. Simulation-calibrated debiasing (`calibrate_debias` -> `MAPDebiasCalibration`):
     Uses fiducial simulations of the full MAP estimator (single sims on isotropic skies, paired sims sharing phi_in
     on masked/anisotropic skies) to measure both the signal normalization (`W_cal` or paired `(W_ref,
     R_pow_pair)`) and the total MAP noise bias `N_mc` (= N0^MAP + N1^MAP) of the actual MAP estimator, with a
     Monte Carlo error, a jackknife estimate of the normalization uncertainty, and a full-calibration delete-one
     jackknife band covariance (`cal.calibration_covariance` / `cal.calibration_error`). A realization-dependent
     shift `delta_rdn0`, computed from the delensed fields `res.xbar` / `res.xwf` at no extra Wiener-filter cost
     using the zero-centered quadratic `N0u` kernel and analytic fixed-$W$ delensing feedback `1 / (1 - M_b)`,
     has exact zero mean over the calibration simulations and tracks data-model noise and lensing-amplitude
     mismatches. The calibration is unbiased within errors on tested flat EB (1-5 uK'), curved isotropic EB and
     masked flat/curved EB ensembles; validate new configurations on simulations.
  3. Mean-field noise bias (`mf_noise_bias`, `split_half_mf`):
     * Zero-extra-solve linear estimate using the effective masked/delensed inverse Hessian (fsky_eff * R_eff +
       C_pp^-1)^-1 (an isotropic-Hessian approximation; clearly labelled).
     * Nonlinear split-half MAP solves (`split_half_mf`) giving the MF noise bias 0.25 C[phi_a - phi_b] or the
       MF-noise-free cross-spectrum C[phi_a, phi_b].
"""
from dataclasses import dataclass
import warnings

import numpy as np

from .. import estimators as es
from .. import maps
from .. import spectra as _spectra
from ..flatsky import maps as fm
from ..fullsky.biases import FullSkyBiases
from ..reconstruction import _rdn0u, norm_factor
from .wiener import FIELDS, PerMode, WienerFilter, _apply_D


def _bin_curved(cl, edges):
    """(2L + 1)-weighted band averages of a 1D curved-sky spectrum cl[0..Lmax] in edges[i] <= L < edges[i+1]."""
    cl = np.asarray(cl, float)
    edges = np.asarray(edges, float)
    L = np.arange(len(cl), dtype=float)
    w = 2.0 * L + 1.0
    k = np.digitize(L, edges) - 1
    nb = len(edges) - 1
    ok = (k >= 0) & (k < nb)
    wsum = np.bincount(k[ok], w[ok], nb)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.bincount(k[ok], w[ok] * cl[ok], nb) / wsum


def band_centers(mp, edges):
    """Mean multipole of each band edges[i] <= L < edges[i + 1] (mode-count weighted, curved or flat), as the first
    output of MAPLensing.band_power."""
    return mp.band_power(mp._zero_phi(), edges=edges)[0]


def bin_spectrum(mp, spec1d, edges):
    """Band-average a 1D theoretical spectrum `spec1d` (indexed by L = 0..) into `edges` for `mp`'s geometry."""
    spec1d = np.real(np.asarray(spec1d))
    if edges is None:
        return spec1d[:mp.Lmax + 1]
    edges = np.asarray(edges, float)
    if mp.sky == "full":
        return _bin_curved(spec1d[:mp.Lmax + 1], edges)
    return fm.annular_average(spec1d, mp.op.n, mp.op.box, edges, shift=mp.op.shift)


def map_power(mp, a, b=None, edges=None):
    """Auto- or cross-power spectrum of potential maps `a` (and optional `b`) in the layout of `mp`:
      * curved sky: maps.alm_power(a, b) (length Lmax + 1), or (2L + 1)-weighted band averages when `edges` is given;
      * flat sky: annular band powers (flatsky.maps.annular_power) in `edges` (required), as MAPLensing.band_power."""
    if mp.sky == "full":
        cl = np.real(maps.alm_power(a, b))
        return cl if edges is None else _bin_curved(cl, edges)
    if edges is None:
        raise ValueError("the flat sky needs band edges")
    return fm.annular_power(a, mp.op.box, edges, b=b, shift=mp.op.shift)[1]


def grad_qd_pair(mp, st, xbar1, xwf1, xbar2, xwf2, curl=False):
    """Symmetrized quadratic gradient g^QD(phi; d_1, d_2) = 0.5 * [g^QD(xbar1, xwf2) + g^QD(xbar2, xwf1)] at fixed
    deflection state `st`, masked to active modes.  Returns g_phi (or (g_phi, g_omega) when curl=True)."""
    xb1, xw1 = mp.wf.unstack(xbar1), mp.wf.unstack(xwf1)
    xb2, xw2 = mp.wf.unstack(xbar2), mp.wf.unstack(xwf2)
    g1p, g1c = mp.op.grad_qd(st, xb1, xw2, mp.Lmax)
    g2p, g2c = mp.op.grad_qd(st, xb2, xw1, mp.Lmax)
    gp = 0.5 * np.where(mp.keep, g1p + g2p, 0.0)
    if not curl:
        return gp
    kc = mp.keep_curl if getattr(mp, "keep_curl", None) is not None else mp.keep
    gc = 0.5 * np.where(kc, g1c + g2c, 0.0)
    return gp, gc


def _eff_ninv_and_fsky(noise):
    """Inverse-variance-weighted observed-sky noise spectrum Ninv_eff ((lmax_dat + 1, 3, 3)) and matching effective
    sky fraction fsky_eff = <w>^2 / <w^2>.  Exact for isotropic skies (fsky_eff = 1) and binary masks (fsky_eff =
    fsky, w_eff = w_obs), and eliminates the taper-dilution bias of unweighted mean_Ninv_spec('obs') on smoothly
    apodized masks (satisfying w_eff^2 * fsky_eff = <w^2> and w_eff * fsky_eff = <w> identically)."""
    if noise.is_isotropic:
        return noise.mean_Ninv_spec("obs"), 1.0
    ld = noise.lmax_dat
    Ninv = np.zeros((ld + 1, 3, 3), dtype=np.float64)
    wpix = noise.wpix if hasattr(noise, "wpix") else noise.dx2
    omega_tot = 4.0 * np.pi if hasattr(noise, "wpix") else float(noise.box ** 2)
    fskys = []
    if getattr(noise, "ninv_T", None) is not None:
        w = noise.ninv_T
        s1 = float(np.sum(w))
        s2 = float(np.sum(w * w / wpix))
        if s1 > 0 and s2 > 0:
            Ninv[:, 0, 0] = (s2 / s1) * (noise.beam_T ** 2)
            fskys.append((s1 * s1) / (omega_tot * s2))
    if getattr(noise, "ninv_P", None) is not None:
        qq, _, uu = noise.ninv_P
        w = 0.5 * (qq + uu)
        s1 = float(np.sum(w))
        s2 = float(np.sum(w * w / wpix))
        if s1 > 0 and s2 > 0:
            v = (s2 / s1) * (noise.beam_P ** 2)
            Ninv[:, 1, 1] = v
            Ninv[:, 2, 2] = v
            fskys.append((s1 * s1) / (omega_tot * s2))
    fsky_eff = float(np.mean(fskys)) if fskys else float(noise.fsky)
    return Ninv, fsky_eff


def _depth_cv(noise):
    """Coefficient of variation (std / mean) of the positive pixel inverse-variance density w_p / wpix (0 for
    isotropic or binary masks; > 0 for apodized or anisotropic-depth masks)."""
    if noise.is_isotropic:
        return 0.0
    wpix = noise.wpix if hasattr(noise, "wpix") else noise.dx2
    cvs = []
    if getattr(noise, "ninv_T", None) is not None:
        d = noise.ninv_T / wpix
        pos = d[d > 0]
        if len(pos) > 1 and pos.mean() > 0:
            cvs.append(float(pos.std() / pos.mean()))
    if getattr(noise, "ninv_P", None) is not None:
        qq, _, uu = noise.ninv_P
        d = 0.5 * (qq + uu) / wpix
        pos = d[d > 0]
        if len(pos) > 1 and pos.mean() > 0:
            cvs.append(float(pos.std() / pos.mean()))
    return max(cvs) if cvs else 0.0


def _map_biases(mp, it=None, spec_res=None, perp=True, curl=False, unl_filter=False):
    """FullSkyBiases for the MAP estimator at the observed-sky noise density.

    By default (`unl_filter=False`) builds the effective iterative filter F_eff = (C_res + N_obs)^-1 and gradient
    weights from `it.spec` / `spec_res` (or `mp.spec` when omitted), capturing internal delensing via the residual
    lensed spectra (matching `IterativeLensing` on isotropic skies and extending to masked skies via
    `_eff_ninv_and_fsky`).  With `unl_filter=True` uses the unlensed-covariance filter (C_unl + N_obs)^-1 and
    unlensed weights `mp.C` of a single `MAPLensing` quadratic gradient evaluation."""
    ld, Lmax = mp.lmax, mp.Lmax
    sp = it.spec if (spec_res is None and it is not None) else (mp.spec if spec_res is None else spec_res)
    Ninv_obs, _ = _eff_ninv_and_fsky(mp.noise)
    from .solver import _iso_inv_cov
    # Invert the full observed precision, retaining zero-weight subspaces.
    diag = np.diagonal(Ninv_obs, axis1=1, axis2=2)
    use = diag > 0
    s = np.where(use, 1.0 / np.sqrt(np.where(use, diag, 1.0)), 0.0)
    equilibrated = Ninv_obs * s[:, :, None] * s[:, None, :]
    Nobs = np.linalg.pinv(equilibrated, rcond=1e-12, hermitian=True) * s[:, :, None] * s[:, None, :]
    has_grad = "grad_TT" in sp
    Ctot, Cresp, Cperp = _spectra.matrices(sp, ld, response="grad" if has_grad else "len", perp=True)
    Ctot = Ctot + Nobs
    if not has_grad or not perp:
        Cperp = None

    if unl_filter:
        F_obs = _iso_inv_cov(mp.C, Ninv_obs, mp.fields)
        Cw = mp.C[:ld + 1]
    else:
        C_sig = _spectra.matrices(sp, ld, response="len")[1].copy()
        C_sig[:2] = 0.0
        F_obs = _iso_inv_cov(C_sig, Ninv_obs, mp.fields)
        Cw = Cresp[:ld + 1]
    x = es.lensing(ld, Cw, F_obs, mp.fields, Lmax=Lmax, curl=curl)
    fb = FullSkyBiases(x, x, Ctot, Cresp, Lmax, Cperp=Cperp)
    return x, fb, Ctot, Cresp, Cperp


def map_response(mp, it=None, spec_res=None, perp=True, curl=False, unl_filter=False):
    """Analytic isotropic response R_L (L = 0..Lmax) at the observed-sky noise density.

    With `it` (`IterativeLensing`) or `spec_res` (default `unl_filter=False`), uses the residual-lensed filter
    (C_res + N_obs)^-1 and gradient weights, capturing internal delensing and matching `it.response()` on isotropic
    skies.  With `unl_filter=True`, uses the unlensed-covariance filter (C_unl + N_obs)^-1 of a single `MAPLensing`
    quadratic gradient (as in `delensed_curl`)."""
    _, fb, _, _, _ = _map_biases(mp, it=it, spec_res=spec_res, perp=perp, curl=curl, unl_filter=unl_filter)
    return np.real(np.asarray(fb.response(field="curl" if curl else "lens")))[:mp.Lmax + 1]


def map_n0(mp, it=None, spec_res=None, perp=True, curl=False, norm="kappa", unl_filter=False, edges=None):
    """Analytic isotropic Gaussian noise bias N0_L = N0u_L / R_L^2 (L = 0..Lmax, in full-sky `norm` units) at the
    observed-sky noise density, matching `map_response` and `map_wiener`.  Matches `it.N0(norm=norm)` on isotropic
    skies when `it` is passed."""
    _, fb, _, _, _ = _map_biases(mp, it=it, spec_res=spec_res, perp=perp, curl=curl, unl_filter=unl_filter)
    R = np.real(np.asarray(fb.response(field="curl" if curl else "lens")))[:mp.Lmax + 1]
    N0u = np.real(np.asarray(fb.N0u()))[:mp.Lmax + 1]
    L = np.arange(mp.Lmax + 1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        n0 = np.where(R > 0, N0u * norm_factor(L, norm) / np.where(R > 0, R ** 2, 1.0), 0.0)
    n0 = np.where(np.isfinite(n0), n0, 0.0)
    return bin_spectrum(mp, n0, edges)


def map_wiener(mp, it=None, spec_res=None, perp=True, curl=False, unl_filter=False):
    """Analytic isotropic Wiener filter W_L = C_L / (C_L + N0_L) (L = 0..Lmax) at the observed-sky noise density,
    using the true Gaussian noise N0_L = N0u_L / R_L^2 (accounting for residual lensing B-mode variance).

    With `it` (`IterativeLensing`) or `spec_res` (default `unl_filter=False`), computes the Wiener factor of the
    residual-filter estimator on isotropic skies and extends it to masked skies via `_eff_ninv_and_fsky`.
    `it.W` is the factor used to delens the CMB that enters that estimator.  Accurate to a few percent at moderate
    noise (>= 5 uK') and on signal-dominated bands; for deep polarization (1 uK' EB) in noise-dominated bands
    (N0 >~ C^phiphi) or under anisotropic masks, calibrate with `calibrate_debias`.  With tracers it is the response of
    the combined estimate, on the observed area (outside, that of the tracers alone, rho^2)."""
    n0 = map_n0(mp, it=it, spec_res=spec_res, perp=perp, curl=curl, norm="phi", unl_filter=unl_filter)
    cl = mp.cloo if (curl and mp.cloo is not None) else np.asarray(mp.spec["pp"], float)[:mp.Lmax + 1]
    cl = np.asarray(cl, float)[:mp.Lmax + 1].copy()
    cl[0] = 0.0
    x = np.divide(cl, n0, out=np.zeros(len(cl)), where=n0 > 0)
    if mp.tracers is not None and not curl:
        r2 = mp.tracers.rho2(cl)
        x = x + r2 / (1 - r2)
    W = x / (1 + x)
    return np.where(np.isfinite(W), W, 0.0)


def _no_tracers(mp, what, res=None):
    if mp.tracers is not None or getattr(getattr(res, "solver", None), "tracers", None) is not None:
        raise ValueError(f"{what} is for lenses reconstructed from the CMB alone: the power spectrum of an estimate that includes tracers depends on "
                         "their assumed cross-spectra.  Use a solver without tracers")


def _calibration_scale(mp, edges, band_transfer):
    """Broadcast the fitted amplitude on the same bins used by the spectrum."""
    ell = mp._lidx if mp.sky == "full" else mp.op.t
    if edges is None:
        return band_transfer[ell]
    k = np.searchsorted(edges, ell, side="right") - 1
    valid = (k >= 0) & (k < len(band_transfer))
    return np.where(valid, band_transfer[np.clip(k, 0, len(band_transfer) - 1)], 0.0)


def _ratio_jackknife(num, den, centered=False):
    """Sampling error of a ratio of sample moments, deleting one independent simulation or pair."""
    n = len(num)
    if n < (3 if centered else 2):
        return np.full_like(num[0], np.nan)
    # For centered sums recompute the means after deleting each pair.
    fac = n / (n - 1) if centered else 1.0
    dn = den.sum(axis=0) - fac * den
    with np.errstate(divide="ignore", invalid="ignore"):
        jk = (num.sum(axis=0) - fac * num) / dn
        return np.sqrt((n - 1) * jk.var(axis=0))


def _normalize_g(mp, g, R, norm="phi"):
    out = mp._per_L_divide(g, R)
    if norm != "phi":
        out = out * mp._norm_scale(norm)
    return out


def _draw_cmb_stack(mp, C_mat, rng):
    """Draw a Gaussian CMB realization from TEB matrix `C_mat` (to lmax_unl) and return stacked active fields."""
    if mp.sky == "full":
        raw = maps.gaussian_alm(C_mat, mp.lmax_unl, rng=rng)
    else:
        raw = fm.gaussian_teb(C_mat, mp.op.n, mp.op.box, rng=rng, shift=mp.op.shift, nthreads=mp.nthreads)
        raw = tuple(np.where(mp.op.band_unl, a, 0.0) for a in raw)
    return mp.wf.stack(*raw)


def _draw_lenses(mp, clpp, rng):
    """Draw a Gaussian potential to the end of the 1D spectrum `clpp`, which may be beyond mp.Lmax."""
    Cp = np.zeros((len(clpp), 3, 3))
    Cp[1:, 0, 0] = np.maximum(clpp[1:], 0.0)
    if mp.sky == "full":
        return maps.gaussian_alm(Cp, len(clpp) - 1, rng=rng)[0]
    return fm.gaussian_teb(Cp, mp.op.n, mp.op.box, rng=rng, shift=mp.op.shift, nthreads=mp.nthreads)[0]


def _draw_phi(mp, clpp, rng):
    """Draw a Gaussian potential field in the layout of `mp`'s phi from 1D spectrum `clpp`."""
    clpp = np.asarray(clpp, float)
    Luse = min(mp.Lmax, len(clpp) - 1)
    Cp = np.zeros((Luse + 1, 3, 3))
    Cp[:, 0, 0] = np.maximum(clpp[:Luse + 1], 0.0)
    Cp[0, 0, 0] = 0.0
    if mp.sky == "full":
        p = maps.gaussian_alm(Cp, Luse, rng=rng)[0]
        if Luse < mp.Lmax:
            from .operators import _cut
            p = _cut(p, mp.Lmax)
        return np.where(mp.keep, p, 0.0)
    p = fm.gaussian_teb(Cp, mp.op.n, mp.op.box, rng=rng, shift=mp.op.shift, nthreads=mp.nthreads)[0]
    return np.where(mp.keep, p, 0.0)


def _combine_data(mp, sig, noi):
    if mp.noise.is_isotropic:
        return sig + noi
    return tuple(a + b for a, b in zip(sig, noi))


def _solve_zero_list(wf, d_list, cg_tol, cg_maxiter, cg_method):
    """Solve a list of phi = 0 Wiener-filter problems for `wf`."""
    if wf.noise.is_isotropic:
        return [wf.solve_zero(d) for d in d_list]
    if len(d_list) > 1 and wf.can_batch_zero(cg_method):
        sols = wf.solve_zero_batch(d_list, is_harm_signal=False, tol=cg_tol, maxiter=cg_maxiter,
                                   method=cg_method)
    else:
        sols = [wf.solve(None, d, tol=cg_tol, maxiter=cg_maxiter, method=cg_method) for d in d_list]
    bad = sum(not info["converged"] for _, _, _, info in sols)
    if bad:
        warnings.warn(f"MAP MC-N1: {bad} of {len(sols)} Wiener solves did not converge", RuntimeWarning,
                      stacklevel=2)
    return [(xw, xb) for xw, xb, _, _ in sols]


def _prepare_data_arg(mp, data):
    """Accept either an already-prepared `mp.data(...)` object or a tuple/dict of raw maps."""
    if data is None:
        return None
    if isinstance(data, dict):
        return mp.data(**data)
    if mp.noise.is_isotropic:
        if isinstance(data, np.ndarray) and data.ndim >= 2 and data.shape[0] == len(FIELDS[mp.fields]):
            if mp.sky == "full" and data.ndim == 2:
                return data
            if mp.sky == "flat" and data.ndim == 3 and data.shape[0] == len(FIELDS[mp.fields]):
                return data
        if isinstance(data, (tuple, list)):
            return mp.data(*data)
        return data
    if isinstance(data, (tuple, list)):
        if len(data) == 3 and any(x is None for x in data):
            return mp.data(t=data[0], q=data[1], u=data[2])
        if len(data) == len(FIELDS[mp.fields]) and all(isinstance(x, np.ndarray) and not np.iscomplexobj(x) for x in data):
            if mp.fields == "EB":
                return mp.data(q=data[0], u=data[1])
            if mp.fields == "T":
                return mp.data(t=data[0])
            return mp.data(t=data[0], q=data[1], u=data[2])
        if len(data) == 3:
            return mp.data(t=data[0], q=data[1], u=data[2])
    raise ValueError("data must be (t, e, b) / (t, q, u), a dict of keyword maps, or the output of mp.data(...)")


def _data_kwargs_for_run(mp, data):
    """Convert raw data (tuple/list/dict) into keyword arguments suitable for `mp.run(...)`."""
    if isinstance(data, dict):
        return dict(data)
    if isinstance(data, (tuple, list)):
        if mp.noise.is_isotropic:
            if len(data) != 3:
                raise ValueError("isotropic data must be a 3-tuple (t, e, b) or dict")
            return dict(t=data[0], e=data[1], b=data[2])
        if len(data) == 3:
            return dict(t=data[0], q=data[1], u=data[2])
        if len(data) == len(FIELDS[mp.fields]):
            if mp.fields == "T":
                return dict(t=data[0])
            if mp.fields == "EB":
                return dict(q=data[0], u=data[1])
    raise ValueError("data must be (t, e, b) / (t, q, u) or a dict of keyword maps")


def _res_cov_unl(mp, it=None, cl_res=None):
    """Partially delensed CMB TEB matrix (lmax_unl + 1, 3, 3) for residual-lensed simulations."""
    lu = mp.lmax_unl
    if cl_res is not None:
        if isinstance(cl_res, dict):
            C = _spectra.matrices(cl_res, lu, response="len")[1].copy()
        else:
            C = np.asarray(cl_res, float)[:lu + 1].copy()
    elif it is not None:
        C = _spectra.matrices(it.spec, lu, response="len")[1].copy()
    else:
        C = mp._Clen_dat
        out = np.zeros((lu + 1, 3, 3))
        out[:len(C)] = C
        out[:2] = 0.0
        return out
    C[:2] = 0.0
    return C


def _dat_ell_edges(mp):
    """Smooth multipole bin edges on dat space (0..lmax) wide enough that every bin is populated on flat or curved
    skies (avoiding empty 1-ell bins on flat boxes and single-ell sample variance on curved skies)."""
    ld = mp.lmax
    if mp.sky == "flat":
        dk = 2.0 * np.pi / mp.op.box
        dl = max(1.5 * dk, min(40.0, ld / 8.0))
    else:
        dl = max(5.0, min(30.0, ld / 8.0))
    ed = np.arange(0.0, ld + dl, dl)
    if ed[-1] < ld + 1.0:
        ed = np.append(ed, ld + 1.0)
    return ed


def _measure_dat_spec_1d(mp, fields_tuple, ell_edges=None):
    """Measure smooth 1D power spectra (lmax + 1, 3, 3) of harmonic dat-space maps `fields_tuple = (T, E, B)`
    using populated bins `ell_edges` interpolated to every multipole l = 0..lmax."""
    ld = mp.lmax
    ed = _dat_ell_edges(mp) if ell_edges is None else np.asarray(ell_edges, float)
    ell_all = np.arange(ld + 1, dtype=float)
    out = np.zeros((ld + 1, 3, 3))
    if mp.sky == "full":
        L_arr = np.arange(ld + 1, dtype=float)
        lc = _bin_curved(L_arr, ed)
        for i in FIELDS[mp.fields]:
            p = _bin_curved(np.real(maps.alm_power(fields_tuple[i])), ed)
            ok = np.isfinite(lc) & np.isfinite(p)
            if np.any(ok):
                out[:, i, i] = np.interp(ell_all, lc[ok], p[ok])
        if "T" in mp.fields and "E" in mp.fields:
            p = _bin_curved(np.real(maps.alm_power(fields_tuple[0], fields_tuple[1])), ed)
            ok = np.isfinite(lc) & np.isfinite(p)
            if np.any(ok):
                out[:, 0, 1] = out[:, 1, 0] = np.interp(ell_all, lc[ok], p[ok])
    else:
        for i in FIELDS[mp.fields]:
            lc, p = fm.annular_power(fields_tuple[i], mp.op.box, ed, shift=mp.op.shift)
            ok = np.isfinite(lc) & np.isfinite(p)
            if np.any(ok):
                out[:, i, i] = np.interp(ell_all, lc[ok], p[ok])
        if "T" in mp.fields and "E" in mp.fields:
            lc, p = fm.annular_power(fields_tuple[0], mp.op.box, ed, b=fields_tuple[1], shift=mp.op.shift)
            ok = np.isfinite(lc) & np.isfinite(p)
            if np.any(ok):
                out[:, 0, 1] = out[:, 1, 0] = np.interp(ell_all, lc[ok], p[ok])
    return out


def _smooth_dat_residual(mp, d, edges):
    """Binned covariance residual on the modes that have nonzero precision for each pair."""
    ld = mp.lmax
    idx = list(FIELDS[mp.fields])
    ell = np.arange(ld + 1)
    noise = mp.noise
    signal = PerMode(mp.op, mp._Clen_dat, "dat", mp.fields)
    C = signal.table + noise.N_pm.table
    active = np.diagonal(noise.Ninv_pm.table, axis1=1, axis2=2) > 0
    if mp.sky == "full":
        t = ell
    else:
        t = mp.op.t.ravel()
    k = np.searchsorted(edges, t, side="right") - 1
    nb = len(edges) - 1
    on_bins = (k >= 0) & (k < nb)
    out = np.zeros((ld + 1, 3, 3))
    for a, i in enumerate(idx):
        for b, j in enumerate(idx[a:], a):
            use = on_bins & active[:, a] & active[:, b]
            if not np.any(use) or (a != b and not np.any(C[:, a, b])):      # (a pair absent from the model adds only noise)
                continue
            if mp.sky == "full":
                weights = 2 * t[use] + 1
                observed = maps.alm_power(d[a], d[b])[use]
            else:
                weights = np.ones(np.count_nonzero(use))
                observed = np.real(d[a].ravel()[use] * np.conj(d[b].ravel()[use])) / mp.op.box ** 2
            cnt = np.bincount(k[use], weights, nb)
            populated = cnt > 0
            centers = np.bincount(k[use], weights * t[use], nb)[populated] / cnt[populated]
            power = np.bincount(k[use], weights * (observed - C[use, a, b]), nb)[populated] / cnt[populated]
            active_ell = (noise.Ninv[:, i, i] > 0) & (noise.Ninv[:, j, j] > 0)
            val = np.interp(ell, centers, power)
            out[:, i, j] = out[:, j, i] = np.where(active_ell, val, 0.0)
    return out


def _measure_res_spec_1d(mp, res, ell_edges=None):
    """Measure smooth 1D power spectra (lmax + 1, 3, 3) of the MAP result's delensed fields: `res.xwf` for signal
    fields T and E (avoiding 1/N_P residual-lensing amplification in `xbar_E` at deep polarization while still tracking
    high-ell noise via the ratio to the simulation mean) and `res.xbar` for B (where unlensed B = 0, so `xbar_B` is
    the internally delensed B-mode residual)."""
    xw = mp.wf.unstack(res.xwf)
    xb = mp.wf.unstack(res.xbar)
    ld = mp.lmax
    picked = [None, None, None]
    for i in FIELDS[mp.fields]:
        if i in (0, 1):
            a = xw[i]
            if mp.sky == "full" and mp.lmax_unl > ld:
                from .operators import _cut
                a = _cut(a, ld)
            elif mp.sky == "flat":
                a = np.where(mp.op.band_dat, a, 0.0)
            picked[i] = a
        else:
            picked[i] = xb[i]
    return _measure_dat_spec_1d(mp, tuple(picked), ell_edges=ell_edges)

def _rd_eval_n0_band(mp, Cxb, C_xbar_fid, x_ref, Ctot_ref, Cresp_ref, R_ref, norm, edges):
    """Evaluate the full quadratic N0 bandpower of `C_eff` formed by rescaling `Ctot_ref` by `Cxb / C_xbar_fid`."""
    # A diagonal congruence preserves PSD even for a model with TB or EB.
    scale = np.ones(Ctot_ref.shape[:2])
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in FIELDS[mp.fields]:
            fid = C_xbar_fid[:, i, i]
            ratio = np.divide(Cxb[:, i, i], fid, out=np.ones_like(fid), where=fid > 0)
            scale[:, i] = np.sqrt(np.where(np.isfinite(ratio) & (ratio >= 0), ratio, 1.0))
    C_eff = Ctot_ref * scale[:, :, None] * scale[:, None, :]
    n0u = np.real(FullSkyBiases(x_ref, x_ref, C_eff, Cresp_ref, mp.Lmax).N0u())
    L = np.arange(mp.Lmax + 1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        n0_L = np.where(R_ref > 0, n0u * norm_factor(L, norm) / np.where(R_ref > 0, R_ref ** 2, 1.0), 0.0)
    return bin_spectrum(mp, n0_L, edges)


def _delensing_feedback_gain(mp, x_ref, Ctot_ref, Cresp_ref, R_ref, n0_ref_L, W_ref, norm, edges,
                             it=None, spec_res=None):
    """Analytic fixed-W iterative delensing feedback amplification 1 / (1 - M_b) for `delta_rdn0`.

    At fixed solver prior C_pp and noise N_fid, a fractional MAP noise shift eps = dN / N shifts the residual
    lensing potential by eps * W_L^2 N_{0,L} = eps * W_L (1 - W_L) C_L^pp, adding ~eps * W_bar * (C_res - C_unl)
    to the residual CMB spectra and feeding back into N0 with gain M_b.  Automatically reduces to 1 for T and
    high-noise regimes (W_L << 1), and captures the ~1.03-1.31x feedback amplification in deep polarization."""
    sp = it.spec if (spec_res is None and it is not None) else spec_res
    n0_band = bin_spectrum(mp, n0_ref_L, edges)
    ones = np.ones_like(n0_band, dtype=float)
    if sp is None:
        return ones
    ld, Lmax = mp.lmax, mp.Lmax
    L = np.arange(Lmax + 1, dtype=float)
    clpp = np.asarray(mp.spec["pp"], float)[:Lmax + 1].copy()
    clpp[0] = 0.0
    W = np.asarray(it.W[:Lmax + 1], float) if it is not None else np.asarray(W_ref[:Lmax + 1], float)
    W = np.clip(W, 0.0, 1.0)
    w_def = (2.0 * L + 1.0) * (L * (L + 1.0)) ** 2 * (1.0 - W) * clpp
    w_sum = float(np.sum(w_def))
    if w_sum <= 0.0:
        return ones
    W_bar = float(np.sum(w_def * W) / w_sum)
    if W_bar <= 0.0:
        return ones
    C_res = _spectra.matrices(sp, ld, response="len")[1].copy()
    C_res[:2] = 0.0
    C_unl = mp.C[:ld + 1]
    eps = 0.05
    C_pert = Ctot_ref + eps * W_bar * (C_res - C_unl)
    n0u_p = np.real(_rdn0u(x_ref, x_ref, Ctot_ref, C_pert, Cresp_ref, Lmax))
    with np.errstate(divide="ignore", invalid="ignore"):
        n0_p_L = np.where(R_ref > 0, n0u_p * norm_factor(L, norm) / np.where(R_ref > 0, R_ref ** 2, 1.0), 0.0)
        M_b = np.where(n0_band > 0,
                       bin_spectrum(mp, (n0_p_L - n0_ref_L) / eps, edges) / np.where(n0_band > 0, n0_band, 1.0),
                       0.0)
    M_b = np.clip(np.where(np.isfinite(M_b), M_b, 0.0), 0.0, 0.75)
    return 1.0 / (1.0 - M_b)


@dataclass
class MAPDebiasCalibration:
    """Simulation-calibrated normalization and bias model for MAP lensing power spectra, returned by
    `calibrate_debias` / `MAPLensing.calibrate_debias`.

    Bundles the matched signal normalization and total MAP noise bias so they cannot get out of sync:
      * mode="cross" (default on isotropic skies or unpaired sims): per-L calibrated transfer function `W_cal`
        with sky fraction `fsky`, and total MAP noise bias `N_mc` (= N0^MAP + N1^MAP) of `phi_hat / W_cal`
        (free of phi_in cosmic variance on isotropic skies; on masks single simulations leave some, and if they
        share the data's mean field `N_mc` also contains the mean-field noise bias: then pass
        `mf_bias=False` to `debiased_spectrum`).
      * mode="paired" (default on masked/anisotropic skies when paired sims `phis_hat_b` are provided): per-L
        pre-flattening `W_ref`, the conditional-mean band power response `R_pow_pair` (no scalar `fsky`
        approximation), and `N_mc = 0.5 <C[(phi_a - phi_b)/W_ref]> / R_pow_pair`.
    `N_mc_err` is the Monte Carlo error of `N_mc` at fixed normalization; `norm_err` is the relative (jackknife)
    uncertainty of the band-power normalization (`W_cal^2` or `R_pow_pair`).  For the full coupled calibration
    error budget (including normalization, `N_mc`, `mean_power`, `delta_rdn0`, and cross-band correlations), use
    `cal.calibration_covariance(res)` / `cal.calibration_error(res)`.  The calibration remembers the MAP iteration
    `step` and the analytic model `it` / `spec_res` it was built with, and uses them by default.
    When simulation entries are `MAPResult` instances (carrying `.xbar`), also stores the mean delensed residual
    spectrum `C_xbar_fid` so `cal.rdn0(res)` adds a zero-mean, zero-extra-WF realization-dependent N0 shift
    (full quadratic `N0u` zero-centered on the calibration ensemble, with analytic fixed-W delensing feedback
    `1 / (1 - M_b)`).

    Note: `N_mc` (and `cal.rdn0(res)`) already includes both N0^MAP and N1^MAP — do NOT subtract N1 again."""
    solver: object
    mode: str
    norm: str
    edges: object
    W_ref: np.ndarray
    W_cal: np.ndarray
    W_cross: np.ndarray
    W_obs: np.ndarray
    W_err: np.ndarray
    R_pow_pair: np.ndarray
    R_pow_pair_err: np.ndarray
    fsky: float
    N_mc: np.ndarray
    N_mc_err: np.ndarray
    norm_err: np.ndarray
    n_sims: int
    C_xbar_fid: np.ndarray = None
    step: int = -1
    it: object = None
    spec_res: dict = None
    _ell_edges: np.ndarray = None
    _rd_cache: dict = None
    _band_transfer: np.ndarray = None
    mean_power: np.ndarray = None
    _jk_cache: dict = None
    _mf_free: bool = False      # known to be made from estimates without a Monte Carlo mean field

    def _step(self, step):
        return self.step if step is None else step

    def _result_step(self, res, step):
        if getattr(res, "solver", self.solver) is not self.solver:
            raise ValueError("result was produced by a different solver")
        selected = self._step(step)
        if hasattr(res, "phi"):
            steps = range(len(res.phi))
            if steps[selected] != steps[self.step]:
                raise ValueError("step conflicts with the calibration's MAP iteration")
        elif selected != self.step:
            raise ValueError("step conflicts with the calibration's MAP iteration")
        return selected

    def normalize(self, res, step=None):
        """Divide by the calibrated transfer on each band, or by W_ref in paired mode."""
        mp = self.solver
        selected = self._result_step(res, step)
        arr = res.phi[selected] if hasattr(res, "phi") else np.asarray(res)
        if arr.shape != mp.keep.shape or not np.isfinite(arr).all():
            raise ValueError("expected a finite potential in the calibration's layout")
        if self.mode == "cross" and self._band_transfer is not None:
            arr = mp._per_L_divide(arr, self.W_ref)
            gain = _calibration_scale(mp, self.edges, self._band_transfer)
            arr = np.divide(arr, gain, out=np.zeros_like(arr), where=gain > 0)
        else:
            W_use = self.W_cal if self.mode == "cross" else self.W_ref
            arr = mp._per_L_divide(arr, W_use)
        if self.norm != "phi":
            arr = arr * mp._norm_scale(self.norm)
        return arr

    def raw_power(self, res, res_b=None, step=None):
        """Signal-unit auto- or cross-spectrum before subtracting the biases.
          * mode='cross': C[(phi_hat / W_ref) / band_transfer] / fsky
          * mode='paired': C[phi_hat / W_ref] / R_pow_pair."""
        mp = self.solver
        pa = self.normalize(res, step=step)
        pb = None if res_b is None else self.normalize(res_b, step=step)
        raw = map_power(mp, pa, pb, edges=self.edges)
        if self.mode == "paired":
            R = self.R_pow_pair
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.divide(raw, R, out=np.full_like(raw, np.nan), where=R > 0)
        return raw / self.fsky

    def delta_rdn0(self, res):
        """Zero-mean, zero-extra-WF realization-dependent N0 shift computed from the ratio of the data's delensed
        field spectra (T, E from `res.xwf`; B from `res.xbar`) to the fiducial simulation average `self.C_xbar_fid`,
        mapped through the quadratic residual-filter `N0u` kernel (zero-centered on the calibration ensemble) and
        scaled by `(N_mc / N0_ref) / (1 - M_b)` (incorporating analytic fixed-W delensing feedback).  Returns zeros
        if `.xbar`/`.xwf` or `C_xbar_fid` is unavailable."""
        if (self.C_xbar_fid is None or self._rd_cache is None
                or getattr(res, "xbar", None) is None or getattr(res, "xwf", None) is None):
            return np.zeros_like(self.N_mc)
        if self._result_step(res, None) % len(res.phi) != len(res.phi) - 1:
            raise ValueError("RD-N0 requires Wiener fields at the calibrated step")
        mp = self.solver
        Cxb = _measure_res_spec_1d(mp, res, ell_edges=self._ell_edges)
        rc = self._rd_cache
        n0_b = _rd_eval_n0_band(mp, Cxb, self.C_xbar_fid, rc["x"], rc["Ctot"], rc["Cresp"], rc["R"],
                                self.norm, self.edges)
        return (n0_b - rc["n0_cal_mean"]) * rc["scale_rd"]

    def calibration_covariance(self, res=None, *, rd=True, res_split=None, step=None):
        """Full-calibration delete-one jackknife band covariance matrix `(n_bands, n_bands)` for
        `self.debiased_spectrum(res, rd=rd, res_split=res_split, step=step)`.

        Jointly propagates the Monte Carlo uncertainty of normalization (`W_cal^2` or `R_pow_pair`), `N_mc`,
        common `mean_power` (masked paired mode), and an approximation to the change in `delta_rdn0`.
        The normalization and noise moments are refitted jointly. The RD term uses the stored simulation
        shifts to approximate changes in the nonlinear covariance baseline.  When `res` is omitted, evaluates at the fiducial
        calibration ensemble's mean raw power.  Bands with too few simulations or any non-positive leave-one-out
        normalization are returned as NaN."""
        jk = self._jk_cache
        nb = len(self.N_mc)
        if jk is None:
            return np.full((nb, nb), np.nan)
        n = self.n_sims
        min_n = 3 if (self.mode == "paired" and jk["centered"]) else 2
        if n < min_n:
            return np.full((nb, nb), np.nan)
        mp = self.solver
        if res_split is not None:
            if self.step != -1:
                raise ValueError("split-half solves require a final-step calibration (step=-1)")
            res_a, res_b = res_split
            selected = self._result_step(res if res is not None else res_a, step)
            pa = self.normalize(res_a, step=selected)
            pb = self.normalize(res_b, step=selected)
            if self.mode == "cross":
                raw_ref = map_power(mp, pa, pb, edges=self.edges) * (self._band_transfer ** 2)
            else:
                raw_ref = map_power(mp, pa, pb, edges=self.edges)
            use_mp = False
        elif res is not None:
            selected = self._result_step(res, step)
            pa = self.normalize(res, step=selected)
            if self.mode == "cross":
                raw_ref = map_power(mp, pa, edges=self.edges) * (self._band_transfer ** 2)
            else:
                raw_ref = map_power(mp, pa, edges=self.edges)
            use_mp = self.mean_power is not None
        else:
            raw_ref = jk["ak"].mean(axis=0) if self.mode == "cross" else jk["raw_fid"]
            use_mp = self.mean_power is not None

        with np.errstate(divide="ignore", invalid="ignore"):
            if self.mode == "cross":
                sa, sx, si = jk["ak"].sum(axis=0), jk["xk"].sum(axis=0), jk["ik"].sum(axis=0)
                den_lo = (si - jk["ik"]) * self.fsky
                c_lo = np.where(den_lo > 0, (sx - jk["xk"]) / np.where(den_lo > 0, den_lo, 1.0), np.nan)
                bad = np.any(~(c_lo > 0) | ~np.isfinite(c_lo), axis=0)
                c_safe = np.where(c_lo > 0, c_lo, 1.0)
                if jk["is_iso"]:
                    N_lo = ((sa - jk["ak"]) / (c_safe ** 2) - 2.0 * (sx - jk["xk"]) / c_safe + (si - jk["ik"])) / (n - 1.0)
                else:
                    N_lo = ((sa - jk["ak"]) / (c_safe ** 2 * self.fsky) - (si - jk["ik"])) / (n - 1.0)
                deb0_lo = raw_ref[None, :] / (c_safe ** 2 * self.fsky) - N_lo
                full_ok = np.isfinite(self._band_transfer) & (self._band_transfer > 0)
            else:
                Dk = jk["Dk"]
                D_lo = (Dk.sum(axis=0) - Dk) / (n - 1.0)
                if jk["centered"]:
                    bessel = n / (n - 1.0)
                    num_lo = jk["pair_c"].sum(axis=0) - bessel * jk["pair_c"]
                    den_lo = jk["in_c"].sum(axis=0) - bessel * jk["in_c"]
                    R_lo = np.where(den_lo > 0, num_lo / np.where(den_lo > 0, den_lo, 1.0), np.nan)
                    if use_mp:
                        c_mm_lo = (jk["c_mm"][None, :]
                                   - (jk["c_a_tb"] + jk["c_ta_b"]) / (n - 1.0)
                                   + (jk["pair_c"] / bessel) / ((n - 1.0) ** 2))
                        M_raw_lo = c_mm_lo - num_lo / (n * (n - 2.0))
                    else:
                        M_raw_lo = 0.0
                else:
                    num_lo = jk["pair_c"].sum(axis=0) - jk["pair_c"]
                    den_lo = jk["in_c"].sum(axis=0) - jk["in_c"]
                    R_lo = np.where(den_lo > 0, num_lo / np.where(den_lo > 0, den_lo, 1.0), np.nan)
                    M_raw_lo = 0.0
                bad = np.any(~(R_lo > 0) | ~np.isfinite(R_lo), axis=0)
                R_safe = np.where(R_lo > 0, R_lo, 1.0)
                N_lo = D_lo / R_safe
                deb0_lo = (raw_ref[None, :] - D_lo - M_raw_lo) / R_safe
                full_ok = np.isfinite(self.R_pow_pair) & (self.R_pow_pair > 0)

            if rd and self.C_xbar_fid is not None and self._rd_cache is not None and "drd_sim" in self._rd_cache:
                drd_sim = self._rd_cache["drd_sim"]
                srat = np.where(self.N_mc > 0, N_lo / np.where(self.N_mc > 0, self.N_mc, 1.0), 1.0)
                if res is not None and getattr(res, "xbar", None) is not None and getattr(res, "xwf", None) is not None:
                    drd_all = self.delta_rdn0(res)
                    off_fac = np.where(self.N_mc > 0, 1.0 + drd_all / np.where(self.N_mc > 0, self.N_mc, 1.0), 1.0)
                    deb_lo = deb0_lo - srat * (drd_all[None, :] + off_fac[None, :] * drd_sim / (n - 1.0))
                elif res is None:
                    deb_lo = deb0_lo - srat * (drd_sim / (n - 1.0))
                else:
                    deb_lo = deb0_lo
            else:
                deb_lo = deb0_lo

        diff = deb_lo - deb_lo.mean(axis=0, keepdims=True)
        cov = ((n - 1.0) / n) * (diff.T @ diff)
        if np.any(bad):
            if np.any(bad & full_ok):
                warnings.warn("calibration_covariance: non-positive leave-one-out normalization in bands %s "
                              "(too few or too noisy calibration simulations); returning NaN for those bands"
                              % np.flatnonzero(bad & full_ok), UserWarning, stacklevel=2)
            cov[bad, :] = np.nan
            cov[:, bad] = np.nan
        return cov

    def calibration_error(self, res=None, *, rd=True, res_split=None, step=None):
        """Per-band calibration standard error `sqrt(diag(calibration_covariance(...)))`."""
        cov = self.calibration_covariance(res, rd=rd, res_split=res_split, step=step)
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(cov))

    def rdn0(self, res=None, rd=True):
        """Calibrated MAP total noise bias `(N_bias, err)` (= N0^MAP + N1^MAP, plus the delensed realization-dependent
        shift `delta_rdn0(res)` when `rd=True` and `res` has `.xbar`)."""
        if rd and res is not None:
            return self.N_mc + self.delta_rdn0(res), self.N_mc_err.copy()
        return self.N_mc.copy(), self.N_mc_err.copy()

    def debiased_spectrum(self, res, *, rd=True, mf_bias="auto", res_split=None, step=None):
        """Subtract calibrated biases from a matched MAP result.

        Masked calibrations already account for mean-field power in the matched ensemble. In paired
        mode an additive estimate of the common mean power is also removed from ordinary auto-power.
        A split-half cross uses the two half-ensemble maps and the total noise of the supplied
        calibration. Check that the split and calibration use compatible mean fields and noise.
        The Monte Carlo noise of the mean field is part of N_mc when the calibration simulations used the same mf mode as
        the data; mf_bias="auto" subtracts mf_noise_bias only on isotropic skies when they are known to have had no
        Monte Carlo mean field.  An explicit mf_bias array supplies a further correction to the auto-spectrum."""
        step = self._result_step(res, step)
        if res_split is not None and self.step != -1:
            raise ValueError("split-half solves require a final-step calibration (step=-1)")
        bias, _ = self.rdn0(res, rd=rd)
        if res_split is not None:
            res_a, res_b = res_split
            return self.raw_power(res_a, res_b, step=step) - bias
        spec = self.raw_power(res, step=step) - bias
        if self.mean_power is not None:
            spec = spec - self.mean_power
        if isinstance(mf_bias, str) and mf_bias == "auto":
            if not (self.solver.noise.is_isotropic and self._mf_free):
                # Simulations with the mean field of the data have its Monte Carlo noise in N_mc (for matched pairs in
                # the difference and the separately estimated mean).
                return spec
            mb = mf_noise_bias(self.solver, res, cal=self, step=step)
            if mb is not None:
                spec = spec - mb
        elif mf_bias is not None and mf_bias is not False:
            spec = spec - np.asarray(mf_bias, float)
        return spec


def _check_cal_args(cal, norm=None, edges=None, fsky=None, W=None):
    """Refuse arguments that conflict with a `MAPDebiasCalibration`, which fixes norm, edges, fsky and W."""
    if norm is not None and norm != cal.norm:
        raise ValueError(f"norm={norm!r} conflicts with the calibration (norm={cal.norm!r})")
    if edges is not None and (cal.edges is None or np.shape(edges) != np.shape(cal.edges)
                              or not np.allclose(edges, cal.edges)):
        raise ValueError("edges conflict with the calibration's edges")
    if fsky is not None:
        raise ValueError("fsky is fixed by the calibration; do not pass it with cal=")
    if W is not None:
        raise ValueError("W is fixed by the calibration; do not pass it with cal=")


def empirical_response(mp, phis_hat, phis_in, phis_hat_b=None, W_ref=None, norm="kappa", edges=None, fsky=None,
                       step=-1):
    """Empirical MAP transfer function from simulations:
        W_cross = <C[phi_hat, phi_in]> / <C[phi_in, phi_in]>  (cancels phi_in cosmic variance),
        W_obs   = W_cross / fsky                              (effective observed-sky transfer function),
        R_pow   = W_cross^2 / fsky                            (auto-power normalization for uniform masks),
    all per band (per L on the curved sky without `edges`) and, when `W_ref` is given, relative to `W_ref`.
    A single scalar fsky is wrong on masks with strongly varying depth: there pass paired `phis_hat_b` sharing
    `phis_in` (independent CMB and noise) to measure the exact conditional-mean power response
    `R_pow_pair = <C[phi_hat, phi_hat_b]> / <C[phi_in, phi_in]>` and its standard error `R_pow_pair_err`.
    When `W_ref` (a 1D per-L transfer function such as `IterativeLensing.W` or `mp.map_wiener(it=it)`) is provided,
    `phis_hat` is first divided per multipole by `W_ref` so the measured ratio is nearly flat across wide L bins,
    and `W_cal = interp(cal_obs) * W_ref` is returned (per-L array to Lmax).
    Entries of `phis_hat` / `phis_hat_b` may be MAPResult instances or phi arrays.
    A solver with tracers needs isotropic noise here: outside a mask the estimate is that of the tracers, not zero."""
    if mp.tracers is not None and not mp.noise.is_isotropic:
        raise ValueError("empirical_response with tracers needs isotropic noise: outside a mask the estimate is that of the tracers, so that "
                         "dividing by fsky does not give the response of the observed area")
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    scale = mp._norm_scale(norm) if norm != "phi" else 1.0
    W_ref_arr = None if W_ref is None else np.asarray(getattr(W_ref, "W", W_ref), float)

    def _prep_hat(p):
        arr = p.phi[step] if hasattr(p, "phi") else np.asarray(p)
        if W_ref_arr is not None:
            arr = mp._per_L_divide(arr, W_ref_arr)
        return arr * scale if norm != "phi" else arr

    ph_list = [_prep_hat(p) for p in phis_hat]
    keep = mp.keep if W_ref_arr is None else (
        mp.keep & (mp._per_L_divide(np.ones_like(mp.keep, dtype=float), W_ref_arr) != 0))
    pi_list = [np.where(keep, np.asarray(p), 0.0) * scale for p in phis_in]
    if len(ph_list) != len(pi_list) or len(ph_list) == 0:
        raise ValueError("phis_hat and phis_in must be non-empty sequences of equal length")
    cross = np.asarray([map_power(mp, ph, pi, edges=edges) for ph, pi in zip(ph_list, pi_list)], float)
    auto_in = np.asarray([map_power(mp, pi, edges=edges) for pi in pi_list], float)
    m_c = cross.mean(axis=0)
    m_i = auto_in.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        W_cross = np.where(m_i != 0, m_c / np.where(m_i != 0, m_i, 1.0), 0.0)
    if len(ph_list) > 1:
        resid = cross - W_cross[None] * auto_in
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.where(m_i != 0, resid.std(axis=0, ddof=1) / (np.sqrt(len(ph_list)) * np.where(m_i != 0, m_i, 1.0)), np.nan)
    else:
        err = np.full_like(W_cross, np.nan)
    out = dict(
        W_cross=W_cross,
        W_obs=W_cross / fsky_use,
        R_pow=W_cross ** 2 / fsky_use,
        err=err,
        err_obs=err / fsky_use,
        fsky=fsky_use,
    )
    if W_ref_arr is not None:
        out["cal"] = W_cross / fsky_use
        out["cal_err"] = err / fsky_use
        if edges is not None:
            ell_b = band_centers(mp, edges)
            ok = np.isfinite(ell_b) & np.isfinite(out["cal"]) & (out["cal"] > 0)
            L_all = np.arange(mp.Lmax + 1, dtype=float)
            cal_L = np.interp(L_all, ell_b[ok], out["cal"][ok]) if np.any(ok) else np.ones_like(L_all)
        else:
            cal_L = np.where(np.isfinite(out["cal"]) & (out["cal"] > 0), out["cal"], 1.0)[:mp.Lmax + 1]
        W_pad = np.zeros(mp.Lmax + 1)
        W_pad[:min(len(W_ref_arr), mp.Lmax + 1)] = W_ref_arr[:mp.Lmax + 1]
        out["W_cal"] = np.where(np.isfinite(W_pad * cal_L), W_pad * cal_L, 0.0)
    if phis_hat_b is not None:
        pb_list = [_prep_hat(p) for p in phis_hat_b]
        if len(pb_list) != len(ph_list):
            raise ValueError("phis_hat_b must have the same length as phis_hat")
        n_p = len(ph_list)
        mean_power = None
        # On masked skies with n >= 2, mean-centering removes any shared constant MF error with Bessel factor N/(N-1)
        if not mp.noise.is_isotropic and n_p >= 2:
            ma = np.mean(ph_list, axis=0)
            mb = np.mean(pb_list, axis=0)
            mi = np.mean(pi_list, axis=0)
            bessel = n_p / (n_p - 1.0)
            pair_c = np.asarray([map_power(mp, pa - ma, pb - mb, edges=edges) * bessel
                                 for pa, pb in zip(ph_list, pb_list)], float)
            in_c = np.asarray([map_power(mp, pi - mi, edges=edges) * bessel for pi in pi_list], float)
            c_mm = np.asarray(map_power(mp, ma, mb, edges=edges), float)
            mean_power = c_mm - pair_c.mean(axis=0) / n_p
            out["_c_mm"] = c_mm
            out["_c_a_tb"] = np.asarray([map_power(mp, ma, pb - mb, edges=edges) for pb in pb_list], float)
            out["_c_ta_b"] = np.asarray([map_power(mp, pa - ma, mb, edges=edges) for pa in ph_list], float)
        else:
            pair_c = np.asarray([map_power(mp, pa, pb, edges=edges) for pa, pb in zip(ph_list, pb_list)], float)
            in_c = auto_in
        out["_raw_fid"] = np.mean([0.5 * (np.asarray(map_power(mp, pa, edges=edges), float)
                                          + np.asarray(map_power(mp, pb, edges=edges), float))
                                   for pa, pb in zip(ph_list, pb_list)], axis=0)
        m_ic = in_c.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            R_pair = np.where(m_ic != 0, pair_c.mean(axis=0) / np.where(m_ic != 0, m_ic, 1.0), 0.0)
        R_pair_err = _ratio_jackknife(pair_c, in_c, centered=not mp.noise.is_isotropic)
        out["R_pow_pair"] = R_pair
        out["R_pow_pair_err"] = R_pair_err
        out["_pair_c"], out["_in_c"] = pair_c, in_c
        out["_mean_power"] = mean_power
    return out


def calibrate_debias(mp, phis_hat, phis_in, phis_hat_b=None, *, it=None, spec_res=None, W_ref=None, norm="kappa",
                     edges=None, fsky=None, mode="auto", step=-1):
    """Build a consistent `MAPDebiasCalibration` from fiducial simulations of the full MAP estimator.

    The simulations must have all the power of the real sky: `mp.simulate` stops the lenses at `mp.Lmax` and the
    unlensed CMB at `mp.lmax_unl` by default, which leaves the lensed B power, and so N0, too low (N0 by about 6% for EB
    at 3 muK-arcmin with lmax = Lmax = 1000).  Use `mp.simulate(rng, lmax_sim=..., Lmax_sim=...)` with e.g. lmax + 1500
    and 2 lmax, and the same mean-field mode as for the data.

    Parameters
    ----------
    phis_hat : sequence of MAPResult or phi arrays
        MAP reconstructions of fiducial lensed simulations with input potentials `phis_in`.
    phis_in : sequence of phi arrays
        Input lensing potentials matching `phis_hat`.
    phis_hat_b : sequence of MAPResult or phi arrays, optional
        Paired MAP reconstructions sharing the same `phis_in` with independent unlensed CMB and noise.  Required
        for exact normalization on masks with varying depth (`mode="paired"`).
    it : IterativeLensing, optional
        Analytic iterative model supplying default smooth pre-flattening `W_ref = map_wiener(it=it)` and the
        residual-lensed kernel for `delta_rdn0`.
    spec_res : dict, optional
        Residual-lensed spectra dict (used if `it` is omitted).
    W_ref : 1D array, optional
        Per-L reference transfer function for pre-flattening across wide L bins (default `map_wiener(it=it)`).
    norm : {"kappa", "phi", "deflection"}
        Output spectrum normalization (default "kappa", which flattens C_L^kk across wide bins).
    edges : array_like, optional
        Bandpower edges (required on the flat sky).
    fsky : float, optional
        Effective sky fraction for `mode="cross"` (default `<w>^2 / <w^2>` from `_eff_ninv_and_fsky`).
    mode : {"auto", "cross", "paired"}
        "auto" selects "paired" when `phis_hat_b` is provided on a pixel-noise (masked) solver, and "cross"
        otherwise (avoiding N0^2 variance in `R_pow_pair` on isotropic skies where `W_cal` is exact).
    """
    _no_tracers(mp, "calibrate_debias")
    if mode not in ("auto", "cross", "paired"):
        raise ValueError("mode must be 'auto', 'cross' or 'paired'")
    if mode == "paired" and phis_hat_b is None:
        raise ValueError("mode='paired' requires paired simulations `phis_hat_b` sharing `phis_in`")
    if mode == "auto":
        mode_use = "paired" if (phis_hat_b is not None and not mp.noise.is_isotropic) else "cross"
    else:
        mode_use = mode

    if mode_use == "paired" and not mp.noise.is_isotropic and len(phis_hat) < 2:
        raise ValueError("masked paired calibration needs at least two independent lens realizations")
    if mode_use == "cross" and not mp.noise.is_isotropic and _depth_cv(mp.noise) > 0.2:
        warnings.warn("calibrate_debias: mask/pixel noise has spatially varying depth (CV > 0.2), where a scalar "
                      "fsky is inaccurate; pass paired simulations `phis_hat_b` for exact `R_pow_pair` debiasing",
                      UserWarning, stacklevel=2)

    if edges is None:
        if mp.sky == "flat":
            raise ValueError("calibrate_debias on the flat sky requires bandpower `edges`")
    else:
        edges = np.asarray(edges, float)
        if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges))
                or np.any(np.diff(edges) <= 0)):
            raise ValueError("edges must be a strictly increasing 1D array with at least two entries")
    if len(phis_hat) == 0 or len(phis_hat) != len(phis_in):
        raise ValueError("phis_hat and phis_in must be non-empty sequences of equal length")
    if phis_hat_b is not None and len(phis_hat_b) != len(phis_hat):
        raise ValueError("phis_hat_b must have the same length as phis_hat")
    if fsky is not None and mp.noise.is_isotropic and float(fsky) != 1.0:
        raise ValueError("fsky applies to masked (pixel-noise) solvers only; isotropic skies have fsky = 1")
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    if not np.isfinite(fsky_use) or not 0 < fsky_use <= 1 + 1e-12:
        raise ValueError("fsky must lie in (0, 1]")
    if W_ref is None:
        W_ref_arr = map_wiener(mp, it=it, spec_res=spec_res)
    else:
        W_ref_arr = np.asarray(getattr(W_ref, "W", W_ref), float)
        if W_ref_arr.ndim != 1 or len(W_ref_arr) < mp.Lmax + 1:
            raise ValueError(f"W_ref must be a per-L array covering L = 0..{mp.Lmax}")

    if not np.all(np.isfinite(W_ref_arr)) or np.any(W_ref_arr < 0):
        raise ValueError("W_ref must be finite and non-negative")
    for r in list(phis_hat) + ([] if phis_hat_b is None else list(phis_hat_b)) + list(phis_in):
        if getattr(r, "solver", mp) is not mp:
            raise ValueError("all calibration results must use the calibration solver")
        field = np.asarray(r.phi[step] if hasattr(r, "phi") else r)
        if field.shape != mp.keep.shape or not np.isfinite(field).all():
            raise ValueError("expected finite potentials in the calibration solver's layout")
    active_reference = mp._per_L_divide(np.ones_like(mp.keep, dtype=float), W_ref_arr) != 0
    if edges is not None:
        ell = mp._lidx if mp.sky == "full" else mp.op.t
        in_band = (edges[0] <= ell) & (ell < edges[-1])
    else:
        in_band = True
    missing = mp.keep & in_band & ~active_reference
    if np.any(missing):
        warnings.warn("W_ref vanishes on active modes. Those modes are excluded from the calibration.",
                      UserWarning, stacklevel=2)

    # Measure empirical response; on isotropic paired sims use ALL 2*N maps for W_cal (halving variance of W_cal!)
    if phis_hat_b is not None and mode_use == "cross":
        emp_all = empirical_response(mp, list(phis_hat) + list(phis_hat_b), list(phis_in) + list(phis_in),
                                     W_ref=W_ref_arr, norm=norm, edges=edges, fsky=fsky_use, step=step)
        emp_pair = empirical_response(mp, phis_hat, phis_in, phis_hat_b=phis_hat_b,
                                      W_ref=W_ref_arr, norm=norm, edges=edges, fsky=fsky_use, step=step)
        W_cal, cal_band = emp_all["W_cal"], emp_all["cal"]
        W_cross, W_obs, W_err = emp_all["W_cross"], emp_all["W_obs"], emp_all["err"]
        R_pair, R_pair_err = emp_pair["R_pow_pair"], emp_pair["R_pow_pair_err"]
    else:
        emp = empirical_response(mp, phis_hat, phis_in, phis_hat_b=phis_hat_b,
                                 W_ref=W_ref_arr, norm=norm, edges=edges, fsky=fsky_use, step=step)
        W_cal, cal_band = emp["W_cal"], emp["cal"]
        W_cross, W_obs, W_err = emp["W_cross"], emp["W_obs"], emp["err"]
        R_pair = emp.get("R_pow_pair")
        R_pair_err = emp.get("R_pow_pair_err")

    scale = mp._norm_scale(norm) if norm != "phi" else 1.0
    n_sims = len(phis_hat)

    valid_transfer = np.isfinite(cal_band) & (cal_band > 0)
    # Retain a finite fallback map on poor bands. Check the calibration warning before using those powers.
    band_transfer = np.where(valid_transfer, cal_band, 1.0)
    if edges is not None and np.any(valid_transfer):
        centers = band_centers(mp, edges)
        good = valid_transfer & np.isfinite(centers)
        if np.any(good):
            band_transfer = np.where(valid_transfer, cal_band,
                                     np.interp(centers, centers[good], cal_band[good]))
            band_transfer = np.where(np.isfinite(band_transfer), band_transfer, 1.0)
    gain = _calibration_scale(mp, edges, band_transfer) if mode_use == "cross" else None

    def _norm_map(p, normalize_band=False):
        arr = p.phi[step] if hasattr(p, "phi") else np.asarray(p)
        arr = mp._per_L_divide(arr, W_ref_arr)
        if normalize_band:
            arr = np.divide(arr, gain, out=np.zeros_like(arr), where=gain > 0)
        return arr * scale if norm != "phi" else arr

    def _pin(p):
        return np.where(mp.keep & active_reference, np.asarray(p), 0.0) * scale

    def _pw(a, b=None):
        return np.asarray(map_power(mp, a, b, edges=edges), float)

    # Total MAP noise bias N_mc (= N0^MAP + N1^MAP) from per-simulation estimates E (error N_mc_err at fixed
    # normalization), and the relative uncertainty `norm_err` of the band-power normalization (W_cal^2 or
    # R_pow_pair) from a delete-one jackknife. An error in the normalization rescales the raw power and N_mc
    # together, so it mostly cancels in their difference: it enters the debiased spectrum as norm_err * C_L.
    mean_power = None
    if mode_use == "paired":
        D = np.asarray([0.5 * _pw(_norm_map(pa) - _norm_map(pb))
                        for pa, pb in zip(phis_hat, phis_hat_b)])
        with np.errstate(divide="ignore", invalid="ignore"):
            E = np.divide(D, R_pair, out=np.full_like(D, np.nan), where=R_pair > 0)
        if emp["_mean_power"] is not None:
            mean_power = np.divide(emp["_mean_power"], R_pair, out=np.full_like(R_pair, np.nan), where=R_pair > 0)
        num, den, power = emp["_pair_c"], emp["_in_c"], 1
        centered_pair = not mp.noise.is_isotropic
        jk_cache = dict(Dk=D, pair_c=emp["_pair_c"], in_c=emp["_in_c"], centered=centered_pair,
                        raw_fid=emp["_raw_fid"])
        if centered_pair and "_c_mm" in emp:
            jk_cache["c_mm"] = emp["_c_mm"]
            jk_cache["c_a_tb"] = emp["_c_a_tb"]
            jk_cache["c_ta_b"] = emp["_c_ta_b"]
    else:
        pins = [_pin(pi) for pi in phis_in]
        bt2 = band_transfer ** 2
        if phis_hat_b is not None:
            # Paired sims on an isotropic sky: 0.5 C[(phi_a - phi_b) / W_cal] / fsky
            na = [_norm_map(pa, True) for pa in phis_hat]
            nb_ = [_norm_map(pb, True) for pb in phis_hat_b]
            num = np.asarray([_pw(a, q) + _pw(b, q) for a, b, q in zip(na, nb_, pins)])
            den = np.asarray([2 * _pw(q) for q in pins])
            ak = np.asarray([0.5 * (_pw(a) + _pw(b)) for a, b in zip(na, nb_)]) * bt2[None, :]
            xk = 0.5 * num * band_transfer[None, :]
            ik = 0.5 * den
            if mp.noise.is_isotropic:
                # Include residual signal power from transfer variation within a band.
                E = np.asarray([0.5 * (_pw(a - q) + _pw(b - q)) for a, b, q in zip(na, nb_, pins)])
            else:
                E = np.asarray([0.5 * (_pw(a) + _pw(b)) / fsky_use - 0.5 * q
                                for a, b, q in zip(na, nb_, den)])
            err_cross = _ratio_jackknife(num, den)
            W_err = err_cross * band_transfer
        else:
            na = [_norm_map(pa, True) for pa in phis_hat]
            num = np.asarray([_pw(a, q) for a, q in zip(na, pins)])
            den = np.asarray([_pw(q) for q in pins])
            ak = np.asarray([_pw(a) for a in na]) * bt2[None, :]
            xk = num * band_transfer[None, :]
            ik = den
            if mp.noise.is_isotropic:
                # Single sims on an isotropic sky: C[phi_hat / W_cal - phi_in], free of phi_in cosmic variance
                E = np.asarray([_pw(a - q) for a, q in zip(na, pins)])
            else:
                # Single sims on a uniform mask: C[phi_hat / W_cal] / fsky - C[phi_in]
                E = np.asarray([_pw(a) / fsky_use - P for a, P in zip(na, den)])
        power = 2
        jk_cache = dict(ak=ak, xk=xk, ik=ik, is_iso=mp.noise.is_isotropic, centered=False)
    N_mc = E.mean(axis=0)
    if n_sims > 1:
        N_mc_err = E.std(axis=0, ddof=1) / np.sqrt(n_sims)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_all = num.sum(axis=0) / den.sum(axis=0)
            centered = mode_use == "paired" and not mp.noise.is_isotropic
            norm_err = power * _ratio_jackknife(num, den, centered=centered) / np.abs(r_all)
    else:
        N_mc_err = np.full_like(N_mc, np.nan)
        norm_err = np.full_like(N_mc, np.nan)

    if mode_use == "paired":
        if np.any(R_pair <= 0):
            warnings.warn("calibrate_debias: non-positive R_pow_pair in bands %s (too few or too noisy paired "
                          "simulations); those bands are not debiased reliably" % np.flatnonzero(R_pair <= 0),
                          UserWarning, stacklevel=2)
    elif np.any(~(cal_band > 0)):
        warnings.warn("calibrate_debias: non-positive measured transfer function in bands %s (interpolated from "
                      "neighbouring bands); add simulations" % np.flatnonzero(~(cal_band > 0)),
                      UserWarning, stacklevel=2)

    # Collect delensed field reference spectrum C_xbar_fid from MAPResult instances (when final step)
    all_sims = list(phis_hat) if phis_hat_b is None else (list(phis_hat) + list(phis_hat_b))
    ell_edges = _dat_ell_edges(mp)
    xbar_specs = []
    for r in all_sims:
        if (hasattr(r, "xbar") and r.xbar is not None and hasattr(r, "xwf") and r.xwf is not None
                and (not hasattr(r, "phi") or step in (-1, len(r.phi) - 1))):
            xbar_specs.append(_measure_res_spec_1d(mp, r, ell_edges=ell_edges))
    C_xbar_fid = np.mean(xbar_specs, axis=0) if xbar_specs else None
    if xbar_specs and len(xbar_specs) != len(all_sims):
        C_xbar_fid = None
    if C_xbar_fid is None and any(getattr(r, "xbar", None) is not None for r in all_sims):
        warnings.warn("calibrate_debias: the delensed fields are stored for the final step only, so the "
                      "realization-dependent shift delta_rdn0 is unavailable for step=%d" % step,
                      UserWarning, stacklevel=2)

    rd_cache = None
    if C_xbar_fid is not None:
        x_ref, fb_ref, Ctot_ref, Cresp_ref, _ = _map_biases(mp, it=it, spec_res=spec_res)
        R_ref = np.real(np.asarray(fb_ref.response(field="lens")))[:mp.Lmax + 1]
        N0u_ref = np.real(np.asarray(fb_ref.N0u()))[:mp.Lmax + 1]
        L = np.arange(mp.Lmax + 1, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            n0_L = np.where(R_ref > 0, N0u_ref * norm_factor(L, norm) / np.where(R_ref > 0, R_ref ** 2, 1.0), 0.0)
        n0_band = bin_spectrum(mp, n0_L, edges)
        fb_gain = _delensing_feedback_gain(mp, x_ref, Ctot_ref, Cresp_ref, R_ref, n0_L, W_ref_arr, norm, edges,
                                           it=it, spec_res=spec_res)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale_rd = np.where((n0_band > 0) & (N_mc > 0), N_mc / np.where(n0_band > 0, n0_band, 1.0), 0.0) * fb_gain
        scale_rd = np.where(np.isfinite(scale_rd), scale_rd, 0.0)
        n0_cal_all = np.asarray([
            _rd_eval_n0_band(mp, c_sp, C_xbar_fid, x_ref, Ctot_ref, Cresp_ref, R_ref, norm, edges)
            for c_sp in xbar_specs
        ], float)
        n0_cal_mean = n0_cal_all.mean(axis=0)
        if phis_hat_b is not None:
            n0_cal_per_sim = 0.5 * (n0_cal_all[:n_sims] + n0_cal_all[n_sims:])
        else:
            n0_cal_per_sim = n0_cal_all
        drd_sim = (n0_cal_per_sim - n0_cal_mean[None, :]) * scale_rd[None, :]
        rd_cache = dict(Ctot=Ctot_ref, Cresp=Cresp_ref, x=x_ref, R=R_ref, n0_L=n0_L,
                        n0_cal_mean=n0_cal_mean, feedback_gain=fb_gain, scale_rd=scale_rd, drd_sim=drd_sim)

    return MAPDebiasCalibration(
        solver=mp,
        mode=mode_use,
        norm=norm,
        edges=None if edges is None else np.asarray(edges, float),
        W_ref=W_ref_arr,
        W_cal=W_cal,
        W_cross=W_cross,
        W_obs=W_obs,
        W_err=W_err,
        R_pow_pair=R_pair,
        R_pow_pair_err=R_pair_err,
        fsky=fsky_use,
        N_mc=N_mc,
        N_mc_err=N_mc_err,
        norm_err=norm_err,
        n_sims=n_sims,
        C_xbar_fid=C_xbar_fid,
        step=step,
        it=it,
        spec_res=spec_res,
        _ell_edges=ell_edges,
        _rd_cache=rd_cache,
        _band_transfer=band_transfer if mode_use == "cross" else None,
        mean_power=mean_power,
        _jk_cache=jk_cache,
        _mf_free=(mp.mf != "mc" and all(hasattr(r, "phi") and getattr(r, "mf0", None) is None
                                       and getattr(r, "mf0_split", None) is None for r in all_sims)),
    )


# ---------------------------------------------------------------------------
# Realization-dependent N0 and MC-N1
# ---------------------------------------------------------------------------

def map_rdn0(mp, res=None, data=None, *, cal=None, rd=True, it=None, spec_res=None, norm=None, edges=None):
    """Realization-dependent MAP noise bias `(rdn0, err)` in full-sky `norm` units.

    Two consistent modes:
      1. **Simulation-calibrated (`cal` from `calibrate_debias` provided — recommended):**
         Delegates to `cal.rdn0(res, rd=rd)`, returning the calibrated MAP total noise bias
         `N_mc + delta_rdn0(res.xbar)` (including both N0^MAP and N1^MAP) and its MC standard error.  Works on flat
         and curved skies, isotropic and masked/anisotropic skies, at zero extra Wiener-filter cost.
      2. **Analytic iterative semi-analytic RD-N0 (`cal=None`, isotropic skies only; requires `it` or `spec_res`):**
         Computes the semi-analytic RD-N0 of the residual-lensed-filter estimator matching `map_wiener(it=it)` (=
         `it.W`) from the measured data power spectrum (binned on populated multipole shells on flat and curved
         skies). Adds the difference from the equally smoothed fiducial model to the residual covariance.
         Does not include N1 (add `it.N1(norm=norm)`, in the same bands: `bin_spectrum`).
         Accurate to ~1-7% at >= 5 uK'; at 1 uK' EB it overestimates MAP noise by ~7-12% in N0 >~ C^phiphi bands
         (use `calibrate_debias` for precision)."""
    _no_tracers(mp, "rdn0", res)
    if cal is not None:
        _check_cal_args(cal, norm=norm, edges=edges)
        if mp is not cal.solver or it is not None or spec_res is not None or data is not None:
            raise ValueError("cal= fixes the solver and model and uses the result's Wiener fields")
        if res is not None:
            cal._result_step(res, None)
        return cal.rdn0(res, rd=rd)
    norm = "kappa" if norm is None else norm
    if not mp.noise.is_isotropic:
        raise ValueError("map_rdn0 without `cal=` (semi-analytic mode) requires isotropic noise; on masked skies "
                         "calibrate with `mp.calibrate_debias(...)` and pass `cal=`")
    if it is None and spec_res is None:
        raise ValueError("map_rdn0 requires `cal=` (from calibrate_debias) or `it=` / `spec_res=` (for the "
                         "isotropic residual-lensed semi-analytic RD-N0)")
    if data is None and res is not None and rd:
        raise ValueError("the semi-analytic RD-N0 needs the data: pass data=, or rd=False for the analytic N0")
    if data is None or not rd:
        n0 = map_n0(mp, it=it, spec_res=spec_res, norm=norm, edges=edges)
        return n0, np.zeros_like(n0)
    d_prep = _prepare_data_arg(mp, data)
    x_res, fb_res, Ctot_res, Cresp_res, _ = _map_biases(mp, it=it, spec_res=spec_res)
    R_use = np.real(np.asarray(fb_res.response(field="lens")))[:mp.Lmax + 1]
    ell_edges = _dat_ell_edges(mp)
    if ell_edges[0] == 0:
        ell_edges[0] = -0.5
    C_del_hat = Ctot_res + _smooth_dat_residual(mp, d_prep, ell_edges)
    n0u = np.real(_rdn0u(x_res, x_res, Ctot_res, C_del_hat, Cresp_res, mp.Lmax))
    L = np.arange(mp.Lmax + 1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        n0 = np.where(R_use > 0, n0u * norm_factor(L, norm) / np.where(R_use > 0, R_use ** 2, 1.0), 0.0)
    out = bin_spectrum(mp, n0, edges)
    return out, np.zeros_like(out)


def map_mc_n1(mp, n_pairs=16, seed=0, it=None, spec_res=None, clpp_res=None, R=None, norm="kappa",
              cg_tol=1e-6, cg_maxiter=200, edges=None, fsky=None):
    """Control-variate Monte Carlo N1 bias for the residual-lensed-filter iterative estimator (Legrand & Carron
    2022), returning `(n1, err)` in `norm` and physical full-sky C_L units (divided by `fsky`, default `<w>^2/<w^2>`).

    Evaluates the phi = 0 Wiener filter using the residual-lensed covariance `C_res` (from `it.spec` / `spec_res`,
    matching `map_response(it=it)` and `IterativeLensing.N1`; without them the N1 of the quadratic estimator), with
    lenses to L = 2 lmax, all those that contribute (as far as the spectrum and, on the flat sky, the grid reach).  Note: when using `calibrate_debias`, `cal.N_mc`
    already includes both N0^MAP and N1^MAP, so do NOT subtract `map_mc_n1` on top of `cal.rdn0()`."""
    n_pairs = int(n_pairs)
    if n_pairs < 1:
        raise ValueError("n_pairs must be >= 1")
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    R_use = map_response(mp, it=it, spec_res=spec_res) if R is None else np.asarray(R, float)
    if clpp_res is not None:
        clpp_r = np.asarray(clpp_res, float)
    elif spec_res is not None and "pp_res" in spec_res:
        clpp_r = np.asarray(spec_res["pp_res"], float)
    elif it is not None:
        clpp_r = np.asarray(it.clpp_res, float)
    elif spec_res is None or spec_res is mp.spec:
        clpp_r = np.asarray(mp.spec["pp"], float)
    else:
        raise ValueError("spec_res has no residual lensing spectrum pp_res: pass clpp_res=")
    if not np.isfinite(fsky_use) or not 0 < fsky_use <= 1 + 1e-12:
        raise ValueError("fsky must lie in (0, 1]")
    Ls = 2 * mp.lmax
    if mp.sky == "flat":
        Ls = min(Ls, int(np.pi * mp.op.n / mp.op.box) - 1)
    clpp_r = clpp_r[:Ls + 1]
    op = mp._sim_op(mp.lmax_unl, len(clpp_r) - 1)

    # Residual-lensed phi = 0 Wiener filter matching map_response(it=it)
    C_res_u = _res_cov_unl(mp, it=it, cl_res=spec_res)
    if mp.noise.is_isotropic:
        wf_res = WienerFilter(mp.op, C_res_u, mp.Ninv, mp.fields, Clen=C_res_u[:mp.lmax + 1], noise=mp.noise)
        n1_method = "data"
    else:
        wf_res = WienerFilter(mp.op, C_res_u, fields=mp.fields, noise=mp.noise, prec=mp.prec,
                              chol_max=mp.chol_max, ring_lmax=mp.ring_lmax)
        n1_method = "whitened" if mp.cg_method == "whitened" else (
            "dual_fcg" if mp.cg_method == "dual_fcg" else "data"
        )

    rng = np.random.default_rng(seed)
    st_eval = mp.op.deflection(mp._zero_phi())

    def _norm(g):
        return _normalize_g(mp, g, R_use, norm=norm)

    d_all = []
    for _ in range(n_pairs):
        sta, stb = (op.deflection(_draw_lenses(mp, clpp_r, rng)) for _ in range(2))
        X1, X2 = _draw_cmb_stack(mp, mp.C, rng), _draw_cmb_stack(mp, mp.C, rng)
        n1, n2 = mp.noise.simulate_noise(rng), mp.noise.simulate_noise(rng)
        d1 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(op, sta, X1, mp.fields, grad_only_P=mp.wf._zero_B)), n1)
        d2 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(op, sta, X2, mp.fields, grad_only_P=mp.wf._zero_B)), n2)
        d2p = _combine_data(mp, mp.noise.signal_to_data(_apply_D(op, stb, X2, mp.fields, grad_only_P=mp.wf._zero_B)), n2)
        d_all.extend((d1, d2, d2p))
    sols = _solve_zero_list(wf_res, d_all, cg_tol, cg_maxiter, n1_method)
    # At zero deflection xwf uses C_len. The reference QE differentiates
    # C_grad times the inverse-filtered field, with zero power outside dat.
    _, _, _, Cgrad, _ = _map_biases(mp, it=it, spec_res=spec_res)
    grad_weight = PerMode(mp.op, Cgrad, "dat", mp.fields)
    sols = [(_apply_D(mp.op, None, grad_weight(xb), mp.fields, adjoint=True), xb)
            for _, xb in sols]
    vals = []
    for k in range(n_pairs):
        xw1, xb1 = sols[3 * k]
        xw2, xb2 = sols[3 * k + 1]
        xw2p, xb2p = sols[3 * k + 2]
        g12 = _norm(grad_qd_pair(mp, st_eval, xb1, xw1, xb2, xw2))
        g12p = _norm(grad_qd_pair(mp, st_eval, xb1, xw1, xb2p, xw2p))
        vals.append(2.0 * (map_power(mp, g12, edges=edges) - map_power(mp, g12p, edges=edges)) / fsky_use)

    arr = np.asarray(vals, float)
    mean = arr.mean(axis=0)
    err = arr.std(axis=0, ddof=1) / np.sqrt(n_pairs) if n_pairs > 1 else np.full_like(mean, np.nan)
    return mean, err


# ---------------------------------------------------------------------------
# Mean-field noise bias (improved zero-cost linear + exact nonlinear split-half)
# ---------------------------------------------------------------------------

def split_half_mf(mp, res, data, n_iter=20, cg_tol=1e-6, grad_tol=1e-4, **run_kw):
    """Run two warm-started MAP solves from `res.phi[-1]` using the disjoint half-ensemble mean fields
    `res.mf0_split = (mf0_a, mf0_b)`, returning `(res_a, res_b)`.

    The cross cancels independent additive mean-field errors. The half difference measures
    the variation of these two nonlinear solves around their average."""
    split = getattr(res, "mf0_split", None)
    if split is None:
        raise ValueError("res.mf0_split is None (mean field must be computed with mf='hybrid' or 'mc0' and mf_sims >= 2)")
    mf_a, mf_b = split
    dkw = _data_kwargs_for_run(mp, data)
    init = (res.phi[-1], res.omega[-1]) if mp.curl else res.phi[-1]
    res_a = mp.run(init=init, n_iter=n_iter, cg_tol=cg_tol, grad_tol=grad_tol, mf0=mf_a, **dkw, **run_kw)
    res_b = mp.run(init=init, n_iter=n_iter, cg_tol=cg_tol, grad_tol=grad_tol, mf0=mf_b, **dkw, **run_kw)
    return res_a, res_b


def _eff_hessian_inv(mp, it=None, spec_res=None, fsky=None):
    """Effective isotropic inverse Hessian (fsky_eff * R_eff + C_pp^-1)^-1 on active modes, incorporating both the
    sky fraction and residual-lensed (delensed) response R_eff."""
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    R_eff = map_response(mp, it=it, spec_res=spec_res)
    if mp.sky == "full":
        R_mode = np.where(mp.keep, R_eff[mp._lidx], 0.0)
    else:
        from ..flatsky.maps import _interp
        R_mode = np.where(mp.keep, _interp(R_eff, mp.op.t, band=True), 0.0)
    return np.where(mp.keep, 1.0 / (fsky_use * R_mode + mp.prior + ~mp.keep), 0.0)


def mf_noise_bias(mp, res, W=None, *, cal=None, it=None, spec_res=None, res_split=None, norm=None, edges=None,
                  fsky=None, step=None):
    """Estimate of the Monte Carlo mean-field noise bias in the auto-spectrum of `res`.

    Two modes:
      * **Nonlinear split estimate (`res_split=(res_a, res_b)` from `split_half_mf`):**
        Computes `0.25 * C[(phi_a - phi_b) / W_norm] / R_pow`. This estimates the noise of the
        averaged half solves when half errors are independent and additive (for an odd number of simulations
        rescaled to the n-simulation solve, below).
      * **Zero-extra-solve linear approximation (`res_split=None`, from `res.mf0_split = (mf0_a, mf0_b)`):**
        Computes `0.25 * C[H_eff^-1 (mf0_a - mf0_b) / W_norm] / R_pow` using the effective masked/delensed diagonal
        inverse Hessian `H_eff^-1 = (fsky_eff * R_eff + C_pp^-1)^-1` (where `R_eff = map_response(it=it)`).  This
        remains an isotropic-Hessian approximation (ignoring off-diagonal mask mode coupling at low L); for exact
        masked MF removal use `res_split=mp.split_half_mf(res, data)` or raise `mf_sims`.
    With `cal=`, the calibration fixes `W`, `norm`, `edges`, `fsky` and the default `it` / `spec_res` / `step`.
    With an odd number of mean-field simulations (`res.mf0_n`) the halves hold 2 (n // 2) of them, and the
    estimate is rescaled to the noise of the n-simulation mean field.
    Returns None when there is neither `res_split` nor `res.mf0_split`."""
    _no_tracers(mp, "mf_noise_bias", res)
    if cal is not None:
        _check_cal_args(cal, norm=norm, edges=edges, fsky=fsky, W=W)
        if it is None and spec_res is None:
            it, spec_res = cal.it, cal.spec_res
        step = cal.step if step is None else step
        norm = cal.norm
        edges = cal.edges
        fsky_use = cal.fsky
        if mp is not cal.solver:
            raise ValueError("cal= fixes the solver")
        cal._result_step(res, step)
        W_use = None
        denom = cal.R_pow_pair if cal.mode == "paired" else cal.fsky
    else:
        norm = "kappa" if norm is None else norm
        step = -1 if step is None else step
        fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
        W_use = None if W is None else np.asarray(getattr(W, "W", W), float)
        denom = fsky_use

    if res_split is not None:
        if cal is not None and cal.step != -1:
            raise ValueError("split-half solves require a final-step calibration (step=-1)")
        res_a, res_b = res_split
        pa = res_a.phi[step] if hasattr(res_a, "phi") else np.asarray(res_a)
        pb = res_b.phi[step] if hasattr(res_b, "phi") else np.asarray(res_b)
        dphi = 0.5 * (pa - pb)
    else:
        split = getattr(res, "mf0_split", None)
        if split is None:
            return None
        mf_a, mf_b = split
        if isinstance(mf_a, tuple):
            mf_a, mf_b = mf_a[0], mf_b[0]
        Heff_inv = _eff_hessian_inv(mp, it=it, spec_res=spec_res, fsky=fsky_use)
        dphi = 0.5 * Heff_inv * (mf_a - mf_b)

    if cal is not None:
        dphi = cal.normalize(dphi)
    else:
        if W_use is not None:
            dphi = mp._per_L_divide(dphi, W_use)
        if norm != "phi":
            dphi = dphi * mp._norm_scale(norm)
    raw = map_power(mp, dphi, edges=edges)
    n_mf = getattr(res, "mf0_n", None)
    if n_mf and int(n_mf) >= 2:
        # The halves hold 2 (n // 2) simulations: rescale their noise to that of the n-simulation mean field
        raw = raw * (2 * (int(n_mf) // 2) / int(n_mf))
    if np.ndim(denom) > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.divide(raw, denom, out=np.full_like(raw, np.nan), where=denom > 0)
    return raw / denom


def debiased_spectrum(mp, res, W=None, rdn0=None, n1=None, mf_bias="auto", *, cal=None, rd=True, res_split=None,
                      it=None, spec_res=None, norm=None, fsky=None, edges=None, step=None):
    """Debiased lensing power spectrum C^hat_L from a MAPResult `res`.

    Recommended usage (consistent normalization, simulated MAP N0 + N1 and delensed RD-N0):
        cal = mp.calibrate_debias(sim_results, phi_in_list, phis_hat_b=sim_results_b, it=it, edges=edges)
        cl_hat = res.debiased_spectrum(cal=cal)   # or cal.debiased_spectrum(res)

    Manual / analytic usage (user supplies matched `W`, `rdn0`, `n1`):
        C^hat_L = C_L[phi_hat / W] / fsky - rdn0 - n1 - mf_bias,
    where `W` is the effective observed-sky Wiener filter (e.g. `it.W` or `mp.map_wiener(it=it)`, or a binned array
    matching `edges`) and `rdn0`, `n1`, `mf_bias` are in the same `norm` and full-sky units.
    `mf_bias="auto"` (default) subtracts `mf_noise_bias` when `res.mf0_split` is available; `None` or `False`
    subtracts nothing. With `cal=`, the calibration fixes `W`, `norm`, `edges`, `fsky`, `it` and `spec_res`."""
    _no_tracers(mp, "debiased_spectrum", res)
    if cal is not None:
        if rdn0 is not None or n1 is not None:
            raise ValueError("pass either `cal=` (which already includes calibrated N0 + N1) or manual `(W, rdn0, n1)`, not both")
        _check_cal_args(cal, norm=norm, edges=edges, fsky=fsky, W=W)
        if it is not None or spec_res is not None:
            raise ValueError("it / spec_res are fixed by the calibration; do not pass them with cal=")
        if mp is not cal.solver:
            raise ValueError("cal= fixes the solver")
        return cal.debiased_spectrum(res, rd=rd, mf_bias=mf_bias, res_split=res_split, step=step)
    norm = "kappa" if norm is None else norm
    step = -1 if step is None else step

    if W is None:
        raise ValueError("pass either `cal=` (from calibrate_debias) or a transfer function `W`")
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    W_arr = np.asarray(getattr(W, "W", W), float)
    band_W = (edges is not None and W_arr.ndim == 1 and len(W_arr) == len(edges) - 1)

    if res_split is not None:
        res_a, res_b = res_split
        if band_W:
            pa = res_a.phi[step] * (mp._norm_scale(norm) if norm != "phi" else 1.0)
            pb = res_b.phi[step] * (mp._norm_scale(norm) if norm != "phi" else 1.0)
            raw = map_power(mp, pa, pb, edges=edges) / fsky_use
            with np.errstate(divide="ignore", invalid="ignore"):
                spec = np.where(W_arr != 0, raw / np.where(W_arr != 0, W_arr ** 2, 1.0), 0.0)
        else:
            pa = res_a.normalized(W_arr, step=step, norm=norm)
            pb = res_b.normalized(W_arr, step=step, norm=norm)
            spec = map_power(mp, pa, pb, edges=edges) / fsky_use
    elif band_W:
        ph = res.phi[step]
        if norm != "phi":
            ph = ph * mp._norm_scale(norm)
        raw = map_power(mp, ph, edges=edges) / fsky_use
        with np.errstate(divide="ignore", invalid="ignore"):
            spec = np.where(W_arr != 0, raw / np.where(W_arr != 0, W_arr ** 2, 1.0), 0.0)
    else:
        ph = res.normalized(W_arr, step=step, norm=norm)
        spec = map_power(mp, ph, edges=edges) / fsky_use

    if rdn0 is not None:
        r0 = rdn0[0] if isinstance(rdn0, tuple) else rdn0
        spec = spec - np.asarray(r0, float)
    if n1 is not None:
        n1_a = n1[0] if isinstance(n1, tuple) else n1
        spec = spec - np.asarray(n1_a, float)
    if res_split is None:
        if isinstance(mf_bias, str) and mf_bias == "auto":
            W_mf = None if band_W else W_arr
            mb = mf_noise_bias(mp, res, W=W_mf, it=it, spec_res=spec_res, norm=norm, edges=edges, fsky=fsky_use, step=step)
            if mb is not None:
                if band_W:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        mb = np.where(W_arr != 0, mb / np.where(W_arr != 0, W_arr ** 2, 1.0), 0.0)
                spec = spec - mb
        elif mf_bias is not None and mf_bias is not False:
            spec = spec - np.asarray(mf_bias, float)
    return spec
