"""
Power-spectrum debiasing for map-level iterative (MAP) lensing reconstruction (Legrand & Carron 2022), on both the
curved sky and the flat periodic box, for isotropic harmonic noise and masked/anisotropic pixel noise.

Provides:
  * map_power / band_centers / bin_spectrum: unified curved-sky and flat-sky power-spectrum helpers;
  * grad_qd_pair: symmetrized quadratic gradient g^QD(phi; d_1, d_2) at a fixed deflection state;
  * map_response: analytic response R_L of the MAP quadratic gradient (matching its unlensed-covariance filter);
  * map_rdn0: MAP realization-dependent N0 (decoupled unbiased RD-N0, fixed-phi MC-N0, naive fixed-phi swap, or
    isotropic semi-analytic RD-N0);
  * map_mc_n1: control-variate Monte Carlo N1 from simulation pairs sharing a residual lensing potential;
  * empirical_response: empirical cross-response W_L and power response from simulation ensembles;
  * mf_noise_bias: zero-extra-solve split-half Monte Carlo mean-field noise bias under masks;
  * debiased_spectrum: normalized, bias-subtracted lensing power spectrum estimate.
"""
import numpy as np

from .. import estimators as es
from .. import maps
from .. import spectra as _spectra
from ..flatsky import maps as fm
from ..fullsky.biases import FullSkyBiases
from ..reconstruction import _rdn0u, norm_factor
from .wiener import FIELDS, _apply_D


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


def _map_biases(mp, it=None, spec_res=None, perp=True, curl=False):
    """FullSkyBiases for the MAP quadratic gradient (filter F_obs = (C_unl + N_eff)^-1, weights C_unl) with the
    residual lensed spectra of `it.spec` / `spec_res` (or `mp.spec`)."""
    ld, Lmax = mp.lmax, mp.Lmax
    sp = it.spec if (spec_res is None and it is not None) else (mp.spec if spec_res is None else spec_res)
    Ninv_obs, _ = _eff_ninv_and_fsky(mp.noise)
    from .solver import _iso_inv_cov
    F_obs = _iso_inv_cov(mp.C, Ninv_obs, mp.fields)
    # Build observed total noise spectrum on active multipoles (zeros elsewhere; F_obs zeros unused multipoles)
    NT = np.zeros(ld + 1)
    NP = np.zeros(ld + 1)
    if "T" in mp.fields:
        nz = Ninv_obs[:, 0, 0] > 0
        NT[nz] = 1.0 / Ninv_obs[nz, 0, 0]
    if "E" in mp.fields:
        nz = Ninv_obs[:, 1, 1] > 0
        NP[nz] = 1.0 / Ninv_obs[nz, 1, 1]
    has_grad = "grad_TT" in sp
    if has_grad and perp and "perp_EB" in sp:
        Ctot, Cresp, Cperp = _spectra.matrices(sp, ld, NT, NP, perp=True)
    elif has_grad:
        Ctot, Cresp = _spectra.matrices(sp, ld, NT, NP, response="grad")
        Cperp = None
    else:
        Ctot, Cresp = _spectra.matrices(sp, ld, NT, NP, response="len")
        Cperp = None
    x = es.lensing(ld, mp.C[:ld + 1], F_obs, mp.fields, Lmax=Lmax, curl=curl)
    fb = FullSkyBiases(x, x, Ctot, Cresp, Lmax, Cperp=Cperp)
    return x, fb, Ctot, Cresp, Cperp


def map_response(mp, it=None, spec_res=None, perp=True, curl=False):
    """Analytic isotropic response R_L (L = 0..Lmax) of the MAP quadratic gradient g^QD at the observed-sky noise
    density (using the MAP filter (C_unl + N_obs)^-1 and unlensed weights C_unl, with the non-perturbative lensed
    gradient response of `it.spec` / `spec_res`, or `mp.spec` if omitted)."""
    _, fb, _, _, _ = _map_biases(mp, it=it, spec_res=spec_res, perp=perp, curl=curl)
    return np.real(np.asarray(fb.response(field="curl" if curl else "lens")))[:mp.Lmax + 1]


def map_wiener(mp, it=None, spec_res=None, perp=True, curl=False):
    """Analytic isotropic Wiener filter W_L^MAP = C_L R_L^MAP / (1 + C_L R_L^MAP) (L = 0..Lmax) of the MAP
    estimate at the observed-sky noise density.  Agrees with `IterativeLensing.W` when residual B modes are much
    smaller than noise (or for T-only), and accounts for the unlensed-covariance B-mode filter 1/N_P of MAPLensing
    when residual lensing B modes are comparable to N_P."""
    R = map_response(mp, it=it, spec_res=spec_res, perp=perp, curl=curl)
    cl = mp.cloo if (curl and mp.cloo is not None) else np.asarray(mp.spec["pp"], float)[:mp.Lmax + 1]
    cl = np.asarray(cl, float)[:mp.Lmax + 1].copy()
    cl[0] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((R > 0) & (cl > 0), cl * R / (1.0 + cl * R), 0.0)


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


def _draw_cmb_dat(mp, C_mat_d, rng):
    """Draw a Gaussian CMB realization on dat space (to lmax) and return stacked active fields."""
    if mp.sky == "full":
        raw = maps.gaussian_alm(C_mat_d, mp.lmax, rng=rng)
    else:
        raw = fm.gaussian_teb(C_mat_d, mp.op.n, mp.op.box, rng=rng, shift=mp.op.shift, nthreads=mp.nthreads)
        raw = tuple(np.where(mp.op.band_dat, a, 0.0) for a in raw)
    return mp.wf.stack(*raw)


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


def _solve_zero_list(mp, d_list, cg_tol, cg_maxiter):
    """Solve a list of phi = 0 Wiener-filter problems using solve_zero (isotropic), solve_zero_batch (curved pixel),
    or sequential solve(None, ...) (flat pixel)."""
    if mp.noise.is_isotropic:
        return [mp.wf.solve_zero(d) for d in d_list]
    if len(d_list) > 1 and mp.wf.can_batch_zero(mp.cg_method):
        sols = mp.wf.solve_zero_batch(d_list, is_harm_signal=False, tol=cg_tol, maxiter=cg_maxiter,
                                      method=mp.cg_method)
        return [(s[0], s[1]) for s in sols]
    out = []
    for d in d_list:
        xw, xb, _, _ = mp.wf.solve(None, d, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
        out.append((xw, xb))
    return out


def _prepare_data_arg(mp, data):
    """Accept either an already-prepared `mp.data(...)` object or a tuple/dict of raw maps."""
    if data is None:
        return None
    if isinstance(data, dict):
        return mp.data(**data)
    if mp.noise.is_isotropic:
        if isinstance(data, np.ndarray) and data.ndim >= 2 and data.shape[0] == len(FIELDS[mp.fields]):
            # Could be already-prepared stacked array (nf, ...) or a 3-array stack for TEB
            if mp.sky == "full" and data.ndim == 2:
                return data
            if mp.sky == "flat" and data.ndim == 3 and data.shape[0] == len(FIELDS[mp.fields]):
                return data
        if isinstance(data, (tuple, list)):
            return mp.data(*data)
        return data
    # Pixel noise: prepared data is a tuple of real pixel maps of length len(FIELDS[fields])
    # (1 for T, 2 for EB (Q, U), 3 for TEB (T, Q, U)). Raw (t, q, u) may have None entries.
    if isinstance(data, (tuple, list)):
        if len(data) == 3 and any(x is None for x in data):
            return mp.data(t=data[0], q=data[1], u=data[2])
        if len(data) == len(FIELDS[mp.fields]) and all(isinstance(x, np.ndarray) and not np.iscomplexobj(x) for x in data):
            # Could be prepared tuple (Q, U) for EB or (T,) for T or (T, Q, U) for TEB
            if mp.fields == "EB":
                return mp.data(q=data[0], u=data[1])
            if mp.fields == "T":
                return mp.data(t=data[0])
            return mp.data(t=data[0], q=data[1], u=data[2])
        if len(data) == 3:
            return mp.data(t=data[0], q=data[1], u=data[2])
    raise ValueError("data must be (t, e, b) / (t, q, u), a dict of keyword maps, or the output of mp.data(...)")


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
        C = mp.C[:lu + 1].copy()
    C[:2] = 0.0
    return C


def map_rdn0(mp, res, data=None, n_pairs=16, seed=0, method=None, it=None, cl_res=None, R=None, norm="phi",
             step=-1, cg_tol=1e-6, cg_maxiter=200, edges=None, fsky=None):
    """Realization-dependent (or MC) Gaussian noise bias N0 for a MAP reconstruction `res` (Legrand & Carron 2022),
    returning `(rdn0, err)` in the normalization `norm` ("phi", "kappa" or "deflection") and physical full-sky C_L
    units (divided by `fsky`, by default the effective sky fraction <w>^2 / <w^2> of the noise weights; pass
    `fsky=1.0` for raw pseudo-C_L).  `it` (IterativeLensing) or `cl_res` gives the residual-lensed CMB spectra of
    the simulations (one of them is required).

    The result is the noise power of g / R, with R the analytic `map_response` unless given: it is the noise of the
    normalized estimate phi_hat / W only when W and R describe the same estimator.  The analytic W (map_wiener) and
    R do not capture internal delensing at low noise, where N0 can be over-subtracted by tens of per cent; check the
    normalization against simulations (empirical_response, R_pow_pair) before relying on N0 >~ C^phiphi bands.

    Methods:
      * "decoupled" (default when `data` is given): combines fixed-phi_MAP MC-N0 with a phi = 0 realization-dependent
        data-simulation swap,
            2 <C[g(phi_MAP; S1, S2)]> + 4 <C[g(0; d, S0)] - C[g(0; S_full, S0)]>,
        which avoids the internal-delensing suppression of the fixed-phi_MAP swap on deep polarization; its phi = 0
        swap tracks a data-model mismatch through the QE filter, not the filter at phi_MAP (an approximation).
      * "mc" (default when `data` is None): fixed-phi_MAP Monte Carlo N0, 2 <C[g(phi_MAP; S1, S2)]>.
      * "fixed_phi": naive Legrand & Carron swap at fixed phi_MAP, 4 <C[g(phi_MAP; d, S)]> - 2 <C[g(phi_MAP; S, S')]>;
        accurate for temperature and shallow polarization; on deep B-mode data internal delensing lowers it.
      * "semi_analytic" (isotropic sky only, zero Wiener filters): semi-analytic RD-N0 of the MAP gradient filter
        using the measured data power spectrum shifted by the model delensing difference C_len - C_res."""
    if method is None:
        method = "decoupled" if data is not None else "mc"
    if method not in ("decoupled", "mc", "fixed_phi", "semi_analytic"):
        raise ValueError("method must be 'decoupled', 'mc', 'fixed_phi' or 'semi_analytic'")
    if it is None and cl_res is None:
        raise ValueError("map_rdn0 needs the residual-lensed CMB spectra of the simulations: pass it= (the "
                         "IterativeLensing model, e.g. mp.forecast()) or cl_res= (cl_res=mp.C assumes perfect delensing)")
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    R_use = map_response(mp, it=it, spec_res=cl_res if isinstance(cl_res, dict) else None) if R is None else np.asarray(R, float)

    if method == "semi_analytic":
        if not mp.noise.is_isotropic:
            raise ValueError("method='semi_analytic' requires isotropic noise; use 'decoupled' or 'mc' under masks")
        if data is None:
            raise ValueError("method='semi_analytic' requires `data`")
        d_prep = _prepare_data_arg(mp, data)
        d_un = mp.wf.unstack(d_prep)
        ld = mp.lmax
        C_hat = np.zeros((ld + 1, 3, 3))
        if mp.sky == "full":
            for i in FIELDS[mp.fields]:
                C_hat[:, i, i] = maps.alm_power(d_un[i])
            if "T" in mp.fields and "E" in mp.fields:
                C_hat[:, 0, 1] = C_hat[:, 1, 0] = maps.alm_power(d_un[0], d_un[1])
        else:
            ed_l = np.arange(ld + 2, dtype=float) - 0.5
            for i in FIELDS[mp.fields]:
                p = fm.annular_power(d_un[i], mp.op.box, ed_l, shift=mp.op.shift)[1]
                C_hat[:, i, i] = np.where(np.isfinite(p), p, 0.0)
            if "T" in mp.fields and "E" in mp.fields:
                p = fm.annular_power(d_un[0], mp.op.box, ed_l, b=d_un[1], shift=mp.op.shift)[1]
                C_hat[:, 0, 1] = C_hat[:, 1, 0] = np.where(np.isfinite(p), p, 0.0)
        x_map, _, Ctot_res, Cresp_res, _ = _map_biases(mp, it=it, spec_res=cl_res if isinstance(cl_res, dict) else None)
        C_res_d = _res_cov_unl(mp, it=it, cl_res=cl_res)[:ld + 1]
        C_del_hat = C_hat - (mp._Clen_dat[:ld + 1] - C_res_d)
        # Keep only measured multipoles where the flat annular bin was populated
        if mp.sky == "flat":
            for i in FIELDS[mp.fields]:
                empty = C_hat[:, i, i] == 0
                C_del_hat[empty, i, i] = Ctot_res[empty, i, i]
        n0u = np.real(_rdn0u(x_map, x_map, Ctot_res, C_del_hat, Cresp_res, mp.Lmax))
        L = np.arange(mp.Lmax + 1, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            n0 = np.where(R_use > 0, n0u * norm_factor(L, norm) / np.where(R_use > 0, R_use ** 2, 1.0), 0.0)
        out = bin_spectrum(mp, n0, edges) / fsky_use
        return out, np.zeros_like(out)

    n_pairs = int(n_pairs)
    if n_pairs < 1:
        raise ValueError("n_pairs must be >= 1")
    phi_hat = res.phi[step]
    om_hat = None if res.omega is None else res.omega[step]
    st = mp.op.deflection(phi_hat, om_hat)
    C_res_u = _res_cov_unl(mp, it=it, cl_res=cl_res)
    rng = np.random.default_rng(seed)

    def _norm(g):
        return _normalize_g(mp, g, R_use, norm=norm)

    if method == "fixed_phi":
        if step in (-1, len(res.phi) - 1) and res.xbar is not None and res.xwf is not None:
            xb_d, xw_d = res.xbar, res.xwf
        else:
            if data is None:
                raise ValueError("method='fixed_phi' with non-final step requires `data`")
            xw_d, xb_d, _, _ = mp.wf.solve(st, _prepare_data_arg(mp, data), tol=cg_tol, maxiter=cg_maxiter,
                                           method=mp.cg_method)
        vals = []
        for _ in range(n_pairs):
            X1, X2 = _draw_cmb_stack(mp, C_res_u, rng), _draw_cmb_stack(mp, C_res_u, rng)
            n1, n2 = mp.noise.simulate_noise(rng), mp.noise.simulate_noise(rng)
            d1 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, st, X1, mp.fields)), n1)
            d2 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, st, X2, mp.fields)), n2)
            xw1, xb1, _, _ = mp.wf.solve(st, d1, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            xw2, xb2, _, _ = mp.wf.solve(st, d2, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            gd1 = _norm(grad_qd_pair(mp, st, xb_d, xw_d, xb1, xw1))
            gd2 = _norm(grad_qd_pair(mp, st, xb_d, xw_d, xb2, xw2))
            g12 = _norm(grad_qd_pair(mp, st, xb1, xw1, xb2, xw2))
            vals.append((2.0 * (map_power(mp, gd1, edges=edges) + map_power(mp, gd2, edges=edges))
                         - 2.0 * map_power(mp, g12, edges=edges)) / fsky_use)
    elif method == "mc":
        vals = []
        for _ in range(n_pairs):
            X1, X2 = _draw_cmb_stack(mp, C_res_u, rng), _draw_cmb_stack(mp, C_res_u, rng)
            n1, n2 = mp.noise.simulate_noise(rng), mp.noise.simulate_noise(rng)
            d1 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, st, X1, mp.fields)), n1)
            d2 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, st, X2, mp.fields)), n2)
            xw1, xb1, _, _ = mp.wf.solve(st, d1, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            xw2, xb2, _, _ = mp.wf.solve(st, d2, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            g12 = _norm(grad_qd_pair(mp, st, xb1, xw1, xb2, xw2))
            vals.append(2.0 * map_power(mp, g12, edges=edges) / fsky_use)
    else:  # "decoupled"
        if data is None:
            raise ValueError("method='decoupled' requires `data`")
        d_prep = _prepare_data_arg(mp, data)
        st0 = mp.op.deflection(mp._zero_phi())
        C_len_d = mp._Clen_dat.copy()
        C_len_d[:2] = 0.0
        # Draw all sims upfront so phi = 0 solves can be batched on curved pixel noise
        X_pairs, n_pairs_list = [], []
        d0_s0_list, d0_sf_list = [], []
        for _ in range(n_pairs):
            X1, X2 = _draw_cmb_stack(mp, C_res_u, rng), _draw_cmb_stack(mp, C_res_u, rng)
            n1, n2 = mp.noise.simulate_noise(rng), mp.noise.simulate_noise(rng)
            X_pairs.append((X1, X2))
            n_pairs_list.append((n1, n2))
            d0_s0_list.append(_combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, None, X1, mp.fields)), n1))
            d0_s0_list.append(_combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, None, X2, mp.fields)), n2))
            Xf1, Xf2 = _draw_cmb_dat(mp, C_len_d, rng), _draw_cmb_dat(mp, C_len_d, rng)
            nf1, nf2 = mp.noise.simulate_noise(rng), mp.noise.simulate_noise(rng)
            d0_sf_list.append(_combine_data(mp, mp.noise.signal_to_data(Xf1), nf1))
            d0_sf_list.append(_combine_data(mp, mp.noise.signal_to_data(Xf2), nf2))
        sols_zero = _solve_zero_list(mp, [d_prep] + d0_s0_list + d0_sf_list, cg_tol, cg_maxiter)
        xw_d0, xb_d0 = sols_zero[0]
        sols_s0 = sols_zero[1:1 + 2 * n_pairs]
        sols_sf = sols_zero[1 + 2 * n_pairs:]
        vals = []
        for k in range(n_pairs):
            X1, X2 = X_pairs[k]
            n1, n2 = n_pairs_list[k]
            d1 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, st, X1, mp.fields)), n1)
            d2 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, st, X2, mp.fields)), n2)
            xw1, xb1, _, _ = mp.wf.solve(st, d1, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            xw2, xb2, _, _ = mp.wf.solve(st, d2, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            term1 = 2.0 * map_power(mp, _norm(grad_qd_pair(mp, st, xb1, xw1, xb2, xw2)), edges=edges)
            xw_s01, xb_s01 = sols_s0[2 * k]
            xw_s02, xb_s02 = sols_s0[2 * k + 1]
            xw_sf1, xb_sf1 = sols_sf[2 * k]
            xw_sf2, xb_sf2 = sols_sf[2 * k + 1]
            c_d = 2.0 * (map_power(mp, _norm(grad_qd_pair(mp, st0, xb_d0, xw_d0, xb_s01, xw_s01)), edges=edges)
                         + map_power(mp, _norm(grad_qd_pair(mp, st0, xb_d0, xw_d0, xb_s02, xw_s02)), edges=edges))
            c_f = 2.0 * (map_power(mp, _norm(grad_qd_pair(mp, st0, xb_sf1, xw_sf1, xb_s01, xw_s01)), edges=edges)
                         + map_power(mp, _norm(grad_qd_pair(mp, st0, xb_sf2, xw_sf2, xb_s02, xw_s02)), edges=edges))
            vals.append((term1 + c_d - c_f) / fsky_use)

    arr = np.asarray(vals, float)
    mean = arr.mean(axis=0)
    err = arr.std(axis=0, ddof=1) / np.sqrt(n_pairs) if n_pairs > 1 else np.full_like(mean, np.nan)
    return mean, err


def map_mc_n1(mp, n_pairs=16, seed=0, it=None, clpp_res=None, phi_delens=None, R=None, norm="phi",
              cg_tol=1e-6, cg_maxiter=200, edges=None, fsky=None):
    """Control-variate Monte Carlo N1 bias for a MAP estimator (Legrand & Carron 2022), returning `(n1, err)` in
    the normalization `norm` and physical full-sky C_L units (divided by `fsky`, by default the effective sky
    fraction <w>^2 / <w^2> of the noise weights).

    Draws `n_pairs` triplets (S1, S2, S2') where S1, S2 share a residual lensing potential phi_a ~ N(0, clpp_res)
    with independent unlensed CMB and noise, and S2' reuses S2's unlensed CMB and noise with an independent
    phi_b ~ N(0, clpp_res):
        N1 = 2 < C[g(S1, S2) / R] - C[g(S1, S2') / R] >.
    By default (`phi_delens=None`) evaluates the Wiener filters at phi = 0 (analytic zero-CG solve on isotropic
    skies, batched ring-block solve on curved masks); passing `phi_delens=res.phi[-1]` evaluates at a fixed MAP
    deflection."""
    n_pairs = int(n_pairs)
    if n_pairs < 1:
        raise ValueError("n_pairs must be >= 1")
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    R_use = map_response(mp, it=it) if R is None else np.asarray(R, float)
    if clpp_res is not None:
        clpp_r = np.asarray(clpp_res, float)
    elif it is not None:
        clpp_r = np.asarray(it.clpp_res, float)
    else:
        clpp = np.asarray(mp.spec["pp"], float)[:mp.Lmax + 1].copy()
        clpp[0] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            W0 = np.where((R_use > 0) & (clpp > 0), clpp * R_use / (1.0 + clpp * R_use), 0.0)
        clpp_r = clpp * (1.0 - W0)

    rng = np.random.default_rng(seed)

    def _norm(g):
        return _normalize_g(mp, g, R_use, norm=norm)

    if phi_delens is None:
        st_eval = mp.op.deflection(mp._zero_phi())
        d_all = []
        for _ in range(n_pairs):
            phi_a = _draw_phi(mp, clpp_r, rng)
            phi_b = _draw_phi(mp, clpp_r, rng)
            sta, stb = mp.op.deflection(phi_a), mp.op.deflection(phi_b)
            X1, X2 = _draw_cmb_stack(mp, mp.C, rng), _draw_cmb_stack(mp, mp.C, rng)
            n1, n2 = mp.noise.simulate_noise(rng), mp.noise.simulate_noise(rng)
            d1 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, sta, X1, mp.fields, grad_only_P=mp.wf._zero_B)), n1)
            d2 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, sta, X2, mp.fields, grad_only_P=mp.wf._zero_B)), n2)
            d2p = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, stb, X2, mp.fields, grad_only_P=mp.wf._zero_B)), n2)
            d_all.extend((d1, d2, d2p))
        sols = _solve_zero_list(mp, d_all, cg_tol, cg_maxiter)
        vals = []
        for k in range(n_pairs):
            xw1, xb1 = sols[3 * k]
            xw2, xb2 = sols[3 * k + 1]
            xw2p, xb2p = sols[3 * k + 2]
            g12 = _norm(grad_qd_pair(mp, st_eval, xb1, xw1, xb2, xw2))
            g12p = _norm(grad_qd_pair(mp, st_eval, xb1, xw1, xb2p, xw2p))
            vals.append(2.0 * (map_power(mp, g12, edges=edges) - map_power(mp, g12p, edges=edges)) / fsky_use)
    else:
        st_eval = mp.op.deflection(phi_delens)
        vals = []
        for _ in range(n_pairs):
            phi_a = _draw_phi(mp, clpp_r, rng)
            phi_b = _draw_phi(mp, clpp_r, rng)
            sta = mp.op.deflection(phi_delens + phi_a)
            stb = mp.op.deflection(phi_delens + phi_b)
            X1, X2 = _draw_cmb_stack(mp, mp.C, rng), _draw_cmb_stack(mp, mp.C, rng)
            n1, n2 = mp.noise.simulate_noise(rng), mp.noise.simulate_noise(rng)
            d1 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, sta, X1, mp.fields, grad_only_P=mp.wf._zero_B)), n1)
            d2 = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, sta, X2, mp.fields, grad_only_P=mp.wf._zero_B)), n2)
            d2p = _combine_data(mp, mp.noise.signal_to_data(_apply_D(mp.op, stb, X2, mp.fields, grad_only_P=mp.wf._zero_B)), n2)
            xw1, xb1, _, _ = mp.wf.solve(st_eval, d1, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            xw2, xb2, _, _ = mp.wf.solve(st_eval, d2, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            xw2p, xb2p, _, _ = mp.wf.solve(st_eval, d2p, tol=cg_tol, maxiter=cg_maxiter, method=mp.cg_method)
            g12 = _norm(grad_qd_pair(mp, st_eval, xb1, xw1, xb2, xw2))
            g12p = _norm(grad_qd_pair(mp, st_eval, xb1, xw1, xb2p, xw2p))
            vals.append(2.0 * (map_power(mp, g12, edges=edges) - map_power(mp, g12p, edges=edges)) / fsky_use)

    arr = np.asarray(vals, float)
    mean = arr.mean(axis=0)
    err = arr.std(axis=0, ddof=1) / np.sqrt(n_pairs) if n_pairs > 1 else np.full_like(mean, np.nan)
    return mean, err


def empirical_response(mp, phis_hat, phis_in, phis_hat_b=None, W_ref=None, norm="kappa", edges=None, fsky=None,
                       step=-1):
    """Empirical MAP transfer function from simulations:
        W_cross = <C[phi_hat, phi_in]> / <C[phi_in, phi_in]>  (cancels phi_in cosmic variance),
        W_obs   = W_cross / fsky                              (effective observed-sky Wiener filter),
        R_pow   = W_cross^2 / fsky                            (auto-power normalization for uniform masks).
    A single scalar fsky is a poor description of masks with strongly varying depth: there use R_pow_pair.
    When `W_ref` (a 1D per-L transfer function such as `IterativeLensing.W`) is provided, `phis_hat` is first
    normalized per multipole by `W_ref` so the measured ratio `cal = <C[phi_hat / W_ref, phi_in]> / <C[phi_in, phi_in]>`
    is nearly flat across wide L bins (avoiding bin-weighting bias from steep W_L and C^phiphi ~ L^-4), and
    `W_cal_L = interp(cal_obs) * W_ref` is returned as `W_cal` (per-L array to Lmax).
    Using `norm='kappa'` (default) further flattens the signal spectrum inside wide L bins.
    If paired reconstructions `phis_hat_b` sharing the same `phis_in` (independent CMB and noise) are provided, also
    returns the exact conditional-mean power response `R_pow_pair = <C[phi_hat, phi_hat_b]> / <C[phi_in, phi_in]>`
    (exact even for apodized masks and spatially varying noise depth).
    Entries of `phis_hat` / `phis_hat_b` may be MAPResult instances or phi arrays."""
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    scale = mp._norm_scale(norm) if norm != "phi" else 1.0
    W_ref_arr = None if W_ref is None else np.asarray(getattr(W_ref, "W", W_ref), float)

    def _prep_hat(p):
        arr = p.phi[step] if hasattr(p, "phi") else np.asarray(p)
        if W_ref_arr is not None:
            arr = mp._per_L_divide(arr, W_ref_arr)
        return arr * scale if norm != "phi" else arr

    ph_list = [_prep_hat(p) for p in phis_hat]
    pi_list = [np.where(mp.keep, np.asarray(p), 0.0) * scale for p in phis_in]
    if len(ph_list) != len(pi_list) or len(ph_list) == 0:
        raise ValueError("phis_hat and phis_in must be non-empty sequences of equal length")
    cross = np.asarray([map_power(mp, ph, pi, edges=edges) for ph, pi in zip(ph_list, pi_list)], float)
    auto_in = np.asarray([map_power(mp, pi, edges=edges) for pi in pi_list], float)
    m_c = cross.mean(axis=0)
    m_i = auto_in.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        W_cross = np.where(m_i != 0, m_c / np.where(m_i != 0, m_i, 1.0), 0.0)
    if len(ph_list) > 1:
        # Linearized ratio standard error: std(cross - W_cross * auto_in) / (sqrt(N) * mean(auto_in))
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
        out["W_cal"] = W_pad * cal_L
    if phis_hat_b is not None:
        pb_list = [_prep_hat(p) for p in phis_hat_b]
        if len(pb_list) != len(ph_list):
            raise ValueError("phis_hat_b must have the same length as phis_hat")
        pair_c = np.asarray([map_power(mp, pa, pb, edges=edges) for pa, pb in zip(ph_list, pb_list)], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            R_pair = np.where(m_i != 0, pair_c.mean(axis=0) / np.where(m_i != 0, m_i, 1.0), 0.0)
        out["R_pow_pair"] = R_pair
    return out


def mf_noise_bias(mp, res, W=None, norm="phi", edges=None, fsky=None):
    """Linear-order estimate of the Monte Carlo mean-field noise bias in the auto-spectrum of `res`, computed at zero
    extra Wiener-filter cost from the half-split mean fields `res.mf0_split = (mf0_a, mf0_b)`:
        Delta C^MF = C[ 0.5 * H0inv * (mf0_a - mf0_b) / W ] / fsky.
    A rough estimate: H0inv is the isotropic approximation of the inverse Hessian, and under masks the actual scatter
    of phi_hat between mean-field ensembles can be several times larger (raise mf_sims rather than rely on it)."""
    split = getattr(res, "mf0_split", None)
    if split is None:
        return None
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    mf_a, mf_b = split
    if isinstance(mf_a, tuple):
        mf_a, mf_b = mf_a[0], mf_b[0]
    dphi = 0.5 * mp.H0inv * (mf_a - mf_b)
    if W is not None:
        dphi = mp._per_L_divide(dphi, np.asarray(getattr(W, "W", W)))
    if norm != "phi":
        dphi = dphi * mp._norm_scale(norm)
    return map_power(mp, dphi, edges=edges) / fsky_use


def debiased_spectrum(mp, res, W, rdn0=None, n1=None, mf_bias=None, norm="phi", fsky=None, edges=None, step=-1):
    """Debiased lensing power spectrum C^hat_L from a MAPResult `res`:
        C^hat_L = C_L[phi_hat / W] / fsky - rdn0 - n1 - mf_bias,
    where `W` is the effective observed-sky Wiener filter (e.g. `IterativeLensing.W`, an `IterativeLensing` object, or
    empirical `W_obs` per multipole L; if `W` is a binned array matching `edges`, it divides the binned auto-spectrum
    by `W^2` directly).  `rdn0`, `n1` and `mf_bias` are in the same normalization `norm` ("phi", "kappa", "deflection")
    and full-sky units (as returned by `map_rdn0`, `map_mc_n1`, `mf_noise_bias`, `IterativeLensing.N0` / `N1`).
    Pass `mf_bias="auto"` to automatically subtract `mf_noise_bias` when `res.mf0_split` is available."""
    fsky_use = _eff_ninv_and_fsky(mp.noise)[1] if fsky is None else float(fsky)
    W_arr = np.asarray(getattr(W, "W", W), float)
    if edges is not None and W_arr.ndim == 1 and len(W_arr) == len(edges) - 1:
        # Band-level normalization (e.g. empirical W_obs measured in the same `edges`)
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
    if isinstance(mf_bias, str) and mf_bias == "auto":
        W_mf = None if (edges is not None and len(W_arr) == len(edges) - 1) else W_arr
        mb = mf_noise_bias(mp, res, W=W_mf, norm=norm, edges=edges, fsky=fsky_use)
        if mb is not None:
            if W_mf is None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    mb = np.where(W_arr != 0, mb / np.where(W_arr != 0, W_arr ** 2, 1.0), 0.0)
            spec = spec - mb
    elif mf_bias is not None:
        spec = spec - np.asarray(mf_bias, float)
    return spec
