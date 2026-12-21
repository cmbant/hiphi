# Design: MAP Lensing Power-Spectrum Debiasing, Joint Gradient+Curl MAP, and Adaptive CG Tolerance

Status: implemented and validated (`qebias/src/qebias/iterative/{debias,meanfield,solver,wiener}.py`,
`qebias/tests/test_iterative_debias_curl.py`). Completes Phase P6 items 2 and 3 of `iterative_map_plan.md`.

---

## 1. MAP Lensing Power-Spectrum Debiasing (`iterative/debias.py`)

Given data maps $d$ (isotropic full sky / periodic flat box, or masked pixel maps via `CurvedPixelNoise` /
`FlatPixelNoise`), a converged MAP reconstruction $\hat\phi_{\rm MAP}$ satisfies the stationary equation
$$C_{\phi\phi}^{-1} \hat\phi_{\rm MAP} = g^{\rm QD}(\hat\phi_{\rm MAP}; d) - g^{\rm MF}(\hat\phi_{\rm MAP}).$$
Because `MAPLensing` solves jointly for all modes $\hat\phi$ with the unlensed CMB covariance ($C_{\rm unl}^{BB} = 0$,
so $F_{\rm unl}^{BB} = 1/N_P$), internal delensing (mathematically the Schur complement of the other modes in the
posterior Hessian) renormalizes the effective $B$-mode filter from $1/N_P$ toward $(C_{\rm res}^{BB} + N_P)^{-1}$ on
signal-dominated modes, while prior-dominated ($W_L \ll 1$) modes still feel $1/N_P$. Consequently, fixed-$\hat\phi$
gradient-based $N_0$ estimators ($g^{\rm QD}(\hat\phi; S_1, S_2) / R_{\rm map}$) do **not** match the noise power of
$\hat\phi_{\rm MAP} / W$ at low noise (over-subtracting by tens of percent up to $>2\times$ at $1\,\mu\mathrm{K}'$
EB), and Gaussian-CMB MAP runs ($\phi_{\rm in} = 0$) also fail because MAP only operates in the right delensed regime
on genuinely lensed skies.

We therefore organize debiasing into two strictly self-consistent tiers:

### 1.1 Tier 1 — Analytic Iterative Model (`map_response`, `map_n0`, `map_wiener`, `map_rdn0`, `map_mc_n1`)
- **Effective residual-lensed filter:** `_map_biases(mp, it=it)` builds the inverse filter
  $F_{\rm eff} = (C_{\rm res} + N_{\rm eff})^{-1}$ and gradient weights $C_{\rm res}^{\rm grad}$ from `it.spec` /
  `spec_res` (or `mp.spec` if omitted), using the inverse-variance-weighted observed noise density
  $w_{\rm eff} = \sum \Omega_p w_p^2 / \sum \Omega_p w_p$ and $f_{\rm sky, eff} = (\sum \Omega_p w_p)^2 / (\Omega_{\rm tot}\sum \Omega_p w_p^2)$
  from `_eff_ninv_and_fsky(noise)` on apodized masks.
- **Consistent analytic $R_L$, $N_{0,L}$, $W_L$:**
  $$N_{0,L} = \frac{N_{0u,L}[F_{\rm eff}, C_{\rm res} + N_{\rm eff}]}{R_L^2}, \qquad W_L = \frac{C_L^{\phi\phi}}{C_L^{\phi\phi} + N_{0,L}}.$$
  On isotropic skies with `it=it`, `map_response(it=it)`, `map_n0(it=it)`, and `map_wiener(it=it)` match
  `IterativeLensing` identically (and `unl_filter=True` is retained for `delensed_curl` and gradient diagnostics,
  still using true $N_{0u}/R^2$ inside `map_wiener`).
- **Analytic RD-$N_0$ & MC-$N_1$:** `map_rdn0(mp, res, data=data, it=it)` (isotropic skies, `cal=None`) evaluates
  `_rdn0u` with $F_{\rm eff}$ using populated multipole shells ($\Delta\ell \ge \max(1.5\,\Delta k, 30)$ on flat boxes
  so bins are never empty); `map_mc_n1` solves $\phi=0$ Wiener filters with the matching residual-lensed covariance
  $C_{\rm res}$.
- **Scope:** accurate to a few percent at moderate noise ($\ge 5\,\mu\mathrm{K}'$) or signal-dominated bands, and
  provides the smooth per-$L$ pre-flattening `W_ref` for Tier 2. In deep polarization ($1\,\mu\mathrm{K}'$ EB) or
  low-$l_{\max}$ EB where $N_0 \gtrsim C^{\phi\phi}$, and on varying-depth masks, use Tier 2.

### 1.2 Tier 2 — Simulation-Calibrated Debiasing (`calibrate_debias` $\to$ `MAPDebiasCalibration`)
From fiducial lensed simulations of the full MAP estimator (pre-flattened per $L$ by `W_ref = mp.map_wiener(it=it)`
and scaled to `norm="kappa"` to avoid bin-weighting bias):
- **Isotropic skies (`mode="cross"`, single or paired sims):**
  Measures per-$L$ `W_cal = interp(cal_b) * W_ref` against noiseless $\phi_{\rm in}$ (avoiding $O(N_0^2)$ variance
  in $R_{\rm pow, pair}$ when $N_0 \gg C^{\phi\phi}$) and computes the exact zero-cosmic-variance total MAP noise bias
  ($N_0^{\rm MAP} + N_1^{\rm MAP}$):
  $$N_b^{\rm MC} = \left\langle C_b\!\left[\frac{\hat\phi_k}{W_{\rm cal}} - \phi_{{\rm in}, k}\right]\right\rangle \quad (\text{single sims}), \qquad
    N_b^{\rm MC} = \frac{1}{2}\left\langle C_b\!\left[\frac{\hat\phi_{A,k} - \hat\phi_{B,k}}{W_{\rm cal}}\right]\right\rangle \quad (\text{paired sims}).$$
- **Masked / anisotropic-depth skies (`mode="paired"`, paired sims sharing $\phi_{\rm in}$):**
  Avoids any scalar $f_{\rm sky}$ assumption by measuring the exact conditional-mean band power response
  $$R_{{\rm pow, pair}, b} = \frac{\langle C_b[\tilde\phi_{A,k}, \tilde\phi_{B,k}]\rangle}{\langle C_b[\phi_{{\rm in}, k}]\rangle}$$
  (mean-centered with Bessel factor $N/(N-1)$ when $N \ge 2$ to cancel shared constant MF errors, returning
  `R_pow_pair_err`) and the exact zero-cosmic-variance total MAP noise bias
  $$N_b^{\rm MC} = \frac{1}{2\,R_{{\rm pow, pair}, b}}\left\langle C_b[\tilde\phi_{A,k} - \tilde\phi_{B,k}]\right\rangle.$$
  Emits a warning if called without paired sims on a mask with pixel-depth $\mathrm{CV} > 0.2$.
- **Zero-extra-WF delensed RD-$N_0$ (`cal.delta_rdn0(res)`):**
  Compares the data's delensed harmonic field spectra (`res.xwf` for $T, E$—avoiding $1/N_P$ residual-lensing
  amplification in `xbar_E`—and `res.xbar` for $B$) to the fiducial simulation mean `C_xbar_fid` in populated
  multipole bins, forming $C_{{\rm eff}, ii} = r_i C_{{\rm tot}, ii}^{\rm res}$ and PSD
  $C_{{\rm eff}, TE} = \sqrt{r_T r_E}\, C_{{\rm tot}, TE}^{\rm res}$, then mapping through the full quadratic
  residual-filter `N0u` kernel (zero-centered by subtracting the calibration-ensemble mean $\langle N_{0,b}^{\rm cal}\rangle$,
  avoiding Jensen bias and linear-only truncation) scaled by $(N_b^{\rm MC} / N_{0,b}^{\rm ref}) / (1 - M_b)$, where
  $1/(1 - M_b)$ is the analytic fixed-$W$ iterative delensing feedback gain. It has exact zero mean on the
  calibration simulations and costs zero extra Wiener filters.
- **Full-calibration delete-one jackknife covariance (`cal.calibration_covariance(res)`, `cal.calibration_error(res)`):**
  Propagates the coupled calibration uncertainties of normalization (`W_cal^2` or `R_pow_pair`), `N_mc`, common
  `mean_power` (masked paired mode), and `delta_rdn0` (including the cancellation or addition between `N_mc` and
  `C_xbar_fid`), returning the `(n_bands, n_bands)` band covariance in milliseconds without refitting maps.
- **Unified debiasing:** `cal.debiased_spectrum(res)` / `res.debiased_spectrum(cal=cal)` returns
  `cal.raw_power(res) - cal.rdn0(res)[0] - mf_bias` (and forbids double-subtracting manual `rdn0`/`n1` alongside
  `cal=`).

### 1.3 Mean-Field Noise Bias (`mf_noise_bias`, `split_half_mf`)
- **Zero-extra-solve linear approximation (`res_split=None`):** uses the effective masked/delensed diagonal inverse
  Hessian $H_{{\rm eff}, L}^{-1} = (f_{\rm sky, eff} R_{{\rm eff}, L} + C_L^{-1})^{-1}$ on `res.mf0_split = (mf0_a, mf0_b)`,
  reducing the under-prediction on the masked flat EB benchmark from $1.3\text{--}13.9\times$ to $0.87\text{--}1.07\times$.
  Labelled as an isotropic-Hessian approximation (ignoring off-diagonal mask mode coupling).
- **Exact nonlinear masked option (`split_half_mf`):** runs two warm-started MAP solves `(res_a, res_b)` from
  `res.phi[-1]` with `mf0_a, mf0_b`, enabling either the exact bias $\frac{1}{4} C_b[\tilde\phi_a - \tilde\phi_b] / R_{\rm pow}$
  (`mf_noise_bias(..., res_split=(ra, rb))`) or the exact zero-MF-bias cross-spectrum
  `cal.debiased_spectrum(res, res_split=(ra, rb))`.

---

## 2. Joint Gradient + Curl MAP (`curl=True`, Phase P6 Item 2)

- **Analytic curl mean-field response (`meanfield.py`):**
  - Curved sky (`T2_curved(..., curl=True)`, `mf_response_curved(..., curl=True)`): flips the sign of the spin-$(1, -1)$
    $G_2$ Wigner contraction in $T_2$ (matching $\alpha_\theta + i\alpha_\phi = -\eth(\phi + i\Omega)$) and passes
    `curl=True` / `field="curl"` to `estimators.lensing` and `FullSkyBiases.response`.
  - Flat sky (`corr_trace(..., curl=True)`, `mf_response_flat(..., curl=True)`): replaces the outer wavevector
    $(L_x, L_y)$ with $\mathbf{L}_\perp = (-L_y, L_x)$.
  - Both verified against exact dense `slogdet` second derivatives for `T`, `EB`, and `TEB` to $10^{-8}\text{–}10^{-6}$.
- **MC curl mean field (`MCMeanField(..., curl=True)`):** Captures both `(g_phi, g_omega)` from `op.grad_qd` at zero
  extra SHT cost.
- **Joint solver (`MAPLensing(..., curl=True, cloo=...)`):**
  Optimizes the 2-component vector $x = (\phi, \Omega)$ jointly in L-BFGS with diagonal preconditioner
  $(H_{0,\phi}^{-1}, H_{0,\Omega}^{-1})$, curl prior `cloo` (default `spec["oo"]` if present else `clpp`, or a positive
  scalar multiple of `clpp`), curl `qe_start` (`rec0_curl`), and `res.omega` trajectory. `res.normalized(W, field="curl")`
  normalizes the curl estimate.
- **Zero-cost null test (`res.delensed_curl()`):** Even for standard `curl=False` runs, evaluates the delensed curl
  gradient $g^{\rm QD}_\Omega(\hat\phi_{\rm MAP}; \bar X, X_{\rm WF}) / R_\Omega^{\rm unl}$ from the converged
  `res.xbar, res.xwf` at zero extra Wiener-filter solves (a valid null test; at deep polarization internal delensing
  suppresses its amplitude relative to a joint `curl=True` run).

---

## 3. Adaptive Eisenstat–Walker CG Tolerance (`cg_tol_adapt=True`)

- **Variational data quadratic (`wiener.py`, already on master):** for `IsotropicNoise`, `WienerFilter.solve`
  returns `info["j_corr"]`, which makes `data_quad + j_corr` the variational value of the quadratic form, second order
  in the CG error.
- **Schedule (`solver.py`):** When `cg_tol_adapt=True` (default) and `cg_tol >= 1e-7`, `MAPLensing.run` starts from
  `tol_max = min(3e-4, max(cg_tol, 100 * cg_tol))` (overridable via `cg_tol_max`) and tightens monotonically with the
  outer gradient norm:
  $$\tau_k = \mathrm{clip}\!\left(\gamma\,\frac{\|g_k\|_{H_0^{-1}}}{\|g_0\|_{H_0^{-1}}},\; \texttt{cg\_tol},\; \tau_{k-1}\right), \qquad \gamma = \texttt{ew\_gamma} = 2\times 10^{-2}.$$
  Once $\|g_k\|/\|g_0\| \le 10\,\texttt{grad\_tol}$ (or on the last iteration / on line-search retry), $\tau_k$ snaps
  to exact `cg_tol`, guaranteeing final `xwf, xbar, phi` accuracy (`rel_phi ~ 1e-6 to 9e-6`) and strict monotonicity of
  $J$ while cutting CG iterations by $1.5\text{–}1.7\times$ and wall time by $1.3\text{–}2.0\times$.

---

## 4. Review follow-ups (applied on merge)

- `MAPDebiasCalibration` stores the MAP iteration `step` and the analytic model `it` / `spec_res`, and uses them by
  default (also for the linear mean-field bias); a calibration at an intermediate step warns that `delta_rdn0` is
  unavailable (the delensed fields are stored for the final step only).
- `N_mc_err` is the Monte Carlo error at fixed normalization; `norm_err` is the jackknife relative error of the
  normalization (`W_cal^2` or `R_pow_pair`), which enters the debiased spectrum as about `norm_err * C_L` because
  raw power and `N_mc` scale together.
- With `cal=`, conflicting `norm`, `edges`, `fsky`, `W`, `it`, `spec_res` are refused; `mf_bias="auto"` is the
  default everywhere and `None` / `False` mean no subtraction.
- `calibrate_debias` checks `edges`, the length of `W_ref`, `fsky` (masked solvers only) and pair lengths, and warns
  on non-positive `R_pow_pair` or measured transfer functions.
- Removed from the earlier experimental API: `rdn0(method=, n_pairs=, seed=, R=)`, `mc_n1(phi_delens=)`;
  `cl_res=` is now `spec_res=`. `map_response()` / `map_wiener()` without `it` use the lensed filter
  (`unl_filter=True` for the unlensed one).
- From a second independent review: in cross mode the maps are normalized by `W_ref` times a piecewise-constant
  fitted transfer per band (`W_cal` is kept as a smooth diagnostic), so a transfer that varies between bands is
  recovered exactly; isotropic paired cross mode measures residual power against the input; masked paired mode
  subtracts the common mean power of the calibration ensemble, and masked calibrations no longer subtract the
  linear mean-field noise bias by default (matched simulations already contain it); jackknife errors re-centre
  each deletion; the calibrated step and solver are enforced; the semi-analytic RD-N0 anchors the data correction
  to an equally smoothed fiducial model; MC-N1 uses the gradient weights of its normalizing response; the analytic
  N0 inverts the full noise precision.
