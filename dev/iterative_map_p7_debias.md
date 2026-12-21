# Design: MAP Lensing Power-Spectrum Debiasing, Joint Gradient+Curl MAP, and Adaptive CG Tolerance

Status: implemented and validated (`qebias/src/qebias/iterative/{debias,meanfield,solver,wiener}.py`,
`qebias/tests/test_iterative_debias_curl.py`). Completes Phase P6 items 2 and 3 of `iterative_map_plan.md`.

---

## 1. MAP Lensing Power-Spectrum Debiasing (`iterative/debias.py`)

Given data maps $d$ (isotropic full sky / periodic flat box, or masked pixel maps via `CurvedPixelNoise` /
`FlatPixelNoise`), a converged MAP reconstruction $\hat\phi_{\rm MAP}$ satisfies the stationary equation
$$C_{\phi\phi}^{-1} \hat\phi_{\rm MAP} = g^{\rm QD}(\hat\phi_{\rm MAP}; d) - g^{\rm MF}(\hat\phi_{\rm MAP}).$$
Recovering an unbiased lensing power spectrum $\hat C_L^{\phi\phi}$ (or $\hat C_L^{\kappa\kappa}$) from the
auto-spectrum of $\hat\phi_{\rm MAP}$ requires four pieces (Legrand & Carron 2022):
$$\hat C_L = \frac{1}{f_{\rm sky, eff}}\,C_L\!\left[\frac{\hat\phi_{\rm MAP}}{W_L}\right] - \mathrm{RD}N_{0,L}^{\rm MAP} - N_{1,L}^{\rm MAP} - \Delta C_L^{\rm MF}.$$

### 1.1 Normalization / Effective Transfer Function $W_L$
- **Per-multipole normalization before binning:** $R_L \propto L^4$ and $C_L^{\phi\phi} \propto L^{-4}$ vary steeply
  across wide $L$ bins; all normalization (`res.normalized(W)`, `_normalize_g(mp, g, R)`) is performed per multipole
  $L$ before bandpower averaging.
- **Analytic regimes:**
  - `IterativeLensing.W` ($W_L^{\rm it} = C_L^{\phi\phi} R_L^{\rm it}/(1 + C_L^{\phi\phi} R_L^{\rm it})$) uses the
    residual-lensed filter $F_{\rm res} = (C_{\rm res} + N)^{-1}$. At high S/N (deep `EB`, $W_L \sim O(1)$),
    internal delensing of the $B$-mode residual $r_B(\hat\phi; d)$ renormalizes the effective $B$-mode weight of
    `MAPLensing` from $1/N_P$ down toward $1/(C_{\rm res}^{BB} + N_P)$, so the empirical transfer function matches
    $W_L^{\rm it}$ to $\sim 1\%$ on signal-dominated bands.
  - `mp.map_wiener(it=it)` ($W_L^{\rm MAP} = C_L^{\phi\phi} R_L^{\rm MAP}/(1 + C_L^{\phi\phi} R_L^{\rm MAP})$ with
    `R_map = mp.map_response(it=it)`) uses the unlensed-covariance filter $F_{\rm unl} = (C_{\rm unl} + N_{\rm eff})^{-1}$
    actually applied by `MAPLensing`. At low S/N ($W_L \ll 1$, where internal delensing is weak) and $C_{\rm len}^{BB} \gtrsim N_P$,
    the true transfer function lies near $W_L^{\rm MAP}$ (up to $\sim 8\text{–}10\%$ residual delensing / mask edge effects).
- **Empirical calibration (`mp.empirical_response`):**
  For precision debiasing—especially under masks or when $N_0 / C_{\kappa\kappa} \gg 1$—we measure the smooth
  calibration ratio relative to a per-$L$ reference $W_{\rm ref}$ (`W_it` or `W_map`) in convergence normalization
  (`norm="kappa"` default, flattening $C_L^{\kappa\kappa}$ across wide bins):
  $$\mathrm{cal}_b = \frac{1}{f_{\rm sky, eff}}\,\frac{\langle C_b[\hat\phi / W_{\rm ref},\, \phi_{\rm in}]\rangle}{\langle C_b[\phi_{\rm in},\, \phi_{\rm in}]\rangle}, \qquad W_{\rm cal}(L) = \mathrm{interp}(\mathrm{cal}_b)(L)\,W_{\rm ref}(L).$$
  When paired simulations sharing $\phi_{\rm in}$ are supplied (`phis_hat_b`), `empirical_response` also returns the
  exact conditional-mean power response `R_pow_pair` (valid for arbitrary spatially varying noise depth).

### 1.2 Inverse-Variance-Weighted Noise Density and $f_{\rm sky, eff}$ on Apodized Masks
On smoothly apodized masks ($n_{{\rm pix}, p}^{-1} = m_p \Omega_p / N_0$), unweighted averaging over all pixels with
$m_p > 0$ dilutes the observed inverse noise by $\langle m \rangle / f_{m > 0}$, biasing $R_{\rm map}$ low and
`RDN0` high by $(\langle m \rangle / f_{m > 0})^{-2}$ (measured $+10\%$ on a $4^\circ$-tapered $|b| > 20^\circ$ cut).
`_eff_ninv_and_fsky(noise)` instead computes the inverse-variance-weighted interior noise density and matching sky
fraction:
$$w_{\rm eff} = \frac{\sum_p \Omega_p w_p^2}{\sum_p \Omega_p w_p}, \qquad f_{\rm sky, eff} = \frac{(\sum_p \Omega_p w_p)^2}{\Omega_{\rm tot}\sum_p \Omega_p w_p^2},$$
which reduces identically to $(w_{\rm obs}, f_{\rm sky})$ for binary masks and isotropic skies and satisfies
$w_{\rm eff}^2 f_{\rm sky, eff} = \langle w^2 \rangle$ and $w_{\rm eff} f_{\rm sky, eff} = \langle w \rangle$
identically for arbitrary apodized masks.

### 1.3 MAP Realization-Dependent $N_0$ (`mp.rdn0` / `res.rdn0`)
Four methods are supported on curved and flat skies, returning `(rdn0, err)` in physical full-sky units:
1. **`method="decoupled"` (default when `data` is passed):**
   Naive fixed-$\hat\phi_{\rm MAP}$ data-sim swaps $4\langle C[g(\hat\phi; d, S)]\rangle - 2\langle C[g(\hat\phi; S, S')]\rangle$
   suffer a strong low bias ($20\text{–}90\%$) on deep `EB` because $\hat\phi(d)$ internally delenses $d_B$ below $N_P$
   (linear-Gaussian theorem: $\mathrm{Cov}(r) = N(A C A^T + N)^{-1} N < N$). Evaluating the realization-dependent
   data-simulation swap at $\phi = 0$ while keeping the delensed baseline at fixed $\hat\phi_{\rm MAP}$,
   $$\mathrm{RD}N_0^{\rm dec} = 2\langle C[g(\hat\phi_{\rm MAP}; S_1, S_2) / R]\rangle + 4\langle C[g(0; d, S_0) / R] - C[g(0; S_{\rm full}, S_0) / R]\rangle,$$
   completely eliminates internal-delensing suppression, retains exact first-order insensitivity to data-model
   covariance mismatches ($N_0[\Sigma_{\rm res} + \Delta\Sigma] - N_0[\Delta\Sigma]$), tracks realization-level
   cosmic variance, and works identically under arbitrary masks (using `solve_zero` on isotropic skies and batched
   `solve_zero_batch` on curved masks). Cost: $2 N_{\rm pairs}$ lensed WFs at $\hat\phi_{\rm MAP}$ plus $(1 + 4 N_{\rm pairs})$
   fast $\phi = 0$ WFs.
2. **`method="mc"` (default when `data=None`):** Fixed-$\hat\phi_{\rm MAP}$ MC-$N_0$, $2\langle C[g(\hat\phi_{\rm MAP}; S_1, S_2)/R]\rangle$ ($2 N_{\rm pairs}$ lensed WFs).
3. **`method="fixed_phi"`:** Naive Legrand & Carron fixed-$\hat\phi_{\rm MAP}$ swap (accurate on `T` and shallow `EB`;
   reuses `res.xbar, res.xwf` at zero extra data-WF cost).
4. **`method="semi_analytic"` (isotropic skies only, 0 WFs):** Evaluates `_rdn0u` with the MAP filter and measured data
   spectrum shifted by the model delensing difference $\hat C^{\rm del} = \hat C^{\rm data} - (C^{\rm len} - C^{\rm res})$.

### 1.4 Control-Variate Monte Carlo $N_1$ (`mp.mc_n1`)
Draws $N_{\rm pairs}$ triplets $(S_1, S_2, S_2')$ where $S_1, S_2$ share residual potential $\phi_a \sim \mathcal{N}(0, C^{\phi\phi,\rm res})$
with independent unlensed CMB/noise and $S_2'$ reuses $S_2$'s CMB/noise with an independent $\phi_b$:
$$\hat N_1^{\rm MC} = \frac{2}{f_{\rm sky, eff}}\left\langle C[g(S_1, S_2)/R] - C[g(S_1, S_2')/R]\right\rangle.$$
Default `phi_delens=None` solves all $3 N_{\rm pairs}$ WFs at $\phi = 0$ (analytic zero-CG on isotropic skies;
batched `solve_zero_batch` on curved masks); `phi_delens=res.phi[-1]` evaluates at a fixed MAP deflection.

### 1.5 Split-Half Mean-Field Noise Bias (`mp.mf_noise_bias` / `res.mf_noise_bias`)
Under masks, `MCMeanField` now stores half-ensemble means `res.mf0_split = (mf0_a, mf0_b)` whenever `mf_sims >= 2`.
At zero extra WF cost, `mf_noise_bias` computes the linear-order MC mean-field noise bias:
$$\Delta C_L^{\rm MF} = \frac{1}{f_{\rm sky, eff}}\,C_L\!\left[\frac{H_{0,L}^{-1}\,(\hat g^{\rm MF}_{0,a} - \hat g^{\rm MF}_{0,b})}{2 W_L}\right],$$
subtracted automatically by `res.debiased_spectrum(..., mf_bias="auto")`.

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
  gradient $g^{\rm QD}_\Omega(\hat\phi_{\rm MAP}; \bar X, X_{\rm WF}) / R_\Omega^{\rm MAP}$ from the converged
  `res.xbar, res.xwf` at zero extra Wiener-filter solves.

---

## 3. Adaptive Eisenstat–Walker CG Tolerance (`cg_tol_adapt=True`)

- **Variational data quadratic (`wiener.py`, already on master):** for `IsotropicNoise`, `WienerFilter.solve`
  returns `info["j_corr"]`, which makes `data_quad + j_corr` the variational value of the quadratic form, second order
  in the CG error (the merge dropped this round's equivalent `info["j_data"]`).
- **Schedule (`solver.py`):** When `cg_tol_adapt=True` (default) and `cg_tol >= 1e-7`, `MAPLensing.run` starts from
  `tol_max = min(3e-4, max(cg_tol, 100 * cg_tol))` (overridable via `cg_tol_max`) and tightens monotonically with the
  outer gradient norm:
  $$\tau_k = \mathrm{clip}\!\left(\gamma\,\frac{\|g_k\|_{H_0^{-1}}}{\|g_0\|_{H_0^{-1}}},\; \texttt{cg\_tol},\; \tau_{k-1}\right), \qquad \gamma = \texttt{ew\_gamma} = 2\times 10^{-2}.$$
  Once $\|g_k\|/\|g_0\| \le 10\,\texttt{grad\_tol}$ (or on the last iteration / on line-search retry), $\tau_k$ snaps
  to exact `cg_tol`, guaranteeing final `xwf, xbar, phi` accuracy (`rel_phi ~ 1e-6 to 9e-6`) and strict monotonicity of
  $J$ while cutting CG iterations by $1.5\text{–}1.7\times$ and wall time by $1.3\text{–}2.0\times$.
