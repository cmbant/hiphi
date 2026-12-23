# MAPLensing against delensalot (full-sky isotropic EB): findings

Script: `tests/delensalot_compare.py` (same lenspyx simulation and spectra for both codes; delensalot and plancklens
installed from GitHub, NextGenCMB/delensalot and carronj/plancklens). Default case: 1.5 muK-arcmin polarization,
1 arcmin beam, lmax_unl = lmax + 300, Lmax = lmax, 4 threads.

## 1. The two codes find the same MAP

- **lmax 2000, 10 iterations,** same analytic mean-field response in both: final estimates correlate at
  1.000 (L < 700), 0.999 (L < 1500), 0.981 (1500-2000, noise dominated); with zero mean field (delensalot's full-sky
  default `iterator_cstmf`) 1.000 / 0.998-0.999 / 0.980. Both gain the same over the QE (e.g. rho with the input
  0.60 -> 0.758 at L = 700-1000).
- **lmax 500:** final estimates correlate at 0.998-0.999 (0.994 in the top, noise-dominated, bin).

## 2. Starting points (QE) differ by about 1%: weights only

qebias weights with the CAMB gradient-lensed spectra plus the perp_EB term; delensalot's pipeline with the lensed
spectra. With lensed weights and perp_EB = 0 in qebias the two QE maps agree to 3e-9 (L < 10) and 3e-13
(L >= 300): the QE, response and Wiener factor are the same.

## 3. Analytic mean-field response

- qebias `mf_response_curved` (R^MF = T2 - R^F, unlensed-CMB filter at phi = 0) equals plancklens
  `qresp.get_mf_resp` given the same unlensed filters, to all digits printed.
- delensalot's pipeline (`handler.get_response_meanfield`) passes lensed-CMB filters (lensed BB in the B filter):
  about 10x smaller at L > 100 for deep EB, so its `iterator_pertmf` is then close to zero mean field.
- **Neither is the mean field at the real phi.** Direct test (lmax 500, 1.5 muK-arcmin): simulated mean field at fixed
  phi (12 signal-only simulations, `MCMeanField` "sig_cv"), response <g_MF phi>/<phi phi> as a fraction of the
  unlensed-filter R^MF:

  | phi | L = 100-199 | 200-299 | 300-399 | 400-500 |
  |---|---|---|---|---|
  | 0.1 phi_true | 0.95 | 0.95 | 0.95 | 0.96 |
  | 0.5 phi_true | 0.45 | 0.45 | 0.49 | 0.53 |
  | phi_true | 0.18 | 0.19 | 0.21 | 0.25 |

  (errors below 0.5% of each value). So the unlensed-filter response is the right derivative at phi = 0, and the
  code is confirmed there, but at the true phi it is 4-5 times too large. The lensed-filter response is 1.8-2.9
  times too small at the true phi, so it is the closer of the two. The unlensed-filter
  response was the qebias default and is now `mf="linear"`.
- **Both the size and the phi dependence come from the unobserved modes lmax < l <= lmax_unl** (flat-sky simulations,
  same method, EB, 1.5 muK-arcmin, 1 arcmin; binned ratios from low to high L >= 200). CMB lensed into the data band
  from above the cut is extra variance that phi does not let the filter remove. It enters as phi^2, so the response
  falls about as 1 / (1 + 5 t^2) in the table above, t = phi / phi_true. With no such modes (lmax_unl = lmax) the
  linear response holds at phi_true and is negligible. The last column is the finite-phi result described next:

  | lmax, lmax_unl | R^MF / R^F | simulated / linear response at phi_true | predicted |
  |---|---|---|---|
  | 500, 800 | 0.6 to 4.6 | 0.19 to 0.25 | 0.18 to 0.27 |
  | 500, 500 | -0.002 | 1.00 to 1.04 | 1.00 |
  | 1000, 1500 | 0.18 to 1.8 | 0.23 to 0.39 | 0.23 to 0.40 |
  | 1000, 1000 | -0.003 to -0.001 | 0.99 to 1.01 | 1.00 |
  | 1500, 2000 | 0.05 to 0.74 | 0.40 to 0.58 | 0.45 to 0.60 |
  | 2000, 2500 | 0.006 to 0.21 | 0.71 to 0.82 (0.46 in the L = 200-400 bin, where R^MF is near zero) | 0.62 (lowest bin), 0.77 to 0.84 |
  | 3000, 3500 | -0.024 to -0.011 | 0.92 to 1.01 | 1.01 to 1.05 |

  So the 4-5 times excess is specific to data cut where the signal is still strong. For lmax = 3000 the linear mean
  field is accurate enough, and at most about 2.5% of R^F. Studies at lmax 500 should not be extrapolated to such cases.
- **Replaced by a finite-phi result** (`MeanFieldFunctional`, default `mf="analytic"`): Cov(phi) is the covariance at
  known phi, so only B modes that cannot be predicted from the measured E count as noise (lensed filters count all of
  them, unlensed filters none). The average of (1/2) ln det Cov over lenses is a functional of the phi power spectrum,
  from two coupled equations with no fitted parameter; its gradient at the power of phi itself is the mean field.
  Simulated / predicted response at L >= 100: 1.00 (0.1 and 0.5 phi_true), 0.98-1.005 (phi_true), 0.96-1.04 (two MAP
  estimates), and it reproduces the flat-sky table above to 0.05
  of the linear response up to lmax 2000 (0.1 at lmax 3000, where R^MF is small). Adding only the lensed power from
  lmax < l <= lmax_unl to the noise gives most of the effect; the rest is that the B data also measure those E modes.
  Derivation in `meanfield.py`.
- **Masked skies** (`mf="hybrid"`): the term added to the Monte Carlo g_MF(0) now uses the same functional, at the mean
  depth of the observed area and with the power of phi per observed area. It used the phi = 0 response at the
  full-sky-averaged depth, i.e. times fsky, although a MAP phi is already confined to the observed area. Simulated /
  model at the MAP estimates of three simulations (flat sky, fsky 0.47, EB, 1.5 muK-arcmin, lmax 500), L = 100-500:
  0.91-1.02. For the former term (first simulation) it was 0.67-0.91, two errors partly cancelling. Below L = 100 the
  simulations are too noisy to tell.
- **Effect on the estimate** (EB, lmax 500, 4 simulations, 30 iterations; correlation with the input, and in brackets
  W = <phi_MAP phi_in> / <phi_in phi_in>):

  | Mean field | L = 100-199 | 200-299 | 300-399 | 400-500 |
  |---|---|---|---|---|
  | none | 0.840 (0.76) | 0.718 (0.67) | 0.528 (0.47) | 0.328 (0.20) |
  | lensed filters | 0.842 (0.76) | 0.722 (0.64) | 0.533 (0.43) | 0.333 (0.20) |
  | unlensed filters, "linear" | 0.846 (0.72) | 0.729 (0.49) | 0.544 (0.28) | 0.339 (0.14) |
  | response calibrated on simulations at the MAP | 0.845 (0.77) | 0.728 (0.61) | 0.540 (0.38) | 0.338 (0.17) |
  | finite-phi, "analytic" | 0.845 (0.77) | 0.728 (0.61) | 0.541 (0.37) | 0.339 (0.16) |

  "analytic" reproduces the calibrated response. "linear" correlates better with the input by 0.001-0.002 (2-11 sigma)
  at L = 60-400: shrinking more than the posterior does helps the correlation slightly, so correlation does not show
  which mean field is right. The gain of "analytic" is the correct posterior and W, not a better map. Correlations above
  L = 30 are highest near iteration 8 and fall by up to 0.005 by iteration 30, while W still rises below L = 300: W
  depends on the number of iterations as well.

## 4. Effective normalization W of the MAP depends on the mean-field treatment

Measured W_L = <phi_MAP phi_in> / <phi_in phi_in> (16 seeds, lmax 500, 8 iterations) against
`IterativeLensing(n_iter=8).W`, the default normalization of `MAPResult.normalized`:

| L bin | 2-9 | 10-29 | 30-59 | 60-99 | 100-199 | 200-299 | 300-399 | 400-500 |
|---|---|---|---|---|---|---|---|---|
| forecast | 0.492 | 0.708 | 0.735 | 0.697 | 0.597 | 0.393 | 0.191 | 0.060 |
| unlensed-filter R^MF | 0.654 | 0.822 | 0.820 | 0.780 | 0.678 | 0.461 | 0.260 | 0.129 |
| lensed-filter R^MF | 0.532 | 0.729 | 0.750 | 0.733 | 0.682 | 0.577 | 0.397 | 0.179 |
| no mean field | 0.505 | 0.706 | 0.731 | 0.718 | 0.676 | 0.594 | 0.428 | 0.190 |

The forecast is off by up to 30% at low L and about 2x where N0 > C^phiphi, and the MAP response changes with the
mean-field model. These numbers are also for lmax 500, where R^MF is up to 5 R^F, and the forecast additionally
assumes that the unobserved E modes above lmax are delensed too.

**The mismatch is a low-lmax problem.** Converged flat-sky EB runs (12 simulations each, 1.4 muK-arcmin polarization
noise, 1' beam, `mf="analytic"`), measured W / forecast W:

| lmax | 100-200 | 200-300 | 300-500 | 500-700 | 700-1000 | 1000-1500 | 1500-2000 |
|---|---|---|---|---|---|---|---|
| 1000 | 1.02 | 1.02 | 1.07 | 1.16 | 1.45 | | |
| 2000 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 1.05 |
| 3000 | 1.01 | 1.00 | 1.00 | 0.99 | 0.97 | 0.97 | 0.98 |

(standard errors about 0.01, 0.02 at lmax 1000, L = 700-1000; forecasts without the B modes from unmeasured E, which
`IterativeLensing` now adds by default: the lmax 1000 ratios at L > 300 become about 1.11, 1.24 and 1.59, while the
forecast of rho^2 = C / (C + N0 + N1), 3-7% too high at L = 300-700 before, now agrees to 1%). W and the noise are thus
separate questions: the MAP filter does not include the residual lensing. TEB at lmax 3000 is the same to 0.01. Any analytic or calibrated W must use the solver's own mean-field treatment (consistent with the
xfail note on `test_slow_flat_map_debias_unbiased` and with simulation calibration, `iterative_map_p7_debias.md`).

## 5. Solver: fixes made, and speed against delensalot

- **Starting inverse Hessian:** L-BFGS started from H0 = (R^F + 1/C^phiphi)^-1 without the curvature R^MF of the
  analytic mean-field term. Where R^MF ~ R^F (deep EB at high L) nearly every full step overshot and was halved.
  H0 now includes R^MF, floored at half of R^F + 1/C^phiphi (solver.py, lensing and curl blocks). At lmax 500 this
  took 10 iterations from 209 s to 106 s, with lower J at every iteration. Checked by finite differences at the MAP:
  the data term's curvature is 0.4-0.8 R^F for L > 100, so at L = 400-500 the total is 9.7e17, against 4.3e17 for the
  old H0 and 1.06e18 for the new one. At the QE start the data term is strongly concave above L = 300, so the first
  step can still overshoot.
- **lmax 2000, 10 iterations** (4 threads, one job at a time, same mean field): qebias 542 s, delensalot 562 s, with the
  same correlation with the input to 0.002 below L = 1500 and 0.270 against 0.266 at L = 1500-2000. The qebias run had
  no rejected steps. Earlier versions took 1381 s against 513 s (2.7x slower): they had rejected steps and a fixed
  Wiener-filter tolerance.
- **Fixed iteration counts:** at lmax 3000 on the flat sky (1 muK-arcmin, two simulations each of EB and TEB), rho^2
  after eight iterations rises by up to 0.005 (band mean) with the step scaling below, and by up to 0.003 more by 30.
- **Missing piece in qebias "whitened":** delensalot runs the same diagonal-preconditioned CG, but its preconditioner
  (`MAP_opfilt_iso_p.pre_op_diag`) extrapolates the inverse noise from lmax to lmax_unl. In qebias `M_iso` it is zero
  there, so the modes lmax < l <= lmax_unl, which lensing couples to the data, are not preconditioned. Test at fixed
  phi (lmax 500, lmax_unl 800; error of E_WF at l = 250-500 against a "delens" solution at tolerance 1e-8):

  | Solver, tolerance 1e-5 | Iterations | Error |
  |---|---|---|
  | "whitened" as it is | 150 (stopped, not converged) | 1e-2 |
  | "whitened", inverse noise extended to lmax_unl | 45 | 2e-4 |
  | "delens" (two operator pairs per iteration) | 22 | 4e-6 |

  At lmax 2000: 25 iterations / 146 s with the extension (213 iterations without it) against 11 / 94 s for "delens",
  which is also more accurate. "delens" therefore stays the right default, and the missing extension does not explain
  the earlier speed difference between the codes. (Two jobs shared the CPU; rely on the iteration counts more than the times.)

  Now in the package (`WienerFilter._get_M_iso_len`; the table is of the prototype), with a stopping rule that also
  bounds |r| / |u|, for warm starts. An earlier version of this note blamed delensalot's stopping rule; that was wrong.
- **qebias methods at lmax 2000 (same phi, tolerance 1e-5):**

  | Method | Iterations | Time |
  |---|---|---|
  | "delens" | 10 | 98 s |
  | "whitened" | 213 | 1060 s |
  | "data" | 238 | 1185 s |

  "delens" is the best of the three.
- **Step length (fixed):** the isotropic H0^-1 is up to about twice too large for deep polarization, so the first step
  was rejected and halved, and later ones overshot. `run` now scales H0^-1 by 1/2 for the first step and then by
  s.y / (y.H0^-1.y) of the last L-BFGS pair, clipped to [0.1, 1]. Full sky, EB, 1.5 muK-arcmin, lmax 1000, 4 threads,
  one job at a time, same mean field ("linear"); the last column is |phi - phi_ref| / |phi_ref| for L = 400-700, with
  phi_ref from 40 qebias iterations (which still changed by 0.014 there over the last 10):

  | After 10 iterations | CG iterations | Time | Distance |
  |---|---|---|---|
  | delensalot | 371 | 361 s | 0.093 |
  | qebias, unscaled H0^-1 | 167 | 277 s | 0.099 |
  | qebias, scaled | 94 | 174 s | 0.103 |

  ("delens" CG iterations take two operator pairs each.) A cg_tol of 1e-4 instead of 1e-5 changed neither the distance
  nor the time. On flat-sky T, EB and TEB cases (lmax 500-2000) the scaling is clearly faster for deep polarization and
  about equal otherwise; for T it can cost one more iteration. Neither code has converged at high L after 10 iterations.

- **Repeated with the package after these changes** (delensalot fd870bb, December 2026; 1.5 muK-arcmin, 1 arcmin, lmax 1000,
  10 iterations, same linear mean field, 4 threads): qebias 131 s with the evaluation at the start (99 CG iterations in the
  run), delensalot 197 s (371). The correlations with the input agree to 0.002 for L >= 30.

## 6. Masked Wiener filter at a lensed phi

`EB`, HEALPix, cut |b| < 20 deg (fsky 0.66), white noise, unlensed CMB to lmax + 300, lenses to lmax, zero starting guess, 2 threads (another
job was running). delensalot: `MAP_opfilt_aniso_p` with the one-stage `diag_cl` chain of its masked example; its multigrid
chain was not tried. qebias: the default (`"dual_fcg"`, ring blocks), tolerance 1e-3. Both solve the same system: delensalot's operator has a relative residual
of 6e-5 and 3e-4 on tight qebias solutions. Error: rms of E_WF relative to that solution.

| case | solver | iterations | time | error, l = 2-30 | l > 30 |
|---|---|---|---|---|---|
| nside 128, lmax 250, 1.5 muK-arcmin, 1' | qebias | 25 | 18 s | 7e-3 | 6e-5 to 8e-5 |
| | delensalot | 160 | 37 s | 1e-2 | 1e-3 to 2e-3 |
| nside 512, lmax 1000, 3 muK-arcmin, 3' | qebias | 13 | 90 s | 2e-2 | 2e-4 to 3e-4 |
| | delensalot | 80 | 111 s | 4e-2 | 1e-3 to 4e-3 |
| | delensalot | 160 | 235 s | 2e-2 | 3e-4 to 9e-4 |

The qebias times include the set-up of the preconditioner, needed once per `MAPLensing`.

## 7. lenspyx

qebias does not import lenspyx (optional `sims` extra). `CurvedLensingOp` calls the ducc0 routines that lenspyx's
`deflection.lensgclm` wraps:

- the two agree to about 1e-11 (`test_curved_vs_lenspyx`) at the same speed;
- qebias also keeps the deflected angles across CG applications, folds in pixel weights, has a single-precision
  preconditioner path, `grad_qd`, and a flat-sky operator.

Recommendation: keep ducc0 direct and lenspyx as test oracle and simulation tool. lenspyx 2.0.52 `wigners` passes
int64 mval/mstart, which ducc0 0.42 refuses, so plancklens responses crash; `delensalot_compare.py` patches it.
