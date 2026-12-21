# MAPLensing against delensalot (full-sky isotropic EB): findings

Script: `tests/delensalot_compare.py` (same lenspyx simulation and spectra for both codes; delensalot and plancklens
installed from GitHub, NextGenCMB/delensalot and carronj/plancklens). Default case: 1.5 muK-arcmin polarization,
1 arcmin beam, lmax_unl = lmax + 300, Lmax = lmax, 4 threads. Raw outputs of the runs below were in
`/home/user/runs/mfstudy` (not in the repository).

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
- **Which is better:** 16 simulations at lmax 500, 8 iterations, the same qebias solver with each response. Paired
  differences of the correlation with the input:

  | Responses compared | Difference above L = 10 | Significance |
  |---|---|---|
  | unlensed-filter minus lensed-filter | +0.0015 to +0.0051 | 5-20 sigma |
  | lensed-filter minus none | +0.0007 to +0.0022 | |

  The exact derivative (unlensed filters) is best. Small but consistent.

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
mean-field model. Any analytic or calibrated W must use the solver's own mean-field treatment (consistent with the
xfail note on `test_slow_flat_map_debias_unbiased` and with simulation calibration, `iterative_map_p7_debias.md`).

## 5. Solver: fix made, and why delensalot looks faster

- **Starting inverse Hessian:** L-BFGS started from H0 = (R^F + 1/C^phiphi)^-1 without the curvature R^MF of the
  analytic mean-field term. Where R^MF ~ R^F (deep EB at high L) nearly every full step overshot and was halved.
  H0 now includes R^MF, floored at half of R^F + 1/C^phiphi (solver.py, lensing and curl blocks). At lmax 500 this
  took 10 iterations from 209 s to 106 s, with lower J at every iteration.
- **delensalot is 2.7x faster at lmax 2000** (513 s against 1381 s; no mean field 599 s against 1625 s), because
  it stops CG much earlier:
  - delensalot (`cd_monitors.monitor_basic`) stops on the *unpreconditioned* residual of
    (C^-1 + D^T N^-1 D) x = b relative to the initial residual. That norm is dominated by noise-dominated high l,
    where C^-1 is large and convergence is fast.
  - At the same phi (lmax 1000), its 49 diagonal-preconditioned iterations reach the solution of qebias "delens"
    (27 iterations, about two lensing transform pairs each) to 3e-5 at l < 500, 6e-4 at l = 500-1000.
  - qebias "whitened", the same algorithm as delensalot but stopped on |M r| / |M b| < 1e-5, needs more than 500
    iterations.
  - Our run used about 440 lensing operator pairs against delensalot's 171.
- **qebias methods at lmax 2000 (same phi, tolerance 1e-5):**

  | Method | Iterations | Time |
  |---|---|---|
  | "delens" | 10 | 98 s |
  | "whitened" | 213 | 1060 s |
  | "data" | 238 | 1185 s |

  The auto choice of "delens" for deep isotropic EB is right.
- Open: whether a looser qebias cg_tol (1e-4, 3e-4) keeps the MAP. Runs queued: `cmp1000_pert_q*`.

## 6. lenspyx

qebias does not import lenspyx (optional `sims` extra). `CurvedLensingOp` calls the ducc0 routines that lenspyx's
`deflection.lensgclm` wraps:

- the two agree to about 1e-11 (`test_curved_vs_lenspyx`) at the same speed;
- qebias also keeps the deflected angles across CG applications, folds in pixel weights, has a single-precision
  preconditioner path, `grad_qd`, and a flat-sky operator.

Recommendation: keep ducc0 direct and lenspyx as test oracle and simulation tool. lenspyx 2.0.52 `wigners` passes
int64 mval/mstart, which ducc0 0.42 refuses, so plancklens responses crash; `delensalot_compare.py` patches it.
