# Plan: map-level iterative (MAP) lensing reconstruction in qebias, curved and flat sky

Status: draft for review. The package already predicts the noise and biases of iterative reconstruction
(`IterativeLensing`: partially delensed N0, response and N1 per step; Legrand & Carron 2022 prescription for N1). This
plan adds the estimator itself, acting on maps, so that simulations can test those predictions and users can run it.

## Scope

- Input: harmonic coefficients (curved: packed alms as `maps.qe_alm`; flat: Fourier grids as `flatsky.maps.qe_flat`) of
  T, E, B (any subset: T, EB or TEB), on the full sky or a periodic flat box, with isotropic beam and noise (the
  `Experiment` model). Masks and anisotropic noise are a later phase (P6), but the interfaces should not preclude them.
- Output: phi_MAP (lensing potential; optionally curl too) per iteration, the Wiener-filtered delensed CMB, and
  diagnostics (gradient norms, CG iterations, step lengths), plus the predicted N0/response per iteration from
  `IterativeLensing` for comparison.
- Same conventions as the rest of the package: spin components and signs of `estimators`, `maps` (curved) and
  `flatsky.maps` (flat); field normalizations of `Reconstruction.normalize`.

## Algorithm (Hirata & Seljak 2003; Carron & Lewis 2017; delensalot)

Posterior for phi given data d = B D(phi) X_unl + n:

    -2 ln P = d^T Cov(phi)^-1 d + ln det Cov(phi) + phi^T C_pp^-1 phi,   Cov(phi) = B D C_unl D^T B^T + N.

The model CMB covariance inside the iterations is that of the residual lensing treated as Gaussian, matching
`IterativeLensing` (C_unl in the strict MAP; the partially delensed spectra in the practical variant used by the
predictions); this choice must be explicit and identical in the predictions and the estimator.

1. Lensing operator D(phi): unlensed coefficients -> lensed maps at the pixels.
   - Curved: deflected positions n' = exp_n(grad phi) (exact geodesic, with the spin-s parallel-transport phase for
     polarization), evaluated with `ducc0.sht.experimental.synthesis_general` at the deflected (theta, phi); the
     adjoint D^T with `adjoint_synthesis_general`. Validate against lenspyx (installed, 2.0.52) to ~1e-6, and the
     adjoint identity <D x, y> = <x, D^T y> to rounding. Option: use lenspyx as an optional backend.
   - Flat: deflection on the periodic box with `ducc0.nufft` (type 2 u2nu for D, type 1 nu2u for D^T) at the
     deflected positions; spin components follow from E/B in Fourier space (no parallel-transport phase).
2. Wiener filter of the delensed CMB: solve (C^-1 + D^T B^T N^-1 B D) X_WF = D^T B^T N^-1 d with conjugate
   gradients, preconditioned by the isotropic diagonal (C^-1 + B^2/N)^-1; tolerance and warm starts across
   iterations.
3. Gradient of the log-posterior: g = g_QD - g_MF - C_pp^-1 phi. g_QD is quadratic in the data: the
   inverse-variance filtered data residual in the lensed frame times the deflected gradient of X_WF (Carron & Lewis
   eq. ...), evaluated with spin-1 SHTs (curved) or FFTs (flat), reusing the leg/spin machinery of `maps.qe_alm` /
   `flatsky.maps.qe_flat` where possible. At phi = 0 it must reduce to the quadratic estimator (the package's
   `quadratic(..., field="lens")` with the corresponding weights) times its normalization: a test.
4. Step: Newton-like with the isotropic curvature H_L^-1 = (1/N0_L^(i) + 1/C^pp_L)^-1, N0^(i) from
   `IterativeLensing` (the natural link to the existing predictions), refined by L-BFGS updates from previous steps.
5. Mean field g_MF(phi_hat): zero by isotropy at phi_hat = 0 for full sky/periodic box, but not at fixed phi_hat != 0.
   Options: (a) Monte Carlo with N_mf simulations per iteration (same seeds across iterations), (b) neglect (state
   the bias), (c) an analytic approximation. Start with (a) and (b) and measure.
6. Curl: optionally fit the curl potential jointly (null test), as the QE curl estimators.

## Validation

- Operators: D vs lenspyx (curved), D vs direct interpolation of band-limited fields (flat), adjoint identities, D at
  phi = 0 equals synthesis.
- First iteration equals the normalized QE (within CG tolerance) for T, EB, TEB.
- Simulations at lmax ~ 500-1000: lensed CMB from `maps.gaussian_alm` + D at higher resolution (or lenspyx); run
  6-10 iterations; compare the power of phi_MAP - phi_in and the cross-correlation coefficient with the
  `IterativeLensing` predictions (N0 per step, the Wiener filter W_L); residual B-mode power after delensing vs the
  predicted residual. Flat vs curved consistency at high L.
- Convergence diagnostics: monotone decrease of -ln P, gradient norm, step length; sensitivity to CG tolerance.

## API sketch

```python
it = qb.IterativeLensing(exp, "EB", n_iter=6)          # predictions and spectra
mapest = qb.iterative.MAPLensing(it, sky="full")        # or sky="flat", box=...
res = mapest.run(tlm, elm, blm, n_iter=6, mf_sims=0)    # res.phi[i], res.xwf, res.info
k = res.normalized("kappa")                            # comparable to it.N0(step=i)
```

## Phases

- P0: lensing operators D, D^T (curved with ducc0; flat with nufft) + tests (adjoint, vs lenspyx).
- P1: Wiener filter (CG) + tests (phi = 0 diagonal case exact; convergence).
- P2: quadratic gradient g_QD + test (first iteration = QE).
- P3: iteration (curvature from IterativeLensing, L-BFGS), stopping rules.
- P4: mean field from simulations.
- P5: simulation validation against IterativeLensing (N0 per step, delensed BB), flat and curved; README section,
  example notebook cell.
- P6 (later): masks and anisotropic noise (CG with pixel-space N^-1), joint curl.

## Costs (rough)

Curved, lmax = 3000: one D or D^T is a non-uniform SHT of ~(2 lmax)^2 points (seconds with ducc0 on 4 threads);
~30-100 CG steps per Wiener filter and 6-10 iterations: tens of minutes. Tests at lmax <= 500 in seconds to minutes.
Flat with nufft: much faster.

## Open questions for review

- Own ducc0 implementation of the curved remapping vs lenspyx as a dependency/back end.
- Which covariance in the Wiener filter (C_unl strictly, or the partially delensed spectra) so that the estimator
  matches the `IterativeLensing` predictions; how delensalot and Carron & Lewis treat this.
- Mean-field strategy and its cost.
- Whether to support the curl jointly from the start.
