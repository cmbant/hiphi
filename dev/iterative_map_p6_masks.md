# Design: Phase P6.1 — Masks and Anisotropic Pixel Noise for `qebias.iterative`

Status: design settled from prototype benchmarks (`agy_scratch/bench_*.py`); ready for phased implementation.

This document specifies the extension of `qebias.iterative` (`operators.py`, `wiener.py`, `meanfield.py`, `solver.py`)
from isotropic harmonic noise on the full sky or periodic flat box to **sky masks, beams/transfer functions, and
anisotropic pixel noise** on both the curved sky (any `ducc0` ring geometry, with first-class constructors for
HEALPix RING and Gauss-Legendre) and the periodic flat box, while keeping the existing isotropic API and numerical
results unchanged.

---

## 1. Data Model, Units, and Pixel Geometries

### 1.1 Forward Model
Pixel-space CMB maps $d$ (temperature $T$ and/or Stokes $Q, U$, in CMB temperature units, e.g. $\mu\text{K}$) are
modelled as
$$d = P B \mathcal{D}(\phi) X + n, \qquad X \sim \mathcal{N}(0, C), \qquad n \sim \mathcal{N}(0, N_{\rm pix}),$$
where:
- $X$ are unlensed harmonic CMB coefficients $(T, E, B)$ to bandlimit $\ell_{\max}^{\rm unl} \ge \ell_{\max}^{\rm dat}$
  with TEB covariance matrix $C_\ell$ (`C` may be singular, e.g. $C_\ell^{BB} = 0$ and $C_0 = C_1 = 0$).
- $\mathcal{D}(\phi)$ is the exact harmonic-to-harmonic lensing operator (`CurvedLensingOp` or `FlatLensingOp`) mapping
  $\ell \le \ell_{\max}^{\rm unl}$ to $\ell \le \ell_{\max}^{\rm dat}$.
- $B$ is a per-multipole beam/transfer function $(B_T(\ell), B_P(\ell))$ acting on $\ell \le \ell_{\max}^{\rm dat}$
  (zero for $\ell < 2$ or outside user cuts; on the flat sky interpolated linearly in $|\mathbf{l}| - \tfrac{1}{2}$
  inside `op.band_dat`, matching `PerMode`).
- $P$ synthesizes harmonic coefficients to data pixels:
  - **Curved sky** (any `ducc0` ring geometry `theta, phi0, nphi, ringstart` with pixel areas `wpix`, in particular
    HEALPix RING via `ducc0.healpix.Healpix_Base(nside, "RING")` with $\Omega_p = 4\pi/N_{\rm pix}$ and
    Gauss-Legendre via `maps.GLGrid` with $\Omega_p = w_p$):
    $$T_p = \sum_{\ell m} T_{\ell m} Y_{\ell m}(\hat n_p), \qquad (Q + iU)_p = -\sum_{\ell m} (E_{\ell m} + iB_{\ell m})\,{}_{+2}Y_{\ell m}(\hat n_p),$$
    via `ducc0.sht.synthesis(..., spin=0|2)`.
  - **Flat periodic box** ($n \times n$ pixels of side $\Delta x = \mathrm{box}/n$, pixel area $\Omega_p = \Delta x^2$):
    $$T(\mathbf{x}_p) = \frac{1}{\mathrm{box}^2}\sum_{\mathbf{l}} T(\mathbf{l}) e^{i\mathbf{l}\cdot\mathbf{x}_p}, \qquad (Q + iU)(\mathbf{x}_p) = \frac{1}{\mathrm{box}^2}\sum_{\mathbf{l}} (E(\mathbf{l}) + iB(\mathbf{l})) e^{2i\varphi_l} e^{i\mathbf{l}\cdot\mathbf{x}_p},$$
    via `ducc0.fft.c2c` (matching `FlatLensingOp` and `flatsky.maps`).
- $N_{\rm pix}^{-1}$ is the pixel-space inverse noise covariance (units $\mu\text{K}^{-2}$):
  - For uniform white noise of spectrum $N_0 = (\Delta \cdot \mathrm{arcmin})^2$ ($\mu\text{K}^2\,\mathrm{sr}$) on pixels
    of area $\Omega_p$ ($\mathrm{sr}$), pixel noise variance is $\sigma_p^2 = N_0 / \Omega_p$ ($\mu\text{K}^2$) and
    $$(N_{\rm pix}^{-1})_p = \frac{1}{\sigma_p^2} = \frac{\Omega_p}{N_0} \quad [\mu\text{K}^{-2}].$$
  - Masked pixels have $(N_{\rm pix}^{-1})_p = 0$ (both sharp binary masks and smoothly apodized inverse-variance maps
    are supported without ever dividing by $N_{\rm pix}^{-1}$).
  - For polarization, `ninv_P` accepts:
    1. a single array of shape `(npix,)` or `(n, n)` (isotropic per pixel: $N_{QQ}^{-1} = N_{UU}^{-1} = \texttt{ninv\_P}$,
       $N_{QU}^{-1} = 0$),
    2. a 2-tuple `(ninv_Q, ninv_U)` (diagonal unequal $Q, U$ weights), or
    3. a 3-tuple `(ninv_QQ, ninv_QU, ninv_UU)` (full per-pixel $2\times 2$ symmetric PSD Stokes inverse noise, with
       $N_{QQ}^{-1} \ge 0$, $N_{UU}^{-1} \ge 0$, $N_{QQ}^{-1} N_{UU}^{-1} \ge (N_{QU}^{-1})^2$ validated at construction).

### 1.2 Exact Inner Products and Adjoints
With the plain Euclidean pixel inner product $\langle m_1, m_2 \rangle_{\rm pix} = \sum_p m_{1,p} m_{2,p}$ and the
existing real-field harmonic inner products `alm_dot` (curved) and `flat_dot` (flat):
- **Curved sky:** $P^\dagger$ is `ducc0.sht.adjoint_synthesis(..., spin=0|2)` with **no** extra pixel-area factor
  (the pixel area $\Omega_p$ already resides in $N_{\rm pix}^{-1} = \Omega_p / N_0$).
- **Flat box:** $P^\dagger$ is `ducc0.fft.c2c(..., forward=True)` with **no** extra $\Delta x^2$ factor (and
  `op._eb_from_p` for spin 2).
- **Exact isotropic regression:** When $N_{\rm pix}^{-1} = \Omega_p / N_0$ is uniform and unmasked on a Gauss-Legendre
  grid of `band >= 2 * lmax_dat` or on an $n \times n$ flat periodic box,
  $$B^\dagger P^\dagger N_{\rm pix}^{-1} P B = \mathrm{diag}\!\left(\frac{B_\ell^2}{N_0}\right) = \mathcal{N}_{\rm iso}^{-1}$$
  holds to machine precision ($\sim 10^{-15}$). Measured in `agy_scratch/bench_p6_design.py`:
  - HEALPix (`nside=256, lmax=500, TEB`): $P B$ adjoint error `5.56e-15`; $B^\dagger P^\dagger N_{\rm pix}^{-1} P B$
    symmetry error `6.39e-14`; wall time `77.2 ms` (3 threads).
  - Gauss-Legendre (`band=1000, lmax=500, TEB`): wall time `36.0 ms` (3 threads).
  - Flat box (`n=128, lmax=500, TEB`): masked adjoint error `0.00e+00`, uniform-noise regression error `5.59e-16`;
    wall time `1.33 ms` (3 threads).

---

## 2. Noise-Model Interface (`qebias/src/qebias/iterative/noise.py`)

We introduce a small `NoiseModel` interface with three concrete implementations:

| Class | Data space | Input data to `MAPLensing.run` | `is_isotropic` |
|---|---|---|---|
| `IsotropicNoise` | harmonic `dat` | beam-deconvolved `(tlm, elm, blm)` or `(T, E, B)` | `True` |
| `CurvedPixelNoise` | sphere pixels | pixel maps `T` and/or `Q, U` (`(npix,)`) | `False` |
| `FlatPixelNoise` | flat box pixels | pixel maps `T` and/or `Q, U` (`(n, n)`) | `False` |

Required methods and attributes on every `NoiseModel`:
- `fields`: `"T"`, `"EB"`, or `"TEB"`; `is_isotropic: bool`; `fsky: float` ($= 1$ for isotropic; effective observed sky
  fraction for pixel noise).
- `prepare_data(*args)` / `prepare_data(t=None, q=None, u=None, e=None, b=None)`: validates shape & finiteness and
  packs the active fields into the noise model's native data representation `d`.
- `apply_Ninv(x)`: applies the effective harmonic inverse-noise operator
  $\mathcal{N}_{\rm eff}^{-1} = B^\dagger P^\dagger N_{\rm pix}^{-1} P B$ (harmonic `dat` $\to$ harmonic `dat`).
- `data_to_harm(d)`: applies $B^\dagger P^\dagger N_{\rm pix}^{-1} d$ (data space $\to$ harmonic `dat`).
- `signal_to_data(x_dat)`: applies $P B x_{\rm dat}$ (harmonic `dat` $\to$ data space; identity for `IsotropicNoise`).
- `residual_xbar(d, Dx)`: computes $\bar X = B^\dagger P^\dagger N_{\rm pix}^{-1}(d - P B \mathcal{D} X_{\rm WF})$
  (and returns `(xbar, r_ninv_r)` where `r_ninv_r` $= r_{\rm pix}^\dagger N_{\rm pix}^{-1} r_{\rm pix}$ for the
  cancellation-free objective below).
- `data_quad(d, xbar, r_ninv_r=None, u=None)`: returns $\frac{1}{2} d^\dagger \mathrm{Cov}(\phi)^{-1} d$.
- `mean_Ninv_spec(mode="full"|"obs")`: returns an effective `(lmax_dat + 1, 3, 3)` isotropic inverse-noise spectrum:
  - `mode="full"`: $B_\ell^2 \cdot \frac{1}{\Omega_{\rm tot}}\sum_p N_{{\rm pix}, p}^{-1}$ (exact harmonic-space diagonal
    average of $B^\dagger P^\dagger N_{\rm pix}^{-1} P B$; used for the isotropic preconditioner and $R^{\rm MF}_{\rm full}$).
  - `mode="obs"`: $B_\ell^2 \cdot \frac{\sum_{p\in\rm obs} N_{{\rm pix}, p}^{-1}}{\sum_{p\in\rm obs} \Omega_p}$ (the
    observed-sky inverse noise density; used for `H0inv` and QE normalization so the estimate does not overshoot by
    $1/f_{\rm sky}$ inside the observed region).
- `simulate_noise(rng)`: draws a noise realization $n \sim \mathcal{N}(0, N_{\rm pix})$ in data space (zero in masked
  pixels; exact $2\times 2$ eigen-factorization when `ninv_P` is a 3-tuple).

Convenience constructors on `CurvedPixelNoise`:
- `CurvedPixelNoise.healpix(nside, lmax_dat, ninv_T=None, ninv_P=None, beam_T=None, beam_P=None, fields="TEB", nthreads=None)`
- `CurvedPixelNoise.gl(band, lmax_dat, ninv_T=None, ninv_P=None, beam_T=None, beam_P=None, fields="TEB", nthreads=None)`
- `CurvedPixelNoise(geom, lmax_dat, ..., wpix=None)` for any custom `ducc0` ring geometry.

And helper `gaussian_beam(fwhm_arcmin, lmax, lmin=2)` returning $\exp(-\tfrac{1}{2}\ell(\ell+1)\sigma_b^2)$ zeroed
below `lmin`.

---

## 3. Wiener Filter, Variational Objective, and Preconditioners (`wiener.py`)

### 3.1 Whitened System and Variational Objective
With $\mathcal{M}(\phi) = P B \mathcal{D}(\phi)$ and $X_{\rm WF} = C^{1/2} u$ ($S = C^{1/2}$ symmetric PSD square root):
$$\underbrace{\left(I + S \mathcal{D}(\phi)^\dagger \mathcal{N}_{\rm eff}^{-1} \mathcal{D}(\phi) S\right)}_{A(\phi)} u = S \mathcal{D}(\phi)^\dagger \tilde d, \qquad \tilde d = B^\dagger P^\dagger N_{\rm pix}^{-1} d.$$
From the converged $u$, compute the pixel residual $r_{\rm pix} = d - P B \mathcal{D}(\phi) X_{\rm WF}$, from which:
$$\bar X = B^\dagger P^\dagger N_{\rm pix}^{-1} r_{\rm pix}, \qquad g^{\rm QD}(\phi) = \nabla_\phi \langle \bar X, \mathcal{D}(\phi) X_{\rm WF}\rangle\big|_{\bar X, X_{\rm WF}\text{ fixed}}.$$

**Cancellation-free variational data objective (departure from naive $\frac{1}{2}\langle d, N_{\rm pix}^{-1} r_{\rm pix}\rangle$):**
Using $u = S \mathcal{M}^\dagger N_{\rm pix}^{-1} r_{\rm pix}$ at the Wiener solution,
$$\frac{1}{2} d^\dagger \mathrm{Cov}(\phi)^{-1} d = \frac{1}{2} r_{\rm pix}^\dagger N_{\rm pix}^{-1} r_{\rm pix} + \frac{1}{2} \|u\|^2.$$
Both terms are strictly non-negative (avoiding catastrophic cancellation when $C/N \gg 1$), and because
$F(u, \phi) = \frac{1}{2}\|N_{\rm pix}^{-1/2}(d - \mathcal{M}(\phi) S u)\|^2 + \frac{1}{2}\|u\|^2$ is stationary at
$u = u_{\rm WF}(\phi)$, any CG error $\delta u$ perturbs $J$ only at **second order** $O(\|\delta u\|^2)$ rather than
first order (envelope theorem; Carron & Lewis 2017, Sec. II.A). For `IsotropicNoise`, `data_quad` retains the exact
existing `0.5 * sum(op.dot(a, b) for a, b in zip(d, xbar))` so isotropic results are unchanged bit-for-bit.

### 3.2 Which `cg_method` Options Apply Under Masks?
- **`IsotropicNoise`:** All three existing methods (`"whitened"`, `"data"`, `"delens"`, and `"auto"`) remain completely
  unchanged.
- **Pixel noise (`CurvedPixelNoise`, `FlatPixelNoise`):**
  - Only **`"whitened"`** applies (`"auto"` selects `"whitened"` automatically; explicitly requesting `"data"` or
    `"delens"` with pixel noise raises a `ValueError` explaining why).
  - *Why we do NOT add a pixel-space `"data"` or `"delens"` CG solver:*
    1. Harmonic `"data"` and `"delens"` require harmonic-diagonal $N = \mathrm{pinv}(N^{-1})$, which does not exist
       with pixel masks or inhomogeneous noise.
    2. We prototyped the noise-whitened pixel-space dual $(I + W \mathcal{M} C \mathcal{M}^\dagger W) y = W d$
       ($W = N_{\rm pix}^{-1/2}$) with both an isotropic Woodbury preconditioner
       $M_y = I - K_0 (I + S_{\rm len}\mathcal{N}_{\max}^{-1}S_{\rm len})^{-1} K_0^\dagger$ and a delensing Woodbury
       preconditioner in `agy_scratch/bench_precond.py`. On **unmasked** sharp-cut skies (`dT=1.5 T, fwhm=5', lmax=400`),
       pixel Woodbury converged in 3 iterations vs >1000 for whitened; however, **under a mask**, the mask-boundary
       term $\Pi \tilde K (I+Q)^{-1}(\tilde K^\dagger \Pi_{\rm mask}\tilde K)\tilde K^\dagger \Pi$ still has condition
       number $O(C_\ell/N)$ (stalling at 200 iterations with residual `0.07–0.50` for $T$ and `2e-3` for deep $EB$),
       while losing the $C^{BB}=0$ `GRAD_ONLY` sparsity and doubling pixel-space vector size.
    3. Realistic pixel-space CMB maps are beam-limited (the beam rolls off signal before $\ell_{\max}^{\rm dat}$),
       avoiding the sharp-cut $\ell_{\max}^{\rm unl} > \ell_{\max}^{\rm dat}$ high-S/N pathology of `"whitened"`.

### 3.3 Preconditioners for Masked `"whitened"` CG
Prototype benchmarks (`bench_p6_design.py`, `bench_mg.py`, `bench_mpix.py`, `bench_twolevel.py`) evaluated five
preconditioners: isotropic harmonic diagonal (`full` vs `obs` mean), pixel-space diagonal (`pix+iso`), multiplicative
V-cycle multigrid, recursive nested-CG `qcinv` multigrid (Smith, Zahn & Doré 2007 App. A; Carron & Lewis 2017 Sec.
III.A), and a strictly linear SPD two-level exact-coarse-Cholesky + isotropic-high-$\ell$ preconditioner (`twolevel`).

Key findings from those measurements:
1. **Sky-averaged (`full`) beats observed-averaged (`obs`)** for `M_iso` across every masked test (`bench_p6_design.py`,
   e.g. flat `dT=6.0 EB`: 102 vs 125 iterations; curved `dT=6.0 EB` residual at 200 iters: `1.5e-5` vs `6.6e-5`),
   because `mean_Ninv_spec("full")` equals the exact $m$-averaged harmonic diagonal of $B^\dagger P^\dagger N_{\rm pix}^{-1} P B$.
2. **Recursive multi-level nested CG (`qcinv`)** works well when tuned to a specific beam/noise profile (cutting flat
   `dT=6.0 EB` from 81 to 21–33 outer iterations), **but** has unbounded worst-case inner-iteration cost when multiple
   levels fail to converge under extreme $C/N$ (observed hanging when 3 levels × 40 inner iterations multiplied out).
3. **Two-level exact coarse Cholesky + isotropic high-$\ell$ (`prec="twolevel"`):**
   $$M_{\rm 2lvl}(r) = \begin{pmatrix} A_{0, \le \ell_c}^{-1} r_{\le \ell_c} \\ M_{{\rm iso}, >\ell_c} r_{>\ell_c} \end{pmatrix}$$
   where $A_{0, \le \ell_c} = I + S_{\le \ell_c} \mathcal{N}_{\rm eff, coarse}^{-1} S_{\le \ell_c}$ is assembled once on
   a degraded coarse grid (coarse HEALPix with $2\,N_{\rm side, c} \ge \ell_c$ by summing child pixel $N_{\rm pix}^{-1}$,
   or block-summed flat grid) and Cholesky-factored at setup:
   - **Strictly linear and SPD** (symmetry error $< 10^{-15}$): works with standard PCG (no FCG overhead or tuning).
   - **Tiny, bounded cost:** with default `chol_max = 400` ($\ell_c \approx 18$ for 1 active signal field, $\approx 12$
     for 2 active fields on curved sky; up to $\ell_c \approx 100\text{–}150$ on small flat boxes), setup takes
     `140–350 ms` once and each `cho_solve` inside CG takes `< 0.1 ms` (zero extra SHTs/FFTs!).
   - **Measured speedup (`bench_twolevel.py`):** on masked + 4× anisotropic curved HEALPix (`nside=256, lmax=300, EB, dT=6`),
     cuts CG iterations from `120` to `80` and wall time from `19.5 s` to `12.8 s` (**34% faster**, 187 ms setup).
   - **Exact regression:** on an unmasked uniform sky, $A_{0, \le \ell_c}$ is diagonal and equals $M_{\rm iso}^{-1}$
     identically (1 CG iteration at $\phi = 0$).
4. **Pixel-space + isotropic additive preconditioner (`prec="pix"`):**
   On `EB` with anisotropic noise and sharp masks (`bench_mpix.py`), combining a pixel-space inverse-noise diagonal in
   the unwhitened frame with `M_iso` cut iterations by ~40% (`47 -> 28` and `131 -> 82` for flat `EB`), at the cost of
   one extra $P, P^\dagger$ per CG step (cheap on flat sky, moderate on curved sky). However, on high-S/N `T` it was
   slightly slower than `iso`.

**Settled preconditioner interface (`WienerFilter(..., prec="auto")`):**
- `prec="iso"`: diagonal $M_{\rm iso} = (I + S \bar{\mathcal{N}}_{\rm full}^{-1} S)^{-1}$.
- `prec="twolevel"`: exact coarse Cholesky on $\ell \le \ell_c$ (`chol_max=400`) + $M_{\rm iso}$ on $\ell > \ell_c$
  (for `IsotropicNoise`, falls back to `"iso"` automatically).
- `prec="auto"` (default): `"iso"` for `IsotropicNoise`, `"twolevel"` for pixel noise (when $N_{\rm pix}^{-1}$ is
  non-uniform or masked; `"iso"` if uniform and unmasked).
- **Important practical note:** For `CurvedLensingOp`, when $C_\ell^{BB} \equiv 0$, $u_B \equiv 0$ identically, so we
  also pass `grad_only_P=True` inside `WienerFilter` (using `ducc0` `mode="GRAD_ONLY"` on spin-2 `synthesis_general`
  and `adjoint_synthesis_general` where $B_{\rm unl} = 0$, saving ~15–20% per CG step on `EB`/`TEB`).

---

## 4. Mean Field Under Masks and Anisotropic Noise (`meanfield.py`)

### 4.1 What the Literature Does (Checked Citations)
- **Carron & Lewis (2017, Phys. Rev. D 96, 063510, arXiv:1704.08230, Sec. III.C & App. B.2):**
  The exact mean field is $g^{\rm MF}(\phi) = \nabla_\phi(\tfrac{1}{2}\ln\det\mathrm{Cov}(\phi)) =
  \mathrm{Tr}(\mathrm{Cov}^{-1}(\partial_\phi\mathcal{M}) C \mathcal{M}^\dagger)$. Rather than averaging the standard
  quadratic gradient on full signal+noise simulations $d = \mathcal{M} X + n$, Carron & Lewis show that evaluating the
  quadratic gradient with the **true unlensed realization $X$** on the second leg and **noiseless simulated data**
  $d_{\rm sig} = \mathcal{M}(\phi) X$ on the first leg,
  $$\hat g^{\rm MF}_{\rm sig}(\phi; X) = g^{\rm QD}\!\left(\phi;\, \bar X(\mathcal{M}(\phi) X),\, X\right), \qquad X \sim \mathcal{N}(0, C),$$
  has the **exact** expectation $\langle \hat g^{\rm MF}_{\rm sig}(\phi; X) \rangle = g^{\rm MF}(\phi)$ for any $\phi$,
  any mask, any anisotropic noise, and singular $C$ ($C^{BB} = 0$), while completely eliminating the large $B$-mode
  noise scatter ($n_B \times E$). They further reduce Monte Carlo variance by subtracting an isotropic control variate
  evaluated with the same random phases $X$, whose expectation vanishes identically at $\phi = 0$.
- **Legrand & Carron (2022, Phys. Rev. D 105, 123519, arXiv:2112.05764, Sec. II.B) and Belkner et al. (2023,
  `delensalot`, arXiv:2310.06729):**
  Evaluating a fresh Monte Carlo mean field at every MAP iteration multiplies the cost by $(1 + N_{\rm mf})$. In
  practice `delensalot` computes the dominant $\phi = 0$ mask/anisotropy mean field $g^{\rm MF}(0)$ once from an
  ensemble of simulations (reusable across data realizations) and subtracts it as a constant across iterations.
  However, as established in `qebias`'s isotropic validation (`fullsky_biases.tex`, Sec. "Iterative reconstruction from
  maps"), omitting the $\phi$-dependent mean-field response $g^{\rm MF}(\phi) - g^{\rm MF}(0) \approx R^{\rm MF}\phi$
  biases the MAP amplitude low by ~15–20% for $T$ and ~1–5% for $EB$.

### 4.2 Dense-Matrix Verification (`agy_scratch/bench_precond.py` & `bench_mg.py`)
On a masked sphere (`ld=6, lu=8, Lmax=4, EB, C^BB=0, f_sky=0.791`) compared against exact dense `slogdet` derivatives:

| Estimator / Approximation | Metric | Measured Result |
|---|---|---|
| Naive MC `std` ($d = \mathcal{M}X + n$, legs $\bar X, X_{\rm WF}$) | single-sim RMS / $\|g^{\rm MF}(0)\|$ | `5.72` (baseline) |
| Signal-only MC `sig` (Carron & Lewis B4: $d = \mathcal{M}X$, legs $\bar X, X$) | single-sim RMS / $\|g^{\rm MF}(0)\|$ | `3.54` (**2.6×** lower variance) |
| Noise-only MC `noi` (Carron & Lewis B6: $d = n$, legs $\tilde n, X_{\rm WF}$) | single-sim RMS / $\|g^{\rm MF}(0)\|$ | `3.13` (**3.3×** lower variance) |
| **Signal-only + isotropic CV `sig_cv`** ($\bar X - f_{\rm sky}\bar X_{\rm iso}$, leg $X$) | single-sim RMS / $\|g^{\rm MF}(0)\|$ | **`1.63`** (**12.3×** lower variance; **0** at $f_{\rm sky}=1$!) |
| $\Delta g^{\rm MF} = g^{\rm MF}(\phi) - g^{\rm MF}(0)$ vs $R^{\rm MF}_{\rm full}\phi$ | correlation / rel. error | **`0.9930`** / `0.166` (vs `0.468` for $R^{\rm MF}_{\rm obs}\phi$) |

The isotropic control variate $\bar X_{\rm iso}(X) = F_{0, \rm obs} X$ weighted by $\alpha = f_{\rm sky, eff} =
\bar w_{\rm full}/\bar w_{\rm obs}$ has exact expectation $\langle g^{\rm QD}(0; \alpha \bar X_{\rm iso}(X), X)\rangle = 0$
(by statistical isotropy at $\phi = 0$), minimizes interior+masked residual variance, and vanishes **identically** with
zero Monte Carlo noise on an unmasked uniform sky.

### 4.3 Supported Mean-Field Modes in `MAPLensing`
We support five explicit `mf` settings (`mf="auto"` default):
1. **`mf="analytic"`** (selected by `"auto"` for `IsotropicNoise`; unchanged): $g^{\rm MF}(\phi) = R^{\rm MF}\phi$.
2. **`mf="hybrid"`** (selected by `"auto"` for pixel noise):
   $$g^{\rm MF}(\phi) = \hat g^{\rm MF}_{\rm MC}(0) + R^{\rm MF}_{\rm full}\,\phi,$$
   where $\hat g^{\rm MF}_{\rm MC}(0)$ is computed **once** at $\phi = 0$ via `mc_mean_field(..., method="sig_cv")` (or
   supplied precomputed via `mf0=` so it can be reused across simulations), and $R^{\rm MF}_{\rm full}$ is the analytic
   isotropic response evaluated at `noise.mean_Ninv_spec("full")`.
   - **Exact scalar surrogate objective:**
     $$\mathcal{J}(\phi) = \frac{1}{2} d^\dagger \mathrm{Cov}(\phi)^{-1} d - \langle \hat g^{\rm MF}_{\rm MC}(0), \phi\rangle + \frac{1}{2}\langle \phi, (R^{\rm MF}_{\rm full} + C_{\phi\phi}^{-1})\phi\rangle,$$
     whose gradient is identically $-g^{\rm tot}(\phi)$, preserving Armijo backtracking line search and clean L-BFGS.
   - **Cost:** $N_{\rm mf}$ Wiener filters at $\phi = 0$ (where $\mathcal{D}(0) = I$, so NO lensing transforms $\mathcal{D}$
     are called — only cheap $P, P^\dagger$ SHTs/FFTs, **4–10× faster** than lensed Wiener filters!), plus **zero** extra
     CG solves during L-BFGS!
   - **MC noise:** With `sig_cv` and $N_{\rm mf} = 16\text{–}40$ sims, the residual MC noise in $\hat g^{\rm MF}_{\rm MC}(0)$
     is $\lesssim N_0 / (12 N_{\rm mf}) \ll N_0$ in the observed region.
3. **`mf="mc"`** (exact $\phi$-dependent Monte Carlo at every iteration with common random numbers):
   Draws $N_{\rm mf}$ fixed unlensed skies $X_k \sim \mathcal{N}(0, C)$ (seeded by `mf_seed`), warm-starts each sim's CG
   solution $u_k$ across outer iterations, and evaluates $\hat g^{\rm MF}_{\rm sig}(\phi)$ at each trial $\phi$.
   Because $\frac{1}{2}\ln\det\mathrm{Cov}(\phi)$ has no cheap scalar value, L-BFGS uses gradient-based step acceptance
   (attempting $\alpha = 1$, accepting when $\|g^{\rm tot}\|_{H_0^{-1}}$ decreases or backtracking along $-H_0^{-1}g$ if
   it grows). Also exposes `mc_mean_field(...)` directly for standalone validation against analytic $R^{\rm MF}\phi$ in
   the isotropic case (where `method="sig"` or `"std"` with $\phi=0$ control variate confirms unbiased agreement).
4. **`mf="mc0"`** (constant $\phi = 0$ MC mean field only, as in baseline `delensalot`, for diagnostics):
   $g^{\rm MF}(\phi) = \hat g^{\rm MF}_{\rm MC}(0)$, with scalar surrogate $\mathcal{J}(\phi) = \frac{1}{2}d^\dagger\mathrm{Cov}^{-1}d - \langle \hat g^{\rm MF}_{\rm MC}(0), \phi\rangle + \frac{1}{2}\langle \phi, C_{\phi\phi}^{-1}\phi\rangle$.
5. **`mf="none"`** (unchanged): $g^{\rm MF} = 0$.

### 4.4 Masked QE Starting Point and `H0inv`
- For `IsotropicNoise`: `qe_start` and `H0inv` are completely unchanged.
- For pixel noise:
  - `H0inv` uses `RF_obs` computed at `noise.mean_Ninv_spec("obs")` (the noise density inside the observed region), so
    inside the observed sky the initial L-BFGS curvature matches the local Fisher information without $1/f_{\rm sky}$
    overshoot.
  - `qe_start` solves the $\phi = 0$ masked Wiener filter with **lensed** covariance $C^{\rm len}$ (using $C^{\rm grad}$
    or $C^{\rm len}$ on the gradient leg via `x_w = C_resp xbar_len`, matching `rec0`), subtracts the masked QE mean
    field $\hat g^{\rm MF, len}_{\rm MC}(0)$ (computed with `sig_cv` at $\phi = 0$ using $C^{\rm len}$, or passed via
    `mf_qe=`, zero when `mf="none"`), and multiplies by the observed-sky Wiener normalization
    $\frac{C_L^{\phi\phi}}{C_L^{\phi\phi} + N_{0,L}^{\rm obs}} \frac{1}{R_L^{\rm obs}}$.
  - Note: because $\mathcal{D}(0) = I$ at $\phi = 0$, the $\phi = 0$ Wiener filter for both `qe_start` and `mc_mean_field`
    at $\phi = 0$ skips $\mathcal{D}, \mathcal{D}^\dagger$ entirely (`op.forward`/`adjoint` are never called!), making
    masked QE and $\phi=0$ mean-field simulations 4–10× faster than lensed iterations!

---

## 5. Departures from the Initial Sketch (and Why)

1. **Preconditioner:** Rather than a full multi-level recursive `qcinv` nested-CG chain (which risked inner-iteration
   blowups under extreme $C/N$), we adopt a **strictly linear SPD two-level preconditioner** (exact coarse Cholesky on
   $\ell \le \ell_c$ + sky-averaged isotropic diagonal on $\ell > \ell_c$). It has tiny bounded cost (`< 0.1 ms` per CG
   step, `~0.2 s` one-time setup), works with standard PCG, and gave a 34% wall-time speedup on masked curved `EB`.
2. **Variational data objective:** Instead of $\frac{1}{2}\langle d, N_{\rm pix}^{-1} r_{\rm pix}\rangle$, pixel-noise
   `data_quad` uses $\frac{1}{2}(r_{\rm pix}^\dagger N_{\rm pix}^{-1} r_{\rm pix} + \|u\|^2)$, which is strictly
   non-negative (no high-S/N cancellation) and second-order accurate in the CG residual $\delta u$.
3. **Mean field default (`mf="hybrid"`):** Instead of either full per-iteration MC (expensive by $(1+N_{\rm mf})\times$,
   no scalar $J$) or pure constant $g^{\rm MF}(0)$ (misses the 1–5% $EB$ / 15–20% $T$ $\phi$-dependent response), the
   default for pixel noise is $g^{\rm MF}(0)_{\rm MC} + R^{\rm MF}_{\rm full}\phi$ using Carron & Lewis (2017)
   signal-only MC with an $f_{\rm sky}$-weighted isotropic control variate (`sig_cv`, 12× variance reduction, zero
   variance on unmasked skies). Full per-iteration `mf="mc"` and constant `mf="mc0"` remain available explicitly.
4. **Fast $\phi = 0$ path for pixel noise:** At $\phi = 0$, $\mathcal{D}(0) = I$ so CG only runs $P, P^\dagger$ (no
   non-uniform transforms $\mathcal{D}, \mathcal{D}^\dagger$), speeding up `qe_start` and $\phi = 0$ mean-field
   ensembles by 4–10×.
5. **General Stokes polarization pixel noise:** `ninv_P` accepts scalar-per-pixel, `(ninv_Q, ninv_U)`, or full $2\times 2$
   `(ninv_QQ, ninv_QU, ninv_UU)` at negligible code complexity (~15 lines).

---

## 6. Measured Costs and Projected Runtime

Measured on this machine (`OMP_NUM_THREADS=3`, `ducc0 0.42.0`, `epsilon=1e-6`):

| Operation | Configuration | Measured time (3 thr) |
|---|---|---|
| `CurvedPixelNoise.apply_Ninv` ($P^\dagger N_{\rm pix}^{-1} P$) | HEALPix `nside=256`, `lmax=500`, TEB | `77.2 ms` |
| `CurvedPixelNoise.apply_Ninv` | GL `band=1000`, `lmax=500`, TEB | `36.0 ms` |
| `FlatPixelNoise.apply_Ninv` | Flat `n=128`, `lmax=500`, TEB | `1.33 ms` |
| Two-level coarse Cholesky setup (`lc=18, m=357`) | Curved HEALPix `nside=256`, EB/T | `141–347 ms` |
| Masked lensed Wiener filter (`tol=1e-5`, cold start, `twolevel`) | Curved HEALPix `nside=256`, `lmax=300`, `EB`, `dT=6` | `12.8 s` (80 CG iters) |
| Masked lensed Wiener filter (`tol=1e-5`, cold start, `iso`) | Flat `n=128`, `lmax=400`, `EB`, `dT=6` | `0.40–0.58 s` (80–102 iters) |

Projected end-to-end masked `EB` reconstruction (`mf="hybrid"`, $N_{\rm mf} = 20$ $\phi = 0$ sims, 6 L-BFGS steps with
warm starts cutting CG by ~2×):
- **Flat sky** (`n=128, box=15 deg, lmax=400–600, EB`): ~2–4 s for 20 $\phi=0$ MF sims + ~3–5 s for 6 L-BFGS steps
  $\approx$ **5–10 s total**.
- **Curved sky** (HEALPix `nside=256` or GL, `lmax=300–400, EB`): ~15–25 s for 20 $\phi=0$ MF sims (no lensing
  transforms!) + ~30–50 s for 6 L-BFGS steps $\approx$ **~1 min total**.

---

## 7. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Sharp high-S/N harmonic cut (`SNR_cut >> 30`) with `lmax_unl > lmax_dat` in pixel mode | Slow `"whitened"` CG convergence | Document beam-limited expectation; emit CG non-convergence warning; allow `lmax_unl = lmax_dat` or larger `cg_maxiter`; keep `prec="twolevel"` default. |
| Large $\ell_c$ making dense Cholesky setup slow | Slow `__init__` | Cap `chol_max = 400` modes (setup `< 0.35 s`) and degrade onto a coarse grid (`nside_c` / block-summed flat grid). |
| MC mean-field noise biasing reconstructed $\phi$ when $N_{\rm mf}$ is too small | Noisy $g^{\rm MF}(0)$ | Default to `sig_cv` (12× variance reduction, zero variance when unmasked); allow passing cached `mf0` / `mf_qe` computed with large $N_{\rm mf}$ across realizations. |
| Regressions in existing isotropic API or numerical results | Breaks existing users/tests | `IsotropicNoise` wraps the exact existing `PerMode` / `Ninv` code paths; all 27 existing iterative tests plus explicit uniform-pixel-vs-isotropic regression tests verify exact agreement. |
| High-S/N $B$-mode overshoot when `qe_start` omits masked QE mean field | Bad starting point $\phi^{(1)}$ | Subtract $\hat g^{\rm MF, len}_{\rm MC}(0)$ in masked `qe_start` and normalize by `obs`-sky response. |

---

## 8. Phased Implementation and Test Plan

1. **Phase A — Noise models (`iterative/noise.py`):** Implement `IsotropicNoise`, `CurvedPixelNoise` (HEALPix, GL,
   general ring), `FlatPixelNoise`, `gaussian_beam`.
   *Tests:* Adjointness of $P B$ and symmetry of $B^\dagger P^\dagger N_{\rm pix}^{-1} P B$ to $< 10^{-13}$ for HEALPix,
   GL, flat, scalar & $2\times 2$ Stokes `ninv_P`; exact uniform-noise regression to `IsotropicNoise` on GL and flat
   ($< 10^{-13}$); `simulate_noise` sample covariance check.
2. **Phase B — Masked Wiener filter & preconditioner (`iterative/wiener.py`, `operators.py`):** Add `NoiseModel` support
   to `WienerFilter`, fast $\phi=0$ masked CG (skipping $\mathcal{D}, \mathcal{D}^\dagger$), `prec="iso"|"twolevel"|"auto"`,
   and `grad_only_P` in `CurvedLensingOp`.
   *Tests:* Exact isotropic regression (`WienerFilter` with `IsotropicNoise` and with uniform GL/flat `PixelNoise`
   matches existing output to $< 10^{-12}$); dense-matrix comparison on small masked curved & flat problems to
   $< 10^{-9}$; symmetry and speedup check of `prec="twolevel"`; variational objective identity check.
3. **Phase C — Monte Carlo & hybrid mean field (`iterative/meanfield.py`):** Implement `mc_mean_field` (`"sig_cv"`,
   `"sig"`, `"std"`, `"noi"`), supporting both $\phi = 0$ and $\phi \ne 0$, curved and flat, isotropic and pixel noise.
   *Tests:* Dense-matrix `slogdet` check on masked sphere & flat box; MC mean field agrees with analytic $R^{\rm MF}\phi$
   in the isotropic case within its Monte Carlo standard error; `sig_cv` vanishes identically at $\phi = 0$ on unmasked
   uniform skies; variance reduction check vs `std`.
4. **Phase D — `MAPLensing` integration (`iterative/solver.py`, `iterative/__init__.py`):** Accept `noise=` in
   `MAPLensing` (defaulting to `IsotropicNoise` from `exp`, preserving the exact existing signature), wire `mf="auto"|"analytic"|"hybrid"|"mc"|"mc0"|"none"`, masked `qe_start` with masked QE mean-field subtraction, `mf0=`/`mf_qe=` caching, and gradient-based step handling for `mf="mc"`.
   *Tests:* Exact regression of `MAPLensing` with uniform pixel noise (GL and flat) to isotropic `MAPLensing`;
   finite-difference objective/gradient consistency for masked `hybrid` and `mc0` on curved and flat skies; end-to-end
   masked + anisotropic reconstruction at $\ell_{\max} = 300\text{–}500$ (`EB`, both curved HEALPix/GL and flat box)
   showing clear cross-correlation improvement over the masked QE inside the observed region.

---

## 9. References

- **Hirata, C. M. & Seljak, U. (2003),** *Reconstruction of lensing from the cosmic microwave background polarization*,
  Phys. Rev. D 68, 083002 [astro-ph/0306354].
- **Smith, K. M., Zahn, O. & Doré, O. (2007),** *Detection of gravitational lensing in the cosmic microwave background*,
  Phys. Rev. D 76, 043510 [arXiv:0705.3980] (Appendix A: multigrid preconditioner for masked CMB Wiener filtering).
- **Elsner, F. & Wandelt, B. D. (2013),** *Efficient Wiener filtering without preconditioning*, A&A 549, A111
  [arXiv:1210.4931].
- **Carron, J. & Lewis, A. (2017),** *Maximum a posteriori CMB lensing reconstruction*, Phys. Rev. D 96, 063510
  [arXiv:1704.08230] (Sec. II–III: MAP Wiener filter & multigrid preconditioning; Sec. III.C & App. B.2: signal-only
  and control-variate mean-field estimators).
- **Legrand, L. & Carron, J. (2022),** *Lensing power spectrum of the cosmic microwave background with deep polarization
  experiments*, Phys. Rev. D 105, 123519 [arXiv:2112.05764].
- **Reinecke, M., Belkner, S. & Carron, J. (2023),** *Improved cosmic microwave background (de-)lensing using general
  spherical harmonic transforms*, A&A 678, A165 [arXiv:2304.10431] (`ducc0` general SHTs).
- **Belkner, S., Carron, J., Legrand, L., Umiltà, C., Pryke, C. & Bischoff, C. (2023),** *CMB-S4: Iterative internal
  delensing and $r$ constraints*, arXiv:2310.06729 (`delensalot` masked curved-sky MAP pipeline and constant $\phi=0$
  mean-field approximation).
- **Notay, Y. (2000),** *Flexible conjugate gradients*, SIAM J. Sci. Comput. 22, 1444–1460.
