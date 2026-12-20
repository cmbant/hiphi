# Design: Phase P6 — Masks, Anisotropic Pixel Noise, and Fast Masked Wiener Filtering for `qebias.iterative`

Status: implemented and verified (P6.1 pixel noise & MC mean field; P6.2 pixel-space dual, delensing dual,
flexible-CG, and SPD multigrid masked Wiener solvers).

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
    $$T(\mathbf{x}_p) = \frac{1}{\mathrm{box}^2}\sum_{\mathbf{l}} T(\mathbf{l}) e^{i\mathbf{l}\cdot\mathbf{x}_p}, \qquad (Q + iU)(\mathbf{x}_p) = -\frac{1}{\mathrm{box}^2}\sum_{\mathbf{l}} (E(\mathbf{l}) + iB(\mathbf{l})) e^{2i\varphi_l} e^{i\mathbf{l}\cdot\mathbf{x}_p},$$
    via `ducc0.fft.c2c`, with the sign of the curved-sky (HEALPix) convention, of Hu & Okamoto (2002) and of the spin-2 components -(E + iB) of `flatsky.maps` (`FlatLensingOp` uses the opposite sign internally; only the pixel data convention is user facing).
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

### 3.2 Pixel-Space Dual Formulation and `cg_method` Options Under Masks (P6.2)
- **`IsotropicNoise`:** All three existing methods (`"whitened"`, `"data"`, `"delens"`, and `"auto"`) remain completely
  unchanged bit-for-bit.
- **Pixel noise (`CurvedPixelNoise`, `FlatPixelNoise`):**
  Why masked `"whitened"` CG stalls at high $C/N$: exact dense eigen-analysis of $M_{\rm iso} A_0$ shows that the
  $(1 - f_{\rm sky})$ modes localized inside the mask satisfy $A_0 u = u$ while $M_{\rm iso} u \approx
  (1 + f_{\rm sky} C_\ell B_\ell^2 / N)^{-1} u$, producing a condition number $\kappa \sim C_\ell / N$ peaking at
  $\ell \sim 350\text{–}400$ for `EB` (out of reach of a small coarse block $\ell_c \le 20$). At $\phi \ne 0$ with
  $\ell_{\max}^{\rm unl} > \ell_{\max}^{\rm dat}$ and $C/N_{\rm cut} \gg 30$, lensing adds a second band-edge
  nullspace mixing $\ell > \ell_{\max}^{\rm dat}$ into $\ell \le \ell_{\max}^{\rm dat}$.

  **Noise-whitened pixel-space dual (`"data"`, `"delens"`, `"dual_fcg"`):**
  With $W = N_{\rm pix}^{-1/2}$ (exact pixel-wise symmetric PSD square root, including $2\times 2$ Stokes $N_{\rm pix}^{-1}$):
  $$\underbrace{\left(I + W P B \mathcal{D}(\phi) C \mathcal{D}(\phi)^\dagger B^\dagger P^\dagger W\right)}_{A_{\rm dual}(\phi)}\, y = W d,$$
  from which $\bar X = B^\dagger P^\dagger W y$, $u = S \mathcal{D}(\phi)^\dagger \bar X$, and $X_{\rm WF} = S u =
  C \mathcal{D}(\phi)^\dagger \bar X$.
  - **Eliminates both nullspaces:** masked pixels ($W_p = 0$) decouple trivially with eigenvalue $1$, and the operator
    lives in observed-pixel space so $\ell_{\max}^{\rm unl} > \ell_{\max}^{\rm dat}$ creates no nullspace; preserves
    `grad_only_P=True` when $C_\ell^{BB} = 0$ and supports sharp/apodized masks and full $2\times 2$ Stokes noise.
  - **Zero-overhead exact dual variational objective:** for any iterate $y$ with dual residual $r_{\rm dual} = W d - A_{\rm dual} y$,
    $b^\dagger y - \frac{1}{2} y^\dagger A_{\rm dual} y = \frac{1}{2}(\|y\|^2 + 2 y^\dagger r_{\rm dual} + \|u\|^2) =
    \frac{1}{2} d^\dagger \mathrm{Cov}^{-1} d - \frac{1}{2} e_y^\dagger A_{\rm dual} e_y$ with zero extra transforms
    (storing `r_ninv_r` $= \|y\|^2 + 2 y^\dagger r_{\rm dual}$ into `noise.data_quad(..., r_ninv_r=..., u=u, op=op)`).
    This avoids the extra $+\frac{1}{2}\|r_{\rm dual}\|^2 = O(\mathrm{SNR}_{\max}\,\mathrm{tol}^2 J)$ error of
    $\|y + r_{\rm dual}\|^2$ at high $C/N$, preserving $O(\mathrm{tol}^2 J)$ accuracy for L-BFGS line search.
  - **$M$-energy stopping criterion:** dual PCG/FCG monitors $\sqrt{\langle r, M r\rangle / \langle b, M b\rangle}
    \approx \sqrt{(\|\delta u\|^2 + \|\delta y\|^2)/(\|u\|^2 + \|y\|^2)}$, which weights signal and noise modes
    equally even at $C/N \sim 10^8$ (unlike $|M r|/|M b|$, which suppresses high-$C/N$ signal residuals by $(C/N)^{-1}$).
  - **Zero-overhead warm starts:** `WienerFilter.solve` returns `u` as a harmonic `_DualTagged(np.ndarray)` carrying
    `._dual_y = y` (preserved by `solver._Tagged`), remaining 100% compatible with harmonic callers while warm-starting
    all dual methods seamlessly across L-BFGS steps and `MCMeanField`. At $\phi = 0$ (`st=None`), `"delens"` and
    `"dual_fcg"` dispatch directly to single-level `"data"` PCG with zero lensing transforms.

  Four `cg_method` choices are supported for pixel noise:
  1. **`"data"`:** Dual PCG preconditioned by the strictly linear SPD peak-depth Woodbury preconditioner
     $M_{\rm D3s}(r) = r - \tilde\alpha P Q_{\max} P^\dagger (\tilde\alpha r)$ ($\tilde\alpha = W / \sqrt{w_{\max}}$,
     $Q_{\max} = I - (I + W_{\max}^{1/2} C W_{\max}^{1/2})^{-1}$), or its symmetric two-level extension
     $M_{\rm sym, 2lvl} = M_{\rm low}^{1/2} M_{\rm D3s}(C_{\rm hi}) M_{\rm low}^{1/2}$ (see Sec. 3.3). Exact in 1–2
     iterations on uniform unmasked skies; 2× faster than `"whitened"` on shallow masked skies.
  2. **`"delens"`:** Dual PCG preconditioned by the strictly linear SPD Jacobian-weighted delensing Woodbury
     preconditioner
     $$M_{\rm del}(r) = M_{\rm low}^{1/2} \left(I - \tilde\alpha P (M_{|J|}^{1/2} \mathcal{D}_{\rm prec}) Q_{\rm unl}
     (\mathcal{D}_{\rm prec}^\dagger M_{|J|}^{1/2}) P^\dagger \tilde\alpha\right) M_{\rm low}^{1/2} r,$$
     with smooth Gaussian-tail beam extrapolation to $\ell_{\max}^{\rm unl}$ and `float64` $\epsilon_{\rm prec} \le 10^{-4}$
     on curved skies (preserving strict positivity of $I - K Q K^\dagger$; $M_{\rm low}^{1/2}$ removes the curved-sky
     $\ell \le 13\text{–}19$ reionization/Sachs-Wolfe plateau, cutting 60-iter residuals by 60×, and is omitted on
     flat pure `EB` where $C_\ell^{EE}$ is blue). On HEALPix with $\ell_{\max}^{\rm dat} > 2 N_{\rm side}$, a smooth
     quadrature taper on $\ell \in [1.7 N_{\rm side}, 2.2 N_{\rm side}]$ limits $\| \Omega_p^{1/2} P D_{\rm ramp}^{1/2} \|_2^2$.
     **Positivity on inexact quadratures:** both Woodbury forms are $I - K(I+X)^{-1}K^\dagger$ with $X$ an estimate of
     $K^\dagger K$, and are SPD (indeed $\ge (I+KK^\dagger)^{-1}$) only if $X \ge K^\dagger K$. HEALPix has
     $\lambda_{\rm q} = \|\Omega_p^{1/2} P D_{\rm ramp}^{1/2}\|_2^2 > 1$ (about $1+10^{-3}$ at $\ell_{\max}^{\rm dat} = N_{\rm side}$, $1.04$ at
     $2N_{\rm side}$), which made the preconditioners indefinite whenever $C/N \gtrsim 1/(\lambda_{\rm q}-1)$ (PCG broke down
     after a few iterations on masked curved `T`). `noise.dual_quad_norm(ramp)` (40-step Lanczos per spin, cached; exactly 1
     on GL and flat grids) gives $\lambda_{\rm q}$, and both forms use $X = \lambda_{\rm q} W_{\max} C$ with $Q/\lambda_{\rm q}$. The
     quadrature Gram spread ($0.87$–$1.04$ at $2N_{\rm side}$) still limits these preconditioners at very high $C/N$ on HEALPix.
  3. **`"dual_fcg"`:** Truncated Flexible CG (Notay 2000) on $A_{\rm dual}(\phi) y = W d$:
     - On the **flat sky** (or `prec="iso"`): `m_trunc=6`, inner preconditioner is capped dual PCG (`tol=0.1, maxiter=15`) on
       the cheap $\phi = 0$ lensed-covariance operator $A_{0, \rm dual}(C_{\rm len})$ (zero lensing transforms in the inner
       loop). At $\phi = 0$, dispatches directly to single-level `"data"` PCG.
     - On the **curved sky** (`prec != "iso"`, non-uniform pixel noise): `m_trunc=8`, inner preconditioner is the
       **CG-Woodbury operator** (SPD in exact arithmetic; see the robustness note below)
       $$M_{\rm cgw}(r) = r - K\,\mathrm{PCG}\!\left(A_{0,\rm wh}(C_{\rm len}),\, M_{\rm ring},\, K^\dagger r;\, \mathrm{tol}_{\rm in}\right), \qquad K = W P B S_{\rm len},$$
       with $\mathrm{tol}_{\rm in} = \mathrm{clip}(10^{-3} / \sqrt{\mathrm{SNR}_{\max}}, 10^{-11}, 10^{-3})$ and `maxiter=60`.
       Because $k \ge 1$ steps of zero-initialized PCG on $A_{0,\rm wh} = I + K^\dagger K$ with any SPD preconditioner satisfy
       $v_k^\dagger (I + K^\dagger K) v_k \le (K^\dagger r)^\dagger (I + K^\dagger K)^{-1} (K^\dagger r)$, it follows that
       $r^\dagger M_{\rm cgw}(r) \ge r^\dagger (I + K K^\dagger)^{-1} r > 0$ unconditionally on **any** quadrature
       (HEALPix at $2 N_{\rm side}$, $3 N_{\rm side}$, or Gauss-Legendre) with no $\lambda_{\rm q}$ scaling and no quadrature
       Gram-matrix ceiling. At $\phi = 0$, curved `"dual_fcg"` solves $A_{0,\rm wh}(C_{\rm unl})$ directly with
       `_RingBlockPrecond` (no lensing transforms and no $\ell_{\max}^{\rm unl} > \ell_{\max}^{\rm dat}$ nullspace) and
       attaches $y = W(d - P B S u)$ for warm-starting subsequent $\phi \ne 0$ calls.
  4. **`"whitened"`:** Whitened harmonic PCG with `prec="iso"`, `"twolevel"`, or `"multigrid"` (`"ring"` alias on curved sky).
     On curved non-uniform pixel noise, whitened PCG (`_solve_harm_pcg_energy`) monitors the maximum of the $M$-energy norm
     $\sqrt{\langle r, M r\rangle / \langle b, M b\rangle}$, the preconditioned residual $|M r|/|M b|$, and the whitened-residual
     $\bar X$ proxy $0.2\,\|r\|/\|u\|$ (minus a $10^{-13}\|b\|/\|u\|$ float64 floor). Because
     $S\mathcal{D}^\dagger(\bar X - \bar X^*) = (u - u^*) + r$, monitoring $\|r\|/\|u\|$ guarantees equal accuracy in both $u$
     and $\bar X$ at high $C/N$. The same stopping rule is used for every pixel-noise whitened solve that includes
     temperature (with the two-level preconditioner $|M r|/|M b|$ alone reported convergence with $\bar X$ wrong by 12%
     on uniform HEALPix `T` with a wide beam); isotropic noise, and polarization alone with the two-level
     preconditioner, retain $|M r|/|M b|$ (there the error of $\bar X$ is about $50\times$ the tolerance, and the
     stricter rule triples the iterations).

  **`cg_method="auto"` selection for pixel noise (`MAPLensing`):**
  - Pure `EB`: `"data"` when peak $C/N_{\rm cut} \le 15$, `"delens"` when $C/N_{\rm cut} > 15$ (falling back to
    `"whitened"` on HEALPix over-bandlimited $\ell_{\max}^{\rm dat} > 2 N_{\rm side}$ with $\ell_{\max}^{\rm unl} = \ell_{\max}^{\rm dat}$).
  - `T` or `TEB`: `"data"` when $C/N_{\rm cut} \le 15$ and $C/N_{\max} \le 10^4$, `"dual_fcg"` otherwise; on the
    **curved sky** with `prec="multigrid"` (`_RingBlockPrecond` + CG-Woodbury), also for beam-limited cuts
    ($C/N_{\rm cut} \le 15$ with $C/N_{\max} > 10^4$) and for $\ell_{\max}^{\rm unl} = \ell_{\max}^{\rm dat}$. The
    ring-block `"whitened"` CG is identical at $\phi = 0$, but at a lensed $\phi$ it needs 100+ iterations (30 uK', 100'
    beam, `nside=128`, `ld=256`: 112 against 5) or does not converge (5 uK': residual 70 after 200 against 5
    iterations), so it is no longer selected. An explicit `cg_method="whitened"` or `"dual_fcg"` with `prec="auto"` also
    gets the ring-block preconditioner in this regime (the two-level one does not converge).
  - Uniform unmasked depth is isotropic noise (`is_uniform`, harmonic preconditioners exact) only when the pixel
    quadrature is exact for products of two data-band fields (Gauss-Legendre with band $\ge 2\ell_{\max}$; tested
    numerically at construction). On HEALPix it is treated as pixel noise: with the isotropic preconditioners `T` at
    2 uK' needed 280 iterations against 7.
  - HEALPix `T`/`TEB` with $\ell_{\max} > 2.5 N_{\rm side}$ at high S/N warns at construction (at
    $\ell_{\max} = 3N_{\rm side} - 1$ the ring-block solvers need 500+ iterations at $\phi = 0$ and fail at a lensed
    $\phi$).
  - `"data"` and `"delens"` that do not reach the tolerance at a lensed $\phi$ continue as `"dual_fcg"` from the
    current iterate (flat `EB` at 1 uK' under a sharp border mask, `n=160`, `ld=1500`: `"delens"` stalls at 200, the
    flexible CG finishes in 75 more, the same total time as `"dual_fcg"` from the start). At $\phi = 0$ the flat-sky
    dual PCG may use $15\times$ `maxiter` iterations (FFTs only) for every method.
  - Robustness: the curved CG-Woodbury inner solve is capped at `250` iterations for `_MultiAxisRingPrecond` /
    `_DisjointCapPrecond`, `120` when $C/N_{\max} > 10^9$ (with a one-time exact residual refresh $r = b - A u$ when
    $\mathrm{tol}_{\rm in} < 10^{-8}$ to eliminate float64 drift, reducing outer iterations at $C/N_{\max} = 2.75\times 10^{10}$
    from `99` to `41`), and `60` otherwise; if an inner solve does not reach its tolerance, the correction is rescaled by
    $(c\cdot v)/(v^\dagger G v)$ ($G = I + K^\dagger K$), which keeps $r\cdot M(r) \ge r\cdot(I+KK^\dagger)^{-1}r$ (exact
    positivity in floating point is otherwise lost to cancellation at high $C/N$), and an outer breakdown or stagnation
    continues from the current iterate with the static dual Woodbury inner preconditioner. Pole rings ($\sin\theta < 10^{-6}$)
    are dropped from the spin-2 ring blocks, the hole Woodbury is skipped above $8\times 10^4$ hole pixels, and the
    energy/$\bar X$ stopping norm is used with the ring-block preconditioner family and whenever temperature is
    included (with `"twolevel"` it tripled EB iteration counts, so polarization alone keeps $|M r|/|M b|$).

### 3.3 Preconditioners (`prec="auto"|"iso"|"twolevel"|"multigrid"|"ring"`)
Prototype and final benchmarks (`agy_scratch/bench_*.py`) evaluated isotropic `full` vs `obs` mean, multi-band pixel
diagonals, cooled Elsner–Wandelt messenger fields, Galerkin Laplace/biharmonic inpainting, Ritz deflation, recursive
nested-CG `qcinv`, linear V-cycle harmonic multigrid, sparse pixel-space Laplacians, symmetric two-level dual Woodbury,
and exact per-$m$ ring-block Cholesky:
1. **Sky-averaged (`full`) beats observed-averaged (`obs`)** for `M_iso` (`mean_Ninv_spec("full")` equals the exact
   $m$-averaged harmonic diagonal of $B^\dagger P^\dagger N_{\rm pix}^{-1} P B$).
2. **Exact low-$\ell$ symmetric square-root Woodbury (`_DualLowLSqrt`, used by dual `"data"`, `"delens"`, flat `"dual_fcg"`):**
   $$M_{\rm low}^{1/2} = (I + K_{\rm low} K_{\rm low}^\dagger)^{-1/2} = I - K_{\rm low} E_{1/2} K_{\rm low}^\dagger,
   \qquad E_{1/2} = V\,\mathrm{diag}\!\left(\frac{1}{\sqrt{1+\sigma}(\sqrt{1+\sigma}+1)}\right) V^T,$$
   where $H = K_{\rm low}^\dagger K_{\rm low} = V \mathrm{diag}(\sigma) V^T$ (`m <= chol_max`, ~1 MB storage regardless
   of fine resolution) is assembled to machine precision ($\sim 10^{-14}$) in ~140–280 ms via a tiny exact
   `GLGrid(4*lc, 2*lc)` spin-0/spin-4 projection (curved sky, exact for $2\times 2$ Stokes) or aliasing-free Fourier
   truncation (`nc2 >= 4 * kmax + 2`, flat sky), and applied with tiny $\ell \le \ell_c$ SHTs (~1 ms).
3. **Curved-sky per-$m$ ring-block Cholesky (`prec="multigrid"` or `"ring"` on curved pixel noise, `_RingBlockPrecond`):**
   Exact dense eigen-analysis showed that any sharp harmonic coarse/fine split at $\ell_c < \ell_{\max}^{\rm dat}$ suffers a
   fundamental Gibbs principal-angle barrier ($\cos\theta \approx 0.99998$ across a sharp mask boundary, $\kappa \gtrsim 2\times 10^4$
   even with exact $A_{cc}^{-1}$ and $A_{ff}^{-1}$) whenever $C/N_{\rm cut} \gg 1$. `_RingBlockPrecond` eliminates the harmonic
   split altogether by solving all $\ell \le \ell_{\rm mb}$ ($\ell_{\rm mb} = \min(\ell_{\max}^{\rm dat}, 600)$ for `T`, $520$ for
   `TEB`) simultaneously per azimuthal order $m$ in $O(\ell_{\rm mb}^3)$:
   - **Half-hemisphere parity:** when ring weights are North–South symmetric to within 3%, even and odd $\ell - m$ decouple
     exactly (4× faster Cholesky, 2× less memory).
   - **Decoupled `TEB` congruence:** exact per-$\ell$ $2\times 2$ congruence $T_\ell = S_\ell^{-1} S_{{\rm diag},\ell}$ reduces
     coupled `TEB` to independent `T`, `E`, (and `B` when $C_\ell^{BB}>0$) ring-block solves with $\kappa \le (1+\rho)/(1-\rho)
     \approx 3.5$ independent of $C/N$.
   - **Automatic SO(3) alignment:** detects tilted axisymmetric masks (via the second-moment axis of masked pixels) and conjugates
     the ring-block solve by unitary `ducc0.sht.rotate_alm` (binning rotated weights onto a $4\ell_{\rm mb}\times 2\ell_{\rm mb}$
     GL ring grid).
   - **Exact low-rank hole Woodbury:** detects compact point-source holes inside observed rings ($f_{\rm hole} \le 10\%$, up to
     `max_hole_modes=1500` exact pixels or HEALPix nested super-pixels, skipped above $8\times 10^4$ hole pixels), uses the
     exact symmetrized ring weights factored into `chols_T` so $K = I - U^\dagger M_{\rm ring} U \succ 0$ strictly, caches
     dense $U, M_{\rm ring} U$ in RAM when $\le 64$ MB, and switches automatically to a matrix-free mode for large $\ell_{\rm mb}$
     (deduplicating identical ring colatitudes $\theta$ before Legendre recurrences and triangular solves—`1e-14` exact vs
     dense, 3.9× faster on 8 large holes at `nside=256, ld=500`—plus in-place BLAS `dsyrk`, and applying $U, U^\dagger$ via
     sparse-location `ducc0.sht.synthesis_general`/`adjoint_synthesis_general` at `epsilon=1e-11` on only the hole pixels).
   - **Multi-axis intersecting footprints (`_MultiAxisRingPrecond`):** when `_detect_mask_axes` (boundary-tangent RANSAC:
     on a circle about axis $a$ the boundary tangent $t$ satisfies $t\cdot a = 0$, refined by SVD on the inliers) finds two
     circular-cut axes (e.g. a tilted declination band intersected with a Galactic cut), `_make_curved_ring_precond` builds
     one ring-block preconditioner $B_k$ per axis from the azimuthal average of the weights about that axis over pixels not
     masked by the other cut (floored at a fraction 0.5 for sharp, 0.4 for apodized masks of the ring maximum). They are
     combined in a symmetric multiplicative Schwarz sweep $B_0 \to B_1 \to B_c \to B_1 \to B_0$ with damping
     $\omega_k = \min(1, 1.4/\lambda_k)$, where $\lambda_k \le \lambda_{\max}(B_k A_0)$ is a 15-step power-iteration estimate
     in the $A_0$ inner product; the sweep is SPD whenever $\omega_k \lambda_{\max}(B_k A_0) < 2$ (measured $\le 1.6$). The
     slow modes left by the two axis sweeps sit at the corners where the cuts cross, so for $\mathrm{SNR}_T > 10^4$ the sweep
     includes the Galerkin projection $B_c = Z (Z^\top A_0 Z)^+ Z^\top$ onto spherical-cap Slepian functions centred on the
     detected corners plus all multipoles $\ell \le 12$ ($\ell \le \ell_c = \min(\ell_{\rm mb}, 256)$). The basis is
     $u_j = (B S)^{-1}[a_j, 0, 0]$, so $A_0 u_j$ needs only spin-0 transforms also for `TEB` (independent T and P pixel
     noise). On dense `nside=16` tests $B_c$ reduced $\kappa(MA_0)$ from $3\times10^3$–$10^4$ to 10–30.
   - **Disjoint survey patches (`_DisjointCapPrecond`):** when the observed (T or P) pixels form 2–6 connected components,
     each covering at least 1% of the sky, approximately axisymmetric about its centroid, not coaxial, and with union not
     axisymmetric about any candidate axis, curved `"dual_fcg"` uses a dual block-Jacobi CG-Woodbury preconditioner (one
     rotated `_RingBlockPrecond` per patch); `MAPLensing` then always selects `"dual_fcg"`, since the harmonic average of the
     patch preconditioners used by `"whitened"` is poor. Any observed pixel outside the patches would leave $M$ singular, so
     masks with smaller islands fall back to the other preconditioners.
   - **Sharing the factorization (`_CongruenceRingPrecond`):** the lensed-covariance preconditioner of the CG-Woodbury
     inner solve and `MAPLensing.wf_qe.M` reuse the unlensed ring-block factorization through the per-$\ell$ congruence
     $T M_{\rm unl} T^\dagger$, $T = S_{\rm len}^{-1} S_{\rm unl}$ (with the isotropic preconditioner on $B$ when
     $C_{\rm unl}^{BB} = 0 < C_{\rm len}^{BB}$ and lensed-$B$ $C/N \le 30$). This is SPD and equals $(A_0^{\rm len})^{-1}$
     where the signal dominates; where the noise dominates it differs by about $C^{\rm unl}_\ell / C^{\rm len}_\ell$. It cut
     ring-block memory by a factor of 3 (321 MB against 962 MB for `TEB` at `nside=256, ld=500`) and the `wf_qe` set-up from
     17 s to milliseconds.
4. **Flat-sky harmonic multigrid (`prec="multigrid"` on flat pixel noise, `_MultigridPrecond`):**
   Smith, Zahn & Doré (2007, Eq. A.4) recursive block-LDU congruence V-cycle $M_k = L^T \mathrm{diag}(M_{cc}, M_{ff}) L$
   splitting $\ell_k \to \ell_k/2 \to \dots \to \ell_c$ on degraded grids with exact dense Cholesky at the coarsest level.
5. **Existing two-level coarse Cholesky (`prec="twolevel"`):** exact coarse-grid Cholesky on $\ell \le \ell_c$ plus
   $M_{\rm iso}$ above (`chol_max = 400`, setup ~140–350 ms, `< 0.1 ms`/iter).
6. **Methods tested and rejected:** cooled Elsner–Wandelt messenger; multi-band pixel diagonals; Galerkin Laplace/biharmonic
   inpainting; unwhitened/sparse pixel-space Laplacians $(Q + N_{\rm pix}^{-1})^{-1}$ (super-bandlimit pixel modes cheat across
   sharp mask edges at $C/N_{\rm cut} \gg 1$); recursive multi-level nested `qcinv` FCG (exponential inner-iteration blowup when
   $C/N(\ell_c) \gg 1$); direct axisymmetric dual Woodbury without inner CG (indefinite on HEALPix due to polar-cap $m$-aliasing);
   small-rank Ritz deflation.
7. **`grad_only_P=True`:** For `CurvedLensingOp`, when $C_\ell^{BB} \equiv 0$, both `"whitened"` and all dual methods
   pass `grad_only_P=True` to `ducc0` `synthesis_general`/`adjoint_synthesis_general` (~15–20% faster per CG step).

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

## 6. Measured Costs and Convergence Benchmarks (P6.2)

Measured on this machine (`OMP_NUM_THREADS=3`, `ducc0 0.42.0`, true errors vs tightly converged references):

| Case | Baseline (`Wh + twolevel`) | New `auto` solver | Warm start (10% $\delta\phi$) |
|---|---|---|---|
| Flat Prompt `EB` (`n=96, 12°, ld=600, lu=700, dP=1.5`, apodized + 2 holes, 3× aniso, `SNR_cut=675`) | `250 F` (`1.00s`), `err_gqd=2.3%`, `err_J=5.2e-4` | **`delens`**: `192 T` (`1.05s`), `err_gqd=3.2e-5`, `err_J=9.8e-9` | `150 it` (`0.84s`) |
| Flat Sharp `EB` (binary mask, `SNR_cut=844`) | `250 F` (`1.00s`), `err_gqd=4.3%` | **`delens`**: `191 T` (`1.04s`), `err_gqd=3.4e-5`, `err_J=1.3e-8` | `149 it` (`0.81s`) |
| Flat Shallow `EB` (`dP=40, SNR_cut=0.95`) | `15 T` (`0.07s`) | **`data`**: `8 T` (`0.03s`, `err_gqd=3.9e-5`) | `5 it` (`0.02s`) |
| Flat High-SNR `T` (`dT=15, SNR_cut=731, SNR_max=4.5e7`, apodized / sharp) | `250 F` (`0.64s`), `err_gqd=112% / 117%` | **`dual_fcg`**: `21–22 T` (`0.56–0.58s`), `err_gqd=3.0–3.5e-5` | `10–11 it` (`0.26s`) |
| Flat High-SNR `TEB` (`dT=15, dP=2.0, SNR_max=4.5e7`) | `250 F` (`1.62s`), `err_gqd=8.5%` | **`dual_fcg`**: `115 T` (`8.59s`), `err_gqd=9.0e-5` | `90 it` (`7.18s`) |
| Flat 6-iter MAP run (`Prompt EB, mf=hybrid, cg_tol=1e-5, maxiter=250`) | `16.7s`, `2/8` non-converged (1 warning) | **`delens`**: `17.3s`, **`0/8` non-converged (0 warnings)**, $\rho_\kappa: 0.634 \to 0.744$ | — |
| Curved Shallow `EB` (`nside=256, ld=500, lu=600, dP=20`, Galactic cut + 2 holes, 3× aniso) | `20 T` (`6.2s`), `err_u=4.2e-4` | **`data` (`M_2lvl`)**: `14 T` (`6.1s`), `err_u=1.5e-4` | `8 it` (`4.0s`) |
| Curved Deep `EB` (`nside=256, ld=500, lu=600, dP=2.0, SNR_cut=313, SNR_max=8.8e4`, apodized / sharp) | `120 F` (`35.6s`), `err_u=7.2%`, `err_gqd=3.2%` | **`delens` (`M_del_2l`)**: `119 T` (`69.4s`), `err_u=2.2e-4`, `err_gqd=3.0e-4` | `86 it` (`53.1s`) |
| Curved `lmax=800` Deep `EB` (`nside=512, ld=800, lu=900, dP=3.0, fwhm=10', SNR_cut=65, SNR_max=3.9e4`) | `80 F` (`58.4s`), `err_u=3.4%`, `err_gqd=1.1%` | **`delens` (`M_del_2l`)**: `85 T` (`126.3s`), `err_u=1.6e-4`, `err_gqd=2.3e-4`, `err_J=6.8e-7` | `59 it` (`91.5s`) |
| Curved `chk_cg3` `T` (`nside=32, ld=64, 30 uK', 60'`, sharp `|b|>20°`, $\phi=0$) | `720 T` (`3.00s`, old MG) / `>1000 F` (`data`) | **`whitened` (`_RingBlockPrecond`)**: **`7 T`** (`0.029s`), `err_u=2.1e-9`, `err_xb=3.6e-6` | — |
| Curved `chk_cg3` `TEB` (`nside=32, ld=64, 30 uK', 60'`, sharp `|b|>20°`, $\phi=0$) | `>1000 F` (`9.25s`, old MG) | **`whitened` (`_RingBlockPrecond`)**: **`16 T`** (`0.177s`), `err_u=7.1e-8`, `err_xb=3.4e-8` | — |
| Curved `chk_cg3` `T` (`nside=64, ld=128, 10 uK', 30'`, sharp `|b|>20°`, $\phi=0$) | `>1000 F` (old MG) | **`whitened` (`_RingBlockPrecond`)**: **`6 T`** (`0.081s`), `err_u=1.8e-10`, `err_xb=8.2e-7` | — |
| Curved Realistic `T` (`nside=256, ld=500, lu=550, 5 uK', 5'`, Gal + 20×0.5°/1.0° holes + 3× aniso, `SNR_max=7.4e8`, `SNR_cut=3.9e4`) | did not converge in `1000` | **`dual_fcg` (CG-Woodbury + `_RingBlockPrecond`)**: $\phi=0$: **`19 T`** (`5.5s`, `err_xb=3.6e-7`); $\phi\ne 0$: **`13–14 T`** (`53.6–56.1s`, `err_u=1.0–1.6e-6`, `err_xb=1.3–2.8e-7`) | **`5–6 it`** (`22.2–26.7s`) |
| Curved Realistic `TEB` (`nside=256, ld=500, lu=550, 5 uK' T / 7.1 uK' P, 5'`, Gal + 20×0.5° holes + 3× aniso) | did not converge in `1000` | **`dual_fcg` (CG-Woodbury + `_RingBlockPrecond`, shared `M_len`)**: $\phi=0$: **`32 T`** (`18.9s`, `err_xb=5.1e-9`); $\phi\ne 0$: **`23 T`** (`144.8s`, `res=5.9e-7`) | — |
| Curved `twoband` `T` / `TEB` (`nside=64, ld=128, lu=148, 10 uK', 30'`, aniso; 2° apod / sharp) | `> 1000 F`, `err_wf=0.13` (1-axis ring) | **`dual_fcg` (`_MultiAxisRingPrecond`)**: apod $\phi=0$: **`54 / 57 T`** (`3.1 / 7.3s`, `err_wf<=3e-8`); sharp $\phi=0$: **`341 / 343 T`** (`err_wf<=1.5e-7`); lensed cold (apod & sharp): **`4–6 T`** (`err_xb<=1.0e-6`) | **`2–4 it`** (`6.6–19.8s` apod) |
| Curved `survey` `T` / `TEB` (`nside=64, ld=128, lu=148`, tilted dec $\cap$ Gal + aniso; 2° apod / sharp) | `> 1000 F`, `err_wf=0.56` (1-axis ring) | **`dual_fcg` (`_MultiAxisRingPrecond`)**: apod $\phi=0$: **`133 / 155 T`** (`4.5 / 14.3s`, `err_wf<=7.5e-8`); sharp $\phi=0$: **`246 / 253 T`** (`err_wf<=5.9e-8`); lensed cold (apod & sharp): **`5–6 T`** (`err_xb<=1.5e-6`) | **`2–4 it`** (`7.6–39.1s` apod) |
| Curved `disjoint` 2 caps `T` / `TEB` (`nside=64, ld=128, lu=148`, aniso; 2° apod & sharp) | `> 1000 F` (1-axis ring) | **`dual_fcg` (`_DisjointCapPrecond`)**: $\phi=0$ & lensed cold: **`14–15 T`** (`6.4–17.7s` apod, `43–47s` sharp; `err_wf<=7.7e-6`, `err_xb<=5.0e-6`) | **`6–7 it`** (`3.1–9.4s` apod) |
| Curved Realistic Survey `nside=256, ld=500, lu=550` (`T=5 uK', P=7.1 uK', 5'`, tilted dec $\cap$ Gal + 20×0.5° holes + aniso) | did not converge in `1000` | `EB` sharp: **`delens`** $\phi=0$: **`62 T`** (`15.6s`), cold **`65 T`** (`35.9s`), warm **`45 T`** (`25.3s`); `T` 2° apod: **`dual_fcg` (`_MultiAxisRingPrecond`)** $\phi=0$: **`168 T`** (`147.9s`, `err_wf=1.0e-8`, `err_xb=2.0e-6`), lensed cold: **`6 T`** (`442.5s`) | — |

Remaining open regimes on the curved sphere: (1) multipoles $\ell > \ell_{\rm mb,max}$ ($600$ for `T`, $520$ for `TEB`),
which currently fall back to $M_{\rm iso}$ (a verified non-negative polynomial banded per-$m$ extension
$W_B(\theta) = [\Pi_{\le b/2}\sqrt{W(\theta)}]^2$ reduces $m=600, \ell_{\max}=1500$ $\kappa$ by 2200× from $1.48\times 10^5$
to $66.8$ in $O(\ell_{\max}^2 b^2)$ and is the clear path to ultra-deep $1\,\mu\mathrm{K}'$ filtering at $\ell_{\max}=3000$);
(2) un-apodized sharply tilted cuts on coarse HEALPix pixels (where the 1-pixel HEALPix staircase causes ~170–340 $\phi=0$
iterations; 1–2° apodization eliminates the staircase and computes the exact unbiased Wiener filter for a slightly higher-noise
boundary strip); (3) irregular polygon boundaries not composed of circular arcs or $> 6$ disjoint patches; and (4) spin-2
hole Woodbury for deep polarization point-source holes ($dP \lesssim 1\,\mu\mathrm{K}'$).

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
