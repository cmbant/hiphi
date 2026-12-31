# Notes: masks, anisotropic pixel noise and fast masked Wiener filtering in `hiphi.iterative`

Status: implemented and verified (P6.1 pixel noise & MC mean field; P6.2 pixel-space dual, delensing dual,
flexible-CG, and SPD multigrid masked Wiener solvers).

This document specifies the extension of `hiphi.iterative` (`operators.py`, `wiener.py`, `meanfield.py`, `solver.py`)
from isotropic harmonic noise on the full sky or periodic flat box to **sky masks, beams/transfer functions, and
anisotropic pixel noise** on both the curved sky (any `ducc0` ring geometry, with first-class constructors for
HEALPix RING and Gauss-Legendre) and the periodic flat box, while keeping the existing isotropic API.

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
  and zero by default for $\ell < 2$. On the flat sky it is interpolated linearly in $|\mathbf{l}| - \mathrm{shift}$
  with default shift $1/2$ inside `op.band_dat`.
- $P$ synthesizes harmonic coefficients to data pixels:
  - **Curved sky** (any `ducc0` ring geometry `theta, phi0, nphi, ringstart` with pixel areas `wpix`, in particular
    HEALPix RING via `ducc0.healpix.Healpix_Base(nside, "RING")` with $\Omega_p = 4\pi/N_{\rm pix}$ and
    Gauss-Legendre via `maps.GLGrid` with $\Omega_p = w_p$):
    $$T_p = \sum_{\ell m} T_{\ell m} Y_{\ell m}(\hat n_p), \qquad (Q + iU)_p = -\sum_{\ell m} (E_{\ell m} + iB_{\ell m})\,{}_{+2}Y_{\ell m}(\hat n_p),$$
    via `ducc0.sht.synthesis(..., spin=0|2)`.
  - **Flat periodic box** ($n \times n$ pixels of side $\Delta x = \mathrm{box}/n$, pixel area $\Omega_p = \Delta x^2$):
    $$T(\mathbf{x}_p) = \frac{1}{\mathrm{box}^2}\sum_{\mathbf{l}} T(\mathbf{l}) e^{i\mathbf{l}\cdot\mathbf{x}_p}, \qquad (Q + iU)(\mathbf{x}_p) = -\frac{1}{\mathrm{box}^2}\sum_{\mathbf{l}} (E(\mathbf{l}) + iB(\mathbf{l})) e^{2i\varphi_l} e^{i\mathbf{l}\cdot\mathbf{x}_p},$$
    via real FFTs for temperature and complex FFTs for polarization, with the sign of the curved-sky (HEALPix) convention, of Hu & Okamoto (2002) and of the spin-2 components -(E + iB) of `flatsky.maps` (`FlatLensingOp` uses the opposite sign internally; only the pixel data convention is user facing).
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
- **Flat box.** $P^\dagger$ uses an unnormalized forward FFT (real for T, complex for $Q+iU$)
  and the adjoint spin rotation. The factor $1/\mathrm{box}^2$ in synthesis is already in the
  harmonic inner product, so the adjoint needs no extra area factor.
- **Exact isotropic regression:** When $N_{\rm pix}^{-1} = \Omega_p / N_0$ is uniform and unmasked on a Gauss-Legendre
  grid of `band >= 2 * lmax_dat` or on an $n \times n$ flat periodic box,
  $$B^\dagger P^\dagger N_{\rm pix}^{-1} P B = \mathrm{diag}\!\left(\frac{B_\ell^2}{N_0}\right) = \mathcal{N}_{\rm iso}^{-1}$$
  holds with the beam evaluated on the actual modes (on a box, interpolate before squaring)
  to machine precision ($\sim 10^{-15}$). Measured:
  - HEALPix (`nside=256, lmax=500, TEB`): $P B$ adjoint error `5.56e-15`; $B^\dagger P^\dagger N_{\rm pix}^{-1} P B$
    symmetry error `6.39e-14`; wall time `77.2 ms` (3 threads).
  - Gauss-Legendre (`band=1000, lmax=500, TEB`): wall time `36.0 ms` (3 threads).
  - Flat box (`n=128, lmax=500, TEB`): masked adjoint error `0.00e+00`, uniform-noise regression error `5.59e-16`;
    wall time `1.33 ms` (3 threads).

---

## 2. Noise-Model Interface (`src/hiphi/iterative/noise.py`)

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
- `noise.at_pole()` / `PatchPixelNoise(theta, phi, lmax_dat, ...)` for a small patch anywhere on the sky, with
  `MAPLensing(cap=True)`: `CapLensingOp` and the preconditioners of `caprings.py` and `capflat.py`, described in `docs/iterative.md`
  and `docs/wiener_filter.md` (small patches) and not in these notes.

And helper `gaussian_beam(fwhm_arcmin, lmax, lmin=2)` returning $\exp(-\tfrac{1}{2}\ell(\ell+1)\sigma_b^2)$ zeroed
below `lmin`.

---

## 3. Wiener Filter, Variational Objective, and Preconditioners (`wiener.py`)

`wiener.py` has the class `WienerFilter`; its parts are in separate modules, each importing only from those above it:

| module | contents |
|---|---|
| `_threads.py` | thread pools, `_blas_single_thread` |
| `harmonic.py` | `PerMode`, `_apply_D`, `_dot`, the caps `_auto_l_mb_fields`, the base class `_CurvedPrecond` |
| `cgsolvers.py` | conjugate-gradient solvers for harmonic vectors and for pixel maps |
| `perturbation.py` | flexible GMRES about the $\phi = 0$ solution (`_PhiPerturbation`) |
| `coarse.py` | `_TwoLevelPrecond`, `_MultigridPrecond`, `_DualLowLSqrt` and the static and delensing dual preconditioners |
| `legendre.py`, `hodlr.py`, `maskshape.py` | Legendre functions, hierarchical factors, shape of the mask (axes, caps, corners, holes) |
| `holes.py` | the Woodbury correction for holes (`_HoleWoodbury`) |
| `ringblocks.py` | `_RingBlockPrecond` |
| `curvedtiles.py` | `TilePrecond` for irregular/general curved-sky masks |
| `ringcombined.py` | `_MultiAxisRingPrecond`, `_DisjointCapPrecond`, `_CongruenceRingPrecond`, and the choice for a mask |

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
first order (envelope theorem; Carron & Lewis 2017, Sec. II.A). For isotropic noise the solver starts with
$\frac12 d^\dagger\bar X$ and adds the variational correction in `j_corr`. For residual $r=b-Au$
this is $-\frac12 u^\dagger r$ in the whitened system and $+\frac12 u^\dagger r$ in the data system,
where $u=\bar X$.

### 3.2 Pixel-Space Dual Formulation and `cg_method` Options Under Masks (P6.2)
- **Pixel noise (`CurvedPixelNoise`, `FlatPixelNoise`):**
  At high $C/N$ masked harmonic CG can stall with the isotropic preconditioner. For modes concentrated
  inside the mask, $A_0 u \approx u$ while $M_{\rm iso} u \approx
  (1 + f_{\rm sky} C_\ell B_\ell^2 / N)^{-1} u$, producing a condition number $\kappa \sim C_\ell / N$ peaking at
  $\ell \sim 350\text{–}400$ for `EB` (out of reach of a small coarse block $\ell_c \le 20$). At $\phi \ne 0$ with
  $\ell_{\max}^{\rm unl} > \ell_{\max}^{\rm dat}$ and $C/N_{\rm cut} \gg 30$, lensing adds a second band-edge
  null space of the observation operator mixing $\ell > \ell_{\max}^{\rm dat}$ into
  $\ell \le \ell_{\max}^{\rm dat}$. The identity term keeps $A$ positive definite in both cases.

  **Noise-whitened pixel-space dual (`"data"`, `"delens"`, `"dual_fcg"`):**
  With $W = N_{\rm pix}^{-1/2}$ (exact pixel-wise symmetric PSD square root, including $2\times 2$ Stokes $N_{\rm pix}^{-1}$):
  $$\underbrace{\left(I + W P B \mathcal{D}(\phi) C \mathcal{D}(\phi)^\dagger B^\dagger P^\dagger W\right)}_{A_{\rm dual}(\phi)}\, y = W d,$$
  from which $\bar X = B^\dagger P^\dagger W y$, $u = S \mathcal{D}(\phi)^\dagger \bar X$, and $X_{\rm WF} = S u =
  C \mathcal{D}(\phi)^\dagger \bar X$.
  - Masked pixels ($W_p = 0$) decouple with eigenvalue $1$. Extending the unlensed band adds no
    variables to this system. It supports sharp or apodized masks and full $2\times 2$ Stokes noise.
  - For any iterate $y$ with dual residual $r_{\rm dual} = W d - A_{\rm dual} y$, the variational objective is
    $b^\dagger y - \frac{1}{2} y^\dagger A_{\rm dual} y = \frac{1}{2}(\|y\|^2 + 2 y^\dagger r_{\rm dual} + \|u\|^2) =
    \frac{1}{2} d^\dagger \mathrm{Cov}^{-1} d - \frac{1}{2} e_y^\dagger A_{\rm dual} e_y$ with zero extra transforms
    (storing `r_ninv_r` $= \|y\|^2 + 2 y^\dagger r_{\rm dual}$ into `noise.data_quad(..., r_ninv_r=..., u=u, op=op)`).
    This avoids the extra $+\frac{1}{2}\|r_{\rm dual}\|^2 = O(\mathrm{SNR}_{\max}\,\mathrm{tol}^2 J)$ error of
    $\|y + r_{\rm dual}\|^2$ at high $C/N$, preserving $O(\mathrm{tol}^2 J)$ accuracy for L-BFGS line search.
  - Dual CG monitors $\sqrt{\langle r, M r\rangle / \langle b, M b\rangle}$. For $M=A_{\rm dual}^{-1}$
    this equals $\sqrt{(\|\delta u\|^2 + \|\delta y\|^2)/(\|u_*\|^2 + \|y_*\|^2)}$ where stars denote
    the exact solution. For approximate inverses the quality of this estimate depends on $M$.
  - **Warm starts.** The returned harmonic vector carries $y$, so a new solve can recompute its residual
    without reconstructing $y$. Flexible CG can also reuse $\sqrt{b^\dagger M b}$ for the same filter,
    preconditioner and data. Two maps with equal power can have different preconditioned norms. The key
    therefore includes a hash of the data. The polarization preconditioner on a cap depends on the
    deflection, but the norm changes by less than 0.1% with it, so cap solves reuse it too.

  **Pixel solver choices**

  1. **`"data"`.** The static Woodbury preconditioner uses $C_{\rm unl}$ at zero deflection and
     $C_{\rm len}$ when available at nonzero deflection. Write $U=\tilde\alpha P R^{1/2}/\sqrt{\lambda}$,
     where $\tilde\alpha$ divides the pixel noise weight $W$ by the square root of the peak inverse
     noise density of each field. $R$ is the HEALPix taper below, or the identity. Let $w^2$ be $\lambda$
     times the peak harmonic inverse noise including the beam. With the low modes removed from $C$ when a
     low-mode factor is used, define
     $$F=I-(I+w C_{\rm hi} w)^{-1},\qquad
     M=M_{\rm low}^{1/2}(I-U F U^\dagger)M_{\rm low}^{1/2}.$$
     The code stores $Q=F/\lambda$. The optional low-mode factor of Sec. 3.3 is omitted for flat EB.

  2. **`"delens"`.** At zero deflection this is `"data"`. Otherwise use the unlensed covariance with
     the beam extended to the unlensed band, and the remap $D$ weighted by the square root of the
     Jacobian before projection. The low-mode factor is used only on the sphere. Simply replacing
     $F$ by $H=D F D^\dagger$ can make $M$ indefinite, since the discrete $D$ can have singular values
     larger than one. Instead replace $F$ by
     $$G=H+D F(I-D^\dagger D)F D^\dagger,\qquad
     I-G=(I-H)^2+D F(I-F)D^\dagger.$$
     Since $0\le F<I$, both terms are positive semidefinite. If the second vanishes on $x$ then
     $F D^\dagger x=0$ and the first returns $x$. Thus $I-G$ is positive definite for any remap
     paired with its adjoint. This costs one more remapping pair and gives the original formula when
     $D^\dagger D=I$. In the dense flat temperature regression at $C/N=10^5$, the smallest eigenvalue
     of $M$ changes from $-0.0038$ to $1.0\times10^{-5}$.

     With $Q=F/\lambda$ the code applies
     $$G/\lambda=DQD^\dagger+DQ\,\lambda(I-D^\dagger D)QD^\dagger.$$
     Omitting $\lambda$ on the $D^\dagger D$ term adds $(\lambda-1)(DQD^\dagger)^2$ to the
     quantity subtracted in the preconditioner. This can destroy positivity at high signal to noise
     even for small deflections. On a periodic box $\lambda=1$ so this error is invisible.

     **Spherical area factor.** For deflection $\alpha$ of length $a$, write $H_\alpha=\nabla\alpha$
     in an orthonormal frame with the first axis along $\alpha$. Transport the frame along the geodesic.
     A displacement parallel to it evolves linearly with distance, while a perpendicular one satisfies
     the geodesic deviation equation on the unit sphere. The area factor is therefore
     $$J=\det\left[\mathrm{diag}(1,\cos a)+\mathrm{diag}(1,\sin a/a) H_\alpha\right].$$
     At $a=0$ use the continuous limit. The planar expression $\det(I+H_\alpha)$ misses the
     curvature terms even on an exact quadrature. The preconditioner clips $J$ to $[0.2,5]$.
     The observation operator uses the unweighted remapping.

     **Pixel quadrature.** Both positivity arguments require $\|U\|\le1$. Indeed
     $I-UGU^\dagger=(I-UU^\dagger)+U(I-G)U^\dagger$, and the first term acts as the
     identity on the null space of $U^\dagger$. The same argument applies to $F$.
     It suffices to take $\lambda\ge\|\Omega_p^{1/2}P R^{1/2}\|^2$.
     On HEALPix at $\ell_{\max}^{\rm dat}=2N_{\rm side}$ the squared norm is about 1.09
     for temperature at $N_{\rm side}=4$ and 1.04 at 32. Above this band the taper
     decreases from 1 to 0.35 between $1.7N_{\rm side}$ and $2.2N_{\rm side}$.

     On fully sampled Gauss–Legendre rings, the maximum ratio of supplied pixel areas to
     Gauss–Legendre areas bounds the squared norm, since the latter weights integrate the
     squared synthesis exactly. On other spherical grids `noise.dual_quad_norm` uses 40 Lanczos
     steps per spin, continuing up to 160 if the leading Ritz pair has a large residual.
     The residual allowance and safety margin give a numerical estimate. They cannot certify
     the largest eigenvalue if the iteration misses its eigenspace. CG also checks positivity
     along the directions it encounters.

  3. **`"dual_fcg"`.**
     - With uniform noise or `prec="iso"`, flexible CG keeps six directions and uses up to 15 static
       dual PCG steps at zero deflection per outer step (inner tolerance 0.1). At zero deflection it
       runs the static solve directly.
     - For non-uniform noise with blocks or tiles on either sky the following algorithms apply.
       On the flat sky the harmonic preconditioner uses strips and tiles as described in
       [the flat-sky notes](masked_filter_flat_and_tiles.md).
       - **Perturbation FGMRES about $\phi = 0$ (default at $\phi \ne 0$ when $S_{\rm len}$ is full-rank on
         $2 \le \ell \le \ell_{\max}^{\rm dat}$ and the mask is not disjoint caps):** writes
         $y(\phi) = (W d - K_0 u_0) + K_0 \eta$ ($\eta$ in harmonic `dat` space, $K_0 = W P B S_{\rm len}$), where
         $(u_0, \bar X_0)$ is solved once to $\mathrm{tol}_0 = 10^{-4}$ for $G u_0 = S_{\rm len}\tilde d$
         ($G = I + H_0$, $H_0 = S_{\rm len} \mathcal{N}_{\rm eff}^{-1} S_{\rm len}$) and cached per data map $d$ across
         all $\phi$ (zero pixel-space RAM). For any $u_0$, the pixel residual is $K_0 r_B$ with
         $$r_B=u_0-R(\phi)(S_{\rm len}\bar X_0)-(I+R(\phi)H_0)\eta,\qquad
         R(\phi)=S_{\rm len}^{-1}\mathcal{D}(\phi)C_{\rm unl}\mathcal{D}(\phi)^\dagger S_{\rm len}^{-1}.$$
         We solve $r_B=0$. This suffices even when the mask gives $K_0$ a null space and the converse fails.
         Right-preconditioning by $G^{-1}$ inside FGMRES evaluates $w + R(\phi)(H_0 w)$ with **no $r - K v$ subtraction**,
         completely eliminating the $\sqrt{C/N}$ cancellation that forced $\mathrm{tol}_{\rm in} \sim 10^{-3}/\sqrt{\mathrm{SNR}_{\max}}$
         in CG-Woodbury. Inner PCG solves $G w \approx V_j$ only to $\mathrm{tol}_{\rm in} = 5\times 10^{-3}$ (tightened
         proportionally when `tol < 1e-7`), warm-starting $\eta$ across MAP iterations via `_pert_eta`, with the exact
         variational term `r_ninv_r` $= \|y\|^2 + 2\langle S_{\rm len}\bar X, r_B\rangle$
         ($r_B = u_0 - \eta - S_{\rm len}^{-1}\mathcal{D}(\phi) X_{\rm WF}$).
         FGMRES restarts after at most 40 iterations from the recomputed residual, the reported final residual is the
         recomputed $\|r_B\|/\|u_0\|$. The cache key is a hash of the data bytes (LRU, at most 32 maps and about 1 GB),
         and masked `MAPLensing.qe_start` seeds it directly from its $\phi = 0$ lensed-covariance solve so the first
         lensed MAP solve avoids recomputing $\phi = 0$; the path is not used when the beam is non-zero at $\ell < 2$
         (where $S_{\rm len}$ vanishes) or when the $\phi = 0$ solve does not reach $\mathrm{tol}_0$ (CG-Woodbury is
         used instead).
       - **Delensing-enhanced perturbation FGMRES for deep polarization:** when `"E" in fields`,
         $\max C_{\rm unl}^{BB} < \tfrac12 \max C_{\rm len}^{BB}$ on the data band and observed-sky peak lensed-$B$ S/N exceeds `0.3`, the zero-deflection
         $G^{-1}$ preconditioner misses the $O(1)$ rank-1 lensed-$B$ and $E\text{–}B$ covariance of
         $\mathcal{D} C_{\rm unl}\mathcal{D}^\dagger$, causing `TEB` at $dP = 4.24\,\mu\mathrm{K}'$ to take 35–41 outer
         iterations. Here $\mathcal D_J$ weights the remapped samples by the full Jacobian before
         projection onto the data band. This differs from the $\sqrt J$ in the pixel Woodbury correction.
         Let $\Pi$ select the fields and modes with positive reference precision. The right preconditioner uses
         $$w_0 \simeq G^{-1} v,\qquad r_0=v-G w_0,\qquad
         q = \mathcal{N}_{\rm eff}^{-1} S_{\rm len} w_0,\qquad f_s = \Pi(C_{\rm len} + N_{\rm obs}) q,$$
         $$m_d = \mathcal D_J(C_{\rm unl} + N_{\rm unl})^{-1}\mathcal D_J^\dagger f_s,\qquad
         w \simeq w_0 + G^{-1}\!\left[r_0+S_{\rm len}^{-1}\Pi\left((C_{\rm len} + N_{\rm obs}) m_d - f_s\right)\right].$$
         The code reuses $q = S_{\rm len}^{-1}(v - w_0 - r_0)$ to save one `apply_Ninv` per outer step.
         With `float32` (`epsilon = 1e-2`) remapping and adaptive inner tolerances
         $\mathrm{tol}_{{\rm in}, w_0} = \mathrm{clip}(3\times 10^{-2}/(1+\mathrm{SNR}_B), 10^{-3}, 10^{-2})$ and
         $\mathrm{tol}_{{\rm in}, w_1} = \mathrm{clip}(6\times 10^{-2}/(1+\mathrm{SNR}_B), 2\times 10^{-3}, 2\times 10^{-2})$
         (with `float32` spin-2 SHTs inside inner PCG only when $\mathrm{tol} \ge 10^{-7}$ and
         $\mathrm{SNR}_{E,{\rm peak}}\cdot 10^{-7} \le 0.5\,\mathrm{tol}_{{\rm in}, w_0}$, keeping outer `apply_B` exact
         `float64`), this cut deep `TEB` outer iterations from **38 to 15** (and at `nside=512, ld=1000`, total lensed wall time
         from **452 s to 223 s** cold / **289 s to 141 s** warm) and deep `EB` from **230 s to 119 s** cold / **179 s to
         92 s** warm at equal accuracy (`err_wf ~ 2-4e-6`), while preserving low outer iteration counts on ultra-deep
         ($dP = 1.5\,\mu\mathrm{K}'$) masks.
       - **CG-Woodbury fallback (disjoint caps, or when $C_{\rm len}$ is singular, e.g. omitted `Clen` with
         $C_{\rm unl}^{BB}=0$):** `m_trunc=8`, inner preconditioner
         $$M_{\rm cgw}(r) = r - K\,\mathrm{PCG}\!\left(A_{0,\rm wh}(C_{\rm len}),\, M_{\rm ring},\, K^\dagger r;\, \mathrm{tol}_{\rm in}\right), \qquad K = W P B S_{\rm len},$$
         with $\mathrm{tol}_{\rm in} = \mathrm{clip}(10^{-3} / \sqrt{\mathrm{SNR}_{\max}}, 10^{-11}, 10^{-3})$. Because $k \ge 1$
         steps of zero-initialized PCG in exact arithmetic satisfy
         $(K^\dagger r)^\dagger v_k=v_k^\dagger G v_k \le (K^\dagger r)^\dagger G^{-1}(K^\dagger r)$,
         $r^\dagger M_{\rm cgw}(r) \ge r^\dagger (I + K K^\dagger)^{-1} r > 0$ for nonzero $r$.
         The inner solve depends nonlinearly on $r$, hence the use of flexible CG.
       - At $\phi=0$ with non-disjoint masks, harmonic PCG solves on the data band, then pads the result
         with zeros to the unlensed band. It uses the same stopping tests as the curved blocks below.
  4. **`"whitened"`.** Harmonic PCG tests $|M r|/|M b|$. It also tests the energy residual and
     $\max(0,0.2\|r\|-10^{-13}\|b\|)/\|u\|$ for pixel noise with temperature or a curved block or tile
     preconditioner, and for extended preconditioners at nonzero deflection. The identity
     $S\mathcal D^\dagger(\bar X-\bar X^*)=(u-u^*)+r$ motivates the last test. It is a proxy for the
     error in $\bar X$, since $S\mathcal D^\dagger$ may have a null space.

  **`cg_method="auto"` selection for pixel noise (`MAPLensing`):**
  - The [method table](../docs/wiener_filter.md#choice-of-method) gives the thresholds and precedence,
    including the one-strip exception on the flat sky and the HEALPix band limit. For high signal-to-noise
    T or TEB on a non-uniform sphere, `prec="auto"` selects `"multigrid"` for both `"dual_fcg"` and
    `"whitened"`. At zero deflection the two use the same harmonic system for a single mask axis.
    At nonzero deflection, in a temperature test with 30 µK-arcmin, a 100 arcmin beam, `nside=128`
    and `ld=256`, `"whitened"` took 112 iterations against 5 outer iterations of `"dual_fcg"`.
  - On the sphere, uniform depth is treated as isotropic only for an exact quadrature for products
    of two data-band fields (Gauss-Legendre with band $\ge 2\ell_{\max}$, tested numerically at construction).
    HEALPix maps still use the non-uniform path. On a uniform flat grid the isotropic preconditioner can
    differ slightly from the exact inverse because it interpolates beam power instead of the beam.
  - HEALPix `T`/`TEB` with $\ell_{\max} > 2.5 N_{\rm side}$ at high S/N warns at construction (at
    $\ell_{\max} = 3N_{\rm side} - 1$ the ring-block solvers need 500+ iterations at $\phi = 0$ and fail at a lensed
    $\phi$).
  - If a static or delensing pixel solve misses tolerance at nonzero deflection, flexible CG continues
    from the last iterate, preconditioned by an inner static solve. For this fallback and the additional
    iterations allowed at zero deflection see [the stopping rules](../docs/wiener_filter.md#stopping-and-fallbacks).
  - Robustness: the curved CG-Woodbury inner solve is capped at `250` iterations for `_MultiAxisRingPrecond` /
    `_DisjointCapPrecond`, `120` when $C/N_{\max} > 10^9$ (and `_solve_harm_pcg_energy` does a one-time exact residual
    refresh $r = b - A u$ upon reaching `tol < 1e-8` to eliminate float64 drift, reducing outer iterations at
    $C/N_{\max} = 2.75\times 10^{10}$ from `99` to `41`), and `60` otherwise; if an inner solve does not reach its tolerance, the correction is rescaled by
    $(c\cdot v)/(v^\dagger G v)$ ($G = I + K^\dagger K$), which keeps $r\cdot M(r) \ge r\cdot(I+KK^\dagger)^{-1}r$ (exact
    positivity in floating point is otherwise lost to cancellation at high $C/N$), and an outer breakdown or stagnation
    continues from the current iterate with the static dual Woodbury inner preconditioner. Pole rings ($\sin\theta < 10^{-6}$)
    are dropped from the spin-2 ring blocks and the hole Woodbury is skipped above $8\times 10^4$ hole pixels.

### 3.3 Preconditioners
Prototype and final benchmarks evaluated isotropic `full` vs `obs` mean, multi-band pixel
diagonals, cooled Elsner–Wandelt messenger fields, Galerkin Laplace/biharmonic inpainting, Ritz deflation, recursive
nested-CG `qcinv`, linear V-cycle harmonic multigrid, sparse pixel-space Laplacians, symmetric two-level dual Woodbury,
and exact per-$m$ ring-block Cholesky:
1. **Sky-averaged (`full`) versus observed-averaged (`obs`).** On the sphere `mean_Ninv_spec("full")`
   gives the $m$-averaged diagonal of $B^\dagger P^\dagger N_{\rm pix}^{-1} P B$ by the addition
   theorem, even on HEALPix. This trace identity does not imply an isotropic operator. On the flat
   sky `M_iso` interpolates the mean precision including $B_\ell^2$. This is an approximation even
   for uniform pixel weights if the beam changes across the interpolation interval (Sec. 1.2).
2. **Exact low-$\ell$ symmetric square-root Woodbury (`_DualLowLSqrt`, used by dual `"data"`, `"delens"`, flat `"dual_fcg"`):**
   $$M_{\rm low}^{1/2} = (I + K_{\rm low} K_{\rm low}^\dagger)^{-1/2} = I - K_{\rm low} E_{1/2} K_{\rm low}^\dagger,
   \qquad E_{1/2} = V\,\mathrm{diag}\!\left(\frac{1}{\sqrt{1+\sigma}(\sqrt{1+\sigma}+1)}\right) V^T,$$
   where $H = K_{\rm low}^\dagger K_{\rm low} = V \mathrm{diag}(\sigma) V^T$ (`m <= chol_max`, ~1 MB storage regardless
   of fine resolution) is assembled to machine precision ($\sim 10^{-14}$) in ~140–280 ms via a tiny exact
   `GLGrid(4*lc, 2*lc)` spin-0/spin-4 projection (curved sky, exact for $2\times 2$ Stokes) or aliasing-free Fourier
   truncation (`nc2 >= 4 * kmax + 2`, flat sky), and applied with tiny $\ell \le \ell_c$ SHTs (~1 ms).
3. **Curved-sky per-$m$ ring-block HODLR/Cholesky (`prec="multigrid"` or `"ring"` on curved pixel noise, `_RingBlockPrecond`):**
   Exact dense eigen-analysis showed that any sharp harmonic coarse/fine split at $\ell_c < \ell_{\max}^{\rm dat}$ suffers a
   fundamental Gibbs principal-angle barrier ($\cos\theta \approx 0.99998$ across a sharp mask boundary, $\kappa \gtrsim 2\times 10^4$
   even with exact $A_{cc}^{-1}$ and $A_{ff}^{-1}$) whenever $C/N_{\rm cut} \gg 1$. `_RingBlockPrecond` eliminates the harmonic
   split altogether by solving all $\ell \le \ell_{{\rm mb}, f}$ simultaneously per azimuthal order $m$, choosing
   **separate per-field caps** $(\ell_{{\rm mb}, T}, \ell_{{\rm mb}, E}, \ell_{{\rm mb}, B})$ automatically (`l_mb_max=None`)
   to cover every multipole where peak $C_\ell^{ff} N_{{\rm inv},\max}^{ff}(\ell) > 2$ up to $\ell_{\max}^{\rm dat}$
   (floored at $\min(\ell_{\max}^{\rm dat}, 256)$ for active fields with $C_\ell > 0$, and skipping spin-2 Legendre
   evaluation above $\max(\ell_{{\rm mb}, E}, \ell_{{\rm mb}, B})$). On $\ell_{{\rm mb}, f} < \ell \le \ell_{\rm mb}$, each
   field uses its diagonal isotropic tail $(1 + C_\ell^{ff} \bar N_{{\rm inv},{\rm full}}^{ff})^{-1}$ inside the symmetric
   congruence $T_\ell\,\mathrm{diag}(M_T, M_E)\,T_\ell^\top$, preserving strict SPD symmetry while cutting `E` factor memory
   by 30–41% when `E` reaches $C/N = 2$ below `T` (e.g. $\ell_{{\rm mb}, T}=3000$ vs $\ell_{{\rm mb}, E}=2298\text{–}2357$
   at $3\,\mu\mathrm{K}'$ `T` / $4.24\,\mu\mathrm{K}'$ `P`, $\ell_{\max}=3000$; `ring_lmax` accepts `None`, an `int`, a
   `(l_T, l_P)` tuple, or a per-field dict):
   - **HODLR factorization:** on blocks $N \le n_0$ ($n_0 = 256$ for $\ell_{\rm mb} \le 512$, $160$ up to
     $1500$, $112$ above), stores the exact lower-triangular dense $L^{-1}$ (fast BLAS `dgemm` apply). On larger blocks,
     recursively compresses $K_{12} = L_1^{-1} A_{12} L_2^{-T}$ via randomized SVD (1 subspace iteration) and scales the
     dropped orthogonal complement by $\alpha = 1 + 1.2\,\sigma_{\rm drop}$, so that approximately $M_{\rm hodlr} \succeq A_{\rm ring}$
     and $\|K_{12}\|_2 < 1$ at every level. $M_{\rm hodlr}$ is SPD by construction; the upper bound is heuristic
     ($\sigma_{\rm drop}$ is estimated from the randomized range, so it can be underestimated): an independent check
     found $\lambda_{\max}(M^{-1}A) - 1 \lesssim 10^{-5}$ for realistic masks and depths but up to 0.06 at
     $0.25\,\mu$K-arcmin and much larger for rough or sparse per-ring weights. The hole Woodbury capacitance
     $K = I - U^\dagger M_{\rm ring} U$ therefore keeps its eigenvalue floor. `ring_lmax` (on `WienerFilter` and
     `MAPLensing`) caps $\ell_{\rm mb}$ to bound set-up time and memory. Build parallelizes across $m$ with
     `ThreadPoolExecutor(nthreads)` and single-threaded OpenBLAS (`_blas_single_thread`). Once factored (and after hole
     Woodbury assembly), the per-$m$ HODLR trees are packed into contiguous flat arrays (lower-triangular packed $L^{-1}$
     and transposed $U^T, V^T$) executed by a runtime-compiled C/OpenMP kernel (`_hodlr.c`, `_clib.py`, with automatic
     Python fallback): auto-vectorized planar loops for $K=1$, interleaved loops for batched $K>1$, plus an OpenMP
     $2\times 2$ complex helper for `TEB` congruences and a zero-RAM L1-resident C kernel (`apply_permode_curved`) for
     `PerMode`. Packing cuts HODLR leaf memory by ~41% (319 MB vs 539 MB/field at $\ell_{\rm mb}=1000$; 644 MB total for
     `TEB`) and eliminates Python GIL contention (`6×` faster single-vector apply, `11×` faster batched $K=8$).
   - **Exact zero-ring pruning in `CurvedPixelNoise`:** completely masked rings ($N_{\rm inv} \equiv 0$ on all pixels of
     the ring) are omitted from the ring geometry passed to `ducc0.sht` in `apply_Ninv`, `data_to_harm`, and
     `residual_xbar` (exact to $\sim 10^{-14}$; `1.71×` faster on $|b| > 20^\circ$ where 34.2% of pixels sit on equatorial
     masked rings). Wrapping harmonic PCG and perturbation FGMRES in `_blas_single_thread()` also eliminates OpenBLAS
     thread spin-wait against `ducc0` (`+24%` faster SHTs).
   - **Half-hemisphere parity:** when ring weights are North–South symmetric to within 3%, even and odd $\ell - m$ decouple
     exactly (doubling `r_max` when N–S asymmetric so even+odd coupled off-diagonals stay accurate).
   - **Decoupled `TEB` congruence:** exact per-$\ell$ $2\times 2$ congruence $T_\ell = S_\ell^{-1} S_{{\rm diag},\ell}$ reduces
     coupled `TEB` to independent `T`, `E`, (and `B` when $C_\ell^{BB}>0$) ring-block solves with $\kappa \le (1+\rho)/(1-\rho)
     \approx 3.5$ independent of $C/N$.
   - **Automatic SO(3) alignment:** detects tilted axisymmetric masks (via the second-moment axis of masked pixels) and conjugates
     the ring-block solve by unitary `ducc0.sht.rotate_alm`, binning rotated weights onto 1D Gauss–Legendre quadrature rings
     (`leggauss(2*l_mb + 4)`, ~50 KB instead of allocating a 2D `GLGrid`).
   - **Exact & per-hole Karhunen–Loève low-rank hole Woodbury (spin-0 `T` and spin-2 `P`):** detects compact point-source
     holes inside observed rings ($f_{\rm hole} \le 10\%$, skipped above $8\times 10^4$ hole pixels), smoothly interpolates
     $W_T$ (and $W_P$ when spin-2 holes are active) across hole-affected rings ($0 < f_{\rm zero} < 0.35$) so the ring
     operator stays low-rank for HODLR while subtracting the exact $\Delta w = W_{\rm sm}/n_\phi - N_{\rm inv} \ge 0$ on
     the hole pixels, and uses tight HODLR tolerance `1e-7` when compact holes are present.
     - For compact hole masks ($\le \texttt{max\_hole\_modes}$, default `1500` for `T` / `1000` for `P`, or non-HEALPix
       grids), uses exact per-pixel Woodbury with full coupled capacitance $K = I - U^\dagger M_{\rm ring} U$ (dense cached
       when $\le \texttt{hole\_cache\_mb}$, otherwise matrix-free per-$m$ BLAS `dsyrk`).
     - For large HEALPix hole masks ($> \texttt{max\_hole\_modes}$, e.g. `50 x 0.5 deg` at `nside=512` = 3,064 hole pixels
       where super-pixels would become coarser than the resolution), finds 8-connected hole components and builds an
       orthonormal per-hole **Karhunen–Loève (preconditioned Slepian) basis** from the top eigenvectors ($\lambda > 0.5$,
       capped at 400 modes/hole and bounded by the total mode budget) of the local preconditioned Gram matrix
       $\tilde G_h(p, q) = \sqrt{\Delta w_p \Delta w_q} \sum_{\ell=2}^{\ell_{\rm mb}} \frac{2\ell+1}{4\pi}
       \frac{C_\ell b_\ell^2}{1 + C_\ell b_\ell^2 w_r} P_\ell(\hat v_p \cdot \hat v_q)$. Holes whose folded colatitude
       spans overlap (including N–S mirror latitudes when `ns_sym` is active, or all holes when total modes $\le 600$) are
       merged into contiguous clusters with **fully coupled SPD capacitance** $K_C = I - U_C^\dagger M_{\rm ring} U_C$
       assembled via BLAS `dsyrk`, preserving cross-hole coupling for holes sharing rings; any spurious negative HODLR-error
       mode is zeroed rather than floored so $K^+$ never overshoots.
     - Spin-2 hole Woodbury is restricted to pure-$E$ (`mode="GRAD_ONLY"`, the block of $E$ only) so $U_E U_E^\dagger \preceq
       A_{EE} - I \implies K_P \succ 0$ unconditionally even when $C_\ell^{BB} > 0$ (avoiding the indefiniteness caused by
       omitting $A_{EB}$ in `_RingBlockPrecond`). It activates automatically whenever peak $E$-mode $\mathrm{SNR} > 200$,
       holes are resolved ($\ell_{{\rm mb},E} r_{\rm eff} \ge 5.0$), and $N_{\rm comp} \le 500$. At `nside=512, ld=1000` on
       `50 x 0.5 deg` holes (3,064 pix), `EB` converges in `15 it (8.7 s)` at $\phi=0$ and `22 it (190 s)` cold lensed, and
       `TEB` in `31 it (28.8 s)` at $\phi=0$ and `24 it (400 s)` cold lensed.
   - **Runtime dispatch optimizations:** ring-block build and apply share a persistent per-`nthreads` `ThreadPoolExecutor`
     (eliminating per-PCG-step thread-pool creation), cache direct OpenBLAS `ctypes` thread-control handles before falling
     back to `threadpoolctl`, and use zero-copy `float64` views on single-vector solves (`K=1`). In `CurvedLensingOp.grad_qd`,
     the $\phi = 0$ (`is_zero=True`) path uses regular `ducc0.sht.synthesis_deriv1` and spin-1/3 `synthesis` instead of
     irregular `synthesis_general` (~1.8–2.0× faster for `qe_start` and $\phi = 0$ mean-field simulations).
     The OpenBLAS guard is re-entrant (only the outermost of overlapping uses saves and restores the thread count),
     and the pools are rebuilt in a forked child. Hole grouping into super-pixels uses NEST indices, so at a
     non-power-of-two $N_{\rm side}$ hole pixels are grouped on the NEST pixels of the next power of two. Disjoint-cap
     patches use the per-field caps of the full noise, so all patches share the same multipole ranges.
   - **Multi-axis intersecting footprints (`_MultiAxisRingPrecond`):** when `_detect_mask_axes` (boundary-tangent RANSAC)
     finds two circular-cut axes, `_make_curved_ring_precond` builds one ring-block preconditioner $B_k$ per axis directly from
     1D conditional ring weights (via `_ring_override`, avoiding 2D `GLGrid`/`CurvedPixelNoise` copies), combined in the
     symmetric multiplicative Schwarz sweep $B_0 \to B_1 \to B_c \to B_1 \to B_0$ with damping $\omega_k = \min(1, 1.4/\lambda_k)$.
     Here $\lambda_k$ estimates the largest eigenvalue of $B_k A_0$ by 15 power iterations.
     The sweep needs $\omega_k\lambda_{\max}(B_k A_0)<2$ for the contraction argument.
     The factor 1.4 leaves a margin since the power estimate is a lower bound.
     For $\mathrm{SNR}_T > 10^4$, the corner Galerkin term $B_c = Z(Z^\top A_0 Z)^+ Z^\top$ ($\ell \le \ell_c = \min(\ell_{\rm mb}, 256)$)
     projects `noise.ninv_T` once onto exact `GLGrid(4*l_c, 2*l_c)` when `npix` is larger ($N_{\rm side}$-independent assembly,
     ~5.3–5.6 s at both `nside=64` and `nside=512`), builds $A_c$ corner-by-corner with BLAS `dgemm` (<60 MB temporary RAM),
     and applies $B_c$ matrix-free via `rotate_alm` keeping only $A_c^+$ and 1D north-pole Slepian profiles in RAM (~2 MB
     persistent vs ~435 MB previously).
   - **Disjoint survey patches (`_DisjointCapPrecond`):** when the observed (T or P) pixels form 2–6 connected components,
     each covering at least 1% of the sky, approximately axisymmetric about its centroid, not coaxial, and with union not
     axisymmetric about any candidate axis, curved `"dual_fcg"` uses a dual block-Jacobi CG-Woodbury preconditioner (one
     rotated `_RingBlockPrecond` per patch). The harmonic average of the
     patch preconditioners used by `"whitened"` can be poor. Any observed pixel outside the patches would leave $M$ singular, so
     masks with smaller islands fall back to the other preconditioners.
   - **Sharing the factorization (`_CongruenceRingPrecond`):** the lensed-covariance preconditioner of the CG-Woodbury
     inner solve and `MAPLensing.wf_qe.M` reuse the unlensed ring-block factorization up to `M_unl.l_low` through the per-$\ell$
     congruence $T M_{\rm unl} T^\dagger$, $T = S_{\rm len}^{-1} S_{\rm unl}$ (with the isotropic preconditioner on $B$ when
     $C_{\rm unl}^{BB} = 0 < C_{\rm len}^{BB}$ and lensed-$B$ $C/N \le 30$), and apply the lensed isotropic preconditioner
     `M_iso_d` directly above `M_unl.l_low` (and everywhere when `M_unl` is inactive). On the common active fields the change of basis
     must be invertible. If either square root is singular there, the change is the identity at that multipole.
     A pseudo-inverse would lose directions on which the whitened system still has its identity term.
     In the signal-dominated limit the congruence approximates $(A_0^{\rm len})^{-1}$.
     Where the noise dominates it differs by about $C^{\rm unl}_\ell / C^{\rm len}_\ell$. It cut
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
  However, as established in `hiphi`'s isotropic validation (the method note, Sec. "Iterative reconstruction from
  maps"), omitting the $\phi$-dependent mean-field response $g^{\rm MF}(\phi) - g^{\rm MF}(0) \approx R^{\rm MF}\phi$
  biases the MAP amplitude low by ~15–20% for $T$ and ~1–5% for $EB$.

### 4.2 Dense-Matrix Verification
On a masked sphere (`ld=6, lu=8, Lmax=4, EB, C^BB=0, f_sky=0.791`) compared against exact dense `slogdet` derivatives:

| Estimator / Approximation | Metric | Measured Result |
|---|---|---|
| Naive MC `std` ($d = \mathcal{M}X + n$, legs $\bar X, X_{\rm WF}$) | single-sim RMS / $\|g^{\rm MF}(0)\|$ | `5.72` (baseline) |
| Signal-only MC `sig` (Carron & Lewis B4: $d = \mathcal{M}X$, legs $\bar X, X$) | single-sim RMS / $\|g^{\rm MF}(0)\|$ | `3.54` (**2.6×** lower variance) |
| Noise-only MC `noi` (Carron & Lewis B6: $d = n$, legs $\tilde n, X_{\rm WF}$) | single-sim RMS / $\|g^{\rm MF}(0)\|$ | `3.13` (**3.3×** lower variance) |
| **Signal-only + isotropic CV `sig_cv`** ($\bar X - f_{\rm sky}\bar X_{\rm iso}$, leg $X$) | single-sim RMS / $\|g^{\rm MF}(0)\|$ | **`1.63`** (**12.3×** lower variance; zero for a matching uniform reference) |
| $\Delta g^{\rm MF} = g^{\rm MF}(\phi) - g^{\rm MF}(0)$ vs $R^{\rm MF}_{\rm full}\phi$ | correlation / rel. error | **`0.9930`** / `0.166` (vs `0.468` for $R^{\rm MF}_{\rm obs}\phi$) |

The control variate uses $\alpha=$ `noise.fsky` and $\bar X_{\rm iso}(X)=F_{0,\rm obs}X$.
For flat pixel maps the reference interpolates the beam before squaring, just as the observation operator
applies the interpolated beam once in each direction. Its mean gradient at zero deflection is zero by
statistical homogeneity. On a uniform sky with a matching reference filter, the two legs cancel realization
by realization up to solve accuracy. Full coverage alone
does not ensure cancellation, for example with unequal Stokes weights or inexact HEALPix quadrature.

### 4.3 Supported Mean-Field Modes in `MAPLensing`
For the gradient of the negative log posterior the mean field enters with a **plus** sign.
The six explicit choices (`mf="auto"` selects the first for isotropic noise and the second for pixels) are

1. **`mf="analytic"`.** For isotropic noise use the linear response and, when active, the finite-amplitude
   correction for scattering into B from `MeanFieldFunctional`.
2. **`mf="hybrid"`.** Estimate $g_0=\hat g^{\rm MF}_{\rm MC}(0)$ once, by default using `sig_cv`, or
   supply it as `mf0`. For a zero-mean prior and gradient lenses alone the minimized objective is
   $$\mathcal J=\tfrac12 d^\dagger\mathrm{Cov}^{-1}d+\tfrac12\phi^\dagger C_{\phi\phi}^{-1}\phi
     +g_0^\dagger\phi+\tfrac12 p^\dagger R^{\rm MF} p+\Delta\Phi_B(p).$$
   Here $p$ is the potential whose convergence is weighted by the survey window (`_observed_part`).
   The response uses the effective noise of the observed area and the finite-amplitude term uses
   lens power per effective area. Without a window $p=\phi$. The gradient applies the transpose of the
   window operation to both terms depending on $p$.
   - **Cost:** $N_{\rm mf}$ Wiener filters at $\phi = 0$ (where $\mathcal{D}(0) = I$, so NO lensing transforms $\mathcal{D}$
     are called). Where supported, solve in batches via `WienerFilter.solve_zero_batch` purely on $\ell \le \ell_{\max}^{\rm dat}$
     through the interleaved C/OpenMP HODLR kernel with parallel `apply_Ninv` across threads and harmonic-only
     `is_harm_signal=True` RHS (skipping pixel-map synthesis/allocation for `sig`/`sig_cv`; ~11.5 s/sim for `TEB` and
     ~3.4 s/sim for `EB` at `nside=512, ld=1000`, ~2.4× faster than unbatched baseline). No extra mean-field solves are needed during L-BFGS.
   - **MC noise:** With `sig_cv` and $N_{\rm mf} = 16\text{–}40$ sims, the residual MC noise in $\hat g^{\rm MF}_{\rm MC}(0)$
     is $\lesssim N_0 / (12 N_{\rm mf}) \ll N_0$ in the observed region.
3. **`mf="mc"`.** At each trial deflection estimate the entire mean field with common random
   numbers and warm starts. Step acceptance uses the gradient because the objective omits the log determinant.
4. **`mf="mc0"`.** Keep only $g_0^\dagger\phi$ of the three mean-field terms in the hybrid objective.
5. **`mf="linear"`.** Drop $\Delta\Phi_B$ and keep the linear response, including $g_0$ for pixel noise.
6. **`mf="none"`.** Omit the mean field.

### 4.4 Masked QE Starting Point and `H0inv`
- For `IsotropicNoise`: `qe_start` and `H0inv` are completely unchanged.
- For pixel noise:
  - `H0inv` uses `RF_obs` computed at `noise.mean_Ninv_spec("obs")` (the noise density inside the observed region), so
    inside the observed sky the initial L-BFGS curvature matches the local Fisher information without $1/f_{\rm sky}$
    overshoot.
  - `qe_start` solves the $\phi = 0$ masked Wiener filter with **lensed** covariance $C^{\rm len}$ on both legs, subtracts the masked QE mean
    field $\hat g^{\rm MF, len}_{\rm MC}(0)$ (computed with `sig_cv` at $\phi = 0$ using $C^{\rm len}$ by default, or passed via
    `mf_qe=`, zero when `mf="none"`), and multiplies by the observed-sky Wiener normalization
    $\frac{C_L^{\phi\phi}}{C_L^{\phi\phi} + N_{0,L}^{\rm obs}} \frac{1}{R_L^{\rm obs}}$.
  - Because $\mathcal{D}(0) = I$ at $\phi = 0$, the $\phi = 0$ Wiener filter for both `qe_start` and `mc_mean_field`
    at $\phi = 0$ skips $\mathcal{D}, \mathcal{D}^\dagger$ entirely (`op.forward`/`adjoint` are never called!), making
    masked QE and $\phi=0$ mean-field simulations 4–10× faster than lensed iterations!

---

## 5. Initial implementation (historical benchmarks, superseded by Secs. 3 and 4)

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

### Delensing correction

For a square mask keeping the central 76% of each side of a 10-degree periodic box, the positive-definite
correction reduced the number of iterations but increased the cost per step. These are EB solves at the
simulated deflection with a 4 arcmin beam, $\ell_{\max}^{\rm unl}=\ell_{\max}^{\rm dat}+150$ and tolerance
$10^{-6}$. Times are means over three solves on one thread after warm-up. Counts include any flexible CG
steps after 200 iterations. The last column gives the relative Euclidean error in $\bar X$ against the
static pixel solver at tolerance $10^{-10}$. Each pair gives the original and corrected result.

| Grid | Data cut | Polarization noise (µK arcmin) | Iterations | Seconds | Relative error |
|---|---|---|---|---|---|
| 64² | 450 | 1.5 | 243 → 232 | 0.480 → 0.548 | 7.10e-6 → 9.51e-6 |
| 96² | 900 | 3 | 201 → 194 | 0.429 → 0.707 | 4.33e-6 → 1.69e-6 |
| 128² | 1500 | 6 | 201 → 76 | 1.046 → 0.509 | 9.97e-7 → 9.06e-7 |

With finer grids and deeper unlensed bands the extra remapping pair usually costs more than it saves.
The correction ensures positivity under the quadrature condition of Sec. 3.2. The same comparison for EB with the
band $|\cos\theta|<0.3$ masked and a 30 arcmin beam on HEALPix, and for a 10-degree box with a border of 1/8 of its side
masked and a 2 arcmin beam ($n=192$), used one solve each to a tolerance of $10^{-6}$ on one thread.
The HEALPix timings precede the change to the spherical area factor in Sec. 3.2.

| Case | $\ell_{\max}^{\rm dat}$, $\ell_{\max}^{\rm unl}$ | Polarization noise (µK arcmin) | Iterations | Seconds |
|---|---|---|---|---|
| flat | 1500, 2000 | 1.4 | 121 → 112 | 1.7 → 1.9 |
| flat | 1500, 2000 | 4 | 74 → 81 | 0.7 → 1.1 |
| flat | 1500, 2000 | 8 | 44 → 45 | 0.4 → 0.6 |
| `nside=64` | 128, 160 | 5 | 62 → 59 | 1.5 → 2.6 |
| `nside=64` | 150, 190 | 5 | 94 → 90 | 3.3 → 5.3 |
| `nside=128` | 300, 360 | 5 | 102 → 75 | 22 → 19 |
| `nside=128` | 250, 300 | 20 | 14 → 13 | 2.1 → 2.5 |

### Static or corrected delensing preconditioner?

The static `"data"` preconditioner saves both remapping pairs. For flat EB on a 10-degree box
with a binary mask, it was faster even at half the tolerance. These are single solves at the
simulated deflection (`simulate(rng=1)`, 2 arcmin beam, 4 µK arcmin, one thread, `epsilon=1e-10`).
Errors are relative norms of $\bar X$ against `"delens"` at $10^{-9}$.

| Mask | Grid | Data and unlensed cuts | `"data"` at $5\times10^{-7}$, time and error | `"delens"` at $10^{-6}$, time and error |
|---|---|---|---|---|
| Border of 1/8 of the side | 192² | 1500, 2000 | 0.97 s, 1.08e-6 | 2.07 s, 1.24e-6 |
| Central hole of radius 4 pixels | 96² | 1100, 1400 | 0.24 s, 7.55e-7 | 0.35 s, 1.03e-6 |

The gap depends on the accuracy of the remapping. With the default `epsilon=1e-7` and another realization, the first
case took 1.06 s with `"data"` and 1.21 s with `"delens"`, and at 1.4 µK arcmin `"delens"` was faster (2.05 s against 2.69 s).

The order reversed in three-step MAP runs with warm starts on the apodized patch with two holes and
varying depth of `test_high_snr_masked_flat_eb_and_t_auto_converge` (64², `simulate(rng=603)`,
`mf="none"`, one thread, tolerance $10^{-5}$, 200 iterations before fallback). At 1 µK arcmin,
`"data"` took 2.45–2.46 s and `"delens"` 1.58–1.60 s in two runs with the order swapped.
At 1.5 µK arcmin the times were 1.34–1.35 s and 0.96–0.97 s respectively. All solves converged.

### Earlier measurements

The following measurements predate the correction to the delensing preconditioner in Sec. 3.2 (`OMP_NUM_THREADS=3`, `ducc0 0.42.0`, true errors vs tightly converged references):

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

| Curved High-Res `T` (`nside=512, ld=1000, lu=1100, 3 uK', 3'`, Gal + 50×0.25° holes + aniso) | `>720 F` (`356s`, old `l_mb=600` dense) | **HODLR (`l_mb=1000`, `33.2s`, `588 MB`) + $\phi=0$ pert FGMRES**: $\phi=0$: **`17 T`** (`14.0s`, `err_wf=2.2e-8`); lensed cold: **`7 T`** (`38.8s`, `err_wf=4.0e-7`, `err_J=6.1e-14`) | **`6 it`** (`22.8s`) |
| Curved High-Res `gal TEB` (`nside=512, ld=1000, lu=1100, 3 uK' T / 4.24 uK' P, 3'`) | `>720 F` (old `l_mb=520`) | **HODLR (`l_mb=1000`, `36.5s`, `1.09 GB`)**: $\phi=0$: **`28 T`** (`32.2s`, `err_wf=2.8e-8`, `err_xb=4.6e-8`) | — |
| Curved High-Res `survey_apod T` (`nside=512, ld=1000, lu=1100, 3 uK', 3'`, 2° apod) | `>720 F` (old `l_mb=600`, ~150 s corner) | **HODLR `_MultiAxisRingPrecond` (`72.8s`, `1.61 GB`, corner `5.6s` / `2 MB`)**: $\phi=0$: **`111 T`** (`350.4s`, `err_wf=4.5e-8`, `err_xb=1.1e-6`) | — |
| Curved High-Res `gal T` (`nside=1024, ld=1500, lu=1600, 2 uK', 2'`) | OOM / `>720 F` (old `l_mb=600`) | **HODLR (`l_mb=1500`, `58–71s`, `1.33 GB`) + $\phi=0$ pert FGMRES**: $\phi=0$: **`30 T`** (`49.5s`, `err_wf=4.6e-8`); lensed cold: **`9 T`** (`120.9s`), cached $\phi=0$: **`8 T`** (`71.8s`) | — |
| Curved `survey` lensed speedup (`nside=64, ld=128, lu=148`, sharp/apod, `T` & `TEB`) | CG-Woodbury: `35.1 / 16.9s` (`T`), `106.6 / 60.5s` (`TEB`) | **$\phi=0$ pert FGMRES**: cold `13.7 / 5.7s` (`T`, 2.6–3.0×), `29.6 / 16.7s` (`TEB`, 3.6×) | warm `7.6 / 3.0s` (`T`, 4.5–5.6×), `15.3 / 7.2s` (`TEB`, 7.0–8.4×) |

| Curved Deep `TEB` (`nside=256, ld=500, lu=550, 3 uK' T / 4.24 uK' P, 3'`, Gal + aniso) | Pert FGMRES without delens: `38 it` (`123.3s` cold) | **Delensing-enhanced pert FGMRES (`dual_fcg/multigrid`)**: setup `5.0s`, $\phi=0$: **`15 it`** (`3.00s`), cold **`15 it`** (`44.9s`, `err_xwf=3.0e-6`, `err_xb=2.9e-7`, `err_J=3.3e-14`) | **`13 it`** (`37.8s`) |
| Curved Deep `EB` (`nside=256, ld=500, lu=550, 4.24 uK' P, 3'`, Gal + aniso) | `delens/auto`: $\phi=0$ `101 it` (`20.2s`), cold `106 it` (`56.0s`), warm `74 it` (`40.0s`) | **`auto` (`dual_fcg/multigrid` + delens pert)**: setup `4.7s`, $\phi=0$: **`4 it`** (`0.65s`), cold **`17 it`** (`27.5s`, `err_xwf=7.3e-7`, `err_xb=7.3e-8`, `err_J=7.8e-15`) | **`14 it`** (`21.9s`) |
| Curved Resolved Pol Holes `TEB` / `EB` (`nside=256, ld=500, lu=550, 20x0.8°`, `dP=4.24 uK'`) | T-only holes: `TEB` $\phi=0$ `77 it` (`21.5s`), lensed `146.8s`; `EB` $\phi=0$ `45 it` (`4.92s`) | **Auto spin-2 hole Woodbury**: `TEB` $\phi=0$ **`15 it`** (`5.35s`), lensed **`15 it`** (`102.0s`, `errL=2.2e-7`); `EB` $\phi=0$ **`4 it`** (`1.15s`, `err0=5.0e-10`) | — |
| Curved Separate `l_mb` `TEB` (`nside=1024, ld=2000, 10 uK' T / 14.1 uK' P, 3'`) | Coupled `(2000,2000)`: `250.2s` setup, `4.08 GB` factors, $\phi=0$ `18 it` (`118.7s`) | **Separate `(2000,1677)`**: `224.7s` setup (-10%), `3.50 GB` factors (-30% on `E`), $\phi=0$ `19 it` (`105.5s`) | — |
| End-to-End `MAPLensing.run` (`nside=256, ld=400, lu=450, 3 uK' T / 4.24 uK' P, 3 iter, 6 hybrid MF sims, init="qe"`) | `EB`: `310.5s`; `TEB`: `143.7s` | **`EB`**: **`52.7s`** (**5.9× faster**); **`TEB`**: **`108.9s`** (**1.32× faster**, lensed `85.7s -> 56.6s`) | — |

Remaining open regimes on the curved sphere: (1) ultra-deep polarization ($dP \lesssim 1.5\,\mu\mathrm{K}'$, peak
lensed-$B$ $C/N \gtrsim 15$), where `E`-`B` axisymmetric mask coupling in the inner $\phi = 0$ solves and multi-step
delensing residuals leave ~26–33 outer FGMRES iterations (`TEB`/`EB` at $dP=1.41\,\mu\mathrm{K}'$, `ld=256`); (2) very
large hole masks exceeding the $8\times 10^4$ hole-pixel cap (or $N_{\rm comp} > 500$ for spin-2 holes) where the
hole Woodbury is skipped; (3) un-apodized sharply tilted cuts on coarse HEALPix pixels (1–2° apodization eliminates
the pixel staircase); and (4) irregular masks whose beams or spectra vanish inside $2 \le \ell \le \ell_{\rm mb}$ (or
have $T$ signal at $\ell < 2$ or $TB$/$EB$ correlation), where `TilePrecond` (`curvedtiles.py`) cannot be used and the
solver falls back to ring blocks. Note also that on HEALPix grids, $\ell_{\max}^{\rm dat}$ should stay $\le 2 N_{\rm side}$
to avoid pixel-aliasing $m \leftrightarrow 4 N_{\rm side} - m$ coupling.

---

## 7. References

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
- **Carron, J. & Reinecke, M. (2026),** *Fast partial-sky spherical harmonic transforms*, A&A 715, A168
  [arXiv:2603.17166] (transforms on a cap: `maps.CapTransform`).
- **Belkner, S., Carron, J., Legrand, L., Umiltà, C., Pryke, C. & Bischoff, C. (2023),** *CMB-S4: Iterative internal
  delensing and $r$ constraints*, arXiv:2310.06729 (`delensalot` masked curved-sky MAP pipeline and constant $\phi=0$
  mean-field approximation).
- **Notay, Y. (2000),** *Flexible conjugate gradients*, SIAM J. Sci. Comput. 22, 1444–1460.
