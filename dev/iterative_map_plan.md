# Plan: map-level iterative (MAP) lensing reconstruction in `qebias`, curved and flat sky

Status: reviewed and revised technical design. The package already predicts the noise, response, Wiener filter,
partially delensed spectra, and $N_1$ bias of iterative lensing reconstruction (`IterativeLensing`, following
Hirata & Seljak 2003, Smith et al. 2012, Carron & Lewis 2017, and Legrand & Carron 2022). This plan specifies the
map-level iterative (MAP) estimator on the full curved sky and on a periodic flat box so that simulations can
directly test `IterativeLensing` predictions and users can run MAP lensing reconstruction and internal delensing
within `qebias`.

---

## 1. Scope and Conventions

### 1.1 Scope
- **Inputs:** Beam-deconvolved harmonic coefficients of $T, E, B$ (any subset matching `fields` in `"T"`, `"EB"`,
  `"TEB"`):
  - Curved sky: packed real-field `alm` arrays (ducc0/healpy layout, $m \ge 0$), matching `maps.qe_alm`.
  - Flat periodic box: $(n, n)$ complex Fourier grids (box side `box` in radians, numpy FFT ordering, Nyquist
    row/column dropped), matching `flatsky.maps.qe_flat`.
- **Noise and beam model (P0–P5):** Isotropic beam-deconvolved noise spectra $N_T(\ell), N_P(\ell)$ and multipole
  cuts $\ell \in [\ell_{\min}, \ell_{\max,T}]$ ($T$), $\ell \in [\ell_{\min,P}, \ell_{\max,P}]$ ($E, B$), with
  $\ell < 2$ excluded — identical to `spectra.Experiment`. Sky masks, anisotropic pixel noise, and joint
  gradient+curl optimization are deferred to Phase P6, while keeping the operator interfaces ready for them.
- **Outputs:** MAP potential $\hat\phi^{(i)}$ at each iteration $i = 0, \dots, n_{\rm iter}$, final Wiener-filtered
  unlensed CMB $X_{\rm WF}$ and inverse-variance-filtered lensed residual $\bar X$, response-normalized estimates
  directly comparable to `IterativeLensing.N0` / `IterativeLensing.N1`, delensed CMB helpers, and per-iteration
  convergence diagnostics.

### 1.2 Package Conventions and Inner Products
All equations below use the exact conventions of `estimators.py`, `maps.py`, `flatsky/maps.py`, and
`fullsky/biases.py`:

- **Spin components:**
  $${}_0 X = T, \qquad {}_{\pm 2} X = -(E \pm iB), \qquad {}_{\pm 2} X(\hat n) = (Q \pm iU)(\hat n) = -\sum_{\ell m}(E_{\ell m} \pm i B_{\ell m})\,{}_{\pm 2}Y_{\ell m}(\hat n).$$
- **Spin-raising / lowering operators:**
  $$\eth\,{}_s Y_{\ell m} = +\sqrt{(\ell - s)(\ell + s + 1)}\,{}_{s+1}Y_{\ell m}, \qquad \bar\eth\,{}_s Y_{\ell m} = -\sqrt{(\ell + s)(\ell - s + 1)}\,{}_{s-1}Y_{\ell m},$$
  with $\eth = -(\partial_\theta + \frac{i}{\sin\theta}\partial_\varphi)$ on the sphere and
  $\eth = -(\partial_x + i\partial_y)$ on the flat box (where ${}_s E_{\mathbf{l}}(\mathbf{x}) = i^{-s} e^{i s \varphi_l} e^{i\mathbf{l}\cdot\mathbf{x}}$).
- **Deflection and curl sign:**
  - Curved sky: $\alpha_\theta + i\alpha_\varphi = -\eth(\phi + i\Omega) = -\sum_{LM} a_L (\phi_{LM} + i\Omega_{LM})\,{}_{+1}Y_{LM}(\hat n)$,
    with $a_L = \sqrt{L(L+1)}$. Passing `[a_L * phi, a_L * omega]` to `ducc0.sht.synthesis(..., spin=1)` produces
    $(\alpha_\theta, \alpha_\varphi)$ directly, matching BOTH `lenspyx` (`dglm = a_L phi`, `dclm = a_L Omega`) and
    `qebias`'s positive response conventions (`FullSkyBiases.response(curl=False/True)` and `estimators.lensing`).
  - Flat box: $\alpha_x(\mathbf{l}) = i l_x \phi - i l_y \Omega$, $\alpha_y(\mathbf{l}) = i l_y \phi + i l_x \Omega$,
    matching `FlatSkyBiases.response(curl=False/True)` and `flatsky.maps.qe_flat`.
- **Real-field inner products (CRITICAL for CG and L-BFGS):**
  All dot products in CG and L-BFGS must use the full-$m$ Euclidean inner product so that $m = 0$ and $m > 0$ modes
  carry equal statistical weight (using raw `np.vdot` on packed $m \ge 0$ alms underweights $m = 0$ by 2 and
  corrupts CG orthogonality and L-BFGS curvature):
  $$\langle a, b \rangle_{\rm alm} = \sum_{\ell} a_{\ell 0} b_{\ell 0} + 2 \sum_{\ell,\, m > 0} \mathrm{Re}(a_{\ell m}^* b_{\ell m}) = \sum_{\ell, m=-\ell}^{\ell} a_{\ell m}^* b_{\ell m},$$
  $$\langle a, b \rangle_{\rm flat} = \frac{1}{\mathrm{box}^2} \sum_{\mathbf{k}} \mathrm{Re}\!\left(a(\mathbf{k})^* b(\mathbf{k})\right) \quad (\text{Nyquist row/col zeroed}).$$
  Gradients $g$ of any real functional $f(\phi)$ are defined via the Riesz representation $\delta f = \langle g, \delta\phi \rangle$.

### 1.3 Multipole Limits and Quadrature Grids
Keep four distinct bandlimits explicit (never silently conflate them):

| Symbol | Meaning | Default |
|---|---|---|
| $\ell_{\max}^{\rm dat}$ | Largest observed CMB multipole (`max(lmax_T, lmax_P)` of used fields) | from `Experiment` |
| $\ell_{\max}^{\rm unl}$ | Bandlimit of unlensed CMB $X_{\rm unl}$ inside $\mathcal{D}(\phi)$ | $\ell_{\max}^{\rm dat} + 500$ (matching `spectra.CAMB_MARGIN`; configurable, e.g. $= \ell_{\max}^{\rm dat}$ for exact $\phi=0$ unit tests) |
| $L_{\max}$ | Reconstruction bandlimit for $\phi$ | `it.Lmax_delens` (typically $\max(L_{\max}^{\rm out}, 2\ell_{\max}^{\rm dat})$) |
| $\ell_{\max}^{\rm geom}$ | GL grid bandlimit for $\mathcal{D}, \mathcal{D}^\dagger$ inside CG | $\ge \max(\ell_{\max}^{\rm unl}, \ell_{\max}^{\rm dat})$ (exact $\mathcal{D}(0) = I$ requires $n_{\rm ring} \ge \ell_{\max}^{\rm dat} + 1$) |
| `band_grad` | Anti-aliased GL bandlimit for the quadratic product $V_+$ in $g^{\rm QD}$ (evaluated once per outer iteration, NOT inside CG) | $\ell_{\max}^{\rm dat} + \ell_{\max}^{\rm unl} + L_{\max}$ (exact anti-aliasing; equals $2\ell_{\max} + L_{\max}$ of `maps.GLGrid` when $\ell_{\max}^{\rm unl} = \ell_{\max}^{\rm dat}$) |

On the flat periodic box $(n, n)$: the lensing real-space grid $(m_{\rm lens}, m_{\rm lens})$ covers aliasing of
$\mathcal{D}, \mathcal{D}^\dagger$ ($m_{\rm lens} = 2\,\text{good\_size}(\lceil (\ell_{\max}^{\rm unl} + \ell_{\max}^{\rm dat} + 2)/\Delta k \rceil / 2)$, $\ge n$),
and the gradient product grid $(m_{\rm grad}, m_{\rm grad})$ covers $\ell_{\max}^{\rm dat} + \ell_{\max}^{\rm unl} + L_{\max}$
(matching `flatsky.maps.qe_flat`).

---

## 2. Algorithm (Hirata & Seljak 2003; Carron & Lewis 2017; Legrand & Carron 2022; `delensalot`)

### 2.1 Data Model and Posterior
With beam-deconvolved harmonic data $d = (T, E, B)$ and harmonic-to-harmonic lensing operator
$\mathcal{D}(\phi): X_{\rm unl}(\ell \le \ell_{\max}^{\rm unl}) \mapsto \tilde X(\ell \le \ell_{\max}^{\rm dat})$,
$$d = \mathcal{D}(\phi) X + n, \qquad X \sim \mathcal{N}(0, C), \qquad n \sim \mathcal{N}(0, N).$$
For isotropic noise and beam, working directly with beam-deconvolved data and effective harmonic inverse noise
$\mathcal{N}^{-1}_\ell = \mathrm{diag}(N_T(\ell)^{-1}, N_P(\ell)^{-1}, N_P(\ell)^{-1})$ on kept multipoles (and $0$
outside $[\ell_{\min}, \ell_{\max}]$ or for unused fields) is mathematically identical to
$d_{\rm raw} = B \mathcal{D}(\phi) X + n_{\rm raw}$ with $B^\dagger N_{\rm raw}^{-1} B = \mathcal{N}^{-1}$, while
supporting arbitrary `Experiment` noise spectra $N_T(\ell), N_P(\ell)$ ($1/f$, foregrounds, separate $T/P$ cuts).
In Phase P6 (masks and anisotropic pixel noise), $\mathcal{N}^{-1}$ simply generalizes to
$B^\dagger \mathcal{Y}_{\rm obs}^\dagger N_{\rm pix}^{-1} \mathcal{Y}_{\rm obs} B$ without changing the outer
structure.

The negative log-posterior is:
$$-\ln P(\phi \mid d) = \frac{1}{2} d^\dagger \mathrm{Cov}(\phi)^{-1} d + \frac{1}{2} \ln\det \mathrm{Cov}(\phi) + \frac{1}{2} \phi^\dagger C_{\phi\phi}^{-1} \phi + \text{const}, \qquad \mathrm{Cov}(\phi) = \mathcal{D}(\phi) C \mathcal{D}(\phi)^\dagger + N.$$
Maximizing $\ln P(\phi \mid d)$ sets its gradient to zero:
$$g^{\rm tot}(\phi) \equiv \nabla_\phi \ln P(\phi \mid d) = g^{\rm QD}(\phi) - g^{\rm MF}(\phi) - C_{\phi\phi}^{-1} \phi = 0,$$
where:
- $g^{\rm QD}(\phi) = -\nabla_\phi\!\left(\frac{1}{2} d^\dagger \mathrm{Cov}(\phi)^{-1} d\right)$ is the quadratic (data) gradient,
- $g^{\rm MF}(\phi) = +\nabla_\phi\!\left(\frac{1}{2} \ln\det \mathrm{Cov}(\phi)\right) = \langle g^{\rm QD}(\phi; d_{\rm sim}) \rangle_{d_{\rm sim}\sim\mathcal{N}(0, \mathrm{Cov}(\phi))}$ is the mean-field gradient,
- $C_{\phi\phi}^{-1}\phi$ is the Gaussian prior gradient (zero for $L < 2$ or $L > L_{\max}$).

### 2.2 Wiener Filter and Whitened Preconditioned CG
Differentiating $\frac{1}{2} d^\dagger \mathrm{Cov}(\phi)^{-1} d$ gives:
$$\delta\!\left(-\frac{1}{2} d^\dagger \mathrm{Cov}^{-1} d\right) = \bar X^\dagger (\delta\mathcal{D}) X_{\rm WF},$$
where the two legs are the **Wiener-filtered unlensed CMB** $X_{\rm WF}$ and the **inverse-variance-filtered lensed residual** $\bar X$:
$$X_{\rm WF} = C \mathcal{D}^\dagger \mathrm{Cov}(\phi)^{-1} d, \qquad \bar X \equiv \mathrm{Cov}(\phi)^{-1} d = \mathcal{N}^{-1}\!\left(d - \mathcal{D}(\phi) X_{\rm WF}\right).$$

**Handling singular $C$ (e.g., $C_\ell^{BB,\mathrm{unl}} = 0$):**
The naive normal equation $(C^{-1} + \mathcal{D}^\dagger \mathcal{N}^{-1} \mathcal{D}) X_{\rm WF} = \mathcal{D}^\dagger \mathcal{N}^{-1} d$
is **singular** whenever $C_\ell^{BB} = 0$ (scalar unlensed CMB, the default in `qebias`) or $\ell < 2$. Instead,
solve the **whitened $u$-form** with $X_{\rm WF} = C^{1/2} u$ ($C_\ell^{1/2}$ the symmetric PSD square root from
`np.linalg.eigh`, zero on null modes):
$$\underbrace{\left(I + C^{1/2} \mathcal{D}(\phi)^\dagger \mathcal{N}^{-1} \mathcal{D}(\phi) C^{1/2}\right)}_{A(\phi)} u = C^{1/2} \mathcal{D}(\phi)^\dagger \mathcal{N}^{-1} d, \qquad X_{\rm WF} = C^{1/2} u.$$
Properties:
1. $A(\phi)$ is strictly symmetric positive definite with all eigenvalues $\ge 1$, even when $C_\ell^{BB} = 0$,
   $C_\ell^{BB} \ll N_P$, or $\mathcal{N}^{-1}_\ell = 0$ on cut multipoles.
2. When $C_\ell^{BB} \equiv 0$, $u_B \equiv 0$ identically, so `CurvedLensingOp` uses `mode="GRAD_ONLY"` for the spin-2
   transforms inside CG (saving ~15–20% per spin-2 SHT and half the $P$ memory), while $\mathcal{D}^\dagger \mathcal{N}^{-1} d$
   still pulls back BOTH $E$ and $B$ data into $u_E$.
3. **Isotropic diagonal preconditioner:**
   $$M = \left(I + C^{1/2} \mathcal{N}^{-1} C^{1/2}\right)^{-1}$$
   (a $3\times 3$ SPD matrix inversion per $\ell$, eigenvalues in $(0, 1]$). It is similar to
   $(C^{-1} + \mathcal{N}^{-1})^{-1}(C^{-1} + \mathcal{D}^\dagger \mathcal{N}^{-1}\mathcal{D})$ on $\mathrm{supp}(C)$,
   so it has the exact same preconditioned spectrum without ever inverting $C$ or $N$. At $\phi = 0$, $M A(0) = I$
   identically (**1 CG iteration**).
4. **Convergence and warm starts:** Prototype checks on isotropic skies show PCG reaches relative residual $10^{-6}$
   in **5–7 iterations** at $\ell_{\max} = 300$ (both $1$ and $6\,\mu\text{K-arcmin}$, both $C^{\rm unl}$ and $C^{\rm len}$),
   and ~10–20 iterations cold-start at $\ell_{\max} = 3000$. Warm-starting $u^{(i)}_0 = u^{(i-1)}$ across outer
   iterations cuts subsequent solves by ~2×. Default tolerance `cg_tol = 1e-6` (adaptive
   $\min(10^{-4}, 10^{-2}\|g_i\|/\|g_0\|)$ floored at `cg_tol` is optional, but keep `<= 1e-6` when using L-BFGS so
   curvature pairs $y_k = g_{k+1} - g_k$ are not corrupted by CG noise).
5. **Free data log-likelihood:** Once $X_{\rm WF}$ and $\bar X$ are computed, the quadratic data term is simply
   $$\frac{1}{2} d^\dagger \mathrm{Cov}(\phi)^{-1} d = \frac{1}{2}\langle d, \bar X \rangle,$$
   requiring zero extra transforms.

### 2.3 Exact Quadratic Gradient $g^{\rm QD}(\phi)$ in `qebias` Conventions

#### Curved sky
Given $\bar X = (\bar T, \bar E, \bar B)$ (to $\ell_{\max}^{\rm dat}$), $X_{\rm WF} = (T_{\rm WF}, E_{\rm WF}, B_{\rm WF})$
(to $\ell_{\max}^{\rm unl}$), and deflection $(\phi, \Omega)$ (to $L_{\max}$, $\Omega = 0$ unless curl is active):

1. On the gradient GL grid (`band_grad`): compute deflected angles and parallel-transport angle
   `ptg, gamma = get_deflected_angles(d1)` from `d1 = synthesis([a_L * phi, a_L * omega], spin=1)` (`GRAD_ONLY` if $\Omega = 0$).
2. Synthesize undeflected residual maps on the same grid:
   $$\bar T(\hat n) = \text{synth}_0(\bar T_{\ell m}), \qquad {}_{+2}\bar X(\hat n) = (\bar Q + i\bar U)(\hat n) = \text{synth}_2(\bar E_{\ell m}, \bar B_{\ell m}).$$
3. Compute deflected spin-weighted covariant derivatives of $X_{\rm WF}$ (at most 3 `synthesis_general` calls for TEB,
   using `GRAD_ONLY` on spin 1 and spin 3 if $B_{\rm WF} \equiv 0$):
   - Spin-0 ($T$): `dT = synthesis_general(T_wf, spin=1, mode="DERIV1", loc=ptg)` followed by
     `lensing_rotate(dT, gamma, spin=1)`. Since `DERIV1` computes $-\eth T$, set $\widetilde{\eth T_{\rm WF}} = -dT$.
   - Spin-2 ($E, B$): with $s_{\rm up}(\ell) = \sqrt{\max((\ell-2)(\ell+3), 0)}$ and
     $s_{\rm dn}(\ell) = -\sqrt{\max((\ell+2)(\ell-1), 0)}$:
     $$\widetilde{\eth\,{}_{+2}X_{\rm WF}} = \text{rot}_{+3}\!\left[\text{synth\_gen}_{s=3}\!\left(s_{\rm up} E_{\rm WF}, s_{\rm up} B_{\rm WF}\right)\right],$$
     $$\widetilde{\bar\eth\,{}_{+2}X_{\rm WF}} = \text{rot}_{+1}\!\left[\text{synth\_gen}_{s=1}\!\left(s_{\rm dn} E_{\rm WF}, s_{\rm dn} B_{\rm WF}\right)\right].$$
4. Form the spin-$+1$ product map (since $V_- = V_+^*$, $V_-$ is not computed separately):
   $$V_+(\hat n) = \bar T\,\widetilde{\eth T_{\rm WF}} + \frac{1}{2}\!\left[({}_{+2}\bar X)^*\,\widetilde{\eth\,{}_{+2}X_{\rm WF}} + ({}_{+2}\bar X)\,\left(\widetilde{\bar\eth\,{}_{+2}X_{\rm WF}}\right)^*\right].$$
5. **Exact $S^2$ geodesic Jacobi and spin-2 holonomy correction (default `exact_geodesic=True`):**
   The standard Carron & Lewis (2017) deflected-gradient expression $V_+$ omits the unit-sphere geodesic deviation
   $\frac{\sin\alpha}{\alpha} - 1 \approx -\alpha^2/6$ (transverse to $\boldsymbol{\alpha}$) and the spin-2 parallel-transport
   holonomy $\delta\gamma = \frac{1-\cos\alpha}{\alpha}\delta\alpha_\perp$ around the deflected geodesic triangle.
   While small at high $\ell$ ($O(10^{-7}\text{–}10^{-5})$), at low $\ell$ (including unit tests and curl) it produces
   $O(10^{-4}\text{–}10^{-2})$ discrepancy against finite differences of $\langle \bar X, \mathcal{D}(\phi) X_{\rm WF}\rangle$.
   Writing $v = -V_+$, $d = d_1[0] + i d_1[1]$, $\alpha = |d|$, $u = d/\alpha$, and $v_\parallel + i v_\perp = v u^*$:
   $$v_{\rm exact} = \left[v_\parallel + i\left(\frac{\sin\alpha}{\alpha} v_\perp - 2\,\frac{1-\cos\alpha}{\alpha}\,\mathrm{Im}\!\left(({}_{+2}\bar X)^*\,\widetilde{{}_{+2}X_{\rm WF}}\right)\right)\right] u, \qquad V_+^{\rm exact} = -v_{\rm exact}.$$
   When evaluated on the same grid (or reusing $\widetilde{{}_{+2}X_{\rm WF}}$ from the Wiener filter residual), this
   reduces finite-difference gradient errors from $6.6\times 10^{-4}$ ($\phi$) / $1.2\times 10^{-2}$ ($\Omega$) to
   $1.0\times 10^{-8}$ (round-off / FD step limited).
6. Project with a **single** real spin-1 `adjoint_synthesis` on `(Re(V_+)*wpix, Im(V_+)*wpix)` $\to (G_{LM}, C_{LM})$:
   $$g^{\rm QD}_{\phi, LM} = -a_L G_{LM}, \qquad g^{\rm QD}_{\Omega, LM} = -a_L C_{LM} \qquad (L \le L_{\max}).$$
   This matches `estimators.lensing(..., curl=False/True)` and `maps.qe_alm` with **exact sign $+1$ and factor $1$**
   (verified to $1.6\times 10^{-12}$ at $\phi = 0$).

#### Flat periodic box
On the gradient grid $(m_{\rm grad}, m_{\rm grad})$ with pixel spacing $\Delta x = \mathrm{box}/m_{\rm grad}$ and
$e(\mathbf{l}) = (l_x + i l_y)/|\mathbf{l}|$:
1. Deflected coordinates $\mathbf{x}' = \mathbf{x} + \boldsymbol{\alpha}(\mathbf{x})$ with
   $\alpha_x(\mathbf{l}) = i l_x \phi - i l_y \Omega$, $\alpha_y(\mathbf{l}) = i l_y \phi + i l_x \Omega$.
2. Undeflected $\bar T(\mathbf{x})$ and ${}_{+2}\bar X(\mathbf{x})$ via inverse 2D FFT ($\times \mathrm{box}^{-2}$) of
   $\bar T(\mathbf{l})$ and $(\bar E(\mathbf{l}) + i \bar B(\mathbf{l})) e^2$.
3. Deflected gradients $\widetilde{\partial_j T_{\rm WF}}(\mathbf{x})$ and $\widetilde{\partial_j\,{}_{+2}X_{\rm WF}}(\mathbf{x})$
   ($j \in \{x, y\}$) via `ducc0.nufft.u2nu(..., forward=False, periodicity=box, fft_order=True) / box**2` of
   $i l_j T_{\rm WF}(\mathbf{l})$ and $i l_j (E_{\rm WF} + i B_{\rm WF}) e^2$. (No parallel-transport phase or geodesic
   correction is needed in Euclidean space.)
4. Real 2-vector map $v_j(\mathbf{x}) = \bar T\,\widetilde{\partial_j T_{\rm WF}} + \mathrm{Re}\!\left[({}_{+2}\bar X)^*\,\widetilde{\partial_j\,{}_{+2}X_{\rm WF}}\right]$,
   forward 2D FFT ($\times \Delta x^2$) $\to (v_x(\mathbf{L}), v_y(\mathbf{L}))$:
   $$g^{\rm QD}_\phi(\mathbf{L}) = -i (L_x v_x + L_y v_y), \qquad g^{\rm QD}_\Omega(\mathbf{L}) = -i (-L_y v_x + L_x v_y).$$

### 2.4 Mean Field $g^{\rm MF}(\phi)$
Even on an unmasked isotropic full sky or periodic box, $g^{\rm MF}(\phi) = \nabla_\phi\left(\frac{1}{2}\ln\det\mathrm{Cov}(\phi)\right)$
is **zero at $\phi = 0$** but **nonzero and non-negligible at $\phi \ne 0$** (Carron & Lewis 2017 Sec. II.B;
Legrand & Carron 2022 Sec. II.B), driven by the lensing magnification of both the finite noise/beam $N_\ell$
("delensed-noise mean field") and the sharp multipole cutoffs $\ell_{\max}^{\rm dat}, \ell_{\max}^{\rm unl}$.

Expanding $\frac{1}{2}\ln\det\mathrm{Cov}(\phi)$ to second order in $\phi$ gives the exact isotropic linear mean-field
response:
$$g^{\rm MF}_{LM}(\phi) = \mathcal{R}_L^{\rm MF}\,\phi_{LM} + O(\phi^3), \qquad \mathcal{R}_L^{\rm MF} \equiv \left.\frac{\partial^2}{\partial\phi_{LM}^*\partial\phi_{LM}}\left(\frac{1}{2}\ln\det\mathrm{Cov}(\phi)\right)\right|_{\phi=0} = T_L^{(2)} - R_L^{\rm Fisher},$$
where:
- $R_L^{\rm Fisher} = \frac{1}{2}\mathrm{Tr}\!\left(\mathrm{Cov}_0^{-1}\frac{\partial\mathrm{Cov}}{\partial\phi_{LM}^*}\mathrm{Cov}_0^{-1}\frac{\partial\mathrm{Cov}}{\partial\phi_{LM}}\right)$
  is the exact Fisher curvature / unnormalized $N_0$ of the optimal estimator with filter $F = \mathrm{Cov}_0^{-1}$
  and weight $C_w = C$ (already computed by `FullSkyBiases.N0u` / `FlatSkyBiases.N0u`), and
- $T_L^{(2)} = \frac{1}{2}\mathrm{Tr}\!\left(\mathrm{Cov}_0^{-1}\frac{\partial^2\mathrm{Cov}}{\partial\phi_{LM}^*\partial\phi_{LM}}\right)$
  is the contraction of $\mathrm{Cov}_0^{-1}$ (active on $[\ell_{\min}, \ell_{\max}^{\rm dat}]$) against the
  first-order lensed-spectrum kernel $\frac{\partial C^{\rm len}}{\partial C_L^{\phi\phi}}$ (from unlensed modes on
  $[2, \ell_{\max}^{\rm unl}]$):
  - Flat sky ($\mathbf{L} = (L, 0)$, $\mathbf{l}_2 = \mathbf{l}_1 - \mathbf{L}$, $\Delta\varphi = \varphi_{l_1}-\varphi_{l_2}$,
    $U(\Delta\varphi) = \mathrm{diag}(1, e^{2i\Delta\varphi}, e^{-2i\Delta\varphi})$):
    $$T^{(2)}(L) = \int \frac{d^2\mathbf{l}_1}{(2\pi)^2}\,\mathrm{tr}\!\left[F_{\rm spin}^{\rm cov}(\mathbf{l}_1)\left((\mathbf{L}\cdot\mathbf{l}_2)^2 U(\Delta\varphi) C_{\rm spin}(\mathbf{l}_2) U(\Delta\varphi)^\dagger - (\mathbf{L}\cdot\mathbf{l}_1)^2 C_{\rm spin}(\mathbf{l}_1)\right)\right],$$
    with $F_{\rm spin}^{\rm cov} = U_I^\dagger F_{\rm TEB} U_I$ (so $\mathrm{tr}(F_{\rm spin}^{\rm cov} C_{\rm spin}) = \mathrm{tr}(F_{\rm TEB} C_{\rm TEB})$).
  - Full sky: exact 1D sum for the $\delta^2\mathcal{D}$ term plus a single 1D Wigner transform (`qebias.wigner`) for
    the $(\delta\mathcal{D}) C (\delta\mathcal{D})^\dagger$ term ($< 50$ ms at $\ell_{\max} = 3000$).
  - In the noiseless, infinite-$\ell_{\max}$ continuum limit, $T_L^{(2)} = R_L^{\rm Fisher}$ identically so
    $\mathcal{R}_L^{\rm MF} = 0$. For finite $N_\ell$ and finite $\ell_{\max}^{\rm dat}$, $\mathcal{R}_L^{\rm MF} < 0$.

**Quantitative impact of neglecting $g^{\rm MF}$ (prototype-verified at $\ell_{\max}^{\rm dat} = 3000$, $\ell_{\max}^{\rm unl} = 3500$, FWHM $1.4'$):**
Because $\langle g^{\rm QD}(\phi; d_{\rm true}) \rangle \approx R_L^{\rm Fisher}\phi_{\rm true} - (R_L^{\rm Fisher} - \mathcal{R}_L^{\rm MF})\phi$,
setting $g^{\rm MF} = 0$ adds $+|\mathcal{R}_L^{\rm MF}|$ to the effective denominator, biasing $\hat\phi$ **low** by
$$\frac{\hat\phi_{\rm no\,MF}}{\hat\phi_{\rm MAP}} \approx \frac{R_L^{\rm Fisher} + (C_L^{\phi\phi})^{-1}}{R_L^{\rm Fisher} + |\mathcal{R}_L^{\rm MF}| + (C_L^{\phi\phi})^{-1}}.$$
At $L = 30\text{–}300$, this is a **$-15\%$ to $-20\%$ amplitude bias ($-30\%$ to $-36\%$ power bias) for $T$** (at both
$1$ and $6\,\mu\text{K-arcmin}$, because $T$ is still signal-dominated at the sharp $\ell_{\max} = 3000$ cut!), and
**$-1\%$ to $-3\%$ for $EB$ at $1\,\mu\text{K-arcmin}$** (**$-3.5\%$ to $-5\%$ at $6\,\mu\text{K-arcmin}$**).
Therefore, neglecting $g^{\rm MF}$ must NOT be the default.

We support three explicit modes (`mf_mode`):
1. **`mf_mode="analytic"` (default on full sky / periodic box):** $g^{\rm MF}_{LM}(\phi) = \mathcal{R}_L^{\rm MF}\phi_{LM}$.
   Computed once in $< 0.1$ s; captures $>99.6\%$ of the exact isotropic $g^{\rm MF}(\phi)$ (verified to $2\times 10^{-5}$
   on an exact dense MAP solve); adds **zero** extra CG solves and **zero** MC noise; yields a smooth deterministic
   scalar surrogate objective
   $$\mathcal{J}(\phi) = \frac{1}{2}\langle d, \bar X(\phi)\rangle + \frac{1}{2}\langle \phi, (\mathcal{R}^{\rm MF} + C_{\phi\phi}^{-1})\phi\rangle$$
   whose exact gradient is $-g^{\rm tot}(\phi)$, enabling Armijo backtracking line search and clean L-BFGS curvature pairs.
2. **`mf_mode="mc"` (control-variate Monte Carlo):**
   $$\hat g^{\rm MF}_{\rm CV}(\phi) = \frac{1}{N_{\rm mf}} \sum_{k=1}^{N_{\rm mf}} \left[g^{\rm QD}(\phi; \mathcal{D}(\phi) X_k + n_k) - g^{\rm QD}(0; X_k + n_k)\right],$$
   with fixed seeds $(X_k, n_k)$ across iterations ($g^{\rm QD}(0; X_k + n_k)$ cached once before iterating). Because
   $g^{\rm MF}(0) = 0$ on isotropic skies, subtracting the $\phi = 0$ evaluation with the same seeds cancels the $O(1)$
   Gaussian scatter identically (measured **15×** variance reduction even on a tiny box, and larger at low $L$ / high
   $\ell$), vanishes identically at $\phi = 0$, and captures non-linear $O(\phi^3)$ mean-field terms. Cost: $N_{\rm mf}$
   extra Wiener filters per iteration (can optionally be refreshed only every $k$ outer iterations once $\hat\phi$
   stabilizes). Note: for P6 masked skies where $g^{\rm MF}(0) \ne 0$, the $\phi = 0$ subtraction is disabled.
3. **`mf_mode="none"` (diagnostic only):** Sets $g^{\rm MF} = 0$, useful for reproducing and quantifying the no-MF
   bias against the analytic prediction above.

### 2.5 Treatment of Residual Lensing in $C$ (`cov_mode`), First-Iteration QE Reduction, and Matching `IterativeLensing`

This is the core link between map-level MAP estimation and `qebias.IterativeLensing`. In `IterativeLensing`, step
$k = 0, \dots, n_{\rm iter}$ builds a `Reconstruction` (`it.steps[k]`) from the CMB spectra lensed by the residual
potential $C_L^{\phi\phi,\mathrm{res},(k)} = C_L^{\phi\phi}(1 - W_L^{(k)})$ (with $W_L^{(0)} = 0$ at step $0$), giving
normalized noise $N_{0,L}^{(k)} = \texttt{it.N0(step=k)}$ and next Wiener filter
$W_L^{(k+1)} = C_L^{\phi\phi} / (C_L^{\phi\phi} + N_{0,L}^{(k)}) = \texttt{it.Ws[k+1]}$.

Two covariance choices (`cov_mode`) are supported explicitly:

1. **`cov_mode="unl"` (strict Bayesian MAP — Carron & Lewis 2017; `delensalot` default):**
   - Uses fixed unlensed covariance $C = C^{\rm unl}$ (so $C_\ell^{BB} = 0$ for scalar CMB) at every iteration.
   - Minimizes a **single well-defined posterior objective** $\mathcal{J}(\phi)$, so standard L-BFGS (history
     $m = 5\text{–}8$) with Armijo line search converges cleanly and monotonically.
   - **Initialization (`init="qe"` default, vs `init="zero"`):**
     Starting directly at $\phi = 0$ with $C = C^{\rm unl}$ applies $1/N_P$ to fully lensed $B$-modes (ignoring
     $C_\ell^{BB,\mathrm{len}} \gg N_P$ at low noise), causing the first step to overshoot unless strongly damped.
     Defaulting to `init="qe"` sets $\hat\phi^{(1)} = W^{(1)} \hat\phi^{\rm QE}$ from `it.steps[0]` (as in
     Carron & Lewis 2017 / `delensalot`), then runs L-BFGS on the strict $C^{\rm unl}$ posterior. Setting
     `init="zero"` evaluates $g^{\rm QD}(0)$ with $C^{\rm unl}$, which reduces **identically** to `maps.qe_alm` for
     `Reconstruction(exp, fields, weights="unl")` with observed covariance $C^{\rm unl} + N$.
   - **Match to `IterativeLensing`:** Only the **converged fixed point** ($i \to \infty$) matches `it.N0(step=-1)`,
     `it.N1(step=-1)`, and `it.W`, up to the small (~1–3% at moderate noise, smaller at $\le 1\,\mu\text{K-arcmin}$)
     difference between using $C^{\rm unl}$ vs $C^{\rm res}$/$C^{\rm grad}$ in the filter and gradient leg
     (Legrand & Carron 2022 Sec. III). Intermediate iterates $i = 1, 2, \dots$ depend on the L-BFGS trajectory and do
     not map 1-to-1 onto `it.steps[i]`.

2. **`cov_mode="delens"` (iterative partially-delensed covariance — step-by-step match to `IterativeLensing`):**
   - At outer iteration $k = 0, 1, \dots, n_{\rm iter}$, sets $C = C^{\rm len,(k)}$ from `it.steps[k].spec`
     (`len_TT, len_EE, len_BB, len_TE`, including the residual lensing $B$-modes $C_\ell^{BB,\mathrm{res},(k)} > 0$),
     and uses `it.steps[k]`'s curvature $H_{k,L}^{-1} = (R_L^{(k)} + (C_L^{\phi\phi})^{-1})^{-1}$ (recomputing
     $\mathcal{R}_L^{\rm MF,(k)}$ for $C^{(k)}$ in $< 50$ ms).
   - **Exact step-0 reduction to `qebias` QE:** Starting from $\hat\phi^{(0)} = 0$:
     - $C^{(0)} = C^{\rm len}$ (fully lensed spectra); PCG solves in **1 iteration** to
       $X_{\rm WF} = C^{\rm len}(C^{\rm len} + N)^{-1} d$ and $\bar X = (C^{\rm len} + N)^{-1} d = F^{(0)} d$.
     - **Curved sky:** $g^{\rm QD}(0)$ equals `maps.qe_alm(rec_len, tlm, elm, blm)` **to $\sim 10\,\epsilon$**
       (tested: $1.6\times 10^{-12}$ at $\epsilon = 10^{-11}$), where `rec_len = Reconstruction(exp, fields, weights="len", spec=it.steps[0].spec)`
       (and $\ell_{\max}^{\rm unl} = \ell_{\max}^{\rm dat}$). Note the exact distinction: the MAP gradient leg uses
       $X_{\rm WF} = C^{(k)}\mathcal{D}^\dagger\bar X$, corresponding to `weights="len"` rather than `qebias`'s default
       `weights="grad"` (which differ by ~0.5–3% at step 0 and converge together as $C^{\phi\phi,\mathrm{res}} \to 0$).
     - **Flat sky:** $g^{\rm QD}(0)$ uses exact Euclidean derivatives $i\mathbf{l}$, whereas `flatsky.maps.qe_flat`
       interpolates the full-sky `Estimator` factors $\sqrt{(\ell\mp s)(\ell\pm s+1)}$ at $|\mathbf{l}| - \frac{1}{2}$,
       creating an exact, known $O(1/\ell^2)$ difference ($\sim 6\times 10^{-3}$ at $\ell_{\max} = 40$, $< 10^{-5}$ at
       $\ell \ge 500$). Unit tests check exact agreement against finite differences ($< 10^{-7}$) and against a
       flat-derivative `Estimator` (or `qe_flat` at high $\ell$).
     - The step-0 Newton update from $\hat\phi^{(0)} = 0$ with $H_{0,L}^{-1} = (R_L^{(0)} + (C_L^{\phi\phi})^{-1})^{-1}$
       gives identically:
       $$\hat\phi^{(1)} = \frac{1}{R_L^{(0)} + (C_L^{\phi\phi})^{-1}}\,g^{\rm QD}(0) = W_L^{(1)}\,\hat\phi^{\rm QE},$$
       where $W_L^{(1)} = C_L^{\phi\phi} / (C_L^{\phi\phi} + 1/R_L^{(0)})$ (equal to `it.Ws[1]` when `weights="len"`,
       `perp=False`, where $N_{0,L} = 1/R_L$).
   - **Exact step-index mapping to `IterativeLensing`:**
     - $\hat\phi^{(0)} = 0$ (no delensing; `it.Ws[0] = 0`).
     - Step $k$ ($k = 0, \dots, n_{\rm iter}$) uses $C^{(k)}$ from `it.steps[k]` (lensed by $C^{\phi\phi}(1 - W^{(k)})$)
       and updates $\hat\phi^{(k)} \to \hat\phi^{(k+1)}$ (1 quasi-Newton step, or 1–2 inner L-BFGS steps at fixed $C^{(k)}$
       with L-BFGS history reset whenever $C^{(k)}$ changes).
     - Therefore $\hat\phi^{(k+1)}$ corresponds to `it.steps[k]`: predicted Wiener filter `it.Ws[k+1]`, normalized noise
       `it.N0(step=k)`, and $N_1$ bias `it.N1(step=k)`. Delensing the sky with $\hat\phi^{(k+1)}$ leaves residual
       $B$-modes predicted by `it.steps[k+1].spec["len_BB"]`.

### 2.6 Normalization for Comparing $\hat\phi^{\rm MAP}$ Against `IterativeLensing`
Because $\hat\phi^{(k+1)}$ is a **Wiener-filtered** estimate ($\langle \hat\phi^{(k+1)}_{LM} \mid \phi_{\rm in} \rangle \approx \mathcal{W}_L \phi_{{\rm in},LM}$
with $\mathcal{W}_L \approx W_L^{(k+1)}$), distinguish clearly between:
- **Wiener-filtered MAP field $\hat\phi^{(k+1)}$ (`res.phi[k+1]`):**
  - Cross-spectrum with input: $C_L^{\hat\phi\phi_{\rm in}} \approx W_L C_L^{\phi\phi}$.
  - Error power against $\phi_{\rm in}$: $\langle |\hat\phi_{LM} - \phi_{{\rm in},LM}|^2 \rangle \approx C_L^{\phi\phi}(1 - W_L) + W_L^2 N_{1,L} = C_L^{\phi\phi,\mathrm{res}} + W_L^2 N_{1,L}$ (NOT $N_{0,L}$!).
- **Response-normalized field (`res.normalized(norm="kappa", step=k+1)`):**
  $$\hat\phi^{\rm norm}_{LM} \equiv \frac{\hat\phi^{(k+1)}_{LM}}{\mathcal{W}_L}, \qquad \hat\kappa^{\rm norm}_{LM} = \frac{L(L+1)}{2}\,\hat\phi^{\rm norm}_{LM}$$
  (defaulting $\mathcal{W}_L$ to `it.Ws[k+1]`, or accepting an empirical $\mathcal{W}_L^{\rm emp} = C_L^{\hat\phi\phi_{\rm in}}/C_L^{\phi\phi}$
  following Legrand & Carron 2022 Sec. II.C; zero where $\mathcal{W}_L = 0$):
  - Error power against $\phi_{\rm in}$: $\langle |\hat\phi^{\rm norm}_{LM} - \phi_{{\rm in},LM}|^2 \rangle \approx N_{0,L}^{(k)} + N_{1,L}^{(k)}$
    — **directly comparable to `it.N0(step=k) + it.N1(step=k)`**!
  - Auto-spectrum: $C_L^{\hat\phi^{\rm norm}\hat\phi^{\rm norm}} \approx C_L^{\phi\phi} + N_{0,L}^{(k)} + N_{1,L}^{(k)}$.
- **Scale-free cross-correlation coefficient (independent of normalization):**
  $$\rho_L \equiv \frac{C_L^{\hat\phi\phi_{\rm in}}}{\sqrt{C_L^{\hat\phi\hat\phi}\,C_L^{\phi\phi}}} \approx \sqrt{\frac{C_L^{\phi\phi}}{C_L^{\phi\phi} + N_{0,L}^{(k)} + N_{1,L}^{(k)}}}.$$

### 2.7 Optimizer, Curvature, and Stopping Rules
- **Initial inverse Hessian:** $H_{0,L}^{-1} = \left(R_L + (C_L^{\phi\phi})^{-1}\right)^{-1}$ (zero for $L < 2$ or $R_L = 0$).
  - For `cov_mode="unl"`: use converged $R_L = 1 / N_{0,L}^{\phi,(\mathrm{final})}$ from `it.N0(norm="phi", step=-1)` (as in
    Carron & Lewis 2017 / `delensalot`), refined by two-loop L-BFGS (history $m = 6$, Nocedal & Wright Alg. 7.4)
    using the exact real-field inner product $\langle \cdot, \cdot \rangle$.
  - Safeguards: skip the L-BFGS history append if curvature $s_k^T y_k \le 10^{-10}\|s_k\|\|y_k\|$ (can occur if CG
    tolerance is too loose or MC MF is noisy); with `mf_mode="analytic"`, enforce Armijo backtracking line search
    $\mathcal{J}(\phi + \alpha p) \le \mathcal{J}(\phi) + 10^{-4}\alpha\langle -g^{\rm tot}, p \rangle$ (usually
    accepts $\alpha = 1$ immediately).
  - For `cov_mode="delens"`: use `it.steps[k]`'s $R_L^{(k)}$ at outer step $k$, resetting L-BFGS history whenever
    $C^{(k)}$ changes.
- **Stopping criteria:** Stop early if relative gradient norm $\|g^{\rm tot}_i\|_{H_0^{-1}} / \|g^{\rm tot}_0\|_{H_0^{-1}} < \texttt{grad\_tol}$
  (default `1e-3`, measured in the $H_0^{-1}$-norm so all $L$ are weighted by statistical precision!) or relative step
  norm $\|\Delta\phi_i\|_{H_0} / \|\phi_i\|_{H_0} < \texttt{step\_tol}$ (default `1e-3`), up to `n_iter` iterations.

---

## 3. Lensing Operators: Design (`ducc0` vs `lenspyx`), Accuracy, and Tests

### 3.1 Architecture Decision: Pure `ducc0` Default, `lenspyx` as Test Oracle and Optional Backend
Prototype benchmarks against installed `lenspyx 2.0.52` and `ducc0 0.42.0` confirm that `lenspyx` itself wraps the
exact same four `ducc0` C++ primitives (`ducc0.misc.get_deflected_angles`, `ducc0.misc.lensing_rotate`,
`ducc0.sht.synthesis_general`, `ducc0.sht.adjoint_synthesis_general`): our pure-`ducc0` curved-sky forward and
adjoint operators match `lenspyx.remapping.deflection` (`gclm2lenmap` and `lensgclm`, spin 0 and 2, $\phi$ and curl)
to **`0.000e+00`** (bit-for-bit identical) and satisfy $\langle \mathcal{D} X, Y \rangle = \langle X, \mathcal{D}^\dagger Y \rangle$
to **`7e-15`**.

Therefore:
- **Default backend (`backend="ducc0"`): own pure-`ducc0` implementation** for both curved sky (`CurvedLensingOp`)
  and flat box (`FlatLensingOp`).
  - Zero new hard dependencies (`ducc0>=0.34` is already a core dependency in `pyproject.toml`; import
    `synthesis_general` / `adjoint_synthesis_general` from `ducc0.sht` with fallback to `ducc0.sht.experimental` for
    older `ducc0`).
  - Double precision (`float64`/`complex128`) throughout (avoiding `lenspyx`'s silent `single_prec=True` default for
    `epsilon > 1e-6`, which degrades CG residuals and adjoint identities below $10^{-5}$), no stdout chatter, direct
    control of `GRAD_ONLY`/`DERIV1` modes and exact $S^2$ geodesic+holonomy gradients.
- **Role of `lenspyx`:**
  1. **Independent test oracle** in `pytest` (`pytest.importorskip("lenspyx")`, forcing `single_prec=False`) verifying
     `CurvedLensingOp` forward/adjoint maps and alms and generating independent high-resolution lensed CMB skies for
     Phase P5 validation.
  2. **Optional backend (`backend="lenspyx"`):** thin ~35-line adapter conforming to the same `LensingOp` protocol
     (useful if users later want `lenspyx`'s HEALPix/ECP geometries).

### 3.2 Operator Protocol and Implementation Details
Both `CurvedLensingOp` and `FlatLensingOp` implement a minimal `LensingOp` interface (stateless per fixed deflection
object `DeflectionState`, holding cached `ptg, gamma` on curved sky or `coord` + optional `ducc0.nufft.plan` on flat
sky):

- `op.set_deflection(phi, omega=None) -> state`: synthesizes deflection field and computes deflected positions (and
  `gamma` on curved sky).
- `op.forward(state, X_unl, grad_only_P=False) -> X_len`: harmonic $\mathcal{D}(\phi) X_{\rm unl}$ (to $\ell_{\max}^{\rm dat}$).
  - Curved: `synthesis_general` + `lensing_rotate(+2)` $\to$ multiply by `wpix` $\to$ standard GL `adjoint_synthesis`.
  - Flat: `ducc0.nufft.u2nu(..., forward=False, periodicity=box, fft_order=True) / box**2` on $T(\mathbf{l})$ and
    $(E+iB)e^2$ $\to$ 2D FFT ($\times \Delta x^2$) $\to$ Hermitian E/B projection via $e^{-2}$.
- `op.adjoint(state, X_len, grad_only_P=False) -> X_unl`: exact harmonic adjoint $\mathcal{D}(\phi)^\dagger X_{\rm len}$
  (to $\ell_{\max}^{\rm unl}$).
  - Curved: standard GL `synthesis` $\to$ `lensing_rotate(-2)` $\to$ multiply by `wpix` $\to$ `adjoint_synthesis_general`.
  - Flat: inverse 2D FFT ($\times \mathrm{box}^{-2}$) on fine grid $\to$ `ducc0.nufft.nu2u(..., forward=True, periodicity=box, fft_order=True) * dx**2` $\to$ Hermitian E/B projection.
  - *Flat-sky optimization:* Benchmark `ducc0.nufft.plan` in P0 for reusing the NUFFT plan across all 10–20 CG steps at
    fixed `coord`.
- `op.grad_qd(state_grad, X_bar, X_wf, curl=False, exact_geodesic=True, P_def=None) -> g_phi` (or `(g_phi, g_omega)`):
  evaluates Section 2.3 on the anti-aliased gradient grid.

### 3.3 Accuracy Targets and Operator Tests
- Default accuracy: `epsilon = 1e-7` (double precision; `1e-5` acceptable for rapid exploration, `1e-10` in unit tests).
- **Mandatory P0 tests:**
  1. Identity at $\phi = 0$: $\|\mathcal{D}(0) X - X_{\le \ell_{\max}^{\rm dat}}\| / \|X\| < 10^{-13}$ and same for
     $\mathcal{D}(0)^\dagger$ (curved and flat).
  2. Exact adjoint identity: $|\langle \mathcal{D} X, Y \rangle - \langle X, \mathcal{D}^\dagger Y \rangle| / |\langle \mathcal{D} X, Y \rangle| < 10\,\epsilon$
     (achieves $< 10^{-14}$ at $\epsilon = 10^{-10}$) for `T`, `EB`, `TEB`, `GRAD_ONLY`, $\phi \ne 0$, $\Omega \ne 0$,
     and $\ell_{\max}^{\rm unl} > \ell_{\max}^{\rm dat}$.
  3. Curved `CurvedLensingOp` vs `lenspyx` (`single_prec=False`): relative error $< 10^{-11}$ for spin 0 and spin 2,
     forward and adjoint, $\phi$ and curl.
  4. Flat `FlatLensingOp` vs brute-force sum $\sum_{\mathbf{l}} X(\mathbf{l}) e^{i\mathbf{l}\cdot(\mathbf{x}+\boldsymbol{\alpha})}$
     on $n = 24$: relative error $< 10\,\epsilon$.
  5. Deflection and curl sign test against `FullSkyBiases.response(curl=False/True)` and `FlatSkyBiases.response(curl=False/True)`.
  6. Resolution/aliasing convergence of lensed $C_\ell^{BB}$ vs CAMB `len_BB` at $\ell_{\max} = 300\text{–}500$.

---

## 4. Module Layout and Public API

New subpackage `qebias/src/qebias/iterative/` (imported as `qb.iterative`):

| Module | Contents |
|---|---|
| `iterative/operators.py` | `alm_dot`, `flat_dot`, `CurvedLensingOp`, `FlatLensingOp`, optional `LenspyxLensingOp` |
| `iterative/wiener.py` | Whitened PCG `wiener_filter(op, state, data, C, N_inv, u0=None, tol=1e-6, maxiter=100)` |
| `iterative/meanfield.py` | Analytic isotropic `analytic_mean_field_response` ($\mathcal{R}_L^{\rm MF}$, curved & flat); `mc_mean_field` (control-variate MC) |
| `iterative/solver.py` | `MAPLensing`, `MAPResult`, two-loop L-BFGS + Armijo line search, `cov_mode="unl"\|"delens"` drivers |

```python
import qebias as qb

it = qb.IterativeLensing(exp, "EB", n_iter=6)            # analytic predictions and partially delensed spectra
mapest = qb.iterative.MAPLensing(
    it,
    sky="full",               # "full" (curved) or "flat" (with box=..., n=...)
    cov_mode="unl",           # "unl" (strict MAP) or "delens" (step-by-step match to IterativeLensing)
    mf_mode="analytic",       # "analytic" (default), "mc", or "none"
    lmax_unl=None,            # default: lmax_dat + 500 (capped by spec)
    epsilon=1e-7,
    backend="ducc0",          # or "lenspyx" (curved only)
)
res = mapest.run(
    tlm, elm, blm,
    n_iter=6,
    init="qe",                # "qe" (Wiener-filtered QE from it.steps[0]) or "zero"
    cg_tol=1e-6,
    mf_sims=0,                # used when mf_mode="mc"
    mf_seed=0,
    lbfgs_m=6,
)
# Outputs:
#   res.phi[i]                             # Wiener-filtered MAP phi at step i (i = 0..n_iter)
#   res.xwf, res.xbar                      # final Wiener-filtered unlensed CMB & ivf lensed residual
#   res.normalized("kappa", step=-1)       # phi / W_L converted to kappa: noise comparable to it.N0 + it.N1
#   res.b_template()                       # lensing B-mode template [D(phi) (0, E_wf, 0)]_B
#   res.info                               # per-iteration diagnostics (grad_norm, obj, step_len, cg_iters, wall_s)
```

---

## 5. Phased Implementation Plan

### Phase P0 — Lensing Operators and Inner Products (`iterative/operators.py`)
- Implement `alm_dot`, `flat_dot`, `CurvedLensingOp`, `FlatLensingOp`, and optional `LenspyxLensingOp`.
- Benchmark `ducc0.nufft.plan` vs stateless `u2nu`/`nu2u` for repeated CG calls on flat box.
- **Tests:** All 6 operator tests in Section 3.3 (fast pytest suite at $\ell_{\max} \le 64$, $< 5$ s).

### Phase P1 — Whitened PCG Wiener Filter (`iterative/wiener.py`)
- Implement `wiener_filter` in the whitened $u$-form with symmetric $C_\ell^{1/2}$, diagonal preconditioner
  $M = (I + C^{1/2}\mathcal{N}^{-1}C^{1/2})^{-1}$, `GRAD_ONLY` fast path when $C^{BB} \equiv 0$, warm-start input
  `u0`, and return of `(X_wf, X_bar, u, info)`.
- **Tests:**
  1. At $\phi = 0$: exact solution in **1 CG iteration** matching analytic $C(C+N)^{-1} d$ and $(C+N)^{-1} d$ to
     $< 10^{-13}$ for `T`, `EB` ($C^{BB} = 0$ and $C^{BB} > 0$), `TEB`, with multipole cuts $\ell_{\min}, \ell_{\max,T} \ne \ell_{\max,P}$.
  2. At $\phi \ne 0$: direct dense-matrix comparison on a small box ($n = 12$) and small sphere ($\ell_{\max} = 16$)
     matching exact `np.linalg.solve` to $< 10^{-10}$; verify warm start reduces CG iterations.

### Phase P2 — Quadratic Gradient $g^{\rm QD}$ (`iterative/operators.py`)
- Implement `grad_qd` for curved sky (with `exact_geodesic=True` Jacobi+holonomy correction and spin-1 `adjoint_synthesis`)
  and flat sky (with `ducc0.nufft`).
- **Tests:**
  1. At $\phi = 0$: curved `grad_qd` matches `maps.qe_alm` to $< 10\,\epsilon$ for `T`, `EB`, `TEB`, both `lens` and
     `curl`; flat `grad_qd` matches exact flat-derivative `Estimator` to $< 10\,\epsilon$ and `qe_flat` up to the
     known $O(1/\ell^2)$ factor.
  2. At finite $\phi, \Omega \ne 0$: directional finite-difference check of $\frac{1}{2}\langle d, \bar X(\phi)\rangle$
     against $-\langle g^{\rm QD}(\phi), \delta\phi\rangle$ agrees to $< 10^{-7}$ (both curved with `exact_geodesic=True`
     and flat, for `T`, `EB`, `TEB`, `lens` and `curl`).

### Phase P3 — Mean Field (`iterative/meanfield.py`)
*(Moved ahead of the outer solver because neglecting $g^{\rm MF}$ biases $T$ by 15–20% and $EB$ by 1–5%.)*
- Implement exact analytic isotropic $\mathcal{R}_L^{\rm MF} = T_L^{(2)} - R_L^{\rm Fisher}$ on both curved sky
  (`qebias.wigner` 1D transform) and flat sky (2D grid / Hankel), supporting `T`, `EB`, `TEB`, $C^{BB}=0$ and
  $C^{BB} > 0$, and arbitrary $\ell_{\max}^{\rm dat}, \ell_{\max}^{\rm unl}$.
- Implement `mc_mean_field` with $\phi = 0$ control variate and fixed seeds across iterations.
- **Tests:**
  1. Exact dense-matrix `slogdet` verification of $\mathcal{R}_L^{\rm MF}$ on a small flat box ($n = 12$) and low-$\ell$
     sphere ($\ell_{\max} = 12$) to $< 10^{-6}$.
  2. Verify curved-sky $\mathcal{R}_L^{\rm MF}$ agrees with flat-sky $\mathcal{R}_L^{\rm MF}$ at high $L$ to $< 1\%$.
  3. Verify `mc_mean_field` vanishes identically at $\phi = 0$, is unbiased vs dense `slogdet`, and achieves $>10\times$
     variance reduction over naive MC.
  4. Toy exact 1D/dense MAP solve verifying that `mf_mode="analytic"` matches exact `slogdet` MAP to $< 10^{-4}$ while
     `mf_mode="none"` reproduces the predicted low bias $(R_F + C_{\phi\phi}^{-1})/(R_F + |\mathcal{R}^{\rm MF}| + C_{\phi\phi}^{-1})$.

### Phase P4 — Outer Optimizer and High-Level API (`iterative/solver.py`)
- Implement two-loop L-BFGS with $H_{0,L}^{-1}$ diagonal preconditioning, Armijo backtracking line search (for
  `mf_mode="analytic"`), curvature safeguards, and both `cov_mode="unl"` and `cov_mode="delens"`.
- Implement `MAPLensing`, `MAPResult` (`normalized`, `b_template`, `info`).
- **Tests:**
  1. First iteration with `cov_mode="delens"`, `init="zero"`, `weights="len"` reproduces $W_L^{(1)} \hat\phi^{\rm QE}$
     from `maps.qe_alm` to $< 10^{-6}$ (CG tol).
  2. Monotone decrease of $\mathcal{J}(\phi)$ and $\|g^{\rm tot}\|_{H_0^{-1}}$ on a simulated lensed sky at
     $\ell_{\max} = 200$ (`T`, `EB`, `TEB`, curved and flat).
  3. Reproducibility with `mf_mode="mc"` (deterministic given `mf_seed`), and sensitivity check to `cg_tol` ($10^{-5}$ vs $10^{-7}$).

### Phase P5 — Simulation Validation Against `IterativeLensing`, Docs, and Examples
- Run ensembles of lensed CMB simulations ($\ell_{\max} = 500\text{–}1000$, lensed at higher $\ell_{\max}^{\rm sim}$
  with `lenspyx` on curved sky and fine `FlatLensingOp` on flat box, $\Delta_T = 1\,\mu\text{K-arcmin}$ so iterative
  improvement over QE is large — $> 2\times$ in $EB$ $N_0$!):
  1. Compare response-normalized error power $\langle |\hat\kappa^{\rm norm} - \kappa_{\rm in}|^2 \rangle$ and
     cross-correlation $\rho_L$ per step (`cov_mode="delens"`) and at convergence (`cov_mode="unl"`) against
     `it.N0(step=k) + it.N1(step=k)` and `it.Ws`.
  2. Measure empirical response $\mathcal{W}_L^{\rm emp} = C_L^{\hat\phi\phi_{\rm in}} / C_L^{\phi\phi}$ vs `it.Ws`
     (checking the expected ~1–3% difference between `cov_mode="unl"` and `cov_mode="delens"` and verifying
     `mf_mode="analytic"` vs `mf_mode="mc"` agreement).
  3. Residual lensing $B$-mode check against `it.spec["len_BB"]`: test on the **true unlensed $E$ delensed by $\hat\phi$**
     (avoiding the internal-delensing bias of Teng et al. 2011 / Carron, Lewis & Challinor 2017 when subtracting
     $[\mathcal{D}(\hat\phi) E_{\rm WF}]_B$ from the same $B$-modes used to reconstruct $\hat\phi$), and document that
     internal-delensing bias explicitly.
  4. Flat-sky vs curved-sky consistency of iterative $N_0$ and $\rho_L$ at high $L \gtrsim 100$.
- Add README section and an example notebook cell (`examples/biases.ipynb` or `examples/iterative_map.ipynb`).

### Phase P6 — Extensions (Implemented)
All three Phase P6 extensions are now implemented and verified:
1. **Masks and anisotropic pixel noise:** Implemented in `noise.py`, `wiener.py`, `meanfield.py`, `solver.py`;
   see `iterative_map_p6_masks.md`.
2. **Joint gradient + curl $(\phi, \Omega)$ MAP optimization:** Implemented in `meanfield.py` (`curl=True` analytic
   curved/flat mean-field responses and zero-extra-SHT MC curl mean field) and `solver.py` (`MAPLensing(curl=True,
   cloo=...)`, `res.omega`, `res.normalized(..., field="curl")`, and zero-extra-WF `res.delensed_curl()` null test);
   see `iterative_map_p7_debias.md`.
3. **Realization-dependent MAP power spectrum debiasing & adaptive CG tolerance:** Implemented in `debias.py`,
   and `solver.py` (`map_response`, `map_wiener`, `rdn0` with decoupled/MC/fixed-phi/semi-analytic modes,
   `mc_n1`, `empirical_response`, split-half `mf_noise_bias`, `debiased_spectrum`, and Eisenstat–Walker adaptive CG
   tolerance `cg_tol_adapt=True`); see `iterative_map_p7_debias.md`.

---

## 6. Cost Estimates (Grounded in Measured Benchmarks)

Measured single-thread timings on this machine (`ducc0 0.42.0`, `epsilon = 1e-6`, GL grid `lmax_geom = 350`,
247k pixels, `lmax_dat = 300`, `lmax_unl = 350`):
- `get_deflected_angles` (+ spin-1 SHT): `25 ms`
- `synthesis_general` / `adjoint_synthesis_general` ($s = 0$): `19 ms` each
- `synthesis_general` ($s = 2$): `31 ms` (`STANDARD`), `27 ms` (`GRAD_ONLY`); `adjoint_synthesis_general`: `35 ms`
- Standard GL SHT ($s = 2$): `7.8 ms` (~4× faster than `synthesis_general`)

Projected wall times (with `mf_mode="analytic"`, warm-started PCG taking ~10–15 steps initially and ~5–8 steps on
later outer iterations — far fewer than the 30–100 CG steps needed for masked data!):

| Sky & resolution | Fields | 1 CG step ($\mathcal{D} + \mathcal{D}^\dagger$) | 1 Wiener filter (~10 CG) | 8 MAP iterations | Peak memory (rough) |
|---|---|---|---|---|---|
| Curved, $\ell_{\max} = 300$ (1 thr) | EB (`GRAD_ONLY`) | ~74 ms | ~0.75 s | ~6 s | < 50 MB |
| Curved, $\ell_{\max} = 1000$ (4 thr) | EB / TEB | ~0.35 / 0.55 s | ~3.5 / 5.5 s | ~25 / 40 s | ~0.3 GB |
| Curved, $\ell_{\max} = 3000$ (4 thr) | EB / TEB | ~9 / 14 s | ~1.5 / 2.3 min | ~10 / 16 min | ~2–3 GB (grad grid) |
| Flat, $\ell_{\max} = 300$, $n = 96$ (1 thr) | EB | ~20 ms | ~0.15 s | ~1.5 s | < 30 MB |
| Flat, $\ell_{\max} = 3000$, $n = 1024$ (4 thr) | EB / TEB | ~0.4 / 0.6 s | ~4 / 6 s | ~30 / 45 s | ~0.5 GB |

With `mf_mode="mc"` ($N_{\rm mf}$ simulations per iteration), multiply runtime by $(1 + N_{\rm mf})$ unless MC mean
fields are refreshed lazily (e.g., every 2–3 outer iterations) or parallelized across realizations.

---

## 7. Ranked Risks and Mitigations

| Rank | Risk | Impact / Likelihood | Mitigation |
|---|---|---|---|
| **1** | **Mean-field omission or cutoff mismatch:** neglecting $g^{\rm MF}$ biases $T$ low by 15–20% (30–36% in power) and $EB$ by 1–5% at $\ell_{\max}=3000$; $\mathcal{R}_L^{\rm MF}$ is sensitive to the exact $\ell_{\max}^{\rm dat}, \ell_{\max}^{\rm unl}$ cuts. | High / High | Default to exact analytic isotropic $\mathcal{R}_L^{\rm MF}$ built in P3 directly from the active $\ell$ masks of $C$ and $\mathcal{N}^{-1}$; test against dense `slogdet` and control-variate MC. |
| **2** | **`cov_mode`, weight, step-index, or normalization mismatch vs `IterativeLensing`:** confusing $C^{\rm unl}$ vs $C^{\rm len,(k)}$, `weights="len"` vs `"grad"`, step index $k$ vs $k+1$, $\hat\phi^{\rm MAP}$ vs $\hat\phi^{\rm MAP}/W_L$, or internal-delensing $B$-mode bias. | High / High | Explicit `cov_mode="unl"\|"delens"`, documented step-index mapping (Sec. 2.5), explicit `res.normalized()` dividing by $W_L$ (Sec. 2.6), and unlensed-$E$ delensing test in P5. |
| **3** | **Singular $C^{\rm unl}$ ($C^{BB} = 0$) and packed-alm inner product bug:** inverting $C$ crashes on scalar $B$-modes; naive `np.vdot` on packed alms halves $m=0$ weights, degrading CG and L-BFGS. | High / Medium | Whitened $u$-form $I + C^{1/2}\mathcal{D}^\dagger\mathcal{N}^{-1}\mathcal{D}C^{1/2}$ with `GRAD_ONLY` fast path; centralized `alm_dot`/`flat_dot` verified by adjoint tests. |
| **4** | **Bandlimit and quadrature aliasing ($\ell_{\max}^{\rm unl}, \ell_{\max}^{\rm geom}, m_{\rm grad}$):** setting $\ell_{\max}^{\rm unl} = \ell_{\max}^{\rm dat}$ truncates lensed power near $\ell_{\max}^{\rm dat}$; under-resolved grids alias $V_+$ products. | Medium / Medium | Default $\ell_{\max}^{\rm unl} = \ell_{\max}^{\rm dat} + 500$; evaluate $g^{\rm QD}$ once per outer step on a dedicated anti-aliased grid (`band_grad`); run resolution convergence tests in P0/P5. |
| **5** | **Curved-sky geodesic/holonomy error and L-BFGS curvature breakdown:** standard deflected-gradient has $O(10^{-4}\text{–}10^{-2})$ FD error at low $\ell$/curl; loose CG or noisy MC MF can break $s_k^T y_k > 0$. | Medium / Medium | Include 8-line exact $S^2$ Jacobi+holonomy correction (zero extra SHTs); keep `cg_tol <= 1e-6`; skip L-BFGS update if $s_k^T y_k \le 10^{-10}\|s_k\|\|y_k\|$ and reset history on $C^{(k)}$ change. |
| **6** | **Flat-sky `qe_flat` $O(1/\ell^2)$ derivative mismatch in unit tests:** `qe_flat` interpolates full-sky $\sqrt{(\ell\mp s)(\ell\pm s+1)}$ at $|\mathbf{l}| - \frac{1}{2}$ vs exact Euclidean $i\mathbf{l}$ ($\sim 6\times 10^{-3}$ at $\ell_{\max} = 40$). | Low–Med / High | Test flat `grad_qd` against finite differences ($< 10^{-7}$) and a flat-derivative `Estimator`, documenting the $O(1/\ell^2)$ relation to `qe_flat`. |
| **7** | **Peak memory on the anti-aliased gradient grid at $\ell_{\max} = 3000$:** `band_grad = 12500` has ~78M GL pixels (~1.2 GB per complex128 map). | Medium / Medium | Free temporary gradient maps immediately; check in P2 whether `lmax_geom_grad` can use `float64` real maps in-place or slightly tighter `band_grad` (since lensed power above $\ell_{\max}^{\rm dat}$ is filtered out of $\bar X$) with $< 10^{-6}$ aliasing. |
| **8** | **Upstream `ducc0` / `lenspyx` API differences:** `synthesis_general` moved from `ducc0.sht.experimental` to `ducc0.sht`; `lenspyx` defaults to `single_prec=True` for `epsilon > 1e-6`. | Low / Low | Import `ducc0.sht` with `experimental` fallback; always pass `single_prec=False` to `lenspyx` test oracle and optional backend. |
