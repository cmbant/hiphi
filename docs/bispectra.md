# Bispectra of reconstructions

`k = rec.bispectrum()` has the flat-sky terms of the bispectrum of three reconstructions (`FlatKernels`), for any
estimators: `rec.bispectrum(y, z)` for three different ones, at the multipoles L1, L2, L3 respectively. They have to be of
the same data map (not with different maps for the two legs), and not of a `Profile` field, for which there is no `rec.N2_M` either.

## All terms

```python
k = rec.bispectrum()
B = hiphi.LensBispectrum()                           # or your own function B(L1, L2, L3)
t = k.terms(500, 500, 500, rec.clpp, bispectrum=B)   # three reconstructions
```

`tracers=[C^{kappa a}]` replaces the last reconstruction by a tracer, and `[C^{kappa a}, C^{kappa b}]` the last two. The
result is a dictionary:

| key | term |
|---|---|
| `signal` | the bispectrum of the lenses |
| `M` | second-order means of the reconstructions |
| `P1` | response of the noise to a lens |
| `T0`, `T1` | Gaussian bispectrum of the noise, and its part of first order in C^phiphi |
| `P2`, `P32` | pairs with both covariances induced by lenses: Gaussian lenses, and the bispectrum of the lenses |
| `T2`, `T32` | rings of three lens-induced covariances: the same two |
| `raw`, `rd` | the sums before and after realization-dependent subtraction |

`hiphi.maps.rd_bispectrum(qe, bispectrum, data, sims, tracer=None)` is that subtraction, for any function `qe(X, Y)` of two
skies and any trilinear (binned) bispectrum estimate, on the flat or the full sky.

The rings are six-dimensional integrals: `k.rings(L1, L2, L3, rec.clpp, B)` returns them with their errors from adaptive
quasi-Monte Carlo integration, to about 1% in a second (`n`, or `n_rings` of `terms`, for more points). They evaluate
the bispectrum of the lenses at about 10^5 to 10^6 triangles, so they interpolate a `LensBispectrum` from a table, which
is made at the first call (about 2 s) and kept. Tabulate a slow function of your own with `hiphi.TabulatedBispectrum(B,
2 * rec.lmax)`. `n_rings=0` leaves the rings out, and `T2_err` and
`T32_err` are their errors in `terms`.

## Kernels

All take `norm="kappa"` (default), `"phi"` or `"deflection"`; non-lensing fields are not rescaled. Methods that take a
bispectrum `B` also take `bnorm="kappa"` for the normalization of its lensing legs (tracer legs are as given).

| method | kernel |
|---|---|
| `k.R(L1, L2, L3, kinds=("lens", "lens"))` | second-order mean response, `N^(2)_{x a b} = R C^{a' a}_{L2} C^{b' b}_{L3}`; `L2`, `L3` may be arrays |
| `k.S(L1, L2, L3, field="lens")` | first-order response of the noise power, `N^(1)_{x y a} = S C^{field, a}_{L3}` |
| `k.T0(L1, L2, L3)` | Gaussian bispectrum |
| `k.pair_kernels(L1, L2, L3, rec.clpp)` | `(qv, wq, K, Q)`: `N^(2)_P = Q C^{kappa a}_{L3}` and `N^(3/2)_P = int_q K(q) B^{phi phi a}(q, -v3 - q, L3)` |
| `k.T1(L1, L2, L3, rec.clpp)` | `T1`: the ring with one isotropic and two lens-induced covariances (`T2` is from `k.rings`) |
| `k.N2_M(Ls, rec.clpp)` | the second-order mean-squared bias of the power spectrum (as `rec.N2_M`) |
| `k.N32_M(Ls, B)` | mean term of the `N^(3/2)` power bias of a lens bispectrum `B` |
| `k.N32_cross(Ls, B)` | `N^(3/2)` bias of the cross-spectrum with an external field (as `rec.N32_cross`) |

- `R` needs the response spectra and `gradgrad` to `lmax + max(L2, L3)` (`spec_lmax` of `Reconstruction`), and the loops
  need `clpp` to their largest lens mode `qmax`.
- `k.vectors(L1, L2, L3)` returns the wavevectors, with `v1` along x and `v2` in the upper half-plane. For parity-odd
  combinations (e.g. one or three curl or rotation legs) an odd permutation of the sides flips the sign. For the sign of
  the curl potential see the next section.
- The default polar grids are accurate to about 1% (`nr`, `nphi` to refine), and less as a multipole approaches 2 lmax;
  `grid="cart", dl=...` converges as `dl^2`.
- `pair_loops`, `T2loop` and `N2_Mu` are the unnormalized versions for wavevectors: divide by the responses and apply
  `hiphi.field_norm` for each leg.

## Bispectrum of the field rotation

Post-Born lensing also rotates the image, so that a curl reconstruction has a bispectrum with two lensing
reconstructions (Pratten & Lewis 2016; Robertson & Lewis 2023):

```python
B = hiphi.LensBispectrum()
b = B.curl(L1, L2, L3)                            # <omega kappa kappa>, the rotation at L1
```

It is not part of `B(L1, L2, L3)`. The `signal` of `k.terms(..., bispectrum=B)` is the bispectrum of the convergence, which
does not contribute for a curl estimator. With one curl and two lensing estimators (`norm="kappa"`) add `B.curl(L1, L2,
L3)` to `signal`, `raw` and `rd` if the curl is the first, `B.curl(L2, L3, L1)` if it is the second and `B.curl(L3, L1, L2)` if
it is the third. The biases from the rotation bispectrum, like `P32` for the convergence, are not included, and `B.curl`
cannot be passed as `bispectrum`, because it is not symmetric.

**Sign.** Omega is the curl potential and omega the rotation. The deflection is `alpha = grad phi + (-d_y Omega, d_x
Omega)` everywhere in this package, on the flat and the full sky. The rotation is related to Omega as kappa is to phi,
and is what a curl estimator with `norm="kappa"` measures:

    omega = -(1/2) lap Omega = L(L+1)/2 Omega = -(d_x alpha_y - d_y alpha_x)/2.

Other work uses both signs:

- The same as here: Hirata & Seljak (2003) on the flat sky, also for omega; Namikawa et al. (2012); and healpy and
  lenspyx, where `sqrt(L(L+1)) (phi_LM, Omega_LM)` are the gradient and curl coefficients of the deflection as a spin-1
  field, so that curl maps and simulations can be exchanged with them. On the sphere x and y are the directions of theta
  and phi, and `alpha_theta + i alpha_phi = -eth(phi + i Omega)`.
- The opposite: Cooray et al. (2005), Pratten & Lewis (2016), Robertson & Lewis (2023) and symlens, with `alpha_a = d_a
  phi + eps_ab d_b Omega`, i.e. `(d_y Omega, -d_x Omega)`. The relation of omega to Omega is the same, so both are minus
  those here, and so are quantities with an odd number of them, such as this bispectrum. The rotation spectrum is the same.

For flat maps of the sky, x to the east and y to the north has the orientation of (theta, phi). If x increases to the west
the map is a mirror image, which changes the sign of Omega and omega.

**Orientation.** The bispectrum has odd parity, so its sign depends on the orientation of the triangle. It is given for
wavevectors `l1 + l2 + l3 = 0` with `l2 x l3 = l2_x l3_y - l2_y l3_x > 0`, as those of `k.vectors(L1, L2, L3)`. It
changes sign for the mirror image or if L2 and L3 are exchanged, and is zero for L2 = L3.

**Formula.** In the Limber approximation, with W the lensing kernel of the convergence, and to leading order in 1/L,

    b = 2 (l2.l3) |l2 x l3| / (l2^2 l3^2) [M(L2, L3) - M(L3, L2)],
    M(L, L') = int dchi W(chi)^2 / chi^2 P((L+1/2)/chi) C^kappakappa_L'(chi, chi*),

which is minus Eq. (4.11) of Robertson & Lewis in its corrected form (arXiv v4; the equation in JCAP and in earlier arXiv
versions has the wrong sign for their definition of omega). As for the convergence, the products are those of the full sky:
`l^2 = L(L+1)`, `l2.l3 = [L1(L1+1) - L2(L2+1) - L3(L3+1)]/2` and `|l2 x l3|^2 = l2^2 l3^2 - (l2.l3)^2`.

**Full sky.** The bispectrum of the harmonic coefficients, with 3j symbols (a b c; m m' m''), is

    <omega_{L1 m1} kappa_{L2 m2} kappa_{L3 m3}> = B (L2 L3 L1; m2 m3 m1),
    B = i sqrt((2L1+1)(2L2+1)(2L3+1)/4pi) (L2 L3 L1; 1 -1 0) sqrt(l2^2 l3^2) b / |l2 x l3|

for odd `L1 + L2 + L3`, and zero otherwise (x is the direction of theta and y of phi). `|l2 x l3|` is as above, with
L(L+1), so that it cancels the same factor of b.

**Definitions on large scales.** `B.curl` and `camb.postborn.get_field_rotation_power` (the spectrum C^omegaomega; full
sky from CAMB 2.1) have the same argument `definition`:

- `"curl"` (default) is half the curl of the deflection angle, which is what an estimator measures. It includes the
  deflection by the radial gradient of the potential once a ray is no longer radial: `(l2.l3) M(L, L')` in the formula
  becomes `(l2.l3) M(L, L') - R(L, L')`, where in a flat universe, with gamma = 3 Omega_m H0^2 (1+z)/2,

      R(L, L') = int dchi W(chi) gamma(chi)/chi^2 P((L+1/2)/chi) int_0^chi dchi' W(chi') gamma(chi') P((L'+1/2)/chi').

- `"magnification"` is the rotation in the magnification matrix, with `l2.l3 + 1` in place of `l2.l3`.

They differ by 20% for the sides (2, 2, 3), 4% for (2, 5, 6), 0.5% for (10, 20, 21) and 0.01% for (100, 150, 200); the
Limber approximation is also poor for the first two. The post-Born part of the convergence does not include the radial
gradient, nor other terms of relative order 1/L^2, which partly depend on the gauge.
