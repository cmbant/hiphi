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
  combinations (e.g. one or three curl or rotation legs) an odd permutation of the sides flips the sign. The curl
  potential is minus that of Robertson & Lewis (2023).
- The default polar grids are accurate to about 1% (`nr`, `nphi` to refine), and less as a multipole approaches 2 lmax;
  `grid="cart", dl=...` converges as `dl^2`.
- `pair_loops`, `T2loop` and `N2_Mu` are the unnormalized versions for wavevectors: divide by the responses and apply
  `hiphi.field_norm` for each leg.
