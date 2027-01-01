# References and related codes

Please cite the papers behind the parts you use, as well as `hiphi`.

## Quadratic estimators and their biases

- W. Hu & T. Okamoto, ApJ 574, 566 (2002), [astro-ph/0111606](https://arxiv.org/abs/astro-ph/0111606), and T. Okamoto &
  W. Hu, PRD 67, 083002 (2003), [astro-ph/0301031](https://arxiv.org/abs/astro-ph/0301031): the estimators for pairs of
  fields, on the flat and full sky.
- A. S. Maniyar et al., PRD 103, 083524 (2021), [2101.12193](https://arxiv.org/abs/2101.12193): the global
  minimum-variance (GMV) estimator.
- A. Lewis, A. Challinor & D. Hanson, JCAP 03 (2011) 018, [1101.2234](https://arxiv.org/abs/1101.2234): the
  non-perturbative response with the lensed gradient spectra.
- M. Kesden, A. Cooray & M. Kamionkowski, PRD 67, 123507 (2003),
  [astro-ph/0302536](https://arxiv.org/abs/astro-ph/0302536): N1; D. Hanson et al., PRD 83, 043005 (2011),
  [1008.4403](https://arxiv.org/abs/1008.4403): N2.
- V. Boehm, M. Schmittfull & B. D. Sherwin, PRD 94, 043519 (2016), [1605.01392](https://arxiv.org/abs/1605.01392), D.
  Beck, G. Fabbian & J. Errard, PRD 98, 043512 (2018), [1806.01216](https://arxiv.org/abs/1806.01216), and G. Fabbian,
  A. Lewis & D. Beck, JCAP 10 (2019) 057, [1906.08760](https://arxiv.org/abs/1906.08760): N^(3/2), with post-Born
  lensing and for cross-correlations.
- G. Pratten & A. Lewis, JCAP 08 (2016) 047, [1605.05662](https://arxiv.org/abs/1605.05662): the post-Born bispectrum of
  `LensBispectrum`; R. Scoccimarro & H. M. P. Couchman, MNRAS 325, 1312 (2001),
  [astro-ph/0009427](https://arxiv.org/abs/astro-ph/0009427) (`fit="SC"`), and H. Gil-Marin et al., JCAP 02 (2012) 047,
  [1111.4477](https://arxiv.org/abs/1111.4477) (`fit="GM"`): its fits to the matter bispectrum.
- T. Namikawa, D. Hanson & R. Takahashi, MNRAS 431, 609 (2013), [1209.0091](https://arxiv.org/abs/1209.0091): bias
  hardening; N. Sailer, E. Schaan & S. Ferraro, PRD 102, 063517 (2020), [2007.04325](https://arxiv.org/abs/2007.04325):
  sources with a profile.
- J. Carron & A. Lewis, JCAP 07 (2024) 067, [2404.16797](https://arxiv.org/abs/2404.16797): the exact full-sky shear and
  dilation estimators, from the orthogonal angular moments of spherical bispectra (`weights="shear"` and `"dilation"`).
- E. Schaan & S. Ferraro, PRL 122, 181301 (2019), [1804.06403](https://arxiv.org/abs/1804.06403): shear and dilation
  estimators on the flat sky; F. J. Qu, A. Challinor & B. D. Sherwin, PRD 108, 063518 (2023),
  [2208.14988](https://arxiv.org/abs/2208.14988): the shear estimator on the full sky. `weights="squeezed-shear"` and
  `"squeezed-dilation"` use the simpler weights of these papers, from the limit of lens multipoles much smaller than
  those of the CMB (for the dilation on the full sky by analogy with the shear).
- C. Dvorkin & K. M. Smith, PRD 79, 043003 (2009), [0812.1566](https://arxiv.org/abs/0812.1566): patchy screening
  (`"tau"`) and the realization-dependent N0; M. Kamionkowski, PRL 102, 111302 (2009),
  [0810.1286](https://arxiv.org/abs/0810.1286): polarization rotation (`"rot"`).
- M. Mirmelstein, J. Carron & A. Lewis, PRD 100, 123509 (2019), [1909.02653](https://arxiv.org/abs/1909.02653): optimal
  filtering for uneven depth, the kappa-filter, and the normalization, N0 and variance as averages over patches
  (`PatchReconstruction`, `QuadraticLensing`); J. Carron, M. Mirmelstein & A. Lewis, JCAP 09 (2022) 039,
  [2206.07773](https://arxiv.org/abs/2206.07773): their use for the Planck PR4 lensing, with the N1 and the linear corrections of
  the likelihood averaged in the same way, and the covariance from simulations with a noisy RDN0 of few simulations each.
- K. T. Story et al., ApJ 810, 50 (2015), [1412.4760](https://arxiv.org/abs/1412.4760): N1 from pairs of simulations
  with the same lenses.
- M. S. Madhavacheril et al., JCAP 05 (2021) 028, [2011.02475](https://arxiv.org/abs/2011.02475): power spectra without
  noise bias from data splits.
- A. Kalaja et al., JCAP 04 (2023) 041, [2210.16203](https://arxiv.org/abs/2210.16203): biases of the bispectrum of
  reconstructions; T. Namikawa, PRD 95, 103514 (2017), [1703.00169](https://arxiv.org/abs/1703.00169): its
  realization-dependent subtraction (`maps.rd_bispectrum`).
- A. Cooray, M. Kamionkowski & R. R. Caldwell, PRD 71, 123527 (2005),
  [astro-ph/0503002](https://arxiv.org/abs/astro-ph/0503002), and M. Robertson & A. Lewis, JCAP 08 (2023) 048,
  [2303.13313](https://arxiv.org/abs/2303.13313) (use v4, which corrects signs of the published version): the curl, and its post-Born bispectra (`LensBispectrum.curl`), both
  of the opposite sign; T. Namikawa, D. Yamauchi & A. Taruya, JCAP 01 (2012) 007,
  [1110.1718](https://arxiv.org/abs/1110.1718): the curl on the full sky, of the sign used here.

## Iterative (MAP) reconstruction and delensing

- C. M. Hirata & U. Seljak, PRD 68, 083002 (2003), [astro-ph/0306354](https://arxiv.org/abs/astro-ph/0306354), and J.
  Carron & A. Lewis, PRD 96, 063510 (2017), [1704.08230](https://arxiv.org/abs/1704.08230): the likelihood, its gradient
  and mean field, and the maximization that `hiphi.iterative` follows.
- L. Legrand & J. Carron, PRD 105, 123519 (2022), [2112.05764](https://arxiv.org/abs/2112.05764), and PRD 108, 103516
  (2023), [2304.02584](https://arxiv.org/abs/2304.02584): the power spectrum of the MAP estimate, its N0 and N1, and its
  debiasing.
- L. Legrand & J. Carron, PRD 112, 083538 (2025), [2504.20919](https://arxiv.org/abs/2504.20919): the mean field from
  delensed noise and its linear response to the lenses.
- S. Belkner et al., ApJ 964, 148 (2024), [2310.06729](https://arxiv.org/abs/2310.06729): the curved-sky method with
  masks of [delensalot](https://github.com/NextGenCMB/delensalot).
- K. M. Smith et al., JCAP 06 (2012) 014, [1010.0048](https://arxiv.org/abs/1010.0048): iterative delensing forecasts.
- B. D. Sherwin & M. Schmittfull, PRD 92, 043005 (2015), [1502.05356](https://arxiv.org/abs/1502.05356), and B. Yu, J. C.
  Hill & B. D. Sherwin, PRD 96, 123511 (2017), [1705.02332](https://arxiv.org/abs/1705.02332): other tracers of the
  lenses and their combination with a reconstruction (`LensingTracers`).
- K. M. Smith, O. Zahn & O. Dore, PRD 76, 043510 (2007), [0705.3980](https://arxiv.org/abs/0705.3980): multigrid
  preconditioning of masked Wiener filters.
- Y. Notay, SIAM J. Sci. Comput. 22, 1444 (2000),
  [doi:10.1137/S1064827599362314](https://doi.org/10.1137/S1064827599362314): the flexible conjugate gradients of the
  masked filters.
- M. Reinecke, S. Belkner & J. Carron, A&A 678, A165 (2023), [2304.10431](https://arxiv.org/abs/2304.10431): fast
  lensing and its adjoint with general spherical harmonic transforms.
- J. Carron & M. Reinecke, A&A 715, A168 (2026), [2603.17166](https://arxiv.org/abs/2603.17166): fast transforms for a
  cap (`maps.CapTransform`), and their code [capsht](https://github.com/carronj/capsht).

## Codes

All spherical harmonic and non-uniform transforms are those of [ducc0](https://gitlab.mpcdf.mpg.de/mtr/ducc) (M.
Reinecke), and the spectra come from [CAMB](https://camb.info)
([astro-ph/9911177](https://arxiv.org/abs/astro-ph/9911177), [2607.14854](https://arxiv.org/abs/2607.14854)). Results were checked against
[plancklens](https://github.com/carronj/plancklens), [lensitbiases](https://github.com/NextGenCMB/lensitbiases),
[LensIt](https://github.com/carronj/lensit), [lenspyx](https://github.com/carronj/lenspyx),
[delensalot](https://github.com/NextGenCMB/delensalot), [qescov](https://github.com/carronj/qescov),
[tempura](https://github.com/simonsobs/tempura) and [falafel](https://github.com/simonsobs/falafel).
