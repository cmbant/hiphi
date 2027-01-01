"""
hiphi (high-fidelity phi): biases of CMB quadratic estimators, and quadratic and iterative (MAP) lensing reconstruction
from maps, on the full sky and the flat sky.  The Gaussian (N0), first-order (N1) and second-order (N2) biases, the
N^(3/2) of the lens bispectrum and the biases of reconstruction bispectra are for any estimator with separable weights
(lensing and curl, temperature, polarization and GMV, Hu-Okamoto pairs, other fields: amplitude modulation or patchy
tau, polarization rotation, point sources) and for cross-spectra of two estimators.  Guides are in docs/ and example
notebooks in examples/.

  estimators   Leg, Term, Estimator (general separable estimators); lensing(), quadratic() (any FIELDS),
               inverse_filter(), teb_matrix(); squeezed(): shear and dilation weights of the flat-sky limit L << l
  moments      moment(): shear and dilation estimators from the angular moments of the full-sky weights
  spectra      white noise, observed and response TEB matrices, optional CAMB interface
  FullSkyBiases   response, N0 and N1 (and the N1 matrix) on the full sky
  FlatSkyBiases   the same on the flat sky
  LensingBiases   driver: full-sky N1 at all L with truncations where harmless and exact rows at low L
  FlatN2          second-order pair bias N2 on the flat sky, for general estimators
  FlatN32         pair term of the N^(3/2) bias of a lens bispectrum on the flat sky (Reconstruction.N32 for the total)
  LensBispectrum  the lens bispectrum of non-linear structure (fitted kernel) and post-Born lensing, for N^(3/2)
  FlatKernels     flat-sky kernels of reconstruction-bispectrum biases (R, S, T0, pair_kernels, T1, rings, terms,
                  pair_loops, T2loop), the second-order mean-squared power bias (N2_M), and the N^(3/2) mean/cross
                  biases (N32_M, N32_cross)
  Reconstruction  high-level: estimator, true response (with the perpendicular spectra), normalized N0 (and
                  semi-analytic RDN0), N1, N2, N2_M, N32, N32_cross and bispectrum kernels for an Experiment, with
                  CAMB spectra computed when none are given; IterativeLensing for analytic iterative biases
  likelihood      LikelihoodData (Reconstruction.likelihood_data): windows, biases, linear corrections and covariance of the
                  bands of a lensing power spectrum, with the model and a dataset for Cobaya, and covariances from simulations
  PatchReconstruction  the same biases, variance and likelihood for uneven depth and a mask, as an average over patches of
                  uniform depth
  LensingTracers  other tracers of the lenses (galaxies, CIB, an external reconstruction) for the iterative estimators
  maps            estimators on the sphere, simulations, realization-dependent N0, splits, Monte Carlo N1; flatsky
                  has the same for a periodic box
  iterative       map-level MAP lensing reconstruction (MAPLensing) on the full sky and the flat sky, and quadratic
                  estimates from maps of uneven depth with their debiased power spectra (QuadraticLensing)

All low-level bias classes (FullSkyBiases, FlatSkyBiases, LensingBiases, FlatN2, FlatN32) return unnormalized quantities: for
estimators x, y with responses R^x, R^y (FullSkyBiases.response) the bias of the normalized cross spectrum is
N_L / (R^x_L conj(R^y_L)).  Reconstruction, CrossReconstruction and IterativeLensing normalize by the true response.
"""
from . import config, estimators, flatsky, fullsky, iterative, likelihood, maps, patches, spectra, wigner
from .config import set_nthreads
from .estimators import FIELDS, Estimator, Leg, Profile, Term, inverse_filter, lensing, quadratic, squeezed, teb_matrix
from .flatsky import FlatKernels, FlatN2, FlatN32, FlatSkyBiases, TabulatedBispectrum
from .fullsky import FullSkyBiases
from .hybrid import LensingBiases, l_nodes
from .lens_bispectrum import LensBispectrum
from .moments import moment
from .patches import PatchReconstruction
from .reconstruction import (
    CrossReconstruction,
    IterativeLensing,
    Reconstruction,
    cmb_derivatives,
    field_norm,
    iterative_N0,
    lensing_derivatives,
    norm_factor,
)
from .spectra import CambLensing, Experiment
from .tracers import LensingTracers

__version__ = "0.1.0"

__all__ = ["FIELDS", "Estimator", "Leg", "Term", "Profile", "lensing", "quadratic", "moment", "squeezed", "inverse_filter", "teb_matrix",
           "FullSkyBiases", "FlatSkyBiases", "LensingBiases", "FlatN2", "FlatN32", "TabulatedBispectrum", "LensBispectrum", "FlatKernels", "Reconstruction",
           "CrossReconstruction", "PatchReconstruction", "IterativeLensing", "LensingTracers", "iterative_N0", "cmb_derivatives", "lensing_derivatives", "Experiment",
           "CambLensing", "norm_factor", "field_norm", "l_nodes", "set_nthreads", "config", "estimators", "flatsky", "fullsky", "iterative", "likelihood",
           "maps", "patches", "spectra", "wigner"]
