"""
qebias: Gaussian (N0), first-order (N1) and second-order pair (N2) biases of quadratic estimators, on the full sky and
the flat sky, for any estimator with separable weights (lensing and curl, temperature, polarization and GMV, cross
spectra of two estimators).

  estimators   Leg, Term, Estimator (general separable estimators); lensing(), inverse_filter(), teb_matrix()
  spectra      white noise, observed and response TEB matrices, optional CAMB interface
  FullSkyBiases   response, N0 and N1 (and the N1 matrix) on the full sky
  FlatSkyBiases   the same on the flat sky, and N2
  LensingBiases   driver: full-sky N1 at all L with truncations where harmless and exact rows at low L

All biases are unnormalized: for estimators x, y with responses R^x, R^y (FullSkyBiases.response) the bias of the
normalized cross spectrum is N_L / (R^x_L conj(R^y_L)).
"""
from . import config, estimators, spectra, wigner
from .config import set_nthreads
from .estimators import Estimator, Leg, Term, inverse_filter, lensing, teb_matrix
from .flatsky import FlatSkyBiases
from .fullsky import FullSkyBiases
from .hybrid import LensingBiases, l_nodes

__version__ = "0.1.0"

__all__ = ["Estimator", "Leg", "Term", "lensing", "inverse_filter", "teb_matrix", "FullSkyBiases", "FlatSkyBiases",
           "LensingBiases", "l_nodes", "set_nthreads", "config", "estimators", "spectra", "wigner"]
