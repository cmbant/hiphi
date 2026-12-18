"""
Spectra helpers: white noise with a Gaussian beam, the TEB matrices used by the estimators and bias calculations, and
an optional CAMB interface (lensed, gradient and lensing-potential spectra).

All CMB spectra are raw C_l (index = multipole) in the units of the user (muK^2 from `camb_spectra`).  The response
("gradient") spectra are the lensed gradient spectra of Lewis, Challinor & Hanson (2011) for non-perturbative
responses; the unlensed spectra give the leading-order response.  The non-perturbative response also has a part
perpendicular to l for polarization (LCH App. C); with the convention

  i <X~(l) (d_a Y)~(-l)>' = l_a C_par^{XY}_l + (-l_y, l_x)_a C_perp^{XY}_l,

the TEB matrix C_perp has only the elements EB = BE = C^{PP perp}/2 and TB = BT = C^{TP perp} (keys perp_EB,
perp_TB), the signs checked against lensed flat-sky maps (lensing_bispectrum/camb_perp_signs.md).
"""
import hashlib
import os
import re
from dataclasses import dataclass

import numpy as np

from . import config
from .estimators import teb_matrix

ARCMIN = np.pi / 180 / 60


def white_noise(delta, fwhm, lmax):
    """Noise power of a map with white noise delta (spectrum units times arcmin, e.g. muK-arcmin) deconvolved by a
    Gaussian beam of full width at half maximum fwhm (arcmin)."""
    l = np.arange(lmax + 1, dtype=float)
    return (delta * ARCMIN) ** 2 * np.exp(l * (l + 1) * (fwhm * ARCMIN) ** 2 / (8 * np.log(2)))


@dataclass(frozen=True)
class Experiment:
    """White-noise experiment: temperature depth delta_T (muK-arcmin), polarization depth pol_factor * delta_T, beam
    fwhm (arcmin) and the multipole cuts of the reconstruction."""
    delta_T: float
    fwhm: float
    lmin: int = 2
    lmax_T: int = 3000
    lmax_P: int = 3000
    pol_factor: float = np.sqrt(2.0)

    @property
    def delta_P(self):
        return self.delta_T * self.pol_factor

    @property
    def lmax(self):
        return max(self.lmax_T, self.lmax_P)

    def noise(self, lmax=None):
        """(N_T, N_P) to lmax (default the largest multipole used)."""
        lmax = self.lmax if lmax is None else lmax
        return white_noise(self.delta_T, self.fwhm, lmax), white_noise(self.delta_P, self.fwhm, lmax)


def matrices(spec, lmax, NT=0.0, NP=None, response="grad", perp=False):
    """(Ctot, Cresp): the (lmax + 1, 3, 3) TEB matrices of the observed spectra (lensed + noise; NP defaults to NT)
    and of the response spectra (response="grad": lensed gradient, "unl": unlensed), from a dict with keys len_TT,
    len_EE, len_BB, len_TE and <response>_TT, ... (as returned by camb_spectra).  perp=True: also the matrix of the
    perpendicular gradient spectra (zero for response="unl"), (Ctot, Cresp, Cperp).  response="len" gives the lensed
    spectra (e.g. for weights)."""
    if response not in ("grad", "unl", "len"):
        raise ValueError(f"response must be 'grad', 'unl' or 'len', not {response!r}")
    NP = NT if NP is None else NP
    k = lambda n: np.asarray(spec[n])[:lmax + 1]  # noqa: E731
    NT, NP = (np.broadcast_to(np.asarray(N, float)[:lmax + 1] if np.ndim(N) else N, (lmax + 1,)) for N in (NT, NP))
    Ctot = teb_matrix(lmax, k("len_TT") + NT, k("len_EE") + NP, k("len_BB") + NP, k("len_TE"))
    if f"{response}_TT" not in spec:
        raise KeyError(f"the spectra have no {response}_TT (needed for response={response!r})")
    r = lambda n: k(f"{response}_{n}") if f"{response}_{n}" in spec else np.zeros(lmax + 1)  # noqa: E731
    Cresp = teb_matrix(lmax, r("TT"), r("EE"), r("BB"), r("TE"))
    if not perp:
        return Ctot, Cresp
    Cperp = np.zeros((lmax + 1, 3, 3))
    if response == "grad":
        for (i, j), key in (((1, 2), "perp_EB"), ((0, 2), "perp_TB")):
            if key in spec:
                Cperp[:, i, j] = Cperp[:, j, i] = k(key)
    return Ctot, Cresp, Cperp


def camb_accurate_lmax(pars):
    """Largest multipole to which CAMB parameters give accurate lensed (and lensed gradient) spectra: max_l less
    lens_output_margin (set_params(lmax=...) and set_for_lmax(lmax) make this lmax). CAMB returns lensed spectra to
    max_l - (lens_output_margin - 50) and zeros above."""
    if not pars.DoLensing:
        return int(pars.max_l)
    return int(pars.max_l) - int(getattr(pars, "lens_output_margin", 200))


def _camb_perp(grad, version):
    """perp_EB, perp_TB (module convention) from the columns PP_perp, TP_perp of CAMB's get_lensed_gradient_cls.
    CAMB up to 2.0.5 returns minus LCH Eqs. (95)-(96) for both (camb_perp_signs.md), which is this convention;
    from 2.0.6 CAMB follows Eqs. (95)-(96), with the sign of Eq. (99) corrected."""
    sign = 1.0 if _version_tuple(version) < (2, 0, 6) else -1.0
    return sign * grad[:, 3] / 2, sign * grad[:, 5]


def _version_tuple(v):
    """(major, minor, patch) from the leading digits of each part ("2.0.6rc1" -> (2, 0, 6))."""
    out = []
    for part in str(v).split(".")[:3]:
        m = re.match(r"\d+", part)
        out.append(int(m.group()) if m else 0)
    return tuple(out + [0] * (3 - len(out)))


def camb_full_sky_available():
    """True if the installed CAMB computes full-sky lensed gradient spectra (get_lensed_gradient_cls(full_sky=...))."""
    import inspect
    import camb
    return "full_sky" in inspect.signature(camb.CAMBdata.get_lensed_gradient_cls).parameters


def camb_spectra(lmax, pars=None, cache=True, lens_potential_accuracy=4, full_sky=None, **kw):
    """Spectra from CAMB (requires the camb package) to lmax, in muK^2: dict with unl_TT, unl_EE, unl_TE, len_TT,
    len_EE, len_BB, len_TE, grad_TT, grad_EE, grad_BB, grad_TE, perp_EB, perp_TB (module docstring), pp (C^phiphi_L)
    and kk (C^kappakappa_L).

    pars: a camb.CAMBparams (default: camb.set_params(**kw) with a Planck-like fiducial model, non-linear lensing).
    cache: store the result in config.cache_dir() keyed by lmax and the parameters given in kw (not with pars).
    full_sky: full-sky gradient spectra (CAMB >= 2.0.6) rather than the flat-sky approximation of LCH; default: when
    available.  The result has full_sky=True/False.  With the default parameters and full_sky, AccurateBB is on: the
    full-sky perpendicular spectra at l < 30 change by up to 50% without it (they are small there)."""
    import camb
    if full_sky is None:
        full_sky = camb_full_sky_available()
    elif full_sky and not camb_full_sky_available():
        raise ValueError(f"full_sky=True needs CAMB >= 2.0.6 (installed: {camb.__version__})")
    fid = dict(H0=67.5, ombh2=0.022, omch2=0.122, mnu=0.06, tau=0.055, As=2.1e-9, ns=0.965)
    fn = None
    if cache and pars is None:
        key = "_".join(f"{k}{v}" for k, v in sorted({**fid, **kw, "lpa": lens_potential_accuracy,
                                                      "camb": camb.__version__, "fmt": 5,
                                                      "full": bool(full_sky)}.items()))
        fn = os.path.join(config.cache_dir(), f"camb_{lmax}_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz")
        if os.path.exists(fn):
            with np.load(fn) as d:
                return {k: bool(d[k]) if k == "full_sky" else d[k] for k in d.files}
    if pars is None:
        pars = camb.set_params(**{**fid, **kw}, lmax=lmax, lens_potential_accuracy=lens_potential_accuracy)
        pars.NonLinear = camb.model.NonLinear_both
        pars.Accuracy.AccurateBB = bool(full_sky)
    elif camb_accurate_lmax(pars) < lmax:
        raise ValueError(f"the CAMB parameters give accurate lensed spectra only to L = {camb_accurate_lmax(pars)} "
                         f"(max_l = {pars.max_l} less lens_output_margin) < lmax = {lmax}: use "
                         f"pars.set_for_lmax({lmax})")
    res = camb.get_results(pars)
    o = dict(lmax=lmax, CMB_unit="muK", raw_cl=True)
    unl, lens = res.get_unlensed_scalar_cls(**o), res.get_lensed_scalar_cls(**o)
    grad = res.get_lensed_gradient_cls(**o, **({"full_sky": True} if full_sky else {}))
    pp = res.get_lens_potential_cls(lmax=lmax, raw_cl=True)[:, 0]
    L = np.arange(lmax + 1.0)
    out = dict(unl_TT=unl[:, 0], unl_EE=unl[:, 1], unl_TE=unl[:, 3],
               len_TT=lens[:, 0], len_EE=lens[:, 1], len_BB=lens[:, 2], len_TE=lens[:, 3],
               grad_TT=grad[:, 0], grad_EE=grad[:, 1], grad_BB=grad[:, 2], grad_TE=grad[:, 4],
               **dict(zip(("perp_EB", "perp_TB"), _camb_perp(grad, camb.__version__))),
               pp=pp, kk=pp * (L * (L + 1)) ** 2 / 4, full_sky=bool(full_sky))
    if fn:
        np.savez(fn, **out)
    return out
