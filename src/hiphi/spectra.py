"""
Spectra helpers: white noise with a Gaussian beam, the TEB matrices used by the estimators and bias calculations, and
an optional CAMB interface (lensed, gradient and lensing-potential spectra).

All CMB spectra are raw C_l (index = multipole) in the units of the user (muK^2 from `camb_spectra`).  The response
("gradient") spectra are the lensed gradient spectra of Lewis, Challinor & Hanson (2011) for non-perturbative
responses; the unlensed spectra give the leading-order response.  The non-perturbative response also has a part
perpendicular to l for polarization (LCH App. C); with the convention

  i <X~(l) (d_a Y)~(-l)>' = l_a C_par^{XY}_l + (-l_y, l_x)_a C_perp^{XY}_l,

the TEB matrix C_perp has only the elements EB = BE = -C^{PP perp}/2 and TB = BT = -C^{TP perp} relative to the
LCH App. C / CAMB definitions (keys perp_EB, perp_TB), the signs checked against lensed flat-sky maps.
"""
import hashlib
import os
import re
import threading
import warnings
import zipfile
import zlib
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


def _multipole(v, name):
    """v as an int >= 0, or a ValueError."""
    try:
        if not isinstance(v, (bool, np.bool_)) and v == int(v) >= 0:
            return int(v)
    except (TypeError, ValueError, OverflowError):      # (nan and inf among others)
        pass
    raise ValueError(f"{name} must be an integer >= 0, not {v!r}")


@dataclass(frozen=True)
class Experiment:
    """Experiment: white noise of temperature depth delta_T (muK-arcmin, or the units of the spectra times arcmin) and
    polarization depth pol_factor * delta_T, deconvolved by a Gaussian beam of fwhm (arcmin), or given noise spectra
    N_T, N_P (delta_T and fwhm are not needed if both are given; arrays from l = 0, deconvolved by the beam, e.g. with 1/f noise or residual foregrounds; each replaces
    the white noise of its field); and the multipole cuts of the reconstruction: T uses lmin..lmax_T, E and B
    lmin_P..lmax_P (lmin_P defaults to lmin; the monopole and dipole are never used)."""
    delta_T: float = None
    fwhm: float = None
    lmin: int = 2
    lmax_T: int = 3000
    lmax_P: int = 3000
    pol_factor: float = np.sqrt(2.0)
    lmin_P: int = None
    N_T: tuple = None
    N_P: tuple = None

    def __post_init__(self):
        for k in ("delta_T", "fwhm"):
            if getattr(self, k) is None and (self.N_T is None or self.N_P is None):
                raise ValueError(f"{k} is needed unless both noise spectra N_T and N_P are given")
        for k in ("delta_T", "fwhm", "pol_factor"):
            if getattr(self, k) is None:
                continue
            if not (np.isfinite(getattr(self, k)) and getattr(self, k) >= 0):
                raise ValueError(f"{k} must be a finite number >= 0, not {getattr(self, k)!r}")
        for k in ("lmin", "lmax_T", "lmax_P", "lmin_P"):
            v = getattr(self, k)
            if not (k == "lmin_P" and v is None):
                object.__setattr__(self, k, _multipole(v, k))
        if self.fwhm is not None and 0 < self.fwhm < 0.01:
            warnings.warn(f"fwhm = {self.fwhm:g} arcmin is a very small beam: fwhm is in arcmin, not radians", stacklevel=3)
        if self.lmin > self.lmax_T and self.lmin_pol > self.lmax_P:
            raise ValueError(f"no multipoles are left: lmin = {self.lmin} > lmax_T = {self.lmax_T} and lmin_P = "
                             f"{self.lmin_pol} > lmax_P = {self.lmax_P}")
        for k in ("N_T", "N_P"):        # stored as tuples, so that the experiment stays hashable and comparable
            v = getattr(self, k)
            if v is not None:
                v = np.asarray(v, dtype=float)
                if v.ndim != 1:
                    raise ValueError(f"{k} must be a one-dimensional array of noise power from l = 0")
                if not np.all(v >= 0):          # (nan or negative)
                    raise ValueError(f"{k} must be >= 0 (inf at multipoles that are not observed), not {v[~(v >= 0)][0]} at l = "
                                     f"{np.flatnonzero(~(v >= 0))[0]}")
                object.__setattr__(self, k, tuple(v))

    @property
    def delta_P(self):
        return None if self.delta_T is None else self.delta_T * self.pol_factor

    @property
    def lmax(self):
        return max(self.lmax_T, self.lmax_P)

    @property
    def lmin_pol(self):
        return self.lmin if self.lmin_P is None else self.lmin_P

    def noise(self, lmax=None, fields=None):
        """(N_T, N_P) to lmax (default the largest multipole used).  Without lmax, or with `fields` (a subset of "T", "E",
        "B"), custom noise spectra need only reach the cut of their own field (lmax_T or lmax_P).  Beyond their end the result is
        zero, which is not the noise there: those multipoles have to be left out by the filter (inverse_filter)."""
        lmax_out = self.lmax if lmax is None else int(lmax)
        use_T = fields is None or "T" in fields
        use_P = fields is None or ("E" in fields or "B" in fields)
        reqs = ((self.lmax_T if (lmax is None or fields is not None) else lmax_out) if use_T else -1,
                (self.lmax_P if (lmax is None or fields is not None) else lmax_out) if use_P else -1)
        out = []
        for N, d, req in ((self.N_T, self.delta_T, reqs[0]), (self.N_P, self.delta_P, reqs[1])):
            req = min(req, lmax_out)
            if N is None:
                out.append(white_noise(d, self.fwhm, lmax_out))
            elif req < 0:
                n = min(len(N), lmax_out + 1)
                out.append(np.pad(np.array(N[:n]), (0, lmax_out + 1 - n)))
            elif len(N) < req + 1:
                raise ValueError(f"the noise spectrum ends at l = {len(N) - 1} < lmax = {req}")
            else:
                n = min(len(N), lmax_out + 1)
                out.append(np.pad(np.array(N[:n]), (0, lmax_out + 1 - n)))
        return tuple(out)


def matrices(spec, lmax, NT=0.0, NP=None, response="grad", perp=False):
    """(Ctot, Cresp): the (lmax + 1, 3, 3) TEB matrices of the observed spectra (lensed + noise; NP defaults to NT)
    and of the response spectra (response="grad": lensed gradient, "unl": unlensed), from a dict with keys len_TT,
    len_EE, len_BB, len_TE and <response>_TT, ... (as returned by camb_spectra).  perp=True: also the matrix of the
    perpendicular gradient spectra (zero for response="unl"), (Ctot, Cresp, Cperp).  response="len" gives the lensed
    spectra (e.g. for weights).  Only parity-even spectra are read: TB and EB correlations have to be set in the matrices."""
    if response not in ("grad", "unl", "len"):
        raise ValueError(f"response must be 'grad', 'unl' or 'len', not {response!r}")
    NP = NT if NP is None else NP

    def k(n):
        a = np.asarray(spec[n])
        if len(a) < lmax + 1:
            raise ValueError(f"spec[{n!r}] ends at {len(a) - 1} < lmax = {lmax}")
        return a[:lmax + 1]

    def _noise(N, name):
        if np.ndim(N) == 0:
            return np.broadcast_to(float(N), (lmax + 1,))
        a = np.asarray(N, float)
        if len(a) < lmax + 1:
            raise ValueError(f"{name} ends at {len(a) - 1} < lmax = {lmax}")
        return a[:lmax + 1]
    NT, NP = _noise(NT, "NT"), _noise(NP, "NP")
    Ctot = teb_matrix(lmax, k("len_TT") + NT, k("len_EE") + NP, k("len_BB") + NP, k("len_TE"))
    missing = [f"{response}_{n}" for n in ("TT", "EE", "TE") if f"{response}_{n}" not in spec]
    if missing:          # must not silently count as zero (BB may be absent: none for the unlensed CMB)
        raise KeyError(f"the spectra have no {', '.join(missing)} (needed for response={response!r})")
    r = lambda n: k(f"{response}_{n}") if f"{response}_{n}" in spec else np.zeros(lmax + 1)
    Cresp = teb_matrix(lmax, r("TT"), r("EE"), r("BB"), r("TE"))
    if not perp:
        return Ctot, Cresp
    Cperp = np.zeros((lmax + 1, 3, 3))
    if response == "grad":
        for (i, j), key in (((1, 2), "perp_EB"), ((0, 2), "perp_TB")):
            if key in spec:
                Cperp[:, i, j] = Cperp[:, j, i] = k(key)
    return Ctot, Cresp, Cperp


# lens_output_margin used for the default (and extended) CAMB parameters: CAMB's default of 200 leaves the lensed BB
# within lmax/2 of lmax wrong by up to 1-3% (lensed TT and gradient TT by 0.1%); 500 reduces this about threefold
CAMB_MARGIN = 500
# lensed spectra always come from a CAMB calculation accurate to at least this multipole (lensing moves power from
# well above any given l, so a calculation stopping near the multipoles used is inaccurate there)
CAMB_LMIN = 2500


def camb_accurate_lmax(pars):
    """Largest multipole to which CAMB parameters give accurate lensed (and lensed gradient) spectra: max_l less
    lens_output_margin (set_params(lmax=...) and set_for_lmax(lmax) make this lmax). CAMB returns lensed spectra to
    max_l - (lens_output_margin - 50) and zeros above."""
    if not pars.DoLensing:
        return int(pars.max_l)
    return int(pars.max_l) - int(pars.lens_output_margin)


def _version_tuple(v):
    """(major, minor, patch) from the leading digits of each part ("2.1.0rc1" -> (2, 1, 0))."""
    out = []
    for part in str(v).split(".")[:3]:
        m = re.match(r"\d+", part)
        out.append(int(m.group()) if m else 0)
    return tuple(out + [0] * (3 - len(out)))


def _import_camb():
    """The camb module, with a message saying what to do when it is not installed."""
    try:
        import camb
    except ModuleNotFoundError as e:
        if e.name != "camb":
            raise
        raise ModuleNotFoundError("camb is needed to compute spectra: pip install camb, or "
                                  "pass your own spectra (spec=)", name="camb") from e
    if _version_tuple(camb.__version__) < (2, 1, 1):
        raise ImportError(f"CAMB 2.1.1 or later is needed to compute spectra (installed: {camb.__version__}): pip install -U camb")
    return camb


def _check_pars_kw(pars, kw):
    if pars is not None and kw:
        raise ValueError(f"cannot pass both pars and CAMB parameter keywords ({', '.join(sorted(kw))})")


_FIDUCIAL = dict(H0=67.5, ombh2=0.022, omch2=0.122, mnu=0.06, tau=0.055, As=2.1e-9, ns=0.965)


def _camb_pars(lmax, pars, lens_potential_accuracy, full_sky, kw):
    """The CAMB parameters of camb_spectra (pars itself, checked for the accuracy of the lensed spectra)."""
    import camb
    if pars is None:
        pars = camb.set_params(**{"NonLinear": camb.model.NonLinear_both, **_FIDUCIAL, **kw}, lmax=max(lmax, CAMB_LMIN),
                               lens_potential_accuracy=lens_potential_accuracy, lens_output_margin=CAMB_MARGIN)
        pars.Accuracy.AccurateBB = full_sky
        return pars
    if not pars.DoLensing:
        raise ValueError("pars.DoLensing must be True to compute lensed and lensing-potential spectra")
    need = max(lmax, CAMB_LMIN)
    if camb_accurate_lmax(pars) < need:
        raise ValueError(f"the CAMB parameters give accurate lensed spectra only to L = {camb_accurate_lmax(pars)} "
                         f"(max_l = {pars.max_l} less lens_output_margin) < max(lmax, CAMB_LMIN) = {need}: use "
                         f"pars.set_for_lmax({need}, lens_output_margin={CAMB_MARGIN})")
    return pars


def _spectra_from_results(res, lmax, full_sky, clpp_res=None, gradgrad=True):
    """The spectra dict of camb_spectra from CAMB results; clpp_res: C^phiphi_L of the lenses that remain in the CMB
    (lensed, gradient and gradient-gradient spectra lensed by it; the full C^phiphi beyond its length)."""
    o = dict(lmax=lmax, CMB_unit="muK", raw_cl=True)
    pp = res.get_lens_potential_cls(lmax=lmax, raw_cl=True)[:, 0]
    unl = res.get_unlensed_scalar_cls(**o)
    gk = {"full_sky": full_sky}
    if clpp_res is None:
        lens = res.get_lensed_scalar_cls(**o)
    else:
        full = res.get_lens_potential_cls(raw_cl=True)[:, 0]
        cr = np.asarray(clpp_res, float)[:len(full)]
        if np.any(cr < 0):
            raise ValueError("clpp_res must be non-negative")
        cr = np.concatenate([cr, full[len(cr):]])
        L = np.arange(len(cr), dtype=float)
        gk["clpp"] = cr * (L * (L + 1)) ** 2 / (2 * np.pi)
        lens = res.get_lensed_cls_with_spectrum(gk["clpp"], **o)
    grad = res.get_lensed_gradient_cls(**o, **gk)
    L = np.arange(lmax + 1.0)
    out = dict(unl_TT=unl[:, 0], unl_EE=unl[:, 1], unl_TE=unl[:, 3],
               len_TT=lens[:, 0], len_EE=lens[:, 1], len_BB=lens[:, 2], len_TE=lens[:, 3],
               grad_TT=grad[:, 0], grad_EE=grad[:, 1], grad_BB=grad[:, 2], grad_TE=grad[:, 4],
               perp_EB=-grad[:, 3] / 2, perp_TB=-grad[:, 5],                          # from PP_perp and TP_perp
               pp=pp, kk=pp * (L * (L + 1)) ** 2 / 4, full_sky=full_sky)
    if clpp_res is not None:
        out["pp_res"] = cr[:lmax + 1]
    if gradgrad:
        out["gradgrad"] = res.get_lensed_gradient_gradient_cls(**o, **gk)
    bad = [k for k, v in out.items() if isinstance(v, np.ndarray) and not np.all(np.isfinite(v))]
    if bad:
        raise ValueError(f"CAMB returned non-finite spectra ({', '.join(bad)}); check the parameters and accuracy")
    return out


def lensing_changes(spec, lmax, weights):
    """Changes of the lensed gradient and lensed spectra to first order in those of the lensing spectrum, d ln C^phiphi_L =
    weights[b, L], for the same unlensed CMB: a dict with the keys grad_*, perp_* and len_* of spec (as from camb_spectra),
    of raw C_l, arrays (lmax + 1, len(weights)).  Uses CAMB's derivatives of the spectra on the full sky."""
    _import_camb()
    from camb.correlations import lensed_cl_derivatives, lensed_gradient_cl_derivatives
    missing = [k for k in ("unl_TT", "unl_EE", "unl_TE", "pp") if k not in spec]
    if missing:
        raise ValueError(f"the spectra have no {', '.join(missing)}, needed for the derivatives in the lensing spectrum")
    if "pp_res" in spec:
        raise ValueError("the derivatives in the lensing spectrum are for the lensed CMB, not for partially delensed spectra")
    n = min(max(lmax + 1000, 2500) + 1, *(len(spec[k]) for k in ("unl_TT", "unl_EE", "unl_TE", "pp")))
    if n <= lmax:
        raise ValueError(f"the unlensed spectra end at {n - 1} < lmax = {lmax}")
    L = np.arange(len(spec["pp"]), dtype=float)
    D = L * (L + 1) / (2 * np.pi)
    unl = np.zeros((n, 4))
    for i, k in ((0, "unl_TT"), (1, "unl_EE"), (3, "unl_TE")):
        unl[:, i] = D[:n] * spec[k][:n]
    w = np.zeros((len(weights), len(L)))
    m = min(len(L), np.shape(weights)[1])
    w[:, :m] = np.asarray(weights)[:, :m]
    args = (unl, L * (L + 1) * D * spec["pp"])
    kw = dict(lmax=n - 1, lmax_phi=len(L) - 1, lmax_lensed=lmax, bin_weights=w)
    raw = np.divide(1.0, D[:lmax + 1], out=np.zeros(lmax + 1), where=L[:lmax + 1] > 1)[:, None]
    g, c = (f(*args, **kw) * raw for f in (lensed_gradient_cl_derivatives, lensed_cl_derivatives))
    return dict(grad_TT=g[0], grad_EE=g[1], grad_BB=g[2], grad_TE=g[4], perp_EB=-g[3] / 2, perp_TB=-g[5],
                len_TT=c[0], len_EE=c[1], len_BB=c[2], len_TE=c[3])


class CambLensing:
    """A CAMB model kept to compute spectra with a modified lensing spectrum, e.g. of a partially delensed CMB:
    spectra(clpp_res) is the dict of camb_spectra with the lensed, gradient and gradient-gradient spectra lensed by
    the residual C^phiphi clpp_res (pp stays the full C^phiphi; pp_res is added).  Arguments as camb_spectra."""

    def __init__(self, lmax, pars=None, lens_potential_accuracy=None, full_sky=True, **kw):
        camb = _import_camb()
        _check_pars_kw(pars, kw)
        self.full_sky = bool(full_sky)
        self.lmax = lmax
        self.results = camb.get_results(_camb_pars(lmax, pars, lens_potential_accuracy, self.full_sky, kw))

    def spectra(self, clpp_res=None, gradgrad=True):
        """gradgrad=False skips the gradient-gradient spectra (only needed for N2)."""
        return _spectra_from_results(self.results, self.lmax, self.full_sky, clpp_res, gradgrad)


def _camb_build_id():
    """Size and modification time of the loaded CAMB library, so that a rebuilt development CAMB with an unchanged
    version number does not reuse cached spectra."""
    try:
        from camb import baseconfig
        st = os.stat(baseconfig.CAMBL)
        return f"{st.st_size}-{int(st.st_mtime)}"
    except (ImportError, AttributeError, OSError):
        return ""


def camb_spectra(lmax, pars=None, cache=True, lens_potential_accuracy=None, full_sky=True, **kw):
    """Spectra from CAMB (requires camb 2.1.1 or later) to lmax, in muK^2: dict with unl_TT, unl_EE, unl_TE, len_TT,
    len_EE, len_BB, len_TE, grad_TT, grad_EE, grad_BB, grad_TE, perp_EB, perp_TB (module docstring), pp (C^phiphi_L),
    kk (C^kappakappa_L) and gradgrad: the lensed gradient-gradient spectra ((lmax + 1, 12), the exact second-order
    response used by FlatN2).

    pars: a camb.CAMBparams (default: camb.set_params(**kw) with a Planck-like fiducial model, non-linear lensing).
    cache: store the result in config.cache_dir() keyed by lmax, the parameters given in kw (not with pars) and the
    CAMB version and build.
    The lensed spectra come from a CAMB calculation accurate to at least max(lmax, CAMB_LMIN = 2500), with a lensing
    margin of CAMB_MARGIN (and pars must allow that).
    lens_potential_accuracy: as for camb.set_params, by default automatic.
    full_sky: full-sky gradient and gradient-gradient spectra, or (False) the flat-sky approximation.  The result
    has full_sky=True/False.  With the default parameters and full_sky, AccurateBB is on: the
    full-sky perpendicular spectra at l < 30 change by up to 50% without it (they are small there)."""
    camb = _import_camb()
    _check_pars_kw(pars, kw)
    full_sky = bool(full_sky)
    fn = None
    if cache and pars is None:
        key = "_".join(f"{k}{v}" for k, v in sorted({**_FIDUCIAL, **kw, "lpa": lens_potential_accuracy,
                                                      "camb": camb.__version__, "fmt": 12, "lm": (CAMB_MARGIN, CAMB_LMIN),
                                                      "full": full_sky, "lib": _camb_build_id()}.items()))
        try:
            fn = os.path.join(config.cache_dir(), f"camb_{lmax}_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz")
        except OSError as e:
            warnings.warn(f"the spectra are not cached: {e} (set HIPHI_CACHE to a writable directory)", stacklevel=2)
        if fn and os.path.exists(fn):
            try:
                with np.load(fn) as d:
                    return {k: bool(d[k]) if k == "full_sky" else d[k] for k in d.files}
            except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error):  # unreadable cache file: recompute
                pass
    pars = _camb_pars(lmax, pars, lens_potential_accuracy, full_sky, kw)
    out = _spectra_from_results(camb.get_results(pars), lmax, full_sky)
    if fn:
        tmp = f"{fn}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        try:
            np.savez(tmp, **out)
            os.replace(tmp, fn)
        except OSError as e:
            warnings.warn(f"the spectra are not cached: {e} (set HIPHI_CACHE to a writable directory)", stacklevel=2)
            if os.path.exists(tmp):
                os.unlink(tmp)
    return out
