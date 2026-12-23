"""
Response, N0 and N1 (with its matrix dN1_L / dC^phiphi_L') of quadratic estimators on the full sky at all
multipoles, and the flat-sky N1 at all multipoles for comparison.

The full-sky N1 (FullSkyBiases.N1u) is exact when the two estimator points are taken at every separation and the lens
position over the whole sphere.  Truncated where that is harmless it costs no more than a flat-sky calculation, so
the flat sky is not used for it.  In the plane (L, L') of estimator and lens multipoles (defaults in brackets):

  lens position:  L' <= Lsplit [100]  whole sphere: the response to the lowest lens multipoles is a cancellation
                                      over the whole kernel (and the flat sky is 2% wrong for L' < 15 at every L);
                  L' >  Lsplit        a cap of radius beta/2 + rk about the midpoint of the pair;
  separation:     L >  Lswitch [30]   beta <= beta_hi [8 deg], rk = rk_hi [6 deg];
  low L:          L <= Lswitch        N1 is a cancellation in the separation (N1u ~ L^2), so it is not truncated:
                                      exact rows from FullSkyBiases.N1u_lowL (default; cost ~ Lswitch^2 lmax^2), or
                                      (low="wide") a second run with beta <= beta_wide [30 deg], rk = rk_wide [12 deg].

The matrix comes from the same passes.  With low="wide" its elements for L' near twice the largest CMB multipole at
low L are the least accurate (a few per cent of the largest element of the row, from the truncation of the separation).
"""
import inspect
import time
import warnings

import numpy as np

from .estimators import lens_lmax
from .fullsky import FullSkyBiases
from .flatsky import FlatSkyBiases, twocentre


DEFAULT_BETA_HI, DEFAULT_RK_HI = np.radians(8.0), np.radians(6.0)


def _check_keywords(kw, *funcs):
    """Reject keywords that none of funcs takes (also where their pass is skipped and would not complain)."""
    bad = sorted(set(kw).difference(*(inspect.signature(f).parameters for f in funcs)))
    if bad:
        raise TypeError(f"N1u got unexpected keyword arguments: {', '.join(bad)}")


def l_nodes(L0, L1, ratio=1.08, step=60):
    """Multipoles from L0 to L1 inclusive, spaced geometrically (ratio) with steps of at most `step`."""
    out = [int(L0)]
    while out[-1] < L1:
        out.append(min(int(L1), max(out[-1] + 1, min(int(round(out[-1] * ratio)), out[-1] + step))))
    return np.array(out)


class LensingBiases:
    """Estimators x, y (estimators.Estimator); spectra as in FullSkyBiases.  `full` and `flat` are the two calculations."""

    def __init__(self, x, y, Ctot, Cresp, Lmax=None, Cperp=None, Clen=None):
        self.full = FullSkyBiases(x, y, Ctot, Cresp, Lmax, Cperp=Cperp, Clen=Clen)
        self.flat = FlatSkyBiases(x, y, Ctot, Cresp, Cperp=Cperp, Lmax=self.full.Lmax, Clen=Clen)
        self.Lmax = self.full.Lmax
        self.info = {}

    def response(self, est=None, curl=None, field=None):
        return self.full.response(est, curl, field)

    def N0u(self):
        return self.full.N0u()

    def N1u(self, clpp, matrix=False, Lswitch=30, beta_hi=DEFAULT_BETA_HI, beta_wide=np.radians(30.0), Lsplit=100,
            rk_hi=DEFAULT_RK_HI, rk_wide=np.radians(12.0), Lpmax=None, Lmax=None, verbose=False, low="exact", **kw):
        """Unnormalized full-sky N1 for L = 0..Lmax (complex in general), and with matrix=True also the
        (Lmax + 1, Lpmax + 1) array of its derivative with respect to C^phiphi_L'.

        Lswitch: multipoles up to and including it come from the exact rows of FullSkyBiases.N1u_lowL (low="exact", cost growing as
        Lswitch^2), or with low="wide" from a second run with separations up to beta_wide and the cap margin rk_wide;
        the others use beta_hi and rk_hi (Lswitch <= 2: one pass; beta_max and rk, as in FullSkyBiases.N1u and
        FlatSkyBiases.N1u, are accepted for beta_hi and rk_hi).  Lsplit: lens multipoles analysed on the whole
        sphere.  Lmax: largest estimator multipole wanted (default self.Lmax).
        Other keywords go to FullSkyBiases.N1u.  self.info holds the timings and `mismatch`, the relative difference of
        the two tiers at L = Lswitch (a measure of the truncation error of the upper tier there; nan if N1 vanishes
        there).

        The default angles are for CMB multipoles to lmax ~ 2000 or more: the kernels are narrower for larger
        lmax, and the angles needed scale roughly as 1/lmax (at lmax = 150, beta_hi = 8 deg is 5% wrong at L = 30).
        A sharp cut of the filtered weights where the signal to noise is still high (at lmin, or at lmax) makes the
        kernels ring, which needs the wide run at low L (Lswitch = 2 is only safe for weights that go smoothly to
        zero at both ends)."""
        Lmax = self.Lmax if Lmax is None else min(int(Lmax), self.Lmax)
        Lp = lens_lmax(clpp, Lpmax, self.full.lmax)
        clpp = np.asarray(clpp, dtype=float)
        if kw.pop("per_beta", False):
            raise ValueError("per_beta is only available from FullSkyBiases.N1u")
        # beta_max, rk (the names of FullSkyBiases.N1u and FlatSkyBiases.N1u) set the upper tier's beta_hi, rk_hi
        if "beta_max" in kw:
            beta_hi = kw.pop("beta_max")
        if "rk" in kw:
            rk_hi = kw.pop("rk")
        _check_keywords(kw, self.full.N1u)
        if low not in ("exact", "wide"):
            raise ValueError("low must be 'exact' or 'wide'")
        use_low = int(Lswitch) > 2
        Lswitch = min(int(Lswitch), Lmax) if use_low else 0
        info = self.info = {}
        t0 = time.time()

        def run(**k):
            r = self.full.N1u(clpp, Lpmax=Lp, Lsplit=Lsplit, matrix=matrix, verbose=verbose, **{**kw, **k})
            return r[1] if matrix else r

        if use_low and Lswitch == Lmax:
            # Every multipole 0..Lmax is covered by the low-L tier; skip the truncated upper pass
            if low == "exact":
                rlow = self.full.N1u_lowL(clpp, Lmax, Lpmax=Lp, matrix=True, Lmin=0)[1]
                res = rlow if matrix else rlow @ clpp[:Lp + 1]
            else:
                res = run(beta_max=beta_wide, rk=rk_wide, Lmax=Lmax)
            info["t_low"] = time.time() - t0
            info["t_high"] = 0.0
            info["t_total"] = info["t_low"]
            return (res @ clpp[:Lp + 1], res) if matrix else res

        if self.full.lmax < 1000 and beta_hi == DEFAULT_BETA_HI:
            warnings.warn(f"the default truncation angles of LensingBiases.N1u are for lmax >~ 2000, not lmax = "
                          f"{self.full.lmax}: scale beta_hi and rk_hi (and beta_wide, rk_wide with low='wide') up by "
                          "about 2000 / lmax, or check against a wider run", stacklevel=2)
        res = run(beta_max=beta_hi, rk=rk_hi, Lmax=Lmax)
        info["t_high"] = time.time() - t0
        if use_low:
            t1 = time.time()
            if low == "exact":
                rlow = self.full.N1u_lowL(clpp, Lswitch, Lpmax=Lp, matrix=True, Lmin=0)[1]
                if not matrix:
                    rlow = rlow @ clpp[:Lp + 1]
            else:
                rlow = run(beta_max=beta_wide, rk=rk_wide, Lmax=Lswitch)
            info["t_low"] = time.time() - t1
            cl = clpp[:Lp + 1]
            a, b = (rlow[Lswitch] @ cl, res[Lswitch] @ cl) if matrix else (rlow[Lswitch], res[Lswitch])
            m = complex(b / a - 1) if a != 0 else complex("nan")
            info["mismatch"] = m.real if m.imag == 0 else m        # complex only for a complex cross N1
            res[:Lswitch + 1] = rlow[:Lswitch + 1]     # rows 0..Lswitch exact, whatever Lmax
        info["t_total"] = time.time() - t0
        if matrix:
            return res @ clpp[:Lp + 1], res
        return res

    def N1u_flat(self, clpp, matrix=False, Lswitch=30, Lpmax=None, Lmax=None, **kw):
        """Unnormalized N1 for L = 0..Lmax (and its matrix) from the flat-sky two-centre method (FlatSkyBiases.N1u,
        with the same truncations as the full sky; keywords go there, beta_hi and rk_hi as beta_max and rk), with the multipoles up to Lswitch from the
        exact full-sky rows of FullSkyBiases.N1u_lowL (Lswitch <= 2: flat sky at all L).  The flat-sky N1 is
        24% (T) to 48% (EB) high at L = 2 and 1-2% at L = 10 for lmax = 3000, from the curvature of the sky; at
        L >= 30 it is within about 0.3% of the full sky.  self.info["mismatch"]: the relative difference of the two at
        L = Lswitch.  The flat-sky normalization is self.flat.response."""
        Lmax = self.Lmax if Lmax is None else min(int(Lmax), self.Lmax)
        Lp = lens_lmax(clpp, Lpmax, self.full.lmax)
        clpp = np.asarray(clpp, dtype=float)
        for a, b in (("beta_hi", "beta_max"), ("rk_hi", "rk")):          # the names of N1u
            if a in kw:
                kw[b] = kw.pop(a)
        _check_keywords(kw, self.flat.N1u, twocentre.n1u)
        sw = int(Lswitch)
        t0 = time.time()
        if sw > 2 and Lmax <= sw:
            # Every multipole 0..Lmax is covered by exact full-sky rows; skip the flat-sky pass
            rlow = self.full.N1u_lowL(clpp, Lmax, Lpmax=Lp, matrix=matrix, Lmin=0)
            self.info = {"t_flat": 0.0, "t_low": time.time() - t0, "t_total": time.time() - t0}
            return (np.real_if_close(rlow[0]), np.real_if_close(rlow[1])) if matrix else np.real_if_close(rlow)
        fkw = dict(kw)
        if sw >= 30:
            fkw["Lswitch"] = 0    # L <= 30 are replaced by exact full-sky rows below; skip flat N1u_points
            fkw["_Lmin"] = sw     # (and its multipoles below)
        res = self.flat.N1u(clpp, matrix=matrix, Lmax=Lmax, Lpmax=Lp, **fkw)
        info = self.info = {"t_flat": time.time() - t0}
        if sw <= 2:
            return res
        t1 = time.time()
        rlow = self.full.N1u_lowL(clpp, sw, Lpmax=Lp, matrix=matrix, Lmin=0)
        info["t_low"] = time.time() - t1
        cl = clpp[:Lp + 1]
        if matrix:
            mat, mlow = res[1], rlow[1]
            a, b = mlow[sw] @ cl, mat[sw] @ cl
            mat = np.array(mat, dtype=np.result_type(mat, mlow))
            mat[:sw + 1] = mlow[:sw + 1]
            out = (np.real_if_close(mat @ cl), np.real_if_close(mat))
        else:
            a, b = rlow[sw], res[sw]
            res = np.array(res, dtype=np.result_type(res, rlow))
            res[:sw + 1] = rlow[:sw + 1]
            out = np.real_if_close(res)
        m = complex(b / a - 1) if a != 0 else complex("nan")
        info["mismatch"] = m.real if m.imag == 0 else m
        info["t_total"] = time.time() - t0
        return out
