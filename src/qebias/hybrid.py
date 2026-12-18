"""
Response, N0 and N1 (with its matrix dN1_L / dC^phiphi_L') of quadratic estimators on the full sky at all
multipoles, and the flat-sky N1 at all multipoles for comparison.

The full-sky N1 (FullSkyBiases.N1u) is exact when the two estimator points are taken at every separation and the lens
position over the whole sphere.  Truncated where that is harmless it costs no more than a flat-sky calculation, so
the flat sky is not used for it.  In the plane (L, L') of estimator and lens multipoles (defaults in brackets):

  lens position:  L' <= Lsplit [100]  whole sphere: the response to the lowest lens multipoles is a cancellation
                                      over the whole kernel (and the flat sky is 2% wrong for L' < 15 at every L);
                  L' >  Lsplit        a cap of radius beta/2 + rk about the midpoint of the pair;
  separation:     L >= Lswitch [30]   beta <= beta_hi [8 deg], rk = rk_hi [6 deg];
  low L:          L <  Lswitch        N1 is a cancellation in the separation (N1u ~ L^2), so it is not truncated:
                                      exact rows from FullSkyBiases.N1u_lowL (default; cost ~ Lswitch^2 lmax^2), or
                                      (low="wide") a second run with beta <= beta_wide [30 deg], rk = rk_wide [12 deg].

The matrix comes from the same passes.  With low="wide" its elements for L' near twice the largest CMB multipole at
low L are the least accurate (a few per cent of the largest element of the row, from the truncation of the separation).
"""
import time
import warnings

import numpy as np
from scipy.interpolate import CubicSpline

from .estimators import lens_lmax
from .fullsky import FullSkyBiases
from .flatsky import FlatSkyBiases


DEFAULT_BETA_HI, DEFAULT_RK_HI = np.radians(8.0), np.radians(6.0)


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
        self.flat = FlatSkyBiases(x, y, Ctot, Cresp, Cperp=Cperp)
        self.Lmax = self.full.Lmax
        self.same = x is y
        self._autos = [self.full] if self.same else [
            FullSkyBiases(e, e, Ctot, Cresp, Lmax, Cperp=Cperp, Clen=Clen) for e in (x, y)]
        self.info = {}

    def response(self, est=None, curl=None, field=None):
        return self.full.response(est, curl, field)

    def N0u(self):
        return self.full.N0u()

    def N1u(self, clpp, matrix=False, Lswitch=30, beta_hi=DEFAULT_BETA_HI, beta_wide=np.radians(30.0), Lsplit=100,
            rk_hi=DEFAULT_RK_HI, rk_wide=np.radians(12.0), Lpmax=None, Lmax=None, verbose=False, low="exact", **kw):
        """Unnormalized full-sky N1 for L = 0..Lmax (complex in general), and with matrix=True also the
        (Lmax + 1, Lpmax + 1) array of its derivative with respect to C^phiphi_L'.

        Lswitch: multipoles below it come from the exact rows of FullSkyBiases.N1u_lowL (low="exact", cost growing as
        Lswitch^2), or with low="wide" from a second run with separations up to beta_wide and the cap margin rk_wide;
        the others use beta_hi and rk_hi (Lswitch <= 2: one pass).  Lsplit: lens multipoles analysed on the whole
        sphere.  Lmax: largest estimator multipole wanted (default self.Lmax).
        Other keywords go to FullSkyBiases.N1u.  self.info holds the timings and `mismatch`, the relative difference of
        the two tiers at L = Lswitch (a measure of the truncation error of the upper tier there; nan if N1 vanishes
        there).

        The default angles are for CMB multipoles to lmax ~ 2000 or more: the kernels are narrower for larger
        lmax, and the angles needed scale roughly as 1/lmax (at lmax = 150, beta_hi = 8 deg is 5% wrong at L = 30).
        A sharp cut of the filtered weights where the signal to noise is still high (at lmin, or at lmax) makes the
        kernels ring, which needs the wide run at low L (Lswitch = 2 is only safe for weights that go smoothly to
        zero at both ends; see fullsky_biases.tex, Sec. IV.B)."""
        clpp = np.asarray(clpp, dtype=float)
        Lmax = self.Lmax if Lmax is None else min(int(Lmax), self.Lmax)
        Lp = lens_lmax(clpp, Lpmax, self.full.lmax)
        if low not in ("exact", "wide"):
            raise ValueError("low must be 'exact' or 'wide'")
        use_low = int(Lswitch) > 2
        Lswitch = min(int(Lswitch), Lmax) if use_low else 0
        info = self.info = {}
        t0 = time.time()

        def run(**k):
            r = self.full.N1u(clpp, Lpmax=Lp, Lsplit=Lsplit, matrix=matrix, verbose=verbose, **{**kw, **k})
            return r[1] if matrix else r

        if low == "exact" and use_low and Lswitch == Lmax:
            # Every multipole 0..Lmax is covered by exact rows; skip the truncated upper pass
            rlow = self.full.N1u_lowL(clpp, Lmax, Lpmax=Lp, matrix=True, Lmin=0)[1]
            info["t_low"] = time.time() - t0
            info["t_high"] = 0.0
            info["t_total"] = info["t_low"]
            res = rlow if matrix else rlow @ clpp[:Lp + 1]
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
            res[:Lswitch] = rlow[:Lswitch]
        info["t_total"] = time.time() - t0
        if matrix:
            return res @ clpp[:Lp + 1], res
        return res

    def N1u_flat(self, clpp, matrix=False, Lpmax=None, dl=5.0, nodes=None):
        """Unnormalized flat-sky N1 for L = 0..Lmax (and its matrix): FlatSkyBiases.N1u at nodes in L
        (default: 8 below L = 20, then l_nodes; about 60 to L = 2000), interpolated in log L in units of the
        full-sky N0, which carries the steep dependence on L (multipoles where that N0 vanishes are skipped and
        set to zero).  L < 2 is not computed.  The flat-sky normalization is self.flat.response."""
        clpp = np.asarray(clpp, dtype=float)
        Lmax = self.Lmax
        if nodes is None:
            nodes = np.unique(np.concatenate([[2, 3, 4, 6, 8, 11, 15, 20], l_nodes(20, Lmax)]))
        nodes = np.asarray(nodes, dtype=int)
        nodes = np.unique(np.append(nodes[(nodes >= 1) & (nodes <= Lmax)], Lmax))
        t0 = time.time()
        n1, mat = self.flat.N1u(nodes, clpp, dl=dl, Lpmax=Lpmax, matrix=True)
        scale = np.ones(Lmax + 1)
        for bf in self._autos:
            scale = scale * np.abs(bf.N0u().real)
        scale = scale ** (1.0 if self.same else 0.5)
        self.info = dict(t_flat=time.time() - t0, nodes=nodes)
        good = np.isfinite(scale) & (scale > 0)
        L = np.arange(2, Lmax + 1)
        L = L[good[L]]
        ok = good[nodes]

        def interp(v):
            """v at the nodes (first axis) -> out at all L, interpolated in log L in units of scale"""
            out = np.zeros((Lmax + 1,) + v.shape[1:], complex)
            r = v[ok] / scale[nodes[ok]].reshape((-1,) + (1,) * (v.ndim - 1))
            if ok.sum() >= 2:
                f = CubicSpline(np.log(nodes[ok]), r)(np.log(L))
            elif ok.sum() == 1:
                f = np.repeat(r, len(L), axis=0)
            else:
                return out
            out[L] = f * scale[L].reshape((-1,) + (1,) * (v.ndim - 1))
            return out

        if matrix:
            out = interp(mat)
            return out @ clpp[:mat.shape[1]], out
        return interp(n1)
