"""
Flat-sky response, N0 and N1 of the same estimators (estimators.Estimator) as fullsky.FullSkyBiases, for comparison and for the
multipoles where the sky curvature does not matter.

Conventions: the flat-sky harmonic of spin s is  _sE_l(n) = i^{-s} exp(i s phi_l) exp(i l.n)  (the limit of sY_lm),
sky components _bX(n) = int d^2l/(2pi)^2 X_b(l) _bE_l(n), <X_b(l) conj(X_c(l'))> = (2pi)^2 delta C^{bc}_l, and a
full-sky multipole l is the wavenumber |l| = l + shift (shift = 1/2): spectra are interpolated linearly, and a
spectrum that is cut covers [l_first, l_last + 1) in |l|.  The response and N0 are integrated with panels that break at
these edges (_direct); on the Cartesian grid of N1u_points the edges are smoothed over one grid cell (the fraction of the
cell, of width dl in |l|, inside the band) so that the sums converge quickly.

For the estimator multipole L (along x) the estimator is  xbar(L) = int d^2l1/(2pi)^2 G^{bb'}(l1) X_b(l1) X_b'(l2),
l2 = L - l1,  G^{bb'} = sum_terms h(L) exp(i (s_A phi_1 + s_B phi_2)) W^b_A(l1) W^b'_B(l2).
The first-order response of the sky covariance to a lens phi(L'), L' = l1 - l3, is
  <X_b(l1) conj(X_c(l3))> = phi(L') L'.[ l1 C^{bc}(l1) u_c(l1) conj(u_c(l3)) - u_b(l1) conj(l3 C^{cb}(l3) u_b(l3)) ],
u_b(l) = exp(-i b phi_l), so that N1 at fixed L is a sum of products (function of l1) x (function of l3) x
L'_i L'_j C^phiphi(|l1 - l3|): correlations evaluated with FFTs on a grid in q = l1 - L/2 (the reflection
l1 <-> l2 is then q -> -q).  Symmetrizing G in its two legs drops V2 and the second pairing, combining Z_01 + Z_10
leaves 6 FFTs per sky-component pair, and spin-conjugation symmetry halves the non-self-conjugate pairs and uses real
FFTs for (0, 0): 6 real FFTs for T, 12 complex for EB, 6 real + 24 complex for TEB (for any number of estimator terms),
with a general fallback for estimators without spin-conjugation symmetry.
"""
import ctypes
import functools
import itertools
import time

import ducc0
import numpy as np
from scipy.interpolate import BSpline, CubicSpline, make_interp_spline
from scipy.sparse.linalg import spsolve

from .. import config
from ..estimators import (
    COMPS,
    MODULATIONS,
    _check_field,
    _cov_blocks,
    _data_cov_maps,
    _is_source,
    _output_lmax,
    _source_profile,
    cov_to_spin,
    lens_lmax,
)
from ..fullsky._clib import lib as _clib
from ..fullsky.biases import _spin_blocks
from ..wigner import gl_unit

NEG = [0, 2, 1]          # index of the component -b

_leggauss = functools.lru_cache(maxsize=None)(gl_unit)


def _check_Ls(Ls):
    """Validate and convert multipole list/array Ls to a 1D non-negative integer array."""
    arr = np.atleast_1d(Ls)
    if arr.ndim != 1:
        raise ValueError("multipoles Ls must be a 1D sequence of integers")
    if arr.size == 0:
        return np.zeros(0, dtype=int)
    if np.issubdtype(arr.dtype, np.floating) and not np.all(arr == np.floor(arr)):
        raise ValueError("multipoles Ls must be integers")
    out = arr.astype(int)
    if np.any(out < 0):
        raise ValueError("multipoles Ls must be non-negative")
    return out


def _refl2d(a, out=None):
    """Fast reflection a[..., -kx % n, -ky % n] along the last two axes without np.roll."""
    if out is None:
        out = np.empty_like(a)
    out[..., 0, 0] = a[..., 0, 0]
    out[..., 0, 1:] = a[..., 0, :0:-1]
    out[..., 1:, 0] = a[..., :0:-1, 0]
    out[..., 1:, 1:] = a[..., :0:-1, :0:-1]
    return out


def _spin_conj_sign(G, neg_act, tol=1e-11):
    """If G[neg_act][:, neg_act] == sigma * conj(G) with sigma in (+1, -1), return sigma; else None."""
    if neg_act is None:
        return None
    sc = np.max(np.abs(G), initial=0.0)
    if sc == 0.0:
        return 1
    Gc = np.conj(G)
    Gf = G[neg_act][:, neg_act]
    if np.max(np.abs(Gf - Gc)) <= tol * sc:
        return 1
    if np.max(np.abs(Gf + Gc)) <= tol * sc:
        return -1
    return None


class FlatSkyBiases:
    """x, y: estimators.Estimator; Ctot, Cresp: (lmax + 1, 3, 3) TEB matrices, as FullSkyBiases (also for several data maps); Cperp: optional TEB
    matrix of the perpendicular gradient spectra (spectra.matrices), used with Cresp in the lens response; Lmax: largest
    multipole of N1u (default 2 lmax, or the end of the weights h_L); Clen: TEB matrix of the lensed spectra, for the linear responses to the
    modulation fields (response(field=...))."""

    def __init__(self, x, y, Ctot, Cresp, shift=0.5, nthreads=None, Cperp=None, Lmax=None, Clen=None):
        self.x, self.y = x, y
        if x.lmax != y.lmax:
            raise ValueError("the two estimators must have the same lmax (pad the filter with zeros)")
        self.lmax = x.lmax
        self.Lmax = _output_lmax(self.lmax, x, y) if Lmax is None else int(Lmax)
        self.info = {}
        self._kernels = None
        Cb = _cov_blocks(Ctot, x, y)
        for name, arr in (("Ctot", Cb[0][0]), ("Cresp", Cresp), ("Cperp", Cperp), ("Clen", Clen)):
            if arr is not None and len(arr) < self.lmax + 1:
                raise ValueError(f"{name} ends at {len(arr) - 1} < lmax = {self.lmax}")
        pad = lambda a: np.concatenate([a, np.zeros((1,) + a.shape[1:], a.dtype)])
        self._Ctot_teb = np.asarray(Ctot)[..., :self.lmax + 1, :, :]
        self.Ct = _spin_blocks(Cb, self.lmax, pad)
        self.Cg = pad(cov_to_spin(np.asarray(Cresp)[:self.lmax + 1]))
        self.Cp = None if Cperp is None or not np.any(Cperp) else pad(cov_to_spin(np.asarray(Cperp)[:self.lmax + 1]))
        self.Cl = None if Clen is None else pad(cov_to_spin(np.asarray(Clen)[:self.lmax + 1]))
        self.shift = shift
        self._nt = nthreads
        # sky components that enter (those with a nonzero weight in some leg)
        self.act = self._active(x, y)

    @property
    def nt(self):
        return self._nt or config.NTHREADS

    @staticmethod
    def _active(*ests):
        return sorted({COMPS.index(b) for est in ests for t in est.terms for leg in (t.A, t.B)
                       for b, w in est.cW(leg).items() if np.any(w != 0)})

    @staticmethod
    def _groups(est):
        """Terms grouped by the bands [first, last] of nonzero weight of the sky components of their two legs:
        list of (terms, bands of leg A, bands of leg B, data map of A, data map of B), bands a dict component index ->
        (first, last)."""
        def bands(leg):
            out = {}
            for b, w in est.cW(leg).items():
                nz = np.flatnonzero(w)
                if len(nz):
                    out[COMPS.index(b)] = (int(nz[0]), int(nz[-1]))
            return out
        groups = {}
        for t in est.terms:
            bA, bB = bands(t.A), bands(t.B)
            key = (tuple(sorted(bA.items())), tuple(sorted(bB.items())), t.A.data, t.B.data)
            groups.setdefault(key, ([], bA, bB, t.A.data, t.B.data))[0].append(t)
        return list(groups.values())

    @staticmethod
    def _cover(i0, i1, p):
        """Fraction of the cell of width w about each point that lies in the band [i0 - 1/2, i1 + 1/2] (w = 0: points
        of a quadrature that has breaks at the band edges, inside or outside)."""
        t, w = p["t"], p["w"]
        if w == 0:
            return ((t > i0 - 0.5) & (t < i1 + 0.5)).astype(float)
        return np.clip(np.minimum(t + w / 2, i1 + 0.5) - np.maximum(t - w / 2, i0 - 0.5), 0, None) / w

    # ---- geometry for one L --------------------------------------------------------------------
    def _points(self, L, dl, n):
        """Grid q = dl * integers (n x n, FFT ordering); points where both l1 = L/2 + q and l2 = L/2 - q are within
        the band.  Returns flat indices and, for l1 and l2: components, interpolation index and weight, phase."""
        k = np.fft.fftfreq(n, 1.0 / n) * dl
        # |q| = |l1 - l2| / 2 is in the band too, so only these rows and columns of the grid can have points
        sel = np.flatnonzero(np.abs(k) < self.lmax + 0.5 + dl / 2 + self.shift)
        qx, qy = np.meshgrid(k[sel], k[sel], indexing="ij")
        Lf = L + self.shift
        out = []
        ok = None
        for sgn in (1, -1):
            lx, ly = Lf / 2 + sgn * qx, sgn * qy
            r = np.hypot(lx, ly)
            t = r - self.shift
            good = (t > -1) & (t < self.lmax + 0.5 + dl / 2)
            ok = good if ok is None else ok & good
            out.append((lx, ly, r, t))
        inside = np.flatnonzero(ok)
        res = []
        for lx, ly, r, t in out:
            lx, ly, r, t = lx.ravel()[inside], ly.ravel()[inside], r.ravel()[inside], t.ravel()[inside]
            e = np.where(r > 0, (lx + 1j * ly) / np.where(r > 0, r, 1.0), 1.0)
            res.append(dict(x=lx, y=ly, t=t, w=dl, e=e))
        i, j = np.divmod(inside, max(len(sel), 1))
        return sel[i] * n + sel[j], res[0], res[1]

    @classmethod
    def _at(cls, a, p, cut=True):
        """Spectrum a (index = multipole) at the points p.
        cut=True (filters and leg weights): linear interpolation inside the band [i0, i1] of nonzero values,
        continued by the edge values, times the coverage of the cell by [i0 - 1/2, i1 + 1/2];
        cut="cont": the same without the coverage factor;
        cut=False (spectra): plain linear interpolation, continued by the last value beyond the end of a."""
        t = p["t"]
        if not cut:
            n = len(a) - 2                                     # a ends with one padding zero
            tc = np.clip(t, 0, n)
            i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
            f = tc - i
            return a[i] * (1 - f) + a[np.minimum(i + 1, n)] * f
        nz = np.flatnonzero(a)
        if len(nz) == 0:
            return np.zeros(len(t), a.dtype)
        i0, i1 = nz[0], nz[-1]
        tc = np.clip(t, i0, i1)
        i = np.minimum(np.floor(tc).astype(np.int64), max(i1 - 1, i0))
        f = tc - i
        v = a[i] * (1 - f) + a[np.minimum(i + 1, i1)] * f
        return v if cut == "cont" else v * cls._cover(i0, i1, p)

    def _G(self, est, L, p1, p2, cut=True, act=None, terms=None):
        """G^{bb'} at the grid points: array (na, na, npts) over the components act (default self.act); h at the
        integer multipole L; terms: a subset of est.terms (default all); cut as in _at."""
        act = self.act if act is None else act
        na = len(act)
        npts = len(p1["x"])
        G = np.zeros((na, na, npts), complex)
        act_idx = {b: i for i, b in enumerate(act)}
        padz = lambda a: np.concatenate([a, [0.0]])
        cache = {}
        band_cache = {}
        ep_cache = ({}, {})

        def at_fast(w, p, tag):
            if not cut:
                return self._at(padz(w), p, cut=False)
            nz = np.flatnonzero(w)
            if len(nz) == 0:
                return np.zeros(npts, w.dtype)
            i0, i1 = int(nz[0]), int(nz[-1])
            bkey = (tag, i0, i1)
            if bkey not in band_cache:
                tc = np.clip(p["t"], i0, i1)
                i = np.minimum(np.floor(tc).astype(np.int64), max(i1 - 1, i0))
                f = tc - i
                cov = None if cut == "cont" else self._cover(i0, i1, p)
                band_cache[bkey] = (i, np.minimum(i + 1, i1), f, cov)
            i, i1p, f, cov = band_cache[bkey]
            v = w[i] * (1.0 - f) + w[i1p] * f
            return v if cov is None else v * cov

        def epow(p, tag, s):
            # (no recursion: a self-referencing closure would keep the cached arrays alive until a gc pass)
            c = ep_cache[tag]
            if s not in c:
                if s == 0:
                    c[s] = np.ones(npts, complex)
                else:
                    b = p["e"] if s > 0 else np.conj(p["e"])
                    r = b
                    for _ in range(abs(s) - 1):
                        r = r * b
                    c[s] = r
            return c[s]

        def W(leg, p, tag):
            key = (id(leg), tag)
            if key not in cache:
                cache[key] = {act_idx[COMPS.index(b)]: at_fast(w, p, tag)
                              for b, w in est.cW(leg).items() if COMPS.index(b) in act_idx}
            return cache[key]

        for t in (est.terms if terms is None else terms):
            if L >= len(t.h) or t.h[L] == 0:
                continue
            ph = t.h[L] * epow(p1, 0, t.A.s) * epow(p2, 1, t.B.s)
            WA, WB = W(t.A, p1, 0), W(t.B, p2, 1)
            for ib, wa in WA.items():
                pwa = ph * wa
                for ibp, wb in WB.items():
                    G[ib, ibp] += pwa * wb
        return G

    def _C(self, C, p, act=None):
        """Spectra matrix at the points p, restricted to the active components: (na, na, npts)."""
        act = self.act if act is None else act
        na = len(act)
        npts = len(p["x"])
        out = np.zeros((na, na, npts), complex)
        n = len(C) - 2                                     # C ends with one padding zero
        tc = np.clip(p["t"], 0, n)
        i = np.minimum(np.floor(tc).astype(np.int64), max(n - 1, 0))
        i1 = np.minimum(i + 1, n)
        f = tc - i
        f1 = 1.0 - f
        done = {}
        for ib, b in enumerate(act):
            for ic, c in enumerate(act):
                s = C[:, b, c]
                if not np.any(s != 0):
                    continue
                key = s.tobytes()
                if key not in done:
                    done[key] = s[i] * f1 + s[i1] * f
                out[ib, ic] = done[key]
        return out

    # ---- response and N0 -------------------------------------------------------------------------
    def _direct(self, L, dl, *ests):
        """Quadrature points of int d^2l1 for the estimators ests, and their weights: (wt, p1, p2), the second half of
        the points being the first with l1 and l2 exchanged.  The half plane |l1| < |l2| is integrated in polar
        coordinates about l1 = 0, with Gauss-Legendre panels in |l1| and in the angle that break wherever |l1| or |l2|
        crosses a band edge of a filter: the sharp cuts are exact and the lowest multipoles, which dominate some
        responses (TT for amp and tau), are resolved.  dl: radial spacing (finer below |l1| = 32 dl)."""
        Lf = L + self.shift
        edges = set()
        for est in ests:
            for _, bA, bB, _, _ in self._groups(est):
                for i0, i1 in (*bA.values(), *bB.values()):
                    edges.update((max(i0 - 0.5 + self.shift, 0.0), i1 + 0.5 + self.shift))
        edges = np.array(sorted(edges))
        none = dict(x=np.zeros(0), y=np.zeros(0), t=np.zeros(0), w=0, e=np.zeros(0, complex))
        if len(edges) == 0 or edges[-1] <= max(edges[0], abs(Lf) / 2):
            return np.zeros(0), none, none
        r0, r1 = edges[0], edges[-1]
        # radii where the angles of the breaks appear or disappear, the first multipoles (the spectra are steep, with
        # kinks there) and then a geometric sequence for the resolution
        br = np.concatenate([edges, np.abs(edges - Lf), [Lf / 2], np.arange(17) + self.shift,
                             2.0 ** np.arange(5, np.log2(max(r1, 32)))])
        br = np.unique(br[(br >= r0) & (br <= r1)])
        br = br[np.concatenate([[True], np.diff(br) > 1e-9 * r1])]
        rs, wr = [], []
        for a, b in itertools.pairwise(br):
            u, wu = _leggauss(4 + 4 * int(np.ceil(0.35 * (b - a) / min(dl, max(0.5, a / 32)))))
            u, wu = (1 + u) / 2, wu / 2
            rs.append(a + (b - a) * u ** 2 * (3 - 2 * u))      # the angles start as square roots at the breaks
            wr.append(wu * (b - a) * 6 * u * (1 - u))
        rs, wr = np.concatenate(rs), np.concatenate(wr)
        # angles where |l2| = |l1| and where |l2| is at an edge; |l2| increases with the angle
        c = (rs ** 2 + Lf ** 2 - np.maximum(edges[:, None], rs) ** 2) / np.maximum(2 * rs * Lf, 1e-300)
        ph = np.arccos(np.clip(c, -1, 1))
        ph = np.concatenate([np.arccos(np.clip(Lf / (2 * rs), -1, 1))[None], ph])     # (|l2| <= edges[-1]: the last)
        x, y, w = [], [], []
        for k in range(len(ph) - 1):
            a, d = ph[k], ph[k + 1] - ph[k]
            l2 = [np.sqrt(np.maximum(rs ** 2 + Lf ** 2 - 2 * rs * Lf * np.cos(q), 0)) for q in (ph[k], ph[k + 1])]
            num = 8 + 8 * np.ceil((l2[1] - l2[0]) / (32 * dl)).astype(int)
            for m in np.unique(num[d > 1e-12]):
                i = np.flatnonzero((num == m) & (d > 1e-12))
                u, wu = _leggauss(int(m))
                q = a[i, None] + d[i, None] * (1 + u) / 2
                x.append((rs[i, None] * np.cos(q)).ravel())
                y.append((rs[i, None] * np.sin(q)).ravel())
                w.append((d[i, None] * wu / 2 * (wr[i] * rs[i])[:, None]).ravel())
        if not x:
            return np.zeros(0), none, none
        x, y, w = np.concatenate(x), np.concatenate(y), np.concatenate(w)
        x, y, w = np.concatenate([x, x]), np.concatenate([y, -y]), np.concatenate([w, w])
        res = []
        for lx, ly in ((x, y), (Lf - x, -y)):
            r = np.hypot(lx, ly)
            res.append((lx, ly, r - self.shift, np.where(r > 0, (lx + 1j * ly) / np.where(r > 0, r, 1.0), 1.0)))
        p1, p2 = (dict(zip("xyte", (np.concatenate([a, b]) for a, b in zip(res[i], res[1 - i]))), w=0)
                  for i in (0, 1))
        return np.concatenate([w, w]), p1, p2

    def response(self, Ls, est=None, curl=None, field=None, dl=4.0):
        """Response of est (default x; the same lmax) at the integer multipoles Ls to phi (curl=False), to the curl potential
        (curl=True), or otherwise to `field` (estimators.FIELDS; default est.field), as FullSkyBiases.response:
        non-perturbative in the lenses with Cresp and Cperp; linear for the modulations delta _sX = m_s x _sX (with
        the lensed spectra Clen) and the source power (delta <T(n) T(n')> = S(n) delta(n, n')).  A field other than
        the estimator's own gives the cross-response used for bias hardening.  dl: spacing of the radial nodes; the
        default is converged to better than 1e-4 (a few 1e-4 at L < 10)."""
        est = est or self.x
        if est.lmax != self.lmax:
            raise ValueError(f"est has lmax = {est.lmax}, not {self.lmax} (estimators.pad extends it with zeros)")
        Ls = self._check_out(Ls, est)
        if curl is not None:
            if field is not None and field != ("curl" if curl else "lens"):
                raise ValueError(f"curl={curl} with field={field!r}")
            field = "curl" if curl else "lens"
        field = field or getattr(est, "field", None) or "lens"
        _check_field(field)
        if field not in ("lens", "curl"):
            return self._response_linear(Ls, est, field, dl)
        curl = field == "curl"
        act = self.act if est is self.x or est is self.y else self._active(est)
        out = np.zeros(len(Ls), complex)
        for k, L in enumerate(Ls):
            wt, p1, p2 = self._direct(L, dl, est)
            G = self._G(est, L, p1, p2, act=act) * wt
            e12 = p1["e"] * np.conj(p2["e"])                    # exp(i (phi_1 - phi_2))
            # Lhat.l for phi and Lhat_rot.l for the curl, Lhat_rot = (0, 1); the perpendicular spectra come with
            # Lhat.l_perp, l_perp = (-l_y, l_x)
            a1, a2 = (p1["y"], p2["y"]) if curl else (p1["x"], p2["x"])
            b1, b2 = (p1["x"], p2["x"]) if curl else (-p1["y"], -p2["y"])
            tot = 0.0
            for ib, b in enumerate(act):
                for ibp, bp in enumerate(act):
                    if not np.any(G[ib, ibp]):
                        continue
                    r1, r2 = 0.0, 0.0
                    for C, u1, u2 in ((self.Cg, a1, a2), (self.Cp, b1, b2)):
                        c = None if C is None else C[:, b, NEG[bp]]
                        if c is not None and np.any(c):
                            r1 = r1 + u1 * self._at(c, p1, cut=False)
                            r2 = r2 + u2 * self._at(c, p2, cut=False)
                    f = r1 * e12 ** COMPS[bp] + r2 * e12 ** (-COMPS[b])
                    tot += np.sum(G[ib, ibp] * f)
            out[k] = (L + self.shift) * tot / (2 * np.pi) ** 2
        return out

    def _response_linear(self, Ls, est, field, dl):
        """Linear responses: delta <X_b(l1) X_b'(l2)> = m_{s_b'} C^{b,-b'}(l1) e12^{s_b'} + m_{s_b} C^{b,-b'}(l2)
        e12^{-s_b} per unit modulation x(L), L = l1 + l2 (the lensing response with L.l_j replaced by m_s), and 1
        for TT per unit source power."""
        src = _is_source(field)
        u = np.append(_source_profile(field, self.lmax), 0.0) if src else None
        if not src and self.Cl is None:
            raise ValueError(f"the response to {field} needs the lensed spectra: FlatSkyBiases(..., Clen=...)")
        act = self.act if est is self.x or est is self.y else self._active(est)
        out = np.zeros(len(Ls), complex)
        for k, L in enumerate(Ls):
            wt, p1, p2 = self._direct(L, dl, est)
            G = self._G(est, L, p1, p2, act=act) * wt
            tot = 0.0
            if src:
                if 0 in act:
                    tot = np.sum(G[act.index(0), act.index(0)] * self._at(u, p1, cut=False) * self._at(u, p2, cut=False))
            else:
                m = MODULATIONS[field]
                e12 = p1["e"] * np.conj(p2["e"])
                for ib, b in enumerate(act):
                    for ibp, bp in enumerate(act):
                        c = self.Cl[:, b, NEG[bp]]
                        if not np.any(G[ib, ibp]) or not np.any(c):
                            continue
                        sb, sbp = COMPS[b], COMPS[bp]
                        f = (m[sbp] * self._at(c, p1, cut=False) * e12 ** sbp
                             + m[sb] * self._at(c, p2, cut=False) * e12 ** (-sb))
                        tot += np.sum(G[ib, ibp] * f)
            out[k] = tot / (2 * np.pi) ** 2
        return out

    def _check_out(self, Ls, *ests):
        """_check_Ls, refusing multipoles (up to 2 lmax) beyond the end of the weights h_L of an estimator."""
        Ls = _check_Ls(Ls)
        end = _output_lmax(self.lmax, *ests)
        if np.any((Ls > end) & (Ls <= 2 * self.lmax)):
            raise ValueError(f"the estimator has weights only to L = {end}: build it with a larger Lmax")
        return Ls

    def N0u(self, Ls, dl=4.0):
        """Unnormalized Gaussian power of x and y at the integer multipoles Ls (dl as in response)."""
        Ls = self._check_out(Ls, self.x, self.y)
        out = np.zeros(len(Ls), complex)
        gx, gy = self._groups(self.x), self._groups(self.y)
        na = len(self.act)

        def cover(p, bx, by):
            """coverage of each cell by the intersection of the band of component b of a leg of x (bands bx) and
            that of component c of a leg of y (bands by): array (na, na, npts)"""
            K = np.zeros((na, na, len(p["t"])))
            for ib, b in enumerate(self.act):
                for ic, c in enumerate(self.act):
                    if b in bx and c in by:
                        i0, i1 = max(bx[b][0], by[c][0]), min(bx[b][1], by[c][1])
                        if i0 <= i1:
                            K[ib, ic] = self._cover(i0, i1, p)
            return K

        for k, L in enumerate(Ls):
            wt, p1, p2 = self._direct(L, dl, self.x, self.y)
            Cs = {}

            def cov(i, dx, dy):
                """spectra of the data map dx of x with dy of y at the points of l_i"""
                k_ = (i, id(self.Ct[dx][dy]))
                if k_ not in Cs:
                    Cs[k_] = self._C(self.Ct[dx][dy], p1 if i == 1 else p2)
                return Cs[k_]
            tot = 0.0
            # G_x C C G_y^* pairs a leg of x with a leg of y at each point: the band-edge coverage is that of the
            # intersection of their bands, applied to the spectra (the weights are continued past the edges); terms
            # are grouped by the bands of their legs (one group per estimator for the usual filters)
            G_x = [self._G(self.x, L, p1, p2, cut="cont", terms=g[0]) for g in gx]
            G_y = G_x if self.y is self.x else [self._G(self.y, L, p1, p2, cut="cont", terms=g[0]) for g in gy]
            for (_, Ax, Bx, iA, iB), Gx in zip(gx, G_x):
                Gx = Gx * wt
                for (_, Ay, By, jA, jB), Gy in zip(gy, G_y):
                    Gys = np.roll(Gy, len(wt) // 2, axis=-1)                  # G_y with l1 <-> l2
                    # sum G_x^{bb'} conj(G_y^{cc'}(q)) C^{bc}_1 C^{b'c'}_2: A_x meets A_y at l1, B_x meets B_y at l2
                    A = np.einsum("bcn,bdn->cdn", cov(1, iA, jA) * cover(p1, Ax, Ay), Gx)       # -> (c, b')
                    A = np.einsum("cdn,den->cen", A, cov(2, iB, jB) * cover(p2, Bx, By))        # -> (c, c')
                    tot += np.sum(A * np.conj(Gy))
                    # sum G_x^{bb'} conj(G_y^{cc'}(-q)) C^{bc'}_1 C^{b'c}_2: A_x meets B_y at l1, B_x meets A_y at l2
                    B = np.einsum("ben,bdn->edn", cov(1, iA, jB) * cover(p1, Ax, By), Gx)       # (c', b')
                    B = np.einsum("edn,dcn->ecn", B, cov(2, iB, jA) * cover(p2, Bx, Ay))        # (c', c)
                    tot += np.sum(B * np.conj(np.swapaxes(Gys, 0, 1)))
            out[k] = tot / (2 * np.pi) ** 2
        return out

    def RDN0u(self, Ls, cl_data, dl=1.0, cl_model=None):
        """Unnormalized flat-sky semi-analytic realization-dependent N0 at the multipoles Ls:
        N0u[Chat] - N0u[Chat - C] = N0u[Chat, C] + N0u[C, Chat] - N0u[C, C].  cl_data: measured data spectra
        (an (lmax + 1, 3, 3) TEB matrix or a dict of TT, EE, BB, TE and optionally TB, EB, each to one multipole
        beyond the cut of its fields or to lmax); cl_model: model covariance (same formats; default this instance's
        Ctot), as Reconstruction.RDN0.  dl: as in N0u, but unbinned measured spectra scatter between multipoles, which
        needs dl <~ 1 (with 10% of the sky, dl = 4 misses up to 1% of N0; smooth or binned spectra allow 4)."""
        C0 = self._Ctot_teb
        margin = 1                                    # the bands end half a multipole above the cut
        C = C0 if cl_model is None else _data_cov_maps(cl_model, self.x, self.y, C0, name="cl_model", margin=margin)
        Ch = _data_cov_maps(cl_data, self.x, self.y, C, margin=margin)
        z = np.zeros((self.lmax + 1, 3, 3))
        n_d = FlatSkyBiases(self.x, self.y, Ch, z, shift=self.shift, nthreads=self._nt, Lmax=self.Lmax).N0u(Ls, dl=dl)
        n_dd = FlatSkyBiases(self.x, self.y, Ch - C, z, shift=self.shift, nthreads=self._nt,
                             Lmax=self.Lmax).N0u(Ls, dl=dl)
        return n_d - n_dd

    # ---- N1 --------------------------------------------------------------------------------------
    def _n1_sym_info(self):
        """Precompute spin-conjugation symmetry info of the response spectra and pair partitions for N1u."""
        na = len(self.act)
        if na == 0 or not all(NEG[a] in self.act for a in self.act):
            return None, False, [], []
        neg_act = [self.act.index(NEG[a]) for a in self.act]

        def conj_ok(C):
            if C is None:
                return True
            Ca = C[:, self.act][:, :, self.act]
            sc = np.max(np.abs(Ca), initial=0.0)
            return sc == 0.0 or np.max(np.abs(Ca[:, neg_act][:, :, neg_act] - np.conj(Ca))) <= 1e-11 * sc

        c_conj = conj_ok(self.Cg) and conj_ok(self.Cp)
        self_pairs = [(c, d) for c in range(na) for d in range(na) if (neg_act[c], neg_act[d]) == (c, d)]
        canon_pairs = [(c, d) for c in range(na) for d in range(na) if (c, d) < (neg_act[c], neg_act[d])]
        return neg_act, c_conj, self_pairs, canon_pairs

    @staticmethod
    def _n1_groups(pairs, neg_act=None):
        """Group ordered pairs into self-contained transpose groups for V2 = refl(V1^T) evaluation.
        Each entry is (kind, list_of_pairs) with kind in ('conj_trans', 'self_trans', 'pair_trans', 'pair_conj')."""
        pset = set(pairs)
        done = set()
        groups = []
        for p in pairs:
            if p in done:
                continue
            c, d = p
            pt = (d, c)
            if neg_act is not None and pt == (neg_act[c], neg_act[d]):
                done.add(p)
                groups.append(("conj_trans", [p]))
            elif pt == p:
                done.add(p)
                groups.append(("self_trans", [p]))
            elif pt in pset:
                done.add(p)
                done.add(pt)
                groups.append(("pair_trans", [p, pt]))
            else:
                q = (neg_act[d], neg_act[c])
                done.add(p)
                done.add(q)
                groups.append(("pair_conj", [p, q]))
        return groups

    @staticmethod
    def _n1_fields(G, A1, A2, u1, u2, pairs):
        """Real-space fields (U, V1x, V1y, Z00, Z01+Z10, Z11) for each (c, d) in pairs, with G symmetrized."""
        na = G.shape[0]
        cs = sorted({c for c, _ in pairs})
        E1 = {}
        for c in cs:
            for d in range(na):
                e0 = A1[0, 0, c] * G[0, d]
                e1 = A1[1, 0, c] * G[0, d]
                for b in range(1, na):
                    e0 = e0 + A1[0, b, c] * G[b, d]
                    e1 = e1 + A1[1, b, c] * G[b, d]
                E1[(c, d)] = (e0, e1)
        out = {}
        for c, d in pairs:
            e0, e1 = E1[(c, d)]
            eb0, eb1 = E1[(c, 0)]
            a20, a21 = A2[0, 0, d], A2[1, 0, d]
            z0 = eb0 * a20
            z1 = eb0 * a21 + eb1 * a20
            z2 = eb1 * a21
            for b in range(1, na):
                eb0, eb1 = E1[(c, b)]
                a20, a21 = A2[0, b, d], A2[1, b, d]
                z0 = z0 + eb0 * a20
                z1 = z1 + eb0 * a21 + eb1 * a20
                z2 = z2 + eb1 * a21
            ph = u1[c] * u2[d]
            out[(c, d)] = (ph * G[c, d], ph * e0, ph * e1, ph * z0, ph * z1, ph * z2)
        return out

    @staticmethod
    def _accum_auto(T, fx, v20=None, v21=None, v2_w=1.0, conj_sig=None, nthreads=None):
        """Accumulate 4 Re(Z conj(U) - v2_w V1 conj(V2)) into real array T (3, ...).
        If conj_sig is +-1, uses V2 = conj_sig * conj(V1) directly (v20, v21 ignored)."""
        dp = ctypes.POINTER(ctypes.c_double)
        n = T[0].size

        def P(a, dt=np.complex128):
            # the C kernel reads flat contiguous buffers of n elements: refuse anything else rather than misread it
            if a.dtype != dt or not a.flags.c_contiguous or a.size != n:
                raise ValueError("_accum_auto needs C-contiguous arrays of matching size and dtype")
            return a.ctypes.data_as(dp)

        if v2_w != 0.0 and conj_sig is None and (v20 is None or v21 is None):
            raise ValueError("_accum_auto needs v20 and v21 unless conj_sig is given or v2_w = 0")
        nt = config.NTHREADS if nthreads is None else nthreads
        _clib().accum_auto_c(
            ctypes.c_int64(n), P(T[0], np.float64), P(T[1], np.float64), P(T[2], np.float64),
            P(fx[0]), P(fx[1]), P(fx[2]), P(fx[3]), P(fx[4]), P(fx[5]),
            None if v20 is None else P(v20), None if v21 is None else P(v21),
            ctypes.c_double(v2_w), ctypes.c_int(0 if conj_sig is None else int(conj_sig)),
            ctypes.c_int(nt))

    @staticmethod
    def _accum_cross(T, fx, fy, v2x0, v2x1, v2y0, v2y1):
        """Accumulate 2 (Zx conj(Uy) + Ux conj(Zy) - V1x conj(V2y) - V2x conj(V1y)) into complex T (3, ...)."""
        cUy = np.conj(fy[0])
        cV1y0, cV1y1 = np.conj(fy[1]), np.conj(fy[2])
        cV2y0, cV2y1 = np.conj(v2y0), np.conj(v2y1)
        T[0] += 2.0 * (fx[3] * cUy + fx[0] * np.conj(fy[3]) - fx[1] * cV2y0 - v2x0 * cV1y0)
        T[1] += 2.0 * (fx[4] * cUy + fx[0] * np.conj(fy[4])
                       - fx[1] * cV2y1 - fx[2] * cV2y0 - v2x1 * cV1y0 - v2x0 * cV1y1)
        T[2] += 2.0 * (fx[5] * cUy + fx[0] * np.conj(fy[5]) - fx[2] * cV2y1 - v2x1 * cV1y1)

    @staticmethod
    def _expand_half(half, n, sxy, out):
        """Add half-plane array (3, n, nh) obeying f(-kx, -ky) = sxy * conj(f(kx, ky)) into full (3, n, n) out."""
        nh = n // 2 + 1
        out[:, :, :nh] += half
        n_rem = n - nh
        if n_rem > 0:
            src = np.conj(half[:, :, n_rem:0:-1]) if np.iscomplexobj(half) else half[:, :, n_rem:0:-1]
            if sxy == -1:
                src = -src
            out[:, 0, nh:] += src[:, 0, :]
            out[:, 1:, nh:] += src[:, :0:-1, :]

    def _n0_model(self, top):
        """(N0_x N0_y)^(1/2), unnormalized, for L = 0..top and uncorrelated data maps with the inverse of the filters (of the norm of
        their column of each field) as spectra: a smooth function with the steep dependence of N1 on L, zero only for an estimator that
        vanishes"""
        from ..fullsky import FullSkyBiases
        out = 1.0
        for e in {id(e): e for e in (self.x, self.y)}.values():
            F = np.reshape(e.F, (-1,) + np.shape(e.F)[-3:])
            C = np.zeros((len(F),) + F.shape)
            for k, f in enumerate(F):
                d = np.sqrt(np.sum(np.abs(f) ** 2, axis=1))
                np.einsum("lii->li", C[k, k])[...] = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
            n0 = FullSkyBiases(e, e, C if len(F) > 1 else C[0, 0], C[0, 0], top).N0u().real
            out = out * np.maximum(n0, 0.0)
        return out if self.x is self.y else np.sqrt(out)

    def N1u(self, clpp, matrix=False, Lmax=None, Lpmax=None, Lswitch=30, nodes=None, dl=None, verbose=False, method=None,
            _Lmin=0, **kw):
        """Unnormalized flat-sky N1 for L = 0..Lmax (complex in general; default Lmax = self.Lmax), and with
        matrix=True also the (Lmax + 1, Lpmax + 1) array of its derivative with respect to C^phiphi_L' (N1u = matrix
        @ clpp): the flat-sky counterpart of LensingBiases.N1u, with the same interface and output.

        L >= Lswitch: the two-centre method (flatsky.twocentre.n1u, which takes the other keywords: separations to
        beta_max, lens cap rk, ...; default estimators.n1_angles).
        method="points" has instead N1u_points on a grid (spacing dl, default 10) at multipoles from Lswitch in steps of 8%, at most
        40 or lmax / 40 (about 70 of them to L = 2000), joined by a cubic spline in units of the N0 of the
        two estimators for a simple model of the maps, (N0_x N0_y)^(1/2) (zero where that is): its time grows only in proportion to the number of terms of the
        estimators, where that of the two-centre method is quadratic, and N1 / N0 agrees to about 0.5% of its largest value or better.  It is the
        default (method=None) when an estimator has more than 16 terms, as the spherical shear and dilation do.
        L < Lswitch: N1u_points (grid spacing dl, default 5) at nodes (default 0, 1, 3, 8, 18, and more for "points") and the values above
        at Lswitch, +5, +10, +15, joined by a cubic spline of N1u in units of sum_tu |h_t(L) h_u(L)| over the terms
        of x and y (for "points": of the N0 below), which carries the steep dependence on L (L(L+1) for lensing; multipoles where it vanishes are
        zero): <~1e-4 for the lensing N1 of temperature, polarization and GMV.  Estimators that are not marked standard
        (hardened or custom) have every L < Lswitch as a node, which is slower.  Lswitch <= 0: the method for L >= Lswitch at all L.
        Single matrix elements are unreliable towards L = 2 lmax (errors of several % of the row maximum at 1.7 lmax
        for amp, tau and rot); their sum with a smooth clpp stays accurate.
        self.info holds the timings."""
        from . import twocentre
        Lmax = self.Lmax if Lmax is None else min(int(Lmax), self.Lmax)
        Lp = lens_lmax(clpp, Lpmax, self.lmax)
        clpp = np.asarray(clpp, dtype=float)
        cl = clpp[:Lp + 1]
        t0 = time.time()
        Lswitch = max(int(Lswitch), 0)
        self.info = info = {}
        anchors = list(range(Lswitch, Lswitch + 16, 5)) if 0 < Lswitch <= Lmax else []
        if method not in (None, "points", "two-centre"):
            raise ValueError(f"method must be None, 'points' or 'two-centre', not {method!r}")
        points = method == "points" or (method is None and not kw and max(len(self.x.terms), len(self.y.terms)) > 16)
        if points and kw:
            raise ValueError(f"{sorted(kw)} are for method='two-centre'")
        dl_points, dl = (10.0, 5.0) if dl is None else (dl, dl)

        def join(kn, values, scale, L):
            """The values at the multipoles kn (first axis), joined by a cubic spline in units of scale at the multipoles L"""
            if len(kn) == len(L):
                return values
            values, sl = np.asarray(values), scale[L]
            v = CubicSpline(np.log(kn + 1.0), (values.T / scale[kn]).T)(np.log(L + 1.0))
            return (v.T * sl).T
        if points and (Lswitch == 0 or Lswitch <= Lmax):
            from ..hybrid import l_nodes
            top = max([Lmax] + anchors)
            scale, L0 = self._n0_model(top), max(Lswitch, _Lmin)
            res = np.zeros(top + 1, complex)
            mat = np.zeros((top + 1, Lp + 1), complex) if matrix else None
            L = np.arange(L0, top + 1)[scale[L0:] > 0]              # the others are zero
            if len(L):
                kn = l_nodes(L[0], L[-1], step=int(np.clip(self.lmax // 40, 1, 40)))
                kn = np.intersect1d(np.concatenate([kn, L[-1] - 2 ** np.arange(5)]), L)      # (it goes to zero at the end)
                v = self.N1u_points(kn, clpp, dl=dl_points, Lpmax=Lp, matrix=matrix)
                if matrix:
                    mat[L] = join(kn, v[1], scale, L)
                    res = mat @ cl
                else:
                    res[L] = join(kn, v, scale, L)
            info.update(t_points=time.time() - t0)
        elif Lswitch == 0 or Lswitch <= Lmax:
            res, mat, tci = twocentre.n1u(self, clpp, max([Lmax] + anchors), Lp, matrix=matrix, verbose=verbose,
                                          kernels=self._kernels, **kw)
            self._kernels = tci.pop("kernels")
            info.update(tci)
        else:
            res = np.zeros(Lmax + 1, complex)
            mat = np.zeros((Lmax + 1, Lp + 1), complex) if matrix else None
        if Lswitch > 0:
            t1 = time.time()
            Llo = np.arange(min(Lswitch, Lmax + 1))
            Ltop = max([len(Llo) - 1] + anchors)
            # sum |h_t h_u| carries the steep dependence on L (L(L+1) for lensing)
            from ..fullsky.biases import _h
            scale = (scale if anchors else self._n0_model(Ltop)) if points else sum(
                (np.abs(_h(t, Ltop + 1) * _h(u, Ltop + 1)) for t in self.x.terms for u in self.y.terms), np.zeros(Ltop + 1))
            if nodes is None:
                standard = all(getattr(e, "standard", False) for e in (self.x, self.y))
                nodes = ([*range(9), 12, 18, 24] if points else [0, 1, 3, 8, 18]) if standard else Llo
            nodes = {int(L) for L in nodes if 0 <= L < len(Llo) and scale[int(L)] > 0}
            if not anchors and scale[Llo[-1]] > 0:
                nodes.add(int(Llo[-1]))                       # Lmax < Lswitch: the last multipole is a node
            anchors = [L for L in anchors if scale[L] > 0]
            kn = np.array(sorted(nodes) + anchors, dtype=int)
            if len(kn) < 2:                                     # too few knots for a spline: every row directly
                nodes = {int(L) for L in Llo if scale[L] > 0}
                anchors, kn = [], np.array(sorted(nodes), dtype=int)
            pts = sorted(nodes)
            if matrix:
                pv, pm = self.N1u_points(pts, clpp, dl=dl, Lpmax=Lp, matrix=True)
                rows = np.concatenate([pm, mat[anchors]]) if anchors else pm
            else:
                pv = self.N1u_points(pts, clpp, dl=dl, Lpmax=Lp)
            vals = np.concatenate([pv, res[anchors]]) if anchors else pv
            sl = scale[Llo]
            res[Llo] = 0
            if matrix:
                mat[Llo] = 0
            if len(kn) >= 2:
                spl = CubicSpline(kn, vals / scale[kn])
                res[Llo] = np.where(sl > 0, spl(Llo) * sl, 0)
                if matrix:
                    splm = CubicSpline(kn, rows / scale[kn][:, None], axis=0)
                    mat[Llo] = np.where((sl > 0)[:, None], splm(Llo) * sl[:, None], 0)
            for i, L in enumerate(kn):                          # the nodes themselves exactly
                if L < len(Llo):
                    res[L] = vals[i]
                    if matrix:
                        mat[L] = rows[i]
            info.update(t_nodes=time.time() - t1, nodes=kn)
        info["t_total"] = time.time() - t0
        res = res[:Lmax + 1]
        if matrix:
            mat = mat[:Lmax + 1]
            res = mat @ cl
        res = np.asarray(res, complex)
        tiny = np.abs(res.imag).max(initial=0) <= 1e-9 * np.abs(res).max(initial=0)
        if matrix:
            tiny = tiny and np.abs(mat.imag).max(initial=0) <= 1e-9 * np.abs(mat).max(initial=0)
        if tiny:
            res = res.real
            mat = mat.real if matrix else None
        return (res, mat) if matrix else res

    def _grid_size(self, dl, Lp):
        """Side of the grid of N1u_points, of spacing dl, for lens multipoles to Lp"""
        return ducc0.fft.good_size(int((2 * (self.lmax + 2) + Lp + 2) / dl) + 2)

    def _rings(self, n, dl, Lp, Lp_dense, Lp_step):
        """Points on rings of lens wavevectors for the average over their direction (N1u_points): the multipoles and radii of
        the rings, the ring of each point, its k_i k_j / k^2 (with the weight of the average) and coordinates for the non-uniform FFT."""
        Lr = np.unique(np.concatenate([np.arange(min(Lp_dense, Lp) + 1), np.arange(Lp_dense, Lp, Lp_step), [Lp]]))
        rad = Lr + self.shift
        # points per ring: more than the angular bandwidth r |x|_max, |x|_max = sqrt(2) pi / dl at the grid corners
        nph = np.ceil(rad * np.sqrt(2) * np.pi / dl).astype(int) + 16
        ring = np.repeat(np.arange(len(Lr)), nph)
        ph = 2 * np.pi * (np.concatenate([np.arange(m) for m in nph]) + 0.5) / nph[ring]
        kh = np.stack([np.cos(ph), np.sin(ph)])
        coord = np.ascontiguousarray((kh * rad[ring] * (2 * np.pi / (n * dl))).T)
        khkh = np.stack([kh[0] ** 2, kh[0] * kh[1], kh[1] ** 2]) / (nph[ring] * float(n) ** 2)
        return Lr, rad, ring, khkh, coord

    def _lens_kernel(self, cl, n, dl, Lp_dense=40, Lp_step=4, eps=1e-7):
        """The transform of L'_i L'_j C^phiphi_L' (xx, xy, yy) to the real-space grid of N1u_points: (3, n, n), real to eps.
        The exact adjoint of the average on rings and spline of the matrix, so that N1u = matrix @ cl (to ~1e-15)."""
        Lp = len(cl) - 1
        Lr, rad, ring, khkh, coord = self._rings(n, dl, Lp, Lp_dense, Lp_step)
        Lc = np.arange(Lp + 1) + self.shift
        wL = (2 * np.pi * Lc ** 3 / dl ** 2) * cl
        if len(Lr) >= 4:
            tk = make_interp_spline(rad, np.zeros(len(rad)), k=3, bc_type="not-a-knot").t
            wr = spsolve(BSpline.design_matrix(rad, tk, 3).T.tocsc(), BSpline.design_matrix(Lc, tk, 3).T @ wL)
        elif len(Lr) > 1:
            wr = np.array([CubicSpline(rad, np.eye(len(Lr))[i])(Lc) @ wL for i in range(len(Lr))])
        else:
            wr = wL
        K = np.empty((3, n, n), complex)
        ducc0.nufft.nu2u(points=np.ascontiguousarray((khkh * wr[ring]).astype(complex)), coord=coord, forward=False, out=K,
                         epsilon=eps, nthreads=self.nt, fft_order=True)
        return K

    def N1u_points(self, Ls, clpp, dl=5.0, Lpmax=None, matrix=False, Lp_dense=40, Lp_step=4, eps=1e-7):
        """Unnormalized N1 at the integer multipoles Ls (array), and with matrix=True also its derivative with
        respect to C^phiphi_L' (array (len(Ls), Lpmax + 1), real for an auto spectrum, with N1 = matrix @ clpp).
        dl: grid spacing; the lowest multipoles are not resolved, which matters where they dominate (temperature amp
        and tau with lmin = 2: 1% at L = 1000 with dl = 5).

        The response to a lens wavevector L' is a trigonometric polynomial in L' (the transform of a function
        on the real-space grid), so its average over the direction of L' at fixed |L'| = L' + shift is done
        exactly by a non-uniform FFT onto rings.  Rings are taken at every L' up to Lp_dense and every Lp_step
        above, with a cubic spline in between (the matrix rows are smooth in L').

        Memory: grows as lmax^2 at fixed dl and Lpmax / lmax: about 2 GB at lmax = 2500 and 8 GB at
        lmax = 5000 for an auto spectrum with dl = 5 and Lpmax = 2 lmax."""
        Ls = self._check_out(Ls, self.x, self.y)
        Lp = lens_lmax(clpp, Lpmax, self.lmax)
        clpp = np.asarray(clpp, dtype=float)
        cl = clpp[:Lp + 1].copy()
        cl[0] = 0.0                  # a lens monopole does not deflect
        out = np.zeros(len(Ls), complex)
        mat = np.zeros((len(Ls), Lp + 1), complex) if matrix else None
        na = len(self.act)
        if na == 0 or len(Ls) == 0:
            return (out, mat) if matrix else out
        n = self._grid_size(dl, Lp)
        nh = n // 2 + 1
        same = self.x is self.y
        norm = (dl ** 2 / (2 * np.pi) ** 2) ** 2
        if not matrix:
            K_buf = self._lens_kernel(cl, n, dl, Lp_dense, Lp_step, eps)
            K_phi = np.ascontiguousarray(K_buf.real) if same else K_buf
            del K_buf
            plan = None
        else:
            Lr, rad, ring, khkh, coord = self._rings(n, dl, Lp, Lp_dense, Lp_step)
            Lc = np.arange(Lp + 1) + self.shift
            plan = ducc0.nufft.plan(nu2u=False, coord=coord, grid_shape=(n, n), epsilon=eps, nthreads=self.nt,
                                    fft_order=True)
            K_phi = None
        neg_act, c_conj, self_pairs, canon_pairs = self._n1_sym_info()
        canon_groups = self._n1_groups(canon_pairs, neg_act) if c_conj else None
        all_pairs = [(c, d) for c in range(na) for d in range(na)]
        all_groups = self._n1_groups(all_pairs, None)

        # Reusable FFT and reflection work buffers (scoped to this call)
        rbuf = None
        cbuf_x = cbuf_y = None
        v2buf_x = v2buf_y = None

        def fft_r2c(idx, fields_6, sig, row_hi, row_lo):
            nonlocal rbuf
            if rbuf is None:
                rbuf = np.empty((6, n, n), float)
            rbuf.fill(0.0)
            flat = rbuf.reshape(6, n * n)
            for k, v in enumerate(fields_6):
                flat[k, idx] = v.real if sig == 1 else v.imag
            if row_hi + 1 < row_lo:
                res = np.zeros((6, n, nh), complex)
                if row_hi >= 0:
                    ducc0.fft.r2c(rbuf[:, :row_hi + 1], axes=(-1,), forward=True, nthreads=self.nt,
                                  out=res[:, :row_hi + 1])
                if row_lo < n:
                    ducc0.fft.r2c(rbuf[:, row_lo:], axes=(-1,), forward=True, nthreads=self.nt, out=res[:, row_lo:])
                ducc0.fft.c2c(res, axes=(-2,), forward=True, nthreads=self.nt, out=res)
            else:
                res = ducc0.fft.r2c(rbuf, axes=(-2, -1), forward=True, nthreads=self.nt)
            if sig == -1:
                res *= 1j
            return res

        def fft_c2c(idx, fields_list, side, row_hi, row_lo):
            nonlocal cbuf_x, cbuf_y
            m = len(fields_list)
            nb = 6 * m
            buf = cbuf_x if side == 0 else cbuf_y
            if buf is None or buf.shape[0] < nb:
                buf = np.empty((nb, n, n), complex)
                if side == 0:
                    cbuf_x = buf
                else:
                    cbuf_y = buf
            sub = buf[:nb]
            sub.fill(0.0)
            flat = sub.reshape(nb, n * n)
            for ip, f6 in enumerate(fields_list):
                for k, v in enumerate(f6):
                    flat[6 * ip + k, idx] = v
            if row_hi + 1 < row_lo:
                if row_hi >= 0:
                    ducc0.fft.c2c(sub[:, :row_hi + 1], axes=(-1,), forward=True, nthreads=self.nt,
                                  out=sub[:, :row_hi + 1])
                if row_lo < n:
                    ducc0.fft.c2c(sub[:, row_lo:], axes=(-1,), forward=True, nthreads=self.nt, out=sub[:, row_lo:])
                ducc0.fft.c2c(sub, axes=(-2,), forward=True, nthreads=self.nt, out=sub)
            else:
                ducc0.fft.c2c(sub, axes=(-2, -1), forward=True, nthreads=self.nt, out=sub)
            return sub.reshape(m, 6, n, n)

        def refl_v1(v1_pair, side):
            nonlocal v2buf_x, v2buf_y
            buf = v2buf_x if side == 0 else v2buf_y
            if buf is None:
                buf = np.empty((2, n, n), complex)
                if side == 0:
                    v2buf_x = buf
                else:
                    v2buf_y = buf
            return _refl2d(v1_pair, out=buf)

        def group_active(fdict, grp):
            return any(np.any(v) for p in grp for v in fdict[p])

        for iL, L in enumerate(Ls):
            idx, p1, p2 = self._points(L, dl, n)
            if len(idx) == 0:
                continue
            ix, iy = idx // n, idx % n
            # Active FFT row ranges [0..row_hi] and [row_lo..n-1] (about half the rows are zero for small L)
            ix_pos = ix[ix < nh]
            ix_neg = ix[ix >= nh]
            row_hi = int(ix_pos.max()) if ix_pos.size else -1
            row_lo = int(ix_neg.min()) if ix_neg.size else n
            valid_perm = not (n % 2 == 0 and (np.any(ix == n // 2) or np.any(iy == n // 2)))
            if valid_perm:
                pos = np.full(n * n, -1, dtype=np.int64)
                pos[idx] = np.arange(len(idx))
                perm = pos[((-ix) % n) * n + ((-iy) % n)]
                valid_perm = bool(np.all(perm >= 0))

            Gx = self._G(self.x, L, p1, p2)
            G_x = Gx[:, :, perm] if valid_perm else self._G(self.x, L, p2, p1)
            Gx = 0.5 * (Gx + np.swapaxes(G_x, 0, 1))
            if not np.any(Gx):
                continue
            if same:
                Gy = Gx
            else:
                Gy = self._G(self.y, L, p1, p2)
                Gys = Gy[:, :, perm] if valid_perm else self._G(self.y, L, p2, p1)
                Gy = 0.5 * (Gy + np.swapaxes(Gys, 0, 1))
                if not np.any(Gy):
                    continue

            # Response vectors l_i C(l) + (l_perp)_i C_perp(l), shared by x and y
            C1 = self._C(self.Cg, p1)
            A1 = np.array([p1["x"] * C1, p1["y"] * C1])
            if self.Cp is not None:
                Cp1 = self._C(self.Cp, p1)
                A1 = A1 + np.array([-p1["y"] * Cp1, p1["x"] * Cp1])
            if valid_perm:
                A2 = A1[:, :, :, perm]
            else:
                C2 = self._C(self.Cg, p2)
                A2 = np.array([p2["x"] * C2, p2["y"] * C2])
                if self.Cp is not None:
                    Cp2 = self._C(self.Cp, p2)
                    A2 = A2 + np.array([-p2["y"] * Cp2, p2["x"] * Cp2])

            u1 = [np.conj(p1["e"]) ** COMPS[b] for b in self.act]
            u2 = [u[perm] for u in u1] if valid_perm else [np.conj(p2["e"]) ** COMPS[b] for b in self.act]

            sig_x = _spin_conj_sign(Gx, neg_act) if c_conj else None
            sig_y = sig_x if same else (_spin_conj_sign(Gy, neg_act) if c_conj else None)
            use_spin_red = (sig_x is not None and sig_y is not None)

            T = np.zeros((3, n, n), float if same else complex)        # xx, xy + yx, yy
            if use_spin_red:
                sxy = sig_x * sig_y
                need = self_pairs + canon_pairs
                fx_all = self._n1_fields(Gx, A1, A2, u1, u2, need)
                fy_all = fx_all if same else self._n1_fields(Gy, A1, A2, u1, u2, need)
                Gx = Gy = G_x = Gys = A1 = A2 = C1 = u1 = u2 = p1 = p2 = None      # large arrays, not used again

                # 1. Canonical conjugate pairs (half of the off-zero pairs); symmetrize T once at the end
                for kind, grp in canon_groups:
                    if not group_active(fx_all, grp) or (not same and not group_active(fy_all, grp)):
                        continue
                    if same and kind == "pair_trans":
                        # one pair at a time (half the memory): p needs only the reflected V1 of its transpose q;
                        # q's V1*conj(V2) is refl of p's, so doubling p's gives the same T + refl(T)
                        p, q = grp
                        Fx = fft_c2c(idx, [fx_all.pop(q)], 0, row_hi, row_lo)
                        self._accum_auto(T, Fx[0], v2_w=0.0, nthreads=self.nt)
                        v2x = refl_v1(Fx[0, 1:3], 0)
                        Fx = fft_c2c(idx, [fx_all.pop(p)], 0, row_hi, row_lo)
                        self._accum_auto(T, Fx[0], v2x[0], v2x[1], v2_w=2.0, nthreads=self.nt)
                        continue
                    Fx = fft_c2c(idx, [fx_all.pop(p) for p in grp], 0, row_hi, row_lo)
                    Fy = Fx if same else fft_c2c(idx, [fy_all.pop(p) for p in grp], 1, row_hi, row_lo)
                    if kind == "conj_trans":
                        if same:
                            self._accum_auto(T, Fx[0], conj_sig=sig_x, nthreads=self.nt)
                        else:
                            v2x0, v2x1 = sig_x * np.conj(Fx[0, 1]), sig_x * np.conj(Fx[0, 2])
                            v2y0, v2y1 = sig_y * np.conj(Fy[0, 1]), sig_y * np.conj(Fy[0, 2])
                            self._accum_cross(T, Fx[0], Fy[0], v2x0, v2x1, v2y0, v2y1)
                    elif kind == "self_trans":
                        v2x = refl_v1(Fx[0, 1:3], 0)
                        if same:
                            self._accum_auto(T, Fx[0], v2x[0], v2x[1], nthreads=self.nt)
                        else:
                            v2y = refl_v1(Fy[0, 1:3], 1)
                            self._accum_cross(T, Fx[0], Fy[0], v2x[0], v2x[1], v2y[0], v2y[1])
                    elif kind == "pair_trans":                          # x and y different
                        for ip, iq in ((0, 1), (1, 0)):
                            v2x = refl_v1(Fx[iq, 1:3], 0)
                            v2y = refl_v1(Fy[iq, 1:3], 1)
                            self._accum_cross(T, Fx[ip], Fy[ip], v2x[0], v2x[1], v2y[0], v2y[1])
                    else:  # pair_conj
                        for ip, iq in ((0, 1), (1, 0)):
                            v2x0, v2x1 = sig_x * np.conj(Fx[iq, 1]), sig_x * np.conj(Fx[iq, 2])
                            if same:
                                self._accum_auto(T, Fx[ip], v2x0, v2x1, nthreads=self.nt)
                            else:
                                v2y0, v2y1 = sig_y * np.conj(Fy[iq, 1]), sig_y * np.conj(Fy[iq, 2])
                                self._accum_cross(T, Fx[ip], Fy[ip], v2x0, v2x1, v2y0, v2y1)

                if canon_pairs:
                    Tr = _refl2d(T)
                    if same:
                        T += Tr
                    elif sxy == 1:
                        T += np.conj(Tr)
                    else:
                        T -= np.conj(Tr)
                    del Tr

                # 2. Self-conjugate pair(s) (0, 0) via half-plane r2c FFTs
                if self_pairs:
                    Fx = Fy = cbuf_x = cbuf_y = v2x = v2buf_x = v2buf_y = None     # release the full-plane buffers
                    T_half = np.zeros((3, n, nh), float if same else complex)
                    for p in self_pairs:
                        if not any(np.any(v) for v in fx_all[p]) or (not same and not any(np.any(v) for v in fy_all[p])):
                            continue
                        Fx = fft_r2c(idx, fx_all[p], sig_x, row_hi, row_lo)
                        if same:
                            self._accum_auto(T_half, Fx, conj_sig=sig_x, nthreads=self.nt)
                        else:
                            Fy = fft_r2c(idx, fy_all[p], sig_y, row_hi, row_lo)
                            v2x0, v2x1 = sig_x * np.conj(Fx[1]), sig_x * np.conj(Fx[2])
                            v2y0, v2y1 = sig_y * np.conj(Fy[1]), sig_y * np.conj(Fy[2])
                            self._accum_cross(T_half, Fx, Fy, v2x0, v2x1, v2y0, v2y1)
                    self._expand_half(T_half, n, sxy, T)
            else:
                # General fallback (no spin-conjugation symmetry): still uses symmetrized G, combined Z01+Z10, batched FFTs
                fx_all = self._n1_fields(Gx, A1, A2, u1, u2, all_pairs)
                fy_all = fx_all if same else self._n1_fields(Gy, A1, A2, u1, u2, all_pairs)
                for kind, grp in all_groups:
                    if not group_active(fx_all, grp) or (not same and not group_active(fy_all, grp)):
                        continue
                    Fx = fft_c2c(idx, [fx_all[p] for p in grp], 0, row_hi, row_lo)
                    Fy = Fx if same else fft_c2c(idx, [fy_all[p] for p in grp], 1, row_hi, row_lo)
                    if kind == "self_trans":
                        v2x = refl_v1(Fx[0, 1:3], 0)
                        if same:
                            self._accum_auto(T, Fx[0], v2x[0], v2x[1], nthreads=self.nt)
                        else:
                            v2y = refl_v1(Fy[0, 1:3], 1)
                            self._accum_cross(T, Fx[0], Fy[0], v2x[0], v2x[1], v2y[0], v2y[1])
                    else:  # pair_trans
                        for ip, iq in ((0, 1), (1, 0)):
                            v2x = refl_v1(Fx[iq, 1:3], 0)
                            if same:
                                self._accum_auto(T, Fx[ip], v2x[0], v2x[1], nthreads=self.nt)
                            else:
                                v2y = refl_v1(Fy[iq, 1:3], 1)
                                self._accum_cross(T, Fx[ip], Fy[ip], v2x[0], v2x[1], v2y[0], v2y[1])

            # response to unit L'_i L'_j / |L'|^2, averaged over the direction of L' on each ring
            if not matrix:
                out[iL] = -norm * np.sum(T * K_phi)
            else:
                T_grid = T.astype(complex) if same else T
                r = np.einsum("ip,ip->p", khkh, plan.u2nu(forward=False, grid=T_grid))
                g = np.bincount(ring, r.real, len(Lr)) + 1j * np.bincount(ring, r.imag, len(Lr))
                gi = CubicSpline(rad, g)(Lc) if len(Lr) > 1 else g
                mat[iL] = -norm * 2 * np.pi * Lc ** 3 / dl ** 2 * gi
                mat[iL, 0] = 0.0
                out[iL] = mat[iL] @ cl
        if matrix:
            return out, mat
        return out
