"""
Flat-sky response, N0 and N1 of the same estimators (estimators.Estimator) as n1.py, for comparison and for the
multipoles where the sky curvature does not matter.

Conventions: the flat-sky harmonic of spin s is  _sE_l(n) = i^{-s} exp(i s phi_l) exp(i l.n)  (the limit of sY_lm),
sky components _bX(n) = int d^2l/(2pi)^2 X_b(l) _bE_l(n), <X_b(l) conj(X_c(l'))> = (2pi)^2 delta C^{bc}_l, and a
full-sky multipole l is the wavenumber |l| = l + shift (shift = 1/2): spectra are interpolated linearly, and a
spectrum that is cut covers [l_first, l_last + 1) in |l|, with the edges smoothed over one grid cell (the fraction of
the cell, of width dl in |l|, inside the band) so that sums over the grid converge quickly.

For the estimator multipole L (along x) the estimator is  xbar(L) = int d^2l1/(2pi)^2 G^{bb'}(l1) X_b(l1) X_b'(l2),
l2 = L - l1,  G^{bb'} = sum_terms h(L) exp(i (s_A phi_1 + s_B phi_2)) W^b_A(l1) W^b'_B(l2).
The first-order response of the sky covariance to a lens phi(L'), L' = l1 - l3, is
  <X_b(l1) conj(X_c(l3))> = phi(L') L'.[ l1 C^{bc}(l1) u_c(l1) conj(u_c(l3)) - u_b(l1) conj(l3 C^{cb}(l3) u_b(l3)) ],
u_b(l) = exp(-i b phi_l), so that N1 at fixed L is a sum of products (function of l1) x (function of l3) x
L'_i L'_j C^phiphi(|l1 - l3|): correlations evaluated with FFTs on a grid in q = l1 - L/2 (the reflection
l1 <-> l2 is then q -> -q).  9 complex FFTs per pair of sky components: 9 for T, 36 for EB, 81 for TEB, for any
number of estimator terms.
"""
import numpy as np
from scipy.interpolate import CubicSpline
import ducc0

from .. import config
from ..estimators import COMPS, cov_to_spin

NEG = [0, 2, 1]          # index of the component -b


class FlatSkyBiases:
    """x, y: estimators.Estimator; Ctot, Cresp: (lmax + 1, 3, 3) TEB matrices, as FullSkyBiases; Cperp: optional TEB
    matrix of the perpendicular gradient spectra (spectra.matrices), used with Cresp in the lens response."""

    def __init__(self, x, y, Ctot, Cresp, shift=0.5, nthreads=None, Cperp=None):
        self.x, self.y = x, y
        if x.lmax != y.lmax:
            raise ValueError("the two estimators must have the same lmax (pad the filter with zeros)")
        self.lmax = x.lmax
        pad = lambda a: np.concatenate([a, np.zeros((1,) + a.shape[1:], a.dtype)])  # noqa: E731
        self.Ct = pad(cov_to_spin(np.asarray(Ctot)[:self.lmax + 1]))
        self.Cg = pad(cov_to_spin(np.asarray(Cresp)[:self.lmax + 1]))
        self.Cp = None if Cperp is None or not np.any(Cperp) else pad(cov_to_spin(np.asarray(Cperp)[:self.lmax + 1]))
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
        list of (terms, bands of leg A, bands of leg B), bands a dict component index -> (first, last)."""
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
            key = (tuple(sorted(bA.items())), tuple(sorted(bB.items())))
            groups.setdefault(key, ([], bA, bB))[0].append(t)
        return list(groups.values())

    @staticmethod
    def _cover(i0, i1, p):
        """Fraction of the cell of width w about each point that lies in the band [i0 - 1/2, i1 + 1/2]."""
        t, w = p["t"], p["w"]
        return np.clip(np.minimum(t + w / 2, i1 + 0.5) - np.maximum(t - w / 2, i0 - 0.5), 0, None) / w

    # ---- geometry for one L --------------------------------------------------------------------
    def _points(self, L, dl, n):
        """Grid q = dl * integers (n x n, FFT ordering); points where both l1 = L/2 + q and l2 = L/2 - q are within
        the band.  Returns flat indices and, for l1 and l2: components, interpolation index and weight, phase."""
        k = np.fft.fftfreq(n, 1.0 / n) * dl
        qx, qy = np.meshgrid(k, k, indexing="ij")
        Lf = L + self.shift
        out = []
        ok = None
        for sgn in (1, -1):
            lx, ly = Lf / 2 + sgn * qx, sgn * qy
            t = np.hypot(lx, ly) - self.shift
            good = (t > -1) & (t < self.lmax + 0.5 + dl / 2)
            ok = good if ok is None else ok & good
            out.append((lx, ly, t))
        idx = np.flatnonzero(ok)
        res = []
        for lx, ly, t in out:
            lx, ly, t = lx.ravel()[idx], ly.ravel()[idx], t.ravel()[idx]
            r = np.hypot(lx, ly)
            e = np.where(r > 0, (lx + 1j * ly) / np.where(r > 0, r, 1.0), 1.0)
            res.append(dict(x=lx, y=ly, t=t, w=dl, e=e))
        return idx, res[0], res[1]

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
        G = np.zeros((na, na, len(p1["x"])), complex)
        padz = lambda a: np.concatenate([a, [0.0]])  # noqa: E731
        cache = {}

        def W(leg, p, tag):
            key = (id(leg), tag)
            if key not in cache:
                cache[key] = {b: self._at(padz(w), p, cut) for b, w in est.cW(leg).items()}
            return cache[key]

        for t in (est.terms if terms is None else terms):
            if L >= len(t.h) or t.h[L] == 0:
                continue
            ph = t.h[L] * p1["e"] ** t.A.s * p2["e"] ** t.B.s
            WA, WB = W(t.A, p1, 1), W(t.B, p2, 2)
            for b, wa in WA.items():
                for bp, wb in WB.items():
                    if COMPS.index(b) in act and COMPS.index(bp) in act:
                        G[act.index(COMPS.index(b)), act.index(COMPS.index(bp))] += ph * wa * wb
        return G

    def _C(self, C, p, act=None):
        """Spectra matrix at the points p, restricted to the active components: (na, na, npts)."""
        act = self.act if act is None else act
        na = len(act)
        out = np.zeros((na, na, len(p["x"])), complex)
        for ib, b in enumerate(act):
            for ic, c in enumerate(act):
                if np.any(C[:, b, c] != 0):
                    out[ib, ic] = self._at(C[:, b, c], p, cut=False)
        return out

    # ---- response and N0 -------------------------------------------------------------------------
    def _direct(self, L, dl):
        n = 2 * int((self.lmax + 2 + self.shift) / dl) + 2
        return self._points(L, dl, n)

    def response(self, Ls, est=None, curl=False, dl=4.0):
        """Response of est (default x) to phi (or to the curl potential), at the integer multipoles Ls."""
        est = est or self.x
        act = self.act if est is self.x or est is self.y else self._active(est)
        out = np.zeros(len(Ls), complex)
        for k, L in enumerate(Ls):
            idx, p1, p2 = self._direct(L, dl)
            G = self._G(est, L, p1, p2, act=act)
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
            out[k] = (L + self.shift) * tot * dl ** 2 / (2 * np.pi) ** 2
        return out

    def N0u(self, Ls, dl=4.0):
        """Unnormalized Gaussian power of x and y."""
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
            idx, p1, p2 = self._direct(L, dl)
            C1, C2 = self._C(self.Ct, p1), self._C(self.Ct, p2)
            tot = 0.0
            # G_x C C G_y^* pairs a leg of x with a leg of y at each point: the band-edge coverage is that of the
            # intersection of their bands, applied to the spectra (the weights are continued past the edges); terms
            # are grouped by the bands of their legs (one group per estimator for the usual filters)
            for tx, Ax, Bx in gx:
                Gx = self._G(self.x, L, p1, p2, cut="cont", terms=tx)
                for ty, Ay, By in gy:
                    Gy = self._G(self.y, L, p1, p2, cut="cont", terms=ty)
                    Gys = self._G(self.y, L, p2, p1, cut="cont", terms=ty)   # G_y at -q: l1 <-> l2
                    # sum G_x^{bb'} conj(G_y^{cc'}(q)) C^{bc}_1 C^{b'c'}_2: A_x meets A_y at l1, B_x meets B_y at l2
                    A = np.einsum("bcn,bdn->cdn", C1 * cover(p1, Ax, Ay), Gx)       # -> (c, b')
                    A = np.einsum("cdn,den->cen", A, C2 * cover(p2, Bx, By))        # -> (c, c')
                    tot += np.sum(A * np.conj(Gy))
                    # sum G_x^{bb'} conj(G_y^{cc'}(-q)) C^{bc'}_1 C^{b'c}_2: A_x meets B_y at l1, B_x meets A_y at l2
                    B = np.einsum("ben,bdn->edn", C1 * cover(p1, Ax, By), Gx)       # (c', b')
                    B = np.einsum("edn,dcn->ecn", B, C2 * cover(p2, Bx, Ay))        # (c', c)
                    tot += np.sum(B * np.conj(np.swapaxes(Gys, 0, 1)))
            out[k] = tot * dl ** 2 / (2 * np.pi) ** 2
        return out

    # ---- N1 --------------------------------------------------------------------------------------
    def _fts(self, est, L, idx, p1, p2, n):
        """Generator of the Fourier-transformed arrays per ordered pair of sky components (c, c'):
        yields (c, c') -> dict(U, V1[i], V2[j], Z[i][j]); all pairs are computed on demand by `get`."""
        G = self._G(est, L, p1, p2)

        def resp(p):
            """response vectors l_i C(l) + (l_perp)_i C_perp(l), l_perp = (-l_y, l_x): (2, na, na, npts)"""
            C = self._C(self.Cg, p)
            A = np.array([p["x"] * C, p["y"] * C])
            if self.Cp is not None:
                Cp = self._C(self.Cp, p)
                A = A + np.array([-p["y"] * Cp, p["x"] * Cp])
            return A
        A1, A2 = resp(p1), resp(p2)
        E1 = np.einsum("ibcn,bdn->icdn", A1, G)                 # (A1_i^T G)^{c b'}
        E2 = np.einsum("bdn,jdcn->jbcn", G, A2)                 # (G A2_j)^{b c'}
        EE = np.einsum("icdn,jden->ijcen", E1, A2)              # (A1_i^T G A2_j)^{c c'}
        u1 = [np.conj(p1["e"]) ** COMPS[b] for b in self.act]
        u2 = [np.conj(p2["e"]) ** COMPS[b] for b in self.act]
        na = len(self.act)
        active = [(c, d) for c in range(na) for d in range(na)
                  if np.any(G[c, d]) or any(np.any(M[..., c, d, :]) for M in (E1, E2, EE))]

        def ft(v):
            a = np.zeros(n * n, complex)
            a[idx] = v
            return ducc0.fft.c2c(a.reshape(n, n), axes=(0, 1), forward=True, nthreads=self.nt)

        def get(c, d):
            ph = u1[c] * u2[d]
            return dict(U=ft(ph * G[c, d]),
                        V1=[ft(ph * E1[i, c, d]) for i in range(2)],
                        V2=[ft(ph * E2[j, c, d]) for j in range(2)],
                        Z=[[ft(ph * EE[i, j, c, d]) for j in range(2)] for i in range(2)])
        return active, get

    def N1u(self, Ls, clpp, dl=5.0, Lpmax=None, matrix=False, Lp_dense=40, Lp_step=4, eps=1e-7):
        """Unnormalized N1 at the integer multipoles Ls (array), and with matrix=True also its derivative with
        respect to C^phiphi_L' (array (len(Ls), Lpmax + 1), real for an auto spectrum, with N1 = matrix @ clpp).  dl: grid spacing.

        The response to a lens wavevector L' is a trigonometric polynomial in L' (the transform of a function
        on the real-space grid), so its average over the direction of L' at fixed |L'| = L' + shift is done
        exactly by a non-uniform FFT onto rings.  Rings are taken at every L' up to Lp_dense and every Lp_step
        above, with a cubic spline in between (the matrix rows are smooth in L')."""
        clpp = np.asarray(clpp, dtype=float)
        Lp = len(clpp) - 1 if Lpmax is None else min(Lpmax, len(clpp) - 1)
        cl = clpp[:Lp + 1]
        n = ducc0.fft.good_size(int((2 * (self.lmax + 2) + Lp + 2) / dl) + 2)
        Lr = np.unique(np.concatenate([np.arange(min(Lp_dense, Lp) + 1), np.arange(Lp_dense, Lp, Lp_step), [Lp]]))
        rad = Lr + self.shift
        # points per ring: more than the angular bandwidth r |x|_max, |x|_max = sqrt(2) pi / dl at the grid corners
        nph = np.ceil(rad * np.sqrt(2) * np.pi / dl).astype(int) + 16
        ring = np.repeat(np.arange(len(Lr)), nph)
        ph = 2 * np.pi * (np.concatenate([np.arange(m) for m in nph]) + 0.5) / nph[ring]
        kh = np.stack([np.cos(ph), np.sin(ph)])
        plan = ducc0.nufft.plan(nu2u=False, coord=np.ascontiguousarray((kh * rad[ring] * (2 * np.pi / (n * dl))).T),
                                grid_shape=(n, n), epsilon=eps, nthreads=self.nt, fft_order=True)
        khkh = np.stack([kh[0] ** 2, kh[0] * kh[1], kh[1] ** 2]) / (nph[ring] * float(n) ** 2)
        Lc = np.arange(Lp + 1) + self.shift
        refl = lambda a: np.roll(a[::-1, ::-1], (1, 1), axis=(0, 1))  # noqa: E731
        same = self.x is self.y
        norm = (dl ** 2 / (2 * np.pi) ** 2) ** 2
        out = np.zeros(len(Ls), complex)
        mat = np.zeros((len(Ls), Lp + 1), complex)
        for iL, L in enumerate(Ls):
            idx, p1, p2 = self._points(L, dl, n)
            ax, getx = self._fts(self.x, L, idx, p1, p2, n)
            ay, gety = (ax, getx) if same else self._fts(self.y, L, idx, p1, p2, n)
            T = np.zeros((3, n, n), complex)                          # xx, xy + yx, yy
            done = set()
            for c, d in sorted(set(ax) | set(ay) | {(b, a) for a, b in ay}):
                if (c, d) in done:
                    continue
                pairs = [(c, d)] if c == d else [(c, d), (d, c)]
                done.update(pairs)
                X = {p: getx(*p) for p in pairs if p in ax}
                Y = X if same else {p: gety(*p) for p in pairs if p in ay}
                for p in pairs:
                    if p not in X:
                        continue
                    fx = X[p]
                    if p in Y:                                         # pairing (AC)(BD)
                        fy = Y[p]
                        cU = np.conj(fy["U"])
                        for i in range(2):
                            for j in range(2):
                                T[i + j] += (fx["Z"][i][j] * cU - fx["V1"][i] * np.conj(fy["V2"][j])
                                             - fx["V2"][j] * np.conj(fy["V1"][i]) + fx["U"] * np.conj(fy["Z"][i][j]))
                    pr = (p[1], p[0])
                    if pr in Y:                                        # pairing (AD)(BC): y reflected
                        fy = Y[pr]
                        cU = np.conj(refl(fy["U"]))
                        cV1 = [np.conj(refl(v)) for v in fy["V1"]]
                        cV2 = [np.conj(refl(v)) for v in fy["V2"]]
                        for i in range(2):
                            for j in range(2):
                                T[i + j] += (fx["Z"][i][j] * cU - fx["V1"][i] * cV1[j] - fx["V2"][j] * cV2[i]
                                             + fx["U"] * np.conj(refl(fy["Z"][j][i])))
                del X, Y
            # response to unit L'_i L'_j / |L'|^2, averaged over the direction of L' on each ring
            r = np.einsum("ip,ip->p", khkh, plan.u2nu(forward=False, grid=T))
            g = np.bincount(ring, r.real, len(Lr)) + 1j * np.bincount(ring, r.imag, len(Lr))
            gi = CubicSpline(rad, g)(Lc) if len(Lr) > 1 else g
            mat[iL] = -norm * 2 * np.pi * Lc ** 3 / dl ** 2 * gi
            out[iL] = mat[iL] @ cl
        if matrix:
            return out, mat
        return out
