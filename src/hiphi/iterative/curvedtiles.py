"""Multilevel tile preconditioner of the phi = 0 Wiener filter on the curved sky, for masks of any shape.

The whitened system is A = 1 + S Y^T w Y S, with S = b C^(1/2) and w the inverse noise variance of the pixels.  With a
uniform reference depth w0 >= w it splits as A = A0 - S Y^T (w0 - w) Y S, where A0 = 1 + S^2 w0 is diagonal and
F A <= 1 for F = 1 / A0.  Where data are missing F is much too small.  The correction uses signals localized in the
masked pixels,

  Z = F t S Y^T D^(1/2) Q,   D = w0 - w,   T = sum over tiles of Z (Z^T A Z)^-1 Z^T / 4,

with Q the leading eigenvectors of D^(1/2) K0 D^(1/2) in each tile (the modes that the mask leaves undetermined).
Tiles are the 2 x 2 blocks of cells around each vertex of a coarse HEALPix grid, so each pixel is in four of them.  With
G = S^2 the matrices need only the correlation functions of K0 = G F, K1 = G F t and K2 = G F^2 t^2:

  Z^T A Z = Q^T D^(1/2) [K2 + K1 w K1] D^(1/2) Q.

The product K1 w K1 is summed over the observed pixels within REACH of the tile.  K1 has a weak tail beyond, whose energy
matters at high S/N; it is included as if a fraction f_sky of those pixels were observed at the reference depth, which
adds an isotropic positive kernel to K2 (_Level._distant).

The filter t is 1 unless the S/N at lmax is above LEAK: the kernels then have side lobes, because the band ends sharply,
which couple distant tiles in proportion to that S/N, and t tapers them.

Deep inside the mask A = 1, and tiles there are replaced by a smooth projection on signals of the masked interior
(_Level._make_interior, on a Gauss-Legendre grid), so that the number of tiles grows with the length of the mask edges
and not with the masked area.  Larger scales are left to the same problem at half the band and resolution (tapered in l),
down to a dense matrix.  The levels are combined as F -> (T + interior + coarse) -> F, a symmetric sweep that is positive
definite as every correction is.  The kernels are compact only if S is smooth in l, so that for the temperature l = 0, 1
are given the variance of l = 2 and then projected out exactly (_ScalarOrSpin2.__call__).

A of the finest level uses the pixels and weights of the data.  Data on other grids than the HEALPix grid of the tiles
are resampled for the tile matrices and the coarse levels only; if they are too sparse for that, the tile matrices use
their own points.  The factors of T are stored as 8-bit integers, and its maps are in single precision."""
import warnings
from concurrent.futures import ThreadPoolExecutor

import ducc0
import numpy as np
import scipy.linalg as sl
from scipy.spatial import cKDTree
from scipy.special import erf

from .. import wigner
from . import _clib

CHUNK = 64              # tiles set up together
L_DENSE = 48            # band of the dense coarsest level
CELL = 3.5              # least side of the HEALPix cells of a tile in pi / lmax (a tile is 2 x 2 cells)
EIG_CUT = (0.1, 0.4)    # spin 0, 2: smallest eigenvalue of D^(1/2) K0 D^(1/2) kept (T has the larger range of S/N)
SHALLOW = 0.3           # pixels below this fraction of the reference depth are treated as (partly) masked
REACH = 5.0             # half-width in pi / lmax of the neighbourhood of a tile in Z^T A Z
EDGE = (2.5, 12.5)      # distances from the data (pi / lmax) over which the interior term replaces the tiles
TAPER = 0.7             # the coarse level is tapered as exp(-(l / (TAPER lmax_coarse))^4)
SOFT = 1.0              # softening of the interior term at low l
ROLL, LEAK = 0.8, 300.0  # with S/N > LEAK at lmax, the tile functions are tapered from ROLL lmax
HIGHPASS = 0.3          # the interior term is high-passed at HIGHPASS lmax: the coarse levels do the rest


def _alm_l(lmax):
    return np.concatenate([np.arange(m, lmax + 1, dtype=np.int32) for m in range(lmax + 1)])


def _alm_m(lmax):
    return np.repeat(np.arange(lmax + 1), lmax + 1 - np.arange(lmax + 1))


def _pmap(fn, items, nthreads):
    if nthreads > 1 and len(items) > 1:
        with ThreadPoolExecutor(nthreads) as ex:
            return list(ex.map(fn, items))
    return [fn(x) for x in items]


def _leading_modes(B, cut):
    """Eigenvectors of the positive matrix B with eigenvalues above cut, from its pivoted Cholesky factor (a few
    times fewer columns than B)."""
    n, dll = len(B), _clib.tiles()
    if dll is not None:
        X = np.empty((n, n))
        rank = dll.tile_pstrf(n, B.ctypes.data, 0.15 * cut, n, X.ctypes.data)
        if rank < 0:
            raise MemoryError("tile_pstrf")
        X = X[:rank].T
    else:
        c, piv, rank, _ = sl.lapack.dpstrf(B, lower=1, tol=0.15 * cut)
        X = np.empty((n, rank))
        X[piv - 1] = np.tril(c[:, :rank])
    ev, u = np.linalg.eigh(X.T @ X)
    k = ev > cut
    return X @ (u[:, k] / np.sqrt(ev[k]))


def _tiles_of_cells(nc, cells):
    """The cells around each vertex of the given cells of the NEST grid of resolution nc (four, or three at eight of the
    vertices): a list of index arrays."""
    k = max(0, 20 - int(np.log2(nc)))
    fine, hc = ducc0.healpix.Healpix_Base(nc << k, "NEST"), ducc0.healpix.Healpix_Base(nc, "NEST")
    top = sum(1 << (2 * b) for b in range(k))                 # x (or half y) index 2^k - 1 in the interleaved bits
    corners = np.concatenate([fine.pix2vec((cells.astype(np.int64) << (2 * k)) + c) for c in (0, top, 2 * top, 3 * top)])
    v = corners[np.unique(np.round(corners * (64 * nc)).astype(np.int64), axis=0, return_index=True)[1]]
    a = np.cross(v, np.where(np.abs(v[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]]))
    a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(v, a)
    around = []
    for t in (np.arange(16) + 0.5) * np.pi / 8:
        x = v + 0.02 / nc * (np.cos(t) * a + np.sin(t) * b)
        around.append(hc.vec2pix(x / np.linalg.norm(x, axis=1)[:, None]))
    around = np.sort(np.array(around), axis=0).T
    tiles = [np.unique(c) for c in around]
    return [np.array(c) for c in sorted({tuple(c) for c in tiles if len(c) > 2})]


class _Kernel:
    """Pixel covariance of a field of harmonic power f_l: spin 0, or spin 2 (Q, U) of E power f[0] and B power f[1]."""

    def __init__(self, f, spin, lmax, reach):
        n = int(np.ceil(min(reach, np.pi) * lmax / 0.02)) + 3           # linear interpolation, error ~ 5e-5
        chord = np.linspace(0, min(2 * np.sin(min(reach, np.pi) / 2), 2.0), n)
        th = 2 * np.arcsin(np.clip(chord / 2, 0, 1))
        self.dt, self.n, self.spin = chord[1], n, spin
        if spin == 0:
            tab = [wigner.wig(f[0], th, 0, 0)]
        else:
            b = f[1] if len(f) > 1 else np.zeros_like(f[0])
            tab = [wigner.wig(f[0] + b, th, 2, 2), wigner.wig(f[0] - b, th, 2, -2)]
        self.tab = [np.ascontiguousarray(t, dtype=float) for t in tab]

    def __call__(self, a, b):
        """Matrix between the points a and b, each (vectors, e_theta, e_phi); spin 2 ordered as (Q..., U...)."""
        dll = _clib.tiles()
        if dll is not None:
            a, b = (np.ascontiguousarray(np.concatenate(v, 1)) for v in (a, b))
            npol = 1 if self.spin == 0 else 2
            out = np.empty((npol * len(a), npol * len(b)))
            dll.tile_kernel(self.spin, len(a), a.ctypes.data, len(b), b.ctypes.data, self.dt, self.n,
                            self.tab[0].ctypes.data, self.tab[-1].ctypes.data, out.ctypes.data)
            return out
        t = a[0] @ b[0].T
        t = np.sqrt(np.maximum(2 - 2 * t, 0)) / self.dt
        i = np.minimum(t.astype(np.int64), self.n - 2)
        t = np.minimum(t - i, 1.0)
        xi = [T[i] * (1 - t) + T[i + 1] * t for T in self.tab]
        if self.spin == 0:
            return xi[0]

        def phase(p, q):              # exp(2 i psi) of the geodesic from p to q in the basis (e_theta, e_phi) at p
            z = p[1] @ q[0].T + 1j * (p[2] @ q[0].T)
            z = z * z
            r = np.abs(z)
            return np.where(r > 1e-24, z / np.where(r > 1e-24, r, 1), 1)
        u, v = phase(a, b), phase(b, a).T
        s, d = 0.5 * xi[0] * (u * v.conj()), 0.5 * xi[1] * (u * v)              # <P P'^*> / 2 and <P P'> / 2
        return np.block([[s.real + d.real, d.imag - s.imag], [d.imag + s.imag, s.real - d.real]])


class _Rings:
    """Transforms of a scalar or of polarization (E, or E and B) on the rings of a grid where the map w is not zero
    (sel: their pixels), or on all of them.  Maps are in single precision if single."""

    def __init__(self, geom, spin, nc, lmax, nthreads, w=None, single=False):
        g = {k: np.asarray(v) for k, v in geom.items()}
        n = g["nphi"].astype(np.int64)
        self.sel = slice(None)
        if w is not None:
            first = g["ringstart"].astype(np.int64)
            c = np.concatenate([[0], np.cumsum(w != 0, dtype=np.int32 if len(w) < 2 ** 31 else np.int64)])
            use = c[first + n] > c[first]
            i, j = np.min(first[use], initial=len(w)), np.max((first + n)[use], initial=0)
            if np.sum(n[use]) == j - i:                                     # contiguous: a view of the map
                self.sel, g["ringstart"] = slice(i, j), (first - i * use).astype(np.uint64)
            else:
                on = np.zeros(len(w) + 1, np.int8)
                np.add.at(on, first[use], 1)
                np.add.at(on, (first + n)[use], -1)
                self.sel = np.flatnonzero(np.cumsum(on, dtype=np.int8)[:-1])
                g["ringstart"] = np.zeros(len(n), np.uint64)
                g["ringstart"][use] = np.searchsorted(self.sel, first[use])
            g = {k: v[use] for k, v in g.items()}
        self.nt, self.dtype = nthreads, np.complex64 if single else np.complex128
        self.kw = dict(spin=spin, lmax=lmax, **g)
        if spin and nc == 1:
            self.kw["mode"] = "GRAD_ONLY"

    def synth(self, x):
        return ducc0.sht.synthesis(alm=x.astype(self.dtype, copy=False), nthreads=self.nt, **self.kw)

    def adj(self, m):
        return ducc0.sht.adjoint_synthesis(map=m, nthreads=self.nt, **self.kw)


def _frame(a, spin):
    """Unit vectors and, for spin 2, e_theta and e_phi at the angles a (n, 2)."""
    ct, st, cp, sp = np.cos(a[:, 0]), np.sin(a[:, 0]), np.cos(a[:, 1]), np.sin(a[:, 1])
    v = np.stack([st * cp, st * sp, ct], 1)
    return (v,) if spin == 0 else (v, np.stack([ct * cp, ct * sp, -st], 1), np.stack([-sp, cp, np.zeros_like(cp)], 1))


class _Grid:
    """HEALPix grid (RING order) with the transforms of a scalar or of polarization (E, or E and B)."""

    def __init__(self, ns, spin, nc, lmax, nthreads):
        self.ns, self.spin, self.nt = int(ns), spin, nthreads
        self.hb = ducc0.healpix.Healpix_Base(self.ns, "RING")
        self.npix = self.hb.npix()
        self.px = np.sqrt(4 * np.pi / self.npix)
        self.sht = _Rings(self.hb.sht_info(), spin, nc, lmax, nthreads, single=True)
        self.synth, self.adj = self.sht.synth, self.sht.adj

    def frame(self, p):
        """Unit vectors and the vectors e_theta, e_phi of the pixels p (vectors only for spin 0)."""
        return _frame(self.hb.pix2ang(p, nthreads=self.nt), self.spin)

    def discs(self, c, rad):
        """Pixels with centres within rad[i] of the unit vector c[i] for each i, and the bounds of each set."""
        ang = np.stack([np.arccos(np.clip(c[:, 2], -1, 1)), np.arctan2(c[:, 1], c[:, 0]) % (2 * np.pi)], 1)
        rg = [self.hb.query_disc(a, min(r, np.pi)) for a, r in zip(ang, rad)]
        n = np.array([len(r) for r in rg])
        rg = np.concatenate(rg)
        m = rg[:, 1] - rg[:, 0]
        end = np.cumsum(m)
        pix = np.arange(end[-1]) - np.repeat(end - m - rg[:, 0], m)
        return pix, np.concatenate([[0], end])[np.concatenate([[0], np.cumsum(n)])]


def _count(sel, bounds):
    """Bounds of the subsets that sel selects from the consecutive sets given by bounds."""
    return np.concatenate([[0], np.cumsum(sel)])[bounds]


def _merge(x, bx, y, by):
    """Interleave the sets of rows x[bx[i]:bx[i+1]] and y[by[i]:by[i+1]]: the merged rows, and their bounds."""
    n = len(bx) - 1
    i = np.concatenate([np.repeat(np.arange(n), np.diff(bx)), np.repeat(np.arange(n), np.diff(by))])
    o = np.argsort(i, kind="stable")
    return np.concatenate([x, y])[o], bx + by


def _tile_factors(fr, d, ba, data, w, bd, K0, K1, K2, nthreads):
    """The matrices V of tiles, V^T V = D^(1/2) Q (Z^T A Z)^-1 Q^T D^(1/2) / 4, or None for a tile without undetermined modes.
    Tile i has the pixels ba[i]:ba[i + 1] of fr (frames as rows) with amplitudes d = D^(1/2), and the points
    bd[i]:bd[i + 1] of data with weights w around it."""
    dll, npol = _clib.tiles(), len(K1.tab)
    nt = len(ba) - 1
    if dll is None:
        def split(x, i, b):
            return np.split(x[b[i]:b[i + 1]], x.shape[1] // 3, 1)
        return _pmap(lambda i: _tile_factor(split(fr, i, ba), d[ba[i]:ba[i + 1]], split(data, i, bd), w[bd[i]:bd[i + 1]],
                                            K0, K1, K2), range(nt), nthreads)
    ba, bd = (np.ascontiguousarray(b, np.int64) for b in (ba, bd))
    fr, d, data, w = (np.ascontiguousarray(x, float) for x in (fr, d, data, w))
    vo = np.concatenate([[0], np.cumsum((npol * np.diff(ba)) ** 2)]).astype(np.int64)
    out, rank = np.empty(vo[-1], np.float32), np.empty(nt, np.int32)
    dll.tiles_build(K1.spin, nt, ba.ctypes.data, fr.ctypes.data, d.ctypes.data, bd.ctypes.data, data.ctypes.data,
                    w.ctypes.data, K1.dt, K1.n, *(t.ctypes.data for K in (K0, K1, K2) for t in (K.tab[0], K.tab[-1])),
                    EIG_CUT[K0.spin // 2], vo.ctypes.data, out.ctypes.data, rank.ctypes.data, dll.linalg, nthreads)
    if np.any(rank == -1):
        raise MemoryError("tiles_build")
    if np.any(rank < 0):
        raise np.linalg.LinAlgError("a tile of the curved-sky preconditioner is not positive definite")
    n = npol * np.diff(ba)
    return [out[vo[i]:vo[i] + rank[i] * n[i]].reshape(rank[i], n[i]) if rank[i] else None for i in range(nt)]


def _tile_factor(fr, d, data, w, K0, K1, K2):
    """One tile of _tile_factors, in Python."""
    npol = len(K1.tab)
    dp = np.tile(d, npol)
    U = _leading_modes(dp[:, None] * K0(fr, fr) * dp, EIG_CUT[K0.spin // 2])
    if not U.shape[1]:
        return None
    dQ = dp[:, None] * U
    H = dQ.T @ (K2(fr, fr) @ dQ)
    if len(w):
        Z = np.sqrt(np.tile(w, npol))[:, None] * (K1(data, fr) @ dQ)
        H += Z.T @ Z
    H[np.diag_indices_from(H)] += 1e-10 * np.trace(H) / len(H)
    V = sl.solve_triangular(np.linalg.cholesky(0.5 * (H + H.T)), dQ.T, lower=True, check_finite=False)
    return (0.5 * V).astype(np.float32)


class _Tiles:
    """The sum of V^T V over the tiles: pixels p, factors V (rank, npol len(p)) kept as 8-bit integers with a scale for each
    row (the sum stays positive semidefinite), in large blocks of memory."""

    BLOCK = 1 << 24

    def __init__(self, npol, npix, nthreads):
        self.npol, self.npix, self.nt = npol, npix, nthreads
        self.n, self.blocks, self.free = 0, [], 0
        self._pix, self._scale, self._V = [], [], []

    def add(self, p, V):
        if self.free < V.size:
            self.free = max(self.BLOCK, V.size)
            self.blocks.append(np.empty(self.free, np.int8))
        i = len(self.blocks[-1]) - self.free
        q = self.blocks[-1][i:i + V.size].reshape(V.shape)
        self.free -= V.size
        s = np.maximum(np.max(np.abs(V), axis=1), 1e-30) / 127
        np.rint(V / s[:, None], out=q, casting="unsafe")
        self._pix.append(p)
        self._scale.append(s.astype(np.float32))
        self._V.append(q)
        self.n += 1

    def finish(self):
        self.pix, self.scale = np.concatenate(self._pix), np.concatenate(self._scale)
        self.po, self.so = (np.concatenate([[0], np.cumsum([len(x) for x in y])]).astype(np.int64)
                            for y in (self._pix, self._scale))
        self.ptr = np.array([v.ctypes.data for v in self._V], np.uintp)
        self.nbytes = sum(v.nbytes for v in self._V) + self.pix.nbytes
        self._pix = self._scale = None
        return self

    def __setstate__(self, state):
        self.__dict__.update(state)
        if hasattr(self, "ptr"):
            self.ptr = np.array([v.ctypes.data for v in self._V], np.uintp)

    def __call__(self, m):
        """Sum over tiles of V^T V m for the map m, which is overwritten if in single precision."""
        m = np.require(m, np.float32, ["C", "W"])
        dll = _clib.tiles()
        if dll is not None:
            if dll.tiles_apply(self.n, self.po.ctypes.data, self.ptr.ctypes.data, self.so.ctypes.data, self.scale.ctypes.data,
                               self.pix.ctypes.data, self.npol, self.npix, m.ctypes.data, self.nt):
                raise MemoryError("tiles_apply")
            return m
        y = np.zeros_like(m)
        for i, V in enumerate(self._V):
            p = self.pix[self.po[i]:self.po[i + 1]]
            V = V * self.scale[self.so[i]:self.so[i + 1], None]
            v = ((V @ m[:, p].ravel()) @ V).reshape(self.npol, -1)
            for c in range(self.npol):
                y[c][p] += v[c]
        return y


class _Level:
    """Approximate inverse of A = 1 + S Y^T w Y S for a scalar (spin 0) or polarization (spin 2, E or E and B) field.

    ns: HEALPix resolution of w; s: (ncomp, lmax + 1) amplitudes S_l; w: inverse variance of each pixel (RING order),
    in units with a reference depth of one per steradian.  The tiles use the coarsest grid that carries the band (lmax <= 2 nside),
    and the finer grid of w enters their matrices where the mask cuts through a pixel.  data: (geometry, weights) of the
    map itself if w is not on its grid.  points: (angles, weights) of its pixels with data, to use them in the tile
    matrices."""

    def __init__(self, ns, s, spin, w, nthreads=1, data=None, points=None):
        self.spin, self.nt = spin, nthreads
        self.nc, self.lmax = len(s), s.shape[1] - 1
        self.g = _Grid(ns, spin, self.nc, self.lmax, nthreads)
        self.w = np.asarray(w, float)
        geom, wo = (self.g.hb.sht_info(), self.w) if data is None else data
        # (double precision for T, for its S/N at low l)
        self.obs = _Rings(geom, spin, self.nc, self.lmax, nthreads, wo, single=spin == 2)
        self.wo = wo[self.obs.sel].astype(np.float32)
        self.l = _alm_l(self.lmax)
        self.s = s
        self.sl = s[:, self.l]
        self.child, self.points = None, points
        self.dense = self.lmax <= L_DENSE
        if self.dense:
            self._factor_dense()
            return
        self.F = 1 / (1 + s ** 2)
        self.Fl = self.F.astype(np.float32)[:, self.l]
        nlo = self.g.ns
        while nlo > 8 and nlo >= self.lmax:
            nlo //= 2
        self.lo = self.g if nlo == self.g.ns else _Grid(nlo, spin, self.nc, self.lmax, nthreads)
        self._make_tiles()
        self._make_child()
        self.w = self.points = None

    def A(self, x):
        m = self.obs.synth(self.sl * x)
        m *= self.wo
        return x + self.sl * self.obs.adj(m)

    # ---- the coarsest level -------------------------------------------------------------------------------------
    def _factor_dense(self):
        """Matrix of A in the real basis (sqrt(2) Re, sqrt(2) Im) of the coefficients, and its Cholesky factor."""
        m = _alm_m(self.lmax)
        lmin = 2 if self.spin else 0
        re, im = np.flatnonzero(self.l >= lmin), np.flatnonzero((self.l >= lmin) & (m > 0))
        self.ix = np.concatenate([re, im])
        self.im = np.repeat([False, True], [len(re), len(im)])
        self.fac = np.where(m[self.ix] > 0, np.sqrt(2.0), 1.0)
        # Y in this basis is Re(u_r exp(i m phi)) on ring r.  The sums over the pixels of a ring need only the Fourier
        # components W of its weights: sum w Re(u e^{im phi}) Re(v e^{in phi}) = Re(u v^* W_{n - m} + u v W_{-n - m}) / 2
        g, lmax, n = self.obs.kw, self.lmax, len(self.ix)
        nr, ms = len(g["theta"]), m[self.ix]
        W = np.zeros((nr, 2 * lmax + 1), complex)
        k = np.arange(2 * lmax + 1)
        for i, (r, nph, ph0) in enumerate(zip(g["ringstart"], g["nphi"], g["phi0"])):
            x = self.wo[int(r):int(r) + int(nph)].astype(float)
            W[i] = np.fft.fft(x)[k % len(x)] * np.exp(-1j * k * ph0)
        U = np.zeros((self.nc * n, (2 if self.spin else 1) * nr), complex)
        fac = self.fac * np.where(self.im, 1j, 1)
        for c in range(self.nc):
            for l in range(lmin, lmax + 1):
                e = np.zeros((2 if self.spin else 1, len(self.l)), complex)
                e[c, self.l == l] = self.s[c, l]
                leg = ducc0.sht.alm2leg(alm=e, spin=self.spin, lmax=lmax, theta=g["theta"], nthreads=self.nt)
                j = np.flatnonzero(self.l[self.ix] == l)
                U[c * n + j] = (leg[:, :, ms[j]].reshape(-1, len(j)) * fac[j]).T
        W, ms = np.tile(W, (U.shape[1] // nr, 1)).T, np.tile(ms, self.nc)
        W = np.concatenate([W[:0:-1].conj(), W])                            # W_k = W[k + 2 lmax]
        H = np.empty((len(U), len(U)))

        def rows(i):
            j, up = np.flatnonzero(ms == i), ms >= i
            v = U[up]
            v = v.conj() * W[ms[up] - i + 2 * lmax] + v * W[2 * lmax - ms[up] - i]
            return j, up, 0.5 * (U[j] @ v.T).real
        for j, up, h in _pmap(rows, range(lmax + 1), self.nt):
            H[np.ix_(j, up)] = h
            H[np.ix_(up, j)] = h.T
        H[np.diag_indices_from(H)] += 1
        self.inv = sl.cho_factor(H, lower=True, overwrite_a=True, check_finite=False)

    def _real(self, x):
        y = x[:, self.ix]
        return (np.where(self.im, y.imag, y.real) * self.fac).ravel()

    def _cplx(self, y):
        out = np.zeros((self.nc, len(self.l)), complex)
        y = y.reshape(self.nc, -1) / self.fac
        n = np.count_nonzero(~self.im)
        out[:, self.ix[:n]] = y[:, :n]
        out[:, self.ix[n:]] += 1j * y[:, n:]
        return out

    # ---- tiles --------------------------------------------------------------------------------------------------
    def _edge_distance(self, seen, dmax):
        """The masked pixels within dmax of a pixel with data, and the pixels with data next to the mask (a k-d tree)."""
        g = self.lo
        front, rim, out = np.flatnonzero(seen), None, []
        near = np.zeros(g.npix, bool)
        if not len(front):
            return front, None
        for _ in range(int(np.ceil(1.5 * dmax / g.px)) + 1):                  # grow the observed region ring by ring
            new, hit = [], []
            for i in range(0, len(front), 1 << 20):
                nb = g.hb.neighbors(front[i:i + (1 << 20)], nthreads=self.nt)
                h = (nb >= 0) & ~seen[nb]
                new.append(np.unique(nb[h & ~near[nb]]))
                hit.append(h.any(1))
            new = np.unique(np.concatenate(new))
            if rim is None:                                             # pixels with data next to the mask
                rim = front[np.concatenate(hit)]
            if not len(new):
                break
            near[new] = True
            out.append(new)
            front = new
        if not out:
            return np.zeros(0, int), None
        p, tree = np.concatenate(out), cKDTree(g.frame(rim)[0])
        return p[tree.query(g.frame(p)[0], workers=self.nt)[0] < dmax], tree

    def _edge_taper(self):
        """Factor t_l of the tile functions, one unless S^2 is large at lmax: the sharp end of the band gives them
        side lobes that couple distant tiles in proportion to it."""
        x = np.clip((np.arange(self.lmax + 1) / self.lmax - ROLL) / (1 - ROLL), 0, 1)
        e = np.minimum(1, np.maximum(self.s[:, -1:] ** 2 / LEAK, 1) ** -0.5)
        return e ** (x ** 2)

    def _make_interior(self, seen, near, rim, t):
        """The term U U^T, U = J_a Y^T chi Y J_b, for the masked sky away from the data, on a Gauss-Legendre grid: chi
        rises from zero to one between the distances EDGE from the data."""
        lmax, unit = self.lmax, np.pi / self.lmax
        nph = ducc0.fft.good_size(2 * lmax + 2, True)
        th = ducc0.misc.GL_thetas(lmax + 1)
        ang = np.stack([np.repeat(th, nph), np.tile(np.arange(nph) * (2 * np.pi / nph), lmax + 1)], 1)
        state = np.where(seen, 0, 2)                                        # data, next to the data, deep in the mask
        state[near] = 1
        state = state[self.lo.hb.ang2pix(ang, nthreads=self.nt)]
        chi = np.where(state == 2, 1.0, 0.0)
        k = np.flatnonzero(state == 1)
        if len(k):
            st, ct, ph = np.sin(ang[k, 0]), np.cos(ang[k, 0]), ang[k, 1]
            dist = rim.query(np.stack([st * np.cos(ph), st * np.sin(ph), ct], 1), workers=self.nt)[0]
            x = (dist / unit - EDGE[0]) / (EDGE[1] - EDGE[0])
            chi[k] = np.where(x > 0, 0.5 * (1 + erf(5 * (x - 0.5))), 0.0)
        chi *= np.repeat(ducc0.misc.GL_weights(lmax + 1, nph), nph)
        geom = dict(theta=th, nphi=np.full(lmax + 1, nph, np.uint64), phi0=np.zeros(lmax + 1),
                    ringstart=np.arange(lmax + 1, dtype=np.uint64) * np.uint64(nph))
        self.inn = _Rings(geom, self.spin, self.nc, lmax, self.nt, chi, single=True)
        self.chi = chi[self.inn.sel].astype(np.float32)
        hp = 1 - np.exp(-(np.arange(lmax + 1) / (HIGHPASS * lmax)) ** 2)
        sr = np.sqrt(self.s ** 2 + 1)
        self.ja = (t * hp / sr).astype(np.float32)[:, self.l]
        self.jb = ((sr * hp / (SOFT + hp ** 2)) ** 2).astype(np.float32)[:, self.l]

    def _distant(self, f, r0, r1):
        """Spectrum of the kernel K K^T, with K the kernel Y f Y^T at separations beyond r0 to r1 only: the energy that
        signals of a tile have at the data that are not near it, for data of unit weight per steradian."""
        lmax = 2 * self.lmax
        th, wt = wigner.gl_nodes(2 * lmax)
        wt = np.pi * wt * (1 + erf(4 * ((th - r0) / (r1 - r0) - 0.5)))
        if self.spin == 0:
            return wigner.wigc(wt * wigner.wig(f[0], th, 0, 0), th, 0, 0, lmax)[None] ** 2
        b = f[1] if len(f) > 1 else np.zeros_like(f[0])
        p, m = (wigner.wigc(wt * wigner.wig(f[0] + i * b, th, 2, 2 * i), th, 2, 2 * i, lmax) for i in (1, -1))
        return 0.25 * np.stack([p + m, p - m]) ** 2

    def _make_tiles(self):
        g, lmax = self.lo, self.lmax
        wp, unit = 4 * np.pi / g.npix, np.pi / lmax
        w = _rebin(self.w, self.g.ns, g.ns)
        G = self.s ** 2
        t = self._edge_taper()
        self.h = (self.s * self.F * t).astype(np.float32)[:, self.l]
        self.tiles, self.chi = None, None
        d = np.where(w < SHALLOW * wp, wp - w, 0.0)
        if not np.any(d):
            return
        d = np.sqrt(d)
        seen = w > 1e-6 * wp
        # interior of the mask
        near, rim = self._edge_distance(seen, EDGE[1] * unit)
        need = seen & (d > 0)
        need[near] = True
        if np.any(~seen & ~need):
            self._make_interior(seen, near, rim, t)
        if self.points is not None:                                     # points of the map in the pixels of the grid
            i = g.hb.ang2pix(self.points[0], nthreads=self.nt)
            o = np.argsort(i, kind="stable")
            pn = np.bincount(i, minlength=g.npix)
            p0 = np.cumsum(pn) - pn
            xf, pw = np.concatenate(_frame(self.points[0][o], self.spin), 1), self.points[1][o]
        # pixels where the mask cuts through: their data are integrated on the finer grid
        f, cut = self.g, None
        if f is not g and self.points is None:
            q = (f.ns // g.ns) ** 2
            fn, gn = ducc0.healpix.Healpix_Base(f.ns, "NEST"), ducc0.healpix.Healpix_Base(g.ns, "NEST")
            sf = np.zeros(g.npix, bool)
            pf = np.flatnonzero(self.w > 1e-6 * 4 * np.pi / f.npix)
            n = np.bincount(f.hb.ring2nest(pf) // q, minlength=g.npix)
            sf[gn.nest2ring(np.flatnonzero((n > 0) & (n < q)))] = True
            cut = sf
        # cells and tiles
        k = min(max(int(np.ceil(np.log2(CELL * unit / g.px) - 0.1)), 1), max(int(np.log2(g.ns)) - 2, 0))
        nc = g.ns >> k
        gn = ducc0.healpix.Healpix_Base(g.ns, "NEST")
        cells = np.unique(g.hb.ring2nest(np.flatnonzero(need)) >> (2 * k))
        members = _tiles_of_cells(nc, cells)
        cell = (1 << k) * g.px
        reach = 2.9 * cell + REACH * unit
        K0, K1 = (_Kernel(f, self.spin, lmax, 2 * reach) for f in (G * self.F, G * self.F * t))
        far = self._distant(G * self.F * t, REACH * unit, REACH * unit + 2 * cell) * np.sum(self.w) / (4 * np.pi)
        far[:self.nc, :lmax + 1] += G * (self.F * t) ** 2
        K2 = _Kernel(far, self.spin, lmax, 2 * reach)
        sub = np.arange(1 << (2 * k))

        rows = lambda fr: np.concatenate(fr, 1)                                              # noqa: E731
        tiles = _Tiles(1 if self.spin == 0 else 2, g.npix, self.nt)
        for i in range(0, len(members), CHUNK):
            cs = members[i:i + CHUNK]
            p = gn.nest2ring(((np.concatenate(cs)[:, None] << (2 * k)) + sub).ravel(), nthreads=self.nt)
            use = need[p]
            bp = _count(use, np.concatenate([[0], np.cumsum([len(c) for c in cs])]) * len(sub))
            p = p[use]
            some = np.diff(bp) > 0
            if not np.any(some):
                continue
            bp = np.concatenate([[0], bp[1:][some]])
            fr = g.frame(p)
            c = np.add.reduceat(fr[0], bp[:-1])
            c /= np.linalg.norm(c, axis=1)[:, None]
            r = np.minimum.reduceat(np.sum(fr[0] * np.repeat(c, np.diff(bp), axis=0), 1), bp[:-1])
            nb, bn = g.discs(c, np.arccos(np.clip(r, -1, 1)) + REACH * unit)
            use = seen[nb] if self.points is None else pn[nb] > 0
            nb, bn = nb[use], _count(use, bn)
            if self.points is not None:
                n = pn[nb]
                end = np.cumsum(n)
                k_ = np.arange(end[-1] if len(end) else 0) + np.repeat(p0[nb] - end + n, n)
                data, wj, bn = xf[k_], pw[k_], np.concatenate([[0], end])[bn]
            elif cut is None:
                data, wj = rows(g.frame(nb)), w[nb]
            else:
                c = cut[nb]
                fine = fn.nest2ring((g.hb.ring2nest(nb[c])[:, None] * q + np.arange(q)).ravel(), nthreads=self.nt)
                use = self.w[fine] > 0
                bf, fine = _count(use, _count(c, bn) * q), fine[use]
                nb, bn = nb[~c], _count(~c, bn)
                wj = _merge(w[nb], bn, self.w[fine], bf)[0]
                data, bn = _merge(rows(g.frame(nb)), bn, rows(f.frame(fine)), bf)
            V = _tile_factors(rows(fr), d[p], bp, data, wj, bn, K0, K1, K2, self.nt)
            for j, v in enumerate(V):
                if v is not None:
                    tiles.add(p[bp[j]:bp[j + 1]].astype(np.int64), v)
        if tiles.n:
            self.tiles = tiles.finish()

    def _window(self, x):
        m = self.inn.synth(x)
        m *= self.chi
        return self.inn.adj(m)

    def correct(self, q):
        """(T + interior) q."""
        out = np.zeros_like(q)
        if self.tiles is not None:
            out += self.h * self.lo.adj(self.tiles(self.lo.synth(self.h * q)))
        if self.chi is not None:
            out += self.ja * self._window(self.jb * self._window(self.ja * q))
        return out

    # ---- the next level and the sweep ---------------------------------------------------------------------------
    def _make_child(self):
        lmax = self.lmax
        lk = int(np.ceil(lmax / 2)) if lmax / 2 > 0.75 * L_DENSE else min(L_DENSE, lmax - 1)
        nk = self.g.ns
        while nk // 2 >= lk and nk > 8:                     # (twice the resolution of the band: edges of the mask)
            nk //= 2
        w = _rebin(self.w, self.g.ns, nk)
        taper = np.exp(-(np.arange(lk + 1) / (TAPER * lk)) ** 4)
        self.keep = self.l <= lk
        self.w = None
        self.child = _Level(nk, self.s[:, :lk + 1] * taper, self.spin, w, self.nt)
        self.taper = taper[self.child.l]

    def __call__(self, r):
        if self.dense:
            return self._cplx(sl.cho_solve(self.inv, self._real(r), check_finite=False))
        x = self.Fl * r
        q = r - self.A(x)
        y = self.correct(q)
        y[:, self.keep] += self.taper * self.child(self.taper * q[:, self.keep])
        return x + y + self.Fl * (q - self.A(y))

    def stats(self):
        """(resolution, lmax, number of tiles, MB of their matrices) of each level."""
        t = getattr(self, "tiles", None)
        out = [(self.g.ns, self.lmax, 0 if t is None else t.n, 0.0 if t is None else t.nbytes / 1e6)]
        return out + (self.child.stats() if self.child is not None else [])


def _rebin(w, ns, nk):
    """Sum of the RING map w over the pixels of the coarser resolution nk."""
    if nk == ns:
        return w
    n = np.empty(len(w))
    n[ducc0.healpix.Healpix_Base(ns, "RING").ring2nest(np.arange(len(w)))] = w
    hk = ducc0.healpix.Healpix_Base(nk, "RING")
    return n.reshape(-1, (ns // nk) ** 2).sum(1)[hk.ring2nest(np.arange(hk.npix()))]


def _healpix_weights(noise, spin, ns):
    """Inverse variance of each pixel of the HEALPix grid ns (RING order) from the depth map of the noise model."""
    w = noise.ninv_T if spin == 0 else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])
    if noise.nside is not None and noise.nside >= ns and noise.nside & (noise.nside - 1) == 0:
        return _rebin(w, noise.nside, ns)
    # other grids: the depth of the nearest pixel at 16 points of each pixel
    g = noise.geom
    dens = w / noise.wpix
    theta, nphi, start = np.asarray(g["theta"]), np.asarray(g["nphi"]).astype(int), np.asarray(g["ringstart"]).astype(int)
    order = np.argsort(theta)
    mid = 0.5 * (theta[order][1:] + theta[order][:-1])
    hb = ducc0.healpix.Healpix_Base(4 * ns, "RING")
    out = np.empty(hb.npix())
    for i in range(0, len(out), 1 << 22):
        a = hb.pix2ang(np.arange(i, min(i + (1 << 22), len(out))), nthreads=noise.nthreads)
        r = order[np.searchsorted(mid, a[:, 0])]
        j = np.rint((a[:, 1] - np.asarray(g["phi0"])[r]) * nphi[r] / (2 * np.pi)).astype(int) % nphi[r]
        out[i:i + (1 << 22)] = dens[start[r] + j]
    return _rebin(out * (4 * np.pi / len(out)), 4 * ns, ns)


class _ScalarOrSpin2:
    """Preconditioner of one field on 2 <= l <= lmax from the levels.  Maps on other grids than the one of the
    tiles are resampled for the tile matrices and the coarse levels only.  w0: reference depth per steradian."""

    def __init__(self, noise, s, spin, w0):
        lmax = s.shape[1] - 1
        ns = 8
        while 2 * ns < lmax:
            ns *= 2
        w = noise.ninv_T if spin == 0 else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])
        # The sweep needs F A < 2, so that the few pixels much deeper than the reference count as less deep.  For HEALPix
        # above lmax = 2 nside, and other grids too coarse for an exact quadrature, the reference depth includes the norm
        # of the quadrature, which exceeds one
        points, top = None, 1.5 * w0
        if noise.nside is None or lmax > 2 * noise.nside:
            w0 = w0 * max(1.0, noise.dual_quad_norm())
        data = noise.geom, np.minimum(w, top * noise.wpix) / w0
        nested = noise.nside is not None and noise.nside & (noise.nside - 1) == 0
        if nested and noise.nside <= ns:
            ns, data, w = noise.nside, None, data[1]
        else:
            ns *= 2
            w = np.minimum(_healpix_weights(noise, spin, ns), top * 4 * np.pi / (12 * ns ** 2)) / w0
            if not nested and len(data[1]) < 100 * ns ** 2:               # a grid too sparse to be resampled at edges
                g = noise.geom
                k = np.flatnonzero(data[1] > 0)
                n, start = (np.asarray(g[x]).astype(np.int64) for x in ("nphi", "ringstart"))
                o = np.argsort(start)
                r = o[np.searchsorted(start[o], k, side="right") - 1]
                ph = np.asarray(g["phi0"])[r] + 2 * np.pi * (k - start[r]) / n[r]
                points = np.stack([np.asarray(g["theta"])[r], ph % (2 * np.pi)], 1), data[1][k]
        s = np.array(s, float) * np.sqrt(w0)
        self.low = None
        if spin == 0:
            s[:, :2] = s[:, 2:3]
        self.level = _Level(ns, s, spin, w, noise.nthreads, data, points)
        if spin == 0:
            # M - M E (E^T M E)^-1 E^T M: the inverse, on l >= 2, of the restriction of M^-1 to l >= 2
            l, m = self.level.l, _alm_m(lmax)
            i0, i1, i2 = (int(np.flatnonzero((l == a) & (m == b))[0]) for a, b in ((0, 0), (1, 0), (1, 1)))
            basis = [(i0, 1.0), (i1, 1.0), (i2, np.sqrt(0.5)), (i2, 1j * np.sqrt(0.5))]
            self.low, self.lowm = l < 2, basis
            self.ME = []
            for i, c in basis:
                e = np.zeros((1, len(l)), complex)
                e[0, i] = c
                self.ME.append(self.level(e))
            self.G = np.linalg.inv(np.array([self._comp(x) for x in self.ME]))

    def _comp(self, x):
        return np.array([(x[0, i] * np.conj(c)).real * (1 if j < 2 else 2) for j, (i, c) in enumerate(self.lowm)])

    def __call__(self, r):
        if self.low is None:
            return self.level(r)
        y = self.level(np.where(self.low, 0, r))
        for g, x in zip(self.G @ self._comp(y), self.ME):
            y = y - g * x
        y[:, self.low] = r[:, self.low]                         # (no signal: A = 1)
        return y


def _reference_depth(noise, spin):
    from .flatstrip import _typical_peak
    w = noise.ninv_T if spin == 0 else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])
    return _typical_peak(w / noise.wpix)


class TilePrecond:
    """Tile preconditioner of the whitened phi = 0 operator 1 + S B Y^T N^-1 Y B S (S = C^(1/2)) for masks of any shape.

    Polarization uses the mean of the weights of Q and U.  T and polarization are treated separately after the congruence
    with diag(C)^(1/2) S^-1, which decouples T and E up to their correlation.  Each uses its tiles up to the multipole cap
    of the ring-block preconditioners, and the isotropic inverse above it.  supported() tells whether the beams and
    spectra allow it."""

    is_multi_axis = True
    is_disjoint = False
    REQUIRES = ("it needs beams and spectra without zeros from l = 2 to 256 and to the highest multipole with "
                "C_l/N_l > 2 (or to ring_lmax), no signal in T at l < 2, and no T-B or E-B correlation")

    @staticmethod
    def _amplitudes(noise, C, fields, caps):
        """(spin, S b up to the cap) for each of T and P with signal."""
        out = []
        if "T" in fields and caps["T"] >= 2:
            lt = caps["T"]
            out.append((0, (np.sqrt(np.maximum(C[:lt + 1, 0, 0], 0)) * noise.beam_T[:lt + 1])[None]))
        lp = max(caps["E"], caps["B"])
        if "E" in fields and lp >= 2:
            c = [np.sqrt(np.maximum(C[:lp + 1, i, i], 0)) * noise.beam_P[:lp + 1] for i in (1, 2)]
            out.append((2, np.array(c if np.any(c[1] > 0) else c[:1])))
        return out

    @classmethod
    def supported(cls, noise, C, fields, l_mb_max=None):
        """The kernels are compact only if S b has no zeros at 2 <= l <= cap; T and E need signal, T none at l < 2."""
        from .wiener import _auto_l_mb_fields
        C = np.asarray(C, float)
        amps = cls._amplitudes(noise, C, fields, _auto_l_mb_fields(noise, C, fields, noise.lmax_dat, l_mb_max))
        if "E" in fields and (np.any(C[:, 1, 2] != 0) or ("T" in fields and np.any(C[:, 0, 2] != 0))):
            return False
        return bool(amps) and all(np.all(s[:, 2:] > 0) and (spin or not np.any(s[:, :2])) for spin, s in amps)

    def __init__(self, op, noise, C, fields, M_iso=None, l_mb_max=None):
        from .wiener import FIELDS, PerMode, _auto_l_mb_fields, _blas_single_thread, _CurvedDatOp
        ld, lu = int(op.lmax_dat), int(op.lmax_unl)
        C = np.asarray(C, float)
        self.ld, self.lu, self.fields = ld, lu, fields
        S = PerMode(op, C[:lu + 1], "unl", fields).sqrt()
        self.M_iso = M_iso if M_iso is not None else S.one_plus_inv(
            PerMode(op, noise.mean_Ninv_spec("full"), "unl", fields))
        self.S_d = PerMode(_CurvedDatOp(op), C[:ld + 1], "dat", fields).sqrt()
        self.M_iso_d = self.S_d.one_plus_inv(PerMode(_CurvedDatOp(op), noise.mean_Ninv_spec("full"), "dat", fields))
        self.l_mb_fields = _auto_l_mb_fields(noise, C, fields, ld, l_mb_max)
        amps = self._amplitudes(noise, C, fields, self.l_mb_fields)
        self.l_mb = max(self.l_mb_fields.values())
        self.active = bool(amps)
        l_d = _alm_l(ld)
        self.low = l_d <= self.l_mb
        lb = l_d[self.low]
        # T_l = S^-1 diag(C)^(1/2) of (T, E)
        self.T = None
        if fields == "TEB" and np.any(C[:self.l_mb + 1, 0, 1] != 0):
            t = np.tile(np.eye(2), (self.l_mb + 1, 1, 1))
            for l in range(2, self.l_mb + 1):
                S2, c = self.S_d.table[l][:2, :2], C[l]
                if c[0, 0] > 0 and c[1, 1] > 0 and np.linalg.det(S2) > 1e-24 * np.trace(S2) ** 2:
                    t[l] = np.linalg.solve(S2, np.diag(np.sqrt([c[0, 0], c[1, 1]])))
            self.T = t[lb]
        nf = len(FIELDS[fields])
        Ninv = noise.mean_Ninv_spec("full")
        self.tail = np.array([(1 / (1 + C[:self.l_mb + 1, i, i] * Ninv[:self.l_mb + 1, i, i]))[lb] for i in FIELDS[fields]])
        self.parts = []
        if _clib.tiles() is None:
            warnings.warn("the tile preconditioner runs without its C kernels (no compiler found), which is much slower",
                          RuntimeWarning, stacklevel=2)
        for spin, s in amps:
            first = 0 if spin == 0 else nf - 2
            w0 = _reference_depth(noise, spin)
            if not w0 > 0:                                                  # no data: A = 1
                continue
            with _blas_single_thread():                                     # (the tiles are set up in parallel)
                M = _ScalarOrSpin2(noise, s, spin, w0)
            self.parts.append((slice(first, first + len(s)), lb < s.shape[1], M))

    def apply_dat(self, r_dat, M_iso_dat=None):
        out = (M_iso_dat if M_iso_dat is not None else self.M_iso_d)(r_dat)
        if not self.active:
            return out
        r = r_dat[:, self.low]
        T = self.T
        if T is not None:
            r[0], r[1] = T[:, 0, 0] * r[0] + T[:, 1, 0] * r[1], T[:, 0, 1] * r[0] + T[:, 1, 1] * r[1]
        y = self.tail * r
        for c, k, M in self.parts:
            y[c, k] = M(r[c][:, k])
        if T is not None:
            y[0], y[1] = T[:, 0, 0] * y[0] + T[:, 0, 1] * y[1], T[:, 1, 0] * y[0] + T[:, 1, 1] * y[1]
        out[:, self.low] = y
        return out

    def apply_dat_batch(self, R_dat, M_iso_dat=None):
        return np.stack([self.apply_dat(r, M_iso_dat=M_iso_dat) for r in R_dat])

    def _embed(self, R, apply):
        if self.lu == self.ld:
            return apply(R, M_iso_dat=self.M_iso)
        keep = _alm_l(self.lu) <= self.ld
        out = np.stack([self.M_iso(r) for r in R]) if R.ndim == 3 else self.M_iso(R)
        out[..., keep] = apply(R[..., keep])
        return out

    def apply_batch(self, R_batch):
        return self._embed(R_batch, self.apply_dat_batch)

    def __call__(self, r):
        return self._embed(r, self.apply_dat)

    def factor_nbytes(self):
        """Memory of the tile matrices and dense blocks."""
        n, L = 0, [M.level for _, _, M in self.parts]
        while L:
            x = L.pop()
            if x.dense:
                n += x.inv[0].nbytes
            else:
                n += x.tiles.nbytes if x.tiles is not None else 0
                L.append(x.child)
        return n
