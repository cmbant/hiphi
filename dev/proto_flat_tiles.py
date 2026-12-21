"""Prototype: overlapping Schwarz on the missing-weight pixels, for any flat footprint, holes and depth map.

With w_max the peak weight, A = A_full - U U^T, where A_full (uniform depth, whole box) is diagonal in l and U has one
column per pixel with missing weight dw = w_max - w (masked, apodized or shallower).  Woodbury gives the exact inverse
    A^-1 = F + F U K^-1 U^T F,   F = A_full^-1,   K = 1 - U^T F U,
and K is a table look-up (F is translation invariant).  K^-1 is replaced by the sum of the inverses of K on
overlapping square tiles of pixels, so an application costs two FFT pairs and small dense products.  Each tile inverse
is stored as 1 + V E V^T (rank about the number of modes in the tile, so oversampled pixels cost little); all
completely masked tiles share one.

Usage: python dev/proto_flat_tiles.py FIELDS CASE DEPTH [n] [lmax] [core] [overlap] [lensed 0/1]   (box 15 deg n / 256)"""
import sys
import time
import warnings

import numpy as np
import qebias as qb
from qebias import spectra
from qebias.iterative import FlatPixelNoise, MAPLensing, gaussian_beam
from qebias.iterative.flatstrip import make_flat_strip_precond
from qebias.iterative.wiener import PerMode, _blas_single_thread, _get_ring_pool, _solve_harm_pcg_energy


class TileSchwarz:
    is_multi_axis = True            # (allows the inner solves of the lensed solver 250 iterations)

    def __init__(self, op, noise, S, fields, core=16, overlap=8, drop=0.03, nt=4):
        n = self.n = noise.n
        self.noise, self.S, self.nt = noise, S, nt
        self.F = S.one_plus_inv(PerMode(op, noise.max_Ninv_spec(int(op.lmax_dat)), "dat", fields))
        groups = []                                          # pixel channels per group: T, then (Q, U)
        w = []
        if "T" in fields:
            groups.append([0])
            w.append(noise.ninv_T)
        if "E" in fields:
            groups.append([len(w), len(w) + 1])
            w += [0.5 * (noise.ninv_P[0] + noise.ninv_P[2])] * 2
        dw = [np.where(x.max() - x > 1e-3 * x.max(), x.max() - x, 0.0) for x in w]
        self.sdw = np.stack([np.sqrt(x) for x in dw])
        nc = len(w)
        k = np.zeros((nc, nc, n, n))
        for b in range(nc):
            e = np.zeros((nc, n, n))
            e[b, 0, 0] = 1.0
            k[:, b] = self._syn(self.F(self._adj(e)))
        self.tiles, cache = [], {}
        jobs = []
        width = core + 2 * overlap
        for g in groups:
            sg, full = self.sdw[g[0]], self.sdw[g[0]].max()
            for i in range(0, n, core):
                for j in range(0, n, core):
                    I, J = np.meshgrid(np.arange(i - overlap, i + core + overlap) % n,
                                       np.arange(j - overlap, j + core + overlap) % n, indexing="ij")
                    s = sg[I, J]
                    if np.any(s[overlap:overlap + core, overlap:overlap + core] > 0):
                        jobs.append((g, I[s > 0], J[s > 0], s[s > 0], np.all(s > (1 - 1e-6) * full)))

        def invert(job):
            g, p, q, s, _ = job
            m = len(p)
            K = np.empty((len(g) * m,) * 2)
            for a, ga in enumerate(g):
                for b, gb in enumerate(g):
                    K[a * m:(a + 1) * m, b * m:(b + 1) * m] = \
                        -s[:, None] * s * k[ga, gb][(p[:, None] - p) % n, (q[:, None] - q) % n]
            ev, V = np.linalg.eigh(K)                        # eigenvalues of -U^T F U, in (-1, 0]
            x = -ev / (1.0 + ev)
            keep = x > drop
            return (V[:, keep] * np.sqrt(x[keep])).astype(np.float32)

        first = {}
        for t, job in enumerate(jobs):
            if job[4]:
                first.setdefault(job[0][0], t)
        todo = [t for t, job in enumerate(jobs) if not job[4] or first[job[0][0]] == t]
        with _blas_single_thread():
            for t, V in zip(todo, _get_ring_pool(nt).map(lambda t: invert(jobs[t]), todo)):
                cache[t] = V
        for t, (g, p, q, s, is_full) in enumerate(jobs):
            self.tiles.append((g, p * n + q, cache[first[g[0]]] if is_full else cache[t]))
        self.nbytes = sum(V.nbytes for V in cache.values())
        self.rank = max((V.shape[1] for V in cache.values()), default=0)

    def _syn(self, v):
        return np.stack(self.noise.signal_to_data(self.S(v)))

    def _adj(self, m):
        return self.S(self.noise.adj_beam(tuple(m)))

    def apply_dat(self, r, M_iso_dat=None):
        z = self.F(r)
        m = (self.sdw * self._syn(z)).reshape(len(self.sdw), -1)

        def run(chunk):
            o = np.zeros_like(m)
            for g, p, V in chunk:
                x = m[np.ix_(g, p)].ravel()
                y = x + V @ (x.astype(np.float32) @ V)
                o[np.ix_(g, p)] += y.reshape(len(g), -1)
            return o
        with _blas_single_thread():
            o = sum(_get_ring_pool(self.nt).map(run, [self.tiles[i::self.nt] for i in range(self.nt)]))
        return z + self.F(self._adj(self.sdw * o.reshape(self.sdw.shape)))

    def apply_dat_batch(self, R, M_iso_dat=None):
        return np.stack([self.apply_dat(r) for r in R])

    __call__ = apply_dat
    apply_batch = apply_dat_batch


class StripTile:
    """Symmetric product: strip sweep of the bounding rectangle, tiles, strip sweep.  The strips carry the global part
    (the tiles alone slow down as the box grows), the tiles whatever the rectangle does not describe."""
    is_multi_axis = True

    def __init__(self, op, noise, S, fields, core=16, overlap=8, nt=4):
        self.A0 = lambda u: u + S(noise.apply_Ninv(S(u)))
        self.T = TileSchwarz(op, noise, S, fields, core, overlap, nt=nt)
        self.Q = make_flat_strip_precond(op, noise, S, fields)

    def apply_dat(self, r, M_iso_dat=None):
        if self.Q is None:                                   # no edge along either axis
            return self.T(r)
        x = self.Q(r)
        x = x + self.T(r - self.A0(x))
        return x + self.Q(r - self.A0(x))

    __call__ = apply_dat


def footprint(case, n):
    xx, yy = np.mgrid[0:n, 0:n] / n
    X, Y = xx - 0.5, yy - 0.5
    g = np.ones((n, n))
    if "disc" in case:
        g = g * (np.hypot(X, Y) < 0.35)
    if "oct" in case:
        g = g * ((np.abs(X) < 0.35) & (np.abs(Y) < 0.35) & (np.abs(X + Y) < 0.5) & (np.abs(X - Y) < 0.5))
    if "square" in case:
        g = g * (np.abs(X) < 0.35) * (np.abs(yy - 0.45) < 0.3)
    if "blob" in case:                                        # irregular outline, with a bay and an island
        th = np.arctan2(Y, X)
        g = g * ((np.hypot(X, Y) < 0.30 + 0.05 * np.cos(3 * th + 1) + 0.03 * np.sin(7 * th)) |
                 (np.hypot(X - 0.4, Y + 0.4) < 0.06))
    if "apod" in case:
        r = np.hypot(X, Y)
        g = g * np.clip((0.4 - r) / 0.08, 0, 1) ** 2
    if "depth" in case:
        g = g / (1.0 + 1.3 * (0.5 + 0.5 * np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy)))
    if "holes" in case:
        rng = np.random.default_rng(3)
        for _ in range(30):
            i, j = rng.integers(0, n - 4, 2)
            g[i:i + 3, j:j + 3] = 0
    return g


def setup(fields, case, depth, n=256, ld=1500, boxdeg=15.0, fwhm=4.0):
    box = np.radians(boxdeg)
    exp = qb.Experiment(delta_T=depth, fwhm=fwhm, lmin=2, lmax_T=ld, lmax_P=ld)
    beam = gaussian_beam(fwhm, ld, lmin=2)
    nT = footprint(case, n) * (box / n) ** 2 / (depth * spectra.ARCMIN) ** 2
    noise = FlatPixelNoise(n, box, ld, ninv_T=nT if "T" in fields else None, ninv_P=nT / 2 if "E" in fields else None,
                           beam_T=beam, beam_P=beam, fields=fields, nthreads=4)
    mp = MAPLensing(exp, fields, noise=noise, mf="none", nthreads=4)
    data, phi = mp.simulate(rng=1)
    kw = {}
    if "T" in fields:
        kw["t"] = data[0]
    if "E" in fields:
        kw["q"], kw["u"] = data[-2], data[-1]
    return mp, noise, noise.prepare_data(**kw), phi


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    fields, case, depth = sys.argv[1], sys.argv[2], float(sys.argv[3])
    n, ld, core, ov, lens = [int(a) for a in sys.argv[4:]] + [256, 1500, 16, 8, 1][len(sys.argv) - 4:]
    mp, noise, d, phi = setup(fields, case, depth, n, ld, 15.0 * n / 256)
    op, wf = mp.op, mp.wf
    build = {}

    def get(which):                                          # stands in for WienerFilter._get_flat_strip
        if which not in build:
            S = (wf.S._new(wf.S.table * op.band_dat.ravel()[:, None, None]) if which == "unl"
                 else PerMode(op, wf._Clen_arr, "dat", fields).sqrt())
            t = time.time()
            M = StripTile(op, noise, S, fields, core, ov)
            print(f"  setup {which}: {time.time() - t:.1f}s, {len(M.T.tiles)} tiles, rank <= {M.T.rank}, "
                  f"{M.T.nbytes / 1e6:.0f} MB", flush=True)
            build[which] = (S, M)
        return build[which]
    wf._get_flat_strip, wf._flat_strip_ok = get, lambda: True
    print(f"{fields} {case} {depth} muK' n={n} lmax={ld} core={core} overlap={ov}", flush=True)
    for st, tag in [(None, "phi = 0")] + ([(op.deflection(phi), "lensed")] if lens else []):
        t = time.time()
        _, _, _, info = wf.solve(st, d, tol=1e-6, maxiter=200, method="dual_fcg")
        print(f"  {tag}: {info['iters']} iterations, residual {info['residuals'][-1]:.0e}, "
              f"converged {info['converged']}, {time.time() - t:.1f}s", flush=True)
