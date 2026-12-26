"""Flat-sky preconditioners for the Wiener filter under pixel noise: strip blocks, the counterpart of the per-m ring
blocks of the sphere, and overlapping pixel tiles for footprints that strips do not describe.

Strips.  For an inverse-noise weight that depends on one lattice direction only (a pixel axis or a diagonal), the
whitened operator
    A = I + S^1/2 B^T P^T w P B S^1/2
couples Fourier modes along that direction only, through the circulant what(l - l').  Each block, over the modes it
couples and over the fields (T, E and B together, so the TE correlation and the E-B coupling of the mask are kept), is
inverted directly; the FFT quadrature is exact, so the blocks are the exact inverse for such a weight, up to the modes with
negligible signal that are left out (_StripBlockPrecond).  A patch
bounded along both directions uses the two strips of its peak weights in a symmetric multiplicative sweep: this is
overlapping Schwarz on the masked region, each strip solving for the part of it that it contains.

Tiles.  With w_max the peak weight, A = A_full - U U^T, where A_full (uniform depth on the whole box) is diagonal in l
and U = S^1/2 B^T P^T (w_max - w)^1/2 has a column for each pixel of missing weight.  Then
    A^-1 = F + F U (1 - U^T F U)^-1 U^T F,    F = A_full^-1,
with U^T F U a table look-up.  The inverse in the middle is replaced by the sum of its inverses on overlapping square
tiles, divided by the number of tiles over a pixel, which handles any outline, holes and apodization locally; the strips, applied before and after the
tiles, carry the part that is global across the box."""

import numpy as np

from . import _clib
from .flatband import run_threads

FIELDS = {"T": [0], "EB": [1, 2], "TEB": [0, 1, 2]}


class _StripBlockPrecond:
    """Inverse of I + S^1/2 B^T P^T w_ref P B S^1/2 for reference weights w_T, w_P (inverse variance per pixel, as
    ninv_T and the larger eigenvalue of the 2 x 2 weight of Q and U) that vary along one lattice direction only: axis 0 or 1 (profiles
    over that pixel index), 2 (over (i + j) mod n) or 3 (over (i - j) mod n), the last two for the diagonal edges of
    an octagonal reference.  S: PerMode square root of the signal covariance on the data band.  Acts on stacked
    (nf, n, n) Hermitian Fourier grids; modes outside the blocks are unchanged.

    To save memory (the blocks grow as (lmax box)^3), the fields of each mode with signal to noise S^2 w at the peak weight
    below SNR_MIN are left out.  With e the norm of the left-out part of S^1/2 B^T P^T w P B S^1/2 (at most 2 SNR_MIN = 0.2,
    for T and E of a mode fully correlated), and the other modes solved exactly, the product with the operator of the
    reference weights has eigenvalues at most 1 + e/2 + (e + e^2/4)^1/2 <= 1.56, below the limit of 2 of the sweeps.
    Blocks with a signal to noise below SNR_SINGLE are kept in single precision (with 1e4, rounding errors double the
    iterations of solves to a tolerance of 1e-9).  With the kernels of _flat.c only the upper triangles are kept.

    A profile f(i + s j) couples (k_x, k_y) to (k_x + q, k_y + s q): the blocks are labelled by j = k_y - s k_x and
    run over k_x, with the same circulant fhat(q) (s = 0 for axis 0)."""

    SNR_MIN, SNR_SINGLE = 0.1, 1e2

    def __init__(self, op, noise, S, fields, axis, wT=None, wP=None):
        from .wiener import _blas_single_thread, _get_ring_pool
        n = int(op.n)
        self.n, self.axis, self.fields = n, int(axis), fields
        self.shear = sh = {0: 0, 1: 0, 2: 1, 3: -1}[self.axis]
        nf = len(FIELDS[fields])
        St = S.table.reshape(n, n, nf, nf)
        band = noise.band_dat
        chans = []                                   # (K (n, n, nf) complex, circulant what (n,)) per pixel channel
        k = 0
        if "T" in fields:
            chans.append((noise._bT[..., None] * St[:, :, 0, :], np.fft.fft(wT)))
            k = 1
        if "E" in fields:
            # Q + iU has coefficients p+ = e2 b (E + iB); conj(p(-l)) = conj(e2) b (E - iB) is its second channel
            sE, sB = St[:, :, k, :], St[:, :, k + 1, :]
            wh = np.fft.fft(wP)
            chans.append(((noise.e2 * noise._bP)[..., None] * (sE + 1j * sB) * np.sqrt(0.5), wh))
            chans.append(((np.conj(noise.e2) * noise._bP)[..., None] * (sE - 1j * sB) * np.sqrt(0.5), wh))
        if self.axis == 1:
            chans = [(K.transpose(1, 0, 2), wh) for K, wh in chans]
            band = band.T
        fac = n / float(op.box) ** 2

        # signal to noise of each mode and field at the peak weight
        peak = [fac * n * np.max(w) for w in ([wT] if "T" in fields else []) + ([wP, wP] if "E" in fields else [])]
        snr = sum(p * (K.real ** 2 + K.imag ** 2) for p, (K, _) in zip(peak, chans))
        keep = (snr >= self.SNR_MIN) & band[..., None]
        rows = np.arange(n)

        dll = _clib.flat()

        def build(j):
            cj = (j + sh * rows) % n                 # k_y of each k_x in block j
            f, i = np.nonzero(keep[rows, cj].T)
            if not len(i):
                return None
            H = np.zeros((len(i), len(i)), dtype=np.complex128)
            dk = (i[:, None] - i[None, :]) % n
            for K, wh in chans:
                v = K[i, cj[i], f]
                if np.any(v):
                    H += np.conj(v)[:, None] * (fac * wh)[dk] * v[None, :]
            H = 0.5 * (H + H.conj().T)
            H[np.diag_indices_from(H)] += 1.0
            from scipy.linalg import cho_factor, cho_solve
            Hinv = cho_solve(cho_factor(H, lower=True, overwrite_a=True, check_finite=False),
                             np.eye(len(i), dtype=np.complex128), check_finite=False)
            Hinv = 0.5 * (Hinv + Hinv.conj().T)
            single = np.max(snr[i, cj[i], f]) < self.SNR_SINGLE
            if dll is None:
                return j, f, i, np.ascontiguousarray(Hinv, dtype=np.complex64 if single else np.complex128)
            m = len(i)
            A = np.empty(m * (m + 1), np.float32 if single else np.float64)
            (dll.herm_pack_s if single else dll.herm_pack_d)(m, np.ascontiguousarray(Hinv).ctypes.data, A.ctypes.data)
            return j, f, i, A

        js = range(n // 2 + 1)
        nt = max(1, int(getattr(noise, "nthreads", 1) or 1))
        with _blas_single_thread():
            out = list(_get_ring_pool(nt).map(build, js)) if nt > 1 else [build(j) for j in js]
        self.blocks = [o for o in out if o is not None]
        # flat indices of each block into a raveled (nf, n, n) grid, and of its conjugate block
        neg = (-np.arange(n)) % n
        self._flat = []
        for j, f, idx, Hinv in self.blocks:
            cj = (j + sh * idx) % n
            if self.axis == 1:
                a, b, an, bn = cj, idx, neg[cj], neg[idx]
            else:
                a, b, an, bn = idx, cj, neg[idx], neg[cj]
            f = f * n * n
            self._flat.append((f + a * n + b, f + an * n + bn if 0 < j < n - j else None, Hinv))
        self._nbytes = int(sum(b[3].nbytes for b in self.blocks))
        self._nt = nt
        self._packed = dll is not None
        if self._packed:
            self._flat = [tuple(None if a is None else np.ascontiguousarray(a, t) for a, t in zip(b, (np.int64, np.int64, b[2].dtype)))
                          for b in self._flat]
            self._set_args()
            return
        # chunks of blocks of similar total size (cost of a block ~ its number of matrix entries), one per thread
        cost = np.cumsum([b[3].size for b in self.blocks])
        cuts = np.searchsorted(cost, cost[-1] * np.arange(1, nt) / nt) if len(cost) else []
        self._chunks = [[self._flat[i] for i in c] for c in np.split(np.arange(len(self.blocks)), cuts) if len(c)]

    def _set_args(self):
        """Sizes and addresses of the arrays of the blocks, for the kernel."""
        ptr = lambda k: np.array([0 if a[k] is None else a[k].ctypes.data for a in self._flat], np.uintp)  # noqa: E731
        self._args = (np.array([len(b[0]) for b in self._flat], np.int64), ptr(2),
                      np.array([b[2].dtype == np.float32 for b in self._flat], np.int8), ptr(0), ptr(1))

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._packed:                                                         # (a copy has its own arrays)
            self._set_args()

    def factor_nbytes(self):
        return self._nbytes

    def apply_dat_batch(self, R, M_iso_dat=None):
        """Apply to a batch (K, nf, n, n) of Hermitian grids (blocks in parallel over the noise model's threads when
        there is enough work)."""
        X = np.ascontiguousarray(R, dtype=np.complex128)
        K = X.shape[0]
        out = X.copy()
        if self._packed:
            nt, block = self._nt if K * self._nbytes > 8e6 else 1, np.zeros(1, np.int_)
            args = (len(self._flat), *(a.ctypes.data for a in self._args), K, X.size // K, X.ctypes.data, out.ctypes.data,
                    block.ctypes.data)
            if any(run_threads(lambda _: _clib.flat().strips_apply(*args), range(nt), nt)):
                raise MemoryError("strips_apply")
            return out
        from .wiener import _blas_single_thread, _get_ring_pool
        x, o = X.reshape(K, -1), out.reshape(K, -1)

        def run(blocks):
            for idx, idx_neg, Hinv in blocks:
                y = x[:, idx].astype(Hinv.dtype, copy=False) @ Hinv.T
                o[:, idx] = y
                if idx_neg is not None:
                    o[:, idx_neg] = np.conj(y)

        if self._nt > 1 and K * self._nbytes > 16e6:
            with _blas_single_thread():
                list(_get_ring_pool(self._nt).map(run, self._chunks))
        else:
            run(self._flat)
        return out

    def apply_dat(self, r, M_iso_dat=None):
        return self.apply_dat_batch(np.asarray(r)[None])[0]

    apply_batch = apply_dat_batch

    def __call__(self, r):
        return self.apply_dat(r)


class _StripSweepPrecond:
    """Symmetric multiplicative sweep of strip-block inverses, B_0 -> B_1 -> B_0, or with tiles T in the middle,
    B_0 -> B_1 -> T -> B_1 -> B_0.  With reference weights w_k >= w (the peak weight along each line) every B_k A has
    spectrum in (0, 1.56] (1 if no modes were left out of the blocks), below 2, so the sweep is SPD without damping.  With E = (1 - B_0 A)(1 - B_1 A), of norm < 1 in the
    A-norm, the sweep with tiles is 1 - E E* + E T A E* (E* the A-adjoint of E): SPD for any T >= 0, whatever its norm (the order
    T, B, T would need the norm of T A below 2)."""

    is_multi_axis = True

    def __init__(self, A0, Bs, A0_batch=None, tiles=None):
        self.A0, self.Bs, self.tiles = A0, list(Bs), tiles
        self.A0_batch = A0_batch if A0_batch is not None else (lambda X: np.stack([A0(x) for x in X]))
        self._sweep = self.Bs + [tiles] + self.Bs[::-1] if tiles is not None else self.Bs + self.Bs[-2::-1]

    def factor_nbytes(self):
        return sum(B.factor_nbytes() for B in self.Bs) + (0 if self.tiles is None else self.tiles.factor_nbytes())

    def apply_dat(self, r, M_iso_dat=None):
        x = self._sweep[0](r)
        for B in self._sweep[1:]:
            x = x + B(r - self.A0(x))
        return x

    def apply_dat_batch(self, R, M_iso_dat=None):
        X = self._sweep[0].apply_dat_batch(R)
        for B in self._sweep[1:]:
            X = X + B.apply_dat_batch(R - self.A0_batch(X))
        return X

    apply_batch = apply_dat_batch

    def __call__(self, r):
        return self.apply_dat(r)


def _low_rank_tile(B, cut, p):
    """V (float64) with (1 - B)^-1 ~ 1 + V V^T for symmetric 0 <= B < 1, from the eigenvalues of B above `cut`: from a
    randomized subspace of dimension p when that is much smaller than B, from all eigenvectors otherwise.  The Ritz
    values stay in [0, 1), so the result is SPD in either case."""
    m = len(B)
    if m > 384 and m > 2.2 * p:
        rng = np.random.default_rng(0)
        Q = np.linalg.qr(B @ rng.standard_normal((m, p)))[0]
        Q = np.linalg.qr(B @ Q)[0]
        C = Q.T @ (B @ Q)
        ev, U = np.linalg.eigh(0.5 * (C + C.T))
        if ev[0] < cut:                                      # else the subspace is too small: use all of B
            keep = ev > cut
            ev = np.minimum(ev[keep], 1.0 - 1e-14)
            return (Q @ U[:, keep]) * np.sqrt(ev / (1.0 - ev))
    ev, U = np.linalg.eigh(B)
    keep = ev > cut
    ev = np.minimum(ev[keep], 1.0 - 1e-14)
    return U[:, keep] * np.sqrt(ev / (1.0 - ev))


def _tile_edges(n, nc):
    """First pixels of nc >= 2 cells of similar size on a periodic axis of n pixels, and of the images of the first two"""
    edge = np.round(np.arange(nc) * n / nc).astype(int)
    return np.r_[edge, n, n + edge[1]]


class _TileSchwarz:
    """Overlapping Schwarz approximation of the inverse of A = I + S^1/2 B^T P^T w P B S^1/2 for any weight map w (see
    the module docstring).

    Only pixels whose weight (for Q and U the smaller eigenvalue of the 2 x 2 weight) is below `depth_ratio` of the
    peak enter the tiles; the others are treated as having the peak weight.  This changes A by a factor between
    depth_ratio and 1 at most, and the number of different tiles then grows with the length of the edges instead of
    the area, unless a large area is shallower than that (with a deep centre most tiles need their own factor).
    (The peak is that of all but the deepest 1% of the pixels, _typical_peak: a deeper pixel weakens the bound.)
    sizes: cell size in pixels per channel group, T then (Q, U); tiles are 2 x 2 cells.  A tile inverse is stored as
    1 + V V^T, without the terms below `drop`; fully masked tiles of one shape share it."""

    is_multi_axis = True

    def __init__(self, op, noise, S, fields, sizes, drop=0.3, depth_ratio=0.3):
        from .noise import _sqrt_ninv_P
        from .wiener import _blas_single_thread, _get_ring_pool
        n = self.n = int(op.n)
        self.noise, self.S, self.fields = noise, S, fields
        self._nt = nt = max(1, int(getattr(noise, "nthreads", 1) or 1))
        noise._ensure_sqrt_cache()
        nf = len(FIELDS[fields])
        wT, wP = noise._wmax_T, noise._wmax_P                # peak weights per steradian
        tab = np.zeros((n * n, nf, nf))
        k = 0
        if "T" in fields:
            tab[:, 0, 0] = noise._bT.ravel() ** 2 * wT
            k = 1
        if "E" in fields:
            tab[:, k, k] = tab[:, k + 1, k + 1] = noise._bP.ravel() ** 2 * wP
        self.F = S.one_plus_inv(S._new(tab))

        # square root of the missing weight per pixel, zero outside the pixels the tiles act on
        wT, wP = wT * noise.dx2, wP * noise.dx2
        self._dT = self._dP = None

        def low_weight(w, peak):
            return depth_ratio * (_typical_peak(w) if depth_ratio < 1.0 else peak)
        groups, masked, snr2 = [], [], 0.0
        if "T" in fields:
            w = noise.ninv_T
            self._dT = np.sqrt(np.where(w < low_weight(w, wT), np.maximum(wT - w, 0.0), 0.0))
            groups.append([0])
            masked.append((self._dT > 0, w == 0))
        if "E" in fields:
            qq, qu, uu = noise.ninv_P
            low = 0.5 * (qq + uu - np.hypot(qq - uu, 0.0 if qu is None else 2.0 * qu)) \
                < low_weight(_peak_weights(noise)[1], wP)
            # (clipped: wP can be a rounding error below the largest weight)
            self._dP = _sqrt_ninv_P((np.where(low, np.maximum(wP - qq, 0.0), 0.0),
                                     None if qu is None else np.where(low, -qu, 0.0),
                                     np.where(low, np.maximum(wP - uu, 0.0), 0.0)))
            groups.append([k, k + 1])
            masked.append((low if wP > 0 else np.zeros_like(low), (qq == 0) & (uu == 0)))
        nc = self.nc = groups[-1][-1] + 1
        # (without weight in a group there is nothing missing either: the reference is the identity there)

        # pixel covariance of the reference, table[a, b, di, dj] for channels a, b at pixel offset (di, dj)
        table = np.zeros((nc, nc, n, n))
        for b in range(nc):
            e = np.zeros((nc, n, n))
            e[b, 0, 0] = 1.0
            table[:, b] = self._syn(self.F(self._adj(e)))
        snr2 = float(np.max(np.einsum("kij,kji->k", S.table, S.table) * np.max(tab, axis=(1, 2)), initial=0.0))
        dtype = np.float32 if snr2 < 3e8 else np.float64     # rounding of the factors matters only at extreme S/N
        cut = drop / (1.0 + drop)

        def root(p):
            """Square root of the missing (Q, U) weight of the pixels p, (len(p), 2, 2)."""
            a, b, c = [x.ravel()[p] for x in self._dP]
            return np.stack([np.stack([a, b], -1), np.stack([b, c], -1)], -2)

        def factor(job):
            g, p, est = job
            q, r = np.divmod(p, n)
            off = ((q[:, None] - q) % n) * n + (r[:, None] - r) % n
            m = len(p)
            G = np.empty((len(g), m, len(g), m))
            for a, ga in enumerate(g):
                for b, gb in enumerate(g):
                    G[a, :, b, :] = table[ga, gb].ravel()[off]
            if len(g) == 1 or self._dP[1] is None:
                d = np.concatenate([x.ravel()[p] for x in ((self._dT,) if len(g) == 1 else self._dP[::2])])
                B = d[:, None] * G.reshape(len(d), len(d)) * d
            else:
                D = root(p)
                B = np.einsum("iac,cidj->aidj", D, G, optimize=True)
                B = np.einsum("aidj,jdb->aibj", B, D, optimize=True).reshape(2 * m, 2 * m)
            return _low_rank_tile(0.5 * (B + B.T), cut, est).astype(dtype)

        jobs, full = [], {}
        snr = np.einsum("kij,kij->ki", S.table, S.table) * np.einsum("kii->ki", tab)
        for core, g, (miss, zero) in zip(sizes, groups, masked):
            # a tile is two consecutive cells, along each axis, of an even grid of about `core` pixels: every pixel is in
            # exactly 4 tiles also when the cells do not divide n (coverage that varies inside a hole spoils the
            # convergence)
            nc_ax = max(2, int(round(n / core)))
            edge = _tile_edges(n, nc_ax)
            spans = [(edge[i], edge[i + 2] - edge[i]) for i in range(nc_ax)]
            dens = 1.25 * np.count_nonzero(snr[:, g] > cut) / n ** 2         # modes above the truncation per pixel
            for i, wi in spans:
                for j, wj in spans:
                    I, J = (i + np.arange(wi)) % n, (j + np.arange(wj)) % n
                    if not np.any(miss[np.ix_(I[wi // 4: wi - wi // 4], J[wj // 4: wj - wj // 4])]):
                        continue                             # nothing missing in the central part
                    p = (I[:, None] * n + J).ravel()
                    if np.all(zero[np.ix_(I, J)]):
                        full.setdefault((g[0], wi, wj), (g, int(dens * len(p)) + 40, []))[2].append(p)
                    else:
                        p = p[miss[np.ix_(I, J)].ravel()]
                        jobs.append((g, p, int(dens * len(p)) + 40))
        with _blas_single_thread():
            todo = [(g, ps[0], est) for g, est, ps in full.values()] + jobs
            # (at most 8 at a time: a T or P tile takes up to about 0.25 GB while it is factorized)
            Vs = list(_get_ring_pool(min(nt, 8)).map(factor, todo)) if nt > 1 else [factor(t) for t in todo]

        # missing weight with the damping of the tiles (the sum over tiles divided by 4), for the applications
        if self._dT is not None:
            self._dT = 0.5 * self._dT
        if self._dP is not None:
            self._dP = tuple(None if x is None else 0.5 * x for x in self._dP)

        # work items (flat indices (t, m) of t tiles sharing V, V), split into chunks of similar cost
        def flat(g, p):
            return np.concatenate([c * n * n + p for c in g])
        items = []
        for (g, _, ps), V in zip(full.values(), Vs):
            for a in range(0, len(ps), 16):
                items.append((np.stack([flat(g, p) for p in ps[a:a + 16]]), V))
        for (g, p, _), V in zip(jobs, Vs[len(full):]):
            items.append((flat(g, p)[None], V))
        items.sort(key=lambda t: -t[0].shape[0] * t[1].size)
        # the same for the kernel: each tile with its indices and factor
        items = [(np.ascontiguousarray(idx, np.int64), np.ascontiguousarray(V)) for idx, V in items]
        self._tiles = [(i, V) for idx, V in items for i in idx]
        self._set_args()
        self._chunks = [items[a::nt] for a in range(min(nt, len(items)))]
        self._diag = np.zeros(nc * n * n)                    # the identity part of the tile inverses
        for idx, _ in items:
            self._diag += np.bincount(idx.ravel(), minlength=len(self._diag))
        self.n_tiles = sum(len(t[0]) for t in items)
        self._nbytes = int(sum(V.nbytes for V in Vs))
        self._dtype = dtype

    def _set_args(self):
        """Sizes of the tiles and addresses of their arrays, for the kernel."""
        t = self._tiles
        self._args = (np.array([len(i) for i, _ in t], np.int64), np.array([V.shape[1] for _, V in t], np.int64),
                      *(np.array([a[k].ctypes.data for a in t], np.uintp) for k in (1, 0)))
        self._start = {}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._set_args()                                                         # (a copy has its own arrays)

    def factor_nbytes(self):
        return self._nbytes

    def _root_dw(self, m):
        from .noise import _apply_ninv_P
        out = []
        if self._dT is not None:
            out.append(self._dT * m[0])
        if self._dP is not None:
            out.extend(_apply_ninv_P(self._dP, m[-2], m[-1]))
        return np.stack(out)

    def _syn(self, v, nthreads=None):
        return np.stack(self.noise.signal_to_data(self.S(v), nthreads))

    def _adj(self, m, nthreads=None):
        return self.S(self.noise.adj_beam(tuple(m), nthreads))

    def apply_dat_batch(self, R, M_iso_dat=None):
        from .wiener import _get_ring_pool
        K, npix = len(R), len(self._diag)
        pool = _get_ring_pool(self._nt) if self._nt > 1 else None

        def pmap(fn, xs):                                    # batches in parallel over vectors, else threaded FFTs
            return list(pool.map(lambda x: fn(x, 1), xs)) if pool and K > 1 else [fn(x, None) for x in xs]

        def pre(r, nth):
            z = self.F(r)
            return z, self._root_dw(self._syn(z, nth)).ravel()

        Z, m = zip(*pmap(pre, R))
        m = np.stack(m)
        y = self._diag * m
        dll = _clib.flat()
        if dll is None:
            self._apply_tiles(m, y, pool)
        else:
            start, args = self._batches(K), [a.ctypes.data for a in self._args]
            batch = np.zeros(1, np.int_)

            def run(o):
                if dll.flat_tiles_apply(len(start) - 1, start.ctypes.data, *args, int(self._dtype == np.float32), K, npix, m.ctypes.data,
                                        o.ctypes.data, batch.ctypes.data):
                    raise MemoryError("flat_tiles_apply")
                return o

            nt = max(1, min(self._nt, len(start) - 1))
            for o in run_threads(run, [y] + [np.zeros_like(y) for _ in range(nt - 1)], nt)[1:]:
                y += o

        def post(a, nth):
            return a[0] + self.F(self._adj(self._root_dw(a[1].reshape(self.nc, self.n, self.n)), nth))

        return np.stack(pmap(post, list(zip(Z, y))))

    def _batches(self, K, nmax=8):
        """Limits of the batches for flat_tiles_apply: up to nmax products of successive tiles and K vectors with the same factor."""
        if K not in self._start:
            f = np.repeat(self._args[2], K)                                      # (address of the factor)
            new = np.flatnonzero(np.r_[True, f[1:] != f[:-1]]) if len(f) else np.zeros(0, int)
            end = np.r_[new[1:], len(f)] if len(new) else new
            self._start[K] = np.concatenate([np.arange(a, b, nmax) for a, b in zip(new, end)] + [[len(f)]]).astype(np.int64)
        return self._start[K]

    def _apply_tiles(self, m, y, pool):
        """y += V V^T m summed over the tiles, without a compiler."""
        from .wiener import _blas_single_thread
        K, npix = m.shape
        mf = m.astype(self._dtype, copy=False)

        def run(items):
            o = np.zeros((K, npix))
            for idx, V in items:
                t, q = idx.shape
                y = ((mf[:, idx].reshape(K * t, q) @ V) @ V.T).reshape(K, t, q)
                if t == 1:
                    o[:, idx[0]] += y[:, 0]
                else:
                    for k in range(K):
                        o[k] += np.bincount(idx.ravel(), weights=y[k].ravel(), minlength=npix)
            return o

        with _blas_single_thread():
            for o in (pool.map(run, self._chunks) if pool else map(run, self._chunks)):
                y += o

    def apply_dat(self, r, M_iso_dat=None):
        return self.apply_dat_batch(np.asarray(r)[None])[0]

    apply_batch = apply_dat_batch

    def __call__(self, r):
        return self.apply_dat(r)


def _profile(w, ax):
    """Peak of w along the lines on which a direction-`ax` profile is constant, and the profile index of each pixel."""
    n = w.shape[0]
    i, j = np.indices(w.shape)
    key = i if ax == 0 else j if ax == 1 else (i + j) % n if ax == 2 else (i - j) % n
    out = np.zeros(n)
    np.maximum.at(out, key.ravel(), w.ravel())
    return out, key


def _typical_peak(w):
    """Largest weight apart from the deepest 1% of the observed pixels: a few very deep pixels are not the patch."""
    obs = w[w > 0]
    return float(np.percentile(obs, 99)) if len(obs) >= 100 else float(np.max(w))


def _peak_weights(noise):
    """Weight maps bounding the inverse noise: T, and the larger eigenvalue of the 2 x 2 weight of (Q, U)."""
    wP = None
    if noise.ninv_P is not None:
        qq, qu, uu = noise.ninv_P
        wP = np.maximum(qq, uu) if qu is None else 0.5 * (qq + uu + np.hypot(qq - uu, 2.0 * qu))
    return [noise.ninv_T, wP]


def _depth_range(noise):
    """(smallest weight / typical peak, the smaller over T and P; [typical peak / largest weight for T, for P]) of a pixel
    noise model: the first is zero for a map with unobserved pixels, the second small if a few pixels are far deeper than
    the rest (1 for a field without data)."""
    low, top = [], [1.0, 1.0]
    for i, w in enumerate(_peak_weights(noise)):
        if w is not None and np.any(w > 0):
            area = noise.wpix if noise.sky == "full" else 1.0
            w = w / area
            peak = _typical_peak(w)
            weakest = w
            if i == 1:
                qq, qu, uu = (None if x is None else x / area for x in noise.ninv_P)
                if qu is None:
                    weakest = np.minimum(qq, uu)
                else:
                    weakest = np.divide(np.maximum(qq * uu - qu * qu, 0), w,
                                        out=np.zeros_like(w), where=w > 0)
            low.append(float(np.min(weakest)) / peak)
            top[i] = peak / float(np.max(w))
    return min(low, default=0.0), top


def _strip_choice(noise, flat_ratio=0.3, faint=1e-3):
    """Reference directions for a FlatPixelNoise: the pair of lattice directions, pixel axes (0, 1) or diagonals
    (2, 3), whose peak-weight profiles bound the footprint most tightly.  Returns (axes, missing, gap): `axes` lists
    (axis, wT, wP) for the directions of the pair whose profile drops below `flat_ratio` of its maximum (a patch
    edge or deep apodization across it), `missing` is the largest fraction, over T and P, of the pixels inside the
    bounding parallelogram that are unobserved or fainter than `faint` of the peak weight, and `gap` the largest
    distance in pixels from such a pixel to an observed one or to the outside of the parallelogram."""
    cached = noise.__dict__.get("_strip_choice")
    if cached is not None:
        return cached
    from scipy.ndimage import distance_transform_edt
    ws = _peak_weights(noise)
    best = None
    for pair in ((0, 1), (2, 3)):
        missing, holes, profs = 0.0, [], {ax: [None, None] for ax in pair}
        for k, w in enumerate(ws):
            if w is None:
                continue
            peak = _typical_peak(w)
            obs = w > faint * peak
            inside = np.ones(w.shape, bool)
            for ax in pair:
                prof, key = _profile(w, ax)
                profs[ax][k] = prof
                inside &= (prof > faint * peak)[key]
            if peak > 0:
                missing = max(missing, np.count_nonzero(inside & ~obs) / max(np.count_nonzero(inside), 1))
                holes.append(inside & ~obs)
        if best is None or missing < best[1] - 1e-12:
            axes = [(ax, wT, wP) for ax, (wT, wP) in profs.items()
                    if any(q is not None and np.max(q) > 0 and np.min(q) < flat_ratio * np.max(q) for q in (wT, wP))]
            best = (axes, missing, holes)
    n = noise.n
    gap = 0.0
    for h in best[2]:
        if np.any(h):                                        # (periodic: distances on the 2n x 2n tiling)
            gap = max(gap, float(np.max(distance_transform_edt(np.tile(h, (2, 2)))[n // 2:n // 2 + n, n // 2:n // 2 + n])))
    best = (best[0], best[1], gap)
    noise.__dict__["_strip_choice"] = best
    return best


def strip_axes(noise):
    """The strip directions a FlatPixelNoise needs, with their reference profiles: list of (axis, wT, wP)."""
    return _strip_choice(noise)[0]


def strip_footprint_ok(noise, max_missing=0.05, max_gap=None):
    """Whether the strips alone describe the footprint: at most `max_missing` of the pixels inside the rectangle (or
    diamond) bounding the observed pixels are unobserved, in regions of inscribed radius up to `max_gap` pixels.
    Point-source holes pass; a disc, an octagon or a large hole does not, and gets tiles as well."""
    _, missing, gap = _strip_choice(noise)
    return missing <= max_missing and (max_gap is None or gap <= max_gap)


def _tile_sizes(op, noise, S, fields):
    """(cell sizes in pixels for T and for (Q, U), scale): scale = pi / l_eff in pixels, the smallest over the
    groups, with l_eff the largest multipole in the band of signal-to-noise above 1.  The overlap (a cell) has to span
    about 4 pi / l_eff, and grow with the width of the unobserved regions that the strips leave out."""
    noise._ensure_sqrt_cache()
    gap = _strip_choice(noise)[2]
    l = 2.0 * np.pi * np.hypot(*np.meshgrid(*[np.fft.fftfreq(op.n, 1.0 / op.n)] * 2, indexing="ij")).ravel() / op.box
    C = np.einsum("kij,kij->ki", S.table, S.table)
    sizes, scales, k = [], [], 0
    for on, b, w, nf, wide in (("T" in fields, noise._bT, noise._wmax_T, 1, 48),
                               ("E" in fields, noise._bP, noise._wmax_P, 2, 40)):
        if not on:
            continue
        seen = np.max(C[:, k:k + nf], axis=1) * b.ravel() ** 2 * w > 1.0
        k += nf
        leff = max(float(np.max(l[seen], initial=0.0)), min(256.0, float(op.lmax_dat)))
        scale = np.pi / leff / (op.box / op.n)
        ov = int(np.clip(np.ceil(max(3.8 * scale, 0.4 * gap)), 4, wide // 4))
        sizes.append(2 * ov)
        scales.append(scale)
    return sizes, min(scales)


def make_flat_strip_precond(op, noise, S, fields, axes=None, tiles=None):
    """Preconditioner for the whitened flat-sky operator with signal square root S (PerMode on the data band): the
    strip block or two-strip sweep for a patch bounded along one or both directions, with overlapping tiles in the
    middle when the strips leave out part of the unobserved area (tiles=None: decide from the footprint; True,
    False).  None when there is neither an edge nor a need for tiles (the isotropic preconditioner then has a
    condition number bounded by the depth ratio)."""
    axes = strip_axes(noise) if axes is None else axes
    sizes, scale = _tile_sizes(op, noise, S, fields)
    if tiles is None:
        tiles = not strip_footprint_ok(noise, max_gap=2.0 * scale)
    if not axes and not tiles:
        return None
    T = _TileSchwarz(op, noise, S, fields, sizes) if tiles else None
    Bs = [_StripBlockPrecond(op, noise, S, fields, ax, wT, wP) for ax, wT, wP in axes]
    if T is None and len(Bs) == 1:
        return Bs[0]
    if not Bs:
        return T

    def A0(u):
        return u + S(noise.apply_Ninv(S(u)))

    nt = max(1, int(getattr(noise, "nthreads", 1) or 1))

    def A0_batch(X):
        from .wiener import _get_ring_pool
        if nt > 1 and len(X) >= 2:
            NS = list(_get_ring_pool(nt).map(lambda x: noise.apply_Ninv(S(x), nthreads=1), X))
        else:
            NS = [noise.apply_Ninv(S(x)) for x in X]
        return np.stack([x + S(ns) for x, ns in zip(X, NS)])

    return _StripSweepPrecond(A0, Bs, A0_batch, tiles=T)
