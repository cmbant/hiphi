"""Flat-sky strip-block preconditioners for the Wiener filter under pixel noise: the counterpart of the per-m
ring blocks of the sphere.

For an inverse-noise weight that depends on one pixel axis only, w(x), the whitened operator
    A = I + S^1/2 B^T P^T w P B S^1/2
couples Fourier modes of the same l_y only, through the circulant what(l_x - l_x') (the same for every l_y).  Each
l_y block, over the l_x in the data band and over the fields (T, E and B together, so the TE correlation and the
E-B coupling of the mask are kept), is inverted directly; the FFT quadrature is exact, so the blocks are the exact
inverse for such a weight.  A patch bounded along both axes uses the two strips of its column-wise and row-wise
peak weights in a symmetric multiplicative sweep."""

import numpy as np

FIELDS = {"T": [0], "EB": [1, 2], "TEB": [0, 1, 2]}


class _StripBlockPrecond:
    """Inverse of I + S^1/2 B^T P^T w_ref P B S^1/2 for reference weights w_T, w_P (inverse variance per pixel, as
    ninv_T and the mean of ninv_QQ and ninv_UU) that vary along one lattice direction only: axis 0 or 1 (profiles
    over that pixel index), 2 (over (i + j) mod n) or 3 (over (i - j) mod n), the last two for the diagonal edges of
    an octagonal reference.  S: PerMode square root of the signal covariance on the data band.  Acts on stacked
    (nf, n, n) Hermitian Fourier grids; modes outside the blocks are unchanged.

    A profile f(i + s j) couples (k_x, k_y) to (k_x + q, k_y + s q): the blocks are labelled by j = k_y - s k_x and
    run over k_x, with the same circulant fhat(q) (s = 0 for axis 0)."""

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

        rows = np.arange(n)

        def build(j):
            cj = (j + sh * rows) % n                 # k_y of each k_x in block j
            idx = np.flatnonzero(band[rows, cj])
            if not len(idx):
                return None
            Ks = [K[idx, cj[idx]] for K, _ in chans]
            act = [f for f in range(nf) if any(np.any(Kj[:, f]) for Kj in Ks)]
            if not act:
                return None
            nx, na = len(idx), len(act)
            H = np.zeros((na, nx, na, nx), dtype=np.complex128)
            dk = (idx[:, None] - idx[None, :]) % n
            for Kj, (_, wh) in zip(Ks, chans):
                W = fac * wh[dk]
                for a, f in enumerate(act):
                    if not np.any(Kj[:, f]):
                        continue
                    L = np.conj(Kj[:, f])[:, None] * W
                    for b, g in enumerate(act):
                        H[a, :, b, :] += L * Kj[:, g][None, :]
            H = H.reshape(na * nx, na * nx)
            H = 0.5 * (H + H.conj().T)
            H[np.diag_indices_from(H)] += 1.0
            from scipy.linalg import cho_factor, cho_solve
            Hinv = cho_solve(cho_factor(H, lower=True, overwrite_a=True, check_finite=False),
                             np.eye(na * nx, dtype=np.complex128), check_finite=False)
            return j, idx, np.asarray(act), np.ascontiguousarray(0.5 * (Hinv + Hinv.conj().T))

        js = range(n // 2 + 1)
        nt = max(1, int(getattr(noise, "nthreads", 1) or 1))
        with _blas_single_thread():
            out = list(_get_ring_pool(nt).map(build, js)) if nt > 1 else [build(j) for j in js]
        self.blocks = [o for o in out if o is not None]
        # chunks of blocks of similar total size (cost of a block ~ its number of matrix entries), one per thread
        self._nt = nt
        cost = np.cumsum([b[3].size for b in self.blocks])
        cuts = np.searchsorted(cost, cost[-1] * np.arange(1, nt) / nt) if len(cost) else []
        self._chunks = [c for c in np.split(np.arange(len(self.blocks)), cuts) if len(c)]
        self._chunks = [[self.blocks[i] for i in c] for c in self._chunks]
        self._neg = (-np.arange(n)) % n

    def factor_nbytes(self):
        return int(sum(b[3].nbytes for b in self.blocks))

    def apply_dat_batch(self, R, M_iso_dat=None):
        """Apply to a batch (K, nf, n, n) of Hermitian grids (blocks in parallel over the noise model's threads)."""
        from .wiener import _blas_single_thread, _get_ring_pool
        R = np.asarray(R)
        X = R.transpose(0, 1, 3, 2) if self.axis == 1 else R
        out = np.array(X, dtype=np.complex128)
        n, K = self.n, X.shape[0]
        neg = self._neg

        sh = self.shear

        def run(blocks):
            for j, idx, act, Hinv in blocks:
                nx, na = len(idx), len(act)
                cj = (j + sh * idx) % n
                v = X[:, act[:, None], idx[None, :], cj[None, :]].reshape(K, na * nx)
                y = (v @ Hinv.T).reshape(K, na, nx)
                out[:, act[:, None], idx[None, :], cj[None, :]] = y
                if 0 < j < n - j:
                    out[:, act[:, None], neg[idx][None, :], neg[cj][None, :]] = np.conj(y)

        nt = self._nt
        if nt > 1 and len(self.blocks) >= 2 * nt:
            with _blas_single_thread():
                list(_get_ring_pool(nt).map(run, self._chunks))
        else:
            run(self.blocks)
        return out.transpose(0, 1, 3, 2) if self.axis == 1 else out

    def apply_dat(self, r, M_iso_dat=None):
        return self.apply_dat_batch(np.asarray(r)[None])[0]

    apply_batch = apply_dat_batch

    def __call__(self, r):
        return self.apply_dat(r)


class _StripSweepPrecond:
    """Symmetric multiplicative sweep B_0 -> B_1 -> B_0 of two strip-block inverses for a patch bounded along both
    axes.  With reference weights w_k >= w (the peak weight of each column or row) each B_k A has spectrum in
    (0, 1], so the sweep is SPD without damping."""

    is_multi_axis = True

    def __init__(self, A0, Bs, A0_batch=None):
        self.A0, self.Bs = A0, list(Bs)
        self.A0_batch = A0_batch if A0_batch is not None else (lambda X: np.stack([A0(x) for x in X]))

    def factor_nbytes(self):
        return sum(B.factor_nbytes() for B in self.Bs)

    def apply_dat(self, r, M_iso_dat=None):
        Bs = self.Bs
        x = Bs[0](r)
        for k in list(range(1, len(Bs))) + list(range(len(Bs) - 2, -1, -1)):
            x = x + Bs[k](r - self.A0(x))
        return x

    def apply_dat_batch(self, R, M_iso_dat=None):
        Bs = self.Bs
        X = Bs[0].apply_dat_batch(R)
        for k in list(range(1, len(Bs))) + list(range(len(Bs) - 2, -1, -1)):
            X = X + Bs[k].apply_dat_batch(R - self.A0_batch(X))
        return X

    apply_batch = apply_dat_batch

    def __call__(self, r):
        return self.apply_dat(r)


def _profile(w, ax):
    """Peak of w along the lines on which a direction-`ax` profile is constant, and the profile index of each pixel."""
    n = w.shape[0]
    i, j = np.indices(w.shape)
    key = (i, j, (i + j) % n, (i - j) % n)[ax]
    out = np.zeros(n)
    np.maximum.at(out, key.ravel(), w.ravel())
    return out, key


def _strip_choice(noise, flat_ratio=0.3, faint=1e-3):
    """Reference directions for a FlatPixelNoise: the pair of lattice directions, pixel axes (0, 1) or diagonals
    (2, 3), whose peak-weight profiles bound the footprint most tightly.  Returns (axes, missing): `axes` lists
    (axis, wT, wP) for the directions of the pair whose profile drops below `flat_ratio` of its maximum (a patch
    edge or deep apodization across it), `missing` is the largest fraction, over T and P, of the pixels inside the
    bounding parallelogram that are unobserved or fainter than `faint` of the peak weight."""
    cached = noise.__dict__.get("_strip_choice")
    if cached is not None:
        return cached
    ws = [noise.ninv_T, None if noise.ninv_P is None else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])]
    best = None
    for pair in ((0, 1), (2, 3)):
        missing, profs = 0.0, {ax: [None, None] for ax in pair}
        for k, w in enumerate(ws):
            if w is None or not np.max(w) > 0:
                continue
            obs = w > faint * np.max(w)
            inside = np.ones(w.shape, bool)
            for ax in pair:
                prof, key = _profile(w, ax)
                profs[ax][k] = prof
                inside &= (prof > faint * np.max(w))[key]
            missing = max(missing, np.count_nonzero(inside & ~obs) / max(np.count_nonzero(inside), 1))
        if best is None or missing < best[1] - 1e-12:
            axes = [(ax, wT, wP) for ax, (wT, wP) in profs.items()
                    if any(q is not None and np.max(q) > 0 and np.min(q) < flat_ratio * np.max(q) for q in (wT, wP))]
            best = (axes, missing)
    noise.__dict__["_strip_choice"] = best
    return best


def strip_axes(noise):
    """The strip directions a FlatPixelNoise needs, with their reference profiles: list of (axis, wT, wP)."""
    return _strip_choice(noise)[0]


def strip_footprint_ok(noise, max_missing=0.05):
    """Whether the strip references describe the footprint: at most `max_missing` of the pixels inside the
    rectangle (or diamond) bounding the observed pixels may be unobserved.  Point-source holes pass; a disc or an
    octagon does not (sweeps over two directions then converge no better than the isotropic preconditioner, and
    sweeps over all four do not either)."""
    return _strip_choice(noise)[1] <= max_missing


def make_flat_strip_precond(op, noise, S, fields, axes=None):
    """Strip-block preconditioner for the whitened flat-sky operator with signal square root S (PerMode on the data
    band): one strip block when the weight is bounded along one axis, the two-strip sweep when along both, None when
    neither profile has an edge (the isotropic preconditioner then has a condition number bounded by the depth
    ratio)."""
    axes = strip_axes(noise) if axes is None else axes
    if not axes:
        return None
    Bs = [_StripBlockPrecond(op, noise, S, fields, ax, wT, wP) for ax, wT, wP in axes]
    if len(Bs) == 1:
        return Bs[0]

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

    return _StripSweepPrecond(A0, Bs, A0_batch)
