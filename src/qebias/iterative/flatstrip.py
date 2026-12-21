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
    ninv_T and the mean of ninv_QQ and ninv_UU) that vary along pixel axis `axis` only.  S: PerMode square root of
    the signal covariance on the data band.  Acts on stacked (nf, n, n) Hermitian Fourier grids; modes outside the
    blocks are unchanged."""

    def __init__(self, op, noise, S, fields, axis, wT=None, wP=None):
        from .wiener import _blas_single_thread, _get_ring_pool
        n = int(op.n)
        self.n, self.axis, self.fields = n, int(axis), fields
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

        def build(j):
            idx = np.flatnonzero(band[:, j])
            if not len(idx):
                return None
            Ks = [K[idx, j] for K, _ in chans]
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
        self._neg = (-np.arange(n)) % n

    def factor_nbytes(self):
        return int(sum(b[3].nbytes for b in self.blocks))

    def apply_dat_batch(self, R):
        """Apply to a batch (K, nf, n, n) of Hermitian grids."""
        R = np.asarray(R)
        X = R if self.axis == 0 else R.transpose(0, 1, 3, 2)
        out = np.array(X, dtype=np.complex128)
        n, K = self.n, X.shape[0]
        for j, idx, act, Hinv in self.blocks:
            nx, na = len(idx), len(act)
            v = X[:, act][:, :, idx, j].reshape(K, na * nx)
            y = (v @ Hinv.T).reshape(K, na, nx)
            out[:, act[:, None], idx[None, :], j] = y
            if 0 < j < n - j:
                out[:, act[:, None], self._neg[idx][None, :], n - j] = np.conj(y)
        return out if self.axis == 0 else out.transpose(0, 1, 3, 2)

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

    def __init__(self, A0, Bs):
        self.A0, self.Bs = A0, list(Bs)

    def factor_nbytes(self):
        return sum(B.factor_nbytes() for B in self.Bs)

    def apply_dat(self, r, M_iso_dat=None):
        Bs = self.Bs
        x = Bs[0](r)
        for k in list(range(1, len(Bs))) + list(range(len(Bs) - 2, -1, -1)):
            x = x + Bs[k](r - self.A0(x))
        return x

    def apply_dat_batch(self, R):
        return np.stack([self.apply_dat(r) for r in R])

    apply_batch = apply_dat_batch

    def __call__(self, r):
        return self.apply_dat(r)


def strip_axes(noise, flat_ratio=0.3):
    """Pixel axes along which the peak weight profile of a FlatPixelNoise drops below `flat_ratio` of its maximum
    (a patch edge or deep apodization across that axis), with the reference profiles: list of (axis, wT, wP)."""
    wPm = None if noise.ninv_P is None else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])
    out = []
    for ax in (0, 1):
        wT = None if noise.ninv_T is None else np.max(noise.ninv_T, axis=1 - ax)
        wP = None if wPm is None else np.max(wPm, axis=1 - ax)
        need = any(w is not None and np.max(w) > 0 and np.min(w) < flat_ratio * np.max(w) for w in (wT, wP))
        if need:
            out.append((ax, wT, wP))
    return out


def strip_footprint_ok(noise, max_missing=0.05, faint=1e-3):
    """Whether the strip references describe the footprint: at most `max_missing` of the pixels inside the
    rectangle of the observed columns and rows may be unobserved (or fainter than `faint` of the peak weight).
    Point-source holes pass; a disc or a rotated patch does not (the two-strip sweep then converges no better than
    the isotropic preconditioner)."""
    ws = [noise.ninv_T, None if noise.ninv_P is None else 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])]
    for w in ws:
        if w is None or not np.max(w) > 0:
            continue
        obs = w > faint * np.max(w)
        inside = np.outer(obs.any(axis=1), obs.any(axis=0))
        if np.count_nonzero(inside & ~obs) > max_missing * np.count_nonzero(inside):
            return False
    return True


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

    return _StripSweepPrecond(A0, Bs)
