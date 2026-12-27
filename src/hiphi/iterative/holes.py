"""Low-rank corrections of the ring blocks (ringblocks.py) for compact holes, such as masked point sources, inside observed
rings.

The ring blocks M_ring describe rings with the mean weight of their pixels outside the holes.  With the harmonic vectors
U = S B^T Y^T dw^(1/2) q of a basis q of functions on the pixels of the holes (dw: the weight missing there),
(M_ring^-1 - U U^T)^-1 = M_ring + M_ring U K^-1 U^T M_ring with the matrix K = 1 - U^T M_ring U, which is assembled
order by order in m."""
import ducc0
import numpy as np
import scipy.linalg

from ._threads import _blas_single_thread, _map_ranges
from .legendre import _spin0_leg_chunk, _spin2_leg_chunk
from .maskshape import _connected, _hole_nest_keys, _hole_pixels, _unit_vectors
from .operators import _alm_l, _pixel_angles, adjoint_synthesis_general, synthesis_general

MAX_PIXELS, MAX_AREA = 80000, 0.10       # no correction for more hole pixels or a larger fraction of the sphere


def _hole_area(noise, hole_pix):
    """Fraction of the sphere"""
    return float(np.sum(noise.wpix[hole_pix])) / (4.0 * np.pi)


def _smooth_rings(noise, ninv):
    """Weights of the rings with the mean of the pixels outside compact holes for all pixels, so that the ring operator stays
    smooth and of low rank, and the pixels of the holes; None without holes or with too many."""
    hole, dens = _hole_pixels(noise, ninv)
    pix = np.flatnonzero(hole)
    if not 0 < len(pix) <= MAX_PIXELS or _hole_area(noise, pix) > MAX_AREA:
        return None
    W = dens * _ring_sums(noise, noise.wpix)
    return (W, pix) if np.any(W[_pixel_rings(noise.geom, pix)] > 0) else None


def _ring_sums(noise, x):
    """Sum of the map x over each ring"""
    return np.array([np.sum(x[a:a + n]) for a, n in zip(noise.geom["ringstart"].astype(int), noise.geom["nphi"].astype(int))])


def _ring_index(geom):
    """The ring of each pixel"""
    nphi, start = geom["nphi"].astype(np.int64), geom["ringstart"].astype(np.int64)
    out = np.empty(int(nphi.sum()), dtype=np.int64)
    for i, (a, n) in enumerate(zip(start, nphi)):
        out[a:a + n] = i
    return out


def _pixel_rings(geom, pix):
    """The rings of the pixels `pix`"""
    start = geom["ringstart"].astype(np.int64)
    if len(start) <= 1 or np.all(np.diff(start) > 0):
        return np.searchsorted(start, pix, side="right") - 1
    return _ring_index(geom)[pix]


def _should_build_spin2_holes(noise, hole_pix, l_mb_E, max_snr_E, max_hole_modes_P, force=False):
    """Return True when polarization point-source holes are deep and resolved enough at l_mb_E that a spin-2
    hole Woodbury correction pays off (saving 3-5x iterations on resolved holes while avoiding setup overhead
    on tiny sub-resolution holes)."""
    if l_mb_E < 2:
        return False
    if force:
        return True
    if max_snr_E <= 200.0:
        return False
    wp_mean = float(np.mean(noise.wpix[hole_pix]))
    if noise.nside is not None:
        ncomp = _connected(noise.nside, hole_pix)[0]
        avg_pix = len(hole_pix) / max(int(ncomp), 1)
        r_eff = np.sqrt(avg_pix * wp_mean / np.pi)
        if l_mb_E * r_eff < 5.0:
            return False
        # Per-hole KL basis handles > max_hole_modes_P cleanly on compact hole masks (<= 500 components);
        # only check super-pixel coarseness when max_hole_modes_P < 100 disables the KL path.
        if len(hole_pix) > max_hole_modes_P:
            if max_hole_modes_P >= 100:
                return int(ncomp) <= 500
            nest, wp_nest = _hole_nest_keys(noise.nside, hole_pix)
            shift = 2
            while shift < 14 and len(np.unique(nest >> shift)) > max_hole_modes_P:
                shift += 2
            sp_rad = np.sqrt((4 ** (shift // 2)) * wp_nest / np.pi)
            if sp_rad > 0.7 * r_eff or l_mb_E * sp_rad > 2.0:
                return False
        return True
    return len(hole_pix) <= max_hole_modes_P and _hole_area(noise, hole_pix) > 1e-4


def _group_basis(noise, hole_pix, max_modes):
    """Normalized functions constant on groups of the hole pixels, at most about max_modes: single pixels if there are few
    enough, else HEALPix super-pixels, or (other grids) consecutive pixels.  As _kl_basis."""
    n = len(hole_pix)
    if n <= max_modes:
        group = np.arange(n)
    elif noise.nside is not None:
        nest = _hole_nest_keys(noise.nside, hole_pix)[0]
        for shift in range(2, 15, 2):
            uniq, group = np.unique(nest >> shift, return_inverse=True)
            if len(uniq) <= max_modes:
                break
    else:
        group = np.repeat(np.arange(max_modes), [len(g) for g in np.array_split(np.arange(n), max_modes)])
    size = np.bincount(group)
    return _csr(1 / np.sqrt(size[group]), np.arange(n), group, (n, len(size))), [(0, len(size))]


def _csr(values, rows, cols, shape):
    from scipy.sparse import csr_matrix
    return csr_matrix((values, (rows, cols)), shape=shape)


def _kl_basis(noise, hole_pix, dw, w_ring, cb2_arr, ang, ns_sym, l_mb, max_modes):
    """(sparse matrix of the functions (hole pixels, modes), ranges of the modes that are coupled) for the Karhunen-Loeve
    modes of each hole; None if a hole is too large."""
    kl = _build_kl_hole_basis(noise, hole_pix, dw, w_ring, cb2_arr, ang, l_mb, max_modes=max_modes)
    if kl is None:
        return None
    holes, clusters = _group_holes_by_ring_overlap(kl, ang, ns_sym)
    first = np.cumsum([0] + [Q.shape[1] for _, Q in holes])
    rows = np.concatenate([np.repeat(loc, Q.shape[1]) for loc, Q in holes])
    cols = np.concatenate([np.tile(np.arange(a, b), len(loc)) for (loc, _), a, b in zip(holes, first, first[1:])])
    return _csr(np.concatenate([Q.ravel() for _, Q in holes]), rows, cols, (len(hole_pix), first[-1])), clusters


class _RingProjection:
    """The matrix sum_p f_p P_pk over the pixels p of each ring, for the modes k, as (modes, rings), for given P and any f"""

    def __init__(self, P, ring, nring):
        P = P.tocoo()
        key = P.col.astype(np.int64) * nring + ring[P.row]
        order = np.argsort(key, kind="stable")
        self.pix, self.val = P.row[order], P.data[order]
        key, self.first = np.unique(key[order], return_index=True)
        self.indices = (key % nring).astype(np.int32)
        self.indptr = np.searchsorted(key // nring, np.arange(P.shape[1] + 1)).astype(np.int32)
        self.shape = (P.shape[1], nring)

    def __call__(self, f):
        from scipy.sparse import csr_matrix
        return csr_matrix((np.add.reduceat(f[self.pix] * self.val, self.first), self.indices, self.indptr), shape=self.shape)


class _HoleWoodbury:
    """The correction for the holes in the weights of T (field="T", spin 0), or of Q and U (field="E", spin 2) with E modes
    alone: the ring blocks leave out the coupling of E and B in the rings, and with B modes in U, K would be indefinite if
    C^BB > 0, while U_E U_E^T <= A_EE - 1 guarantees K > 0.  The corrections for T and P are independent, also with T-E
    correlation, since U_T^T M_ring U_P = 0.

    ring: the _RingBlockPrecond (its blocks in Python form); W: the ring weights that it uses.  Of more than max_modes pixels,
    groups or Karhunen-Loeve modes are used.  The correction is stored as a dense matrix if that takes less than cache_mb and
    otherwise uses transforms to the pixels of the holes."""

    def __init__(self, ring, noise, field, W, hole_pix, max_modes, cache_mb=0.0):
        self.spin, self.nt = 0 if field == "T" else 2, max(1, int(noise.nthreads))
        self.nf, self.nalm_mb = ring.nf, len(ring._lidx_mb)
        block = ring.blocks[field]
        self.lmax = lmax = block.lmax
        w = (W / noise.geom["nphi"])[_pixel_rings(noise.geom, hole_pix)]
        hole_pix, w = hole_pix[w > 0], w[w > 0]
        if noise.nside is not None:
            self.ang = ducc0.healpix.Healpix_Base(noise.nside, "RING").pix2ang(hole_pix)
        else:
            self.ang = np.column_stack([x[hole_pix] for x in _pixel_angles(noise.geom)])
        dw = [np.maximum(w - n[hole_pix], 0.0) for n in ((noise.ninv_T,) if field == "T" else (noise.ninv_P[0], noise.ninv_P[2]))]
        basis = None
        if noise.nside is not None and len(hole_pix) > max_modes >= 100:
            basis = _kl_basis(noise, hole_pix, sum(dw) / len(dw), w, block.amp ** 2, self.ang, block.ns_sym, lmax, max_modes)
        if basis is None:
            basis = _group_basis(noise, hole_pix, max_modes)
        else:
            cache_mb = 0.0
        q, clusters = basis
        self.P = [q.multiply(np.sqrt(d)[:, None]).tocsr() for d in dw]         # dw^(1/2) q for each Stokes parameter
        self.n = q.shape[1] * len(self.P)

        # rows of S for the field
        l, k = _alm_l(lmax), ring.fields.index(field)
        beam = (noise.beam_T if field == "T" else noise.beam_P)[l]
        S = ring.S.table[:lmax + 1, :, k]
        self.Sb = [(i, S[l, i] * beam) for i in range(self.nf) if np.any(S[:, i])]
        self.keep = slice(None) if lmax == ring.l_mb else ring._lidx_mb <= lmax
        self._sht = dict(spin=self.spin, lmax=lmax, loc=self.ang, epsilon=1e-11, nthreads=self.nt,
                         mode="GRAD_ONLY" if self.spin else "STANDARD")

        self.dense = None
        nalm = self.nalm_mb
        if lmax == ring.l_mb and self.n * self.nf * nalm * 16 <= cache_mb * 1024.0 ** 2:
            qc = q.tocsc()
            pix = np.split(qc.indices, qc.indptr[1:-1]) * len(self.P)                 # the pixels of each function
            U = np.stack([self.expand(e, p) for e, p in zip(np.eye(self.n), pix)])
            MU = ring._apply_mblock_batch(U).reshape(self.n, -1)
            wt = np.tile(np.where(np.arange(nalm) <= lmax, 1.0, np.sqrt(2.0)), self.nf)   # (m = 0 comes first)

            def real(x):
                return np.hstack([x.real * wt, x.imag * wt])
            U = real(U.reshape(self.n, -1))
            K = [np.eye(self.n) - U @ real(MU).T]
            self.dense = U, MU, real
        else:
            K = self._capacitance(block, clusters)
        nq = q.shape[1]
        self.K_inv = [(np.concatenate([np.arange(a, b) + s * nq for s in range(len(self.P))]), *_invert_hole_K(Kc))
                      for (a, b), Kc in zip(clusters, K)]

    def project(self, x):
        """U^T x for x of shape (nf, nalm)"""
        alm = sum(s * x[i][self.keep] for i, s in self.Sb)
        maps = synthesis_general(alm=np.ascontiguousarray(alm, dtype=np.complex128)[None], **self._sht)
        return np.concatenate([P.T @ m for P, m in zip(self.P, maps)])

    def expand(self, c, pix=None):
        """U c; pix: the pixels where P c is not zero, if they are few"""
        sht, Ps = (self._sht, self.P) if pix is None else (self._sht | dict(loc=self.ang[pix]), [P[pix] for P in self.P])
        maps = np.stack([P @ x for P, x in zip(Ps, np.split(c, len(self.P)))])
        alm = adjoint_synthesis_general(map=maps, **sht)[0]
        out = np.zeros((self.nf, self.nalm_mb), dtype=np.complex128)
        for i, s in self.Sb:
            out[i, self.keep] = s * alm
        return out

    def solve(self, c):
        """K^-1 c"""
        out = np.empty_like(c)
        for idx, cf, K_inv in self.K_inv:
            out[idx] = scipy.linalg.cho_solve(cf, c[idx]) if cf is not None else K_inv @ c[idx]
        return out

    def correction(self, x):
        """U K^-1 U^T x for x = M_ring r, or directly M_ring U K^-1 U^T x if `dense`"""
        if self.dense is None:
            return self.expand(self.solve(self.project(x)))
        U, MU, real = self.dense
        return (self.solve(U @ real(x.reshape(1, -1))[0]) @ MU).reshape(x.shape)

    def _capacitance(self, block, clusters):
        """The blocks of K = 1 - U^T M_ring U for the ranges `clusters` of modes, from the Legendre functions of each m.  Only the
        blocks of the field enter, since T^T S (x, 0, 0) = diag(C)^(1/2) (x, 0, 0) for the mixing T of T and E."""
        dsyrk = scipy.linalg.blas.dsyrk
        th, ring = np.unique(self.ang[:, 0], return_inverse=True)
        proj = [_RingProjection(P, ring, len(th)) for P in self.P]
        phi, lmax, ncomp = self.ang[:, 1], self.lmax, len(self.P)

        def work(start, end):
            K = [np.zeros(((b - a) * ncomp,) * 2, order="F") for a, b in clusters]
            for m0 in range(start, end, 32):
                legs = None                                             # (frees those of the previous range first)
                mvals = np.arange(m0, min(end, m0 + 32))
                legs = (_spin0_leg_chunk(lmax, th, mvals),) if self.spin == 0 else _spin2_leg_chunk(lmax, th, mvals)[1:]
                for j, m in enumerate(mvals):
                    l0, nl = block.m_dims[m]
                    if nl <= 0:
                        continue
                    Y = [np.ascontiguousarray(block.apply_Linv(m, f[l0 - m0:, :, j] * block.amp[l0:, None]).T) for f in legs]
                    c, s = np.cos(m * phi), np.sin(m * phi)
                    if self.spin == 0:
                        rows = [[proj[0](c) @ Y[0]], [proj[0](s) @ Y[0]]]
                    else:                                   # (signs of ducc0 for E modes: Q = -E Fp, U = +E Fm)
                        rows = [[proj[0](c) @ Y[0], -(proj[1](s) @ Y[1])], [proj[0](s) @ Y[0], proj[1](c) @ Y[1]]]
                    for y in rows[:1] if m == 0 else rows:
                        for i, (a, b) in enumerate(clusters):
                            yc = y[0][a:b] if ncomp == 1 else np.vstack([x[a:b] for x in y])
                            K[i] = dsyrk(-1.0 if m == 0 else -2.0, yc.T, beta=1.0, c=K[i], trans=1, lower=0, overwrite_c=True)
            return K

        K = [np.eye((b - a) * ncomp) for a, b in clusters]
        with _blas_single_thread():
            for part in _map_ranges(work, lmax + 1, self.nt, lmax >= 32, 16):
                for x, y in zip(K, part):
                    x += y
        return [np.triu(x) + np.triu(x, 1).T for x in K]


def _build_kl_hole_basis(noise, hole_pix, dw, w_ring, cb2_arr, ang, l_mb,
                         eig_thresh=0.5, max_k=400, max_comp_pix=4000, max_modes=1500):
    """Build an orthonormal per-hole low-rank Karhunen-Loeve (preconditioned Slepian) basis on HEALPix.

    For each 8-connected hole component h, forms the tiny local preconditioned Gram matrix
        G_h(p, q) = sqrt(dw_p dw_q) * sum_{l=2}^{l_mb} (2l+1)/(4pi) * [cb2_l / (1 + cb2_l * w_r)] P_l(v_p . v_q)
    and keeps eigenvectors with eigenvalue > eig_thresh (raising the threshold adaptively if total modes would
    exceed max_modes).  dw, w_ring: the missing and the ring weight at the hole pixels.  Returns [(pixels, functions)] for the
    holes, or None if any single component exceeds max_comp_pix (caller falls back to
    super-pixels)."""
    ncomp, lab = _connected(noise.nside, hole_pix)
    comp_locs = [np.flatnonzero(lab == c_i) for c_i in range(ncomp)]
    if max(len(loc) for loc in comp_locs) > max_comp_pix:
        return None
    V = _unit_vectors(*ang.T)
    sw = np.sqrt(dw)
    w_dens_med = float(np.median(w_ring / np.maximum(noise.wpix[hole_pix], 1e-300)))
    ell = np.arange(l_mb + 1, dtype=np.float64)
    cb2 = np.maximum(np.asarray(cb2_arr[:l_mb + 1], dtype=np.float64), 0.0).copy()
    cb2[:2] = 0.0
    spec_w = ((2.0 * ell + 1.0) / (4.0 * np.pi)) * (cb2 / (1.0 + cb2 * w_dens_med))

    max_cos_min = 1.0
    for loc in comp_locs:
        if len(loc) > 1:
            dots = V[loc] @ V[loc].T
            max_cos_min = min(max_cos_min, float(np.min(dots)))
    max_ang = np.arccos(np.clip(max_cos_min, -1.0, 1.0)) * 1.02 + 1e-6

    n_tab = 2048
    x_tab = np.linspace(np.cos(max_ang), 1.0, n_tab)
    xi_tab = np.zeros(n_tab, dtype=np.float64)
    p0 = np.ones(n_tab, dtype=np.float64)
    p1 = x_tab.copy()
    for l in range(2, l_mb + 1):
        p2 = ((2.0 * l - 1.0) * x_tab * p1 - (l - 1.0) * p0) / l
        if spec_w[l] != 0.0:
            xi_tab += spec_w[l] * p2
        p0, p1 = p1, p2

    comp_eigs = []
    extra_ev = []
    for loc in comp_locs:
        n_h = len(loc)
        if n_h == 1:
            ev = np.array([1.0], dtype=np.float64)
            U = np.ones((1, 1), dtype=np.float64)
        else:
            Vh = V[loc]
            dots = np.clip(Vh @ Vh.T, x_tab[0], 1.0)
            Xi = np.interp(dots, x_tab, xi_tab)
            swh = sw[loc]
            Gh = (swh[:, None] * Xi) * swh[None, :]
            Gh = 0.5 * (Gh + Gh.T)
            ev, U = np.linalg.eigh(Gh)
            ev = ev[::-1]
            U = U[:, ::-1]
        k_cap = min(max_k, n_h)
        comp_eigs.append((loc, ev[:k_cap], U[:, :k_cap]))
        if k_cap > 1:
            extra_ev.append(ev[1:k_cap])

    eff_thr = float(eig_thresh)
    n_base = sum(max(1, int(np.sum(ev > eff_thr))) for _, ev, _ in comp_eigs)
    if max_modes is not None and n_base > max_modes and extra_ev:
        flat = np.sort(np.concatenate(extra_ev))[::-1]
        budget = max(0, int(max_modes) - len(comp_eigs))
        if budget < len(flat):
            eff_thr = max(eff_thr, float(flat[budget]))

    return [(loc, U[:, :max(1, int(np.sum(ev > eff_thr)))]) for loc, ev, U in comp_eigs]


def _group_holes_by_ring_overlap(holes, ang, ns_sym, max_single_cluster=600):
    """Order holes into contiguous colatitude-overlap clusters so every pair of holes sharing rings (or
    N-S mirror rings when ns_sym is True) stays fully coupled in the capacitance K_C = I - U_C^T M_ring U_C.
    When total modes <= max_single_cluster, merges all holes into one fully coupled cluster."""
    tot_modes = sum(Q_h.shape[1] for _, Q_h in holes)
    if tot_modes <= max_single_cluster or len(holes) <= 1:
        return holes, [(0, tot_modes)]
    th = ang[:, 0]
    th_fold = np.minimum(th, np.pi - th) if ns_sym else th
    th_u = np.unique(th_fold)
    dth = float(np.median(np.diff(th_u))) if len(th_u) > 1 else 0.0
    margin = max(2.0 * dth, np.radians(0.25))
    spans = []
    for idx_h, (loc, _) in enumerate(holes):
        t_h = th_fold[loc]
        spans.append((float(np.min(t_h)) - margin, float(np.max(t_h)) + margin, idx_h))
    spans.sort(key=lambda s: s[0])
    ordered_holes = []
    cluster_ranges = []
    c_start = 0
    c_end_th = spans[0][1]
    cur_off = 0
    for t0, t1, idx_h in spans:
        if t0 > c_end_th and cur_off > c_start:
            cluster_ranges.append((c_start, cur_off))
            c_start = cur_off
            c_end_th = t1
        else:
            c_end_th = max(c_end_th, t1)
        ordered_holes.append(holes[idx_h])
        cur_off += holes[idx_h][1].shape[1]
    if cur_off > c_start:
        cluster_ranges.append((c_start, cur_off))
    return ordered_holes, cluster_ranges


def _invert_hole_K(K):
    """Safely factor/invert a symmetric hole capacitance block K = I - U^T M_ring U.
    Uses exact Cholesky when w_min > 1e-8; otherwise floors tiny positive modes at 1e-4 and zeroes truly
    negative invalid modes (w <= -1e-3) so K^+ stays PSD and never amplifies an invalid direction by 10^4."""
    K = 0.5 * (K + K.T)
    wK, vK = np.linalg.eigh(K)
    if wK[0] > 1e-8:
        return scipy.linalg.cho_factor(K), None
    inv_w = np.where(wK > -1e-3, 1.0 / np.maximum(wK, 1e-4), 0.0)
    return None, np.ascontiguousarray((vK * inv_w[None, :]) @ vK.T, dtype=np.float64)
