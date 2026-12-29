"""The shape of a mask on the sphere, from the weights of a noise model: symmetry axes, separate caps, corners of two cuts and
compact holes, for the choice and the set-up of the ring-block preconditioners (ringblocks.py, ringcombined.py)."""
import ducc0
import numpy as np

from .curvedtiles import _healpix_weights, _rebin
from .operators import _alm_l, _pixel_angles


def _unit_vectors(theta, phi):
    return np.column_stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def _pixel_vectors(noise):
    return _unit_vectors(*_pixel_angles(noise.geom))


def _mean_ninv_P(noise):
    return 0.5 * (noise.ninv_P[0] + noise.ninv_P[2])


def _depth(noise):
    """Inverse variance per solid angle in each pixel, of T if there is any"""
    return (noise.ninv_T if noise.ninv_T is not None else _mean_ninv_P(noise)) / noise.wpix


def _axis_angles(ax):
    """The angle of the axis ax from the pole, and the Euler angles of ducc0.sht.rotate_alm that take it there."""
    beta = float(np.arccos(np.clip(ax[2], -1.0, 1.0)))
    return beta, (-float(np.arctan2(ax[1], ax[0])), -beta, 0.0)


def _connected(nside, pix, nthreads=1):
    """Number of connected regions (of 8 neighbours) of the sorted HEALPix pixels pix (RING order), and that of each pixel"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    pos = np.full(hb.npix(), -1, dtype=np.int32)
    pos[pix] = np.arange(len(pix))
    nb = hb.neighbors(pix, nthreads=nthreads).reshape(len(pix), -1)
    i, j = np.nonzero((nb >= 0) & (pos[nb] >= 0))
    graph = coo_matrix((np.ones(len(i), np.int8), (i, pos[nb[i, j]])), shape=(len(pix),) * 2)
    return connected_components(graph, directed=False)


class _MaskShape:
    """The weights of a HEALPix noise model at nside 256, for finding the shape of the mask."""

    def __init__(self, noise, nside=256):
        hb = ducc0.healpix.Healpix_Base(nside, "RING")
        self.nside, self.npix, self.geom = nside, hb.npix(), hb.sht_info()
        self.wpix = np.full(self.npix, 4 * np.pi / self.npix)
        self.lmax_dat, self.nthreads = noise.lmax_dat, noise.nthreads
        self.ninv_T = None if noise.ninv_T is None else _rebin(noise.ninv_T, noise.nside, nside)
        self.ninv_P = None
        if noise.ninv_P is not None:
            w = _rebin(_mean_ninv_P(noise), noise.nside, nside)
            self.ninv_P = (w, None, w)


def _mask_shape(noise):
    """noise itself, or its weights on a coarser grid: the shape of the mask does not need small pixels, for which the
    searches below would take tens of GB."""
    if noise.nside is None or noise.nside <= 256 or noise.nside & (noise.nside - 1):
        return noise
    if "_mask_shape_cache" not in noise.__dict__:
        noise._mask_shape_cache = _MaskShape(noise)
    return noise._mask_shape_cache


def _find_mask_axis(noise):
    """Find best symmetry axis (Euler angles (psi, theta, phi) for ducc0.sht.rotate_alm and unit vector)
    for a curved-sky pixel inverse-noise map.  Returns None if the native z-axis is already best.  Cached on the
    noise object (it allocates several (npix, 3) arrays, ~GB at nside 2048, and is needed by each preconditioner)."""
    if "_mask_axis_cache" in noise.__dict__:
        return noise._mask_axis_cache
    noise._mask_axis_cache = _find_mask_axis_uncached(_mask_shape(noise))
    return noise._mask_axis_cache


def _azimuthal_variance(noise, f, z, nbin):
    """Integral of the square of the map f less its mean in nbin bins of the cosine z of the angle to an axis"""
    bins = np.clip(((z + 1.0) * (nbin / 2.0)).astype(int), 0, nbin - 1)
    tot = np.bincount(bins, weights=noise.wpix, minlength=nbin)
    mean_b = np.bincount(bins, weights=f * noise.wpix, minlength=nbin) / np.maximum(tot, 1e-30)
    return float(np.sum(noise.wpix * (f - mean_b[bins]) ** 2))


def _find_mask_axis_uncached(noise):
    w = _depth(noise)
    wmax = float(np.max(w))
    if wmax <= 0.0:
        return None
    # Use binary mask indicator when masked pixels exist so azimuthal depth anisotropy cannot pull the axis
    masked = w <= 1e-6 * wmax
    has_mask = bool(np.any(masked))
    q = (masked.astype(float) if has_mask else (1.0 - w / wmax)) * noise.wpix
    V = _pixel_vectors(noise)
    I_mat = (V * q[:, None]).T @ V
    _, evecs = np.linalg.eigh(I_mat)
    wn = (~masked).astype(float) if has_mask else (w / wmax)

    best_v = _azimuthal_variance(noise, wn, V[:, 2], 32)
    best_ax = None
    for idx in (0, 2):
        ax = evecs[:, idx]
        if ax[2] < 0:
            ax = -ax
        v_c = _azimuthal_variance(noise, wn, V @ ax, 32)
        if v_c < 0.7 * best_v:
            best_v = v_c
            best_ax = ax
    if best_ax is None:
        return None
    beta, euler = _axis_angles(best_ax)
    return None if beta < np.radians(1.0) else (euler, best_ax)


def _is_mask_sharp(noise):
    """Return True if the curved pixel mask has sharp (binary) edges rather than smooth apodization."""
    w = _depth(noise)
    wmax = float(np.max(w))
    if wmax <= 0.0:
        return True
    obs = w > 1e-6 * wmax
    if not np.any(obs):
        return True
    w_med = float(np.median(w[obs]))
    frac_taper = float(np.mean((w > 1e-4 * w_med) & (w < 0.4 * w_med)))
    return frac_taper < 0.02


def _detect_mask_axes(noise, max_axes=3):
    """Detect dominant axisymmetric component axes of a curved-sky mask via two-pass boundary-tangent RANSAC:
    on any small or great circle about axis `a`, the boundary tangent t = n x grad(m) satisfies t . a = 0.
    Cached on `noise`."""
    cache = noise.__dict__.setdefault("_mask_axes_cache", {})
    if max_axes not in cache:
        cache[max_axes] = _detect_mask_axes_uncached(_mask_shape(noise), max_axes=max_axes)
    return cache[max_axes]


def _detect_mask_axes_uncached(noise, max_axes=3):
    w = _depth(noise)
    wmax = float(np.max(w))
    if wmax <= 0.0:
        return []
    obs = w > 1e-6 * wmax
    if np.all(obs) or not np.any(obs):
        return []
    w_med = float(np.median(w[obs]))
    m = (w > 0.25 * w_med).astype(np.float64)
    lg = min(96, int(noise.lmax_dat))
    if lg < 8:
        return []
    alm_m = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(m * noise.wpix)[None], spin=0, lmax=lg,
                                        nthreads=noise.nthreads, **noise.geom)[0]
    l_g = _alm_l(lg)
    alm_sm = alm_m * np.exp(-0.5 * (l_g / (0.45 * lg)) ** 2)
    d1 = ducc0.sht.synthesis_deriv1(alm=np.ascontiguousarray(alm_sm)[None], lmax=lg,
                                    nthreads=noise.nthreads, **noise.geom)
    g_th, g_ph = d1[0], d1[1]
    gnorm = np.hypot(g_th, g_ph)
    gmax = float(np.max(gnorm))
    if gmax <= 0.0:
        return []
    sel = gnorm > 0.45 * gmax
    if int(np.sum(sel)) < 20:
        return []
    th_p, ph_p = (x[sel] for x in _pixel_angles(noise.geom))
    gt, gp = g_th[sel] / gnorm[sel], g_ph[sel] / gnorm[sel]
    ct, st_ = np.cos(th_p), np.sin(th_p)
    cp, sp_ = np.cos(ph_p), np.sin(ph_p)
    e_th = np.column_stack([ct * cp, ct * sp_, -st_])
    e_ph = np.column_stack([-sp_, cp, np.zeros_like(cp)])
    T = -gp[:, None] * e_th + gt[:, None] * e_ph
    rng = np.random.default_rng(123)
    rem = np.ones(len(T), dtype=bool)
    tol_sin = np.sin(np.radians(4.0))
    axes = []
    for _ in range(int(max_axes)):
        idx = np.flatnonzero(rem)
        if len(idx) < max(20, int(0.08 * len(T))):
            break
        Tr = T[idx]
        n_pairs = min(500, len(idx) * (len(idx) - 1) // 2)
        i1 = rng.integers(0, len(idx), size=n_pairs)
        i2 = rng.integers(0, len(idx), size=n_pairs)
        cands = np.cross(Tr[i1], Tr[i2])
        cn = np.linalg.norm(cands, axis=1)
        ok = cn > 0.1
        if np.any(ok):
            cands = np.vstack([np.array([[0.0, 0.0, 1.0]]), cands[ok] / cn[ok, None]])
        else:
            cands = np.array([[0.0, 0.0, 1.0]])
        dots = np.abs(Tr @ cands.T)
        counts = np.sum(dots < tol_sin, axis=0)
        best = int(np.argmax(counts))
        if counts[best] < max(20, int(0.12 * len(T))):
            break
        inl = dots[:, best] < tol_sin
        _, _, vt = np.linalg.svd(Tr[inl], full_matrices=False)
        ax = vt[-1]
        inl2 = np.abs(Tr @ ax) < np.sin(np.radians(2.0))
        if int(np.sum(inl2)) >= 15:
            _, _, vt = np.linalg.svd(Tr[inl2], full_matrices=False)
            ax = vt[-1]
        if ax[2] < 0:
            ax = -ax
        if np.arccos(np.clip(ax[2], -1.0, 1.0)) < np.radians(1.0):
            ax = np.array([0.0, 0.0, 1.0])
        if all(abs(float(ax @ a0)) < np.cos(np.radians(15.0)) for a0 in axes):
            axes.append(ax)
        rem[idx[np.abs(Tr @ ax) < np.sin(np.radians(6.0))]] = False
    return axes


def _detect_mask_corners(noise, axes):
    """Find corner points where the boundary circles of the first two detected axes intersect on S^2."""
    if len(axes) < 2:
        return []
    w = _depth(noise)
    obs = w > 1e-6 * float(np.max(w))
    V = _pixel_vectors(noise)
    nbin = min(90, max(36, 2 * (noise.nside or 32)))
    edges = np.linspace(-1.0, 1.0, nbin + 1)
    c_lists = []
    for ax in axes[:2]:
        z_r = np.clip(V @ ax, -1.0, 1.0)
        b = np.clip(np.searchsorted(edges, z_r) - 1, 0, nbin - 1)
        cnt = np.bincount(b, minlength=nbin)
        has_obs = np.bincount(b, weights=obs.astype(float), minlength=nbin) > 0
        valid = cnt > 0
        if not np.all(valid):
            has_obs = np.interp(np.arange(nbin), np.flatnonzero(valid), has_obs[valid].astype(float)) > 0.5
        trans = np.flatnonzero(has_obs[:-1] != has_obs[1:])
        c_lists.append([float(edges[t + 1]) for t in trans])
    a1, a2 = axes[0], axes[1]
    d = float(a1 @ a2)
    denom = 1.0 - d * d
    if denom < 0.05:
        return []
    cross = np.cross(a1, a2)
    corners = []
    for c1 in c_lists[0]:
        for c2 in c_lists[1]:
            al = (c1 - d * c2) / denom
            be = (c2 - d * c1) / denom
            rem = 1.0 - (al * al + be * be + 2.0 * d * al * be)
            if rem <= 1e-6:
                continue
            gam = np.sqrt(rem / denom)
            for sgn in (+1.0, -1.0):
                pt = al * a1 + be * a2 + sgn * gam * cross
                pt /= np.linalg.norm(pt)
                near = (V @ pt) > np.cos(np.radians(10.0))
                if np.any(obs[near]) and np.any(~obs[near]):
                    if all(float(pt @ q) < np.cos(np.radians(10.0)) for q in corners):
                        corners.append(pt)
    return corners


def _detect_disjoint_caps(noise, coaxial=False):
    """Detect if a HEALPix mask consists of 2..6 disconnected observed patches that are each approximately
    axisymmetric about their own binary-mask centroid (e.g. separate survey caps).  Returns a list of
    (component_bool_mask, centroid_axis) or None; None also if they share an axis to about 10 degrees, unless coaxial.
    Cached on `noise`."""
    cache = noise.__dict__.setdefault("_disjoint_caps_cache", {})
    if coaxial not in cache:
        shape = _mask_shape(noise)
        res = _detect_disjoint_caps_uncached(shape, coaxial)
        if res is not None and shape is not noise:
            res = _detect_disjoint_caps_uncached(noise, coaxial)
        cache[coaxial] = res
    return cache[coaxial]


def _detect_disjoint_caps_uncached(noise, coaxial=False):
    if noise.nside is None:
        return None
    wsum = np.zeros(noise.npix)
    if noise.ninv_T is not None:
        wsum += noise.ninv_T / np.max(noise.ninv_T) if np.max(noise.ninv_T) > 0 else 0.0
    if noise.ninv_P is not None:
        wP = _mean_ninv_P(noise)
        wsum += wP / np.max(wP) if np.max(wP) > 0 else 0.0
    # observed in T or P: every observed pixel must belong to some patch, else the block-Jacobi M is singular there
    obs = (wsum / noise.wpix) > 1e-6 * float(np.max(wsum / noise.wpix)) if np.max(wsum) > 0 else None
    if obs is None or np.all(obs) or not np.any(obs):
        return None
    idx = np.flatnonzero(obs)
    ncomp, lab = _connected(noise.nside, idx)
    if not (2 <= ncomp <= 6):
        return None
    comps = []
    for c_i in range(ncomp):
        cm = np.zeros(noise.npix, dtype=bool)
        cm[idx[lab == c_i]] = True
        # every component must be a significant patch (>= 1% of sky); small islands would be left unpreconditioned
        if float(np.sum(noise.wpix[cm])) < 0.01 * 4.0 * np.pi:
            return None
        comps.append(cm)
    V = _pixel_vectors(noise)

    # bins in cos(angle from the axis): 64, and finer ones while they still hold >= 12 pixels.  A bin that straddles a
    # sharp edge counts as non-azimuthal variance even for an exactly axisymmetric cap (9% for a 35 degree polar cap
    # at nside 16 with 64 bins, which made the classification depend on nside), so take the smallest value
    nbins = [nb for nb in (64, 128, 256) if nb == 64 or noise.npix >= 12 * nb]

    def az_frac(f, axis):
        """Fraction of the variance of the indicator f that is not azimuthal about `axis`."""
        z = V @ axis
        fs = float(np.sum(noise.wpix * f))
        best = min(_azimuthal_variance(noise, f, z, nb) for nb in nbins)
        return best / max(fs * (1.0 - fs / (4.0 * np.pi)), 1e-30)

    out = []
    for cm in comps:
        cent = np.sum(V[cm] * noise.wpix[cm, None], axis=0)
        nc = float(np.linalg.norm(cent))
        if nc < 0.2 * float(np.sum(noise.wpix[cm])):
            return None
        cent /= nc
        if az_frac(cm.astype(float), cent) > 0.08:
            return None
        out.append((cm, cent))
    # Reject coaxial patches (e.g. North + South caps of a Galactic cut, possibly with holes shifting the centroids):
    # a single ring-block axis already handles those.
    # (ringcombined._make_curved_ring_precond comes back for them where that axis is not close enough for the band)
    cents = [c for _, c in out]
    if coaxial:
        return out
    if all(abs(float(a @ b)) > np.cos(np.radians(10.0)) for k, a in enumerate(cents) for b in cents[k + 1:]):
        return None
    # Reject if the union is already close to axisymmetric about any candidate axis
    of = obs.astype(float)
    cand = cents + [np.array([0.0, 0.0, 1.0])]
    fa = _find_mask_axis(noise)
    if fa is not None:
        cand.append(np.asarray(fa[1], float))
    if any(az_frac(of, a) <= 0.08 for a in cand):
        return None
    return out


def _hole_nest_keys(nside, hole_pix):
    """NEST indices of RING pixels `hole_pix` at nside, for grouping hole pixels into hierarchical super-pixels, and
    the NEST base pixel area.  NEST ordering needs a power-of-two nside, so for other nside the pixel centres are
    assigned to the NEST pixels of the next power of two."""
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    if nside & (nside - 1) == 0:
        return hb.ring2nest(hole_pix), 4.0 * np.pi / (12.0 * nside * nside)
    nside_h = 1 << int(np.ceil(np.log2(nside)))
    nest = ducc0.healpix.Healpix_Base(nside_h, "NEST").ang2pix(hb.pix2ang(hole_pix))
    return nest, 4.0 * np.pi / (12.0 * nside_h * nside_h)


def _compact(ns, low, seed, nthreads=1, share=0.1):
    """The connected regions of low on a HEALPix grid that have at least the fraction `share` of their pixels in seed, and
    the pixels of seed in the others (a hole in a region of low depth)."""
    pix = np.flatnonzero(low)
    if not len(pix):
        return low
    lab = _connected(ns, pix, nthreads)[1]
    out = low & seed
    out[pix] |= (np.bincount(lab, seed[pix]) >= share * np.bincount(lab))[lab]
    return out


def _hole_pixels(noise, ninv, edge=0.3, empty=0.03):
    """(hole, dens): the pixels of compact holes, with their apodized edges, and the mean weight per solid angle of the
    other pixels of each ring.  A hole is a connected region of less than `edge` of the median weight of the ring that
    has at least 10% of its pixels below `empty` of it, so that variations of the depth are not holes (of a larger such region
    only the pixels below `empty` count).  In rings where such
    regions cover 35% or more, and on grids other than HEALPix or rings of equal length, only unobserved pixels count,
    and in these rings the mean is that of all pixels."""
    rs, nphi = noise.geom["ringstart"].astype(int), noise.geom["nphi"].astype(int)
    low, seed, some, full = np.zeros(noise.npix, bool), np.zeros(noise.npix, bool), False, np.zeros(len(rs), bool)
    for i, (a, n) in enumerate(zip(rs, nphi)):
        w = ninv[a:a + n]
        on = w > 0
        if not np.any(on) or (np.all(on) and w.min() == w.max()):
            continue
        med = np.median(w[on])
        lo = w < edge * med
        if np.mean(lo) < 0.35:
            low[a:a + n], seed[a:a + n] = lo, w <= empty * med
            some = some or np.any(seed[a:a + n])
        else:
            low[a:a + n] = seed[a:a + n] = ~on
            full[i] = True
            some = some or not np.all(on)
    if some:
        if noise.nside is not None:
            low = _compact(noise.nside, low, seed, noise.nthreads)
        elif np.all(nphi == nphi[0]):
            from scipy.ndimage import label
            order = np.argsort(noise.geom["theta"])
            # Align longitudes before joining adjacent rings. The first pixel
            # of a custom grid need not have the same longitude on every ring.
            phi = np.asarray(noise.geom["phi0"])[order]
            shift = np.rint((phi - phi[0]) * nphi[0] / (2 * np.pi)).astype(int)
            idx = rs[order, None] + (np.arange(nphi[0])[None] - shift[:, None]) % nphi[0]
            lab = label(low[idx], np.ones((3, 3)))[0]
            up = np.arange(lab.max() + 1)                                   # join across phi = 0
            for d in (-1, 0, 1):
                a, b = lab[max(d, 0):len(lab) + min(d, 0), 0], lab[max(-d, 0):len(lab) + min(-d, 0), -1]
                for x, y in set(zip(a[(a > 0) & (b > 0)].tolist(), b[(a > 0) & (b > 0)].tolist())):
                    up[up == up[x]] = up[y]
            lab = up[lab]
            keep = np.bincount(lab.ravel(), seed[idx].ravel()) >= 0.1 * np.bincount(lab.ravel())
            keep[0] = False
            low[idx] = keep[lab] | (low & seed)[idx]
        else:
            low &= ninv <= 0
    else:
        low[:] = False
    use = [np.arange(a, a + n)[full[i] | ~low[a:a + n]] for i, (a, n) in enumerate(zip(rs, nphi))]
    dens = np.array([np.sum(ninv[u]) / max(np.sum(noise.wpix[u]), 1e-300) for u in use])
    return low, dens


def _ring_blocks_fail(noise, caps, axes=None, comps=None, limit=1.0):
    """Whether the mask has masked regions that the ring blocks do not describe and that can hide modes of the signal, so
    that they would converge slowly.  Described are, with one axis, rings that are masked completely, and if it is the z
    axis of the map, as holes, the masked parts of rings that cover less than 35% of them; with two axes, what either cut
    masks; with the disconnected patches comps of _detect_disjoint_caps, the outside of the caps.  Any other region fails
    that contains a circle of radius limit * pi / lmax.  Holes fail above 14 pi / lmax or 4000 pixels, the limits of
    holes._build_kl_hole_basis, or 3000 modes in all.  caps: highest multipole of the blocks for each field."""
    from scipy.spatial import cKDTree

    for spin, w, lmax in ((0, noise.ninv_T, caps["T"]), (2, noise.ninv_P, max(caps["E"], caps["B"]))):
        if w is None or lmax < 2:
            continue
        ns = 1 << int(np.ceil(np.log2(max(0.8 * lmax, 16))))
        ns = min(ns, 1024 if noise.nside is None else min(1024, 1 << int(np.log2(noise.nside))))
        w = _healpix_weights(noise, spin, ns)
        if not np.any(w > 0):
            continue
        masked = w < 0.03 * np.percentile(w[w > 0], 90)
        if not np.any(masked):
            continue
        hb = ducc0.healpix.Healpix_Base(ns, "RING")
        v = hb.pix2vec(np.arange(hb.npix()), nthreads=noise.nthreads)
        unit = np.pi / lmax

        def ring(ax):
            """Index of the ring about ax, about a pixel wide, that contains each pixel."""
            return (np.arccos(np.clip(v @ np.asarray(ax), -1, 1)) / (np.pi / (2 * ns))).astype(np.int32)

        def fraction(ax):
            """Masked fraction of the ring about ax that contains each pixel."""
            k = ring(ax)
            return (np.bincount(k, masked, 2 * ns + 1) / np.maximum(np.bincount(k, minlength=2 * ns + 1), 1))[k]

        def radius(p, inside):
            """Distance of the centres of the pixels p, all those inside a region, to its edge."""
            nb = hb.neighbors(p, nthreads=noise.nthreads)
            rim = np.unique(nb[(nb >= 0) & ~inside[nb]])
            if not len(rim):
                return np.full(len(p), np.pi)
            return cKDTree(v[rim]).query(v[p], workers=noise.nthreads)[0] - 0.5 * np.sqrt(4 * np.pi / len(v))
        if comps is not None:
            hc = ducc0.healpix.Healpix_Base(noise.nside, "RING")
            miss = np.zeros(len(v), bool)
            for pix, ax in comps:
                miss |= masked & (v @ ax > np.percentile(hc.pix2vec(np.flatnonzero(pix)) @ ax, 1))
        elif len(axes) == 1:
            k = ring(axes[0])                                               # (relative to the ring: not its depth)
            typ = (np.bincount(k, w) / np.maximum(np.bincount(k, w > 0), 1))[k]
            masked &= w < 0.03 * typ
            f, native = fraction(axes[0]), abs(axes[0][2]) > np.cos(np.radians(1.0))
            miss, hole = masked & (f >= (0.35 if native else 0)) & (f < 0.98), masked & (f < 0.35) & native
            p = np.flatnonzero(hole)
            if len(p):
                low = _compact(ns, w < 0.3 * typ, hole, noise.nthreads)     # with the apodized edge, as _hole_pixels
                rad = radius(np.flatnonzero(low), low)[hole[low]]
                big = 14 * unit if noise.nside is None else min(14 * unit, 34 / noise.nside)
                if np.max(rad) > big or np.count_nonzero(rad > 0.5 * unit) * lmax ** 2 / len(v) > 3000:
                    return True
        else:
            miss = masked & np.all([fraction(ax) < 0.98 for ax in axes], axis=0)
        p = np.flatnonzero(miss)
        if len(p) and np.max(radius(p, miss)) > limit * unit:
            return True
    return False
