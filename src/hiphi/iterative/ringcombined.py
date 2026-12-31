"""Preconditioners made of several ring blocks (ringblocks.py): sweeps over two axes, separate caps, and the change of the
covariance from unlensed to lensed; and the choice of the preconditioner for a mask on the sphere."""
import warnings

import ducc0
import numpy as np

from ..maps import GLGrid, packed_index
from ._threads import _get_ring_pool
from .cgsolvers import _solve_harm_pcg_energy
from .curvedtiles import TilePrecond
from .harmonic import (
    FIELDS,
    PerMode,
    _active_fields,
    _auto_l_mb_fields,
    _CurvedDatOp,
    _CurvedPrecond,
    _dot,
    _on_low_l,
    _peak_snr,
    _whitened,
)
from .hodlr import _apply_2x2
from .holes import _ring_index
from .legendre import _cap_slepian_modes_z
from .maskshape import (
    _axis_angles,
    _depth,
    _detect_disjoint_caps,
    _detect_mask_axes,
    _detect_mask_corners,
    _find_mask_axis,
    _is_mask_sharp,
    _mean_ninv_P,
    _pixel_vectors,
    _ring_blocks_fail,
)
from .noise import CurvedPixelNoise, _map_P
from .operators import _alm_l, _cut, _lmax
from .ringblocks import _binned_rings, _gl_rings_about, _m_layout, _RingBlockPrecond


def _est_lmax_BA(op, A, B, shape, niter=15):
    """Estimate the largest eigenvalue of B A (A, B SPD) by power iteration with the A-inner-product Rayleigh
    quotient <Av, B Av> / <v, Av>, which is a lower bound converging monotonically to lambda_max (BA is
    self-adjoint in the A-inner product).  One application of A and B per step."""
    rng = np.random.default_rng(7)
    v = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    Av = A(v)
    lam = 0.0
    for _ in range(int(niter)):
        vAv = _dot(op, v, Av)
        if not vAv > 0:
            break
        w = B(Av)
        lam = max(lam, _dot(op, Av, w) / vAv)
        Aw = A(w)
        nw = np.sqrt(max(_dot(op, w, Aw), 1e-300))
        v, Av = w / nw, Aw / nw
    return float(lam)


class _MultiAxisRingPrecond(_CurvedPrecond):
    """Multi-axis ring-block Schwarz preconditioner for curved-sky masks made of two intersecting circular cuts
    (e.g. a Galactic cut intersected with a tilted declination band).

    Combines damped per-axis _RingBlockPrecond solves (ring weights averaged about each detected cut axis over
    pixels not masked by the other cut) with a Galerkin projection B_c onto corner-centred Slepian functions plus
    l <= 12 multipoles, in the symmetric multiplicative sweep B_0 -> B_1 -> B_c -> B_1 -> B_0 (SPD while each
    omega_k lambda_max(B_k A0) < 2)."""

    is_multi_axis = True

    def __init__(self, op, noise, C, fields, M_iso=None, axes=None, l_mb_max=None):
        C = self._setup(op, noise, C, fields, M_iso)
        self._setup_dat(C)
        self.l_low = ld = self.ld
        self.l_mb = lmb = max(_auto_l_mb_fields(noise, C, fields, ld, l_mb_max).values())
        self.axes = list(_detect_mask_axes(noise) if axes is None else axes)[:2]
        self.active = self.is_multi_axis = (len(self.axes) >= 2 and lmb >= 2 and not getattr(noise, "is_uniform", False)
                                            and bool(_active_fields(C[:lmb + 1], fields)))
        if not self.active:
            return

        # Build blended conditional azimuthal ring-block preconditioner for each axis using 1D ring weights
        floor = 0.50 if _is_mask_sharp(noise) else 0.40
        V = _pixel_vectors(noise)
        w_ref = _depth(noise)
        w_pos = w_ref[w_ref > 1e-6 * float(np.max(w_ref))]
        interior = w_ref > 0.4 * float(np.median(w_pos)) if len(w_pos) else np.zeros(noise.npix, dtype=bool)
        nbin_m = min(128, max(32, 2 * (noise.nside or 64)))
        edges_m = np.linspace(0.0, np.pi, nbin_m + 1)
        reached = []                                   # for each axis: the pixels at angles from it that have data somewhere
        for ax in self.axes:
            th = np.arccos(np.clip(V @ ax, -1.0, 1.0))
            i = np.clip(np.searchsorted(edges_m, th) - 1, 0, nbin_m - 1)
            reached.append((np.bincount(i, weights=interior.astype(float), minlength=nbin_m) > 0)[i])
        ninv = {f: noise.ninv_T if f == "T" else _mean_ninv_P(noise) for f in "TE" if f in fields}

        self.Bs = []
        for ax, ok in zip(self.axes, reached[::-1]):   # ok: the pixels not masked by the other cut
            beta, euler = _axis_angles(ax)
            tilted = beta >= np.radians(0.5)
            if tilted:
                theta, area, ring = _gl_rings_about(V, ax, lmb)
            else:
                theta, euler, ring = noise.geom["theta"], None, _ring_index(noise.geom)
                area = np.bincount(ring, weights=noise.wpix)
            rings = {f: _binned_rings(noise, x, area, ring, ok, floor, fill=tilted) for f, x in ninv.items()}
            self.Bs.append(_RingBlockPrecond(self.op_d, noise, C[:ld + 1], fields, self.M_iso_d, l_mb_max=l_mb_max,
                                             hole_correction=False, _ring_override=(theta, rings, euler)))
        del V, reached, interior

        # Per-axis damping omega_k: omega * lambda_max(B A0) < 2 keeps the symmetric sweep SPD; 1.4 leaves margin for the
        # lower-bound estimate
        A0 = _whitened(noise, self.S_d)
        shape = (self.nf, len(_alm_l(ld)))
        self.omegas = [min(1.0, 1.40 / max(_est_lmax_BA(self.op_d, A0, B, shape), 1e-12)) for B in self.Bs]

        # Joint pure-T Corner-Slepian + coarse low-l Galerkin subspace (for high-SNR T / TEB)
        self._Bc = None
        self.k_corner = 0
        if "T" in fields and _peak_snr(C, noise.max_Ninv_spec(ld), (0,)) > 1e4:
            corners = _detect_mask_corners(noise, self.axes)
            if corners:
                self._Bc, self.k_corner = self._build_corner_subspace(C, corners)

    def _build_corner_subspace(self, C, corners):
        noise, fields, ld, lmb = self.noise, self.fields, self.ld, self.l_mb
        nt = noise.nthreads
        # Cap corner Slepian l_max at 256 so assembly and RAM stay compact even at lmax_dat=500..3000
        l_c = min(lmb, 256)
        li, mi = packed_index(l_c)
        nalm_c = len(li)
        nf = len(FIELDS[fields])
        S_sub = self.S_d.table[:l_c + 1]
        inv_S_col0 = np.zeros((l_c + 1, nf), dtype=np.float64)
        for l in range(2, l_c + 1):
            bT = noise.beam_T[l]
            if bT <= 0:
                continue
            if nf == 1:
                if S_sub[l, 0, 0] > 0:
                    inv_S_col0[l, 0] = 1.0 / (S_sub[l, 0, 0] * bT)
            else:
                S2 = S_sub[l, :2, :2]
                det = S2[0, 0] * S2[1, 1] - S2[0, 1] ** 2
                tr = S2[0, 0] + S2[1, 1]
                if det > 1e-24 * tr * tr:
                    inv_S_col0[l, 0] = S2[1, 1] / (det * bT)
                    inv_S_col0[l, 1] = -S2[1, 0] / (det * bT)
                elif S2[0, 0] > 0:
                    inv_S_col0[l, 0] = 1.0 / (S2[0, 0] * bT)

        # Pick corner radius scaling ~800/l_c deg, shrunk if needed so total modes <= 650
        lc_coarse = min(12, l_c)
        max_corner_total = 500
        nc = len(corners)
        R_deg = float(np.clip(800.0 / max(l_c, 16), 1.5, 12.0))
        modes_z = _cap_slepian_modes_z(l_c, np.radians(R_deg), thresh=0.30)
        n_per_c = sum(1 if m == 0 else 2 for m, _, _ in modes_z)
        while n_per_c * nc > max_corner_total and R_deg > 1.5:
            R_deg *= 0.8
            modes_z = _cap_slepian_modes_z(l_c, np.radians(R_deg), thresh=0.30)
            n_per_c = sum(1 if m == 0 else 2 for m, _, _ in modes_z)

        s2_l = np.sum(inv_S_col0 ** 2, axis=1)
        m_starts = _m_layout(l_c)[0]

        # 1. Coarse low-l modes (2 <= l <= lc_coarse)
        coarse_info = []
        if lc_coarse >= 2:
            for k in range(nalm_c):
                if 2 <= li[k] <= lc_coarse:
                    nu = float(np.sqrt(s2_l[li[k]]))
                    if nu > 1e-12:
                        for ph in ((1.0,) if mi[k] == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
                            coarse_info.append((k, ph, 1.0 / nu))
        n_coarse = len(coarse_info)

        # 2. North-pole corner Slepian modes (zeroing l <= lc_coarse and normalizing by s2_l is rotationally invariant)
        z_modes_norm = []
        for m, _, vl in modes_z:
            l_start = max(m, 2)
            vl_c = vl.copy()
            if lc_coarse >= l_start:
                vl_c[:lc_coarse + 1 - l_start] = 0.0
            nu = float(np.sqrt(np.dot(vl_c * vl_c, s2_l[l_start:l_c + 1])))
            if nu > 1e-12:
                z_modes_norm.append((m, l_start, vl_c / nu))
        n_per_corner = sum(1 if m == 0 else 2 for m, _, _ in z_modes_norm)
        n_tot = n_coarse + nc * n_per_corner
        if n_tot == 0:
            return None, 0

        corner_angles = []
        for c_vec in corners:
            c = np.asarray(c_vec, float)
            c = c / np.linalg.norm(c)
            beta = float(np.arccos(np.clip(c[2], -1.0, 1.0)))
            alpha = float(np.arctan2(c[1], c[0]))
            corner_angles.append((alpha, beta, beta > 1e-10))

        # 3. Project noise.ninv_T once onto exact GL(4*l_c, 2*l_c) when fine grid is larger (nside-independent assembly)
        n_gl_est = (2 * l_c + 1) * (4 * l_c + 1)
        if noise.npix <= n_gl_est:
            eval_geom = noise.geom
            w_eval = noise.ninv_T
        else:
            gl = GLGrid(4 * l_c, 2 * l_c, nthreads=nt)
            alm_w = ducc0.sht.adjoint_synthesis(
                map=np.ascontiguousarray(noise.ninv_T, dtype=np.float64)[None],
                spin=0, lmax=2 * l_c, nthreads=nt, **noise.geom,
            )[0]
            w_eval = ducc0.sht.synthesis(alm=alm_w[None], spin=0, lmax=2 * l_c, nthreads=nt, **gl.geom)[0] * gl.wpix
            eval_geom = gl.geom

        # 4. Assemble Ac corner-by-corner (< 60 MB temp RAM, ~2 MB persistent RAM via matrix-free apply_Bc)
        Ac = np.zeros((n_tot, n_tot), dtype=np.float64)
        wt1 = np.sqrt(np.where(mi == 0, 1.0, 2.0))
        w_s2 = np.concatenate([s2_l[li], s2_l[li]])

        if n_coarse > 0:
            Ac[np.arange(n_coarse), np.arange(n_coarse)] = 1.0
            nalm_s = (lc_coarse + 1) * (lc_coarse + 2) // 2
            k_small_arr = np.empty(n_coarse, dtype=int)
            ph_c_arr = np.empty(n_coarse, dtype=np.complex128)
            inv_nu_arr = np.empty(n_coarse, dtype=np.float64)
            wm_c_arr = np.empty(n_coarse, dtype=np.float64)
            for j, (k, ph, inv_nu) in enumerate(coarse_info):
                l_k, m_k = int(li[k]), int(mi[k])
                k_small_arr[j] = m_k * (lc_coarse + 1) - m_k * (m_k - 1) // 2 + (l_k - m_k)
                ph_c_arr[j] = ph
                inv_nu_arr[j] = inv_nu
                wm_c_arr[j] = 1.0 if m_k == 0 else 2.0
            gl_s = GLGrid(4 * lc_coarse, 2 * lc_coarse, nthreads=nt)
            alm_ws = ducc0.sht.adjoint_synthesis(
                map=np.ascontiguousarray(w_eval, dtype=np.float64)[None],
                spin=0, lmax=2 * lc_coarse, nthreads=nt, **eval_geom,
            )[0]
            w_s = ducc0.sht.synthesis(alm=alm_ws[None], spin=0, lmax=2 * lc_coarse, nthreads=nt, **gl_s.geom)[0] * gl_s.wpix
            for j in range(n_coarse):
                a_s = np.zeros(nalm_s, dtype=np.complex128)
                a_s[k_small_arr[j]] = ph_c_arr[j] * inv_nu_arr[j]
                m_p = ducc0.sht.synthesis(alm=a_s[None], spin=0, lmax=lc_coarse, nthreads=nt, **gl_s.geom)[0]
                h_s = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(w_s * m_p)[None], spin=0, lmax=lc_coarse,
                                                  nthreads=nt, **gl_s.geom)[0]
                Ac[:n_coarse, j] += wm_c_arr * inv_nu_arr * np.real(np.conj(ph_c_arr) * h_s[k_small_arr])
            c_k_idx = np.array([x[0] for x in coarse_info], dtype=int)
        else:
            c_k_idx = np.zeros(0, dtype=int)
            ph_c_arr = np.zeros(0, dtype=np.complex128)
            inv_nu_arr = np.zeros(0, dtype=np.float64)
            wm_c_arr = np.zeros(0, dtype=np.float64)

        def build_corner_A(c_i):
            alpha, beta, need_rot = corner_angles[c_i]
            A_ci = np.empty((n_per_corner, 2 * nalm_c), dtype=np.float64)
            alms = []
            row = 0
            for m, l_start, vl_s in z_modes_norm:
                s0 = m_starts[m] + (l_start - m)
                for ph in ((1.0,) if m == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
                    a = np.zeros(nalm_c, dtype=np.complex128)
                    a[s0:s0 + len(vl_s)] = ph * vl_s
                    if need_rot:
                        a = ducc0.sht.rotate_alm(np.ascontiguousarray(a), l_c, 0.0, beta, alpha, nthreads=nt)
                    A_ci[row, :nalm_c] = a.real * wt1
                    A_ci[row, nalm_c:] = a.imag * wt1
                    alms.append(a)
                    row += 1
            return A_ci, alms

        for c_i in range(nc):
            r0 = n_coarse + c_i * n_per_corner
            r1 = r0 + n_per_corner
            A_ci, alms_i = build_corner_A(c_i)
            H_ci = A_ci * w_s2[None, :]
            for j, a in enumerate(alms_i):
                m_p = ducc0.sht.synthesis(alm=a[None], spin=0, lmax=l_c, nthreads=nt, **eval_geom)[0]
                h_j = ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray(w_eval * m_p)[None], spin=0, lmax=l_c,
                                                  nthreads=nt, **eval_geom)[0]
                H_ci[j, :nalm_c] += h_j.real * wt1
                H_ci[j, nalm_c:] += h_j.imag * wt1
                if n_coarse > 0:
                    Ac[:n_coarse, r0 + j] = wm_c_arr * inv_nu_arr * np.real(np.conj(ph_c_arr) * h_j[c_k_idx])
            del alms_i
            Ac[r0:r1, r0:r1] = A_ci @ H_ci.T
            del A_ci
            if n_coarse > 0:
                Ac[r0:r1, :n_coarse] = Ac[:n_coarse, r0:r1].T
            for c_j in range(c_i):
                q0 = n_coarse + c_j * n_per_corner
                q1 = q0 + n_per_corner
                A_cj, _ = build_corner_A(c_j)
                blk = A_cj @ H_ci.T
                Ac[q0:q1, r0:r1] = blk
                Ac[r0:r1, q0:q1] = blk.T
                del A_cj
            del H_ci

        Ac = 0.5 * (Ac + Ac.T)
        ev, V = np.linalg.eigh(Ac)
        keep = ev > 1e-10 * ev[-1]
        Ac_pinv = np.ascontiguousarray((V[:, keep] * (1.0 / ev[keep])[None, :]) @ V[:, keep].T)
        need_cut = (l_c < ld)
        keep_lc = (_alm_l(ld) <= l_c) if need_cut else None
        inv_S_li = [inv_S_col0[li, f_i] if np.any(inv_S_col0[:, f_i]) else None for f_i in range(nf)]
        sq2 = np.sqrt(2.0)
        inv_sq2 = 1.0 / sq2

        def apply_Bc(r_dat):
            rc = np.stack([_cut(a, l_c) for a in r_dat]) if need_cut else r_dat
            r_proj = np.zeros(nalm_c, dtype=np.complex128)
            for f_i, col in enumerate(inv_S_li):
                if col is not None:
                    r_proj += col * rc[f_i]
            proj = np.empty(n_tot, dtype=np.float64)
            if n_coarse > 0:
                proj[:n_coarse] = wm_c_arr * inv_nu_arr * np.real(np.conj(ph_c_arr) * r_proj[c_k_idx])
            pos = n_coarse
            for alpha, beta, need_rot in corner_angles:
                hr = (ducc0.sht.rotate_alm(np.ascontiguousarray(r_proj), l_c, -alpha, -beta, 0.0, nthreads=nt)
                      if need_rot else r_proj)
                for m, l_start, vl_s in z_modes_norm:
                    s0 = m_starts[m] + (l_start - m)
                    sl = hr[s0:s0 + len(vl_s)]
                    if m == 0:
                        proj[pos] = float(np.dot(vl_s, sl.real))
                        pos += 1
                    else:
                        proj[pos] = sq2 * float(np.dot(vl_s, sl.real))
                        proj[pos + 1] = sq2 * float(np.dot(vl_s, sl.imag))
                        pos += 2
            coeffs = Ac_pinv @ proj
            ac = np.zeros(nalm_c, dtype=np.complex128)
            if n_coarse > 0:
                np.add.at(ac, c_k_idx, coeffs[:n_coarse] * inv_nu_arr * ph_c_arr)
            pos = n_coarse
            for alpha, beta, need_rot in corner_angles:
                a_loc = np.zeros(nalm_c, dtype=np.complex128)
                for m, l_start, vl_s in z_modes_norm:
                    s0 = m_starts[m] + (l_start - m)
                    if m == 0:
                        a_loc[s0:s0 + len(vl_s)] += coeffs[pos] * vl_s
                        pos += 1
                    else:
                        a_loc[s0:s0 + len(vl_s)] += ((coeffs[pos] + 1j * coeffs[pos + 1]) * inv_sq2) * vl_s
                        pos += 2
                if need_rot:
                    a_loc = ducc0.sht.rotate_alm(np.ascontiguousarray(a_loc), l_c, 0.0, beta, alpha, nthreads=nt)
                ac += a_loc
            xc = np.zeros((nf, nalm_c), dtype=np.complex128)
            for f_i, col in enumerate(inv_S_li):
                if col is not None:
                    xc[f_i] = col * ac
            if not need_cut:
                return xc
            out = np.zeros_like(r_dat)
            out[:, keep_lc] = xc
            return out

        return apply_Bc, int(np.sum(keep))

    def _solve(self, R):
        """Symmetric multiplicative Schwarz sweep"""
        nt = max(1, int(self.noise.nthreads))

        def A0(X):
            SX = [self.S_d(x) for x in X]
            if nt > 1 and len(X) > 1:
                NSX = _get_ring_pool(nt).map(lambda x: self.noise.apply_Ninv(x, nthreads=1), SX)
            else:
                NSX = [self.noise.apply_Ninv(x, nthreads=nt) for x in SX]
            return np.stack([x + self.S_d(y) for x, y in zip(X, NSX)])

        steps = [lambda r, B=B, w=w: w * B.apply_batch(r) for B, w in zip(self.Bs, self.omegas)]
        if self._Bc is not None:
            steps.append(lambda r: np.stack([self._Bc(x) for x in r]))
        X = steps[0](R)
        for step in steps[1:] + steps[-2::-1]:
            X = X + step(R - A0(X))
        return X

    def factor_nbytes(self):
        return sum(B.factor_nbytes() for B in self.Bs) if self.active else 0


class _DisjointCapPrecond(_CurvedPrecond):
    """Dual Block-Jacobi CG-Woodbury preconditioner for curved-sky masks consisting of 2..6 disconnected
    approximately axisymmetric patches (e.g. separate survey caps), where each patch uses a rotated
    _RingBlockPrecond aligned to its binary-mask centroid."""

    is_disjoint = True

    def __init__(self, op, noise, C, fields, M_iso=None, comps=None, l_mb_max=None):
        C = self._setup(op, noise, C, fields, M_iso)
        self._setup_dat(C)
        ld = self.ld
        # per-field caps from the full noise, shared by every patch so all patches use the same l ranges
        self.l_mb_fields = _auto_l_mb_fields(noise, C, fields, ld, l_mb_max)
        self.l_mb = self.l_low = max(self.l_mb_fields.values())
        self.comps = _detect_disjoint_caps(noise) if comps is None else comps
        self.active = self.is_disjoint = bool(self.comps and self.l_mb >= 2 and _active_fields(C[:self.l_mb + 1], fields))
        if not self.active:
            return
        self.patches = []
        for cm, cent in self.comps:
            nP = _map_P(noise.ninv_P, lambda x: np.where(cm, x, 0.0)) if "E" in fields else None
            nm_c = CurvedPixelNoise(noise.geom, ld, ninv_T=np.where(cm, noise.ninv_T, 0.0) if "T" in fields else None,
                                    ninv_P=None if nP is None else _ninv_P_arg(nP),
                                    beam_T=noise.beam_T if "T" in fields else None,
                                    beam_P=noise.beam_P if "E" in fields else None,
                                    fields=fields, wpix=noise.wpix, nthreads=noise.nthreads, nside=noise.nside)
            # Align directly to the binary-mask centroid of this patch
            ax = -cent if cent[2] < 0 else cent
            beta, euler = _axis_angles(ax)
            nm_c._mask_axis_cache = (euler, ax) if beta >= np.radians(1.0) else None
            M_c = _RingBlockPrecond(self.op_d, nm_c, C[:ld + 1], fields, l_mb_max=dict(self.l_mb_fields), hole_correction=False)
            self.patches.append((cm, nm_c, M_c))

    def factor_nbytes(self):
        return sum(M_c.factor_nbytes() for _, _, M_c in self.patches) if self.active else 0

    def apply_dual_bj(self, r_pix, S_use, tol_in, maxiter_in=150, cong_fn=None):
        """Strictly SPD Dual Block-Jacobi CG-Woodbury preconditioner across disjoint patches."""
        out = [np.zeros_like(x) for x in r_pix]
        for cm, nm_c, M_c in self.patches:
            r_c = tuple(np.where(cm, x, 0.0) for x in r_pix)
            Kv = _woodbury_correction(self.op_d, nm_c, S_use, M_c if cong_fn is None else cong_fn(M_c), r_c, tol_in, maxiter_in)
            for x, r, k in zip(out, r_c, Kv):
                x += np.where(cm, r - k, 0.0)
        return tuple(out)

    def _solve(self, R):
        return sum(M_c._solve(R) for _, _, M_c in self.patches) * (1.0 / len(self.patches))


def _ninv_P_arg(nP):
    """The argument ninv_P of a noise model for the parsed maps nP = (qq, qu, uu)"""
    qq, qu, uu = nP
    return nP if qu is not None else qq if qq is uu else (qq, uu)


def _woodbury_correction(op_d, noise, S, M, r_pix, tol, maxiter):
    """K (1 + K^T K)^-1 K^T r for K = W P B S, W = N_pix^-1/2, with an inner PCG solution preconditioned by M:
    r less this is (1 + K K^T)^-1 r."""
    A = _whitened(noise, S)
    b = S(noise.adj_beam(noise.apply_ninv_sqrt_pix(r_pix)))
    v, _, res = _solve_harm_pcg_energy(op_d, A, M, b, tol=tol, maxiter=maxiter, both_norms=False)
    if not res[-1] <= tol:
        # Unconverged inner solve: r.M(r) = |r|^2 - b.v can lose positivity to cancellation at high
        # C/N; rescaling v by (b.v)/(v.G v), G = I + K^T K, gives r.M(r) >= r.(I + K K^T)^-1 r for any v
        vGv = _dot(op_d, v, A(v))
        v = v * (_dot(op_d, b, v) / vGv) if vGv > 0 else np.zeros_like(v)
    return noise.apply_ninv_sqrt_pix(noise.signal_to_data(S(v)))


class _CongruenceRingPrecond(_CurvedPrecond):
    """Per-ell congruence T M_unl T^T (T = S_len^{-1} S_unl) reusing an unlensed curved-sky ring preconditioner
    M_unl for the lensed-covariance A0_wh(Clen) (CG-Woodbury inner solve and wf_qe) without a second factorization.
    SPD; equal to A0_len^{-1} where the signal dominates, differing by ~C_unl/C_len where the noise dominates."""

    def __init__(self, M_unl, op_d, noise, C_unl_dat, C_len_dat, fields):
        self.M_unl, self.op_d, self.fields = M_unl, op_d, fields
        self.ld = self.lu = ld = int(op_d.lmax_dat)
        self.active = bool(M_unl.active)
        self.l_low = l_low = min(ld, int(M_unl.l_low))
        self.is_multi_axis = getattr(M_unl, "is_multi_axis", False)
        self.is_disjoint = getattr(M_unl, "is_disjoint", False)
        self.S = S_l = PerMode(op_d, C_len_dat[:ld + 1], "dat", fields).sqrt()
        self.M_iso_d = S_l.one_plus_inv(PerMode(op_d, noise.mean_Ninv_spec("full"), "dat", fields))
        if not self.active:
            return
        op_low = op_d if l_low == ld else _CurvedDatOp(op_d, l_low)
        S_u = PerMode(op_low, C_unl_dat[:l_low + 1], "dat", fields).sqrt()
        S_l_low = S_l if l_low == ld else PerMode(op_low, C_len_dat[:l_low + 1], "dat", fields).sqrt()
        nf = S_u.nf
        # D = S_u S_l^{-1}, and since S_u, S_l are symmetric, T = S_l^{-1} S_u = D^T
        D = np.tile(np.eye(nf), (l_low + 1, 1, 1))
        for l, (Su, Sl) in enumerate(zip(S_u.table, S_l_low.table)):
            act = np.flatnonzero((np.diag(Su) > 0) & (np.diag(Sl) > 0))
            if len(act):
                # With perfect correlation the pseudo-inverse would annihilate a combination of active
                # fields. Keep the original SPD preconditioner at that multipole.
                ix = np.ix_(act, act)
                U, L = Su[ix], Sl[ix]
                ev = np.linalg.eigvalsh([U, L])
                if np.all(ev[:, 0] > 1e-12 * ev[:, -1]):
                    D[l][ix] = np.linalg.solve(L, U).T
        li = _alm_l(l_low)
        # B modes with lensed but no unlensed power: the isotropic preconditioner, with B zero in D so that M_unl cannot mix it
        # into T and E
        self._m_iso_B = None
        if "E" in fields and not np.any(C_unl_dat[:l_low + 1, 2, 2] > 0) and np.any(C_len_dat[:l_low + 1, 2, 2] > 0):
            D[:, -1, -1] = 0.0
            self._m_iso_B = self.M_iso_d.table[:l_low + 1, -1, -1][li]
        self._D, self._T = S_u._new(D), S_u._new(np.swapaxes(D, 1, 2))
        self._nthreads = max(1, int(noise.nthreads))
        self._clib = getattr(M_unl, "_clib", None)
        self._te = None                                # with T and E alone coupled: a parallel kernel for them
        if fields == "TEB" and self._clib is not None and not (np.any(D[:, :2, 2]) or np.any(D[:, 2, :2])):
            self._te = [np.ascontiguousarray(D[:, i, j][li]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2))]

    def _congruence(self, X, transpose):
        """D X for X (K, nf, nalm), or D^T X"""
        if self._te is None:
            return np.stack([(self._T if transpose else self._D)(x) for x in X])
        out = np.empty_like(X)
        out[:, 0], out[:, 1] = _apply_2x2(self._clib, self._te[:4], X[:, 0], X[:, 1], self._nthreads, transpose=transpose)
        out[:, 2] = self._te[4] * X[:, 2]
        return out

    def _solve(self, R):
        out = self._congruence(self.M_unl._solve(self._congruence(R, False)), True)
        if self._m_iso_B is not None:
            out[:, -1] = self._m_iso_B * R[:, -1]
        return out

    def apply_batch(self, R):
        """R to lmax_dat or higher (e.g. MAPLensing.wf_qe with lmax_unl > lmax_dat, where C_len = 0 above lmax_dat)"""
        return _on_low_l(R, self.ld, _lmax(R.shape[-1]), self.apply_dat_batch, np.copy)

    def factor_nbytes(self):
        return self.M_unl.factor_nbytes() if hasattr(self.M_unl, "factor_nbytes") else 0


def _make_curved_ring_precond(op, noise, C, fields, M_iso=None, l_mb_max=None, kind="auto"):
    """Select the curved-sky preconditioner for `noise`:
    - _DisjointCapPrecond for 2..6 disconnected axisymmetric survey caps;
    - _MultiAxisRingPrecond for non-axisymmetric intersections (e.g. Galactic cut + declination band);
    - TilePrecond (curvedtiles.py) for masks that differ from these shapes, or with kind="tiles" (never with kind="ring");
    - _RingBlockPrecond for axisymmetric masks (including tilted cuts and point-source holes)."""
    if getattr(noise, "is_uniform", False):
        return _RingBlockPrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
    tiles = kind != "ring" and TilePrecond.supported(noise, C, fields, l_mb_max)
    if kind == "tiles":
        if not tiles:
            raise ValueError("prec='tiles' cannot be used: " + TilePrecond.REQUIRES)
        return TilePrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
    caps = _auto_l_mb_fields(noise, C, fields, noise.lmax_dat, l_mb_max)
    comps = _detect_disjoint_caps(noise)
    # signal to noise at the highest multipoles of the blocks: the tiles are slow where it is high
    Ninv = noise.mean_Ninv_spec("obs")
    snr = max(float(C[caps[f], i, i] * Ninv[caps[f], i, i]) for i, f in enumerate("TEB"))
    axis = _find_mask_axis(noise)
    ax1 = (0.0, 0.0, 1.0) if axis is None else axis[1]

    def no_tiles():
        warnings.warn("the mask has an irregular shape, for which the ring-block preconditioner converges slowly, "
                      "and the tile preconditioner cannot be used: " + TilePrecond.REQUIRES, RuntimeWarning, stacklevel=3)
    if comps is None and kind != "ring" and (snr > 1000 or not tiles):
        # round patches about nearly the same axis, but not to pi / l: ring blocks for each, unless they cover most of the
        # sky (the two sides of a slightly tilted cut: these are coupled more, and the tiles are faster).  At lower S/N the
        # tiles are nearly as fast and need a third of the memory
        if _ring_blocks_fail(noise, caps, [ax1]):
            near = _detect_disjoint_caps(noise, coaxial=True)
            if (near is not None and sum(np.sum(noise.wpix[cm]) for cm, _ in near) < 2 * np.pi
                    and not _ring_blocks_fail(noise, caps, comps=near)):
                comps = near
    if comps is not None:
        if kind != "ring" and _ring_blocks_fail(noise, caps, comps=comps):
            if tiles:
                return TilePrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
            no_tiles()
        return _DisjointCapPrecond(op, noise, C, fields, M_iso, comps=comps, l_mb_max=l_mb_max)
    axes = _detect_mask_axes(noise)
    if kind != "ring":
        two = len(axes) >= 2
        deep = snr > 3000                                   # (where the sweep over two axes is not slow, as the tiles are)
        # that sweep is slow for T with sharp edges, and needs much memory (7 GB for EB at lmax = 1000)
        if tiles and two and not deep and (max(caps.values()) >= 1000 or ("T" in fields and _is_mask_sharp(noise))):
            return TilePrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
        if _ring_blocks_fail(noise, caps, axes[:2] if two else [ax1],
                             limit=2.0 if (two or axis is not None) and (deep or "T" not in fields) else 1.0):
            if tiles:
                return TilePrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
            no_tiles()
    if len(axes) >= 2:
        return _MultiAxisRingPrecond(op, noise, C, fields, M_iso, axes=axes, l_mb_max=l_mb_max)
    return _RingBlockPrecond(op, noise, C, fields, M_iso, l_mb_max=l_mb_max)
