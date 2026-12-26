"""Preconditioner of the data-space Wiener filter for a small patch around the pole: the same system on a plane."""
import copy

import ducc0
import numpy as np

from ..maps import CapTransform, cap_mmax, packed_index
from .noise import _map_P
from .operators import rdot


def _odd_size(n):
    n = int(n) | 1
    while ducc0.fft.good_size(n) != n:
        n += 2
    return n


class CapFlatPrecond:
    """(1 + W K W)^-1 for pixel maps near the pole, with W^2 = N^-1 and K = B D C D^T B^T the covariance of the lensed CMB at one
    phi on the plane of the stereographic projection, which keeps angles: Q and U only need a rotation.  Non-uniform FFTs give the
    modes of the pixels where they are, so that the mask, the depth and the layout of the pixels can be anything, and the
    lensed field at the deflected points of a grid.  The inverse is by conjugate gradients, preconditioned with the inverse for the largest
    weight everywhere (a function of l), which leaves the unobserved area for the iterations: these are 2D FFTs.

    noise: a pixel noise model; C, Clen: unlensed and lensed covariance matrices (l, 3, 3); st: the state of the CapLensingOp, or None
    for the covariance Clen without lensing (C is then not used)."""

    pad = np.radians(5.0)                                     # of the periodic box, at least (and at least 35 / lmax)
    weight = 1.3                                              # factor of the largest weight, which keeps the preconditioner positive
    tol, tol_T = 5e-2, 0.2                                    # without and with the temperature, which takes many more iterations
    tol_many, many = 0.3, 50                                  # the tolerance after this many iterations: the time of one of the filter
    epsilon = 1e-3                                            # of the non-uniform FFTs
    maxiter = 1000                                            # (polarization takes 10-200, the temperature 500-1000 at high S/N)
    snr_min = 0.3                                             # the modes above the last one with this S/N (in power) are left out
    is_disjoint = True                                        # (WienerFilter then calls apply_dual_bj)

    def __init__(self, noise, C, Clen, fields, st=None):
        self.noise, self.fields = noise, fields
        self._nthreads = noise.nthreads
        noise._ensure_sqrt_cache()
        th, ph = noise.angles()
        self.mmax = cap_mmax(noise.lmax_dat, np.sin(min(th.max(), np.pi / 2)))      # largest order that reaches the pixels
        self.use = use = np.flatnonzero(noise.observed())
        th, ph = th[use], ph[use]
        self.scale = np.sqrt(np.mean(np.cos(th / 2) ** 4))
        r = 2 * self.scale * np.tan(th / 2)
        x = np.stack([r * np.cos(ph), r * np.sin(ph)], 1)
        self.rot = np.exp(2j * ph).astype(np.complex64)       # Q + i U to the axes of the plane
        if noise.spin_phase is not None:
            self.rot *= noise.spin_phase[use].astype(np.complex64)
        self._rot_conj = np.conj(self.rot)
        snr = signal_to_noise(noise, Clen, fields)
        self.lmax = lm = max(int(np.flatnonzero(snr > self.snr_min).max(initial=2)), 2)
        self.lens = st is not None
        lu = min(int(1.1 * lm) + 1, len(C) - 1) if self.lens else lm      # (unlensed modes)
        # cap padding so noisy patches with very small lm do not blow up the periodic box past the hemisphere
        self._pad = pad = max(self.pad, min(35 / lm, np.radians(20.0)))
        self._lo = lo = x.min(0) - pad / 2
        self._rel = x - lo
        self.box = np.ptp(x, axis=0).max() + pad
        self.WT = np.sqrt(noise.ninv_T[use]).astype(np.float32) if "T" in fields else None
        self.WP = None if "E" not in fields else _map_P(noise._w_sqrt_P, lambda a: a[use].astype(np.float32))
        self._init_grid(C, Clen, lu)
        if self.lens:
            self._init_deflection(st)
        self.inner = 0                                        # number of iterations of the last solution

    def _init_grid(self, C, Clen, lu):
        noise, fields, lm, box = self.noise, self.fields, self.lmax, self.box
        w = {"T": noise._wmax_T, "E": noise._wmax_P, "B": noise._wmax_P}
        beam = {"T": noise.beam_T, "E": noise.beam_P, "B": noise.beam_P}
        self.n = n = _odd_size(2 * np.ceil((lu + 1) * box / (2 * np.pi)) + 3)
        self._set_threads(self._nthreads)
        self.pix = self._plans(self._rel)
        k = (np.arange(n) - n // 2) * 2 * np.pi / box
        kx, ky = np.meshgrid(k, k, indexing="ij")
        kk = np.hypot(kx, ky)
        self.e2 = np.where(kk > 0, ((kx + 1j * ky) / np.where(kk > 0, kk, 1)) ** 2, 1).astype(np.complex64)
        self._e2_conj = np.conj(self.e2)
        # tables of functions of l at l + 1/2 = k, with averages over the cells of the modes near k = 0
        q, nc = 12, min(n // 2, 8)
        cell = slice(n // 2 - nc, n // 2 + nc + 1)
        u = ((np.arange(q * (2 * nc + 1)) + 0.5) / q - nc - 0.5) * 2 * np.pi / box
        near = np.hypot(u[:, None], u) - 0.5

        def tab(c):
            l = np.arange(len(c))
            o = np.interp(kk - 0.5, l, c, right=0)
            o[cell, cell] = np.interp(near, l, c, right=0).reshape(2 * nc + 1, q, 2 * nc + 1, q).mean((1, 3))
            return o
        # the cut at lmax: the fraction of the cell of each mode inside (a sharp one correlates the periodic images more)
        edge = np.sqrt(np.clip((lm + 1 - kk) * box / (2 * np.pi) + 0.5, 0, 1))
        ext = np.minimum(np.arange(lm + int(2 * np.pi / box) + 3), lm)                # (beyond lmax: the values there)
        beam = {f: tab(beam[f][ext]) * edge for f in fields}

        def cov(C):
            o = {"TT": tab(C[:, 0, 0])} if "T" in fields else {}
            if "E" in fields:
                o.update(EE=tab(C[:, 1, 1]), BB=tab(C[:, 2, 2]))
                if "T" in fields:
                    o["TE"] = tab(C[:, 0, 1])
                    o["TE"][n // 2, n // 2] = 0
                # constant Q and U over the box: E and B alike
                o["EE"][n // 2, n // 2] = o["BB"][n // 2, n // 2] = 0.5 * (o["EE"] + o["BB"])[n // 2, n // 2]
            return o
        s = {p: a * beam[p[0]] * beam[p[1]] for p, a in cov(Clen[ext]).items()}
        w = {f: self.weight * a for f, a in w.items()}
        z = {}                                                # (s^-1 + w)^-1
        if "BB" in s:
            z["BB"] = s["BB"] / (1 + w["B"] * s["BB"])
        if "TE" in s:
            det = (1 + w["T"] * s["TT"]) * (1 + w["E"] * s["EE"]) - w["T"] * w["E"] * s["TE"] ** 2
            x2 = s["TT"] * s["EE"] - s["TE"] ** 2
            z.update(TT=(s["TT"] + w["E"] * x2) / det, EE=(s["EE"] + w["T"] * x2) / det, TE=s["TE"] / det)
        else:
            for a in "TE":
                if a in fields:
                    z[a + a] = s[a + a] / (1 + w[a] * s[a + a])
        self.Z = self._table(z)
        self.K = self._table(cov(C[:lu + 1]) if self.lens else s)
        if self.lens:
            self.beam = [(beam[f] / n ** 2).astype(np.float32) if f in fields else None for f in "TE"]
            g = np.arange(n) * box / n
            X = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
            t = np.clip(np.minimum(X, box - box / n - X).min(1) / (self._pad / 2), 0, 1)
            self._def_X = X
            self._def_taper = (t * t * (3 - 2 * t))[:, None]
            u, v = (X + self._lo).T
            th, ph = 2 * np.arctan(np.hypot(u, v) / (2 * self.scale)), np.arctan2(v, u)
            self._def_geom = np.stack([th, ph % (2 * np.pi)], 1), np.cos(ph), np.sin(ph), (self.scale / np.cos(th / 2) ** 2)[:, None]
            self._def_cap = {}                                # transform for the deflections, shared by the copies of with_lensing

    def _init_deflection(self, st):
        self.deflected = self._plans(self._def_X + self._deflection(st) * self._def_taper)

    def with_lensing(self, C, Clen, st):
        """Return a lensed CapFlatPrecond sharing this phi = 0 preconditioner's static pixel plans and tables."""
        lu = min(int(1.1 * self.lmax) + 1, len(C) - 1)
        kept = self.__dict__.get("_lens_static")              # (C, Clen, copy for them): filters of other spectra may share this object
        if kept is not None and np.array_equal(kept[0], C) and np.array_equal(kept[1], Clen):
            tpl = kept[2]
        else:
            tpl = copy.copy(self)
            tpl.__dict__.pop("_lens_static", None)
            tpl.lens = True
            tpl._init_grid(C, Clen, lu)
            self._lens_static = np.array(C), np.array(Clen), tpl
        out = copy.copy(tpl)
        out._init_deflection(st)
        out.inner = 0
        return out

    def clone_for_worker(self, nthreads=1):
        """Thread-safe shallow clone for parallel phi = 0 solves, with its own NUFFT plans."""
        out = copy.copy(self)
        out.__dict__.pop("_lens_static", None)
        out._set_threads(int(nthreads))
        out.pix = out._plans(out._rel)
        out.inner = 0
        return out

    def _set_threads(self, nthreads):
        self._nthreads = nthreads
        self._grid_nt = nthreads if max(len(self.use), self.n ** 2) > 1e5 else 1       # (small transforms are slower with more threads)

    def _plans(self, x):
        """Non-uniform FFTs from the modes to the points x and back"""
        coord = np.ascontiguousarray(np.mod(x, self.box), np.float32)
        return [ducc0.nufft.plan(nu2u=a, coord=coord, grid_shape=(self.n, self.n), epsilon=self.epsilon, nthreads=self._grid_nt,
                                 periodicity=self.box, fft_order=False) for a in (False, True)]

    def _deflection(self, st):
        """Deflections on the plane at the points of the deflection grid"""
        lphi = st["lphi"]
        if st.get("is_zero", False) or lphi == 0:
            return np.zeros_like(self._def_X)
        loc, c, s, fac = self._def_geom
        l = np.arange(lphi + 1.0)
        a = [np.sqrt(l * (l + 1))[packed_index(lphi)[0]] * p for p in (st["_plm"], st["_olm"]) if p is not None]
        alm = np.stack(a)
        mode = "STANDARD" if len(a) == 2 else "GRAD_ONLY"
        top = min(max(float(loc[:, 0].max()), 1e-3), np.pi)
        if top + np.sqrt(2 * (-np.log(1e-3)) * top / max(lphi, 1)) < np.pi:
            kept = self._def_cap.get(lphi)
            if kept is None:
                self._def_cap.clear()                         # (only the last lphi)
                kept = self._def_cap[lphi] = CapTransform(lphi, loc, 1e-3, nthreads=self._nthreads)
            d = kept.synthesis(alm, 1, mode, nthreads=self._nthreads)
        else:
            d = ducc0.sht.synthesis_general(alm=alm, spin=1, lmax=lphi, loc=np.ascontiguousarray(loc, float),
                                            epsilon=1e-3, nthreads=self._nthreads, mode=mode)
        return np.stack([c * d[0] - s * d[1], s * d[0] + c * d[1]], 1) * fac

    def _table(self, c):
        o = {k: c[k] for k in ("TT", "TE") if k in c}
        if "EE" in c:                                         # acting on E + i B and E - i B
            o["p"], o["m"] = (c["EE"] + c["BB"]) / 2, (c["EE"] - c["BB"]) / 2
        return {k: (a / self.box ** 2).astype(np.float32) for k, a in o.items()}

    def _fft(self, a):
        """Values at the n x n points -> modes"""
        return np.fft.fftshift(ducc0.fft.c2c(a.reshape(self.n, self.n), forward=True, nthreads=self._grid_nt))

    def _ifft(self, a):
        return ducc0.fft.c2c(np.fft.ifftshift(a), forward=False, nthreads=self._grid_nt).ravel()

    def _covariance(self, t, p, C, lens):
        """The covariance of the spectra C, between the lensed fields with lens=True, times t and p (Q + i U) at the pixels"""
        def modes(a, i):
            a = self.pix[1].nu2u(points=a.astype(np.complex64, copy=False), forward=True)
            return self.deflected[1].nu2u(points=self._ifft(a * self.beam[i]), forward=True) if lens else a

        def points(a, i):
            if lens:
                a = self._fft(self.deflected[0].u2nu(grid=a, forward=False)) * self.beam[i]
            return self.pix[0].u2nu(grid=a, forward=False)
        a = b = None
        if t is not None:
            t = modes(t, 0)
            a = C["TT"] * t
        if p is not None:
            p = modes(p, 1) * self._e2_conj                   # E + i B
            r = np.conj(p[::-1, ::-1])                        # E - i B
            b = C["p"] * p + C["m"] * r
            if t is not None:
                a += C["TE"] * 0.5 * (p + r)
                b += C["TE"] * t
            b *= self.e2
        return None if a is None else points(a, 0).real, None if b is None else points(b, 1)

    def _weigh(self, t, p):
        """W times t and p"""
        if t is not None:
            t = self.WT * t
        if p is not None:
            q, x, u = self.WP
            if x is None:
                p = q * p if u is q else q * p.real + 1j * (u * p.imag)
            else:
                p = (q * p.real + x * p.imag) + 1j * (x * p.real + u * p.imag)
        return t, p

    def _wkw(self, x, C, lens):
        t, p = self._weigh(*x)
        t, p = self._covariance(t, None if p is None else p * self.rot, C, lens)
        return self._weigh(t, None if p is None else p * self._rot_conj)

    def _A(self, x):
        return [None if a is None else a + b for a, b in zip(x, self._wkw(x, self.K, self.lens))]

    def _M(self, x):
        return [None if a is None else a - b for a, b in zip(x, self._wkw(x, self.Z, False))]

    @staticmethod
    def _dot(x, y):
        return sum(rdot(a, b) for a, b in zip(x, y) if a is not None)

    def apply_dual_bj(self, r_pix):
        """(1 + W K W)^-1 r: tuple of maps"""
        use = self.use
        r_t = r_pix[0][use] if "T" in self.fields else None
        r_q = r_pix[-2][use] if "E" in self.fields else None
        r_u = r_pix[-1][use] if "E" in self.fields else None
        # normalize to unit amplitude before casting to float32 so tiny or huge residuals do not underflow/overflow
        scale = max((float(np.max(np.abs(a))) for a in (r_t, r_q, r_u) if a is not None and a.size), default=0.0)
        self.inner = 0
        if not scale > 0.0:
            return tuple(np.array(a, float) for a in r_pix)
        inv = 1.0 / scale
        r = [None if r_t is None else (r_t * inv).astype(np.float32),
             None if r_q is None else ((r_q * inv) + 1j * (r_u * inv)).astype(np.complex64)]
        x = [None if a is None else np.zeros_like(a) for a in r]
        p = z = self._M(r)
        rz0 = rz = self._dot(r, z)
        tol = self.tol_T if "T" in self.fields else self.tol
        if rz0 > 0:
            while rz > (tol if self.inner < self.many else max(tol, self.tol_many)) ** 2 * rz0 and self.inner < self.maxiter:
                Ap = self._A(p)
                pAp = self._dot(p, Ap)
                if not pAp > 0:
                    break
                a = np.float32(rz / pAp)
                x = [None if u is None else u + a * v for u, v in zip(x, p)]
                r = [None if u is None else u - a * v for u, v in zip(r, Ap)]
                z = self._M(r)
                new = self._dot(r, z)
                if not new > 0:
                    self.inner += 1
                    break
                p = [None if u is None else u + np.float32(new / rz) * v for u, v in zip(z, p)]
                rz = new
                self.inner += 1
        elif rz0 < 0:
            x = r
        out = [np.array(a, float) for a in r_pix]             # (unobserved pixels: unchanged)
        if "T" in self.fields:
            out[0][use] = x[0].astype(float) * scale
        if "E" in self.fields:
            out[-2][use], out[-1][use] = x[1].real.astype(float) * scale, x[1].imag.astype(float) * scale
        return tuple(out)


def signal_to_noise(noise, Clen, fields):
    """Largest S/N (in power) over the fields of each l, for the deepest pixels"""
    n = noise.lmax_dat + 1
    N = noise.max_Ninv_spec()
    return np.max([Clen[:n, i, i] * N[:n, i, i] for i in map("TEB".index, fields)], 0)


def suits_plane(noise, Clen, fields):
    """Whether the patch is small enough: the change of scale over it must move the modes at lmax by less than their width, unless
    their S/N is low.  (Otherwise the cut at lmax in l is not one on the plane, and the preconditioner is wrong by the S/N for the modes
    next to it.)"""
    R = float(noise.angles()[0][noise.observed()].max())
    shift = 0.5 * noise.lmax_dat * np.tan(R / 2) ** 2
    return R < np.radians(25) and (signal_to_noise(noise, Clen, fields)[-1] < 3 or shift * R / np.pi < 0.15)
