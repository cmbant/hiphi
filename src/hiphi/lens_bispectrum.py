"""Bispectrum of the CMB lensing convergence from non-linear structure and post-Born lensing, for the N^(3/2) biases
(Reconstruction.N32, N32_cross): Limber approximation, as in Pratten & Lewis (arXiv:1605.05662) and Fabbian, Lewis & Beck
(arXiv:1906.08760)."""
import copy

import numpy as np

# coefficients a1..a9 of the fitted second-order kernels
FITS = {"GM": (0.484, 3.740, -0.849, 0.392, 1.013, -0.575, 0.128, -0.722, -0.926),   # Gil-Marin et al. (arXiv:1111.4477)
        "SC": (0.25, 3.5, 2.0, 1.0, 2.0, -0.2, 1.0, 0.0, 0.0)}                       # Scoccimarro & Couchman (astro-ph/0009427)

ROTATIONS = "curl", "magnification"                                                     # definitions of the field rotation


def _spline_table(lnk, y):
    """Uniform-grid 1D cubic spline coefficients (c0, c1, c2, c3) of shape (nchi, nk - 1) scaled to t in [0, 1],
    plus the boundary value and decaying slope (<= -1) at lnk[-1] for smooth power-law continuation above kmax."""
    from scipy.interpolate import CubicSpline
    dlnk = lnk[1] - lnk[0]
    cs = CubicSpline(lnk, y, axis=1)
    slope = np.minimum((y[:, -1] - y[:, -2]) / dlnk, -1.0)
    return (np.ascontiguousarray(cs.c[0].T * dlnk ** 3), np.ascontiguousarray(cs.c[1].T * dlnk ** 2),
            np.ascontiguousarray(cs.c[2].T * dlnk), np.ascontiguousarray(cs.c[3].T),
            np.ascontiguousarray(y[:, -1]), np.ascontiguousarray(slope))


class LensBispectrum:
    """B(L1, L2, L3): the bispectrum of the convergence for arrays of triangle sides,

        LSS:       int dchi W^3 / r^4 [2 F2(k1, k2) P(k1) P(k2) + 2 perms],  k = (L + 1/2) / r,
        post-Born: the second-order convergence on each side, sum over the sides L3 of
                   -2 L1.L2 / (L1 L2)^2 [(L1.L3) M(L1, L2) + (L2.L3) M(L2, L1)], with L3 = L1 + L2,
                   M(L, L') = int dchi W^2 / r^2 P(L / r) C^kk_L'(chi, chi*).  The products of vectors are functions of the
                   squares of the three sides, with L(L + 1) in place of L^2: this is their value on the full sky.

    P is the matter power spectrum of CAMB, r the comoving angular-diameter distance (chi in a flat universe) and F2 the second-order
    kernel.  fit selects the model:
        "GM"      kernel with the coefficients fitted to simulations by Gil-Marin et al. (2012), and the non-linear spectrum (default)
        "SC"      the same with the coefficients of Scoccimarro & Couchman (2001)
        "tree"    the kernel of perturbation theory with the non-linear spectrum, the "tree-level" result of the two papers above
        "linear"  strict tree level: the same kernel with the linear spectrum, which is then also used in the post-Born part
    B(L1, L2, L3) is the sum of parts, ("lss", "postborn") or one of them; the two have opposite signs for most shapes.
    B.lss(L1, L2, L3, fit=None), B.postborn(...) and B.terms(...) give the terms separately, for any fit, from the
    same instance; B.select(parts, fit) is a copy with another choice that shares the tables, to pass to N32 or N32_cross.
    B.curl(L1, L2, L3) is the post-Born bispectrum of the field rotation (L1) and two convergences.
    pars: camb.CAMBparams (default the fiducial model of spectra.camb_spectra, with changes in kw).
    kmax: of the calculated matter power, in 1/Mpc (above it a power law).  The result is zero if one of the sides is; the triangle
    inequality is not checked.
    Reconstruction.N32 and FlatKernels.terms and rings interpolate it from a table, which is made at the first call and
    kept (flatsky.n32.tabulated); for many triangles elsewhere use a TabulatedBispectrum."""

    def __init__(self, pars=None, parts=("lss", "postborn"), fit="GM", nchi=200, kmax=40.0, **kw):
        from scipy.interpolate import RectBivariateSpline
        from scipy.ndimage import gaussian_filter1d

        from . import spectra
        self.parts, self.fit = self._check(parts, fit)
        self._tables = {}                                       # of flatsky.n32.tabulated, shared by the copies of select
        if int(nchi) < 1 or not np.isfinite(kmax) or kmax <= 1e-3:
            raise ValueError(f"need nchi >= 1 and kmax > 1e-3, not nchi = {nchi}, kmax = {kmax}")
        nchi, kmax = int(nchi), float(kmax)
        if pars is not None and kw:
            raise ValueError("pass either pars or CAMB parameters, not both")
        camb = spectra._import_camb()
        pars = (camb.set_params(**{**spectra._FIDUCIAL, **kw}) if pars is None else pars.copy())
        # CMB Cls and lensing are not needed here; computing matter power alone avoids a full lmax Cl run
        pars.WantCls = False
        pars.DoLensing = False
        zstar = camb.get_background(pars).get_derived_params()["zstar"]
        zs = np.r_[np.linspace(0, 4, 60, endpoint=False), np.geomspace(4, zstar, 50)]
        pars.set_matter_power(redshifts=zs[::-1], kmax=kmax, nonlinear=True)
        pars.NonLinear = camb.model.NonLinear_both
        res = camb.get_results(pars)
        h = pars.H0 / 100
        k, _, p_nl = res.get_matter_power_spectrum(minkh=1e-4 / h, maxkh=kmax / h, npoints=500,
                                                   var1="delta_tot", var2="delta_tot")
        k = k * h
        p_nl = p_nl / h ** 3
        p_lin = res.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False,
                                                  var1="delta_tot", var2="delta_tot").P(zs, k)
        self._k, self._lnk = k, np.log(k)
        self._lnk0 = float(self._lnk[0])
        self._lnk1 = float(self._lnk[-1])
        self._inv_dlnk = float(1.0 / (self._lnk[1] - self._lnk[0]))
        self._nk = len(self._lnk)
        # midpoints in the comoving distance to last scattering
        zg = np.r_[0, np.geomspace(1e-3, zstar, 800)]
        chig = res.comoving_radial_distance(zg)
        self.chistar = float(chig[-1])
        self.dchi = self.chistar / nchi
        self.chi = chi = (np.arange(nchi) + 0.5) * self.dchi
        self.z = z = np.interp(chi, chig, zg)
        K = -pars.omk * (pars.H0 / 299792.458) ** 2                                   # curvature

        def fK(x):
            """Comoving angular-diameter distance for the comoving distance x"""
            if K == 0:
                return x
            y = np.sqrt(abs(K))
            return (np.sin(y * x) if K > 0 else np.sinh(y * x)) / y
        self.r = r = fK(chi)
        self._kern = kern = 1.5 * pars.omegam * (pars.H0 / 299792.458) ** 2 * (1 + z) * r     # W(chi, chi_s) = kern r(chi_s - chi) / r(chi_s)
        self.W = kern * fK(self.chistar - chi) / fK(self.chistar)
        self._Ws = kern[None] * fK(np.clip(chi[:, None] - chi[None], 0, None)) / r[:, None]      # [source, lens]
        self._Pnl, self._Plin = (RectBivariateSpline(zs, self._lnk, np.log(p)) for p in (p_nl, p_lin))
        # Pre-evaluate exact 1D cubic spline tables along uniform ln(k) at the fixed chi slices
        self._tab_nl = _spline_table(self._lnk, self._Pnl(z, self._lnk))
        self._tab_lin = _spline_table(self._lnk, self._Plin(z, self._lnk))
        self._jchi = np.arange(nchi)[None, :]
        # for the fitted kernels: smoothed slope of the linear spectrum, non-linear scale k^3 P_lin / 2 pi^2 = 1 and sigma_8(z)
        self._neff = gaussian_filter1d(np.gradient(np.log(p_lin[0]), self._lnk), 0.35 / (self._lnk[1] - self._lnk[0]), mode="nearest")
        D = np.log(p_lin * k ** 3 / (2 * np.pi ** 2))
        dmax = np.array([d.max() for d in D])
        # Track the linear high-z slices where k^3 P_lin / 2 pi^2 < 1 everywhere below kmax: the GM fit has negative
        # exponents in q = k / k_NL at steep n_eff, so sending k_NL -> inf diverges instead of reaching tree level (1, 1, 1).
        self._lin_z = np.interp(z, zs, dmax) <= 0.0
        kNL_z = np.array([np.exp(np.interp(0.0, d, self._lnk)) if d.max() > 0 else kmax for d in D])
        self._kNL = np.interp(z, zs, kNL_z)
        self._sig8 = np.interp(z, zs, res.get_sigma8()[::-1])

    @staticmethod
    def _check(parts, fit):
        parts = (parts,) if isinstance(parts, str) else tuple(parts)
        if not parts or set(parts) - {"lss", "postborn"} or len(set(parts)) < len(parts):
            raise ValueError(f"parts must be 'lss', 'postborn' or both, not {parts}")
        if fit not in ("tree", "linear") and fit not in FITS:
            raise ValueError(f"fit must be 'GM', 'SC', 'tree' or 'linear', not {fit!r}")
        return parts, fit

    def select(self, parts=None, fit=None):
        """A copy with other parts or another fit, sharing the tables."""
        new = copy.copy(self)
        new.parts, new.fit = self._check(self.parts if parts is None else parts, self.fit if fit is None else fit)
        return new

    def _power(self, k, fit):
        """P(k, z) in Mpc^3 on the fixed chi slices (shape (N, nchi)), with smooth power-law continuation above kmax."""
        c0, c1, c2, c3, val_hi, slope_hi = self._tab_lin if fit == "linear" else self._tab_nl
        lk = np.log(np.maximum(k, 1e-300))
        u = (np.clip(lk, self._lnk0, self._lnk1) - self._lnk0) * self._inv_dlnk
        i = np.minimum(u.astype(np.int64), self._nk - 2)
        t = u - i
        j = self._jchi
        val = ((c0[j, i] * t + c1[j, i]) * t + c2[j, i]) * t + c3[j, i]
        over = lk > self._lnk1
        if np.any(over):
            val = np.where(over, val_hi[None, :] + slope_hi[None, :] * (lk - self._lnk1), val)
        return np.exp(val)

    def _abc(self, k, fit):
        """Factors of the three terms of the fitted kernel (1 in the high-z linear regime where k_NL > kmax)."""
        a1, a2, a3, a4, a5, a6, a7, a8, a9 = FITS[fit]
        lk = np.log(np.clip(k, self._k[0], self._k[-1]))
        u = (lk - self._lnk0) * self._inv_dlnk
        i = np.minimum(u.astype(np.int64), self._nk - 2)
        f = u - i
        n = self._neff[i] * (1.0 - f) + self._neff[i + 1] * f
        q = k / self._kNL
        twon = 2.0 ** n
        Q3 = (4.0 - twon) / (1.0 + 2.0 * twon)
        qa1 = (q * a1) ** (n + a2)
        q7 = q * a7
        qa7_n = q7 ** (n + 3.0 + a8)
        qa7_d = qa7_n * np.sqrt(q7)
        q5 = q * a5
        qa5_n = q5 ** (n + 3.0 + a9)
        qa5_d = qa5_n * np.sqrt(q5)
        a = (1.0 + self._sig8 ** a6 * np.sqrt(0.7 * Q3) * qa1) / (1.0 + qa1)
        b = (1.0 + 0.2 * a3 * (n + 3.0) * qa7_n) / (1.0 + qa7_d)
        c = (1.0 + 4.5 * a4 / (1.5 + (n + 3.0) ** 4) * qa5_n) / (1.0 + qa5_d)
        if np.any(self._lin_z):
            lin = self._lin_z[None, :]
            a, b, c = np.where(lin, 1.0, a), np.where(lin, 1.0, b), np.where(lin, 1.0, c)
        return a, b, c

    def _leg_data(self, L, fit, need_abc, need_C):
        """Compute (P, abc, C) for one 1D array L of multipoles, deduplicating repeated L values."""
        n = len(L)
        if n > 64:
            uL, inv = np.unique(L, return_inverse=True)
            if len(uL) * 2 < n:
                Pu, fu, Cu = self._leg_data(uL, fit, need_abc, need_C)
                return Pu[inv], (tuple(x[inv] for x in fu) if fu is not None else None), (Cu[inv] if Cu is not None else None)
        k = (L[:, None] + 0.5) / self.r
        P = self._power(k, fit)
        f = self._abc(k, fit) if need_abc else None
        C = (P * (self.W / self.r ** 2 * self.dchi)) @ self._Ws.T if need_C else None
        return P, f, C

    def _eval_chunk(self, Ls, parts, fit):
        """Evaluate requested parts ('lss', 'postborn', or one of ROTATIONS) on one chunk of 1D arrays Ls, sharing P across parts."""
        need_lss = "lss" in parts
        need_pb = "postborn" in parts
        rotation = parts[0] if parts[0] in ROTATIONS else None
        need_abc = need_lss and fit not in ("tree", "linear")
        legs = [self._leg_data(L, fit, need_abc, need_pb or rotation is not None) if i or not rotation else (None,) * 3
                for i, L in enumerate(Ls)]                                                          # (not needed for the rotation)
        P = [x[0] for x in legs]
        qs = [L + 0.5 for L in Ls]
        res = {}
        if need_lss:
            f = [x[1] for x in legs]
            w = self.W ** 3 / self.r ** 4 * self.dchi
            out = []
            for i, j, m in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                mu = np.clip((qs[i] ** 2 - qs[j] ** 2 - qs[m] ** 2) / (2.0 * qs[j] * qs[m]), -1.0, 1.0)
                ratio = qs[j] / qs[m] + qs[m] / qs[j]
                if not need_abc:
                    F2 = 5.0 / 7.0 + 0.5 * mu * ratio + 2.0 / 7.0 * mu ** 2
                    out.append(2.0 * F2 * ((P[j] * P[m]) @ w))
                else:
                    Ia = (f[j][0] * f[m][0] * P[j] * P[m]) @ w
                    Ib = (f[j][1] * f[m][1] * P[j] * P[m]) @ w
                    Ic = (f[j][2] * f[m][2] * P[j] * P[m]) @ w
                    out.append(2.0 * (5.0 / 7.0 * Ia + 0.5 * mu * ratio * Ib + 2.0 / 7.0 * mu ** 2 * Ic))
            res["lss"] = np.array(out)
        if need_pb or rotation:
            C = [x[2] for x in legs]
            ww = self.W ** 2 / self.r ** 2 * self.dchi
            M = lambda a, b: (P[a] * C[b]) @ ww                                                     # noqa: E731
            s = [L * (L + 1) for L in Ls]
        if need_pb:
            out = []
            for i, j, m in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                d = (s[i] - s[j] - s[m]) / 2
                out.append(-2 * d / (s[j] * s[m]) * ((s[j] + d) * M(j, m) + (s[m] + d) * M(m, j)))
            res["postborn"] = np.array(out)
        if rotation:
            d = (s[0] - s[1] - s[2]) / 2                                                            # l2.l3
            cross = np.sqrt(np.maximum(s[1] * s[2] - d ** 2, 0.0))
            out = [np.zeros_like(d)]                                                                # (no term with the rotation as a lens)
            for j, m, sign in ((1, 2, 1), (2, 1, -1)):                                              # j: the more distant lens
                if rotation == "curl":
                    # 1 / r^2 in place of the factors W of the two deflections (_kern / r: gamma); half of the same slice is in front
                    near = P[m] * (self.W * self._kern / self.r * self.dchi)
                    x = d * M(j, m) - (P[j] * (np.cumsum(near, axis=1) - near / 2)) @ (self.W * self._kern / self.r ** 3 * self.dchi)
                else:
                    x = (d + 1) * M(j, m)
                out.append(sign * 2 * cross / (s[1] * s[2]) * x)
            res[rotation] = np.array(out)
        return res

    def _eval_parts(self, parts, Ls, fit):
        """Evaluate the requested parts on broadcastable arrays Ls, returning dict(part -> array of shape (3, ...))."""
        fit = self.fit if fit is None else fit
        if parts in ROTATIONS:
            self._check("postborn", fit)
            parts = (parts,)
        else:
            parts, fit = self._check(parts, fit)
        Ls = np.broadcast_arrays(*(np.asarray(L, float) for L in Ls))
        shape, flat = Ls[0].shape, [L.ravel() for L in Ls]
        n = len(flat[0])
        out = {p: np.zeros((3, n)) for p in parts}
        ok = (flat[0] > 0.0) & (flat[1] > 0.0) & (flat[2] > 0.0)
        if np.all(ok):
            for i in range(0, n, 4000):
                ch = self._eval_chunk([L[i:i + 4000] for L in flat], parts, fit)
                for p in parts:
                    out[p][:, i:i + 4000] = ch[p]
        elif np.any(ok):
            idx = np.flatnonzero(ok)
            sub = [L[idx] for L in flat]
            for i in range(0, len(idx), 4000):
                ch = self._eval_chunk([L[i:i + 4000] for L in sub], parts, fit)
                sl = idx[i:i + 4000]
                for p in parts:
                    out[p][:, sl] = ch[p]
        return {p: out[p].reshape((3,) + shape) for p in parts}

    def lss(self, L1, L2, L3, fit=None):
        """The part from large-scale structure (fit: default that of the instance)."""
        return self._eval_parts("lss", (L1, L2, L3), fit)["lss"].sum(axis=0)

    def postborn(self, L1, L2, L3, fit=None):
        """The post-Born part (the same for every fit except "linear")."""
        return self._eval_parts("postborn", (L1, L2, L3), fit)["postborn"].sum(axis=0)

    def terms(self, L1, L2, L3, fit=None):
        """dict(lss=, postborn=) of arrays of shape (3, ...): each part divided into the three terms with the second-order density
        or convergence on the side L1, L2 and L3."""
        return self._eval_parts(("lss", "postborn"), (L1, L2, L3), fit)

    def curl(self, L1, L2, L3, fit=None, definition="curl"):
        """The post-Born bispectrum <omega kappa kappa> of the field rotation (L1) and two convergences (L2 and L3), to leading order in 1/L

            b = 2 (l2.l3) |l2 x l3| / (L2 L3)^2 [M(L2, L3) - M(L3, L2)],

        with M and the products (L(L + 1) in place of L^2) as in the post-Born part of the convergence, and fit as there.
        On large scales it depends on the definition (below).

        Sign: omega = L(L + 1) Omega / 2 for the curl potential Omega of this package, i.e. the field that a curl estimator measures
        with norm="kappa".  The deflection is grad phi + (-d_y Omega, d_x Omega), as in healpy and lenspyx, so
        omega = -(d_x alpha_y - d_y alpha_x) / 2.  Pratten & Lewis (arXiv:1605.05662) and Robertson & Lewis (arXiv:2303.13313) have the
        opposite sign of Omega, and so of omega and b.  The wavevectors, l1 + l2 + l3 = 0, are
        oriented as FlatKernels.vectors(L1, L2, L3): l2 x l3 = l2_x l3_y - l2_y l3_x > 0.  b changes sign for the opposite
        orientation, which is the same as exchanging L2 and L3.

        definition: as in camb.postborn.get_field_rotation_power, whose spectrum goes with this bispectrum,
            "curl"           half the curl of the deflection angle on the sphere: (l2.l3) M(L, L') - R(L, L') in place of (l2.l3) M(L, L'),
                             where R is the deflection by the radial gradient of the potential (docs/bispectra.md)
            "magnification"  the rotation in the magnification matrix: l2.l3 + 1 in place of l2.l3.
        On the full sky, B_{L1 L2 L3} vanishes for even L1 + L2 + L3 (odd parity): see docs/bispectra.md for its relation to b.
        It is not symmetric, so N32, FlatKernels.terms and TabulatedBispectrum do not take B.curl as the bispectrum."""
        if definition not in ROTATIONS:
            raise ValueError(f"definition must be 'curl' or 'magnification', not {definition!r}")
        return self._eval_parts(definition, (L1, L2, L3), fit)[definition].sum(axis=0)

    def __call__(self, L1, L2, L3):
        res = self._eval_parts(self.parts, (L1, L2, L3), None)
        return sum(v.sum(axis=0) for v in res.values())
