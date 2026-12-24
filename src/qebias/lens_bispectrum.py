"""Bispectrum of the CMB lensing convergence from non-linear structure and post-Born lensing, for the N^(3/2) biases
(Reconstruction.N32, N32_cross): Limber approximation, as in Pratten & Lewis (arXiv:1605.05662) and Fabbian, Lewis & Beck
(arXiv:1906.08760)."""
import copy

import numpy as np

# coefficients a1..a9 of the fitted second-order kernels
FITS = {"GM": (0.484, 3.740, -0.849, 0.392, 1.013, -0.575, 0.128, -0.722, -0.926),   # Gil-Marin et al. (arXiv:1111.4477)
        "SC": (0.25, 3.5, 2.0, 1.0, 2.0, -0.2, 1.0, 0.0, 0.0)}                       # Scoccimarro & Couchman (astro-ph/0009427)


class LensBispectrum:
    """B(L1, L2, L3): the bispectrum of the convergence for arrays of triangle sides,

        LSS:       int dchi W^3 / chi^4 [2 F2(k1, k2) P(k1) P(k2) + 2 perms],  k = (L + 1/2) / chi,
        post-Born: the second-order convergence on each side, sum over the sides L3 of
                   -2 L1.L2 / (L1 L2)^2 [(L1.L3) M(L1, L2) + (L2.L3) M(L2, L1)], with L3 = L1 + L2,
                   M(L, L') = int dchi W^2 / chi^2 P(L / chi) C^kk_L'(chi, chi*).

    P is the matter power spectrum of CAMB and F2 the second-order kernel.  fit selects the model:
        "GM"      kernel with the coefficients fitted to simulations by Gil-Marin et al. (2012), and the non-linear spectrum (default)
        "SC"      the same with the coefficients of Scoccimarro & Couchman (2001)
        "tree"    the kernel of perturbation theory with the non-linear spectrum, the "tree-level" result of the two papers above
        "linear"  strict tree level: the same kernel with the linear spectrum, which is then also used in the post-Born part
    B(L1, L2, L3) is the sum of parts, ("lss", "postborn") or one of them; the two have opposite signs for most shapes.
    B.lss(L1, L2, L3, fit=None), B.postborn(...) and B.terms(...) give the terms separately, for any fit, from the
    same instance; B.select(parts, fit) is a copy with another choice that shares the tables, to pass to N32 or N32_cross.
    pars: camb.CAMBparams (default the fiducial model of spectra.camb_spectra, with changes in kw).
    Use with TabulatedBispectrum for several calls, or N32(..., tabulate=True)."""

    def __init__(self, pars=None, parts=("lss", "postborn"), fit="GM", nchi=200, kmax=40.0, **kw):
        from scipy.interpolate import RectBivariateSpline
        from scipy.ndimage import gaussian_filter1d

        from . import spectra
        self.parts, self.fit = self._check(parts, fit)
        if pars is not None and kw:
            raise ValueError("pass either pars or CAMB parameters, not both")
        camb = spectra._import_camb()
        pars = (camb.set_params(**{**spectra._FIDUCIAL, **kw}) if pars is None else pars.copy())
        zstar = camb.get_background(pars).get_derived_params()["zstar"]
        zs = np.r_[np.linspace(0, 4, 60, endpoint=False), np.geomspace(4, zstar, 50)]
        pars.set_matter_power(redshifts=zs[::-1], kmax=kmax, nonlinear=True)
        tables = {}
        for lin in (False, True):
            pars.NonLinear = camb.model.NonLinear_none if lin else camb.model.NonLinear_both
            res = camb.get_results(pars)
            k, _, p = res.get_matter_power_spectrum(minkh=1e-4 / (pars.H0 / 100), maxkh=kmax / (pars.H0 / 100), npoints=500,
                                                    var1="delta_tot", var2="delta_tot")
            tables[lin] = p / (pars.H0 / 100) ** 3
        k = k * pars.H0 / 100
        self._k, self._lnk = k, np.log(k)
        # midpoints in the comoving distance to last scattering
        zg = np.r_[0, np.geomspace(1e-3, zstar, 800)]
        chig = res.comoving_radial_distance(zg)
        self.chistar = float(chig[-1])
        self.dchi = self.chistar / nchi
        self.chi = chi = (np.arange(nchi) + 0.5) * self.dchi
        self.z = z = np.interp(chi, chig, zg)
        kern = 1.5 * pars.omegam * (pars.H0 / 299792.458) ** 2 * (1 + z) * chi      # W(chi, chi_s) = kern (1 - chi / chi_s)
        self.W = kern * (1 - chi / self.chistar)
        self._Ws = kern[None] * np.clip(1 - chi[None] / chi[:, None], 0, None)      # [source, lens]
        self._Pnl, self._Plin = (RectBivariateSpline(zs, self._lnk, np.log(tables[i])) for i in (False, True))
        # for the fitted kernels: smoothed slope of the linear spectrum, non-linear scale k^3 P_lin / 2 pi^2 = 1 and sigma_8(z)
        lin = tables[True]
        self._neff = gaussian_filter1d(np.gradient(np.log(lin[0]), self._lnk), 0.35 / (self._lnk[1] - self._lnk[0]), mode="nearest")
        D = np.log(lin * k ** 3 / (2 * np.pi ** 2))
        self._kNL = np.interp(z, zs, [np.exp(np.interp(0.0, d, self._lnk)) if d.max() > 0 else 1e4 for d in D])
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
        table = self._Plin if fit == "linear" else self._Pnl
        z = np.broadcast_to(self.z, k.shape)
        p = np.exp(table(z, np.log(np.clip(k, self._k[0], self._k[-1])), grid=False))
        return np.where(k > self._k[-1], 0.0, p)

    def _abc(self, k, fit):
        """Factors of the three terms of the fitted kernel."""
        a1, a2, a3, a4, a5, a6, a7, a8, a9 = FITS[fit]
        n, q = np.interp(np.log(np.clip(k, self._k[0], self._k[-1])), self._lnk, self._neff), k / self._kNL
        Q3 = (4 - 2 ** n) / (1 + 2 ** (n + 1))
        return ((1 + self._sig8 ** a6 * np.sqrt(0.7 * Q3) * (q * a1) ** (n + a2)) / (1 + (q * a1) ** (n + a2)),
                (1 + 0.2 * a3 * (n + 3) * (q * a7) ** (n + 3 + a8)) / (1 + (q * a7) ** (n + 3.5 + a8)),
                (1 + 4.5 * a4 / (1.5 + (n + 3) ** 4) * (q * a5) ** (n + 3 + a9)) / (1 + (q * a5) ** (n + 3.5 + a9)))

    def _lss(self, Ls, fit):
        ks = [(L[:, None] + 0.5) / self.chi for L in Ls]
        P = [self._power(k, fit) for k in ks]
        f = [(1.0, 1.0, 1.0)] * 3 if fit in ("tree", "linear") else [self._abc(k, fit) for k in ks]
        w, out = self.W ** 3 / self.chi ** 4 * self.dchi, []
        for i, j, m in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            mu = np.clip((ks[i] ** 2 - ks[j] ** 2 - ks[m] ** 2) / (2 * ks[j] * ks[m]), -1, 1)
            F2 = (5 / 7 * f[j][0] * f[m][0] + 0.5 * mu * (ks[j] / ks[m] + ks[m] / ks[j]) * f[j][1] * f[m][1]
                  + 2 / 7 * mu ** 2 * f[j][2] * f[m][2])
            out.append((2 * F2 * P[j] * P[m]) @ w)
        return np.array(out)

    def _postborn(self, Ls, fit):
        P = [self._power((L[:, None] + 0.5) / self.chi, fit) for L in Ls]
        w = self.W / self.chi ** 2 * self.dchi
        C = [(p * w) @ self._Ws.T for p in P]                                      # C^kk_L(chi, chi*) for sources at each chi
        M = lambda a, b: (P[a] * C[b]) @ (self.W * w)                                               # noqa: E731
        out = []
        for i, j, m in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            d = (Ls[i] ** 2 - Ls[j] ** 2 - Ls[m] ** 2) / 2
            out.append(-2 * d / (Ls[j] * Ls[m]) ** 2 * ((Ls[j] ** 2 + d) * M(j, m) + (Ls[m] ** 2 + d) * M(m, j)))
        return np.array(out)

    def _sides(self, part, Ls, fit):
        """The part for the second-order field on each of the three sides, [side, ...]."""
        fit = self._check(part, self.fit if fit is None else fit)[1]
        Ls = np.broadcast_arrays(*(np.asarray(L, float) for L in Ls))
        shape, Ls = Ls[0].shape, [L.ravel() for L in Ls]
        out = np.zeros((3, len(Ls[0])))
        for i in range(0, len(Ls[0]), 4000):
            out[:, i:i + 4000] = getattr(self, "_" + part)([L[i:i + 4000] for L in Ls], fit)
        return out.reshape((3,) + shape)

    def lss(self, L1, L2, L3, fit=None):
        """The part from large-scale structure (fit: default that of the instance)."""
        return self._sides("lss", (L1, L2, L3), fit).sum(axis=0)

    def postborn(self, L1, L2, L3, fit=None):
        """The post-Born part (the same for every fit except "linear")."""
        return self._sides("postborn", (L1, L2, L3), fit).sum(axis=0)

    def terms(self, L1, L2, L3, fit=None):
        """dict(lss=, postborn=) of arrays of shape (3, ...): each part divided into the three terms with the second-order density
        or convergence on the side L1, L2 and L3."""
        return {p: self._sides(p, (L1, L2, L3), fit) for p in ("lss", "postborn")}

    def __call__(self, L1, L2, L3):
        return sum(getattr(self, p)(L1, L2, L3) for p in self.parts)
