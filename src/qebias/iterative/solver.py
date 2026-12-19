"""
Maximum a posteriori (MAP) lensing reconstruction (method note, "Iterative reconstruction from maps"): minimizes

    J(phi) = (1/2) d^T Cov(phi)^-1 d + (1/2) ln det Cov(phi) + (1/2) phi^T Cpp^-1 phi,   Cov = D(phi) C D(phi)^T + N,

with C the unlensed CMB covariance, on the full sky (CurvedLensingOp) or a periodic flat box (FlatLensingOp).  The
log-determinant enters through its gradient, the mean field, here the analytic isotropic linear response
g^MF = R^MF phi (meanfield.py), so that J is replaced by the surrogate (1/2) <d, Xbar(phi)> + (1/2) <phi, (R^MF +
Cpp^-1) phi> whose gradient is exactly minus the posterior gradient with that mean field.  Minimized by L-BFGS with
the isotropic initial inverse Hessian (R^F + Cpp^-1)^-1 and a backtracking line search; each evaluation is a Wiener
filter (wiener.py, warm started) and one quadratic gradient (operators.grad_qd).
"""
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from .. import config
from .. import spectra as _spectra
from ..flatsky.maps import _interp
from ..maps import packed_index
from ..reconstruction import norm_factor
from .operators import CurvedLensingOp, FlatLensingOp
from .wiener import WienerFilter, FIELDS, PerMode
from .meanfield import mf_response_curved, mf_response_flat


class _Tagged(np.ndarray):
    """Wiener-filter solution tagged with the solver method, for warm starts."""

    def __new__(cls, a, method):
        out = np.asarray(a).view(cls)
        out.method = method
        return out

    def __array_finalize__(self, obj):
        self.method = getattr(obj, "method", None)


@dataclass
class MAPResult:
    """Result of MAPLensing.run:
      phi: list of estimates at each iteration (phi[0] = 0; with init="qe" or "newton", phi[1] is the starting point
        and phi[2:] are the L-BFGS iterates; with init="zero", phi[1:] are the L-BFGS iterates);
      xwf, xbar: final Wiener-filtered unlensed CMB and inverse-variance-filtered lensed residual (stacked used
        fields; unpack to (T, E, B) with solver.wf.unstack);
      info: per-iteration dicts with keys J, gnorm, cg, cg_converged, step, seconds."""
    phi: list
    xwf: np.ndarray
    xbar: np.ndarray
    info: list = field(default_factory=list)
    solver: object = None

    def normalized(self, W, step=-1, norm="phi"):
        """phi[step] / W (W per multipole L, e.g. IterativeLensing.W, or the IterativeLensing itself; zero where
        W = 0): an estimate with unit response, whose error power is the reconstruction noise.  norm: "phi" (default), "kappa" (times L(L+1)/2,
        comparable to IterativeLensing.N0 / N1 defaults) or "deflection" (times sqrt(L(L+1)))."""
        out = self.solver._per_L_divide(self.phi[step], np.asarray(getattr(W, "W", W)))
        if norm != "phi":
            out = out * self.solver._norm_scale(norm)
        return out

    def b_template(self, step=-1):
        """Lensing B-mode template [D(phi) (0, E_WF, 0)]_B (packed coefficients or n x n grid to lmax of the data):
        the Wiener-filtered unlensed E modes of the final solution lensed by phi[step] (default the final phi).
        Subtracting it from the same B data that entered the reconstruction biases the residual B power low (internal
        delensing bias)."""
        mp = self.solver
        if "E" not in mp.fields:
            raise ValueError("the B template needs polarization data (fields 'EB' or 'TEB')")
        e = mp.wf.unstack(self.xwf)[1]
        return mp.op.forward(mp.op.deflection(self.phi[step]), None, e, None)[2]


class MAPLensing:
    """MAP lensing reconstruction for an Experiment `exp` and the used `fields` ("T", "EB" or "TEB").

    spec: spectra dict (spectra.camb_spectra; unl_* to lmax_unl, len_* to lmax and pp to Lmax; grad_* also used by qe_start
    when present, falling back to len_* otherwise); Lmax: largest multipole of phi (default lmax of the data; the sky
    should contain little lensing power above it, since lensing B modes of unmodelled lens modes are otherwise
    attributed to phi <= Lmax and the MAP can become worse than its quadratic start);
    lmax_unl: band of the unlensed CMB (default lmax + 500, within the spectra); sky: "full", or "flat" with n (pixels
    per side) and box (side in radians); mf: "analytic" (default) or "none"; band: band of the grid of the lensing
    operator (Gauss-Legendre on the sphere, the FFT grid of the NUFFT on the flat sky; default lmax + lmax_unl + Lmax,
    which keeps the remapped field free of aliasing into the data band; J and its gradient always use the same grid, so
    smaller values stay self-consistent but approximate D); cg_method: Wiener-filter solver, "delens" (data-space
    Cov Xbar = d with the Jacobian-weighted delensing preconditioner M_J = M_|J| D Q_unl D^T M_|J|, fast for
    polarization at high S/N), "data" (Cov Xbar = d preconditioned by isotropic (C_lensed + N)^-1; fast for T),
    "whitened" (unlensed frame; fast at low or moderate S/N at the cut) or "auto" (default: if the largest C_lensed / N
    at the last observed multipole of the used T or E data exceeds 30, "delens" when polarization is used and "data"
    for T alone; otherwise "whitened").

    The objective minimized (J in run().info) is the surrogate (1/2) <d, Xbar> + (1/2) <phi, (R^MF + 1/C^pp) phi>,
    whose gradient is the posterior gradient with the mean field linearized about phi = 0; the linearization (and the
    initial Hessian, from phi = 0 with no lensing B modes) degrades for polarization at very high S/N and low lmax."""

    def __init__(self, exp, fields="EB", spec=None, Lmax=None, lmax_unl=None, sky="full", n=None, box=None,
                 mf="analytic", epsilon=1e-7, band=None, nthreads=None, cg_method="auto"):
        if fields not in FIELDS:
            raise ValueError(f"fields must be one of {list(FIELDS)}")
        if mf not in ("analytic", "none"):
            raise ValueError("mf must be 'analytic' or 'none'")
        used_T, used_P = "T" in fields, "E" in fields
        self.lmax = max(exp.lmax_T if used_T else 0, exp.lmax_P if used_P else 0)
        ld = self.lmax
        if spec is None:
            ls_need = max(ld + 2500, 2 * ld, int(Lmax or 0), int(lmax_unl or 0))
            spec = _spectra.camb_spectra(ls_need)
        self.spec = spec
        nspec = min(len(spec["unl_TT"]), len(spec["pp"])) - 1
        self.lmax_unl = int(lmax_unl) if lmax_unl is not None else min(ld + 500, nspec)
        self.Lmax = int(Lmax) if Lmax is not None else ld
        lu, Lmax = self.lmax_unl, self.Lmax
        if lu < ld or lu > nspec or Lmax > nspec:
            raise ValueError(f"need lmax <= lmax_unl <= {nspec} and Lmax <= {nspec}")
        self.exp, self.fields, self.sky, self.mf = exp, fields, sky, mf
        self.nthreads = nthreads or config.NTHREADS
        self.C = _spectra.teb_matrix(lu, np.asarray(spec["unl_TT"], float)[:lu + 1],
                                     np.asarray(spec["unl_EE"], float)[:lu + 1],
                                     np.asarray(spec["unl_BB"], float)[:lu + 1] if "unl_BB" in spec else np.zeros(lu + 1),
                                     np.asarray(spec["unl_TE"], float)[:lu + 1])
        NT, NP = exp.noise(ld, fields=fields)
        l = np.arange(ld + 1)
        Ninv = np.zeros((ld + 1, 3, 3))
        if used_T:
            ok = (l >= max(exp.lmin, 2)) & (l <= exp.lmax_T) & np.isfinite(NT) & (NT > 0)
            Ninv[ok, 0, 0] = 1 / NT[ok]
        if used_P:
            ok = (l >= max(exp.lmin_pol, 2)) & (l <= exp.lmax_P) & np.isfinite(NP) & (NP > 0)
            Ninv[ok, 1, 1] = Ninv[ok, 2, 2] = 1 / NP[ok]
        self.Ninv = Ninv
        idx = list(FIELDS[fields])
        F0 = np.zeros_like(Ninv)
        for i in range(ld + 1):
            Ni, Cl = Ninv[i][np.ix_(idx, idx)], self.C[i][np.ix_(idx, idx)]
            F0[i][np.ix_(idx, idx)] = Ni @ np.linalg.inv(np.eye(len(idx)) + Cl @ Ni)
        self.F0 = F0
        clpp = np.asarray(spec["pp"], float)[:Lmax + 1].copy()
        clpp[0] = 0.0                                              # monopole has no deflection
        if band is None:
            band = ld + lu + Lmax
        if sky == "full":
            self.op = CurvedLensingOp(ld, lu, band=band, epsilon=epsilon, nthreads=self.nthreads)
            Rmf, _, RF = mf_response_curved(self.C, F0, Lmax, fields)
            lidx = packed_index(Lmax)[0]
            keep = (lidx >= 1) & (clpp[lidx] > 0)
            per = lambda a: np.where(keep, np.asarray(a)[lidx], 0.0)     # noqa: E731
            self.dot = lambda a, b: self.op.dot(a, b)                      # noqa: E731
            self._lidx = lidx
        elif sky == "flat":
            if n is None or box is None:
                raise ValueError("sky='flat' needs n and box")
            self.op = FlatLensingOp(n, box, ld, lu, band=band, epsilon=epsilon, nthreads=self.nthreads)
            Rmf, _, RF = mf_response_flat(self.op, self.C, F0, fields, Ninv=Ninv)
            t = self.op.t
            cpp_t = _interp(clpp, t, band=True)
            keep = self.op.band_phi(Lmax) & (t >= 0.5) & (cpp_t > 0)
            clpp_mode = cpp_t
            per = lambda a: np.where(keep, a, 0.0)                         # noqa: E731
            self.dot = lambda a, b: self.op.dot(a, b)                      # noqa: E731
        else:
            raise ValueError("sky must be 'full' or 'flat'")
        self.keep = keep
        cpp_mode = per(clpp) if sky == "full" else np.where(keep, clpp_mode, 0.0)
        self.prior = np.where(keep, 1.0 / np.where(keep, cpp_mode, 1.0), 0.0)
        self.RF = per(RF)
        self.Rmf = per(Rmf) if mf == "analytic" else np.zeros_like(self.prior)
        self.H0inv = np.where(keep, 1.0 / (self.RF + self.prior + ~keep), 0.0)
        # Wiener-filter solver selection:
        #   - High S/N at the data cut (snr > 30): "delens" for polarization (TEB / high-S/N EB), "data" for T.
        #   - Moderate/low S/N at the cut: "whitened" (unlensed frame; no B unknowns when C^BB = 0).
        Clen = _spectra.matrices(spec, ld, response="len")[0]
        if cg_method == "auto":
            snrs = []
            if used_T:
                nz = np.flatnonzero(Ninv[:, 0, 0] > 0)
                if len(nz):
                    snrs.append(Clen[nz[-1], 0, 0] * Ninv[nz[-1], 0, 0])
            if used_P:
                nz = np.flatnonzero(Ninv[:, 1, 1] > 0)
                if len(nz):
                    snrs.append(Clen[nz[-1], 1, 1] * Ninv[nz[-1], 1, 1])
            snr = max(snrs) if snrs else 0.0
            if snr > 30:
                cg_method = "delens" if used_P else "data"
            else:
                cg_method = "whitened"
        if cg_method not in ("data", "delens", "whitened"):
            raise ValueError("cg_method must be 'auto', 'data', 'delens' or 'whitened'")
        self.cg_method = cg_method
        # Noise spectrum on 0..lmax_unl for method="delens" (uses exact exp.noise when finite and positive on l >= 2)
        N_unl = None
        if ((not used_T or exp.N_T is None or len(exp.N_T) > lu)
                and (not used_P or exp.N_P is None or len(exp.N_P) > lu)):
            NT_u, NP_u = exp.noise(lu, fields=fields)
            ok_T = (not used_T) or (np.all(np.isfinite(NT_u[2:])) and np.all(NT_u[2:] > 0))
            ok_P = (not used_P) or (np.all(np.isfinite(NP_u[2:])) and np.all(NP_u[2:] > 0))
            if ok_T and ok_P:
                N_unl = np.zeros((lu + 1, 3, 3))
                if used_T:
                    N_unl[2:, 0, 0] = NT_u[2:]
                if used_P:
                    N_unl[2:, 1, 1] = N_unl[2:, 2, 2] = NP_u[2:]
        self.wf = WienerFilter(self.op, self.C, Ninv, fields, Clen=Clen, N_unl=N_unl)

    # ---- helpers ------------------------------------------------------------------------------------------------
    def _zero_phi(self):
        return np.zeros(self.keep.shape, complex)

    def _per_L_divide(self, phi, W):
        W = np.asarray(W, float)
        if self.sky == "full":
            w = np.zeros(self.Lmax + 1)
            w[:min(len(W), self.Lmax + 1)] = W[:self.Lmax + 1]
            w = w[self._lidx]
        else:
            w = _interp(W, self.op.t, band=True)
        return np.where(w != 0, phi / np.where(w != 0, w, 1.0), 0)

    def _norm_scale(self, norm):
        L = self._lidx.astype(float) if self.sky == "full" else np.maximum(self.op.t, 0.0)
        return np.sqrt(norm_factor(L, norm))

    @property
    def rec0(self):
        """Reconstruction (quadratic estimator with the lensed spectra and gradient weights, falling back to lensed
        weights when grad_* is absent from spec) used by qe_start."""
        if getattr(self, "_rec0", None) is None:
            from ..reconstruction import Reconstruction
            if "grad_TT" in self.spec:
                self._rec0 = Reconstruction(self.exp, self.fields, spec=self.spec, Lmax=self.Lmax)
            else:
                sp = dict(self.spec)
                for k in ("TT", "EE", "BB", "TE"):
                    if f"len_{k}" in sp:
                        sp[f"grad_{k}"] = sp[f"len_{k}"]
                self._rec0 = Reconstruction(self.exp, self.fields, spec=sp, Lmax=self.Lmax,
                                            weights="len", perp=False)
        return self._rec0

    def qe_start(self, t=None, e=None, b=None):
        """Wiener-filtered quadratic estimate W_L xbar_LM / R_L, W_L = C^pp_L / (C^pp_L + N0_L), of the estimator with
        lensed spectra (rec0), in the layout of phi."""
        rec = self.rec0
        R = np.asarray(rec.response(), float)
        N0 = np.asarray(rec.N0(norm="phi"), float)
        cpp = np.asarray(self.spec["pp"], float)[:len(R)]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where((R != 0) & (cpp + N0 > 0), cpp / (cpp + N0) / np.where(R != 0, R, 1.0), 0.0)
        used = FIELDS[self.fields]
        maps_ = tuple(a if i in used else None for i, a in enumerate((t, e, b)))
        if self.sky == "full":
            from ..maps import packed_from_full, qe_alm
            xb = packed_from_full(qe_alm(rec, *maps_, Lmax=self.Lmax))
            phi = xb * f[self._lidx]
        else:
            from ..flatsky.maps import qe_flat
            xb = qe_flat(rec, *maps_, self.op.box, Lmax=self.Lmax)
            phi = xb * _interp(f, self.op.t, band=True)
        return np.where(self.keep, phi, 0)

    def data(self, t=None, e=None, b=None):
        """Stacked data of the used fields (packed coefficients to >= lmax, or n x n Fourier grids of real fields),
        band-limited; unused fields are ignored and may be None."""
        used = FIELDS[self.fields]
        raw = (t, e, b)
        for i in used:
            if raw[i] is None:
                raise ValueError(f"fields={self.fields!r} needs the {'TEB'[i]} data")
            if not np.all(np.isfinite(raw[i])):
                raise ValueError(f"the {'TEB'[i]} data are not finite")
        maps_ = tuple(raw[i] if i in used else None for i in range(3))
        if self.sky == "full":
            from ..maps import truncate_alm
            return self.wf.stack(*(None if a is None else truncate_alm(np.asarray(a), self.lmax) for a in maps_))
        return self.wf.stack(*(None if a is None else np.where(self.op.band_dat, a, 0) for a in maps_))

    def evaluate(self, phi, d, u0=None, cg_tol=1e-6, maxiter=200):
        """Objective J, its gradient (= -g_tot) and the Wiener-filter solution at phi."""
        st = self.op.deflection(phi)
        if not np.any(phi):
            # Exact analytic solution at phi = 0 (D(0) = I): avoids O(epsilon * S/N) error amplification
            xwf, xbar = self.wf.solve_zero(d)
            u = _Tagged(xbar, "data")
            info = dict(iters=0, residuals=[0.0], converged=True, seconds=0.0)
        else:
            method = self.cg_method
            space = "whitened" if method == "whitened" else "data"
            if u0 is not None and getattr(u0, "method", space) != space:
                u0 = None
            xwf, xbar, u, info = self.wf.solve(st, d, u0=u0, tol=cg_tol, maxiter=maxiter, method=method)
            u = _Tagged(u, space)
        xb, xw = self.wf.unstack(xbar), self.wf.unstack(xwf)
        gqd, _ = self.op.grad_qd(st, xb, xw, self.Lmax)
        gqd = np.where(self.keep, gqd, 0)
        A = (self.Rmf + self.prior) * phi
        J = 0.5 * sum(self.op.dot(a, b) for a, b in zip(d, xbar)) + 0.5 * self.dot(phi, A)
        return J, A - gqd, dict(xwf=xwf, xbar=xbar, u=u, cg=info)

    def run(self, t=None, e=None, b=None, n_iter=10, init="qe", cg_tol=1e-6, cg_maxiter=200, lbfgs_m=6,
            grad_tol=1e-3, max_backtrack=8, verbose=False):
        """MAP estimate from the data (t, e, b) (unused fields are ignored and may be None).  init: "qe" starts from
        the Wiener-filtered quadratic estimate with lensed spectra (qe_start), "newton" from the first quasi-Newton
        step H0 g(0) of the posterior with unlensed covariance (a poor estimator where lensing B modes exceed the
        noise), "zero" at phi = 0, or an array in the layout of phi, e.g. res.phi[-1] of an earlier run to continue
        it (the L-BFGS memory restarts).  cg_tol, cg_maxiter: tolerance and iteration limit of the Wiener-filter CG
        solver.  Returns a MAPResult."""
        d = self.data(t, e, b)
        phi = self._zero_phi()
        t0 = time.time()
        J, G, aux = self.evaluate(phi, d, cg_tol=cg_tol, maxiter=cg_maxiter)
        gn = np.sqrt(self.dot(G, self.H0inv * G))
        info = [dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_converged=aux["cg"]["converged"], step=0.0,
                     seconds=time.time() - t0)]
        g0 = gn
        phis = [phi]
        start = not isinstance(init, str)
        if start:
            phi = np.asarray(init)
            if phi.shape != phis[0].shape:
                raise ValueError(f"init has shape {phi.shape}, not that of phi {phis[0].shape}")
            phi = np.where(self.keep, phi, 0).astype(phis[0].dtype)
        if start or init in ("qe", "newton"):
            if not start:
                phi = self.qe_start(t, e, b) if init == "qe" else -self.H0inv * G
            # Do not warm-start phi_1 from phi=0 (xbar_B(0) = B/N_P overshoots the delensed residual)
            J, G, aux = self.evaluate(phi, d, u0=None, cg_tol=cg_tol, maxiter=cg_maxiter)
            gn = np.sqrt(self.dot(G, self.H0inv * G))
            info.append(dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_converged=aux["cg"]["converged"], step=1.0,
                             seconds=time.time() - t0))
            phis.append(phi)
        elif init != "zero":
            raise ValueError("init must be 'qe', 'newton', 'zero' or an array")
        S, Y = [], []
        if g0 > 0 and gn > grad_tol * g0:
            for it in range(n_iter):
                # two-loop recursion
                q = G.copy()
                alphas = []
                for s, y in zip(reversed(S), reversed(Y)):
                    rho = 1.0 / self.dot(y, s)
                    a = rho * self.dot(s, q)
                    q = q - a * y
                    alphas.append((a, rho, s, y))
                r = self.H0inv * q
                for a, rho, s, y in reversed(alphas):
                    bta = rho * self.dot(y, r)
                    r = r + (a - bta) * s
                p = -r
                slope = self.dot(G, p)
                if slope >= 0:                              # not a descent direction: reset
                    S, Y = [], []
                    p = -self.H0inv * G
                    slope = self.dot(G, p)
                accepted = False
                for attempt in range(2):
                    step = 1.0
                    for _ in range(max_backtrack):
                        phi_new = phi + step * p
                        J_new, G_new, aux_new = self.evaluate(phi_new, d, u0=aux["u"], cg_tol=cg_tol,
                                                              maxiter=cg_maxiter)
                        if J_new <= J + 1e-4 * step * slope:
                            accepted = True
                            break
                        step *= 0.5
                    if accepted or not S:
                        break
                    S, Y = [], []                           # line search failed: restart from the H0 step
                    p = -self.H0inv * G
                    slope = self.dot(G, p)
                if not accepted:
                    warnings.warn("MAPLensing.run: line search failed (inaccurate Wiener filter? check info['cg'] and "
                                  "cg_tol, or lower lmax_unl); stopping", RuntimeWarning, stacklevel=2)
                    break
                s_, y_ = phi_new - phi, G_new - G
                sy = self.dot(s_, y_)
                if sy > 1e-10 * np.sqrt(self.dot(s_, s_) * self.dot(y_, y_)):
                    S.append(s_)
                    Y.append(y_)
                    if len(S) > lbfgs_m:
                        S.pop(0)
                        Y.pop(0)
                phi, J, G, aux = phi_new, J_new, G_new, aux_new
                phis.append(phi)
                gn = np.sqrt(self.dot(G, self.H0inv * G))
                info.append(dict(J=J, gnorm=gn, cg=aux["cg"]["iters"], cg_converged=aux["cg"]["converged"], step=step,
                                 seconds=time.time() - t0))
                if verbose:
                    print(f"iter {it + 1}: J = {J:.10e}, |g| = {gn / g0:.3e}, step = {step}, cg = {aux['cg']['iters']}")
                if gn <= grad_tol * g0:
                    break
        bad = sum(not i["cg_converged"] for i in info)
        if bad:
            warnings.warn(f"MAPLensing.run: the Wiener filter did not reach cg_tol in {bad} of {len(info)} accepted "
                          "evaluations (J and its gradient are then inaccurate); raise cg_maxiter or use "
                          "cg_method='auto'", RuntimeWarning, stacklevel=2)
        return MAPResult(phi=phis, xwf=aux["xwf"], xbar=aux["xbar"], info=info, solver=self)
