"""Solution of the masked Wiener filter at a lensed phi as a perturbation about phi = 0, by flexible GMRES."""
import numpy as np

from ._threads import _blas_single_thread
from .cgsolvers import _axpy, _solve_harm_pcg_energy
from .harmonic import PerMode, _apply_D, _dot, _extrapolate_noise, _is_curved, _peak_snr, _whitened


class _PhiPerturbation:
    """Zero-cancellation phi = 0 perturbation FGMRES for a WienerFilter wf at the deflection state st (when S_len is full-rank on
    2..ld).  Write y(phi) = (b - K_0 u_0) + K_0 eta in harmonic dat space.  Then for ANY u_0,
        b - A_dual(phi) y = K_0 [u_0 - R(phi)(S_len Xbar_0) - (I + R(phi) H_0) eta],
    with H_0 = S_len N_eff^-1 S_len = G - I and R(phi) = S_len^-1 D C_unl D^T S_len^-1 ~ I.
    Right-preconditioning by G^-1 inside FGMRES evaluates w + R(phi)(H_0 w) with ZERO
    subtraction (no sqrt(C/N) cancellation), allowing loose inner PCG tolerances (~5e-3)
    and caching (u_0, Xbar_0) across all phi for the same data map d."""

    RESTART = 40                         # restart length (bounds the stored Krylov basis)

    def __init__(self, wf, st, maxiter_in):
        self.wf, self.st, self.op, self.fields, self.noise = wf, st, wf.op, wf.fields, wf.noise
        self.op_d, self.M, self.S, _, _ = wf._get_ring_len()
        self.maxiter_in = maxiter_in
        self.go = wf._zero_B

    def applies(self):
        """Whether S_len is invertible on everything that the data see: the identity needs that, and no beam response at l < 2"""
        noise, S = self.noise, self.S
        if any(f in self.fields and np.any(b[:2] != 0) for f, b in (("T", noise.beam_T), ("E", noise.beam_P))):
            return False
        if _is_curved(self.op):
            seen = np.arange(len(S.table)) >= 2
        else:                            # the modes in the band and with a beam response
            seen = np.zeros(self.op.band_dat.size, bool)
            for f, b in (("T", noise._bT), ("E", noise._bP)):
                if f in self.fields:
                    seen |= b.ravel() != 0
        ev = np.linalg.eigvalsh(S.table[seen])
        return ev.size > 0 and np.max(ev) > 0 and bool(np.all(ev > 1e-12 * np.max(ev)))

    def _D(self, x, adjoint=False):
        return _apply_D(self.op, self.st, x, self.fields, adjoint=adjoint, grad_only_P=self.go)

    def _R(self, x):
        return self.S_inv(self._D(self.wf.C(self._D(self.S_inv(x), adjoint=True))))

    def _B(self, x):
        return x + self._R(self.S(self.noise.apply_Ninv(self.S(x))))

    def _norm(self, x):
        return np.sqrt(max(_dot(self.op_d, x, x), 0.0))

    def _set_up(self, tol):
        """The preconditioner and its tolerances.

        Deep polarization delensing correction inside perturbation FGMRES:
        When C_unl^BB << C_len^BB and observed-sky lensed-B S/N > 0.3, the isotropic G^-1
        preconditioner misses the O(1) lensed-B and E-B covariance of D C_unl D^T.
        Let D_J weight the remapped samples by J before projection, and Pi select the measured modes.
        For first-solve residual r = v - G w0 the correction is
          q = N_eff^-1 S_len w0, fs = Pi (C_len + N_obs) q,
          md = D_J (C_unl + N_unl)^-1 D_J^T fs,
          delta = S_len^-1 Pi ((C_len + N_obs) md - fs),  w = w0 + G^-1 (delta + r)."""
        op, op_d, noise, fields, wf = self.op, self.op_d, self.noise, self.fields, self.wf
        self.S_inv = self.S.pinv(rcond=1e-12)
        self.delens = False
        snr_B = 0.0
        Clen, Cunl = wf._Clen_arr, wf._C_arr
        if "E" in fields and Clen is not None:
            Ninv = noise.mean_Ninv_spec("obs")
            if np.max(Cunl[:len(Clen), 2, 2]) < 0.5 * np.max(Clen[:, 2, 2]):
                snr_B = _peak_snr(Clen, Ninv, (2,))
                self.delens = snr_B > 0.3
        # With absorbed-residual delensing (G w1 = delta + r0), errors in q_d = N_eff^-1 S_len w0
        # are amplified by (1 + snr_B) in C_len + N_obs; scale inner tolerances inversely with
        # (1 + snr_B) so moderate-depth runs (snr_B ~ 2) stay fast while ultra-deep B-mode
        # runs (snr_B > 5) tighten automatically.  Only use float32 spin-2 SHTs inside inner PCG
        # when float32 rounding (snr_E_peak * 1e-7) stays safely below tol0.
        loose = self.delens and tol >= 1e-7
        if loose:
            self.tol0 = float(np.clip(3e-2 / (1.0 + snr_B), 1e-3, 1e-2))
            self.tol1 = float(np.clip(6e-2 / (1.0 + snr_B), 2e-3, 2e-2))
        else:
            self.tol0 = float(np.clip(5e-3 if tol >= 1e-7 else min(5e-3, 1e4 * tol), 1e-6, 5e-3))
            self.tol1 = self.tol0 if snr_B > 5.0 else min(2e-2, 4.0 * self.tol0)
        single = (loose and _is_curved(op)
                  and _peak_snr(Clen, noise.max_Ninv_spec(int(op.lmax_dat)), (1,)) * 1e-7 <= 0.5 * self.tol0)
        self.G = _whitened(noise, self.S, **(dict(single_prec_P=True) if single else {}))
        if self.delens:
            Ninv_pm = PerMode(op_d, Ninv, "dat", fields)
            self.CN = PerMode(op_d, Clen, "dat", fields) + Ninv_pm.pinv()
            self.on = (np.einsum("kii->ki", Ninv_pm.table) > 0).astype(float).T[:, Ninv_pm.idx]
            CN_unl = Cunl + _extrapolate_noise(Ninv, len(Cunl) - 1, fields)
            CN_unl[:2] = 0.0
            self.Q = PerMode(op, CN_unl, "unl", fields).pinv()
            self._kw = dict(weight=op.jacobian(self.st), epsilon=max(min(float(wf.prec_epsilon), 1e-2), float(op.epsilon)),
                            single_prec=bool(getattr(op, "single_prec_ok", False)), grad_only_P=False)

    def _precondition(self, v):
        """w ~ G^-1 v with the delensing correction; None after a breakdown"""
        kw = dict(maxiter=self.maxiter_in, both_norms=False, return_residual=True)
        w, _, _, r = _solve_harm_pcg_energy(self.op_d, self.G, self.M, v, tol=self.tol0, **kw)
        if not self._norm(w) > 0.0:
            return None
        if not self.delens:
            return w
        # Since r = v - (w + S_len N_eff^-1 S_len w), q = N_eff^-1 S_len w = S_len^-1 (v - w - r) for free!
        fs = self.CN(self.S_inv(v - w - r)) * self.on
        y = _apply_D(self.op, self.st, fs, self.fields, adjoint=True, **self._kw)
        md = _apply_D(self.op, self.st, self.Q(y), self.fields, **self._kw)
        delta = self.S_inv((self.CN(md) - fs) * self.on)
        return w + _solve_harm_pcg_energy(self.op_d, self.G, self.M, delta + r, tol=self.tol1, **kw)[0]

    def _start(self, d, key):
        """(u_0, Xbar_0) at phi = 0, cached per data map; key on the exact data bytes, since a
        stale entry from another map would give a wrong y.  None if not accurate: it would inflate the perturbation."""
        wf, noise = self.wf, self.noise
        if key is None:
            key = wf._phi0_data_key(d)
        start = wf._phi0_pert_cache.pop(key, None)
        if start is None:
            b = self.S(noise.data_to_harm(d))
            u0, _, res = _solve_harm_pcg_energy(self.op_d, _whitened(noise, self.S), self.M, b, tol=1e-4,
                                                maxiter=400 if getattr(self.M, "is_multi_axis", False) else 150)
            if not res[-1] <= 1e-4:
                return None
            start = u0, noise.adj_beam(noise.apply_ninv_sqrt_pix(self._y(d, u0)))
        wf._store_phi0(key, start)
        return start

    def _y(self, d, u):
        """W (d - P B S u)"""
        return self.noise.apply_ninv_sqrt_pix(_axpy(d, -1.0, self.noise.signal_to_data(self.S(u))))

    def _cycle(self, r, scale, tol, maxiter, res):
        """One cycle of GMRES for the residual r: (the change of eta, iterations, whether it broke down); appends to res."""
        beta = self._norm(r)
        n = min(self.RESTART, maxiter)
        V, Z, H, c = [r / beta], [], np.zeros((n + 1, n)), []
        broken = False
        for j in range(n):
            w = self._precondition(V[j])
            if w is None:
                broken = True
                break
            Z.append(w)
            u = self._B(w)
            for _ in range(2):
                for i in range(j + 1):
                    h = _dot(self.op_d, u, V[i])
                    H[i, j] += h
                    u = u - h * V[i]
            H[j + 1, j] = h = self._norm(u)
            if not np.isfinite(h):
                broken = True
                break
            small = not h > 1e-15 * beta
            V.append(np.zeros_like(r) if small else u / h)
            e = np.zeros(j + 2)
            e[0] = beta
            c = np.linalg.lstsq(H[:j + 2, :j + 1], e, rcond=None)[0]
            res.append(float(np.linalg.norm(e - H[:j + 2, :j + 1] @ c)) / scale)
            if res[-1] <= tol or small:
                break
        return sum(a * z for a, z in zip(c, Z)), len(Z), broken

    def solve(self, d, eta, tol, maxiter, key=None):
        """eta: the starting guess (used if its shape is right) or None.  Returns None if it cannot be used for these data, or
        else a dict with the solution (y, xbar, u, xwf, eta), its r_ninv_r, the iterations and the residuals, relative to the
        phi = 0 solution, of which the last is that of the solution.  It may have stopped without reaching tol."""
        start = self._start(d, key)
        if start is None:
            return None
        self._set_up(tol)
        noise, wf = self.noise, self.wf
        u0, xbar0 = start
        rhs = u0 - self._R(self.S(xbar0))
        # u_0 sets the scale of the solution; |rhs| (the residual of the phi = 0 solve plus the lensing
        # change) must not enter, or an inaccurate u_0 would loosen the stopping test
        scale = max(self._norm(u0), 1e-300)
        if eta is None or np.shape(eta) != u0.shape:
            eta, r = np.zeros_like(rhs), rhs
        else:
            eta = np.array(eta, dtype=np.complex128)
            r = rhs - self._B(eta)
        res, it, stalled, previous = [self._norm(r) / scale], 0, False, np.inf
        tol_out = 0.5 * tol
        with _blas_single_thread():
            while True:
                while res[-1] > tol_out and it < maxiter and not stalled:
                    first = res[-1]
                    step, n, stalled = self._cycle(r, scale, tol_out, maxiter - it, res)
                    eta, it = eta + step, it + n
                    if res[-1] > tol_out and it < maxiter and not stalled:
                        r = rhs - self._B(eta)                       # true residual for the restart
                        res.append(self._norm(r) / scale)
                        stalled = not res[-1] <= 0.9 * first
                y = self._y(d, u0 - eta)
                xbar = noise.adj_beam(noise.apply_ninv_sqrt_pix(y))
                u = wf.S(self._D(xbar, adjoint=True))
                xwf = wf.S(u)
                # Exact algebraic residual: r_dual = K_0 r with r = u_0 - eta - S_len^-1 D(phi) X_wf
                # (= rhs - B eta in exact arithmetic)
                r = u0 - eta - self.S_inv(self._D(xwf))
                res.append(self._norm(r) / scale)
                # stop when the recomputed residual meets tol; otherwise restart from it while it improves
                if res[-1] <= tol or it >= maxiter or stalled or not res[-1] <= 0.5 * previous:
                    break
                previous = res[-1]
        r_ninv_r = noise.pix_dot(y, y) + 2.0 * _dot(self.op_d, self.S(xbar), r)
        return dict(y=y, xbar=xbar, u=u, xwf=xwf, eta=eta, r_ninv_r=r_ninv_r, iters=it, residuals=res)
