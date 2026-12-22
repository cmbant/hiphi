"""
End-to-end full-sky simulation check of the analytic response, N0 and N1 of `qebias.Reconstruction` (lenspyx sims).

Set-up: white noise dT (pol sqrt(2) dT), beam deconvolved, lmin..lmax CMB legs,
reconstruction L <= Lmax.  Estimators: lensing gradient ("phi") and curl ("curl") for the chosen fields.

Simulations, per "quad" q (seeded by q):
  phi_1, phi_2  Gaussian lenses (C^phiphi, L <= lmax_unl);  u_1, u_2 unlensed Gaussian CMB (unl_*, l <= lmax_unl);
  n_1, n_2 noise.  Maps X_ak = lens(u_k, phi_a) + n_k (a, k = 1, 2) and U_k = u_k + n_k (unlensed).
  * response: <(xbar[X_ak] - xbar[U_k]) phi_a^*> / <|phi_a|^2>  (xbar[U_k] is uncorrelated with phi_a and removes
    most of the Gaussian scatter);
  * N1: with Q the symmetric bilinear form of the estimator (Q(X, X) = xbar[X]), s = 2 Q(X, Y) =
    xbar[X + Y] - xbar[X] - xbar[Y].  For X, Y with independent CMB and noise, conditional on the lenses X and Y are
    independent Gaussian fields with covariances C(phi_X), C(phi_Y), so <s> = 0 and
        <|s_LM|^2 | lenses> = 4 sum W W* C_ac(phi_X) C_bd(phi_Y)      (xbar = sum W a b, W symmetric).
    Only one of the two Gaussian pairings of xbar survives, so with independent lenses (average factorises,
    <C(phi)> = C^len to all orders) <|s|^2> = 2 N0u(lensed spectra) exactly; with the same lens the phi-covariance
    of C_ac C_bd adds 4 x (N1u / 2), N1u being the usual (both-pairings) N1.  Hence
        N1u = (1/2) [<|s|^2>_same - <|s|^2>_diff]     (plus higher orders in C^phiphi).
    Same-phi pairs (X11, X12), (X21, X22); different-phi pairs (X11, X22), (X21, X12).  Writing X_ak = U_k + d_ak,
    the phi-independent |Q(U_1, U_2)|^2 and all terms linear in d cancel exactly in this combination, leaving
    scatter of second order in the lensing.
  N0 sims: Gaussian skies with the lensed spectra len_* plus noise, <|xbar|^2> vs N0u.

The estimator is evaluated with ducc0 on a Gauss-Legendre grid exact for band 2 lmax + Lmax (same definitions as
qe_maps.qe_alm; the leg maps are cached per input map and shared between estimators, and the bilinear Q(X, Y) is
formed from the leg maps of X and Y; checked against qe_maps.qe_alm in --selftest).

Run (outputs and checkpoints under --out, one npz per quad; rerunning resumes):
  OMP_NUM_THREADS=2 python tests/sim_check.py run --fields T --nquad 20 --nn0 20
  python tests/sim_check.py report --fields T
  python tests/sim_check.py selftest --fields T
"""
import argparse
import glob
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np  # noqa: E402
import ducc0  # noqa: E402

from qebias import FullSkyBiases as Biases, config  # noqa: E402
from qebias import maps as qe_maps  # noqa: E402
from qebias.estimators import lensing, teb_matrix, inverse_filter  # noqa: E402
from qebias.spectra import camb_spectra, white_noise  # noqa: E402

NTH = 2
config.set_nthreads(NTH)
OUT = os.environ.get("SIM_CHECK_OUT", os.path.join(config.cache_dir(), "sims"))


def cmb_spectra():
    return camb_spectra(3000)


# ---- set-up -----------------------------------------------------------------------------------------------------
def setup(fields, lmin=30, lmax=1000, dT=6.0, fwhm=1.4, Lmax=1000):
    s = cmb_spectra()
    NT, NP = white_noise(dT, fwhm, lmax), white_noise(dT * np.sqrt(2), fwhm, lmax)
    k = lambda n: s[n][:lmax + 1]  # noqa: E731
    Ctot = teb_matrix(lmax, k("len_TT") + NT, k("len_EE") + NP, k("len_BB") + NP, k("len_TE"))
    Cg = teb_matrix(lmax, k("grad_TT"), k("grad_EE"), k("grad_BB"), k("grad_TE"))
    F = inverse_filter(Ctot, lmin, lmax, lmax, joint=(fields == "TEB"))
    ests = {"phi": lensing(lmax, Cg, F, fields, Lmax=Lmax), "curl": lensing(lmax, Cg, F, fields, Lmax=Lmax, curl=True)}
    return s, NT, NP, Ctot, Cg, ests


def analytic(fields, ests, Ctot, Cg, s, Lmax, fn):
    if os.path.exists(fn):
        with np.load(fn) as d:
            return {k: d[k] for k in d.files}
    out = {}
    for name, est in ests.items():
        b = Biases(est, est, Ctot, Cg, Lmax=Lmax)
        t = time.time()
        out[f"R_{name}"] = b.response()
        out[f"N0u_{name}"] = b.N0u()
        t1 = time.time()
        out[f"N1u_{name}"] = b.N1u(s["pp"], beta_max=np.radians(30), Lsplit=300, rk=np.radians(25), Lpmax=2000)
        out[f"time_{name}"] = np.array([t1 - t, time.time() - t1])
        print(f"analytic {fields} {name}: R, N0 {t1 - t:.1f}s, N1 {time.time() - t1:.1f}s", flush=True)
    # response of each estimator to the *other* potential: <curl xbar> to phi should vanish
    np.savez(fn, **out)
    return out


# ---- Gaussian fields -----------------------------------------------------------------------------------------------
def nalm(lmax):
    return (lmax + 1) * (lmax + 2) // 2


def mvals(lmax):
    return np.concatenate([np.full(lmax + 1 - m, m) for m in range(lmax + 1)])


def lvals(lmax):
    return np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])


def gauss_alm(C, rng):
    """Real-field ducc/healpy-layout alms of n correlated fields with covariance C (lmax + 1, n, n)."""
    lmax, n = C.shape[0] - 1, C.shape[1]
    Lc = np.zeros_like(C)
    for l in range(lmax + 1):
        d = np.sqrt(np.maximum(np.diag(C[l]), 0))
        ok = d > 0
        if ok.any():
            sub = C[l][np.ix_(ok, ok)] / np.outer(d[ok], d[ok])
            Lc[l][np.ix_(ok, ok)] = d[ok][:, None] * np.linalg.cholesky(sub)
    ls, ms = lvals(lmax), mvals(lmax)
    z = (rng.standard_normal((n, len(ls))) + 1j * rng.standard_normal((n, len(ls)))) / np.sqrt(2)
    z[:, ms == 0] = rng.standard_normal((n, int((ms == 0).sum())))
    return np.einsum("lab,bl->al", Lc[ls], z) if n > 1 else Lc[ls, 0, 0][None] * z


def trunc(alm, lmax_in, lmax):
    if lmax_in == lmax:
        return alm
    ls, ms = lvals(lmax_in), mvals(lmax_in)
    return alm[..., ls <= lmax]


# ---- lensing ---------------------------------------------------------------------------------------------------
class Lenser:
    def __init__(self, lmax_unl, lmax_out, pol, eps=1e-7):
        from lenspyx.remapping.utils_geom import Geom
        self.lmax_unl, self.lmax_out, self.pol, self.eps = lmax_unl, lmax_out, pol, eps
        self.lmax_geom = lmax_unl
        self.geom = Geom.get_gl_geometry(self.lmax_geom)

    def __call__(self, teb, plm):
        """teb: (3, nalm(lmax_unl)); plm: phi alms (lmax_unl). Returns lensed (3, nalm(lmax_out))."""
        import lenspyx
        from contextlib import redirect_stdout
        import io
        L = np.arange(self.lmax_unl + 1.0)
        dlm = plm * np.sqrt(L * (L + 1))[lvals(self.lmax_unl)]
        geo = ("gl", {"lmax": self.lmax_geom})
        out = np.zeros((3, nalm(self.lmax_out)), complex)
        with redirect_stdout(io.StringIO()):
            if self.pol:
                T, Q, U = lenspyx.alm2lenmap([teb[0], teb[1], teb[2]], dlm, geometry=geo, epsilon=self.eps,
                                             nthreads=NTH)
            else:
                T = lenspyx.alm2lenmap(teb[0], dlm, geometry=geo, epsilon=self.eps, nthreads=NTH, pol=False)
        out[0] = self.geom.adjoint_synthesis(np.atleast_2d(T), 0, self.lmax_out, self.lmax_out, NTH)[0]
        if self.pol:
            eb = self.geom.adjoint_synthesis(np.stack([Q, U]), 2, self.lmax_out, self.lmax_out, NTH)
            out[1], out[2] = eb[0], eb[1]
        return out


# ---- map-level estimators -----------------------------------------------------------------------------------------
class QE:
    """Leg maps cached per input and shared by estimators with the same legs; bilinear Q(X, Y)."""

    def __init__(self, ests, Lmax, dtype=np.complex128):
        self.ests, self.dtype = ests, dtype
        e0 = next(iter(ests.values()))
        self.lmax, self.Lmax = e0.lmax, Lmax
        for e in ests.values():
            assert np.array_equal(e.F, e0.F)
        self.grid = qe_maps.GLGrid(2 * self.lmax + Lmax, max(self.lmax, Lmax), nthreads=NTH)
        # distinct legs by content
        self.legkeys = {}
        self.terms = {}      # name -> list of (keyA, keyB, S, h)
        for name, e in ests.items():
            lst = []
            for t in e.terms:
                ka, kb = self._key(t.A), self._key(t.B)
                lst.append((ka, kb, t.S, np.asarray(t.h)[:Lmax + 1]))
            self.terms[name] = lst
        self.est0 = e0

    def _key(self, leg):
        k = (leg.s,) + tuple(sorted((c, np.asarray(w)[:self.lmax + 1].tobytes()) for c, w in leg.w.items()))
        self.legkeys.setdefault(k, leg)
        return k

    def legmaps(self, teb):
        Xs = qe_maps.spin_components(self.est0, teb[0], teb[1], teb[2])
        out = {}
        for k, leg in self.legkeys.items():
            a = sum(np.asarray(w)[:self.lmax + 1, None] * Xs[c] for c, w in leg.w.items())
            out[k] = self.grid.synth(a, leg.s).astype(self.dtype)
        return out

    def bilinear(self, mX, mY=None):
        """{name: Q(X, Y)} as complex arrays [L, Lmax + M]; Q(X, X) = xbar[X]."""
        cache = {}
        res = {}
        for name, lst in self.terms.items():
            # group products by (S, h) as qe_alm does; products shared between estimators via cache
            groups = {}
            for ka, kb, S, h in lst:
                pk = (ka, kb)
                key = (S, h.tobytes())
                if key not in groups:
                    groups[key] = [h, S, []]
                groups[key][2].append(pk)
            out = np.zeros((self.Lmax + 1, 2 * self.Lmax + 1), complex)
            for (S, _), (h, S_, pks) in groups.items():
                ck = (S, tuple(sorted(pks)))
                if ck not in cache:
                    prod = 0
                    for ka, kb in pks:
                        if mY is None:
                            prod = prod + mX[ka] * mX[kb]
                        else:
                            prod = prod + 0.5 * (mX[ka] * mY[kb] + mY[ka] * mX[kb])
                    cache[ck] = self.grid.coeffs(prod, S, self.Lmax)
                out += h[:, None] * cache[ck]
            res[name] = out
        return res


def full(alm, lmax):
    return qe_maps.full_from_packed(alm, lmax)


def pow_L(a, b=None):
    """sum_M a b^* / (2L + 1) (real part)."""
    b = a if b is None else b
    L = np.arange(a.shape[0])
    return (a * np.conj(b)).real.sum(1) / (2 * L + 1)


def cross_L(a, b):
    return (a * np.conj(b)).real.sum(1)


# ---- simulation driver ------------------------------------------------------------------------------------------------
def run(args):
    fields = args.fields
    pol = fields != "T"
    lmax, Lmax, lmax_unl = args.lmax, args.Lmax, args.lmax_unl
    outdir = os.path.join(args.out, fields)
    os.makedirs(outdir, exist_ok=True)
    s, NT, NP, Ctot, Cg, ests = setup(fields, args.lmin, lmax, Lmax=Lmax)
    t0 = time.time()
    an = analytic(fields, ests, Ctot, Cg, s, Lmax, os.path.join(outdir, "analytic.npz"))
    qe = QE(ests, Lmax)
    lenser = Lenser(lmax_unl, lmax, pol)
    Cunl = teb_matrix(lmax_unl, s["unl_TT"], s["unl_EE"] * pol, None, s["unl_TE"] * pol)
    Clen = teb_matrix(lmax, s["len_TT"], s["len_EE"] * pol, s["len_BB"] * pol, s["len_TE"] * pol)
    Cn = teb_matrix(lmax, NT, NP * pol, NP * pol)
    pp = s["pp"][:lmax_unl + 1].copy()
    pp[:2] = 0
    names = list(ests)

    # N0 sims (Gaussian lensed skies)
    for i in range(args.nn0):
        fn = os.path.join(outdir, f"n0_{i:04d}.npz")
        if os.path.exists(fn):
            continue
        t = time.time()
        rng = np.random.default_rng([2, i])
        X = gauss_alm(Clen, rng) + gauss_alm(Cn, rng)
        xb = qe.bilinear(qe.legmaps(X))
        np.savez(fn, **{f"P_{n}": pow_L(xb[n]) for n in names})
        print(f"n0 sim {i}: {time.time() - t:.1f}s", flush=True)

    # quads
    for q in range(args.nquad):
        fn = os.path.join(outdir, f"quad_{q:04d}.npz")
        if os.path.exists(fn):
            continue
        t = time.time()
        rng = np.random.default_rng([1, q])
        phis = [gauss_alm(pp[:, None, None], rng)[0] for _ in range(2)]
        us = [gauss_alm(Cunl, rng) for _ in range(2)]
        ns = [gauss_alm(Cn, rng) for _ in range(2)]
        res = {}
        tl = time.time()
        lensed = {(a, k): lenser(us[k], phis[a]) for a in range(2) for k in range(2)}
        tl = time.time() - tl
        X = {ak: lensed[ak] + ns[ak[1]] for ak in lensed}
        phif = [full(trunc(p, lmax_unl, Lmax), Lmax) for p in phis]
        for a in range(2):
            res[f"Cpp_{a}"] = cross_L(phif[a], phif[a])
        for ak, x in X.items():   # lensed-power diagnostic
            res[f"ClTT_{ak[0]}{ak[1]}"] = alm_cl(lensed[ak][0], lmax)
            if pol:
                res[f"ClEE_{ak[0]}{ak[1]}"] = alm_cl(lensed[ak][1], lmax)
                res[f"ClBB_{ak[0]}{ak[1]}"] = alm_cl(lensed[ak][2], lmax)
        # unlensed singles
        xbU = []
        for k in range(2):
            xbU.append(qe.bilinear(qe.legmaps(trunc(us[k], lmax_unl, lmax) + ns[k])))
        # cycle 11 - 12 - 21 - 22 - 11 (pairs: same, diff, same, diff); at most three maps' legs in memory
        order = [(0, 0), (0, 1), (1, 0), (1, 1)]
        m = {}
        m[order[0]] = qe.legmaps(X[order[0]])
        for i_, ak in enumerate(order):
            if ak not in m:
                m[ak] = qe.legmaps(X[ak])
            xb = qe.bilinear(m[ak])
            a, k = ak
            for n in names:
                d = xb[n] - xbU[k][n]
                res[f"Xp_{n}_{a}{k}"] = cross_L(d, phif[a])          # with the input phi
                res[f"Xraw_{n}_{a}{k}"] = cross_L(xb[n], phif[a])
                res[f"P_{n}_{a}{k}"] = pow_L(xb[n])
            if i_ > 0:
                prev = order[i_ - 1]
                Q = qe.bilinear(m[prev], m[ak])
                tag = "same" if prev[0] == ak[0] else "diff"
                for n in names:
                    res[f"S_{n}_{tag}_{prev[0]}{prev[1]}{a}{k}"] = pow_L(2 * Q[n])
                if i_ >= 2:
                    del m[prev]
        Q = qe.bilinear(m[order[-1]], m[order[0]])
        for n in names:
            res[f"S_{n}_diff_11{0}{0}"] = pow_L(2 * Q[n])
        del m
        np.savez(fn, **res, time=np.array([time.time() - t, tl]))
        print(f"quad {q}: {time.time() - t:.1f}s (lensing {tl:.1f}s)  total {time.time() - t0:.0f}s", flush=True)

    # grids: P lenses x K CMB+noise realizations, all P K lensed skies
    P, K = args.P, args.K
    qe32 = QE(ests, Lmax, dtype=np.complex64)
    for g in range(args.ngrid):
        fn = os.path.join(outdir, f"grid{P}x{K}_{g:04d}.npz")
        if os.path.exists(fn):
            continue
        t = time.time()
        rng = np.random.default_rng([3, P, K, g])
        phis = [gauss_alm(pp[:, None, None], rng)[0] for _ in range(P)]
        us = [gauss_alm(Cunl, rng) for _ in range(K)]
        ns = [gauss_alm(Cn, rng) for _ in range(K)]
        phif = [full(trunc(p, lmax_unl, Lmax), Lmax) for p in phis]
        tl, m, res = 0.0, {}, {}
        res["Cpp"] = sum(cross_L(f, f) for f in phif)
        for k in range(K):
            xbU = qe32.bilinear(qe32.legmaps(trunc(us[k], lmax_unl, lmax) + ns[k]))
            for a in range(P):
                t1 = time.time()
                X = lenser(us[k], phis[a])
                tl += time.time() - t1
                for ci, XX in enumerate(("TT", "EE", "BB")[:3 if pol else 1]):
                    res[f"Cl{XX}"] = res.get(f"Cl{XX}", 0) + alm_cl(X[ci], lmax) / (P * K)
                X = X + ns[k]
                m[a, k] = qe32.legmaps(X)
                del X
                xb = qe32.bilinear(m[a, k])
                for n in names:
                    res[f"Xp_{n}"] = res.get(f"Xp_{n}", 0) + cross_L(xb[n] - xbU[n], phif[a])
                    res[f"P_{n}"] = res.get(f"P_{n}", 0) + pow_L(xb[n]) / (P * K)
            del xbU
        # N1 per CMB pair: (1/2) [mean_a |s(X_ak, X_ak')|^2 - mean_{a != b} |s(X_ak, X_bk')|^2]
        npair = K * (K - 1) // 2
        for k in range(K):
            for k2 in range(k + 1, K):
                same, diff = {n: 0 for n in names}, {n: 0 for n in names}
                for a in range(P):
                    for b in range(P):
                        Q = qe32.bilinear(m[a, k], m[b, k2])
                        for n in names:
                            S = pow_L(2 * Q[n])
                            if a == b:
                                same[n] = same[n] + S / P
                            else:
                                diff[n] = diff[n] + S / (P * (P - 1))
                for n in names:
                    res[f"N1_{n}"] = res.get(f"N1_{n}", 0) + 0.5 * (same[n] - diff[n]) / npair
                    res[f"D_{n}"] = res.get(f"D_{n}", 0) + 0.5 * diff[n] / npair
        del m
        np.savez(fn, **res, time=np.array([time.time() - t, tl]))
        print(f"grid {P}x{K} {g}: {time.time() - t:.1f}s (lensing {tl:.1f}s)  total {time.time() - t0:.0f}s",
              flush=True)


def alm_cl(alm, lmax):
    ls, ms = lvals(lmax), mvals(lmax)
    w = np.where(ms == 0, 1.0, 2.0)
    return np.bincount(ls, w * np.abs(alm) ** 2, minlength=lmax + 1) / (2 * np.arange(lmax + 1) + 1)


# ---- report ------------------------------------------------------------------------------------------------------
def bins_default(Lmax):
    e = [2, 30, 60, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    return np.array([x for x in e if x <= Lmax + 1])


def binned(arr, edges):
    """arr (..., L): uniform mean within bins [e_i, e_{i+1})."""
    return np.stack([arr[..., a:b].mean(-1) for a, b in zip(edges[:-1], edges[1:])], -1)


def table(title, edges, sets, ana, fmt="{:.4e}"):
    """sets: list of (nsim, L) arrays of independent per-sample estimates (one array per simulation design);
    ana: (L,).  Per bin, the designs are combined with inverse-variance weights (errors from the scatter)."""
    sets = [np.asarray(x) for x in sets if len(x) > 1]
    if not sets:
        return
    ab = binned(ana, edges)
    means, errs = [], []
    for x in sets:
        sb = binned(x, edges)
        means.append(sb.mean(0))
        errs.append(sb.std(0, ddof=1) / np.sqrt(len(sb)))
    w = 1 / np.array(errs) ** 2
    mean, err = (w * np.array(means)).sum(0) / w.sum(0), 1 / np.sqrt(w.sum(0))
    print(f"\n{title}   [samples: {' + '.join(str(len(x)) for x in sets)}]")
    print(f"{'L range':>11} {'Lc':>6} {'sim':>12} {'err':>10} {'analytic':>12} {'ratio':>8} {'+-':>7} {'pull':>6}")
    for i in range(len(ab)):
        r, re = (mean[i] / ab[i], err[i] / abs(ab[i])) if ab[i] != 0 else (np.nan, np.nan)
        print(f"{edges[i]:>5}-{edges[i + 1] - 1:<5} {0.5 * (edges[i] + edges[i + 1] - 1):6.1f} {fmt.format(mean[i]):>12}"
              f" {err[i]:10.2e} {fmt.format(ab[i]):>12} {r:8.4f} {re:7.4f} {(mean[i] - ab[i]) / err[i]:6.1f}")
    return mean, err, ab


def load_sets(outdir):
    Q = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(outdir, "quad_*.npz")))]
    G = {}
    for f in sorted(glob.glob(os.path.join(outdir, "grid*_*.npz"))):
        G.setdefault(os.path.basename(f).split("_")[0], []).append(dict(np.load(f)))
    N = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(outdir, "n0_*.npz")))]
    return Q, G, N


def report(args):
    np.seterr(divide='ignore', invalid='ignore')
    fields = args.fields
    outdir = os.path.join(args.out, fields)
    an = dict(np.load(os.path.join(outdir, "analytic.npz")))
    Q, G, N = load_sets(outdir)
    s = cmb_spectra()
    Lmax = len(an["R_phi"]) - 1
    edges = bins_default(Lmax)
    print(f"fields {fields}: {len(Q)} quads (2 lenses x 2 CMB: 4 lensed + 2 unlensed skies each), "
          + ", ".join(f"{len(v)} {k} (P x K lenses x CMB)" for k, v in G.items()) + f", {len(N)} Gaussian N0 sims")
    if Q:
        print("time per quad: %.1f s (lensing %.1f s)" % tuple(np.mean([q["time"] for q in Q], 0)))
    for k, v in G.items():
        print(f"time per {k}: %.1f s (lensing %.1f s)" % tuple(np.mean([q["time"] for q in v], 0)))
    for key in ("time_phi", "time_curl"):
        if key in an:
            print(f"analytic {key}: R+N0 {an[key][0]:.1f}s  N1 {an[key][1]:.1f}s")
    PK = {k: tuple(int(c) for c in k[4:].split("x")) for k in G}
    # lensed power diagnostic
    e = np.array([30, 100, 200, 400, 600, 800, 1001])
    for X in ("TT", "EE", "BB"):
        sets = []
        if Q and f"Cl{X}_00" in Q[0]:
            sets.append([0.25 * sum(q[f"Cl{X}_{a}{k}"] for a in range(2) for k in range(2)) for q in Q])
        sets += [[g[f"Cl{X}"] for g in v] for v in G.values() if f"Cl{X}" in v[0]]
        if sets:
            lmax = len(sets[0][0]) - 1
            table(f"lensed C_l^{X} of the lenspyx skies (mean per sample) vs CAMB len_{X}", e,
                  [np.array(x)[:, :lmax + 1] for x in sets], s[f"len_{X}"][:lmax + 1])
    for n in ("phi", "curl"):
        R, N0u, N1u = an[f"R_{n}"].real, an[f"N0u_{n}"].real, an[f"N1u_{n}"].real
        # response: per sample, sum over its skies of cross / sum of |phi|^2 (per L)
        Rs = []
        if Q:
            Rs.append(np.array([sum(q[f"Xp_{n}_{a}{k}"] for a in range(2) for k in range(2))
                                / sum(2 * q[f"Cpp_{a}"] for a in range(2)) for q in Q]))
        Rs += [np.array([g[f"Xp_{n}"] / (PK[k][1] * g["Cpp"]) for g in v]) for k, v in G.items()]
        if n == "phi":
            table(f"{fields} {n}: response R_L (sim: <(xbar - xbar_unlensed) phi*>/<|phi|^2>)", edges, Rs, R)
            if Q:
                Rraw = np.array([sum(q[f"Xraw_{n}_{a}{k}"] for a in range(2) for k in range(2))
                                 / sum(2 * q[f"Cpp_{a}"] for a in range(2)) for q in Q])
                table(f"{fields} {n}: response R_L without the unlensed-sky subtraction (quads only)", edges, [Rraw], R)
        elif Rs:
            Rphi = an["R_phi"].real
            table(f"{fields} curl: response of the curl estimator to phi / R^phi_L (analytic: 0)", edges, [x / Rphi for x in Rs], np.zeros(Lmax + 1), fmt="{:+.2e}")
        N1s, D, Pl = [], [], []
        if Q:
            N1s.append(np.array([0.25 * (q[f"S_{n}_same_0001"] + q[f"S_{n}_same_1011"]
                                         - q[f"S_{n}_diff_0110"] - q[f"S_{n}_diff_1100"]) for q in Q]))
            D.append(np.array([0.25 * (q[f"S_{n}_diff_0110"] + q[f"S_{n}_diff_1100"]) for q in Q]))
            Pl.append(np.array([0.25 * sum(q[f"P_{n}_{a}{k}"] for a in range(2) for k in range(2)) for q in Q]))
        for v in G.values():
            N1s.append(np.array([g[f"N1_{n}"] for g in v]))
            D.append(np.array([g[f"D_{n}"] for g in v]))
            Pl.append(np.array([g[f"P_{n}"] for g in v]))
        table(f"{fields} {n}: N1u_L (unnormalized)", edges, N1s, N1u)
        table(f"{fields} {n}: N1u_L / N0u_L (sim N1u, analytic N0u)", edges, [x / N0u for x in N1s],
              N1u / N0u, fmt="{:.5f}")
        table(f"{fields} {n}: <|s|^2>_diff / 2 vs N0u (lensed skies, independent lenses)", edges, D, N0u)
        tot = N0u + N1u + (R ** 2 * s["pp"][:Lmax + 1] if n == "phi" else 0)
        table(f"{fields} {n}: <|xbar|^2> of lensed skies vs N0u + N1u" + (" + R^2 Cpp" if n == "phi" else ""),
              edges, Pl, tot)
        if N:
            P = np.array([d[f"P_{n}"] for d in N])
            table(f"{fields} {n}: N0u_L (Gaussian lensed-spectrum skies)", edges, [P], N0u)


def selftest(args):
    fields = args.fields
    s, NT, NP, Ctot, Cg, ests = setup(fields, 10, 40, Lmax=40)
    qe = QE(ests, 40)
    rng = np.random.default_rng(1)
    pol = fields != "T"
    C = teb_matrix(40, s["len_TT"], s["len_EE"] * pol, s["len_BB"] * pol, s["len_TE"] * pol)
    X, Y = gauss_alm(C, rng), gauss_alm(C, rng)
    mX, mY = qe.legmaps(X), qe.legmaps(Y)
    for n, e in ests.items():
        ref = qe_maps.qe_alm(e, *X, Lmax=40)
        mine = qe.bilinear(mX)[n]
        refXY = qe_maps.qe_alm(e, *(X + Y), Lmax=40) - ref - qe_maps.qe_alm(e, *Y, Lmax=40)
        print(n, "xbar vs qe_alm:", np.abs(mine - ref).max() / np.abs(ref).max(),
              " 2Q(X,Y) vs xbar[X+Y]-xbar[X]-xbar[Y]:",
              np.abs(2 * qe.bilinear(mX, mY)[n] - refXY).max() / np.abs(refXY).max())
    # lenspyx sanity: zero deflection returns input
    ln = Lenser(60, 40, pol)
    u = gauss_alm(teb_matrix(60, s["unl_TT"], s["unl_EE"] * pol, None, s["unl_TE"] * pol), rng)
    o = ln(u, np.zeros(nalm(60), complex) + 1e-30)
    print("lenspyx tiny deflection vs input:", np.abs(o - trunc(u, 60, 40)).max() / np.abs(u).max())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "report", "selftest"])
    p.add_argument("--fields", default="T")
    p.add_argument("--nquad", type=int, default=20)
    p.add_argument("--nn0", type=int, default=20)
    p.add_argument("--ngrid", type=int, default=0)
    p.add_argument("--P", type=int, default=3)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--lmin", type=int, default=30)
    p.add_argument("--lmax", type=int, default=1000)
    p.add_argument("--Lmax", type=int, default=1000)
    p.add_argument("--lmax_unl", type=int, default=2500)
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    {"run": run, "report": report, "selftest": selftest}[a.mode](a)
