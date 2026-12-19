"""Flat-sky N1 reductions (symmetrized G, combined Z01+Z10, spin-conjugation symmetry, batched FFTs)
against the unreduced 9-FFT-per-pair reference, for T, EB, TEB, lensing and curl, auto and cross,
with and without Cperp (and perp_weights), sig=-1 estimators, and general complex estimators."""
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
import ducc0

from conftest import setup
from qebias import Estimator, FlatSkyBiases, Leg, Term, inverse_filter, lensing, spectra
from qebias.estimators import COMPS


def _n1u_unreduced(fb, Ls, clpp, dl=5.0, Lpmax=None, matrix=False, Lp_dense=40, Lp_step=4, eps=1e-7, sym_G=False):
    """Exact pre-reduction FlatSkyBiases.N1u (9 c2c FFTs per ordered pair, both pairings).
    With sym_G=True, symmetrizes G before computing the 9 unreduced FFTs per pair (isolating the algebraic
    reductions to machine precision from the O(1e-9) ring-quadrature / even-n Nyquist difference of unsymmetrized G)."""
    clpp = np.asarray(clpp, dtype=float)
    Lp = len(clpp) - 1 if Lpmax is None else min(Lpmax, len(clpp) - 1)
    cl = clpp[:Lp + 1]
    n = ducc0.fft.good_size(int((2 * (fb.lmax + 2) + Lp + 2) / dl) + 2)
    Lr = np.unique(np.concatenate([np.arange(min(Lp_dense, Lp) + 1), np.arange(Lp_dense, Lp, Lp_step), [Lp]]))
    rad = Lr + fb.shift
    nph = np.ceil(rad * np.sqrt(2) * np.pi / dl).astype(int) + 16
    ring = np.repeat(np.arange(len(Lr)), nph)
    ph = 2 * np.pi * (np.concatenate([np.arange(m) for m in nph]) + 0.5) / nph[ring]
    kh = np.stack([np.cos(ph), np.sin(ph)])
    plan = ducc0.nufft.plan(nu2u=False, coord=np.ascontiguousarray((kh * rad[ring] * (2 * np.pi / (n * dl))).T),
                            grid_shape=(n, n), epsilon=eps, nthreads=fb.nt, fft_order=True)
    khkh = np.stack([kh[0] ** 2, kh[0] * kh[1], kh[1] ** 2]) / (nph[ring] * float(n) ** 2)
    Lc = np.arange(Lp + 1) + fb.shift
    refl = lambda a: np.roll(a[::-1, ::-1], (1, 1), axis=(0, 1))  # noqa: E731
    same = fb.x is fb.y
    norm = (dl ** 2 / (2 * np.pi) ** 2) ** 2
    out = np.zeros(len(Ls), complex)
    mat = np.zeros((len(Ls), Lp + 1), complex)

    def fts(est, L, idx, p1, p2):
        G = fb._G(est, L, p1, p2)
        if sym_G:
            G = 0.5 * (G + np.swapaxes(fb._G(est, L, p2, p1), 0, 1))

        def resp(p):
            C = fb._C(fb.Cg, p)
            A = np.array([p["x"] * C, p["y"] * C])
            if fb.Cp is not None:
                Cp = fb._C(fb.Cp, p)
                A = A + np.array([-p["y"] * Cp, p["x"] * Cp])
            return A

        A1, A2 = resp(p1), resp(p2)
        E1 = np.einsum("ibcn,bdn->icdn", A1, G)
        E2 = np.einsum("bdn,jdcn->jbcn", G, A2)
        EE = np.einsum("icdn,jden->ijcen", E1, A2)
        u1 = [np.conj(p1["e"]) ** COMPS[b] for b in fb.act]
        u2 = [np.conj(p2["e"]) ** COMPS[b] for b in fb.act]
        na = len(fb.act)
        active = [(c, d) for c in range(na) for d in range(na)
                  if np.any(G[c, d]) or any(np.any(M[..., c, d, :]) for M in (E1, E2, EE))]

        def ft(v):
            a = np.zeros(n * n, complex)
            a[idx] = v
            return ducc0.fft.c2c(a.reshape(n, n), axes=(0, 1), forward=True, nthreads=fb.nt)

        def get(c, d):
            ph_ = u1[c] * u2[d]
            return dict(U=ft(ph_ * G[c, d]),
                        V1=[ft(ph_ * E1[i, c, d]) for i in range(2)],
                        V2=[ft(ph_ * E2[j, c, d]) for j in range(2)],
                        Z=[[ft(ph_ * EE[i, j, c, d]) for j in range(2)] for i in range(2)])
        return active, get

    for iL, L in enumerate(Ls):
        idx, p1, p2 = fb._points(L, dl, n)
        ax, getx = fts(fb.x, L, idx, p1, p2)
        ay, gety = (ax, getx) if same else fts(fb.y, L, idx, p1, p2)
        T = np.zeros((3, n, n), complex)
        done = set()
        for c, d in sorted(set(ax) | set(ay) | {(b, a) for a, b in ay}):
            if (c, d) in done:
                continue
            pairs = [(c, d)] if c == d else [(c, d), (d, c)]
            done.update(pairs)
            X = {p: getx(*p) for p in pairs if p in ax}
            Y = X if same else {p: gety(*p) for p in pairs if p in ay}
            for p in pairs:
                if p not in X:
                    continue
                fx = X[p]
                if p in Y:
                    fy = Y[p]
                    cU = np.conj(fy["U"])
                    for i in range(2):
                        for j in range(2):
                            T[i + j] += (fx["Z"][i][j] * cU - fx["V1"][i] * np.conj(fy["V2"][j])
                                         - fx["V2"][j] * np.conj(fy["V1"][i]) + fx["U"] * np.conj(fy["Z"][i][j]))
                pr = (p[1], p[0])
                if pr in Y:
                    fy = Y[pr]
                    cU = np.conj(refl(fy["U"]))
                    cV1 = [np.conj(refl(v)) for v in fy["V1"]]
                    cV2 = [np.conj(refl(v)) for v in fy["V2"]]
                    for i in range(2):
                        for j in range(2):
                            T[i + j] += (fx["Z"][i][j] * cU - fx["V1"][i] * cV1[j] - fx["V2"][j] * cV2[i]
                                         + fx["U"] * np.conj(refl(fy["Z"][j][i])))
            del X, Y
        r = np.einsum("ip,ip->p", khkh, plan.u2nu(forward=False, grid=T))
        g = np.bincount(ring, r.real, len(Lr)) + 1j * np.bincount(ring, r.imag, len(Lr))
        gi = CubicSpline(rad, g)(Lc) if len(Lr) > 1 else g
        mat[iL] = -norm * 2 * np.pi * Lc ** 3 / dl ** 2 * gi
        mat[iL, 0] = 0.0
        out[iL] = mat[iL] @ cl
    return (out, mat) if matrix else out


@pytest.fixture(scope="module")
def flat_n1_env(cmb):
    lmax = 120
    Ctot, Cg, clpp, est = setup(cmb, lmax, lmin=10, delta=5.0, fwhm=2.0)
    # Exaggerate Cperp so any Cperp sign/conjugation bug stands out unmistakably
    Cp = 50.0 * spectra.matrices(cmb, lmax, perp=True)[2]
    F_teb = inverse_filter(Ctot, 10, lmax, lmax, joint=True)
    F_eb = inverse_filter(Ctot, 10, lmax, lmax, joint=False)

    rng = np.random.default_rng(17)
    w = lambda: rng.normal(size=lmax + 1) + 1j * rng.normal(size=lmax + 1)  # noqa: E731
    h = w()
    # General complex estimator without spin-conjugation symmetry
    gen = Estimator([Term(Leg(1, {0: w(), 2: w()}), Leg(-1, {-2: w(), 0: w()}), h),
                     Term(Leg(0, {0: w()}), Leg(2, {2: w()}), w())], F_teb)
    # Single spin component (+2 only, act not closed under conjugation -> general fallback)
    one_spin = Estimator([Term(Leg(1, {2: w().real}), Leg(1, {2: w().real}), h.real)], F_eb)
    # Purely imaginary multiple of TEB (sig = -1)
    teb = est("TEB")
    teb_imag = Estimator([Term(t.A, t.B, 1j * t.h) for t in teb.terms], teb.F)
    t_est = est("T")
    t_imag = Estimator([Term(t.A, t.B, 1j * t.h) for t in t_est.terms], t_est.F)

    E = {
        "T": t_est,
        "Tc": est("T", True),
        "EB": est("EB"),
        "EBc": est("EB", True),
        "TEB": teb,
        "TEBc": est("TEB", True),
        "TEB_pw": lensing(lmax, Cg, F_teb, "TEB", Lmax=2 * lmax, Cperp=Cp),
        "TEBc_pw": lensing(lmax, Cg, F_teb, "TEB", Lmax=2 * lmax, curl=True, Cperp=Cp),
        "T_im": t_imag,
        "TEB_im": teb_imag,
        "gen": gen,
        "one_spin": one_spin,
    }
    return Ctot, Cg, Cp, clpp, E


@pytest.mark.parametrize("pair", [
    ("T", "T"), ("Tc", "Tc"),
    ("EB", "EB"), ("EBc", "EBc"),
    ("TEB", "TEB"), ("TEBc", "TEBc"),
    ("TEB_pw", "TEB_pw"), ("TEBc_pw", "TEBc_pw"),
    ("T", "TEB"), ("EB", "TEB"), ("TEB", "TEBc"), ("Tc", "EBc"),
    ("T_im", "T_im"), ("T", "T_im"), ("TEB_im", "TEB_im"), ("TEB", "TEB_im"),
    ("gen", "gen"), ("gen", "TEB"), ("one_spin", "one_spin"),
])
@pytest.mark.parametrize("use_perp", [False, True])
def test_n1u_matches_unreduced(flat_n1_env, pair, use_perp):
    """Fast N1u (and sensitivity matrix) agrees with the unreduced 9-FFT-per-pair code:
    - to machine precision (~1e-12) against symmetrized-G unreduced (exact check of all FFT/symmetry reductions),
    - and against the raw unsymmetrized-G pre-patch code (within the O(1e-7..1e-5) odd-nph ring leakage of the
      unsymmetrized code; odd n = 45 avoids the even-n Nyquist leakage of the unreduced code)."""
    Ctot, Cg, Cp, clpp, E = flat_n1_env
    fb = FlatSkyBiases(E[pair[0]], E[pair[1]], Ctot, Cg, Cperp=Cp if use_perp else None)
    Ls = np.array([30, 90])
    dl = 11.3                                                   # gives odd n = 45
    n1, mat = fb.N1u_points(Ls, clpp, dl=dl, matrix=True)
    n1_sym, mat_sym = _n1u_unreduced(fb, Ls, clpp, dl=dl, matrix=True, sym_G=True)
    n1_raw, mat_raw = _n1u_unreduced(fb, Ls, clpp, dl=dl, matrix=True, sym_G=False)
    if pair == ("TEB", "TEBc"):
        # Parity-odd cross spectrum vanishes identically (up to NUFFT eps); check against TEB auto scale
        n1_auto, mat_auto = FlatSkyBiases(E["TEB"], E["TEB"], Ctot, Cg, Cperp=Cp if use_perp else None).N1u_points(
            Ls, clpp, dl=dl, matrix=True)
        assert np.abs(mat - mat_sym).max() <= 1e-12 * np.abs(mat_auto).max()
        assert np.abs(mat).max() <= 1e-8 * np.abs(mat_auto).max()
        assert np.abs(n1).max() <= 1e-8 * np.abs(n1_auto).max()
        return
    sc_n1 = np.abs(n1_sym).max()
    sc_m = np.abs(mat_sym).max()
    assert np.abs(mat - mat_sym).max() <= 1e-12 * sc_m
    assert np.abs(n1 - n1_sym).max() <= 1e-12 * sc_n1
    assert np.abs(mat - mat_raw).max() <= 1e-4 * sc_m
    assert np.abs(n1 - n1_raw).max() <= 1e-5 * sc_n1


def test_n1u_even_grid_and_edges(flat_n1_env):
    """Even FFT grid size n, zero-filter estimator, empty Ls, and L beyond 2 lmax."""
    Ctot, Cg, Cp, clpp, E = flat_n1_env
    dl = 12.0                                                   # gives even n = 42
    fb = FlatSkyBiases(E["TEB"], E["TEB"], Ctot, Cg, Cperp=Cp)
    n = ducc0.fft.good_size(int((2 * (fb.lmax + 2) + len(clpp) + 1) / dl) + 2)
    assert n % 2 == 0, f"expected even n, got {n}"
    Ls = np.array([0, 40, 2 * fb.lmax + 10])
    n1, mat = fb.N1u_points(Ls, clpp, dl=dl, matrix=True)
    n1_sym, mat_sym = _n1u_unreduced(fb, Ls, clpp, dl=dl, matrix=True, sym_G=True)
    assert np.abs(mat - mat_sym).max() <= 1e-12 * np.abs(mat_sym).max()
    assert np.abs(n1 - n1_sym).max() <= 1e-12 * np.abs(n1_sym).max()
    assert n1[0] == 0 and n1[2] == 0

    # Empty Ls
    n1_e, mat_e = fb.N1u_points([], clpp, matrix=True)
    assert n1_e.shape == (0,) and mat_e.shape == (0, len(clpp))

    # Zero-filter estimator
    z = lensing(fb.lmax, Cg, np.zeros_like(E["TEB"].F), "TEB")
    fbz = FlatSkyBiases(z, z, Ctot, Cg)
    n1_z, mat_z = fbz.N1u_points([40], clpp, matrix=True)
    assert np.all(n1_z == 0) and np.all(mat_z == 0)


def test_leg_order_invariance(cmb):
    """A general estimator is unchanged by swapping the two legs of its terms, and so is its N1 (the code before the
    symmetrization of G was not invariant for weights without the leg symmetry)."""
    lmax = 200
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    rng = np.random.default_rng(11)
    w = lambda: rng.normal(size=lmax + 1) + 1j * rng.normal(size=lmax + 1)  # noqa: E731
    A, B = Leg(1, {0: w(), 2: w()}), Leg(-1, {-2: w(), 0: w()})
    h = np.resize(w(), 2 * lmax + 1)
    F = est("TEB").F
    v = [FlatSkyBiases(g, g, Ctot, Cg).N1u_points(np.array([40, 150]), clpp, dl=10.0)
         for g in (Estimator([Term(A, B, h)], F), Estimator([Term(B, A, h)], F))]
    assert np.abs(v[0] - v[1]).max() < 1e-9 * np.abs(v[0]).max()
    assert np.abs(v[0].imag).max() < 1e-6 * np.abs(v[0]).max()
