"""Tests for MAP power-spectrum debiasing, joint gradient+curl MAP, and adaptive CG tolerance."""
import itertools

import ducc0
import numpy as np
import pytest

import hiphi
from hiphi import maps, spectra
from hiphi.flatsky import maps as fm
from hiphi.iterative import (
    CurvedLensingOp,
    CurvedPixelNoise,
    FlatLensingOp,
    FlatPixelNoise,
    MAPDebiasCalibration,
    MAPLensing,
    band_centers,
    gaussian_beam,
    map_power,
    mf_response_curved,
    mf_response_flat,
)
from hiphi.iterative.harmonic import FIELDS


def _exp(ld, delta=2.0, fwhm=2.0, lmin=2):
    return hiphi.Experiment(delta_T=delta, fwhm=fwhm, lmin=lmin, lmax_T=ld, lmax_P=ld)


# ---------------------------------------------------------------------------
# 1. Analytic curl mean-field response vs exact dense slogdet second derivatives
# ---------------------------------------------------------------------------

def _dense_curl_d2(op, C, Ninv, fields, Omega_dir, h=1e-4):
    """Exact d^2/dt^2 [0.5 log det (D(t*Omega_dir) C D^T + N)] at t = 0 via finite differences."""
    idx = FIELDS[fields]
    nf = len(idx)
    if isinstance(op, CurvedLensingOp):
        l_u, m_u = maps.packed_index(op.lmax_unl)
        l_d, m_d = maps.packed_index(op.lmax_dat)
        # Active basis on dat and unl
        act_d = np.array([Ninv[l_d, f, f] > 0 for f in idx])
        act_u = np.array([C[l_u, f, f] > 0 for f in idx])
        # Build real orthonormal basis vectors for dat & unl

        def _basis(l_arr, m_arr, act):
            vecs = []
            for fi in range(nf):
                for j in np.flatnonzero(act[fi]):
                    if m_arr[j] == 0:
                        vecs.append((fi, j, 1.0 + 0j))
                    else:
                        vecs.append((fi, j, np.sqrt(0.5) + 0j))
                        vecs.append((fi, j, 1j * np.sqrt(0.5)))
            return vecs

        b_d = _basis(l_d, m_d, act_d)
        b_u = _basis(l_u, m_u, act_u)
        # C_mat in b_u basis and N_mat in b_d basis
        C_sub = np.zeros((len(b_u), len(b_u)))
        for i1, (fi1, j1, p1) in enumerate(b_u):
            for i2, (fi2, j2, p2) in enumerate(b_u):
                if j1 == j2 and (p1.imag == 0) == (p2.imag == 0):
                    C_sub[i1, i2] = C[l_u[j1], idx[fi1], idx[fi2]]
        N_diag = np.array([1.0 / Ninv[l_d[j], idx[fi], idx[fi]] for fi, j, _ in b_d])

        def _slogdet(t):
            st = op.deflection(np.zeros_like(Omega_dir), t * Omega_dir)
            D = np.zeros((len(b_d), len(b_u)))
            for col, (fi, j, ph) in enumerate(b_u):
                inp = [None, None, None]
                arr = np.zeros(len(l_u), complex)
                arr[j] = ph
                inp[idx[fi]] = arr
                if fields in ("EB", "TEB"):
                    for k in (1, 2):
                        if inp[k] is None:
                            inp[k] = np.zeros(len(l_u), complex)
                out = op.forward(st, *inp)
                for row, (f_r, j_r, ph_r) in enumerate(b_d):
                    o = out[idx[f_r]]
                    if o is not None:
                        val = o[j_r]
                        if m_d[j_r] == 0:
                            D[row, col] = val.real
                        else:
                            D[row, col] = np.sqrt(2.0) * (val.real if ph_r.imag == 0 else val.imag)
            M = D @ C_sub @ D.T + np.diag(N_diag)
            return 0.5 * np.linalg.slogdet(M)[1]
    else:
        from hiphi.iterative.harmonic import PerMode
        n = op.n
        box = op.box
        C_pm = PerMode(op, C, "unl", fields)
        N_pm = PerMode(op, Ninv, "dat", fields)
        # Active real-field Fourier modes (paired +/- k)
        used = np.zeros((n, n), bool)
        modes_d, modes_u = [], []
        for ix in range(n):
            for iy in range(n):
                if used[ix, iy]:
                    continue
                jx, jy = (-ix) % n, (-iy) % n
                used[ix, iy] = used[jx, jy] = True
                if ix == jx and iy == jy:
                    if op.band_dat[ix, iy]:
                        modes_d.append((ix, iy, jx, jy, True, 0))
                    if op.band_unl[ix, iy]:
                        modes_u.append((ix, iy, jx, jy, True, 0))
                else:
                    if op.band_dat[ix, iy]:
                        modes_d.append((ix, iy, jx, jy, False, 0))
                        modes_d.append((ix, iy, jx, jy, False, 1))
                    if op.band_unl[ix, iy]:
                        modes_u.append((ix, iy, jx, jy, False, 0))
                        modes_u.append((ix, iy, jx, jy, False, 1))
        C_tab = C_pm.table[C_pm.idx]
        N_tab = N_pm.table[N_pm.idx]
        b_d = [(fi, m) for fi in range(nf) for m in modes_d if N_tab[m[0], m[1], fi, fi] > 0]
        b_u = [(fi, m) for fi in range(nf) for m in modes_u if C_tab[m[0], m[1], fi, fi] > 0]
        C_sub = np.zeros((len(b_u), len(b_u)))
        for i1, (fi1, m1) in enumerate(b_u):
            for i2, (fi2, m2) in enumerate(b_u):
                if m1 == m2:
                    C_sub[i1, i2] = C_tab[m1[0], m1[1], fi1, fi2]
        N_diag = np.array([1.0 / N_tab[m[0], m[1], fi, fi] for fi, m in b_d])

        def _slogdet(t):
            st = op.deflection(np.zeros_like(Omega_dir), t * Omega_dir)
            D = np.zeros((len(b_d), len(b_u)))
            for col, (fi, (ix, iy, jx, jy, selfc, part)) in enumerate(b_u):
                inp = [None, None, None]
                arr = np.zeros((n, n), complex)
                if selfc:
                    arr[ix, iy] = box
                elif part == 0:
                    arr[ix, iy] = arr[jx, jy] = box * np.sqrt(0.5)
                else:
                    arr[ix, iy] = 1j * box * np.sqrt(0.5)
                    arr[jx, jy] = -1j * box * np.sqrt(0.5)
                inp[idx[fi]] = arr
                if fields in ("EB", "TEB"):
                    for k in (1, 2):
                        if inp[k] is None:
                            inp[k] = np.zeros((n, n), complex)
                out = op.forward(st, *inp)
                for row, (f_r, (rx, ry, _, _, rsc, rpart)) in enumerate(b_d):
                    o = out[idx[f_r]]
                    if o is not None:
                        val = o[rx, ry] / box
                        if rsc:
                            D[row, col] = val.real
                        else:
                            D[row, col] = np.sqrt(2.0) * (val.real if rpart == 0 else val.imag)
            M = D @ C_sub @ D.T + np.diag(N_diag)
            return 0.5 * np.linalg.slogdet(M)[1]

    f0 = _slogdet(0.0)
    fp = _slogdet(h)
    fm_ = _slogdet(-h)
    return (fp - 2.0 * f0 + fm_) / (h ** 2)


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_curl_mf_response_curved_vs_dense(cmb, fields):
    """Analytic curved-sky curl mean-field response R^MF_curl matches dense slogdet 2nd derivative."""
    ld, lu, Lmax = 6, 8, 6
    exp = _exp(ld, delta=50.0, fwhm=60.0, lmin=2)
    op = CurvedLensingOp(ld, lu, band=ld + lu + Lmax, epsilon=1e-12, nthreads=2)
    C = spectra.matrices(cmb, lu, response="unl")[1]
    C[:2] = 0.0
    NT, NP = exp.noise(ld)
    Ninv = np.zeros((ld + 1, 3, 3))
    for l in range(2, ld + 1):
        Ninv[l, 0, 0] = 1.0 / NT[l]
        Ninv[l, 1, 1] = Ninv[l, 2, 2] = 1.0 / NP[l]
    from hiphi.iterative.solver import _iso_inv_cov
    F = _iso_inv_cov(C, Ninv, fields)
    Rmf, _, _ = mf_response_curved(C, F, Lmax, fields, curl=True)

    lidx, midx = maps.packed_index(Lmax)
    for L_test in (2, 4):
        om = np.zeros(len(lidx), complex)
        j = np.flatnonzero((lidx == L_test) & (midx == 0))[0]
        om[j] = 1.0
        d2 = _dense_curl_d2(op, C, Ninv, fields, om, h=1e-4)
        assert np.isclose(d2, Rmf[L_test], rtol=1e-4, atol=1e-9), f"{fields} L={L_test}: {d2} vs {Rmf[L_test]}"


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_curl_mf_response_flat_vs_dense(cmb, fields):
    """Analytic flat-sky curl mean-field response matches dense slogdet 2nd derivative."""
    n, box = 8, np.radians(20.0)
    k1 = 2.0 * np.pi / box
    ld, lu, Lmax = int(np.floor(2.2 * k1)), int(np.floor(3.0 * k1)), int(np.floor(2.2 * k1))
    exp = _exp(ld, delta=50.0, fwhm=20.0, lmin=2)
    op = FlatLensingOp(n, box, ld, lu, band=ld + lu + Lmax, epsilon=1e-12, nthreads=2)
    C = spectra.matrices(cmb, lu, response="unl")[1]
    C[:2] = 0.0
    NT, NP = exp.noise(ld)
    Ninv = np.zeros((ld + 1, 3, 3))
    for l in range(2, ld + 1):
        Ninv[l, 0, 0] = 1.0 / NT[l]
        Ninv[l, 1, 1] = Ninv[l, 2, 2] = 1.0 / NP[l]
    from hiphi.iterative.solver import _iso_inv_cov
    F = _iso_inv_cov(C, Ninv, fields)
    Rmf, _, _ = mf_response_flat(op, C, F, fields, Ninv=Ninv, curl=True)

    om = np.zeros((n, n), complex)
    om[1, 1] = box * np.sqrt(0.5)
    om[n - 1, n - 1] = box * np.sqrt(0.5)
    d2 = _dense_curl_d2(op, C, Ninv, fields, om, h=1e-6)
    assert np.isclose(d2, Rmf[1, 1], rtol=1e-4, atol=1e-9), f"{fields}: {d2} vs {Rmf[1, 1]}"


# ---------------------------------------------------------------------------
# 2. Joint (phi, Omega) MAP objective / gradient FD check & curl recovery
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sky,fields", [("full", "EB"), ("full", "TEB"), ("flat", "EB"), ("flat", "TEB")])
def test_joint_curl_objective_gradient(cmb, sky, fields):
    """Joint (phi, Omega) posterior gradient matches central finite differences on curved and flat sky."""
    rng = np.random.default_rng(17)
    if sky == "full":
        ld, lu, Lmax = 32, 48, 32
        mp = MAPLensing(_exp(ld, 2.0, 20.0, lmin=10), fields, spec=cmb, Lmax=Lmax, lmax_unl=lu,
                        sky="full", band=ld + lu + Lmax, epsilon=1e-12, nthreads=2, curl=True)
        l, m = maps.packed_index(ld)
        d = mp.data(*[(rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))) * 1e-2 * (m > 0)
                      + rng.standard_normal(len(l)) * 1e-2 * (m == 0) for _ in range(3)])
        l_p, m_p = maps.packed_index(Lmax)

        def _rfield(keep, H0inv):
            a = rng.standard_normal(len(l_p)) + 1j * rng.standard_normal(len(l_p))
            a[m_p == 0] = a[m_p == 0].real
            return np.where(keep, a * np.sqrt(H0inv), 0.0)
        phi = _rfield(mp.keep, mp.H0inv)
        om = _rfield(mp.keep_curl, mp.H0inv_curl)
        dphi = _rfield(mp.keep, mp.H0inv)
        dom = _rfield(mp.keep_curl, mp.H0inv_curl)
    else:
        ld, lu, n, box = 800, 900, 48, np.radians(6.0)
        mp = MAPLensing(_exp(ld, 10.0, 2.0, lmin=30), fields, spec=cmb, Lmax=ld, lmax_unl=lu,
                        sky="flat", n=n, box=box, band=ld + lu + ld, epsilon=1e-11, nthreads=2, curl=True)
        d = mp.data(*fm.gaussian_teb(mp.C, n, box, rng=rng))

        def _rflat(keep, H0inv):
            a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            a = 0.5 * (a + np.conj(np.roll(np.flip(a, (0, 1)), 1, (0, 1))))
            return np.where(keep, a * np.sqrt(H0inv) * box, 0.0)
        phi = _rflat(mp.keep, mp.H0inv)
        om = _rflat(mp.keep_curl, mp.H0inv_curl)
        dphi = _rflat(mp.keep, mp.H0inv)
        dom = _rflat(mp.keep_curl, mp.H0inv_curl)

    h = 1e-3
    Jp = mp.evaluate((phi + h * dphi, om + h * dom), d, cg_tol=1e-10, maxiter=500)[0]
    Jm = mp.evaluate((phi - h * dphi, om - h * dom), d, cg_tol=1e-10, maxiter=500)[0]
    (Gp, Go) = mp.evaluate((phi, om), d, cg_tol=1e-10, maxiter=500)[1]
    fd = (Jp - Jm) / (2 * h)
    an = mp.dot(Gp, dphi) + mp.dot(Go, dom)
    assert abs(fd - an) < 2e-4 * abs(an)


@pytest.mark.parametrize("sky", ["flat", "full"])
def test_joint_curl_injection_and_delensed_curl(cmb, sky):
    """Joint MAP recovers injected curl and res.delensed_curl() detects curl at zero extra WF cost."""
    rng = np.random.default_rng(23)
    if sky == "flat":
        ld, lu, n, box = 900, 1200, 64, np.radians(6.0)
        exp = _exp(ld, 2.0, 3.0, lmin=30)
        mp_both = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box,
                             epsilon=1e-6, nthreads=2, curl=True)
        mp_grad = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box,
                             epsilon=1e-6, nthreads=2, curl=False)
        X0 = fm.gaussian_teb(mp_both.C, n, box, rng=rng)
        Cp = np.zeros((ld + 1, 3, 3)); Cp[:, 0, 0] = cmb["pp"][:ld + 1]
        p_in = fm.gaussian_teb(Cp, n, box, rng=rng)[0]
        o_in = fm.gaussian_teb(Cp, n, box, rng=rng)[0]
        lensed = mp_both.op.forward(mp_both.op.deflection(p_in, o_in), *X0)
        _, NP = exp.noise(ld)
        Nm = np.zeros((ld + 1, 3, 3)); Nm[:, 1, 1] = Nm[:, 2, 2] = NP
        noi = fm.gaussian_teb(Nm, n, box, rng=rng)
        e, b = lensed[1] + noi[1], lensed[2] + noi[2]
        res_b = mp_both.run(e=e, b=b, n_iter=5, cg_tol=1e-6)
        res_g = mp_grad.run(e=e, b=b, n_iter=5, cg_tol=1e-6)
        s = mp_both.keep_curl & (mp_both.op.t >= 60) & (mp_both.op.t < 600)

        def rho(a, b_):
            return np.sum(np.real(np.conj(a[s]) * b_[s])) / np.sqrt(np.sum(np.abs(a[s])**2) * np.sum(np.abs(b_[s])**2))
    else:
        ld, lu = 120, 160
        exp = _exp(ld, 2.0, 20.0, lmin=10)
        mp_both = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="full",
                             epsilon=1e-6, nthreads=2, curl=True)
        mp_grad = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="full",
                             epsilon=1e-6, nthreads=2, curl=False)
        X0 = maps.gaussian_alm(mp_both.C, lu, rng=rng)
        Cp = np.zeros((ld + 1, 3, 3)); Cp[:, 0, 0] = cmb["pp"][:ld + 1]
        p_in = maps.gaussian_alm(Cp, ld, rng=rng)[0]
        o_in = maps.gaussian_alm(Cp, ld, rng=rng)[0]
        lensed = mp_both.op.forward(mp_both.op.deflection(p_in, o_in), *X0)
        _, NP = exp.noise(ld)
        Nm = np.zeros((ld + 1, 3, 3)); Nm[:, 1, 1] = Nm[:, 2, 2] = NP
        noi = maps.gaussian_alm(Nm, ld, rng=rng)
        e, b = lensed[1] + noi[1], lensed[2] + noi[2]
        res_b = mp_both.run(e=e, b=b, n_iter=4, cg_tol=1e-6)
        res_g = mp_grad.run(e=e, b=b, n_iter=4, cg_tol=1e-6)
        lidx = maps.packed_index(ld)[0]
        sc = (lidx >= 15) & (lidx <= 100)

        def rho(a, b_):
            return hiphi.iterative.alm_dot(a * sc, b_ * sc) / np.sqrt(
                hiphi.iterative.alm_dot(a * sc, a * sc) * hiphi.iterative.alm_dot(b_ * sc, b_ * sc))

    assert res_b.Omega is not None and len(res_b.Omega) == len(res_b.phi)
    assert res_g.Omega is None
    assert rho(res_b.phi[-1], p_in) > 0.35
    assert rho(res_b.Omega[-1], o_in) > 0.35
    # Normalized curl field works
    W_c = mp_both.map_wiener(curl=True)
    om_norm = res_b.normalized(W_c, norm="kappa", field="curl")
    assert om_norm.shape == res_b.Omega[-1].shape
    # Zero-cost delensed_curl on gradient-only run detects injected curl
    dc = res_g.delensed_curl(norm="phi")
    assert rho(dc, o_in) > 0.35


# ---------------------------------------------------------------------------
# 3. Power-spectrum debiasing API (analytic model, calibrate_debias, RD-N0, MC-N1, MF bias)
# ---------------------------------------------------------------------------

def test_analytic_map_response_wiener_includes_internal_delensing(cmb):
    """Corrected map_response / map_n0 / map_wiener with it= match IterativeLensing (including internal delensing)
    and differ substantially from the unlensed-filter (unl_filter=True) or non-delensed (it=None) versions on deep EB."""
    ld, lu = 800, 1000
    exp = _exp(ld, 1.0, 3.0, lmin=30)
    camb = spectra.CambLensing(2000)
    spec = camb.spectra(gradgrad=False)
    it = hiphi.IterativeLensing(exp, "EB", n_iter=5, camb=camb, Lmax=ld, Lmax_delens=ld)
    mp = MAPLensing(exp, "EB", spec=spec, Lmax=ld, lmax_unl=lu, sky="flat", n=48, box=np.radians(6.0), nthreads=2)

    R_it = np.real(it.response())[:ld + 1]
    N0_it = np.real(it.N0(norm="kappa"))[:ld + 1]
    W_it = it.W[:ld + 1]

    R_map = mp.map_response(it=it)
    N0_map = mp.map_n0(it=it, norm="kappa")
    W_map = mp.map_wiener(it=it)
    clpp = spec["pp"][:ld + 1]
    N0_it_phi = np.real(it.N0(norm="phi"))[:ld + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        W_it_last = np.where(N0_it_phi > 0, clpp / (clpp + N0_it_phi), 0.0)
    assert np.allclose(R_map[2:], R_it[2:], rtol=1e-5)
    assert np.allclose(N0_map[2:], N0_it[2:], rtol=1e-5)
    assert np.allclose(W_map[2:], W_it_last[2:], rtol=1e-5)
    assert np.allclose(W_map[2:], W_it[2:], rtol=2e-3)

    # With it=None (un-delensed lensed covariance), R is much smaller than with it=it on deep EB
    R_qe = mp.map_response()
    assert np.all(R_map[50:600] > 1.3 * R_qe[50:600])
    # Unlensed filter (1/N_P) has much larger R than the effective delensed filter R_map
    R_unl = mp.map_response(it=it, unl_filter=True)
    assert np.all(R_unl[50:600] > 1.5 * R_map[50:600])
    # Even with unl_filter=True, map_wiener uses true N0 = N0u/R^2 (not 1/R), so stays near W_it
    W_unl = mp.map_wiener(it=it, unl_filter=True)
    assert np.all(np.abs(W_unl[50:600] - W_it[50:600]) < 0.05)


@pytest.mark.parametrize("sky", ["full", "flat"])
def test_debias_isotropic_api_and_identities(cmb, sky):
    """map_response, map_n0, map_wiener, calibrate_debias (single & paired), map_rdn0, map_mc_n1,
    empirical_response, and debiased_spectrum satisfy exact identities on curved and flat isotropic skies."""
    rng = np.random.default_rng(31)
    if sky == "full":
        ld, lu = 80, 110
        exp = _exp(ld, 10.0, 20.0, lmin=10)
        mp = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="full", epsilon=1e-6, nthreads=2)
        edges = np.array([10.0, 40.0, 75.0])
    else:
        ld, lu, n, box = 800, 1000, 48, np.radians(6.0)
        exp = _exp(ld, 6.0, 3.0, lmin=30)
        mp = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box, epsilon=1e-6, nthreads=2)
        edges = np.array([60.0, 300.0, 650.0])

    d_raw, p_in = mp.simulate(rng=rng)
    res = mp.run(*d_raw, n_iter=3, cg_tol=1e-6)
    R = mp.map_response()
    N0 = mp.map_n0(norm="kappa", edges=edges)
    W = mp.map_wiener()
    assert R.shape == (ld + 1,) and np.all(R[2:] > 0)
    assert N0.shape == (len(edges) - 1,) and np.all(N0 > 0)
    assert W.shape == (ld + 1,) and np.all((W >= 0) & (W < 1))

    # Semi-analytic RD-N0 (residual-lensed filter) returns finite positive bandpowers
    sa, sa_err = mp.rdn0(res, data=d_raw, spec_res=cmb, norm="kappa", edges=edges)
    assert sa.shape == (len(edges) - 1,) and np.all(np.isfinite(sa)) and np.all(sa > 0)
    assert np.all(sa_err == 0.0)
    # Without data, falls back to analytic map_n0
    sa0, _ = mp.rdn0(res, spec_res=cmb, norm="kappa", edges=edges, rd=False)
    with pytest.raises(ValueError, match="needs the data"):
        mp.rdn0(res, spec_res=cmb, edges=edges)
    assert np.allclose(sa0, N0)

    # Residual-filter MC-N1
    n1_0, n1_0e = mp.mc_n1(n_pairs=3, seed=2, spec_res=cmb, R=R, norm="kappa", edges=edges)
    assert n1_0.shape == (len(edges) - 1,) and np.all(np.isfinite(n1_0)) and np.all(n1_0e >= 0)

    # empirical_response & calibrate_debias recover exact known W and zero N_mc on noiseless scaled input
    if sky == "full":
        p_scaled = np.where(mp.keep, p_in * W[maps.packed_index(ld)[0]], 0.0)
    else:
        p_scaled = np.where(mp.keep, p_in * np.interp(mp.op.t, np.arange(len(W)), W), 0.0)
    emp = mp.empirical_response([p_scaled], [p_in], phis_hat_b=[p_scaled], W_ref=W, norm="kappa", edges=edges)
    assert np.allclose(emp["cal"], 1.0, rtol=1e-10)
    assert np.allclose(emp["R_pow_pair"], 1.0, rtol=1e-10)
    assert np.allclose(emp["W_cal"][int(edges[0]):int(edges[-1])], W[int(edges[0]):int(edges[-1])], rtol=1e-10)

    cal_exact = mp.calibrate_debias([p_scaled], [p_in], W_ref=W, norm="kappa", edges=edges)
    assert isinstance(cal_exact, MAPDebiasCalibration) and cal_exact.mode == "cross"
    assert np.allclose(cal_exact.N_mc, 0.0, atol=1e-20)
    assert cal_exact.C_xbar_fid is None

    # calibrate_debias on actual MAPResult sims stores C_xbar_fid and gives consistent rdn0 & debiased_spectrum
    d2, p2 = mp.simulate(rng=np.random.default_rng(32))
    res2 = mp.run(*d2, n_iter=3, cg_tol=1e-6)
    cal = mp.calibrate_debias([res, res2], [p_in, p2], spec_res=cmb, W_ref=W, norm="kappa", edges=edges)
    assert cal.C_xbar_fid is not None and np.all(cal.N_mc > 0) and np.all(np.isfinite(cal.N_mc_err))
    # Zero-mean linearity identity: average of delta_rdn0 over the calibration sims themselves is identically zero!
    drd_mean = 0.5 * (cal.delta_rdn0(res) + cal.delta_rdn0(res2))
    assert np.allclose(drd_mean, 0.0, atol=1e-12 * np.max(cal.N_mc))
    # Delegation consistency
    rd_c, rd_ce = res.rdn0(cal=cal)
    rd_c2, _ = cal.rdn0(res)
    assert np.allclose(rd_c, rd_c2) and np.allclose(rd_ce, cal.N_mc_err)
    deb_cal = res.debiased_spectrum(cal=cal)
    assert np.allclose(deb_cal, cal.debiased_spectrum(res))
    assert np.allclose(deb_cal, cal.raw_power(res) - rd_c)
    # Guardrail: passing both cal= and manual rdn0/n1 raises
    with pytest.raises(ValueError, match="not both"):
        res.debiased_spectrum(cal=cal, rdn0=sa)

    # The calibration fixes norm, edges, fsky, W, it and spec_res: conflicting arguments are refused
    for kw in (dict(norm="phi"), dict(edges=edges[:-1]), dict(fsky=0.5), dict(W=W), dict(spec_res=cmb)):
        with pytest.raises(ValueError):
            res.debiased_spectrum(cal=cal, **kw)
    with pytest.raises(ValueError):
        res.rdn0(cal=cal, norm="phi")
    assert np.allclose(res.debiased_spectrum(cal=cal, norm="kappa", edges=edges), deb_cal)
    # mf_bias=None and False both mean no mean-field subtraction, through every entry point
    assert np.allclose(res.debiased_spectrum(cal=cal, mf_bias=None), cal.debiased_spectrum(res, mf_bias=None))
    # Input checks: short W_ref, unsorted edges, fsky on an isotropic sky, mismatched pairs
    with pytest.raises(ValueError, match="W_ref"):
        mp.calibrate_debias([res], [p_in], W_ref=W[:10], edges=edges)
    with pytest.raises(ValueError, match="increasing"):
        mp.calibrate_debias([res], [p_in], W_ref=W, edges=edges[::-1])
    with pytest.raises(ValueError, match="fsky"):
        mp.calibrate_debias([res], [p_in], W_ref=W, edges=edges, fsky=0.5)
    with pytest.raises(ValueError, match="phis_hat_b"):
        mp.calibrate_debias([res, res2], [p_in, p2], phis_hat_b=[res], W_ref=W, edges=edges)
    # A calibration at an intermediate step remembers it (and warns that the delensed RD shift is unavailable)
    with pytest.warns(UserWarning, match="final step"):
        cal1 = mp.calibrate_debias([res, res2], [p_in, p2], spec_res=cmb, W_ref=W, norm="kappa", edges=edges, step=1)
    assert cal1.step == 1 and cal1.C_xbar_fid is None
    assert np.allclose(cal1.debiased_spectrum(res), cal1.raw_power(res, step=1) - cal1.N_mc)
    assert np.allclose(cal1.normalize(res), cal1.normalize(res.phi[1]))

    # Manual debiased_spectrum identity: C[phi/W] - rdn0 - n1
    deb = res.debiased_spectrum(W, rdn0=sa, n1=n1_0, norm="kappa", edges=edges)
    raw = map_power(mp, res.normalized(W, norm="kappa"), edges=edges)
    assert np.allclose(deb, raw - sa - n1_0)


def test_debias_masked_pixel_paired_cal_and_split_mf_bias(cmb):
    """Masked CurvedPixelNoise supports paired calibrate_debias (R_pow_pair + delensed RD-N0), improved
    effective-Hessian mf_noise_bias, exact split_half_mf cross-spectrum, and residual-filter MC-N1."""
    nside, ld, lu = 32, 60, 80
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, _ = hb.pix2ang(np.arange(hb.npix())).T
    mask = (np.abs(np.pi / 2.0 - th) > np.radians(20.0)).astype(float)
    wpix = 4.0 * np.pi / hb.npix()
    beam = gaussian_beam(60.0, ld, lmin=6)
    ninv_T = mask * wpix / (25.0 * spectra.ARCMIN) ** 2
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=ninv_T, beam_T=beam, fields="T", nthreads=2)
    mp = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=lu, noise=noise, mf="hybrid", epsilon=1e-6, nthreads=2)

    rng = np.random.default_rng(41)
    d1, p_in = mp.simulate(rng=rng)
    res = mp.run(*d1, n_iter=3, cg_tol=1e-6, mf_sims=4, mf_seed=9)
    assert res.mf0_split is not None and len(res.mf0_split) == 2

    edges = np.array([10.0, 30.0, 55.0])
    W = mp.map_wiener()

    # Zero-cost linear MF bias uses effective masked inverse Hessian (fsky_eff * R_eff + prior)^-1
    from hiphi.iterative.debias import _eff_hessian_inv
    mb = res.mf_noise_bias(W=W, norm="kappa", edges=edges)
    assert mb.shape == (2,) and np.all(np.isfinite(mb)) and np.all(mb >= 0)
    a, b = res.mf0_split
    dmf = _eff_hessian_inv(mp) * (a - b)
    dmf_norm = mp._per_L_divide(dmf, W) * mp._norm_scale("kappa")
    expected_mb = 0.25 * map_power(mp, dmf_norm, edges=edges) / mp.noise.fsky
    assert np.allclose(mb, expected_mb, rtol=1e-12)
    # An odd number of mean-field simulations: the halves use 2 (n // 2) of n, so their noise is rescaled by 2/3
    import dataclasses
    assert res.mf0_n == 4
    mb3 = dataclasses.replace(res, mf0_n=3).mf_noise_bias(W=W, norm="kappa", edges=edges)
    assert np.allclose(mb3, mb * 2.0 / 3.0, rtol=1e-12)

    # Exact nonlinear split-half MAP solves and cross-spectrum
    ra, rb = res.split_half_mf(d1, n_iter=3, cg_tol=1e-6)
    mb_exact = res.mf_noise_bias(W=W, res_split=(ra, rb), norm="kappa", edges=edges)
    expected_exact = 0.25 * map_power(mp, ra.normalized(W, norm="kappa") - rb.normalized(W, norm="kappa"), edges=edges) / mp.noise.fsky
    assert np.allclose(mb_exact, expected_exact, rtol=1e-12)

    # Paired calibrate_debias under mask (auto-selects mode='paired')
    d1b, _ = mp.simulate(rng=np.random.default_rng(42), phi=p_in)
    res_b = mp.run(*d1b, n_iter=3, cg_tol=1e-6, mf0=res.mf0, mf_qe=res.mf_qe)
    d2a, p2 = mp.simulate(rng=np.random.default_rng(43))
    d2b, _ = mp.simulate(rng=np.random.default_rng(44), phi=p2)
    r2a = mp.run(*d2a, n_iter=3, cg_tol=1e-6, mf0=res.mf0, mf_qe=res.mf_qe)
    r2b = mp.run(*d2b, n_iter=3, cg_tol=1e-6, mf0=res.mf0, mf_qe=res.mf_qe)
    cal = mp.calibrate_debias([res, r2a], [p_in, p2], phis_hat_b=[res_b, r2b], norm="kappa", edges=edges)
    assert cal.mode == "paired" and cal.R_pow_pair is not None and cal.R_pow_pair_err is not None
    valid = cal.R_pow_pair > 0
    assert np.any(valid)
    assert np.array_equal(np.isfinite(cal.N_mc), valid)
    assert np.array_equal(np.isfinite(cal.N_mc_err), valid)
    assert np.all(np.isnan(cal.R_pow_pair_err))  # two centered pairs cannot define leave-one-out covariances
    # Paired mode on noiseless scaled inputs recovers exact R_pow_pair = 1 and N_mc = 0
    lidx = maps.packed_index(ld)[0]
    p1_s = np.where(mp.keep, p_in * W[lidx], 0.0)
    p2_s = np.where(mp.keep, p2 * W[lidx], 0.0)
    cal_nl = mp.calibrate_debias([p1_s, p2_s], [p_in, p2], phis_hat_b=[p1_s, p2_s], W_ref=W, norm="kappa", edges=edges)
    assert cal_nl.mode == "paired" and np.allclose(cal_nl.R_pow_pair, 1.0, rtol=1e-10)
    assert np.allclose(cal_nl.N_mc, 0.0, atol=1e-20)
    rd, _ = res.rdn0(cal=cal)
    assert np.array_equal(np.isfinite(rd), valid)
    # Split-half cross-spectrum via cal.debiased_spectrum(res_split=...)
    deb_split = cal.debiased_spectrum(res, res_split=(ra, rb))
    assert np.allclose(deb_split, cal.raw_power(ra, rb) - rd, equal_nan=True)

    # Semi-analytic rdn0 without cal= raises under mask
    with pytest.raises(ValueError, match="isotropic"):
        mp.rdn0(res, data=d1, spec_res=cmb)

    # Batched residual-filter MC-N1 under mask
    n1, _ = mp.mc_n1(n_pairs=2, seed=6, spec_res=cmb, norm="kappa", edges=edges)
    assert np.all(np.isfinite(n1))

    deb_auto = res.debiased_spectrum(W, rdn0=rd, n1=n1, mf_bias="auto", norm="kappa", edges=edges)
    deb_man = res.debiased_spectrum(W, rdn0=rd, n1=n1, mf_bias=mb, norm="kappa", edges=edges)
    assert np.allclose(deb_auto, deb_man, rtol=1e-12, equal_nan=True)


def test_calibration_preserves_band_transfer(cmb):
    ld = 12
    mp = MAPLensing(_exp(ld), "T", spec=cmb, Lmax=8, lmax_unl=ld, nthreads=1)
    ell = maps.packed_index(mp.Lmax)[0]
    p = np.where(mp.keep, 1e-4, 0.0).astype(complex)
    w = np.select([ell < 4, ell < 7], [0.2, 0.8], default=0.4)
    edges = [2, 4, 7, 9]
    inp = [p, -p]
    hat = [p * w, -p * w]
    for other in (None, hat):
        cal = mp.calibrate_debias(hat, inp, phis_hat_b=other, W_ref=np.ones(mp.Lmax + 1),
                                  mode="cross", norm="phi", edges=edges)
        assert np.allclose(cal.debiased_spectrum(hat[0]), map_power(mp, p, edges=edges), atol=1e-16)


def test_varying_depth_mask_warns_without_pairs(cmb):
    """calibrate_debias warns when called without paired sims on a mask with strongly varying pixel depth."""
    n, box, ld, lu = 32, np.radians(10.0), 250, 300
    yy, xx = np.mgrid[0:n, 0:n] / n
    aniso = 0.2 + 2.0 * np.sin(np.pi * xx) ** 2 * np.sin(np.pi * yy) ** 2
    ninv_P = aniso * ((box / n) ** 2) / (15.0 * spectra.ARCMIN) ** 2
    noise = FlatPixelNoise(n, box, ld, ninv_P=ninv_P, beam_P=gaussian_beam(20.0, ld, lmin=2), fields="EB", nthreads=2)
    mp = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-6, nthreads=2)
    d, p = mp.simulate(rng=7)
    r = mp.run(*d, n_iter=2, cg_tol=1e-5)
    with pytest.warns(UserWarning, match="varying depth"):
        mp.calibrate_debias([r], [p], norm="kappa", edges=np.array([40.0, 120.0, 220.0]))


# ---------------------------------------------------------------------------
# 4. Adaptive Eisenstat-Walker CG tolerance
# ---------------------------------------------------------------------------

def test_adaptive_cg_tolerance_flat_and_masked(cmb):
    """Adaptive CG tolerance reduces total CG iterations while keeping J monotone and matching final phi."""
    rng = np.random.default_rng(51)
    # Flat EB
    ld, lu, n, box = 1200, 1500, 64, np.radians(6.0)
    exp = _exp(ld, 1.5, 3.0, lmin=30)
    mp = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box, epsilon=1e-6, nthreads=2)
    X0 = fm.gaussian_teb(mp.C, n, box, rng=rng)
    Cp = np.zeros((ld + 1, 3, 3)); Cp[:, 0, 0] = cmb["pp"][:ld + 1]
    p_in = fm.gaussian_teb(Cp, n, box, rng=rng)[0]
    lensed = mp.op.forward(mp.op.deflection(p_in), *X0)
    _, NP = exp.noise(ld)
    Nm = np.zeros((ld + 1, 3, 3)); Nm[:, 1, 1] = Nm[:, 2, 2] = NP
    noi = fm.gaussian_teb(Nm, n, box, rng=rng)
    e, b = lensed[1] + noi[1], lensed[2] + noi[2]

    r_fix = mp.run(e=e, b=b, n_iter=8, cg_tol=1e-6, grad_tol=1e-4, cg_tol_adapt=False)
    r_adp = mp.run(e=e, b=b, n_iter=8, cg_tol=1e-6, grad_tol=1e-4, cg_tol_adapt=True)
    cg_fix = sum(r["cg"] for r in r_fix.info)
    cg_adp = sum(r["cg"] for r in r_adp.info)
    assert cg_adp < cg_fix
    assert "cg_tol" in r_adp.info[-1] and r_adp.info[-1]["cg_tol"] == pytest.approx(1e-6)
    J = [r["J"] for r in r_adp.info[1:]]
    assert np.all(np.diff(J) <= 1e-6 * abs(J[0]))
    dphi = r_adp.phi[-1] - r_fix.phi[-1]
    rel = np.sqrt(mp.dot(dphi, dphi) / mp.dot(r_fix.phi[-1], r_fix.phi[-1]))
    assert rel < 1e-3


# ---------------------------------------------------------------------------
# 5. Slow simulation ensemble checks
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_slow_flat_map_debias_unbiased():
    """Deep-polarization ensemble check (1 uK' flat-sky EB, bands up to N0 ~ 10 C^phiphi) of the simulation-calibrated
    debiasing: verifies on an independent paired test ensemble BOTH that the measured noise power of phi_hat_norm
    matches the subtracted calibrated RD-N0 (within 10%) AND that the debiased spectrum recovers C_in
    within 3.5 sigma across all bands including N0 >> C^phiphi."""
    hiphi.set_nthreads(2)
    n, box = 96, np.radians(9.0)
    ld, lu, Lmax = 1200, 1500, 1200
    exp = hiphi.Experiment(delta_T=1.0, fwhm=3.0, lmin=30, lmax_T=ld, lmax_P=ld)
    camb = spectra.CambLensing(2600)
    spec = camb.spectra(gradgrad=False)
    it = hiphi.IterativeLensing(exp, "EB", n_iter=6, camb=camb, Lmax=Lmax, Lmax_delens=Lmax)
    mp = MAPLensing(exp, "EB", spec=spec, Lmax=Lmax, lmax_unl=lu, sky="flat", n=n, box=box, epsilon=1e-6, nthreads=2)

    edges = np.array([60.0, 200.0, 450.0, 700.0, 950.0, 1200.0])
    lsim = 1800
    opsim = FlatLensingOp(n, box, ld, lsim, band=ld + lsim + 1800, epsilon=1e-6, nthreads=2)
    Cu = spectra.matrices(spec, lsim, response="unl")[1]
    Cp = np.zeros((lsim + 1, 3, 3)); Cp[:, 0, 0] = spec["pp"][:lsim + 1]
    _, NP = exp.noise(ld)
    Nm = np.zeros((ld + 1, 3, 3)); Nm[:, 1, 1] = Nm[:, 2, 2] = NP
    kscale = mp._norm_scale("kappa")

    def _run_sim(seed_phi, seed_cmb):
        rp = np.random.default_rng(seed_phi)
        p_full = fm.gaussian_teb(Cp, n, box, rng=rp, nthreads=2)[0]
        p_keep = np.where(mp.keep, p_full, 0.0)
        rc = np.random.default_rng(seed_cmb)
        X0 = fm.gaussian_teb(Cu, n, box, rng=rc, nthreads=2)
        lensed = opsim.forward(opsim.deflection(p_full), *X0)
        noi = fm.gaussian_teb(Nm, n, box, rng=rc, nthreads=2)
        e = np.where(opsim.band_dat, lensed[1] + noi[1], 0.0)
        b = np.where(opsim.band_dat, lensed[2] + noi[2], 0.0)
        return p_keep, mp.run(e=e, b=b, n_iter=12, cg_tol=1e-6, grad_tol=1e-4)

    # 1. Calibrate on 20 single fiducial MAP sims
    cal_res, cal_pin = [], []
    for k in range(20):
        pk, rk = _run_sim(100 + k, 1000 + k)
        cal_pin.append(pk)
        cal_res.append(rk)
    cal = mp.calibrate_debias(cal_res, cal_pin, it=it, norm="kappa", edges=edges)

    # 2. Validate on 16 independent paired test sims (paired to measure true noise power directly!)
    cin, deb, n_meas, n_sub = [], [], [], []
    for k in range(16):
        pk, ra = _run_sim(5000 + k, 6000 + k)
        _, rb = _run_sim(5000 + k, 7000 + k)
        cin.append(map_power(mp, pk * kscale, edges=edges))
        deb.append(cal.debiased_spectrum(ra, rd=True))
        n_meas.append(0.5 * map_power(mp, cal.normalize(ra) - cal.normalize(rb), edges=edges))
        n_sub.append(cal.rdn0(ra, rd=True)[0])

    cin = np.asarray(cin)
    deb = np.asarray(deb)
    n_meas = np.asarray(n_meas)
    n_sub = np.asarray(n_sub)
    # Highest band must genuinely be noise-dominated (N0 > 5 * C_in)
    assert n_meas.mean(0)[-1] > 5.0 * cin.mean(0)[-1]
    # measured noise power of phi_hat_norm must match subtracted RD-N0
    n_ratio = n_meas.mean(0) / n_sub.mean(0)
    assert np.all((n_ratio > 0.90) & (n_ratio < 1.10)), f"Noise power / subtracted RD-N0 mismatch: {n_ratio}"
    # Debiased spectrum recovers C_in within 3.5 sigma in every band (including N0 >> C_in)
    diff = deb - cin
    se_tot = np.sqrt(diff.var(0, ddof=1) / len(diff) + cal.N_mc_err ** 2)
    z = diff.mean(0) / se_tot
    assert np.all(np.abs(z) < 3.5), f"Debiased MAP bias/SE out of range: z={z}, n_ratio={n_ratio}"


@pytest.mark.slow
def test_slow_joint_curl_null_test(cmb):
    """Ensemble null test: joint MAP curl estimate has zero mean and zero cross-correlation with phi_in
    on lensing-only simulations."""
    hiphi.set_nthreads(2)
    n, box, ld, lu, Lmax = 64, np.radians(6.0), 900, 1100, 900
    exp = hiphi.Experiment(delta_T=2.0, fwhm=3.0, lmin=30, lmax_T=ld, lmax_P=ld)
    mp = MAPLensing(exp, "EB", spec=cmb, Lmax=Lmax, lmax_unl=lu, sky="flat", n=n, box=box,
                    epsilon=1e-6, nthreads=2, curl=True)
    edges = np.array([80.0, 300.0, 650.0])
    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = cmb["pp"][:Lmax + 1]
    _, NP = exp.noise(ld)
    Nm = np.zeros((ld + 1, 3, 3)); Nm[:, 1, 1] = Nm[:, 2, 2] = NP
    cross = []
    for k in range(8):
        rng = np.random.default_rng(1200 + k)
        X0 = fm.gaussian_teb(Cu, n, box, rng=rng, nthreads=2)
        p_in = fm.gaussian_teb(Cp, n, box, rng=rng, nthreads=2)[0]
        lensed = mp.op.forward(mp.op.deflection(p_in), *X0)
        noi = fm.gaussian_teb(Nm, n, box, rng=rng, nthreads=2)
        res = mp.run(e=lensed[1] + noi[1], b=lensed[2] + noi[2], n_iter=6, cg_tol=1e-6)
        cross.append(map_power(mp, res.Omega[-1], p_in, edges=edges))
    arr = np.array(cross)
    z = arr.mean(0) / (arr.std(0, ddof=1) / np.sqrt(len(arr)))
    assert np.all(np.abs(z) < 3.5), f"Curl null test z-scores: {z}"


def test_debias_input_checks_and_curl_callback(cmb):
    """Flat-sky band powers need edges (as band_power); a precomputed mean field must match curl=; the callback of a
    curl run gets (phi, Omega), which init= accepts to continue the run."""
    mp = MAPLensing(_exp(600, delta=3.0), "T", spec=cmb, Lmax=600, lmax_unl=800, sky="flat", n=48,
                    box=np.radians(6.0), curl=True, nthreads=2)
    phi = mp._zero_phi()
    with pytest.raises(ValueError, match="band edges"):
        map_power(mp, phi)
    assert np.array_equal(band_centers(mp, [50, 300, 600]), mp.band_power(phi, edges=[50, 300, 600])[0])
    with pytest.raises(ValueError, match="curl=True"):
        mp._check_mf_layout(phi, "mf0")
    data, _ = mp.simulate(rng=3)
    seen = []
    res = mp.run(*data, n_iter=2, callback=lambda x, info: seen.append(x) or True)
    assert len(seen) == 1 and isinstance(seen[0], tuple) and len(seen[0]) == 2
    assert seen[0][0] is res.phi[-1] and seen[0][1] is res.Omega[-1]
    res2 = mp.run(*data, n_iter=1, init=seen[0])
    assert len(res2.phi) == len(res2.Omega)


def test_delta_rdn0_feedback_and_quadratic_scaling(cmb):
    """Updated delta_rdn0 uses zero-centered quadratic N0u and analytic fixed-W delensing feedback 1 / (1 - M_b)."""
    from types import SimpleNamespace
    ld, lu, n, box = 600, 750, 48, np.radians(8.0)
    edges = np.array([60.0, 250.0, 500.0])

    # Deep EB with IterativeLensing has feedback gain > 1; T has feedback gain ~ 1; without it/spec_res gain == 1
    camb = spectra.CambLensing(1500)
    spec = camb.spectra(gradgrad=False)
    exp_eb = _exp(ld, delta=1.0, fwhm=3.0, lmin=30)
    it_eb = hiphi.IterativeLensing(exp_eb, "EB", n_iter=4, camb=camb, Lmax=ld, Lmax_delens=ld)
    mp_eb = MAPLensing(exp_eb, "EB", spec=spec, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box,
                       epsilon=1e-6, nthreads=2)
    sims, pins = [], []
    for k in range(3):
        d_k, p_k = mp_eb.simulate(rng=70 + k)
        sims.append(mp_eb.run(*d_k, n_iter=3, cg_tol=1e-5))
        pins.append(p_k)
    cal_it = mp_eb.calibrate_debias(sims, pins, it=it_eb, norm="kappa", edges=edges)
    cal_noit = mp_eb.calibrate_debias(sims, pins, norm="kappa", edges=edges)
    assert np.all(cal_it._rd_cache["feedback_gain"] > 1.1)
    assert np.allclose(cal_noit._rd_cache["feedback_gain"], 1.0)
    # Exact zero-mean calibration identity holds to machine precision
    assert np.allclose(np.mean([cal_it.delta_rdn0(s) for s in sims], axis=0), 0.0, atol=1e-12 * np.max(cal_it.N_mc))

    # Uniformly rescaling both xwf and xbar by sqrt(s) scales N0u quadratically (as s^2, not linear 2s - 1)
    s_fac = 1.5
    s0 = sims[0]
    s_scaled = SimpleNamespace(solver=mp_eb, phi=s0.phi,
                               xbar=np.sqrt(s_fac) * s0.xbar, xwf=np.sqrt(s_fac) * s0.xwf)
    rc = cal_noit._rd_cache
    n0_s0 = cal_noit.delta_rdn0(s0) / rc["scale_rd"] + rc["n0_cal_mean"]
    n0_s1 = cal_noit.delta_rdn0(s_scaled) / rc["scale_rd"] + rc["n0_cal_mean"]
    assert np.allclose(n0_s1, (s_fac ** 2) * n0_s0, rtol=1e-12)

    # Temperature has negligible delensing feedback (gain ~ 1.0)
    exp_t = _exp(ld, delta=5.0, fwhm=3.0, lmin=30)
    it_t = hiphi.IterativeLensing(exp_t, "T", n_iter=2, camb=camb, Lmax=ld, Lmax_delens=ld)
    mp_t = MAPLensing(exp_t, "T", spec=spec, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box,
                      epsilon=1e-6, nthreads=2)
    dt, pt = mp_t.simulate(rng=80)
    rt = mp_t.run(*dt, n_iter=2, cg_tol=1e-5)
    dt2, pt2 = mp_t.simulate(rng=81)
    rt2 = mp_t.run(*dt2, n_iter=2, cg_tol=1e-5)
    cal_t = mp_t.calibrate_debias([rt, rt2], [pt, pt2], it=it_t, norm="kappa", edges=edges)
    assert np.allclose(cal_t._rd_cache["feedback_gain"], 1.0, atol=1e-2)


@pytest.mark.medium
def test_calibration_jackknife_covariance_matches_refit(cmb):
    """Fast algebraic delete-one jackknife covariance matches brute-force leave-one-out refits of calibrate_debias
    to machine precision (rd=False) and a few percent (rd=True), in isotropic cross and masked paired modes."""
    # 1. Isotropic cross mode (flat EB, single & paired)
    ld, lu, n, box = 500, 600, 48, np.radians(8.0)
    edges = np.array([60.0, 220.0, 440.0])
    mp = MAPLensing(_exp(ld, delta=6.0, fwhm=4.0, lmin=30), "EB", spec=cmb, Lmax=ld, lmax_unl=lu,
                    sky="flat", n=n, box=box, epsilon=1e-6, nthreads=2)
    sims_a, sims_b, pins = [], [], []
    for k in range(10):
        da, pk = mp.simulate(rng=200 + k)
        db, _ = mp.simulate(rng=300 + k, phi=pk)
        sims_a.append(mp.run(*da, n_iter=2, cg_tol=1e-5))
        sims_b.append(mp.run(*db, n_iter=2, cg_tol=1e-5))
        pins.append(pk)
    dt, _ = mp.simulate(rng=400)
    res_t = mp.run(*dt, n_iter=2, cg_tol=1e-5)

    for sb in (None, sims_b):
        cal = mp.calibrate_debias(sims_a, pins, phis_hat_b=sb, spec_res=cmb, norm="kappa", edges=edges)
        for rd in (False, True):
            cov = cal.calibration_covariance(res_t, rd=rd)
            err = cal.calibration_error(res_t, rd=rd)
            assert cov.shape == (2, 2) and np.allclose(cov, cov.T)
            assert np.all(np.linalg.eigvalsh(cov) >= -1e-20 * np.max(np.diag(cov)))
            assert np.allclose(err, np.sqrt(np.diag(cov)))
            # Brute-force leave-one-out refit
            debs = []
            for k in range(len(sims_a)):
                ck = mp.calibrate_debias([sims_a[j] for j in range(len(sims_a)) if j != k],
                                         [pins[j] for j in range(len(pins)) if j != k],
                                         phis_hat_b=None if sb is None else [sb[j] for j in range(len(sb)) if j != k],
                                         spec_res=cmb, norm="kappa", edges=edges)
                debs.append(ck.debiased_spectrum(res_t, rd=rd))
            arr = np.asarray(debs)
            df = arr - arr.mean(0)
            cov_bf = ((len(sims_a) - 1.0) / len(sims_a)) * (df.T @ df)
            if not rd:
                assert np.allclose(cov, cov_bf, rtol=1e-11, atol=1e-25)
            else:
                assert np.allclose(err, np.sqrt(np.diag(cov_bf)), rtol=0.15)
        # res=None evaluates fiducial covariance cleanly
        cov_fid = cal.calibration_covariance(rd=False)
        assert cov_fid.shape == (2, 2) and np.all(np.isfinite(cov_fid))

    # 2. Masked paired mode (synthetic high-S/N maps with constant mean-field offset + noise to guarantee R_lo > 0)
    yy, xx = np.mgrid[0:n, 0:n] / n
    mask = (np.hypot(xx - 0.5, yy - 0.5) < 0.4).astype(float)
    depth = 0.5 + xx
    ninv_P = mask * depth * ((box / n) ** 2) / (10.0 * spectra.ARCMIN) ** 2
    noise = FlatPixelNoise(n, box, ld, ninv_P=ninv_P, beam_P=gaussian_beam(6.0, ld, lmin=30),
                           fields="EB", nthreads=2)
    mpm = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-6, nthreads=2)
    rng = np.random.default_rng(505)
    Cp = np.zeros((ld + 1, 3, 3)); Cp[:, 0, 0] = cmb["pp"][:ld + 1]
    W_unit = np.ones(ld + 1)
    mu = np.where(mpm.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0] * 0.4, 0.0)
    mp_a, mp_b, mp_in = [], [], []
    for _ in range(5):
        p_in = np.where(mpm.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0.0)
        na = np.where(mpm.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0] * 0.3, 0.0)
        nb = np.where(mpm.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0] * 0.3, 0.0)
        mp_a.append(mu + 0.7 * p_in + na)
        mp_b.append(mu + 0.7 * p_in + nb)
        mp_in.append(p_in)
    p_test = mu + 0.7 * np.where(mpm.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0.0)
    p_test_b = 0.7 * np.where(mpm.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0.0)
    calm = mpm.calibrate_debias(mp_a, mp_in, phis_hat_b=mp_b, W_ref=W_unit, norm="kappa", edges=edges, mode="paired")
    for rs in (None, (p_test, p_test_b)):
        cov_m = calm.calibration_covariance(p_test, rd=False, res_split=rs)
        debs_m = []
        for k in range(5):
            ck = mpm.calibrate_debias([mp_a[j] for j in range(5) if j != k],
                                      [mp_in[j] for j in range(5) if j != k],
                                      phis_hat_b=[mp_b[j] for j in range(5) if j != k],
                                      W_ref=W_unit, norm="kappa", edges=edges, mode="paired")
            debs_m.append(ck.debiased_spectrum(p_test, rd=False, res_split=rs))
        arr_m = np.asarray(debs_m)
        df_m = arr_m - arr_m.mean(0)
        cov_m_bf = (4.0 / 5.0) * (df_m.T @ df_m)
        assert np.allclose(cov_m, cov_m_bf, rtol=1e-11, atol=1e-25)
    # Only 2 masked pairs -> delete-one centered covariance is undefined (returns NaN)
    calm2 = mpm.calibrate_debias(mp_a[:2], mp_in[:2], phis_hat_b=mp_b[:2], W_ref=W_unit,
                                 norm="kappa", edges=edges, mode="paired")
    assert np.all(np.isnan(calm2.calibration_covariance(p_test, rd=False)))


@pytest.mark.slow
def test_slow_masked_flat_paired_debias_unbiased():
    """Masked varying-depth FlatPixelNoise EB ensemble: verifies paired-mode calibration (`R_pow_pair`,
    `mean_power`, `calibration_covariance`) recovers C_in unbiasedly on independent paired test maps."""
    hiphi.set_nthreads(2)
    n, box, ld, lu = 64, np.radians(10.0), 600, 750
    spec = spectra.camb_spectra(1500)
    yy, xx = np.mgrid[0:n, 0:n] / n
    r = np.hypot(xx - 0.5, yy - 0.5)
    mask = np.where(r <= 0.34, 1.0,
                    np.where(r < 0.46, 0.5 * (1.0 + np.cos(np.pi * (r - 0.34) / 0.12)), 0.0))
    depth = 0.4 + 1.6 * (0.5 * (1.0 + np.sin(2.0 * np.pi * xx) * np.cos(np.pi * (yy - 0.5))))
    ninv_P = mask * depth * ((box / n) ** 2) / (3.0 * np.sqrt(2.0) * spectra.ARCMIN) ** 2
    noise = FlatPixelNoise(n, box, ld, ninv_P=ninv_P, beam_P=gaussian_beam(6.0, ld, lmin=30),
                           fields="EB", nthreads=2)
    mp = MAPLensing(spec=spec, Lmax=ld, lmax_unl=lu, noise=noise, mf="hybrid", epsilon=1e-6, nthreads=2)
    edges = np.array([60.0, 200.0, 420.0])
    kscale = mp._norm_scale("kappa")
    Cp = np.zeros((ld + 1, 3, 3)); Cp[:, 0, 0] = spec["pp"][:ld + 1]

    d0, _ = mp.simulate(rng=900)
    r0 = mp.run(*d0, n_iter=2, cg_tol=1e-6, mf_sims=8, mf_seed=77)

    def _pair(sp, sa, sb):
        p = np.where(mp.keep, fm.gaussian_teb(Cp, n, box, rng=np.random.default_rng(sp),
                                              shift=mp.op.shift, nthreads=2)[0], 0.0)
        da, _ = mp.simulate(rng=sa, phi=p)
        db, _ = mp.simulate(rng=sb, phi=p)
        return p, mp.run(*da, n_iter=6, cg_tol=1e-6, grad_tol=1e-4, mf0=r0.mf0, mf_qe=r0.mf_qe), \
               mp.run(*db, n_iter=6, cg_tol=1e-6, grad_tol=1e-4, mf0=r0.mf0, mf_qe=r0.mf_qe)

    ca, cb, cp = [], [], []
    for k in range(12):
        pk, ra, rb = _pair(100 + k, 200 + k, 300 + k)
        cp.append(pk); ca.append(ra); cb.append(rb)
    cal = mp.calibrate_debias(ca, cp, phis_hat_b=cb, norm="kappa", edges=edges, mode="paired")
    assert np.all(cal.R_pow_pair > 0)

    cin, deb, n_meas = [], [], []
    for k in range(8):
        pk, ra, rb = _pair(500 + k, 600 + k, 700 + k)
        cin.append(map_power(mp, pk * kscale, edges=edges))
        deb.append(0.5 * (cal.debiased_spectrum(ra, rd=True) + cal.debiased_spectrum(rb, rd=True)))
        n_meas.append(0.5 * map_power(mp, cal.normalize(ra) - cal.normalize(rb), edges=edges) / cal.R_pow_pair)
    cin, deb, n_meas = np.asarray(cin), np.asarray(deb), np.asarray(n_meas)
    cov_cal = cal.calibration_covariance(ra, rd=True)
    assert np.all(np.isfinite(cov_cal)) and np.all(np.linalg.eigvalsh(cov_cal) >= -1e-20 * np.max(np.diag(cov_cal)))
    n_ratio = cal.N_mc / n_meas.mean(0)
    assert np.all((n_ratio > 0.85) & (n_ratio < 1.15))
    diff = deb - cin
    se = np.sqrt(diff.var(0, ddof=1) / len(diff) + np.diag(cov_cal))
    z = diff.mean(0) / se
    assert np.all(np.abs(z) < 3.5), f"Masked paired debias z={z}, n_ratio={n_ratio}"


@pytest.mark.medium
def test_debias_guards():
    """Data outside the cuts do not enter the semi-analytic RD-N0; simulations and MC N1 with lenses beyond Lmax; the
    mean-field noise of matched calibrations is subtracted once."""
    from hiphi.iterative.solver import MAPResult
    cam = spectra.CambLensing(2700)
    s = cam.spectra(gradgrad=False)
    exp = _exp(200, 5.0, 10.0, lmin=65)
    mp = MAPLensing(exp, "EB", spec=s, Lmax=200, lmax_unl=400, sky="full", nthreads=2)
    it = mp.forecast(n_iter=2, camb=cam)
    edges = np.array([10.0, 60.0, 120.0, 201.0])
    (_, e, b), p = mp.simulate(rng=1, lmax_sim=2000, Lmax_sim=1500)          # B modes at l < 200 come from E at l ~ 1000
    assert p.shape == mp.keep.shape
    low = maps.packed_index(200)[0] < 65
    r = [mp.rdn0(data=(None, np.where(low, f * e, e), np.where(low, f * b, b)), it=it, edges=edges)[0] for f in (0, 1, 5)]
    assert np.allclose(r[0], r[1], rtol=1e-12) and np.allclose(r[2], r[1], rtol=1e-12)
    assert np.allclose(r[1], mp.map_n0(it=it, edges=edges), rtol=0.1)                  # both kappa by default
    n1, err = mp.mc_n1(n_pairs=30, it=it, edges=edges, seed=4)
    n1a = np.array([np.average(it.N1()[int(a):int(c)], weights=2 * np.arange(a, c) + 1) for a, c in itertools.pairwise(edges)])
    assert np.all(np.abs(n1 - n1a) < 4 * err + 0.03 * n1a), (n1 / n1a, err / n1a)
    for kw, m in ((dict(Lmax_sim=100), "Lmax_sim"), (dict(phi=p, Lmax_sim=400), "given phi")):
        with pytest.raises(ValueError, match=m):
            mp.simulate(rng=1, **kw)
    with pytest.raises(ValueError, match="spec_lmax"):
        hiphi.IterativeLensing(exp, "EB", camb=cam, spec_lmax=3000)
    # mean-field noise with a calibration of the same kind, and one known to have none
    rng = np.random.default_rng(2)
    mk = lambda split: MAPResult(phi=[0.5 * p, 0.5 * p + 1e-3 * rng.standard_normal(p.shape) * p], xwf=None, xbar=None,
                                 solver=mp, mf0_split=(mp.prior * p, -mp.prior * p) if split else None, mf0_n=4)
    data = mk(True)
    for split in (True, False):
        cal = mp.calibrate_debias([mk(split), mk(split)], [p, p], it=it, edges=edges)
        d = cal.debiased_spectrum(data, rd=False) - cal.debiased_spectrum(data, rd=False, mf_bias=False)
        assert np.all(d == 0) if split else np.all(d < 0), (split, d)
