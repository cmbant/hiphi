"""Tests for MAP power-spectrum debiasing, joint gradient+curl MAP, and adaptive CG tolerance."""
import numpy as np
import pytest
import ducc0

import qebias as qb
from qebias import maps, spectra
from qebias.flatsky import maps as fm
from qebias.iterative import (
    CurvedLensingOp, CurvedPixelNoise, FlatLensingOp, MAPLensing,
    band_centers, bin_spectrum, empirical_response, gaussian_beam,
    grad_qd_pair, map_mc_n1, map_power, map_rdn0, map_response, map_wiener,
    mf_noise_bias, mf_response_curved, mf_response_flat,
)
from qebias.iterative.wiener import FIELDS


def _exp(ld, delta=2.0, fwhm=2.0, lmin=2):
    return qb.Experiment(delta_T=delta, fwhm=fwhm, lmin=lmin, lmax_T=ld, lmax_P=ld)


# ---------------------------------------------------------------------------
# 1. Analytic curl mean-field response vs exact dense slogdet second derivatives
# ---------------------------------------------------------------------------

def _dense_curl_d2(op, C, Ninv, fields, omega_dir, h=1e-4):
    """Exact d^2/dt^2 [0.5 log det (D(t*omega_dir) C D^T + N)] at t = 0 via finite differences."""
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
            st = op.deflection(np.zeros_like(omega_dir), t * omega_dir)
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
        from qebias.iterative.wiener import PerMode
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
            st = op.deflection(np.zeros_like(omega_dir), t * omega_dir)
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
    from qebias.iterative.solver import _iso_inv_cov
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
    from qebias.iterative.solver import _iso_inv_cov
    F = _iso_inv_cov(C, Ninv, fields)
    Rmf, _, _ = mf_response_flat(op, C, F, fields, Ninv=Ninv, curl=True)

    om = np.zeros((n, n), complex)
    om[1, 1] = box * np.sqrt(0.5)
    om[n - 1, n - 1] = box * np.sqrt(0.5)
    d2 = _dense_curl_d2(op, C, Ninv, fields, om, h=1e-6)
    assert np.isclose(d2, Rmf[1, 1], rtol=1e-4, atol=1e-9), f"{fields}: {d2} vs {Rmf[1, 1]}"


# ---------------------------------------------------------------------------
# 2. Joint (phi, omega) MAP objective / gradient FD check & curl recovery
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sky,fields", [("full", "EB"), ("full", "TEB"), ("flat", "EB"), ("flat", "TEB")])
def test_joint_curl_objective_gradient(cmb, sky, fields):
    """Joint (phi, omega) posterior gradient matches central finite differences on curved and flat sky."""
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
            return qb.iterative.alm_dot(a * sc, b_ * sc) / np.sqrt(
                qb.iterative.alm_dot(a * sc, a * sc) * qb.iterative.alm_dot(b_ * sc, b_ * sc))

    assert res_b.omega is not None and len(res_b.omega) == len(res_b.phi)
    assert res_g.omega is None
    assert rho(res_b.phi[-1], p_in) > 0.35
    assert rho(res_b.omega[-1], o_in) > 0.35
    # Normalized curl field works
    W_c = mp_both.map_wiener(curl=True)
    om_norm = res_b.normalized(W_c, norm="kappa", field="curl")
    assert om_norm.shape == res_b.omega[-1].shape
    # Zero-cost delensed_curl on gradient-only run detects injected curl
    dc = res_g.delensed_curl()
    assert rho(dc, o_in) > 0.35


# ---------------------------------------------------------------------------
# 3. Power-spectrum debiasing API (RD-N0, MC-N1, empirical response, MF bias)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sky", ["full", "flat"])
def test_debias_isotropic_api_and_identities(cmb, sky):
    """map_response, map_wiener, map_rdn0 (all 4 methods), map_mc_n1, empirical_response, and debiased_spectrum
    satisfy exact identities on curved and flat isotropic skies."""
    rng = np.random.default_rng(31)
    if sky == "full":
        ld, lu = 80, 110
        exp = _exp(ld, 10.0, 20.0, lmin=10)
        mp = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="full", epsilon=1e-6, nthreads=2)
        edges = np.array([10.0, 40.0, 75.0])
        X0 = maps.gaussian_alm(mp.C, lu, rng=rng)
        Cp = np.zeros((ld + 1, 3, 3)); Cp[:, 0, 0] = cmb["pp"][:ld + 1]
        p_in = maps.gaussian_alm(Cp, ld, rng=rng)[0]
        lensed = mp.op.forward(mp.op.deflection(p_in), *X0)
        _, NP = exp.noise(ld)
        Nm = np.zeros((ld + 1, 3, 3)); Nm[:, 1, 1] = Nm[:, 2, 2] = NP
        noi = maps.gaussian_alm(Nm, ld, rng=rng)
        d_raw = (None, lensed[1] + noi[1], lensed[2] + noi[2])
    else:
        ld, lu, n, box = 800, 1000, 48, np.radians(6.0)
        exp = _exp(ld, 6.0, 3.0, lmin=30)
        mp = MAPLensing(exp, "EB", spec=cmb, Lmax=ld, lmax_unl=lu, sky="flat", n=n, box=box, epsilon=1e-6, nthreads=2)
        edges = np.array([60.0, 300.0, 650.0])
        X0 = fm.gaussian_teb(mp.C, n, box, rng=rng)
        Cp = np.zeros((ld + 1, 3, 3)); Cp[:, 0, 0] = cmb["pp"][:ld + 1]
        p_in = fm.gaussian_teb(Cp, n, box, rng=rng)[0]
        lensed = mp.op.forward(mp.op.deflection(p_in), *X0)
        _, NP = exp.noise(ld)
        Nm = np.zeros((ld + 1, 3, 3)); Nm[:, 1, 1] = Nm[:, 2, 2] = NP
        noi = fm.gaussian_teb(Nm, n, box, rng=rng)
        d_raw = (None, np.where(mp.op.band_dat, lensed[1] + noi[1], 0.0),
                 np.where(mp.op.band_dat, lensed[2] + noi[2], 0.0))

    res = mp.run(e=d_raw[1], b=d_raw[2], n_iter=3, cg_tol=1e-6)
    R = mp.map_response()
    W = mp.map_wiener()
    assert R.shape == (ld + 1,) and np.all(R[2:] > 0)
    assert W.shape == (ld + 1,) and np.all((W >= 0) & (W < 1))

    # All 4 RD-N0 methods return finite positive bandpowers of matching shape
    sa, sa_err = mp.rdn0(res, data=d_raw, method="semi_analytic", cl_res=mp.C, R=R, norm="kappa", edges=edges)
    dec, dec_err = mp.rdn0(res, data=d_raw, n_pairs=3, seed=1, method="decoupled", cl_res=mp.C, R=R, norm="kappa", edges=edges)
    mc, mc_err = mp.rdn0(res, n_pairs=3, seed=1, method="mc", cl_res=mp.C, R=R, norm="kappa", edges=edges)
    fp, fp_err = mp.rdn0(res, data=d_raw, n_pairs=3, seed=1, method="fixed_phi", cl_res=mp.C, R=R, norm="kappa", edges=edges)
    for arr in (sa, dec, mc, fp):
        assert arr.shape == (len(edges) - 1,) and np.all(np.isfinite(arr)) and np.all(arr > 0)
    assert np.all(sa_err == 0.0) and np.all(dec_err > 0) and np.all(mc_err > 0)
    # Deterministic with same seed and result delegating method matches
    dec2, _ = res.rdn0(data=d_raw, n_pairs=3, seed=1, method="decoupled", cl_res=mp.C, R=R, norm="kappa", edges=edges)
    assert np.allclose(dec, dec2)

    # MC-N1 at phi=0 and fixed phi_delens
    n1_0, n1_0e = mp.mc_n1(n_pairs=3, seed=2, R=R, norm="kappa", edges=edges)
    n1_p, _ = mp.mc_n1(n_pairs=2, seed=2, phi_delens=res.phi[-1], R=R, norm="kappa", edges=edges)
    assert n1_0.shape == (len(edges) - 1,) and np.all(np.isfinite(n1_0)) and np.all(n1_0e >= 0)
    assert n1_p.shape == (len(edges) - 1,) and np.all(np.isfinite(n1_p))

    # empirical_response recovers exact known W on noiseless scaled input
    if sky == "full":
        p_scaled = np.where(mp.keep, p_in * W[maps.packed_index(ld)[0]], 0.0)
    else:
        p_scaled = np.where(mp.keep, p_in * np.interp(mp.op.t, np.arange(len(W)), W), 0.0)
    emp = mp.empirical_response([p_scaled], [p_in], W_ref=W, norm="kappa", edges=edges)
    assert np.allclose(emp["cal"], 1.0, rtol=1e-10)
    assert np.allclose(emp["W_cal"][int(edges[0]):int(edges[-1])], W[int(edges[0]):int(edges[-1])], rtol=1e-10)

    # debiased_spectrum identity: C[phi/W] - rdn0 - n1
    deb = res.debiased_spectrum(W, rdn0=dec, n1=n1_0, norm="kappa", edges=edges)
    raw = map_power(mp, res.normalized(W, norm="kappa"), edges=edges)
    assert np.allclose(deb, raw - dec - n1_0)


def test_debias_masked_pixel_and_split_mf_bias(cmb):
    """Masked CurvedPixelNoise supports split-half mf_noise_bias, decoupled RD-N0, batched MC-N1, and
    debiased_spectrum(mf_bias='auto')."""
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
    X0 = maps.gaussian_alm(mp.C, lu, rng=rng)
    Cp = np.zeros((ld + 1, 3, 3)); Cp[:, 0, 0] = cmb["pp"][:ld + 1]
    p_in = maps.gaussian_alm(Cp, ld, rng=rng)[0]
    Tl = mp.op.forward(mp.op.deflection(p_in), *X0)[0]
    t_obs = noise.signal_to_data(Tl[None])[0] + noise.simulate_noise(rng)[0]

    res = mp.run(t=t_obs, n_iter=3, cg_tol=1e-6, mf_sims=4, mf_seed=9)
    assert res.mf0_split is not None and len(res.mf0_split) == 2

    edges = np.array([10.0, 30.0, 55.0])
    R = mp.map_response()
    W = mp.map_wiener()

    # Exact split-half MF bias identity: 0.25 * C[(a - b) / (C^-1 + R_F) / W] / fsky
    mb = res.mf_noise_bias(W=W, norm="kappa", edges=edges)
    assert mb.shape == (2,) and np.all(np.isfinite(mb)) and np.all(mb >= 0)
    a, b = res.mf0_split
    dmf = mp.H0inv * (a - b)
    dmf_norm = mp._per_L_divide(dmf, W) * mp._norm_scale("kappa")
    expected_mb = 0.25 * map_power(mp, dmf_norm, edges=edges) / mp.noise.fsky
    assert np.allclose(mb, expected_mb, rtol=1e-12)

    # Decoupled RD-N0 & batched MC-N1 under mask
    rd, rd_e = res.rdn0(data=(t_obs,), n_pairs=2, seed=5, method="decoupled", cl_res=mp.C, R=R, norm="kappa", edges=edges)
    n1, n1_e = mp.mc_n1(n_pairs=2, seed=6, R=R, norm="kappa", edges=edges)
    assert np.all(np.isfinite(rd)) and np.all(rd > 0) and np.all(np.isfinite(n1))
    # rdn0 needs the residual-lensed spectra of the simulations
    with pytest.raises(ValueError, match="residual-lensed"):
        res.rdn0(data=(t_obs,), n_pairs=1)
    # semi_analytic raises under mask
    with pytest.raises(ValueError, match="isotropic"):
        mp.rdn0(res, data=(t_obs,), method="semi_analytic", cl_res=mp.C)

    deb_auto = res.debiased_spectrum(W, rdn0=rd, n1=n1, mf_bias="auto", norm="kappa", edges=edges)
    deb_man = res.debiased_spectrum(W, rdn0=rd, n1=n1, mf_bias=mb, norm="kappa", edges=edges)
    assert np.allclose(deb_auto, deb_man, rtol=1e-12)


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
@pytest.mark.xfail(strict=False, reason="the analytic W / R normalization of the experimental debiasing is not "
                   "consistent where N0 >~ C^phiphi (being reworked); this 10-simulation check passed only by chance")
def test_slow_flat_map_debias_unbiased():
    """Ensemble check on flat-sky isotropic EB: debiased MAP spectrum recovers input C_L^kk within ~3 sigma."""
    qb.set_nthreads(2)
    n, box = 96, np.radians(8.0)
    ld, lu, Lmax = 1200, 1500, 1200
    exp = qb.Experiment(delta_T=1.5, fwhm=3.5, lmin=30, lmax_T=ld, lmax_P=ld)
    camb = spectra.CambLensing(2600)
    spec = camb.spectra(gradgrad=False)
    it = qb.IterativeLensing(exp, "EB", n_iter=5, camb=camb, Lmax=Lmax, Lmax_delens=Lmax)
    mp = MAPLensing(exp, "EB", spec=spec, Lmax=Lmax, lmax_unl=lu, sky="flat", n=n, box=box, epsilon=1e-6, nthreads=2)

    edges = np.array([60.0, 240.0, 500.0, 850.0])
    W_it = it.W[:Lmax + 1]
    R_map = mp.map_response(it=it)
    n1_mc, _ = mp.mc_n1(n_pairs=16, seed=80, it=it, R=R_map, norm="kappa", edges=edges)

    lsim = 1800
    opsim = FlatLensingOp(n, box, ld, lsim, band=ld + lsim, epsilon=1e-6, nthreads=2)
    Cu = spectra.matrices(spec, lsim, response="unl")[1]
    Cp = np.zeros((lsim + 1, 3, 3)); Cp[:, 0, 0] = spec["pp"][:lsim + 1]
    _, NP = exp.noise(ld)
    Nm = np.zeros((ld + 1, 3, 3)); Nm[:, 1, 1] = Nm[:, 2, 2] = NP
    kscale = mp._norm_scale("kappa")

    cin, deb = [], []
    for k in range(10):
        rng = np.random.default_rng(900 + k)
        X0 = fm.gaussian_teb(Cu, n, box, rng=rng, nthreads=2)
        p_in = fm.gaussian_teb(Cp, n, box, rng=rng, nthreads=2)[0]
        lensed = opsim.forward(opsim.deflection(p_in), *X0)
        noi = fm.gaussian_teb(Nm, n, box, rng=rng, nthreads=2)
        d_raw = (None, np.where(opsim.band_dat, lensed[1] + noi[1], 0.0),
                 np.where(opsim.band_dat, lensed[2] + noi[2], 0.0))
        res = mp.run(e=d_raw[1], b=d_raw[2], n_iter=14, cg_tol=1e-6, grad_tol=1e-3)
        cin.append(map_power(mp, np.where(mp.keep, p_in * kscale, 0.0), edges=edges))
        rd, _ = mp.rdn0(res, data=d_raw, n_pairs=4, seed=5000 + 20 * k, method="decoupled",
                        it=it, R=R_map, norm="kappa", edges=edges)
        deb.append(res.debiased_spectrum(W_it, rdn0=rd, n1=n1_mc, norm="kappa", edges=edges))

    diff = np.array(deb) - np.array(cin)
    z = diff.mean(0) / (diff.std(0, ddof=1) / np.sqrt(len(diff)))
    assert np.all(np.abs(z) < 3.5), f"Debiased MAP bias/SE out of range: {z}"


@pytest.mark.slow
def test_slow_joint_curl_null_test(cmb):
    """Ensemble null test: joint MAP curl estimate has zero mean and zero cross-correlation with phi_in
    on lensing-only simulations."""
    qb.set_nthreads(2)
    n, box, ld, lu, Lmax = 64, np.radians(6.0), 900, 1100, 900
    exp = qb.Experiment(delta_T=2.0, fwhm=3.0, lmin=30, lmax_T=ld, lmax_P=ld)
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
        cross.append(map_power(mp, res.omega[-1], p_in, edges=edges))
    arr = np.array(cross)
    z = arr.mean(0) / (arr.std(0, ddof=1) / np.sqrt(len(arr)))
    assert np.all(np.abs(z) < 3.5), f"Curl null test z-scores: {z}"


def test_debias_input_checks_and_curl_callback(cmb):
    """Flat-sky band powers need edges (as band_power); a precomputed mean field must match curl=; the callback of a
    curl run gets (phi, omega), which init= accepts to continue the run."""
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
    assert seen[0][0] is res.phi[-1] and seen[0][1] is res.omega[-1]
    res2 = mp.run(*data, n_iter=1, init=seen[0])
    assert len(res2.phi) == len(res2.omega)
