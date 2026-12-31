"""Masks and anisotropic pixel noise for the iterative MAP lensing estimator:
- pixel operator adjointness & symmetry (HEALPix, Gauss-Legendre, flat box, scalar and 2x2 Stokes noise);
- exact regression from uniform unmasked pixel noise to isotropic harmonic noise;
- dense-matrix Wiener filter and two-level preconditioner checks under masks;
- Monte Carlo mean field (equal to analytic R^MF phi in the isotropic case, unbiased vs dense slogdet under a mask);
- finite-difference objective/gradient consistency for masked hybrid & mc0 modes;
- end-to-end masked + anisotropic reconstructions improving on the masked QE in the observed region (curved & flat).
"""
import ducc0
import numpy as np
import pytest

import hiphi
from hiphi import estimators as es
from hiphi import maps, spectra
from hiphi.flatsky import maps as fm
from hiphi.iterative import (
    CurvedLensingOp,
    CurvedPixelNoise,
    FlatLensingOp,
    FlatPixelNoise,
    IsotropicNoise,
    MAPLensing,
    WienerFilter,
    alm_dot,
    flat_dot,
    gaussian_beam,
    mc_mean_field,
    mf_response_curved,
    mf_response_flat,
)
from hiphi.iterative.harmonic import FIELDS, _apply_D, _dot


def _ralm(rng, lmax, scale=1.0, lmin=2):
    l, m = maps.packed_index(lmax)
    a = (rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))) / np.sqrt(2.0)
    a[m == 0] = rng.standard_normal((m == 0).sum())
    a *= scale / (l + 10.0)
    a[l < lmin] = 0.0
    return a


def _toy_spec(lu, ld, cbb=0.0):
    l = np.arange(lu + 1.0)
    TT, EE = 1e3 / (l + 10.0) ** 2, 30.0 / (l + 10.0) ** 2
    C = es.teb_matrix(lu, TT=TT, EE=EE, BB=cbb * EE / 5.0, TE=0.4 * np.sqrt(TT * EE))
    C[:2] = 0.0
    return C


# ---------------------------------------------------------------------------
# 1. Operator adjointness, symmetry, grad_only_P and noise simulation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("geom_kind", ["healpix", "gl"])
@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_curved_pixel_noise_adjoint_and_stokes(geom_kind, fields):
    rng = np.random.default_rng(101)
    ld = 24
    beam = gaussian_beam(30.0, ld, lmin=2)
    if geom_kind == "healpix":
        hb = ducc0.healpix.Healpix_Base(16, "RING")
        npix = hb.npix()
        make = lambda nT, nP: CurvedPixelNoise.healpix(16, ld, ninv_T=nT, ninv_P=nP, beam_T=beam, beam_P=beam,
                                                       fields=fields, nthreads=1)
    else:
        gl = maps.GLGrid(2 * ld, ld, nthreads=1)
        npix = len(gl.wpix)
        make = lambda nT, nP: CurvedPixelNoise.gl(2 * ld, ld, ninv_T=nT, ninv_P=nP, beam_T=beam, beam_P=beam,
                                                  fields=fields, nthreads=1)
    mask = (rng.random(npix) > 0.3).astype(float)
    nT = mask * rng.uniform(0.5, 2.0, npix) if "T" in fields else None
    if "E" in fields:
        qq = mask * rng.uniform(0.5, 2.0, npix)
        uu = mask * rng.uniform(0.5, 2.0, npix)
        qu = mask * rng.uniform(-0.3, 0.3, npix) * np.sqrt(qq * uu)
        nP_cases = [qq, (qq, uu), (qq, qu, uu)]
    else:
        nP_cases = [None]

    for nP in nP_cases:
        nm = make(nT, nP)
        nf = len(FIELDS[fields])
        x = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf)])
        y = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf)])
        pix = nm.signal_to_data(x)
        p_rand = tuple(rng.standard_normal(npix) for _ in pix)
        lhs = sum(float(np.dot(a, b)) for a, b in zip(pix, p_rand))
        rhs = sum(alm_dot(a, b) for a, b in zip(x, nm.adj_beam(p_rand)))
        assert abs(lhs - rhs) < 1e-13 * abs(lhs)
        s1 = sum(alm_dot(a, b) for a, b in zip(x, nm.apply_Ninv(y)))
        s2 = sum(alm_dot(a, b) for a, b in zip(y, nm.apply_Ninv(x)))
        assert abs(s1 - s2) < 1e-13 * abs(s1)

    # Check 2x2 Stokes noise simulation covariance & masking
    if "E" in fields:
        qq = mask * rng.uniform(1.0, 3.0, npix)
        uu = mask * rng.uniform(1.0, 3.0, npix)
        qu = mask * 0.4 * np.sqrt(qq * uu)
        nm = make(nT, (qq, qu, uu))
        n_draws = 400
        qs, us = [], []
        for _ in range(n_draws):
            ns = nm.simulate_noise(rng)
            q_s, u_s = ns[-2], ns[-1]
            assert np.all(q_s[mask == 0] == 0.0) and np.all(u_s[mask == 0] == 0.0)
            qs.append(q_s)
            us.append(u_s)
        qs, us = np.array(qs), np.array(us)
        # Check average sample covariance * Ninv == I on unmasked pixels
        obs = mask > 0
        c_qq = np.mean(qs[:, obs] ** 2, axis=0)
        c_uu = np.mean(us[:, obs] ** 2, axis=0)
        c_qu = np.mean(qs[:, obs] * us[:, obs], axis=0)
        prod_00 = np.mean(c_qq * qq[obs] + c_qu * qu[obs])
        prod_11 = np.mean(c_qu * qu[obs] + c_uu * uu[obs])
        prod_01 = np.mean(c_qq * qu[obs] + c_qu * uu[obs])
        assert abs(prod_00 - 1.0) < 0.08 and abs(prod_11 - 1.0) < 0.08 and abs(prod_01) < 0.08


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_flat_pixel_noise_adjoint_and_stokes(fields):
    rng = np.random.default_rng(102)
    n, box, ld = 24, np.radians(15.0), 200
    op = FlatLensingOp(n, box, ld, ld, epsilon=1e-12, nthreads=1)
    beam = gaussian_beam(10.0, ld, lmin=2)
    mask = (rng.random((n, n)) > 0.3).astype(float)
    nT = mask * rng.uniform(0.5, 2.0, (n, n)) if "T" in fields else None
    qq = mask * rng.uniform(0.5, 2.0, (n, n))
    uu = mask * rng.uniform(0.5, 2.0, (n, n))
    qu = mask * rng.uniform(-0.3, 0.3, (n, n)) * np.sqrt(qq * uu)
    nm = FlatPixelNoise(n, box, ld, ninv_T=nT, ninv_P=(qq, qu, uu) if "E" in fields else None,
                        beam_T=beam, beam_P=beam, fields=fields, nthreads=1)
    nf = len(FIELDS[fields])
    rf = lambda: np.where(op.band_dat, np.fft.fft2(rng.standard_normal((n, n))), 0)
    x = np.stack([rf() for _ in range(nf)])
    y = np.stack([rf() for _ in range(nf)])
    pix = nm.signal_to_data(x)
    p_rand = tuple(rng.standard_normal((n, n)) for _ in pix)
    lhs = sum(float(np.sum(a * b)) for a, b in zip(pix, p_rand))
    rhs = sum(flat_dot(a, b, box) for a, b in zip(x, nm.adj_beam(p_rand)))
    assert abs(lhs - rhs) < 1e-13 * abs(lhs)
    s1 = sum(flat_dot(a, b, box) for a, b in zip(x, nm.apply_Ninv(y)))
    s2 = sum(flat_dot(a, b, box) for a, b in zip(y, nm.apply_Ninv(x)))
    assert abs(s1 - s2) < 1e-13 * abs(s1)


def test_curved_grad_only_adjoint():
    rng = np.random.default_rng(103)
    op = CurvedLensingOp(20, 28, epsilon=1e-11, nthreads=1)
    st = op.deflection(_ralm(rng, 20, 1e-4))
    e = _ralm(rng, 28, 1.0)
    z0 = np.zeros_like(e)
    _, e1, b1 = op.forward(st, None, e, z0, grad_only_P=False)
    _, e2, b2 = op.forward(st, None, e, None, grad_only_P=True)
    assert np.max(np.abs(e1 - e2)) < 1e-11 * np.max(np.abs(e1))
    assert np.max(np.abs(b1 - b2)) < 1e-11 * np.max(np.abs(b1))
    ze, zb = _ralm(rng, 20, 1.0), _ralm(rng, 20, 1.0)
    _, ae, ab = op.adjoint(st, None, ze, zb, grad_only_P=True)
    assert np.all(ab == 0.0)
    lhs = alm_dot(e2, ze) + alm_dot(b2, zb)
    rhs = alm_dot(e, ae)
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)


# ---------------------------------------------------------------------------
# 2. Exact regression: uniform unmasked pixel noise == isotropic harmonic noise
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sky", ["full", "flat"])
@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_exact_isotropic_regression(cmb, sky, fields):
    rng = np.random.default_rng(201)
    if sky == "full":
        ld, lu, Lmax = 24, 30, 24
        exp = hiphi.Experiment(delta_T=50.0, fwhm=60.0, lmin=2, lmax_T=ld, lmax_P=ld)
        mp_iso = MAPLensing(exp, fields, spec=cmb, Lmax=Lmax, lmax_unl=lu, sky="full",
                            mf="analytic", epsilon=1e-10, cg_method="whitened", nthreads=1)
        beam = gaussian_beam(exp.fwhm, ld, lmin=2)
        NT0 = (exp.delta_T * spectra.ARCMIN) ** 2
        NP0 = (exp.delta_P * spectra.ARCMIN) ** 2
        gl = maps.GLGrid(2 * ld, ld, nthreads=1)
        noise = CurvedPixelNoise.gl(2 * ld, ld,
                                    ninv_T=(gl.wpix / NT0) if "T" in fields else None,
                                    ninv_P=(gl.wpix / NP0) if "E" in fields else None,
                                    beam_T=beam, beam_P=beam, fields=fields, nthreads=1)
        mp_pix = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="hybrid",
                            epsilon=1e-10, cg_method="whitened", nthreads=1)
        assert noise.is_uniform and mp_pix.wf.prec_mode == "iso"
        t_h, e_h, b_h = maps.gaussian_alm(spectra.matrices(cmb, ld)[0], rng=rng)
        d_iso = mp_iso.data(t_h, e_h, b_h)
        pix_d = noise.signal_to_data(d_iso)
        # Pixel data maps correspond to beam-convolved harmonic data d_iso
        # (tight tolerance: solver errors of 1e-10 change phi, small here, by 1e-5)
        res_iso = mp_iso.run(t_h, e_h, b_h, n_iter=3, init="zero", cg_tol=1e-12)
        kw = {}
        k = 0
        if "T" in fields:
            kw["t"] = pix_d[k]; k += 1
        if "E" in fields:
            kw["q"], kw["u"] = pix_d[k], pix_d[k + 1]
        # With uniform unmasked noise, sig_cv mf0 is identically zero (up to CG tol)
        res_pix = mp_pix.run(**kw, n_iter=3, init="zero", cg_tol=1e-12, mf_sims=2, mf_seed=0)
        mf0_gn = np.sqrt(mp_pix.dot(res_pix.mf0, mp_pix.H0inv * res_pix.mf0))
        assert mf0_gn < 1e-8 * res_iso.info[0]["gnorm"]
        assert np.max(np.abs(res_pix.phi[-1] - res_iso.phi[-1])) < 1e-6 * max(np.max(np.abs(res_iso.phi[-1])), 1e-30)
        assert np.max(np.abs(res_pix.xbar - res_iso.xbar)) < 1e-6 * np.max(np.abs(res_iso.xbar))
        assert abs(res_pix.info[-1]["J"] - res_iso.info[-1]["J"]) < 1e-6 * abs(res_iso.info[-1]["J"])
    else:
        n, box, ld, lu, Lmax = 32, np.radians(15.0), 300, 360, 300
        exp = hiphi.Experiment(delta_T=30.0, fwhm=15.0, lmin=2, lmax_T=ld, lmax_P=ld)
        dx2 = (box / n) ** 2
        NT0 = (exp.delta_T * spectra.ARCMIN) ** 2
        NP0 = (exp.delta_P * spectra.ARCMIN) ** 2
        t_h, e_h, b_h = fm.gaussian_teb(spectra.matrices(cmb, ld)[0], n, box, rng=rng)
        # Use flat beam = 1 on l >= 2 so b(t)^2 == interp(b^2, t) == 1 identically on every lattice mode
        beam1 = np.ones(ld + 1); beam1[:2] = 0.0
        noise1 = FlatPixelNoise(n, box, ld,
                                ninv_T=np.full((n, n), dx2 / NT0) if "T" in fields else None,
                                ninv_P=np.full((n, n), dx2 / NP0) if "E" in fields else None,
                                beam_T=beam1, beam_P=beam1, fields=fields, nthreads=1)
        mp_pix1 = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise1, mf="hybrid",
                             epsilon=1e-10, cg_method="whitened", nthreads=1)
        assert noise1.is_uniform and mp_pix1.wf.prec_mode == "iso"
        mp_iso1 = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, sky="flat", n=n, box=box,
                             noise=IsotropicNoise(mp_pix1.op, noise1.mean_Ninv_spec("full"), fields),
                             mf="analytic", epsilon=1e-10, cg_method="whitened", nthreads=1)
        d_iso1 = mp_iso1.data(t_h, e_h, b_h)
        pix_d1 = noise1.signal_to_data(d_iso1)
        res_iso = mp_iso1.run(t_h, e_h, b_h, n_iter=3, init="zero", cg_tol=1e-10)
        kw = {}
        k = 0
        if "T" in fields:
            kw["t"] = pix_d1[k]; k += 1
        if "E" in fields:
            kw["q"], kw["u"] = pix_d1[k], pix_d1[k + 1]
        res_pix = mp_pix1.run(**kw, n_iter=3, init="zero", cg_tol=1e-10, mf_sims=2, mf_seed=0)
        mf0_gn = np.sqrt(mp_pix1.dot(res_pix.mf0, mp_pix1.H0inv * res_pix.mf0))
        assert mf0_gn < 1e-8 * res_iso.info[0]["gnorm"]
        assert np.max(np.abs(res_pix.phi[-1] - res_iso.phi[-1])) < 1e-6 * max(np.max(np.abs(res_iso.phi[-1])), 1e-30)
        assert np.max(np.abs(res_pix.xbar - res_iso.xbar)) < 1e-6 * np.max(np.abs(res_iso.xbar))
        assert abs(res_pix.info[-1]["J"] - res_iso.info[-1]["J"]) < 1e-6 * abs(res_iso.info[-1]["J"])


# ---------------------------------------------------------------------------
# 3. Masked Wiener filter vs dense linear algebra & two-level preconditioner
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sky", ["full", "flat"])
def test_masked_wiener_dense_and_twolevel(sky):
    rng = np.random.default_rng(301)
    if sky == "full":
        ld, lu, fields = 8, 10, "TEB"
        C = _toy_spec(lu, ld, cbb=0.0)
        op = CurvedLensingOp(ld, lu, band=ld + lu + ld, epsilon=1e-12, nthreads=1)
        hb = ducc0.healpix.Healpix_Base(8, "RING")
        npix = hb.npix()
        th_p, _ = hb.pix2ang(np.arange(npix)).T
        mask = (np.abs(np.cos(th_p)) > 0.3).astype(float)
        aniso = 0.5 + 1.5 * np.sin(th_p) ** 2
        wpix = 4 * np.pi / npix
        beam = gaussian_beam(60.0, ld, lmin=2)
        nT = mask * aniso * wpix / (0.2 * C[ld, 0, 0])
        qq = mask * aniso * wpix / (0.2 * C[ld, 1, 1])
        uu = mask * (0.8 * aniso) * wpix / (0.2 * C[ld, 1, 1])
        qu = 0.25 * np.sqrt(qq * uu)
        noise = CurvedPixelNoise.healpix(8, ld, ninv_T=nT, ninv_P=(qq, qu, uu), beam_T=beam, beam_P=beam,
                                         fields=fields, nthreads=1)
        st = op.deflection(_ralm(rng, ld, 5e-3))
        d = noise.prepare_data(t=rng.standard_normal(npix), q=rng.standard_normal(npix), u=rng.standard_normal(npix))
    else:
        n, box, ld, lu, fields = 12, np.radians(10.0), 150, 180, "TEB"
        C = _toy_spec(lu, ld, cbb=0.0)
        op = FlatLensingOp(n, box, ld, lu, band=ld + lu + ld, epsilon=1e-12, nthreads=1)
        yy, xx = np.mgrid[0:n, 0:n] / n
        mask = ((xx > 0.15) & (xx < 0.85) & (yy > 0.15) & (yy < 0.85)).astype(float)
        aniso = 0.5 + 1.5 * np.sin(np.pi * xx) ** 2
        dx2 = (box / n) ** 2
        beam = gaussian_beam(10.0, ld, lmin=2)
        nT = mask * aniso * dx2 / (0.2 * C[ld, 0, 0])
        nP = mask * aniso * dx2 / (0.2 * C[ld, 1, 1])
        noise = FlatPixelNoise(n, box, ld, ninv_T=nT, ninv_P=nP, beam_T=beam, beam_P=beam, fields=fields, nthreads=1)
        st = op.deflection(np.where(op.band_phi(ld), np.fft.fft2(rng.standard_normal((n, n))) * 5e-10, 0))
        d = noise.prepare_data(t=rng.standard_normal((n, n)), q=rng.standard_normal((n, n)), u=rng.standard_normal((n, n)))

    wf_iso = WienerFilter(op, C, fields=fields, noise=noise, prec="iso")
    wf_2l = WienerFilter(op, C, fields=fields, noise=noise, prec="twolevel", chol_max=300)
    assert wf_2l.M.active

    # Check symmetry of two-level preconditioner
    if sky == "full":
        r1 = np.stack([_ralm(rng, lu, 1.0) for _ in range(3)])
        r2 = np.stack([_ralm(rng, lu, 1.0) for _ in range(3)])
    else:
        r1 = np.stack([np.where(op.band_unl, np.fft.fft2(rng.standard_normal((n, n))), 0) for _ in range(3)])
        r2 = np.stack([np.where(op.band_unl, np.fft.fft2(rng.standard_normal((n, n))), 0) for _ in range(3)])
    sym1, sym2 = _dot(op, r1, wf_2l.M(r2)), _dot(op, r2, wf_2l.M(r1))
    assert abs(sym1 - sym2) < 1e-13 * abs(sym1)

    # Check both prec="iso" and prec="twolevel" converge to the exact same solution & satisfy X_WF = C D^T Xbar
    xwf1, xbar1, u1, info1 = wf_iso.solve(st, d, tol=1e-11, maxiter=400)
    xwf2, xbar2, u2, info2 = wf_2l.solve(st, d, tol=1e-11, maxiter=400)
    assert info1["converged"] and info2["converged"]
    assert np.max(np.abs(xwf1 - xwf2)) < 1e-8 * np.max(np.abs(xwf1))
    assert np.max(np.abs(xbar1 - xbar2)) < 1e-8 * np.max(np.abs(xbar1))
    xwf_check = wf_iso.C(_apply_D(op, st, xbar1, fields, adjoint=True))
    assert np.max(np.abs(xwf1 - xwf_check)) < 1e-8 * np.max(np.abs(xwf1))
    # Verify variational quadratic identity: (1/2)(r^T N^-1 r + ||u||^2) == (1/2) <d, N^-1 r>
    sig = noise.signal_to_data(_apply_D(op, st, xwf1, fields))
    res = tuple(a - b for a, b in zip(d, sig))
    nres = noise.apply_ninv_pix(res)
    j_direct = 0.5 * sum(float(np.sum(a * b)) for a, b in zip(d, nres))
    j_var = noise.data_quad(d, xbar1, r_ninv_r=info1["r_ninv_r"], u=u1, op=op)
    assert abs(j_var - j_direct) < 1e-8 * abs(j_direct)

    # Verify pixel-space dual methods ("data", "delens", "dual_fcg") match "whitened" to < 1e-8
    # (including 2x2 Stokes noise, M_low^{1/2} symmetry/PD, variational data_quad, and warm starts)
    dc = wf_2l._ensure_dual_cache()
    M_low = dc["M_low_unl"]
    assert M_low is not None and M_low.active
    p1 = tuple(rng.standard_normal(x.shape) for x in d)
    p2 = tuple(rng.standard_normal(x.shape) for x in d)
    for M_op in (M_low, dc["M_static_unl"]):
        s1, s2 = noise.pix_dot(p1, M_op(p2)), noise.pix_dot(p2, M_op(p1))
        assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0)
        assert noise.pix_dot(p1, M_op(p1)) > 0.0
    # Verify M_low^2 == (I + K_low K_low^T)^{-1} to machine precision (exact H projection)
    m2_p1 = M_low(M_low(p1))
    am2_p1 = tuple(a + b for a, b in zip(m2_p1, M_low._K_low(M_low._K_low_T(m2_p1))))
    diff_m2 = tuple(a - b for a, b in zip(am2_p1, p1))
    assert np.sqrt(noise.pix_dot(diff_m2, diff_m2) / noise.pix_dot(p1, p1)) < 1e-11

    for wf_m, mname in ((wf_iso, "data"), (wf_2l, "data"), (wf_2l, "delens"), (wf_2l, "dual_fcg")):
        xw_d, xb_d, u_d, info_d = wf_m.solve(st, d, tol=1e-10, maxiter=400, method=mname)
        assert info_d["converged"], f"{sky} {mname} did not converge"
        assert np.max(np.abs(xw_d - xwf1)) < 1e-7 * np.max(np.abs(xwf1))
        assert np.max(np.abs(xb_d - xbar1)) < 1e-7 * np.max(np.abs(xbar1))
        j_d = noise.data_quad(d, xb_d, r_ninv_r=info_d["r_ninv_r"], u=u_d, op=op)
        assert abs(j_d - j_direct) < 1e-8 * abs(j_direct)
        # Warm start from converged dual solution finishes in 0 iterations
        _, _, _, info_w = wf_m.solve(st, d, u0=u_d, tol=1e-10, maxiter=20, method=mname)
        assert info_w["converged"] and info_w["iters"] == 0

    # Also verify prec="multigrid" (SZD block-LDU V-cycle) is strictly symmetric PD and matches "whitened"
    wf_mg = WienerFilter(op, C, fields=fields, noise=noise, prec="multigrid", chol_max=80)
    sm1, sm2 = _dot(op, r1, wf_mg.M(r2)), _dot(op, r2, wf_mg.M(r1))
    assert abs(sm1 - sm2) < 1e-12 * max(abs(sm1), 1.0)
    assert _dot(op, r1, wf_mg.M(r1)) > 0.0
    xw_mg, xb_mg, _, info_mg = wf_mg.solve(st, d, tol=1e-10, maxiter=400, method="whitened")
    assert info_mg["converged"]
    assert np.max(np.abs(xw_mg - xwf1)) < 1e-8 * np.max(np.abs(xwf1))
    assert np.max(np.abs(xb_mg - xbar1)) < 1e-8 * np.max(np.abs(xbar1))

    # Invalid cg_method raises ValueError
    with pytest.raises(ValueError):
        wf_iso.solve(st, d, method="bogus")


@pytest.mark.parametrize("sky", ["full", "flat"])
def test_dual_uniform_exact_one_iteration(cmb, sky):
    """On uniform unmasked pixel noise at phi = 0, method='data' converges in 1 iteration and matches solve_zero."""
    rng = np.random.default_rng(302)
    fields = "TEB"
    if sky == "full":
        ld, lu = 16, 20
        beam = gaussian_beam(45.0, ld, lmin=2)
        NT0, NP0 = (30.0 * spectra.ARCMIN) ** 2, (42.0 * spectra.ARCMIN) ** 2
        gl = maps.GLGrid(2 * ld, ld, nthreads=1)
        op = CurvedLensingOp(ld, lu, band=2 * ld + lu, epsilon=1e-11, nthreads=1)
        noise = CurvedPixelNoise.gl(2 * ld, ld, ninv_T=gl.wpix / NT0, ninv_P=gl.wpix / NP0,
                                    beam_T=beam, beam_P=beam, fields=fields, nthreads=1)
        C = spectra.matrices(cmb, lu, response="unl")[1]
        t_h, e_h, b_h = maps.gaussian_alm(spectra.matrices(cmb, ld)[0], rng=rng)
    else:
        n, box, ld, lu = 24, np.radians(12.0), 200, 240
        beam = np.ones(ld + 1); beam[:2] = 0.0
        dx2 = (box / n) ** 2
        NT0, NP0 = (25.0 * spectra.ARCMIN) ** 2, (35.0 * spectra.ARCMIN) ** 2
        op = FlatLensingOp(n, box, ld, lu, band=2 * ld + lu, epsilon=1e-11, nthreads=1)
        noise = FlatPixelNoise(n, box, ld, ninv_T=np.full((n, n), dx2 / NT0), ninv_P=np.full((n, n), dx2 / NP0),
                               beam_T=beam, beam_P=beam, fields=fields, nthreads=1)
        C = spectra.matrices(cmb, lu, response="unl")[1]
        t_h, e_h, b_h = fm.gaussian_teb(spectra.matrices(cmb, ld)[0], n, box, rng=rng)

    wf_iso = WienerFilter(op, C, noise.mean_Ninv_spec("full"), fields=fields)
    wf_pix = WienerFilter(op, C, fields=fields, noise=noise)
    d_iso = wf_iso.noise.prepare_data(t=t_h, e=e_h, b=b_h)
    xwf0, xbar0 = wf_iso.solve_zero(d_iso)
    d_pix = noise.signal_to_data(d_iso)
    xwf, xbar, _, info = wf_pix.solve(None, d_pix, tol=1e-10, maxiter=20, method="data")
    assert info["converged"] and info["iters"] <= 2
    assert np.max(np.abs(xwf - xwf0)) < 1e-10 * np.max(np.abs(xwf0))
    assert np.max(np.abs(xbar - xbar0)) < 1e-10 * np.max(np.abs(xbar0))
    # dual_fcg is rejected on isotropic noise
    with pytest.raises(ValueError):
        wf_iso.solve(None, d_iso, method="dual_fcg")


# ---------------------------------------------------------------------------
# 4. Monte Carlo mean field: isotropic == analytic within noise, masked == dense slogdet
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sky", ["full", "flat"])
def test_mc_mean_field_matches_analytic_isotropic(sky):
    """In the isotropic case, MC mean field at finite phi matches analytic R^MF * phi within its MC noise,
    and sig_cv vanishes identically at phi = 0."""
    rng = np.random.default_rng(401)
    if sky == "full":
        ld, lu, Lmax, fields = 12, 16, 8, "EB"
        C = _toy_spec(lu, ld, cbb=0.0)
        Ninv = np.zeros((ld + 1, 3, 3))
        Ninv[2:, 1, 1] = Ninv[2:, 2, 2] = 1.0 / (0.5 * C[2:ld + 1, 1, 1])
        op = CurvedLensingOp(ld, lu, band=ld + lu + Lmax, epsilon=1e-11, nthreads=1)
        wf = WienerFilter(op, C, Ninv, fields)
        # Zero at phi = 0 for sig_cv
        g0, _ = mc_mean_field(op, wf, None, Lmax, n_sims=4, seed=1, method="sig_cv", cg_tol=1e-10)
        assert np.max(np.abs(g0)) < 1e-10
        phi = _ralm(rng, Lmax, 5e-3, lmin=1)
        st = op.deflection(phi)
        g_mc, info = mc_mean_field(op, wf, st, Lmax, n_sims=60, seed=2, method="sig_cv", cg_tol=1e-9, cg_method="whitened")
        lp = maps.packed_index(Lmax)[0]
        F0 = np.zeros_like(Ninv)
        for ll in range(2, ld + 1):
            F0[ll, 1, 1] = Ninv[ll, 1, 1] / (1.0 + C[ll, 1, 1] * Ninv[ll, 1, 1])
            F0[ll, 2, 2] = Ninv[ll, 2, 2]
        Rmf = mf_response_curved(C, F0, Lmax, fields)[0]
        g_an = Rmf[lp] * phi
        diff_norm = np.sqrt(alm_dot(g_mc - g_an, g_mc - g_an))
        an_norm2 = alm_dot(g_an, g_an)
        proj = alm_dot(g_mc, g_an) / an_norm2
        assert diff_norm < 3.5 * info["se_norm"]
        assert abs(proj - 1.0) < 0.15
    else:
        n, box, ld, lu, Lmax, fields = 16, np.radians(10.0), 200, 260, 200, "EB"
        C = _toy_spec(lu, ld, cbb=0.0)
        Ninv = np.zeros((ld + 1, 3, 3))
        Ninv[2:, 1, 1] = Ninv[2:, 2, 2] = 1.0 / (0.5 * C[2:ld + 1, 1, 1])
        op = FlatLensingOp(n, box, ld, lu, band=ld + lu + Lmax, epsilon=1e-11, nthreads=1)
        wf = WienerFilter(op, C, Ninv, fields)
        g0, _ = mc_mean_field(op, wf, None, Lmax, n_sims=4, seed=1, method="sig_cv", cg_tol=1e-10)
        assert np.max(np.abs(g0)) < 1e-10
        phi = np.where(op.band_phi(Lmax), np.fft.fft2(rng.standard_normal((n, n))) * 5e-10, 0)
        st = op.deflection(phi)
        g_mc, info = mc_mean_field(op, wf, st, Lmax, n_sims=400, seed=2, method="sig_cv", cg_tol=1e-9, cg_method="whitened")
        Rmf = mf_response_flat(op, C, np.zeros_like(Ninv), fields, Ninv=Ninv)[0]
        g_an = np.where(op.band_phi(Lmax), Rmf * phi, 0)
        diff_norm = np.sqrt(flat_dot(g_mc - g_an, g_mc - g_an, box))
        an_norm2 = flat_dot(g_an, g_an, box)
        proj = flat_dot(g_mc, g_an, box) / an_norm2
        assert diff_norm < 3.5 * info["se_norm"]
        assert abs(proj - 1.0) < 0.15                                                           # 0.05 rms over seeds


@pytest.mark.medium
def test_mc_mean_field_masked_dense_slogdet():
    """On a masked sphere, mc_mean_field agrees with the exact dense slogdet gradient and sig_cv beats std."""
    ld, lu, Lmax, fields = 6, 8, 4, "EB"
    C = _toy_spec(lu, ld, cbb=0.0)
    op = CurvedLensingOp(ld, lu, band=ld + lu + 2 * Lmax + 2, epsilon=1e-12, nthreads=1)
    gl = maps.GLGrid(2 * ld, ld, nthreads=1)
    th_p = np.repeat(gl.geom["theta"], gl.geom["nphi"].astype(int))
    mask = (np.abs(np.cos(th_p)) > 0.35).astype(float)
    ninv_P = mask * gl.wpix / (0.2 * C[ld, 1, 1])
    noise = CurvedPixelNoise.gl(2 * ld, ld, ninv_P=ninv_P, fields=fields, nthreads=1)
    wf = WienerFilter(op, C, fields=fields, noise=noise, prec="iso")

    # Exact dense gradient of (1/2) ln det A(phi) at phi = 0
    li, mi = maps.packed_index(lu)
    basis = []
    for f in range(2):
        for k in range(len(li)):
            for ph in ((1.0,) if mi[k] == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
                v = np.zeros((2, len(li)), complex)
                v[f, k] = ph
                basis.append(v)

    def logdet_A(phi):
        st = op.deflection(phi)
        cols = [wf.S(_apply_D(op, st, noise.apply_Ninv(_apply_D(op, st, wf.S(v), fields)), fields, adjoint=True))
                for v in basis]
        M = np.array([[_dot(op, e, c) for c in cols] for e in basis])
        return 0.5 * np.linalg.slogdet(np.eye(len(basis)) + 0.5 * (M + M.T))[1]

    lp, mp = maps.packed_index(Lmax)
    h = 1e-5
    g_exact = np.zeros(len(lp), complex)
    for k in range(len(lp)):
        if lp[k] == 0:
            continue
        for ph in ((1.0,) if mp[k] == 0 else (1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0))):
            v = np.zeros(len(lp), complex)
            v[k] = ph
            g_exact[k] += ((logdet_A(h * v) - logdet_A(-h * v)) / (2 * h)) * ph

    g_cv, info_cv = mc_mean_field(op, wf, None, Lmax, n_sims=40, seed=11, method="sig_cv", cg_tol=1e-10)
    g_std, info_std = mc_mean_field(op, wf, None, Lmax, n_sims=40, seed=11, method="std", cg_tol=1e-10)
    err_cv = np.sqrt(alm_dot(g_cv - g_exact, g_cv - g_exact))
    err_std = np.sqrt(alm_dot(g_std - g_exact, g_std - g_exact))
    assert err_cv < 3.0 * info_cv["se_norm"]
    assert err_std < 3.0 * info_std["se_norm"]
    # sig_cv achieves substantial variance reduction over std
    assert info_cv["se_norm"] < 0.5 * info_std["se_norm"]


# ---------------------------------------------------------------------------
# 5. Finite-difference objective/gradient consistency under masks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sky", ["full", "flat"])
@pytest.mark.parametrize("mf_mode", ["hybrid", "mc0"])
def test_masked_objective_gradient_fd(cmb, sky, mf_mode):
    rng = np.random.default_rng(501)
    if sky == "full":
        ld, lu, Lmax, fields = 24, 30, 24, "EB"
        hb = ducc0.healpix.Healpix_Base(16, "RING")
        npix = hb.npix()
        th_p, _ = hb.pix2ang(np.arange(npix)).T
        mask = (np.abs(np.cos(th_p)) > 0.3).astype(float)
        aniso = 0.6 + 1.4 * np.sin(th_p) ** 2
        NP0 = (40.0 * spectra.ARCMIN) ** 2
        ninv_P = mask * aniso * (4 * np.pi / npix) / NP0
        beam = gaussian_beam(60.0, ld, lmin=2)
        noise = CurvedPixelNoise.healpix(16, ld, ninv_P=ninv_P, beam_P=beam, fields=fields, nthreads=2)
        mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf=mf_mode, epsilon=1e-11, nthreads=2)
        d = mp.data(q=rng.standard_normal(npix) * 10.0, u=rng.standard_normal(npix) * 10.0)
        phi = _ralm(rng, Lmax, 5e-3, lmin=1)
        delta = _ralm(rng, Lmax, 1.0, lmin=1)
        delta = np.where(mp.keep, delta * np.sqrt(mp.H0inv), 0)
        mf0 = _ralm(rng, Lmax, 1e2, lmin=1)
    else:
        n, box, ld, lu, Lmax, fields = 24, np.radians(10.0), 200, 240, 200, "EB"
        yy, xx = np.mgrid[0:n, 0:n] / n
        mask = ((xx > 0.15) & (xx < 0.85) & (yy > 0.15) & (yy < 0.85)).astype(float)
        aniso = 0.6 + 1.4 * np.sin(np.pi * xx) ** 2
        NP0 = (20.0 * spectra.ARCMIN) ** 2
        ninv_P = mask * aniso * ((box / n) ** 2) / NP0
        beam = gaussian_beam(15.0, ld, lmin=2)
        noise = FlatPixelNoise(n, box, ld, ninv_P=ninv_P, beam_P=beam, fields=fields, nthreads=2)
        mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf=mf_mode, epsilon=1e-11, nthreads=2)
        d = mp.data(q=rng.standard_normal((n, n)) * 10.0, u=rng.standard_normal((n, n)) * 10.0)
        Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
        phi = np.where(mp.keep, fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0)
        delta = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        delta = 0.5 * (delta + np.conj(np.roll(np.flip(delta, (0, 1)), 1, (0, 1))))
        delta = np.where(mp.keep, delta * np.sqrt(mp.H0inv) * box, 0)
        mf0 = np.where(mp.keep, np.fft.fft2(rng.standard_normal((n, n))) * 1e-4, 0)

    h = 1e-3
    Jp = mp.evaluate(phi + h * delta, d, cg_tol=1e-10, maxiter=500, mf0=mf0)[0]
    Jm = mp.evaluate(phi - h * delta, d, cg_tol=1e-10, maxiter=500, mf0=mf0)[0]
    G = mp.evaluate(phi, d, cg_tol=1e-10, maxiter=500, mf0=mf0)[1]
    fd, an = (Jp - Jm) / (2 * h), mp.dot(G, delta)
    assert abs(fd - an) < 1e-4 * abs(an)


# ---------------------------------------------------------------------------
# 6. End-to-end masked + anisotropic reconstruction improving on masked QE
# ---------------------------------------------------------------------------
@pytest.mark.medium
def test_end_to_end_masked_flat_improves_on_qe(cmb):
    """Masked + anisotropic flat-sky EB reconstruction (lmax=500) improves kappa cross-correlation
    with the input inside the observed region over the masked QE starting point."""
    rng = np.random.default_rng(601)
    n, box, ld, lu, Lmax = 64, np.radians(10.0), 500, 600, 500
    yy, xx = np.mgrid[0:n, 0:n] / n
    # Cosine-apodized border mask + circular masked hole + 2.5x anisotropic depth

    def edge(x, a, b):
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        return 0.5 * (1.0 - np.cos(np.pi * t))
    mask = edge(xx, 0.08, 0.16) * edge(1 - xx, 0.08, 0.16) * edge(yy, 0.08, 0.16) * edge(1 - yy, 0.08, 0.16)
    mask *= edge(np.hypot(xx - 0.45, yy - 0.52), 0.05, 0.09)
    aniso = 0.6 + 1.0 * np.sin(np.pi * xx) ** 2 * np.sin(np.pi * yy) ** 2
    dP = 2.0  # deep polarization so iterative MAP clearly beats QE
    NP0 = (dP * spectra.ARCMIN) ** 2
    dx2 = (box / n) ** 2
    ninv_P = mask * aniso * (dx2 / NP0)
    beam = gaussian_beam(15.0, ld, lmin=2)
    noise = FlatPixelNoise(n, box, ld, ninv_P=ninv_P, beam_P=beam, fields="EB", nthreads=1)

    # Simulate lensed pixel sky (using higher-l unlensed CMB)
    Cu = spectra.matrices(cmb, 1200, response="unl")[1]
    T0, E0, B0 = fm.gaussian_teb(Cu, n, box, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi_in = np.where(FlatLensingOp(n, box, ld, lu, nthreads=1).band_phi(Lmax), fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0)
    opsim = FlatLensingOp(n, box, ld, 1100, band=ld + 1100 + Lmax, epsilon=1e-8, nthreads=1)
    _, El, Bl = opsim.forward(opsim.deflection(phi_in), None, E0, B0)
    Q_sig, U_sig = noise.signal_to_data(np.stack([El, Bl]))
    nQ, nU = noise.simulate_noise(rng)
    Q_obs, U_obs = Q_sig + nQ, U_sig + nU

    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="hybrid", epsilon=1e-6, nthreads=1)
    res = mp.run(q=Q_obs, u=U_obs, n_iter=5, init="qe", cg_tol=1e-5, cg_maxiter=250, mf_sims=12, mf_seed=5)
    J = [r["J"] for r in res.info[1:]]
    assert np.all(np.diff(J) <= 1e-6 * abs(J[0]))

    # Compare masked-region kappa cross-correlation (in real space inside the observed interior, mask > 0.8)
    interior = mask > 0.8
    L2 = mp.op.lx ** 2 + mp.op.ly ** 2
    band_k = mp.keep & (mp.op.t >= 40) & (mp.op.t <= 350)

    def kappa_map(p):
        kap_k = np.where(band_k, 0.5 * L2 * p, 0.0)
        return np.fft.ifft2(kap_k).real / box ** 2

    k_in = kappa_map(phi_in)[interior]
    k_qe = kappa_map(res.phi[1])[interior]
    k_map = kappa_map(res.phi[-1])[interior]
    rho_qe = float(np.corrcoef(k_in, k_qe)[0, 1])
    rho_map = float(np.corrcoef(k_in, k_map)[0, 1])
    assert rho_qe > 0.4
    assert rho_map > rho_qe + 0.03

    # Reusing cached mf0, mf_qe reproduces the exact same result (deterministic at nthreads=1)
    res_cached = mp.run(q=Q_obs, u=U_obs, n_iter=2, init="qe", cg_tol=1e-5, cg_maxiter=250,
                        mf0=res.mf0, mf_qe=res.mf_qe)
    assert np.allclose(res_cached.phi[2], res.phi[2], rtol=1e-12, atol=1e-18)

    # Also verify mf="mc" runs cleanly and improves on QE
    mp_mc = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="mc", epsilon=1e-6, nthreads=1)
    res_mc = mp_mc.run(q=Q_obs, u=U_obs, n_iter=3, init="qe", cg_tol=1e-5, cg_maxiter=250,
                       mf_sims=6, mf_seed=5, mf_qe=res.mf_qe)
    k_mc = kappa_map(res_mc.phi[-1])[interior]
    assert float(np.corrcoef(k_in, k_mc)[0, 1]) > rho_qe + 0.01


@pytest.mark.medium
@pytest.mark.filterwarnings("ignore:qe_start:RuntimeWarning")  # loose cg_maxiter on the QE starting point
def test_end_to_end_masked_curved_improves_on_qe(cmb):
    """Masked + anisotropic curved-sky HEALPix EB reconstruction (lmax=380) improves kappa cross-correlation
    with the input inside the observed region over the masked QE starting point."""
    rng = np.random.default_rng(602)
    nside, ld, lu, Lmax = 128, 380, 380, 380
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    wpix = 4 * np.pi / npix
    th_p, ph_p = hb.pix2ang(np.arange(npix)).T
    # Cosine-apodized Galactic mask |b| > 20 deg + anisotropic depth
    s_b = np.abs(np.cos(th_p))
    t = np.clip((s_b - np.sin(np.radians(17.0))) / (np.sin(np.radians(23.0)) - np.sin(np.radians(17.0))), 0.0, 1.0)
    mask = 0.5 * (1.0 - np.cos(np.pi * t))
    aniso = 0.7 + 0.8 * np.sin(th_p) ** 2
    dP = 1.5
    NP0 = (dP * spectra.ARCMIN) ** 2
    ninv_P = mask * aniso * (wpix / NP0)
    beam = gaussian_beam(16.0, ld, lmin=2)
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_P=ninv_P, beam_P=beam, fields="EB", nthreads=3)

    # Simulate lensed HEALPix Q, U maps
    Cu = spectra.matrices(cmb, ld, response="unl")[1]
    _, E0, B0 = maps.gaussian_alm(Cu, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi_in = maps.gaussian_alm(Cp, rng=rng)[0]
    opsim = CurvedLensingOp(ld, ld, band=2 * ld + Lmax, epsilon=1e-7, nthreads=3)
    _, El, Bl = opsim.forward(opsim.deflection(phi_in), None, E0, B0)
    Q_sig, U_sig = noise.signal_to_data(np.stack([El, Bl]))
    nQ, nU = noise.simulate_noise(rng)
    Q_obs, U_obs = Q_sig + nQ, U_sig + nU

    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="hybrid", epsilon=1e-5, band=2 * ld, nthreads=3)
    res = mp.run(q=Q_obs, u=U_obs, n_iter=4, init="qe", cg_tol=1e-4, cg_maxiter=150, mf_sims=6, mf_seed=7)
    J = [r["J"] for r in res.info[1:]]
    assert np.all(np.diff(J) <= 1e-6 * abs(J[0]))

    # Compare kappa cross-correlation inside the observed interior (mask > 0.8) on HEALPix pixels
    interior = mask > 0.8
    l_p = maps.packed_index(Lmax)[0]
    band_k = (l_p >= 30) & (l_p <= 280)
    kfac = np.where(band_k, 0.5 * l_p * (l_p + 1.0), 0.0)
    geom = hb.sht_info()

    def kappa_map(p):
        kalm = np.ascontiguousarray(kfac * p, dtype=np.complex128)[None]
        return ducc0.sht.synthesis(alm=kalm, spin=0, lmax=Lmax, nthreads=3, **geom)[0]

    k_in = kappa_map(phi_in)[interior]
    k_qe = kappa_map(res.phi[1])[interior]
    k_map = kappa_map(res.phi[-1])[interior]
    rho_qe = float(np.corrcoef(k_in, k_qe)[0, 1])
    rho_map = float(np.corrcoef(k_in, k_map)[0, 1])
    assert rho_qe > 0.5
    assert rho_map > rho_qe + 0.03


def test_high_snr_masked_flat_eb_and_t_auto_converge(cmb):
    """High-SNR masked + 3x anisotropic flat EB (selects 'delens') and T (selects 'dual_fcg') converge cleanly
    without hitting cg_maxiter during warm-started MAP iterations."""
    import warnings
    rng = np.random.default_rng(603)
    n, box, ld, lu, Lmax = 64, np.radians(12.0), 450, 550, 450
    yy, xx = np.mgrid[0:n, 0:n] / n

    def edge(x, a, b):
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        return 0.5 * (1.0 - np.cos(np.pi * t))

    mask = edge(xx, 0.06, 0.14) * edge(1 - xx, 0.06, 0.14) * edge(yy, 0.06, 0.14) * edge(1 - yy, 0.06, 0.14)
    mask *= edge(np.hypot(xx - 0.35, yy - 0.42), 0.04, 0.08)
    mask *= edge(np.hypot(xx - 0.68, yy - 0.65), 0.04, 0.08)
    aniso = 0.5 + 1.0 * np.sin(np.pi * xx) ** 2 * np.sin(np.pi * yy) ** 2  # 3x anisotropy
    dx2 = (box / n) ** 2
    beam = gaussian_beam(12.0, ld, lmin=2)
    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    T0, E0, B0 = fm.gaussian_teb(Cu, n, box, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    op_tmp = FlatLensingOp(n, box, ld, lu, nthreads=1)
    phi_in = np.where(op_tmp.band_phi(Lmax), fm.gaussian_teb(Cp, n, box, rng=rng)[0], 0)
    Tl, El, Bl = op_tmp.forward(op_tmp.deflection(phi_in), T0, E0, B0)

    # 1. Deep EB (dP = 1.5 uK-arcmin) -> auto selects 'delens'
    noise_eb = FlatPixelNoise(n, box, ld, ninv_P=mask * aniso * dx2 / (1.5 * spectra.ARCMIN) ** 2,
                              beam_P=beam, fields="EB", nthreads=2)
    Q_s, U_s = noise_eb.signal_to_data(np.stack([El, Bl]))
    nQ, nU = noise_eb.simulate_noise(rng)
    mp_eb = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise_eb, mf="none", epsilon=1e-6, nthreads=2)
    assert mp_eb.cg_method == "delens"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        res_eb = mp_eb.run(q=Q_s + nQ, u=U_s + nU, n_iter=3, init="newton", cg_tol=1e-5, cg_maxiter=200)
    assert not rec, f"unexpected warnings: {[str(w.message) for w in rec]}"
    assert all(r["cg_converged"] for r in res_eb.info)
    assert np.all(np.diff([r["J"] for r in res_eb.info[1:]]) <= 1e-6 * abs(res_eb.info[1]["J"]))

    # 2. High-SNR T (dT = 15 uK-arcmin, SNR_max > 10^6) -> auto selects 'dual_fcg'
    noise_t = FlatPixelNoise(n, box, ld, ninv_T=mask * aniso * dx2 / (15.0 * spectra.ARCMIN) ** 2,
                             beam_T=beam, fields="T", nthreads=2)
    T_s, = noise_t.signal_to_data(np.stack([Tl]))
    nT, = noise_t.simulate_noise(rng)
    mp_t = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise_t, mf="none", epsilon=1e-6, nthreads=2)
    assert mp_t.cg_method == "dual_fcg"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        res_t = mp_t.run(t=T_s + nT, n_iter=3, init="newton", cg_tol=1e-5, cg_maxiter=60)
    assert not rec, f"unexpected warnings: {[str(w.message) for w in rec]}"
    assert all(r["cg_converged"] for r in res_t.info)
    assert np.all(np.diff([r["J"] for r in res_t.info[1:]]) <= 1e-6 * abs(res_t.info[1]["J"]))


@pytest.mark.parametrize("fields", ["T", "EB"])
@pytest.mark.parametrize("prec", ["iso", "twolevel"])
def test_dual_woodbury_positive_definite_healpix(fields, prec):
    """On HEALPix at lmax_dat = 2 nside the quadrature Gram norm exceeds 1 (~4%); dual_quad_norm must bound it, so
    the static dual Woodbury preconditioner stays positive definite even at very high S/N (it was indefinite when
    the Gram norm was taken to be 1)."""
    nside, ld, lu = 8, 16, 20
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    wp = 4 * np.pi / npix
    th = hb.pix2ang(np.arange(npix))[:, 0]
    mask = (np.abs(np.cos(th)) > 0.3).astype(float)
    ninv = mask * wp / (1.0 * spectra.ARCMIN) ** 2
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=ninv if "T" in fields else None,
                                     ninv_P=ninv if "E" in fields else None, fields=fields, nthreads=1)
    # exact Gram norm from dense synthesis columns (orthonormal real alm basis)
    l, m = maps.packed_index(ld)
    spin = 0 if fields == "T" else 2
    cols = []
    for k in range(len(l)):
        if l[k] < spin:
            continue
        for comp in range(1 if spin == 0 else 2):
            for ph in ((1.0,) if m[k] == 0 else (1 / np.sqrt(2), 1j / np.sqrt(2))):
                a = np.zeros((1 if spin == 0 else 2, len(l)), complex)
                a[comp, k] = ph
                cols.append(ducc0.sht.synthesis(alm=a, spin=spin, lmax=ld, **hb.sht_info()).ravel())
    F = np.sqrt(wp) * np.array(cols)
    g_max = np.linalg.eigvalsh(F @ F.T)[-1]
    lam = noise.dual_quad_norm()
    assert g_max > 1.01 and g_max <= lam < g_max * (1 + 1e-5)
    op = CurvedLensingOp(ld, lu, band=2 * ld + lu, epsilon=1e-11, nthreads=1)
    wf = WienerFilter(op, _toy_spec(lu, ld) * 1e4, noise=noise, prec=prec)
    M = wf._ensure_dual_cache()["M_static_unl"]
    nc = len(FIELDS[fields])
    I = np.eye(nc * npix)
    Md = np.array([np.concatenate(M(tuple(col.reshape(nc, npix)))) for col in I])
    Md = 0.5 * (Md + Md.T)
    assert np.linalg.eigvalsh(Md)[0] > 0


@pytest.mark.parametrize("offset", [0.0, 1e-6])
def test_dual_quadrature_unequal_rings(offset):
    """On ld+1 GL rings, m=0 spans all ring profiles. Changing the pixel areas can leave closely
    spaced top eigenvalues. Also check a small shift of the rings where GL quadrature no longer applies."""
    from hiphi.iterative.coarse import _make_dual_woodbury_static
    ld = 32
    grid = maps.GLGrid(2 * ld, ld, nthreads=1)
    scale = np.random.default_rng(23).uniform(0.5, 1.5, ld + 1)
    w = grid.wpix * np.repeat(scale, grid.nphi)
    w *= 4 * np.pi / np.sum(w)
    geom = dict(grid.geom, theta=grid.geom["theta"] + offset)
    noise = CurvedPixelNoise(geom, ld, wpix=w, ninv_T=1e6 * w, beam_T=np.ones(ld + 1), fields="T", nthreads=1)
    if offset == 0:
        assert np.isclose(noise.dual_quad_norm(), np.max(w / grid.wpix), rtol=1e-12, atol=0)
    op = CurvedLensingOp(ld, nthreads=1)
    C = np.zeros((ld + 1, 3, 3))
    C[:, 0, 0] = 1
    M = _make_dual_woodbury_static(op, noise, C, "T")
    v = np.repeat((scale == scale.max()).astype(float), grid.nphi)
    assert v @ M((v,))[0] > 0


def test_delens_breakdown_falls_back_to_static(cmb, monkeypatch):
    """Force numerical breakdown with an indefinite preconditioner and check the static fallback."""
    from hiphi.iterative import wiener as W
    nside, ld, lu = 8, 16, 20
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th = hb.pix2ang(np.arange(npix))[:, 0]
    ninv = (np.abs(np.cos(th)) > 0.3) * (4 * np.pi / npix) / (5.0 * spectra.ARCMIN) ** 2
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=ninv, fields="T", nthreads=1)
    op = CurvedLensingOp(ld, lu, band=2 * ld + lu, epsilon=1e-11, nthreads=1)
    wf = WienerFilter(op, _toy_spec(lu, ld), noise=noise)
    rng = np.random.default_rng(5)
    d = (rng.standard_normal(npix),)
    st = op.deflection(_ralm(rng, lu, 1e-3))
    ref = wf.solve(st, d, tol=1e-10, maxiter=400, method="data")[0]
    monkeypatch.setattr(W, "_make_dual_woodbury_delens", lambda *a, **k: (lambda r: tuple(-x for x in r)))
    xw, _, _, info = wf.solve(st, d, tol=1e-10, maxiter=400, method="delens")
    assert info["converged"]
    assert np.max(np.abs(xw - ref)) < 1e-7 * np.max(np.abs(ref))


def test_flat_pixel_noise_stokes_sign():
    """Flat data maps use Q + iU = -(E + iB) e^{2i phi_l} (as flatsky.maps spin components and the HEALPix convention):
    an E mode along the first axis (phi_l = 0) gives Q = -T for the same Fourier coefficients, and along the second
    axis (phi_l = pi/2) Q = +T; U vanishes for both."""
    n, box, ld = 16, np.radians(10.0), 120
    noise = FlatPixelNoise(n, box, ld, ninv_T=np.ones((n, n)), ninv_P=np.ones((n, n)), fields="TEB", nthreads=1)
    for axis, sign in ((0, -1.0), (1, 1.0)):
        a = np.zeros((n, n), complex)
        idx = [0, 0]
        idx[axis] = 3
        a[tuple(idx)] = 1.0
        idx[axis] = n - 3
        a[tuple(idx)] = 1.0
        t, q, u = noise.signal_to_data(np.stack([a, a, 0 * a]))
        assert np.max(np.abs(q - sign * t)) < 1e-13 * np.max(np.abs(t))
        assert np.max(np.abs(u)) < 1e-13 * np.max(np.abs(t))


# ---------------------------------------------------------------------------
# 7. Fast curved-sky T and TEB Wiener filtering (ring-block + CG-Woodbury dual_fcg)
# ---------------------------------------------------------------------------
@pytest.mark.medium
@pytest.mark.parametrize("geom_kind", ["healpix", "gl"])
@pytest.mark.parametrize("fields", ["T", "TEB"])
@pytest.mark.parametrize("apod", [False, True])
def test_curved_t_teb_ring_block_and_cgw_fast(cmb, geom_kind, fields, apod):
    """Masked + anisotropic curved-sky T and TEB (with point-source holes, HEALPix and GL, sharp and apodized)
    converge in tens of iterations at phi = 0 and at lensed phi != 0 (cold and warm) with accurate u and xbar."""
    rng = np.random.default_rng(701)
    ld, lu, Lmax, nside = 64, 84, 64, 32
    dT, fwhm = 30.0, 60.0
    if geom_kind == "healpix":
        hb = ducc0.healpix.Healpix_Base(nside, "RING")
        npix = hb.npix()
        th, ph = hb.pix2ang(np.arange(npix)).T
        wp = np.full(npix, 4.0 * np.pi / npix)
    else:
        gl = maps.GLGrid(2 * ld, ld, nthreads=2)
        npix = len(gl.wpix)
        th = np.repeat(gl.geom["theta"], gl.geom["nphi"].astype(int))
        ph = np.concatenate([p0 + np.arange(int(np_), dtype=float) * (2.0 * np.pi / int(np_))
                             for p0, np_ in zip(gl.geom["phi0"], gl.geom["nphi"])])
        wp = gl.wpix
    vec = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    s_b = np.abs(np.cos(th))
    if apod:
        t = np.clip((s_b - np.sin(np.radians(17.0))) / (np.sin(np.radians(23.0)) - np.sin(np.radians(17.0))), 0.0, 1.0)
        mask = 0.5 * (1.0 - np.cos(np.pi * t))
    else:
        mask = (s_b > np.sin(np.radians(20.0))).astype(float)
    # Add 5 point-source holes outside the Galactic cut
    for hth, hph in [(0.6, 0.5), (0.8, 2.0), (2.4, 1.2), (2.2, 4.0), (1.0, 5.0)]:
        hv = np.array([np.sin(hth) * np.cos(hph), np.sin(hth) * np.sin(hph), np.cos(hth)])
        mask *= (np.arccos(np.clip(vec @ hv, -1.0, 1.0)) > np.radians(2.0)).astype(float)
    aniso = 0.5 + 1.0 * (0.5 * (1.0 + np.sin(th) * np.cos(ph)))
    nT = mask * aniso * wp / (dT * spectra.ARCMIN) ** 2
    nP = mask * aniso * wp / (dT * 1.414 * spectra.ARCMIN) ** 2
    beam = gaussian_beam(fwhm, ld)
    if geom_kind == "healpix":
        noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nP if "E" in fields else None,
                                         beam_T=beam, beam_P=beam, fields=fields, nthreads=2)
    else:
        noise = CurvedPixelNoise.gl(2 * ld, ld, ninv_T=nT, ninv_P=nP if "E" in fields else None,
                                    beam_T=beam, beam_P=beam, fields=fields, nthreads=2)

    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-7, nthreads=2)
    assert mp.cg_method == "dual_fcg" and mp.prec == "multigrid"

    # Verify strict symmetry and positivity of _RingBlockPrecond
    nf = len(FIELDS[fields])
    r1 = np.stack([_ralm(rng, lu, 1.0) for _ in range(nf)])
    r2 = np.stack([_ralm(rng, lu, 1.0) for _ in range(nf)])
    s1, s2 = _dot(mp.op, r1, mp.wf.M(r2)), _dot(mp.op, r2, mp.wf.M(r1))
    assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0)
    assert _dot(mp.op, r1, mp.wf.M(r1)) > 0.0

    # Simulate lensed pixel sky + noise
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi = maps.gaussian_alm(Cp, rng=rng)[0]
    st = mp.op.deflection(phi)
    T0, E0, B0 = maps.gaussian_alm(mp.C, rng=rng)
    x0 = np.stack([[T0, E0, B0][i] for i in FIELDS[fields]])
    Dx = _apply_D(mp.op, st, x0, fields, grad_only_P=mp.wf._zero_B)
    d = tuple(a + b for a, b in zip(noise.signal_to_data(Dx), noise.simulate_noise(rng)))

    # 1. phi = 0 fast solve (both dual_fcg and whitened should converge in < 30 iterations)
    xw0, xb0, u0, info0 = mp.wf.solve(None, d, tol=1e-6, maxiter=50, method="dual_fcg")
    assert info0["converged"] and info0["iters"] < 30
    xw0_ref, xb0_ref, u0_ref, info0_ref = mp.wf.solve(None, d, tol=1e-10, maxiter=80, method="whitened")
    assert info0_ref["converged"]
    assert np.sqrt(_dot(mp.op, u0 - u0_ref, u0 - u0_ref) / _dot(mp.op, u0_ref, u0_ref)) < 1e-4
    assert np.sqrt(_dot(mp.op, xb0 - xb0_ref, xb0 - xb0_ref) / _dot(mp.op, xb0_ref, xb0_ref)) < 1e-4

    # 2. Lensed phi != 0 solve via CG-Woodbury dual_fcg (cold and warm-started)
    xw, xb, u_l, info_l = mp.wf.solve(st, d, tol=1e-6, maxiter=30, method="dual_fcg")
    assert info_l["converged"] and info_l["iters"] < 20
    xw_ref, xb_ref, u_ref, info_ref = mp.wf.solve(st, d, u0=u_l, tol=1e-9, maxiter=30, method="dual_fcg")
    assert info_ref["converged"]
    assert np.sqrt(_dot(mp.op, u_l - u_ref, u_l - u_ref) / _dot(mp.op, u_ref, u_ref)) < 1e-4
    assert np.sqrt(_dot(mp.op, xb - xb_ref, xb - xb_ref) / _dot(mp.op, xb_ref, xb_ref)) < 1e-4
    # Warm-started solve at 0.9 * phi converges in even fewer iterations
    st2 = mp.op.deflection(0.9 * phi)
    _, _, _, info_w = mp.wf.solve(st2, d, u0=u_l, tol=1e-6, maxiter=30, method="dual_fcg")
    assert info_w["converged"] and info_w["iters"] <= max(info_l["iters"], 10)


def test_curved_auto_method_selection_and_special_masks(cmb):
    """Verify auto cg_method selection across curved T regimes, N-S asymmetric declination strips,
    tilted masks (automatic SO(3) rotation), and matrix-free hole Woodbury symmetry."""
    rng = np.random.default_rng(702)
    ld, nside = 48, 32
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    vec = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    wp = 4.0 * np.pi / npix
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)

    # 1. Auto selection across regimes:
    # (a) Shallow (snr_cut <= 15, snr_max <= 1e4) -> data
    n_sh = CurvedPixelNoise.healpix(nside, ld, ninv_T=mask * wp / (1500.0 * spectra.ARCMIN) ** 2,
                                    beam_T=gaussian_beam(120.0, ld), fields="T", nthreads=2)
    mp_sh = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld + 10, noise=n_sh, mf="none", nthreads=2)
    assert mp_sh.cg_method == "data"
    # (b) High-SNR at low l, beam-limited at cut (snr_cut <= 15, snr_max > 1e4) -> dual_fcg + multigrid (the
    #     ring-block whitened CG is the same at phi = 0 but slow or failing at a lensed phi); an explicit method
    #     gets the ring-block preconditioner too, and the lensed solve converges fast
    n_bl = CurvedPixelNoise.healpix(nside, ld, ninv_T=mask * wp / (150.0 * spectra.ARCMIN) ** 2,
                                    beam_T=gaussian_beam(500.0, ld), fields="T", nthreads=2)
    mp_bl = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld + 10, noise=n_bl, mf="none", nthreads=2)
    assert mp_bl.cg_method == "dual_fcg" and mp_bl.prec == "multigrid"
    mp_wh = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld + 10, noise=n_bl, mf="none", nthreads=2, cg_method="whitened")
    assert mp_wh.prec == "multigrid" and isinstance(mp_wh.wf.M, type(mp_bl.wf.M))
    data_bl, phi_bl = mp_bl.simulate(rng=4)
    info_bl = mp_bl.wf.solve(mp_bl.op.deflection(phi_bl), mp_bl.data(*data_bl), tol=1e-6, maxiter=50,
                             method="dual_fcg")[3]
    assert info_bl["converged"] and info_bl["iters"] < 15
    # (c) High-SNR at cut with lu == ld -> dual_fcg + multigrid (CG-Woodbury is much faster at lensed phi)
    n_hi = CurvedPixelNoise.healpix(nside, ld, ninv_T=mask * wp / (30.0 * spectra.ARCMIN) ** 2,
                                    beam_T=gaussian_beam(60.0, ld), fields="T", nthreads=2)
    mp_eq = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld, noise=n_hi, mf="none", nthreads=2)
    assert mp_eq.cg_method == "dual_fcg" and mp_eq.prec == "multigrid"
    # (d) High-SNR at cut with lu > ld -> dual_fcg + multigrid
    mp_gt = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld + 10, noise=n_hi, mf="none", nthreads=2)
    assert mp_gt.cg_method == "dual_fcg" and mp_gt.prec == "multigrid"

    # 2. N-S asymmetric declination strip mask (cos theta in [-0.7, +0.3])
    mask_ns = ((np.cos(th) > -0.7) & (np.cos(th) < 0.3)).astype(float)
    n_ns = CurvedPixelNoise.healpix(nside, ld, ninv_T=mask_ns * wp / (30.0 * spectra.ARCMIN) ** 2,
                                    beam_T=gaussian_beam(60.0, ld), fields="T", nthreads=2)
    mp_ns = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld, noise=n_ns, mf="none", nthreads=2)
    assert not mp_ns.wf.M.blocks["T"].ns_sym
    T, _, _ = maps.gaussian_alm(spectra.matrices(cmb, ld, response="unl")[1], rng=rng)
    d_ns = (n_ns.signal_to_data(T[None])[0] + n_ns.simulate_noise(rng)[0],)
    _, _, _, info_ns = mp_ns.wf.solve(None, d_ns, tol=1e-6, maxiter=40, method="whitened")
    assert info_ns["converged"] and info_ns["iters"] < 15

    # 3. Tilted apodized Galactic cut -> triggers automatic SO(3) rotation, strictly symmetric and fast
    axis = np.array([np.sin(np.radians(50.0)), 0.0, np.cos(np.radians(50.0))])
    s_b = np.abs(vec @ axis)
    t_ap = np.clip((s_b - np.sin(np.radians(15.0))) / (np.sin(np.radians(25.0)) - np.sin(np.radians(15.0))), 0.0, 1.0)
    mask_tilt = 0.5 * (1.0 - np.cos(np.pi * t_ap))
    n_tilt = CurvedPixelNoise.healpix(nside, ld, ninv_T=mask_tilt * wp / (30.0 * spectra.ARCMIN) ** 2,
                                      beam_T=gaussian_beam(60.0, ld), fields="T", nthreads=2)
    mp_tilt = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld, noise=n_tilt, mf="none", nthreads=2)
    assert mp_tilt.wf.M.euler is not None
    r1, r2 = _ralm(rng, ld, 1.0)[None], _ralm(rng, ld, 1.0)[None]
    s1, s2 = _dot(mp_tilt.op, r1, mp_tilt.wf.M(r2)), _dot(mp_tilt.op, r2, mp_tilt.wf.M(r1))
    assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0)
    d_tilt = (n_tilt.signal_to_data(T[None])[0] + n_tilt.simulate_noise(rng)[0],)
    _, _, _, info_tilt = mp_tilt.wf.solve(None, d_tilt, tol=1e-6, maxiter=60, method="whitened")
    assert info_tilt["converged"] and info_tilt["iters"] < 30

    # 4. Verify matrix-free hole Woodbury (per-m dsyrk) matches dense cached hole Woodbury and is symmetric
    #    for both T and TEB (including grouped hole pixels)
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    mask_h = mask.copy()
    for hth, hph in [(0.7, 0.5), (2.3, 1.5), (0.9, 3.5)]:
        hv = np.array([np.sin(hth) * np.cos(hph), np.sin(hth) * np.sin(hph), np.cos(hth)])
        mask_h *= (np.arccos(np.clip(vec @ hv, -1.0, 1.0)) > np.radians(2.5)).astype(float)
    op_h = CurvedLensingOp(ld, ld, band=3 * ld, epsilon=1e-7, nthreads=2)
    C_h = spectra.matrices(cmb, ld, response="unl")[1]
    for flds, mh_cap in [("T", 1500), ("TEB", 1500), ("T", 8)]:
        nP_h = (mask_h * wp / (45.0 * spectra.ARCMIN) ** 2) if "E" in flds else None
        n_h = CurvedPixelNoise.healpix(nside, ld, ninv_T=mask_h * wp / (30.0 * spectra.ARCMIN) ** 2,
                                       ninv_P=nP_h, beam_T=gaussian_beam(60.0, ld),
                                       beam_P=gaussian_beam(60.0, ld) if "E" in flds else None,
                                       fields=flds, nthreads=2)
        M_dense = _RingBlockPrecond(op_h, n_h, C_h, flds, max_hole_modes=mh_cap)
        M_matfree = _RingBlockPrecond(op_h, n_h, C_h, flds, max_hole_modes=mh_cap, hole_cache_mb=0.0)
        assert M_dense.holes["T"].dense is not None and M_matfree.holes["T"].dense is None
        nf_h = len(FIELDS[flds])
        v1 = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf_h)])
        v2 = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf_h)])
        y_d, y_m = M_dense(v1), M_matfree(v1)
        assert np.sqrt(_dot(op_h, y_d - y_m, y_d - y_m) / _dot(op_h, y_d, y_d)) < 1e-10
        for M_op in (M_dense, M_matfree):
            sh1, sh2 = _dot(op_h, v1, M_op(v2)), _dot(op_h, v2, M_op(v1))
            assert abs(sh1 - sh2) < 1e-10 * max(abs(sh1), 1.0)
            assert _dot(op_h, v1, M_op(v1)) > 0.0


def test_end_to_end_masked_curved_t_map_run(cmb):
    """End-to-end warm-started MAPLensing.run() on masked + anisotropic curved-sky HEALPix T
    (Galactic cut + point-source holes + anisotropy, mf='hybrid') converges cleanly, with no warning but that of the few simulations."""
    import warnings
    rng = np.random.default_rng(703)
    nside, ld, lu, Lmax = 32, 64, 84, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    vec = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    wp = 4.0 * np.pi / npix
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    for hth, hph in [(0.6, 0.5), (0.8, 2.0), (2.4, 1.2), (2.2, 4.0)]:
        hv = np.array([np.sin(hth) * np.cos(hph), np.sin(hth) * np.sin(hph), np.cos(hth)])
        mask *= (np.arccos(np.clip(vec @ hv, -1.0, 1.0)) > np.radians(2.0)).astype(float)
    aniso = 0.6 + 0.8 * (0.5 * (1.0 + np.sin(th) * np.cos(ph)))
    ninv_T = mask * aniso * wp / (30.0 * spectra.ARCMIN) ** 2
    beam = gaussian_beam(60.0, ld)
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=ninv_T, beam_T=beam, fields="T", nthreads=2)

    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    T0, _, _ = maps.gaussian_alm(Cu, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi_in = maps.gaussian_alm(Cp, rng=rng)[0]
    opsim = CurvedLensingOp(ld, lu, band=ld + lu + Lmax, epsilon=1e-7, nthreads=2)
    Tl, _, _ = opsim.forward(opsim.deflection(phi_in), T0, None, None)
    T_obs = noise.signal_to_data(Tl[None])[0] + noise.simulate_noise(rng)[0]

    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="hybrid", epsilon=1e-6, nthreads=2)
    assert mp.cg_method == "dual_fcg" and mp.prec == "multigrid"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        res = mp.run(t=T_obs, n_iter=4, init="qe", cg_tol=1e-6, cg_maxiter=40, mf_sims=4, mf_seed=3)
    rec = [w for w in rec if "noise of the mean field from 4 simulations" not in str(w.message)]
    assert not rec, f"unexpected warnings: {[str(w.message) for w in rec]}"
    assert all(r["cg_converged"] for r in res.info)
    assert all(r["cg"] < 25 for r in res.info)
    J = [r["J"] for r in res.info[1:]]
    assert np.all(np.diff(J) <= 1e-6 * abs(J[0]))


@pytest.mark.medium
def test_curved_multiaxis_mask_detection_and_solver(cmb):
    """Non-axisymmetric intersecting masks (twoband, survey: tilted dec band x Galactic cut + anisotropy):
    automatic axis/corner detection, strict SPD symmetry of _MultiAxisRingPrecond, fast convergence at phi = 0
    and lensed phi != 0 (cold and warm) for T, EB and TEB, and clean zero-warning MAPLensing.run()."""
    import warnings

    from hiphi.iterative.maskshape import _detect_disjoint_caps, _detect_mask_axes, _detect_mask_corners
    from hiphi.iterative.ringcombined import _MultiAxisRingPrecond
    rng = np.random.default_rng(711)
    nside, ld, lu, Lmax = 32, 64, 80, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    x, z = np.sin(th) * np.cos(ph), np.cos(th)
    wp = 4.0 * np.pi / npix
    aniso = 0.6 + 0.8 * np.sin(ph) ** 2
    beam = gaussian_beam(45.0, ld)
    a60 = np.radians(60.0)
    zd = z * np.cos(a60) + x * np.sin(a60)

    def _step(val, thr, apod, w=np.radians(3.0)):
        if not apod:
            return (val > thr).astype(float)
        t = np.clip((val - (thr - w)) / (2.0 * w), 0.0, 1.0)
        return 0.5 * (1.0 - np.cos(np.pi * t))

    # 1. Verify mask classification: gal -> 1 axis (_RingBlockPrecond), twoband/survey -> 2 axes + corners
    m_gal = (np.abs(z) > np.sin(np.radians(20.0))).astype(float)
    n_gal = CurvedPixelNoise.healpix(nside, ld, ninv_T=m_gal * aniso * wp / (15.0 * spectra.ARCMIN) ** 2,
                                     beam_T=beam, fields="T", nthreads=2)
    assert _detect_disjoint_caps(n_gal) is None
    assert len(_detect_mask_axes(n_gal)) == 1

    m_twoband = _step(np.abs(z), np.sin(np.radians(20.0)), True) * _step(np.abs(x), np.sin(np.radians(15.0)), True)
    n_tb = CurvedPixelNoise.healpix(nside, ld, ninv_T=m_twoband * aniso * wp / (15.0 * spectra.ARCMIN) ** 2,
                                    beam_T=beam, fields="T", nthreads=2)
    ax_tb = _detect_mask_axes(n_tb)
    assert _detect_disjoint_caps(n_tb) is None and len(ax_tb) == 2
    assert len(_detect_mask_corners(n_tb, ax_tb)) == 8

    # 2. Survey (tilted dec band x Galactic cut) for T and TEB: strict SPD symmetry + fast phi=0 & lensed solves
    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    T0, E0, B0 = maps.gaussian_alm(Cu, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi = maps.gaussian_alm(Cp, rng=rng)[0]

    for fields, apod in [("T", True), ("TEB", True), ("T", False), ("EB", False)]:
        m_surv = (_step(np.abs(z), np.sin(np.radians(20.0)), apod)
                  * _step(zd, np.sin(np.radians(-60.0)), apod)
                  * _step(-zd, -np.sin(np.radians(20.0)), apod))
        nT = m_surv * aniso * wp / (15.0 * spectra.ARCMIN) ** 2
        nP = nT / 2.0
        noise = CurvedPixelNoise.healpix(
            nside, ld, ninv_T=nT if "T" in fields else None, ninv_P=nP if "E" in fields else None,
            beam_T=beam, beam_P=beam, fields=fields, nthreads=2,
        )
        mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-7, nthreads=2)
        if fields == "EB":
            assert mp.cg_method in ("data", "delens")
        else:
            assert mp.cg_method == "dual_fcg" and isinstance(mp.wf.M, _MultiAxisRingPrecond)
            assert mp.wf.M.k_corner > 0
            nf = len(FIELDS[fields])
            r1 = np.stack([_ralm(rng, lu, 1.0) for _ in range(nf)])
            r2 = np.stack([_ralm(rng, lu, 1.0) for _ in range(nf)])
            s1, s2 = _dot(mp.op, r1, mp.wf.M(r2)), _dot(mp.op, r2, mp.wf.M(r1))
            assert abs(s1 - s2) < 1e-11 * max(abs(s1), 1.0)
            assert _dot(mp.op, r1, mp.wf.M(r1)) > 0.0

        st = mp.op.deflection(phi)
        x0 = np.stack([[T0, E0, B0][i] for i in FIELDS[fields]])
        Dx = _apply_D(mp.op, st, x0, fields, grad_only_P=mp.wf._zero_B)
        d = tuple(a + b for a, b in zip(noise.signal_to_data(Dx), noise.simulate_noise(rng)))

        # phi = 0 solve
        maxit0 = 250 if (not apod and fields == "T") else 100
        xw0, xb0, u0, info0 = mp.wf.solve(None, d, tol=1e-6, maxiter=maxit0, method=mp.cg_method)
        assert info0["converged"]
        if apod or fields == "EB":
            assert info0["iters"] < 120

        # lensed cold & warm solves vs tight reference
        xwl, xbl, ul, infol = mp.wf.solve(st, d, tol=1e-6, maxiter=40, method=mp.cg_method)
        assert infol["converged"] and infol["iters"] <= (25 if fields == "EB" else 12)
        xwr, xbr, _, infor = mp.wf.solve(st, d, tol=1e-9, maxiter=80, method=mp.cg_method, u0=ul)
        assert infor["converged"]
        assert np.max(np.abs(xwl - xwr)) / np.max(np.abs(xwr)) < 2e-4
        assert np.max(np.abs(xbl - xbr)) / np.max(np.abs(xbr)) < 1e-4

        _, _, u_prev, _ = mp.wf.solve(mp.op.deflection(0.9 * phi), d, tol=1e-6, maxiter=40, method=mp.cg_method, u0=ul)
        xww, xbw, _, infow = mp.wf.solve(st, d, tol=1e-6, maxiter=40, method=mp.cg_method, u0=u_prev)
        assert infow["converged"] and infow["iters"] <= infol["iters"]
        assert np.max(np.abs(xww - xwr)) / np.max(np.abs(xwr)) < 2e-4

    # 3. Clean zero-warning end-to-end MAP run on apodized survey T
    m_s = (_step(np.abs(z), np.sin(np.radians(20.0)), True)
           * _step(zd, np.sin(np.radians(-60.0)), True)
           * _step(-zd, -np.sin(np.radians(20.0)), True))
    n_s = CurvedPixelNoise.healpix(nside, ld, ninv_T=m_s * aniso * wp / (15.0 * spectra.ARCMIN) ** 2,
                                   beam_T=beam, fields="T", nthreads=2)
    mp_run = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=n_s, mf="hybrid", epsilon=1e-6, nthreads=2)
    Tl = mp_run.op.forward(mp_run.op.deflection(phi), T0, None, None)[0]
    T_obs = n_s.signal_to_data(Tl[None])[0] + n_s.simulate_noise(rng)[0]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        res = mp_run.run(t=T_obs, n_iter=3, init="qe", cg_tol=1e-6, cg_maxiter=40, mf_sims=2, mf_seed=5)
    rec = [w for w in rec if "noise of the mean field from 2 simulations" not in str(w.message)]
    assert not rec, f"unexpected warnings: {[str(w.message) for w in rec]}"
    assert all(r["cg_converged"] for r in res.info)
    J = [r["J"] for r in res.info[1:]]
    assert np.all(np.diff(J) <= 1e-5 * abs(J[0]))


@pytest.mark.medium
def test_curved_disjoint_caps_dual_bj(cmb):
    """Disconnected non-coaxial axisymmetric survey caps select _DisjointCapPrecond and converge in ~10-20
    outer iterations at phi = 0 and lensed phi != 0 (cold and warm) with anisotropic depth."""
    from hiphi.iterative.ringcombined import _DisjointCapPrecond
    rng = np.random.default_rng(712)
    nside, ld, lu, Lmax = 32, 64, 80, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    x, y, z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    wp = 4.0 * np.pi / npix
    c1 = np.array([0.8, 0.0, 0.6]); c1 /= np.linalg.norm(c1)
    c2 = np.array([-0.6, 0.5, -0.62]); c2 /= np.linalg.norm(c2)
    r1 = np.arccos(np.clip(x * c1[0] + y * c1[1] + z * c1[2], -1.0, 1.0))
    r2 = np.arccos(np.clip(x * c2[0] + y * c2[1] + z * c2[2], -1.0, 1.0))
    cap1 = 0.5 * (1.0 - np.cos(np.pi * np.clip((np.radians(28.0) - r1) / np.radians(5.0), 0.0, 1.0)))
    cap2 = 0.5 * (1.0 - np.cos(np.pi * np.clip((np.radians(28.0) - r2) / np.radians(5.0), 0.0, 1.0)))
    mask = np.maximum(cap1, cap2)
    aniso = 0.6 + 0.8 * np.sin(ph) ** 2
    nT = mask * aniso * wp / (15.0 * spectra.ARCMIN) ** 2
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, beam_T=gaussian_beam(45.0, ld), fields="T", nthreads=2)
    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-7, nthreads=2)
    assert mp.cg_method == "dual_fcg" and isinstance(mp.wf.M, _DisjointCapPrecond)
    v1, v2 = _ralm(rng, lu, 1.0)[None], _ralm(rng, lu, 1.0)[None]
    s1, s2 = _dot(mp.op, v1, mp.wf.M(v2)), _dot(mp.op, v2, mp.wf.M(v1))
    assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0) and _dot(mp.op, v1, mp.wf.M(v1)) > 0.0

    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    T0, _, _ = maps.gaussian_alm(Cu, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi = maps.gaussian_alm(Cp, rng=rng)[0]
    st = mp.op.deflection(phi)
    Tl = mp.op.forward(st, T0, None, None)[0]
    d = (noise.signal_to_data(Tl[None])[0] + noise.simulate_noise(rng)[0],)

    xw0, xb0, _, info0 = mp.wf.solve(None, d, tol=1e-6, maxiter=35, method=mp.cg_method)
    assert info0["converged"] and info0["iters"] <= 25
    xwl, xbl, ul, infol = mp.wf.solve(st, d, tol=1e-6, maxiter=35, method=mp.cg_method)
    assert infol["converged"] and infol["iters"] <= 25
    xwr, xbr, _, infor = mp.wf.solve(st, d, tol=1e-9, maxiter=60, method=mp.cg_method, u0=ul)
    assert infor["converged"]
    assert np.max(np.abs(xwl - xwr)) / np.max(np.abs(xwr)) < 1e-4
    assert np.max(np.abs(xbl - xbr)) / np.max(np.abs(xbr)) < 1e-4
    _, _, u_prev, _ = mp.wf.solve(mp.op.deflection(0.9 * phi), d, tol=1e-6, maxiter=35, method=mp.cg_method, u0=ul)
    _, _, _, infow = mp.wf.solve(st, d, tol=1e-6, maxiter=35, method=mp.cg_method, u0=u_prev)
    assert infow["converged"] and infow["iters"] <= infol["iters"]


def test_curved_congruence_sharing_and_ultra_high_cn(cmb):
    """Congruence wrapper shares unlensed ring-block Cholesky across wf.M, CG-Woodbury Clen, and wf_qe.M
    (strictly symmetric and accurate for TEB with C_unl^BB = 0), and ultra-high C/N_max > 1e10 converges cleanly."""
    from hiphi.iterative.ringcombined import _CongruenceRingPrecond
    rng = np.random.default_rng(713)
    nside, ld, lu, Lmax = 32, 64, 80, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    wp = 4.0 * np.pi / npix
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    aniso = 0.6 + 0.8 * np.sin(ph) ** 2
    nT = mask * aniso * wp / (15.0 * spectra.ARCMIN) ** 2
    nP = nT / 2.0
    beam = gaussian_beam(30.0, ld)
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nP, beam_T=beam, beam_P=beam, fields="TEB", nthreads=2)
    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-7, nthreads=2)
    _, M_len, _, _, _ = mp.wf._get_ring_len()
    assert isinstance(M_len, _CongruenceRingPrecond)
    assert M_len.M_unl is mp.wf.M
    assert mp.wf_qe.M is M_len
    # Strict symmetry and positivity of _CongruenceRingPrecond (including lmax_unl > lmax_dat padding)
    v1 = np.stack([_ralm(rng, lu, 1.0) for _ in range(3)])
    v2 = np.stack([_ralm(rng, lu, 1.0) for _ in range(3)])
    s1, s2 = _dot(mp.op, v1, M_len(v2)), _dot(mp.op, v2, M_len(v1))
    assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0) and _dot(mp.op, v1, M_len(v1)) > 0.0

    # Verify wf_qe solve with shared M_len converges fast and accurately
    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    T0, E0, B0 = maps.gaussian_alm(Cu, rng=rng)
    x0 = np.stack([T0, E0, B0])
    from hiphi.iterative.operators import _cut
    d = tuple(a + b for a, b in zip(noise.signal_to_data(np.stack([_cut(a, ld) for a in x0])),
                                    noise.simulate_noise(rng)))
    _, _, _, info_qe = mp.wf_qe.solve(None, d, tol=1e-6, maxiter=50, method=mp.cg_method)
    assert info_qe["converged"] and info_qe["iters"] < 35

    # Ultra-high C/N_max ~ 1.8e10 lensed CG-Woodbury convergence
    nT_hi = mask * aniso * wp / (1.0 * spectra.ARCMIN) ** 2
    n_hi = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT_hi, beam_T=gaussian_beam(10.0, ld), fields="T", nthreads=2)
    mp_hi = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=n_hi, mf="none", epsilon=1e-8, nthreads=2)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi = maps.gaussian_alm(Cp, rng=rng)[0]
    st = mp_hi.op.deflection(phi)
    Tl = mp_hi.op.forward(st, T0, None, None)[0]
    d_hi = (n_hi.signal_to_data(Tl[None])[0] + n_hi.simulate_noise(rng)[0],)
    _, _, _, info_hi = mp_hi.wf.solve(st, d_hi, tol=1e-6, maxiter=80, method=mp_hi.cg_method)
    assert info_hi["converged"] and info_hi["iters"] < 75


def test_curved_mask_classification_guards(cmb):
    """Disjoint-patch detection rejects masks with small observed islands (they would get no block, leaving M
    singular) and Galactic cuts whose centroids are shifted by a large hole; wf_qe only shares a congruence-wrapped
    preconditioner (the op_d-based fallback cannot act on lmax_unl > lmax_dat vectors)."""
    from hiphi.iterative.maskshape import _detect_disjoint_caps
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.ringcombined import _make_curved_ring_precond
    nside, ld, lu = 32, 64, 80
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    V = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    wp = 4.0 * np.pi / npix

    def disc(c, rdeg):
        c = np.asarray(c, float) / np.linalg.norm(c)
        return np.arccos(np.clip(V @ c, -1.0, 1.0)) < np.radians(rdeg)

    beam = gaussian_beam(45.0, ld)
    caps = (disc([0.8, 0.0, 0.6], 28) | disc([-0.6, 0.5, -0.62], 28)).astype(float)
    n_caps = CurvedPixelNoise.healpix(nside, ld, ninv_T=caps * wp, beam_T=beam, fields="T")
    assert _detect_disjoint_caps(n_caps) is not None
    island = np.maximum(caps, disc([0.0, -0.95, 0.1], 8).astype(float))
    n_isl = CurvedPixelNoise.healpix(nside, ld, ninv_T=island * wp, beam_T=beam, fields="T")
    assert _detect_disjoint_caps(n_isl) is None
    gal = (np.abs(V[:, 2]) > np.sin(np.radians(20.0))).astype(float)
    gal[disc([0.5, 0.3, 0.8], 12)] = 0.0
    n_gal = CurvedPixelNoise.healpix(nside, ld, ninv_T=gal * wp / (10.0 * spectra.ARCMIN) ** 2, beam_T=beam, fields="T")
    assert _detect_disjoint_caps(n_gal) is None
    op = CurvedLensingOp(ld, lu, nthreads=1)
    C = spectra.matrices(cmb, lu, response="unl")[1]
    assert isinstance(_make_curved_ring_precond(op, n_gal, C, "T"), _RingBlockPrecond)

    nT = gal * wp / (0.01 * spectra.ARCMIN) ** 2
    n_deep = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nT / 2, beam_T=beam, beam_P=beam, fields="TEB")
    mp = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=lu, noise=n_deep, mf="none", epsilon=1e-7, prec="multigrid")
    v = np.stack([_ralm(np.random.default_rng(k), lu) for k in range(3)])
    out = mp.wf_qe.M(v)
    assert out.shape == v.shape and np.all(np.isfinite(out))


def test_pixel_noise_robustness(cmb):
    """Uniform HEALPix noise is not isotropic (inexact quadrature), so the pixel-noise preconditioners stay on;
    non-power-of-two nside; inverse-variance maps without data; a pixel-noise 'whitened' solve reported as
    converged has an accurate xbar."""
    A = spectra.ARCMIN
    nside, lmax = 16, 32
    npix = 12 * nside ** 2
    wp = 4 * np.pi / npix
    uni = CurvedPixelNoise.healpix(nside, lmax, ninv_T=np.full(npix, wp / (2 * A) ** 2), fields="T", nthreads=2)
    gl = maps.GLGrid(2 * lmax, lmax)
    assert not uni.is_uniform
    assert CurvedPixelNoise.gl(2 * lmax, lmax, ninv_T=gl.wpix / (2 * A) ** 2, fields="T").is_uniform
    mp = MAPLensing(spec=cmb, Lmax=lmax, lmax_unl=lmax + 8, noise=uni, mf="none", nthreads=2)
    data, phi = mp.simulate(rng=1)
    d = mp.data(*data)
    for st in (None, mp.op.deflection(phi)):
        info = mp.wf.solve(st, d, tol=1e-6, maxiter=200, method=mp.cg_method)[3]
        assert info["converged"] and info["iters"] < 40          # hundreds with the isotropic preconditioner

    # whitened with the two-level preconditioner: |M r| / |M b| alone stopped with xbar wrong by 10%
    noise = CurvedPixelNoise.healpix(nside, lmax, ninv_T=np.full(npix, wp / (30 * A) ** 2), fields="T", nthreads=2,
                                     beam_T=gaussian_beam(1100.0, lmax))
    kw = dict(spec=cmb, Lmax=lmax, lmax_unl=lmax + 12, noise=noise, mf="none", nthreads=2)
    mw = MAPLensing(cg_method="whitened", prec="twolevel", **kw)
    ref = MAPLensing(cg_method="dual_fcg", **kw)
    data, phi = mw.simulate(rng=1)
    d, st = mw.data(*data), mw.op.deflection(phi)
    xb, info = np.asarray(mw.wf.solve(st, d, tol=1e-6, maxiter=300, method="whitened")[1::2], dtype=object)
    xb0 = ref.wf.solve(st, d, tol=1e-10, maxiter=300, method="dual_fcg")[1]
    assert info["converged"]
    assert np.sqrt(_dot(mw.op, xb - xb0, xb - xb0) / _dot(mw.op, xb0, xb0)) < 1e-4

    # non-power-of-two nside: coarsening by pixel centres (the NESTED sums need a hierarchical nside)
    nside, lmax = 24, 48
    npix = 12 * nside ** 2
    nv = np.full(npix, (4 * np.pi / npix) / (30 * A) ** 2)
    nv[:npix // 10] = 0.0
    noise = CurvedPixelNoise.healpix(nside, lmax, ninv_P=nv, beam_P=gaussian_beam(60.0, lmax), fields="EB", nthreads=2)
    deg = noise.degrade(16)
    assert deg.nside == 8 and np.isclose(deg.ninv_P[0].sum(), nv.sum(), rtol=1e-12)
    mp = MAPLensing(spec=cmb, Lmax=lmax, lmax_unl=lmax + 8, noise=noise, mf="none", nthreads=2)
    assert len(mp.run(*mp.simulate(rng=1)[0], n_iter=1).phi) >= 2

    with pytest.raises(ValueError, match="no data"):
        CurvedPixelNoise.healpix(8, 16, ninv_T=np.zeros(768), fields="T")
    with pytest.raises(ValueError, match="no data"):
        FlatPixelNoise(16, np.radians(5.0), 300, ninv_P=np.zeros((16, 16)), fields="EB")


def test_dual_fallback_and_cap_classification(cmb):
    """A 'delens' solve that stalls at a lensed phi under a sharp mask continues with the flexible CG and converges;
    two caps are classified as disjoint patches at every resolution."""
    from hiphi.iterative.maskshape import _detect_disjoint_caps
    A = spectra.ARCMIN
    n, box, ld = 32, np.radians(10.0), 500
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    mask = ((X > 0.12) & (X < 0.88) & (Y > 0.12) & (Y < 0.88)).astype(float)
    noise = FlatPixelNoise(n, box, ld, ninv_P=mask * (box / n) ** 2 / (1.414 * A) ** 2, beam_P=gaussian_beam(4.0, ld),
                           fields="EB", nthreads=2)
    mp = MAPLensing(spec=cmb, Lmax=ld, lmax_unl=ld + 150, noise=noise, mf="none", nthreads=2, epsilon=1e-10)
    assert mp.cg_method == "delens"
    data, phi = mp.simulate(rng=1)
    d, st = mp.data(*data), mp.op.deflection(phi)
    xb, info = np.asarray(mp.wf.solve(st, d, tol=1e-6, maxiter=200, method="delens")[1::2], dtype=object)
    assert info["converged"] and 200 < info["iters"] < 400          # stalled, then finished by the flexible CG
    xb0 = mp.wf.solve(st, d, tol=1e-9, maxiter=400, method="dual_fcg")[1]
    assert np.sqrt(mp.op.dot(xb - xb0, xb - xb0) / mp.op.dot(xb0, xb0)) < 1e-4

    for nside in (8, 16, 32):                # 64 bins straddled the edge of the polar cap at nside 16
        hb = ducc0.healpix.Healpix_Base(nside, "RING")
        th, ph = hb.pix2ang(np.arange(hb.npix())).T
        caps = ((np.cos(th) > np.cos(np.radians(35.0))) | (np.sin(th) * np.cos(ph) > np.cos(np.radians(30.0))))
        nz = CurvedPixelNoise.healpix(nside, 2 * nside, ninv_T=caps * (4 * np.pi / hb.npix()) / (30 * A) ** 2, fields="T")
        found = _detect_disjoint_caps(nz)
        assert found is not None and len(found) == 2


def test_masked_edge_cases(cmb):
    """degrade with a coarse nside that does not divide the map's; forecast refuses a separate noise model."""
    import hiphi
    from hiphi.iterative import CurvedPixelNoise, IsotropicNoise, MAPLensing, gaussian_beam
    for nside, mn, lc, nc in ((16, 6, 20, 12), (16, 4, 10, 8), (24, 4, 10, 8), (12, 4, 20, 12)):
        npix = 12 * nside ** 2
        ninv = np.random.default_rng(0).uniform(0.5, 1.5, npix)
        nz = CurvedPixelNoise.healpix(nside, 24, ninv_T=ninv, beam_T=gaussian_beam(60.0, 24), fields="T")
        c = nz.degrade(lc, min_nside=mn)
        assert c.nside == nc and np.isclose(c.ninv_T.sum(), ninv.sum(), rtol=1e-12)
    exp = hiphi.Experiment(delta_T=5.0, fwhm=5.0, lmin=2, lmax_T=60, lmax_P=60)
    mp = MAPLensing(exp, "T", sky="full", spec=cmb, Lmax=60)
    assert mp.forecast(n_iter=1).Lmax == 60
    mp2 = MAPLensing(exp, "T", sky="full", spec=cmb, Lmax=60, noise=IsotropicNoise(mp.op, 2.0 * mp.noise.Ninv, "T"))
    with pytest.raises(ValueError, match="separate noise"):
        mp2.forecast(n_iter=1)


def _root_is_node(blocks):
    """Whether the first block (m = 0) is a hierarchical factor, not a dense one, in the packed or the Python format"""
    return bool(blocks.forest["node_type"][0]) if blocks.forest is not None else blocks.factors[0][0][0] == "node"


def test_curved_hodlr_ring_block_and_holes(cmb):
    """HODLR _RingBlockPrecond is SPD, matches exact dense blocks across T/TEB
    and N-S symmetric/asymmetric masks, and works identically with both dense and matrix-free hole Woodbury."""
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    rng = np.random.default_rng(901)
    nside, ld, lu = 32, 64, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    wp = 4.0 * np.pi / npix
    x, y, z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    beam = gaussian_beam(30.0, ld)
    C = spectra.matrices(cmb, lu, response="unl")[1]
    op = CurvedLensingOp(ld, lu, nthreads=2)

    # 1. N-S symmetric Galactic cut with point-source holes (T and TEB; dense & matfree hole Woodbury)
    mask = (np.abs(z) > np.sin(np.radians(20.0))).astype(float)
    for c in rng.standard_normal((12, 3)):
        c /= np.linalg.norm(c)
        mask *= ((x * c[0] + y * c[1] + z * c[2]) < np.cos(np.radians(3.0))).astype(float)
    nT = mask * (0.6 + 0.8 * np.sin(ph) ** 2) * wp / (5.0 * spectra.ARCMIN) ** 2
    noise_T = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, beam_T=beam, fields="T", nthreads=2)
    M_dense = _RingBlockPrecond(op, noise_T, C, "T", hodlr_n0=1000, hole_cache_mb=64.0)
    M_hodlr_d = _RingBlockPrecond(op, noise_T, C, "T", hodlr_n0=12, hole_cache_mb=64.0)
    M_hodlr_mf = _RingBlockPrecond(op, noise_T, C, "T", hodlr_n0=12, hole_cache_mb=0.0)
    # Confirm internal HODLR nodes were actually constructed on m=0
    assert _root_is_node(M_hodlr_d.blocks["T"])
    assert M_hodlr_d.holes["T"].dense is not None and M_hodlr_mf.holes["T"].dense is None
    v1, v2 = _ralm(rng, lu, 1.0)[None], _ralm(rng, lu, 1.0)[None]
    for M_h in (M_hodlr_d, M_hodlr_mf):
        s1, s2 = _dot(op, v1, M_h(v2)), _dot(op, v2, M_h(v1))
        assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0)
        assert _dot(op, v1, M_h(v1)) > 0.0
        yd, yh = M_dense(v1), M_h(v1)
        rel = np.sqrt(_dot(op, yh - yd, yh - yd) / _dot(op, yd, yd))
        assert rel < 1e-4

    # 2. N-S asymmetric mask + TEB with HODLR
    mask_asym = ((z > -0.6) & (z < 0.8) & (np.abs(z) > 0.25)).astype(float)
    nT_a = mask_asym * wp / (10.0 * spectra.ARCMIN) ** 2
    noise_teb = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT_a, ninv_P=nT_a / 2.0,
                                         beam_T=beam, beam_P=beam, fields="TEB", nthreads=2)
    M_teb_d = _RingBlockPrecond(op, noise_teb, C, "TEB", hodlr_n0=1000, hole_correction=False)
    M_teb_h = _RingBlockPrecond(op, noise_teb, C, "TEB", hodlr_n0=16, hole_correction=False)
    assert not M_teb_h.blocks["T"].ns_sym and _root_is_node(M_teb_h.blocks["T"])
    vt1 = np.stack([_ralm(rng, lu, 1.0) for _ in range(3)])
    vt2 = np.stack([_ralm(rng, lu, 1.0) for _ in range(3)])
    st1, st2 = _dot(op, vt1, M_teb_h(vt2)), _dot(op, vt2, M_teb_h(vt1))
    assert abs(st1 - st2) < 1e-12 * max(abs(st1), 1.0) and _dot(op, vt1, M_teb_h(vt1)) > 0.0
    yt_d, yt_h = M_teb_d(vt1), M_teb_h(vt1)
    assert np.sqrt(_dot(op, yt_h - yt_d, yt_h - yt_d) / _dot(op, yt_d, yt_d)) < 5e-3


@pytest.mark.medium
def test_curved_phi0_pert_fgmres_and_variational_J(cmb):
    """Zero-cancellation phi = 0 perturbation FGMRES matches tight reference in X_WF, Xbar and variational J_data
    (including TEB with C_unl^BB = 0), caches (u_0, Xbar_0) across phi, warm-starts via _pert_eta (returning 0 iters
    at the same phi), preserves _pert_eta in compact_warm_start, and falls back cleanly when Clen is omitted."""
    from hiphi.iterative.wiener import WienerFilter, compact_warm_start
    rng = np.random.default_rng(902)
    nside, ld, lu, Lmax = 32, 64, 80, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    wp = 4.0 * np.pi / npix
    x, z = np.sin(th) * np.cos(ph), np.cos(th)
    a60 = np.radians(60.0)
    zd = z * np.cos(a60) + x * np.sin(a60)
    ap = np.radians(3.0)
    mg = 0.5 * (1.0 - np.cos(np.pi * np.clip((np.arcsin(np.abs(z)) - np.radians(20.0)) / ap, 0.0, 1.0)))
    md1 = 0.5 * (1.0 - np.cos(np.pi * np.clip((np.arcsin(zd) - np.radians(-60.0)) / ap, 0.0, 1.0)))
    md2 = 0.5 * (1.0 - np.cos(np.pi * np.clip((np.radians(20.0) - np.arcsin(zd)) / ap, 0.0, 1.0)))
    mask = mg * md1 * md2
    nT = mask * (0.6 + 0.8 * np.sin(ph) ** 2) * wp / (15.0 * spectra.ARCMIN) ** 2
    beam = gaussian_beam(30.0, ld)
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nT / 2.0,
                                     beam_T=beam, beam_P=beam, fields="TEB", nthreads=2)
    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-8, nthreads=2)
    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    T0, E0, B0 = maps.gaussian_alm(Cu, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi = maps.gaussian_alm(Cp, rng=rng)[0]
    st = mp.op.deflection(phi)
    st2 = mp.op.deflection(0.9 * phi)
    xl = np.stack(mp.op.forward(st, T0, E0, B0))
    d = tuple(a + b for a, b in zip(noise.signal_to_data(xl), noise.simulate_noise(rng)))

    # Tight reference at tol=1e-9 (the recomputed residual has a floor ~1e-10 set by the lensing epsilon=1e-8)
    xwf_ref, xbar_ref, u_ref, info_ref = mp.wf.solve(st, d, tol=1e-9, maxiter=40, method="dual_fcg")
    assert info_ref["converged"] and getattr(u_ref, "_pert_eta", None) is not None
    assert len(mp.wf._phi0_pert_cache) == 1
    J_ref = noise.data_quad(d, xbar_ref, r_ninv_r=info_ref["r_ninv_r"], u=u_ref, op=mp.op)

    # Cold solve at tol=1e-6 (cache already warm from same data d)
    xwf, xbar, u1, info1 = mp.wf.solve(st, d, tol=1e-6, maxiter=30, method="dual_fcg")
    assert info1["converged"] and info1["iters"] <= 8
    J1 = noise.data_quad(d, xbar, r_ninv_r=info1["r_ninv_r"], u=u1, op=mp.op)
    assert np.max(np.abs(xwf - xwf_ref)) / np.max(np.abs(xwf_ref)) < 1e-4
    assert np.max(np.abs(xbar - xbar_ref)) / np.max(np.abs(xbar_ref)) < 1e-5
    assert abs(J1 - J_ref) / abs(J_ref) < 1e-9

    # Warm start at same phi returns 0 iterations, and compact_warm_start preserves _pert_eta
    u1_c = compact_warm_start(u1)
    assert getattr(u1_c, "_pert_eta", None) is not None
    _, _, _, info_same = mp.wf.solve(st, d, u0=u1_c, tol=1e-6, maxiter=30, method="dual_fcg")
    assert info_same["converged"] and info_same["iters"] == 0

    # Warm start from nearby phi (0.9 * phi -> phi) reuses cache without adding a new cache entry
    _, _, u2, _ = mp.wf.solve(st2, d, tol=1e-6, maxiter=30, method="dual_fcg")
    assert len(mp.wf._phi0_pert_cache) == 1
    _, _, _, info_w = mp.wf.solve(st, d, u0=u2, tol=1e-6, maxiter=30, method="dual_fcg")
    assert info_w["converged"] and info_w["iters"] <= info1["iters"]

    # Omitting Clen with C_unl^BB = 0 falls back cleanly to standard CG-Woodbury dual_fcg
    wf_nolen = WienerFilter(mp.op, Cu, noise=noise, prec="multigrid")
    xwf_nl, xbar_nl, u_nl, info_nl = wf_nolen.solve(st, d, tol=1e-6, maxiter=30, method="dual_fcg")
    assert info_nl["converged"] and getattr(u_nl, "_pert_eta", None) is None
    assert np.max(np.abs(xbar_nl - xbar_ref)) / np.max(np.abs(xbar_ref)) < 1e-4

    # A beam with response at l < 2 (where S_len vanishes) must not use the perturbation identity
    beam0 = gaussian_beam(30.0, ld, lmin=0)
    noise0 = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nT / 2.0, beam_T=beam0, beam_P=beam,
                                      fields="TEB", nthreads=2)
    wf0 = WienerFilter(mp.op, Cu, noise=noise0, Clen=mp.wf._Clen_arr, prec="multigrid")
    _, _, u_b0, info_b0 = wf0.solve(st, d, tol=1e-6, maxiter=30, method="dual_fcg")
    assert info_b0["converged"] and getattr(u_b0, "_pert_eta", None) is None


def test_curved_corner_galerkin_matfree_and_gl_proj(cmb):
    """Matrix-free corner Galerkin operator in _MultiAxisRingPrecond is strictly symmetric positive semi-definite
    and exercises exact GL(4*l_c, 2*l_c) projection when noise.npix > (2*l_c + 1)*(4*l_c + 1)."""
    from hiphi.iterative.ringcombined import _MultiAxisRingPrecond
    rng = np.random.default_rng(903)
    # nside=32 -> npix=12288 > (2*32+1)*(4*32+1)=8385, exercising the exact GL projection branch cleanly
    nside, ld = 32, 32
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    wp = 4.0 * np.pi / npix
    x, z = np.sin(th) * np.cos(ph), np.cos(th)
    a60 = np.radians(60.0)
    zd = z * np.cos(a60) + x * np.sin(a60)
    mask = ((np.abs(z) > np.sin(np.radians(20.0))) & (zd > np.sin(np.radians(-60.0)))
            & (zd < np.sin(np.radians(20.0)))).astype(float)
    nT = mask * wp / (5.0 * spectra.ARCMIN) ** 2
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, beam_T=gaussian_beam(45.0, ld), fields="T", nthreads=2)
    op = CurvedLensingOp(ld, ld, nthreads=2)
    Cu = spectra.matrices(cmb, ld, response="unl")[1]
    M = _MultiAxisRingPrecond(op, noise, Cu, "T")
    assert M.active and M._Bc is not None and M.k_corner > 0
    v1, v2 = _ralm(rng, ld, 1.0)[None], _ralm(rng, ld, 1.0)[None]
    s1 = _dot(op, v1, M._Bc(v2))
    s2 = _dot(op, v2, M._Bc(v1))
    assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0)
    assert _dot(op, v1, M._Bc(v1)) >= -1e-14
    sm1, sm2 = _dot(op, v1, M(v2)), _dot(op, v2, M(v1))
    assert abs(sm1 - sm2) < 1e-12 * max(abs(sm1), 1.0) and _dot(op, v1, M(v1)) > 0.0


@pytest.mark.medium
def test_curved_deep_pol_delens_pert_and_eb_auto(cmb):
    """Deep curved-sky TEB and EB trigger delensing-enhanced perturbation FGMRES (C_unl^BB=0, snr_B_obs > 0.3),
    curved pure EB auto-selects dual_fcg/multigrid on deep single-axis masks (and data on shallow masks),
    and qe_start populates wf._phi0_pert_cache so the first lensed solve reuses it."""
    rng = np.random.default_rng(904)
    nside, ld, lu, Lmax = 64, 128, 160, 128
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    wp = 4.0 * np.pi / npix
    sb = np.abs(np.cos(th))
    t = np.clip((sb - np.sin(np.radians(17.0))) / (np.sin(np.radians(23.0)) - np.sin(np.radians(17.0))), 0.0, 1.0)
    mask = 0.5 * (1.0 - np.cos(np.pi * t))
    aniso = 0.7 + 0.8 * np.sin(th) ** 2
    beam = gaussian_beam(3.0, ld, lmin=2)
    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    T0, E0, B0 = maps.gaussian_alm(Cu, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi = maps.gaussian_alm(Cp, rng=rng)[0]

    # Shallow EB -> auto keeps "data"
    nP_sh = mask * aniso * wp / (80.0 * spectra.ARCMIN) ** 2
    noise_sh = CurvedPixelNoise.healpix(nside, ld, ninv_P=nP_sh, beam_P=beam, fields="EB", nthreads=2)
    mp_sh = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise_sh, mf="none", nthreads=2)
    assert mp_sh.cg_method == "data"

    # Deep TEB and EB (dT=2.0, dP=2.83 -> snr_B_obs > 3)
    dT, dP = 2.0, 2.0 * np.sqrt(2.0)
    nT = mask * aniso * wp / (dT * spectra.ARCMIN) ** 2
    nP = mask * aniso * wp / (dP * spectra.ARCMIN) ** 2
    for fields in ("EB", "TEB"):
        noise = CurvedPixelNoise.healpix(
            nside, ld,
            ninv_T=nT if "T" in fields else None, ninv_P=nP,
            beam_T=beam if "T" in fields else None, beam_P=beam,
            fields=fields, nthreads=2,
        )
        mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-7, nthreads=2)
        assert mp.cg_method == "dual_fcg" and mp.prec == "multigrid"
        st = mp.op.deflection(phi)
        Tl, El, Bl = mp.op.forward(st, T0 if "T" in fields else None, E0, B0)
        xl = np.stack([a for a in (Tl, El, Bl) if a is not None])
        d = tuple(a + b for a, b in zip(noise.signal_to_data(xl), noise.simulate_noise(rng)))

        # qe_start seeds wf._phi0_pert_cache for the exact data map d
        assert len(mp.wf._phi0_pert_cache) == 0
        if fields == "EB":
            phi_qe = mp.qe_start(q=d[0], u=d[1], cg_tol=1e-5, cg_maxiter=80)
        else:
            phi_qe = mp.qe_start(d[0], q=d[1], u=d[2], cg_tol=1e-5, cg_maxiter=80)
        assert np.all(np.isfinite(phi_qe)) and len(mp.wf._phi0_pert_cache) == 1

        # Lensed solve uses delensing-enhanced perturbation FGMRES and reuses the cached phi=0 entry
        xwf, xbar, u1, inf1 = mp.wf.solve(st, d, tol=1e-6, maxiter=30, method=mp.cg_method)
        assert inf1["converged"] and inf1["iters"] <= 14 and len(mp.wf._phi0_pert_cache) == 1
        xwr, xbr, ur, infr = mp.wf.solve(st, d, tol=1e-9, maxiter=40, method=mp.cg_method, u0=u1)
        assert infr["converged"]
        J1 = noise.data_quad(d, xbar, r_ninv_r=inf1["r_ninv_r"], u=u1, op=mp.op)
        Jr = noise.data_quad(d, xbr, r_ninv_r=infr["r_ninv_r"], u=ur, op=mp.op)
        assert np.sqrt(_dot(mp.op, xwf - xwr, xwf - xwr) / _dot(mp.op, xwr, xwr)) < 5e-5
        assert np.sqrt(_dot(mp.op, xbar - xbr, xbar - xbr) / _dot(mp.op, xbr, xbr)) < 1e-5
        assert abs(J1 - Jr) / abs(Jr) < 1e-9


def test_curved_spin2_hole_woodbury(cmb):
    """Spin-2 hole Woodbury K_P matches direct I - U_P^T M_ring U_P to < 1e-11 for EB and TEB (both C_BB=0 and
    C_BB>0), keeps the combined T+P preconditioner strictly SPD symmetric, and accelerates resolved pol holes."""
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.wiener import WienerFilter
    rng = np.random.default_rng(905)
    # 1. Exactness and strict SPD symmetry at nside=32, ld=48
    nside, ld = 32, 48
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    wp = 4.0 * np.pi / npix
    V = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    obs = np.flatnonzero(np.abs(np.cos(th)) > np.sin(np.radians(25.0)))
    for c in V[rng.choice(obs, size=6, replace=False)]:
        mask[(V @ c) > np.cos(np.radians(3.0))] = 0.0
    nT = mask * wp / (3.0 * spectra.ARCMIN) ** 2
    nP = mask * wp / (4.24 * spectra.ARCMIN) ** 2
    beam = gaussian_beam(3.0, ld, lmin=2)
    op = CurvedLensingOp(ld, ld, band=3 * ld, epsilon=1e-7, nthreads=2)
    for fields in ("EB", "TEB"):
        nf = len(FIELDS[fields])
        noise = CurvedPixelNoise.healpix(
            nside, ld,
            ninv_T=nT if "T" in fields else None, ninv_P=nP,
            beam_T=beam if "T" in fields else None, beam_P=beam,
            fields=fields, nthreads=2,
        )
        for resp in ("unl", "len"):
            C = spectra.matrices(cmb, ld, response=resp)[0 if resp == "len" else 1]
            M = _RingBlockPrecond(op, noise, C, fields, hole_correction="force", hodlr_n0=1000)
            holes = M.holes["E"]
            (_, cf_P, K_P_inv), = holes.K_inv
            n_col = holes.n
            K_dir = np.zeros((n_col, n_col))
            for j in range(n_col):
                ej = np.zeros(n_col); ej[j] = 1.0
                K_dir[:, j] = ej - holes.project(M._apply_mblock_batch(holes.expand(ej)[None])[0])
            if cf_P is not None:
                L = np.tril(cf_P[0]) if cf_P[1] else np.triu(cf_P[0])
                K_fast = (L @ L.T) if cf_P[1] else (L.T @ L)
            else:
                K_fast = np.linalg.inv(K_P_inv)
            assert np.linalg.norm(K_fast - K_dir) / np.linalg.norm(K_dir) < 1e-11
            v1 = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf)])
            v2 = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf)])
            s1, s2 = _dot(op, v1, M(v2)), _dot(op, v2, M(v1))
            assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0) and _dot(op, v1, M(v1)) > 0.0

    # 2. Resolved polarization holes converge much faster with spin-2 Woodbury than without
    nside2, ld2 = 64, 128
    hb2 = ducc0.healpix.Healpix_Base(nside2, "RING")
    npix2 = hb2.npix()
    th2, ph2 = hb2.pix2ang(np.arange(npix2)).T
    wp2 = 4.0 * np.pi / npix2
    V2 = np.column_stack([np.sin(th2) * np.cos(ph2), np.sin(th2) * np.sin(ph2), np.cos(th2)])
    mask2 = (np.abs(np.cos(th2)) > np.sin(np.radians(20.0))).astype(float)
    obs2 = np.flatnonzero(np.abs(np.cos(th2)) > np.sin(np.radians(26.0)))
    for c in V2[rng.choice(obs2, size=8, replace=False)]:
        mask2[(V2 @ c) > np.cos(np.radians(3.5))] = 0.0
    nP2 = mask2 * wp2 / (3.0 * spectra.ARCMIN) ** 2
    beam2 = gaussian_beam(3.0, ld2, lmin=2)
    noise2 = CurvedPixelNoise.healpix(nside2, ld2, ninv_P=nP2, beam_P=beam2, fields="EB", nthreads=2)
    op2 = CurvedLensingOp(ld2, ld2, band=3 * ld2, epsilon=1e-7, nthreads=2)
    Cu2 = spectra.matrices(cmb, ld2, response="unl")[1]
    _, E2, B2 = maps.gaussian_alm(Cu2, rng=rng)
    d2 = tuple(a + b for a, b in zip(noise2.signal_to_data(np.stack([E2, B2])), noise2.simulate_noise(rng)))
    M_no = _RingBlockPrecond(op2, noise2, Cu2, "EB", hole_correction=False)
    M_sp2 = _RingBlockPrecond(op2, noise2, Cu2, "EB", hole_correction=True)
    assert "E" in M_sp2.holes
    _, _, _, inf_no = WienerFilter(op2, Cu2, fields="EB", noise=noise2, prec="multigrid", _shared_M=M_no).solve(
        None, d2, tol=1e-6, maxiter=150, method="whitened"
    )
    _, _, _, inf_sp2 = WienerFilter(op2, Cu2, fields="EB", noise=noise2, prec="multigrid", _shared_M=M_sp2).solve(
        None, d2, tol=1e-6, maxiter=150, method="whitened"
    )
    assert inf_sp2["converged"] and inf_sp2["iters"] <= max(10, inf_no["iters"] // 2)


def test_curved_separate_l_mb_caps(cmb):
    """Separate per-field l_mb_T and l_mb_E caps automatically choose l_mb_E < l_mb_T when E reaches C/N = 2
    below T, accept tuple and dict ring_lmax overrides, stay strictly SPD symmetric, and converge cleanly."""
    from hiphi.iterative.harmonic import _auto_l_mb_fields
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.wiener import WienerFilter
    rng = np.random.default_rng(906)
    # 1. Verify realistic 3 uK' T / 4.24 uK' P cap split at lmax=3000 (E drops below C/N=2 near l~2300)
    sp3 = spectra.camb_spectra(3050)
    Cu3 = spectra.matrices(sp3, 3000, response="unl")[1]
    hb0 = ducc0.healpix.Healpix_Base(32, "RING")
    wp0 = 4.0 * np.pi / hb0.npix()
    nT3 = np.full(hb0.npix(), wp0 / (3.0 * spectra.ARCMIN) ** 2); nT3[:50] = 0.0
    nP3 = np.full(hb0.npix(), wp0 / (3.0 * np.sqrt(2.0) * spectra.ARCMIN) ** 2); nP3[:50] = 0.0
    b3 = gaussian_beam(3.0, 3000, lmin=2)
    noise3 = CurvedPixelNoise.healpix(32, 3000, ninv_T=nT3, ninv_P=nP3, beam_T=b3, beam_P=b3, fields="TEB", nthreads=1)
    caps3 = _auto_l_mb_fields(noise3, Cu3, "TEB", 3000, None)
    assert caps3["T"] == 3000 and 2150 <= caps3["E"] <= 2450 and caps3["B"] == 0

    # 2. Strict SPD symmetry and convergence with l_mb_E < l_mb_T and l_mb_T < l_mb_E (tuple & dict caps)
    nside, ld = 32, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, _ = hb.pix2ang(np.arange(hb.npix())).T
    wp = 4.0 * np.pi / hb.npix()
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    nT = mask * wp / (500.0 * spectra.ARCMIN) ** 2
    nP = mask * wp / (100.0 * spectra.ARCMIN) ** 2
    beam = gaussian_beam(300.0, ld, lmin=2)
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nP, beam_T=beam, beam_P=beam, fields="TEB", nthreads=2)
    op = CurvedLensingOp(ld, ld, band=3 * ld, epsilon=1e-7, nthreads=2)
    Cu = spectra.matrices(cmb, ld, response="unl")[1]
    T0, E0, B0 = maps.gaussian_alm(Cu, rng=rng)
    d = tuple(a + b for a, b in zip(noise.signal_to_data(np.stack([T0, E0, B0])), noise.simulate_noise(rng)))

    for rcap, exp_T, exp_E in [((56, 32), 56, 32), ({"T": 32, "E": 56}, 32, 56)]:
        M = _RingBlockPrecond(op, noise, Cu, "TEB", l_mb_max=rcap, hole_correction=False)
        assert M.l_mb_fields["T"] == exp_T and M.l_mb_fields["E"] == exp_E
        v1 = np.stack([_ralm(rng, ld, 1.0) for _ in range(3)])
        v2 = np.stack([_ralm(rng, ld, 1.0) for _ in range(3)])
        s1, s2 = _dot(op, v1, M(v2)), _dot(op, v2, M(v1))
        assert abs(s1 - s2) < 1e-12 * max(abs(s1), 1.0) and _dot(op, v1, M(v1)) > 0.0
        _, _, _, inf = WienerFilter(op, Cu, fields="TEB", noise=noise, prec="multigrid", _shared_M=M).solve(
            None, d, tol=1e-6, maxiter=80, method="whitened"
        )
        assert inf["converged"]


def test_curved_grad_qd_zero_fast_path():
    """Fast phi = 0 regular-SHT path in CurvedLensingOp.grad_qd matches the irregular path to < 1e-12."""
    rng = np.random.default_rng(907)
    ld, lu, Lmax = 32, 40, 32
    op = CurvedLensingOp(ld, lu, band=ld + lu + Lmax, epsilon=1e-13, nthreads=2)
    st0 = op.deflection(np.zeros(len(op.ells("dat")), dtype=np.complex128))
    assert st0["is_zero"]
    st_gen = dict(st0, is_zero=False)
    aT, aE, aB = _ralm(rng, ld, 1.0), _ralm(rng, ld, 1.0), _ralm(rng, ld, 1.0)
    bT, bE, bB = _ralm(rng, lu, 1.0), _ralm(rng, lu, 1.0), _ralm(rng, lu, 1.0)
    for a, b in [((aT, None, None), (bT, None, None)),
                 ((None, aE, aB), (None, bE, bB)),
                 ((aT, aE, aB), (bT, bE, bB))]:
        g_fast, c_fast = op.grad_qd(st0, a, b, Lmax)
        g_gen, c_gen = op.grad_qd(st_gen, a, b, Lmax)
        assert np.max(np.abs(g_fast - g_gen)) / max(np.max(np.abs(g_gen)), 1e-30) < 1e-12
        assert np.max(np.abs(c_fast - c_gen)) / max(np.max(np.abs(c_gen)), 1e-30) < 1e-12


def test_curved_holes_non_power_of_two_nside_and_disjoint_caps(cmb):
    """Grouped T and spin-2 hole corrections work at a non-power-of-two nside (NEST ordering is unavailable there, so
    holes are grouped on the NEST pixels of the next power of two), and disjoint-cap patches share the parent's
    per-field multipole caps."""
    from hiphi.iterative.maskshape import _hole_nest_keys
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.ringcombined import _DisjointCapPrecond
    nside, ld = 24, 48
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    wp = 4.0 * np.pi / npix
    V = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    nest, wp_nest = _hole_nest_keys(nside, np.arange(npix))
    assert wp_nest == pytest.approx(4.0 * np.pi / (12 * 32 ** 2)) and len(np.unique(nest)) == npix
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    rng = np.random.default_rng(3)
    obs = np.flatnonzero(np.abs(np.cos(th)) > np.sin(np.radians(32.0)))
    for c in V[rng.choice(obs, size=12, replace=False)]:
        mask[(V @ c) > np.cos(np.radians(9.0))] = 0.0
    nP = mask * wp / (1.0 * spectra.ARCMIN) ** 2
    beam = gaussian_beam(2.0, ld, lmin=2)
    op = CurvedLensingOp(ld, ld, band=3 * ld, epsilon=1e-7, nthreads=2)
    C = spectra.matrices(cmb, ld, response="len")[0]
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_P=nP, beam_P=beam, fields="EB", nthreads=2)
    M = _RingBlockPrecond(op, noise, C, "EB", hole_correction="force", max_hole_modes_P=50)
    assert "E" in M.holes
    v = np.stack([_ralm(rng, ld) for _ in range(2)])
    assert np.all(np.isfinite(M(v)))
    noiseT = CurvedPixelNoise.healpix(nside, ld, ninv_T=nP, beam_T=beam, fields="T", nthreads=2)
    MT = _RingBlockPrecond(op, noiseT, C, "T", max_hole_modes=50)
    assert np.all(np.isfinite(MT(v[:1])))
    # two caps with very different depths: each patch uses the full-noise caps
    deep = (V @ np.array([0.0, 0.0, 1.0])) > np.cos(np.radians(30.0))
    shallow = (V @ np.array([1.0, 0.0, 0.0])) > np.cos(np.radians(30.0))
    nP2 = (deep * 1.0 + shallow * 1e-4) * wp / (1.0 * spectra.ARCMIN) ** 2
    noise2 = CurvedPixelNoise.healpix(nside, ld, ninv_P=nP2, beam_P=beam, fields="EB", nthreads=2)
    Md = _DisjointCapPrecond(op, noise2, C, "EB")
    assert len(Md.patches) == 2
    for _, _, M_c in Md.patches:
        assert M_c.l_mb_fields == Md.l_mb_fields


def test_packed_c_hodlr_forest_equivalence_and_batch(cmb, monkeypatch):
    """Packed lower-triangular C/OpenMP HODLR forest matches Python HODLR to < 1e-13 for K=1 (planar)
    and K=4 (interleaved), both N-S symmetric and asymmetric TEB, while reducing factor memory."""
    from hiphi.iterative import _clib as _hc
    from hiphi.iterative.harmonic import _CurvedDatOp
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.ringcombined import _CongruenceRingPrecond
    if _hc.lib() is None:
        pytest.skip("C HODLR compiler unavailable")
    rng = np.random.default_rng(911)
    nside, ld = 32, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    wp = 4.0 * np.pi / hb.npix()
    beam = gaussian_beam(30.0, ld, lmin=2)
    Cu = spectra.matrices(cmb, ld, response="unl")[1]
    Cl = spectra.matrices(cmb, ld, response="len")[0]
    op = CurvedLensingOp(ld, ld, band=3 * ld, epsilon=1e-7, nthreads=2)

    for asym in (False, True):
        m = ((np.cos(th) > -0.6) & (np.cos(th) < 0.8) & (np.abs(np.cos(th)) > 0.25)).astype(float) if asym else (
            (np.abs(np.cos(th)) > 0.3).astype(float)
        )
        nT = m * wp / (5.0 * spectra.ARCMIN) ** 2
        nP = nT / 2.0
        noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nP, beam_T=beam, beam_P=beam, fields="TEB", nthreads=2)
        M_c = _RingBlockPrecond(op, noise, Cu, "TEB", hodlr_n0=12, hole_correction=False)
        assert M_c._clib is not None and all(M_c.blocks[f].forest is not None for f in "TE")
        monkeypatch.setattr(_hc, "lib", lambda: None)
        M_py = _RingBlockPrecond(op, noise, Cu, "TEB", hodlr_n0=12, hole_correction=False)
        monkeypatch.undo()
        assert M_py._clib is None
        assert M_c.factor_nbytes() < M_py.factor_nbytes()

        R_batch = np.stack([np.stack([_ralm(rng, ld, 1.0) for _ in range(3)]) for _ in range(4)])
        # K=1 planar & K=4 interleaved
        y_c1, y_p1 = M_c(R_batch[0]), M_py(R_batch[0])
        assert np.max(np.abs(y_c1 - y_p1)) / np.max(np.abs(y_p1)) < 1e-13
        y_cb, y_pb = M_c.apply_batch(R_batch), M_py.apply_batch(R_batch)
        assert np.max(np.abs(y_cb - y_pb)) / np.max(np.abs(y_pb)) < 1e-13
        # Congruence wrapper batched equivalence (including C_unl^BB = 0 -> C_len^BB > 0)
        Mc_c = _CongruenceRingPrecond(M_c, _CurvedDatOp(op), noise, Cu, Cl, "TEB")
        Mc_p = _CongruenceRingPrecond(M_py, _CurvedDatOp(op), noise, Cu, Cl, "TEB")
        z_c, z_p = Mc_c.apply_batch(R_batch), Mc_p.apply_batch(R_batch)
        assert np.max(np.abs(z_c - z_p)) / np.max(np.abs(z_p)) < 1e-13


def test_curved_zero_ring_pruning_exact():
    """Omitting all-zero masked rings in CurvedPixelNoise matches full-ring transforms to < 1e-13."""
    rng = np.random.default_rng(912)
    nside, ld = 32, 48
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    wp = 4.0 * np.pi / npix
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(25.0))).astype(float)
    aniso = 0.6 + 0.8 * np.sin(ph) ** 2
    nT = mask * aniso * wp
    qq = mask * aniso * wp
    uu = mask * (0.9 * aniso) * wp
    qu = 0.25 * np.sqrt(qq * uu)
    beam = gaussian_beam(30.0, ld, lmin=2)

    for fields, nP in [("T", None), ("EB", qq), ("TEB", (qq, qu, uu))]:
        nm_pruned = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT if "T" in fields else None,
                                             ninv_P=nP if "E" in fields else None,
                                             beam_T=beam if "T" in fields else None,
                                             beam_P=beam if "E" in fields else None,
                                             fields=fields, nthreads=2)
        nm_pruned._ensure_obs_rings()
        if "T" in fields:
            assert nm_pruned._obs_pix_T is not None and len(nm_pruned._obs_geom_T["theta"]) < len(nm_pruned.geom["theta"])
        if "E" in fields:
            assert nm_pruned._obs_pix_P is not None and len(nm_pruned._obs_geom_P["theta"]) < len(nm_pruned.geom["theta"])
        nm_full = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT if "T" in fields else None,
                                           ninv_P=nP if "E" in fields else None,
                                           beam_T=beam if "T" in fields else None,
                                           beam_P=beam if "E" in fields else None,
                                           fields=fields, nthreads=2)
        nm_full._obs_rings_ready = True
        if "T" in fields:
            nm_full._obs_geom_T = nm_full.geom; nm_full._obs_pix_T = None; nm_full._obs_ninv_T = nm_full.ninv_T
        if "E" in fields:
            nm_full._obs_geom_P = nm_full.geom; nm_full._obs_pix_P = None; nm_full._obs_ninv_P = nm_full.ninv_P

        nf = len(FIELDS[fields])
        x = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf)])
        d = tuple(rng.standard_normal(npix) for _ in range(len(nm_full.signal_to_data(x))))
        a1, a2 = nm_pruned.apply_Ninv(x), nm_full.apply_Ninv(x)
        assert np.max(np.abs(a1 - a2)) / np.max(np.abs(a2)) < 1e-13
        h1, h2 = nm_pruned.data_to_harm(d), nm_full.data_to_harm(d)
        assert np.max(np.abs(h1 - h2)) / np.max(np.abs(h2)) < 1e-13
        (xb1, rq1), (xb2, rq2) = nm_pruned.residual_xbar(d, x), nm_full.residual_xbar(d, x)
        assert np.max(np.abs(xb1 - xb2)) / np.max(np.abs(xb2)) < 1e-13
        assert abs(rq1 - rq2) / max(abs(rq2), 1e-30) < 1e-13


def test_batched_zero_solve_and_hybrid_mf_equivalence(cmb, monkeypatch):
    """WienerFilter.solve_zero_batch (both pixel and is_harm_signal=True) and batched MCMeanField at phi=0
    match sequential solves to < 1e-8 for TEB and EB with lmax_unl > lmax_dat."""
    from hiphi.iterative.meanfield import MCMeanField
    from hiphi.iterative.operators import _cut
    rng = np.random.default_rng(913)
    nside, ld, lu, Lmax = 32, 48, 60, 48
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    wp = 4.0 * np.pi / hb.npix()
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    aniso = 0.6 + 0.8 * np.sin(ph) ** 2
    beam = gaussian_beam(30.0, ld, lmin=2)
    Cu = spectra.matrices(cmb, lu, response="unl")[1]

    for fields in ("TEB", "EB"):
        nT = mask * aniso * wp / (10.0 * spectra.ARCMIN) ** 2 if "T" in fields else None
        nP = mask * aniso * wp / (14.0 * spectra.ARCMIN) ** 2
        noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nP,
                                         beam_T=beam if "T" in fields else None, beam_P=beam,
                                         fields=fields, nthreads=2)
        mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="hybrid", epsilon=1e-7, nthreads=2)
        wf = mp.wf
        assert wf.can_batch_zero(mp.cg_method)

        # Compare batched pixel & harmonic-signal solves against sequential solve
        idx = list(FIELDS[fields])
        xs = [np.stack([[maps.gaussian_alm(Cu, rng=rng)][0][i] for i in idx]) for _ in range(3)]
        Dxs = [np.stack([_cut(a, ld) for a in x]) for x in xs]
        ds = [noise.signal_to_data(Dx) for Dx in Dxs]
        res_seq = [wf.solve(None, d, tol=1e-9, maxiter=100, method=mp.cg_method) for d in ds]
        res_bpix = wf.solve_zero_batch(ds, is_harm_signal=False, tol=1e-9, maxiter=100, method=mp.cg_method)
        res_bhrm = wf.solve_zero_batch(Dxs, is_harm_signal=True, tol=1e-9, maxiter=100, method=mp.cg_method)
        for s_r, p_r, h_r in zip(res_seq, res_bpix, res_bhrm):
            for other in (p_r, h_r):
                assert np.max(np.abs(other[0] - s_r[0])) / np.max(np.abs(s_r[0])) < 1e-8
                assert np.max(np.abs(other[1] - s_r[1])) / np.max(np.abs(s_r[1])) < 1e-8

        # Compare batched vs unbatched MCMeanField.evaluate at phi = 0 (sig_cv)
        mc_b = MCMeanField(mp.op, wf, Lmax, n_sims=3, seed=5, method="sig_cv")
        g_batch, _ = mc_b.evaluate(None, cg_tol=1e-8, cg_maxiter=100, cg_method=mp.cg_method)
        monkeypatch.setattr(wf, "can_batch_zero", lambda *a, **k: False)
        mc_s = MCMeanField(mp.op, wf, Lmax, n_sims=3, seed=5, method="sig_cv")
        g_seq, _ = mc_s.evaluate(None, cg_tol=1e-8, cg_maxiter=100, cg_method=mp.cg_method)
        monkeypatch.undo()
        assert np.max(np.abs(g_batch - g_seq)) / np.max(np.abs(g_seq)) < 1e-7


def _has_kl_modes(holes):
    """Whether the correction uses Karhunen-Loeve modes, several of them on a pixel, not single pixels or groups of pixels"""
    return max(P.getnnz(axis=1).max() for P in holes.P) > 1


def test_per_hole_kl_lowrank_woodbury_T_and_P(cmb):
    """Large HEALPix hole masks (> max_hole_modes) use the per-hole Karhunen-Loeve low-rank Woodbury basis
    with colatitude-overlap coupled SPD capacitance K_C for T and pure-E spin-2 P (including C_BB > 0), cutting
    iterations sharply over no-holes."""
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    rng = np.random.default_rng(914)
    nside, ld = 64, 128
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    th, ph = hb.pix2ang(np.arange(npix)).T
    V = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    wp = 4.0 * np.pi / npix
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    obs = np.flatnonzero(np.abs(np.cos(th)) > np.sin(np.radians(26.0)))
    # 18 holes of 3.2 deg -> ~550 hole pixels (> max_hole_modes=300 below), l*r = 7.15 >= 5.0
    for c in V[rng.choice(obs, size=18, replace=False)]:
        mask[(V @ c) > np.cos(np.radians(3.2))] = 0.0
    n_hpix = int(np.sum((np.abs(np.cos(th)) > np.sin(np.radians(20.0))) & (mask == 0)))
    assert n_hpix > 400
    nT = mask * wp / (3.0 * spectra.ARCMIN) ** 2
    nP = nT / 2.0
    beam = gaussian_beam(10.0, ld, lmin=2)
    op = CurvedLensingOp(ld, ld, band=3 * ld, epsilon=1e-7, nthreads=2)
    Cu = spectra.matrices(cmb, ld, response="unl")[1]
    Cl = spectra.matrices(cmb, ld, response="len")[0]
    T0, E0, B0 = maps.gaussian_alm(Cu, rng=rng)

    for fields, C_use in [("TEB", Cu), ("EB", Cl)]:
        noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT if "T" in fields else None,
                                         ninv_P=nP, beam_T=beam if "T" in fields else None,
                                         beam_P=beam, fields=fields, nthreads=2)
        M_kl = _RingBlockPrecond(op, noise, C_use, fields, hole_correction=True,
                                 max_hole_modes=300, max_hole_modes_P=300)
        assert _has_kl_modes(M_kl.holes["E"])
        if "T" in fields:
            assert M_kl.holes["T"].dense is None and _has_kl_modes(M_kl.holes["T"])
        nf = len(FIELDS[fields])
        v1 = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf)])
        v2 = np.stack([_ralm(rng, ld, 1.0) for _ in range(nf)])
        s1, s2 = _dot(op, v1, M_kl(v2)), _dot(op, v2, M_kl(v1))
        assert abs(s1 - s2) < 1e-10 * max(abs(s1), 1.0) and _dot(op, v1, M_kl(v1)) > 0.0

        idx = list(FIELDS[fields])
        d = tuple(a + b for a, b in zip(noise.signal_to_data(np.stack([[T0, E0, B0][i] for i in idx])),
                                        noise.simulate_noise(rng)))
        M_no = _RingBlockPrecond(op, noise, C_use, fields, hole_correction=False)
        _, _, _, inf_no = WienerFilter(op, C_use, fields=fields, noise=noise, prec="multigrid", _shared_M=M_no).solve(
            None, d, tol=1e-6, maxiter=120, method="whitened"
        )
        _, _, _, inf_kl = WienerFilter(op, C_use, fields=fields, noise=noise, prec="multigrid", _shared_M=M_kl).solve(
            None, d, tol=1e-6, maxiter=120, method="whitened"
        )
        assert inf_kl["converged"] and inf_kl["iters"] <= max(15, inf_no["iters"] // 2)


@pytest.mark.medium
def test_curved_holes_common_colatitude_and_cbb(cmb):
    """Regression test:
    1. Many holes at a common colatitude (strong ring coupling) stay coupled and converge fast for T, TEB and EB
       (both exact per-pixel <= max_hole_modes and colatitude-clustered KL > max_hole_modes_P).
    2. Pure-E spin-2 hole Woodbury stays strictly SPD with no overshoot when C_BB > 0 (beating no-holes)."""
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    rng = np.random.default_rng(61)
    nside, ld = 64, 128
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    V = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    wp = 4.0 * np.pi / hb.npix()
    beam = gaussian_beam(10.0, ld, lmin=2)
    Cl = spectra.matrices(cmb, ld, response="len")[0]
    Cu = spectra.matrices(cmb, ld, response="unl")[1]
    op = CurvedLensingOp(ld, ld, band=3 * ld, epsilon=1e-7, nthreads=2)
    gal = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    aniso = 0.6 + 0.8 * np.sin(ph) ** 2

    # 1. 40 holes of 2.5 deg along a single colatitude ring (~780 hole pixels)
    m_ring = gal.copy()
    for k in range(40):
        t0 = 1.2 + np.radians(rng.uniform(-1.0, 1.0))
        p0 = 2.0 * np.pi * (k + rng.uniform(0.0, 0.5)) / 40
        cc = np.array([np.sin(t0) * np.cos(p0), np.sin(t0) * np.sin(p0), np.cos(t0)])
        m_ring[(V @ cc) > np.cos(np.radians(2.5))] = 0.0
    nT_r = m_ring * aniso * wp / (3.0 * spectra.ARCMIN) ** 2
    nP_r = nT_r / 2.0

    for fields, CC, mhm_p in [("EB", Cl, 1000), ("EB", Cl, 300), ("TEB", Cu, 1000), ("T", Cu, 1000)]:
        noise = CurvedPixelNoise.healpix(
            nside, ld,
            ninv_T=nT_r if "T" in fields else None,
            ninv_P=nP_r if "E" in fields else None,
            beam_T=beam if "T" in fields else None,
            beam_P=beam if "E" in fields else None,
            fields=fields, nthreads=2,
        )
        idx = list(FIELDS[fields])
        X = np.stack([maps.gaussian_alm(CC, rng=rng)[i] for i in idx])
        d = tuple(a + b for a, b in zip(noise.signal_to_data(X), noise.simulate_noise(rng)))
        M_h = _RingBlockPrecond(op, noise, CC, fields, hole_correction=True, max_hole_modes_P=mhm_p)
        M_n = _RingBlockPrecond(op, noise, CC, fields, hole_correction=False)
        if fields == "EB" and mhm_p == 300:
            assert _has_kl_modes(M_h.holes["E"])
        _, _, _, inf_h = WienerFilter(op, CC, fields=fields, noise=noise, prec="multigrid", _shared_M=M_h).solve(
            None, d, tol=1e-6, maxiter=120, method="whitened"
        )
        _, _, _, inf_n = WienerFilter(op, CC, fields=fields, noise=noise, prec="multigrid", _shared_M=M_n).solve(
            None, d, tol=1e-6, maxiter=120, method="whitened"
        )
        assert inf_h["converged"] and inf_h["iters"] <= 40
        assert (not inf_n["converged"]) or inf_h["iters"] < inf_n["iters"]

    # 2. 6 holes of 3 deg on EB with C_BB > 0 (must strictly beat no-holes, with no capacitance overshoot)
    m_6 = gal.copy()
    obs = np.flatnonzero(np.abs(np.cos(th)) > np.sin(np.radians(26.0)))
    for c in V[rng.choice(obs, size=6, replace=False)]:
        m_6[(V @ c) > np.cos(np.radians(3.0))] = 0.0
    nP_6 = m_6 * aniso * wp / (4.24 * spectra.ARCMIN) ** 2
    noise6 = CurvedPixelNoise.healpix(nside, ld, ninv_P=nP_6, beam_P=beam, fields="EB", nthreads=2)
    X6 = np.stack([maps.gaussian_alm(Cl, rng=rng)[i] for i in (1, 2)])
    d6 = tuple(a + b for a, b in zip(noise6.signal_to_data(X6), noise6.simulate_noise(rng)))
    M6_h = _RingBlockPrecond(op, noise6, Cl, "EB", hole_correction=True)
    M6_n = _RingBlockPrecond(op, noise6, Cl, "EB", hole_correction=False)
    _, _, _, inf6_h = WienerFilter(op, Cl, fields="EB", noise=noise6, prec="multigrid", _shared_M=M6_h).solve(
        None, d6, tol=1e-6, maxiter=120, method="whitened"
    )
    _, _, _, inf6_n = WienerFilter(op, Cl, fields="EB", noise=noise6, prec="multigrid", _shared_M=M6_n).solve(
        None, d6, tol=1e-6, maxiter=120, method="whitened"
    )
    assert inf6_h["converged"] and inf6_h["iters"] < inf6_n["iters"]


def test_congruence_cbb_permode_and_minor_guards(cmb, monkeypatch, tmp_path):
    """Regression tests:
    - _CongruenceRingPrecond C fast path matches Python path for C_unl^BB > 0 and nonzero TB/EB cross terms.
    - PerMode.__call__ C path matches Python path without holding a per-instance _call_cache.
    - Inactive _RingBlockPrecond.factor_nbytes() returns 0.
    - _apply_2x2 validates shapes/lengths and handles float32 / non-contiguous inputs.
    - the run-time compilation of the kernels removes its temporary .so.tmp file when compilation fails."""
    import os

    from hiphi.iterative import _clib as _hc
    from hiphi.iterative.harmonic import PerMode, _CurvedDatOp
    from hiphi.iterative.hodlr import _apply_2x2
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.ringcombined import _CongruenceRingPrecond
    if _hc.lib() is None:
        pytest.skip("C HODLR compiler unavailable")
    rng = np.random.default_rng(922)
    nside, ld = 32, 48
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, _ = hb.pix2ang(np.arange(hb.npix())).T
    wp = 4.0 * np.pi / hb.npix()
    beam = gaussian_beam(30.0, ld, lmin=2)
    op = CurvedLensingOp(ld, ld, band=3 * ld, epsilon=1e-7, nthreads=2)
    Cu_base = np.array(spectra.matrices(cmb, ld, response="unl")[1], copy=True)
    Cl_base = np.array(spectra.matrices(cmb, ld, response="len")[0], copy=True)

    # 1. Inactive _RingBlockPrecond.factor_nbytes() == 0 (uniform depth on an exact Gauss-Legendre quadrature; a
    #    uniform HEALPix depth is pixel noise, as its quadrature is not exact)
    gl_u = maps.GLGrid(2 * ld, ld)
    n_unif = CurvedPixelNoise.gl(2 * ld, ld, ninv_T=gl_u.wpix / (10.0 * spectra.ARCMIN) ** 2, beam_T=beam,
                                 fields="T", nthreads=2)
    assert n_unif.is_uniform
    M_inact = _RingBlockPrecond(op, n_unif, Cu_base, "T")
    assert not M_inact.active and M_inact.factor_nbytes() == 0

    # 2. _CongruenceRingPrecond C vs Python with C_unl^BB > 0 and with nonzero TB/EB cross terms
    mask = (np.abs(np.cos(th)) > 0.3).astype(float)
    nT = mask * wp / (5.0 * spectra.ARCMIN) ** 2
    nP = nT / 2.0
    noise_teb = CurvedPixelNoise.healpix(nside, ld, ninv_T=nT, ninv_P=nP, beam_T=beam, beam_P=beam,
                                         fields="TEB", nthreads=2)
    noise_eb = CurvedPixelNoise.healpix(nside, ld, ninv_P=nP, beam_P=beam, fields="EB", nthreads=2)
    Cu_bb = Cu_base.copy()
    Cu_bb[:, 2, 2] = 0.3 * Cl_base[:, 2, 2]
    Cu_cross = Cu_bb.copy()
    Cl_cross = Cl_base.copy()
    for arr in (Cu_cross, Cl_cross):
        tb = 0.05 * np.sqrt(np.maximum(arr[:, 0, 0] * arr[:, 2, 2], 0.0))
        eb = 0.05 * np.sqrt(np.maximum(arr[:, 1, 1] * arr[:, 2, 2], 0.0))
        arr[:, 0, 2] = arr[:, 2, 0] = tb
        arr[:, 1, 2] = arr[:, 2, 1] = eb

    for fields, nm, Cu_t, Cl_t in [("TEB", noise_teb, Cu_bb, Cl_base),
                                   ("EB", noise_eb, Cu_bb, Cl_base),
                                   ("TEB", noise_teb, Cu_cross, Cl_cross),
                                   ("EB", noise_eb, Cu_cross, Cl_cross)]:
        nf = len(FIELDS[fields])
        M_c = _RingBlockPrecond(op, nm, Cu_t, fields, hodlr_n0=12, hole_correction=False)
        Mc_c = _CongruenceRingPrecond(M_c, _CurvedDatOp(op), nm, Cu_t, Cl_t, fields)
        monkeypatch.setattr(_hc, "lib", lambda: None)
        M_p = _RingBlockPrecond(op, nm, Cu_t, fields, hodlr_n0=12, hole_correction=False)
        Mc_p = _CongruenceRingPrecond(M_p, _CurvedDatOp(op), nm, Cu_t, Cl_t, fields)
        monkeypatch.undo()
        R3 = np.stack([np.stack([_ralm(rng, ld, 1.0) for _ in range(nf)]) for _ in range(3)])
        y1_c, y1_p = Mc_c(R3[0]), Mc_p(R3[0])
        assert np.max(np.abs(y1_c - y1_p)) / np.max(np.abs(y1_p)) < 1e-13
        y3_c, y3_p = Mc_c.apply_batch(R3), Mc_p.apply_batch(R3)
        assert np.max(np.abs(y3_c - y3_p)) / np.max(np.abs(y3_p)) < 1e-13

    # 3. PerMode zero-RAM C kernel vs Python fallback (including TB/EB cross terms)
    pm = PerMode(op, Cu_cross, "dat", "TEB")
    assert not hasattr(pm, "_call_cache")
    x_teb = np.stack([_ralm(rng, ld, 1.0) for _ in range(3)])
    y_pm_c = pm(x_teb)
    assert not hasattr(pm, "_call_cache")
    monkeypatch.setattr(_hc, "lib", lambda: None)
    y_pm_py = pm(x_teb)
    monkeypatch.undo()
    assert np.max(np.abs(y_pm_c - y_pm_py)) / np.max(np.abs(y_pm_py)) < 1e-14

    # 4. _apply_2x2 input validation and non-contiguous / float32 handling
    dll = _hc.lib()
    nalm = len(x_teb[0])
    a00 = rng.standard_normal(nalm); a01 = rng.standard_normal(nalm)
    a10 = rng.standard_normal(nalm); a11 = rng.standard_normal(nalm)
    with pytest.raises(ValueError):
        _apply_2x2(dll, (a00[:-1], a01, a10, a11), x_teb[0], x_teb[1], 2)
    with pytest.raises(ValueError):
        _apply_2x2(dll, (a00, a01, a10, a11), x_teb[0], x_teb[1][:-1], 2)
    for lib in (dll, None):
        with pytest.raises(ValueError):
            _apply_2x2(lib, (a00, a01, a10, a11), x_teb[0], x_teb[1][None], 2)
    # Non-contiguous + float32 coefficients
    x_nc = np.stack([x_teb[0], x_teb[1]], axis=1)  # shape (nalm, 2) -> columns are non-contiguous
    y0, y1 = _apply_2x2(dll, (a00.astype(np.float32), a01, a10, a11), x_nc[:, 0], x_nc[:, 1], 2)
    exp0 = a00.astype(np.float32).astype(np.float64) * x_teb[0] + a01 * x_teb[1]
    exp1 = a10 * x_teb[0] + a11 * x_teb[1]
    assert np.max(np.abs(y0 - exp0)) / np.max(np.abs(exp0)) < 1e-14
    assert np.max(np.abs(y1 - exp1)) / np.max(np.abs(exp1)) < 1e-14
    # Batches, and the transpose with and without the C kernel
    x0, x1 = (np.stack([x, 2j * x])[None] for x in x_teb[:2])
    for lib in (dll, None):
        z0, z1 = _apply_2x2(lib, (a00, a10, a01, a11), x0, x1, 2, transpose=True)
        for z, y in ((z0, a00 * x_teb[0] + a01 * x_teb[1]), (z1, exp1)):
            assert z.shape == x0.shape and np.allclose(z[0], [y, 2j * y], rtol=0, atol=1e-13 * np.max(np.abs(y)))

    # 5. the run-time compilation cleans up .tmp on compiler failure
    fake_cc = tmp_path / "fail_cc.sh"
    fake_cc.write_text(
        "#!/bin/sh\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = \"-o\" ]; then shift; echo bad > \"$1\"; fi\n"
        "  shift\n"
        "done\n"
        "exit 1\n"
    )
    os.chmod(fake_cc, 0o755)
    cache_sub = tmp_path / "cache"
    cache_sub.mkdir()
    monkeypatch.setenv("CC", str(fake_cc))
    monkeypatch.setattr(_hc.config, "cache_dir", lambda: str(cache_sub))
    with pytest.raises(ImportError):
        _hc.library("hiphi.no_such_module", os.path.join(os.path.dirname(_hc.__file__), "_hodlr.c"), quiet=True)
    monkeypatch.undo()
    assert list(cache_sub.glob("*.tmp")) == []
    assert list(cache_sub.glob("*.so")) == []


@pytest.mark.medium
def test_deep_pol_adaptive_inner_tol(cmb):
    """Regression test: ultra-deep polarization (dP=1.5 uK', snr_B_obs > 5) scales
    perturbation-FGMRES inner tolerances inversely with (1 + snr_B_obs) and disables float32 inner SHTs when
    snr_E_peak * 1e-7 exceeds half the inner tolerance, keeping outer iteration counts low and accurate."""
    rng = np.random.default_rng(923)
    nside, ld, lu, Lmax = 32, 64, 80, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    wp = 4.0 * np.pi / hb.npix()
    mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)
    aniso = 0.6 + 0.8 * np.sin(ph) ** 2
    beam = gaussian_beam(10.0, ld, lmin=2)
    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    T0, E0, B0 = maps.gaussian_alm(Cu, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi = 3.0 * maps.gaussian_alm(Cp, rng=rng)[0]

    nP = mask * aniso * wp / (1.5 * spectra.ARCMIN) ** 2
    nT = nP * 2.0
    for fields in ("EB", "TEB"):
        noise = CurvedPixelNoise.healpix(
            nside, ld,
            ninv_T=nT if "T" in fields else None, ninv_P=nP,
            beam_T=beam if "T" in fields else None, beam_P=beam,
            fields=fields, nthreads=2,
        )
        mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-7, nthreads=2)
        st = mp.op.deflection(phi)
        Tl, El, Bl = mp.op.forward(st, T0 if "T" in fields else None, E0, B0)
        xl = np.stack([a for a in (Tl, El, Bl) if a is not None])
        d = tuple(a + b for a, b in zip(noise.signal_to_data(xl), noise.simulate_noise(rng)))
        xwf, xbar, u1, inf1 = mp.wf.solve(st, d, tol=1e-6, maxiter=50, method=mp.cg_method)
        # (27 and 28 iterations)
        assert inf1["converged"] and inf1["iters"] <= 38, (fields, inf1["iters"], inf1["residuals"][::4])
        # reference: with epsilon = 1e-7 the true residual of TEB does not go much below 1e-9
        xwr, xbr, _, infr = mp.wf.solve(st, d, tol=1e-8, maxiter=60, method=mp.cg_method, u0=u1)
        assert infr["converged"], (fields, infr["iters"], infr["residuals"])
        assert np.sqrt(_dot(mp.op, xwf - xwr, xwf - xwr) / _dot(mp.op, xwr, xwr)) < 5e-5
        assert np.sqrt(_dot(mp.op, xbar - xbr, xbar - xbr) / _dot(mp.op, xbr, xbr)) < 2e-5


def test_curved_deep_eb_multiaxis_auto(cmb):
    """Deep curved pure EB on two intersecting cuts (survey mask) automatically selects dual_fcg +
    _MultiAxisRingPrecond, is strictly SPD symmetric, and converges cleanly at phi=0 and lensed phi != 0."""
    from hiphi.iterative.ringcombined import _MultiAxisRingPrecond
    rng = np.random.default_rng(915)
    nside, ld, lu, Lmax = 32, 64, 80, 64
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    x, z = np.sin(th) * np.cos(ph), np.cos(th)
    wp = 4.0 * np.pi / hb.npix()
    a60 = np.radians(60.0)
    zd = z * np.cos(a60) + x * np.sin(a60)
    m_surv = ((np.abs(z) > np.sin(np.radians(20.0)))
              & (zd > np.sin(np.radians(-60.0)))
              & (zd < np.sin(np.radians(20.0)))).astype(float)
    aniso = 0.6 + 0.8 * np.sin(ph) ** 2
    nP = m_surv * aniso * wp / (3.0 * spectra.ARCMIN) ** 2
    beam = gaussian_beam(10.0, ld, lmin=2)
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_P=nP, beam_P=beam, fields="EB", nthreads=2)
    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lu, noise=noise, mf="none", epsilon=1e-7, nthreads=2)
    assert mp.cg_method == "dual_fcg" and isinstance(mp.wf.M, _MultiAxisRingPrecond)

    r1 = np.stack([_ralm(rng, lu, 1.0) for _ in range(2)])
    r2 = np.stack([_ralm(rng, lu, 1.0) for _ in range(2)])
    s1, s2 = _dot(mp.op, r1, mp.wf.M(r2)), _dot(mp.op, r2, mp.wf.M(r1))
    assert abs(s1 - s2) < 1e-11 * max(abs(s1), 1.0) and _dot(mp.op, r1, mp.wf.M(r1)) > 0.0

    Cu = spectra.matrices(cmb, lu, response="unl")[1]
    _, E0, B0 = maps.gaussian_alm(Cu, rng=rng)
    Cp = np.zeros((Lmax + 1, 3, 3)); Cp[:, 0, 0] = np.asarray(cmb["pp"])[:Lmax + 1]
    phi = maps.gaussian_alm(Cp, rng=rng)[0]
    st = mp.op.deflection(phi)
    _, El, Bl = mp.op.forward(st, None, E0, B0)
    d = tuple(a + b for a, b in zip(noise.signal_to_data(np.stack([El, Bl])), noise.simulate_noise(rng)))

    _, _, _, inf0 = mp.wf.solve(None, d, tol=1e-6, maxiter=80, method=mp.cg_method)
    assert inf0["converged"] and inf0["iters"] < 40
    xwl, xbl, ul, infl = mp.wf.solve(st, d, tol=1e-6, maxiter=40, method=mp.cg_method)
    assert infl["converged"] and infl["iters"] <= 25
    xwr, xbr, _, infr = mp.wf.solve(st, d, tol=1e-9, maxiter=60, method=mp.cg_method, u0=ul)
    assert infr["converged"]
    assert np.max(np.abs(xwl - xwr)) / np.max(np.abs(xwr)) < 2e-4
    assert np.max(np.abs(xbl - xbr)) / np.max(np.abs(xbr)) < 1e-4


def test_noise_model_checks():
    from hiphi.iterative import CurvedPixelNoise, FlatPixelNoise
    from hiphi.iterative.noise import _sim_noise_P
    ns, ld = 16, 24
    npix = 12 * ns ** 2
    th = np.linspace(0, np.pi, npix)
    mask = (th < 2.0).astype(float)
    a = CurvedPixelNoise.healpix(ns, ld, ninv_T=mask, fields="T")
    b = CurvedPixelNoise.healpix(ns, ld, ninv_T=np.maximum(mask, 1e-12), fields="T")     # round-off in the mask
    assert abs(a.fsky - mask.mean()) < 1e-12 and abs(b.fsky - a.fsky) < 1e-9
    assert np.allclose(a.mean_Ninv_spec("obs"), b.mean_Ninv_spec("obs"), rtol=1e-9)
    with pytest.raises(ValueError, match="wpix"):
        CurvedPixelNoise(a.geom, ld, ninv_T=mask, fields="T")
    with pytest.raises(ValueError, match="positive"):
        CurvedPixelNoise(a.geom, ld, ninv_T=mask, fields="T", wpix=-1.0)
    for beam in (np.zeros(ld + 1), -np.ones(ld + 1)):
        with pytest.raises(ValueError, match="beam_T"):
            CurvedPixelNoise.healpix(ns, ld, ninv_T=mask, beam_T=beam, fields="T")
    with pytest.warns(UserWarning, match="Nyquist"):
        FlatPixelNoise(32, 10.0, 500, ninv_T=np.ones((32, 32)), fields="T")              # box in degrees
    # one measured polarization angle: noise along it only
    ang = np.full(2000, 0.3)
    c, s = np.cos(2 * ang), np.sin(2 * ang)
    q, u = _sim_noise_P((c * c, c * s, s * s), np.random.default_rng(1))
    assert abs(np.std(c * q + s * u) - 1) < 0.06 and np.max(np.abs(s * q - c * u)) < 1e-6


def _nside16():
    """(pixel vectors, pixel area, operator to l = 32) for nside 16"""
    hb = ducc0.healpix.Healpix_Base(16, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    V = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    return V, 4.0 * np.pi / hb.npix(), CurvedLensingOp(32, 32, band=64, nthreads=1)


def test_coarse_precond_without_signal(cmb):
    """The two-level and multigrid preconditioners leave the isotropic one for fields and multipoles outside the coarse basis."""
    n, box, ld = 32, np.radians(10.0), 300
    op = FlatLensingOp(n, box, ld, ld, band=2 * ld, nthreads=1)
    mask = np.ones((n, n))
    mask[:8] = 0.0
    noise = FlatPixelNoise(n, box, ld, ninv_P=mask * (box / n) ** 2 / (5.0 * spectra.ARCMIN) ** 2,
                           beam_P=gaussian_beam(5.0, ld), fields="EB", nthreads=1)
    C = spectra.matrices(cmb, ld, response="unl")[1].copy()
    C[:, 2, 2] = 0.0
    r = np.zeros((2, n, n), complex)
    r[1, 1, 0] = r[1, n - 1, 0] = 1.0                                   # a B mode on the coarse grid
    for prec in ("twolevel", "multigrid"):
        M = WienerFilter(op, C, noise=noise, prec=prec).M
        assert M.active
        assert np.allclose(M(r), r, atol=1e-12)

    V, area, op = _nside16()
    noise = CurvedPixelNoise.healpix(16, 32, ninv_T=(np.abs(V[:, 2]) > 0.3) * area / (10.0 * spectra.ARCMIN) ** 2,
                                     beam_T=np.ones(33), fields="T", nthreads=1)
    C = np.zeros((33, 3, 3))
    C[:, 0, 0] = 1.0                                                    # with signal at l = 0
    wf = WienerFilter(op, C, noise=noise, prec="twolevel")
    r = np.zeros((1, len(op.ells("dat"))), complex)
    r[0, 0] = 1.0
    assert wf.M.active and wf.M_iso(r)[0, 0].real < 1e-3
    assert np.isclose(wf.M(r)[0, 0], wf.M_iso(r)[0, 0], rtol=1e-12)


def test_ring_combinations_above_ring_lmax(cmb):
    """Preconditioners from several ring blocks or for the lensed spectra: isotropic above ring_lmax, and symmetric."""
    from hiphi.iterative.harmonic import _CurvedDatOp
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.ringcombined import _CongruenceRingPrecond, _DisjointCapPrecond, _MultiAxisRingPrecond
    rng = np.random.default_rng(924)
    V, area, op = _nside16()
    l = op.ells("dat")
    C = spectra.matrices(cmb, 32, response="unl")[1]
    caps = (V[:, 0] > np.cos(np.radians(25.0))) | (V[:, 1] > np.cos(np.radians(25.0)))
    noise = CurvedPixelNoise.healpix(16, 32, ninv_T=caps * area / (5.0 * spectra.ARCMIN) ** 2, beam_T=gaussian_beam(30.0, 32),
                                     fields="T", nthreads=1)
    M = _DisjointCapPrecond(op, noise, C, "T", l_mb_max=16)
    v = [_ralm(rng, 32, 1.0)[None] for _ in range(2)]
    assert np.isclose(_dot(op, v[0], M(v[1])), _dot(op, v[1], M(v[0])), rtol=1e-12)
    hi = np.where(l > 16, v[0], 0)
    iso = M.M_iso(hi)
    assert np.max(np.abs(iso)) < 1e-3 * np.max(np.abs(hi))
    assert np.allclose(M(hi), iso, rtol=1e-12) and np.allclose(M.apply_dat(hi), iso, rtol=1e-12)
    low = C.copy()
    low[:20] = 0.0                                                      # no signal in the ring blocks
    d = (rng.standard_normal(noise.npix),)
    phi = np.zeros(len(l), complex)
    phi[5] = 1e-3
    st = op.deflection(phi)
    for C_in, rmax in ((C, 0), (low, 16)):
        wf = WienerFilter(op, C_in, Clen=C_in, noise=noise, prec="ring", ring_lmax=rmax)
        assert not wf.M.active and not wf.M.is_disjoint and wf.can_batch_zero("dual_fcg")
        assert np.allclose(wf.M(v[0]), wf.M_iso(v[0]), rtol=1e-12)
        xw = wf.solve(None, d, tol=1e-4, maxiter=10, method="dual_fcg")[0]
        for r in wf.solve_zero_batch([d, d], tol=1e-4, maxiter=10, method="dual_fcg"):
            assert np.allclose(r[0], xw, rtol=1e-12)
        wf.solve(st, d, tol=1e-4, maxiter=5, method="dual_fcg")
    m2 = (np.abs(V[:, 2]) > 0.3) & (np.abs(V @ [0.8, 0.0, 0.6]) < 0.6)
    n2 = CurvedPixelNoise.healpix(16, 32, ninv_T=m2 * area / (5.0 * spectra.ARCMIN) ** 2, beam_T=gaussian_beam(30.0, 32),
                                  fields="T", nthreads=1)
    M = _MultiAxisRingPrecond(op, n2, C, "T", axes=np.array([[0.0, 0.0, 1.0], [0.8, 0.0, 0.6]]), l_mb_max=16)
    assert M.active and M.is_multi_axis
    M = _MultiAxisRingPrecond(op, n2, low, "T", axes=M.axes, l_mb_max=16)
    assert not M.active and not M.is_multi_axis and np.allclose(M(v[0]), M.M_iso(v[0]), rtol=1e-12)

    unl, len_ = C.copy(), spectra.matrices(cmb, 32, response="len")[1].copy()
    unl[:, 2, 2] = 0.0
    len_[2:, 1, 2] = len_[2:, 2, 1] = 0.1 * np.sqrt(len_[2:, 1, 1] * len_[2:, 2, 2])
    noise = CurvedPixelNoise.healpix(16, 32, ninv_P=(np.abs(V[:, 2]) > 0.3) * area / (5.0 * spectra.ARCMIN) ** 2,
                                     beam_P=gaussian_beam(30.0, 32), fields="EB", nthreads=1)
    M = _CongruenceRingPrecond(_RingBlockPrecond(op, noise, unl, "EB", l_mb_max=16), _CurvedDatOp(op), noise, unl, len_, "EB")
    v = [np.stack([_ralm(rng, 32, 1.0) for _ in range(2)]) for _ in range(2)]
    assert np.isclose(_dot(op, v[0], M(v[1])), _dot(op, v[1], M(v[0])), rtol=1e-10)


def test_ring_blocks_with_holes_freed(cmb):
    """The (large) ring blocks are freed without waiting for the garbage collector."""
    import weakref

    from hiphi.iterative.ringblocks import _RingBlockPrecond
    V, area, op = _nside16()
    mask = (np.abs(V[:, 2]) > 0.3) & (V @ [np.sin(0.8), 0.0, np.cos(0.8)] < np.cos(np.radians(6.0)))
    noise = CurvedPixelNoise.healpix(16, 32, ninv_T=mask * area / (5.0 * spectra.ARCMIN) ** 2, beam_T=gaussian_beam(30.0, 32),
                                     fields="T", nthreads=1)
    M = _RingBlockPrecond(op, noise, spectra.matrices(cmb, 32, response="unl")[1], "T")
    assert "T" in M.holes
    ref = weakref.ref(M)
    del M
    assert ref() is None


def test_harmonic_cg_stops_at_nan():
    from hiphi.iterative.cgsolvers import _solve_harm_pcg, _solve_harm_pcg_energy, _solve_harm_pcg_energy_batch
    op = CurvedLensingOp(32, 32, band=64, nthreads=1)
    b = _ralm(np.random.default_rng(1), 32, 1.0)[None]
    diag = np.linspace(1.0, 5.0, b.shape[1])
    for solver in (_solve_harm_pcg, _solve_harm_pcg_energy, _solve_harm_pcg_energy_batch):
        calls = []

        def A(u):
            calls.append(1)
            return u * (diag if len(calls) == 1 else np.nan)
        solver(op, A, np.copy, b[None] if solver is _solve_harm_pcg_energy_batch else b, tol=1e-6, maxiter=20)
        assert len(calls) == 2


def test_harmonic_cg_singular_preconditioner():
    """M r = 0 for r != 0 is not convergence, also without the norm of M r in the test, but r = 0 is."""
    from hiphi.iterative.cgsolvers import _solve_harm_pcg, _solve_harm_pcg_energy
    op = CurvedLensingOp(32, 32, band=64, nthreads=1)
    b = _ralm(np.random.default_rng(1), 32, 1.0)[None]
    diag = np.linspace(1.0, 5.0, b.shape[1])
    for n, u0 in ((1, None), (1, 0.5 * b), (0, None)):
        calls = []

        def M(r):
            calls.append(1)
            return r * (len(calls) <= n)
        _, _, res = _solve_harm_pcg_energy(op, lambda u: diag * u, M, b, u0=u0, tol=1e-6, maxiter=10, both_norms=False)
        assert not res[-1] <= 1e-6
    assert _solve_harm_pcg_energy(op, np.copy, np.copy, b, u0=b, tol=1e-6, maxiter=10, both_norms=False)[2] == [0.0]
    project = lambda r: r * (op.ells("dat") == 2)
    for u0 in (None, project(b)):
        _, _, res, r = _solve_harm_pcg(op, np.copy, project, b, u0=u0)
        assert np.any(r) and not res[-1] <= 1e-6


def test_flat_mean_field_beam():
    """At uniform depth and zero deflection the control variate cancels even for a varying beam."""
    n, box, ld, lu = 16, 2 * np.pi / 10, 60, 70
    op = FlatLensingOp(n, box, ld, lu, nthreads=1, epsilon=1e-12)
    noise = FlatPixelNoise(n, box, ld, ninv_T=np.full((n, n), (box / n) ** 2), beam_T=gaussian_beam(180., ld),
                           fields="T", nthreads=1)
    wf = WienerFilter(op, _toy_spec(lu, ld), noise=noise)

    def mf(method):
        return mc_mean_field(op, wf, None, 40, n_sims=3, seed=1, method=method, cg_tol=1e-12)[0]
    assert np.linalg.norm(mf("sig_cv")) < 1e-10 * np.linalg.norm(mf("sig"))


def test_perturbation_stops_at_nan(cmb, monkeypatch):
    from hiphi.iterative.perturbation import _PhiPerturbation
    V, area, op = _nside16()
    noise = CurvedPixelNoise.healpix(16, 32, ninv_T=(np.abs(V[:, 2]) > 0.3) * area / (5.0 * spectra.ARCMIN) ** 2,
                                     beam_T=gaussian_beam(30.0, 32), fields="T", nthreads=1)
    wf = WienerFilter(op, *(spectra.matrices(cmb, 32, response=x)[1] for x in ("unl", "len")), noise=noise, prec="ring")
    phi = np.zeros(len(op.ells("dat")), complex)
    phi[5] = 1e-3
    calls = []

    def lens(self, x, adjoint=False):
        calls.append(1)
        assert len(calls) < 20                                          # (it looped forever)
        return np.full_like(x, np.nan)
    monkeypatch.setattr(_PhiPerturbation, "_D", lens)
    d = (np.random.default_rng(2).standard_normal(noise.npix),)
    assert not _PhiPerturbation(wf, op.deflection(phi), 20).solve(d, None, tol=1e-6, maxiter=10)["residuals"][-1] <= 1e-6


def test_delens_positive_at_high_snr():
    """The discrete Jacobian-weighted remap need not be a contraction. Check every pixel direction."""
    from hiphi.iterative.coarse import _make_dual_woodbury_delens
    n, box, ld, lu = 12, 0.2, 130, 160
    op = FlatLensingOp(n, box, ld, lu, band=420, epsilon=1e-10, nthreads=1)
    C = np.zeros((lu + 1, 3, 3))
    C[2:, 0, 0] = 1
    noise = FlatPixelNoise(n, box, ld, ninv_T=np.full((n, n), (box / n) ** 2 * 1e5), fields="T", nthreads=1)
    phi = np.zeros((n, n), complex)
    phi[1, 0] = phi[-1, 0] = 0.03 * box ** 2 / (2 * (2 * np.pi / box) ** 2)
    M = _make_dual_woodbury_delens(op, noise, C, op.deflection(phi), "T")
    A = np.stack([M((v,))[0].ravel() for v in np.eye(n * n).reshape(-1, n, n)])
    np.testing.assert_allclose(A, A.T, atol=1e-13)
    assert np.linalg.eigvalsh(A)[0] > 0


@pytest.mark.parametrize("amp", [1e-3, 3e-2])
def test_delens_positive_on_healpix(amp):
    """The same where the quadrature Gram norm lam exceeds 1 (by 9% here), which enters the correction for the remap."""
    from hiphi.iterative.coarse import _make_dual_woodbury_delens
    nside, ld, lu = 4, 8, 9
    npix = 12 * nside ** 2
    op = CurvedLensingOp(ld, lu, epsilon=1e-10, nthreads=1)
    C = np.zeros((lu + 1, 3, 3))
    C[2:, 0, 0] = 1
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=np.full(npix, 4 * np.pi / npix * 1e6), fields="T", nthreads=1)
    assert noise.dual_quad_norm() > 1.05
    phi = np.zeros(15, complex)                                      # to L = 4
    phi[2], phi[7] = amp, amp * (1 + 1j)
    M = _make_dual_woodbury_delens(op, noise, C, op.deflection(phi), "T")
    A = np.stack([M((v,))[0] for v in np.eye(npix)])
    np.testing.assert_allclose(A, A.T, atol=1e-13)
    assert np.linalg.eigvalsh(A)[0] > 0


def test_dual_warm_start_equal_power():
    """A constant and a signal-dominated mode have equal pixel norms but very different preconditioned norms."""
    from hiphi.iterative.wiener import _DualTagged
    n = 16
    op = FlatLensingOp(n, 1.0, 30, 35, band=100, epsilon=1e-10, nthreads=1)
    C = np.zeros((36, 3, 3))
    C[2:, 0, 0] = 1e6
    a = np.ones((n, n))
    noise = FlatPixelNoise(n, 1.0, 30, ninv_T=a / n ** 2, fields="T", nthreads=1)
    wf = WienerFilter(op, C, noise=noise)
    phi = np.zeros((n, n), complex)
    phi[1, 0] = phi[-1, 0] = 2e-4
    st = op.deflection(phi)
    u = wf.solve(st, (a,), method="dual_fcg")[2]
    d = (np.tile([1., 1., -1., -1.], (n, n // 4)),)
    solve = lambda guess: wf.solve(st, d, u0=guess, method="dual_fcg", tol=1e-6)[3]
    info = solve(u)
    ref = solve(_DualTagged(u, dual_y=u._dual_y))                   # same iterate without the cached norm
    assert info["converged"] and info["residuals"] == ref["residuals"]


def test_congruence_perfect_correlation():
    """The whitened identity term is present even on a null vector of the signal covariance."""
    from hiphi.iterative.harmonic import _CurvedDatOp
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.ringcombined import _CongruenceRingPrecond
    op = CurvedLensingOp(6, nthreads=1)
    noise = CurvedPixelNoise.healpix(4, 6, ninv_P=(np.arange(192) > 10).astype(float), fields="EB", nthreads=1)
    C = np.zeros((7, 3, 3))
    C[2:, 1:, 1:] = 1
    Cl = C.copy()
    Cl[2:, 1:, 1:] = np.eye(2)
    base = _RingBlockPrecond(op, noise, C, "EB")
    M = _CongruenceRingPrecond(base, _CurvedDatOp(op), noise, C, Cl, "EB")
    v = np.zeros((2, len(op.ells("dat"))), complex)
    v[:, 2] = [1, -1]
    assert alm_dot(v, M(v)) > 0


def test_congruence_above_l_low_and_inactive():
    """_CongruenceRingPrecond applies M_iso_d directly above M_unl.l_low and everywhere when M_unl is inactive."""
    from hiphi.iterative.harmonic import _CurvedDatOp
    from hiphi.iterative.ringblocks import _RingBlockPrecond
    from hiphi.iterative.ringcombined import _CongruenceRingPrecond
    rng = np.random.default_rng(906)
    nside, ld, lu = 16, 24, 30
    op = CurvedLensingOp(ld, lu, nthreads=1)
    th = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(12 * nside ** 2))[:, 0]
    w = (np.abs(np.cos(th)) > 0.3).astype(float) * (4 * np.pi / (12 * nside ** 2)) * 1e4
    noise = CurvedPixelNoise.healpix(nside, ld, ninv_T=w, ninv_P=w, fields="TEB", nthreads=1)
    C = np.zeros((lu + 1, 3, 3))
    C[2:, 0, 0] = 1.0
    C[2:, 1, 1] = 0.5
    C[2:, 0, 1] = C[2:, 1, 0] = 0.2
    Cl = C.copy()
    Cl[2:ld + 1, 0, 0] *= 4.0
    Cl[2:ld + 1, 1, 1] *= 3.0
    Cl[2:ld + 1, 2, 2] = 0.2
    ell_d = op.ells("dat")
    ell_u = op.ells("unl")
    for l_mb_max in (12, 0):
        base = _RingBlockPrecond(op, noise, C, "TEB", l_mb_max=l_mb_max)
        M = _CongruenceRingPrecond(base, _CurvedDatOp(op), noise, C, Cl, "TEB")
        assert M.active == base.active and M.l_low == base.l_low
        # On modes strictly above l_low (or all modes when inactive), M must equal M_iso_d exactly
        v_hi = np.stack([_ralm(rng, ld, 1.0) for _ in range(3)])
        if M.active:
            v_hi[:, ell_d <= M.l_low] = 0.0
        np.testing.assert_allclose(M.apply_dat(v_hi), M.M_iso_d(v_hi), rtol=1e-13, atol=1e-13)
        # Strict SPD on full dat space
        v1 = np.stack([_ralm(rng, ld, 1.0) for _ in range(3)])
        v2 = np.stack([_ralm(rng, ld, 1.0) for _ in range(3)])
        assert alm_dot(v1, M.apply_dat(v1)) > 0
        np.testing.assert_allclose(alm_dot(v1, M.apply_dat(v2)), alm_dot(v2, M.apply_dat(v1)), rtol=1e-12)
        # apply_batch on lmax_unl > lmax_dat leaves l > ld unchanged
        v_u = np.stack([_ralm(rng, lu, 1.0) for _ in range(3)])
        out_u = M.apply_batch(v_u[None])[0]
        np.testing.assert_array_equal(out_u[:, ell_u > ld], v_u[:, ell_u > ld])
        np.testing.assert_allclose(out_u[:, ell_u <= ld], M.apply_dat(v_u[:, ell_u <= ld]), rtol=1e-13, atol=1e-13)


def test_cg_breakdown_and_boundary_tol():
    """A breakdown keeps the last iterate and its residual, above tol, and a residual equal to tol stops all CG solvers."""
    from hiphi.iterative.cgsolvers import (
        _solve_dual_fcg,
        _solve_dual_pcg,
        _solve_harm_pcg,
        _solve_harm_pcg_energy,
        _solve_harm_pcg_energy_batch,
    )
    op = CurvedLensingOp(4, nthreads=1)
    nalm = len(op.ells("dat"))
    b = np.zeros((1, nalm), complex)
    b[0, 2] = 1.0
    # Operator that goes non-positive on step 1
    A_bad = lambda x: -x
    M_id = lambda x: x
    assert _solve_harm_pcg(op, A_bad, M_id, b, tol=1e-6, maxiter=5)[2][-1] == 1.0
    assert _solve_harm_pcg_energy(op, A_bad, M_id, b, tol=1e-6, maxiter=5)[2][-1] > 1e-6
    assert _solve_harm_pcg_energy_batch(op, lambda X: -X, lambda X: X, b[None], tol=1e-6, maxiter=5)[2][0][-1] > 1e-6
    # Dual solvers with A non-positive on step 1
    noise = CurvedPixelNoise.healpix(2, 4, ninv_T=np.ones(48), fields="T", nthreads=1)
    b_pix = (np.ones(48),)
    assert _solve_dual_pcg(lambda y: (-y[0],), lambda r: r, b_pix, noise, tol=1e-6, maxiter=5)[3][-1] == 1.0
    assert _solve_dual_fcg(lambda y: (-y[0],), lambda r: r, b_pix, noise, tol=1e-6, maxiter=5)[3][-1] == 1.0
    # Exact 1-step solve with tol=0 stops cleanly at res == 0.0 without breakdown
    _, it_e, res_e = _solve_harm_pcg_energy(op, lambda x: 2.0 * x, M_id, b, tol=0.0, maxiter=5, both_norms=False)
    assert it_e == 1 and res_e[-1] == 0.0
    _, it_b, res_b = _solve_harm_pcg_energy_batch(op, lambda X: 2.0 * X, lambda X: X, b[None], tol=0.0, maxiter=5,
                                                  both_norms=False)
    assert it_b == [1] and res_b[0][-1] == 0.0
    # High-condition-number solve with both_norms=True and tol < 1e-8 triggers residual refresh and stays accurate
    rng = np.random.default_rng(907)
    d_diag = np.geomspace(1.0, 1e10, nalm)
    A_hi = lambda x: d_diag * x
    b_hi = _ralm(rng, 4, 1.0)[None]
    u_hi, _, res_hi = _solve_harm_pcg_energy(op, A_hi, lambda x: x / (d_diag * (1.0 + 0.3 * np.sin(np.arange(nalm)))),
                                             b_hi, tol=1e-11, maxiter=200, both_norms=True)
    assert res_hi[-1] <= 1e-11
    u_true = b_hi / d_diag
    assert np.linalg.norm(u_hi - u_true) < 1e-9 * np.linalg.norm(u_true)
