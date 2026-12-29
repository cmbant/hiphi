"""High-level Reconstruction: normalization by the true response, consistency with the low-level classes."""
import numpy as np
import pytest

import hiphi


def test_reconstruction(cmb):
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    rec = hiphi.Reconstruction(exp, "TEB", spec=cmb)
    rec0 = hiphi.Reconstruction(exp, "TEB", spec=cmb, perp=False)
    L = np.arange(2, 600)
    # without perp the weights are the response: N0 = 1 / R (kappa normalization)
    assert np.abs(rec0.N0()[L] / (hiphi.norm_factor(L, "kappa") / rec0.response()[L].real) - 1).max() < 1e-9        # (rounding errors, as R is small at L = 600)
    # with perp the response, not N0u, normalizes; the difference is small
    d = rec.response()[L].real / rec0.response()[L].real - 1
    assert 1e-6 < np.abs(d).max() < 1e-2
    # optimal weights including perp restore N0 = 1 / R
    recp = hiphi.Reconstruction(exp, "TEB", spec=cmb, perp_weights=True)
    assert np.abs(recp.N0()[L] / (hiphi.norm_factor(L, "kappa") / recp.response()[L].real) - 1).max() < 1e-9


def test_reconstruction_options(cmb):
    import pytest

    from hiphi import spectra
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=100, lmax_P=400)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb)
    assert rT.lmax == 100 and rT.Lmax == 200
    # perp weights without perp in the response: the weights still carry perp
    a = hiphi.Reconstruction(exp, "EB", spec=cmb, perp=False, perp_weights=True)
    b = hiphi.Reconstruction(exp, "EB", spec=cmb, perp=False)
    assert a.Cperp is None
    wa, wb = (r.est.terms[0].B.w for r in (a, b))
    assert max(np.abs(np.asarray(wa[k]) - np.asarray(wb.get(k, 0))).max() for k in wa) > 0
    # N2 with float multipoles and N2u keywords (including single=False) and N2_M with clpp=
    v = rT.N2(np.array([50.0]), dl=50.0, nq=(4, 8), quadrant=False, qmin=4.0)
    v_d = rT.N2([50], dl=50.0, nq=(4, 8), quadrant=False, qmin=4.0, single=False)
    assert np.isfinite(v).all() and np.allclose(v, v_d, rtol=1e-5)
    m0 = rT.N2_M([50], nq=(8, 6))
    m2 = rT.N2_M([50], clpp=2.0 * rT.clpp, nq=(8, 6))
    assert np.allclose(m2, 4.0 * m0, rtol=1e-12)
    x_ab = a.cross(b)
    assert np.allclose(x_ab.N2([50], dl=50.0, nq=(4, 8), single=True),
                       x_ab.N2([50], dl=50.0, nq=(4, 8), single=False), rtol=1e-5)
    assert np.allclose(x_ab.N2_M([50], clpp=2.0 * a.clpp, nq=(8, 6)),
                       4.0 * x_ab.N2_M([50], nq=(8, 6)), rtol=1e-12)
    # f2: exact by default when the spectra have gradgrad, else the gradient-spectrum form
    vg = rT.N2([50], dl=50.0, nq=(4, 8), f2="grad")
    nogg = hiphi.Reconstruction(exp, "T", spec={k: v for k, v in cmb.items() if k != "gradgrad"})
    assert np.allclose(nogg.N2([50], dl=50.0, nq=(4, 8)), vg, rtol=1e-12)
    with pytest.raises(KeyError, match="gradgrad"):
        nogg.N2([50], f2="exact")
    with pytest.raises(ValueError, match="f2"):
        rT.N2([50], f2="Grad")
    ve = rT.N2([50], dl=50.0, nq=(4, 8))
    assert 1e-6 < abs(ve[0] / vg[0] - 1) < 0.05
    with pytest.raises(ValueError):
        hiphi.norm_factor(10, "kap")
    with pytest.raises(ValueError):
        spectra.matrices(cmb, 10, response="unlensed")
    assert spectra._version_tuple("2.1.1rc1") == (2, 1, 1) and spectra._version_tuple("2.1") == (2, 1, 0)
    with pytest.raises(ValueError):
        hiphi.Reconstruction(exp, "EB", spec=cmb, weights="unl", perp_weights=True)
    with pytest.raises(ValueError):
        rT.N2([rT.Lmax + 1])
    with pytest.raises(ValueError):
        hiphi.Reconstruction(exp, "TE", spec=cmb)
    with pytest.raises(ValueError):
        hiphi.Reconstruction(exp, "T", spec=cmb, H0=70.0)
    # Custom est allows arbitrary unused weights / perp_weights values
    assert hiphi.Reconstruction(exp, spec=cmb, est=rT.est, weights="unl", perp_weights=True).est is rT.est
    # Asymmetric lmax_T != lmax_P: N0 = 1/R with and without Cperp
    exp_a = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=150, lmax_P=100)
    ra = hiphi.Reconstruction(exp_a, "TEB", spec=cmb, perp_weights=True)
    La = np.arange(2, ra.Lmax)
    assert np.abs(ra.N0()[La] / (hiphi.norm_factor(La, "kappa") / ra.response()[La].real) - 1).max() < 1e-9
    # FlatSkyBiases float Ls accepted and negative L rejected
    assert np.allclose(rT.flat.response([50.0]), rT.flat.response([50]))
    with pytest.raises(ValueError):
        rT.flat.response([-1])
    with pytest.raises(ValueError):
        rT.flat.N0u([-1])
    with pytest.raises(ValueError):
        rT.flat.N1u_points([-1], cmb["pp"])
    # spectra.camb_spectra validation & NonLinear preservation in Reconstruction
    camb = pytest.importorskip("camb")
    p = camb.set_params(H0=67.5, ombh2=0.022, omch2=0.122, lmax=200)
    with pytest.raises(ValueError):
        spectra.camb_spectra(100, pars=p, cache=False, H0=70.0)
    p_nl = p.copy()
    p_nl.DoLensing = False
    with pytest.raises(ValueError):
        spectra.camb_spectra(100, pars=p_nl, cache=False)
    p_lin = camb.set_params(H0=67.5, ombh2=0.022, omch2=0.122, lmax=300)
    p_lin.NonLinear = camb.model.NonLinear_none
    exp_s = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=100, lmax_P=100)
    rec_lin = hiphi.Reconstruction(exp_s, "T", camb_pars=p_lin, spec_lmax=600)
    p_ref = p_lin.copy()                                  # as Reconstruction extends it, linear lensing kept
    p_ref.set_for_lmax(spectra.CAMB_LMIN, lens_output_margin=spectra.CAMB_MARGIN)
    p_ref.NonLinear = camb.model.NonLinear_none
    s_ref = spectra.camb_spectra(600, pars=p_ref, cache=False)
    assert np.abs(rec_lin.spec["pp"][100:] / s_ref["pp"][100:] - 1).max() < 1e-4


def test_spectra_ranges_and_cross(cmb):
    """Spectra that stop too early are refused; CrossReconstruction normalizes by R^a conj(R^b)."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=100, lmax_P=100)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=100)
    rP = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=100)
    assert np.isrealobj(rT.response())
    short = dict(cmb, pp=cmb["pp"][:150])                     # C^phiphi short of 2 lmax = 200
    with pytest.raises(ValueError, match="2 lmax"):
        hiphi.Reconstruction(exp, "T", spec=short, Lmax=100).N1()
    with pytest.raises(ValueError, match="2 lmax"):
        rT.flat.N1u_points([50], short["pp"])
    rT.flat.N1u_points([50], short["pp"], Lpmax=149)                 # deliberate truncation is allowed
    with pytest.raises(ValueError, match="qmax"):
        hiphi.FlatN2(rT.est, rT.est, rT.Cresp, cmb["pp"][:1000])  # default qmax = lmax + 2000
    with pytest.raises(ValueError, match="needed for N2"):
        hiphi.Reconstruction(exp, "T", spec={k: (v[:1500] if np.ndim(v) else v) for k, v in cmb.items()},
                             Lmax=100).N2([50])
    x = rT.cross(rP)
    L = np.arange(2, 101)
    n0x = hiphi.FullSkyBiases(rT.est, rP.est, rT.Ctot, rT.Cresp, 100, Cperp=rT.Cperp).N0u()[L]
    ref = n0x / (rT.response()[L] * rP.response()[L]) * (L * (L + 1.0)) ** 2 / 4
    assert np.allclose(x.N0()[L], ref.real, rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="same spectra"):
        rT.cross(hiphi.Reconstruction(exp, "EB", spec=dict(cmb, pp=2 * cmb["pp"]), Lmax=100))
    # CrossReconstruction checks Ctot, Cperp, and symmetric spec keys; supports primary_lensing
    exp2 = hiphi.Experiment(delta_T=20.0, fwhm=5.0, lmin=30, lmax_T=100, lmax_P=100)
    with pytest.raises(ValueError, match="noise that they have in common"):
        rT.cross(hiphi.Reconstruction(exp2, "T", spec=cmb, Lmax=100))
    with pytest.raises(ValueError, match="Cperp"):
        rP.cross(hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=100, perp=False))
    spec_noperp = {k: v for k, v in cmb.items() if not k.startswith("perp_")}
    with pytest.raises(ValueError, match="same spectra"):
        hiphi.Reconstruction(exp, "EB", spec=spec_noperp, Lmax=100).cross(rP)
    r_tau = hiphi.Reconstruction(exp, "T", field="tau", spec=cmb, Lmax=100)
    xtl = r_tau.cross(rT)
    pl_tl = xtl.primary_lensing()
    ref_tl = (r_tau.response("lens")[L] / r_tau.response()[L]) * cmb["pp"][L] * (L * (L + 1.0)) / 2
    assert np.allclose(pl_tl[L], ref_tl.real, rtol=1e-12)
    # primary_lensing rejects short clpp and invalid norm
    with pytest.raises(ValueError, match="primary_lensing"):
        hiphi.Reconstruction(exp, "T", field="tau", spec=dict(cmb, pp=cmb["pp"][:50]), Lmax=100).primary_lensing()
    with pytest.raises(ValueError, match="norm"):
        r_tau.N0(norm="bad")
    # FlatSkyBiases and FullSkyBiases reject short Ctot / Cresp
    with pytest.raises(ValueError, match="Ctot"):
        hiphi.FlatSkyBiases(rT.est, rT.est, rT.Ctot[:50], rT.Cresp)
    with pytest.raises(ValueError, match="Cresp"):
        hiphi.FullSkyBiases(rT.est, rT.est, rT.Ctot, rT.Cresp[:50])


def test_argument_guards(cmb):
    """Structural zeros of the response, N1 with a smaller Lmax, and a filter longer than lmax."""
    from hiphi import estimators as es
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=2, lmax_T=40, lmax_P=40)
    c = hiphi.Reconstruction(exp, "T", spec=cmb, curl=True)
    assert c.response()[1] == 0 and np.all(c.N0()[[0, 1]] == 0)
    r = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=90)
    assert np.all(r.response()[81:] == 0) and np.all(r.N0()[81:] == 0)
    n1 = r.N1(Lmax=6, Lswitch=10)
    assert n1.shape == (7,)
    assert np.allclose(n1[2:], r.N1(Lswitch=10)[2:7], rtol=1e-8)
    F = np.broadcast_to(np.eye(3), (60, 3, 3))
    Cw = es.teb_matrix(40, TT=np.ones(41))
    assert es.quadratic(40, Cw, F, fields="T").lmax == 40
    # arguments that would otherwise be silently misread
    with pytest.raises(TypeError, match="spec="):
        hiphi.Reconstruction(exp, "T", cmb)
    with pytest.raises(TypeError, match="no lmax argument"):
        hiphi.Reconstruction(exp, "T", spec=cmb, lmax=40)
    with pytest.raises(ValueError, match="index the result"):
        r.N0([10, 20])
    for bad in (dict(delta_T=-6.0, fwhm=1.4), dict(delta_T=6.0, fwhm=np.nan), dict(delta_T=6.0, fwhm=1.4, lmin=4000)):
        with pytest.raises(ValueError):
            hiphi.Experiment(**bad)
    with pytest.warns(UserWarning, match="arcmin"):
        hiphi.Experiment(delta_T=6.0, fwhm=4e-4)


def test_flat_linear_responses(cmb):
    """Flat-sky responses and cross-responses to the modulation and source fields against the full sky."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=600, lmax_P=600)
    Ls = [100, 400, 900]
    for field, fields, others in (("amp", "T", ("amp", "src", "lens")), ("tau", "TEB", ("tau", "lens")),
                                  ("rot", "EB", ("rot",)), ("src", "T", ("src", "amp")), ("lens", "T", ("src",))):
        r = hiphi.Reconstruction(exp, fields, spec=cmb, field=field, Lmax=1000)
        for o in others:
            full = r.full.response(field=o)[Ls]
            assert np.allclose(r.flat.response(Ls, field=o), full, rtol=2e-3, atol=0), (field, fields, o)
    r = hiphi.Reconstruction(exp, "EB", spec=cmb, field="rot", Lmax=1000)
    big = np.abs(r.flat.response(Ls)).max()
    assert np.abs(r.flat.response(Ls, field="amp")).max() < 1e-12 * big     # EB does not see an amplitude


def test_hardening_and_lmax_cross(cmb):
    """Bias hardening removes the response to the source fields; a cross-spectrum of estimators with different lmax
    (the smaller padded) reduces to the auto-spectrum for the same estimator.  (Against plancklens ptt_bh_s the
    hardened response and N0 agree to 3e-6, checked separately.)"""
    from hiphi.estimators import pad
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    r = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=400)
    L = np.arange(2, 401)
    for against in ("src", ("src", "amp")):
        h = r.hardened(against)
        for f in (against,) if isinstance(against, str) else against:
            assert np.abs(h.response(f)[L]).max() < 1e-12 * np.abs(r.response(f)[L]).max()
        assert np.all(h.N0()[L].real > r.N0()[L].real * (1 - 1e-10))
    big = hiphi.Reconstruction(hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=400, lmax_P=400), "T", spec=cmb,
                               Lmax=500, est=pad(r.est, 400))
    x = r.cross(big)
    assert x.lmax == 400 and x.Lmax == 400
    assert np.abs(x.N0()[L] / r.N0()[L] - 1).max() < 1e-8         # (other quadrature nodes: rounding at low L)
    # primary_lensing works with different Lmax on the two sides
    r_tau = hiphi.Reconstruction(exp, "T", field="tau", spec=cmb, Lmax=300)
    assert r_tau.cross(big).primary_lensing().shape == (301,)
    # LensingBiases forwards Clen to its flat-sky helper
    assert np.isfinite(r_tau.hybrid.flat.response([100], field="tau")).all()
    # scale-invariant hardening across units (e.g. Kelvin vs muK)
    spec_K = {k: (v * 1e-12 if k.startswith(("unl_", "len_", "grad_", "perp_")) else v) for k, v in cmb.items()}
    r_K = hiphi.Reconstruction(hiphi.Experiment(delta_T=6e-6, fwhm=1.4, lmin=30, lmax_T=200, lmax_P=200), "T",
                               spec=spec_K, Lmax=200)
    h_K = r_K.hardened(("src", "amp"))
    LK = np.arange(2, 201)
    assert np.abs(h_K.response("src")[LK]).max() < 1e-12 * np.abs(r_K.response("src")[LK]).max()
    assert np.abs(h_K.response("amp")[LK]).max() < 1e-12 * np.abs(r_K.response("amp")[LK]).max()


def test_rdn0(cmb):
    """Semi-analytic RDN0: N0 for Chat = C, (1 + 2 eps) N0 for Chat = (1 + eps) C (bilinearity), cross-spectra,
    cl_model, parity-odd EB x curl, flat-sky RDN0u, field_norm and input checks."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=200, lmax_P=200)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=150)
    rP = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=150)
    rTEB = hiphi.Reconstruction(exp, "TEB", spec=cmb, Lmax=150)
    rCurl = hiphi.Reconstruction(exp, "EB", curl=True, spec=cmb, Lmax=150)
    L = np.arange(2, 151)
    for r in (rT, rP):
        n0 = r.N0()
        assert np.allclose(r.RDN0(r.Ctot)[L], n0[L], rtol=1e-12)
        d = {"TT": 1.1 * r.Ctot[:, 0, 0], "EE": 1.1 * r.Ctot[:, 1, 1], "BB": 1.1 * r.Ctot[:, 2, 2],
             "TE": 1.1 * r.Ctot[:, 0, 1]}
        assert np.allclose(r.RDN0(d)[L], 1.2 * n0[L], rtol=1e-12)
    # Minimal dicts with only active spectra work; missing active spectra raise ValueError
    assert np.allclose(rT.RDN0({"TT": rT.Ctot[:, 0, 0]})[L], rT.N0()[L], rtol=1e-12)
    assert np.allclose(rP.RDN0({"EE": rP.Ctot[:, 1, 1], "BB": rP.Ctot[:, 2, 2]})[L], rP.N0()[L], rtol=1e-12)
    with pytest.raises(ValueError, match="missing required"):
        rTEB.RDN0({"TT": rTEB.Ctot[:, 0, 0]})
    with pytest.raises(ValueError, match="missing required"):
        rP.RDN0({"EE": rP.Ctot[:, 1, 1]})
    cm = rP.Ctot.copy()                                     # model with EB (e.g. birefringence): EB required
    cm[:, 1, 2] = cm[:, 2, 1] = 0.1 * np.sqrt(cm[:, 1, 1] * cm[:, 2, 2])
    with pytest.raises(ValueError, match="EB"):
        rP.RDN0({"EE": cm[:, 1, 1], "BB": cm[:, 2, 2]}, cl_model=cm)
    with pytest.raises(ValueError, match="missing required"):
        rT.cross(rP).RDN0({"TT": rT.Ctot[:, 0, 0], "EE": rP.Ctot[:, 1, 1], "BB": rP.Ctot[:, 2, 2]})
    # Cross-spectrum and cl_model (bilinearity about a different model spectrum)
    x = rT.cross(rP)
    assert np.allclose(x.RDN0(rT.Ctot)[L], x.N0()[L], rtol=1e-10, atol=1e-12 * np.abs(x.N0()[L]).max())
    rd_m = rT.RDN0(1.1 * rT.Clen, cl_model=rT.Clen)
    n0_m = rT.RDN0(rT.Clen, cl_model=rT.Clen)
    assert np.allclose(rd_m[L], 1.2 * n0_m[L], rtol=1e-12)
    assert np.allclose(x.RDN0(1.1 * rT.Clen, cl_model=rT.Clen)[L], 1.2 * x.RDN0(rT.Clen, cl_model=rT.Clen)[L],
                       rtol=1e-10, atol=1e-12 * np.abs(x.RDN0(rT.Clen, cl_model=rT.Clen)[L]).max())
    # Measured EB (and TB): cancels in parity-even auto, linear in parity-odd EB x EB_curl
    eb_sig = 0.05 * np.sqrt(rP.Ctot[:, 1, 1] * rP.Ctot[:, 2, 2])
    tb = dict(TT=rP.Ctot[:, 0, 0], EE=rP.Ctot[:, 1, 1], BB=rP.Ctot[:, 2, 2], TE=rP.Ctot[:, 0, 1], EB=eb_sig)
    assert np.allclose(rP.RDN0(tb)[L], rP.N0()[L], rtol=1e-12)
    xc = rP.cross(rCurl)
    rd_eb1 = xc.RDN0(tb)[L]
    rd_eb2 = xc.RDN0({**tb, "EB": -2.0 * eb_sig})[L]
    assert np.max(np.abs(rd_eb1)) > 0 and np.allclose(rd_eb2, -2.0 * rd_eb1, rtol=1e-12)
    # Flat-sky RDN0u matches bilinearity and full-sky unnormalized RDN0
    Ls_f = np.array([60, 120])
    assert np.allclose(rTEB.flat.RDN0u(Ls_f, rTEB.Ctot, dl=4.0), rTEB.flat.N0u(Ls_f), rtol=1e-12)
    assert np.allclose(rTEB.flat.RDN0u(Ls_f, 1.1 * rTEB.Ctot, dl=4.0), 1.2 * rTEB.flat.N0u(Ls_f), rtol=1e-12)
    Cdat = rTEB.Ctot.copy()
    Cdat[:, 1, 1] *= 1.4
    Cdat[:, 2, 2] *= 1.4
    rf = rTEB.flat.RDN0u(Ls_f, Cdat).real
    rfull = (hiphi.FullSkyBiases(rTEB.est, rTEB.est, Cdat, rTEB.Cresp, 150).N0u()[Ls_f]
             - hiphi.FullSkyBiases(rTEB.est, rTEB.est, Cdat - rTEB.Ctot, rTEB.Cresp, 150).N0u()[Ls_f]).real
    assert np.allclose(rf, rfull, rtol=5e-3)
    # field_norm and _check_Ls guards
    assert hiphi.field_norm(100, "kappa", None) == 1.0
    with pytest.raises(ValueError, match="field"):
        hiphi.field_norm(100, "kappa", "phi")
    with pytest.raises(ValueError, match="1D"):
        rT.flat.N0u(np.array([[50, 100]]))
    with pytest.raises(ValueError, match="unknown"):
        rT.RDN0({"tt": rT.Ctot[:, 0, 0]})
    with pytest.raises(ValueError, match="lmax"):
        rT.RDN0({"TT": rT.Ctot[:100, 0, 0]})
    with pytest.raises(ValueError):
        rT.RDN0(rT.Ctot[:100])
    # dict spectra need only reach the cut of their fields (polarization below temperature here)
    exp2 = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=200, lmax_P=150)
    for r2 in (hiphi.Reconstruction(exp2, "TEB", spec=cmb, Lmax=150),
               hiphi.Reconstruction(exp2, "TEB", spec=cmb, Lmax=150, joint=False)):
        C2 = 1.2 * r2.Ctot
        short = {"TT": C2[:, 0, 0], "EE": C2[:151, 1, 1], "BB": C2[:151, 2, 2], "TE": C2[:151, 0, 1]}
        assert np.allclose(r2.RDN0(short)[L], r2.RDN0(C2)[L], rtol=1e-12)
        assert np.allclose(r2.RDN0(short, cl_model=short)[L], 1.44 * r2.N0()[L], rtol=1e-12)   # N0u[1.2 C]
        with pytest.raises(ValueError, match="l = 151"):       # the flat-sky band ends half a multipole above the cut
            r2.flat.RDN0u(Ls_f, short)
        for dl in (2.0, 7.0):
            n = 152
            short1 = {"TT": C2[:, 0, 0], "EE": C2[:n, 1, 1], "BB": C2[:n, 2, 2], "TE": C2[:n, 0, 1]}
            assert np.allclose(r2.flat.RDN0u(Ls_f, short1, dl=dl), r2.flat.RDN0u(Ls_f, C2, dl=dl), rtol=1e-12)
        with pytest.raises(ValueError, match="l = 150"):
            r2.RDN0({**short, "EE": C2[:150, 1, 1]})
        with pytest.raises(ValueError, match="lmax = 200"):
            r2.RDN0({**short, "TT": C2[:200, 0, 0]})
    # a dict cl_model needs the same spectra as cl_data (a missing one is not silently zero)
    with pytest.raises(ValueError, match="cl_model is missing"):
        rP.RDN0(rP.Ctot, cl_model={"EE": rP.Ctot[:, 1, 1]})
    with pytest.raises(ValueError, match="cl_model is missing"):
        rP.flat.RDN0u(Ls_f, rP.Ctot, cl_model={"EE": rP.Ctot[:, 1, 1]})
    full = {"EE": rP.Ctot[:, 1, 1], "BB": rP.Ctot[:, 2, 2]}
    assert np.allclose(rP.RDN0(full, cl_model=full)[L], rP.N0()[L], rtol=1e-12)
    # jointly filtered estimators without B do not need BB (round-off in the filters is not a requirement)
    rJ = hiphi.Reconstruction(exp, "TEB", pairs="TT,TE,EE", joint=True, spec=cmb, Lmax=150)
    dJ = {"TT": rJ.Ctot[:, 0, 0], "EE": rJ.Ctot[:, 1, 1], "TE": rJ.Ctot[:, 0, 1]}
    assert np.allclose(rJ.RDN0(dJ)[L], rJ.N0()[L], rtol=1e-10)


def test_mc_rdn0(cmb):
    """Monte Carlo RDN0 (maps.mc_rdn0) agrees with the semi-analytic RDN0 for data with 1.3 times the model spectra,
    for an auto- and a cross-spectrum, within the simulation noise."""
    from hiphi import maps
    exp = hiphi.Experiment(delta_T=40.0, fwhm=5.0, lmin=2, lmax_T=120, lmax_P=120)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=100)
    rP = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=100)
    d = maps.gaussian_alm(1.3 * rT.Ctot, rng=5)
    cl = {k: maps.alm_power(d[i], d[j]).real for k, (i, j) in
          {"TT": (0, 0), "EE": (1, 1), "BB": (2, 2), "TE": (0, 1)}.items()}
    sims = [(maps.gaussian_alm(rT.Ctot, rng=100 + 2 * i), maps.gaussian_alm(rT.Ctot, rng=101 + 2 * i))
            for i in range(8)]
    x = rT.cross(rP)
    for r in (rT, rP, x):
        m, e = maps.mc_rdn0(r, d, sims)
        an = r.RDN0(cl)
        for a, b in ((2, 40), (40, 101)):
            w = 2 * np.arange(a, b) + 1
            err = np.sqrt(np.sum((w * e[a:b]) ** 2))
            assert abs(np.sum(w * (m[a:b] - an[a:b]))) < 4 * err
            if r is not x:
                assert err < 0.03 * np.sum(w * an[a:b])
    # keeping the leg maps over the three products of a pair (the default) changes nothing: same filter (lensing x
    # curl, one qe_alm call), different filters (T x EB), a joint filter
    rC = hiphi.Reconstruction(exp, "EB", curl=True, spec=cmb, Lmax=100)
    rG = hiphi.Reconstruction(exp, "TEB", spec=cmb, Lmax=100)
    for r in (rT, x, rP.cross(rC), rG):
        m1, e1 = maps.mc_rdn0(r, d, sims[:2])
        m0, e0 = maps.mc_rdn0(r, d, sims[:2], cache=False)
        assert np.allclose(m1, m0, rtol=1e-10, atol=1e-13 * np.abs(m0).max())
        assert np.allclose(e1, e0, rtol=1e-8, atol=1e-13 * np.abs(e0).max())
    with pytest.raises(ValueError, match="pairs"):
        maps.mc_rdn0(rT, d, [sims[0][0]])
    with pytest.raises(ValueError, match="at least one"):
        maps.mc_rdn0(rT, d, [])


def test_qe_alm_conjugate_groups(cmb):
    """qe_alm takes the conjugate halves of an estimator from their partners without building them: same result as
    the full evaluation (which finds them by comparing the product maps), for one and two skies, lists of
    estimators and estimators with spin-0 products."""
    from hiphi import maps
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=120, lmax_P=100)
    R = hiphi.Reconstruction
    recs = [R(exp, "T", spec=cmb, Lmax=140), R(exp, "EB", spec=cmb, Lmax=140), R(exp, "TEB", spec=cmb, Lmax=140),
            R(exp, "TEB", curl=True, spec=cmb, Lmax=140), R(exp, "TEB", field="tau", spec=cmb, Lmax=140),
            R(exp, field="rot", pairs="EB", spec=cmb, Lmax=140), R(exp, "T", spec=cmb, Lmax=140).hardened("src"),
            R(exp, pairs=("TT", "TE", "EB"), spec=cmb, Lmax=140)]
    d, d2 = maps.gaussian_alm(recs[2].Ctot, rng=5), maps.gaussian_alm(recs[2].Ctot, rng=6)

    def both(*a, **k):
        out = []
        for flag in (False, True):
            maps._STRUCTURAL_CONJ = flag
            try:
                out.append(maps.qe_alm(*a, **k))
            finally:
                maps._STRUCTURAL_CONJ = True
        return out

    for r in recs:
        for kw in ({}, {"fields2": d2}):
            x0, x1 = both(r, *d, **kw)
            assert np.max(np.abs(x0)) > 0 and np.allclose(x1, x0, rtol=1e-12, atol=1e-13 * np.max(np.abs(x0)))
    x0, x1 = both([recs[2], recs[3]], *d, fields2=d2)
    assert all(np.allclose(b, a, rtol=1e-12, atol=1e-13 * np.max(np.abs(a))) for a, b in zip(x0, x1))
    # the conjugate half needs no leg maps of its own: 4 of the 6 of polarization, 6 of the 9 of the joint estimator
    for r, n in ((recs[1], 4), (recs[2], 6)):
        st = ({}, {})
        maps.qe_alm(r, *d, _legs=[st])
        assert len(st[0]) == n


def test_mc_n1(cmb):
    """maps.mc_n1 is 2 (C[same pair] - C[diff pair]) of the normalized two-sky estimates, for an auto- and a
    cross-spectrum, with or without grouping and the leg-map cache (the agreement with the analytic N1 is tested on
    the flat sky, test_flat_maps.test_mc_n1_flat)."""
    from hiphi import maps
    exp = hiphi.Experiment(delta_T=40.0, fwhm=5.0, lmin=2, lmax_T=120, lmax_P=120)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=100)
    rP = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=100)
    x = rT.cross(rP)
    S = [maps.gaussian_alm(rT.Ctot, rng=40 + i) for i in range(6)]
    same = [(S[0], S[1]), (S[2], S[3]), (S[4], S[5]), (S[0], S[3])]
    diff = [(S[0], S[3]), (S[2], S[1]), (S[4], S[1]), (S[5], S[2])]

    def C(r, X, Y):
        a, b = (r.a, r.b) if r is x else (r, r)
        ka = a.normalize(maps.qe_alm(a, *X, Lmax=r.Lmax, fields2=Y), "kappa")
        kb = b.normalize(maps.qe_alm(b, *X, Lmax=r.Lmax, fields2=Y), "kappa")
        return maps.alm_power(ka, kb)

    for r in (rT, rP, x):
        ref = np.array([2 * (C(r, *p) - C(r, *q)) for p, q in zip(same, diff)])
        scale = np.abs(ref).max()
        m, e = maps.mc_n1(r, same, diff)
        assert np.allclose(m, ref.mean(0), rtol=1e-10, atol=1e-13 * scale)
        assert np.allclose(e, ref.std(0, ddof=1) / 2, rtol=1e-8, atol=1e-13 * scale)
        m2, e2 = maps.mc_n1(r, same, diff, group=2)
        g = ref.reshape(2, 2, -1).mean(1)
        assert np.allclose(m2, m, rtol=1e-10, atol=1e-13 * scale)
        assert np.allclose(e2, g.std(0, ddof=1) / np.sqrt(2), rtol=1e-8, atol=1e-13 * scale)
        m0, e0 = maps.mc_n1(r, same, diff, group=2, cache=False)
        assert np.allclose(m0, m2, rtol=1e-10, atol=1e-13 * scale)
        # skies given as new objects each time (no shared leg maps) and as generators
        m3, _ = maps.mc_n1(r, (tuple(tuple(s) for s in p) for p in same), (list(map(list, p)) for p in diff))
        assert np.allclose(m3, m, rtol=1e-10, atol=1e-13 * scale)
    assert np.all(np.isnan(maps.mc_n1(rT, same[:1], diff[:1])[1]))
    with pytest.raises(ValueError, match="same number"):
        maps.mc_n1(rT, same, diff[:-1])
    with pytest.raises(ValueError, match="same number"):
        maps.mc_n1(rT, same[:3], diff, group=2)
    with pytest.raises(ValueError, match="pairs"):
        maps.mc_n1(rT, [S[0]], [S[1]])
    with pytest.raises(ValueError, match="at least one"):
        maps.mc_n1(rT, [], [])
    with pytest.raises(ValueError, match="group"):
        maps.mc_n1(rT, same, diff, group=0)


def test_input_guards_and_hardened_rows(cmb):
    """Mistakes that would silently give wrong numbers, and the exact rows of a hardened estimator."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=60, lmax_P=60)
    for k in ("grad_TE", "grad_EE"):                       # a missing response spectrum is not zero
        with pytest.raises(KeyError, match=k):
            hiphi.Reconstruction(exp, "TEB", spec={a: v for a, v in cmb.items() if a != k})
    with pytest.raises(ValueError, match="no multipoles"):
        hiphi.Reconstruction(hiphi.Experiment(6.0, 1.4, lmin=300, lmax_T=100, lmax_P=100), "T", spec=cmb)
    n = 1201                                               # D_l passed as C_l (power-law toy spectra)
    l = np.arange(n) + 1.0
    cl = 1e3 * l ** -2.5
    toy = dict(len_TT=cl, len_EE=cl / 50, len_BB=cl / 5000, len_TE=0 * cl, grad_TT=cl, grad_EE=cl / 50, grad_TE=0 * cl)
    e = hiphi.Experiment(6.0, 1.4, lmax_T=1000, lmax_P=1000)
    with pytest.warns(UserWarning, match="must be C_l"):
        hiphi.Reconstruction(e, "T", spec={k: v * l ** 2 for k, v in toy.items()}, Lmax=10)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hiphi.Reconstruction(e, "T", spec=toy, Lmax=10)
    e = hiphi.Experiment(6.0, 1.4, lmax_T=300, lmax_P=300)           # also at low lmax, and [L(L+1)]^2 C_L/2pi as pp
    with pytest.warns(UserWarning, match="must be C_l"):
        hiphi.Reconstruction(e, "T", spec={k: v[:400] * l[:400] ** 2 for k, v in toy.items()}, Lmax=10)
    with pytest.warns(UserWarning, match="raw spectrum"):
        hiphi.Reconstruction(e, "T", spec=dict(cmb, pp=cmb["pp"] * np.arange(len(cmb["pp"])) ** 4.0 / 6), Lmax=10)
    rec = hiphi.Reconstruction(exp, "TEB", spec=cmb, Lmax=20)
    h = rec.hardened(("src", "amp"))
    with pytest.raises(ValueError, match="already hardened"):
        h.hardened("rot")
    for flat in (False, True):                             # also where the pass that takes the keywords is skipped
        with pytest.raises(TypeError, match="beta_mx"):
            rec.N1(Lmax=10, flat=flat, beta_mx=0.1)
    assert h.est.real_field and not getattr(h.est, "standard", False)
    cl = np.asarray(cmb["pp"], float)
    a = h.full.N1u_lowL(cl, 12)                            # -M rows from +M
    b = h.full.N1u_lowL(cl, 12, msym=False)
    assert np.abs(a - b).max() < 1e-10 * np.abs(b).max()


def test_camb_keywords_and_noise_checks():
    """NonLinear is a default of camb_spectra, not imposed, and noise spectra have to be >= 0."""
    import hiphi
    from hiphi import spectra
    camb = pytest.importorskip("camb")
    from camb import model
    lin = spectra._camb_pars(500, None, 1, False, dict(NonLinear=model.NonLinear_none))
    assert lin.NonLinear == model.NonLinear_none
    assert spectra._camb_pars(500, None, 1, False, {}).NonLinear == model.NonLinear_both and camb
    for bad in (np.nan, -1e-8):
        N = np.full(301, 1e-6)
        N[100] = bad
        with pytest.raises(ValueError, match="l = 100"):
            hiphi.Experiment(6.0, 1.4, N_T=N, N_P=np.full(301, 1e-6), lmin=2, lmax_T=300, lmax_P=300)


def test_count_pairs_brute_force(cmb):
    """The number of pairs of modes that contribute at a multipole, against a loop over all of them."""
    import hiphi
    from hiphi.reconstruction import _count_pairs
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=5, lmin_P=7, lmax_T=20, lmax_P=24)
    est = hiphi.Reconstruction(exp, "TEB", spec=cmb).est
    use = [np.flatnonzero(est.filter(0)[:, i, i]) for i in range(3)]
    for pairs in ([(0, 0)], [(1, 2)], [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)]):
        for L in (1, 2, 30, 39, 40, 45, 48):
            for odd in (False, True):
                n = set()
                for i, j in pairs:
                    for l1 in use[i]:
                        for l2 in use[j]:
                            p = (l1 + l2 + L + (i == 2) + (j == 2) + odd) % 2
                            if abs(l1 - l2) <= L <= l1 + l2 and p == 0:
                                if (l1 + l2 + L) % 2 == 0 or (i, l1) != (j, l2):
                                    n.add(frozenset([(i, l1), (j, l2)]))
                assert _count_pairs(est, pairs, L, odd) == len(n)
