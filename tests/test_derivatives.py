"""Derivatives of response and N1 in the CMB spectra, and the Monte Carlo mean field."""
from itertools import pairwise

import numpy as np
import pytest

import hiphi
from hiphi import flatsky, maps


def _changed(spec, k, d):
    """The spectra with C_l changed by d (from l = 0) in the lensed and gradient spectra k."""
    out = dict(spec)
    for pre in ("len_", "grad_"):
        c = np.array(out[pre + k], float)
        c[:len(d)] += d
        out[pre + k] = c
    return out


def _recs(cmb, lmax=120):
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=20, lmax_T=lmax, lmax_P=lmax - 20)
    r = {f: hiphi.Reconstruction(e, f, spec=cmb, Lmax=lmax) for f in ("T", "EB", "TEB")}
    r["curl"] = hiphi.Reconstruction(e, "TEB", curl=True, spec=cmb, Lmax=lmax)
    r["rot"] = hiphi.Reconstruction(e, "TEB", field="rot", spec=cmb, Lmax=lmax)
    r["pairs"] = hiphi.Reconstruction(e, "TEB", joint=False, spec=cmb, Lmax=lmax)
    r["T x TEB"] = r["T"].cross(r["TEB"])
    return r


def test_d_table():
    """Against sums with the spin-weighted transforms of wigner.wig."""
    th, _ = hiphi.wigner.gl_nodes(300)
    c = np.random.default_rng(0).normal(size=151)
    for a, b in ((0, 0), (1, -1), (2, 1), (3, -3), (-2, 1), (-3, 2), (0, 1)):
        d = hiphi.wigner.d_table(150, th, a, b)
        assert np.allclose((c * (2 * np.arange(151) + 1) / (4 * np.pi)) @ d, hiphi.wigner.wig(c, th, a, b), rtol=0, atol=1e-9)


@pytest.mark.parametrize("name", ["T", "EB", "TEB", "curl", "rot", "pairs"])
def test_response_matrix(cmb, name):
    """The response is linear in the spectra."""
    r = _recs(cmb)[name]
    keys = ("TT", "EE", "BB", "TE")
    M = r.full.response_matrix(keys)
    v = np.random.default_rng(2).normal(size=(4, r.lmax + 1)) * np.abs(r.Cresp[:, 0, 0])
    v[:, 0] = 0
    for m, k, c in zip(M, keys, v):
        C = hiphi.teb_matrix(r.lmax, **{k: c})
        want = hiphi.FullSkyBiases(r.est, r.est, r.Ctot, C, r.Lmax, Clen=C).response()
        assert np.allclose(m @ c, want, rtol=0, atol=1e-10 * max(np.abs(want).max(), np.abs(r.response()).max() * 1e-3))


@pytest.mark.parametrize("name", ["T", "EB", "TEB", "curl", "T x TEB"])
def test_n1_points(cmb, name):
    """The exact derivative of N1u_points, which is quadratic in the spectra."""
    r = _recs(cmb)[name]
    fb, m, Ls = r.flat, getattr(r, "_m", r), [3, 57, 110]
    N, D = flatsky.derivatives.n1_points(fb, Ls, m.clpp, dl=5.0)
    assert np.allclose(N, fb.N1u_points(Ls, m.clpp, dl=5.0), rtol=1e-10)
    rng = np.random.default_rng(1)
    for d, (i, j) in zip(D, flatsky.derivatives.SPECTRA.values()):
        v = rng.normal(size=fb.lmax + 1) * np.sqrt(np.abs(m.Cresp[:fb.lmax + 1, i, i] * m.Cresp[:fb.lmax + 1, j, j]))
        v[:2] = 0
        x = np.zeros((fb.lmax + 1, 3, 3))
        x[:, i, j] = x[:, j, i] = v
        g = [hiphi.FlatSkyBiases(fb.x, fb.y, m.Ctot, m.Cresp + s * x, Cperp=m.Cperp, Lmax=m.Lmax).N1u_points(Ls, m.clpp, dl=5.0)
             for s in (1, -1)]
        want = (g[0] - g[1]) / 2
        assert np.allclose(d @ v, want, rtol=0, atol=1e-10 * max(np.abs(want).max(), np.abs(N).max()))


@pytest.mark.medium
@pytest.mark.parametrize("fields", ["T", "TEB"])
def test_cmb_derivatives(cmb, fields):
    """Against biases of the same estimator for another sky, with the N1 of real-space integrals (dN1 is from a grid), which are
    exact for finite changes in both directions."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=2, lmax_T=250, lmax_P=250)
    r = hiphi.Reconstruction(e, fields, spec=cmb, Lmax=250, perp=False)
    edges = [100, 150, 230] if fields == "T" else [50, 150, 230]
    k = "TT" if fields == "T" else "TE"
    dR, dN = hiphi.cmb_derivatives(r, edges, k)
    l, L = np.arange(251), np.arange(2, 251)
    assert set(hiphi.cmb_derivatives(r, edges, n1=False)[0]) == ({"TT"} if fields == "T" else {"TT", "EE", "BB", "TE"})
    eps = 0.02 * (1e3 if k == "TT" else 50)                                # small change of D_l in the second band
    d = np.where((l >= 150) & (l < 230), eps * 2 * np.pi / np.maximum(l * (l + 1.0), 1), 0)
    s = [hiphi.Reconstruction(e, est=r.est, spec=_changed(cmb, k, sg * d), Lmax=250, perp=False) for sg in (1, -1)]
    want = 2 * (s[0].response() - s[1].response())[L] / (2 * eps) / r.response()[L]
    assert np.allclose(dR[k][L, 1], want, rtol=1e-6, atol=1e-8 * np.abs(want).max())
    N = [x.N1(flat=True)[L] * (x.response()[L] / r.response()[L]) ** 2 for x in s]
    want = (N[0] - N[1]) / (2 * eps)
    err, top = np.abs(dN[k][L, 1] - want), np.abs(want).max()
    assert err[8:].max() < 3e-3 * top and np.sqrt(np.mean(err[18:] ** 2)) < 1e-3 * top and err.max() < 0.1 * top  # (L < 10: curvature)
    lR, lN = hiphi.cmb_derivatives(r, spectra=k)                            # every multipole
    assert lR[k].shape == lN[k].shape == (251, 251)
    for a, b in ((lR, dR), (lN, dN)):
        assert np.allclose(a[k][:, 150:230].sum(axis=1), b[k][:, 1], rtol=1e-9, atol=1e-9 * np.abs(b[k]).max())
    if fields != "T":
        return
    cR, cN = hiphi.cmb_derivatives(r.cross(r), edges[1:], "TT")
    assert np.allclose(cR["TT"][L, 0], dR["TT"][L, 1], rtol=1e-9) and np.allclose(cN["TT"][L, 0], dN["TT"][L, 1], rtol=1e-6)
    with pytest.raises(ValueError, match="edges"):
        hiphi.cmb_derivatives(r, [5, 5])
    with pytest.raises(ValueError, match="spectra must be"):
        hiphi.cmb_derivatives(r, edges, "TB")
    with pytest.raises(TypeError, match="beta_max"):
        hiphi.cmb_derivatives(r, edges, beta_max=0.1)


@pytest.mark.parametrize("flat", [True, False])
def test_euler(cmb, flat):
    """The sums over l of the derivatives times D_l are 2 (from R^2) and 2 N1."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=5.0, lmin=2, lmax_T=40, lmax_P=40)
    r = hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=60, perp=False)
    dR, dN = hiphi.cmb_derivatives(r, flat=flat)
    l, L = np.arange(41), np.arange(2, 61)
    D = {k: l * (l + 1) / (2 * np.pi) * r.Cresp[:, i, j] for k, (i, j) in flatsky.derivatives.SPECTRA.items()}
    assert np.allclose(sum(dR[k] @ D[k] for k in D)[L], 2, rtol=1e-9)
    n1 = r.N1(flat=flat)
    assert np.allclose(sum(dN[k] @ D[k] for k in D)[L], 2 * n1[L], rtol=1e-8, atol=1e-10 * np.abs(n1).max())


def test_mean_field(cmb):
    """The halves of the simulations, and the power of an estimate less the mean fields."""
    e = hiphi.Experiment(delta_T=30.0, fwhm=20.0, lmin=2, lmax_T=40, lmax_P=40)
    r = hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=50)
    sims = [maps.gaussian_alm(r.Ctot, rng=i) for i in range(5)]
    x = [r.normalize(maps.qe_alm(r, *s)) for s in sims]
    a, b = maps.mean_field(r, iter(sims))
    top = np.abs(a).max()
    assert np.allclose(a, (x[0] + x[2] + x[4]) / 3, atol=1e-12 * top) and np.allclose(b, (x[1] + x[3]) / 2, atol=1e-12 * top)
    with pytest.raises(ValueError, match="at least two"):
        maps.mean_field(r, sims[:1])
    box = np.radians(60.0)
    fs = [flatsky.gaussian_teb(r.Ctot, 32, box, rng=i) for i in range(2)]
    a, b = flatsky.mean_field_flat(r, fs, box)
    for f, m in zip(fs, (a, b)):
        assert np.allclose(m, flatsky.normalize_flat(r, flatsky.qe_flat(r, *f, box), box), atol=1e-12 * np.abs(a).max())


def test_derivative_edge_cases(cmb):
    """Complex responses, bands without power or beyond lmax."""
    from hiphi import estimators as E
    e = hiphi.Experiment(delta_T=6.0, fwhm=30.0, lmin=2, lmax_T=20, lmax_P=20)
    r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=30, perp=False)
    dR, dN = hiphi.cmb_derivatives(r, [0, 2, 21, 30], "TT", flat=False)
    assert np.all(np.isfinite(dN["TT"])) and dN["TT"].shape == dR["TT"].shape == (31, 3)
    assert not np.any(dN["TT"][:, 2]) and not np.any(dN["TT"][:, 0])
    t = r.est.terms                                         # a different phase for each term, and weight for each l
    l = np.arange(21.0)
    x = E.Estimator([E.Term(t[0].A, E.Leg(t[0].B.s, {0: t[0].B.w[0] * (1 + 0.1j * l)}), t[0].h), t[1]], r.est.F, "lens")
    z = hiphi.Reconstruction(e, est=x, spec=cmb, Lmax=30, perp=False)
    assert np.iscomplexobj(z.response())
    eps = 1.0
    d = np.where((np.arange(21) >= 5) & (np.arange(21) < 12), eps * 2 * np.pi / np.maximum(l * (l + 1), 1), 0)
    s = [hiphi.Reconstruction(e, est=x, spec=_changed(cmb, "TT", g * d), Lmax=30, perp=False).response() for g in (1, -1)]
    L = np.arange(2, 31)
    want = 2 * ((s[0] - s[1])[L] / (2 * eps) / z.response()[L]).real
    for y in (z, z.cross(z)):
        got = hiphi.cmb_derivatives(y, [5, 12], "TT", n1=False)[0]["TT"]
        assert np.isrealobj(got) and np.allclose(got[L, 0], want, rtol=1e-9, atol=1e-12)
    # zero where either estimator of a cross-spectrum has no response: L > 2 lmax, or the dipole of the curl
    e2 = hiphi.Experiment(delta_T=6.0, fwhm=30.0, lmin=2, lmax_T=12, lmax_P=12)
    b = hiphi.Reconstruction(e2, "EB", spec=cmb, Lmax=30, perp=False)
    c = hiphi.Reconstruction(e, "T", curl=True, spec=cmb, Lmax=30, perp=False)
    zero = b.response() == 0
    assert np.any(zero[25:]) and np.all(r.response()[25:] != 0) and r.response()[1] != 0 and c.response()[1] == 0
    for v in hiphi.cmb_derivatives(r.cross(b)):
        assert not any(np.any(x[zero]) for x in v.values())
    assert not np.any(hiphi.cmb_derivatives(r.cross(c), n1=False)[0]["TT"][1])


@pytest.mark.medium
def test_lensing_derivatives():
    """Against the response and N1 of the same estimator for a sky with more lensing, and the direct part for N1."""
    pytest.importorskip("camb")
    cam = hiphi.CambLensing(1500, lens_potential_accuracy=1)
    spec = cam.spectra(gradgrad=False)
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=2, lmax_T=350, lmax_P=350)
    r = hiphi.Reconstruction(e, "T", spec=spec, Lmax=350)
    edges, L = [2, 100, 1001], np.arange(2, 351)
    dR, dN = hiphi.lensing_derivatives(r, edges)
    assert dR.shape == dN.shape == (351, 2) and np.all(dR[2:100].sum(1) < 0)
    s = []
    for sg in (1, -1):
        pp = cam.results.get_lens_potential_cls(raw_cl=True)[:, 0].copy()
        pp[2:1001] *= 1 + 0.02 * sg
        o = cam.spectra(pp, gradgrad=False)
        o["pp"] = pp[:1501]
        s.append(hiphi.Reconstruction(e, est=r.est, spec=o, Lmax=350))
    want = 2 * (s[0].response() - s[1].response())[L] / 0.04 / r.response()[L]
    assert np.allclose(dR[L].sum(1), want, rtol=1e-3, atol=1e-4 * np.abs(want).max())
    N = [x.N1(flat=True)[L] * (x.response()[L] / r.response()[L]) ** 2 for x in s]
    want = (N[0] - N[1]) / 0.04
    assert np.allclose(dN[L].sum(1), want, rtol=1e-3, atol=1e-3 * np.abs(want).max())
    x = r.cross(r)
    cR, _ = hiphi.lensing_derivatives(x, edges, n1=False)
    assert np.allclose(cR, dR, rtol=1e-6, atol=1e-9)
    r_curl = hiphi.Reconstruction(e, "T", curl=True, spec=spec, Lmax=350)
    lcR, _ = hiphi.lensing_derivatives(r.cross(r_curl), [2, 1001], n1=False)
    assert r.response()[1] != 0 and r_curl.response()[1] == 0 and not np.any(lcR[1])
    for bad, match in ((dict(spec, pp_res=spec["pp"]), "delensed"), ({k: v for k, v in spec.items() if k != "unl_TE"}, "no unl_TE")):
        with pytest.raises(ValueError, match=match):
            hiphi.lensing_derivatives(hiphi.Reconstruction(e, "T", spec=bad, Lmax=350), edges)


def test_lensing_changes():
    """The changes of all the lensed and gradient spectra against central differences of CAMB's."""
    pytest.importorskip("camb")
    cam = hiphi.CambLensing(2500, lens_potential_accuracy=1)
    spec, L = cam.spectra(gradgrad=False), np.arange(2501)
    edges = [2, 60, 300, 1500]
    d = hiphi.spectra.lensing_changes(spec, 1200, np.array([(L >= a) & (L < b) for a, b in pairwise(edges)], float))
    for i, (a, b) in enumerate(pairwise(edges)):
        s = []
        for sg in (1, -1):
            pp = spec["pp"].copy()
            pp[a:b] *= 1 + 0.02 * sg
            s.append(cam.spectra(pp, gradgrad=False))
        for k, v in d.items():
            want = (s[0][k] - s[1][k])[:1201] / 0.04 * L[:1201] ** 2
            assert np.allclose(v[:, i] * L[:1201] ** 2, want, rtol=0, atol=4e-3 * np.abs(want).max()), (k, i)


def test_projected_response(cmb):
    """A weighted sum over L commutes with the Wigner integrals, also for complex weights."""
    recs = _recs(cmb, 60)
    rng = np.random.default_rng(3)
    w = rng.normal(size=(2, 61)) + 1j * rng.normal(size=(2, 61))
    for name in ("TEB", "curl", "rot"):
        r = recs[name]
        full = r.full.response_matrix("TE")
        got = r.full.response_matrix("TE", windows=w)
        assert full.shape == (1, r.Lmax + 1, r.lmax + 1)
        assert np.allclose(got, w @ full, rtol=0, atol=1e-12 * np.abs(full).max())
    with pytest.raises(ValueError, match="spectra"):
        r.full.response_matrix("TB")
    with pytest.raises(ValueError, match="windows"):
        r.full.response_matrix("TE", windows=w[:, 1:])


def test_n1_subset(cmb):
    """Near zeros of the TE estimator's N1, the grid rescaling must be independent of the requested columns."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=10, lmax_T=60, lmax_P=60)
    r = hiphi.Reconstruction(e, pairs="TE", spec=cmb, Lmax=85)
    all_l = hiphi.cmb_derivatives(r, dl=5.0)[1]["TE"]
    band = hiphi.cmb_derivatives(r, [40, 60], "TE", dl=5.0)[1]["TE"][:, 0]
    assert np.allclose(band, all_l[:, 40:60].sum(axis=1), rtol=1e-10, atol=1e-13 * np.abs(band).max())
    with pytest.raises(ValueError, match="dl"):
        flatsky.derivatives.n1_points(r.flat, [10], r.clpp, dl=0)


@pytest.mark.parametrize("pair", ["TB", "EB"])
def test_response_dipole(cmb, pair):
    """The dipole is a cancellation. A common rescaling of all gradients still gives d ln R^2 = 2."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=20, lmax_T=800, lmax_P=800)
    r = hiphi.Reconstruction(e, pairs=pair, spec=cmb, Lmax=4, perp=False)
    d, _ = hiphi.cmb_derivatives(r, n1=False)
    l = np.arange(r.lmax + 1)
    got = sum(v @ (l * (l + 1) / (2 * np.pi) * cmb["grad_" + k][:len(l)]) for k, v in d.items())
    assert np.allclose(got[1:], 2, rtol=1e-7, atol=0)
