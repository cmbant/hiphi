"""Derivatives of response and N1 in the CMB spectra, and the Monte Carlo mean field."""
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


@pytest.mark.medium
@pytest.mark.parametrize("fields", ["T", "TEB"])
def test_cmb_derivatives(cmb, fields):
    """Against biases of the same estimator for another sky, and exact sums over all multipoles (the response is linear and N1
    quadratic in the spectra)."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=2, lmax_T=250, lmax_P=250)
    r = hiphi.Reconstruction(e, fields, spec=cmb, Lmax=250, perp=False)
    kw = dict(beta_max=np.radians(3), rk=np.radians(2.5))            # (truncated: the same for all)
    edges = [100, 150, 230] if fields == "T" else [50, 150, 230]
    keys = ["TT"] if fields == "T" else ["TE"]
    dR, dN = hiphi.cmb_derivatives(r, edges, keys, **kw)
    if fields == "T":
        assert set(hiphi.cmb_derivatives(r, edges, n1=False)[0]) == {"TT"}
    l, L = np.arange(251), np.arange(2, 251)
    for k in keys:
        eps = 0.02 * 1e3 if k == "TT" else 0.02 * 50                        # small change of D_l in the second band
        d = np.where((l >= 150) & (l < 230), eps * 2 * np.pi / np.maximum(l * (l + 1.0), 1), 0)
        s = [hiphi.Reconstruction(e, est=r.est, spec=_changed(cmb, k, sg * d), Lmax=250, perp=False) for sg in (1, -1)]
        want = 2 * (s[0].response() - s[1].response())[L] / (2 * eps) / r.response()[L]
        assert np.allclose(dR[k][L, 1], want, rtol=1e-6, atol=1e-8 * np.abs(want).max())
        N = [x.N1(flat=True, **kw) * (x.response() / r.response()) ** 2 for x in s]
        want = (N[0] - N[1])[L] / (2 * eps)
        assert np.allclose(dN[k][L, 1], want, rtol=1e-5, atol=1e-6 * np.abs(want).max())
    if fields != "T":
        return
    x = r.cross(r)
    cR, cN = hiphi.cmb_derivatives(x, edges[1:], "TT", **kw)
    assert np.allclose(cR["TT"][L, 0], dR["TT"][L, 1], rtol=1e-9) and np.allclose(cN["TT"][L, 0], dN["TT"][L, 1], rtol=1e-6)
    with pytest.raises(ValueError, match="edges"):
        hiphi.cmb_derivatives(r, [5, 5])
    with pytest.raises(ValueError, match="spectra must be"):
        hiphi.cmb_derivatives(r, edges, "TB")


def test_euler(cmb):
    """Bands of one multipole: the sums over l of the derivatives times D_l are 2 (from R^2) and 2 N1."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=30.0, lmin=2, lmax_T=20, lmax_P=20)
    r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=30, perp=False)
    kw = dict(beta_max=np.pi, rk=np.pi)
    dR, dN = hiphi.cmb_derivatives(r, np.arange(2, 22), flat=False, **kw)
    l, L = np.arange(2, 21), np.arange(2, 31)
    D = l * (l + 1) / (2 * np.pi) * r.Cresp[l, 0, 0]
    assert np.allclose((dR["TT"] @ D)[L], 2, rtol=1e-9)
    n1 = r.N1(**kw)
    assert np.allclose((dN["TT"] @ D)[L], 2 * n1[L], rtol=1e-8, atol=1e-10 * np.abs(n1).max())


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
    kw = dict(flat=False, beta_max=np.pi, rk=np.pi)
    dR, dN = hiphi.cmb_derivatives(r, [0, 2, 21, 30], "TT", **kw)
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
    want = 2 * ((s[0] - s[1]) / (2 * eps) / z.response())[L].real
    for y in (z, z.cross(z)):
        got = hiphi.cmb_derivatives(y, [5, 12], "TT", n1=False)[0]["TT"]
        assert np.isrealobj(got) and np.allclose(got[L, 0], want, rtol=1e-9, atol=1e-12)


def test_lensing_derivatives():
    """Against the response and N1 of the same estimator for a sky with more lensing, and the direct part for N1."""
    pytest.importorskip("camb")
    cam = hiphi.CambLensing(1200, lens_potential_accuracy=1)
    spec = cam.spectra(gradgrad=False)
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=2, lmax_T=450, lmax_P=450)
    r = hiphi.Reconstruction(e, "T", spec=spec, Lmax=450)
    edges, L = [2, 100, 1201], np.arange(2, 451)
    kw = dict(beta_max=np.radians(3), rk=np.radians(2.5))
    dR, dN = hiphi.lensing_derivatives(r, edges, cam, step=0.02, **kw)
    assert dR.shape == dN.shape == (451, 2) and np.all(dR[2:100].sum(1) < 0)
    s = []
    for sg in (1, -1):
        pp = cam.results.get_lens_potential_cls(raw_cl=True)[:, 0].copy()
        pp[2:1201] *= 1 + 0.02 * sg
        o = cam.spectra(pp, gradgrad=False)
        o["pp"] = pp[:1201]
        s.append(hiphi.Reconstruction(e, est=r.est, spec=o, Lmax=450))
    want = 2 * (s[0].response() - s[1].response())[L] / 0.04 / r.response()[L]
    assert np.allclose(dR[L].sum(1), want, rtol=1e-3, atol=1e-4 * np.abs(want).max())
    N = [x.N1(flat=True, **kw) * (x.response() / r.response()) ** 2 for x in s]
    want = (N[0] - N[1])[L] / 0.04
    assert np.allclose(dN[L].sum(1), want, rtol=1e-3, atol=1e-3 * np.abs(want).max())
    x = r.cross(r)
    cR, _ = hiphi.lensing_derivatives(x, edges, cam, n1=False, step=0.02)
    assert np.allclose(cR, dR, rtol=1e-6, atol=1e-9)
    with pytest.raises(ValueError, match="different C\\^phiphi"):
        hiphi.lensing_derivatives(hiphi.Reconstruction(e, "T", spec=dict(spec, pp=2 * spec["pp"]), Lmax=450), edges, cam)
