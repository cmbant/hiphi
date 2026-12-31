"""The likelihood of the lensing power spectrum."""
from itertools import pairwise

import numpy as np
import pytest

import hiphi
from hiphi.likelihood import LikelihoodData
from hiphi.spectra import camb_spectra

EDGES = [8, 40, 100, 200, 301]
COARSE = dict(dl=10.0, step=20)          # of the derivatives of N1, where their accuracy does not matter


@pytest.fixture(scope="module")
def data(cmb):
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=20, lmax_T=300, lmax_P=300)
    r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=300)
    return r, r.likelihood_data(EDGES, fsky=0.4)


def test_model(cmb, data):
    """The linear model against the response and N1 of the same estimator for a different cosmology, which changes C^kappakappa by
    several percent."""
    r, d = data
    other = camb_spectra(3000, omch2=0.1244, H0=66.6)
    q = hiphi.Reconstruction(r.exp, est=r.est, spec=other, Lmax=300)
    g = np.divide(q.response(), r.response(), out=np.zeros(301), where=r.response() > 0) ** 2
    want = d.bin(g * (other["kk"][:301] + q.N1(flat=True)) - d.N1)
    got = d.theory(other["kk"], other)
    assert np.allclose(got, want, rtol=2e-3, atol=0)
    assert np.all(np.abs(d.bin(other["kk"]) - want) > 5 * np.abs(got - want))                     # the corrections matter
    assert np.array_equal(d.dkk, d.dN1_dkk + d.dgrad_dkk)
    assert np.allclose(d.theory(), d.bin(d.clkk), rtol=1e-14, atol=0)
    assert np.allclose(d.theory(cmb["kk"], cmb), d.theory(), rtol=1e-9, atol=0)
    with pytest.warns(RuntimeWarning, match="clkk"):
        short = d.theory(other["kk"][:301], other)
    continued = d.clkk_n1.copy()
    continued[:301] = other["kk"][:301]
    assert np.allclose(short, d.theory(continued, other), rtol=1e-12, atol=0)


@pytest.mark.medium
def test_gradient_spectra():
    """The change of the gradient spectra with C^kappakappa for the same unlensed CMB, where the lensed spectra are a worse proxy."""
    cam = hiphi.CambLensing(4000, lens_potential_accuracy=1)
    spec = cam.spectra(gradgrad=False)
    x = 0.05
    for f, lmax in (("T", 2000), ("EB", 700)):
        e = hiphi.Experiment(delta_T=3.0, fwhm=1.4, lmin=30, lmax_T=lmax, lmax_P=lmax)
        r = hiphi.Reconstruction(e, f, spec=spec, Lmax=300)
        d = r.likelihood_data([8, 100, 301])
        s = []
        for sg in (x, -x):
            pp = cam.results.get_lens_potential_cls(raw_cl=True)[:, 0].copy()
            pp[2:] *= 1 + sg
            o = cam.spectra(pp, gradgrad=False)
            o["pp"], o["kk"] = pp[:4001], spec["kk"] * (1 + sg)
            q = hiphi.Reconstruction(e, est=r.est, spec=o, Lmax=300)
            g = np.divide(q.response(), r.response(), out=np.zeros(301), where=r.response() > 0) ** 2
            s.append((d.bin(g * (d.clkk + q.N1(flat=True) / (1 + sg))), d.cmb_correction(o)))         # (without the direct part)
        want, lensed = ((a - b) / (2 * x) for a, b in zip(*s))
        got = lensed + d.dgrad_dkk @ d.clkk_n1
        err = [np.max(np.abs(a - want) / d.bin(d.clkk)) for a in (got, lensed)]
        assert err[0] < 2e-3 and err[0] < 0.33 * err[1], (f, err)


def test_bands(data):
    r, d = data
    assert np.allclose(d.windows.sum(axis=1), 1) and np.all(d.windows[1, :40] == 0) and np.all(d.windows[1, 100:] == 0)
    assert np.all((d.L > EDGES[:-1]) & (d.L < EDGES[1:]))
    L = np.arange(301)
    var = 2 * (d.clkk + d.N0 + d.N1) ** 2 / ((2 * L + 1) * 0.4)
    assert np.allclose(d.cov, np.diag(d.windows ** 2 @ var), rtol=1e-12, atol=0)
    # the weights minimize the error of an amplitude in each band
    u = r.likelihood_data(EDGES, fsky=0.4, weights="uniform", bias=0.1 * d.N1, **COARSE)
    s = [np.diag(x.cov) / x.bin(x.clkk) ** 2 for x in (d, u)]
    assert np.all(s[0] < s[1]) and np.allclose(1 / s[0], [np.sum((d.clkk ** 2 / np.where(var > 0, var, np.inf))[a:b])
                                                          for a, b in pairwise(EDGES)], rtol=1e-12, atol=0)
    # the data: a measured spectrum less its biases
    cl = d.clkk + d.N0 + d.N1
    assert np.allclose(d.bandpowers(cl), d.theory(), rtol=1e-12, atol=0)
    assert np.allclose(d.bandpowers(cl, N0=d.N0 + d.clkk), 0, atol=1e-12 * d.theory().max())
    assert np.allclose(u.bandpowers(cl + 0.1 * d.N1), u.theory(), rtol=1e-12, atol=0)


def test_marginalized(data):
    """The covariance from the CMB spectra against the same covariance as a matrix, and the propagation of random spectra."""
    r, d = data
    n = r.lmax + 1
    l = np.arange(n)
    var = 2 * (l * (l + 1) / (2 * np.pi) * r.Ctot[:, 0, 0]) ** 2 / ((2 * l + 1) * 0.4)
    assert np.allclose(d.cov_cmb, d.cmb_covariance(np.diag(var)), rtol=1e-12, atol=0)
    x = np.random.default_rng(1).normal(size=(4000, n)) * np.sqrt(var)
    assert np.allclose(np.cov((x @ d.dcmb["TT"].T).T), d.cov_cmb, rtol=0, atol=0.1 * d.cov_cmb.max())
    with pytest.raises(ValueError, match="cov must have"):
        d.cmb_covariance(np.eye(5))


def test_cross_noise(cmb):
    """Each field with the noise of the maps in which it is used, in either order of the estimators."""
    a = hiphi.Reconstruction(hiphi.Experiment(delta_T=20.0, fwhm=5.0, lmin=20, lmax_T=60), "T", spec=cmb, Lmax=60)
    b = hiphi.Reconstruction(hiphi.Experiment(delta_T=2.0, fwhm=1.4, lmin=20, lmax_T=2, lmax_P=50), "EB", spec=cmb, Lmax=50)
    x, y = (u.cross(v, noise_cross=0).likelihood_data([10, 30, 51], **COARSE) for u, v in ((a, b), (b, a)))
    assert np.allclose(x.cov_cmb, y.cov_cmb, rtol=1e-6, atol=0)
    l = np.arange(61)
    f = (l * (l + 1) / (2 * np.pi)) ** 2 / (2 * l + 1)
    T, E, X = cmb["len_TT"][:61] + a.exp.noise(60)[0], cmb["len_EE"][:61] + b.exp.noise(60)[1], cmb["len_TE"][:61]
    d = x.dcmb
    want = (d["TT"] ** 2 @ (2 * f * T ** 2) + d["EE"] ** 2 @ (2 * f * E ** 2) + d["TE"] ** 2 @ (f * (T * E + X ** 2))
            + 2 * (d["TT"] * d["EE"]) @ (2 * f * X ** 2) + 2 * (d["TT"] * d["TE"]) @ (2 * f * T * X)
            + 2 * (d["EE"] * d["TE"]) @ (2 * f * E * X))
    assert np.allclose(np.diag(x.cov_cmb), want, rtol=1e-6, atol=0)


def test_same_sky(cmb, data, tmp_path):
    """What remains of the CMB variance for spectra of the same maps, against draws of the modes of the CMB and the noise."""
    _, d = data
    l = np.arange(301)
    f = (l * (l + 1) / (2 * np.pi)) ** 2 / ((2 * l + 1) * 0.4)
    C, N = cmb["len_TT"][:301], hiphi.Experiment(delta_T=6.0, fwhm=1.4).noise(300)[0]
    assert np.allclose(d.cov_cmb_same_sky, d.cmb_covariance([[f * N * (C + 2 * N)]]), rtol=1e-9, atol=0)
    e = hiphi.Experiment(delta_T=300.0, fwhm=1.4, lmin=2, lmax_T=30, lmax_P=30)
    r = hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=30)
    x = r.likelihood_data([2, 10, 31])
    rng, modes = np.random.default_rng(1), 2 * np.arange(31) + 1
    out, measured = np.zeros((4000, 2)), np.zeros((4000, 2))
    for i in range(2, 31):
        c = np.array([[cmb["len_TT"][i], cmb["len_TE"][i]], [cmb["len_TE"][i], cmb["len_EE"][i]]])
        u = np.einsum("ij,njm->nim", np.linalg.cholesky(c), rng.normal(size=(4000, 2, modes[i])))
        n = np.sqrt([e.noise(30)[k][i] for k in (0, 1)])[:, None] * rng.normal(size=u.shape)
        realized = np.einsum("nim,njm->nij", u + n, u)       # that of the response, and the measured spectra
        diff = (realized + realized.transpose(0, 2, 1)) / 2 - np.einsum("nim,njm->nij", u + n, u + n)
        for k, (p, q) in {"TT": (0, 0), "EE": (1, 1), "TE": (0, 1)}.items():
            f = i * (i + 1) / (2 * np.pi) / modes[i] * x.dcmb[k][:, i]
            out += diff[:, p, q, None] * f
            measured += np.einsum("nim,njm->nij", u + n, u + n)[:, p, q, None] * f
    v = np.cov(out.T)
    assert np.allclose(v, x.cov_cmb_same_sky, rtol=0, atol=0.1 * v.max()) and np.all(np.diag(v) < 0.8 * np.diag(x.cov_cmb))
    # the bands (less those of the fixed spectra) are correlated with the measured spectra, and hardly at all after the correction
    before, after = (np.cov(o.T, measured.T)[:2, 2:] for o in (out + measured, out))
    assert np.allclose(np.cov(measured.T), x.cov_cmb, rtol=0, atol=0.1 * x.cov_cmb.max())
    assert np.all(np.diag(before) > 0.7 * np.diag(x.cov_cmb)) and np.all(np.abs(np.diag(after)) < 0.2 * np.diag(before))
    # in the files
    kw = dict(marginalize=True, same_sky=True)
    d.save_cmblikes(tmp_path / "lens", d.theory(), cmb=cmb, **kw)
    want = (2 / np.pi) ** 2 * (d.cov + d.cov_cmb_same_sky)
    assert np.allclose(np.loadtxt(tmp_path / "lens_cov.dat"), want, rtol=1e-12, atol=0)
    # a covariance from simulations is the total
    d.save_cmblikes(tmp_path / "sims", d.theory(), cov=2 * d.cov, cmb=cmb, **kw)
    assert np.allclose(np.loadtxt(tmp_path / "sims_cov.dat"), (2 / np.pi) ** 2 * 2 * d.cov, rtol=1e-12, atol=0)
    for bad in (dict(same_sky=True), kw | dict(cmb_cov=np.eye(301)), kw | dict(bandpowers=d.theory())):
        with pytest.raises(ValueError, match="same_sky"):
            d.save_cmblikes(tmp_path / "bad", **bad)
    r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=30)
    y = r.cross(r, noise_cross=0).likelihood_data([2, 10, 31], **COARSE)
    assert y.cov_cmb_same_sky is None
    with pytest.raises(ValueError, match="same data maps"):
        y.save_cmblikes(tmp_path / "bad", **kw)
    y.save_cmblikes(tmp_path / "cross", cov=y.cov, **kw)


def test_iterative(cmb):
    """Not for the partially delensed CMB of the steps of IterativeLensing."""
    e = hiphi.Experiment(delta_T=1.0, fwhm=1.4, lmin=20, lmax_T=200, lmax_P=200)
    with pytest.raises(ValueError, match="residual lenses"):
        hiphi.Reconstruction(e, "EB", spec=dict(cmb, pp_res=cmb["pp"]), Lmax=100).likelihood_data([8, 60, 101])


def test_no_response(cmb, tmp_path):
    """No weight for multipoles without a reconstruction, L > 2 lmax."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=20, lmax_T=60, lmax_P=60)
    r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=140)
    for weights in ("variance", "uniform"):
        d = r.likelihood_data([2, 60, 141], weights=weights, **COARSE)
        assert not np.any(d.windows[:, 121:]) and np.all(np.isinf(d.variance[121:])) and np.all(np.diag(d.cov) > 0)
    with pytest.raises(ValueError, match="no response"):
        r.likelihood_data([2, 141], weights=np.ones(141))
    with pytest.raises(ValueError, match="no weight"):
        r.likelihood_data([2, 121, 141])
    with pytest.raises(ValueError, match="no TT"):
        d.theory(cmb={"TE": cmb["len_TE"]})
    with pytest.raises(ValueError, match="L < 2"):
        r.likelihood_data([1, 60], weights="uniform").save_cmblikes(tmp_path / "lens")


def test_cross(cmb, data):
    """The cross-spectrum of a reconstruction with itself is its auto-spectrum."""
    r, d = data
    x = r.cross(r).likelihood_data(EDGES, fsky=0.4)
    for a in ("windows", "cov", "cov_cmb", "cov_cmb_same_sky", "N1", "dN1_dkk"):
        u, v = getattr(x, a), getattr(d, a)
        assert np.allclose(u, v, rtol=0, atol=1e-6 * np.abs(v).max()), a
    assert np.allclose(x.dcmb["TT"], d.dcmb["TT"], rtol=0, atol=1e-6 * np.abs(d.dcmb["TT"]).max())


def test_errors(data):
    r, _ = data
    for kw, match in (({"edges": [0, 10]}, "from 1"), ({"edges": [2, 400]}, "edges"), ({"edges": [2, 10.5]}, "edges"),
                      ({"fsky": 0.0}, "fsky"), ({"weights": "x"}, "weights"),
                      ({"weights": np.ones(4)}, "weights"), ({"bias": np.ones(4)}, "bias")):
        with pytest.raises(ValueError, match=match):
            r.likelihood_data(**({"edges": EDGES} | kw))
    with pytest.raises(TypeError, match="beta_max"):
        r.likelihood_data(EDGES, beta_max=0.1)
    with pytest.raises(ValueError, match="lensing"):
        LikelihoodData(hiphi.Reconstruction(r.exp, "T", field="amp", spec=r.spec, Lmax=300), EDGES)


def test_cmblikes(cmb, data, tmp_path):
    """The files, read as Cobaya does (its CMBlikes likelihood was compared directly in docs/validation.md)."""
    _, d = data
    root = tmp_path / "lens"
    d.save_cmblikes(root)
    ini = dict(x.split(" = ") for x in root.with_suffix(".dataset").read_text().splitlines() if " = " in x)
    top, nb = int(ini["cl_lmax"]), int(ini["nbins"])
    l = np.arange(top + 1)
    other = dict(cmb, len_TT=1.01 * cmb["len_TT"], kk=1.02 * cmb["kk"])
    D = {"TT": l * (l + 1) / (2 * np.pi) * other["len_TT"][:top + 1], "PP": 2 / np.pi * other["kk"][:top + 1]}
    read = lambda k: [np.loadtxt(tmp_path / (ini[k] % (b + 1))) for b in range(nb)]
    got = np.array([w[:, 1] @ D["PP"][w[:, 0].astype(int)] for w in read("bin_window_files")])
    order = ini["linear_correction_bin_window_in_order"].split()
    assert order == ["TT", "PP"]
    got += [sum(w[:, 1 + i] @ D[k][w[:, 0].astype(int)] for i, k in enumerate(order)) for w in read("linear_correction_bin_window_files")]
    got -= np.loadtxt(tmp_path / ini["linear_correction_fiducial_file"])[:, 1]
    assert np.allclose(got, 2 / np.pi * d.theory(other["kk"], other), rtol=1e-6, atol=0)
    hat = np.loadtxt(tmp_path / ini["cl_hat_file"])
    assert np.allclose(hat[:, 4], 2 / np.pi * d.bin(d.clkk), rtol=1e-7, atol=0)
    assert np.allclose(np.loadtxt(tmp_path / ini["covmat_fiducial"]), (2 / np.pi) ** 2 * d.cov, rtol=1e-7, atol=0)
    d.save_cmblikes(root, calibration="A_planck")
    assert "calibration_param = lens.paramnames\n" in root.with_suffix(".dataset").read_text()
    assert (tmp_path / "lens.paramnames").read_text().split()[0] == "A_planck"
    with pytest.raises(ValueError, match="calibration"):
        d.save_cmblikes(root, marginalize=True, calibration="A_planck")
    d.save_cmblikes(root, marginalize=True)
    assert "fields_required = P\n" in root.with_suffix(".dataset").read_text()
    assert np.allclose(np.loadtxt(tmp_path / ini["covmat_fiducial"]), (2 / np.pi) ** 2 * (d.cov + d.cov_cmb), rtol=1e-7, atol=0)
    with pytest.raises(ValueError, match="lmax"):
        d.save_cmblikes(root, lmax=100)


def test_tb(cmb):
    """With the perpendicular spectra off, scaling TE scales the TB response by exactly the same factor."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=10, lmax_T=60, lmax_P=60)
    r = hiphi.Reconstruction(e, pairs="TB", spec=cmb, Lmax=60, perp=False)
    dR, dN = hiphi.cmb_derivatives(r, **COARSE)
    l = np.arange(61)
    D = l * (l + 1) / (2 * np.pi) * r.Cresp[:, 0, 1]
    assert np.allclose(dR["TE"][2:] @ D, 2, rtol=1e-9, atol=0)
    d = r.likelihood_data([8, 20, 41, 61], **COARSE)
    assert np.allclose(d.dprimary_dcmb["TE"] @ D, 2 * d.theory(), rtol=1e-9, atol=0)
    assert np.allclose(d.dN1_dcmb["TE"], d.windows @ dN["TE"], rtol=0, atol=1e-10 * np.abs(d.dN1_dcmb["TE"]).max())
    want = d.windows @ (d.clkk[:, None] * dR["TE"] + dN["TE"])
    assert np.allclose(d.dcmb["TE"], want, rtol=0, atol=1e-10 * np.abs(want).max())
    assert np.allclose(d.dN1_dkk @ cmb["kk"][:121], d.bin(d.N1), rtol=1e-10, atol=0)


def test_bb(cmb, tmp_path):
    """BB is held fixed, leaving only the direct lensing correction."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=2, lmax_T=20, lmax_P=20)
    r = hiphi.Reconstruction(e, pairs="BB", spec=cmb, Lmax=15)
    d = r.likelihood_data([2, 16])
    assert not d.dcmb and not np.any(d.cov_cmb) and np.array_equal(d.theory(cmb=cmb), d.theory())
    with pytest.raises(ValueError, match="two bands"):
        d.save_cmblikes(tmp_path / "one")
    with pytest.raises(ValueError, match="calibration"):
        r.likelihood_data([2, 8, 16]).save_cmblikes(tmp_path / "bb", calibration="A_planck")


def test_cmblikes_marginal_mean(cmb, data, tmp_path):
    """As in Planck 2018 VIII: a CMB measurement changes the mean and covariance."""
    r, d = data
    root = tmp_path / "lens"
    n = r.lmax + 1
    l = np.arange(n)
    measured = {"TT": 1.01 * cmb["len_TT"][:n]}
    cov = np.eye(n)
    shift = d.dcmb["TT"] @ (0.01 * l * (l + 1) * cmb["len_TT"][:n] / (2 * np.pi))
    d.save_cmblikes(root, marginalize=True, cmb=measured, cmb_cov=cov)
    fid = np.loadtxt(tmp_path / "lens_fiducial_correction.dat")[:, 1]
    assert np.allclose(fid, 2 / np.pi * (d.dkk @ d.clkk_n1 - shift), rtol=1e-11, atol=0)
    # an error y^2 = 1.01 of the calibration of the measured spectra gives that of the signal and N1, y^4
    assert np.allclose(shift, 0.02 * d.bin(d.clkk + d.N1), rtol=0.03, atol=0)
    want = d.cov + d.dcmb["TT"] @ d.dcmb["TT"].T
    assert np.allclose(np.loadtxt(tmp_path / "lens_cov.dat"), (2 / np.pi) ** 2 * want, rtol=1e-12, atol=0)
    d.save_cmblikes(root, marginalize=True, cov=d.cov, cmb=measured, cmb_cov=cov)                    # added also to a given one
    assert np.allclose(np.loadtxt(tmp_path / "lens_cov.dat"), (2 / np.pi) ** 2 * want, rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="marginalize"):
        d.save_cmblikes(root, cmb=measured)
    with pytest.raises(ValueError, match="cov"):
        d.save_cmblikes(root, marginalize=True, cov=np.diag(d.cov))


def test_cobaya(cmb, data, tmp_path):
    """Optional round trip through Cobaya itself, with calibration or a measured CMB mean."""
    CMBlikes = pytest.importorskip("cobaya.likelihoods.base_classes.cmblikes").CMBlikes
    _, d = data
    l = np.arange(len(cmb["kk"]))
    kk = 1.07 * cmb["kk"]
    tt = 1.03 * cmb["len_TT"]
    dls = {"pp": 2 / np.pi * kk, "tt": l * (l + 1) * tt / (2 * np.pi)}
    for marginalize in (False, True):
        root = tmp_path / "lens"
        kw = dict(marginalize=True, cmb={"TT": tt}) if marginalize else dict(calibration="A_planck")
        d.save_cmblikes(root, **kw)
        like = CMBlikes({"dataset_file": str(root) + ".dataset"})
        got = like.log_likelihood(dls, A_planck=1.01)
        diff = d.theory(kk, {"TT": tt if marginalize else tt / 1.01 ** 2}) - d.theory()
        want = -0.5 * diff @ np.linalg.solve(d.cov + marginalize * d.cov_cmb, diff)
        assert np.isclose(got, want, rtol=1e-10, atol=0)
