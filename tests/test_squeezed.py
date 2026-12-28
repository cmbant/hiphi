"""Approximate shear and dilation estimators of lensing, from the flat-sky limit L << l (estimators.squeezed)."""
import numpy as np
import pytest

import hiphi
import test_dense as td
from hiphi import estimators as E


@pytest.mark.medium
def test_dense(lmax=5, Lp=4, tol=1e-9):
    """Response, N0 and N1 against brute-force matrices."""
    rng = np.random.default_rng(3)
    Cw, Ctot, Cresp, S = (td.rand_teb(lmax, rng) for _ in range(4))
    F = E.inverse_filter(Ctot, 2, lmax - 1, lmax)
    dense = td.Dense(lmax, Ctot, Cresp, Lp)
    L, clpp = np.arange(2, dense.Lmax + 1), np.array([0, 1.0, 0.5, 0.2, 0.1])
    for kind in ("shear", "dilation"):
        x = hiphi.squeezed(lmax, Cw, F, kind)
        fb = hiphi.FullSkyBiases(x, x, Ctot, Cresp, dense.Lmax)
        for a, b in ((fb.response()[1:Lp + 1], td.m_stats(dense.response(x)[0], dense.Lmax)[0][1:Lp + 1]),
                     (fb.N0u()[L], td.m_stats(dense.N0u(x, x), dense.Lmax)[0][L]),
                     (fb.N1u_exact(clpp, Lpmax=Lp)[L], td.m_stats(dense.N1u(x, x, clpp), dense.Lmax)[0][L])):
            assert np.abs(a - b).max() < tol * np.abs(b).max()


@pytest.mark.medium
def test_flat_weights(cmb):
    """The response on the flat sky against a direct integral of the weights over l, and the full sky."""
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=100, lmax_T=1500, lmax_P=1500)
    Ls = np.array([50, 200, 500])
    l1 = np.arange(100, 1501.0)
    th = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    out = {}
    for kind in ("shear", "dilation"):
        r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=1000, weights=f"squeezed-{kind}")
        C, dC = r.Clen[:, 0, 0], np.arange(1501) * np.gradient(r.Clen[:, 0, 0])
        G, F = r.Cresp[:, 0, 0], 1 / np.maximum(r.Ctot[:, 0, 0], 1e-30)
        want = []
        r0 = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=1000, weights=f"squeezed-{kind}", perp=False)
        for L in Ls + 0.5:                             # (the spectra at |l| - 1/2, as in the package)
            l, t = l1[:, None] + 0.5, th[None]
            l2 = np.sqrt(L ** 2 + l ** 2 - 2 * L * l * np.cos(t)) - 0.5
            ok = (l2 >= 99.5) & (l2 <= 1500.5)
            c = lambda a: np.interp(l2, np.arange(1501), a)  # noqa: E731
            f = L * l * np.cos(t) * G[l1.astype(int)][:, None] + (L ** 2 - L * l * np.cos(t)) * c(G)
            g = {"shear": dC * F ** 2, "dilation": (dC + 2 * C) * F ** 2}[kind][l1.astype(int)][:, None]
            g = g * L ** 2 / 4 * (np.cos(2 * t) if kind == "shear" else 1)
            want.append(np.sum(l * g * f * ok) * 2 * np.pi / len(th) / (2 * np.pi) ** 2)
        assert np.allclose(r0.flat.response(Ls).real, want, rtol=0.01)
        assert np.allclose(r.flat.response(Ls).real, r.response()[Ls], rtol=0.02)
        # the normalization of an estimator with these weights: N0 (unnormalized) is the response at low L
        if kind == "shear":
            assert np.allclose(r.full.N0u()[10:40].real / r.response()[10:40], 1, atol=0.1)
        out[kind] = r
    qe = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=1000)
    for r in out.values():
        assert np.all(r.N0()[10:500] > qe.N0()[10:500])
        assert np.all(np.isfinite(r.N1(flat=True)[2:]))
    # a much smaller response to sources than the usual estimator (zero for L << l)
    rs = [np.abs(x.response("src")[20:100] / x.response()[20:100]) for x in (out["shear"], qe)]
    assert np.all(rs[0] < 0.35 * rs[1])
    two = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=1000, weights="squeezed-shear", exp_grad=e, symmetrize=True)
    assert np.allclose(two.N0()[2:], out["shear"].N0()[2:], rtol=1e-10)
    for kw in (dict(fields="TEB"), dict(field="amp"), dict(curl=True)):
        with pytest.raises(ValueError, match="temperature estimator"):
            hiphi.Reconstruction(e, **{"fields": "T", **kw}, spec=cmb, weights="squeezed-shear")
    with pytest.raises(ValueError, match="kind"):
        hiphi.squeezed(10, np.zeros((11, 3, 3)), np.zeros((11, 3, 3)), "m4")
