"""Realization-dependent subtraction of bispectra (maps.rd_bispectrum) and the sum of their terms (FlatKernels.terms)."""
import numpy as np
import pytest

import hiphi


def test_rd_bispectrum_wick():
    """For Gaussian data with covariance C and simulations with covariance F the expectation of the subtracted products is that of the
    products for data with C - F.  Two-component skies: the expectations over the data and three simulations are exact with four
    Gauss-Hermite points for each of the eight variables, given to the function as a trailing axis."""
    rng = np.random.default_rng(2)
    n = 2
    a = rng.normal(size=(5, n, n))
    G = a[:3] + a[:3].transpose(0, 2, 1)
    F, C = np.eye(n) + a[3] @ a[3].T, np.eye(n) + a[4] @ a[4].T
    x, w = np.polynomial.hermite_e.hermegauss(4)
    X = np.array(np.meshgrid(*[x] * 8, indexing="ij")).reshape(4, n, -1)
    W = np.prod(np.meshgrid(*[w / w.sum()] * 8, indexing="ij"), axis=0).ravel()
    d = np.linalg.cholesky(C) @ X[0]
    s = [np.linalg.cholesky(F) @ y for y in X[1:]]

    def moment(S, m=3):
        t = [np.trace(g @ S) for g in G]
        p = {(i, j): 2 * np.trace(G[i] @ S @ G[j] @ S) for i, j in ((0, 1), (0, 2), (1, 2))}
        if m == 2:
            return t[0] * t[1] + p[0, 1]
        return (t[0] * t[1] * t[2] + p[0, 1] * t[2] + p[0, 2] * t[1] + p[1, 2] * t[0]
                + 8 * np.trace(G[0] @ S @ G[1] @ S @ G[2] @ S))

    def qe(u, v):
        return np.einsum("aij,in,jn->an", G, u, v)

    mf = np.einsum("aij,ij->a", G, F)[:, None]
    rd, raw = hiphi.maps.rd_bispectrum(qe, lambda u, v, z: u[0] * v[1] * z[2], d, s, mean_field=mf)
    assert np.isclose(W @ rd, moment(C - F), rtol=1e-9) and np.isclose(W @ raw, moment(C), rtol=1e-9)
    rd, raw = hiphi.maps.rd_bispectrum(qe, lambda u, v, z: u[0] * v[1] * z, d, s, tracer=1.0, mean_field=[mf] * 3)
    assert np.isclose(W @ rd, moment(C - F, 2), rtol=1e-9) and np.isclose(W @ raw, moment(C, 2), rtol=1e-9)


@pytest.mark.medium
def test_terms():
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=500, lmax_P=500)
    rec = hiphi.Reconstruction(exp, "T", spec_lmax=1700)
    k = rec.bispectrum(nr=128, nphi=96)
    L = 300, 200, 400
    kk = np.asarray(rec.spec["kk"])
    B = lambda a, b, c: 1e-3 * kk[200] * 1 / (1 + (a + b + c) / 500.0) ** 3  # noqa: E731
    kw = dict(nq=(32, 24), nq_T1=(32, 24), qmax=1000)
    o = k.terms(*L, rec.clpp, bispectrum=B, **kw)
    assert np.isclose(o["T0"], k.T0(*L)) and np.isclose(o["signal"], B(*L))
    C = kk[list(L)]
    assert np.isclose(o["M"], k.R(300, 200, 400) * C[1] * C[2] + k.R(200, 400, 300) * C[0] * C[2] + k.R(400, 300, 200) * C[0] * C[1], rtol=1e-3)
    assert np.isclose(o["P1"], k.S(300, 200, 400) * C[2] + k.S(200, 400, 300) * C[0] + k.S(400, 300, 200) * C[1], rtol=1e-3)
    assert np.isclose(o["raw"] - o["rd"], o["P1"] + o["T0"] + o["T1"])
    assert np.allclose([o["T2"], o["T32"]], k.rings(*L, rec.clpp, B, qmax=1000)[0]) and o["T2"] != 0
    q = k.terms(*L, rec.clpp, n_rings=0, **kw)
    assert "T2" not in q and np.isclose(q["rd"], o["M"] + o["P2"])
    p = k.terms(400, 300, 200, rec.clpp, bispectrum=B, **kw)          # another order of the same triangle
    for a in o:
        assert np.isclose(o[a], p[a], rtol=2e-2, atol=2e-3 * abs(o["raw"])), a
    # the lenses themselves as tracers: a subset of the same terms
    t = k.terms(*L, rec.clpp, tracers=[kk], bispectrum=B, **kw)
    assert np.isclose(t["P1"], k.S(*L) * C[2], rtol=1e-3) and t["T0"] == 0
    assert np.isclose(t["M"], k.R(300, 200, 400) * C[1] * C[2] + k.R(200, 400, 300) * C[0] * C[2], rtol=1e-3)
    u = k.terms(*L, rec.clpp, tracers=[kk, kk], bispectrum=B, **kw)
    assert np.isclose(u["M"], k.R(*L) * C[1] * C[2], rtol=1e-3) and u["raw"] == u["rd"]
    with pytest.raises(ValueError):
        hiphi.Reconstruction(exp, "T", spec_lmax=1200).bispectrum().terms(*L, rec.clpp, nq=(8, 8))
