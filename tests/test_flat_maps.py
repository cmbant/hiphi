"""Map-level flat-sky estimators (flatsky.maps.qe_flat) against a direct convolution sum over input modes,
xbar(L) = sum_terms h(|L|) i^S exp(-i S phi_L) box^-2 sum_l1 a(l1) b(L - l1), for several estimators, plus the shared
list call.  The statistical normalization (<xbar conj(xbar)> = box^2 N0u, <xbar phi*> = box^2 R C^phiphi) was checked
with Gaussian and first-order lensed simulations (1-3 per cent per band, consistent with the simulation noise)."""
import numpy as np
import pytest

from qebias import estimators as es
from qebias.flatsky.maps import qe_flat, lgrid, _interp, spin_components


def _direct(est, T, E, B, box, Ls, shift=0.5):
    n = T.shape[0]
    k = np.fft.fftfreq(n, 1.0 / n).astype(int)
    ok = np.abs(k) < n // 2                       # Nyquist row/column dropped, as in qe_flat
    lx, ly = lgrid(n, box)
    ll = np.hypot(lx, ly)
    e = np.where(ll > 0, (lx + 1j * ly) / np.where(ll > 0, ll, 1.0), 1.0)
    X = spin_components(T, E, B)
    pos = {kk: i for i, kk in enumerate(k)}

    def leg(tm_leg):
        a = sum(_interp(w, ll - shift) * X[b] for b, w in est.cW(tm_leg).items())
        a = a * 1j ** (-tm_leg.s) * e ** tm_leg.s
        return np.where(ok[:, None] & ok[None, :], a, 0)

    out = []
    for (Kx, Ky) in Ls:
        dk = 2 * np.pi / box
        L = dk * np.hypot(Kx, Ky)
        eL = (Kx + 1j * Ky) / np.hypot(Kx, Ky)
        tot = 0
        for tm in est.terms:
            A, Bm = leg(tm.A), leg(tm.B)
            s = 0
            for i, kx in enumerate(k):
                for j, ky in enumerate(k):
                    px, py = Kx - kx, Ky - ky
                    if px in pos and py in pos:
                        s += A[i, j] * Bm[pos[px], pos[py]]
            h = np.interp(L - shift, np.arange(len(tm.h)), tm.h)
            tot += h * 1j ** tm.S * np.conj(eL) ** tm.S * s / box ** 2
        out.append(tot)
    return np.array(out)


@pytest.mark.parametrize("field,fields", [("lens", "T"), ("curl", "EB"), ("lens", "TEB"), ("amp", "TEB"),
                                          ("rot", "EB"), ("src", "T")])
def test_qe_flat_direct(field, fields, n=24, lmax=40):
    rng = np.random.default_rng(4)
    box = 2 * np.pi * n / (2.2 * lmax)           # modes to 1.1 lmax in each direction
    l = np.arange(lmax + 1.0)
    TT, EE, BB = 1e3 / (l + 10) ** 1.5, 30 / (l + 20) ** 1.2, 3 / (l + 20)
    TE = 0.5 * np.sqrt(TT * EE) * np.cos(l / 15)
    Cw = es.teb_matrix(lmax, TT=TT, EE=EE, BB=BB, TE=TE)
    F = np.linalg.inv(Cw[2:] + 0.1 * np.eye(3) * TT[2:, None, None])
    F = np.concatenate([np.zeros((2, 3, 3)), F])
    est = es.quadratic(lmax, Cw, F, field=field, fields=fields)
    T, E, B = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(3))
    x = qe_flat(est, T, E, B, box)
    k = np.fft.fftfreq(n, 1.0 / n).astype(int)
    Ls = [(1, 0), (3, -2), (0, 7), (-9, 5), (11, 11)]
    d = _direct(est, T, E, B, box, Ls)
    got = np.array([x[np.flatnonzero(k == a)[0], np.flatnonzero(k == b)[0]] for a, b in Ls])
    assert np.allclose(got, d, rtol=1e-10, atol=1e-12 * np.abs(d).max())


def test_qe_flat_list(n=32, lmax=50):
    rng = np.random.default_rng(5)
    box = 2 * np.pi * n / (2.2 * lmax)
    l = np.arange(lmax + 1.0)
    Cw = es.teb_matrix(lmax, TT=1e3 / (l + 10) ** 1.5, EE=30 / (l + 20) ** 1.2)
    F = np.broadcast_to(np.diag([1.0, 1.0, 1.0]), (lmax + 1, 3, 3)).copy()
    ests = [es.quadratic(lmax, Cw, F, field=f, fields="TEB") for f in ("lens", "curl")]
    T, E, B = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(3))
    joint = qe_flat(ests, T, E, B, box)
    for e_, j in zip(ests, joint):
        assert np.allclose(qe_flat(e_, T, E, B, box), j, rtol=0, atol=1e-13 * np.abs(j).max())
    assert qe_flat([], T, E, B, box) == []
    # estimator with shorter h than Lmax must be zero beyond len(h) - 1, not extrapolated
    est_short = es.quadratic(lmax, Cw, F, "lens", "T", Lmax=20)
    xs = qe_flat(est_short, T, E, B, box, Lmax=2 * lmax)
    lx, ly = lgrid(n, box)
    assert np.all(xs[np.hypot(lx, ly) >= 21.0] == 0)


def test_flat_no_reference_cycles():
    """FlatSkyBiases.N0u and response leave no reference cycles, which would keep their large work arrays alive
    until a garbage-collection pass (a recursive closure once grew the memory by ~200 MB per multipole)."""
    import gc
    import qebias as qb
    lmax = 200
    l = np.arange(lmax + 1.0)
    Cw = es.teb_matrix(lmax, TT=1e3 / (l + 10) ** 1.5, EE=30 / (l + 20) ** 1.2, BB=1 / (l + 20))
    F = np.broadcast_to(np.eye(3), (lmax + 1, 3, 3)).copy()
    est = es.quadratic(lmax, Cw, F, fields="TEB")
    fb = qb.FlatSkyBiases(est, est, Cw, Cw, Clen=Cw)
    fb.N0u([50])
    gc.collect()
    gc.disable()
    try:
        fb.N0u([50])
        fb.response([50])
        fb.response([50], field="amp")
        assert gc.collect() == 0
    finally:
        gc.enable()
