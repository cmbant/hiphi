"""Flat-sky N2: the FFT lattice correlation against the brute-force lattice double sum, and the f2 symmetries."""
import numpy as np
import pytest

from qebias import lensing
from qebias.flatsky import FlatN2

from conftest import setup


@pytest.fixture(scope="module")
def models(cmb):
    lmax = 300
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    from qebias import spectra
    _, Cg_ext = spectra.matrices(cmb, 1500)

    def make(fields, curl, **kw):
        e = est(fields, curl)
        return FlatN2(e, e, Cg_ext, cmb["pp"], dl=40.0, qmax=900.0, **kw)
    return make


@pytest.mark.parametrize("fields,curl,partition", [("T", False, 0), ("EB", False, 4), ("TEB", True, 4)])
def test_ring_vs_direct(models, fields, curl, partition):
    m = models(fields, curl, partition=partition)
    q = np.array([120.0, 70.0])
    f, d = m.ring(100, q), m.ring_direct(100, q)
    assert abs(f - d) < 1e-11 * abs(d)


def test_f2_symmetric(models):
    """f2 is symmetric in the two lens modes (which the lens-mode partition relies on)."""
    m = models("TEB", False)
    rng = np.random.default_rng(1)
    l, q1 = rng.uniform(-300, 300, (2, 2, 7))
    lp = rng.uniform(-300, 300, (2, 7))
    q2 = l - lp - q1
    a, b = m.f2(l, lp, q1, q2), m.f2(l, lp, q2, q1)
    assert np.abs(a - b).max() < 1e-12 * np.abs(a).max()


@pytest.fixture(scope="module")
def ests(cmb):
    lmax = 200
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    from qebias import Estimator, Leg, Term, spectra
    _, Cg_ext = spectra.matrices(cmb, 1500)
    rng = np.random.default_rng(5)
    w = lambda: rng.normal(size=lmax + 1) + 1j * rng.normal(size=lmax + 1)  # noqa: E731
    gen = Estimator([Term(Leg(1, {0: w(), 2: w()}), Leg(-1, {-2: w(), 0: w()}), w())], est("TEB").F)
    return dict(T=est("T"), EB=est("EB"), TEB=est("TEB"), Tc=est("T", True), TEBc=est("TEB", True), gen=gen,
                Tu=lensing(lmax, Cg * 1.1, est("T").F, "T", Lmax=2 * lmax)), Cg_ext, cmb["pp"]


@pytest.mark.parametrize("pair", [("T", "T"), ("Tc", "Tc"), ("EB", "EB"), ("TEB", "TEB"), ("TEBc", "TEBc"),
                                  ("T", "Tu"), ("EB", "TEB"), ("gen", "gen"), ("gen", "TEB")])
def test_ring_reductions(ests, pair):
    """The reduced ring (auto-spectrum, spin-conjugation and combined-kernel reductions, half-plane FFTs) against
    the unreduced 16 na^2 FFT ring, at q and -q (the symmetrized weights make the integrand even in q)."""
    E, Cg_ext, clpp = ests
    m = FlatN2(E[pair[0]], E[pair[1]], Cg_ext, clpp, dl=40.0, qmax=900.0)
    q = np.array([120.0, 70.0])
    f, r, rm = m.ring(100, q), m.ring_ref(100, q), m.ring_ref(100, -q)
    assert abs(f - r) < 1e-12 * abs(r) and abs(rm - r) < 1e-12 * abs(r)


@pytest.mark.parametrize("pair", [("T", "T"), ("EB", "TEB"), ("TEBc", "TEBc")])
def test_quadrant(ests, pair):
    """quadrant=True (one quadrant of q) equals the half-circle integral, and the automatic check selects it."""
    E, Cg_ext, clpp = ests
    m = FlatN2(E[pair[0]], E[pair[1]], Cg_ext, clpp, dl=40.0, qmax=900.0)
    a, b = m.N2u([60, 150], nq=(6, 8), quadrant=False, single=False), m.N2u([60, 150], nq=(6, 8), quadrant=True, single=False)
    assert np.abs(a - b).max() < 1e-12 * np.abs(a).max()
    assert np.abs(m.N2u([60, 150], nq=(6, 8)) - a).max() < 1e-6 * np.abs(a).max()             # transforms in single precision


def test_n2_edge_cases(ests, cmb):
    """qmin does not change the instance, kernels tuples in ring_ref, a vanishing estimator, empty Ls, a
    non-Hermitian response matrix (auto reduction off)."""
    from qebias import Estimator
    E, Cg_ext, clpp = ests
    m = FlatN2(E["T"], E["T"], Cg_ext, clpp, dl=40.0, qmax=900.0)
    q = np.array([120.0, 70.0])
    r0 = m.ring(100, q)
    m.N2u([100], nq=(4, 8), qmin=80.0)
    assert m.ring(100, q) == r0
    assert abs(m.ring_ref(100, q, Wh=m.kernels(q)) - r0) < 1e-12 * abs(r0)
    with pytest.raises(ValueError):
        m.N2u([100], qmin=-1.0)
    assert len(m.N2u([], nq=(4, 8))) == 0
    z = Estimator(E["T"].terms, 0 * E["T"].F)
    mz = FlatN2(z, z, Cg_ext, clpp, dl=40.0, qmax=900.0)
    assert np.all(mz.N2u([100], nq=(4, 8)) == 0) and mz.ring_ref(100, q) == 0j and mz.ring_direct(100, q) == 0j
    with pytest.raises(ValueError):
        FlatN2(E["T"], E["T"], Cg_ext, clpp, dl=40.0, qmax=0.0)
    with pytest.raises(ValueError):
        FlatN2(E["T"], E["T"], Cg_ext[:10], clpp, dl=40.0, qmax=900.0)
    with pytest.raises(ValueError):
        m.N2u([-1], nq=(4, 8))
    C = Cg_ext.copy()
    C[:, 0, 1] *= 1.3
    mh = FlatN2(E["TEB"], E["TEB"], C, clpp, dl=40.0, qmax=900.0)
    a, b = mh.ring(100, q), mh.ring_ref(100, q)
    assert abs(a - b) < 1e-12 * abs(b)


def _gg_from(C):
    """Gradient-gradient columns that equal the TEB spectra C (the unlensed limit of the exact response)."""
    TT, EE, BB, TE = C[:, 0, 0], C[:, 1, 1], C[:, 2, 2], C[:, 0, 1]
    return np.stack([TT, TT] + [EE + BB] * 3 + [EE - BB] * 3 + [TE] * 4, 1)


@pytest.fixture(scope="module")
def exact_models(cmb):
    lmax = 300
    Ctot, Cg, clpp, est = setup(cmb, lmax)
    from qebias import spectra
    _, Cg_ext = spectra.matrices(cmb, 1500)

    def make(fields, curl, gg, **kw):
        e = est(fields, curl)
        return FlatN2(e, e, Cg_ext, cmb["pp"], dl=40.0, qmax=900.0, gradgrad=gg, **kw)
    return make, Cg_ext


def test_gradgrad_reduces_to_grad(exact_models):
    """With gradient-gradient columns equal to the gradient spectra the exact f2 is the gradient-spectrum form."""
    make, Cg_ext = exact_models
    from qebias.flatsky.n2 import gradgrad_frame
    T = gradgrad_frame(_gg_from(Cg_ext))
    ref = np.zeros_like(T)
    ref[:, 0, 0] = Cg_ext
    assert np.abs(T - ref).max() < 1e-14 * np.abs(Cg_ext).max()
    a, b = make("TEB", False, _gg_from(Cg_ext)), make("TEB", False, None)
    rng = np.random.default_rng(2)
    l, q1 = rng.uniform(-300, 300, (2, 2, 7))
    lp = rng.uniform(-300, 300, (2, 7))
    fa, fb = a.f2(l, lp, q1, l - lp - q1), b.f2(l, lp, q1, l - lp - q1)
    assert np.abs(fa - fb).max() < 1e-12 * np.abs(fb).max()
    q = np.array([120.0, 70.0])
    assert abs(a.ring(100, q) / b.ring(100, q) - 1) < 1e-12


@pytest.mark.parametrize("fields,curl", [("T", False), ("EB", False), ("TEB", True)])
def test_gradgrad_ring_vs_direct(exact_models, cmb, fields, curl):
    """Exact f2 (CAMB gradient-gradient spectra): reduced and unreduced rings against the brute-force sum, f2
    symmetric in the lens modes, and a per-cent-level change from the gradient-spectrum form."""
    if "gradgrad" not in cmb:
        pytest.skip("CAMB without get_lensed_gradient_gradient_cls")
    make, _ = exact_models
    m = make(fields, curl, cmb["gradgrad"])
    q = np.array([120.0, 70.0])
    f, r, d = m.ring(100, q), m.ring_ref(100, q), m.ring_direct(100, q)
    assert abs(f - d) < 1e-11 * abs(d) and abs(r - d) < 1e-11 * abs(d)
    rng = np.random.default_rng(1)
    l, q1 = rng.uniform(-300, 300, (2, 2, 7))
    lp = rng.uniform(-300, 300, (2, 7))
    q2 = l - lp - q1
    a, b = m.f2(l, lp, q1, q2), m.f2(l, lp, q2, q1)
    assert np.abs(a - b).max() < 1e-12 * np.abs(a).max()
    g = make(fields, curl, None).ring(100, q)
    assert 1e-5 < abs(f / g - 1) < 0.05
    # De-duplicated _Htab matches direct _Hs interpolation to rounding
    P = m._prep(100)
    p = P["l1"]
    r_ = np.hypot(*p)
    pos = r_ > 0
    rr = np.where(pos, r_, 1.0)
    c_, s_ = np.where(pos, p[0] / rr, 1.0), np.where(pos, p[1] / rr, 0.0)
    t_ = r_ - m.shift
    nl_ = len(m._Hs) - 1
    tc_ = np.clip(t_, 0, nl_)
    i_ = np.minimum(np.floor(tc_).astype(np.int64), max(nl_ - 1, 0))
    f_ = (tc_ - i_)[:, None]
    na_ = len(m.act)
    T_ref = ((m._Hs[i_] * (1 - f_) + m._Hs[np.minimum(i_ + 1, nl_)] * f_)
             * np.where(t_ <= nl_, r_ ** 2, 0.0)[:, None]).T.reshape(3, na_, na_, -1)
    u_ = m._u(*p)
    ph_ = np.conj(u_)[:, None, :] * u_[None, :, :]
    cc_, ss_, cs_ = c_ * c_, s_ * s_, c_ * s_
    ref_L = ((cc_ * T_ref[0] - 2 * cs_ * T_ref[1] + ss_ * T_ref[2]) * ph_,
             (cs_ * (T_ref[0] - T_ref[2]) + (cc_ - ss_) * T_ref[1]) * ph_,
             (ss_ * T_ref[0] + 2 * cs_ * T_ref[1] + cc_ * T_ref[2]) * ph_)
    for got, ref in zip(m._Htab(p)[1:], ref_L):
        assert np.allclose(got, ref, rtol=0, atol=1e-13 * max(np.abs(ref).max(), 1e-30))


def test_n2_batches_threads_dl(ests, cmb):
    """N2u does not depend on the batches of L or the number of threads; the default dl scales with lmax."""
    E, Cg_ext, clpp = ests
    m = FlatN2(E["EB"], E["EB"], Cg_ext, clpp, dl=40.0, qmax=900.0, nthreads=1)
    Ls = [5, 60, 200, 350]
    v = m.N2u(Ls, nq=(6, 8))
    m3 = FlatN2(E["EB"], E["EB"], Cg_ext, clpp, dl=40.0, qmax=900.0, nthreads=3)
    assert np.allclose(m3.N2u(Ls, nq=(6, 8), batch=3), v, rtol=1e-12)
    assert np.allclose(m.N2u(Ls, nq=(6, 8), batch=1), v, rtol=1e-12)
    assert FlatN2(E["EB"], E["EB"], Cg_ext, clpp, qmax=900.0).dl == E["EB"].lmax / 100
    with pytest.raises(ValueError, match="batch"):
        m.N2u(Ls, batch=0)


def test_quadrant_bandlimited_and_single_scaling(ests):
    """Automatic quadrant=None is not fooled when C^phiphi vanishes at the midpoint radius (asymmetric estimator with
    band-limited clpp); single=True stays accurate under extreme spectrum scaling; N2u checks estimator Lmax."""
    E, Cg_ext, clpp = ests
    # 1. C^phiphi only at L <= 100, with the middle one of the lens modes beyond its reach (2 lmax + 100), where the integrand vanishes
    cl_band = clpp.copy()
    cl_band[101:] = 0.0
    m = FlatN2(E["gen"], E["gen"], Cg_ext, cl_band, dl=40.0, qmax=2000.0)
    a_full = m.N2u([50], nq=(12, 8), quadrant=False, single=False)
    a_auto = m.N2u([50], nq=(12, 8), quadrant=None, single=False)
    a_quad = m.N2u([50], nq=(12, 8), quadrant=True, single=False)
    assert abs(a_quad[0] - a_full[0]) > 1e-3 * abs(a_full[0])   # genuinely lacks q_y -> -q_y symmetry
    assert abs(a_auto[0] - a_full[0]) < 1e-12 * abs(a_full[0])
    # 2. Scale invariance of single=True across extreme scales (e.g. Kelvin units / tiny or huge clpp)
    ref = FlatN2(E["TEB"], E["TEB"], Cg_ext, clpp, dl=40.0, qmax=900.0).N2u([100], nq=(6, 8), single=False)[0]
    for sC, sP in ((1e-25, 1e-20), (1e20, 1e15)):
        ms = FlatN2(E["TEB"], E["TEB"], Cg_ext * sC, clpp * sP, dl=40.0, qmax=900.0)
        v_s = ms.N2u([100], nq=(6, 8), single=True)[0]
        assert np.isfinite(v_s) and abs(v_s / (ref * sC ** 2 * sP ** 2) - 1) < 1e-5
    # 3. _check_out rejects L beyond estimator Lmax
    e_short = lensing(E["T"].lmax, Cg_ext[:E["T"].lmax + 1], E["T"].F, "T", Lmax=80)
    ms_l = FlatN2(e_short, e_short, Cg_ext, clpp, dl=40.0, qmax=900.0)
    with pytest.raises(ValueError, match="L = 80"):
        ms_l.N2u([100], nq=(4, 8))
    # 4. An empty-lattice L (L = 0 for lensing) does not disable quadrant symmetry for other Ls in the batch
    m_t = FlatN2(E["T"], E["T"], Cg_ext, clpp, dl=40.0, qmax=900.0, nthreads=1)
    n_q = []
    orig_k = m_t.kernels
    m_t.kernels = lambda q: (n_q.append(1), orig_k(q))[1]
    m_t.N2u([60], nq=(4, 8))
    k1 = len(n_q)
    n_q.clear()
    v0 = m_t.N2u([0, 60], nq=(4, 8))
    assert v0[0] == 0 and len(n_q) == k1


def test_gradgrad_derivative_of_lensed_spectra():
    """The second-order response to a pair of opposite lens modes, from the full-sky gradient-gradient spectra, gives the derivative of
    CAMB's lensed spectra with respect to the lensing spectrum."""
    import qebias as qb
    from qebias.spectra import camb_full_sky_available
    from qebias.flatsky.n2 import _rot, gradgrad_frame
    if not camb_full_sky_available():
        pytest.skip("needs CAMB >= 2.0.6")
    cam = qb.CambLensing(4000)
    s = cam.spectra()
    pp = cam.results.get_lens_potential_cls(raw_cl=True)[:, 0]
    L = np.arange(len(pp), dtype=float)
    q0, eps = 60.0, 0.02
    d = pp * np.exp(-8 * np.log(np.maximum(L, 0.1) / q0) ** 2)
    up, dn = (cam.spectra(pp + e * d, gradgrad=False) for e in (eps, -eps))
    T = gradgrad_frame(s["gradgrad"])
    phi = (np.arange(128) + 0.5) * 2 * np.pi / 128
    x = np.linspace(-1.1, 1.1, 60)
    q = (q0 * np.exp(x))[:, None]
    w = np.interp(q, L, d) * (q * (q + 1)) ** 2 * (q + 0.5) / q ** 3 * (x[1] - x[0]) / (2 * np.pi) / len(phi)      # full-sky measure
    for l in (1000, 2000):
        px, py = l - q * np.cos(phi), -q * np.sin(phi)
        p, a = np.hypot(px, py), np.arctan2(py, px)
        i = p.astype(int)
        f = (p - i)[..., None, None, None, None]
        qp = np.stack([q * np.cos(phi - a), q * np.sin(phi - a)], -1)                                 # q in the frame of p
        M = np.einsum("...a,...b,...abij->...ij", qp, qp, (T[i] * (1 - f) + T[i + 1] * f)) * (p ** 2)[..., None, None]
        R = _rot(a)
        A = np.einsum("...ik,...kl,...jl->...ij", R, M, R)
        q_l = np.stack([q * np.cos(phi), q * np.sin(phi)], -1)
        A = A - np.einsum("...a,...b,abij->...ij", q_l, q_l, T[l]) * l ** 2
        dC = np.einsum("qp,qpij->ij", np.broadcast_to(w, p.shape), A)
        for j, k in enumerate(("TT", "EE", "BB")):
            exact = (up["len_" + k][l] - dn["len_" + k][l]) / (2 * eps)
            assert abs(dC[j, j] / exact - 1) < 0.01, (l, k, dC[j, j] / exact - 1)
