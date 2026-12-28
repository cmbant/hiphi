"""Estimators of other fields (amplitude modulation / patchy tau, polarization rotation, point sources) and
Hu-Okamoto pairs: their linear responses (and cross-responses, also of lensing estimators), N0 and lensing N1 against
the dense brute-force reference of test_dense.py, where the modulations are applied at map level,
delta _sX = m_s x _sX, and the source power as delta <T(n) T(n')> = S(n) delta(n, n')."""
import numpy as np
import pytest

import test_dense as td
import hiphi
from hiphi import FullSkyBiases, Reconstruction, Experiment
from hiphi import estimators as E
from hiphi import maps as qm


def field_matrices(dofs, Lp, field):
    """Per lens-type DOF alpha (real Y_alpha), the first-order change of the sky covariance (src) or the operator
    x -> m_s Y_alpha _sX (modulations), in the DOF basis."""
    lmax = dofs.lmax
    grid = qm.GLGrid(2 * lmax + Lp, max(lmax, Lp))
    Y = td.harmonic_matrices(grid, lmax, (-2, 0, 2))
    T, Eb, B = (dofs.full_basis(i) for i in range(3))
    src = field == "src" or isinstance(field, E.Profile)
    if src:                                   # the map of the sources convolved with their profile
        T = T * E._source_profile(field, lmax)[:, None, None]
    X = {0: T, 2: -(Eb + 1j * B), -2: -(Eb - 1j * B)}
    flat = lambda a: a.reshape((lmax + 1) * (2 * lmax + 1), -1)  # noqa: E731
    Xm = {s: Y[s] @ flat(X[s]) for s in X}
    ana = {s: (np.conj(Y[s]) * grid.wpix[:, None]).T for s in X}
    out = []
    for _, phi in td.phi_dofs(Lp):
        f = grid.synth(phi, 0)
        if src:
            Tm = Xm[0].real
            out.append((Tm * (f.real * grid.wpix)[:, None]).T @ Tm)
            continue
        m = E.MODULATIONS[field]
        d = {s: (ana[s] @ (m[s] * f[:, None] * Xm[s])).reshape(lmax + 1, 2 * lmax + 1, -1) for s in X}
        out.append(dofs.from_full([d[0], -0.5 * (d[2] + d[-2]), 0.5j * (d[2] - d[-2])]))
    return np.array(out)


def test_fields_dense(lmax=3, Lp=5, tol=1e-10):
    rng = np.random.default_rng(11)
    Ctot, Cw, Cf, Clen = (td.rand_teb(lmax, rng) for _ in range(4))
    Fd = E.inverse_filter(Cf, 2, lmax, lmax, joint=False)
    Fj = E.inverse_filter(Cf, 2, lmax, lmax, joint=True)
    dense = td.Dense(lmax, Ctot, Clen, Lp)
    C = dense.dofs.cov(Clen)
    Rf = {"lens": dense.R}
    prof = E.Profile([1.0, 0.9, -0.7, 0.5, 0.2])
    for field in ("amp", "tau", "rot", "src", prof):
        M = field_matrices(dense.dofs, Lp, field)
        Rf[field] = M if field in ("src", prof) else M @ C + C @ np.transpose(M, (0, 2, 1))
    ests = [E.quadratic(lmax, Cw, Fj, "amp"), E.quadratic(lmax, Cw, Fd, "tau", pairs="TT,TE,EE"),
            E.quadratic(lmax, Cw, Fd, "rot", pairs="EB"), E.quadratic(lmax, Cw, Fj, "rot"),
            E.quadratic(lmax, Cw, Fd, "src", "T"), E.quadratic(lmax, Cw, Fd, prof, "T"), E.lensing(lmax, Cw, Fd, pairs="EB"),
            E.lensing(lmax, Cw, Fd, pairs="TE"), E.lensing(lmax, Cw, Fj, "TEB")]
    lpp = np.arange(Lp + 1.0)
    clpp = np.where(lpp > 0, 1.0 / (lpp + 1) ** 2, 0.0)
    Ls = np.arange(1, min(dense.Lmax, Lp) + 1)
    L = np.arange(1, dense.Lmax + 1)
    for est in ests:
        fb = FullSkyBiases(est, est, Ctot, Clen, Clen=Clen)
        for field, R in Rf.items():
            dense.R, keep = R, dense.R
            Rd = td.m_stats(dense.response(est)[0], dense.Lmax)[0]
            dense.R = keep
            got = fb.response(est, field=field)
            scale = max(np.abs(Rd[Ls]).max(), 1e-300)
            if scale > 1e-10:           # zero by parity otherwise (e.g. rotation of a parity-even estimator)
                assert np.abs(got[Ls] - Rd[Ls]).max() / scale < tol, (est.field, field)
            else:
                assert np.abs(got[Ls]).max() < 1e-10, (est.field, field)
        dense.R = Rf["lens"]
        N0d = td.m_stats(dense.N0u(est, est), dense.Lmax)[0]
        N1d = td.m_stats(dense.N1u(est, est, clpp), dense.Lmax)[0]
        assert np.abs(fb.N0u()[L] - N0d[L]).max() / np.abs(N0d[L]).max() < tol
        assert np.abs(fb.N1u_exact(clpp, Lpmax=Lp)[L] - N1d[L]).max() / np.abs(N1d[L]).max() < tol


def test_pairs_and_api(cmb):
    """Pair parsing, lensing pairs summing to the full estimator, Reconstruction with other fields."""
    assert E.field_pairs("TEB") == {(a, b) for a in range(3) for b in range(3)}
    assert E.field_pairs(pairs="EB,TT") == {(1, 2), (2, 1), (0, 0)}
    with pytest.raises(ValueError):
        E.field_pairs(pairs="TX")
    with pytest.raises(ValueError):
        E.quadratic(10, np.zeros((11, 3, 3)), np.zeros((11, 3, 3)), "src", "TEB")
    exp = Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=1000, lmax_P=1000)
    rec = Reconstruction(exp, "T", field="tau", spec=cmb, Lmax=800)
    assert rec.field == "tau" and rec.est.field == "tau"
    R, N0 = rec.response(), rec.N0()
    assert np.all(R[2:] > 0) and np.all(N0[2:] > 0)      # the tau estimator is oriented along tau
    amp = Reconstruction(exp, "T", field="amp", spec=cmb, Lmax=800)
    assert np.allclose(amp.response("tau")[2:], -amp.response()[2:], rtol=1e-12)   # tau = -amplitude
    assert np.allclose(N0[2:], 1 / np.abs(R[2:]), rtol=1e-10)   # lensed-spectra weights are optimal
    assert np.all(rec.primary_lensing()[2:] >= 0)
    n2 = rec.N2([100, 400], dl=30.0)                                # N2 (pair) for any field: finite, small for T at 6 muK
    assert np.all(np.isfinite(n2)) and np.all(np.abs(n2) < 0.01 * N0[[100, 400]])
    lens = Reconstruction(exp, field="lens", pairs="EB", spec=cmb, Lmax=800)
    assert lens.lmax == 1000 and not np.any(lens.est.F[:, 0, 1])          # separately filtered
    x = Reconstruction(exp, "T", field="src", spec=cmb, Lmax=800).cross(Reconstruction(exp, "T", spec=cmb, Lmax=800))
    assert np.all(np.isfinite(x.N0()[2:]))
    # src MLE normalization: N0u = R and symmetric unnormalized cross-responses with lensing
    src = Reconstruction(exp, "T", field="src", spec=cmb, Lmax=800)
    lensT = Reconstruction(exp, "T", spec=cmb, Lmax=800)
    assert np.allclose(src.N0()[2:], 1 / np.abs(src.response()[2:]), rtol=1e-10)
    assert np.allclose(src.response("lens")[2:], lensT.response("src")[2:], rtol=1e-10)
    # rot requires polarization
    with pytest.raises(ValueError):
        Reconstruction(exp, "T", field="rot", spec=cmb, Lmax=800)
    # L=0 exact N1 for spin-0 fields in LensingBiases (Lmax=0, Lmax<=Lswitch, Lmax>Lswitch)
    exp_s = Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=120, lmax_P=120)
    for Lmax_t in (0, 10, 50):
        rt = Reconstruction(exp_s, field="rot", pairs="EB", spec=cmb, Lmax=Lmax_t)
        exact0 = (rt.full.N1u_lowL(rt.clpp, 0, Lmin=0)[0] / abs(rt.response()[0]) ** 2).real
        got0 = rt.N1()[0]
        assert abs(got0 / exact0 - 1) < 1e-10, (Lmax_t, got0, exact0)


def test_bb_pair_warning(cmb):
    """N1 of an amplitude estimator with BB pairs warns when the B modes are mostly lensing: the second-order pair
    bias (rec.N2) is then comparable to N1 (negligible for lensing estimators, also hardened against amp)."""
    low = Experiment(delta_T=1.0, fwhm=1.4, lmin=30, lmax_T=120, lmax_P=120)
    high = Experiment(delta_T=20.0, fwhm=1.4, lmin=30, lmax_T=120, lmax_P=120)
    kw = dict(spec=cmb, Lmax=20)
    amp = Reconstruction(low, "EB", field="amp", **kw)
    assert amp._bb_lens > 0.8 and Reconstruction(low, "TEB", field="tau", **kw)._bb_lens == amp._bb_lens
    for r in (amp, amp.hardened("rot"), amp.cross(amp)):
        with pytest.warns(UserWarning, match="BB pairs of a modulation field"):
            r.N1()
    quiet = [Reconstruction(high, "EB", field="amp", **kw), Reconstruction(low, pairs="EE,EB", field="amp", **kw),
             Reconstruction(low, "EB", field="rot", **kw), Reconstruction(low, "EB", **kw),
             Reconstruction(low, "T", field="amp", **kw), Reconstruction(low, "TEB", **kw).hardened("src"),
             Reconstruction(low, "EB", **kw).hardened("amp")]
    assert quiet[0]._bb_lens < 0.1 and all(r._bb_lens == 0 for r in quiet[1:])
    # the term is the second-order pair bias N2, which works for any field: much larger than N1 for the BB pair
    bb, eeeb = (Reconstruction(low, pairs=p, field="amp", **kw) for p in ("BB", "EE,EB"))
    for r, big in ((bb, True), (eeeb, False)):
        n2, n1, n0 = r.N2([10, 20], dl=30.0), r.N1()[[10, 20]], r.N0()[[10, 20]]
        assert np.all(n2 > 0.01 * n0) and np.all(n2 > 10 * np.abs(n1)) if big else np.all(np.abs(n2) < 1e-3 * n0)
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*BB pairs.*")
        quiet[0].N1()
        quiet[1].N1()
        quiet[-1].N1()
        amp.cross(quiet[3]).N1()


def test_n2_default_spectra_and_L0_for_non_lensing_fields():
    """N2 and N2_M work with the default spectra for every field (as the BB-pair warning asks), and N2_M is non-zero
    at L = 0 for an amplitude estimator, continuous with L = 1, like N2."""
    import warnings
    exp = Experiment(1.0, 3.0, lmin=30, lmax_T=300, lmax_P=300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = Reconstruction(exp, "EB", field="amp")
        n2, n2m = r.N2([0, 1], dl=30.0), r.N2_M([0, 1])
    assert np.all(n2 > 0) and np.all(n2m > 0)
    assert abs(n2m[0] / n2m[1] - 1) < 0.05 and abs(n2[0] / n2[1] - 1) < 0.05


def test_profile(cmb):
    """Sources with a profile: u_l = 1 is "src"; flat against full sky; hardening against point sources and a profile at
    once nulls both responses."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=600, lmax_P=600)
    l = np.arange(601.0)
    one, prof = hiphi.Profile(np.ones(601)), hiphi.Profile(1 / (1 + (l / 300) ** 2), "clusters")
    assert prof == hiphi.Profile(np.array(prof.u)) and prof != one and "clusters" in repr(prof)
    kw = dict(spec=cmb, Lmax=1000)
    src, p1 = (hiphi.Reconstruction(exp, "T", field=f, **kw) for f in ("src", one))
    assert np.allclose(src.N0(), p1.N0(), rtol=1e-13) and np.allclose(src.response(), p1.response(), rtol=1e-13)
    p, r = hiphi.Reconstruction(exp, "T", field=prof, **kw), hiphi.Reconstruction(exp, "T", **kw)
    assert np.allclose(p.N0()[2:990], 1 / p.response()[2:990], rtol=1e-10)      # optimal weights: N0 = 1 / R
    # the cross-response is symmetric for optimal weights: here with the lens response at the same (lensed) weights
    Ls = [60, 400, 900]
    assert np.allclose(p.flat.response(Ls), p.response()[Ls], rtol=2e-3)
    assert np.allclose(r.flat.response(Ls, field=prof), r.response(field=prof)[Ls], rtol=2e-3)
    h = r.hardened(("src", prof))
    for f in ("src", prof):
        assert np.abs(h.response(field=f)[2:900] / r.response(field=f)[2:900]).max() < 1e-7
    assert np.all(h.N0()[2:900] > r.N0()[2:900])
    assert np.allclose(r.hardened(prof).N0(), r.hardened(hiphi.Profile(3 * prof.u)).N0(), rtol=1e-9)
    with pytest.raises(ValueError, match="own field"):
        p.hardened(hiphi.Profile(prof.u))
    with pytest.raises(ValueError, match="ends at"):
        r.hardened(hiphi.Profile(np.ones(100)))
    with pytest.raises(ValueError, match="or a Profile"):
        hiphi.Reconstruction(exp, "T", field="sources", **kw)
