"""Full-sky normalizations of Hu-Okamoto estimators against tempura (github.com/simonsobs/tempura, pip install
pytempura), when it is installed (not a requirement): lensing and curl (TT, TE, EE, EB, TB), amplitude modulation,
rotation (EB, TB) and point sources, and the normalized cross-responses lensing x sources x amplitude.  tempura's A_L
is N0 for the optimal pairs and 1/R for TE (whose separable weights are not optimal), and it omits C^BB from the
weights by default, as done here."""
import numpy as np
import pytest

from qebias import FullSkyBiases
from qebias import estimators as E
from qebias import spectra

tg = pytest.importorskip("pytempura.norm_general")


@pytest.mark.slow
def test_vs_tempura(cmb, lmax=1000, lmin=2, tol=2e-4):
    NT = spectra.white_noise(6.0, 1.4, lmax)
    Ct, _ = spectra.matrices(cmb, lmax, NT, 2 * NT)
    Cl = spectra.matrices(cmb, lmax, response="len")[1]
    Cl[:, 2, 2] = 0.0
    F = E.inverse_filter(Ct, lmin, lmax, lmax, joint=False)
    tt, ee, te = (Cl[:, i, j].copy() for i, j in ((0, 0), (1, 1), (0, 1)))
    OT, OE, OB = (Ct[:, i, i].copy() for i in range(3))
    for a in (OT, OE, OB):
        a[:lmin] = 1e30
    L = np.arange(lmax + 1)
    sel = (L >= 6) & (L < lmax)     # tempura's ends (L <= 5, L = lmax) agree to ~1e-4 only

    def tempura(field, pair):
        est = "lens" if field == "curl" else field
        args = {"TT": (tt, tt, OT), "TE": (te, te, OT, OE), "TB": (te, te, OT, OB), "EE": (ee, ee, OE),
                "EB": (ee, ee, OE, OB)}[pair]
        Al = np.asarray(getattr(tg, "q" + pair.lower())(est, lmax, lmin, lmax, *args))
        return Al[1] if field == "curl" else Al[0]

    for field, pairs in (("lens", "TT TE EE EB TB"), ("curl", "TT TE EE EB TB"), ("amp", "TT TE EE EB TB"),
                         ("rot", "EB TB"), ("src", "TT")):
        for pair in pairs.split():
            est = E.quadratic(lmax, Cl, F, field, pairs=pair, Lmax=lmax)
            fb = FullSkyBiases(est, est, Ct, Cl, lmax, Clen=Cl)
            R = fb.response()
            ours = (1 / R).real if pair == "TE" else (fb.N0u() / np.abs(R) ** 2).real
            At = tempura(field, pair)
            assert np.abs(At[sel] / ours[sel] - 1).max() < tol, (field, pair)
    for combo, f1, f2 in (("lenssrc", "lens", "src"), ("lensamp", "lens", "amp"), ("ampsrc", "amp", "src")):
        Rt = np.asarray(tg.xtt(combo, lmax, lmin, lmax, tt, OT))
        for a, b in ((f1, f2), (f2, f1)):
            e = E.quadratic(lmax, Cl, F, a, "T", Lmax=lmax)
            fb = FullSkyBiases(e, e, Ct, Cl, lmax, Clen=Cl)
            ours = (fb.response(field=b) / fb.response()).real
            assert np.abs(tempura(a, "TT")[sel] * Rt[sel] / ours[sel] - 1).max() < tol, combo
    # estimators of different maps: four filters and four covariances
    ns = pytest.importorskip("pytempura.noise_spec")
    f = [1 / (OT * (1 + 0.3 * k * np.arange(lmax + 1) / lmax)) for k in range(4)]
    cv = np.array([[OT * (1 + 0.2 * i - 0.1 * j) for j in range(2)] for i in range(2)])
    teb = lambda a: E.teb_matrix(lmax, a)  # noqa: E731
    x, y = (E.quadratic(lmax, Cl, np.array([teb(f[2 * k]), teb(f[2 * k + 1])]), "lens", "T", Lmax=lmax) for k in (0, 1))
    N = FullSkyBiases(x, y, np.array([[teb(cv[i, j]) for j in range(2)] for i in range(2)]), Cl, lmax).N0u().real
    Nt = np.asarray(ns.qtt_asym("lens", lmax, lmin, lmax, f[0], tt * f[1], f[2], tt * f[3], cv[0, 0], cv[1, 1], cv[0, 1],
                                cv[1, 0]))[0]
    assert np.abs(Nt[sel] / N[sel] - 1).max() < tol
    # sources with a profile: tempura's response is u_l1 u_l2 / u_L, i.e. its source field is ours times u_L
    norm = pytest.importorskip("pytempura.norm")
    l = np.arange(lmax + 1.0)
    u = 1 / (1 + (l / 700) ** 2)
    prof = E.Profile(u)
    ucl, tcl = {"TT": tt, "EE": ee, "TE": te, "BB": 0 * tt}, {"TT": OT, "EE": OE, "BB": OB, "TE": Ct[:, 0, 1]}
    e = E.quadratic(lmax, Cl, F, prof, "T", Lmax=lmax)
    fb = FullSkyBiases(e, e, Ct, Cl, lmax, Clen=Cl)
    At = np.asarray(norm.get_norms(["src"], ucl, ucl, tcl, lmin, lmax, k_ellmax=lmax, profile=u)["src"])
    assert np.abs(At[sel] / (u ** 2 / fb.response().real)[sel] - 1).max() < tol
    Rt = np.asarray(norm.get_cross("SRC", "TT", ucl, tcl, lmin, lmax, k_ellmax=lmax, profile=u))
    assert np.abs(Rt[sel] * u[sel] / fb.response(field="lens").real[sel] - 1).max() < tol
