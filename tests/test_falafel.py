"""Map-level unnormalized estimators (maps.qe_alm) against falafel (github.com/simonsobs/falafel), when it and
pixell are installed (not a requirement): the lensing gradient and curl estimators TT, TE, EE, EB, TB, mvpol and mv,
falafel's mask (amplitude) and source estimators and its EB rotation estimator, on random inverse-filtered
multipoles.  falafel's lensing weights omit C^BB, as done here; all agree to round-off with no rescaling."""
import numpy as np
import pytest

from qebias import estimators as es
from qebias import maps

pytest.importorskip("pixell")
qe = pytest.importorskip("falafel.qe")


@pytest.mark.slow
def test_vs_falafel(lmax=96, tol=1e-9):
    from pixell import enmap
    Lmax = 2 * lmax
    rng = np.random.default_rng(1)
    l = np.arange(lmax + 1.0)
    TT, EE = 1e3 / (l + 10) ** 1.5, 30 / (l + 20) ** 1.2
    TE = 0.5 * np.sqrt(TT * EE) * np.cos(l / 15)
    Cw = es.teb_matrix(lmax, TT=TT, EE=EE, TE=TE)
    F = np.broadcast_to(np.eye(3), (lmax + 1, 3, 3)).copy()
    lp, mp = maps.packed_index(lmax)
    LO, MO = maps.packed_index(Lmax)
    idx = {lm: i for i, lm in enumerate(zip(LO, MO))}
    put = np.array([idx[lm] for lm in zip(lp, mp)])

    def ralm():
        a = (rng.normal(size=lp.size) + 1j * rng.normal(size=lp.size)) / (l[lp] + 30)
        a[mp == 0] = a[mp == 0].real
        a[lp < 2] = 0
        return a

    alms = [ralm() for _ in range(3)]
    padded = []
    for a in alms:      # falafel: inputs and transforms at lmax = Lmax
        p = np.zeros(LO.size, complex)
        p[put] = a
        padded.append(p)
    pT, pE, pB = padded
    resp = {k: np.pad(c, (0, Lmax - lmax)) for k, c in (("TT", TT), ("EE", EE), ("TE", TE), ("BB", 0 * TT))}
    shape, wcs = enmap.fullsky_geometry(res=np.pi / (2 * Lmax + 32), variant="fejer1")
    px = qe.pixelization(shape=shape, wcs=wcs, dtype=np.float64)
    m2a = px.map2alm
    px.map2alm = lambda m, lm: m2a(enmap.enmap(np.ascontiguousarray(m.real), wcs) if np.iscomplexobj(m) else m, lm)

    def check(fal, est, ours=None):
        ours = (maps.qe_alm(est, *alms, Lmax=Lmax) if ours is None else ours)[LO, Lmax + MO]
        assert np.abs(fal - ours).max() < tol * np.abs(ours).max()

    ests = {"TT": dict(pairs="TT"), "TE": dict(pairs="TE"), "EE": dict(pairs="EE"), "EB": dict(pairs="EB"),
            "TB": dict(pairs="TB"), "mvpol": dict(fields="EB"), "mv": dict(fields="TEB")}
    fal = qe.qe_all(px, resp, Lmax, fTalm=pT, fEalm=pE, fBalm=pB, estimators=list(ests))
    for name, kw in ests.items():
        g, c = es.lensing(lmax, Cw, F, Lmax=Lmax, **kw), es.lensing(lmax, Cw, F, Lmax=Lmax, curl=True, **kw)
        og, oc = maps.qe_alm([g, c], *alms, Lmax=Lmax)        # gradient and curl from shared transforms
        check(fal[name][0], g, og)
        check(fal[name][1], c, oc)
    check(fal["TT"][0], es.lensing(lmax, Cw, F, Lmax=Lmax, pairs="TT"))
    check(qe.qe_mask(px, resp, Lmax, pT), es.quadratic(lmax, Cw, F, "amp", "T", Lmax=Lmax))
    check(qe.qe_source(px, Lmax, pT), es.quadratic(lmax, Cw, F, "src", "T", Lmax=Lmax))
    check(qe.qe_rot(px, resp, Lmax, pE, pB), es.quadratic(lmax, Cw, F, "rot", pairs="EB", Lmax=Lmax))
    # shear: the unfiltered temperature times the spin-2 derivatives of the other leg, in falafel without the factor of L
    f = 1 / (TT + 0.1)
    f[:2] = 0
    s = es.squeezed(lmax, Cw, f[:, None, None] * np.eye(3), Lmax=Lmax)
    fT = np.pad(l * np.gradient(TT) * f ** 2 / np.maximum(l * (l + 1), 1), (0, Lmax - lmax))
    a2m = px.alm2map                 # (qe_shear passes two alms for one map, which pixell refuses)
    px.alm2map = lambda a, spin, ncomp, mlmax: a2m(a[:ncomp], spin, ncomp, mlmax)
    fal = qe.qe_shear(px, Lmax, Talm=pT, fTalm=pT * fT[LO])
    b = np.sqrt(np.maximum((LO - 1.0) * LO * (LO + 1) * (LO + 2), 0)) / 8
    check(fal * b, s)
