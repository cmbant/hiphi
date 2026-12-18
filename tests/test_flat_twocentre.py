"""Flat-sky N1 at all L (FlatSkyBiases.N1u, the two-centre method in the plane with spline-joined low-L nodes)
against the per-multipole flat-sky calculation (N1u_points): lensing auto and cross, with Cperp, curl, a spin-0
field (L = 0), and the matrix."""
import numpy as np
import pytest

from qebias import FlatSkyBiases, inverse_filter, spectra
from qebias.estimators import quadratic

LMAX = 500
LS = [0, 1, 2, 3, 5, 9, 16, 30, 31, 60, 150, 400, 700, 950]


def _setup(cmb, field, fields, perp):
    NT = spectra.white_noise(6.0, 1.4, LMAX)
    Ctot, Cg, Cp = spectra.matrices(cmb, LMAX, NT, 2 * NT, perp=True)
    Cl = spectra.matrices(cmb, LMAX, NT, 2 * NT, response="len")[1]
    Cp = Cp if perp else None
    ests = []
    for f in fields:
        F = inverse_filter(Ctot, 30, LMAX, LMAX, joint=(f == "TEB"))
        lens = field in ("lens", "curl")
        ests.append(quadratic(LMAX, Cg if lens else Cl, F, field=field, fields=f, Cperp=Cp if lens else None))
    return Ctot, Cg, Cp, ests


@pytest.mark.parametrize("field, fields, perp", [("lens", ("T",), False), ("lens", ("EB",), True),
                                                 ("curl", ("TEB",), True), ("tau", ("T",), False),
                                                 ("lens", ("T", "EB"), True)])
def test_flat_all_L(cmb, field, fields, perp):
    Ctot, Cg, Cp, ests = _setup(cmb, field, fields, perp)
    x, y = ests[0], ests[-1]
    fb = FlatSkyBiases(x, y, Ctot, Cg, Cperp=Cp, Lmax=950)
    clpp = np.asarray(cmb["pp"])[:2 * LMAX + 1]
    n1, mat = fb.N1u(clpp, matrix=True)
    assert n1.shape == (951,) and mat.shape == (951, 2 * LMAX + 1)
    assert np.abs(mat @ clpp - n1).max() <= 1e-12 * np.abs(n1).max()
    # the scalar pass is the same linear operator as the matrix
    assert np.abs(fb.N1u(clpp) - n1).max() <= 1e-10 * np.abs(n1).max()
    ref = fb.N1u_points(LS, clpp)
    big = np.abs(ref) > 1e-8 * np.abs(ref).max()
    assert np.all(np.abs(n1[LS])[~big] <= 1e-6 * np.abs(ref).max())          # e.g. L = 0 for lensing
    err = np.abs(n1[LS][big] / ref[big] - 1)
    Lb = np.array(LS)[big]
    # per-multipole nodes (1, 3) exact; the two-centre values (L >= 30) and the spline between to ~1e-3 with the
    # default angles, which are set for lmax >~ 2000 (1e-4 there)
    assert np.all(err[np.isin(Lb, [1, 3])] < 1e-9), dict(zip(Lb, err))
    # (near the band edge L ~ 2 lmax, where N1 oscillates and is small, compare with its largest value)
    assert np.all(np.abs(n1[LS] - ref) < 2e-3 * np.abs(ref) + 1e-4 * np.abs(ref).max()), dict(zip(Lb, err))


def test_flat_matrix_columns(cmb):
    """Matrix rows dN1_L / dC^phiphi_L' against the per-multipole calculation at every L', also in narrow bands of
    L', and N1 with C^phiphi cut deliberately below 2 lmax and with shift = 0."""
    Ctot, Cg, Cp, ests = _setup(cmb, "lens", ("T",), False)
    clpp = np.asarray(cmb["pp"])[:2 * LMAX + 1]
    fb = FlatSkyBiases(ests[0], ests[0], Ctot, Cg, Lmax=950)
    _, mat = fb.N1u(clpp, matrix=True)
    Ls = [100, 400]
    _, ref = fb.N1u_points(Ls, clpp, matrix=True)
    for i, L in enumerate(Ls):
        r, t = ref[i].real, mat[L].real
        assert np.abs(t - r).max() < 1e-2 * np.abs(r).max()
        for a, b in ((150, 161), (300, 331), (600, 651)):
            band = slice(a, b)
            assert abs(t[band] @ clpp[band] / (r[band] @ clpp[band]) - 1) < 1e-2
    for j in (90, 121, 300):                                # single-L' impulses: scalar = matrix column
        e = np.zeros_like(clpp)
        e[j] = 1
        col = fb.N1u(e, Lswitch=0)[Ls]
        assert np.allclose(col, mat[Ls, j], rtol=1e-9, atol=1e-12 * np.abs(mat).max())
    for Lp in (200, 400):
        n1 = fb.N1u(clpp, Lpmax=Lp, Lswitch=0)
        pts = fb.N1u_points(Ls, clpp, Lpmax=Lp)
        assert np.all(np.abs(n1[Ls] / pts - 1) < 2e-3), (Lp, n1[Ls] / pts - 1)
    f0 = FlatSkyBiases(ests[0], ests[0], Ctot, Cg, Lmax=950, shift=0.0)
    assert np.all(np.abs(f0.N1u(clpp, Lswitch=0)[Ls] / f0.N1u_points(Ls, clpp) - 1) < 2e-3)


def test_flat_twocentre_guards(cmb):
    """Parameter validation, no spurious small-lmax warning when Lmax < Lswitch, and kernel cache reuse across
    nthreads changes."""
    import warnings
    from qebias import config
    Ctot, Cg, _, ests = _setup(cmb, "lens", ("T",), False)
    clpp = np.asarray(cmb["pp"])[:2 * LMAX + 1]
    fb = FlatSkyBiases(ests[0], ests[0], Ctot, Cg, Lmax=50)
    with pytest.raises(ValueError, match="Lsplit"):
        fb.N1u(clpp, Lsplit=-10, Lswitch=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fb.N1u(clpp, Lmax=20)
    assert not any("truncation angles" in str(x.message) for x in w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fb.N1u(clpp, Lmax=50)
        k0 = fb._kernels
        old_nt = config.NTHREADS
        try:
            config.set_nthreads(max(1, old_nt - 1) if old_nt > 1 else 2)
            fb.N1u(clpp, Lmax=50)
            assert fb._kernels is k0
        finally:
            config.set_nthreads(old_nt)
