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
    assert np.abs(fb.N1u(clpp) - n1).max() <= 1e-12 * np.abs(n1).max()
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
