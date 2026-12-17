"""Flat-sky response and N1 against lensitbiases (github.com/carronj/lensitbiases), when it is importable (set
LENSITBIASES to its checkout).  Both with |l| = l (shift 0) and lensed-gradient weights; temperature and GMV."""
import os
import sys

import numpy as np
import pytest

from conftest import setup
from qebias import FlatSkyBiases

path = os.environ.get("LENSITBIASES", "/home/user/scratch/lib/lensitbiases")
sys.path.insert(0, path)
lensit = pytest.importorskip("lensitbiases")


@pytest.mark.slow
@pytest.mark.parametrize("fields,key", [("T", "ptt"), ("TEB", "p")])
def test_vs_lensitbiases(cmb, fields, key, lmax=1000, box=10):
    from lensitbiases import n0_fft, n1_fft
    Ctot, Cg, clpp, est = setup(cmb, lmax, lmin=30, delta=6.0, fwhm=1.4)
    e = est(fields)
    l = np.arange(lmax + 1)
    ok = (l >= 30)
    F = e.F
    fal = dict(tt=F[:, 0, 0].copy(), ee=F[:, 1, 1].copy() if fields == "TEB" else 0 * l,
               bb=F[:, 2, 2].copy() if fields == "TEB" else 0 * l)
    if fields == "TEB":
        fal["te"] = F[:, 0, 1].copy()
    z = np.zeros(lmax + 1)
    cg = dict(tt=Cg[:, 0, 0].copy(), ee=Cg[:, 1, 1].copy(), bb=Cg[:, 2, 2].copy(),
              te=Cg[:, 0, 1].copy() if fields == "TEB" else z)
    Ls = np.array([100, 300, 600])
    n0lib = n0_fft.nhl_fft(fal, cg, lminbox=box, lmaxbox=2 * lmax + 100, cls_w2=cg)
    (Rg, _), Lbox = n0lib.get_nhl(key)
    R_ref = np.interp(Ls, Lbox, Rg)
    lib = n1_fft.n1_fft(fal, cg, cg, np.asarray(cmb["pp"], dtype=float), lminbox=box, lmaxbox=2 * lmax + 100)
    n1_ref = np.array([lib.get_n1(key, L, do_n1mat=False) for L in Ls]) / R_ref ** 2
    fb = FlatSkyBiases(e, e, Ctot, Cg, shift=0.0)
    R = fb.response(Ls).real
    n1 = fb.N1u(Ls, clpp).real / R ** 2
    assert np.abs(R / R_ref - 1).max() < 1e-2, R / R_ref - 1      # lensitbiases box discreteness
    assert np.abs(n1 / n1_ref - 1).max() < 1e-2, n1 / n1_ref - 1
    del ok
