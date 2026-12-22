"""Flat-sky response and N1 against lensitbiases (github.com/NextGenCMB/lensitbiases).  Optional and off by default:
runs only when LENSITBIASES is set to a lensitbiases checkout (lensitbiases is not a requirement of qebias).  Both with |l| = l (shift 0) and lensed-gradient weights; temperature and GMV."""
import os
import sys

import numpy as np
import pytest

from conftest import setup
from qebias import FlatSkyBiases

if not os.environ.get("LENSITBIASES"):
    pytest.skip("optional lensitbiases comparison: set LENSITBIASES to its checkout", allow_module_level=True)
sys.path.insert(0, os.environ["LENSITBIASES"])
lensit = pytest.importorskip("lensitbiases")


@pytest.mark.slow
@pytest.mark.parametrize("fields,key", [("T", "ptt"), ("EB", "p_p"), ("TEB", "p")])
def test_vs_lensitbiases(cmb, fields, key, lmax=1000, box=10):
    from lensitbiases import n0_fft, n1_fft
    Ctot, Cg, clpp, est = setup(cmb, lmax, lmin=30, delta=6.0, fwhm=1.4)
    e = est(fields)
    l = np.arange(lmax + 1)
    F = e.F
    fal = dict(tt=F[:, 0, 0].copy() if "T" in fields else 0.0 * l,
               ee=F[:, 1, 1].copy() if "E" in fields else 0.0 * l,
               bb=F[:, 2, 2].copy() if "E" in fields else 0.0 * l)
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
    res_ref = [lib.get_n1(key, int(L), do_n1mat=True) for L in Ls]
    n1_ref = np.array([r[0] for r in res_ref]) / R_ref ** 2
    mat_ref = np.array([r[1] for r in res_ref])
    fb = FlatSkyBiases(e, e, Ctot, Cg, shift=0.0)
    R = fb.response(Ls).real
    N0 = fb.N0u(Ls).real / R ** 2
    n1u, mat = fb.N1u_points(Ls, clpp, matrix=True)
    n1 = n1u.real / R ** 2
    assert np.abs(R / R_ref - 1).max() < 1e-2, R / R_ref - 1      # lensitbiases box discreteness
    assert np.abs(N0 / (1.0 / R_ref) - 1).max() < 1e-2
    assert np.abs(n1 / n1_ref - 1).max() < 1e-2, n1 / n1_ref - 1
    # Check sensitivity matrix shape via an L'-weighted contraction
    nl = min(mat.shape[1], mat_ref.shape[1])
    w_alt = clpp[:nl] * (np.arange(nl) / 300.0)
    assert np.abs(((mat[:, :nl].real @ w_alt) / R ** 2) / ((mat_ref[:, :nl] @ w_alt) / R_ref ** 2) - 1).max() < 1e-2
