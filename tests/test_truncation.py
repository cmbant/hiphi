"""
The truncated N1 of LensingBiases.N1u against the calculation without truncation (every separation, lens position over
the whole sphere), and its matrix against the direct sum; temperature, polarization and the GMV curl estimator,
lmax 160 (about two minutes).  The truncation parameters are scaled to the low lmin = 20 used here (the kernels are
wider than for a realistic filter).
"""
import time

import numpy as np
import pytest

from conftest import setup
from qebias import LensingBiases


@pytest.mark.slow
def test_truncation(cmb):
    main(cmb)


def main(cmb, lmin=20, lmax=160):
    Ctot, Cg, clpp, _ = setup(cmb, lmax)
    rad = np.radians
    kw = dict(Lswitch=30, beta_hi=rad(40.0), beta_wide=rad(120.0), Lsplit=60, rk_hi=rad(30.0), rk_wide=rad(60.0))
    Ls = np.array([2, 3, 5, 10, 20, 29, 30, 50, 100, 160])
    worst = 0.0
    for fields, curl in (("T", False), ("EB", False), ("TEB", True)):
        _, _, _, mk = setup(cmb, lmax, lmin=lmin)
        est = mk(fields, curl, Lmax=lmax)
        lb = LensingBiases(est, est, Ctot, Cg, Lmax=lmax)
        t = time.time()
        exact = lb.full.N1u(clpp, beta_max=np.pi, taper=0, Lsplit=None).real
        t1 = time.time()
        n1, mat = lb.N1u(clpp, matrix=True, **kw)
        t2 = time.time()
        direct = lb.N1u(clpp, **kw)
        # relative to N1, or to 1e-4 N0 where N1 changes sign
        scale = np.maximum(np.abs(exact[2:]), 1e-4 * np.abs(lb.N0u().real[2:]))
        err = np.abs(n1[2:] - exact[2:]) / scale
        dm = np.abs(direct[2:] / n1[2:] - 1).max()
        print(f"{fields}{' curl' if curl else ''}: exact {t1 - t:.0f}s, truncated with matrix {t2 - t1:.0f}s; "
              f"mismatch at the switch {lb.info['mismatch']:+.1e}; matrix @ C vs direct {dm:.1e}")
        print("   truncated / exact - 1:", " ".join(f"{L}:{n1[L] / exact[L] - 1:+.1e}" for L in Ls))
        print(f"   worst {err.max():.1e} at L = {2 + int(err.argmax())}")
        worst = max(worst, err.max())
        assert dm < 1e-10, dm
        assert err.max() < 3e-3, err
    print("worst relative difference:", worst)


if __name__ == "__main__":
    from qebias import spectra
    main(spectra.camb_spectra(3000))
