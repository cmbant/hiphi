"""
Response of lensing and curl estimators from full-sky lensed simulations, against Reconstruction.response() (the true
response, with the lensed gradient and perpendicular spectra), including the dipole L = 1 (method note, test
"Polarization and response simulations").

Lensing: each simulation is an unlensed sky u lensed by a Gaussian phi, plus noise.  The response estimate is the
cross-spectrum of xbar[lensed] - xbar[unlensed] (same u and noise, which removes most of the Gaussian scatter) with
phi, over the power of phi.  The lenses at L <= 10 are made larger to measure the response there: a dipole of
--dipole arcmin rms deflection (the model has none) and --boost times the power at L = 2..10; these are coherent over
the sky and do not change the response of the smaller scales.

Curl: the curl response is wanted in the presence of the standard lensing, so a curl potential with --curl-scale
times the amplitude of phi (same low-L changes) is added to a natural phi, and the reference sky is lensed by phi
alone.  (A curl field alone with the power of phi changes the non-perturbative response by about 1%.)

  python tests/mc_response_check.py --kind lens --nsim 40      # lmax 1000, 1 muK-arcmin: about 7 s a simulation
  python tests/mc_response_check.py --kind curl --nsim 40
"""
import argparse
import time
import warnings

import numpy as np

import qebias as qb
from qebias import maps
from qebias.iterative import MAPLensing

BANDS = [1, 2, 3, 4, 6, 10, 20, 30, 60, 100, 200, 400, 600, 800]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--kind", choices=("lens", "curl"), default="lens")
    p.add_argument("--ests", default="T,EB,TEB")
    p.add_argument("--lmin", type=int, default=30)
    p.add_argument("--lmax", type=int, default=1000)
    p.add_argument("--dT", type=float, default=1.0, help="temperature noise, muK-arcmin")
    p.add_argument("--fwhm", type=float, default=1.4, help="beam, arcmin")
    p.add_argument("--nsim", type=int, default=40)
    p.add_argument("--dipole", type=float, default=10.0, help="rms deflection of the dipole lens, arcmin")
    p.add_argument("--boost", type=float, default=25.0, help="factor on the lens power at L = 2..10")
    p.add_argument("--curl-scale", type=float, default=0.3, help="amplitude of the curl potential relative to phi")
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--nthreads", type=int, default=None)
    a = p.parse_args()
    if a.nthreads:
        qb.set_nthreads(a.nthreads)
    lmax, lu, Lphi, curl = a.lmax, a.lmax + 1000, 2 * a.lmax, a.kind == "curl"
    spec = qb.spectra.camb_spectra(max(6000, lmax + 2500))
    exp = qb.Experiment(delta_T=a.dT, fwhm=a.fwhm, lmin=a.lmin, lmax_T=lmax, lmax_P=lmax)
    recs = {f: qb.Reconstruction(exp, f, curl=curl, spec=spec, Lmax=lmax) for f in a.ests.split(",")}
    mp = MAPLensing(exp, "TEB", sky="full", spec=spec, Lmax=Lphi, lmax_unl=lu)
    op, grid = mp.op, maps.GLGrid(3 * lmax, lmax, thin=True)
    pp = np.zeros(Lphi + 1)
    pp[2:] = np.asarray(spec["pp"], float)[2:Lphi + 1]
    Cnat = np.zeros((Lphi + 1, 3, 3))
    Cnat[:, 0, 0] = pp                                         # the model's lensing power
    Cbig = Cnat.copy()
    Cbig[2:11, 0, 0] *= a.boost
    Cbig[1, 0, 0] = np.radians(a.dipole / 60) ** 2 * 4 * np.pi / 6    # rms deflection^2 = 3 L (L + 1) C_1 / 4 pi
    l, m = maps.packed_index(Lphi)
    keep = l <= lmax
    lk, mk = l[keep], m[keep]
    w = np.where(mk == 0, 1.0, 2.0)
    cut = maps.packed_index(lu)[0] <= lmax
    num, den, t0 = {f: [] for f in recs}, [], time.time()
    for i in range(a.nsim):
        rng = np.random.default_rng(a.seed + i + (500 if curl else 0))
        plm = maps.gaussian_alm(Cbig, rng=rng)[0]
        u = maps.gaussian_alm(mp.C, rng=rng)
        if curl:
            plm = a.curl_scale * plm
            phi0 = maps.gaussian_alm(Cnat, rng=rng)[0]
            X = op.forward(op.deflection(phi0, plm), *u)
            U = op.forward(op.deflection(phi0), *u)
        else:
            X = op.forward(op.deflection(plm), *u)
            U = tuple(x[cut] for x in u)
        nz = mp.noise.simulate_noise(rng)
        X = tuple(mp.noise.signal_to_data(np.stack(X)) + nz)
        U = tuple(mp.noise.signal_to_data(np.stack(U)) + nz)
        x = plm[keep]
        den.append(np.bincount(lk, w * np.abs(x) ** 2, lmax + 1))
        for f, r in recs.items():
            d = maps.qe_alm(r, *X, Lmax=lmax, grid=grid) - maps.qe_alm(r, *U, Lmax=lmax, grid=grid)
            num[f].append(np.bincount(lk, w * np.real(d[lk, lmax + mk] * np.conj(x)), lmax + 1))
        print(f"simulation {i + 1}: {time.time() - t0:.0f} s", flush=True)
    den = np.array(den)
    edges = [e for e in BANDS if e <= lmax] + [lmax + 1]
    np.set_printoptions(linewidth=200, precision=3, suppress=True)
    print("bands", edges)
    for f, r in recs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            R = np.real(r.response())
        n, rat, err = np.array(num[f]), [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            # every L of a band estimates the same ratio to R_L: weight by R_L; jackknife error over simulations
            A, B = (n[:, lo:hi] * R[lo:hi]).sum(1), (den[:, lo:hi] * R[lo:hi] ** 2).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                jk = (A.sum() - A) / (B.sum() - B)
                rat.append(A.sum() / B.sum())
            err.append(np.sqrt((len(jk) - 1) * np.mean((jk - jk.mean()) ** 2)))
        rat, err = np.array(rat), np.array(err)
        print(f"{f} {a.kind} response, simulations / analytic - 1 [%]:", 100 * (rat - 1))
        print("    error [%]:", 100 * err)
        print("    pull:     ", (rat - 1) / err)


if __name__ == "__main__":
    main()
