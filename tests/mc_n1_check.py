"""
Monte Carlo N1 of lensing and curl estimators against the analytic N1, on the full sky or a flat-sky box (method note,
test "Polarization simulations"), with maps.mc_n1 / flatsky.mc_n1_flat and skies from MAPLensing.simulate; also the
lensing N1 of the other estimators and of cross-spectra (test "Simulations of other estimators").

Each set g has two lensing potentials and two unlensed skies with noise: X_ak = lens(u_k, scale * phi_a) + n_k.  The
pairs with the same lenses, (X11, X12), (X21, X22), minus those with different lenses, (X11, X22), (X21, X12), give
one estimate of N1 per set, in which the Gaussian power cancels.  The lenses reach 2 lmax, the modes that source N1,
and the unlensed CMB lmax + 1000 by default: for polarization it must supply the E modes that are lensed to B in the
data band, which the lensed gradient spectra of the prediction include.

With --n2 the report adds the second-order pair bias rec.N2 to the prediction: the Monte Carlo N1 contains all
orders, and its second-order part is that ring (not N2_M, which needs the two legs of an estimator to share the CMB).

With --scale s != 1 the potentials are multiplied by s (same random numbers), which lowers the terms of second order
in C^phiphi by s^2 relative to N1, and the prediction is s^2 times the first-order N1 (unlensed spectra in the
response; the estimator is unchanged).  The difference of two runs with the same seeds isolates the second-order part.

  python tests/mc_n1_check.py run --sets 70                    # full sky, lmax 1000, 1 muK-arcmin: about 25 s a set
  python tests/mc_n1_check.py run --sets 70 --scale 0.25       # first-order test
  python tests/mc_n1_check.py run --sky flat --lmax 2000 --lmax-unl 2500 --n 512 --box 20 --fwhm 1 --sets 40
  python tests/mc_n1_check.py run --lmax 500 --sets 80
      --ests T,TxEB,TEBxEB,TEBxTEBc,rot:EB,amp:T,src:T,amp:EB,amp=EE+EB,amp=BB    # other fields, pairs, crosses
  python tests/mc_n1_check.py run --sky flat --lmax 2000 --lmax-unl 2500 --n 512 --box 20 --fwhm 1 --sets 160
      --ests T,T/src,TEB/src                                                      # hardened estimators
  python tests/mc_n1_check.py report [the same options] [--n2] # table from all saved runs of this configuration

Runs are saved under --out (one npz per run, named by the configuration and the first set); a later run with
--first continues the ensemble with new seeds.
"""
import argparse
import glob
import os
import time
import warnings

import numpy as np

import qebias as qb
from qebias import config, maps
from qebias.flatsky import annular_average, mc_n1_flat
from qebias.hybrid import LensingBiases
from qebias.iterative import MAPLensing

FULL_EDGES = [2, 30, 100, 200, 300, 400, 500, 600, 700, 800, 900]
FLAT_EDGES = [30, 100, 200, 400, 600, 900, 1200, 1600]


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--sky", choices=("full", "flat"), default="full")
    p.add_argument("--ests", default="EB,EBc",
                   help="comma-separated estimators: fields (T, EB, TEB) with a final c for curl; field:fields for "
                        "another field (amp:EB, rot:EB, src:T) or field=pairs joined by + (amp=EE+EB, lens=EB); A/src "
                        "for A hardened against a field (T/src, T/src+amp); AxB for the cross-spectrum of two of "
                        "these (TEBxEB)")
    p.add_argument("--lmin", type=int, default=30)
    p.add_argument("--lmax", type=int, default=1000)
    p.add_argument("--dT", type=float, default=1.0, help="temperature noise, muK-arcmin")
    p.add_argument("--fwhm", type=float, default=1.4, help="beam, arcmin")
    p.add_argument("--lmax-unl", type=int, default=None, help="unlensed CMB band (default lmax + 1000)")
    p.add_argument("--n", type=int, default=512, help="flat sky: modes per side")
    p.add_argument("--box", type=float, default=20.0, help="flat sky: side in degrees")
    p.add_argument("--scale", type=float, default=1.0, help="factor multiplying the lensing potentials")
    p.add_argument("--n2", action="store_true",
                   help="report: add the second-order pair bias rec.N2 (interpolated from a grid of L) to the prediction")
    p.add_argument("--sets", type=int, default=10)
    p.add_argument("--first", type=int, default=0, help="index of the first set (seeds follow from the set index)")
    p.add_argument("--nthreads", type=int, default=None)
    p.add_argument("--out", default=os.path.join(config.cache_dir(), "mc_n1"))
    return p.parse_args()


def estimator(e, exp, spec, Lmax):
    """Reconstruction or CrossReconstruction for one entry of --ests."""
    if "x" in e:
        A, B = (estimator(x, exp, spec, Lmax) for x in e.split("x"))
        return A.cross(B)
    if "/" in e:
        base, against = e.split("/")
        return estimator(base, exp, spec, Lmax).hardened(tuple(against.split("+")))
    if "=" in e:
        field, f = e.split("=")
        return qb.Reconstruction(exp, pairs=f.replace("+", ","), field=field, spec=spec, Lmax=Lmax)
    field, _, f = e.rpartition(":")
    if field:
        return qb.Reconstruction(exp, f, field=field, spec=spec, Lmax=Lmax)
    return qb.Reconstruction(exp, f.rstrip("c"), curl=f.endswith("c"), spec=spec, Lmax=Lmax)


def label(e):
    """File-name form of an estimator of --ests."""
    return e.replace(":", "-").replace("=", "-p-").replace("/", "-h-")


def setup(a):
    lu = a.lmax_unl or a.lmax + 1000
    spec = qb.spectra.camb_spectra(max(6000, a.lmax + 2500))
    exp = qb.Experiment(delta_T=a.dT, fwhm=a.fwhm, lmin=a.lmin, lmax_T=a.lmax, lmax_P=a.lmax)
    recs = {e: estimator(e, exp, spec, a.lmax) for e in a.ests.split(",")}
    tag = f"{a.sky}_l{a.lmin}-{a.lmax}_u{lu}_dT{a.dT:g}_b{a.fwhm:g}_s{a.scale:g}"
    if a.sky == "flat":
        tag += f"_n{a.n}_box{a.box:g}"
        edges = np.array([e for e in FLAT_EDGES if e < a.lmax] + [a.lmax])
    else:
        edges = np.array([e for e in FULL_EDGES if e < a.lmax] + [a.lmax + 1])
    return spec, exp, recs, lu, tag, edges


def n2_interp(r):
    """Pair bias N2 (rec.N2, flat sky) at all L = 0..Lmax, interpolated linearly from a grid of multipoles."""
    Lg = np.unique(np.concatenate([[2, 4, 7, 10, 14, 19, 24, 29], np.arange(30, r.Lmax + 1, max(10, r.Lmax // 50)),
                                   [r.Lmax]]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n2 = np.interp(np.arange(r.Lmax + 1), Lg, np.real(r.N2(Lg)))
    n2[:2] = 0
    return n2


def prediction(r, scale, n2=False):
    """N1 and N0 (kappa normalization, L = 0..Lmax): the standard N1, or for scale != 1 scale^2 times the first-order
    N1, with unlensed spectra in the response and the same estimator and normalization; n2: plus scale^4 times the
    pair bias N2, the second-order part of the Monte Carlo N1 (the skies of a pair share lenses but not the CMB, so
    the mean-squared N2_M does not enter).  For a cross-spectrum N0 is the geometric mean of the two N0, the scale of
    its errors."""
    n1, n0 = _prediction(r, scale)
    return (n1 + scale ** 4 * n2_interp(r) if n2 else n1), n0


def _prediction(r, scale):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # truncation-angle advice for lmax < 1000
        if hasattr(r, "a"):
            if scale != 1:
                raise ValueError("--scale is for auto-spectra")
            return np.real(r.N1()), np.sqrt(np.abs(np.real(r.a.N0()) * np.real(r.b.N0())))
        if scale == 1:
            return np.real(r.N1()), np.real(r.N0())
        Cunl = qb.spectra.matrices(r.spec, r.lmax, response="unl")[1]
        h = LensingBiases(r.est, r.est, r.Ctot, Cunl, r.Lmax, Clen=r.Clen)
        n1 = r._normalize(h.N1u(r.clpp), np.arange(r.Lmax + 1), "kappa")
        return scale ** 2 * np.real(n1), np.real(r.N0())


def bands(a, x, edges):
    """Band powers of a spectrum x_L: sums weighted by 2L + 1 on the full sky, annular means on the box."""
    if a.sky == "flat":
        return annular_average(x, a.n, np.radians(a.box), edges)
    w = 2 * np.arange(len(x)) + 1
    return np.array([np.sum((w * x)[lo:hi]) for lo, hi in zip(edges[:-1], edges[1:])])


def run(a):
    spec, exp, recs, lu, tag, edges = setup(a)
    if a.nthreads:
        qb.set_nthreads(a.nthreads)
    kw = dict(sky="flat", n=a.n, box=np.radians(a.box)) if a.sky == "flat" else dict(sky="full")
    mp = MAPLensing(exp, "TEB", spec=spec, Lmax=2 * a.lmax, lmax_unl=lu, **kw)
    grid = maps.GLGrid(3 * a.lmax, a.lmax, thin=True) if a.sky == "full" else None
    est = {e: [] for e in recs}
    t0 = time.time()
    for g in range(a.first, a.first + a.sets):
        phis = [a.scale * mp.simulate(rng=1000 * g + i)[1] for i in (1, 2)]
        X = [[mp.simulate(rng=1000 * g + 10 + k, phi=p)[0] for k in (0, 1)] for p in phis]
        same = [(X[0][0], X[0][1]), (X[1][0], X[1][1])]
        diff = [(X[0][0], X[1][1]), (X[1][0], X[0][1])]
        for e, r in recs.items():
            if a.sky == "flat":
                est[e].append(mc_n1_flat(r, same, diff, np.radians(a.box), edges, group=2)[1])
            else:
                est[e].append(bands(a, np.real(maps.mc_n1(r, same, diff, grid=grid, group=2)[0]), edges))
        print(f"set {g}: {time.time() - t0:.0f} s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    for e in recs:
        np.savez(os.path.join(a.out, f"{tag}_{label(e)}_{a.first}.npz"), est=np.array(est[e]), edges=edges)
    report(a)


def report(a):
    spec, exp, recs, lu, tag, edges = setup(a)
    np.set_printoptions(linewidth=200, precision=4, suppress=True)
    print(f"{tag}: bands {edges}")
    for e, r in recs.items():
        files = sorted(glob.glob(os.path.join(a.out, f"{tag}_{label(e)}_*.npz")))
        if not files:
            print(f"{e}: no runs saved under {a.out}")
            continue
        b = np.concatenate([np.load(f)["est"] for f in files])
        n1, n0 = (bands(a, x, edges) for x in prediction(r, a.scale, a.n2))
        m, err = b.mean(0), b.std(0, ddof=1) / np.sqrt(len(b)) if len(b) > 1 else np.full(b.shape[1], np.nan)
        pull = (m - n1) / err
        print(f"{e}: {len(b)} sets" + (" (prediction N1 + N2)" if a.n2 else ""))
        if min(x._bb_lens for x in ((r.a, r.b) if hasattr(r, "a") else (r,))) > 0.3:
            print("  (BB pairs of a modulation field: the second-order pair bias is comparable to N1, use --n2)")
        print("  N1 / N0 (prediction)", n1 / n0)
        with np.errstate(divide="ignore", invalid="ignore"):          # a cross-spectrum N1 can vanish by parity
            print("  MC / prediction     ", m / n1)
            print("  error / prediction  ", err / np.abs(n1))
        print("  (MC - prediction)/N0", (m - n1) / n0)
        print("  pull                ", pull, f"  chi2 = {np.sum(pull ** 2):.1f} for {len(pull)} bands")


if __name__ == "__main__":
    args = parse()
    run(args) if args.cmd == "run" else report(args)
