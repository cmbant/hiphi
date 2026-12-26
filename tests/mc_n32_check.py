"""
Monte Carlo test of the N^(3/2) biases (Reconstruction.N32 and N32_cross) with non-Gaussian lenses on a flat-sky box.

The convergence of the lenses is kappa = g + s alpha (g^2 - <g^2>), s = +-1, with g Gaussian (the power C of LCDM, cut at
--lmax-g), of bispectrum 2 s alpha (C1 C2 + C1 C3 + C2 C3).  Each set lenses the same two noiseless unlensed skies a, b with two
lens realizations 1, 2, for s = 1 and -1.  Half of the difference between the two signs isolates the terms odd in the
bispectrum:

  cross   <xhat[a, a] kappa*> - <kappa kappa*>:   N32_cross with the lenses as the external field (half of the mean term);
  pair    2 <|xhat[a1, b1]|^2> - 2 <|xhat[a1, b2]|^2>:    the pair term: a1 and b1 share the lenses and not the CMB, and the second
          removes the change of the isotropic lensed spectra by the bispectrum, as RDN0 does.

The neglected terms of higher order in alpha are up to about 4 alpha^2 <g^2> of the bispectrum (printed).

  python tests/mc_n32_check.py run --sets 100 --first 0          # a few s a set; repeat with other --first
  python tests/mc_n32_check.py report
"""
import argparse
import glob
import os

import numpy as np

import hiphi
from hiphi import config
from hiphi.flatsky import annular_average, annular_power, gaussian_teb, normalize_flat, qe_flat
from hiphi.iterative.operators import FlatLensingOp

EDGES = [30, 100, 200, 350, 500, 700, 850, 1000]


class Setup:
    def __init__(self, a):
        self.a, self.box = a, np.radians(a.box)
        lens = hiphi.CambLensing(a.lmax + 2500)
        kk = np.array(lens.spectra(gradgrad=False)["kk"])
        L = np.arange(len(kk))
        self.kk = np.where((L <= a.lmax_g) & (L >= 1), kk, 0.0)
        self.n2 = L * (L + 1.0) / 2
        self.var = float(np.sum((2 * L + 1) * self.kk) / (4 * np.pi))
        pp = np.divide(self.kk, self.n2 ** 2, out=np.zeros(len(L)), where=L > 0)
        res = lens.results.get_lens_potential_cls(raw_cl=True)
        spec = lens.spectra(np.concatenate([pp, np.zeros(len(res) - len(pp))]))
        spec["pp"] = pp
        exp = hiphi.Experiment(delta_T=a.dT, fwhm=1.4, lmin=30, lmax_T=a.lmax, lmax_P=a.lmax)
        self.recs = {f: hiphi.Reconstruction(exp, f, spec=spec, Lmax=EDGES[-1] + 20) for f in a.ests.split(",")}
        lu = a.lmax_unl
        self.C = hiphi.teb_matrix(lu, *(spec[f"unl_{k}"][:lu + 1] if k != "BB" else np.zeros(lu + 1) for k in ("TT", "EE", "BB", "TE")))
        self.op = FlatLensingOp(a.n, self.box, a.lmax, lu, band=min(a.lmax + lu + 2 * a.lmax_g, 6000))

    def B(self, L1, L2, L3):
        c = [np.interp(x, np.arange(len(self.kk)), self.kk) for x in (L1, L2, L3)]
        return 2 * self.a.alpha * (c[0] * c[1] + c[0] * c[2] + c[1] * c[2])

    def lenses(self, rng):
        n, box = self.a.n, self.box
        z = np.zeros((len(self.kk), 3, 3))
        z[:, 0, 0] = self.kk
        g = gaussian_teb(z, n, box, rng)[0]
        x = np.fft.ifft2(g).real * (n / box) ** 2
        g2 = np.fft.fft2(x * x) * (box / n) ** 2
        g2[0, 0] = 0
        return g, self.a.alpha * g2

    def set(self, seed):
        a = self.a
        rng = np.random.default_rng([320, seed])
        lenses = [self.lenses(rng) for _ in range(2)]
        skies = [gaussian_teb(self.C, a.n, self.box, rng) for _ in range(2)]
        t = self.op.t
        inv = np.where(t > 0, 2 / np.where(t > 0, t * (t + 1), 1.0), 0.0)
        out = {}
        P = lambda u, v=None: annular_power(u, self.box, EDGES, b=v)[1]                                      # noqa: E731
        for s in (1, -1):
            kap = [g + s * g2 for g, g2 in lenses]
            X = [[self.op.forward(self.op.deflection(k * inv), *u) for u in skies] for k in kap]            # X[lens][CMB]
            for f, r in self.recs.items():
                x = lambda A, B=None: normalize_flat(r, qe_flat(r, *A, self.box, Lmax=r.Lmax, fields2=B), self.box)   # noqa: E731
                cross = sum(P(x(X[i][j]), kap[i]) - P(kap[i]) for i in (0, 1) for j in (0, 1)) / 4
                same = P(x(X[0][0], X[0][1])) + P(x(X[1][0], X[1][1]))
                diff = P(x(X[0][0], X[1][1])) + P(x(X[1][0], X[0][1]))
                out[f, s] = cross, same - diff
        return {f: [0.5 * (out[f, 1][i] - out[f, -1][i]) for i in (0, 1)] for f in self.recs}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--ests", default="T,EB,TEB")
    p.add_argument("--lmax", type=int, default=1000)
    p.add_argument("--lmax-unl", type=int, default=2000)
    p.add_argument("--lmax-g", type=int, default=1000)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--dT", type=float, default=1.0)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--box", type=float, default=20.0)
    p.add_argument("--sets", type=int, default=20)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--out", default=os.path.join(config.cache_dir(), "mc_n32"))
    a = p.parse_args()
    S = Setup(a)
    tag = f"{a.ests.replace(',', '+')}_l{a.lmax}_{a.lmax_unl}_{a.lmax_g}_a{a.alpha:g}_d{a.dT:g}_n{a.n}_b{a.box:g}"
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "run":
        r = [S.set(i) for i in range(a.first, a.first + a.sets)]
        np.savez(os.path.join(a.out, f"{tag}_{a.first}.npz"), **{f: np.array([x[f] for x in r]) for f in S.recs})
        return
    files = [np.load(f) for f in sorted(glob.glob(os.path.join(a.out, tag + "_*.npz")))]
    print(f"<g^2>^(1/2) = {S.var ** 0.5:.3f}, neglected terms up to about {4 * a.alpha ** 2 * S.var:.1%}")
    Ls = [20, 45, 80, 120, 180, 260, 340, 430, 520, 620, 720, 820, 910, 1000]
    grid = np.arange(EDGES[-1] + 1)
    av = lambda v: annular_average(np.interp(grid, Ls, v), a.n, S.box, EDGES)                                # noqa: E731
    kk = annular_average(S.kk, a.n, S.box, EDGES)
    for f, r in S.recs.items():
        d = np.concatenate([x[f] for x in files])
        m, e = d.mean(0), d.std(0, ddof=1) / len(d) ** 0.5
        # (<phi phi a> of the lenses as the external field a: kappa)
        th = [av(r.N32_cross(Ls, S.B, qmin=18)), av(r.N32(Ls, S.B, parts=True, qmin=18)[1])]
        for i, name in enumerate(("cross", "pair")):
            c = (m[i] - th[i]) / e[i]
            print(f"{f} {name}: {len(d)} sets, chi^2 = {np.sum(c ** 2):.1f} for {len(c)} bands; without the bias "
                  f"{np.sum((m[i] / e[i]) ** 2):.0f}; amplitude {np.sum(m[i] * th[i] / e[i] ** 2) / np.sum((th[i] / e[i]) ** 2):.3f} "
                  f"+- {np.sum((th[i] / e[i]) ** 2) ** -0.5:.3f}")
            for j in range(len(c)):
                n = kk[j] if kk[j] > 0 else np.nan
                print(f"   L {EDGES[j]:5d}-{EDGES[j + 1]:<5d} sim/C {m[i][j] / n: .2e} +- {e[i][j] / n:.1e}  theory {th[i][j] / n: .2e}  {c[j]:5.1f}")


if __name__ == "__main__":
    main()
