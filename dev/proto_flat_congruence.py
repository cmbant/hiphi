"""Package check of the congruence form of the static dual preconditioner, M = a^-1 (I - P Q P^T) a^-1 (monkeypatched
into qebias.iterative.wiener); see iterative_map_p8_flat_precond.md.

    python proto_flat_congruence.py depth|holes|patch|apod"""
import sys, numpy as np, qebias as qb, time, warnings
from qebias import spectra
from qebias.iterative import MAPLensing, FlatPixelNoise, gaussian_beam
from qebias.iterative import wiener
from qebias.iterative.wiener import WienerFilter, PerMode
case = sys.argv[1]
n, box, ld = 256, np.radians(15.0), 1500
exp = qb.Experiment(delta_T=3.0, fwhm=4.0, lmin=2, lmax_T=ld, lmax_P=ld)
yy, xx = np.mgrid[0:n, 0:n] / n
g = 1.0 / (1.0 + 1.3 * (0.5 + 0.5 * np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy)))
if case == "patch":
    g = g * ((np.abs(xx - 0.5) < 0.35) & (np.abs(yy - 0.5) < 0.35))
if case == "apod":
    g = g * np.clip((0.4 - np.abs(xx - 0.5)) / 0.08, 0, 1) ** 2 * np.clip((0.4 - np.abs(yy - 0.5)) / 0.08, 0, 1) ** 2
if case == "holes":
    rng = np.random.default_rng(3)
    for _ in range(30):
        i, j = rng.integers(0, n - 4, 2); g[i:i + 3, j:j + 3] = 0
dx2 = (box / n) ** 2
beam = gaussian_beam(4.0, ld, lmin=2)
noise = FlatPixelNoise(n, box, ld, ninv_T=g * dx2 / (3.0 * spectra.ARCMIN) ** 2, beam_T=beam, fields="T", nthreads=4)

def static_cong(op, noise, C_dat, fields, M_low=None):
    C_pm = PerMode(op, np.asarray(C_dat, float)[:ld + 1], "dat", fields)
    N_max = PerMode(op, noise.max_Ninv_spec(ld), "dat", fields)
    X = np.clip(N_max.table[:, 0, 0], 0, None) * C_pm.table[:, 0, 0]
    Q_h = C_pm._new((X / (1 + X))[:, None, None])
    noise._ensure_sqrt_cache()
    a = noise._alpha_T
    dx = np.sqrt(noise.dx2); ia = np.where(a > 0, dx / np.maximum(a, 1e-300), 1.0)      # masked pixels: A = I there
    obs = a > 0
    def M(r):
        x = r[0] * ia
        xo = x * obs
        y = x - noise.dx2 * noise.unbeamed_synth(Q_h(noise.unbeamed_adj((xo,))))[0] * obs
        return (y * ia,)
    return M

mp = MAPLensing(exp, "T", noise=noise, cg_method="data", mf="none", nthreads=4)
(t, _, _), phi = mp.simulate(rng=1)
d = noise.prepare_data(t=t)
st = mp.op.deflection(phi)
for tag_m, patch in (("package", None), ("congruence", static_cong)):
    if patch is not None:
        wiener._make_dual_woodbury_static = patch
    wf = WienerFilter(mp.op, mp.wf._C_arr, noise=noise, Clen=mp.wf._Clen_arr, prec="iso")
    for s, tag in ((None, "phi=0 "), (st, "lensed")):
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = wf.solve(s, d, tol=1e-6, maxiter=200, method="data")
        info = out[3]
        print(f"{case} {tag_m:10s} data {tag}: iters={info['iters']:5d} converged={info['converged']} "
              f"res={info['residuals'][-1]:.1e} {time.time() - t0:.1f}s", flush=True)
        if tag_m == "package" and s is None: x_ref = out[0]
        if tag_m == "congruence" and s is not None and case == "depth":
            wf2 = WienerFilter(mp.op, mp.wf._C_arr, noise=noise, Clen=mp.wf._Clen_arr, prec="iso")
            o2 = wf2.solve(s, d, tol=1e-9, maxiter=200, method="data")
            print("   lensed: X_WF change on tightening tol to 1e-9 (iters", o2[3]["iters"], "):", np.max(np.abs(out[0] - o2[0])) / np.max(np.abs(o2[0])))
        if tag_m == "congruence" and s is None:
            print("   phi=0 X_WF difference from package solve:", np.max(np.abs(out[0] - x_ref)) / np.max(np.abs(x_ref)))
