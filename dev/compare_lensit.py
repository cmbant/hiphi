"""Flat-sky masked MAP lensing against LensIt (github.com/carronj/lensit): accuracy and speed.  Not a unit test.

  LENSIT=/writable/dir PYTHONPATH=src:/path/to/lensit python dev/compare_lensit.py T disc [n=256 depth=3 threads=4 ...]

needs pyfftw and finufft.  One simulation, on the same modes and with the same spectra in both codes, at the lensing
potential of the simulation:
 1. the lensing operator and its adjoint;
 2. the Wiener filter of masked data: each code converged to a small residual, compared mode by mode; then the time
    each needs for a given error against that solution (without a mask, `full`, also by LensIt's solver for uniform
    noise, which inverts the lensed data covariance in harmonic space);
 3. the likelihood gradient with respect to phi;
 4. (map=1) the maximum of the posterior without mean field, by LensIt's iterator and by MAPLensing.run.

Conventions: LensIt maps are [y, x] and its coefficients rfft2 * box / n^2, so map_L = map_q.T and a_q = box * a_L;
Q + iU = (E + iB) e^{2 i phi_l} there and minus that here, so (Q, U) change sign.  LensIt takes spectra at the multipole
round(|l| - 1/2), qebias interpolates them linearly at |l| - 1/2: `Rounded` gives the operator of qebias the multipoles of
LensIt.  LensIt lenses with finufft and, for masked maps, takes the adjoint from the inverse deflection by bicubic
splines (Fortran); `NufftFilter` uses its exact NUFFT adjoint instead, as its iterator for unmasked data does."""
import contextlib
import io
import os
import shutil
import sys
import time
import warnings

import numpy as np

opt = dict(n=256, box=15.0, depth=3.0, fwhm=4.0, lmax=1500, lunl=2000, threads=4, map=0, iters=12, seed=1, budget=20.0, debug=0, eps=1e-9, reftol=1e-9, dense=0, step=1.0)
FIELDS, CASE = sys.argv[1], sys.argv[2]
opt.update({k: type(opt[k])(float(v)) for k, v in (a.split("=") for a in sys.argv[3:])})
n, box, ld, lu, nt = opt["n"], np.radians(opt["box"]), opt["lmax"], opt["lunl"], opt["threads"]
os.environ["OMP_NUM_THREADS"] = str(nt)
warnings.simplefilter("ignore")

import qebias.iterative.solver as solver_mod                                                       # noqa: E402
from qebias.iterative import FlatPixelNoise, MAPLensing, gaussian_beam                              # noqa: E402
from qebias.iterative.operators import FlatLensingOp                                               # noqa: E402



def patch(mod, *subs):
    """Redefine the contents of a loaded LensIt module with text substitutions: its multigrid path still has Python 2
    integer divisions."""
    src = open(mod.__file__).read()
    for a, b in subs:
        assert a in src, (mod.__name__, a)
        src = src.replace(a, b)
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)


with contextlib.redirect_stdout(io.StringIO()):
    import finufft                                                                                 # noqa: E402
    from lensit.ffs_covs import ell_mat, ffs_cov                                                        # noqa: E402
    from lensit.ffs_deflect import ffs_deflect                                                     # noqa: E402
    from lensit.ffs_iterators.ffs_iterator_nufft import ffs_iterator_cstMF                         # noqa: E402
    from lensit.ffs_qlms import qlms as ql                                                         # noqa: E402
    from lensit.qcinv import chain_samples, dense, ffs_ninv_filt, multigrid, opfilt_cinv_noBB as opfilt, utils  # noqa
    from lensit.misc import rfft2_utils                                                            # noqa: E402
    patch(rfft2_utils, (" / ", " // "), ("(1. // (", "(1. / ("))
    patch(utils, ("neg[i] = _j[0]", "neg[i] = np.ravel(_j)[0]"))
    dense.ffs_converter = utils.ffs_converter
    patch(multigrid, ("'DENSE CACHE FNAME' + dense_cache_fname", "''"))
_Plan = finufft.Plan
finufft.Plan = lambda *a, **k: _Plan(*a, **{"nthreads": nt, **k})
TYP = {"T": "T", "EB": "QU", "TEB": "TQU"}[FIELDS]
quiet = lambda: contextlib.redirect_stdout(io.StringIO())                                          # noqa: E731


class Rounded(FlatLensingOp):
    """The flat operator with spectra taken at LensIt's multipoles."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.t = np.maximum(np.round(self.t), 0.0)


solver_mod.FlatLensingOp = Rounded


class NufftFilter(ffs_ninv_filt.ffs_ninv_filt_wl):
    """LensIt's masked filter with the exact adjoint of the NUFFT lensing (no inverse deflection)."""

    def set_ffi(self, f, fi=None):
        self.f = self.fi = f

    def apply_Rt(self, field, m):
        a = self.lib_skyalm.almxfl(self._upg(self.lib_datalm.map2alm(m)), self.cl_transf)
        return a if isinstance(self.f, ffs_deflect.ffs_id_displacement) else self.f.lens_alm_adjoint(self.lib_skyalm, a)

    def apply_R(self, field, alm):
        a = alm if isinstance(self.f, ffs_deflect.ffs_id_displacement) else self.f.lens_alm(self.lib_skyalm, alm)
        return self.lib_datalm.alm2map(self._deg(self.lib_skyalm.almxfl(a, self.cl_transf)))

    def degrade(self, shape, no_lensing=False, ellmax=None, ellmin=None, **kw):
        lo = super().degrade(shape, no_lensing=True, ellmax=ellmax, ellmin=ellmin)
        if no_lensing:
            return lo
        fl = self.f.degrade(shape, False)
        return NufftFilter(lo.lib_datalm, lo.lib_skyalm, self.cls, self.cl_transf, lo.ninv_rad, fl, fl)


# ---- the problem, in qebias ----------------------------------------------------------------------------------------
x = (np.arange(n) + 0.5) / n - 0.5
X, Y = np.meshgrid(x, x, indexing="ij")
W = {"full": np.ones((n, n)), "disc": 1.0 * (np.hypot(X, Y) < 0.37),
     "square": 1.0 * ((abs(X) < 0.35) & (abs(Y) < 0.3))}[CASE if CASE != "holes" else "disc"]
if CASE == "holes":
    rng = np.random.default_rng(3)
    for cx, cy in rng.uniform(-0.25, 0.25, (12, 2)):
        W[np.hypot(X - cx, Y - cy) < 0.012] = 0.0
    W *= 1.0 + 0.4 * np.sin(5 * X + 3 * Y)
am = np.pi / 180 / 60
beam = gaussian_beam(opt["fwhm"], ld, lmin=2)
wT = W * (box / n) ** 2 / (opt["depth"] * am) ** 2                                   # inverse variance per pixel
noise = FlatPixelNoise(n, box, ld, ninv_T=wT if "T" in FIELDS else None, ninv_P=wT / 2 if "E" in FIELDS else None,
                       beam_T=beam, beam_P=beam, fields=FIELDS, nthreads=nt)
tr = np.maximum(np.round(np.hypot(*np.meshgrid(*[2 * np.pi / box * np.fft.fftfreq(n, 1 / n)] * 2)) - 0.5), 0).astype(int)
b2 = np.where(noise.band_dat, beam[np.minimum(tr, ld)], 0.0)
noise._bT, noise._bP = b2 * (noise.ninv_T is not None), b2 * (noise.ninv_P is not None)
mp = MAPLensing(None, FIELDS, noise=noise, lmax_unl=lu, Lmax=ld, mf="none", nthreads=nt, epsilon=opt["eps"])
mp.C[:, 2, 2] = 0.0
mpf = MAPLensing(None, FIELDS, noise=noise, lmax_unl=lu, Lmax=ld, mf="none", nthreads=nt, epsilon=opt["eps"],
                 band=(2 * n - 1.5) * 2 * np.pi / box - 4)                           # the lensing grid of LensIt
mpf.C[:, 2, 2] = 0.0
assert mpf.op.m == 2 * n
data, phi = mp.simulate(rng=opt["seed"])
d = mp.data(**dict(zip("tqu", data)))
print(f"{FIELDS} {CASE}: n = {n}, box {opt['box']:g} deg, lmax {ld}, lmax_unl {lu}, {opt['depth']:g} muK-arcmin, "
      f"beam {opt['fwhm']:g}', {nt} threads; lensing grids: qebias {mp.op.m}, LensIt {2 * n}", flush=True)

# ---- the same, in LensIt -------------------------------------------------------------------------------------------
tmp = os.path.join(os.environ["LENSIT"], f"cmp_{os.getpid()}")
with quiet():
    hd = ell_mat.ell_mat(os.path.join(tmp, "hd"), (2 * n, 2 * n), (box, box))
    lo = ell_mat.ell_mat(os.path.join(tmp, "ld"), (n, n), (box, box))
    sky = ell_mat.ffs_alm_pyFFTW(hd, filt_func=lambda l: (l > 0) & (l <= lu), num_threads=nt)
    dat = ell_mat.ffs_alm_pyFFTW(lo, filt_func=lambda l: (l > 0) & (l <= ld), num_threads=nt)
    qlm = ell_mat.ffs_alm_pyFFTW(hd, filt_func=lambda l: (l > 0) & (l <= ld), num_threads=nt)


def to_L(a, lib):
    """n x n coefficients of qebias -> LensIt alm array of lib (modes beyond the n grid do not occur)."""
    N = lib.shape[0]
    i = np.fft.fftfreq(n, 1 / n).astype(int) % N
    g = np.zeros((N, N), complex)
    g[np.ix_(i, i)] = a.T / box
    return g[:, : N // 2 + 1][lib._cond()]


def to_q(a, lib):
    N = lib.shape[0]
    g = np.zeros((N, N // 2 + 1), complex)
    g[lib._cond()] = a
    full = np.fft.fft2(np.fft.irfft2(g, (N, N)))
    i = np.fft.fftfreq(n, 1 / n).astype(int) % N
    return full[np.ix_(i, i)].T * box


bl = np.zeros(lu + 1)
bl[: ld + 1] = beam
cls = dict(tt=mp.C[:, 0, 0].copy(), ee=mp.C[:, 1, 1].copy(), te=mp.C[:, 0, 1].copy(), bb=np.zeros(lu + 1))
rad = 1.0 / (box / n) ** 2                                                           # per pixel -> per steradian
nv = dict(t=wT.T * rad, q=wT.T * rad / 2, u=wT.T * rad / 2)
maps = np.array([(1 if f == "T" else -1) * np.asarray(m).T for f, m in zip("TQU", data) if m is not None])
with quiet():
    f = ffs_deflect.displacement_fromplm(qlm, to_L(phi, qlm), LD_res=None, nuffteps=opt["eps"])
    cov = NufftFilter(dat, sky, cls, bl, nv, f, f)
opfilt._type = TYP


def halfplane_weights(lib):
    kx = lib.ell_mat.get_kx_mat()[lib._cond()]
    return np.where(kx == 0, 1.0, 2.0)


class ExactDot:
    """Inner product of the real fields; LensIt sums the stored half plane with equal weights."""

    def __init__(self, lib):
        self.w = halfplane_weights(lib)

    def __call__(self, a, b, **kw):
        return np.sum(self.w * (a.real * b.real + a.imag * b.imag))


rel = lambda a, b: float(np.sqrt(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2)))             # noqa: E731

# ---- 1. operator ---------------------------------------------------------------------------------------------------
rng = np.random.default_rng(5)
nz = mp.op.lx ** 2 + mp.op.ly ** 2 > 0                                                # (LensIt excludes l = 0)
u = np.where(mp.op.band_unl, np.fft.fft2(rng.standard_normal((n, n))), 0) * nz / (1.0 + mp.op.t) ** 2
v = np.where(mp.op.band_dat, np.fft.fft2(rng.standard_normal((n, n))), 0) * nz / (1.0 + mp.op.t) ** 2
st = mp.op.deflection(phi)
with quiet():
    skyd = ell_mat.ffs_alm_pyFFTW(hd, filt_func=lambda l: l <= ld, num_threads=nt)
    a1 = to_q(f.lens_alm(sky, to_L(u, sky), lib_alm_out=skyd), skyd)
    a2 = to_q(f.lens_alm_adjoint(skyd, to_L(v, skyd), lib_alm_out=sky), sky)
for op, name in ((mp.op, f"grid {mp.op.m}"), (mpf.op, f"grid {2 * n}")):
    s1 = op.deflection(phi)
    print("1. lensing operator, qebias %s: |D_L - D_q| / |D_q| = %.1e, adjoint %.1e" % (
        name, rel(nz * a1, nz * op.forward(s1, u)[0]), rel(nz * a2, nz * op.adjoint(s1, v)[0])), flush=True)


# ---- 2. Wiener filter ----------------------------------------------------------------------------------------------
class Stop(Exception):
    pass


def lensit_wf(tol, budget, exact_dot=True, ref=None, chain="mg", lens_coarse=False):
    """LensIt's masked solve (multigrid chain): solution, iterations, seconds, set-up seconds and
    the error against ref after each iteration."""
    dot = opfilt.dot_op
    opfilt.dot_op = ExactDot if exact_dot else dot
    c = cov
    c.set_ffi(f)
    hist = []
    t0 = time.time()
    try:
        with quiet():
            if chain == "mg":
                descr = chain_samples.get_defaultmgchain(lu, (box, box), (2 * n, 2 * n), tol=tol, iter_max=10000)
                # LensIt calls its coarse shapes from the resolution of the sky maps; integers for current numpy
                for s in descr:
                    s[3] = int(s[3])
            elif chain == "dense":
                descr = chain_samples.get_densediagchain((box, box), lu, (2 * n, 2 * n), "", tol=tol, iter_max=10000)
            else:
                descr = chain_samples.get_isomgchain(lu, (2 * n, 2 * n), tol=tol, iter_max=10000)
            mg = multigrid.multigrid_chain(opfilt, TYP, descr, c, no_deglensing=not lens_coarse)
        setup = time.time() - t0
        sol = np.zeros((opfilt.TEBlen(TYP), sky.alm_size), complex)
        t1 = time.time()
        lost = [0.0]

        def log(it, eps, soltn=None, **kw):
            t = time.time()
            hist.append((it, t - t1 - lost[0], eps, None if ref is None else rel(soltn, ref)))
            lost[0] += time.time() - t
            if t - t1 > budget:
                raise Stop

        with contextlib.suppress(Stop), quiet():
            mg.solve(sol, maps, finiop="MLIK", logger=log)
    finally:
        opfilt.dot_op = dot
    return sol, hist, setup


def q_solution(xw):
    parts = {"T": [0], "EB": [1], "TEB": [0, 1]}[FIELDS]
    un = mp.wf.unstack(xw)
    return np.array([to_L(un[i], sky) for i in parts])


def in_mask(a):
    """T (or E) on the observed pixels, from solutions in LensIt's coefficients."""
    m = np.array([np.fft.ifft2(to_q(c, sky) * mp.op.band_unl).real[W > 0] for c in a])
    return m


t = time.time()
mp.wf.solve(None, d, tol=1e-2, maxiter=3, method=mp.cg_method)
tset = time.time() - t
sols = {}
for m_, tag in ((mpf, "f"), (mp, "")):
    sols[tag] = m_.wf.solve(m_.op.deflection(phi), d, tol=opt["reftol"], maxiter=600, method=mp.cg_method)
(xq, xbq, _, iq), (xd, xbd, _, _) = sols["f"], sols[""]
ref, refd = q_solution(xq), q_solution(xd)
refm = in_mask(ref)
A = opfilt.fwd_op(cov, False)
with quiet():
    cov.set_ffi(f)
    b = opfilt.calc_prep(maps, cov)
    A(ref)                                                                           # (NUFFT and FFT plans)
    t = time.time()
    r1, r2 = rel(A(ref), b), rel(A(refd), b)
    tL = (time.time() - t) / 2
print(f"2. Wiener filter at the true phi.  Residual in LensIt's equation of the qebias solution ({mp.cg_method}, "
      f"{iq['iters']} iterations), LensIt's lensing grid: {r1:.1e}; default grid: {r2:.1e}\n"
      f"   qebias, default grid against LensIt's: difference of x {rel(refd, ref):.1e} (observed pixels "
      f"{rel(in_mask(refd), refm):.1e}), of the filtered residual {rel(xbd, xbq):.1e}", flush=True)
runs = [("multigrid", dict(exact_dot=False)), ("multigrid, exact inner product", {}),
        ("multigrid, lensed coarse levels", dict(lens_coarse=True)), ("diagonal", dict(chain="iso"))]
if opt["dense"]:
    runs.append(("dense + diagonal", dict(chain="dense")))
for name, kw in runs:
    try:
        sol, hist, setup = lensit_wf(1e-9, opt["budget"], ref=ref, **kw)
        e = lambda x: next((f"{h[1]:.1f} s ({h[0]})" for h in hist if h[3] < x), "-")               # noqa: E731
        print(f"   LensIt {name}: set-up {setup:.1f} s; error < 1e-1, 1e-2, 1e-3 after {e(1e-1)}, {e(1e-2)}, {e(1e-3)}; "
              f"last: {hist[-1][0]} iterations, {hist[-1][1]:.0f} s, |r|/|b| {hist[-1][2]:.0e}, error {hist[-1][3]:.0e}, "
              f"observed pixels {rel(in_mask(sol), refm):.0e}", flush=True)
    except Exception as ex:                                                          # noqa: BLE001
        if opt["debug"]:
            raise
        print(f"   LensIt {name}: failed ({type(ex).__name__}: {ex})", flush=True)


class LenCov(ffs_cov.ffs_lencov_alm):
    """LensIt's solver for uniform noise, with the exact adjoint of the NUFFT lensing."""

    def adj(self, alms):
        """(C D^T b y in T, Q, U on the sky)"""
        t = [self.f.lens_alm_adjoint(self.lib_skyalm, self._upg(self.lib_datalm.almxfl(a, self.cl_transf))) for a in alms]
        return np.array([sum(ffs_cov.pmat.get_unlPmat_ij(TYP, self.lib_skyalm, self.cls_unl, i, j) * t[j]
                             for j in range(len(TYP))) for i in range(len(TYP))])

    def _apply_signal(self, typ, alms, use_Pool=0):
        return np.array([self.lib_datalm.almxfl(self._deg(self.f.lens_alm(self.lib_skyalm, a)), self.cl_transf)
                         for a in self.adj(alms)])


def lensit_cov(budget, cond):
    """(b D C D^T b + N)^-1 of the data in harmonic space, for uniform noise: history as lensit_wf."""
    from lensit.ffs_covs import ffs_specmat
    from lensit.qcinv import cd_monitors, cd_solve
    nl = {k: np.full(lu + 1, (opt["depth"] * am) ** 2 * (1 if k == "t" else 2)) for k in "tqu"}
    k = dict(tt=(0, 0), ee=(1, 1), bb=(2, 2), te=(0, 1))
    cl = {a: np.pad(mp._Clen_dat[:, i, j], (0, lu - ld)) for a, (i, j) in k.items()}
    hist, lost = [], [0.0]
    with contextlib.suppress(Stop), quiet():
        c = LenCov(os.path.join(tmp, "lencov"), dat, sky, cls, cl, bl, nl, f, f)
        y0 = np.array([dat.map2alm(m) for m in maps])
        dot = ExactDot(dat)
        d0, t1 = dot(y0, y0), time.time()

        def crit(it, y, r):
            t = time.time()
            x = ffs_specmat.TQU2TEBlms(TYP, sky, c.adj(y))[: len(ref)]
            hist.append((it, t - t1 - lost[0], np.sqrt(dot(r, r) / d0), rel(x, ref)))
            lost[0] += time.time() - t
            return t - t1 - lost[0] > budget or hist[-1][2] < 1e-10

        cd_solve.cd_solve(np.zeros_like(y0), y0, lambda a: c.apply(TYP, a), [lambda a: c.apply_conddiagcl(
            TYP, a, use_cls_len=cond == "lensed")], dot, crit, cd_solve.tr_cg)
    return hist


if CASE == "full":
    for cond in ("lensed", "unlensed"):
        h = lensit_cov(opt["budget"], cond)
        e = lambda x: next((f"{q[1]:.1f} s ({q[0]})" for q in h if q[3] < x), "-")                  # noqa: E731
        print(f"   LensIt uniform-noise solver (data covariance), {cond} spectra: error < 1e-1, 1e-2, 1e-3, 1e-4 after "
              f"{e(1e-1)}, {e(1e-2)}, {e(1e-3)}, {e(1e-4)}; last: {h[-1][0]} iterations, {h[-1][1]:.0f} s, "
              f"|r|/|b| {h[-1][2]:.0e}, error {h[-1][3]:.0e}", flush=True)
out = []
for tol in (1e-2, 1e-3, 1e-4, 1e-5):
    mp.wf._phi0_pert_cache.clear()
    t = time.time()
    y, _, _, i = mp.wf.solve(mp.op.deflection(phi), d, tol=tol, maxiter=600, method=mp.cg_method)
    t = time.time() - t
    y = q_solution(y)
    out.append(f"{rel(y, refd):.0e} ({rel(in_mask(y), in_mask(refd)):.0e}) in {t:.1f} s ({i['iters']})")
print(f"   qebias: set-up {tset:.1f} s; error (observed pixels) " + ", ".join(out), flush=True)
st = mp.op.deflection(phi)
un = mp.wf.unstack(xq)
lens = lambda: mp.op.adjoint(st, *mp.op.forward(st, *un))                                           # noqa: E731
lens()
t = time.time()
for _ in range(5):
    lens()
print(f"   one application of the lensed operator: LensIt {1e3 * tL:.0f} ms; the lensing and its adjoint in qebias "
      f"{200 * (time.time() - t):.0f} ms", flush=True)

# ---- 3. gradient ---------------------------------------------------------------------------------------------------
grad = lambda op, xb, xw: np.where(mp.keep, op.grad_qd(op.deflection(phi), mp.wf.unstack(xb),      # noqa: E731
                                                       mp.wf.unstack(xw), ld)[0], 0)
with quiet():
    from lensit.ffs_covs import ffs_specmat
    cov.set_ffi(f)
    tqu = opfilt.soltn2TQUMlik(ref, cov)
    m = maps - cov.apply_Rs(TYP, ffs_specmat.TQU2TEBlms(TYP, sky, tqu))
    m = cov.apply_maps(TYP, m, inplace=False)
    cov.set_ffi(ffs_deflect.ffs_id_displacement(sky.shape, sky.lsides))
    rest = ffs_specmat.TEB2TQUlms(TYP, sky, cov.apply_Rts(TYP, m))
    gL = to_q(ql.get_qlms_wl(TYP, sky, tqu, rest, qlm, f=f)[0], qlm)
    restq = ffs_specmat.TEB2TQUlms(TYP, sky, np.array(
        [to_L(c * mp.op.band_dat, sky) for c in mp.wf.unstack(xbq) if c is not None]))
gq = grad(mpf.op, xbq, xq)
print(f"3. filtered residual B^T N^-1 (d - B D x), LensIt against qebias: {rel(rest, restq):.1e}; likelihood gradient "
      f"{rel(gL, gq):.1e}; qebias, default grid against LensIt's: gradient {rel(grad(mp.op, xbd, xd), gq):.1e}", flush=True)

# ---- 4. MAP --------------------------------------------------------------------------------------------------------
if opt["map"]:
    kw = dict(zip("tqu", data))
    t = time.time()
    rq = mp.run(n_iter=60, cg_tol=1e-6, init="qe", **kw)
    print(f"4. MAP without mean field: qebias {len(rq.info)} evaluations, {time.time() - t:.0f} s, converged {rq.converged}, "
          f"J = {rq.info[-1]['J']:.4f}", flush=True)
    clpp = np.asarray(mp.spec["pp"], float)[: ld + 1].copy()
    k = mp.op.t.astype(int)[mp.keep]
    H0 = np.bincount(k, mp.RF[mp.keep], ld + 1) / np.maximum(np.bincount(k, minlength=ld + 1), 1)  # initial curvature
    descr = chain_samples.get_isomgchain(lu, (2 * n, 2 * n), tol=1e-5, iter_max=400)
    lib = os.path.join(tmp, "it")
    with quiet():
        cov.set_ffi(f)
        itl = ffs_iterator_cstMF(lib, TYP, cov, maps, qlm, to_L(rq.phi[1], qlm), H0, np.zeros(qlm.alm_size, complex), clpp,
                                 chain_descr=descr, opfilt=opfilt, verbose=False, no_deglensing=True, nufft_epsilon=1e-7)
        itl.newton_step_length = lambda it, norm: opt["step"]
        itl.soltn_cond = True
        opfilt.dot_op = ExactDot
    t = time.time()
    k = mp.op.t
    err = lambda a, b: rel(np.where((k > 30) & (k < ld / 2), a, 0), np.where((k > 30) & (k < ld / 2), b, 0))  # noqa: E731
    for it in range(1, opt["iters"] + 1):
        with quiet():
            p = itl.iterate(it, "p")
        pq = to_q(p, qlm)
        print(f"   LensIt iteration {it}: {time.time() - t:.0f} s, |phi_L - phi_q| / |phi_q| = {err(pq, rq.phi[-1]):.1e}",
              flush=True)
    J, G, _ = mp.evaluate(pq, d, cg_tol=1e-7, cg_maxiter=600)
    J0, G0, _ = mp.evaluate(rq.phi[-1], d, cg_tol=1e-7, cg_maxiter=600)
    print(f"   J(LensIt) - J(qebias) = {J - J0:.4f}; |G| {np.linalg.norm(G):.2e}, {np.linalg.norm(G0):.2e}", flush=True)
shutil.rmtree(tmp)
