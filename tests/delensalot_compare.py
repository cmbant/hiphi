"""
Full-sky isotropic-noise polarization (EB) MAP lensing reconstruction: qebias MAPLensing against delensalot.

Both codes get the same lensed simulation (lenspyx, double precision), the same spectra (qebias.spectra.camb_spectra)
and the same multipole ranges, and run from their own quadratic-estimate starting points.  Prints, per iteration,
the wall time, the number of conjugate-gradient iterations, the cross-correlation coefficient of the estimate with
the input phi in L bins, and the agreement of the two codes' estimates.

Not a pytest test (minutes of run time and delensalot + plancklens, installed from GitHub).  Run e.g.

  python tests/delensalot_compare.py --lmax 1500 --nlev 1.5 --n-iter 8 --mf none

mf "none" compares the posteriors with zero mean field (delensalot iterator_cstmf, mf0 = 0); "pert" uses the
isotropic linear mean-field response in both (delensalot iterator_pertmf with plancklens get_mf_resp, qebias
mf="analytic"; with the same unlensed-CMB filters the two responses agree to round-off, while delensalot's own
pipeline uses lensed-CMB filters, --dl-mf-len, which make it about ten times smaller at L > 100 for deep EB).
"""
import argparse
import os
import tempfile
import time

import numpy as np

import qebias as qb
from qebias import maps
from qebias.iterative import MAPLensing

parser = argparse.ArgumentParser()
parser.add_argument("--lmax", type=int, default=1500, help="lmax of the data")
parser.add_argument("--lmax-unl", type=int, default=None, help="unlensed band (default lmax + 300)")
parser.add_argument("--Lmax", type=int, default=None, help="phi lmax (default lmax)")
parser.add_argument("--nlev", type=float, default=1.5, help="polarization noise, muK-arcmin")
parser.add_argument("--beam", type=float, default=1.0, help="FWHM, arcmin")
parser.add_argument("--n-iter", type=int, default=8)
parser.add_argument("--cg-tol", type=float, default=1e-5)
parser.add_argument("--mf", choices=["none", "pert", "mc"], default="none",
                    help="mc: qebias exact phi-dependent Monte Carlo mean field (delensalot then uses pert)")
parser.add_argument("--mf-sims", type=int, default=10)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--nthreads", type=int, default=os.cpu_count())
parser.add_argument("--skip", default="", help="'q' to skip qebias, 'd' to skip delensalot")
parser.add_argument("--h0-nomf", action="store_true", help="qebias: leave R^MF out of the initial inverse Hessian")
parser.add_argument("--dl-mf-len", action="store_true",
                    help="delensalot mean-field response from lensed-CMB filters, as its pipeline (default: unlensed, "
                         "the phi = 0 covariance of its posterior, as qebias)")
parser.add_argument("--save", default=None, help="npz file for the estimates")
args = parser.parse_args()

ld = args.lmax
lu = args.lmax_unl or ld + 300
Lmax = args.Lmax or ld
nth = args.nthreads
lsim = lu + 200                      # unlensed CMB and phi of the simulation
qb.set_nthreads(nth)

spec = qb.spectra.camb_spectra(max(lsim, ld + 2500))
z = np.zeros(lsim + 1)
cls_unl = {"tt": spec["unl_TT"][:lsim + 1], "ee": spec["unl_EE"][:lsim + 1], "bb": z,
           "te": spec["unl_TE"][:lsim + 1], "pp": spec["pp"][:lsim + 1]}
cls_len = {"tt": spec["len_TT"][:lsim + 1], "ee": spec["len_EE"][:lsim + 1], "bb": spec["len_BB"][:lsim + 1],
           "te": spec["len_TE"][:lsim + 1]}

# ---- simulation (healpy alm ordering) ------------------------------------------------------------------------
from lenspyx.remapping import deflection
from lenspyx.remapping.utils_geom import Geom
from lenspyx.utils_hp import almxfl, alm2cl, Alm, alm_copy

rng = np.random.default_rng(args.seed)


def synalm(cl, lmax, mmax, rlm_dtype=None, rng=rng):
    """Gaussian alm of spectrum cl (healpy ordering), from the numpy Generator rng."""
    l, m = (np.concatenate(x) for x in zip(*((np.arange(mm, lmax + 1), np.full(lmax + 1 - mm, mm))
                                                for mm in range(mmax + 1))))
    sig = np.sqrt(np.asarray(cl, float)[l])
    re, im = rng.standard_normal(len(l)), rng.standard_normal(len(l))
    return np.where(m == 0, re, (re + 1j * im) / np.sqrt(2.0)) * sig

elm_unl = synalm(cls_unl["ee"], lsim, lsim, rlm_dtype=np.float64, rng=rng)
plm_in = synalm(cls_unl["pp"], lsim, lsim, rlm_dtype=np.float64, rng=rng)
Ls = np.arange(lsim + 1)
dlm = almxfl(plm_in, np.sqrt(Ls * (Ls + 1.0)), lsim, False)
geo = Geom.get_thingauss_geometry(lsim + ld + lsim, 2)
ffi_sim = deflection(geo, dlm, lsim, numthreads=nth, epsilon=1e-10, single_prec=False)
eb_len = ffi_sim.lensgclm(np.array([elm_unl, np.zeros_like(elm_unl)]), lsim, 2, ld, ld)
del ffi_sim

arcmin = np.pi / 180 / 60
lw = np.arange(ld + 1)
bl = np.exp(-lw * (lw + 1.0) * (args.beam * arcmin) ** 2 / (16 * np.log(2)))
transf = bl * (lw >= 2)
eblm_dat = np.array([almxfl(a, transf, ld, False) for a in eb_len])
for i in range(2):
    eblm_dat[i] += synalm(np.where(lw >= 2, (args.nlev * arcmin) ** 2, 0.0), ld, ld, rlm_dtype=np.float64, rng=rng)
plm_in = alm_copy(plm_in, lsim, Lmax, Lmax)

# ---- helpers -------------------------------------------------------------------------------------------------
l_pk, m_pk = maps.packed_index(ld)
hp_idx = Alm.getidx(ld, l_pk, m_pk)
lP, mP = maps.packed_index(Lmax)
hpP = Alm.getidx(Lmax, lP, mP)


def to_packed(alm, lmax=ld):
    return alm[hp_idx] if lmax == ld else alm[hpP]


def from_packed_phi(p):
    out = np.zeros(Alm.getsize(Lmax, Lmax), complex)
    out[hpP] = p
    return out


edges = np.array([2, 30, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000])
edges = np.append(edges[edges < Lmax], Lmax + 1)


def binned_rho(a, b):
    caa, cbb, cab = (alm2cl(x, y, Lmax, Lmax, Lmax) for x, y in ((a, a), (b, b), (a, b)))
    w = 2 * np.arange(Lmax + 1) + 1.0
    s = lambda c, lo, hi: np.sum((w * c)[lo:hi])
    return np.array([s(cab, lo, hi) / np.sqrt(s(caa, lo, hi) * s(cbb, lo, hi)) for lo, hi in zip(edges[:-1], edges[1:])])


def frac_diff(a, b):
    """Binned |a - b|^2 / |b|^2."""
    d = alm2cl(a - b, a - b, Lmax, Lmax, Lmax)
    c = alm2cl(b, b, Lmax, Lmax, Lmax)
    w = 2 * np.arange(Lmax + 1) + 1.0
    return np.array([np.sqrt(np.sum((w * d)[lo:hi]) / np.sum((w * c)[lo:hi])) for lo, hi in zip(edges[:-1], edges[1:])])


bins = " ".join(f"{lo:>5d}-" for lo in edges[:-1])
print(f"lmax={ld} lmax_unl={lu} Lmax={Lmax} nlev_P={args.nlev} beam={args.beam} mf={args.mf} threads={nth}")
# the two codes do not run identical algorithms: label what each uses (this is a workflow comparison at the same
# number of iterations, not one at matched convergence)
q_mf = {"none": "zero", "pert": "analytic linear response (unlensed-CMB filters)",
        "mc": f"phi-dependent Monte Carlo ({args.mf_sims} sims)"}[args.mf]
d_mf = ("zero (iterator_cstmf)" if args.mf == "none" else
        f"linear response, {'lensed' if args.dl_mf_len else 'unlensed'}-CMB filters (iterator_pertmf)")
q_cg = (f"CG tolerance {args.cg_tol:g}" if args.mf == "mc" else
        f"CG tolerance adaptive (Eisenstat-Walker), tightened to {args.cg_tol:g}")
print(f"  qebias:     mean field {q_mf}; {q_cg}; "
      f"L-BFGS with line search; remapping grid band lmax + lmax_unl + Lmax")
print(f"  delensalot: mean field {d_mf}; CG tolerance {args.cg_tol:g} at iteration 1, then {0.1 * args.cg_tol:g}; "
      f"harmonic-bump step; remapping grid lmax_unl + 300")
results = {}

# ---- qebias --------------------------------------------------------------------------------------------------
if "q" not in args.skip:
    exp = qb.Experiment(delta_T=args.nlev / np.sqrt(2), fwhm=args.beam, lmin=2, lmax_T=ld, lmax_P=ld)
    t0 = time.time()
    mp = MAPLensing(exp, "EB", spec=spec, Lmax=Lmax, lmax_unl=lu, mf={"none": "none", "pert": "analytic", "mc": "mc"}[args.mf],
                    nthreads=nth)
    if args.h0_nomf:
        mp.H0inv = np.where(mp.keep, 1.0 / (mp.RF + mp.prior + ~mp.keep), 0.0)
    t_setup = time.time() - t0
    e_d, b_d = (to_packed(almxfl(a, np.where(transf > 0, 1 / np.where(transf > 0, transf, 1), 0), ld, False))
                for a in eblm_dat)
    evals = []
    _evaluate = mp.evaluate

    def evaluate(*a, **kw):
        t1 = time.time()
        out = _evaluate(*a, **kw)
        evals.append((out[2]["cg"]["iters"], time.time() - t1))
        return out

    mp.evaluate = evaluate
    marks = []
    t0 = time.time()
    res = mp.run(e=e_d, b=b_d, n_iter=args.n_iter, cg_tol=args.cg_tol, mf_sims=args.mf_sims,
                 callback=lambda phi, info: marks.append(len(evals)) and None)
    t_run = time.time() - t0
    q_phis = [from_packed_phi(p) for p in res.phi[1:]]
    results["qebias"] = q_phis
    print(f"\nqebias: setup {t_setup:.1f}s, run {t_run:.1f}s (evaluations at phi = 0 and at the QE start: "
          f"{evals[0][0]} + {evals[1][0]} cg, {res.info[1]['seconds']:.1f}s)")
    print(f"  it evals   cg  step   sec      J - J_qe    |g|/|g_qe|  rho(phi, input) in L bins {bins}")
    prev = 2
    for i, p in enumerate(q_phis):
        if i == 0:
            row = f"  {i:2d} {'':>5} {'':>4} {'':>5} {0:6.1f} {0:12.5e} {1:10.3e}"
        else:
            ev = evals[prev:marks[i - 1]]
            prev = marks[i - 1]
            row = (f"  {i:2d} {len(ev):>5} {sum(e[0] for e in ev):>4} {res.info[i + 1]['step']:5.2f} "
                   f"{sum(e[1] for e in ev):6.1f} {res.info[i + 1]['J'] - res.info[1]['J']:12.5e} "
                   f"{res.info[i + 1]['gnorm'] / res.info[1]['gnorm']:10.3e}")
        print(row + "  " + " ".join(f"{r:6.3f}" for r in binned_rho(p, plm_in)))

# ---- delensalot ----------------------------------------------------------------------------------------------
if "d" not in args.skip:
    import lenspyx.wigners.wigners as _lw

    def _u64(f):   # lenspyx 2.0.52 passes int64 mval / mstart, which ducc0 >= 0.40 refuses (it needs size_t)
        def g(*a, **kw):
            for k in ("mval", "mstart"):
                if k in kw and np.all(np.asarray(kw[k]) >= 0):
                    kw[k] = np.asarray(kw[k]).astype(np.uint64)
            return f(*a, **kw)
        return g

    _lw.alm2leg, _lw.leg2alm = _u64(_lw.alm2leg), _u64(_lw.leg2alm)
    from plancklens import qresp
    from lenspyx.remapping.utils_geom import pbdGeometry, pbounds
    from delensalot.core.cg import cd_solve
    from delensalot.core.iterator import cs_iterator, steps
    from delensalot.core.opfilt import MAP_opfilt_iso_p, QE_opfilt_iso_p
    from delensalot.utils import cli

    t0 = time.time()
    fel = cli(cls_len["ee"][:ld + 1] + (args.nlev * arcmin) ** 2 * cli(transf ** 2)) * (transf > 0)
    fbl = cli(cls_len["bb"][:ld + 1] + (args.nlev * arcmin) ** 2 * cli(transf ** 2)) * (transf > 0)
    fel_unl = cli(cls_unl["ee"][:ld + 1] + (args.nlev * arcmin) ** 2 * cli(transf ** 2)) * (transf > 0)
    fbl_unl = cli(cls_unl["bb"][:ld + 1] + (args.nlev * arcmin) ** 2 * cli(transf ** 2)) * (transf > 0)
    cpp = np.copy(cls_unl["pp"][:Lmax + 1])
    cpp[:2] = 0.0
    # QE starting point (as delensalot's QE_lensrec for isotropic full-sky polarization)
    eb_wf = np.array([almxfl(eblm_dat[0], cli(transf) * fel * cls_len["ee"][:ld + 1], ld, False),
                      almxfl(eblm_dat[1], cli(transf) * fbl * cls_len["bb"][:ld + 1], ld, False)])
    qgeo = pbdGeometry(Geom.get_thingauss_geometry(ld + Lmax + 100, 2), pbounds(0.0, 2 * np.pi))
    plm0 = QE_opfilt_iso_p.alm_filter_nlev(args.nlev, transf, (ld, ld)).get_qlms(eblm_dat, eb_wf, qgeo, Lmax, Lmax)[0]
    R = qresp.get_response("p_p", ld, "p", cls_len, cls_len, {"e": fel, "b": fbl}, lmax_qlm=Lmax)[0]
    almxfl(plm0, cli(R) * cpp * cli(cpp + cli(R)), Lmax, True)
    R_unl = qresp.get_response("p_p", ld, "p", cls_unl, cls_unl, {"e": fel_unl, "b": fbl_unl}, lmax_qlm=Lmax)[0]

    lenjob_geo = Geom.get_thingauss_geometry(max(lu, ld) + 300, 3)          # delensalot default: lmax_unl + 300
    ffi = deflection(lenjob_geo, np.zeros(Alm.getsize(Lmax, Lmax), complex), Lmax, numthreads=nth, epsilon=1e-7)
    filt = MAP_opfilt_iso_p.alm_filter_nlev_wl(args.nlev, ffi, transf, (lu, lu), (ld, ld))
    n_apply = [0]
    _apply = filt.apply_alm

    def counted(elm):
        n_apply[0] += 1
        return _apply(elm)

    filt.apply_alm = counted
    chain = [[0, ["diag_cl"], lu, 2048, np.inf, args.cg_tol, cd_solve.tr_cg, cd_solve.cache_mem()]]
    stepper = steps.harmonicbump(Lmax, Lmax, a=0.5, b=0.499, xa=400, xb=1500)
    libdir = tempfile.mkdtemp(prefix="dlensalot_cmp_")
    kw = dict(lib_dir=libdir, h="p", lm_max_dlm=(Lmax, Lmax), dat_maps=eblm_dat, plm0=plm0, pp_h0=R_unl,
              cpp_prior=cpp, cls_filt=cls_unl, ninv_filt=filt, k_geom=filt.ffi.geom, chain_descr=chain,
              stepper=stepper, mf0=np.zeros(Alm.getsize(Lmax, Lmax), complex), cache_wf=False)
    if args.mf == "none":
        itlib = cs_iterator.iterator_cstmf(**kw)
    else:
        filt_mf = {"ee": fel, "bb": fbl} if args.dl_mf_len else {"ee": fel_unl, "bb": fbl_unl}
        mf_resp = qresp.get_mf_resp("p_p", cls_unl, filt_mf, ld, Lmax)[0]
        itlib = cs_iterator.iterator_pertmf(mf_resp=mf_resp, **kw)
    t_setup = time.time() - t0
    d_phis, d_rows = [plm0], []
    t_run = time.time()
    for it in range(1, args.n_iter + 1):
        itlib.chain_descr = [[0, ["diag_cl"], lu, 2048, np.inf, args.cg_tol if it <= 1 else 0.1 * args.cg_tol,
                              cd_solve.tr_cg, cd_solve.cache_mem()]]
        n_apply[0] = 0
        t1 = time.time()
        itlib.iterate(it, "p")
        d_rows.append((n_apply[0], time.time() - t1))
        d_phis.append(itlib.get_hlm(it, "p"))
    t_run = time.time() - t_run
    results["delensalot"] = d_phis
    print(f"\ndelensalot: setup {t_setup:.1f}s, run {t_run:.1f}s (cg tol {args.cg_tol:g}, then x0.1 after it 1)")
    print(f"  it   cg   sec   rho(phi, input) in L bins {bins}")
    for i, p in enumerate(d_phis):
        cg, sec = d_rows[i - 1] if i > 0 else ("", 0.0)
        print(f"  {i:2d} {cg:>4} {sec:6.1f}  " + " ".join(f"{r:6.3f}" for r in binned_rho(p, plm_in)))

if len(results) == 2:
    print(f"\nqebias vs delensalot at the same iteration index (neither run is converged to a common tolerance),"
          f" binned |dphi| / |phi_delensalot| in L bins {bins}")
    n = min(len(results["qebias"]), len(results["delensalot"]))
    for i in range(n):
        print(f"  {i:2d}  " + " ".join(f"{r:6.3f}" for r in frac_diff(results["qebias"][i], results["delensalot"][i])))
    print(f"  qebias last vs delensalot last, rho: "
          + " ".join(f"{r:6.3f}" for r in binned_rho(results["qebias"][-1], results["delensalot"][-1])))
if args.save:
    np.savez(args.save, plm_in=plm_in, **{k: np.array(v) for k, v in results.items()})
