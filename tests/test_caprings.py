"""Preconditioners for a small patch (prec="cap"), between the rings around the pole and on a plane, against dense and transform-based
calculations, and patches away from the pole."""
import warnings

import ducc0
import numpy as np
import pytest

from hiphi import maps, spectra
from hiphi.iterative import CurvedPixelNoise, MAPLensing, PatchPixelNoise, gaussian_beam
from hiphi.iterative.capflat import CapFlatPrecond
from hiphi.iterative.caprings import CapDual, CapRingPrecond
from hiphi.iterative.noise import enclosing_circle

DEG = np.pi / 180


def patch(fields, lmax=100, nside=64, radius=20, depth=30.0, shape=None, full=False):
    """Noise model on the HEALPix rings within radius; shape(theta, phi): relative inverse variance"""
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    g, wp = hb.sht_info(), 4 * np.pi / hb.npix()
    k = np.ones(len(g["theta"]), bool) if full else g["theta"] < radius * DEG
    n = int(g["nphi"][k].sum())
    th, ph = hb.pix2ang(np.arange(n)).T
    w = wp / (depth * DEG / 60) ** 2 * (th < radius * DEG)
    if shape is not None:
        w = w * shape(th, ph)
    beam = gaussian_beam(20.0, lmax, lmin=2)
    kw = dict(ninv_T=2 * w if "T" in fields else None, ninv_P=w if "E" in fields else None, beam_T=beam, beam_P=beam, fields=fields,
              nthreads=1)
    if full:
        return CurvedPixelNoise.healpix(nside, lmax, **kw)
    return CurvedPixelNoise({a: g[a][k] for a in ("theta", "nphi", "phi0", "ringstart")}, lmax, wpix=wp, **kw)


def dense(noise, C):
    """1 + W P B C B^T P^T W, column by column"""
    idx = ["TEB".index(f) for f in noise.fields]
    Cl = C[maps.packed_index(noise.lmax_dat)[0]][:, idx][:, :, idx]
    n, nc = noise.npix, len(idx)
    A = np.empty((nc * n, nc * n))
    for j in range(nc * n):
        x = np.zeros((nc, n))
        x.flat[j] = 1
        a = np.einsum("lij,jl->il", Cl, noise.adj_beam(noise.apply_ninv_sqrt_pix(tuple(x))))
        A[:, j] = np.concatenate(noise.apply_ninv_sqrt_pix(noise.signal_to_data(a))) + x.ravel()
    return A


@pytest.fixture(scope="module")
def spec():
    return spectra.camb_spectra(900)


@pytest.mark.medium
@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_inverse(fields, spec):
    # S/N >> 1, and HEALPix rings that alias orders near the pole
    C = spectra.matrices(spec, 100, response="len")[0]
    N = patch(fields, radius=12, depth=10.0)
    M, A = CapRingPrecond(N, C, fields), dense(N, C)
    inv = np.array([np.concatenate(M.apply_dual_bj(np.split(e, M.nc))) for e in np.eye(len(A))]).T
    w = np.linalg.eigvals(inv @ A)
    assert M.even and M._npol > 0 and np.abs(w - 1).max() < 0.15 and np.abs(inv - inv.T).max() < 1e-6
    # varying depth and a hole; data with the covariance A.  (Orders aliased below eps = 1e-2 are approximate: < 10% as above)
    N = patch(fields, radius=12, depth=60.0, shape=lambda t, p: (1 + 0.5 * np.cos(p) * t / (12 * DEG))
              * (np.hypot(t * np.cos(p) - 0.1, t * np.sin(p)) > 0.02))
    M, A = CapRingPrecond(N, C, fields), dense(N, C)
    M.tol_inner = 1e-4                                        # (the default is looser: test_choice_and_solution)
    r = np.linalg.cholesky(A) @ np.random.default_rng(1).standard_normal(len(A))
    e = np.concatenate(M.apply_dual_bj(np.split(r, M.nc), maxiter_in=300)) - np.linalg.solve(A, r)
    assert not M.even and np.sqrt(e @ A @ e / len(A)) < 0.1


def test_different_noise_of_stokes_parameters(spec):
    # T observed in a smaller area than Q and U, which have correlated noise in its outer part alone
    C = spectra.matrices(spec, 100, response="len")[0]
    N = patch("TEB", radius=12, depth=40.0)
    th = np.repeat(N.geom["theta"], N.geom["nphi"].astype(int))
    N.ninv_T = N.ninv_T * (th < 8 * DEG)
    w = N.ninv_P[0]
    N.ninv_P = (w, 0.8 * w * (th > 8 * DEG), w)
    M, A = CapRingPrecond(N, C, "TEB"), dense(N, C)
    M.tol_inner = 1e-4
    r = np.linalg.cholesky(A) @ np.random.default_rng(1).standard_normal(len(A))
    e = np.concatenate(M.apply_dual_bj(np.split(r, 3), maxiter_in=300)) - np.linalg.solve(A, r)
    assert not M.even and np.sqrt(e @ A @ e / len(A)) < 0.1


def check_solution(noise, a, b, maxiter):
    d, phi = a.simulate(np.random.default_rng(2))
    d = noise.prepare_data(*d)
    for st in (None, a.op.deflection(phi)):
        x, y = (m.wf.solve(st, d, tol=1e-7, maxiter=60, method="dual_fcg") for m in (a, b))
        assert x[3]["converged"] and x[3]["iters"] <= maxiter, x[3]["iters"]
        assert np.abs(x[0] - y[0]).max() < 1e-4 * np.abs(y[0]).max() and abs(x[3]["r_ninv_r"] / y[3]["r_ninv_r"] - 1) < 1e-5
    return d, st, x


KW = dict(Lmax=80, lmax_unl=130, mf="none", nthreads=1, cap=True)


def test_plane(spec):
    # inverse of the covariance of the patch with correlated noise of Q and U and a hole
    C = spectra.matrices(spec, 100, response="len")[0]
    N = patch("EB", radius=8, depth=20.0, shape=lambda t, p: (1 + 0.5 * np.cos(p) * t / (8 * DEG))
              * (np.hypot(t * np.cos(p) - 0.05, t * np.sin(p)) > 0.02))
    w = N.ninv_P[0]
    N.ninv_P = (w, 0.6 * w, 0.7 * w)
    M, A = CapFlatPrecond(N, None, C, "EB"), dense(N, C)
    M.tol = M.tol_many = 1e-3
    r = np.linalg.cholesky(A) @ np.random.default_rng(1).standard_normal(len(A))
    e = np.concatenate(M.apply_dual_bj(np.split(r, 2))) - np.linalg.solve(A, r)
    assert M.inner < 60 and np.sqrt(e @ A @ e / len(A)) < 0.3


def test_choice_and_solution(spec):
    hole = lambda t, p: (np.hypot(t * np.cos(p) - 0.1, t * np.sin(p)) > 0.02) * (1 + 0.4 * np.cos(p))
    sky = patch("EB", depth=5.0, radius=12, shape=hole, full=True)
    rings, sel = sky.observed_rings()
    assert rings.npix < sky.npix / 8 and np.array_equal(rings.ninv_P[0], sky.ninv_P[0][sel]) and sky.observed_rings()[0] is rings
    a = MAPLensing(noise=sky, spec=spec, **KW)
    b = MAPLensing(noise=sky, spec=spec, prec="multigrid", cg_method="dual_fcg", **KW)
    assert a.prec == "cap" and a.cg_method == "dual_fcg" and "on a plane" in a.describe()
    d, st, x = check_solution(sky, a, b, 20)
    z = a.wf.solve(st, d, tol=1e-6, maxiter=100, method="data")             # (another method, for which it is not used)
    assert z[3]["converged"] and np.abs(z[0] - x[0]).max() < 1e-2 * np.abs(x[0]).max()
    y = a.wf.solve(st, d, u0=x[2], tol=1e-6, maxiter=100, method="data")    # (from a solution without the unobserved rings)
    assert y[3]["converged"] and y[3]["iters"] < z[3]["iters"]
    # the filter of the quadratic estimate shares the preconditioner for phi = 0
    assert a.wf_qe._get_cap_prec() is a.wf._get_cap_prec()
    # with matrices between the rings
    a.wf._ring_unl_cache = a.wf._ring_len_cache = None
    a.wf._ring_unl_cache = CapRingPrecond(rings, a.wf._Clen_arr, "EB")
    check_solution(sky, a, b, 15)
    # for the temperature, and for high S/N at lmax in a large patch where the plane is not accurate enough
    for N in patch("T", depth=20.0), patch("EB", depth=5.0):
        assert "between the rings" in MAPLensing(noise=N, spec=spec, **KW).describe()


@pytest.mark.medium
def test_square_patch(spec):
    shape = lambda t, p: np.maximum(np.abs(np.cos(p)), np.abs(np.sin(p))) * t < 8 * DEG
    for f, depth, its in ("EB", 5.0, 30), ("TEB", 30.0, 50):
        square = patch(f, depth=depth, shape=shape)
        a = MAPLensing(noise=square, spec=spec, **KW)
        assert a.prec == "cap" and "on a plane" in a.describe()
        check_solution(square, a, MAPLensing(noise=square, spec=spec, prec="multigrid", cg_method="dual_fcg", **KW), its)


def test_plane_with_curl(spec):
    # the lensing of the preconditioner is that of the operator, also for a curl potential
    N = patch("EB", depth=5.0, radius=8)
    a = MAPLensing(noise=N, spec=spec, **KW)
    rng = np.random.default_rng(3)
    big = np.zeros((81, 3, 3))
    big[2:, 0, 0] = 30 * spec["pp"][2:81]
    phi, Omega = (maps.gaussian_alm(big, rng=rng)[0] for i in range(2))
    r = tuple(rng.standard_normal((2, N.npix)) * (N.ninv_P[0] > 0))
    exact = [CapDual(a.wf, a.wf._get_cap_prec(), a.op.deflection(phi, o)) for o in (Omega, 0 * Omega)]
    size = lambda x: np.linalg.norm(np.stack(x))
    err = []
    for D in exact:
        D.plane.tol = D.plane.tol_many = 1e-3
        err.append(size(np.subtract(exact[0].A(D.M(r)), r)) / size(r))
    assert err[0] < 0.3 * err[1], err


@pytest.mark.medium
def test_patch_away_from_the_pole(spec):
    hb = ducc0.healpix.Healpix_Base(64, "RING")
    v = hb.pix2vec(np.arange(hb.npix()))
    c = np.array([-np.sin(50 * DEG), 0, np.cos(50 * DEG)])
    w = 1e4 * (v @ c > np.cos(8 * DEG)) * (1 + v[:, 1])
    beam = gaussian_beam(20.0, 100, lmin=2)
    N = CurvedPixelNoise.healpix(64, 100, ninv_T=w / 100, ninv_P=(w, 0.3 * w, 2 * w), beam_T=beam, beam_P=beam, fields="TEB", nthreads=1)
    with pytest.warns(UserWarning, match="circle of [78].. degrees .* longitude 1[78].*latitude [34].*at_pole"):
        MAPLensing(noise=N, spec=spec, **KW)
    P = N.at_pole()
    assert P.npix == np.sum(w > 0) and P.angles()[0].max() < 8.2 * DEG
    # the transforms, with Q and U for the original meridians
    C = spectra.matrices(spec, 100, response="len")[0]
    x = maps.gaussian_alm(C, rng=1)
    a, b = N.signal_to_data(np.stack(x)), P.signal_to_data(np.stack([P.to_patch(y) for y in x]))
    assert all(np.abs(p[P.sel] - q).max() < 1e-6 * np.abs(q).max() for p, q in zip(a, b))
    back = N.adj_beam([np.bincount(P.sel, q, N.npix) for q in b])
    assert np.abs(np.stack([P.to_sky(y) for y in P.adj_beam(b)]) - back).max() < 1e-6 * np.abs(back).max()
    # the same from the positions of the pixels
    Q = PatchPixelNoise(*N.angles(), 100, w / 100, (w, 0.3 * w, 2 * w), beam, beam, wpix=N.wpix, nthreads=1, centre=P.centre)
    assert np.allclose(np.stack(Q.signal_to_data(np.stack(x))), np.stack(P.signal_to_data(np.stack(x))), atol=1e-6)
    # reconstruction from the original maps, with two choices of the point at the pole
    N = CurvedPixelNoise.healpix(64, 100, ninv_P=(w, 0.3 * w, 2 * w), beam_P=beam, fields="EB", nthreads=1)
    P, P2 = N.at_pole(), N.at_pole((P.centre[0] + 0.1, P.centre[1] - 0.05))
    d = N.signal_to_data(maps.gaussian_alm(C, rng=1)[1:])
    d = [None] + [x + y for x, y in zip(d, N.simulate_noise(4))]
    u = []
    for p in P, P2:
        mp = MAPLensing(noise=p, spec=spec, **KW)
        assert mp.prec == "cap"
        u.append(p.to_sky(mp.run(*d, n_iter=2, cg_tol=1e-6).phi[-1]))
    diff = maps.alm_power(u[1] - u[0]), maps.alm_power(u[0])
    assert np.sum(diff[0][10:]) < 1e-2 * np.sum(diff[1][10:]), diff[0] / diff[1]
    # data drawn for the observed pixels alone
    d, phi = mp.simulate(np.random.default_rng(2))
    assert len(d[1]) == P.npix and np.array_equal(P.prepare_data(*d)[1], d[2])
    with pytest.raises(ValueError, match="PatchPixelNoise needs"):
        MAPLensing(noise=P, spec=spec, **dict(KW, prec="multigrid"))


def test_mean_field_of_patch(spec):
    # the default (Monte Carlo) mean field, and the same patch at the pole without a change of frame
    N = patch("EB", depth=20.0, radius=10, full=True)
    kw = dict(KW, mf="hybrid")
    a, b = (MAPLensing(noise=n, spec=spec, **kw) for n in (N, N.at_pole((0.0, np.pi / 2))))
    d, _ = a.simulate(np.random.default_rng(3))
    x, y = (m.run(*d, n_iter=2, cg_tol=1e-6, mf_sims=2).phi[-1] for m in (a, b))
    z = MAPLensing(noise=N, spec=spec, **KW).run(*d, n_iter=2, cg_tol=1e-6).phi[-1]
    size = lambda p: np.sqrt(np.sum(maps.alm_power(p)[2:]))
    assert size(x - y) < 1e-3 * size(x) < size(x - z)


def test_enclosing_circle():
    # half of a disc: the centre is that of its diameter, not the mean of the points
    x = np.linspace(-1, 1, 201) * 10 * DEG
    x, y = (a.ravel() for a in np.meshgrid(x, x[100:]))
    k = np.hypot(x, y) <= 10 * DEG
    lon, lat, r = enclosing_circle(np.pi / 2 - y[k], x[k])
    assert np.hypot(lon, lat) < 1 * DEG and abs(r - 10 * DEG) < 0.3 * DEG


def test_very_small_patch(spec):
    # 1 deg^2, with the data-space equation from the lensing of the full sky
    from hiphi.iterative import CurvedLensingOp
    N = patch("EB", lmax=500, nside=256, radius=0.6, depth=5.0)
    beam = gaussian_beam(2.0, 500, lmin=2)
    N = CurvedPixelNoise(N.geom, 500, ninv_P=N.ninv_P[0], beam_P=beam, fields="EB", wpix=N.wpix, nthreads=1)
    a = MAPLensing(noise=N, spec=spec, Lmax=500, lmax_unl=700, mf="none", nthreads=1, cap=True)
    assert a.prec == "cap" and N.npix < 30
    d, phi = a.simulate(np.random.default_rng(4))
    d = N.prepare_data(q=d[1], u=d[2])
    _, _, u, info = a.wf.solve(a.op.deflection(phi), d, tol=1e-7, maxiter=60, method="dual_fcg")
    assert info["converged"] and info["iters"] <= 12
    full = CurvedLensingOp(500, 700, band=1700, nthreads=1)
    st, y = full.deflection(phi), u._dual_y
    e, b = N.adj_beam(N.apply_ninv_sqrt_pix(y))
    e, b = full.forward(st, None, *a.wf.C(np.stack(full.adjoint(st, None, e, b)[1:])))[1:]
    r = [p + q - s for p, q, s in zip(y, N.apply_ninv_sqrt_pix(N.signal_to_data(np.stack([e, b]))), N.apply_ninv_sqrt_pix(d))]
    # a solution with this residual differs by much less than the noise
    assert N.pix_dot(r, r) < 1e-3 * 2 * N.npix < N.pix_dot(y, y)


def test_enclosing_circle_lopsided_and_poles():
    # Dense cluster + distant outlier: must not discard the cluster
    rng = np.random.default_rng(7)
    th = np.concatenate([rng.uniform(0, 1 * DEG, 1000), [20 * DEG]])
    ph = np.concatenate([rng.uniform(0, 2 * np.pi, 1000), [0.0]])
    lon, lat, r = enclosing_circle(th, ph)
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    c = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    actual_r = float(np.arccos(np.clip((c @ v).min(), -1.0, 1.0)))
    assert abs(r - actual_r) < 1e-6 and actual_r < 11 * DEG
    # North pole, south pole, single point: finite (no NaN from arcsin) and zero radius
    for th_p, ph_p in (([0.0, 0.0], [0.0, 1.0]), ([np.pi, np.pi], [0.0, 2.0]), ([0.4], [1.2])):
        lon, lat, r = enclosing_circle(th_p, ph_p)
        assert np.isfinite(lon) and np.isfinite(lat) and r < 1e-12


def test_noisy_patch_capflat_and_zero_deflection(spec):
    # Very noisy patch where signal_to_noise drops below snr_min at low l must not blow up the box or crash CapTransform
    hb = ducc0.healpix.Healpix_Base(64, "RING")
    th = hb.pix2ang(np.arange(hb.npix()))[:, 0]
    wp = 4 * np.pi / hb.npix()
    beam = gaussian_beam(10.0, 100, lmin=2)
    for depth in (200.0, 1000.0):
        w = np.where(th < 10 * DEG, wp / (depth * DEG / 60) ** 2, 0.0)
        P = CurvedPixelNoise.healpix(64, 100, ninv_P=w, beam_P=beam, fields="EB", nthreads=1).at_pole()
        mp = MAPLensing(noise=P, spec=spec, **KW)
        M = mp.wf._get_cap_prec()
        assert isinstance(M, CapFlatPrecond) and M.box < np.radians(50.0)
        d, _ = mp.simulate(np.random.default_rng(1))
        res = mp.run(*d, n_iter=2, cg_tol=1e-5)
        assert all(i["cg_converged"] for i in res.info)
    # _deflection at lphi = 0 / is_zero returns zeros without crashing
    st0 = mp.op.deflection(np.zeros(1, complex))
    assert np.all(M.with_lensing(mp.wf._C_arr, mp.wf._Clen_arr, st0)._deflection(st0) == 0.0)


def test_patch_poles_pickle_and_api(spec):
    import pickle
    import warnings
    lmax = 60
    beam = gaussian_beam(30.0, lmax, lmin=2)
    C = spectra.matrices(spec, lmax, response="len")[0]
    x = maps.gaussian_alm(C, rng=1)
    hb = ducc0.healpix.Healpix_Base(32, "RING")
    v = hb.pix2vec(np.arange(hb.npix()))
    for lon_deg, lat_deg in ((0.0, -90.0), (0.0, 90.0), (180.0, 0.0)):
        c = np.array([np.cos(lat_deg * DEG) * np.cos(lon_deg * DEG),
                      np.cos(lat_deg * DEG) * np.sin(lon_deg * DEG), np.sin(lat_deg * DEG)])
        w = 1e3 * (v @ c > np.cos(10 * DEG))
        N = CurvedPixelNoise.healpix(32, lmax, ninv_T=w, ninv_P=w, beam_T=beam, beam_P=beam, fields="TEB", nthreads=1)
        P = N.at_pole()
        a, b = N.signal_to_data(np.stack(x)), P.signal_to_data(np.stack([P.to_patch(y) for y in x]))
        assert all(np.abs(p[P.sel] - q).max() < 1e-6 * np.abs(q).max() for p, q in zip(a, b))
    # Cap ring geometry should not emit spurious coarse-pixel warning when angular resolution is adequate
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        Ncap = patch("EB", lmax=100, nside=64, radius=12)
    assert not any("too coarse" in str(w.message) for w in rec)
    # Pickling works after cap preconditioner caches are populated
    P = Ncap.at_pole()
    mp_n = MAPLensing(noise=Ncap, spec=spec, **KW)
    mp_p = MAPLensing(noise=P, spec=spec, **KW)
    mp_n.wf._get_cap_prec()
    mp_p.wf._get_cap_prec()
    for obj in (Ncap, P):
        rt = pickle.loads(pickle.dumps(obj))
        assert rt.npix == obj.npix and rt.lmax_dat == obj.lmax_dat
    # cap=False explicitly raises on PatchPixelNoise; omitting cap defaults to cap=True
    with pytest.raises(ValueError, match="PatchPixelNoise requires cap"):
        MAPLensing(noise=P, spec=spec, cap=False, Lmax=80, lmax_unl=130, mf="none", nthreads=1)
    assert isinstance(MAPLensing(noise=P, spec=spec, Lmax=80, lmax_unl=130, mf="none", nthreads=1).op, type(mp_p.op))
    # Off-center PatchPixelNoise warns without telling the user to call at_pole()
    P_off = Ncap.at_pole((0.0, np.pi / 2 - 6 * DEG))
    with pytest.warns(UserWarning, match="omit centre") as wrec:
        MAPLensing(noise=P_off, spec=spec, **KW)
    assert not any("noise=noise.at_pole()" in str(w.message) for w in wrec)


def test_cap_parallel_batch_and_curl(spec):
    # Parallel solve_zero_batch (nthreads=2) matches sequential solve for both CapFlatPrecond and CapRingPrecond
    for mode in ("plane", "rings"):
        N = patch("EB" if mode == "plane" else "T", lmax=80, nside=64, radius=10, depth=10.0)
        N.nthreads = 2
        noise = N.at_pole() if mode == "plane" else N
        mp = MAPLensing(noise=noise, spec=spec, Lmax=80, lmax_unl=110, mf="hybrid",
                        curl=(mode == "plane"), nthreads=2, cap=True)
        assert mp.wf.can_batch_zero("dual_fcg")
        ds = [noise.prepare_data(*mp.simulate(np.random.default_rng(i))[0]) for i in range(4)]
        batched = mp.wf.solve_zero_batch(ds, is_harm_signal=False, tol=1e-6, maxiter=80, method="dual_fcg")
        for d, (xw_b, xb_b, _, info_b) in zip(ds, batched):
            xw_s, xb_s, _, info_s = mp.wf.solve(None, d, tol=1e-6, maxiter=80, method="dual_fcg")
            assert info_b["converged"] and info_s["converged"]
            assert np.max(np.abs(xw_b - xw_s)) < 1e-4 * np.max(np.abs(xw_s))
            assert np.max(np.abs(xb_b - xb_s)) < 1e-4 * np.max(np.abs(xb_s))
        if mode == "plane":
            mp.wf._get_cap_plane_unl(mp.wf._get_cap_prec()).apply_dual_bj = lambda r: tuple(-a for a in r)      # fails: the other one is used
            xw = mp.wf.solve_zero_batch(ds, tol=1e-6, maxiter=80, method="dual_fcg")
            assert all(x[3]["converged"] and np.allclose(x[0], y[0], atol=1e-4 * np.abs(y[0]).max()) for x, y in zip(xw, batched))
            mp = MAPLensing(noise=noise, spec=spec, Lmax=80, lmax_unl=110, mf="hybrid", curl=True, nthreads=2, cap=True)
            res = mp.run(*mp.simulate(np.random.default_rng(9))[0], n_iter=2, mf_sims=4, cg_tol=1e-5)
            assert res.Omega is not None and len(res.Omega) == len(res.phi)
            assert res.b_template().shape == mp.wf.unstack(res.xbar)[1].shape
            assert res.delensed_curl().shape == res.phi[-1].shape


def test_coarse_rings_and_shared_plane(spec):
    # rings with too few points near the equator are too coarse, however fine they are near the poles
    g = maps.GLGrid(200, 0)
    geom = dict(g.geom, nphi=np.full(g.nring, 60, np.uint64), ringstart=np.arange(g.nring, dtype=np.uint64) * 60)
    with pytest.warns(RuntimeWarning, match="too coarse"):
        CurvedPixelNoise(geom, 100, ninv_T=np.ones(60 * g.nring), beam_T=np.ones(101), fields="T", wpix=4 * np.pi / (60 * g.nring))
    # single ring at the exact pole (sin(theta) == 0) does not crash or emit a spurious coarse-ring warning
    pole = dict(theta=np.array([0.0]), phi0=np.array([0.0]), nphi=np.array([1], np.uint64), ringstart=np.array([0], np.uint64))
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        CurvedPixelNoise(pole, 10, ninv_T=np.array([1.0]), beam_T=np.ones(11), fields="T", wpix=1.0)
    assert not any("too coarse" in str(w.message) for w in wrec)
    # filters with other unlensed or lensed spectra can share the preconditioner for phi = 0, not stale lensing tables
    mp = MAPLensing(noise=patch("EB", depth=10.0).at_pole(), spec=spec, **dict(KW, prec="cap"))
    M, C, Clen, st = mp.wf._get_cap_prec(), mp.wf._C_arr, mp.wf._Clen_arr, mp.op.deflection(mp.simulate(1)[1])
    r = [np.random.default_rng(i).standard_normal(M.noise.npix) for i in (1, 2)]
    new = lambda c, cl=Clen: CapFlatPrecond(M.noise, c, cl, "EB", st).apply_dual_bj(r)
    for c in (C, 2 * C, C):
        a, b = M.with_lensing(c, Clen, st).apply_dual_bj(r), new(c)
        assert all(np.allclose(p, q, rtol=0, atol=1e-4 * np.abs(q).max()) for p, q in zip(a, b))
    assert max(np.abs(p - q).max() for p, q in zip(new(C), new(2 * C))) > 1e-2
    M5 = M.with_lensing(C, 5 * Clen, st)
    F5 = CapFlatPrecond(M.noise, C, 5 * Clen, "EB", st)
    assert all(np.allclose(M5.Z[k], F5.Z[k], rtol=1e-6, atol=0) for k in F5.Z)
    # apply_dual_bj stays scale-invariant far outside float32 squared range
    ref = M.apply_dual_bj(r)
    for sc in (1e-25, 1e25):
        got = M.apply_dual_bj([a * sc for a in r])
        assert all(np.allclose(p / sc, q, rtol=0, atol=1e-5 * np.abs(q).max()) for p, q in zip(got, ref))
    assert all(np.all(p == 0.0) for p in M.apply_dual_bj([np.zeros_like(a) for a in r]))


def test_failed_preconditioner_is_not_convergence(spec):
    # a preconditioner that returns zero or NaN for a residual that is not zero
    from hiphi.iterative.cgsolvers import _solve_dual_fcg, _solve_dual_pcg
    N = patch("T", depth=10.0)
    b = (np.random.default_rng(1).standard_normal(N.npix),)
    diag = np.linspace(1.0, 10.0, N.npix)
    A = lambda y: tuple(diag * a for a in y)
    for bad in (0.0, np.nan, -1.0):
        M_bad = lambda r, bad=bad: tuple(bad * a for a in r)
        assert not _solve_dual_fcg(A, M_bad, b, N)[3][-1] <= 1e-6
        assert not _solve_dual_fcg(A, M_bad, b, N, y0=b, bnorm_cached=1.0)[3][-1] <= 1e-6
        assert not _solve_dual_pcg(A, M_bad, b, N)[3][-1] <= 1e-6
        assert not _solve_dual_pcg(A, M_bad, b, N, y0=b)[3][-1] <= 1e-6
        # preconditioner works on the first call (b), then fails on the next residual
        for solver in (_solve_dual_fcg, _solve_dual_pcg):
            scale = iter([1.0] + [bad] * 300)
            assert not solver(A, lambda r: tuple(a * next(scale) for a in r), b, N)[3][-1] <= 1e-6
    assert _solve_dual_fcg(A, lambda r: r, b, N)[3][-1] <= 1e-6
    assert _solve_dual_pcg(A, lambda r: r, b, N)[3][-1] <= 1e-6


def test_capring_masked_projection_and_zero_rz(spec):
    """CapRingPrecond leaves unobserved pixels unchanged, stays SPD, and falls back to identity if rz0 == 0."""
    rng = np.random.default_rng(17)
    lmax = 80
    C = spectra.matrices(spec, lmax, response="len")[0]
    beam = gaussian_beam(10.0, lmax, lmin=2)
    # Square patch inside a polar cap: corners are unobserved on partially observed rings
    N0 = patch("EB", lmax=lmax, nside=64, radius=10, depth=15.0)
    th = np.repeat(N0.geom["theta"], N0.geom["nphi"].astype(int))
    ph = np.concatenate([p0 + 2 * np.pi * np.arange(n) / n for p0, n in zip(N0.geom["phi0"], N0.geom["nphi"])])
    inside = (np.abs(th * np.cos(ph)) < 7 * DEG) & (np.abs(th * np.sin(ph)) < 7 * DEG)
    # Rank-1 Q-only on a subset + masked corners
    w_q = np.where(inside, N0.ninv_P[0], 0.0)
    w_u = np.where(inside & (th > 3 * DEG), N0.ninv_P[2], 0.0)
    N = CurvedPixelNoise(N0.geom, lmax, ninv_P=(w_q, w_u), beam_P=beam, fields="EB", wpix=N0.wpix, nthreads=1)
    M = CapRingPrecond(N, C, "EB")
    assert not M.even and np.any(~M._obs)
    r = tuple(rng.standard_normal(N.npix) for _ in range(2))
    out = M.apply_dual_bj(r, maxiter_in=80)
    assert M.inner <= 15
    for c in range(2):
        np.testing.assert_array_equal(out[c][~M._obs[c]], r[c][~M._obs[c]])
    # Symmetry and strict positivity on a vector supported on both observed and unobserved pixels
    r2 = tuple(rng.standard_normal(N.npix) for _ in range(2))
    out2 = M.apply_dual_bj(r2, maxiter_in=80)
    assert N.pix_dot(r, out) > 0
    assert abs(N.pix_dot(r, out2) - N.pix_dot(r2, out)) < 1e-2 * abs(N.pix_dot(r, out))
    # rz0 == 0 on nonzero observed r falls back to identity in both CapRingPrecond and CapFlatPrecond
    M.solve = lambda x: np.zeros_like(x)
    out_z = M.apply_dual_bj(r)
    for a, b in zip(out_z, r):
        np.testing.assert_array_equal(a, b)
    F = CapFlatPrecond(N, C, C, "EB")
    F._M = lambda x: [None if a is None else np.zeros_like(a) for a in x]
    out_f = F.apply_dual_bj(r)
    for a, b in zip(out_f, r):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
