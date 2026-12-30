"""Convenience API: two-sky (symmetrized) map-level estimators, None and over-long inputs, the curved-sky simulation
helpers, Reconstruction.normalize, Experiment noise options, and keyword handling of the N1 wrappers."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import hiphi
from hiphi import estimators as es
from hiphi import maps
from hiphi.flatsky.maps import qe_flat


def _toy(lmax, field="lens", fields="TEB"):
    l = np.arange(lmax + 1.0)
    Cw = es.teb_matrix(lmax, TT=1e3 / (l + 10) ** 1.5, EE=30 / (l + 20) ** 1.2, BB=3 / (l + 20),
                       TE=10 / (l + 15) ** 1.3)
    F = np.linalg.inv(Cw[2:] + 0.1 * np.eye(3) * Cw[2:, :1, :1])
    F = np.concatenate([np.zeros((2, 3, 3)), F])
    if fields == "T":
        F = F * np.eye(3)                       # (the joint filter would bring E into the temperature legs)
    return Cw, es.quadratic(lmax, Cw, F, field=field, fields=fields)


@pytest.mark.parametrize("field", ["lens", "amp"])
def test_qe_alm_two_skies(field, lmax=24):
    Cw, est = _toy(lmax, field)
    X = maps.gaussian_alm(Cw, rng=1)
    Y = maps.gaussian_alm(Cw, rng=2)
    S = tuple(a + b for a, b in zip(X, Y))
    qx, qy, qs = (maps.qe_alm(est, *f) for f in (X, Y, S))
    qxy = maps.qe_alm(est, *X, fields2=Y)
    assert np.allclose(qxy, (qs - qx - qy) / 2, rtol=0, atol=1e-12 * np.abs(qs).max())
    assert np.allclose(maps.qe_alm(est, *X, fields2=X), qx, rtol=0, atol=1e-13 * np.abs(qx).max())
    # None for an unused field, and inputs to a larger lmax truncated
    _, eT = _toy(lmax, field, "T")
    big = maps.gaussian_alm(np.pad(Cw, ((0, 8), (0, 0), (0, 0)), mode="edge"), rng=3)
    a = maps.qe_alm(eT, big[0], None, None)
    b = maps.qe_alm(eT, maps.truncate_alm(big[0], lmax), 0 * X[1], 0 * X[2])
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="lmax"):
        maps.qe_alm(eT, maps.truncate_alm(big[0], lmax - 1), None, None)
    # a field that the estimator uses must be given
    with pytest.raises(ValueError, match="uses the field elm"):
        maps.qe_alm(est, X[0], None, None)
    with pytest.raises(ValueError, match="uses the field blm"):
        maps.qe_alm(est, *X, fields2=(Y[0], Y[1], None))
    bad = np.array(Cw)
    bad[:, 0, 1] = bad[:, 1, 0] = 1.1 * np.sqrt(bad[:, 0, 0] * bad[:, 1, 1])
    with pytest.raises(ValueError, match="non-negative definite"):
        maps.gaussian_alm(bad)


def test_qe_flat_two_skies(n=24, lmax=40):
    rng = np.random.default_rng(7)
    box = 2 * np.pi * n / (2.2 * lmax)
    _, est = _toy(lmax)
    X = [rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(3)]
    Y = [rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(3)]
    qx, qy = qe_flat(est, *X, box), qe_flat(est, *Y, box)
    qs = qe_flat(est, *[a + b for a, b in zip(X, Y)], box)
    qxy = qe_flat(est, *X, box, fields2=Y)
    assert np.allclose(qxy, (qs - qx - qy) / 2, rtol=0, atol=1e-12 * np.abs(qs).max())
    _, eT = _toy(lmax, "lens", "T")
    assert np.array_equal(qe_flat(eT, X[0], None, None, box), qe_flat(eT, X[0], 0 * X[0], 0 * X[0], box))


def test_alm_helpers(lmax=200):
    Cw, _ = _toy(lmax)
    t, e, b = maps.gaussian_alm(Cw, rng=0)
    assert maps.alm_lmax(t) == lmax
    full = maps.full_from_packed(t, lmax)
    assert np.allclose(maps.packed_from_full(full), t)
    assert np.allclose(maps.alm_power(full), maps.alm_power(t))
    assert np.allclose(maps.alm_power(maps.full_from_packed(e, lmax), full), maps.alm_power(e, t))
    # mode-weighted power over all multipoles (about 4e4 modes)
    w = 2 * np.arange(lmax + 1.0) + 1
    for (x, y), (i, j) in (((t, t), (0, 0)), ((e, e), (1, 1)), ((b, b), (2, 2)), ((t, e), (0, 1))):
        Cij = Cw[2:, i, j]
        est = np.sum(w[2:] * maps.alm_power(x, y)[2:] * Cij) / np.sum(w[2:] * Cij ** 2)
        sig = np.sqrt(np.sum(w[2:] * Cij ** 2 * (Cw[2:, i, i] * Cw[2:, j, j] + Cij ** 2))) / np.sum(w[2:] * Cij ** 2)
        assert abs(est - 1) < 4 * sig


def test_experiment_options():
    exp = hiphi.Experiment(delta_T=6, fwhm=1.4, lmax_T=500, lmax_P=500)
    NT, NP = exp.noise()
    same = hiphi.Experiment(delta_T=99, fwhm=1.4, lmax_T=500, lmax_P=500, N_T=NT, N_P=NP)
    assert np.array_equal(same.noise()[0], NT) and np.array_equal(same.noise()[1], NP)
    assert hash(same) == hash(hiphi.Experiment(delta_T=99, fwhm=1.4, lmax_T=500, lmax_P=500, N_T=NT, N_P=NP))
    with pytest.raises(ValueError, match="ends at"):
        same.noise(600)
    C = np.ones((501, 3, 3)) * np.eye(3)
    F = hiphi.inverse_filter(C, 30, 500, 500, joint=False, lmin_P=10)
    assert F[29, 0, 0] == 0 and F[29, 1, 1] == 1 and F[9, 1, 1] == 0 and F[30, 0, 0] == 1
    F0 = hiphi.inverse_filter(C, 0, 500, 500)
    assert np.all(F0[:2] == 0)          # the monopole and dipole are never used


def test_reconstruction_normalize_and_wrappers():
    pytest.importorskip("camb")
    exp = hiphi.Experiment(delta_T=6, fwhm=1.4, lmin=2, lmax_T=300, lmax_P=300)
    rec = hiphi.Reconstruction(exp, "T")
    xbar = np.ones((rec.Lmax + 1, 3))
    k = rec.normalize(xbar, "kappa")
    L = np.arange(rec.Lmax + 1)
    R = rec.response()
    assert np.allclose(k[10], L[10] * 11 / 2 / R[10])
    assert np.all(k[0] == 0)
    # beta_max / rk name the upper tier's angles of LensingBiases.N1u
    a = rec.hybrid.N1u(rec.clpp, beta_hi=np.radians(20), rk_hi=np.radians(10), Lmax=60, Lswitch=0)
    b = rec.hybrid.N1u(rec.clpp, beta_max=np.radians(20), rk=np.radians(10), Lmax=60, Lswitch=0)
    assert np.array_equal(a, b)
    # Lmax beyond the reconstruction's is clamped also for the flat sky
    assert len(rec.N1(flat=True, Lmax=rec.Lmax + 50, Lswitch=0)) == rec.Lmax + 1
    with pytest.raises(ValueError, match="integers"):
        rec.N2([50.7])


def test_noise_fields_and_alm_power_slices():
    NT = hiphi.spectra.white_noise(6.0, 1.4, 300)
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmax_T=300, lmax_P=200, N_T=NT, N_P=NT[:201])
    nT, nP = exp.noise(300, fields="T")
    assert np.array_equal(nT, NT) and len(nP) == 301
    with pytest.raises(ValueError, match="noise"):
        exp.noise(300)
    a = maps.full_from_packed(maps.gaussian_alm(np.ones((21, 3, 3)) * np.eye(3), rng=0)[0], 20)
    assert np.allclose(maps.alm_power(a[:10]), maps.alm_power(a)[:10])


@pytest.mark.parametrize("field,pairs,zero", [("rot", "EE", (0, 1)), ("amp", "EB", (0,)), ("rot", "TE", (0,))])
def test_parity_forbidden_low_L_responses(field, pairs, zero, lmax=30):
    """Responses that vanish by parity at L = 0, 1 are exactly zero (not quadrature roundoff, which made the
    normalized N0 huge)."""
    from hiphi.fullsky import FullSkyBiases
    Cw, _ = _toy(lmax)
    F = np.linalg.inv(Cw[2:] + 0.1 * np.eye(3) * Cw[2:, :1, :1])
    F = np.concatenate([np.zeros((2, 3, 3)), F])
    est = es.quadratic(lmax, Cw, F, field, "TEB", pairs)
    R = FullSkyBiases(est, est, Cw + 0.1 * np.eye(3) * Cw[:, :1, :1], Cw, 2 * lmax, Clen=Cw).response(field=field)
    for L in zero:
        assert R[L] == 0
    assert abs(R[2]) > 0


def test_qe_alm_packed_and_conjugate_exact(lmax=30, Lmax=40):
    """Packed-layout filtering and conjugate-leg / V_- = conj(V_+) SHT halving in maps.qe_alm agree to rounding with
    the direct full-layout spin_components + GLGrid.synth/coeffs evaluation (including perp_weights, curl, fields2,
    and a general complex estimator)."""
    Cw, _ = _toy(lmax)
    Ctot = Cw + 0.1 * np.eye(3) * Cw[:, :1, :1]
    F = es.inverse_filter(Ctot, 2, lmax, lmax, joint=True)
    Cperp = np.zeros_like(Cw)
    Cperp[:, 1, 2] = Cperp[:, 2, 1] = 0.05 * Cw[:, 1, 1]
    Cperp[:, 0, 2] = Cperp[:, 2, 0] = 0.05 * Cw[:, 0, 1]
    grid = maps.GLGrid(2 * lmax + Lmax, Lmax)
    sky1 = maps.gaussian_alm(Ctot, rng=31)
    sky2 = maps.gaussian_alm(Ctot, rng=32)

    def ref_qe(e, s1, s2=None):
        Xs = [maps.spin_components(e, *s1)] + ([maps.spin_components(e, *s2)] if s2 is not None else [])

        def lmap(leg, i=0):
            if not leg.w:
                return np.zeros(grid.wpix.shape, complex)
            return grid.synth(sum(np.asarray(w)[:lmax + 1, None] * Xs[i][c] for c, w in leg.w.items()), leg.s)
        out = np.zeros((Lmax + 1, 2 * Lmax + 1), complex)
        for t in e.terms:
            h = np.pad(np.asarray(t.h)[:Lmax + 1], (0, max(0, Lmax + 1 - len(t.h))))
            p = lmap(t.A) * lmap(t.B) if len(Xs) == 1 else 0.5 * (lmap(t.A, 0) * lmap(t.B, 1) + lmap(t.A, 1) * lmap(t.B, 0))
            out += h[:, None] * grid.coeffs(p, t.S, Lmax)
        return out

    est_lens = es.quadratic(lmax, Cw, F, "lens", "TEB", Lmax=Lmax, Cperp=Cperp)
    est_curl = es.quadratic(lmax, Cw, F, "curl", "TEB", Lmax=Lmax, Cperp=Cperp)
    est_tau = es.quadratic(lmax, Cw, F, "tau", "TEB", Lmax=Lmax)
    est_rot = es.quadratic(lmax, Cw, F, "rot", "EB", Lmax=Lmax)
    for e, s2 in ((est_lens, None), (est_curl, None), (est_tau, None), (est_rot, None), (est_lens, sky2)):
        got = maps.qe_alm(e, *sky1, Lmax=Lmax, grid=grid, fields2=s2)
        ref = ref_qe(e, sky1, s2)
        assert np.allclose(got, ref, rtol=0, atol=1e-13 * np.abs(ref).max())
    both = maps.qe_alm([est_lens, est_curl], *sky1, Lmax=Lmax, grid=grid)
    assert np.allclose(both[0], ref_qe(est_lens, sky1), rtol=0, atol=1e-13 * np.abs(both[0]).max())
    assert np.allclose(both[1], ref_qe(est_curl, sky1), rtol=0, atol=1e-13 * np.abs(both[1]).max())


def test_kernel_library_freshness(tmp_path, monkeypatch):
    """The loader of the C kernels uses the installed extension only when it was built from the present source."""
    import importlib

    import hiphi.fullsky._clib as cl
    from hiphi.fullsky._clib import library
    monkeypatch.setattr(cl, "compile_kernels", lambda src, quiet=False: "compiled")
    assert library("hiphi.fullsky._no_such_module", cl.__file__) == "compiled"
    src = os.path.join(os.path.dirname(cl.__file__), "_smaps.c")
    try:
        built = importlib.import_module("hiphi.fullsky._smaps").__file__
    except ImportError:
        pytest.skip("the extension module is not built")
    edited = tmp_path / "_smaps.c"
    edited.write_bytes(Path(src).read_bytes() + b"\n/* edited */\n")
    assert library("hiphi.fullsky._smaps", str(edited)) == "compiled"
    assert library("hiphi.fullsky._smaps", str(tmp_path / "missing.c")) == built
    assert library("hiphi.fullsky._smaps", src) in (built, "compiled")

    def fail(src, quiet=False):
        raise OSError("no compiler")
    monkeypatch.setattr(cl, "compile_kernels", fail)
    with pytest.raises(ImportError, match="out of date"):       # (its functions may have other arguments)
        library("hiphi.fullsky._smaps", str(edited))
    assert library("hiphi.fullsky._smaps", str(tmp_path / "missing.c")) == built


def test_kernel_library_cpu(tmp_path, monkeypatch):
    """A build for instructions that the CPU does not have is not used."""
    import ctypes
    import hashlib
    import types

    import hiphi.fullsky._clib as cl
    src = tmp_path / "_smaps.c"
    src.write_bytes(b"x")
    tag = hashlib.sha1(b"x").hexdigest().encode()

    class Build:
        def __init__(self, ok):
            self.hiphi_src_hash = type("F", (), {"__call__": lambda self: tag})()
            self.hiphi_cpu_ok = lambda: ok
    monkeypatch.setattr(cl, "compile_kernels", lambda src, quiet=False: "compiled")
    for ok, used in ((1, "built"), (0, "compiled")):
        monkeypatch.setattr(cl, "importlib", types.SimpleNamespace(
            import_module=lambda name: types.SimpleNamespace(__file__="built")))
        monkeypatch.setattr(cl, "ctypes", types.SimpleNamespace(CDLL=lambda path, ok=ok: Build(ok), c_char_p=ctypes.c_char_p))
        assert cl.library("m", str(src)) == used


def test_kernels_in_ending_threads():
    """Threads that have called an OpenMP kernel can end (a crash with the static libraries of some gcc on Windows)."""
    code = """if 1:
        import sys
        import threading
        import numpy as np
        from hiphi.iterative import _clib
        dll = _clib.tiles()
        def work():
            x, o = np.ones((1, 4), np.float32), np.zeros(1, np.int64)
            assert dll.tiles_apply(0, o.ctypes.data, None, o.ctypes.data, None, None, 1, 4, x.ctypes.data, 2) == 0
        for _ in range((500 if sys.platform == "win32" else 20) if dll else 0):
            t = [threading.Thread(target=work) for _ in range(4)]
            for f in (threading.Thread.start, threading.Thread.join):
                for x in t:
                    f(x)
        print("done")"""
    run = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=100)
    assert run.returncode == 0 and run.stdout.strip() == "done", run.stderr


def test_kernel_compiler_options(tmp_path, monkeypatch):
    """Without the OpenMP library the kernels are still compiled with the vectorized loops, and a failure is raised."""
    import hiphi.fullsky._clib as cl
    from hiphi import config
    src = tmp_path / "_k.c"
    src.write_text("int k(void) {return 1;}")
    monkeypatch.setattr(config, "cache_dir", lambda: str(tmp_path))
    calls = []

    def cc(cmd, **kw):
        calls.append(cmd)
        if "-fopenmp" in cmd or broken:
            raise subprocess.CalledProcessError(1, cmd)
        open(cmd[cmd.index("-o") + 1], "w").close()
    monkeypatch.setattr(cl.subprocess, "check_call", cc)
    broken = True
    with pytest.raises(subprocess.CalledProcessError):
        cl.compile_kernels(str(src))
    assert len(calls) == 5
    broken = False
    so = cl.compile_kernels(str(src))
    assert os.path.exists(so) and len(calls) == 8 and {"-march=native", "-fopenmp-simd"} <= set(calls[-1])
    assert cl.compile_kernels(str(src)) == so and len(calls) == 8


def test_flat_lattice_and_band_checks(cmb):
    """normalize_flat warns when the lattice stops below the filter's lmax (unless given a response of the lattice), and
    the Monte Carlo helpers refuse annuli beyond the reconstruction's Lmax."""
    import warnings

    from hiphi import Experiment, Reconstruction
    from hiphi.flatsky import maps as fm
    r = Reconstruction(Experiment(delta_T=5.0, fwhm=1.4, lmin=2, lmax_T=300, lmax_P=300), "T", spec=cmb, Lmax=200)
    box = np.radians(20.0)
    X = fm.gaussian_teb(r.Ctot, 24, box, rng=1)
    x = fm.qe_flat(r, X[0], None, None, box)
    for resp in (None, "flat"):
        with pytest.warns(UserWarning, match="use n >= 35"):
            fm.normalize_flat(r, x, box, response=resp)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fm.normalize_flat(r, x, box, response=lambda rec, n, box, shift: np.ones((n, n)))
        Y = fm.gaussian_teb(r.Ctot, 35, box, rng=2)
        fm.normalize_flat(r, fm.qe_flat(r, Y[0], None, None, box), box)
    with pytest.raises(ValueError, match="beyond Lmax = 200"):
        fm.mc_rdn0_flat(r, X, [(X, X)], box, [50, 150, 250])


def test_qe_alm_leg_maps_freed():
    """The leg maps dropped after their last use do not change the result (against stores that keep them)."""
    for field in ("lens", "tau"):
        Cw, est = _toy(24, field)
        X = maps.gaussian_alm(Cw, rng=1)
        for e in (est, [est, est]):
            a, b = maps.qe_alm(e, *X), maps.qe_alm(e, *X, _legs=[({}, {})])
            assert np.array_equal(np.array(a), np.array(b))
