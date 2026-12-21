"""Dense small-box tests of candidate flat-sky preconditioners (T only, phi = 0); see iterative_map_p8_flat_precond.md.

    python proto_flat_dense.py [n=64] [depth in muK-arcmin=3]     (n = 32 takes under a minute, n = 48 about 15)"""
import sys, numpy as np, scipy.linalg as sl
n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
R = n // 3                      # band radius in grid units
dl = 3000.0 / R                 # so that lmax = 3000
depth = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
k = np.fft.fftfreq(n, 1.0 / n)
lx, ly = np.meshgrid(k * dl, k * dl, indexing="ij")
l = np.hypot(lx, ly)
band = (l <= 3000.0) & (l >= dl * 0.5)
Cl = np.where(band, 2 * np.pi * 5000.0 * np.exp(-(l / 1400.0) ** 1.3) / np.maximum(l, 1) ** 2, 0.0)
w0 = 1.0 / (depth * np.pi / 10800) ** 2
snr = Cl * w0                   # C/N per Fourier mode (white noise 1 / w0)
print(f"n={n} modes={band.sum()} C/N max={snr.max():.2e} at cut={snr[band].min():.1f}")
N = n * n
F = lambda v: np.fft.fft2(v.reshape(n, n))
iF = lambda a: np.fft.ifft2(a).real.ravel()
def Kh(v):                      # K^{1/2} (pixel space, symmetric)
    return iF(np.sqrt(snr) * F(v))
def K(v):
    return iF(snr * F(v))
def pcg(A, M, b, tol=1e-6, maxit=1500):
    x = np.zeros_like(b); r = b.copy(); z = M(r); p = z.copy(); rz = r @ z; rz0 = rz
    for i in range(1, maxit + 1):
        Ap = A(p); a = rz / (p @ Ap); x += a * p; r -= a * Ap; z = M(r); rzn = r @ z
        if rzn < tol ** 2 * rz0: return i
        p = z + (rzn / rz) * p; rz = rzn
    return maxit
rng = np.random.default_rng(1)
xx, yy = np.meshgrid(np.arange(n) / n, np.arange(n) / n, indexing="ij")

# ---- E1: unmasked box, depth varying by 2.3 (dual form  A = I + W K W)
g = 1.0 / (1.0 + 1.3 * (0.5 + 0.5 * np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy)))   # w / w_max in [1/2.3, 1]
for name, gg in (("smooth 2.3x", g), ("random 2.3x", 1 / (1 + 1.3 * rng.random((n, n)))), ("smooth 20x", g ** 3.6)):
    a = np.sqrt(gg).ravel()
    A = lambda y: y + a * K(a * y)
    Q = snr / (1 + snr)
    M_peak = lambda r: r - a * iF(Q * F(a * r))
    M_cong = lambda r: (lambda t: (t - iF(Q * F(t))) / a)(r / a)
    b = a * iF(np.sqrt(snr) * F(rng.standard_normal(N))) + rng.standard_normal(N)
    print(f"E1 {name:12s}: peak-depth Woodbury {pcg(A, M_peak, b):5d}   congruence {pcg(A, M_cong, b):4d}"
          f"   (bound kappa <= {gg.max() / gg.min():.1f})")

# ---- E2: uniform-depth square patch; harmonic-type form A = I + K^1/2 w K^1/2 (dense)
def dense(fun):
    return np.stack([fun(e) for e in np.eye(N)], axis=1)
Khm = dense(Kh)
def Aof(w):
    return np.eye(N) + (Khm * w.ravel()) @ Khm
f = 0.6
inx = (np.abs(xx - 0.5) < f / 2).astype(float); iny = (np.abs(yy - 0.5) < f / 2).astype(float)
def run(tag, w, refs, corner=None):
    Am = Aof(w); A = lambda v: Am @ v
    b = Khm @ (w.ravel() * rng.standard_normal(N))
    Bs = [sl.cho_factor(Aof(wr)) for wr in refs]
    Miso = lambda r: iF(F(r) / (1 + snr * w.mean()))
    out = [f"iso {pcg(A, Miso, b):5d}"]
    for j, B in enumerate(Bs):
        out.append(f"ref{j} {pcg(A, lambda r: sl.cho_solve(B, r), b):5d}")
    if len(Bs) > 1:
        def sweep(r, order):
            z = np.zeros_like(r)
            for j in order:
                z += sl.cho_solve(Bs[j], r - Am @ z)
            return z
        m = len(Bs)
        order = list(range(m)) + list(range(m - 2, -1, -1))
        out.append(f"sweep{order} {pcg(A, lambda r: sweep(r, order), b):4d}")
        out.append(f"additive {pcg(A, lambda r: sum(sl.cho_solve(B, r) for B in Bs), b):5d}")
    print(f"E2 {tag}: " + "  ".join(out))
    return Am, Bs
run("x-strip (exact block)", inx, [inx])
Am, Bs = run("square, strips x,y   ", inx * iny, [inx, iny])
# strips + 'complement' references: the square as strip minus two side strips is not low rank; try 3 refs incl. full box
run("square, x,y,full     ", inx * iny, [inx, iny, np.ones((n, n))])
# rectangle with point-source holes: strips, holes left to CG
h = np.ones((n, n))
for _ in range(6):
    i, j = rng.integers(int(0.25 * n), int(0.75 * n), 2); h[i:i + 2, j:j + 2] = 0
run("square+holes, x,y    ", inx * iny * h, [inx, iny])
# E3: square with 2.3x depth variation, congruence about the uniform square (dual form), exact reference inverse
obs = (inx * iny).ravel() > 0
Ko = dense(K)[np.ix_(obs, obs)]
gg = g.ravel()[obs]; a = np.sqrt(gg)
Ad = np.eye(obs.sum()) + a[:, None] * Ko * a[None, :]
Bref = sl.cho_factor(np.eye(obs.sum()) + Ko)
b = rng.standard_normal(obs.sum())
print("E3 square + 2.3x depth, dual congruence about uniform square:",
      pcg(lambda v: Ad @ v, lambda r: sl.cho_solve(Bref, r / a) / a, b),
      " no congruence:", pcg(lambda v: Ad @ v, lambda r: sl.cho_solve(Bref, r), b))
