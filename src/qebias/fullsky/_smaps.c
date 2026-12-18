/* Scalar lensing-response kernels S(y) = delta <A(n) conj(C(n'))> / delta phi(y) on Gauss-Legendre rings, for the
   two-centre N1 calculation (fullsky/biases.py).  n = (tc, pi), n' = (tc, 0); every kernel is a tabulated one-dimensional
   profile of the angle to its centre (6-point Lagrange interpolation) times spin phases.
   Profiles are evaluated for the centre n'; those of the legs at n are taken at the pixel rotated by pi.
   The flat-sky versions (s_maps_r_flat, s_maps_cart, contract_cart; flatsky/twocentre.py) do the same in the plane.
   nthreads: OpenMP threads (ignored when compiled without OpenMP). */
#ifdef QEBIAS_PYMODULE
/* built by setuptools as the extension module qebias.fullsky._smaps; the C functions are called through ctypes */
#include <Python.h>
static struct PyModuleDef smaps_module = {PyModuleDef_HEAD_INIT, "_smaps", NULL, -1, NULL};
PyMODINIT_FUNC PyInit__smaps(void) { return PyModule_Create(&smaps_module); }
#endif
#include <math.h>
#include <complex.h>
#include <stddef.h>
#include <stdlib.h>

static inline void geom(double sc, double cc, double st, double ct, double sp, double cp,
                        double *beta, double complex *ec, double complex *ey) {
    double at = cc * st * cp - sc * ct, ap = st * sp;
    double bt = -(ct * sc * cp - st * cc), bp = sc * sp;
    double sb = hypot(at, ap), cb = cc * ct + sc * st * cp;
    *beta = atan2(sb, cb);
    if (sb > 0) { *ec = (at + I * ap) / sb; double h = hypot(bt, bp); *ey = h > 0 ? (bt + I * bp) / h : 1.0; }
    else { *ec = 1.0; *ey = cb < 0 ? -1.0 : 1.0; }   /* coincident / antipodal points: limit along the meridian */
}

static inline void profiles(double beta, double complex ec, double complex ey, int nprof, long ngrid, double dx,
                            int pad, const double *tab, const int *psc, const int *psy, double complex *out) {
    double t = beta / dx + pad;
    long i = (long)floor(t);
    double f = t - (double)i, w[6];
    double fm2 = f + 2, fm1 = f + 1, f0 = f, f1 = f - 1, f2 = f - 2, f3 = f - 3;
    w[0] = -fm1 * f0 * f1 * f2 * f3 / 120.0;
    w[1] = fm2 * f0 * f1 * f2 * f3 / 24.0;
    w[2] = -fm2 * fm1 * f1 * f2 * f3 / 12.0;
    w[3] = fm2 * fm1 * f0 * f2 * f3 / 12.0;
    w[4] = -fm2 * fm1 * f0 * f1 * f3 / 24.0;
    w[5] = fm2 * fm1 * f0 * f1 * f2 / 120.0;
    if (i < 2) i = 2;
    if (i > ngrid - 4) i = ngrid - 4;
    double complex pc[9], py[13];           /* ec^k, k = -4..4;  conj(ey)^k, k = -6..6 */
    pc[4] = 1.0; py[6] = 1.0;
    for (int k = 1; k <= 4; k++) { pc[4 + k] = pc[3 + k] * ec; pc[4 - k] = conj(pc[4 + k]); }
    double complex cey = conj(ey);
    for (int k = 1; k <= 6; k++) { py[6 + k] = py[5 + k] * cey; py[6 - k] = conj(py[6 + k]); }
    for (int p = 0; p < nprof; p++) {
        const double *T = tab + (long)p * ngrid + i - 2;
        double v = w[0] * T[0] + w[1] * T[1] + w[2] * T[2] + w[3] * T[3] + w[4] * T[4] + w[5] * T[5];
        out[p] = v * pc[4 + psc[p]] * py[6 + psy[p]];
    }
}

/* S for one pair: profiles of leg a (x, 6 per component) and leg c (y), matched components */
static inline double complex sfun(const double complex *a, const double complex *c) {
    return a[0] * conj(c[1]) + conj(c[0]) * a[1] + a[3] * conj(c[5]) + a[2] * conj(c[4])
           + conj(c[2]) * a[4] + conj(c[3]) * a[5];
}

/* legs: ofs[leg] = first profile of the leg, comp[leg*3 + j] = index of the block (6 profiles) of sky component j
   (j = 0, +2, -2) within the leg, or -1 if absent. */
void s_maps_r(int nring, const double *theta, const double *wr, int nphi, double tc, int nprof, long ngrid,
              double dx, int pad, const double *tab, const int *psc, const int *psy, const int *ofs,
              const int *comp, int npair, const int *pa, const int *pc_, double *F, int nthreads) {
    double sc = sin(tc), cc = cos(tc);
    int nh = nphi / 2, nq = nh / 2 + 1;
    double *sp_tab = (double *)malloc((size_t)nq * 2 * sizeof(double));
    double *cp_tab = sp_tab + nq;
    double dphi = 2 * M_PI / nphi;
    for (int ip = 0; ip < nq; ip++) {
        double phi = dphi * ip;
        sp_tab[ip] = sin(phi);
        cp_tab[ip] = cos(phi);
    }
    #pragma omp parallel num_threads(nthreads)
    {
        double complex k1[nprof], k2[nprof];
        #pragma omp for schedule(dynamic, 4)
        for (int ir = 0; ir < nring; ir++) {
            double st = sin(theta[ir]), ct = cos(theta[ir]), w = -0.5 * wr[ir];
            for (int ip = 0; ip < nq; ip++) {
                double sp = sp_tab[ip], cp = cp_tab[ip], b;
                double complex ec, ey;
                geom(sc, cc, st, ct, sp, cp, &b, &ec, &ey);
                profiles(b, ec, ey, nprof, ngrid, dx, pad, tab, psc, psy, k1);
                geom(sc, cc, st, ct, -sp, -cp, &b, &ec, &ey);
                profiles(b, ec, ey, nprof, ngrid, dx, pad, tab, psc, psy, k2);
                for (int q = 0; q < npair; q++) {
                    int a = pa[q], c = pc_[q];
                    double complex s1 = 0, s2 = 0;
                    for (int j = 0; j < 3; j++) {
                        int ja = comp[3 * a + j], jc = comp[3 * c + j];
                        if (ja < 0 || jc < 0) continue;
                        const int oa = ofs[a] + 6 * ja, oc = ofs[c] + 6 * jc;
                        s1 += sfun(k2 + oa, k1 + oc);
                        s2 += sfun(k1 + oa, k2 + oc);
                    }
                    double *Fq = F + ((long)q * nring + ir) * nphi;
                    double r1 = w * creal(s1), i1 = w * cimag(s1), r2 = w * creal(s2), i2 = w * cimag(s2);
                    Fq[(nphi - ip) % nphi] = r1 - i1;
                    Fq[nh - ip] = r2 - i2;
                    Fq[ip] = r1 + i1;
                    Fq[ip + nh] = r2 + i2;
                }
            }
        }
    }
    free(sp_tab);
}

/* ---------------- flat sky ---------------- */

/* planar geometry: centre c' = (tc, 0), point y = (X, Y); polar frame at y (rotation covariant).
   rho = 0: frame direction given by sgn (so that the frames at y and -y differ by a rotation by pi). */
static inline void geom_flat(double tc, double X, double Y, double sgn, double *beta, double complex *ec,
                             double complex *ey) {
    double rho = hypot(X, Y), cp = sgn, sp = 0.0;
    if (rho > 0) { cp = X / rho; sp = Y / rho; }
    double dx = X - tc, dy = Y, b = hypot(dx, dy);
    *beta = b;
    if (b > 0) { *ec = (dx + I * dy) / b; *ey = ((dx * cp + dy * sp) + I * (-dx * sp + dy * cp)) / b; }
    else { *ec = 1.0; *ey = cp > 0 ? 1.0 : -1.0; }
}

void s_maps_r_flat(int nring, const double *theta, const double *wr, int nphi, double tc, int nprof, long ngrid,
              double dx, int pad, const double *tab, const int *psc, const int *psy, const int *ofs,
              const int *comp, int npair, const int *pa, const int *pc_, double *F, int nthreads) {
    int nh = nphi / 2, nq = nh / 2 + 1;
    double *sp_tab = (double *)malloc((size_t)nq * 2 * sizeof(double));
    double *cp_tab = sp_tab + nq;
    double dphi = 2 * M_PI / nphi;
    for (int ip = 0; ip < nq; ip++) {
        double phi = dphi * ip;
        sp_tab[ip] = sin(phi);
        cp_tab[ip] = cos(phi);
    }
    #pragma omp parallel num_threads(nthreads)
    {
        double complex k1[nprof], k2[nprof];
        #pragma omp for schedule(dynamic, 4)
        for (int ir = 0; ir < nring; ir++) {
            double rho = theta[ir], w = -0.5 * wr[ir];
            for (int ip = 0; ip < nq; ip++) {
                double sp = sp_tab[ip], cp = cp_tab[ip], b;
                double complex ec, ey;
                geom_flat(tc, rho * cp, rho * sp, 1.0, &b, &ec, &ey);
                profiles(b, ec, ey, nprof, ngrid, dx, pad, tab, psc, psy, k1);
                geom_flat(tc, -rho * cp, -rho * sp, -1.0, &b, &ec, &ey);
                profiles(b, ec, ey, nprof, ngrid, dx, pad, tab, psc, psy, k2);
                for (int q = 0; q < npair; q++) {
                    int a = pa[q], c = pc_[q];
                    double complex s1 = 0, s2 = 0;
                    for (int j = 0; j < 3; j++) {
                        int ja = comp[3 * a + j], jc = comp[3 * c + j];
                        if (ja < 0 || jc < 0) continue;
                        const int oa = ofs[a] + 6 * ja, oc = ofs[c] + 6 * jc;
                        s1 += sfun(k2 + oa, k1 + oc);
                        s2 += sfun(k1 + oa, k2 + oc);
                    }
                    double *Fq = F + ((long)q * nring + ir) * nphi;
                    double r1 = w * creal(s1), i1 = w * cimag(s1), r2 = w * creal(s2), i2 = w * cimag(s2);
                    Fq[(nphi - ip) % nphi] = r1 - i1;
                    Fq[nh - ip] = r2 - i2;
                    Fq[ip] = r1 + i1;
                    Fq[ip + nh] = r2 + i2;
                }
            }
        }
    }
    free(sp_tab);
}

/* Cartesian grid N x N in FFT order (x_i = i D for i < N/2, (i - N) D otherwise), cap of radius tcap about the
   midpoint with a sin^2 taper of width ctw at its edge, pixel weight D^2.  Writes R = Re S + Im S (npair, N, N) using
   S(x, -y) = conj S(x, y) (one evaluation per quadrant point gives four pixels). */
void s_maps_cart(int N, double D, double tc, double tcap, double ctw, int nprof, long ngrid, double dx, int pad,
                 const double *tab, const int *psc, const int *psy, const int *ofs, const int *comp, int npair,
                 const int *pa, const int *pc_, double *R, int nthreads) {
    long NN = (long)N * N;
    for (long q = 0; q < (long)npair * NN; q++) R[q] = 0.0;
    int nh = N / 2;
    #pragma omp parallel num_threads(nthreads)
    {
        double complex k1[nprof], k2[nprof];
        #pragma omp for schedule(dynamic, 2)
        for (int i = 0; i < nh; i++) {
            double X = i * D;
            for (int j = 0; j < nh; j++) {
                double Y = j * D, rho = hypot(X, Y);
                if (rho >= tcap) break;
                double u = (tcap - rho) / ctw, sw = u >= 1 ? 1.0 : sin(0.5 * M_PI * u);
                double w = -0.5 * D * D * sw * sw;
                double b; double complex ec, ey;
                geom_flat(tc, X, Y, 1.0, &b, &ec, &ey);
                profiles(b, ec, ey, nprof, ngrid, dx, pad, tab, psc, psy, k1);
                geom_flat(tc, -X, -Y, -1.0, &b, &ec, &ey);
                profiles(b, ec, ey, nprof, ngrid, dx, pad, tab, psc, psy, k2);
                long ip = i, im = (N - i) % N, jp = j, jm = (N - j) % N;
                for (int q = 0; q < npair; q++) {
                    int a = pa[q], c = pc_[q];
                    double complex s1 = 0, s2 = 0;
                    for (int jj = 0; jj < 3; jj++) {
                        int ja = comp[3 * a + jj], jc = comp[3 * c + jj];
                        if (ja < 0 || jc < 0) continue;
                        const int oa = ofs[a] + 6 * ja, oc = ofs[c] + 6 * jc;
                        s1 += sfun(k2 + oa, k1 + oc);
                        s2 += sfun(k1 + oa, k2 + oc);
                    }
                    double *Rq = R + (long)q * NN;
                    double r1 = w * creal(s1), i1 = w * cimag(s1), r2 = w * creal(s2), i2 = w * cimag(s2);
                    Rq[ip * N + jm] = r1 - i1;       /* (x, -y): conj s1 */
                    Rq[im * N + jp] = r2 - i2;       /* (-x, y): conj s2 */
                    Rq[ip * N + jp] = r1 + i1;       /* (x, y) */
                    Rq[im * N + jm] = r2 + i2;       /* (-x, -y) */
                }
            }
        }
    }
}

/* k-space contraction on the half plane ky = 0..N/2 of r2c transforms H (npair, N, N/2+1) of R = Re S + Im S:
   S~(k) = (1+i)/2 H(k) + (1-i)/2 conj H(-kx, ky),  S~(-k) = (1+i)/2 conj H(k) + (1-i)/2 H(-kx, ky).
   For each quad (A, B, C, D) with pair indices qi[4*iq + 0..3] for (A,C), (B,D), (A,D), (B,C) and flags sw[...]
   relating each to the stored pair (1: swapped legs, S~^{ca}(k) = conj S~^{ac}(k); 2: conjugate legs,
   S~^{a*c*}(k) = conj S~^{ac}(-k); 3: both), accumulates
     out[iq, L'] += sum_k cic_L'(t) w(t) [S_AC(k) S_BD(-k) + S_AD(k) S_BC(-k) + (k -> -k)],  t = |k| - shift,
   w = dk2 * hw * 0.5 (1 + erf((t - Lsplit) / sigma)), hw = 1/2 on the ky = 0, N/2 columns; L' <= Lp.
   With cl (not NULL): out[iq] += the same summed over L' with weights cl[L'] (out has one element per quad). */
void contract_cart(int N, double D, int npair, const double complex *H, int nquad, const int *qi, const int *sw,
                   double shift, double Lsplit, double sigma, int Lp, const double *cl, double complex *out,
                   int nthreads) {
    int nk = N / 2 + 1;
    int nb = cl ? 1 : Lp + 2;               /* with cl: one accumulator per quad (sum over L' weighted by cl) */
    double dk = 2 * M_PI / (N * D), dk2 = 1.0 / ((double)N * D * N * D);
    const double complex a = 0.5 * (1 + I), b = 0.5 * (1 - I);
    #pragma omp parallel num_threads(nthreads)
    {
        double complex *acc = calloc((size_t)nquad * nb, sizeof(double complex));
        double complex P[4 * npair], M[4 * npair];      /* S~(k), S~(-k) of each stored pair under the four flags */
        #pragma omp for schedule(static)
        for (int ix = 0; ix < N; ix++) {
            int kxi = ix < N / 2 ? ix : ix - N, nx = (N - ix) % N;
            for (int iy = 0; iy < nk; iy++) {
                double t = hypot(kxi * dk, iy * dk) - shift;
                if (t > Lp) continue;
                double wh = 0.5 * (1 + erf((t - Lsplit) / sigma));
                if (wh < 1e-16) continue;
                double w = dk2 * wh * ((iy == 0 || iy == nk - 1) ? 0.5 : 1.0);
                int i0 = (int)floor(t);
                double f = t - i0;
                if (cl) {
                    int j0 = i0 < 0 ? 0 : (i0 > Lp ? Lp : i0), j1 = i0 + 1 > Lp ? Lp : (i0 + 1 < 0 ? 0 : i0 + 1);
                    w *= (i0 >= 0 ? (1 - f) * cl[j0] : 0.0) + (i0 + 1 <= Lp ? f * cl[j1] : 0.0);
                }
                for (int q = 0; q < npair; q++) {
                    double complex h = H[((long)q * N + ix) * nk + iy], hn = H[((long)q * N + nx) * nk + iy];
                    double complex sp = a * h + b * conj(hn), sm = a * conj(h) + b * hn;
                    P[4 * q] = sp;       M[4 * q] = sm;          /* the stored pair */
                    P[4 * q + 1] = conj(sp); M[4 * q + 1] = conj(sm);    /* swapped legs: conj S~(k) */
                    P[4 * q + 2] = conj(sm); M[4 * q + 2] = conj(sp);    /* conjugate legs: conj S~(-k) */
                    P[4 * q + 3] = sm;   M[4 * q + 3] = sp;          /* both: S~(-k) */
                }
                for (int iq = 0; iq < nquad; iq++) {
                    const int *Q = qi + 4 * iq, *W = sw + 4 * iq;
                    int r1 = 4 * Q[0] + W[0], r2 = 4 * Q[1] + W[1], r3 = 4 * Q[2] + W[2], r4 = 4 * Q[3] + W[3];
                    double complex v = w * (P[r1] * M[r2] + P[r3] * M[r4] + M[r1] * P[r2] + M[r3] * P[r4]);
                    if (cl) {
                        acc[iq] += v;
                    } else {
                        double complex *A = acc + (long)iq * nb;
                        if (i0 >= 0) A[i0] += (1 - f) * v;
                        if (i0 + 1 <= Lp && i0 + 1 >= 0) A[i0 + 1] += f * v;
                    }
                }
            }
        }
        #pragma omp critical
        for (long k = 0; k < (long)nquad * nb; k++) {
            long iq = k / nb, l = k % nb;
            if (cl) out[iq] += acc[k];
            else if (l <= Lp) out[iq * (Lp + 1) + l] += acc[k];
        }
        free(acc);
    }
}
