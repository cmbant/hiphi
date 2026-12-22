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
#ifdef QEBIAS_SRC_HASH
/* hash of this file at build time: the loader recompiles when the source has changed since */
const char *qebias_src_hash(void) { return QEBIAS_SRC_HASH; }
#endif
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

/* The exported kernels below return 0 on success and nonzero when a heap allocation failed (the output is then
   incomplete; the Python wrappers raise MemoryError). Inside parallel regions a thread whose allocation fails sets
   its flag (OR-reduced into `status`), skips its work and still takes part in every worksharing construct. */

#define BLK 32    /* points per ring evaluated together, so that the loops over them vectorize */
/* phase-free profiles: every term of sfun pairs equal sy, so S = P sum_b q^b [R0 + q R+ + conj(q) R-] with real R,
   P = ec_a^sA conj(ec_c^sC) and q = conj(ey_a) ey_c */
typedef struct { double ec_r[9][BLK], ec_i[9][BLK]; double ey_r[BLK], ey_i[BLK]; } pts_t;

static inline void fill_pt(int jj, double beta, double complex ec, double complex ey, long ngrid, double dx, int pad,
                           int *idx, double w[6][BLK], pts_t *P) {
    double t = beta / dx + pad;
    long i = (long)floor(t);
    double f = t - (double)i;
    double fm2 = f + 2, fm1 = f + 1, f0 = f, f1 = f - 1, f2 = f - 2, f3 = f - 3;
    w[0][jj] = -fm1 * f0 * f1 * f2 * f3 / 120.0;
    w[1][jj] = fm2 * f0 * f1 * f2 * f3 / 24.0;
    w[2][jj] = -fm2 * fm1 * f1 * f2 * f3 / 12.0;
    w[3][jj] = fm2 * fm1 * f0 * f2 * f3 / 12.0;
    w[4][jj] = -fm2 * fm1 * f0 * f1 * f3 / 24.0;
    w[5][jj] = fm2 * fm1 * f0 * f1 * f2 / 120.0;
    if (i < 2) i = 2;
    if (i > ngrid - 4) i = ngrid - 4;
    idx[jj] = (int)i - 2;
    double complex p = 1.0;
    P->ec_r[4][jj] = 1; P->ec_i[4][jj] = 0;
    for (int k = 1; k <= 4; k++) {
        p *= ec;
        P->ec_r[4 + k][jj] = creal(p); P->ec_i[4 + k][jj] = cimag(p);
        P->ec_r[4 - k][jj] = creal(p); P->ec_i[4 - k][jj] = -cimag(p);
    }
    P->ey_r[jj] = creal(ey); P->ey_i[jj] = cimag(ey);
}

/* T: the table transposed, (ngrid, nprof), so that the 6-point sum runs over contiguous profiles */
static inline void interp_blk(int bn, int nprof, const double *T, const int *idx, double w[6][BLK],
                              double *restrict v /* nprof x BLK */, double *restrict tmp /* BLK x nprof */) {
    for (int jj = 0; jj < bn; jj++) {
        const double *t = T + (long)idx[jj] * nprof;
        double *o = tmp + (long)jj * nprof;
        double w0 = w[0][jj], w1 = w[1][jj], w2 = w[2][jj], w3 = w[3][jj], w4 = w[4][jj], w5 = w[5][jj];
        #pragma omp simd
        for (int p = 0; p < nprof; p++)
            o[p] = w0 * t[p] + w1 * t[p + nprof] + w2 * t[p + 2 * nprof] + w3 * t[p + 3 * nprof]
                   + w4 * t[p + 4 * nprof] + w5 * t[p + 5 * nprof];
    }
    for (int p = 0; p < nprof; p++)
        for (int jj = 0; jj < bn; jj++) v[(long)p * BLK + jj] = tmp[(long)jj * nprof + p];
}

/* S of one pair at bn points: leg a from (va, Pa), leg c from (vc, Pc) */
static inline void pair_blk(int bn, const double *va, const double *vc, const int *ja, const int *jc,
                            int sA, int sC, const pts_t *Pa, const pts_t *Pc, double *restrict Sr,
                            double *restrict Si) {
    double qr[BLK], qi[BLK], q2r[BLK], q2i[BLK], tr[BLK], ti[BLK];
    #pragma omp simd
    for (int k = 0; k < bn; k++) {
        qr[k] = Pa->ey_r[k] * Pc->ey_r[k] + Pa->ey_i[k] * Pc->ey_i[k];
        qi[k] = Pa->ey_r[k] * Pc->ey_i[k] - Pa->ey_i[k] * Pc->ey_r[k];
        q2r[k] = qr[k] * qr[k] - qi[k] * qi[k];
        q2i[k] = 2 * qr[k] * qi[k];
        tr[k] = 0; ti[k] = 0;
    }
    for (int j = 0; j < 3; j++) {
        if (ja[j] < 0 || jc[j] < 0) continue;
        const double *a = va + (long)ja[j] * BLK, *c = vc + (long)jc[j] * BLK;
        #define A(n) a[(n) * BLK + k]
        #define C(n) c[(n) * BLK + k]
        if (j == 0) {
            #pragma omp simd
            for (int k = 0; k < bn; k++) {
                double r0 = A(0) * C(1) + C(0) * A(1), rp = A(3) * C(5) + C(3) * A(5), rm = A(2) * C(4) + C(2) * A(4);
                tr[k] += r0 + qr[k] * (rp + rm);
                ti[k] += qi[k] * (rp - rm);
            }
        } else {
            double sg = j == 1 ? 1.0 : -1.0;
            #pragma omp simd
            for (int k = 0; k < bn; k++) {
                double r0 = A(0) * C(1) + C(0) * A(1), rp = A(3) * C(5) + C(3) * A(5), rm = A(2) * C(4) + C(2) * A(4);
                double x = r0 + qr[k] * (rp + rm), y = qi[k] * (rp - rm), zi = sg * q2i[k];
                tr[k] += q2r[k] * x - zi * y;
                ti[k] += q2r[k] * y + zi * x;
            }
        }
        #undef A
        #undef C
    }
    const double *ar = Pa->ec_r[4 + sA], *ai = Pa->ec_i[4 + sA], *cr = Pc->ec_r[4 + sC], *ci = Pc->ec_i[4 + sC];
    #pragma omp simd
    for (int k = 0; k < bn; k++) {
        double pr = ar[k] * cr[k] + ai[k] * ci[k], pi = ai[k] * cr[k] - ar[k] * ci[k];
        Sr[k] = pr * tr[k] - pi * ti[k];
        Si[k] = pr * ti[k] + pi * tr[k];
    }
}

/* legs: ofs[leg] = first profile of the leg, comp[leg*3 + j] = index of the block (6 profiles) of sky component j
   (j = 0, +2, -2) within the leg, or -1 if absent. */
/* tab here is (ngrid, nprof), the transpose of the table of the flat-sky kernels */
int s_maps_r(int nring, const double *theta, const double *wr, int nphi, double tc, int nprof, long ngrid,
              double dx, int pad, const double *tab, const int *psc, const int *ofs,
              const int *comp, int npair, const int *pa, const int *pc_, double *F, int nthreads) {
    double sc = sin(tc), cc = cos(tc);
    int nh = nphi / 2, nq = nh / 2 + 1;
    double *sp_tab = (double *)malloc((size_t)nq * 2 * sizeof(double));
    if (!sp_tab) return 1;
    double *cp_tab = sp_tab + nq;
    double dphi = 2 * M_PI / nphi;
    for (int ip = 0; ip < nq; ip++) {
        double phi = dphi * ip;
        sp_tab[ip] = sin(phi);
        cp_tab[ip] = cos(phi);
    }
    int status = 0;
    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        double *v1 = (double *)malloc((size_t)nprof * BLK * sizeof(double));
        double *v2 = (double *)malloc((size_t)nprof * BLK * sizeof(double));
        double *tmp = (double *)malloc((size_t)nprof * BLK * sizeof(double));
        if (!v1 || !v2 || !tmp) status = 1;
        #pragma omp for schedule(dynamic, 4)
        for (int ir = 0; ir < nring; ir++) {
            if (status) continue;
            double st = sin(theta[ir]), ct = cos(theta[ir]), w = -0.5 * wr[ir];
            for (int ip0 = 0; ip0 < nq; ip0 += BLK) {
                int bn = nq - ip0 < BLK ? nq - ip0 : BLK;
                int i1[BLK], i2[BLK];
                double w1[6][BLK], w2[6][BLK];
                pts_t P1, P2;
                for (int jj = 0; jj < bn; jj++) {
                    double sp = sp_tab[ip0 + jj], cp = cp_tab[ip0 + jj], b;
                    double complex ec, ey;
                    geom(sc, cc, st, ct, sp, cp, &b, &ec, &ey);
                    fill_pt(jj, b, ec, ey, ngrid, dx, pad, i1, w1, &P1);
                    geom(sc, cc, st, ct, -sp, -cp, &b, &ec, &ey);
                    fill_pt(jj, b, ec, ey, ngrid, dx, pad, i2, w2, &P2);
                }
                interp_blk(bn, nprof, tab, i1, w1, v1, tmp);
                interp_blk(bn, nprof, tab, i2, w2, v2, tmp);
                for (int q = 0; q < npair; q++) {
                    int a = pa[q], c = pc_[q];
                    int ja[3], jc[3];
                    for (int j = 0; j < 3; j++) {
                        ja[j] = comp[3 * a + j] < 0 ? -1 : ofs[a] + 6 * comp[3 * a + j];
                        jc[j] = comp[3 * c + j] < 0 ? -1 : ofs[c] + 6 * comp[3 * c + j];
                    }
                    int sA = 0, sC = 0;
                    for (int j = 0; j < 3; j++) { if (ja[j] >= 0) sA = psc[ja[j]]; if (jc[j] >= 0) sC = psc[jc[j]]; }
                    double s1r[BLK], s1i[BLK], s2r[BLK], s2i[BLK];
                    pair_blk(bn, v2, v1, ja, jc, sA, sC, &P2, &P1, s1r, s1i);
                    pair_blk(bn, v1, v2, ja, jc, sA, sC, &P1, &P2, s2r, s2i);
                    double *Fq = F + ((long)q * nring + ir) * nphi;
                    for (int jj = 0; jj < bn; jj++) {
                        int ip = ip0 + jj;
                        double r1 = w * s1r[jj], m1 = w * s1i[jj], r2 = w * s2r[jj], m2 = w * s2i[jj];
                        Fq[(nphi - ip) % nphi] = r1 - m1;
                        Fq[nh - ip] = r2 - m2;
                        Fq[ip] = r1 + m1;
                        Fq[ip + nh] = r2 + m2;
                    }
                }
            }
        }
        free(tmp);
        free(v1);
        free(v2);
    }
    free(sp_tab);
    return status;
}


/* N1 contractions of the coefficient arrays A (npair x 2na doubles, interleaved re, im): for u < nu,
   xv[u] = sum_k w[odd_u][k] (Re a Re b - s1_u Im a Im b), a = A[i1_u], b = A[i2_u]; w: (2, na).
   Chunks are summed in a fixed order, so the result does not depend on the number of threads. */
int contract_s(long na, const double *A, const double *w, int nu, const int *i1, const int *i2, const int *odd,
               const int *s1, double *xv, int nthreads) {
    const long CH = 512;
    long nch = (na + CH - 1) / CH;
    double *acc = (double *)malloc(((size_t)nch * nu + 1) * sizeof(double));
    if (!acc) return 1;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (long c = 0; c < nch; c++) {
        long k0 = c * CH, k1 = k0 + CH < na ? k0 + CH : na;
        for (int u = 0; u < nu; u++) {
            const double *a = A + 2 * na * i1[u], *b = A + 2 * na * i2[u], *wk = w + na * odd[u];
            double sg = s1[u], sum = 0;
            #pragma omp simd reduction(+:sum)
            for (long k = k0; k < k1; k++) sum += wk[k] * (a[2 * k] * b[2 * k] - sg * a[2 * k + 1] * b[2 * k + 1]);
            acc[c * nu + u] = sum;
        }
    }
    for (int u = 0; u < nu; u++) xv[u] = 0;
    for (long c = 0; c < nch; c++)
        for (int u = 0; u < nu; u++) xv[u] += acc[c * nu + u];
    free(acc);
    return 0;
}

/* as contract_s, keeping the multipoles apart: A in ducc order (l = m..lmax for m = 0..mmax); xv: (nu, lmax + 1) */
int contract_l(int lmax, int mmax, long na, const double *A, const double *w, int nu, const int *i1, const int *i2,
               const int *odd, const int *s1, double *xv, int nthreads) {
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int u = 0; u < nu; u++) {
        double *o = xv + (long)u * (lmax + 1);
        for (int l = 0; l <= lmax; l++) o[l] = 0;
        const double *a = A + 2 * na * i1[u], *b = A + 2 * na * i2[u], *wk = w + na * odd[u];
        double sg = s1[u];
        long ofs = 0;
        for (int m = 0; m <= mmax; m++) {
            int n = lmax + 1 - m;
            const double *am = a + 2 * ofs, *bm = b + 2 * ofs, *wm = wk + ofs;
            double *om = o + m;
            #pragma omp simd
            for (int j = 0; j < n; j++) om[j] += wm[j] * (am[2 * j] * bm[2 * j] - sg * am[2 * j + 1] * bm[2 * j + 1]);
            ofs += n;
        }
    }
    return 0;
}

/* ---------------- flat sky ---------------- */

/* planar profiles at (X, Y) from centre c' = (tc, 0): since S(y) is a scalar at y (every bilinear term in sfun pairs
   equal sy on k1 and k2), using the Cartesian frame at y cancels the polar frame rotation e^{-i sy phi} identically;
   the pi-rotated partner k2 at (-X, -Y) carries ey = -ec, i.e. (-1)^sy * ec^{sc - sy}. */
static inline void profiles_flat(double tc, double X, double Y, int neg_odd, int nprof, long ngrid, double dx, int pad,
                                 const double *tab, const int *psc, const int *psy, double complex *out) {
    double dX = X - tc, dY = Y, b = hypot(dX, dY);
    double complex ec = b > 0 ? (dX + I * dY) / b : 1.0;
    double t = b / dx + pad;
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
    double complex pwr[21];                 /* ec^k, k = -10..10 (|sc| <= 4, |sy| <= 6) */
    pwr[10] = 1.0;
    for (int k = 1; k <= 10; k++) { pwr[10 + k] = pwr[9 + k] * ec; pwr[10 - k] = conj(pwr[10 + k]); }
    for (int p = 0; p < nprof; p++) {
        const double *T = tab + (long)p * ngrid + i - 2;
        double v = w[0] * T[0] + w[1] * T[1] + w[2] * T[2] + w[3] * T[3] + w[4] * T[4] + w[5] * T[5];
        if (neg_odd && (psy[p] & 1)) v = -v;
        out[p] = v * pwr[10 + psc[p] - psy[p]];
    }
}

#define JB_BLK 32

int s_maps_r_flat(int nring, const double *theta, const double *wr, int nphi, double tc, int nprof, long ngrid,
              double dx, int pad, const double *tab, const int *psc, const int *psy, const int *ofs,
              const int *comp, int npair, const int *pa, const int *pc_, double *F, int nthreads) {
    int nh = nphi / 2, nq = nh / 2 + 1;
    double *sp_tab = (double *)malloc((size_t)nq * 2 * sizeof(double));
    if (!sp_tab) return 1;
    double *cp_tab = sp_tab + nq;
    double dphi = 2 * M_PI / nphi;
    for (int ip = 0; ip < nq; ip++) {
        double phi = dphi * ip;
        sp_tab[ip] = sin(phi);
        cp_tab[ip] = cos(phi);
    }
    int status = 0;
    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        double complex *k1b = (double complex *)malloc((size_t)JB_BLK * nprof * sizeof(double complex));
        double complex *k2b = (double complex *)malloc((size_t)JB_BLK * nprof * sizeof(double complex));
        if (!k1b || !k2b) status = 1;
        #pragma omp for schedule(dynamic, 4)
        for (int ir = 0; ir < nring; ir++) {
            if (status) continue;
            double rho = theta[ir], w = -0.5 * wr[ir];
            for (int ip0 = 0; ip0 < nq; ip0 += JB_BLK) {
                int bn = nq - ip0 < JB_BLK ? nq - ip0 : JB_BLK;
                for (int jj = 0; jj < bn; jj++) {
                    int ip = ip0 + jj;
                    double rx = rho * cp_tab[ip], ry = rho * sp_tab[ip];
                    profiles_flat(tc, rx, ry, 0, nprof, ngrid, dx, pad, tab, psc, psy, k1b + (long)jj * nprof);
                    profiles_flat(tc, -rx, -ry, 1, nprof, ngrid, dx, pad, tab, psc, psy, k2b + (long)jj * nprof);
                }
                for (int q = 0; q < npair; q++) {
                    int a = pa[q], c = pc_[q];
                    int oa[3], oc[3], nj = 0;
                    for (int j = 0; j < 3; j++) {
                        int ja = comp[3 * a + j], jc = comp[3 * c + j];
                        if (ja >= 0 && jc >= 0) { oa[nj] = ofs[a] + 6 * ja; oc[nj] = ofs[c] + 6 * jc; nj++; }
                    }
                    double *Fq = F + ((long)q * nring + ir) * nphi;
                    for (int jj = 0; jj < bn; jj++) {
                        int ip = ip0 + jj;
                        const double complex *k1 = k1b + (long)jj * nprof, *k2 = k2b + (long)jj * nprof;
                        double complex s1 = 0, s2 = 0;
                        for (int j = 0; j < nj; j++) {
                            s1 += sfun(k2 + oa[j], k1 + oc[j]);
                            s2 += sfun(k1 + oa[j], k2 + oc[j]);
                        }
                        double r1 = w * creal(s1), i1 = w * cimag(s1), r2 = w * creal(s2), i2 = w * cimag(s2);
                        Fq[(nphi - ip) % nphi] = r1 - i1;
                        Fq[nh - ip] = r2 - i2;
                        Fq[ip] = r1 + i1;
                        Fq[ip + nh] = r2 + i2;
                    }
                }
            }
        }
        free(k1b);
        free(k2b);
    }
    free(sp_tab);
    return status;
}

/* Cartesian grid N x N in FFT order (x_i = i D for i < N/2, (i - N) D otherwise), cap of radius tcap about the
   midpoint with a sin^2 taper of width ctw at its edge, pixel weight D^2.  Writes R = Re S + Im S (npair, N, N) using
   S(x, -y) = conj S(x, y) (one evaluation per quadrant point gives four pixels). */
int s_maps_cart(int N, double D, double tc, double tcap, double ctw, int nprof, long ngrid, double dx, int pad,
                 const double *tab, const int *psc, const int *psy, const int *ofs, const int *comp, int npair,
                 const int *pa, const int *pc_, double *R, int nthreads) {
    long NN = (long)N * N;
    int nh = N / 2;
    int status = 0;
    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        #pragma omp for schedule(static)
        for (long idx = 0; idx < (long)npair * NN; idx++) R[idx] = 0.0;

        double complex *k1b = (double complex *)malloc((size_t)JB_BLK * nprof * sizeof(double complex));
        double complex *k2b = (double complex *)malloc((size_t)JB_BLK * nprof * sizeof(double complex));
        if (!k1b || !k2b) status = 1;
        double wb[JB_BLK];
        #pragma omp for schedule(dynamic, 2)
        for (int i = 0; i < nh; i++) {
            if (status) continue;
            double X = i * D;
            if (X >= tcap) continue;
            int jmax = (int)ceil(sqrt(tcap * tcap - X * X) / D);
            if (jmax > nh) jmax = nh;
            while (jmax > 0 && hypot(X, (jmax - 1) * D) >= tcap) jmax--;
            long ip = i, im = (N - i) % N;
            for (int j0 = 0; j0 < jmax; j0 += JB_BLK) {
                int bn = jmax - j0 < JB_BLK ? jmax - j0 : JB_BLK;
                for (int jj = 0; jj < bn; jj++) {
                    double Y = (j0 + jj) * D, rho = hypot(X, Y);
                    double u = ctw > 0 ? (tcap - rho) / ctw : 1.0;
                    double sw = u >= 1.0 ? 1.0 : sin(0.5 * M_PI * u);
                    wb[jj] = -0.5 * D * D * sw * sw;
                    profiles_flat(tc, X, Y, 0, nprof, ngrid, dx, pad, tab, psc, psy, k1b + (long)jj * nprof);
                    profiles_flat(tc, -X, -Y, 1, nprof, ngrid, dx, pad, tab, psc, psy, k2b + (long)jj * nprof);
                }
                for (int q = 0; q < npair; q++) {
                    int a = pa[q], c = pc_[q];
                    int oa[3], oc[3], nj = 0;
                    for (int j = 0; j < 3; j++) {
                        int ja = comp[3 * a + j], jc = comp[3 * c + j];
                        if (ja >= 0 && jc >= 0) { oa[nj] = ofs[a] + 6 * ja; oc[nj] = ofs[c] + 6 * jc; nj++; }
                    }
                    double *Rq_ip = R + ((long)q * N + ip) * N;
                    double *Rq_im = R + ((long)q * N + im) * N;
                    for (int jj = 0; jj < bn; jj++) {
                        long jp = j0 + jj, jm = (N - jp) % N;
                        double w = wb[jj];
                        const double complex *k1 = k1b + (long)jj * nprof, *k2 = k2b + (long)jj * nprof;
                        double complex s1 = 0, s2 = 0;
                        for (int j = 0; j < nj; j++) {
                            s1 += sfun(k2 + oa[j], k1 + oc[j]);
                            s2 += sfun(k1 + oa[j], k2 + oc[j]);
                        }
                        double r1 = w * creal(s1), i1 = w * cimag(s1), r2 = w * creal(s2), i2 = w * cimag(s2);
                        Rq_ip[jm] = r1 - i1;       /* (x, -y): conj s1 */
                        Rq_im[jp] = r2 - i2;       /* (-x, y): conj s2 */
                        Rq_ip[jp] = r1 + i1;       /* (x, y) */
                        Rq_im[jm] = r2 + i2;       /* (-x, -y) */
                    }
                }
            }
        }
        free(k1b);
        free(k2b);
    }
    return status;
}

/* Unpack S~(k) and S~(-k) under the four symmetry flags (0: stored, 1: swap, 2: conj, 3: both) into real/imag arrays.
   Because sp(-kx, ky) = conj(sp(kx, ky)) and sm(-kx, ky) = conj(sm(kx, ky)), the contraction at (-kx, ky) is the exact
   complex conjugate of that at (kx, ky), so summing over ix = 0..N/2 with weight 2 (1 on ix = 0, N/2) and taking the
   real part gives the exact real result in half the work. */
static inline void unpack_pm(int npair, long off_p, long off_n, long stride, const double complex *H,
                             double *Pr, double *Pi, double *Mr, double *Mi) {
    for (int q = 0; q < npair; q++) {
        double complex h = H[q * stride + off_p], hn = H[q * stride + off_n];
        double hr = creal(h), hi = cimag(h), hnr = creal(hn), hni = cimag(hn);
        double spr = 0.5 * (hr - hi + hnr - hni), spi = 0.5 * (hr + hi - hnr - hni);
        double smr = 0.5 * (hr + hi + hnr + hni), smi = 0.5 * (hr - hi - hnr + hni);
        int b = 4 * q;
        Pr[b]     =  spr; Pi[b]     =  spi; Mr[b]     =  smr; Mi[b]     =  smi;    /* 0: S~(k), S~(-k) */
        Pr[b + 1] =  spr; Pi[b + 1] = -spi; Mr[b + 1] =  smr; Mi[b + 1] = -smi;    /* 1: conj S~(k) */
        Pr[b + 2] =  smr; Pi[b + 2] = -smi; Mr[b + 2] =  spr; Mi[b + 2] = -spi;    /* 2: conj S~(-k) */
        Pr[b + 3] =  smr; Pi[b + 3] =  smi; Mr[b + 3] =  spr; Mi[b + 3] =  spi;    /* 3: S~(-k) */
    }
}

/* Quarter-plane k-space contraction (ix = 0..N/2, iy = 0..N/2) of r2c transforms H (npair, N, N/2+1) of R = Re S + Im S.
   With cl == NULL (histogram mode): accumulates real out[iq, m] += sum_k cic_m(t) w Re[S_AC(k) S_BD(-k) + S_AD(k) S_BC(-k) + (k -> -k)]
   for m = 0..Lh, t = |k| - shift <= Lh.
   With cl != NULL (scalar mode): accumulates the exact transpose sum_{m=0..Lh} cl[m] out_hist[iq, m] into real out[iq]. */
int contract_cart(int N, double D, int npair, const double complex *H, int nquad, const int *qi, const int *sw,
                   double shift, int Lh, const double *cl, double *out, int nthreads) {
    int nk = N / 2 + 1;
    int nb = cl ? 1 : Lh + 1;
    long stride = (long)N * nk;
    double dk = 2 * M_PI / (N * D), dk2 = 1.0 / ((double)N * D * N * D);
    double kmax = Lh + shift;
    int status = 0;
    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        double *acc = (double *)calloc((size_t)nquad * nb + 1, sizeof(double));
        double *buf = (double *)malloc(((size_t)16 * npair + 1) * sizeof(double));
        if (!acc || !buf) status = 1;
        double *Pr = buf, *Pi = buf ? buf + 4 * npair : NULL, *Mr = buf ? buf + 8 * npair : NULL,
               *Mi = buf ? buf + 12 * npair : NULL;
        #pragma omp for schedule(dynamic, 4)
        for (int ix = 0; ix < nk; ix++) {
            if (status) continue;
            double kx = ix * dk;
            if (kx > kmax) continue;
            int nx = (N - ix) % N;
            double wx = (ix == 0 || ix == nk - 1) ? 1.0 : 2.0;
            int iy_max = (int)floor(sqrt(fmax(0.0, kmax * kmax - kx * kx)) / dk);
            if (iy_max >= nk) iy_max = nk - 1;
            for (int iy = 0; iy <= iy_max; iy++) {
                double t = hypot(kx, iy * dk) - shift;
                if (t > Lh) continue;
                int i0 = (int)floor(t);
                double f = t - i0;
                double w = dk2 * wx * ((iy == 0 || iy == nk - 1) ? 0.5 : 1.0);
                if (cl) {
                    double cval = (i0 >= 0 && i0 <= Lh ? (1.0 - f) * cl[i0] : 0.0)
                                + (i0 + 1 >= 0 && i0 + 1 <= Lh ? f * cl[i0 + 1] : 0.0);
                    w *= cval;
                    if (w == 0.0) continue;
                }
                unpack_pm(npair, (long)ix * nk + iy, (long)nx * nk + iy, stride, H, Pr, Pi, Mr, Mi);
                for (int iq = 0; iq < nquad; iq++) {
                    const int *Q = qi + 4 * iq, *W = sw + 4 * iq;
                    int r1 = 4 * Q[0] + W[0], r2 = 4 * Q[1] + W[1], r3 = 4 * Q[2] + W[2], r4 = 4 * Q[3] + W[3];
                    double v = w * ((Pr[r1] * Mr[r2] - Pi[r1] * Mi[r2]) + (Pr[r3] * Mr[r4] - Pi[r3] * Mi[r4])
                                  + (Mr[r1] * Pr[r2] - Mi[r1] * Pi[r2]) + (Mr[r3] * Pr[r4] - Mi[r3] * Pi[r4]));
                    if (cl) {
                        acc[iq] += v;
                    } else {
                        double *A = acc + (long)iq * nb;
                        if (i0 >= 0 && i0 <= Lh) A[i0] += (1.0 - f) * v;
                        if (i0 + 1 >= 0 && i0 + 1 <= Lh) A[i0 + 1] += f * v;
                    }
                }
            }
        }
        if (!status) {
            #pragma omp critical
            for (long k = 0; k < (long)nquad * nb; k++) out[k] += acc[k];
        }
        free(buf);
        free(acc);
    }
    return status;
}

/* Fused real-space accumulation for FlatSkyBiases.N1u_points (_accum_auto):
   T[0..2] += 4 Re(Z conj(U) - v2_w V1 conj(V2)); conj_sig != 0 uses V2 = conj_sig * conj(V1). */
void accum_auto_c(long n, double *T0, double *T1, double *T2, const double complex *u, const double complex *v1x,
                  const double complex *v1y, const double complex *z0, const double complex *z1,
                  const double complex *z2, const double complex *v2x, const double complex *v2y,
                  double v2_w, int conj_sig, int nthreads) {
    if (v2_w == 0.0) {
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (long k = 0; k < n; k++) {
            double ur = creal(u[k]), ui = cimag(u[k]);
            T0[k] += 4.0 * (creal(z0[k]) * ur + cimag(z0[k]) * ui);
            T1[k] += 4.0 * (creal(z1[k]) * ur + cimag(z1[k]) * ui);
            T2[k] += 4.0 * (creal(z2[k]) * ur + cimag(z2[k]) * ui);
        }
    } else if (conj_sig != 0) {
        double w = 4.0 * v2_w * conj_sig;
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (long k = 0; k < n; k++) {
            double ur = creal(u[k]), ui = cimag(u[k]);
            double x0r = creal(v1x[k]), x0i = cimag(v1x[k]);
            double x1r = creal(v1y[k]), x1i = cimag(v1y[k]);
            T0[k] += 4.0 * (creal(z0[k]) * ur + cimag(z0[k]) * ui) - w * (x0r * x0r - x0i * x0i);
            T1[k] += 4.0 * (creal(z1[k]) * ur + cimag(z1[k]) * ui) - 2.0 * w * (x0r * x1r - x0i * x1i);
            T2[k] += 4.0 * (creal(z2[k]) * ur + cimag(z2[k]) * ui) - w * (x1r * x1r - x1i * x1i);
        }
    } else {
        double w = 4.0 * v2_w;
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (long k = 0; k < n; k++) {
            double ur = creal(u[k]), ui = cimag(u[k]);
            double x0r = creal(v1x[k]), x0i = cimag(v1x[k]);
            double x1r = creal(v1y[k]), x1i = cimag(v1y[k]);
            double y0r = creal(v2x[k]), y0i = cimag(v2x[k]);
            double y1r = creal(v2y[k]), y1i = cimag(v2y[k]);
            T0[k] += 4.0 * (creal(z0[k]) * ur + cimag(z0[k]) * ui) - w * (x0r * y0r + x0i * y0i);
            T1[k] += 4.0 * (creal(z1[k]) * ur + cimag(z1[k]) * ui)
                   - w * (x0r * y1r + x0i * y1i + x1r * y0r + x1i * y0i);
            T2[k] += 4.0 * (creal(z2[k]) * ur + cimag(z2[k]) * ui) - w * (x1r * y1r + x1i * y1i);
        }
    }
}
