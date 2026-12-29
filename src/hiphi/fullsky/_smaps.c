/* Scalar lensing-response kernels S(y) = delta <A(n) conj(C(n'))> / delta phi(y) on Gauss-Legendre rings, for the
   two-centre N1 calculation (fullsky/biases.py).  n = (tc, pi), n' = (tc, 0); every kernel is a tabulated one-dimensional
   profile of the angle to its centre (6-point Lagrange interpolation) times spin phases.
   Profiles are evaluated for the centre n'; those of the legs at n are taken at the pixel rotated by pi.
   The flat-sky versions (s_maps_r_flat, s_maps_cart, contract_cart; flatsky/twocentre.py) do the same in the plane.
   nthreads: OpenMP threads (ignored when compiled without OpenMP). */
#ifdef HIPHI_PYMODULE
#include "../_module.h"
HIPHI_MODULE(_smaps)
#endif
#include <math.h>
#include <complex.h>
#include <stddef.h>
#include <stdint.h>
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

/* The exported kernels below return 0 on success and nonzero when a heap allocation failed (the output is then
   incomplete; the Python wrappers raise MemoryError). Inside parallel regions a thread whose allocation fails sets
   its flag (OR-reduced into `status`), skips its work and still takes part in every worksharing construct. */

#define BLK 32    /* points per ring evaluated together, so that the loops over them vectorize */
/* The kernel S of a pair of legs a (at x) and c (at y) is the sum over the sky components b of
   a0 conj(c1) + conj(c0) a1 + a3 conj(c5) + a2 conj(c4) + conj(c2) a4 + conj(c3) a5
   for the 6 profiles of each.  Every term pairs equal spins at y, so S = P sum_b q^b [R0 + q R+ + conj(q) R-] with real R,
   P = ec_a^sA conj(ec_c^sC) and q = conj(ey_a) ey_c */
typedef struct { double ec_r[9][BLK], ec_i[9][BLK]; double ey_r[BLK], ey_i[BLK]; } pts_t;

/* interpolation weights and spin phases of point jj at separation beta (between grid points of the table) */
static inline void fill_pt(int jj, double beta, double complex ec, double complex ey, int64_t ngrid, double dx, int pad,
                           int *idx, double w[6][BLK], pts_t *P) {
    double t = beta / dx + pad;
    int64_t i = (int64_t)floor(t);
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
        const double *t = T + (int64_t)idx[jj] * nprof;
        double *o = tmp + (int64_t)jj * nprof;
        double w0 = w[0][jj], w1 = w[1][jj], w2 = w[2][jj], w3 = w[3][jj], w4 = w[4][jj], w5 = w[5][jj];
        #pragma omp simd
        for (int p = 0; p < nprof; p++)
            o[p] = w0 * t[p] + w1 * t[p + nprof] + w2 * t[p + 2 * nprof] + w3 * t[p + 3 * nprof]
                   + w4 * t[p + 4 * nprof] + w5 * t[p + 5 * nprof];
    }
    for (int p = 0; p < nprof; p++)
        for (int jj = 0; jj < bn; jj++) v[(int64_t)p * BLK + jj] = tmp[(int64_t)jj * nprof + p];
}

/* S of one pair at bn points: leg a from (va, Pa), leg c from (vc, Pc), with precomputed
   q = conj(ey_a) * ey_c (qr, qi) and q^2 (q2r, q2i), scaled in imaginary part by q_sgn (+1 or -1 for conj(q)). */
typedef struct { int ja[3], jc[3], sA, sC; } pair_info_t;

static inline void compute_q(int bn, const pts_t *Pa, const pts_t *Pc,
                             double *restrict qr, double *restrict qi,
                             double *restrict q2r, double *restrict q2i) {
    #pragma omp simd
    for (int k = 0; k < bn; k++) {
        qr[k] = Pa->ey_r[k] * Pc->ey_r[k] + Pa->ey_i[k] * Pc->ey_i[k];
        qi[k] = Pa->ey_r[k] * Pc->ey_i[k] - Pa->ey_i[k] * Pc->ey_r[k];
        q2r[k] = qr[k] * qr[k] - qi[k] * qi[k];
        q2i[k] = 2.0 * qr[k] * qi[k];
    }
}

static inline void pair_blk_q(int bn, const double *va, const double *vc, const pair_info_t *pi,
                              const pts_t *Pa, const pts_t *Pc, const double *qr, const double *qi,
                              const double *q2r, const double *q2i, double q_sgn,
                              double *restrict Sr, double *restrict Si) {
    double tr[BLK], ti[BLK];
    #pragma omp simd
    for (int k = 0; k < bn; k++) { tr[k] = 0.0; ti[k] = 0.0; }
    for (int j = 0; j < 3; j++) {
        if (pi->ja[j] < 0 || pi->jc[j] < 0) continue;
        const double *a = va + (int64_t)pi->ja[j] * BLK, *c = vc + (int64_t)pi->jc[j] * BLK;
        #define A(n) a[(n) * BLK + k]
        #define C(n) c[(n) * BLK + k]
        if (j == 0) {
            #pragma omp simd
            for (int k = 0; k < bn; k++) {
                double r0 = A(0) * C(1) + C(0) * A(1), rp = A(3) * C(5) + C(3) * A(5), rm = A(2) * C(4) + C(2) * A(4);
                tr[k] += r0 + qr[k] * (rp + rm);
                ti[k] += (q_sgn * qi[k]) * (rp - rm);
            }
        } else {
            double sg = (j == 1 ? 1.0 : -1.0) * q_sgn;
            #pragma omp simd
            for (int k = 0; k < bn; k++) {
                double r0 = A(0) * C(1) + C(0) * A(1), rp = A(3) * C(5) + C(3) * A(5), rm = A(2) * C(4) + C(2) * A(4);
                double x = r0 + qr[k] * (rp + rm), y = (q_sgn * qi[k]) * (rp - rm), zi = sg * q2i[k];
                tr[k] += q2r[k] * x - zi * y;
                ti[k] += q2r[k] * y + zi * x;
            }
        }
        #undef A
        #undef C
    }
    const double *ar = Pa->ec_r[4 + pi->sA], *ai = Pa->ec_i[4 + pi->sA],
                 *cr = Pc->ec_r[4 + pi->sC], *ci = Pc->ec_i[4 + pi->sC];
    #pragma omp simd
    for (int k = 0; k < bn; k++) {
        double pr = ar[k] * cr[k] + ai[k] * ci[k], pim = ai[k] * cr[k] - ar[k] * ci[k];
        Sr[k] = pr * tr[k] - pim * ti[k];
        Si[k] = pr * ti[k] + pim * tr[k];
    }
}

static inline void build_pair_info(int npair, const int *pa, const int *pc_, const int *comp,
                                   const int *ofs, const int *psc, pair_info_t *pinfo) {
    for (int q = 0; q < npair; q++) {
        int a = pa[q], c = pc_[q], sA = 0, sC = 0;
        for (int j = 0; j < 3; j++) {
            int ja = comp[3 * a + j] < 0 ? -1 : ofs[a] + 6 * comp[3 * a + j];
            int jc = comp[3 * c + j] < 0 ? -1 : ofs[c] + 6 * comp[3 * c + j];
            pinfo[q].ja[j] = ja;
            pinfo[q].jc[j] = jc;
            if (ja >= 0) sA = psc[ja];
            if (jc >= 0) sC = psc[jc];
        }
        pinfo[q].sA = sA;
        pinfo[q].sC = sC;
    }
}

/* legs: ofs[leg] = first profile of the leg, comp[leg*3 + j] = index of the block (6 profiles) of sky component j
   (j = 0, +2, -2) within the leg, or -1 if absent. */
/* tab here is (ngrid, nprof), transposed so that the 6-point sum runs over contiguous profiles */
int s_maps_r(int nring, const double *theta, const double *wr, int nphi, double tc, int nprof, int64_t ngrid,
              double dx, int pad, const double *tab, const int *psc, const int *ofs,
              const int *comp, int npair, const int *pa, const int *pc_, double *F, int nthreads) {
    double sc = sin(tc), cc = cos(tc);
    int nh = nphi / 2, nq = nh / 2 + 1;
    double *sp_tab = (double *)malloc((size_t)nq * 2 * sizeof(double));
    pair_info_t *pinfo = (pair_info_t *)malloc((size_t)(npair > 0 ? npair : 1) * sizeof(pair_info_t));
    if (!sp_tab || !pinfo) { free(sp_tab); free(pinfo); return 1; }
    build_pair_info(npair, pa, pc_, comp, ofs, psc, pinfo);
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
                double w1[6][BLK], w2[6][BLK], qr[BLK], qi[BLK], q2r[BLK], q2i[BLK];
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
                compute_q(bn, &P2, &P1, qr, qi, q2r, q2i);
                for (int q = 0; q < npair; q++) {
                    double s1r[BLK], s1i[BLK], s2r[BLK], s2i[BLK];
                    pair_blk_q(bn, v2, v1, &pinfo[q], &P2, &P1, qr, qi, q2r, q2i, 1.0, s1r, s1i);
                    pair_blk_q(bn, v1, v2, &pinfo[q], &P1, &P2, qr, qi, q2r, q2i, -1.0, s2r, s2i);
                    double *Fq = F + ((int64_t)q * nring + ir) * nphi;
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
    free(pinfo);
    free(sp_tab);
    return status;
}


/* N1 contractions of the coefficient arrays A (npair x 2na doubles, interleaved re, im): for u < nu,
   xv[u] = sum_k w[odd_u][k] (Re a Re b - s1_u Im a Im b), a = A[i1_u], b = A[i2_u]; w: (2, na).
   Chunks are summed in a fixed order, so the result does not depend on the number of threads. */
int contract_s(int64_t na, const double *A, const double *w, int nu, const int *i1, const int *i2, const int *odd,
               const int *s1, double *xv, int nthreads) {
    const int64_t CH = 512;
    int64_t nch = (na + CH - 1) / CH;
    double *acc = (double *)malloc(((size_t)nch * nu + 1) * sizeof(double));
    if (!acc) return 1;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t c = 0; c < nch; c++) {
        int64_t k0 = c * CH, k1 = k0 + CH < na ? k0 + CH : na;
        for (int u = 0; u < nu; u++) {
            const double *a = A + 2 * na * i1[u], *b = A + 2 * na * i2[u], *wk = w + na * odd[u];
            double sg = s1[u], sum = 0;
            #pragma omp simd reduction(+:sum)
            for (int64_t k = k0; k < k1; k++) sum += wk[k] * (a[2 * k] * b[2 * k] - sg * a[2 * k + 1] * b[2 * k + 1]);
            acc[c * nu + u] = sum;
        }
    }
    for (int u = 0; u < nu; u++) xv[u] = 0;
    for (int64_t c = 0; c < nch; c++)
        for (int u = 0; u < nu; u++) xv[u] += acc[c * nu + u];
    free(acc);
    return 0;
}

/* as contract_s, keeping the multipoles apart: A in ducc order (l = m..lmax for m = 0..mmax); xv: (nu, lmax + 1) */
int contract_l(int lmax, int mmax, int64_t na, const double *A, const double *w, int nu, const int *i1, const int *i2,
               const int *odd, const int *s1, double *xv, int nthreads) {
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int u = 0; u < nu; u++) {
        double *o = xv + (int64_t)u * (lmax + 1);
        for (int l = 0; l <= lmax; l++) o[l] = 0;
        const double *a = A + 2 * na * i1[u], *b = A + 2 * na * i2[u], *wk = w + na * odd[u];
        double sg = s1[u];
        int64_t ofs = 0;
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

/* The point at (dX, dY) from the centre c' (sg = 1) or its partner rotated by pi about the origin (sg = -1).  S is a scalar at y,
   so the Cartesian frame can be used there: the phase of a profile is ec^(sc - sy), and (-1)^sy times that for the
   partner, which is ey = sg ec. */
static inline void fill_pt_flat(int jj, double dX, double dY, double sg, int64_t ngrid, double dx, int pad,
                                int *idx, double w[6][BLK], pts_t *P) {
    double b = hypot(dX, dY);
    double complex ec = b > 0 ? (dX + I * dY) / b : 1.0;
    fill_pt(jj, b, ec, sg * ec, ngrid, dx, pad, idx, w, P);
}

int s_maps_r_flat(int nring, const double *theta, const double *wr, int nphi, double tc, int nprof, int64_t ngrid,
              double dx, int pad, const double *tab, const int *psc, const int *ofs,
              const int *comp, int npair, const int *pa, const int *pc_, double *F, int nthreads) {
    int nh = nphi / 2, nq = nh / 2 + 1;
    double *sp_tab = (double *)malloc((size_t)nq * 2 * sizeof(double));
    pair_info_t *pinfo = (pair_info_t *)malloc((size_t)(npair > 0 ? npair : 1) * sizeof(pair_info_t));
    if (!sp_tab || !pinfo) { free(sp_tab); free(pinfo); return 1; }
    build_pair_info(npair, pa, pc_, comp, ofs, psc, pinfo);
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
            double rho = theta[ir], w = -0.5 * wr[ir];
            for (int ip0 = 0; ip0 < nq; ip0 += BLK) {
                int bn = nq - ip0 < BLK ? nq - ip0 : BLK;
                int i1[BLK], i2[BLK];
                double w1[6][BLK], w2[6][BLK], qr[BLK], qi[BLK], q2r[BLK], q2i[BLK];
                pts_t P1, P2;
                for (int jj = 0; jj < bn; jj++) {
                    int ip = ip0 + jj;
                    double rx = rho * cp_tab[ip], ry = rho * sp_tab[ip];
                    fill_pt_flat(jj, rx - tc, ry, 1, ngrid, dx, pad, i1, w1, &P1);
                    fill_pt_flat(jj, -rx - tc, -ry, -1, ngrid, dx, pad, i2, w2, &P2);
                }
                interp_blk(bn, nprof, tab, i1, w1, v1, tmp);
                interp_blk(bn, nprof, tab, i2, w2, v2, tmp);
                compute_q(bn, &P2, &P1, qr, qi, q2r, q2i);
                for (int q = 0; q < npair; q++) {
                    double s1r[BLK], s1i[BLK], s2r[BLK], s2i[BLK];
                    pair_blk_q(bn, v2, v1, &pinfo[q], &P2, &P1, qr, qi, q2r, q2i, 1.0, s1r, s1i);
                    pair_blk_q(bn, v1, v2, &pinfo[q], &P1, &P2, qr, qi, q2r, q2i, -1.0, s2r, s2i);
                    double *Fq = F + ((int64_t)q * nring + ir) * nphi;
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
    free(pinfo);
    free(sp_tab);
    return status;
}

/* Cartesian grid N x N in FFT order (x_i = i D for i < N/2, (i - N) D otherwise), cap of radius tcap about the
   midpoint with a sin^2 taper of width ctw at its edge, pixel weight D^2.  Writes R = Re S + Im S (npair, N, N) using
   S(x, -y) = conj S(x, y) (one evaluation per quadrant point gives four pixels). */
int s_maps_cart(int N, double D, double tc, double tcap, double ctw, int nprof, int64_t ngrid, double dx, int pad,
                 const double *tab, const int *psc, const int *ofs, const int *comp, int npair,
                 const int *pa, const int *pc_, double *R, int nthreads) {
    int64_t NN = (int64_t)N * N;
    int nh = N / 2;
    pair_info_t *pinfo = (pair_info_t *)malloc((size_t)(npair > 0 ? npair : 1) * sizeof(pair_info_t));
    if (!pinfo) return 1;
    build_pair_info(npair, pa, pc_, comp, ofs, psc, pinfo);
    int status = 0;
    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        #pragma omp for schedule(static)
        for (int64_t idx = 0; idx < (int64_t)npair * NN; idx++) R[idx] = 0.0;

        double *v1 = (double *)malloc((size_t)nprof * BLK * sizeof(double));
        double *v2 = (double *)malloc((size_t)nprof * BLK * sizeof(double));
        double *tmp = (double *)malloc((size_t)nprof * BLK * sizeof(double));
        if (!v1 || !v2 || !tmp) status = 1;
        double wb[BLK];
        #pragma omp for schedule(dynamic, 2)
        for (int i = 0; i < nh; i++) {
            if (status) continue;
            double X = i * D;
            if (X >= tcap) continue;
            int jmax = (int)ceil(sqrt(tcap * tcap - X * X) / D);
            if (jmax > nh) jmax = nh;
            while (jmax > 0 && hypot(X, (jmax - 1) * D) >= tcap) jmax--;
            int64_t ip = i, im = (N - i) % N;
            for (int j0 = 0; j0 < jmax; j0 += BLK) {
                int bn = jmax - j0 < BLK ? jmax - j0 : BLK;
                int i1[BLK], i2[BLK];
                double w1[6][BLK], w2[6][BLK], qr[BLK], qi[BLK], q2r[BLK], q2i[BLK];
                pts_t P1, P2;
                for (int jj = 0; jj < bn; jj++) {
                    double Y = (j0 + jj) * D, rho = hypot(X, Y);
                    double u = ctw > 0 ? (tcap - rho) / ctw : 1.0;
                    double sw = u >= 1.0 ? 1.0 : sin(0.5 * M_PI * u);
                    wb[jj] = -0.5 * D * D * sw * sw;
                    fill_pt_flat(jj, X - tc, Y, 1, ngrid, dx, pad, i1, w1, &P1);
                    fill_pt_flat(jj, -X - tc, -Y, -1, ngrid, dx, pad, i2, w2, &P2);
                }
                interp_blk(bn, nprof, tab, i1, w1, v1, tmp);
                interp_blk(bn, nprof, tab, i2, w2, v2, tmp);
                compute_q(bn, &P2, &P1, qr, qi, q2r, q2i);
                for (int q = 0; q < npair; q++) {
                    double s1r[BLK], s1i[BLK], s2r[BLK], s2i[BLK];
                    pair_blk_q(bn, v2, v1, &pinfo[q], &P2, &P1, qr, qi, q2r, q2i, 1.0, s1r, s1i);
                    pair_blk_q(bn, v1, v2, &pinfo[q], &P1, &P2, qr, qi, q2r, q2i, -1.0, s2r, s2i);
                    double *Rq_ip = R + ((int64_t)q * N + ip) * N;
                    double *Rq_im = R + ((int64_t)q * N + im) * N;
                    for (int jj = 0; jj < bn; jj++) {
                        int64_t jp = j0 + jj, jm = (N - jp) % N;
                        double w = wb[jj];
                        double r1 = w * s1r[jj], m1 = w * s1i[jj], r2 = w * s2r[jj], m2 = w * s2i[jj];
                        Rq_ip[jm] = r1 - m1;       /* (x, -y): conj s1 */
                        Rq_im[jp] = r2 - m2;       /* (-x, y): conj s2 */
                        Rq_ip[jp] = r1 + m1;       /* (x, y) */
                        Rq_im[jm] = r2 + m2;       /* (-x, -y) */
                    }
                }
            }
        }
        free(tmp);
        free(v1);
        free(v2);
    }
    free(pinfo);
    return status;
}

/* Unpack S~(k) and S~(-k) under the four symmetry flags (0: stored, 1: swap, 2: conj, 3: both) into real/imag arrays.
   Because sp(-kx, ky) = conj(sp(kx, ky)) and sm(-kx, ky) = conj(sm(kx, ky)), the contraction at (-kx, ky) is the exact
   complex conjugate of that at (kx, ky), so summing over ix = 0..N/2 with weight 2 (1 on ix = 0, N/2) and taking the
   real part gives the exact real result in half the work. */
static inline void unpack_pm(int npair, int64_t off_p, int64_t off_n, int64_t stride, const double complex *H,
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
    int64_t stride = (int64_t)N * nk;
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
                unpack_pm(npair, (int64_t)ix * nk + iy, (int64_t)nx * nk + iy, stride, H, Pr, Pi, Mr, Mi);
                for (int iq = 0; iq < nquad; iq++) {
                    const int *Q = qi + 4 * iq, *W = sw + 4 * iq;
                    int r1 = 4 * Q[0] + W[0], r2 = 4 * Q[1] + W[1], r3 = 4 * Q[2] + W[2], r4 = 4 * Q[3] + W[3];
                    double v = w * ((Pr[r1] * Mr[r2] - Pi[r1] * Mi[r2]) + (Pr[r3] * Mr[r4] - Pi[r3] * Mi[r4])
                                  + (Mr[r1] * Pr[r2] - Mi[r1] * Pi[r2]) + (Mr[r3] * Pr[r4] - Mi[r3] * Pi[r4]));
                    if (cl) {
                        acc[iq] += v;
                    } else {
                        double *A = acc + (int64_t)iq * nb;
                        if (i0 >= 0 && i0 <= Lh) A[i0] += (1.0 - f) * v;
                        if (i0 + 1 >= 0 && i0 + 1 <= Lh) A[i0 + 1] += f * v;
                    }
                }
            }
        }
        if (!status) {
            #pragma omp critical
            for (int64_t k = 0; k < (int64_t)nquad * nb; k++) out[k] += acc[k];
        }
        free(buf);
        free(acc);
    }
    return status;
}

/* Fused real-space accumulation for FlatSkyBiases.N1u_points (_accum_auto):
   T[0..2] += 4 Re(Z conj(U) - v2_w V1 conj(V2)); conj_sig != 0 uses V2 = conj_sig * conj(V1). */
void accum_auto_c(int64_t n, double *T0, double *T1, double *T2, const double complex *u, const double complex *v1x,
                  const double complex *v1y, const double complex *z0, const double complex *z1,
                  const double complex *z2, const double complex *v2x, const double complex *v2y,
                  double v2_w, int conj_sig, int nthreads) {
    if (v2_w == 0.0) {
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int64_t k = 0; k < n; k++) {
            double ur = creal(u[k]), ui = cimag(u[k]);
            T0[k] += 4.0 * (creal(z0[k]) * ur + cimag(z0[k]) * ui);
            T1[k] += 4.0 * (creal(z1[k]) * ur + cimag(z1[k]) * ui);
            T2[k] += 4.0 * (creal(z2[k]) * ur + cimag(z2[k]) * ui);
        }
    } else if (conj_sig != 0) {
        double w = 4.0 * v2_w * conj_sig;
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int64_t k = 0; k < n; k++) {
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
        for (int64_t k = 0; k < n; k++) {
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

/* Fused Hankel transform + pair contraction for flatsky/twocentre.py low_flush:
   For each azimuthal mode m = 0..mc (parallelized with OpenMP, avoiding OpenBLAS thread contention):
     P_m = Gp[m] @ Jtab[m]  (M x n_r) @ (n_r x nL) -> (M x nL), where M = nb * npair;
     Nm_m = Gn[m-1] @ Jtab[m] for m >= 1;
   and accumulates into pv[nprod, nb, nL] (matrix != 0) or pv[nprod, nb] (matrix == 0, weighted by wl[nL]).
   Gp has row stride `stride_m` doubles between consecutive m (allowing nb < nchunk without copying). */
static inline void dgemm_small(int M, int K, int N, const double *A, const double *B, double *restrict C) {
    int i = 0;
    for (; i + 3 < M; i += 4) {
        double *c0 = C + (int64_t)i * N, *c1 = c0 + N, *c2 = c1 + N, *c3 = c2 + N;
        const double *a0 = A + (int64_t)i * K, *a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K;
        for (int j = 0; j < N; j++) { c0[j] = 0; c1[j] = 0; c2[j] = 0; c3[j] = 0; }
        for (int k = 0; k < K; k++) {
            const double *bk = B + (int64_t)k * N;
            double v0 = a0[k], v1 = a1[k], v2 = a2[k], v3 = a3[k];
            #pragma omp simd
            for (int j = 0; j < N; j++) {
                double bj = bk[j];
                c0[j] += v0 * bj;
                c1[j] += v1 * bj;
                c2[j] += v2 * bj;
                c3[j] += v3 * bj;
            }
        }
    }
    for (; i < M; i++) {
        double *ci = C + (int64_t)i * N;
        const double *ai = A + (int64_t)i * K;
        for (int j = 0; j < N; j++) ci[j] = 0;
        for (int k = 0; k < K; k++) {
            const double *bk = B + (int64_t)k * N;
            double vi = ai[k];
            #pragma omp simd
            for (int j = 0; j < N; j++) ci[j] += vi * bk[j];
        }
    }
}

int hankel_low_c(int mc, int nb, int npair, int n_r, int nL, int64_t stride_m,
                 const double *Gp, const double *Gn, const double *Jtab, const double *wl,
                 int nprod, const int *pi1, const int *pi2, const int *pdf,
                 int matrix, double *pv, int nthreads) {
    int M = nb * npair;
    int64_t pv_len = (int64_t)nprod * nb * (matrix ? nL : 1);
    for (int64_t idx = 0; idx < pv_len; idx++) pv[idx] = 0.0;
    int status = 0;
    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        double *Pm = (double *)malloc(((size_t)M * nL + 1) * sizeof(double));
        double *Nm = (double *)malloc(((size_t)M * nL + 1) * sizeof(double));
        double *ploc = (double *)calloc((size_t)pv_len + 1, sizeof(double));
        if (!Pm || !Nm || !ploc) status = 1;
        #pragma omp for schedule(dynamic, 2)
        for (int m = 0; m <= mc; m++) {
            if (status) continue;
            const double *Jm = Jtab + (int64_t)m * n_r * nL;
            dgemm_small(M, n_r, nL, Gp + (int64_t)m * stride_m, Jm, Pm);
            if (m == 0) {
                for (int ip = 0; ip < nprod; ip++) {
                    int i1 = pi1[ip], i2 = pi2[ip];
                    for (int k = 0; k < nb; k++) {
                        const double *a1 = Pm + ((int64_t)k * npair + i1) * nL;
                        const double *a2 = Pm + ((int64_t)k * npair + i2) * nL;
                        if (matrix) {
                            double *o = ploc + ((int64_t)ip * nb + k) * nL;
                            #pragma omp simd
                            for (int l = 0; l < nL; l++) o[l] += a1[l] * a2[l];
                        } else {
                            double s = 0.0;
                            #pragma omp simd reduction(+:s)
                            for (int l = 0; l < nL; l++) s += wl[l] * a1[l] * a2[l];
                            ploc[(int64_t)ip * nb + k] += s;
                        }
                    }
                }
            } else {
                dgemm_small(M, n_r, nL, Gn + (int64_t)(m - 1) * stride_m, Jm, Nm);
                double sg = (m & 1) ? -1.0 : 1.0;
                for (int ip = 0; ip < nprod; ip++) {
                    int i1 = pi1[ip], i2 = pi2[ip], df = pdf[ip];
                    double mult = (df == 1 || df == 3) ? sg : 1.0;
                    int cross = (df == 0 || df == 3);
                    for (int k = 0; k < nb; k++) {
                        const double *a1 = Pm + ((int64_t)k * npair + i1) * nL;
                        const double *b1 = Nm + ((int64_t)k * npair + i1) * nL;
                        const double *a2 = Pm + ((int64_t)k * npair + i2) * nL;
                        const double *b2 = Nm + ((int64_t)k * npair + i2) * nL;
                        if (matrix) {
                            double *o = ploc + ((int64_t)ip * nb + k) * nL;
                            if (cross) {
                                #pragma omp simd
                                for (int l = 0; l < nL; l++) o[l] += mult * (a1[l] * b2[l] + b1[l] * a2[l]);
                            } else {
                                #pragma omp simd
                                for (int l = 0; l < nL; l++) o[l] += mult * (a1[l] * a2[l] + b1[l] * b2[l]);
                            }
                        } else {
                            double s = 0.0;
                            if (cross) {
                                #pragma omp simd reduction(+:s)
                                for (int l = 0; l < nL; l++) s += wl[l] * (a1[l] * b2[l] + b1[l] * a2[l]);
                            } else {
                                #pragma omp simd reduction(+:s)
                                for (int l = 0; l < nL; l++) s += wl[l] * (a1[l] * a2[l] + b1[l] * b2[l]);
                            }
                            ploc[(int64_t)ip * nb + k] += mult * s;
                        }
                    }
                }
            }
        }
        if (!status) {
            #pragma omp critical
            for (int64_t idx = 0; idx < pv_len; idx++) pv[idx] += ploc[idx];
        }
        free(ploc);
        free(Nm);
        free(Pm);
    }
    return status;
}

/* Fused Q[4, ngam] accumulation for FullSkyBiases.N1u_lowL:
   px: (nM, nxk, ngam) real (is_complex=0) or interleaved complex128 (is_complex=1);
   py: NULL when auto_mode != 0 (uses conj(px) with factor 0.5), else (nM, nyk, ngam) conjugated on the fly;
   Q: (4, ngam) real (is_complex=0) or interleaved complex128 (is_complex=1), zero-initialized by caller.
   msym_pos != 0: for iM > 0 (M > 0), adds each link to both lab[il] and lflip[il]. */
void accum_lowL_q(int nM, int nxk, int nyk, int ngam, int nlinks, int is_complex, int auto_mode, int msym_pos,
                  const int *lk1, const int *lk2, const int *lab, const int *lflip,
                  const double *px, const double *py, double *Q) {
    double fac = auto_mode ? 0.5 : 1.0;
    if (!is_complex) {
        for (int iM = 0; iM < nM; iM++) {
            const double *pxm = px + (int64_t)iM * nxk * ngam;
            const double *pym = auto_mode ? pxm : (py + (int64_t)iM * nyk * ngam);
            int dbl = msym_pos && iM > 0;
            for (int il = 0; il < nlinks; il++) {
                const double *a = pxm + (int64_t)lk1[il] * ngam;
                const double *b = pym + (int64_t)lk2[il] * ngam;
                double *q0 = Q + (int64_t)lab[il] * ngam;
                if (dbl) {
                    double *q1 = Q + (int64_t)lflip[il] * ngam;
                    #pragma omp simd
                    for (int g = 0; g < ngam; g++) {
                        double v = fac * a[g] * b[g];
                        q0[g] += v;
                        q1[g] += v;
                    }
                } else {
                    #pragma omp simd
                    for (int g = 0; g < ngam; g++) q0[g] += fac * a[g] * b[g];
                }
            }
        }
    } else {
        int64_t ng2 = 2 * (int64_t)ngam;
        for (int iM = 0; iM < nM; iM++) {
            const double *pxm = px + (int64_t)iM * nxk * ng2;
            const double *pym = auto_mode ? pxm : (py + (int64_t)iM * nyk * ng2);
            int dbl = msym_pos && iM > 0;
            for (int il = 0; il < nlinks; il++) {
                const double *a = pxm + (int64_t)lk1[il] * ng2;
                const double *b = pym + (int64_t)lk2[il] * ng2;
                double *q0 = Q + (int64_t)lab[il] * ng2;
                if (dbl) {
                    double *q1 = Q + (int64_t)lflip[il] * ng2;
                    #pragma omp simd
                    for (int g = 0; g < ngam; g++) {
                        double ar = a[2 * g], ai = a[2 * g + 1], br = b[2 * g], bi = b[2 * g + 1];
                        double vr = fac * (ar * br + ai * bi), vi = fac * (ai * br - ar * bi);
                        q0[2 * g] += vr; q0[2 * g + 1] += vi;
                        q1[2 * g] += vr; q1[2 * g + 1] += vi;
                    }
                } else {
                    #pragma omp simd
                    for (int g = 0; g < ngam; g++) {
                        double ar = a[2 * g], ai = a[2 * g + 1], br = b[2 * g], bi = b[2 * g + 1];
                        q0[2 * g] += fac * (ar * br + ai * bi);
                        q0[2 * g + 1] += fac * (ai * br - ar * bi);
                    }
                }
            }
        }
    }
}
