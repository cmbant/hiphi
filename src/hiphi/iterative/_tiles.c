/* Kernels of the curved-sky tile preconditioner (curvedtiles.py): pixel covariance matrices, their pivoted Cholesky
 * factors, and the application of the tile factors.  The first two are serial (called from a thread pool). */
#ifdef HIPHI_PYMODULE
#include "../_module.h"
HIPHI_MODULE(_tiles)
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Covariance between na and nb points, (x, y, z) or for spin 2 (x, e_theta, e_phi) as rows of ncol = 3 or 9 doubles,
 * from tables of the correlation functions with steps dt in the chord.  Spin 0: out (na, nb).  Spin 2: out (2 na, 2 nb),
 * Q before U, from xi_+ (tab0) and xi_- (tab1). */
void tile_kernel(int spin, int64_t na, const double *a, int64_t nb, const double *b, double dt, int64_t ntab,
                 const double *tab0, const double *tab1, double *out) {
    const double idt = 1.0 / dt;
    if (spin == 0) {
        for (int64_t i = 0; i < na; i++) {
            const double *p = a + 3 * i;
            double *o = out + i * nb;
            for (int64_t j = 0; j < nb; j++) {
                const double *q = b + 3 * j;
                double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
                double t = sqrt(dx * dx + dy * dy + dz * dz) * idt;
                int64_t k = (int64_t)t;
                if (k > ntab - 2) { k = ntab - 2; t = ntab - 1; }
                t -= k;
                o[j] = tab0[k] + t * (tab0[k + 1] - tab0[k]);
            }
        }
        return;
    }
    const int64_t nc = 2 * nb;
    for (int64_t i = 0; i < na; i++) {
        const double *p = a + 9 * i;
        double *oq = out + i * nc, *ou = out + (na + i) * nc;
        for (int64_t j = 0; j < nb; j++) {
            const double *q = b + 9 * j;
            double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
            double t = sqrt(dx * dx + dy * dy + dz * dz) * idt;
            int64_t k = (int64_t)t;
            if (k > ntab - 2) { k = ntab - 2; t = ntab - 1; }
            t -= k;
            double xp = 0.5 * (tab0[k] + t * (tab0[k + 1] - tab0[k])), xm = 0.5 * (tab1[k] + t * (tab1[k + 1] - tab1[k]));
            /* exp(2 i psi) of the geodesic at each end: z^2 / |z|^2, z = e_theta . x' + i e_phi . x' */
            double ar = p[3] * q[0] + p[4] * q[1] + p[5] * q[2], ai = p[6] * q[0] + p[7] * q[1] + p[8] * q[2];
            double br = q[3] * p[0] + q[4] * p[1] + q[5] * p[2], bi = q[6] * p[0] + q[7] * p[1] + q[8] * p[2];
            double na2 = ar * ar + ai * ai, nb2 = br * br + bi * bi;
            double ur = 1, ui = 0, vr = 1, vi = 0;
            if (na2 > 1e-24 && nb2 > 1e-24) {
                ur = (ar * ar - ai * ai) / na2; ui = 2 * ar * ai / na2;
                vr = (br * br - bi * bi) / nb2; vi = 2 * br * bi / nb2;
            }
            double sr = xp * (ur * vr + ui * vi), si = xp * (ui * vr - ur * vi);         /* u v^* */
            double dr = xm * (ur * vr - ui * vi), di = xm * (ui * vr + ur * vi);         /* u v   */
            oq[j] = sr + dr; oq[nb + j] = di - si;
            ou[j] = di + si; ou[nb + j] = sr - dr;
        }
    }
}

/* Partial pivoted Cholesky factor of the positive matrix B (n, n): rows L[k] (n) with B ~ L^T L, until every remaining
 * diagonal element is below tol; returns the rank (at most rmax), or -1 when memory cannot be allocated. */
int64_t tile_pstrf(int64_t n, const double *B, double tol, int64_t rmax, double *L) {
    double *d = malloc((size_t)n * sizeof(double));
    if (!d) return -1;
    for (int64_t i = 0; i < n; i++) d[i] = B[i * n + i];
    int64_t r = 0;
    for (; r < rmax; r++) {
        int64_t p = 0;
        for (int64_t i = 1; i < n; i++) if (d[i] > d[p]) p = i;
        if (!(d[p] > tol)) break;
        double *restrict l = L + r * n;
        const double *restrict bp = B + p * n;
        for (int64_t i = 0; i < n; i++) l[i] = bp[i];
        for (int64_t k = 0; k < r; k++) {
            const double *restrict lk = L + k * n;
            const double c = lk[p];
            for (int64_t i = 0; i < n; i++) l[i] -= c * lk[i];
        }
        const double f = 1.0 / sqrt(d[p]);
        for (int64_t i = 0; i < n; i++) { l[i] *= f; d[i] -= l[i] * l[i]; }
        d[p] = 0;
    }
    free(d);
    return r;
}

/* BLAS and LAPACK routines (column major), from the function pointers of scipy.linalg.cython_blas and cython_lapack. */
typedef void (*gemm_t)(const char *, const char *, const int *, const int *, const int *, const double *, const double *,
                       const int *, const double *, const int *, const double *, double *, const int *);
typedef void (*syrk_t)(const char *, const char *, const int *, const int *, const double *, const double *, const int *,
                       const double *, double *, const int *);
typedef void (*trsm_t)(const char *, const char *, const char *, const char *, const int *, const int *, const double *,
                       const double *, const int *, double *, const int *);
typedef void (*potrf_t)(const char *, const int *, double *, const int *, int *);
typedef void (*syevd_t)(const char *, const char *, const int *, double *, const int *, double *, double *, const int *,
                        int *, const int *, int *);

/* Factor V (rank, n) of one tile, V^T V = D Q (Q^T D [K2 + K1 w K1] D Q)^-1 Q^T D / 4, with Q the eigenvectors of D K0 D of
 * eigenvalue above cut.  np pixels a with amplitudes d; nb data points b of weight w; tables of K0, K1 and K2 as
 * in tile_kernel.  Returns the rank, -1 when out of memory, -2 when a factorization fails. */
static int64_t tile_build(int spin, int64_t np, const double *a, const double *d, int64_t nb, const double *b, const double *w, double dt,
                int64_t ntab, const double *k0p, const double *k0m, const double *k1p, const double *k1m, const double *k2p,
                const double *k2m, double cut, float *V, void **fn) {
    gemm_t gemm = (gemm_t)fn[0];
    syrk_t syrk = (syrk_t)fn[1];
    trsm_t trsm = (trsm_t)fn[2];
    potrf_t potrf = (potrf_t)fn[3];
    syevd_t syevd = (syevd_t)fn[4];
    const int npol = spin ? 2 : 1, n = (int)(npol * np);
    const int64_t BLK = 512;
    const double one = 1, zero = 0;
    int64_t out = -1;
    double *B = malloc((size_t)n * n * sizeof(double)), *L = malloc((size_t)n * n * sizeof(double));
    double *G = NULL, *ev = NULL, *Q = NULL, *H = NULL, *Z = NULL, *work = NULL, *K = NULL;
    int *iw = NULL;
    if (!B || !L) goto end;
#define D(i) d[(i) % np]
    tile_kernel(spin, np, a, np, a, dt, ntab, k0p, k0m, B);
    for (int64_t i = 0; i < n; i++) for (int64_t j = 0; j < n; j++) B[i * n + j] *= D(i) * D(j);
    const int r = (int)tile_pstrf(n, B, 0.15 * cut, n, L);          /* rows of L: B ~ L^T L; column major (n, r) */
    if (r < 0) goto end;
    if (r == 0) { out = 0; goto end; }
    const int lw = 1 + 6 * r + 2 * r * r, liw = 3 + 5 * r;
    int info = 0;
    G = malloc((size_t)r * r * sizeof(double)); ev = malloc((size_t)r * sizeof(double));
    work = malloc((size_t)lw * sizeof(double)); iw = malloc((size_t)liw * sizeof(int));
    if (!G || !ev || !work || !iw) goto end;
    syrk("U", "T", &r, &n, &one, L, &n, &zero, G, &r);
    syevd("V", "U", &r, G, &r, ev, work, &lw, iw, &liw, &info);
    if (info) { out = -2; goto end; }
    int k0 = 0;
    while (k0 < r && !(ev[k0] > cut)) k0++;
    const int m = r - k0;
    if (m == 0) { out = 0; goto end; }
    for (int k = k0; k < r; k++) for (int i = 0; i < r; i++) G[k * (int64_t)r + i] /= sqrt(ev[k]);
    Q = malloc((size_t)n * m * sizeof(double)); H = malloc((size_t)m * m * sizeof(double));
    Z = malloc((size_t)(n > npol * BLK ? n : npol * BLK) * m * sizeof(double));
    K = malloc((size_t)npol * BLK * n * sizeof(double));
    if (!Q || !H || !Z || !K) goto end;
    gemm("N", "N", &n, &m, &r, &one, L, &n, G + k0 * (int64_t)r, &r, &zero, Q, &n);               /* Q, then D Q */
    for (int k = 0; k < m; k++) for (int64_t i = 0; i < n; i++) Q[k * (int64_t)n + i] *= D(i);
    tile_kernel(spin, np, a, np, a, dt, ntab, k2p, k2m, B);
    gemm("N", "N", &n, &m, &n, &one, B, &n, Q, &n, &zero, Z, &n);
    gemm("T", "N", &m, &m, &n, &one, Q, &n, Z, &n, &zero, H, &m);
    const int64_t nc = spin ? 9 : 3;
    for (int64_t j0 = 0; j0 < nb; j0 += BLK) {
        const int64_t nj = nb - j0 < BLK ? nb - j0 : BLK;
        const int nr = (int)(npol * nj);
        tile_kernel(spin, nj, b + nc * j0, np, a, dt, ntab, k1p, k1m, K);         /* (nr, n) row major */
        for (int64_t i = 0; i < nr; i++) {
            const double f = sqrt(w[j0 + i % nj]);
            for (int64_t j = 0; j < n; j++) K[i * n + j] *= f;
        }
        gemm("T", "N", &nr, &m, &n, &one, K, &n, Q, &n, &zero, Z, &nr);
        syrk("U", "T", &m, &nr, &one, Z, &nr, &one, H, &m);
    }
    double tr = 0;
    for (int64_t i = 0; i < m; i++) tr += H[i * m + i];
    for (int64_t i = 0; i < m; i++) H[i * m + i] += 1e-10 * tr / m;
    potrf("U", &m, H, &m, &info);
    if (info) { out = -2; goto end; }
    trsm("R", "U", "N", "N", &n, &m, &one, H, &m, Q, &n);                 /* D Q R^-1, (n, m) column major: rows of V */
    for (int64_t i = 0; i < (int64_t)n * m; i++) V[i] = (float)(0.5 * Q[i]);
    out = m;
end:
#undef D
    free(B); free(L); free(G); free(ev); free(Q); free(H); free(Z); free(work); free(iw); free(K);
    return out;
}

/* The factors of nt tiles: pixels ao[t]:ao[t+1] of a and d, data points bo[t]:bo[t+1] of b and w.  V[t] (float) starts at
 * out + vo[t] with room for (npol np)^2 elements; rank[t] is the return value of tile_build. */
void tiles_build(int spin, int64_t nt, const int64_t *ao, const double *a, const double *d, const int64_t *bo, const double *b,
                 const double *w, double dt, int64_t ntab, const double *k0p, const double *k0m, const double *k1p,
                 const double *k1m, const double *k2p, const double *k2m, double cut, const int64_t *vo,
                 float *out, int32_t *rank, void **fn, int nthreads) {
    const int64_t nc = spin ? 9 : 3;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t t = 0; t < nt; t++)
        rank[t] = (int32_t)tile_build(spin, ao[t + 1] - ao[t], a + nc * ao[t], d + ao[t], bo[t + 1] - bo[t], b + nc * bo[t],
                                      w + bo[t], dt, ntab, k0p, k0m, k1p, k1m, k2p, k2m, cut, out + vo[t], fn);
}

/* x = sum over tiles of V^T V x on their pixels, in place.  Tile t: pixels pix[po[t]:po[t+1]], factor of rank[t] rows of
 * npol times the number of pixels: row r is scale[so[t] + r] times the 8-bit integers at V[t].  x: (npol, npix).  Returns 1 if
 * out of memory. */
int tiles_apply(int64_t ntile, const int64_t *po, const int8_t *const *V, const int64_t *so, const float *scale,
                const int64_t *pix, int npol, int64_t npix, float *x, int nthreads) {
    float *buf = malloc((size_t)(po[ntile] * npol + 1) * sizeof(float));
    int fail = !buf;
    if (fail) return 1;
#pragma omp parallel num_threads(nthreads)
    {
        int64_t nmax = 0;
        for (int64_t t = 0; t < ntile; t++) {
            if (po[t + 1] - po[t] > nmax) nmax = po[t + 1] - po[t];
        }
        float *f = malloc((size_t)(2 * nmax * npol + 1) * sizeof(float));
        if (!f) {
#pragma omp atomic write
            fail = 1;
        }
#pragma omp barrier
        if (!fail) {
            float *restrict g = f + nmax * npol;
#pragma omp for schedule(dynamic, 32)
            for (int64_t t = 0; t < ntile; t++) {
                const int64_t n = po[t + 1] - po[t], m = n * npol;
                const int64_t *restrict p = pix + po[t];
                /* scaled to keep the single precision range */
                float s = 0;
                for (int c = 0; c < npol; c++) for (int64_t i = 0; i < n; i++) s = fmaxf(s, fabsf(x[c * npix + p[i]]));
                float *restrict o = buf + po[t] * npol;
                if (!(s > 0)) { memset(o, 0, (size_t)m * sizeof(float)); continue; }
                for (int c = 0; c < npol; c++) for (int64_t i = 0; i < n; i++) f[c * n + i] = x[c * npix + p[i]] / s;
                memset(g, 0, (size_t)m * sizeof(float));
                for (int64_t r = 0; r < so[t + 1] - so[t]; r++) {
                    const int8_t *restrict v = V[t] + r * m;
                    float a = 0;
#pragma omp simd reduction(+ : a)
                    for (int64_t i = 0; i < m; i++) a += (float)v[i] * f[i];
                    a *= scale[so[t] + r] * scale[so[t] + r];
#pragma omp simd
                    for (int64_t i = 0; i < m; i++) g[i] += a * (float)v[i];
                }
                for (int64_t i = 0; i < m; i++) o[i] = s * g[i];
            }
        }
        free(f);
    }
    if (!fail) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int c = 0; c < npol; c++) {
            memset(x + c * npix, 0, (size_t)npix * sizeof(float));
            for (int64_t t = 0; t < ntile; t++) {
                const int64_t n = po[t + 1] - po[t];
                const float *o = buf + (po[t] * npol + c * n);
                for (int64_t i = 0; i < n; i++) x[c * npix + pix[po[t] + i]] += o[i];
            }
        }
    }
    free(buf);
    return fail;
}
