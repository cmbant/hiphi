/* Flat-sky kernels of the iterative code, on n x n Fourier grids (FFT ordering, interleaved complex) of which only the modes
 * inside a band are used: h[i] is the largest |k_y| of the band in row i (-1: none), so its columns are 0...h[i] and n - h[i]...n - 1.
 * No threads here: the functions do the rows i0...i1 - 1, or take items from a shared counter, for the thread pool of flatband.py.  (After a
 * parallel region OpenMP threads can spin for milliseconds, which slows the ducc0 transforms that follow several times.)
 * The second part of the file is compiled twice (it includes itself), for double and single precision (type R, names _d and _s). */
#ifndef R
#ifdef HIPHI_PYMODULE
#include "../_module.h"
HIPHI_MODULE(_flat)
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* the two column ranges j0 <= j < j1 of a band of half width h in a row of n columns */
#define HALVES(n, h) \
    for (int half = 0; half < 2; half++) \
        for (int64_t j0 = half ? (n) - (h) : 0, j1 = half ? (n) : (h) + 1, once = 1; once; once = 0)

/* y[f] = sum over the entries e with row[e] = f of c[e] x[col[e]], for nf fields of n x n modes; zero outside the band */
void permode_flat(int64_t n, int nf, int nent, const int32_t *row, const int32_t *col, const double *const *c, const int32_t *h,
                  const double *x, double *y, int64_t i0, int64_t i1) {
    for (int f = 0; f < nf; f++) for (int64_t i = i0; i < i1; i++) {
        double *restrict o = y + 2 * n * (f * n + i);
        memset(o, 0, 2 * n * sizeof(double));
        if (h[i] < 0) continue;
        for (int e = 0; e < nent; e++) if (row[e] == f) {
            const double *restrict a = c[e] + i * n, *restrict v = x + 2 * n * (col[e] * n + i);
            HALVES(n, (int64_t)h[i]) {
#pragma omp simd
                for (int64_t j = j0; j < j1; j++) { o[2 * j] += a[j] * v[2 * j]; o[2 * j + 1] += a[j] * v[2 * j + 1]; }
            }
        }
    }
}

/* sum over the band of Re(conj(a) b), for nf fields */
double dot_flat(int64_t n, int nf, const int32_t *h, const double *a, const double *b, int64_t i0, int64_t i1) {
    double s = 0;
    for (int f = 0; f < nf; f++) for (int64_t i = i0; i < i1; i++) {
        if (h[i] < 0) continue;
        const double *restrict u = a + 2 * n * (f * n + i), *restrict v = b + 2 * n * (f * n + i);
        double t = 0;
        HALVES(n, (int64_t)h[i]) {
#pragma omp simd reduction(+ : t)
            for (int64_t j = 2 * j0; j < 2 * j1; j++) t += u[j] * v[j];
        }
        s += t;
    }
    return s;
}

static inline int64_t wrap(int64_t i, int64_t n, int64_t g) { return 2 * i < n ? i : i + g - n; }    /* row or column i of the n grid in the g grid */

#define R double
#define NAME(x) x##_d
#include "_flat.c"
#undef R
#undef NAME
#define R float
#define NAME(x) x##_s
#include "_flat.c"

#define TAKE(i, next, n) for (int64_t i; (i = __atomic_fetch_add(next, 1, __ATOMIC_RELAXED)) < (n);)

/* The blocks b (size m[b], matrix A[b] of herm_pack in single precision if single[b], positions p[b] and q[b]) for K vectors of len
 * complex numbers; next: counter of the blocks, 0 at the start.  Returns 1 if out of memory. */
int strips_apply(int64_t nb, const int64_t *m, const void *const *A, const int8_t *single, const int64_t *const *p, const int64_t *const *q,
                 int64_t K, int64_t len, const double *x, double *y, int64_t *next) {
    int64_t mmax = 1;
    for (int64_t b = 0; b < nb; b++) if (m[b] > mmax) mmax = m[b];
    double *work = malloc(4 * mmax * sizeof(double));
    if (!work) return 1;
    TAKE(b, next, nb) for (int64_t k = 0; k < K; k++) {
        if (single[b]) herm_apply_s(m[b], A[b], p[b], q[b], x + 2 * k * len, y + 2 * k * len, (float *)work);
        else herm_apply_d(m[b], A[b], p[b], q[b], x + 2 * k * len, y + 2 * k * len, work);
    }
    free(work);
    return 0;
}

/* y += sum over the batches b taken from the counter `next` of V V^T x, for vectors x and y of len numbers.  The batch b is of the pairs
 * start[b]...start[b + 1] - 1 (at most NV) of a tile t and a vector k, numbered t K + k, with the same matrix V[t] (m[t] rows, r[t] columns);
 * p[t]: positions of the tile.  Threads need their own y.  Returns 1 if out of memory. */
#define NV 8
int flat_tiles_apply(int64_t nb, const int64_t *start, const int64_t *m, const int64_t *r, const void *const *V, const int64_t *const *p,
                     int single, int64_t K, int64_t len, const double *x, double *y, int64_t *next) {
    int64_t wmax = 1;
    for (int64_t b = 0; b < nb; b++) { const int64_t t = start[b] / K; if (m[t] + r[t] > wmax) wmax = m[t] + r[t]; }
    double *work = malloc(NV * wmax * sizeof(double));
    if (!work) return 1;
    TAKE(b, next, nb) {
        const int nv = (int)(start[b + 1] - start[b]);
        const int64_t t = start[b] / K;
        const int64_t *pk[NV];
        const double *xk[NV];
        double *yk[NV];
        for (int j = 0; j < nv; j++) {
            const int64_t a = start[b] + j;
            pk[j] = p[a / K]; xk[j] = x + (a % K) * len; yk[j] = y + (a % K) * len;
        }
        if (single) tile_apply_s(nv, m[t], r[t], V[t], pk, xk, yk, (float *)work);
        else tile_apply_d(nv, m[t], r[t], V[t], pk, xk, yk, work);
    }
    free(work);
    return 0;
}

#else   /* ---- for each precision ---------------------------------------------------------------------------------- */

/* The coefficients P on a g x g grid that holds the band (zero outside it): P = f w a, with real w and coefficients a, or for polarization
 * (e2 = exp(2 i phi_l) not NULL) P = f w e2 (E + iB) with E = a, B = b (NULL: 0). */
void NAME(scatter)(int64_t n, int64_t g, const int32_t *h, double f, const double *w, const double *e2, const double *a, const double *b,
                   R *restrict P, int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; i++) if (h[i] >= 0) HALVES(n, (int64_t)h[i]) {          /* (wrap is for the rows of the band) */
        const double *restrict wi = w + i * n, *restrict ai = a + 2 * i * n;
        const double *restrict e = e2 ? e2 + 2 * i * n : NULL, *restrict bi = b ? b + 2 * i * n : NULL;
        const int64_t c = half ? g - n : 0;                                             /* column j of the band is column j + c of P */
        R *restrict o = P + 2 * wrap(i, n, g) * g;
        if (!e) {
#pragma omp simd
            for (int64_t j = j0; j < j1; j++) {
                o[2 * (j + c)] = (R)(f * wi[j] * ai[2 * j]);
                o[2 * (j + c) + 1] = (R)(f * wi[j] * ai[2 * j + 1]);
            }
        } else if (bi) {
#pragma omp simd
            for (int64_t j = j0; j < j1; j++) {
                double u = f * wi[j] * (ai[2 * j] - bi[2 * j + 1]), v = f * wi[j] * (ai[2 * j + 1] + bi[2 * j]);
                o[2 * (j + c)] = (R)(u * e[2 * j] - v * e[2 * j + 1]);
                o[2 * (j + c) + 1] = (R)(u * e[2 * j + 1] + v * e[2 * j]);
            }
        } else {
#pragma omp simd
            for (int64_t j = j0; j < j1; j++) {
                double u = f * wi[j] * ai[2 * j], v = f * wi[j] * ai[2 * j + 1];
                o[2 * (j + c)] = (R)(u * e[2 * j] - v * e[2 * j + 1]);
                o[2 * (j + c) + 1] = (R)(u * e[2 * j + 1] + v * e[2 * j]);
            }
        }
    }
}

/* The reverse, from a g x gc grid: a = f w P, or E = f w (X + Y) / 2 and B = f w (X - Y) / 2i with X = conj(e2) P(l) and Y = e2 conj(P(-l)); zero outside
 * the band.  gc = g, or without e2 also g / 2 + 1: the columns k_y >= 0 of the coefficients of a real field. */
void NAME(gather)(int64_t n, int64_t g, int64_t gc, const int32_t *h, double f, const double *w, const double *e2, const R *restrict P, double *a, double *b,
                  int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; i++) {
        double *restrict ai = a + 2 * i * n, *restrict bi = e2 ? b + 2 * i * n : NULL;
        memset(ai, 0, 2 * n * sizeof(double));
        if (e2) memset(bi, 0, 2 * n * sizeof(double));
        if (h[i] < 0) continue;
        const double *restrict wi = w + i * n;
        HALVES(n, (int64_t)h[i]) {
            const int64_t c = half ? g - n : 0;
            const R *restrict p = P + 2 * wrap(i, n, g) * gc;
            const R *restrict q = P + 2 * wrap((n - i) % n, n, g) * gc;                 /* the row of -l */
            if (!e2 && half && gc < g) {
#pragma omp simd
                for (int64_t j = j0; j < j1; j++) {
                    ai[2 * j] = f * wi[j] * q[2 * (n - j)];
                    ai[2 * j + 1] = -f * wi[j] * q[2 * (n - j) + 1];
                }
                continue;
            }
            if (!e2) {
#pragma omp simd
                for (int64_t j = j0; j < j1; j++) { ai[2 * j] = f * wi[j] * p[2 * (j + c)]; ai[2 * j + 1] = f * wi[j] * p[2 * (j + c) + 1]; }
                continue;
            }
            const double *restrict e = e2 + 2 * i * n;
            for (int zero = half; zero < 2; zero++) {                                   /* column 0, and the others */
                const int64_t end = half ? n : g, k0 = zero ? j0 + !half : 0, k1 = zero ? j1 : (h[i] >= 0);
#pragma omp simd
                for (int64_t j = k0; j < k1; j++) {
                    const int64_t k = zero ? end - j : 0;
                    double xr = e[2 * j] * p[2 * (j + c)] + e[2 * j + 1] * p[2 * (j + c) + 1];
                    double xi = e[2 * j] * p[2 * (j + c) + 1] - e[2 * j + 1] * p[2 * (j + c)];
                    double yr = e[2 * j] * q[2 * k] + e[2 * j + 1] * q[2 * k + 1];
                    double yi = e[2 * j + 1] * q[2 * k] - e[2 * j] * q[2 * k + 1];
                    double s = 0.5 * f * wi[j];
                    ai[2 * j] = s * (xr + yr);
                    ai[2 * j + 1] = s * (xi + yi);
                    bi[2 * j] = s * (xi - yi);
                    bi[2 * j + 1] = s * (yr - xr);
                }
            }
        }
    }
}

/* Storage of a Hermitian m x m matrix H: the rows of its upper triangle, row i as the m - i real parts and then the m - i imaginary
 * parts, m (m + 1) numbers in all */
void NAME(herm_pack)(int64_t m, const double *H, R *restrict A) {
    for (int64_t i = 0; i < m; i++) {
        const double *restrict v = H + 2 * i * m;
        for (int64_t j = i; j < m; j++) { A[j - i] = (R)v[2 * j]; A[j - i + m - i] = (R)v[2 * j + 1]; }
        A += 2 * (m - i);
    }
}

/* y = H x at the positions p of the complex arrays x and y, and its conjugate at the positions q of y (NULL: none), with work space of 4 m
 * numbers */
static void NAME(herm_apply)(int64_t m, const R *restrict A, const int64_t *restrict p, const int64_t *q, const double *restrict x,
                             double *restrict y, R *restrict work) {
    R *restrict a = work, *restrict b = work + m, *restrict u = work + 2 * m, *restrict v = work + 3 * m;
    for (int64_t i = 0; i < m; i++) { a[i] = (R)x[2 * p[i]]; b[i] = (R)x[2 * p[i] + 1]; }
    memset(u, 0, 2 * m * sizeof(R));
    for (int64_t i = 0; i < m; i++) {
        const int64_t k = m - i;
        const R *restrict hr = A, *restrict hi = A + k, *restrict aj = a + i, *restrict bj = b + i;
        R *restrict uj = u + i, *restrict vj = v + i;
        const R ai = a[i], bi = b[i];
        R s = hr[0] * ai, t = hr[0] * bi;
#pragma omp simd reduction(+ : s, t)
        for (int64_t j = 1; j < k; j++) {
            s += hr[j] * aj[j] - hi[j] * bj[j];
            t += hr[j] * bj[j] + hi[j] * aj[j];
            uj[j] += hr[j] * ai + hi[j] * bi;
            vj[j] += hr[j] * bi - hi[j] * ai;
        }
        u[i] += s;
        v[i] += t;
        A += 2 * k;
    }
    for (int64_t i = 0; i < m; i++) { y[2 * p[i]] = u[i]; y[2 * p[i] + 1] = v[i]; }
    if (q) for (int64_t i = 0; i < m; i++) { y[2 * q[i]] = u[i]; y[2 * q[i] + 1] = -v[i]; }
}

/* y += V (V^T x) for nv vectors, vector k at the positions p[k] of x[k] and y[k]; V: m rows and r columns.  Work space: nv (m + r) numbers. */
static void NAME(tile_apply)(int nv, int64_t m, int64_t r, const R *restrict V, const int64_t *const *p, const double *const *x, double *const *y,
                             R *restrict work) {
    R *restrict g = work, *restrict f = work + nv * r;
    for (int k = 0; k < nv; k++) for (int64_t i = 0; i < m; i++) f[k * m + i] = (R)x[k][p[k][i]];
    memset(g, 0, nv * r * sizeof(R));
    for (int pass = 0; pass < 2; pass++) for (int64_t i = 0; i < m; i += 4) {     /* g = V^T f, then f = V g: four rows at a time */
        const int64_t n = m - i < 4 ? m - i : 4;                                 /* (rows after the last one: the last one, with weight 0) */
        const R *restrict v0 = V + i * r, *restrict v1 = V + (i + (n > 1)) * r, *restrict v2 = V + (i + (n > 2 ? 2 : 0)) * r,
                *restrict v3 = V + (i + (n > 3 ? 3 : 0)) * r;
        for (int k = 0; k < nv; k++) {
            R *restrict gk = g + k * r, *restrict fk = f + k * m + i;
            if (!pass) {
                const R a = fk[0], b = n > 1 ? fk[1] : 0, c = n > 2 ? fk[2] : 0, d = n > 3 ? fk[3] : 0;
#pragma omp simd
                for (int64_t j = 0; j < r; j++) gk[j] += a * v0[j] + b * v1[j] + c * v2[j] + d * v3[j];
            } else {
                R s[4], a = 0, b = 0, c = 0, d = 0;
#pragma omp simd reduction(+ : a, b, c, d)
                for (int64_t j = 0; j < r; j++) { a += gk[j] * v0[j]; b += gk[j] * v1[j]; c += gk[j] * v2[j]; d += gk[j] * v3[j]; }
                s[0] = a; s[1] = b; s[2] = c; s[3] = d;
                for (int64_t j = 0; j < n; j++) fk[j] = s[j];
            }
        }
    }
    for (int k = 0; k < nv; k++) for (int64_t i = 0; i < m; i++) y[k][p[k][i]] += f[k * m + i];
}
#endif
