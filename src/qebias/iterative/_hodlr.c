/* Packed lower-triangular HODLR forest solver with OpenMP parallelism across m-blocks.
 *
 * Leaf L_inv matrices (n x n lower-triangular) are stored row-major packed (n*(n+1)/2 doubles),
 * halving memory and bandwidth.  Internal nodes store U^T (r x mid) and V^T (r x (n-mid))
 * contiguously for unit-stride SIMD inner loops.
 *
 * For K == 1 (C <= 2), uses planar real/imag buffers so all inner j-loops are unit-stride
 * and auto-vectorize cleanly.  For K > 1 (batched RHS, e.g. phi=0 mean-field simulations),
 * uses interleaved column buffers so each packed L_inv element is loaded once for all 2*K columns.
 */
#ifdef QEBIAS_PYMODULE
#include "../_module.h"
QEBIAS_MODULE(_hodlr)
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    const int32_t *node_type;
    const int32_t *node_n;
    const int32_t *node_mid;
    const int32_t *node_left;
    const int32_t *node_right;
    const int32_t *node_rank;
    const int64_t *leaf_off;
    const int64_t *u_off;
    const int64_t *v_off;
    const int64_t *sc_off;
    const double  *node_inv_sa;
    const double  *leaf_f64;
    const double  *uv_f64;
    const double  *sc_f64;
} HodlrForest;

/* ---- Planar path (C == 1 or C == 2, single complex RHS) --------------------------------------- */

static void apply_linv_planar(const HodlrForest *F, int idx, int C, int ld,
                              const double * __restrict__ X, double * __restrict__ Y,
                              int off, double * __restrict__ tmp) {
    int n = F->node_n[idx];
    if (F->node_type[idx] == 0) {
        const double *L = F->leaf_f64 + F->leaf_off[idx];
        if (C == 1) {
            const double *x0 = X + off;
            double *y0 = Y + off;
            for (int i = 0; i < n; i++) {
                const double *row = L + ((size_t)i * (i + 1)) / 2;
                double s0 = 0.0;
                for (int j = 0; j <= i; j++) s0 += row[j] * x0[j];
                y0[i] = s0;
            }
        } else {
            const double *x0 = X + off;
            const double *x1 = X + ld + off;
            double *y0 = Y + off;
            double *y1 = Y + ld + off;
            for (int i = 0; i < n; i++) {
                const double *row = L + ((size_t)i * (i + 1)) / 2;
                double s0 = 0.0, s1 = 0.0;
                for (int j = 0; j <= i; j++) {
                    double a = row[j];
                    s0 += a * x0[j];
                    s1 += a * x1[j];
                }
                y0[i] = s0;
                y1[i] = s1;
            }
        }
        return;
    }

    int mid = F->node_mid[idx];
    int n2 = n - mid;
    apply_linv_planar(F, F->node_left[idx],  C, ld, X, Y, off, tmp);
    apply_linv_planar(F, F->node_right[idx], C, ld, X, Y, off + mid, tmp);

    double inv_sa = F->node_inv_sa[idx];
    int r = F->node_rank[idx];
    if (r == 0) {
        for (int c = 0; c < C; c++) {
            double *yc = Y + (size_t)c * ld + off;
            for (int i = 0; i < n; i++) yc[i] *= inv_sa;
        }
        return;
    }
    const double *Ut = F->uv_f64 + F->u_off[idx];
    const double *Vt = F->uv_f64 + F->v_off[idx];
    const double *s = F->sc_f64 + F->sc_off[idx];
    const double *cv = s + r;
    for (int c = 0; c < C; c++) {
        double *y1 = Y + (size_t)c * ld + off;
        double *y2 = y1 + mid;
        double *ux = tmp;
        double *c2 = tmp + r;
        for (int k = 0; k < r; k++) {
            const double *uk = Ut + (size_t)k * mid;
            const double *vk = Vt + (size_t)k * n2;
            double su = 0.0, sv = 0.0;
            for (int i = 0; i < mid; i++) su += uk[i] * y1[i];
            for (int i = 0; i < n2; i++)  sv += vk[i] * y2[i];
            ux[k] = (1.0 - inv_sa) * su;
            c2[k] = (sv - s[k] * su) / cv[k] - inv_sa * sv;
        }
        for (int i = 0; i < mid; i++) y1[i] *= inv_sa;
        for (int k = 0; k < r; k++) {
            const double *uk = Ut + (size_t)k * mid;
            double a = ux[k];
            for (int i = 0; i < mid; i++) y1[i] += a * uk[i];
        }
        for (int i = 0; i < n2; i++) y2[i] *= inv_sa;
        for (int k = 0; k < r; k++) {
            const double *vk = Vt + (size_t)k * n2;
            double a = c2[k];
            for (int i = 0; i < n2; i++) y2[i] += a * vk[i];
        }
    }
}

static void apply_ltinv_planar(const HodlrForest *F, int idx, int C, int ld,
                               double * __restrict__ Y, double * __restrict__ X,
                               int off, double * __restrict__ tmp) {
    int n = F->node_n[idx];
    if (F->node_type[idx] == 0) {
        const double *L = F->leaf_f64 + F->leaf_off[idx];
        if (C == 1) {
            const double *y0 = Y + off;
            double *x0 = X + off;
            memset(x0, 0, sizeof(double) * n);
            for (int i = 0; i < n; i++) {
                const double *row = L + ((size_t)i * (i + 1)) / 2;
                double a0 = y0[i];
                for (int j = 0; j <= i; j++) x0[j] += row[j] * a0;
            }
        } else {
            const double *y0 = Y + off;
            const double *y1 = Y + ld + off;
            double *x0 = X + off;
            double *x1 = X + ld + off;
            memset(x0, 0, sizeof(double) * n);
            memset(x1, 0, sizeof(double) * n);
            for (int i = 0; i < n; i++) {
                const double *row = L + ((size_t)i * (i + 1)) / 2;
                double a0 = y0[i], a1 = y1[i];
                for (int j = 0; j <= i; j++) {
                    double rj = row[j];
                    x0[j] += rj * a0;
                    x1[j] += rj * a1;
                }
            }
        }
        return;
    }

    int mid = F->node_mid[idx];
    int n2 = n - mid;
    double inv_sa = F->node_inv_sa[idx];
    int r = F->node_rank[idx];
    if (r == 0) {
        for (int c = 0; c < C; c++) {
            double *yc = Y + (size_t)c * ld + off;
            for (int i = 0; i < n; i++) yc[i] *= inv_sa;
        }
    } else {
        const double *Ut = F->uv_f64 + F->u_off[idx];
        const double *Vt = F->uv_f64 + F->v_off[idx];
        const double *s = F->sc_f64 + F->sc_off[idx];
        const double *cv = s + r;
        for (int c = 0; c < C; c++) {
            double *y1 = Y + (size_t)c * ld + off;
            double *y2 = y1 + mid;
            double *c1 = tmp;
            double *c2 = tmp + r;
            for (int k = 0; k < r; k++) {
                const double *uk = Ut + (size_t)k * mid;
                const double *vk = Vt + (size_t)k * n2;
                double su = 0.0, sv = 0.0;
                for (int i = 0; i < mid; i++) su += uk[i] * y1[i];
                for (int i = 0; i < n2; i++)  sv += vk[i] * y2[i];
                double vz2 = sv / cv[k];
                c2[k] = vz2 - inv_sa * sv;
                c1[k] = (su - s[k] * vz2) - inv_sa * su;
            }
            for (int i = 0; i < n2; i++) y2[i] *= inv_sa;
            for (int k = 0; k < r; k++) {
                const double *vk = Vt + (size_t)k * n2;
                double a = c2[k];
                for (int i = 0; i < n2; i++) y2[i] += a * vk[i];
            }
            for (int i = 0; i < mid; i++) y1[i] *= inv_sa;
            for (int k = 0; k < r; k++) {
                const double *uk = Ut + (size_t)k * mid;
                double a = c1[k];
                for (int i = 0; i < mid; i++) y1[i] += a * uk[i];
            }
        }
    }
    apply_ltinv_planar(F, F->node_left[idx],  C, ld, Y, X, off, tmp);
    apply_ltinv_planar(F, F->node_right[idx], C, ld, Y, X, off + mid, tmp);
}

/* ---- Interleaved path (C > 2, batched RHS: each packed L element reused across all C cols) ---- */

static void apply_linv_batch(const HodlrForest *F, int idx, int C,
                             const double * __restrict__ X, double * __restrict__ Y,
                             double * __restrict__ tmp) {
    int n = F->node_n[idx];
    if (F->node_type[idx] == 0) {
        const double *L = F->leaf_f64 + F->leaf_off[idx];
        for (int i = 0; i < n; i++) {
            const double *row = L + ((size_t)i * (i + 1)) / 2;
            double *yi = Y + (size_t)i * C;
            memset(yi, 0, sizeof(double) * C);
            for (int j = 0; j <= i; j++) {
                double a = row[j];
                const double *xj = X + (size_t)j * C;
                for (int c = 0; c < C; c++) yi[c] += a * xj[c];
            }
        }
        return;
    }

    int mid = F->node_mid[idx];
    int n2 = n - mid;
    apply_linv_batch(F, F->node_left[idx],  C, X, Y, tmp);
    apply_linv_batch(F, F->node_right[idx], C, X + (size_t)mid * C, Y + (size_t)mid * C, tmp);

    double inv_sa = F->node_inv_sa[idx];
    int r = F->node_rank[idx];
    if (r == 0) {
        size_t tot = (size_t)n * C;
        for (size_t i = 0; i < tot; i++) Y[i] *= inv_sa;
        return;
    }
    const double *Ut = F->uv_f64 + F->u_off[idx];
    const double *Vt = F->uv_f64 + F->v_off[idx];
    const double *s = F->sc_f64 + F->sc_off[idx];
    const double *cv = s + r;
    double *y1 = Y;
    double *y2 = Y + (size_t)mid * C;
    double *ux = tmp;
    double *vx = tmp + (size_t)r * C;
    double *c2 = tmp + (size_t)2 * r * C;
    memset(ux, 0, sizeof(double) * (size_t)r * C);
    memset(vx, 0, sizeof(double) * (size_t)r * C);
    for (int k = 0; k < r; k++) {
        const double *uk = Ut + (size_t)k * mid;
        double *uxk = ux + (size_t)k * C;
        for (int i = 0; i < mid; i++) {
            double a = uk[i];
            const double *yi = y1 + (size_t)i * C;
            for (int c = 0; c < C; c++) uxk[c] += a * yi[c];
        }
        const double *vk = Vt + (size_t)k * n2;
        double *vxk = vx + (size_t)k * C;
        for (int i = 0; i < n2; i++) {
            double a = vk[i];
            const double *yi = y2 + (size_t)i * C;
            for (int c = 0; c < C; c++) vxk[c] += a * yi[c];
        }
    }
    for (int k = 0; k < r; k++) {
        double sk = s[k], inv_ck = 1.0 / cv[k];
        double *uxk = ux + (size_t)k * C;
        double *vxk = vx + (size_t)k * C;
        double *c2k = c2 + (size_t)k * C;
        for (int c = 0; c < C; c++) {
            c2k[c] = (vxk[c] - sk * uxk[c]) * inv_ck - inv_sa * vxk[c];
            uxk[c] = (1.0 - inv_sa) * uxk[c];
        }
    }
    size_t tot1 = (size_t)mid * C, tot2 = (size_t)n2 * C;
    for (size_t i = 0; i < tot1; i++) y1[i] *= inv_sa;
    for (int k = 0; k < r; k++) {
        const double *uk = Ut + (size_t)k * mid;
        const double *uxk = ux + (size_t)k * C;
        for (int i = 0; i < mid; i++) {
            double a = uk[i];
            double *yi = y1 + (size_t)i * C;
            for (int c = 0; c < C; c++) yi[c] += a * uxk[c];
        }
    }
    for (size_t i = 0; i < tot2; i++) y2[i] *= inv_sa;
    for (int k = 0; k < r; k++) {
        const double *vk = Vt + (size_t)k * n2;
        const double *c2k = c2 + (size_t)k * C;
        for (int i = 0; i < n2; i++) {
            double a = vk[i];
            double *yi = y2 + (size_t)i * C;
            for (int c = 0; c < C; c++) yi[c] += a * c2k[c];
        }
    }
}

static void apply_ltinv_batch(const HodlrForest *F, int idx, int C,
                              double * __restrict__ Y, double * __restrict__ X,
                              double * __restrict__ tmp) {
    int n = F->node_n[idx];
    if (F->node_type[idx] == 0) {
        const double *L = F->leaf_f64 + F->leaf_off[idx];
        memset(X, 0, sizeof(double) * (size_t)n * C);
        for (int i = 0; i < n; i++) {
            const double *row = L + ((size_t)i * (i + 1)) / 2;
            const double *yi = Y + (size_t)i * C;
            for (int j = 0; j <= i; j++) {
                double a = row[j];
                double *xj = X + (size_t)j * C;
                for (int c = 0; c < C; c++) xj[c] += a * yi[c];
            }
        }
        return;
    }

    int mid = F->node_mid[idx];
    int n2 = n - mid;
    double inv_sa = F->node_inv_sa[idx];
    int r = F->node_rank[idx];
    double *y1 = Y;
    double *y2 = Y + (size_t)mid * C;
    if (r == 0) {
        size_t tot = (size_t)n * C;
        for (size_t i = 0; i < tot; i++) Y[i] *= inv_sa;
    } else {
        const double *Ut = F->uv_f64 + F->u_off[idx];
        const double *Vt = F->uv_f64 + F->v_off[idx];
        const double *s = F->sc_f64 + F->sc_off[idx];
        const double *cv = s + r;
        double *vy = tmp;
        double *uy = tmp + (size_t)r * C;
        double *c1 = tmp + (size_t)2 * r * C;
        memset(vy, 0, sizeof(double) * (size_t)r * C);
        memset(uy, 0, sizeof(double) * (size_t)r * C);
        for (int k = 0; k < r; k++) {
            const double *vk = Vt + (size_t)k * n2;
            double *vyk = vy + (size_t)k * C;
            for (int i = 0; i < n2; i++) {
                double a = vk[i];
                const double *yi = y2 + (size_t)i * C;
                for (int c = 0; c < C; c++) vyk[c] += a * yi[c];
            }
            const double *uk = Ut + (size_t)k * mid;
            double *uyk = uy + (size_t)k * C;
            for (int i = 0; i < mid; i++) {
                double a = uk[i];
                const double *yi = y1 + (size_t)i * C;
                for (int c = 0; c < C; c++) uyk[c] += a * yi[c];
            }
        }
        for (int k = 0; k < r; k++) {
            double sk = s[k], inv_ck = 1.0 / cv[k];
            double *vyk = vy + (size_t)k * C;
            double *uyk = uy + (size_t)k * C;
            double *c1k = c1 + (size_t)k * C;
            for (int c = 0; c < C; c++) {
                double vz2 = vyk[c] * inv_ck;
                c1k[c] = (uyk[c] - sk * vz2) - inv_sa * uyk[c];
                vyk[c] = vz2 - inv_sa * vyk[c];
            }
        }
        size_t tot1 = (size_t)mid * C, tot2 = (size_t)n2 * C;
        for (size_t i = 0; i < tot2; i++) y2[i] *= inv_sa;
        for (int k = 0; k < r; k++) {
            const double *vk = Vt + (size_t)k * n2;
            const double *vyk = vy + (size_t)k * C;
            for (int i = 0; i < n2; i++) {
                double a = vk[i];
                double *yi = y2 + (size_t)i * C;
                for (int c = 0; c < C; c++) yi[c] += a * vyk[c];
            }
        }
        for (size_t i = 0; i < tot1; i++) y1[i] *= inv_sa;
        for (int k = 0; k < r; k++) {
            const double *uk = Ut + (size_t)k * mid;
            const double *c1k = c1 + (size_t)k * C;
            for (int i = 0; i < mid; i++) {
                double a = uk[i];
                double *yi = y1 + (size_t)i * C;
                for (int c = 0; c < C; c++) yi[c] += a * c1k[c];
            }
        }
    }
    apply_ltinv_batch(F, F->node_left[idx],  C, y1, X, tmp);
    apply_ltinv_batch(F, F->node_right[idx], C, y2, X + (size_t)mid * C, tmp);
}

int hodlr_solve_forest(
    int n_tasks, int K, int nalm, int max_n, int max_r, int nthreads,
    const int32_t *task_root, const int32_t *task_s0, const int32_t *task_stride,
    const int32_t *task_m0,
    const int32_t *node_type, const int32_t *node_n, const int32_t *node_mid,
    const int32_t *node_left, const int32_t *node_right, const int32_t *node_rank,
    const int64_t *leaf_off,
    const int64_t *u_off, const int64_t *v_off, const int64_t *sc_off,
    const double *node_inv_sa,
    const double *leaf_f64, const double *uv_f64, const double *sc_f64,
    const double *X_in, double *X_out
) {
    HodlrForest F = {
        node_type, node_n, node_mid, node_left, node_right, node_rank,
        leaf_off, u_off, v_off, sc_off, node_inv_sa,
        leaf_f64, uv_f64, sc_f64
    };
    int max_C = 2 * K;
    size_t sz_xy = (size_t)(max_C > 0 ? max_C : 1) * (size_t)(max_n > 0 ? max_n : 1);
    size_t sz_t  = (size_t)3 * (size_t)(max_r + 1) * (size_t)(max_C > 0 ? max_C : 1);
    int status = 0;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthreads) reduction(|:status)
#else
    (void)nthreads;
#endif
    {
        double *buf_x = (double *)malloc(sizeof(double) * sz_xy);
        double *buf_y = (double *)malloc(sizeof(double) * sz_xy);
        double *buf_t = (double *)malloc(sizeof(double) * sz_t);
        if (!buf_x || !buf_y || !buf_t) {
            status |= 1;
        }
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (int t = 0; t < n_tasks; t++) {
            if (!buf_x || !buf_y || !buf_t) continue;
            int root = task_root[t];
            int n = node_n[root];
            int s0 = task_s0[t];
            int stride = task_stride[t];
            int is_m0 = task_m0[t];
            int C = is_m0 ? K : 2 * K;
            if (C <= 2) {
                /* Planar layout for K == 1 (or m == 0 with K <= 2) */
                if (is_m0) {
                    for (int k = 0; k < K; k++) {
                        double *xk = buf_x + (size_t)k * n;
                        const double *in_k = X_in + 2 * (size_t)k * nalm;
                        for (int i = 0; i < n; i++) xk[i] = in_k[2 * (size_t)(s0 + i * stride)];
                    }
                } else {
                    double *xr = buf_x;
                    double *xi = buf_x + n;
                    for (int i = 0; i < n; i++) {
                        size_t pos = 2 * (size_t)(s0 + i * stride);
                        xr[i] = X_in[pos];
                        xi[i] = X_in[pos + 1];
                    }
                }
                apply_linv_planar(&F, root, C, n, buf_x, buf_y, 0, buf_t);
                apply_ltinv_planar(&F, root, C, n, buf_y, buf_x, 0, buf_t);
                if (is_m0) {
                    for (int k = 0; k < K; k++) {
                        const double *xk = buf_x + (size_t)k * n;
                        double *out_k = X_out + 2 * (size_t)k * nalm;
                        for (int i = 0; i < n; i++) {
                            size_t pos = 2 * (size_t)(s0 + i * stride);
                            out_k[pos] = xk[i];
                            out_k[pos + 1] = 0.0;
                        }
                    }
                } else {
                    const double *xr = buf_x;
                    const double *xi = buf_x + n;
                    for (int i = 0; i < n; i++) {
                        size_t pos = 2 * (size_t)(s0 + i * stride);
                        X_out[pos] = xr[i];
                        X_out[pos + 1] = xi[i];
                    }
                }
            } else {
                /* Interleaved layout for K > 1 */
                if (is_m0) {
                    for (int i = 0; i < n; i++) {
                        size_t pos = (size_t)(s0 + i * stride);
                        double *xi = buf_x + (size_t)i * K;
                        for (int k = 0; k < K; k++) xi[k] = X_in[2 * ((size_t)k * nalm + pos)];
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        size_t pos = (size_t)(s0 + i * stride);
                        double *xi = buf_x + (size_t)i * (2 * K);
                        for (int k = 0; k < K; k++) {
                            size_t idx_k = 2 * ((size_t)k * nalm + pos);
                            xi[k]     = X_in[idx_k];
                            xi[K + k] = X_in[idx_k + 1];
                        }
                    }
                }
                apply_linv_batch(&F, root, C, buf_x, buf_y, buf_t);
                apply_ltinv_batch(&F, root, C, buf_y, buf_x, buf_t);
                if (is_m0) {
                    for (int i = 0; i < n; i++) {
                        size_t pos = (size_t)(s0 + i * stride);
                        const double *xi = buf_x + (size_t)i * K;
                        for (int k = 0; k < K; k++) {
                            size_t idx_k = 2 * ((size_t)k * nalm + pos);
                            X_out[idx_k]     = xi[k];
                            X_out[idx_k + 1] = 0.0;
                        }
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        size_t pos = (size_t)(s0 + i * stride);
                        const double *xi = buf_x + (size_t)i * (2 * K);
                        for (int k = 0; k < K; k++) {
                            size_t idx_k = 2 * ((size_t)k * nalm + pos);
                            X_out[idx_k]     = xi[k];
                            X_out[idx_k + 1] = xi[K + k];
                        }
                    }
                }
            }
        }
        free(buf_x);
        free(buf_y);
        free(buf_t);
    }
    return status;
}

/* Fast OpenMP 2x2 real-per-mode transform on K complex128 pairs:
 *   y0[k, i] = a00[i] * x0[k, i] + a01[i] * x1[k, i]
 *   y1[k, i] = a10[i] * x0[k, i] + a11[i] * x1[k, i]
 */
void apply_2x2_complex(
    int K, int nalm, int nthreads,
    const double * __restrict__ a00, const double * __restrict__ a01,
    const double * __restrict__ a10, const double * __restrict__ a11,
    const double * __restrict__ x0, const double * __restrict__ x1,
    double * __restrict__ y0, double * __restrict__ y1
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nthreads)
#else
    (void)nthreads;
#endif
    for (int i = 0; i < nalm; i++) {
        double c00 = a00[i], c01 = a01[i], c10 = a10[i], c11 = a11[i];
        for (int k = 0; k < K; k++) {
            size_t p = 2 * ((size_t)k * nalm + i);
            double r0 = x0[p], i0 = x0[p + 1];
            double r1 = x1[p], i1 = x1[p + 1];
            y0[p]     = c00 * r0 + c01 * r1;
            y0[p + 1] = c00 * i0 + c01 * i1;
            y1[p]     = c10 * r0 + c11 * r1;
            y1[p + 1] = c10 * i0 + c11 * i1;
        }
    }
}

/* Zero-RAM per-multipole linear map on curved-sky packed alm: y[i, lm] = sum_j tab[l, i, j] * x[j, lm]. */
void apply_permode_curved(
    int lmax, int nf,
    const double * __restrict__ tab,
    const double * __restrict__ x,
    double * __restrict__ y
) {
    size_t nalm = (size_t)(lmax + 1) * (size_t)(lmax + 2) / 2;
    for (int m = 0; m <= lmax; m++) {
        size_t s0 = (size_t)m * (size_t)(lmax + 1) - (size_t)m * (size_t)(m - 1) / 2;
        int nl = lmax + 1 - m;
        for (int k = 0; k < nl; k++) {
            int l = m + k;
            const double *T = tab + (size_t)l * (size_t)(nf * nf);
            size_t pos = s0 + (size_t)k;
            for (int i = 0; i < nf; i++) {
                double sr = 0.0, si = 0.0;
                const double *Ti = T + (size_t)i * (size_t)nf;
                for (int j = 0; j < nf; j++) {
                    double c = Ti[j];
                    if (c != 0.0) {
                        size_t px = 2 * ((size_t)j * nalm + pos);
                        sr += c * x[px];
                        si += c * x[px + 1];
                    }
                }
                size_t py = 2 * ((size_t)i * nalm + pos);
                y[py]     = sr;
                y[py + 1] = si;
            }
        }
    }
}
