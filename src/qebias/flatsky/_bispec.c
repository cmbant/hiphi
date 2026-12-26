/*
 * Fast OpenMP C kernels for flatsky.bispectrum.FlatKernels (general separable quadratic estimators):
 *   eval_G_grid_c, r2u_single_c, r2u_c, su_c, t0u_c, pair_loops_c, ring110_c, response_c.
 *
 * Works for arbitrary Estimator objects (any number of terms, spins, complex weights), active spin
 * subsets of size na in {1, 2, 3} (1x1 for T, 2x2 for EB, 3x3 for TEB), first-order responses
 * (lens, curl, amp, tau, rot, src; optional Cperp), and second-order responses f2 (gradient or
 * exact gradgrad tensor, lens and curl modes).  Identical to the reference numpy implementation up
 * to floating-point rounding.
 * The *_real_c versions, for real TEB weights and spectra (all the usual estimators), work on several points at a time.
 */
#ifdef QEBIAS_PYMODULE
#include "../_module.h"
QEBIAS_MODULE(_bispec)
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-math-errno,no-trapping-math")
#endif

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __AVX__
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#define FIELD_LENS 0
#define FIELD_CURL 1
#define FIELD_AMP  2
#define FIELD_TAU  3
#define FIELD_ROT  4
#define FIELD_SRC  5

#define MAX_STACK_LEGS 64
#define MAX_STACK_BANDS 32

typedef struct {
    int na;
    int b_vals[3];
    double shift;
    double edge;
    int n_ct;
    const double complex *Ct_pair;   /* (n_ct, na, na) */
    int n_cg;
    const double complex *Cg_pair;   /* (n_cg, na, na) */
    int n_cp;
    const double complex *Cp_pair;   /* (n_cp, na, na) or NULL */
    int n_cl;
    const double complex *Cl_pair;   /* (n_cl, na, na) or NULL */
    int n_ht;
    const double complex *Ht_pair;   /* (n_ht, 3, na, na) or NULL (xx, xy, yy) */
} SpecData;

/* Cache-friendly Estimator representation:
   - unique nonzero (leg, component) entries stored transposed as leg_w[l * n_ent + e] so all entries
     at a given multipole l sit in contiguous cache lines;
   - unique (i0, i1) bands grouped so floor/fraction/coverage are computed ONCE per band! */
typedef struct {
    int na;
    int nlegs;
    int n_ent;                       /* number of nonzero (u, ia) entries */
    int n_bands;                     /* number of unique (i0, i1) bands */
    const int *leg_s;                /* [nlegs] */
    const int *band_i0;              /* [n_bands] */
    const int *band_i1;              /* [n_bands] */
    const int *ent_leg;              /* [n_ent] -> u in 0..nlegs-1 */
    const int *ent_ia;               /* [n_ent] -> ia in 0..na-1 */
    const int *ent_band;             /* [n_ent] -> band idx in 0..n_bands-1 */
    const double complex *leg_w;     /* [(lmax + 1) * n_ent] */
    int nterms;
    const int *term_A;               /* [nterms] */
    const int *term_B;               /* [nterms] */
    const double complex *term_h;    /* [nterms] */
    double rmin2;
    double rmax2;
} EstData;

static inline double norm2d(double x, double y) {
    return sqrt(x * x + y * y);
}

/* unit complex phase exp(i phi_v) for v = (vx, vy); 1 + 0i for v = 0 (matches atan2(0, 0) = 0) */
static inline double complex unit_vec(double vx, double vy, double r) {
    if (r > 0.0) {
        double inv = 1.0 / r;
        return (vx * inv) + I * (vy * inv);
    }
    return 1.0;
}

/* integer power e^s for unit complex e (|e| = 1, so e^-1 = conj(e)) */
static inline double complex cpow_int(double complex e, int s) {
    if (s == 0) return 1.0;
    if (s < 0) { e = conj(e); s = -s; }
    if (s == 1) return e;
    if (s == 2) return e * e;
    if (s == 3) return e * e * e;
    double complex res = 1.0, base = e;
    while (s > 0) {
        if (s & 1) res *= base;
        base *= base;
        s >>= 1;
    }
    return res;
}

/* linear interpolation of an (n, stride) complex table at t, continued by end values on [-1, 0) and (n-1, n] */
static inline void interp_mat(const double complex *tab, int n_len, int stride, double t, double complex *out) {
    if (n_len <= 0 || t < -1.0 || t > (double)n_len) {
        for (int k = 0; k < stride; k++) out[k] = 0.0;
        return;
    }
    int n = n_len - 1;
    if (t <= 0.0) {
        for (int k = 0; k < stride; k++) out[k] = tab[k];
    } else if (t >= (double)n) {
        const double complex *an = tab + (size_t)n * stride;
        for (int k = 0; k < stride; k++) out[k] = an[k];
    } else {
        int i = (int)t;
        double f = t - (double)i, f1 = 1.0 - f;
        const double complex *a0 = tab + (size_t)i * stride;
        const double complex *a1 = a0 + stride;
        for (int k = 0; k < stride; k++) out[k] = a0[k] * f1 + a1[k] * f;
    }
}

/* Band interpolation parameters computed ONCE per unique (i0, i1) band at multipole t */
typedef struct {
    int i0, i1;
    double w0, w1;   /* combined weights: (1 - f) * cov and f * cov; both 0 if outside band */
} BandCoef;

static inline void calc_band(int bi0, int bi1, double t, double width, BandCoef *bc) {
    double hi = fmin(t + 0.5 * width, (double)bi1 + 0.5);
    double lo = fmax(t - 0.5 * width, (double)bi0 - 0.5);
    if (hi <= lo) {
        bc->i0 = bi0; bc->i1 = bi0; bc->w0 = 0.0; bc->w1 = 0.0;
        return;
    }
    double cov = (hi - lo) / width;
    if (cov > 1.0) cov = 1.0;
    if (t <= (double)bi0) {
        bc->i0 = bi0; bc->i1 = bi0; bc->w0 = cov; bc->w1 = 0.0;
    } else if (t >= (double)bi1) {
        bc->i0 = bi1; bc->i1 = bi1; bc->w0 = cov; bc->w1 = 0.0;
    } else {
        int i = (int)t;
        double f = t - (double)i;
        bc->i0 = i; bc->i1 = i + 1;
        bc->w0 = (1.0 - f) * cov;
        bc->w1 = f * cov;
    }
}

/* Allocation failures: the exported kernels return 0 on success and nonzero when a heap allocation failed (the
   Python wrappers raise MemoryError). The G evaluators allocate scratch only for more than MAX_STACK_BANDS bands or
   MAX_STACK_LEGS legs; they return 1 (G nonzero), 0 (G zero, skip) or -1 (allocation failed). In the parallel loops
   the failure is recorded in the thread's `status` (OR-reduced over the threads) and the point is skipped, so no
   thread returns from inside a parallel region. */
#define EVAL_OR_SKIP(call) { int ok_ = (call); if (ok_ <= 0) { if (ok_ < 0) status = 1; continue; } }

/* Evaluate symmetrized G^{bb'}(l1, l2) of estimator E (na x na); also outputs r1, r2, e1, e2 when non-NULL */
static inline int eval_G_geom(const EstData *E, double shift, double edge,
                              double l1x, double l1y, double l2x, double l2y,
                              double complex *G, double *r1_out, double *r2_out,
                              double complex *e1_out, double complex *e2_out) {
    if (E->nterms <= 0 || E->n_ent <= 0) return 0;
    double r1_2 = l1x * l1x + l1y * l1y;
    if (r1_2 < E->rmin2 || r1_2 > E->rmax2) return 0;
    double r2_2 = l2x * l2x + l2y * l2y;
    if (r2_2 < E->rmin2 || r2_2 > E->rmax2) return 0;

    int na = E->na, nlegs = E->nlegs, n_ent = E->n_ent, n_bands = E->n_bands;
    double r1 = sqrt(r1_2), r2 = sqrt(r2_2);
    double t1 = r1 - shift, t2 = r2 - shift;
    double complex e1 = unit_vec(l1x, l1y, r1);
    double complex e2 = unit_vec(l2x, l2y, r2);
    if (r1_out) *r1_out = r1;
    if (r2_out) *r2_out = r2;
    if (e1_out) *e1_out = e1;
    if (e2_out) *e2_out = e2;

    BandCoef bc1_stk[MAX_STACK_BANDS], bc2_stk[MAX_STACK_BANDS];
    BandCoef *bc1 = (n_bands <= MAX_STACK_BANDS) ? bc1_stk : (BandCoef *)malloc((size_t)n_bands * sizeof(BandCoef));
    BandCoef *bc2 = (n_bands <= MAX_STACK_BANDS) ? bc2_stk : (BandCoef *)malloc((size_t)n_bands * sizeof(BandCoef));
    if (!bc1 || !bc2) {
        if (n_bands > MAX_STACK_BANDS) { free(bc1); free(bc2); }
        return -1;
    }
    int any_b1 = 0, any_b2 = 0;
    for (int b = 0; b < n_bands; b++) {
        calc_band(E->band_i0[b], E->band_i1[b], t1, edge, &bc1[b]);
        calc_band(E->band_i0[b], E->band_i1[b], t2, edge, &bc2[b]);
        if (bc1[b].w0 != 0.0 || bc1[b].w1 != 0.0) any_b1 = 1;
        if (bc2[b].w0 != 0.0 || bc2[b].w1 != 0.0) any_b2 = 1;
    }
    if (!any_b1 || !any_b2) {
        if (n_bands > MAX_STACK_BANDS) { free(bc1); free(bc2); }
        return 0;
    }

    double complex W1_stk[MAX_STACK_LEGS * 3], W2_stk[MAX_STACK_LEGS * 3];
    double complex P1_stk[MAX_STACK_LEGS], P2_stk[MAX_STACK_LEGS];
    unsigned char nz1_stk[MAX_STACK_LEGS], nz2_stk[MAX_STACK_LEGS];
    double complex *W1 = W1_stk, *W2 = W2_stk, *P1 = P1_stk, *P2 = P2_stk;
    unsigned char *nz1 = nz1_stk, *nz2 = nz2_stk;
    if (nlegs > MAX_STACK_LEGS) {
        W1 = (double complex *)malloc((size_t)nlegs * (size_t)na * sizeof(double complex));
        W2 = (double complex *)malloc((size_t)nlegs * (size_t)na * sizeof(double complex));
        P1 = (double complex *)malloc((size_t)nlegs * sizeof(double complex));
        P2 = (double complex *)malloc((size_t)nlegs * sizeof(double complex));
        nz1 = (unsigned char *)malloc((size_t)nlegs);
        nz2 = (unsigned char *)malloc((size_t)nlegs);
        if (!W1 || !W2 || !P1 || !P2 || !nz1 || !nz2) {
            free(W1); free(W2); free(P1); free(P2); free(nz1); free(nz2);
            if (n_bands > MAX_STACK_BANDS) { free(bc1); free(bc2); }
            return -1;
        }
    }

    for (int u = 0; u < nlegs; u++) {
        int s = E->leg_s[u];
        P1[u] = cpow_int(e1, s);
        P2[u] = cpow_int(e2, s);
        nz1[u] = 0; nz2[u] = 0;
        for (int ia = 0; ia < na; ia++) { W1[u * na + ia] = 0.0; W2[u * na + ia] = 0.0; }
    }

    /* Fast path when n_bands == 1 (all standard GMV / HO estimators!): 2 contiguous row pointers! */
    if (n_bands == 1) {
        const double complex *r1a = E->leg_w + (size_t)bc1[0].i0 * n_ent;
        const double complex *r1b = E->leg_w + (size_t)bc1[0].i1 * n_ent;
        const double complex *r2a = E->leg_w + (size_t)bc2[0].i0 * n_ent;
        const double complex *r2b = E->leg_w + (size_t)bc2[0].i1 * n_ent;
        double w10 = bc1[0].w0, w11 = bc1[0].w1, w20 = bc2[0].w0, w21 = bc2[0].w1;
        for (int e = 0; e < n_ent; e++) {
            int u = E->ent_leg[e], ia = E->ent_ia[e];
            double complex v1 = r1a[e] * w10 + r1b[e] * w11;
            double complex v2 = r2a[e] * w20 + r2b[e] * w21;
            W1[u * na + ia] = P1[u] * v1;
            W2[u * na + ia] = P2[u] * v2;
            if (v1 != 0.0) nz1[u] = 1;
            if (v2 != 0.0) nz2[u] = 1;
        }
    } else {
        for (int e = 0; e < n_ent; e++) {
            int u = E->ent_leg[e], ia = E->ent_ia[e], b = E->ent_band[e];
            double complex v1 = 0.0, v2 = 0.0;
            if (bc1[b].w0 != 0.0 || bc1[b].w1 != 0.0) {
                v1 = E->leg_w[(size_t)bc1[b].i0 * n_ent + e] * bc1[b].w0
                   + E->leg_w[(size_t)bc1[b].i1 * n_ent + e] * bc1[b].w1;
                if (v1 != 0.0) { W1[u * na + ia] = P1[u] * v1; nz1[u] = 1; }
            }
            if (bc2[b].w0 != 0.0 || bc2[b].w1 != 0.0) {
                v2 = E->leg_w[(size_t)bc2[b].i0 * n_ent + e] * bc2[b].w0
                   + E->leg_w[(size_t)bc2[b].i1 * n_ent + e] * bc2[b].w1;
                if (v2 != 0.0) { W2[u * na + ia] = P2[u] * v2; nz2[u] = 1; }
            }
        }
    }

    int nn = na * na;
    for (int k = 0; k < nn; k++) G[k] = 0.0;

    int any = 0;
    for (int t = 0; t < E->nterms; t++) {
        int uA = E->term_A[t], uB = E->term_B[t];
        double complex h = 0.5 * E->term_h[t];
        if (nz1[uA] && nz2[uB]) {
            any = 1;
            const double complex *wA = W1 + uA * na;
            const double complex *wB = W2 + uB * na;
            if (na == 1) {
                G[0] += h * wA[0] * wB[0];
            } else if (na == 2) {
                double complex h0 = h * wA[0], h1 = h * wA[1];
                G[0] += h0 * wB[0]; G[1] += h0 * wB[1];
                G[2] += h1 * wB[0]; G[3] += h1 * wB[1];
            } else {
                for (int ia = 0; ia < 3; ia++) {
                    double complex hA = h * wA[ia];
                    G[ia * 3 + 0] += hA * wB[0];
                    G[ia * 3 + 1] += hA * wB[1];
                    G[ia * 3 + 2] += hA * wB[2];
                }
            }
        }
        if (nz2[uA] && nz1[uB]) {
            any = 1;
            const double complex *wA = W2 + uA * na;
            const double complex *wB = W1 + uB * na;
            if (na == 1) {
                G[0] += h * wB[0] * wA[0];
            } else if (na == 2) {
                double complex h0 = h * wB[0], h1 = h * wB[1];
                G[0] += h0 * wA[0]; G[1] += h0 * wA[1];
                G[2] += h1 * wA[0]; G[3] += h1 * wA[1];
            } else {
                for (int ia = 0; ia < 3; ia++) {
                    double complex hB = h * wB[ia];
                    G[ia * 3 + 0] += hB * wA[0];
                    G[ia * 3 + 1] += hB * wA[1];
                    G[ia * 3 + 2] += hB * wA[2];
                }
            }
        }
    }

    if (n_bands > MAX_STACK_BANDS) { free(bc1); free(bc2); }
    if (nlegs > MAX_STACK_LEGS) { free(W1); free(W2); free(P1); free(P2); free(nz1); free(nz2); }
    return any;
}

static inline int eval_G_one(const EstData *E, double shift, double edge,
                             double l1x, double l1y, double l2x, double l2y, double complex *G) {
    return eval_G_geom(E, shift, edge, l1x, l1y, l2x, l2y, G, NULL, NULL, NULL, NULL);
}

/* First-order response f^{bb'}(v1, v2) given precomputed (r, e, Cg, Cp, Cl) */
static inline void eval_f_vals(const SpecData *S,
                               double v1x, double v1y, double complex e1,
                               const double complex *Cg1, const double complex *Cp1, const double complex *Cl1,
                               double v2x, double v2y, double complex e2,
                               const double complex *Cg2, const double complex *Cp2, const double complex *Cl2,
                               int field, double complex *F) {
    int na = S->na, nn = na * na;
    if (field == FIELD_SRC) {
        for (int k = 0; k < nn; k++) F[k] = 0.0;
        for (int ia = 0; ia < na; ia++)
            if (S->b_vals[ia] == 0) F[ia * na + ia] = 1.0;
        return;
    }
    double complex e12 = e1 * conj(e2);
    double complex e12p[3], e12m[3];
    for (int ia = 0; ia < na; ia++) {
        e12p[ia] = cpow_int(e12, S->b_vals[ia]);
        e12m[ia] = cpow_int(e12, -S->b_vals[ia]);
    }
    if (field == FIELD_LENS || field == FIELD_CURL) {
        double Qx = v1x + v2x, Qy = v1y + v2y;
        if (field == FIELD_CURL) { double tmp = Qx; Qx = -Qy; Qy = tmp; }
        double d1 = Qx * v1x + Qy * v1y;
        double d2 = Qx * v2x + Qy * v2y;
        for (int ia = 0; ia < na; ia++) {
            for (int ib = 0; ib < na; ib++) {
                int k = ia * na + ib;
                F[k] = d1 * Cg1[k] * e12p[ib] + d2 * Cg2[k] * e12m[ia];
            }
        }
        if (S->n_cp > 0) {
            double dp1 = Qx * (-v1y) + Qy * v1x;
            double dp2 = Qx * (-v2y) + Qy * v2x;
            for (int ia = 0; ia < na; ia++) {
                for (int ib = 0; ib < na; ib++) {
                    int k = ia * na + ib;
                    F[k] += dp1 * Cp1[k] * e12p[ib] + dp2 * Cp2[k] * e12m[ia];
                }
            }
        }
        return;
    }
    double complex m[3];
    for (int ia = 0; ia < na; ia++) {
        int b = S->b_vals[ia];
        if (field == FIELD_AMP) m[ia] = 1.0;
        else if (field == FIELD_TAU) m[ia] = -1.0;
        else m[ia] = (b == 0) ? 0.0 : (b > 0 ? 2.0 * I : -2.0 * I);
    }
    for (int ia = 0; ia < na; ia++) {
        for (int ib = 0; ib < na; ib++) {
            int k = ia * na + ib;
            F[k] = m[ib] * Cl1[k] * e12p[ib] + m[ia] * Cl2[k] * e12m[ia];
        }
    }
}

/* One subset term of f2: adds sg * conj(u_b(p)) * (v1_a v2_b H_ab(p))^{b,-b'} * u_{-b'}(p) to acc */
static inline void accum_f2_geom(const SpecData *S, double px, double py, double rp, double complex ep,
                                 const double complex *Cg_pre,
                                 double v1x, double v1y, double v2x, double v2y,
                                 double sg, double complex *acc) {
    int na = S->na, nn = na * na;
    double complex upc[3];
    for (int ia = 0; ia < na; ia++) upc[ia] = cpow_int(ep, S->b_vals[ia]);

    if (S->n_ht <= 0) {
        double fac = sg * (v1x * px + v1y * py) * (v2x * px + v2y * py);
        if (fac == 0.0) return;
        double complex C_buf[9];
        const double complex *C = Cg_pre;
        if (!C) {
            interp_mat(S->Cg_pair, S->n_cg, nn, rp - S->shift, C_buf);
            C = C_buf;
        }
        for (int ia = 0; ia < na; ia++) {
            double complex fua = fac * upc[ia];
            for (int ib = 0; ib < na; ib++)
                acc[ia * na + ib] += fua * upc[ib] * C[ia * na + ib];
        }
    } else {
        double c = creal(ep), s = cimag(ep);
        double w1x = c * v1x + s * v1y, w1y = c * v1y - s * v1x;
        double w2x = c * v2x + s * v2y, w2y = c * v2y - s * v2x;
        double r2 = sg * rp * rp;
        double a00 = r2 * (w1x * w2x);
        double a01 = r2 * (w1x * w2y + w1y * w2x);
        double a11 = r2 * (w1y * w2y);
        double complex H[27];
        interp_mat(S->Ht_pair, S->n_ht, 3 * nn, rp - S->shift, H);
        const double complex *H00 = H;
        const double complex *H01 = H + nn;
        const double complex *H11 = H + 2 * nn;
        for (int ia = 0; ia < na; ia++) {
            double complex ua = upc[ia];
            for (int ib = 0; ib < na; ib++) {
                int k = ia * na + ib;
                acc[k] += ua * upc[ib] * (a00 * H00[k] + a01 * H01[k] + a11 * H11[k]);
            }
        }
    }
}

static inline void accum_f2_term(const SpecData *S, double px, double py,
                                 double v1x, double v1y, double v2x, double v2y,
                                 double sg, double complex *acc) {
    double rp = norm2d(px, py);
    accum_f2_geom(S, px, py, rp, unit_vec(px, py, rp), NULL, v1x, v1y, v2x, v2y, sg, acc);
}

typedef struct {
    double px, py, rp, c, s;
    double complex upc[3];
    double complex C[9];
    double complex H[27];
} FixedP;

static inline void prep_fixed_p(const SpecData *S, double px, double py, FixedP *P) {
    int na = S->na, nn = na * na;
    P->px = px; P->py = py;
    double rp = norm2d(px, py);
    P->rp = rp;
    double tp = rp - S->shift;
    double complex ep = unit_vec(px, py, rp);
    P->c = creal(ep); P->s = cimag(ep);
    for (int ia = 0; ia < na; ia++) P->upc[ia] = cpow_int(ep, S->b_vals[ia]);
    if (S->n_ht <= 0) {
        interp_mat(S->Cg_pair, S->n_cg, nn, tp, P->C);
    } else {
        interp_mat(S->Ht_pair, S->n_ht, 3 * nn, tp, P->H);
    }
}

static inline void accum_f2_fixed(const SpecData *S, const FixedP *P,
                                  double v1x, double v1y, double v2x, double v2y,
                                  double sg, double complex *acc) {
    int na = S->na, nn = na * na;
    if (S->n_ht <= 0) {
        double fac = sg * (v1x * P->px + v1y * P->py) * (v2x * P->px + v2y * P->py);
        if (fac == 0.0) return;
        for (int ia = 0; ia < na; ia++) {
            double complex fua = fac * P->upc[ia];
            for (int ib = 0; ib < na; ib++)
                acc[ia * na + ib] += fua * P->upc[ib] * P->C[ia * na + ib];
        }
    } else {
        double c = P->c, s = P->s;
        double w1x = c * v1x + s * v1y, w1y = c * v1y - s * v1x;
        double w2x = c * v2x + s * v2y, w2y = c * v2y - s * v2x;
        double r2 = sg * P->rp * P->rp;
        double a00 = r2 * (w1x * w2x);
        double a01 = r2 * (w1x * w2y + w1y * w2x);
        double a11 = r2 * (w1y * w2y);
        const double complex *H00 = P->H;
        const double complex *H01 = P->H + nn;
        const double complex *H11 = P->H + 2 * nn;
        for (int ia = 0; ia < na; ia++) {
            double complex ua = P->upc[ia];
            for (int ib = 0; ib < na; ib++) {
                int k = ia * na + ib;
                acc[k] += ua * P->upc[ib] * (a00 * H00[k] + a01 * H01[k] + a11 * H11[k]);
            }
        }
    }
}

/* ---- Exported entry points ----------------------------------------------------------------------- */

int eval_G_grid_c(int nl, const double *lv, const double *w, double Lx, double Ly,
                   double shift, double edge, const EstData *E,
                   double complex *G_out, int *nz_mask, int nthreads) {
    int status = 0;
    int nn = E->na * E->na;
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nl > 256) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double complex *Ga = G_out + (size_t)a * nn;
        int ok = eval_G_one(E, shift, edge, lx, ly, Lx - lx, Ly - ly, Ga);
        if (ok < 0) status = 1;
        if (ok > 0) {
            double wa = w[a];
            for (int k = 0; k < nn; k++) Ga[k] *= wa;
            nz_mask[a] = 1;
        } else {
            for (int k = 0; k < nn; k++) Ga[k] = 0.0;
            nz_mask[a] = 0;
        }
    }
    return status;
}

int r2u_single_c(int nl, const double *lv, const double *w, double L1x, double L1y,
                  double q1x, double q1y, double q3x, double q3y, int k1, int k2,
                  const EstData *Ex, const SpecData *S,
                  double *out_re, double *out_im, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;
    double v1x = (k1 == FIELD_LENS) ? q1x : -q1y;
    double v1y = (k1 == FIELD_LENS) ? q1y : q1x;
    double v2x = (k2 == FIELD_LENS) ? q3x : -q3y;
    double v2y = (k2 == FIELD_LENS) ? q3y : q3x;
    double sr = 0.0, si = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr,si) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double lpx = L1x - lx, lpy = L1y - ly;
        double rl, rlp;
        double complex el, elp, G[9];
        EVAL_OR_SKIP(eval_G_geom(Ex, S->shift, S->edge, lx, ly, lpx, lpy, G, &rl, &rlp, &el, &elp));
        double l3x = -lpx, l3y = -lpy;
        double complex e3 = (rlp > 0.0) ? -elp : 1.0;
        double complex u1[3], u3[3], acc[9];
        for (int ia = 0; ia < na; ia++) {
            u1[ia] = cpow_int(conj(el), S->b_vals[ia]);
            u3[ia] = cpow_int(conj(e3), S->b_vals[ia]);
        }
        for (int k = 0; k < nn; k++) acc[k] = 0.0;
        accum_f2_geom(S, lx, ly, rl, el, NULL, v1x, v1y, v2x, v2y, 1.0, acc);
        accum_f2_term(S, lx - q1x, ly - q1y, v1x, v1y, v2x, v2y, -1.0, acc);
        accum_f2_term(S, lx - q3x, ly - q3y, v1x, v1y, v2x, v2y, -1.0, acc);
        accum_f2_geom(S, l3x, l3y, rlp, e3, NULL, v1x, v1y, v2x, v2y, 1.0, acc);
        double complex s_ = 0.0;
        for (int ia = 0; ia < na; ia++) {
            double complex u1a = u1[ia];
            for (int ib = 0; ib < na; ib++)
                s_ += G[ia * na + ib] * u1a * u3[ib] * acc[ia * na + ib];
        }
        s_ *= w[a];
        sr += creal(s_); si += cimag(s_);
    }
    *out_re = sr;
    *out_im = si;
    return status;
}

int r2u_c(int nl, const double *lv, const double complex *Gw, double L1x, double L1y,
           int nq, const double *q1v, const double *q3v, int k1, int k2,
           const SpecData *S, double complex *out, int nthreads) {
    int na = S->na, nn = na * na;
    double M00r = 0.0, M00i = 0.0, M01r = 0.0, M01i = 0.0, M11r = 0.0, M11i = 0.0;
    double complex *Geff_all = (double complex *)malloc(((size_t)nl * (size_t)nn + 1) * sizeof(double complex));
    if (!Geff_all) return 1;

    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nl > 256) \
        reduction(+:M00r,M00i,M01r,M01i,M11r,M11i)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double l3x = lx - L1x, l3y = ly - L1y;
        double rl = norm2d(lx, ly), r3 = norm2d(l3x, l3y);
        double complex el = unit_vec(lx, ly, rl), e3 = unit_vec(l3x, l3y, r3);
        double complex u1[3], u3[3], Geff[9];
        for (int ia = 0; ia < na; ia++) {
            u1[ia] = cpow_int(conj(el), S->b_vals[ia]);
            u3[ia] = cpow_int(conj(e3), S->b_vals[ia]);
        }
        const double complex *Ga = Gw + (size_t)a * nn;
        double complex *Ge = Geff_all + (size_t)a * nn;
        for (int ia = 0; ia < na; ia++)
            for (int ib = 0; ib < na; ib++) {
                double complex v = Ga[ia * na + ib] * u1[ia] * u3[ib];
                Geff[ia * na + ib] = v;
                Ge[ia * na + ib] = v;
            }

        double ps[2][2] = {{lx, ly}, {l3x, l3y}};
        double rs[2] = {rl, r3};
        double complex es[2] = {el, e3};
        for (int sidx = 0; sidx < 2; sidx++) {
            double px = ps[sidx][0], py = ps[sidx][1], rp = rs[sidx];
            double complex ep = es[sidx];
            double complex upc[3];
            for (int ia = 0; ia < na; ia++) upc[ia] = cpow_int(ep, S->b_vals[ia]);
            double tp = rp - S->shift;
            if (S->n_ht <= 0) {
                double complex C[9], sc = 0.0;
                interp_mat(S->Cg_pair, S->n_cg, nn, tp, C);
                for (int ia = 0; ia < na; ia++)
                    for (int ib = 0; ib < na; ib++)
                        sc += Geff[ia * na + ib] * upc[ia] * upc[ib] * C[ia * na + ib];
                double complex t00 = sc * (px * px), t01 = sc * (px * py), t11 = sc * (py * py);
                M00r += creal(t00); M00i += cimag(t00);
                M01r += creal(t01); M01i += cimag(t01);
                M11r += creal(t11); M11i += cimag(t11);
            } else {
                double complex H[27], T00 = 0.0, T01 = 0.0, T11 = 0.0;
                interp_mat(S->Ht_pair, S->n_ht, 3 * nn, tp, H);
                const double complex *H00 = H, *H01 = H + nn, *H11 = H + 2 * nn;
                double r2 = rp * rp;
                for (int ia = 0; ia < na; ia++) {
                    for (int ib = 0; ib < na; ib++) {
                        int k = ia * na + ib;
                        double complex w_ = Geff[k] * upc[ia] * upc[ib] * r2;
                        T00 += w_ * H00[k];
                        T01 += w_ * H01[k];
                        T11 += w_ * H11[k];
                    }
                }
                double c = creal(ep), s = cimag(ep);
                double cc = c * c, ss = s * s, cs = c * s;
                double complex L00 = cc * T00 - 2.0 * cs * T01 + ss * T11;
                double complex L11 = ss * T00 + 2.0 * cs * T01 + cc * T11;
                double complex L01 = cs * (T00 - T11) + (cc - ss) * T01;
                M00r += creal(L00); M00i += cimag(L00);
                M01r += creal(L01); M01i += cimag(L01);
                M11r += creal(L11); M11i += cimag(L11);
            }
        }
    }
    double complex M00 = M00r + I * M00i, M01 = M01r + I * M01i, M11 = M11r + I * M11i;

    if (nq >= 4) {
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int q = 0; q < nq; q++) {
            double q1x = q1v[2 * q], q1y = q1v[2 * q + 1];
            double q3x = q3v[2 * q], q3y = q3v[2 * q + 1];
            double v1x = (k1 == FIELD_LENS) ? q1x : -q1y;
            double v1y = (k1 == FIELD_LENS) ? q1y : q1x;
            double v2x = (k2 == FIELD_LENS) ? q3x : -q3y;
            double v2y = (k2 == FIELD_LENS) ? q3y : q3x;
            double complex tot = (v1x * v2x) * M00 + (v1x * v2y + v1y * v2x) * M01 + (v1y * v2y) * M11;
            for (int a = 0; a < nl; a++) {
                double lx = lv[2 * a], ly = lv[2 * a + 1];
                double complex acc[9];
                for (int k = 0; k < nn; k++) acc[k] = 0.0;
                accum_f2_term(S, lx - q1x, ly - q1y, v1x, v1y, v2x, v2y, -1.0, acc);
                accum_f2_term(S, lx - q3x, ly - q3y, v1x, v1y, v2x, v2y, -1.0, acc);
                const double complex *Ge = Geff_all + (size_t)a * nn;
                for (int k = 0; k < nn; k++) tot += Ge[k] * acc[k];
            }
            out[q] = tot;
        }
    } else {
        for (int q = 0; q < nq; q++) {
            double q1x = q1v[2 * q], q1y = q1v[2 * q + 1];
            double q3x = q3v[2 * q], q3y = q3v[2 * q + 1];
            double v1x = (k1 == FIELD_LENS) ? q1x : -q1y;
            double v1y = (k1 == FIELD_LENS) ? q1y : q1x;
            double v2x = (k2 == FIELD_LENS) ? q3x : -q3y;
            double v2y = (k2 == FIELD_LENS) ? q3y : q3x;
            double sr = 0.0, si = 0.0;
            #pragma omp parallel for schedule(static) num_threads(nthreads) if(nl > 256) reduction(+:sr,si)
            for (int a = 0; a < nl; a++) {
                double lx = lv[2 * a], ly = lv[2 * a + 1];
                double complex acc[9];
                for (int k = 0; k < nn; k++) acc[k] = 0.0;
                accum_f2_term(S, lx - q1x, ly - q1y, v1x, v1y, v2x, v2y, -1.0, acc);
                accum_f2_term(S, lx - q3x, ly - q3y, v1x, v1y, v2x, v2y, -1.0, acc);
                const double complex *Ge = Geff_all + (size_t)a * nn;
                double complex s_ = 0.0;
                for (int k = 0; k < nn; k++) s_ += Ge[k] * acc[k];
                sr += creal(s_); si += cimag(s_);
            }
            out[q] = (v1x * v2x) * M00 + (v1x * v2y + v1y * v2x) * M01 + (v1y * v2y) * M11 + (sr + I * si);
        }
    }
    free(Geff_all);
    return 0;
}

int su_c(int nl, const double *lv, const double *w, double L1x, double L1y, double L2x, double L2y,
          int field, const EstData *Ex, const EstData *Ey, const SpecData *S,
          double *out_re, double *out_im, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;
    int need_cg = (field == FIELD_LENS || field == FIELD_CURL);
    int need_cl = (field == FIELD_AMP || field == FIELD_TAU || field == FIELD_ROT);
    double sr = 0.0, si = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr,si) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double l1mx = L1x - lx, l1my = L1y - ly;
        double l2px = L2x + lx, l2py = L2y + ly;
        double l2p2 = l2px * l2px + l2py * l2py;
        if (l2p2 < Ey->rmin2 || l2p2 > Ey->rmax2) continue;
        double rl, r1m, rml, r2p;
        double complex el, e1m, eml, e2p, Gx[9], Gy[9], C[9], F[9];
        EVAL_OR_SKIP(eval_G_geom(Ex, S->shift, S->edge, lx, ly, l1mx, l1my, Gx, &rl, &r1m, &el, &e1m));
        EVAL_OR_SKIP(eval_G_geom(Ey, S->shift, S->edge, -lx, -ly, l2px, l2py, Gy, &rml, &r2p, &eml, &e2p));
        interp_mat(S->Ct_pair, S->n_ct, nn, rl - S->shift, C);
        double complex Cg1[9], Cg2[9], Cp1[9], Cp2[9], Cl1[9], Cl2[9];
        if (need_cg) {
            interp_mat(S->Cg_pair, S->n_cg, nn, r1m - S->shift, Cg1);
            interp_mat(S->Cg_pair, S->n_cg, nn, r2p - S->shift, Cg2);
            if (S->n_cp > 0) {
                interp_mat(S->Cp_pair, S->n_cp, nn, r1m - S->shift, Cp1);
                interp_mat(S->Cp_pair, S->n_cp, nn, r2p - S->shift, Cp2);
            }
        } else if (need_cl) {
            interp_mat(S->Cl_pair, S->n_cl, nn, r1m - S->shift, Cl1);
            interp_mat(S->Cl_pair, S->n_cl, nn, r2p - S->shift, Cl2);
        }
        eval_f_vals(S, l1mx, l1my, e1m, Cg1, Cp1, Cl1, l2px, l2py, e2p, Cg2, Cp2, Cl2, field, F);
        double complex T1[9], s_ = 0.0;
        for (int j = 0; j < na; j++)
            for (int p = 0; p < na; p++) {
                double complex v = 0.0;
                for (int i = 0; i < na; i++) v += Gx[i * na + j] * C[i * na + p];
                T1[j * na + p] = v;
            }
        for (int j = 0; j < na; j++)
            for (int q = 0; q < na; q++) {
                double complex v = 0.0;
                for (int p = 0; p < na; p++) v += T1[j * na + p] * Gy[p * na + q];
                s_ += v * F[j * na + q];
            }
        s_ *= 4.0 * w[a];
        sr += creal(s_); si += cimag(s_);
    }
    *out_re = sr;
    *out_im = si;
    return status;
}

int t0u_c(int nl, const double *lv, const double *w, double L1x, double L1y, double L2x, double L2y,
           const EstData *Ex, const EstData *Ey, const EstData *Ez, const SpecData *S,
           double *out_re, double *out_im, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;
    double sr = 0.0, si = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr,si) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double l1mx = L1x - lx, l1my = L1y - ly;
        double l2px = L2x + lx, l2py = L2y + ly;
        double l2p2 = l2px * l2px + l2py * l2py;
        if (l2p2 < Ey->rmin2 || l2p2 > Ey->rmax2 || l2p2 < Ez->rmin2 || l2p2 > Ez->rmax2) continue;
        double rl, r1m, rml, r2p;
        double complex Gx[9], Gy[9], Gz[9], C1[9], C2[9], C3[9];
        EVAL_OR_SKIP(eval_G_geom(Ex, S->shift, S->edge, lx, ly, l1mx, l1my, Gx, &rl, &r1m, NULL, NULL));
        EVAL_OR_SKIP(eval_G_geom(Ey, S->shift, S->edge, -lx, -ly, l2px, l2py, Gy, &rml, &r2p, NULL, NULL));
        EVAL_OR_SKIP(eval_G_one(Ez, S->shift, S->edge, -l2px, -l2py, -l1mx, -l1my, Gz));
        interp_mat(S->Ct_pair, S->n_ct, nn, rl - S->shift, C1);
        interp_mat(S->Ct_pair, S->n_ct, nn, r2p - S->shift, C2);
        interp_mat(S->Ct_pair, S->n_ct, nn, r1m - S->shift, C3);
        double complex A[9], B[9];
        for (int j = 0; j < na; j++)
            for (int p = 0; p < na; p++) {
                double complex v = 0.0;
                for (int i = 0; i < na; i++) v += Gx[i * na + j] * C1[i * na + p];
                A[j * na + p] = v;
            }
        for (int j = 0; j < na; j++)
            for (int q = 0; q < na; q++) {
                double complex v = 0.0;
                for (int p = 0; p < na; p++) v += A[j * na + p] * Gy[p * na + q];
                B[j * na + q] = v;
            }
        for (int j = 0; j < na; j++)
            for (int r = 0; r < na; r++) {
                double complex v = 0.0;
                for (int q = 0; q < na; q++) v += B[j * na + q] * C2[q * na + r];
                A[j * na + r] = v;
            }
        for (int j = 0; j < na; j++)
            for (int s = 0; s < na; s++) {
                double complex v = 0.0;
                for (int r = 0; r < na; r++) v += A[j * na + r] * Gz[r * na + s];
                B[j * na + s] = v;
            }
        double complex s_ = 0.0;
        for (int j = 0; j < na; j++)
            for (int s = 0; s < na; s++)
                s_ += B[j * na + s] * C3[s * na + j];
        s_ *= 8.0 * w[a];
        sr += creal(s_); si += cimag(s_);
    }
    *out_re = sr;
    *out_im = si;
    return status;
}

int pair_loops_c(int nl, const double *lv, const double complex *Gw, double L1x, double L1y,
                  double L2x, double L2y, int nq, const double *qv,
                  int kind0, int kind1, const EstData *Ey, const SpecData *S,
                  double complex *K_out, double complex *S_out, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;
    double L3x = -L1x - L2x, L3y = -L1y - L2y;
    int need_cl_0 = (kind0 == FIELD_AMP || kind0 == FIELD_TAU || kind0 == FIELD_ROT);
    int need_cg_1 = (kind1 == FIELD_LENS || kind1 == FIELD_CURL || S->n_ht <= 0);
    int need_cl_1 = (kind1 == FIELD_AMP || kind1 == FIELD_TAU || kind1 == FIELD_ROT);
    for (int k = 0; k < nq; k++) { K_out[k] = 0.0; S_out[k] = 0.0; }

    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        double complex *Kt = (double complex *)calloc((size_t)nq + 1, sizeof(double complex));
        double complex *St = (double complex *)calloc((size_t)nq + 1, sizeof(double complex));
        if (!Kt || !St) status = 1;

        #pragma omp for schedule(dynamic, 16)
        for (int a = 0; a < nl; a++) {
            if (status) continue;
            double lax = lv[2 * a], lay = lv[2 * a + 1];
            double l1mx = L1x - lax, l1my = L1y - lay;
            const double complex *Gx = Gw + (size_t)a * nn;

            double r_la = norm2d(lax, lay), r_l1m = norm2d(l1mx, l1my);
            double complex e_la = unit_vec(lax, lay, r_la);
            double complex e_l1m = unit_vec(l1mx, l1my, r_l1m);
            double complex Cg_la[9], Cp_la[9], Cl_la[9], Cg_l1m[9], Cp_l1m[9], Cl_l1m[9];
            interp_mat(S->Cg_pair, S->n_cg, nn, r_l1m - S->shift, Cg_l1m);
            if (S->n_cp > 0) interp_mat(S->Cp_pair, S->n_cp, nn, r_l1m - S->shift, Cp_l1m);
            if (need_cl_0) interp_mat(S->Cl_pair, S->n_cl, nn, r_l1m - S->shift, Cl_l1m);
            if (need_cg_1) {
                interp_mat(S->Cg_pair, S->n_cg, nn, r_la - S->shift, Cg_la);
                if (S->n_cp > 0) interp_mat(S->Cp_pair, S->n_cp, nn, r_la - S->shift, Cp_la);
            }
            if (need_cl_1) interp_mat(S->Cl_pair, S->n_cl, nn, r_la - S->shift, Cl_la);

            double complex u3_la[3];
            double complex e_mla = (r_la > 0.0) ? -e_la : 1.0;
            for (int ia = 0; ia < na; ia++) u3_la[ia] = cpow_int(conj(e_mla), S->b_vals[ia]);

            FixedP P_s0, P_s01;
            prep_fixed_p(S, -L3x - lax, -L3y - lay, &P_s0);
            prep_fixed_p(S, -lax, -lay, &P_s01);

            for (int q = 0; q < nq; q++) {
                double qx = qv[2 * q], qy = qv[2 * q + 1];
                double lbx = qx - l1mx, lby = qy - l1my;
                double l2mx = L2x - lbx, l2my = L2y - lby;
                double r_lb, r_l2m;
                double complex e_lb, e_l2m, Gy[9];
                EVAL_OR_SKIP(eval_G_geom(Ey, S->shift, S->edge, lbx, lby, l2mx, l2my, Gy,
                                 &r_lb, &r_l2m, &e_lb, &e_l2m));

                double complex Cg_lb[9], Cp_lb[9], Cl_lb[9], Cg_l2m[9], Cp_l2m[9], Cl_l2m[9];
                interp_mat(S->Cg_pair, S->n_cg, nn, r_lb - S->shift, Cg_lb);
                if (S->n_cp > 0) interp_mat(S->Cp_pair, S->n_cp, nn, r_lb - S->shift, Cp_lb);
                if (need_cl_0) interp_mat(S->Cl_pair, S->n_cl, nn, r_lb - S->shift, Cl_lb);
                if (need_cg_1) {
                    interp_mat(S->Cg_pair, S->n_cg, nn, r_l2m - S->shift, Cg_l2m);
                    if (S->n_cp > 0) interp_mat(S->Cp_pair, S->n_cp, nn, r_l2m - S->shift, Cp_l2m);
                }
                if (need_cl_1) interp_mat(S->Cl_pair, S->n_cl, nn, r_l2m - S->shift, Cl_l2m);

                double complex F1[9], T[9], H[9], F2[9];
                eval_f_vals(S, l1mx, l1my, e_l1m, Cg_l1m, Cp_l1m, Cl_l1m,
                            lbx, lby, e_lb, Cg_lb, Cp_lb, Cl_lb, kind0, F1);
                if (na == 1) {
                    H[0] = Gx[0] * F1[0] * Gy[0];
                } else {
                    for (int i = 0; i < na; i++)
                        for (int p = 0; p < na; p++) {
                            double complex v = 0.0;
                            for (int j = 0; j < na; j++) v += Gx[i * na + j] * F1[j * na + p];
                            T[i * na + p] = v;
                        }
                    for (int r = 0; r < na; r++)
                        for (int i = 0; i < na; i++) {
                            double complex v = 0.0;
                            for (int p = 0; p < na; p++) v += T[i * na + p] * Gy[p * na + r];
                            H[r * na + i] = v;
                        }
                }

                eval_f_vals(S, l2mx, l2my, e_l2m, Cg_l2m, Cp_l2m, Cl_l2m,
                            lax, lay, e_la, Cg_la, Cp_la, Cl_la, kind1, F2);
                double complex sk = 0.0;
                for (int k = 0; k < nn; k++) sk += H[k] * F2[k];
                Kt[q] += sk;

                double complex *Hs = H;
                double complex Hs_buf[9];
                if (kind0 != FIELD_LENS) {
                    eval_f_vals(S, l1mx, l1my, e_l1m, Cg_l1m, Cp_l1m, Cl_l1m,
                                lbx, lby, e_lb, Cg_lb, Cp_lb, Cl_lb, FIELD_LENS, F1);
                    if (na == 1) {
                        Hs_buf[0] = Gx[0] * F1[0] * Gy[0];
                    } else {
                        for (int i = 0; i < na; i++)
                            for (int p = 0; p < na; p++) {
                                double complex v = 0.0;
                                for (int j = 0; j < na; j++) v += Gx[i * na + j] * F1[j * na + p];
                                T[i * na + p] = v;
                            }
                        for (int r = 0; r < na; r++)
                            for (int i = 0; i < na; i++) {
                                double complex v = 0.0;
                                for (int p = 0; p < na; p++) v += T[i * na + p] * Gy[p * na + r];
                                Hs_buf[r * na + i] = v;
                            }
                    }
                    Hs = Hs_buf;
                }

                double complex acc[9];
                for (int k = 0; k < nn; k++) acc[k] = 0.0;
                accum_f2_geom(S, l2mx, l2my, r_l2m, e_l2m, (S->n_ht <= 0) ? Cg_l2m : NULL,
                              -qx, -qy, -L3x, -L3y, 1.0, acc);
                accum_f2_fixed(S, &P_s0, -qx, -qy, -L3x, -L3y, -1.0, acc);
                accum_f2_term(S, -qx - lax, -qy - lay, -qx, -qy, -L3x, -L3y, -1.0, acc);
                accum_f2_fixed(S, &P_s01, -qx, -qy, -L3x, -L3y, 1.0, acc);

                double complex u1_l2m[3];
                for (int ia = 0; ia < na; ia++) u1_l2m[ia] = cpow_int(conj(e_l2m), S->b_vals[ia]);

                double complex ss = 0.0;
                for (int r = 0; r < na; r++) {
                    double complex ur = u1_l2m[r];
                    for (int i = 0; i < na; i++)
                        ss += Hs[r * na + i] * ur * u3_la[i] * acc[r * na + i];
                }
                St[q] += ss;
            }
        }

        if (!status) {
            #pragma omp critical
            for (int k = 0; k < nq; k++) { K_out[k] += Kt[k]; S_out[k] += St[k]; }
        }

        free(Kt);
        free(St);
    }
    return status;
}

int ring110_c(int nl, const double *lv, const double complex *G1w,
               double L1x, double L1y, double L2x, double L2y,
               int nq, const double *qv, const double *wq_cl,
               const EstData *E2, const EstData *E3, const SpecData *S,
               double *out_re, double *out_im, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;
    double sr = 0.0, si = 0.0;

    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads) reduction(+:sr,si) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lax = lv[2 * a], lay = lv[2 * a + 1];
        double l1mx = L1x - lax, l1my = L1y - lay;
        const double complex *G1 = G1w + (size_t)a * nn;

        double r_la = norm2d(lax, lay), r_l1m = norm2d(l1mx, l1my);
        double complex e_la = unit_vec(lax, lay, r_la);
        double complex e_l1m = unit_vec(l1mx, l1my, r_l1m);
        double complex Cg_la[9], Cg_l1m[9], Cp_la[9], Cp_l1m[9];
        interp_mat(S->Cg_pair, S->n_cg, nn, r_la - S->shift, Cg_la);
        interp_mat(S->Cg_pair, S->n_cg, nn, r_l1m - S->shift, Cg_l1m);
        if (S->n_cp > 0) {
            interp_mat(S->Cp_pair, S->n_cp, nn, r_la - S->shift, Cp_la);
            interp_mat(S->Cp_pair, S->n_cp, nn, r_l1m - S->shift, Cp_l1m);
        }

        double complex loc = 0.0;
        for (int q = 0; q < nq; q++) {
            double qx = qv[2 * q], qy = qv[2 * q + 1];
            double lbx = qx - lax, lby = qy - lay;
            double m1bx = -L1x - lbx, m1by = -L1y - lby;
            /* Pre-check E3's bounding box BEFORE evaluating E2! */
            double m1b2 = m1bx * m1bx + m1by * m1by;
            if (m1b2 < E3->rmin2 || m1b2 > E3->rmax2) continue;
            double l2mx = L2x - lbx, l2my = L2y - lby;
            double l2m2 = l2mx * l2mx + l2my * l2my;
            if (l2m2 < E3->rmin2 || l2m2 > E3->rmax2) continue;

            double r_lb, r_l2m, r_ml2m, r_m1b;
            double complex e_lb, e_m1b, G2[9], G3[9];
            EVAL_OR_SKIP(eval_G_geom(E2, S->shift, S->edge, lbx, lby, l2mx, l2my, G2, &r_lb, &r_l2m, &e_lb, NULL));
            EVAL_OR_SKIP(eval_G_geom(E3, S->shift, S->edge, -l2mx, -l2my, m1bx, m1by, G3, &r_ml2m, &r_m1b, NULL, &e_m1b));

            double complex Ct[9], T[9], H[9];
            interp_mat(S->Ct_pair, S->n_ct, nn, r_l2m - S->shift, Ct);
            if (na == 1) {
                H[0] = G2[0] * Ct[0] * G3[0];
            } else {
                for (int p = 0; p < na; p++)
                    for (int r = 0; r < na; r++) {
                        double complex v = 0.0;
                        for (int c = 0; c < na; c++) v += G2[p * na + c] * Ct[c * na + r];
                        T[p * na + r] = v;
                    }
                for (int p = 0; p < na; p++)
                    for (int s = 0; s < na; s++) {
                        double complex v = 0.0;
                        for (int r = 0; r < na; r++) v += T[p * na + r] * G3[r * na + s];
                        H[p * na + s] = v;
                    }
            }

            double complex e12_1 = e_la * conj(e_lb);
            double complex e12_2 = e_l1m * conj(e_m1b);
            double complex e1p[3], e1m[3], e2p[3], e2m[3];
            for (int ia = 0; ia < na; ia++) {
                int b = S->b_vals[ia];
                e1p[ia] = cpow_int(e12_1, b); e1m[ia] = cpow_int(e12_1, -b);
                e2p[ia] = cpow_int(e12_2, b); e2m[ia] = cpow_int(e12_2, -b);
            }

            double complex Cg_lb[9], Cg_m1b[9], F1[9], F2[9];
            interp_mat(S->Cg_pair, S->n_cg, nn, r_lb - S->shift, Cg_lb);
            interp_mat(S->Cg_pair, S->n_cg, nn, r_m1b - S->shift, Cg_m1b);

            double d1a = qx * lax + qy * lay, d1b = qx * lbx + qy * lby;
            double d2a = -(qx * l1mx + qy * l1my), d2b = -(qx * m1bx + qy * m1by);
            for (int ia = 0; ia < na; ia++) {
                for (int ib = 0; ib < na; ib++) {
                    int k = ia * na + ib;
                    F1[k] = d1a * Cg_la[k] * e1p[ib] + d1b * Cg_lb[k] * e1m[ia];
                    F2[k] = d2a * Cg_l1m[k] * e2p[ib] + d2b * Cg_m1b[k] * e2m[ia];
                }
            }
            if (S->n_cp > 0) {
                double complex Cp_lb[9], Cp_m1b[9];
                interp_mat(S->Cp_pair, S->n_cp, nn, r_lb - S->shift, Cp_lb);
                interp_mat(S->Cp_pair, S->n_cp, nn, r_m1b - S->shift, Cp_m1b);
                double dp1a = qx * (-lay) + qy * lax, dp1b = qx * (-lby) + qy * lbx;
                double dp2a = -(qx * (-l1my) + qy * l1mx), dp2b = -(qx * (-m1by) + qy * m1bx);
                for (int ia = 0; ia < na; ia++) {
                    for (int ib = 0; ib < na; ib++) {
                        int k = ia * na + ib;
                        F1[k] += dp1a * Cp_la[k] * e1p[ib] + dp1b * Cp_lb[k] * e1m[ia];
                        F2[k] += dp2a * Cp_l1m[k] * e2p[ib] + dp2b * Cp_m1b[k] * e2m[ia];
                    }
                }
            }

            double complex v_ = 0.0;
            if (na == 1) {
                v_ = G1[0] * F1[0] * H[0] * F2[0];
            } else {
                double complex A[9];
                for (int j = 0; j < na; j++)
                    for (int p = 0; p < na; p++) {
                        double complex v = 0.0;
                        for (int i = 0; i < na; i++) v += G1[i * na + j] * F1[i * na + p];
                        A[j * na + p] = v;
                    }
                for (int j = 0; j < na; j++)
                    for (int s = 0; s < na; s++) {
                        double complex v = 0.0;
                        for (int p = 0; p < na; p++) v += A[j * na + p] * H[p * na + s];
                        v_ += v * F2[j * na + s];
                    }
            }
            loc += v_ * wq_cl[q];
        }
        sr += creal(loc);
        si += cimag(loc);
    }
    *out_re = 8.0 * sr;
    *out_im = 8.0 * si;
    return status;
}

int response_c(int nl, const double *lv, const double *w, double Lx, double Ly, int field,
                const EstData *E, const SpecData *S, double *out_re, double *out_im, int nthreads) {
    int status = 0;
    int nn = S->na * S->na;
    int need_cg = (field == FIELD_LENS || field == FIELD_CURL);
    int need_cl = (field == FIELD_AMP || field == FIELD_TAU || field == FIELD_ROT);
    double sr = 0.0, si = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr,si) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double lmx = Lx - lx, lmy = Ly - ly;
        double r1, r2;
        double complex e1, e2, G[9], F[9];
        EVAL_OR_SKIP(eval_G_geom(E, S->shift, S->edge, lx, ly, lmx, lmy, G, &r1, &r2, &e1, &e2));
        double complex Cg1[9], Cg2[9], Cp1[9], Cp2[9], Cl1[9], Cl2[9];
        if (need_cg) {
            interp_mat(S->Cg_pair, S->n_cg, nn, r1 - S->shift, Cg1);
            interp_mat(S->Cg_pair, S->n_cg, nn, r2 - S->shift, Cg2);
            if (S->n_cp > 0) {
                interp_mat(S->Cp_pair, S->n_cp, nn, r1 - S->shift, Cp1);
                interp_mat(S->Cp_pair, S->n_cp, nn, r2 - S->shift, Cp2);
            }
        } else if (need_cl) {
            interp_mat(S->Cl_pair, S->n_cl, nn, r1 - S->shift, Cl1);
            interp_mat(S->Cl_pair, S->n_cl, nn, r2 - S->shift, Cl2);
        }
        eval_f_vals(S, lx, ly, e1, Cg1, Cp1, Cl1, lmx, lmy, e2, Cg2, Cp2, Cl2, field, F);
        double complex s_ = 0.0;
        for (int k = 0; k < nn; k++) s_ += G[k] * F[k];
        s_ *= w[a];
        sr += creal(s_); si += cimag(s_);
    }
    *out_re = sr;
    *out_im = si;
    return status;
}

/* ========================================================================================================
 * Real-TEB fast path (exact to machine precision for all real-TEB estimators & parity-symmetric spectra)
 * ======================================================================================================== */

typedef struct {
    int na;                      /* 1 (T), 2 (EB), or 3 (TEB) */
    double shift;
    double edge;
    double inv_edge;
    int n_ct;
    const double *Ct_teb;        /* (n_ct, 4): [TT, EE, BB, TE] */
    int n_cg;
    const double *Cg_teb;        /* (n_cg, 4): [TT, EE, BB, TE] */
    const double *Cg_sd;         /* (n_cg, 4): [TT, 0.5*(EE+BB), 0.5*(EE-BB), TE] */
    const double *Cg_sd_soa;     /* (4, n_cg + 1) SoA with end sentinel for SIMD */
    int n_cp;
    const double *Cp_teb;        /* (n_cp, 2): [TB, EB] or NULL */
    int n_cl;
    const double *Cl_teb;        /* (n_cl, 4): [TT, EE, BB, TE] or NULL */
    int n_ht;
    const double *Ht_teb;        /* (n_ht, 10): [Hxx(TT,S,D,TE), Hyy(TT,S,D,TE), Hxy(TB,EB)] or NULL */
    const double *Ht_teb_soa;    /* (10, n_ht + 1) SoA with end sentinel for SIMD */
} SpecDataReal;

typedef struct {
    int na;                      /* 1 (T), 2 (EB), or 3 (TEB) */
    int nlegs;
    int n_ent;                   /* nonzero real/imag entries, sorted by band */
    int n_bands;
    int max_abs_s;               /* max |leg_s[u]| */
    const int *leg_s;            /* [nlegs] */
    const unsigned int *leg_bmask; /* [nlegs] bitmask of bands touching leg u (if n_bands <= 32) */
    const int *leg_has_im;       /* [nlegs] 1 if leg has any nonzero imaginary entry, else 0 */
    const int *band_i0;          /* [n_bands] */
    const int *band_i1;          /* [n_bands] */
    const int *band_off;         /* [n_bands + 1] */
    const int *ent_slot;         /* [n_ent]: u * (2*na) + is_im * na + ia */
    const double *leg_w;         /* [(lmax + 1) * n_ent] */
    int ngroups;
    const int *grp_A;            /* [ngroups] */
    const int *grp_off;          /* [ngroups + 1] */
    int nterms;
    const int *term_B;           /* [nterms] */
    const double *term_hr;       /* [nterms] */
    const double *term_hi;       /* [nterms] */
    double rmin2;
    double rmax2;
} EstDataReal;

static inline int interp_r4(const double *tab, int n_len, double t, double *out) {
    if (__builtin_expect(n_len <= 0 || t < -1.0 || t > (double)n_len, 0)) {
        out[0] = 0.0; out[1] = 0.0; out[2] = 0.0; out[3] = 0.0;
        return 0;
    }
    int n = n_len - 1;
    if (__builtin_expect(t >= 0.0 && t < (double)n, 1)) {
        int i = (int)t;
        double f = t - (double)i, f1 = 1.0 - f;
        const double *a0 = tab + (size_t)i * 4;
        const double *a1 = a0 + 4;
        out[0] = a0[0] * f1 + a1[0] * f;
        out[1] = a0[1] * f1 + a1[1] * f;
        out[2] = a0[2] * f1 + a1[2] * f;
        out[3] = a0[3] * f1 + a1[3] * f;
        return 1;
    }
    const double *a = (t <= 0.0) ? tab : (tab + (size_t)n * 4);
    out[0] = a[0]; out[1] = a[1]; out[2] = a[2]; out[3] = a[3];
    return 1;
}

static inline int interp_r10(const double *tab, int n_len, double t, double *out) {
    if (__builtin_expect(n_len <= 0 || t < -1.0 || t > (double)n_len, 0)) {
        for (int k = 0; k < 10; k++) out[k] = 0.0;
        return 0;
    }
    int n = n_len - 1;
    if (__builtin_expect(t >= 0.0 && t < (double)n, 1)) {
        int i = (int)t;
        double f = t - (double)i, f1 = 1.0 - f;
        const double *a0 = tab + (size_t)i * 10;
        const double *a1 = a0 + 10;
        for (int k = 0; k < 10; k++) out[k] = a0[k] * f1 + a1[k] * f;
        return 1;
    }
    const double *a = (t <= 0.0) ? tab : (tab + (size_t)n * 10);
    for (int k = 0; k < 10; k++) out[k] = a[k];
    return 1;
}

/* Add a fixed-p term (with v1 = -q, v2 = -L3, sign sg) to the 6-basis linear-in-q coefficients Mx[6], My[6]. */
static inline void accum_fixed_qlinear(const SpecDataReal *S, double px, double py,
                                       double L3x, double L3y, double sg, double *Mx, double *My) {
    double r2 = px * px + py * py;
    if (r2 == 0.0) return;
    double rp = sqrt(r2);
    double inv_r2 = 1.0 / r2;
    double c2 = (px * px - py * py) * inv_r2;
    double s2 = (2.0 * px * py) * inv_r2;
    double c4 = c2 * c2 - s2 * s2;
    double s4 = 2.0 * c2 * s2;
    if (S->n_ht <= 0) {
        double C[4];
        if (!interp_r4(S->Cg_sd, S->n_cg, rp - S->shift, C)) return;
        double dL3 = sg * (L3x * px + L3y * py);
        double cx = dL3 * px, cy = dL3 * py;
        double v0 = C[0], v1 = C[1], v2 = c4 * C[2], v3 = s4 * C[2], v4 = c2 * C[3], v5 = s2 * C[3];
        Mx[0] += cx * v0; Mx[1] += cx * v1; Mx[2] += cx * v2; Mx[3] += cx * v3; Mx[4] += cx * v4; Mx[5] += cx * v5;
        My[0] += cy * v0; My[1] += cy * v1; My[2] += cy * v2; My[3] += cy * v3; My[4] += cy * v4; My[5] += cy * v5;
    } else {
        double H[10];
        if (!interp_r10(S->Ht_teb, S->n_ht, rp - S->shift, H)) return;
        double d2 = -(px * L3x + py * L3y);
        double x2 = -(px * L3y - py * L3x);
        /* d1 = (-px)*qx + (-py)*qy, x1 = (+py)*qx + (-px)*qy */
        double a00_x = sg * (-px) * d2, a00_y = sg * (-py) * d2;
        double a01_x = sg * ((-px) * x2 + py * d2), a01_y = sg * ((-py) * x2 - px * d2);
        double a11_x = sg * py * x2, a11_y = sg * (-px) * x2;

        double mTT = a00_x * H[0] + a11_x * H[4];
        double mS  = a00_x * H[1] + a11_x * H[5];
        double mD  = a00_x * H[2] + a11_x * H[6];
        double mTE = a00_x * H[3] + a11_x * H[7];
        double mTB = a01_x * H[8], mEB = a01_x * H[9];
        Mx[0] += mTT; Mx[1] += mS;
        Mx[2] += c4 * mD - s4 * mEB; Mx[3] += s4 * mD + c4 * mEB;
        Mx[4] += c2 * mTE - s2 * mTB; Mx[5] += s2 * mTE + c2 * mTB;

        mTT = a00_y * H[0] + a11_y * H[4];
        mS  = a00_y * H[1] + a11_y * H[5];
        mD  = a00_y * H[2] + a11_y * H[6];
        mTE = a00_y * H[3] + a11_y * H[7];
        mTB = a01_y * H[8]; mEB = a01_y * H[9];
        My[0] += mTT; My[1] += mS;
        My[2] += c4 * mD - s4 * mEB; My[3] += s4 * mD + c4 * mEB;
        My[4] += c2 * mTE - s2 * mTB; My[5] += s2 * mTE + c2 * mTB;
    }
}

/* Branchless SIMD-vectorizable inner sum over a = 0..nl-1 for one momentum shift q in r2u_real_c. */
static double r2u_sum_p_grad_simd(int nl, int na,
                                  const double * restrict lx_a, const double * restrict ly_a,
                                  const double * restrict g0_a, const double * restrict g1_a,
                                  const double * restrict g2_a, const double * restrict g3_a,
                                  const double * restrict g4_a, const double * restrict g5_a,
                                  double qx, double qy, double v1x, double v1y, double v2x, double v2y,
                                  double shift, int n_cg, const double * restrict Cg_sd_soa) {
    if (n_cg <= 0) return 0.0;
    const size_t str = (size_t)(n_cg + 1);
    const double * restrict tTT = Cg_sd_soa;
    const double * restrict tS  = Cg_sd_soa + str;
    const double * restrict tD  = Cg_sd_soa + 2 * str;
    const double * restrict tTE = Cg_sd_soa + 3 * str;
    const double n_lim = (double)n_cg;
    const double n_max = (double)(n_cg - 1);
    double tot = 0.0;

    if (na == 3) {
        #pragma omp simd reduction(+:tot)
        for (int a = 0; a < nl; a++) {
            double px = lx_a[a] - qx;
            double py = ly_a[a] - qy;
            double r2 = px * px + py * py;
            double rp = sqrt(r2);
            double t = rp - shift;
            int ok = (r2 > 0.0) & (t >= -1.0) & (t <= n_lim);
            double mask = -(double)ok;
            double t0 = (t > 0.0) ? t : 0.0;
            double tc = (t0 < n_max) ? t0 : n_max;
            int i = (int)tc;
            double f = tc - (double)i;
            double f1 = 1.0 - f;
            double inv_r2 = 1.0 / ((r2 > 0.0) ? r2 : 1.0);
            double c2 = (px * px - py * py) * inv_r2;
            double s2 = (2.0 * px * py) * inv_r2;
            double c4 = c2 * c2 - s2 * s2;
            double s4 = 2.0 * c2 * s2;
            double cTT = tTT[i] * f1 + tTT[i + 1] * f;
            double cS  = tS[i]  * f1 + tS[i + 1]  * f;
            double cD  = tD[i]  * f1 + tD[i + 1]  * f;
            double cTE = tTE[i] * f1 + tTE[i + 1] * f;
            double fac = mask * (v1x * px + v1y * py) * (v2x * px + v2y * py);
            tot += fac * (g0_a[a] * cTT + g1_a[a] * cS
                          + (g2_a[a] * c4 + g3_a[a] * s4) * cD
                          + (g4_a[a] * c2 + g5_a[a] * s2) * cTE);
        }
    } else if (na == 2) {
        #pragma omp simd reduction(+:tot)
        for (int a = 0; a < nl; a++) {
            double px = lx_a[a] - qx;
            double py = ly_a[a] - qy;
            double r2 = px * px + py * py;
            double rp = sqrt(r2);
            double t = rp - shift;
            int ok = (r2 > 0.0) & (t >= -1.0) & (t <= n_lim);
            double mask = -(double)ok;
            double t0 = (t > 0.0) ? t : 0.0;
            double tc = (t0 < n_max) ? t0 : n_max;
            int i = (int)tc;
            double f = tc - (double)i;
            double f1 = 1.0 - f;
            double inv_r2 = 1.0 / ((r2 > 0.0) ? r2 : 1.0);
            double c2 = (px * px - py * py) * inv_r2;
            double s2 = (2.0 * px * py) * inv_r2;
            double c4 = c2 * c2 - s2 * s2;
            double s4 = 2.0 * c2 * s2;
            double cS = tS[i] * f1 + tS[i + 1] * f;
            double cD = tD[i] * f1 + tD[i + 1] * f;
            double fac = mask * (v1x * px + v1y * py) * (v2x * px + v2y * py);
            tot += fac * (g1_a[a] * cS + (g2_a[a] * c4 + g3_a[a] * s4) * cD);
        }
    } else {
        #pragma omp simd reduction(+:tot)
        for (int a = 0; a < nl; a++) {
            double px = lx_a[a] - qx;
            double py = ly_a[a] - qy;
            double r2 = px * px + py * py;
            double rp = sqrt(r2);
            double t = rp - shift;
            int ok = (r2 > 0.0) & (t >= -1.0) & (t <= n_lim);
            double mask = -(double)ok;
            double t0 = (t > 0.0) ? t : 0.0;
            double tc = (t0 < n_max) ? t0 : n_max;
            int i = (int)tc;
            double f = tc - (double)i;
            double f1 = 1.0 - f;
            double cTT = tTT[i] * f1 + tTT[i + 1] * f;
            double fac = mask * (v1x * px + v1y * py) * (v2x * px + v2y * py);
            tot += fac * g0_a[a] * cTT;
        }
    }
    return tot;
}

static double r2u_sum_p_exact_simd(int nl, int na,
                                   const double * restrict lx_a, const double * restrict ly_a,
                                   const double * restrict g0_a, const double * restrict g1_a,
                                   const double * restrict g2_a, const double * restrict g3_a,
                                   const double * restrict g4_a, const double * restrict g5_a,
                                   double qx, double qy, double v1x, double v1y, double v2x, double v2y,
                                   double shift, int n_ht, const double * restrict Ht_soa) {
    if (n_ht <= 0) return 0.0;
    const size_t str = (size_t)(n_ht + 1);
    const double * restrict h0 = Ht_soa;
    const double * restrict h1 = Ht_soa + str;
    const double * restrict h2 = Ht_soa + 2 * str;
    const double * restrict h3 = Ht_soa + 3 * str;
    const double * restrict h4 = Ht_soa + 4 * str;
    const double * restrict h5 = Ht_soa + 5 * str;
    const double * restrict h6 = Ht_soa + 6 * str;
    const double * restrict h7 = Ht_soa + 7 * str;
    const double * restrict h8 = Ht_soa + 8 * str;
    const double * restrict h9 = Ht_soa + 9 * str;
    const double n_lim = (double)n_ht;
    const double n_max = (double)(n_ht - 1);
    double tot = 0.0;

    if (na == 3) {
        #pragma omp simd reduction(+:tot)
        for (int a = 0; a < nl; a++) {
            double px = lx_a[a] - qx;
            double py = ly_a[a] - qy;
            double r2 = px * px + py * py;
            double rp = sqrt(r2);
            double t = rp - shift;
            int ok = (r2 > 0.0) & (t >= -1.0) & (t <= n_lim);
            double mask = -(double)ok;
            double t0 = (t > 0.0) ? t : 0.0;
            double tc = (t0 < n_max) ? t0 : n_max;
            int i = (int)tc;
            double f = tc - (double)i;
            double f1 = 1.0 - f;
            double inv_r2 = 1.0 / ((r2 > 0.0) ? r2 : 1.0);
            double c2 = (px * px - py * py) * inv_r2;
            double s2 = (2.0 * px * py) * inv_r2;
            double c4 = c2 * c2 - s2 * s2;
            double s4 = 2.0 * c2 * s2;
            double d1 = px * v1x + py * v1y, x1 = px * v1y - py * v1x;
            double d2 = px * v2x + py * v2y, x2 = px * v2y - py * v2x;
            double a00 = mask * (d1 * d2);
            double a01 = mask * (d1 * x2 + x1 * d2);
            double a11 = mask * (x1 * x2);
            double H0 = h0[i] * f1 + h0[i + 1] * f, H4 = h4[i] * f1 + h4[i + 1] * f;
            double H1 = h1[i] * f1 + h1[i + 1] * f, H5 = h5[i] * f1 + h5[i + 1] * f;
            double H2 = h2[i] * f1 + h2[i + 1] * f, H6 = h6[i] * f1 + h6[i + 1] * f;
            double H3 = h3[i] * f1 + h3[i + 1] * f, H7 = h7[i] * f1 + h7[i + 1] * f;
            double H8 = h8[i] * f1 + h8[i + 1] * f, H9 = h9[i] * f1 + h9[i + 1] * f;
            double m_TT = a00 * H0 + a11 * H4;
            double m_S  = a00 * H1 + a11 * H5;
            double m_D  = a00 * H2 + a11 * H6;
            double m_TE = a00 * H3 + a11 * H7;
            double m_TB = a01 * H8;
            double m_EB = a01 * H9;
            double g2 = g2_a[a], g3 = g3_a[a], g4 = g4_a[a], g5 = g5_a[a];
            tot += g0_a[a] * m_TT + g1_a[a] * m_S
                 + (g2 * c4 + g3 * s4) * m_D + (-g2 * s4 + g3 * c4) * m_EB
                 + (g4 * c2 + g5 * s2) * m_TE + (-g4 * s2 + g5 * c2) * m_TB;
        }
    } else if (na == 2) {
        #pragma omp simd reduction(+:tot)
        for (int a = 0; a < nl; a++) {
            double px = lx_a[a] - qx;
            double py = ly_a[a] - qy;
            double r2 = px * px + py * py;
            double rp = sqrt(r2);
            double t = rp - shift;
            int ok = (r2 > 0.0) & (t >= -1.0) & (t <= n_lim);
            double mask = -(double)ok;
            double t0 = (t > 0.0) ? t : 0.0;
            double tc = (t0 < n_max) ? t0 : n_max;
            int i = (int)tc;
            double f = tc - (double)i;
            double f1 = 1.0 - f;
            double inv_r2 = 1.0 / ((r2 > 0.0) ? r2 : 1.0);
            double c2 = (px * px - py * py) * inv_r2;
            double s2 = (2.0 * px * py) * inv_r2;
            double c4 = c2 * c2 - s2 * s2;
            double s4 = 2.0 * c2 * s2;
            double d1 = px * v1x + py * v1y, x1 = px * v1y - py * v1x;
            double d2 = px * v2x + py * v2y, x2 = px * v2y - py * v2x;
            double a00 = mask * (d1 * d2);
            double a01 = mask * (d1 * x2 + x1 * d2);
            double a11 = mask * (x1 * x2);
            double H1 = h1[i] * f1 + h1[i + 1] * f, H5 = h5[i] * f1 + h5[i + 1] * f;
            double H2 = h2[i] * f1 + h2[i + 1] * f, H6 = h6[i] * f1 + h6[i + 1] * f;
            double H9 = h9[i] * f1 + h9[i + 1] * f;
            double m_S  = a00 * H1 + a11 * H5;
            double m_D  = a00 * H2 + a11 * H6;
            double m_EB = a01 * H9;
            double g2 = g2_a[a], g3 = g3_a[a];
            tot += g1_a[a] * m_S + (g2 * c4 + g3 * s4) * m_D + (-g2 * s4 + g3 * c4) * m_EB;
        }
    } else {
        #pragma omp simd reduction(+:tot)
        for (int a = 0; a < nl; a++) {
            double px = lx_a[a] - qx;
            double py = ly_a[a] - qy;
            double r2 = px * px + py * py;
            double rp = sqrt(r2);
            double t = rp - shift;
            int ok = (r2 > 0.0) & (t >= -1.0) & (t <= n_lim);
            double mask = -(double)ok;
            double t0 = (t > 0.0) ? t : 0.0;
            double tc = (t0 < n_max) ? t0 : n_max;
            int i = (int)tc;
            double f = tc - (double)i;
            double f1 = 1.0 - f;
            double d1 = px * v1x + py * v1y, x1 = px * v1y - py * v1x;
            double d2 = px * v2x + py * v2y, x2 = px * v2y - py * v2x;
            double a00 = mask * (d1 * d2);
            double a11 = mask * (x1 * x2);
            double H0 = h0[i] * f1 + h0[i + 1] * f, H4 = h4[i] * f1 + h4[i + 1] * f;
            tot += g0_a[a] * (a00 * H0 + a11 * H4);
        }
    }
    return tot;
}

/* ---- Exported Real-TEB entry points --------------------------------------------------------------- */

/* ---- vectors of VL points ----------------------------------------------------------------------------------------------
   The kernels below work on VL points at a time, the number of doubles in a hardware vector (GCC / clang vector extensions).
   Matrices are arrays of na x na vectors in the order [i * na + j]; na is a constant in each copy of the inlined functions (NA_CASES). */
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define VL 8
#define VEACH(a) {a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7)}
#define VSQRT(a) (vd)_mm512_sqrt_pd((__m512d)(a))
#elif defined(__AVX__)
#define VL 4
#define VEACH(a) {a(0), a(1), a(2), a(3)}
#define VSQRT(a) (vd)_mm256_sqrt_pd((__m256d)(a))
#else
#define VL 2
#define VEACH(a) {a(0), a(1)}
#define VSQRT(a) (vd){sqrt((a)[0]), sqrt((a)[1])}
#endif
#define AINL static inline __attribute__((always_inline))
typedef double vd __attribute__((vector_size(8 * VL)));
typedef int64_t vi __attribute__((vector_size(8 * VL)));
#define VSEL(m, a, b) ((vd)(((vi)(m) & (vi)(a)) | (~(vi)(m) & (vi)(b))))
/* One ordinary function name_1, name_2, name_3 for each na, and the inline name(na, ...) that calls it: the code of large functions is not
   repeated in every kernel, which would take a minute to compile. */
#define PER_NA(name, PARAMS, ...)                                                                                        \
    static __attribute__((noinline)) void name##_1 PARAMS { name##_n(1, __VA_ARGS__); }                                  \
    static __attribute__((noinline)) void name##_2 PARAMS { name##_n(2, __VA_ARGS__); }                                  \
    static __attribute__((noinline)) void name##_3 PARAMS { name##_n(3, __VA_ARGS__); }
#define NA_CALL(na, name, ...) NA_CASES(na, name##_1(__VA_ARGS__), name##_2(__VA_ARGS__), name##_3(__VA_ARGS__))
#define NA_CASES(na, call1, call2, call3) do { if ((na) == 1) { call1; } else if ((na) == 2) { call2; } else { call3; } } while (0)

AINL vd vset(double a) { return a + (vd){0.0}; }
AINL vd vmin(vd a, vd b) { return VSEL(a < b, a, b); }
AINL vd vmax(vd a, vd b) { return VSEL(a > b, a, b); }
AINL vd vload(const double *a) { vd v; memcpy(&v, a, sizeof(v)); return v; }
AINL double vsum(vd a) { double t = 0.0; for (int k = 0; k < VL; k++) t += a[k]; return t; }
AINL int vany(vi m) { int64_t t = 0; for (int k = 0; k < VL; k++) t |= m[k]; return t != 0; }
AINL vd vsqrt(vd a) { return VSQRT(a); }

/* out[c] = w0 tab[i, c0 + c] + w1 tab[i + 1, c0 + c], c < nc, for a table with ncol columns (step 0: only the row i) */
AINL void v_rows(const double *tab, int ncol, int c0, int nc, int step, vi i, vd w0, vd w1, vd *out) {
    const double *r[VL];
    for (int k = 0; k < VL; k++) r[k] = tab + (size_t)i[k] * ncol + c0;
    for (int c = 0; c < nc; c++) {
#define ROW0(k) r[k][c]
#define ROW1(k) r[k][c + step]
        out[c] = (vd)VEACH(ROW0) * w0 + (vd)VEACH(ROW1) * w1;
    }
}

/* Linear interpolation at t = r - shift of a table (n, ncol) as interp_r4: constant for one step beyond the ends, then zero. */
static __attribute__((noinline)) void v_interp(const double *tab, int n, int ncol, const vd *r, double shift, vd *out) {
    const vd t = *r - shift;
    if (n <= 0) { for (int c = 0; c < ncol; c++) out[c] = vset(0.0); return; }
    vd ok = (vd)((vi)(t >= -1.0) & (vi)(t <= (double)n));
    vd x = vmin(vmax(t, vset(0.0)), vset((double)(n - 1)));
    vd fl = __builtin_convertvector(__builtin_convertvector(vmin(x, vset((double)(n > 1 ? n - 2 : 0))), vi), vd);
    vd f = x - fl;
    v_rows(tab, ncol, 0, ncol, n > 1 ? ncol : 0, __builtin_convertvector(fl, vi), 1.0 - f, f, out);
    for (int c = 0; c < ncol; c++) out[c] = (vd)((vi)out[c] & (vi)ok);
}

/* CMB modes: wavevector, modulus, cosine and sine of the angle, and the spectra that are needed */
typedef struct { vd x, y, r, c, s, Ct[4], Cg[4], Cp[2], Cl[4]; } VLeg;

AINL void v_leg(vd x, vd y, VLeg *l) {
    vd r = vsqrt(x * x + y * y);
    vi pos = (vi)(r > 0.0);
    vd inv = 1.0 / VSEL(pos, r, vset(1.0));
    l->x = x; l->y = y; l->r = r;
    l->c = VSEL(pos, x * inv, vset(1.0));
    l->s = y * inv;
}

AINL VLeg v_neg(const VLeg *l) { VLeg m = *l; m.x = -l->x; m.y = -l->y; m.c = -l->c; m.s = -l->s; return m; }

static void v_spec_t(const SpecDataReal *S, VLeg *l) { v_interp(S->Ct_teb, S->n_ct, 4, &l->r, S->shift, l->Ct); }

static void v_spec(const SpecDataReal *S, int field, VLeg *l) {       /* the spectra of v_f */
    if (field == FIELD_LENS || field == FIELD_CURL) {
        v_interp(S->Cg_teb, S->n_cg, 4, &l->r, S->shift, l->Cg);
        if (S->n_cp > 0) v_interp(S->Cp_teb, S->n_cp, 2, &l->r, S->shift, l->Cp);
    } else if (field != FIELD_SRC) {
        v_interp(S->Cl_teb, S->n_cl, 4, &l->r, S->shift, l->Cl);
    }
}

/* Weights G(l1, l2) of the estimator E, symmetrized in the legs: real part of the sums over its terms. */
AINL void v_G_n(int na, const EstDataReal *E, const SpecDataReal *S, const VLeg *l1, const VLeg *l2, vd *G) {
    const VLeg *l[2] = {l1, l2};
    const int M = E->max_abs_s, stride = 2 * na, nw = E->nlegs * stride;
    vd W[2][nw], pr[2][2 * M + 1], pi[2][2 * M + 1];
    unsigned int bm[2] = {0u, 0u};
    for (int k = 0; k < na * na; k++) G[k] = vset(0.0);
    for (int d = 0; d < 2; d++) {
        for (int k = 0; k < nw; k++) W[d][k] = vset(0.0);
        vd t = l[d]->r - S->shift, hw = vset(0.5 * S->edge);
        for (int b = 0; b < E->n_bands; b++) {                    /* the band edges are smoothed over S->edge (calc_band) */
            double b0 = E->band_i0[b], b1 = E->band_i1[b];
            int e0 = E->band_off[b], ne = E->band_off[b + 1] - e0;
            vd cov = (vmin(t + hw, vset(b1 + 0.5)) - vmax(t - hw, vset(b0 - 0.5))) * S->inv_edge;
            if (!vany((vi)(cov > 0.0))) continue;
            cov = vmin(vmax(cov, vset(0.0)), vset(1.0));
            bm[d] |= (E->n_bands <= 32) ? (1u << b) : 1u;
            vd x = vmin(vmax(t, vset(b0)), vset(b1));
            vd fl = __builtin_convertvector(__builtin_convertvector(vmin(x, vset(b1 > b0 ? b1 - 1.0 : b0)), vi), vd);
            vd f = x - fl, w[ne];
            v_rows(E->leg_w, E->n_ent, e0, ne, b1 > b0 ? E->n_ent : 0, __builtin_convertvector(fl, vi), (1.0 - f) * cov, f * cov, w);
            for (int e = 0; e < ne; e++) W[d][E->ent_slot[e0 + e]] = w[e];
        }
        if (!bm[d]) return;
        pr[d][M] = vset(1.0); pi[d][M] = vset(0.0);
        for (int k = 1; k <= M; k++) {
            vd a = pr[d][M + k - 1], b = pi[d][M + k - 1];
            pr[d][M + k] = pr[d][M - k] = a * l[d]->c - b * l[d]->s;
            pi[d][M + k] = a * l[d]->s + b * l[d]->c;
            pi[d][M - k] = -pi[d][M + k];
        }
    }
    for (int g = 0; g < E->ngroups; g++) {
        int uA = E->grp_A[g], sA = E->leg_s[uA], im = !(sA == 0 && !E->leg_has_im[uA]);
        for (int d = 0; d < 2; d++) {                             /* leg A at l1 and B at l2, and the reverse */
            const int o = 1 - d;
            vd zr[3] = {{0.0}}, zi[3] = {{0.0}};
            int hit = 0;
            if (!(bm[d] & E->leg_bmask[uA])) continue;
            for (int t = E->grp_off[g]; t < E->grp_off[g + 1]; t++) {
                int uB = E->term_B[t], sB = M + E->leg_s[uB];
                if (!(bm[o] & E->leg_bmask[uB])) continue;
                hit = 1;
                double hr = E->term_hr[t], hi = E->term_hi[t];
                vd ar = hr * pr[o][sB] - hi * pi[o][sB], ai = hr * pi[o][sB] + hi * pr[o][sB];
                const vd *w = W[o] + uB * stride;
                for (int i = 0; i < na; i++) {
                    zr[i] += ar * w[i];
                    if (im) zi[i] += ai * w[i];
                }
                if (E->leg_has_im[uB])
                    for (int i = 0; i < na; i++) {
                        zr[i] -= ai * w[na + i];
                        if (im) zi[i] += ar * w[na + i];
                    }
            }
            if (!hit) continue;
            const vd *w = W[d] + uA * stride, *er = &pr[d][M + sA], *ei = &pi[d][M + sA];
            for (int i = 0; i < na; i++) {
                vd ar = im ? *er * w[i] - *ei * w[na + i] : w[i], ai = im ? *er * w[na + i] + *ei * w[i] : w[i];
                for (int j = 0; j < na; j++) {
                    int k = d ? j * na + i : i * na + j;
                    G[k] += ar * zr[j];
                    if (im) G[k] -= ai * zi[j];
                }
            }
        }
    }
}

PER_NA(v_G, (const EstDataReal *E, const SpecDataReal *S, const VLeg *l1, const VLeg *l2, vd *G), E, S, l1, l2, G)
#define v_G(na, ...) NA_CALL(na, v_G, __VA_ARGS__)

/* First-order response f(v1, v2) to field. */
AINL void v_f_n(int na, const SpecDataReal *S, const VLeg *v1, const VLeg *v2, int field, vd *F) {
    if (field == FIELD_SRC) {
        for (int k = 0; k < na * na; k++) F[k] = vset(0.0);
        if (na != 2) F[0] = vset(1.0);
        return;
    }
    vd dc = v1->c * v2->c + v1->s * v2->s, ds = v1->s * v2->c - v1->c * v2->s;
    vd c = dc * dc - ds * ds, s = 2.0 * ds * dc;
    const int lens = field == FIELD_LENS || field == FIELD_CURL;
    vd d1, d2, Qx = vset(0.0), Qy = vset(0.0);
    const vd *C1 = v1->Cl, *C2 = v2->Cl;
    if (lens) {
        Qx = v1->x + v2->x; Qy = v1->y + v2->y;
        if (field == FIELD_CURL) { vd t = Qx; Qx = -Qy; Qy = t; }
        d1 = Qx * v1->x + Qy * v1->y;
        d2 = Qx * v2->x + Qy * v2->y;
        C1 = v1->Cg; C2 = v2->Cg;
    } else {
        d1 = d2 = vset(field == FIELD_TAU ? -1.0 : 1.0);
    }
    if (field == FIELD_ROT) {
        if (na == 1) { F[0] = vset(0.0); return; }
        vd f[4] = {-2.0 * s * (C1[1] - C2[1]), 2.0 * c * (C1[1] - C2[2]), 2.0 * c * (C2[1] - C1[2]), 2.0 * s * (C2[2] - C1[2])};
        for (int k = 0; k < 4; k++) F[na == 2 ? k : 4 + k + k / 2] = f[k];
        if (na == 3) {
            F[0] = vset(0.0);
            F[1] = -2.0 * s * C1[3]; F[2] = 2.0 * c * C1[3];
            F[3] = 2.0 * s * C2[3]; F[6] = 2.0 * c * C2[3];
        }
        return;
    }
    if (na != 2) F[0] = d1 * C1[0] + d2 * C2[0];
    if (na == 1) return;
    vd ee1 = d1 * C1[1], bb1 = d1 * C1[2], ee2 = d2 * C2[1], bb2 = d2 * C2[2];
    vd f[4] = {c * (ee1 + ee2), s * (ee1 + bb2), -s * (bb1 + ee2), c * (bb1 + bb2)};
    vd dp1 = vset(0.0), dp2 = vset(0.0);
    const int perp = lens && S->n_cp > 0;
    if (perp) {
        dp1 = Qy * v1->x - Qx * v1->y;
        dp2 = Qy * v2->x - Qx * v2->y;
        vd eb1 = dp1 * v1->Cp[1], eb2 = dp2 * v2->Cp[1];
        f[0] += s * (eb2 - eb1); f[1] += c * (eb1 + eb2); f[2] += c * (eb1 + eb2); f[3] += s * (eb1 - eb2);
    }
    for (int k = 0; k < 4; k++) F[na == 2 ? k : 4 + k + k / 2] = f[k];
    if (na == 3) {
        vd te1 = d1 * C1[3], te2 = d2 * C2[3];
        F[1] = c * te1 + te2; F[2] = s * te1; F[3] = te1 + c * te2; F[6] = -s * te2;
        if (perp) {
            vd tb1 = dp1 * v1->Cp[0], tb2 = dp2 * v2->Cp[0];
            F[1] -= s * tb1; F[2] += c * tb1 + tb2; F[3] += s * tb2; F[6] += tb1 + c * tb2;
        }
    }
}

PER_NA(v_f, (const SpecDataReal *S, const VLeg *v1, const VLeg *v2, int field, vd *F), S, v1, v2, field, F)
#define v_f(na, ...) NA_CALL(na, v_f, __VA_ARGS__)

/* Rotate G -> Ge = R(-a1) G R(a3), with a1 the angle of leg 1 and a3 that of leg 2 (up to sign), and pack the coefficients of the
   symmetric contractions, h = [Ge00, Ge11 + Ge22, Ge11 - Ge22, Ge12 + Ge21, Ge01 + Ge10, Ge02 + Ge20]. */
AINL void v_rot(int na, const vd *G, const VLeg *l1, const VLeg *l3, vd *h) {
    for (int k = 0; k < 6; k++) h[k] = vset(0.0);
    if (na != 2) h[0] = G[0];
    if (na == 1) return;
    vd c1 = l1->c * l1->c - l1->s * l1->s, s1 = 2.0 * l1->c * l1->s;
    vd c3 = l3->c * l3->c - l3->s * l3->s, s3 = 2.0 * l3->c * l3->s;
    const int o = na == 3 ? 4 : 0;
    vd t11 = c1 * G[o] - s1 * G[o + na], t12 = c1 * G[o + 1] - s1 * G[o + na + 1];
    vd t21 = s1 * G[o] + c1 * G[o + na], t22 = s1 * G[o + 1] + c1 * G[o + na + 1];
    vd e11 = t11 * c3 - t12 * s3, e12 = t11 * s3 + t12 * c3, e21 = t21 * c3 - t22 * s3, e22 = t21 * s3 + t22 * c3;
    h[1] = e11 + e22; h[2] = e11 - e22; h[3] = e12 + e21;
    if (na == 3) {
        h[4] = G[1] * c3 - G[2] * s3 + c1 * G[3] - s1 * G[6];
        h[5] = G[1] * s3 + G[2] * c3 + s1 * G[3] + c1 * G[6];
    }
}

/* Contraction of h with the term of f2 with the unlensed CMB mode p: v1_a v2_b H_ab(p), rotated by the angle of p. */
AINL void v_f2_n(int na, const SpecDataReal *S, const vd *h, const VLeg *p, const vd *v, vd *res) {
    const vd v1x = v[0], v1y = v[1], v2x = v[2], v2y = v[3];
    vd c2 = p->c * p->c - p->s * p->s, s2 = 2.0 * p->c * p->s, c4 = c2 * c2 - s2 * s2, s4 = 2.0 * c2 * s2;
    vd d1 = p->x * v1x + p->y * v1y, d2 = p->x * v2x + p->y * v2y, a00 = d1 * d2, H[10], out = vset(0.0);
    vd D = h[2] * c4 + h[3] * s4, X = h[4] * c2 + h[5] * s2;
    if (S->n_ht <= 0) {
        v_interp(S->Cg_sd, S->n_cg, 4, &p->r, S->shift, H);
        if (na != 2) out += h[0] * H[0];
        if (na != 1) out += h[1] * H[1] + D * H[2];
        if (na == 3) out += X * H[3];
        *res = a00 * out;
        return;
    }
    v_interp(S->Ht_teb, S->n_ht, 10, &p->r, S->shift, H);
    vd x1 = p->x * v1y - p->y * v1x, x2 = p->x * v2y - p->y * v2x, a01 = d1 * x2 + x1 * d2, a11 = x1 * x2;
    if (na != 2) out += h[0] * (a00 * H[0] + a11 * H[4]);
    if (na != 1) out += h[1] * (a00 * H[1] + a11 * H[5]) + D * (a00 * H[2] + a11 * H[6]) + (h[3] * c4 - h[2] * s4) * (a01 * H[9]);
    if (na == 3) out += X * (a00 * H[3] + a11 * H[7]) + (h[5] * c2 - h[4] * s2) * (a01 * H[8]);
    *res = out;
}

PER_NA(v_f2, (const SpecDataReal *S, const vd *h, const VLeg *p, const vd *v, vd *res), S, h, p, v, res)

AINL vd v_f2(int na, const SpecDataReal *S, const vd *h, const VLeg *p, vd v1x, vd v1y, vd v2x, vd v2y) {
    const vd v[4] = {v1x, v1y, v2x, v2y};
    vd res;
    NA_CALL(na, v_f2, S, h, p, v, &res);
    return res;
}

AINL void v_mul(int na, const vd *A, const vd *B, vd *C) {           /* C = A B */
    for (int i = 0; i < na; i++)
        for (int j = 0; j < na; j++) {
            vd t = A[i * na] * B[j];
            for (int k = 1; k < na; k++) t += A[i * na + k] * B[k * na + j];
            C[i * na + j] = t;
        }
}

AINL void v_mul_spec(int na, const vd *A, const vd *C, vd *B) {      /* B = A times the matrix of the spectra C = (TT, EE, BB, TE) */
    for (int i = 0; i < na; i++) {
        const vd *a = A + i * na;
        vd *b = B + i * na;
        if (na == 1) { b[0] = a[0] * C[0]; continue; }
        if (na == 2) { b[0] = a[0] * C[1]; b[1] = a[1] * C[2]; continue; }
        vd t = a[0] * C[0] + a[1] * C[3];
        b[1] = a[0] * C[3] + a[1] * C[1];
        b[2] = a[2] * C[2];
        b[0] = t;
    }
}

AINL void v_transpose(int na, const vd *A, vd *B) {
    for (int i = 0; i < na; i++) for (int j = 0; j < na; j++) B[j * na + i] = A[i * na + j];
}

AINL vd v_dot(int na, const vd *A, const vd *B) {
    vd t = A[0] * B[0];
    for (int k = 1; k < na * na; k++) t += A[k] * B[k];
    return t;
}

static inline int in_band(const EstDataReal *E, double x, double y) {
    double r2 = x * x + y * y;
    return r2 >= E->rmin2 && r2 <= E->rmax2;
}

/* Up to VL points with nv numbers each; vb_add returns 1 when the batch is full, and vb_pad fills the unused lanes with
   the first point and zero for the last number (the weight, where there is one). */
#define VB_MAX 6
typedef struct { int n; long id[VL]; double v[VB_MAX][VL]; } VBatch;

static inline int vb_add(VBatch *b, long id, int nv, const double *v) {
    for (int j = 0; j < nv; j++) b->v[j][b->n] = v[j];
    b->id[b->n] = id;
    return ++b->n == VL;
}

static inline void vb_pad(VBatch *b, int nv) {
    for (int k = b->n; k < VL; k++) for (int j = 0; j < nv; j++) b->v[j][k] = (j == nv - 1) ? 0.0 : b->v[j][0];
}

/* Loop over the points a = 0 ... nl - 1 of the grid lv in batches, on all threads: IN is the condition for a point (x, y) to be used, and
   CALL adds a batch b (x, y and the weights w) to the thread's sum. */
#define NBLOCK 512
#define OMP(x) _Pragma(#x)
#define GRID_SUM(nl, lv, w, IN, CALL, sum)                                                                      \
    OMP(omp parallel for schedule(dynamic, 1) num_threads(nthreads) if((nl) > NBLOCK) reduction(+:sum))         \
    for (int ib = 0; ib < (nl); ib += NBLOCK) {                                                                 \
        VBatch b = {.n = 0};                                                                                    \
        int end = (ib + NBLOCK < (nl)) ? ib + NBLOCK : (nl);                                                    \
        for (int a = ib; a < end; a++) {                                                                        \
            double x = (lv)[2 * a], y = (lv)[2 * a + 1];                                                        \
            if (IN) vb_add(&b, a, 3, (double[]){x, y, (w)[a]});                                                 \
            if (b.n == VL || (a == end - 1 && b.n)) {                                                           \
                vb_pad(&b, 3);                                                                                  \
                CALL;                                                                                           \
                b.n = 0;                                                                                        \
            }                                                                                                   \
        }                                                                                                       \
    }

AINL int grid_batch(int na, const VBatch *b, double Lx, double Ly, const SpecDataReal *S, const EstDataReal *E, double *Gout, int *nz) {
    VLeg l, m;
    vd G[9], w = vload(b->v[2]);
    v_leg(vload(b->v[0]), vload(b->v[1]), &l);
    v_leg(Lx - l.x, Ly - l.y, &m);
    v_G(na, E, S, &l, &m, G);
    for (int j = 0; j < na * na; j++) {
        G[j] *= w;
        for (int k = 0; k < b->n; k++) {
            Gout[(size_t)b->id[k] * na * na + j] = G[j][k];
            nz[b->id[k]] |= G[j][k] != 0.0;
        }
    }
    return b->n;
}

int eval_G_grid_real_c(int nl, const double *lv, const double *w, double Lx, double Ly,
                       double shift, double edge, const EstDataReal *E, double *G_out, int *nz_mask, int nthreads) {
    const SpecDataReal S_ = {.na = E->na, .shift = shift, .edge = edge, .inv_edge = 1.0 / edge}, *S = &S_;
    int na = E->na, count = 0;
    memset(G_out, 0, (size_t)nl * na * na * sizeof(double));
    memset(nz_mask, 0, (size_t)nl * sizeof(int));
    GRID_SUM(nl, lv, w, in_band(E, x, y) && in_band(E, Lx - x, Ly - y),
             NA_CASES(na, count += grid_batch(1, &b, Lx, Ly, S, E, G_out, nz_mask),
                      count += grid_batch(2, &b, Lx, Ly, S, E, G_out, nz_mask),
                      count += grid_batch(3, &b, Lx, Ly, S, E, G_out, nz_mask)), count)
    (void)count;
    return 0;
}

AINL double response_batch(int na, const VBatch *b, double Lx, double Ly, int field, const EstDataReal *E, const SpecDataReal *S) {
    VLeg l, m;
    vd G[9], F[9];
    v_leg(vload(b->v[0]), vload(b->v[1]), &l);
    v_leg(Lx - l.x, Ly - l.y, &m);
    v_spec(S, field, &l); v_spec(S, field, &m);
    v_G(na, E, S, &l, &m, G);
    v_f(na, S, &l, &m, field, F);
    return vsum(v_dot(na, G, F) * vload(b->v[2]));
}

int response_real_c(int nl, const double *lv, const double *w, double Lx, double Ly, int field,
                    const EstDataReal *E, const SpecDataReal *S, double *out_re, int nthreads) {
    double sr = 0.0;
    GRID_SUM(nl, lv, w, in_band(E, x, y) && in_band(E, Lx - x, Ly - y),
             NA_CASES(S->na, sr += response_batch(1, &b, Lx, Ly, field, E, S), sr += response_batch(2, &b, Lx, Ly, field, E, S),
                      sr += response_batch(3, &b, Lx, Ly, field, E, S)), sr)
    *out_re = sr;
    return 0;
}

/* 4 Tr[Gx^T Ct Gy f^T]: legs l, L1 - l of x and -l, L2 + l of y */
AINL double su_batch(int na, const VBatch *b, const double *L, int field, const EstDataReal *Ex, const EstDataReal *Ey,
                     const SpecDataReal *S) {
    VLeg l, m, n;
    vd G[9], A[9], B[9], F[9];
    v_leg(vload(b->v[0]), vload(b->v[1]), &l);
    v_leg(L[0] - l.x, L[1] - l.y, &m);
    v_leg(L[2] + l.x, L[3] + l.y, &n);
    VLeg ml = v_neg(&l);
    v_spec_t(S, &l); v_spec(S, field, &m); v_spec(S, field, &n);
    v_G(na, Ex, S, &l, &m, G);
    v_transpose(na, G, A);
    v_mul_spec(na, A, l.Ct, B);
    v_G(na, Ey, S, &ml, &n, G);
    v_mul(na, B, G, A);
    v_f(na, S, &m, &n, field, F);
    return 4.0 * vsum(v_dot(na, A, F) * vload(b->v[2]));
}

int su_real_c(int nl, const double *lv, const double *w, double L1x, double L1y, double L2x, double L2y,
              int field, const EstDataReal *Ex, const EstDataReal *Ey, const SpecDataReal *S, double *out_re, int nthreads) {
    double sr = 0.0;
    const double L[4] = {L1x, L1y, L2x, L2y};
    GRID_SUM(nl, lv, w, in_band(Ex, x, y) && in_band(Ey, x, y) && in_band(Ex, L1x - x, L1y - y) && in_band(Ey, L2x + x, L2y + y),
             NA_CASES(S->na, sr += su_batch(1, &b, L, field, Ex, Ey, S), sr += su_batch(2, &b, L, field, Ex, Ey, S),
                      sr += su_batch(3, &b, L, field, Ex, Ey, S)), sr)
    *out_re = sr;
    return 0;
}

/* 8 Tr[Gx^T Ct Gy Ct Gz Ct]: legs l, L1 - l of x; -l, L2 + l of y; -L2 - l, l - L1 of z */
AINL double t0u_batch(int na, const VBatch *b, const double *L, const EstDataReal *Ex, const EstDataReal *Ey, const EstDataReal *Ez,
                      const SpecDataReal *S) {
    VLeg l, m, n;
    vd G[9], A[9], B[9];
    v_leg(vload(b->v[0]), vload(b->v[1]), &l);
    v_leg(L[0] - l.x, L[1] - l.y, &m);
    v_leg(L[2] + l.x, L[3] + l.y, &n);
    v_spec_t(S, &l); v_spec_t(S, &m); v_spec_t(S, &n);
    VLeg ml = v_neg(&l), mm = v_neg(&m), mn = v_neg(&n);
    v_G(na, Ex, S, &l, &m, G);
    v_transpose(na, G, A);
    v_mul_spec(na, A, l.Ct, B);
    v_G(na, Ey, S, &ml, &n, G);
    v_mul(na, B, G, A);
    v_mul_spec(na, A, n.Ct, B);
    v_G(na, Ez, S, &mn, &mm, G);
    v_mul(na, B, G, A);
    v_mul_spec(na, A, m.Ct, B);
    vd t = B[0];
    for (int k = 1; k < na; k++) t += B[k * (na + 1)];
    return 8.0 * vsum(t * vload(b->v[2]));
}

int t0u_real_c(int nl, const double *lv, const double *w, double L1x, double L1y, double L2x, double L2y,
               const EstDataReal *Ex, const EstDataReal *Ey, const EstDataReal *Ez, const SpecDataReal *S,
               double *out_re, int nthreads) {
    double sr = 0.0;
    const double L[4] = {L1x, L1y, L2x, L2y};
    GRID_SUM(nl, lv, w, in_band(Ex, x, y) && in_band(Ey, x, y) && in_band(Ex, L1x - x, L1y - y) && in_band(Ez, L1x - x, L1y - y)
                        && in_band(Ey, L2x + x, L2y + y) && in_band(Ez, L2x + x, L2y + y),
             NA_CASES(S->na, sr += t0u_batch(1, &b, L, Ex, Ey, Ez, S), sr += t0u_batch(2, &b, L, Ex, Ey, Ez, S),
                      sr += t0u_batch(3, &b, L, Ex, Ey, Ez, S)), sr)
    *out_re = sr;
    return 0;
}

/* The points of r2u_real_c: rotated weights h (as v_rot) and wavevectors in arrays buf[0 ... 7][a], and the terms of f2 with the CMB
   modes l and l - L1, which are v1_a v2_b M_ab for all lens modes: sums of the tensor (Mxx, Mxy, Myy) */
AINL void r2u_batch(int na, long a, int n, const double *lv, const double *Gw, double L1x, double L1y, const SpecDataReal *S,
                    double *const *buf, double *M) {
    double x[VL] = {0}, y[VL] = {0}, g[9][VL] = {{0}};
    for (int k = 0; k < n; k++) {
        x[k] = lv[2 * (a + k)]; y[k] = lv[2 * (a + k) + 1];
        for (int j = 0; j < na * na; j++) g[j][k] = Gw[(size_t)(a + k) * na * na + j];
    }
    VLeg l, m;
    vd G[9], h[6];
    v_leg(vload(x), vload(y), &l);
    v_leg(l.x - L1x, l.y - L1y, &m);
    for (int j = 0; j < na * na; j++) G[j] = vload(g[j]);
    v_rot(na, G, &l, &m, h);
    for (int k = 0; k < n; k++) {
        buf[0][a + k] = x[k]; buf[1][a + k] = y[k];
        for (int j = 0; j < 6; j++) buf[2 + j][a + k] = h[j][k];
    }
    vd one = vset(1.0), nul = vset(0.0);
    for (int i = 0; i < 2; i++) {
        const VLeg *p = i ? &m : &l;
        vd xx = v_f2(na, S, h, p, one, nul, one, nul), yy = v_f2(na, S, h, p, nul, one, nul, one);
        M[0] += vsum(xx);
        M[2] += vsum(yy);
        M[1] += vsum(0.5 * (v_f2(na, S, h, p, one, one, one, one) - xx - yy));
    }
}

int r2u_real_c(int nl, const double *lv, const double *Gw, double L1x, double L1y,
               int nq, const double *q1v, const double *q3v, int k1, int k2,
               const SpecDataReal *S, double *out, int nthreads) {
    if (nl <= 0 || nq <= 0) return 0;
    const int na = S->na, exact = S->n_ht > 0, nb = (nl + NBLOCK - 1) / NBLOCK;
    double M0 = 0.0, M1 = 0.0, M2 = 0.0;
    double *mem = (double *)malloc((size_t)nl * 8 * sizeof(double)), *buf[8];
    if (!mem) return 1;
    for (int j = 0; j < 8; j++) buf[j] = mem + (size_t)j * nl;

    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nl > NBLOCK) reduction(+:M0,M1,M2)
    for (int a = 0; a < nl; a += VL) {
        double M[3] = {0.0, 0.0, 0.0};
        int n = (a + VL <= nl) ? VL : nl - a;
        NA_CASES(na, r2u_batch(1, a, n, lv, Gw, L1x, L1y, S, buf, M), r2u_batch(2, a, n, lv, Gw, L1x, L1y, S, buf, M),
                 r2u_batch(3, a, n, lv, Gw, L1x, L1y, S, buf, M));
        M0 += M[0]; M1 += M[1]; M2 += M[2];
    }
    for (int q = 0; q < nq; q++) out[q] = 0.0;
    #pragma omp parallel for collapse(2) schedule(static) num_threads(nthreads) reduction(+:out[:nq])
    for (int q = 0; q < nq; q++) {
        for (int ib = 0; ib < nb; ib++) {
            const double *q1 = q1v + 2 * q, *q3 = q3v + 2 * q;
            double v1x = (k1 == FIELD_LENS) ? q1[0] : -q1[1], v1y = (k1 == FIELD_LENS) ? q1[1] : q1[0];
            double v2x = (k2 == FIELD_LENS) ? q3[0] : -q3[1], v2y = (k2 == FIELD_LENS) ? q3[1] : q3[0];
            int a = ib * NBLOCK, n = (a + NBLOCK <= nl) ? NBLOCK : nl - a;
            double tot = (ib == 0) ? v1x * v2x * M0 + (v1x * v2y + v1y * v2x) * M1 + v1y * v2y * M2 : 0.0;
            for (int i = 0; i < 2; i++) {
                const double *u = i ? q3 : q1;
                tot += exact ? r2u_sum_p_exact_simd(n, na, buf[0] + a, buf[1] + a, buf[2] + a, buf[3] + a, buf[4] + a, buf[5] + a,
                                                    buf[6] + a, buf[7] + a,
                                                    u[0], u[1], v1x, v1y, v2x, v2y, S->shift, S->n_ht, S->Ht_teb_soa)
                             : r2u_sum_p_grad_simd(n, na, buf[0] + a, buf[1] + a, buf[2] + a, buf[3] + a, buf[4] + a, buf[5] + a,
                                                    buf[6] + a, buf[7] + a,
                                                   u[0], u[1], v1x, v1y, v2x, v2y, S->shift, S->n_cg, S->Cg_sd_soa);
            }
            out[q] += tot;
        }
    }
    free(mem);
    return 0;
}

/* pair_loops: the legs l, L1 - l of x are fixed, the batch has the legs l' = q - L1 + l and L2 - l' of y */
typedef struct { VLeg l, m; vd Gt[9], Mx[6], My[6]; double L2[2], L3[2]; int kind0, kind1; } PairFix;

AINL void pair_batch(int na, const VBatch *b, const PairFix *P, const EstDataReal *Ey, const SpecDataReal *S, vd *K, vd *St) {
    VLeg n, k, p;
    vd G[9], F[9], A[9], H[9], h[6], qx = vload(b->v[0]), qy = vload(b->v[1]);
    v_leg(qx - P->m.x, qy - P->m.y, &n);
    v_leg(P->L2[0] - n.x, P->L2[1] - n.y, &k);
    v_G(na, Ey, S, &n, &k, G);
    v_spec(S, P->kind0, &n); v_spec(S, P->kind1, &k);
    v_f(na, S, &P->m, &n, P->kind0, F);
    v_mul(na, P->Gt, F, A);                                  /* H^T = Gx f Gy, from the leg l to L2 - l' */
    v_mul(na, A, G, H);
    v_transpose(na, H, A);
    v_f(na, S, &k, &P->l, P->kind1, F);
    *K = v_dot(na, A, F);
    if (P->kind0 != FIELD_LENS) {
        v_spec(S, FIELD_LENS, &n);
        v_f(na, S, &P->m, &n, FIELD_LENS, F);
        v_mul(na, P->Gt, F, A);
        v_mul(na, A, G, H);
        v_transpose(na, H, A);
    }
    v_rot(na, A, &k, &P->l, h);
    vd sx = vset(0.0), sy = vset(0.0), L3x = vset(P->L3[0]), L3y = vset(P->L3[1]);
    for (int j = (na == 2); j < (na == 1 ? 1 : na == 2 ? 4 : 6); j++) { sx += h[j] * P->Mx[j]; sy += h[j] * P->My[j]; }
    v_leg(qx + P->l.x, qy + P->l.y, &p);
    *St = qx * sx + qy * sy + v_f2(na, S, h, &k, qx, qy, L3x, L3y) - v_f2(na, S, h, &p, qx, qy, L3x, L3y);
}

int pair_loops_real_c(int nl, const double *lv, const double *Gw, double L1x, double L1y,
                      double L2x, double L2y, int nq, const double *qv,
                      int kind0, int kind1, const EstDataReal *Ey, const SpecDataReal *S,
                      double *K_out, double *S_out, int nthreads) {
    int status = 0;
    const int na = S->na;
    double L3x = -L1x - L2x, L3y = -L1y - L2y;
    for (int k = 0; k < nq; k++) { K_out[k] = 0.0; S_out[k] = 0.0; }

    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        double *Kt = (double *)calloc((size_t)nq + 1, sizeof(double));
        double *St = (double *)calloc((size_t)nq + 1, sizeof(double));
        if (!Kt || !St) status = 1;

        #pragma omp for schedule(dynamic, 16)
        for (int a = 0; a < nl; a++) {
            if (status) continue;
            double lx = lv[2 * a], ly = lv[2 * a + 1], mx = L1x - lx, my = L1y - ly;
            double Mx[6] = {0.0}, My[6] = {0.0};
            PairFix P = {.L2 = {L2x, L2y}, .L3 = {L3x, L3y}, .kind0 = kind0, .kind1 = kind1};
            v_leg(vset(lx), vset(ly), &P.l);
            v_leg(vset(mx), vset(my), &P.m);
            v_spec(S, kind1, &P.l); v_spec(S, kind0, &P.m);
            if (kind0 != FIELD_LENS) v_spec(S, FIELD_LENS, &P.m);
            for (int k = 0; k < na * na; k++) P.Gt[k] = vset(Gw[(size_t)a * na * na + k]);
            /* the terms of f2 with the CMB modes -L3 - l and -l, linear in q */
            accum_fixed_qlinear(S, -L3x - lx, -L3y - ly, L3x, L3y, -1.0, Mx, My);
            accum_fixed_qlinear(S, -lx, -ly, L3x, L3y, 1.0, Mx, My);
            for (int k = 0; k < 6; k++) { P.Mx[k] = vset(Mx[k]); P.My[k] = vset(My[k]); }

            VBatch b = {.n = 0};
            for (int q = 0; q < nq; q++) {
                double qx = qv[2 * q], qy = qv[2 * q + 1];
                if (in_band(Ey, qx - mx, qy - my) && in_band(Ey, L2x - qx + mx, L2y - qy + my)) vb_add(&b, q, 2, (double[]){qx, qy});
                if (b.n == VL || (q == nq - 1 && b.n)) {
                    vd K, T;
                    vb_pad(&b, 2);
                    NA_CASES(na, pair_batch(1, &b, &P, Ey, S, &K, &T), pair_batch(2, &b, &P, Ey, S, &K, &T),
                             pair_batch(3, &b, &P, Ey, S, &K, &T));
                    for (int k = 0; k < b.n; k++) { Kt[b.id[k]] += K[k]; St[b.id[k]] += T[k]; }
                    b.n = 0;
                }
            }
        }
        if (!status) {
            #pragma omp critical
            for (int k = 0; k < nq; k++) { K_out[k] += Kt[k]; S_out[k] += St[k]; }
        }
        free(Kt);
        free(St);
    }
    return status;
}

/* ring110: the legs l, L1 - l of estimator 1 are fixed, the batch has l' = q - l, L2 - l' of 2 and l' - L2, -L1 - l' of 3 */
typedef struct { VLeg l, m; vd Gt[9]; double L1[2], L2[2]; } RingFix;

AINL double ring110_batch(int na, const VBatch *b, const RingFix *P, const EstDataReal *E2, const EstDataReal *E3, const SpecDataReal *S) {
    VLeg n, k, p;
    vd G[9], F[9], A[9], B[9];
    v_leg(vload(b->v[0]) - P->l.x, vload(b->v[1]) - P->l.y, &n);
    v_leg(P->L2[0] - n.x, P->L2[1] - n.y, &k);
    v_leg(-P->L1[0] - n.x, -P->L1[1] - n.y, &p);
    VLeg mk = v_neg(&k);
    v_spec_t(S, &k); v_spec(S, FIELD_LENS, &n); v_spec(S, FIELD_LENS, &p);
    v_f(na, S, &P->l, &n, FIELD_LENS, F);
    v_mul(na, P->Gt, F, A);
    v_G(na, E2, S, &n, &k, G);
    v_mul(na, A, G, B);
    v_mul_spec(na, B, k.Ct, A);
    v_G(na, E3, S, &mk, &p, G);
    v_mul(na, A, G, B);
    v_f(na, S, &P->m, &p, FIELD_LENS, F);
    return vsum(v_dot(na, B, F) * vload(b->v[2]));
}

int ring110_real_c(int nl, const double *lv, const double *G1w, double L1x, double L1y, double L2x, double L2y,
                   int nq, const double *qv, const double *wq_cl, const EstDataReal *E2, const EstDataReal *E3, const SpecDataReal *S,
                   double *out_re, int nthreads) {
    const int na = S->na;
    double sr = 0.0;

    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads) reduction(+:sr)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        RingFix P = {.L1 = {L1x, L1y}, .L2 = {L2x, L2y}};
        v_leg(vset(lx), vset(ly), &P.l);
        v_leg(vset(L1x - lx), vset(L1y - ly), &P.m);
        v_spec(S, FIELD_LENS, &P.l); v_spec(S, FIELD_LENS, &P.m);
        for (int i = 0; i < na; i++) for (int j = 0; j < na; j++) P.Gt[j * na + i] = vset(G1w[((size_t)a * na + i) * na + j]);

        VBatch b = {.n = 0};
        for (int q = 0; q < nq; q++) {
            double qx = qv[2 * q], qy = qv[2 * q + 1], x = qx - lx, y = qy - ly;
            if (in_band(E3, -L1x - x, -L1y - y) && in_band(E3, L2x - x, L2y - y) && in_band(E2, L2x - x, L2y - y) && in_band(E2, x, y))
                vb_add(&b, q, 3, (double[]){qx, qy, wq_cl[q]});
            if (b.n == VL || (q == nq - 1 && b.n)) {
                vb_pad(&b, 3);
                NA_CASES(na, sr += ring110_batch(1, &b, &P, E2, E3, S), sr += ring110_batch(2, &b, &P, E2, E3, S),
                         sr += ring110_batch(3, &b, &P, E2, E3, S));
                b.n = 0;
            }
        }
    }
    *out_re = 8.0 * sr;
    return 0;
}

/* ---- rings of three lens-induced covariances --------------------------------------------------------------------------
   Values at n points (l, q, p) of the sum over the cyclic orders (1, 2, 3) of the estimators of Tr[G_1 f G_2 f G_3 f2], with the
   second-order link between the estimators 3 and 1 (g), and of Tr[G_1 f G_2 f G_3 f] with three first-order links (b, if not NULL).
   Legs: x0, x1 = V1 - x0 of estimator 1; x2, x3 = V2 - x2; x4, x5 = V3 - x4; the lens modes are q = x1 + x2 and p = x3 + x4, and the
   third link has the lens mode(s) x5 + x0 = -q - p.  V: the wavevectors of the three estimators, summing to zero.
   The integrand is large where any of the legs is small.  Each of them in turn is therefore the sampled mode l (channel ch), with
   the weights |x_ch|^-2 / sum_m |x_m|^-2, which sum to one. */
static inline double ring_legs(const double *l, const double *q, const double *p, const double *const *v, int ch, const double *rmin2,
                               const double *rmax2, double x[6][2]) {
    for (int d = 0; d < 2; d++) {
        double t[2] = {q[d], p[d]};
        x[ch][d] = l[d];
        x[ch ^ 1][d] = v[ch / 2][d] - l[d];
        for (int j = ch / 2; j < 2; j++) { x[2 * j + 2][d] = t[j] - x[2 * j + 1][d]; x[2 * j + 3][d] = v[j + 1][d] - x[2 * j + 2][d]; }
        for (int j = ch / 2; j > 0; j--) { x[2 * j - 1][d] = t[j - 1] - x[2 * j][d]; x[2 * j - 2][d] = v[j - 1][d] - x[2 * j - 1][d]; }
    }
    double tot = 0.0, r2ch = x[ch][0] * x[ch][0] + x[ch][1] * x[ch][1];
    for (int m = 0; m < 6; m++) {
        double r2 = x[m][0] * x[m][0] + x[m][1] * x[m][1];
        if (r2 < rmin2[m / 2] || r2 > rmax2[m / 2] || r2 == 0.0) return 0.0;
        tot += r2ch / r2;
    }
    return 1.0 / tot;
}

/* x: the six legs of each point (12 numbers), the lens modes and the weights */
typedef struct { int n; long id[VL]; double x[6][2][VL], q[2][VL], p[2][VL], w[VL]; } RingBatch;

AINL void ring_batch(int na, RingBatch *b, const EstDataReal *const *E, const SpecDataReal *S, double *g, double *bs) {
    VLeg x[6], y;
    vd G[9], F[9], O[9], T[9], h[6], w = vload(b->w);
    vd qx = vload(b->q[0]), qy = vload(b->q[1]), px = vload(b->p[0]), py = vload(b->p[1]);
    for (int m = 0; m < 6; m++) {
        v_leg(vload(b->x[m][0]), vload(b->x[m][1]), &x[m]);
        if (bs || (m > 0 && m < 5)) v_spec(S, FIELD_LENS, &x[m]);
    }
    v_G(na, E[0], S, &x[0], &x[1], O);
    for (int j = 1; j < 3; j++) {                            /* O = G1 f G2 f G3, from the leg 0 to the leg 5 */
        v_f(na, S, &x[2 * j - 1], &x[2 * j], FIELD_LENS, F);
        v_mul(na, O, F, T);
        v_G(na, E[j], S, &x[2 * j], &x[2 * j + 1], G);
        v_mul(na, T, G, O);
    }
    v_transpose(na, O, T);
    v_rot(na, T, &x[5], &x[0], h);
    vd s = v_f2(na, S, h, &x[5], qx, qy, px, py) + v_f2(na, S, h, &x[0], qx, qy, px, py);
    v_leg(x[5].x + qx, x[5].y + qy, &y);
    s -= v_f2(na, S, h, &y, qx, qy, px, py);
    v_leg(x[5].x + px, x[5].y + py, &y);
    s -= v_f2(na, S, h, &y, qx, qy, px, py);
    s *= w;
    for (int k = 0; k < b->n; k++) g[b->id[k]] += s[k];
    if (bs) {
        v_f(na, S, &x[5], &x[0], FIELD_LENS, F);
        s = w * v_dot(na, T, F);
        for (int k = 0; k < b->n; k++) bs[b->id[k]] += s[k];
    }
    b->n = 0;
}

int ring_lensed_real_c(long n, const double *l, const double *q, const double *p, const double *V, const EstDataReal *const *E,
                       const SpecDataReal *S, double *g, double *b, int nthreads) {
    const int na = S->na;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (long ib = 0; ib < n; ib += NBLOCK) {
        long end = (ib + NBLOCK < n) ? ib + NBLOCK : n;
        RingBatch B = {.n = 0};
        for (long k = ib; k < end; k++) { g[k] = 0.0; if (b) b[k] = 0.0; }
        for (int i = 0; i < 3; i++) {
            const EstDataReal *e[3] = {E[i], E[(i + 1) % 3], E[(i + 2) % 3]};
            const double *v[3] = {V + 2 * i, V + 2 * ((i + 1) % 3), V + 2 * ((i + 2) % 3)};
            const double lo[3] = {e[0]->rmin2, e[1]->rmin2, e[2]->rmin2}, hi[3] = {e[0]->rmax2, e[1]->rmax2, e[2]->rmax2};
            double *bs = i ? NULL : b;
            for (long ic = 6 * ib; ic < 6 * end; ic++) {
                long k = ic / 6;
                double x[6][2], wt = ring_legs(l + 2 * k, q + 2 * k, p + 2 * k, v, ic % 6, lo, hi, x);
                if (wt > 0.0) {
                    int j = B.n++;
                    for (int d = 0; d < 2; d++) {
                        for (int m = 0; m < 6; m++) B.x[m][d][j] = x[m][d];
                        B.q[d][j] = q[2 * k + d];
                        B.p[d][j] = p[2 * k + d];
                    }
                    B.w[j] = wt;
                    B.id[j] = k;
                }
                if (B.n == VL || (ic == 6 * end - 1 && B.n)) {
                    for (int j = B.n; j < VL; j++) {
                        for (int d = 0; d < 2; d++) {
                            for (int m = 0; m < 6; m++) B.x[m][d][j] = B.x[m][d][0];
                            B.q[d][j] = B.p[d][j] = 0.0;
                        }
                        B.w[j] = 0.0;
                    }
                    NA_CASES(na, ring_batch(1, &B, e, S, g, bs), ring_batch(2, &B, e, S, g, bs), ring_batch(3, &B, e, S, g, bs));
                }
            }
        }
    }
    return 0;
}

static inline void mat_mul_c(int na, const double complex *A, const double complex *B, double complex *C) {
    for (int i = 0; i < na; i++)
        for (int j = 0; j < na; j++) {
            double complex v = 0.0;
            for (int k = 0; k < na; k++) v += A[i * na + k] * B[k * na + j];
            C[i * na + j] = v;
        }
}

/* The same in the complex spin basis, for any spectra and estimators (real part). */
int ring_lensed_c(long n, const double *l, const double *q, const double *p, const double *V, const EstData *const *E,
                  const SpecData *S, double *g, double *b, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;

    #pragma omp parallel for schedule(dynamic, 256) num_threads(nthreads) reduction(|:status)
    for (long k = 0; k < n; k++) {
        double qx = q[2 * k], qy = q[2 * k + 1], px = p[2 * k], py = p[2 * k + 1];
        double sum = 0.0, sumb = 0.0;
        for (int ic = 0; ic < 18; ic++) {
            int i = ic / 6;
            const EstData *e[3] = {E[i], E[(i + 1) % 3], E[(i + 2) % 3]};
            const double *v[3] = {V + 2 * i, V + 2 * ((i + 1) % 3), V + 2 * ((i + 2) % 3)};
            const double lo[3] = {e[0]->rmin2, e[1]->rmin2, e[2]->rmin2}, hi[3] = {e[0]->rmax2, e[1]->rmax2, e[2]->rmax2};
            double x[6][2], r[6];
            double complex u[6], G[3][9], Cg[6][9], Cp[6][9];
            double wt = ring_legs(l + 2 * k, q + 2 * k, p + 2 * k, v, ic % 6, lo, hi, x);
            if (wt == 0.0) continue;
            int ok = 1;
            for (int j = 0; j < 3 && ok > 0; j++)
                ok = eval_G_geom(e[j], S->shift, S->edge, x[2 * j][0], x[2 * j][1], x[2 * j + 1][0], x[2 * j + 1][1], G[j],
                                 &r[2 * j], &r[2 * j + 1], &u[2 * j], &u[2 * j + 1]);
            EVAL_OR_SKIP(ok);
            for (int m = 0; m < 6; m++) {
                interp_mat(S->Cg_pair, S->n_cg, nn, r[m] - S->shift, Cg[m]);
                if (S->n_cp > 0) interp_mat(S->Cp_pair, S->n_cp, nn, r[m] - S->shift, Cp[m]);
            }
            double complex F[9], T[9], O[9], a = 0.0;    /* O = G1 f G2 f G3, from leg 0 to leg 5 */
            memcpy(O, G[0], (size_t)nn * sizeof(double complex));
            for (int m = 1; m < 5; m += 2) {
                eval_f_vals(S, x[m][0], x[m][1], u[m], Cg[m], Cp[m], NULL,
                            x[m + 1][0], x[m + 1][1], u[m + 1], Cg[m + 1], Cp[m + 1], NULL, FIELD_LENS, F);
                mat_mul_c(na, O, F, T);
                mat_mul_c(na, T, G[(m + 1) / 2], O);
            }
            /* f2(x5, x0) with the phases of the legs, as r2u_single_c */
            for (int t = 0; t < nn; t++) F[t] = 0.0;
            accum_f2_term(S, x[5][0], x[5][1], qx, qy, px, py, 1.0, F);
            accum_f2_term(S, x[5][0] + qx, x[5][1] + qy, qx, qy, px, py, -1.0, F);
            accum_f2_term(S, x[5][0] + px, x[5][1] + py, qx, qy, px, py, -1.0, F);
            accum_f2_term(S, -x[0][0], -x[0][1], qx, qy, px, py, 1.0, F);
            for (int t = 0; t < na; t++)
                for (int w = 0; w < na; w++)
                    a += O[w * na + t] * F[t * na + w] * cpow_int(conj(u[5]), S->b_vals[t]) * cpow_int(conj(u[0]), S->b_vals[w]);
            sum += wt * creal(a);
            if (b && i == 0) {
                eval_f_vals(S, x[5][0], x[5][1], u[5], Cg[5], Cp[5], NULL, x[0][0], x[0][1], u[0], Cg[0], Cp[0], NULL, FIELD_LENS, F);
                double complex y = 0.0;
                for (int t = 0; t < na; t++)
                    for (int w = 0; w < na; w++) y += O[w * na + t] * F[t * na + w];
                sumb += wt * creal(y);
            }
        }
        g[k] = sum;
        if (b) b[k] = sumb;
    }
    return status;
}


/* ---- lattice sums of the second-order pair bias (n2.py) ------------------------------------------------------------
   These run on one thread: FlatN2.N2u distributes the lens modes over threads. */

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("cx-limited-range")
#endif

#define N2_MAX 3                              /* spin components */

typedef double complex zc;

/* The spin phases e^{-i b phi} of the components b = ca[i], for (c, s) = (cos phi, sin phi). */
static inline void n2_u_spin(double c, double s, int na, const int *ca, zc u[N2_MAX])
{
    const double c2 = c * c - s * s, s2 = 2.0 * c * s;
    for (int i = 0; i < na; i++) {
        const int b = ca[i];
        if (b == 0) u[i] = 1.0;
        else if (b == 2) u[i] = c2 - I * s2;
        else if (b == -2) u[i] = c2 + I * s2;
        else {
            const zc e = b >= 0 ? c - I * s : c + I * s;
            zc p = 1.0;
            for (int k = abs(b); k > 0; k--) p *= e;
            u[i] = p;
        }
    }
}

/* The part of the links that does not depend on the lens mode: the tensors H^{ij}(p) at p = l1 and l2 (2, np) in the spin
   basis, linear in |p| - shift between the rows 0..top of the table H and zero beyond, for all lens modes of an L.
   is_grad: H is the gradient spectra (top + 1, na, na), H_ab = p_a p_b C, and H12 (np, 2, na * na) is C in the spin basis;
   otherwise H (top + 1, 3, na, na) is the tensor in the frame of p (columns xx, xy, yy, over p^2) and
   H12 (np, 2, 3 * na * na) its components in the fixed frame. */
int n2_prep_h_c(long np, int na, const int *ca, const double *l1, const double *l2,
                double shift, long top, const zc *H, int is_grad, zc *H12)
{
    if (na > N2_MAX) return 1;
    const int nn = na * na;
    const int hstride = is_grad ? nn : 3 * nn;
    const int ns = l2 != NULL ? 2 : 1;
    for (long n = 0; n < np; n++) {
        const double xs[2] = {l1[n], l2 != NULL ? l2[n] : 0.0};
        const double ys[2] = {l1[np + n], l2 != NULL ? l2[np + n] : 0.0};
        for (int s = 0; s < ns; s++) {
            zc *dst = H12 + (size_t)(ns * n + s) * hstride;
            const double px = xs[s], py = ys[s];
            const double r = sqrt(px * px + py * py), t = r - shift;
            if (t > top || r == 0.0) {
                memset(dst, 0, (size_t)hstride * sizeof(zc));
                continue;
            }
            const double tc = t > 0.0 ? t : 0.0;
            long i0 = (long)tc;
            if (i0 > top - 1) i0 = top > 0 ? top - 1 : 0;
            const double f = tc - i0, f1 = 1.0 - f;
            const double inv = 1.0 / r, c = px * inv, sn = py * inv;
            zc u[N2_MAX];
            n2_u_spin(c, sn, na, ca, u);
            if (is_grad) {
                const double *h0 = (const double *)(H + nn * i0);
                const double *h1 = (const double *)(H + nn * (i0 < top ? i0 + 1 : i0));
                double T[2 * N2_MAX * N2_MAX];
                for (int k = 0; k < 2 * nn; k++) T[k] = h0[k] * f1 + h1[k] * f;
                const zc *T0 = (const zc *)T;
                for (int i = 0; i < na; i++)
                    for (int j = 0; j < na; j++) {
                        const int k = i * na + j;
                        dst[k] = (i == j) ? T0[k] : (T0[k] * conj(u[i]) * u[j]);
                    }
            } else {
                const double *h0 = (const double *)(H + 3 * nn * i0);
                const double *h1 = (const double *)(H + 3 * nn * (i0 < top ? i0 + 1 : i0));
                double T[6 * N2_MAX * N2_MAX];
                for (int k = 0; k < 6 * nn; k++) T[k] = h0[k] * f1 + h1[k] * f;
                const zc *T0 = (const zc *)T, *T1 = T0 + nn, *T2 = T1 + nn;
                const double r2 = r * r, cc = c * c, ss = sn * sn, cs = c * sn, c2 = cc - ss, s2 = 2.0 * cs;
                zc *L00 = dst, *L01 = dst + nn, *L11 = dst + 2 * nn;
                for (int i = 0; i < na; i++)
                    for (int j = 0; j < na; j++) {
                        const int k = i * na + j;
                        zc t0 = T0[k], t1 = T1[k], t2 = T2[k];
                        zc a00 = (cc * t0 - s2 * t1 + ss * t2) * r2;
                        zc a01 = (cs * (t0 - t2) + c2 * t1) * r2;
                        zc a11 = (ss * t0 + s2 * t1 + cc * t2) * r2;
                        if (i != j) {
                            const zc ph = conj(u[i]) * u[j];
                            a00 *= ph; a01 *= ph; a11 *= ph;
                        }
                        L00[k] = a00; L01[k] = a01; L11[k] = a11;
                    }
            }
        }
    }
    return 0;
}

/* v[b][i][j] += sgn q_a H_ab^{ij}(p) in the spin basis (FlatN2._QH), with H as in n2_prep_h_c. */
static inline void n2_qh(double px, double py, const double *q, double shift, long top, const zc *H, int is_grad,
                              int na, const int *ca, double sgn, zc v[2][N2_MAX][N2_MAX])
{
    const double r = sqrt(px * px + py * py), t = r - shift;
    if (t > top || r == 0.0) return;
    const double tc = t > 0.0 ? t : 0.0;
    long i0 = (long)tc;
    if (i0 > top - 1) i0 = top > 0 ? top - 1 : 0;
    const double f = tc - i0, f1 = 1.0 - f;
    const int nn = na * na;
    if (is_grad) {
        const double dot = sgn * (q[0] * px + q[1] * py);
        if (dot == 0.0) return;
        const double fx = dot * px, fy = dot * py;
        const double *h0 = (const double *)(H + nn * i0);
        const double *h1 = (const double *)(H + nn * (i0 < top ? i0 + 1 : i0));
        double T[2 * N2_MAX * N2_MAX];
        for (int k = 0; k < 2 * nn; k++) T[k] = h0[k] * f1 + h1[k] * f;
        const zc *T0 = (const zc *)T;
        if (na == 1 && ca[0] == 0) {
            v[0][0][0] += fx * T0[0];
            v[1][0][0] += fy * T0[0];
            return;
        }
        const double inv = 1.0 / r;
        zc u[N2_MAX];
        n2_u_spin(px * inv, py * inv, na, ca, u);
        for (int i = 0; i < na; i++)
            for (int j = 0; j < na; j++) {
                const int k = i * na + j;
                const zc m = (i == j) ? T0[k] : (T0[k] * conj(u[i]) * u[j]);
                v[0][i][j] += fx * m;
                v[1][i][j] += fy * m;
            }
        return;
    }
    const double inv = 1.0 / r, c = px * inv, s = py * inv, sc = sgn * r * r;
    const double a = sc * (q[0] * c + q[1] * s), b = sc * (q[1] * c - q[0] * s);
    const double *h0 = (const double *)(H + 3 * nn * i0);
    const double *h1 = (const double *)(H + 3 * nn * (i0 < top ? i0 + 1 : i0));
    double T[6 * N2_MAX * N2_MAX];
    for (int k = 0; k < 6 * nn; k++) T[k] = h0[k] * f1 + h1[k] * f;
    const zc *T0 = (const zc *)T, *T1 = T0 + nn, *T2 = T1 + nn;
    zc u[N2_MAX];
    n2_u_spin(c, s, na, ca, u);
    for (int i = 0; i < na; i++)
        for (int j = 0; j < na; j++) {
            const int k = i * na + j;
            zc x = a * T0[k] + b * T1[k], y = a * T1[k] + b * T2[k];
            if (i != j) {
                const zc ph = conj(u[i]) * u[j];
                x *= ph; y *= ph;
            }
            v[0][i][j] += c * x - s * y;
            v[1][i][j] += s * x + c * y;
        }
}

/* The products of the weight g (na, na, np) and the two links with a common lattice point, at the points l1, l2 (2, np) with
   phases u1, u2 (na, np) and the lens mode q: rows (both links xx, xy + yx, yy; the first x, y; the second x, y).  yside = 0:
   the functions of l1 (the links F_A and F_B of FlatN2._sides); 1: those of l3 (H_A and H_B, and the conjugate phases).
   H12: from n2_prep_h_c.  out_self (n_self, 7, np): the real (sig_self = 1) or imaginary (-1) parts for the spin pairs
   (pi_s, pj_s);  out_can (n_can, 7, np): complex, for the pairs (pi_c, pj_c);  both in single precision if single. */
int n2_links_c(long np, int na, const int *ca, const double *l1, const double *l2, const zc *u1, const zc *u2, const zc *g,
               const double *q, double shift, long top, const zc *H, int is_grad, const zc *H12, int yside,
               int n_self, const int *pi_s, const int *pj_s, int sig_self, void *out_self,
               int n_can, const int *pi_c, const int *pj_c, void *out_can, int single)
{
    const double sg = yside ? -1.0 : 1.0;
    const int s2 = yside ? 5 : 3, s3 = yside ? 3 : 5;
    if (na > N2_MAX) return 1;
    const int nn = na * na, hstride = is_grad ? nn : 3 * nn;
    for (long n = 0; n < np; n++) {
        zc V[2][2][N2_MAX][N2_MAX], F[2][2][N2_MAX][N2_MAX], G[2][N2_MAX][N2_MAX], K[2][N2_MAX][N2_MAX];
        zc gn[N2_MAX][N2_MAX], w[2][N2_MAX];
        const double x[2] = {l1[n], l2[n]}, y[2] = {l1[np + n], l2[np + n]};
        for (int s = 0; s < 2; s++) {
            const zc *h = H12 + (size_t)(2 * n + s) * hstride;
            if (is_grad) {
                const double dot = q[0] * x[s] + q[1] * y[s], fx = dot * x[s], fy = dot * y[s];
                for (int i = 0; i < na; i++)
                    for (int j = 0; j < na; j++) {
                        V[s][0][i][j] = fx * h[i * na + j];
                        V[s][1][i][j] = fy * h[i * na + j];
                    }
            } else {
                for (int i = 0; i < na; i++)
                    for (int j = 0; j < na; j++) {
                        const int k = i * na + j;
                        V[s][0][i][j] = q[0] * h[k] + q[1] * h[nn + k];
                        V[s][1][i][j] = q[0] * h[nn + k] + q[1] * h[2 * nn + k];
                    }
            }
            const double d = s ? sg : -sg;                     /* F: l1 - q and l2 + q;  H: l3 + q and l4 - q */
            n2_qh(x[s] + d * q[0], y[s] + d * q[1], q, shift, top, H, is_grad, na, ca, -1.0, V[s]);
        }
        for (int i = 0; i < na; i++) {
            w[0][i] = yside ? conj(u1[i * np + n]) : u1[i * np + n];
            w[1][i] = yside ? conj(u2[i * np + n]) : u2[i * np + n];
            for (int j = 0; j < na; j++) gn[i][j] = g[(i * na + j) * np + n];
        }
        for (int s = 0; s < 2; s++)                            /* transposed on the y side, so that the sums below are the same */
            for (int b = 0; b < 2; b++)
                for (int i = 0; i < na; i++)
                    for (int j = 0; j < na; j++) F[s][b][i][j] = w[s][i] * (yside ? V[s][b][j][i] : V[s][b][i][j]);
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < na; i++)
                for (int j = 0; j < na; j++) {
                    zc a = 0, c = 0;
                    for (int k = 0; k < na; k++) {
                        a += F[0][b][k][i] * gn[k][j];
                        c += gn[i][k] * F[1][b][k][j];
                    }
                    G[b][i][j] = a;
                    K[b][i][j] = c;
                }
        for (int p = 0; p < n_self + n_can; p++) {
            const int self = p < n_self, r = self ? p : p - n_self;
            const int i = self ? pi_s[r] : pi_c[r], j = self ? pj_s[r] : pj_c[r];
            zc v[7] = {0};
            for (int k = 0; k < na; k++) {
                v[0] += G[0][i][k] * F[1][0][k][j];
                v[1] += G[0][i][k] * F[1][1][k][j] + G[1][i][k] * F[1][0][k][j];
                v[2] += G[1][i][k] * F[1][1][k][j];
            }
            for (int d = 0; d < 2; d++) {
                v[s2 + d] = G[d][i][j] * w[1][j];
                v[s3 + d] = K[d][i][j] * w[0][i];
            }
            for (int m = 0; m < 7; m++) {
                const long o = (7L * r + m) * np + n;
                if (self) {
                    const double t = sig_self == 1 ? creal(v[m]) : cimag(v[m]);
                    if (single) ((float *)out_self)[o] = (float)t;
                    else ((double *)out_self)[o] = t;
                } else if (single) {
                    ((float *)out_can)[2 * o] = (float)creal(v[m]);
                    ((float *)out_can)[2 * o + 1] = (float)cimag(v[m]);
                } else {
                    ((zc *)out_can)[o] = v[m];
                }
            }
        }
    }
    return 0;
}

/* Sums over the nx * ny lattice of FFT modes that share W = (W_xx, W_xy, W_yy) (3, nx, ny), read once per row for all of them:
   out1[t] = sum (W0 X0 + W1 X1 + W2 X2) Y for X1[t] (3, nx, ny) and Y1[t] (nx, ny), and
   out4[t] = sum_bd W_bd (X2_b Y2_d + X3_d Y3_b) for X4[t], Y4[t] = (X2_x, X2_y, X3_x, X3_y) (4, nx, ny), with conj(Y(-k)) in
   place of Y(k) if refl[t].  Complex arrays as pairs of real numbers. */
#define N2_SUM(name, real)                                                                                             \
int name(long nx, long ny, const real *W, int n1, const real *const *X1, const real *const *Y1, double *out1,          \
         int n4, const real *const *X4, const real *const *Y4, const int *refl, double *out4)                          \
{                                                                                                                      \
    const long pl = 2 * nx * ny, nr = 2 * ny;                                                                          \
    real yb[4 * nr];                                                                                                   \
    for (int t = 0; t < 2 * n1; t++) out1[t] = 0;                                                                      \
    for (int t = 0; t < 2 * n4; t++) out4[t] = 0;                                                                      \
    for (long r = 0; r < nx; r++) {                                                                                    \
        const long o = r * nr;                                                                                         \
        const real *w0 = W + o, *w1 = w0 + pl, *w2 = w1 + pl;                                                          \
        for (int t = 0; t < n1; t++) {                                                                                 \
            const real *x0 = X1[t] + o, *x1 = x0 + pl, *x2 = x1 + pl, *y = Y1[t] + o;                                  \
            double sr = 0, si = 0;                                                                                     \
            _Pragma("omp simd reduction(+:sr,si)")                                                                     \
            for (long k = 0; k < nr; k += 2) {                                                                         \
                real vr = w0[k] * x0[k] - w0[k + 1] * x0[k + 1] + w1[k] * x1[k] - w1[k + 1] * x1[k + 1]                \
                          + w2[k] * x2[k] - w2[k + 1] * x2[k + 1];                                                     \
                real vi = w0[k] * x0[k + 1] + w0[k + 1] * x0[k] + w1[k] * x1[k + 1] + w1[k + 1] * x1[k]                \
                          + w2[k] * x2[k + 1] + w2[k + 1] * x2[k];                                                     \
                sr += vr * y[k] - vi * y[k + 1];                                                                       \
                si += vr * y[k + 1] + vi * y[k];                                                                       \
            }                                                                                                          \
            out1[2 * t] += sr;                                                                                         \
            out1[2 * t + 1] += si;                                                                                     \
        }                                                                                                              \
        for (int t = 0; t < n4; t++) {                                                                                 \
            const real *x0 = X4[t] + o, *x1 = x0 + pl, *x2 = x1 + pl, *x3 = x2 + pl;                                   \
            const real *y0 = Y4[t] + o, *y1 = y0 + pl, *y2 = y1 + pl, *y3 = y2 + pl;                                   \
            if (refl[t]) {                                                                                             \
                for (int m = 0; m < 4; m++) {                                                                          \
                    const real *y = Y4[t] + m * pl + ((nx - r) % nx) * nr;                                             \
                    real *b = yb + m * nr;                                                                             \
                    b[0] = y[0];                                                                                       \
                    b[1] = -y[1];                                                                                      \
                    for (long k = 1; k < ny; k++) {                                                                    \
                        b[2 * k] = y[2 * (ny - k)];                                                                    \
                        b[2 * k + 1] = -y[2 * (ny - k) + 1];                                                           \
                    }                                                                                                  \
                }                                                                                                      \
                y0 = yb; y1 = yb + nr; y2 = y1 + nr; y3 = y2 + nr;                                                     \
            }                                                                                                          \
            double sr = 0, si = 0;                                                                                     \
            _Pragma("omp simd reduction(+:sr,si)")                                                                     \
            for (long k = 0; k < nr; k += 2) {                                                                         \
                real x0r = x0[k], x0i = x0[k + 1], x1r = x1[k], x1i = x1[k + 1];                                       \
                real x2r = x2[k], x2i = x2[k + 1], x3r = x3[k], x3i = x3[k + 1];                                       \
                real y0r = y0[k], y0i = y0[k + 1], y1r = y1[k], y1i = y1[k + 1];                                       \
                real y2r = y2[k], y2i = y2[k + 1], y3r = y3[k], y3i = y3[k + 1];                                       \
                real p0r = x0r * y0r - x0i * y0i + x2r * y2r - x2i * y2i;                                              \
                real p0i = x0r * y0i + x0i * y0r + x2r * y2i + x2i * y2r;                                              \
                real p1r = x1r * y0r - x1i * y0i + x0r * y1r - x0i * y1i + x3r * y2r - x3i * y2i + x2r * y3r - x2i * y3i;\
                real p1i = x1r * y0i + x1i * y0r + x0r * y1i + x0i * y1r + x3r * y2i + x3i * y2r + x2r * y3i + x2i * y3r;\
                real p2r = x1r * y1r - x1i * y1i + x3r * y3r - x3i * y3i;                                              \
                real p2i = x1r * y1i + x1i * y1r + x3r * y3i + x3i * y3r;                                              \
                sr += w0[k] * p0r - w0[k + 1] * p0i + w1[k] * p1r - w1[k + 1] * p1i + w2[k] * p2r - w2[k + 1] * p2i;   \
                si += w0[k] * p0i + w0[k + 1] * p0r + w1[k] * p1i + w1[k + 1] * p1r + w2[k] * p2i + w2[k + 1] * p2r;   \
            }                                                                                                          \
            out4[2 * t] += sr;                                                                                         \
            out4[2 * t + 1] += si;                                                                                     \
        }                                                                                                              \
    }                                                                                                                  \
    return 0;                                                                                                          \
}

N2_SUM(n2_sum_f, float)
N2_SUM(n2_sum_d, double)

/* ---- tricubic B-spline evaluator for TabulatedBispectrum (n32.py) --------------------------------------------------
   Coordinates on the smooth triangle domain a <= b <= c:
     f0 = (ln b - ln Lmin) / ln(Lmax / Lmin) * (nb - 1)
     f1 = (ln a - ln Lmin) / (ln b - ln Lmin) * (ns - 1)   (ns - 1 when b == Lmin)
     f2 = clip((c - b) / (a + shift), 0, 1) * (nu - 1)
   coef has shape (nb + 2, ns + 2, nu + 2) with exact not-a-knot cubic B-spline boundary coefficients, so evaluation
   uses the 4 contiguous coefficients [i..i+3] without boundary-clamping artifacts, and divides by (a b c)^slope. */
static inline int bspline3_nak(double f, int n, double w[4])
{
    if (f < 0.0) f = 0.0;
    else if (f > (double)(n - 1)) f = (double)(n - 1);
    int i = (int)f;
    if (i > n - 2) i = n - 2;
    double t = f - (double)i;
    double tm = 1.0 - t, t2 = t * t, t3 = t2 * t;
    w[0] = (tm * tm * tm) * (1.0 / 6.0);
    w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0);
    w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0);
    w[3] = t3 * (1.0 / 6.0);
    return i;
}

int tab_bispec_eval_c(long npts, const double *L1, const double *L2, const double *L3,
                      int nb, int ns, int nu, double Lmin, double Lmax, double slope, double shift,
                      const double *coef, double *out, int nthreads)
{
    if (nb < 4 || ns < 4 || nu < 4) return 1;
    const double lnmin = log(Lmin);
    const double inv_lnr = (double)(nb - 1) / log(Lmax / Lmin);
    const double a_lo = Lmin * (1.0 - 1e-12);
    const double c_hi = Lmax * (1.0 + 1e-12);
    const double ns1 = (double)(ns - 1), nu1 = (double)(nu - 1);
    const long nu2 = (long)(nu + 2), sn = (long)(ns + 2) * nu2;
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1 && npts >= 4096)
    for (long k = 0; k < npts; k++) {
        double a = L1[k], b = L2[k], c = L3[k];
        if (a > b) { double t = a; a = b; b = t; }
        if (b > c) { double t = b; b = c; c = t; }
        if (a > b) { double t = a; a = b; b = t; }
        if (!(a >= a_lo && c <= c_hi && (c - b) <= a * (1.0 + 1e-9) + 1.0)) {
            out[k] = 0.0;
            continue;
        }
        double lb = log(b);
        double dlb = lb - lnmin;
        double f0 = dlb * inv_lnr;
        double f1 = (dlb > 1e-12) ? ((log(a) - lnmin) / dlb) * ns1 : ns1;
        double u = (c - b) / (a + shift);
        if (u < 0.0) u = 0.0;
        else if (u > 1.0) u = 1.0;
        double f2 = u * nu1;
        double w0[4], w1[4], w2[4];
        int i0 = bspline3_nak(f0, nb, w0);
        int i1 = bspline3_nak(f1, ns, w1);
        int i2 = bspline3_nak(f2, nu, w2);
        double val = 0.0;
        for (int p0 = 0; p0 < 4; p0++) {
            const double *c0 = coef + (long)(i0 + p0) * sn;
            double s0 = 0.0;
            for (int p1 = 0; p1 < 4; p1++) {
                const double *c1 = c0 + (long)(i1 + p1) * nu2 + i2;
                s0 += w1[p1] * (w2[0] * c1[0] + w2[1] * c1[1] + w2[2] * c1[2] + w2[3] * c1[3]);
            }
            val += w0[p0] * s0;
        }
        if (slope == 1.0) val /= (a * b * c);
        else if (slope == 2.0) { double p = a * b * c; val /= p * p; }
        else if (slope == 3.0) { double p = a * b * c; val /= p * p * p; }
        else if (slope != 0.0) val /= pow(a * b * c, slope);
        out[k] = val;
    }
    return 0;
}

/* ---- lattice link assembly and sums of N^(3/2) pair term (n32.py) --------------------------------------------------
   n32_links_c: for the region where q (or P - q) is smallest, builds the 6 x-side fields [X1_00, X1_01, X1_10, X1_11,
   X3_0, X3_1] and 6 y-side fields [Y4_00, Y4_01, Y4_10, Y4_11, Y2_0, Y2_1] for each spin pair (self_pairs as real/imag
   scalars for r2c FFTs, canon/general pairs as complex).  When gy == NULL (auto-spectrum with Hermitian spectra),
   gyn = conj(gxn) and y4n = -conj(gan) are computed directly without loading gy or Y4a.  H2 has stride 1 * hstride. */
int n32_links_c(long np, int na, const int *ca, const double *l2, const zc *u1, const zc *u2,
                const zc *gx, const zc *gy, const zc *GA, const zc *Y4a,
                const double *q, double shift, long top, const zc *H, int is_grad, const zc *H2,
                int n_self, const int *pi_s, const int *pj_s, int sig_x, int sig_y, void *out_xs, void *out_ys,
                int n_can, const int *pi_c, const int *pj_c, void *out_xc, void *out_yc, int single)
{
    if (na > N2_MAX) return 1;
    const int nn = na * na, hstride = is_grad ? nn : 3 * nn;
    const int is_auto = (gy == NULL);
    for (long n = 0; n < np; n++) {
        zc V0[2][N2_MAX][N2_MAX], VF[2][N2_MAX][N2_MAX], VH[2][N2_MAX][N2_MAX];
        zc FB[2][N2_MAX][N2_MAX], HB[2][N2_MAX][N2_MAX];
        zc ux[N2_MAX], cu1[N2_MAX], u2n[N2_MAX], cu2[N2_MAX];
        zc gxn[N2_MAX][N2_MAX], gyn[N2_MAX][N2_MAX];
        zc gan[2][N2_MAX][N2_MAX], y4n[2][N2_MAX][N2_MAX];
        const double x = l2[n], y = l2[np + n];
        const zc *h = H2 + (size_t)n * hstride;                        /* H at l2 */
        if (is_grad) {
            const double dot = q[0] * x + q[1] * y, fx = dot * x, fy = dot * y;
            for (int i = 0; i < na; i++)
                for (int j = 0; j < na; j++) {
                    V0[0][i][j] = fx * h[i * na + j];
                    V0[1][i][j] = fy * h[i * na + j];
                }
        } else {
            for (int i = 0; i < na; i++)
                for (int j = 0; j < na; j++) {
                    const int k = i * na + j;
                    V0[0][i][j] = q[0] * h[k] + q[1] * h[nn + k];
                    V0[1][i][j] = q[0] * h[nn + k] + q[1] * h[2 * nn + k];
                }
        }
        memcpy(VF, V0, sizeof(V0));
        memcpy(VH, V0, sizeof(V0));
        n2_qh(x + q[0], y + q[1], q, shift, top, H, is_grad, na, ca, -1.0, VF);
        n2_qh(x - q[0], y - q[1], q, shift, top, H, is_grad, na, ca, -1.0, VH);
        for (int i = 0; i < na; i++) {
            ux[i] = u1[i * np + n];
            cu1[i] = conj(ux[i]);
            u2n[i] = u2[i * np + n];
            cu2[i] = conj(u2n[i]);
            for (int j = 0; j < na; j++) {
                const long idx = (i * na + j) * np + n;
                gxn[i][j] = gx[idx];
                gan[0][i][j] = GA[idx];
                gan[1][i][j] = GA[nn * np + idx];
                if (is_auto) {
                    gyn[i][j] = conj(gxn[i][j]);
                    y4n[0][i][j] = -conj(gan[0][i][j]);
                    y4n[1][i][j] = -conj(gan[1][i][j]);
                } else {
                    gyn[i][j] = gy[idx];
                    y4n[0][i][j] = Y4a[idx];
                    y4n[1][i][j] = Y4a[nn * np + idx];
                }
            }
        }
        for (int b = 0; b < 2; b++)
            for (int j = 0; j < na; j++)
                for (int k = 0; k < na; k++) {
                    FB[b][j][k] = u2n[j] * VF[b][j][k];
                    HB[b][j][k] = VH[b][j][k] * cu2[k];
                }
        for (int p = 0; p < n_self + n_can; p++) {
            const int self = p < n_self, r = self ? p : p - n_self;
            const int pi = self ? pi_s[r] : pi_c[r], pj = self ? pj_s[r] : pj_c[r];
            zc vx[6] = {0}, vy[6] = {0};
            for (int k = 0; k < na; k++) {
                const zc fb0 = FB[0][k][pj], fb1 = FB[1][k][pj];
                const zc hb0 = HB[0][pj][k], hb1 = HB[1][pj][k];
                vx[0] += gan[0][pi][k] * fb0;
                vx[1] += gan[0][pi][k] * fb1;
                vx[2] += gan[1][pi][k] * fb0;
                vx[3] += gan[1][pi][k] * fb1;
                vx[4] += gxn[pi][k] * fb0;
                vx[5] += gxn[pi][k] * fb1;
                vy[0] += y4n[0][pi][k] * hb0;
                vy[1] += y4n[0][pi][k] * hb1;
                vy[2] += y4n[1][pi][k] * hb0;
                vy[3] += y4n[1][pi][k] * hb1;
                vy[4] += gyn[pi][k] * hb0;
                vy[5] += gyn[pi][k] * hb1;
            }
            vx[4] *= ux[pi];
            vx[5] *= ux[pi];
            vy[4] *= cu1[pi];
            vy[5] *= cu1[pi];
            for (int m = 0; m < 6; m++) {
                const long o = (6L * r + m) * np + n;
                if (self) {
                    const double tx = sig_x == 1 ? creal(vx[m]) : cimag(vx[m]);
                    const double ty = sig_y == 1 ? creal(vy[m]) : cimag(vy[m]);
                    if (single) { ((float *)out_xs)[o] = (float)tx; ((float *)out_ys)[o] = (float)ty; }
                    else { ((double *)out_xs)[o] = tx; ((double *)out_ys)[o] = ty; }
                } else if (single) {
                    ((float *)out_xc)[2 * o] = (float)creal(vx[m]);
                    ((float *)out_xc)[2 * o + 1] = (float)cimag(vx[m]);
                    ((float *)out_yc)[2 * o] = (float)creal(vy[m]);
                    ((float *)out_yc)[2 * o + 1] = (float)cimag(vy[m]);
                } else {
                    ((zc *)out_xc)[o] = vx[m];
                    ((zc *)out_yc)[o] = vy[m];
                }
            }
        }
    }
    return 0;
}

/* Fused lattice sum for N^(3/2) ring32 sharing W = (W_00, W_01, W_10, W_11) (4, nx, ny):
   for each pair t in 0..npairs-1,
     out[t] = sum_{a,b} W[2*a+b] * (X1[2*a+b] * Y1 + X2[a] * Y2[b] + X3[b] * Y3[a] + X4 * Y4[2*a+b]),
   with X16 = (X1_00, X1_01, X1_10, X1_11, X3_0, X3_1), Y46 = (Y4_00, Y4_01, Y4_10, Y4_11, Y2_0, Y2_1),
   X2 = (X2_0, X2_1), Y3 = (Y3_0, Y3_1).  When Y1 == NULL (auto-spectrum), Y1 = conj(X4) and Y3 = -conj(X2). */
#define N32_SUM_INNER(real, Y1_LOAD, Y3_LOAD)                                                                          \
    _Pragma("omp simd reduction(+:sr,si)")                                                                             \
    for (long k = 0; k < nr; k += 2) {                                                                                 \
        real x4r = x4[k], x4i = x4[k + 1];                                                                             \
        real x20r = x20[k], x20i = x20[k + 1], x21r = x21[k], x21i = x21[k + 1];                                       \
        Y1_LOAD                                                                                                        \
        Y3_LOAD                                                                                                        \
        real y20r = y20[k], y20i = y20[k + 1], y21r = y21[k], y21i = y21[k + 1];                                       \
        real x30r = x30[k], x30i = x30[k + 1], x31r = x31[k], x31i = x31[k + 1];                                       \
        real p0r = (x10[k] * y1r - x10[k + 1] * y1i) + (x20r * y20r - x20i * y20i)                                     \
                 + (x30r * y30r - x30i * y30i) + (x4r * y40[k] - x4i * y40[k + 1]);                                    \
        real p0i = (x10[k] * y1i + x10[k + 1] * y1r) + (x20r * y20i + x20i * y20r)                                     \
                 + (x30r * y30i + x30i * y30r) + (x4r * y40[k + 1] + x4i * y40[k]);                                    \
        real p1r = (x11[k] * y1r - x11[k + 1] * y1i) + (x20r * y21r - x20i * y21i)                                     \
                 + (x31r * y30r - x31i * y30i) + (x4r * y41[k] - x4i * y41[k + 1]);                                    \
        real p1i = (x11[k] * y1i + x11[k + 1] * y1r) + (x20r * y21i + x20i * y21r)                                     \
                 + (x31r * y30i + x31i * y30r) + (x4r * y41[k + 1] + x4i * y41[k]);                                    \
        real p2r = (x12[k] * y1r - x12[k + 1] * y1i) + (x21r * y20r - x21i * y20i)                                     \
                 + (x30r * y31r - x30i * y31i) + (x4r * y42[k] - x4i * y42[k + 1]);                                    \
        real p2i = (x12[k] * y1i + x12[k + 1] * y1r) + (x21r * y20i + x21i * y20r)                                     \
                 + (x30r * y31i + x30i * y31r) + (x4r * y42[k + 1] + x4i * y42[k]);                                    \
        real p3r = (x13[k] * y1r - x13[k + 1] * y1i) + (x21r * y21r - x21i * y21i)                                     \
                 + (x31r * y31r - x31i * y31i) + (x4r * y43[k] - x4i * y43[k + 1]);                                    \
        real p3i = (x13[k] * y1i + x13[k + 1] * y1r) + (x21r * y21i + x21i * y21r)                                     \
                 + (x31r * y31i + x31i * y31r) + (x4r * y43[k + 1] + x4i * y43[k]);                                    \
        sr += (w0[k] * p0r - w0[k + 1] * p0i) + (w1[k] * p1r - w1[k + 1] * p1i)                                        \
            + (w2[k] * p2r - w2[k + 1] * p2i) + (w3[k] * p3r - w3[k + 1] * p3i);                                       \
        si += (w0[k] * p0i + w0[k + 1] * p0r) + (w1[k] * p1i + w1[k + 1] * p1r)                                        \
            + (w2[k] * p2i + w2[k + 1] * p2r) + (w3[k] * p3i + w3[k + 1] * p3r);                                       \
    }

#define N32_SUM(name, real)                                                                                            \
int name(long nx, long ny, const real *W, int npairs,                                                                  \
         const real *const *X16, const real *const *Y1, const real *const *X4, const real *const *Y46,                 \
         const real *const *X2, const real *const *Y3, double *out)                                                    \
{                                                                                                                      \
    const long pl = 2 * nx * ny, nr = 2 * ny;                                                                          \
    const int is_auto = (Y1 == NULL);                                                                                  \
    for (int t = 0; t < 2 * npairs; t++) out[t] = 0;                                                                   \
    for (long r = 0; r < nx; r++) {                                                                                    \
        const long o = r * nr;                                                                                         \
        const real *w0 = W + o, *w1 = w0 + pl, *w2 = w1 + pl, *w3 = w2 + pl;                                           \
        for (int t = 0; t < npairs; t++) {                                                                             \
            const real *x10 = X16[t] + o, *x11 = x10 + pl, *x12 = x11 + pl, *x13 = x12 + pl;                           \
            const real *x30 = x13 + pl, *x31 = x30 + pl;                                                               \
            const real *y40 = Y46[t] + o, *y41 = y40 + pl, *y42 = y41 + pl, *y43 = y42 + pl;                           \
            const real *y20 = y43 + pl, *y21 = y20 + pl;                                                               \
            const real *x4 = X4[t] + o;                                                                                \
            const real *x20 = X2[t] + o, *x21 = x20 + pl;                                                              \
            double sr = 0, si = 0;                                                                                     \
            if (is_auto) {                                                                                             \
                N32_SUM_INNER(real,                                                                                    \
                    real y1r = x4r; real y1i = -x4i;,                                                                  \
                    real y30r = -x20r; real y30i = x20i; real y31r = -x21r; real y31i = x21i;)                         \
            } else {                                                                                                   \
                const real *y1 = Y1[t] + o;                                                                            \
                const real *y30 = Y3[t] + o, *y31 = y30 + pl;                                                          \
                N32_SUM_INNER(real,                                                                                    \
                    real y1r = y1[k]; real y1i = y1[k + 1];,                                                           \
                    real y30r = y30[k]; real y30i = y30[k + 1]; real y31r = y31[k]; real y31i = y31[k + 1];)           \
            }                                                                                                          \
            out[2 * t] += sr;                                                                                          \
            out[2 * t + 1] += si;                                                                                      \
        }                                                                                                              \
    }                                                                                                                  \
    return 0;                                                                                                          \
}

N32_SUM(n32_sum_f, float)
N32_SUM(n32_sum_d, double)

/* Region where P is smallest (FlatN32.ring_P): evaluates symmetrized G_x(l1, l2), conj(G_y(l3, l4)), f1(l1, l3) (with
   Cresp and optional Cperp), and contracts with J[n, j, k] over the lattice points l2, l4. */
static inline void n32_pv(double lx, double ly, double r, double complex e, double Px, double Py,
                          double shift, int na, const int *ca, long lr_g, const zc *Cg, long lr_p, const zc *Cp,
                          zc u[N2_MAX], zc pv[N2_MAX][N2_MAX])
{
    const double t = r - shift;
    const int nn = na * na;
    n2_u_spin(creal(e), cimag(e), na, ca, u);
    const double dot = Px * lx + Py * ly;
    const double pdot = -Px * ly + Py * lx;
    for (int i = 0; i < na; i++)
        for (int j = 0; j < na; j++) pv[i][j] = 0.0;
    if (t <= (double)lr_g) {
        const double tc = t > 0.0 ? t : 0.0;
        long i0 = (long)tc;
        if (i0 > lr_g - 1) i0 = lr_g > 0 ? lr_g - 1 : 0;
        const double f = tc - i0, f1 = 1.0 - f;
        const zc *c0 = Cg + i0 * nn, *c1 = Cg + (i0 < lr_g ? i0 + 1 : i0) * nn;
        for (int i = 0; i < na; i++)
            for (int j = 0; j < na; j++) {
                const int k = i * na + j;
                pv[i][j] = dot * (c0[k] * f1 + c1[k] * f);
            }
    }
    if (Cp != NULL) {
        const double tc = t < 0.0 ? 0.0 : (t > (double)lr_p ? (double)lr_p : t);
        long i0 = (long)tc;
        if (i0 > lr_p - 1) i0 = lr_p > 0 ? lr_p - 1 : 0;
        const double f = tc - i0, f1 = 1.0 - f;
        const zc *c0 = Cp + i0 * nn, *c1 = Cp + (i0 < lr_p ? i0 + 1 : i0) * nn;
        for (int i = 0; i < na; i++)
            for (int j = 0; j < na; j++) {
                const int k = i * na + j;
                pv[i][j] += pdot * (c0[k] * f1 + c1[k] * f);
            }
    }
    for (int i = 0; i < na; i++)
        for (int j = 0; j < na; j++)
            if (i != j) pv[i][j] *= conj(u[i]) * u[j];
}

int n32_ring_P_c(long npts, const double *l2x, const double *l2y, const double *l4x, const double *l4y,
                 double Lx, double Px, double Py, double shift, double dl,
                 const EstData *Ex, const EstData *Ey,
                 int na, const int *ca, long lr_g, const zc *Cg, long lr_p, const zc *Cp,
                 const zc *J, double *out_re, double *out_im)
{
    if (na > N2_MAX) return 1;
    const int nn = na * na;
    double sr = 0.0, si = 0.0;
    if (Ex->nterms <= 0 || Ey->nterms <= 0) {
        *out_re = 0.0; *out_im = 0.0;
        return 0;
    }
    for (long n = 0; n < npts; n++) {
        const double x2 = l2x[n], y2 = l2y[n], x4 = l4x[n], y4 = l4y[n];
        const double x1 = Lx - x2, y1 = -y2, x3 = Lx - x4, y3 = -y4;
        double r1, r3;
        zc e1, e3, gx[N2_MAX * N2_MAX], gy[N2_MAX * N2_MAX];
        int okx = eval_G_geom(Ex, shift, dl, x1, y1, x2, y2, gx, &r1, NULL, &e1, NULL);
        if (okx < 0) return 1;
        if (okx == 0) continue;
        int oky = eval_G_geom(Ey, shift, dl, x3, y3, x4, y4, gy, &r3, NULL, &e3, NULL);
        if (oky < 0) return 1;
        if (oky == 0) continue;
        zc u1[N2_MAX], u3[N2_MAX], pv1[N2_MAX][N2_MAX], pv3[N2_MAX][N2_MAX], f1[N2_MAX][N2_MAX];
        n32_pv(x1, y1, r1, e1, Px, Py, shift, na, ca, lr_g, Cg, lr_p, Cp, u1, pv1);
        n32_pv(x3, y3, r3, e3, Px, Py, shift, na, ca, lr_g, Cg, lr_p, Cp, u3, pv3);
        for (int i = 0; i < na; i++)
            for (int c = 0; c < na; c++)
                f1[i][c] = u1[i] * (pv1[i][c] - pv3[i][c]) * conj(u3[c]);
        const zc *Jn = J + (size_t)n * nn;
        zc acc = 0.0;
        for (int c = 0; c < na; c++) {
            for (int j = 0; j < na; j++) {
                zc a = 0.0, b = 0.0;
                for (int i = 0; i < na; i++) a += gx[i * na + j] * f1[i][c];
                for (int k = 0; k < na; k++) b += conj(gy[c * na + k]) * Jn[j * na + k];
                acc += a * b;
            }
        }
        sr += creal(acc);
        si += cimag(acc);
    }
    *out_re = sr;
    *out_im = si;
    return 0;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
