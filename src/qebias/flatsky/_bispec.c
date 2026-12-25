/*
 * Fast OpenMP C kernels for flatsky.bispectrum.FlatKernels (general separable quadratic estimators):
 *   eval_G_grid_c, r2u_single_c, r2u_c, su_c, t0u_c, pair_loops_c, ring110_c, response_c.
 *
 * Works for arbitrary Estimator objects (any number of terms, spins, complex weights), active spin
 * subsets of size na in {1, 2, 3} (1x1 for T, 2x2 for EB, 3x3 for TEB), first-order responses
 * (lens, curl, amp, tau, rot, src; optional Cperp), and second-order responses f2 (gradient or
 * exact gradgrad tensor, lens and curl modes).  Identical to the reference numpy implementation up
 * to floating-point rounding.
 */
#ifdef QEBIAS_PYMODULE
#include <Python.h>
static struct PyModuleDef bispec_module = {PyModuleDef_HEAD_INIT, "_bispec", NULL, -1, NULL};
PyMODINIT_FUNC PyInit__bispec(void) { return PyModule_Create(&bispec_module); }
#ifdef QEBIAS_SRC_HASH
/* hash of this file at build time: the loader recompiles when the source has changed since */
const char *qebias_src_hash(void) { return QEBIAS_SRC_HASH; }
#endif
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-math-errno,no-trapping-math")
#endif

#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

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
    const double *band_lo_in;    /* [n_bands] interior start where cov == 1 and t >= bi0 */
    const double *band_hi_in;    /* [n_bands] interior end where cov == 1 and t < bi1 */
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

static inline void calc_band_fast(int bi0, int bi1, double lo_in, double hi_in,
                                  double t, double half_w, double inv_w, BandCoef *bc) {
    if (__builtin_expect(t >= lo_in && t < hi_in, 1)) {
        int i = (int)t;
        double f = t - (double)i;
        bc->i0 = i; bc->i1 = i + 1;
        bc->w0 = 1.0 - f; bc->w1 = f;
        return;
    }
    double hi = fmin(t + half_w, (double)bi1 + 0.5);
    double lo = fmax(t - half_w, (double)bi0 - 0.5);
    if (hi <= lo) {
        bc->i0 = bi0; bc->i1 = bi0; bc->w0 = 0.0; bc->w1 = 0.0;
        return;
    }
    double cov = (hi - lo) * inv_w;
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

static inline int interp_r2(const double *tab, int n_len, double t, double *out) {
    if (__builtin_expect(n_len <= 0 || t < -1.0 || t > (double)n_len, 0)) {
        out[0] = 0.0; out[1] = 0.0;
        return 0;
    }
    int n = n_len - 1;
    if (__builtin_expect(t >= 0.0 && t < (double)n, 1)) {
        int i = (int)t;
        double f = t - (double)i, f1 = 1.0 - f;
        const double *a0 = tab + (size_t)i * 2;
        const double *a1 = a0 + 2;
        out[0] = a0[0] * f1 + a1[0] * f;
        out[1] = a0[1] * f1 + a1[1] * f;
        return 1;
    }
    const double *a = (t <= 0.0) ? tab : (tab + (size_t)n * 2);
    out[0] = a[0]; out[1] = a[1];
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

/* Core real-TEB G evaluator given precomputed (r1, c1, s1) and (r2, c2, s2). */
static inline int eval_G_teb_core(const EstDataReal *E, double shift, double edge, double inv_edge,
                                  double r1, double c1, double s1,
                                  double r2, double c2, double s2,
                                  double *G) {
    int na = E->na, nlegs = E->nlegs, n_ent = E->n_ent, n_bands = E->n_bands;
    double t1 = r1 - shift, t2 = r2 - shift;
    double half_w = 0.5 * edge;

    BandCoef bc1_stk[MAX_STACK_BANDS], bc2_stk[MAX_STACK_BANDS];
    BandCoef *bc1 = (n_bands <= MAX_STACK_BANDS) ? bc1_stk : (BandCoef *)malloc((size_t)n_bands * sizeof(BandCoef));
    BandCoef *bc2 = (n_bands <= MAX_STACK_BANDS) ? bc2_stk : (BandCoef *)malloc((size_t)n_bands * sizeof(BandCoef));
    if (!bc1 || !bc2) {
        if (n_bands > MAX_STACK_BANDS) { free(bc1); free(bc2); }
        return -1;
    }
    unsigned int bm1 = 0u, bm2 = 0u;
    for (int b = 0; b < n_bands; b++) {
        int bi0 = E->band_i0[b], bi1 = E->band_i1[b];
        double lo_in = E->band_lo_in[b], hi_in = E->band_hi_in[b];
        calc_band_fast(bi0, bi1, lo_in, hi_in, t1, half_w, inv_edge, &bc1[b]);
        calc_band_fast(bi0, bi1, lo_in, hi_in, t2, half_w, inv_edge, &bc2[b]);
        unsigned int bit = (n_bands <= 32) ? (1u << b) : 1u;
        if (bc1[b].w0 != 0.0 || bc1[b].w1 != 0.0) bm1 |= bit;
        if (bc2[b].w0 != 0.0 || bc2[b].w1 != 0.0) bm2 |= bit;
    }
    if (!bm1 || !bm2) {
        if (n_bands > MAX_STACK_BANDS) { free(bc1); free(bc2); }
        return 0;
    }

    int wlen = nlegs * 2 * na;
    double W1_stk[MAX_STACK_LEGS * 6], W2_stk[MAX_STACK_LEGS * 6];
    double *W1 = (nlegs <= MAX_STACK_LEGS) ? W1_stk : (double *)malloc((size_t)wlen * sizeof(double));
    double *W2 = (nlegs <= MAX_STACK_LEGS) ? W2_stk : (double *)malloc((size_t)wlen * sizeof(double));
    if (!W1 || !W2) {
        if (nlegs > MAX_STACK_LEGS) { free(W1); free(W2); }
        if (n_bands > MAX_STACK_BANDS) { free(bc1); free(bc2); }
        return -1;
    }
    for (int k = 0; k < wlen; k++) { W1[k] = 0.0; W2[k] = 0.0; }

    for (int b = 0; b < n_bands; b++) {
        int e0 = E->band_off[b], e1 = E->band_off[b + 1];
        if (bc1[b].w0 != 0.0 || bc1[b].w1 != 0.0) {
            const double *ra = E->leg_w + (size_t)bc1[b].i0 * n_ent;
            const double *rb = E->leg_w + (size_t)bc1[b].i1 * n_ent;
            double w0 = bc1[b].w0, w1 = bc1[b].w1;
            for (int e = e0; e < e1; e++) W1[E->ent_slot[e]] = ra[e] * w0 + rb[e] * w1;
        }
        if (bc2[b].w0 != 0.0 || bc2[b].w1 != 0.0) {
            const double *ra = E->leg_w + (size_t)bc2[b].i0 * n_ent;
            const double *rb = E->leg_w + (size_t)bc2[b].i1 * n_ent;
            double w0 = bc2[b].w0, w1 = bc2[b].w1;
            for (int e = e0; e < e1; e++) W2[E->ent_slot[e]] = ra[e] * w0 + rb[e] * w1;
        }
    }

    int M = E->max_abs_s;
    double p1r[13], p1i[13], p2r[13], p2i[13];
    if (__builtin_expect(M <= 6, 1)) {
        p1r[M] = 1.0; p1i[M] = 0.0;
        p2r[M] = 1.0; p2i[M] = 0.0;
        if (M >= 1) {
            p1r[M + 1] = c1; p1i[M + 1] = s1; p1r[M - 1] = c1; p1i[M - 1] = -s1;
            p2r[M + 1] = c2; p2i[M + 1] = s2; p2r[M - 1] = c2; p2i[M - 1] = -s2;
            for (int k = 2; k <= M; k++) {
                double r1_ = p1r[M + k - 1] * c1 - p1i[M + k - 1] * s1;
                double i1_ = p1r[M + k - 1] * s1 + p1i[M + k - 1] * c1;
                p1r[M + k] = r1_; p1i[M + k] = i1_; p1r[M - k] = r1_; p1i[M - k] = -i1_;
                double r2_ = p2r[M + k - 1] * c2 - p2i[M + k - 1] * s2;
                double i2_ = p2r[M + k - 1] * s2 + p2i[M + k - 1] * c2;
                p2r[M + k] = r2_; p2i[M + k] = i2_; p2r[M - k] = r2_; p2i[M - k] = -i2_;
            }
        }
    }

    int nn = na * na;
    for (int k = 0; k < nn; k++) G[k] = 0.0;
    int any = 0;
    int stride = 2 * na;
    double complex e1c = c1 + I * s1, e2c = c2 + I * s2;

    for (int g = 0; g < E->ngroups; g++) {
        int uA = E->grp_A[g];
        int sA = E->leg_s[uA];
        int a_pure_real = (sA == 0 && !E->leg_has_im[uA]);
        int t0 = E->grp_off[g], t1_ = E->grp_off[g + 1];
        unsigned int mA = E->leg_bmask[uA];

        /* Direction 1: A at l1, B at l2 */
        if (bm1 & mA) {
            double zbr0 = 0.0, zbr1 = 0.0, zbr2 = 0.0;
            double zbi0 = 0.0, zbi1 = 0.0, zbi2 = 0.0;
            int hit = 0;
            for (int t = t0; t < t1_; t++) {
                int uB = E->term_B[t];
                if (!(bm2 & E->leg_bmask[uB])) continue;
                hit = 1;
                int sB = E->leg_s[uB];
                double ebr, ebi;
                if (__builtin_expect(M <= 6, 1)) { ebr = p2r[M + sB]; ebi = p2i[M + sB]; }
                else { double complex ep = cpow_int(e2c, sB); ebr = creal(ep); ebi = cimag(ep); }
                double hr = E->term_hr[t], hi = E->term_hi[t];
                double zr = hr * ebr - hi * ebi;
                double zi = hr * ebi + hi * ebr;
                const double *wr = W2 + uB * stride;
                if (!E->leg_has_im[uB]) {
                    if (na == 3) {
                        zbr0 += zr * wr[0]; zbr1 += zr * wr[1]; zbr2 += zr * wr[2];
                        if (!a_pure_real) { zbi0 += zi * wr[0]; zbi1 += zi * wr[1]; zbi2 += zi * wr[2]; }
                    } else if (na == 2) {
                        zbr0 += zr * wr[0]; zbr1 += zr * wr[1];
                        if (!a_pure_real) { zbi0 += zi * wr[0]; zbi1 += zi * wr[1]; }
                    } else {
                        zbr0 += zr * wr[0];
                        if (!a_pure_real) zbi0 += zi * wr[0];
                    }
                } else {
                    const double *wi = wr + na;
                    if (na == 3) {
                        zbr0 += zr * wr[0] - zi * wi[0]; zbi0 += zr * wi[0] + zi * wr[0];
                        zbr1 += zr * wr[1] - zi * wi[1]; zbi1 += zr * wi[1] + zi * wr[1];
                        zbr2 += zr * wr[2] - zi * wi[2]; zbi2 += zr * wi[2] + zi * wr[2];
                    } else if (na == 2) {
                        zbr0 += zr * wr[0] - zi * wi[0]; zbi0 += zr * wi[0] + zi * wr[0];
                        zbr1 += zr * wr[1] - zi * wi[1]; zbi1 += zr * wi[1] + zi * wr[1];
                    } else {
                        zbr0 += zr * wr[0] - zi * wi[0]; zbi0 += zr * wi[0] + zi * wr[0];
                    }
                }
            }
            if (hit) {
                any = 1;
                const double *wr = W1 + uA * stride;
                if (a_pure_real) {
                    if (na == 3) {
                        G[0] += wr[0] * zbr0; G[1] += wr[0] * zbr1; G[2] += wr[0] * zbr2;
                        G[3] += wr[1] * zbr0; G[4] += wr[1] * zbr1; G[5] += wr[1] * zbr2;
                        G[6] += wr[2] * zbr0; G[7] += wr[2] * zbr1; G[8] += wr[2] * zbr2;
                    } else if (na == 2) {
                        G[0] += wr[0] * zbr0; G[1] += wr[0] * zbr1;
                        G[2] += wr[1] * zbr0; G[3] += wr[1] * zbr1;
                    } else {
                        G[0] += wr[0] * zbr0;
                    }
                } else {
                    double ear, eai;
                    if (__builtin_expect(M <= 6, 1)) { ear = p1r[M + sA]; eai = p1i[M + sA]; }
                    else { double complex ep = cpow_int(e1c, sA); ear = creal(ep); eai = cimag(ep); }
                    const double *wi = wr + na;
                    if (na == 3) {
                        double ar0 = ear * wr[0] - eai * wi[0], ai0 = ear * wi[0] + eai * wr[0];
                        double ar1 = ear * wr[1] - eai * wi[1], ai1 = ear * wi[1] + eai * wr[1];
                        double ar2 = ear * wr[2] - eai * wi[2], ai2 = ear * wi[2] + eai * wr[2];
                        G[0] += ar0 * zbr0 - ai0 * zbi0; G[1] += ar0 * zbr1 - ai0 * zbi1; G[2] += ar0 * zbr2 - ai0 * zbi2;
                        G[3] += ar1 * zbr0 - ai1 * zbi0; G[4] += ar1 * zbr1 - ai1 * zbi1; G[5] += ar1 * zbr2 - ai1 * zbi2;
                        G[6] += ar2 * zbr0 - ai2 * zbi0; G[7] += ar2 * zbr1 - ai2 * zbi1; G[8] += ar2 * zbr2 - ai2 * zbi2;
                    } else if (na == 2) {
                        double ar0 = ear * wr[0] - eai * wi[0], ai0 = ear * wi[0] + eai * wr[0];
                        double ar1 = ear * wr[1] - eai * wi[1], ai1 = ear * wi[1] + eai * wr[1];
                        G[0] += ar0 * zbr0 - ai0 * zbi0; G[1] += ar0 * zbr1 - ai0 * zbi1;
                        G[2] += ar1 * zbr0 - ai1 * zbi0; G[3] += ar1 * zbr1 - ai1 * zbi1;
                    } else {
                        double ar0 = ear * wr[0] - eai * wi[0], ai0 = ear * wi[0] + eai * wr[0];
                        G[0] += ar0 * zbr0 - ai0 * zbi0;
                    }
                }
            }
        }

        /* Direction 2: A at l2, B at l1 (transposed) */
        if (bm2 & mA) {
            double zbr0 = 0.0, zbr1 = 0.0, zbr2 = 0.0;
            double zbi0 = 0.0, zbi1 = 0.0, zbi2 = 0.0;
            int hit = 0;
            for (int t = t0; t < t1_; t++) {
                int uB = E->term_B[t];
                if (!(bm1 & E->leg_bmask[uB])) continue;
                hit = 1;
                int sB = E->leg_s[uB];
                double ebr, ebi;
                if (__builtin_expect(M <= 6, 1)) { ebr = p1r[M + sB]; ebi = p1i[M + sB]; }
                else { double complex ep = cpow_int(e1c, sB); ebr = creal(ep); ebi = cimag(ep); }
                double hr = E->term_hr[t], hi = E->term_hi[t];
                double zr = hr * ebr - hi * ebi;
                double zi = hr * ebi + hi * ebr;
                const double *wr = W1 + uB * stride;
                if (!E->leg_has_im[uB]) {
                    if (na == 3) {
                        zbr0 += zr * wr[0]; zbr1 += zr * wr[1]; zbr2 += zr * wr[2];
                        if (!a_pure_real) { zbi0 += zi * wr[0]; zbi1 += zi * wr[1]; zbi2 += zi * wr[2]; }
                    } else if (na == 2) {
                        zbr0 += zr * wr[0]; zbr1 += zr * wr[1];
                        if (!a_pure_real) { zbi0 += zi * wr[0]; zbi1 += zi * wr[1]; }
                    } else {
                        zbr0 += zr * wr[0];
                        if (!a_pure_real) zbi0 += zi * wr[0];
                    }
                } else {
                    const double *wi = wr + na;
                    if (na == 3) {
                        zbr0 += zr * wr[0] - zi * wi[0]; zbi0 += zr * wi[0] + zi * wr[0];
                        zbr1 += zr * wr[1] - zi * wi[1]; zbi1 += zr * wi[1] + zi * wr[1];
                        zbr2 += zr * wr[2] - zi * wi[2]; zbi2 += zr * wi[2] + zi * wr[2];
                    } else if (na == 2) {
                        zbr0 += zr * wr[0] - zi * wi[0]; zbi0 += zr * wi[0] + zi * wr[0];
                        zbr1 += zr * wr[1] - zi * wi[1]; zbi1 += zr * wi[1] + zi * wr[1];
                    } else {
                        zbr0 += zr * wr[0] - zi * wi[0]; zbi0 += zr * wi[0] + zi * wr[0];
                    }
                }
            }
            if (hit) {
                any = 1;
                const double *wr = W2 + uA * stride;
                if (a_pure_real) {
                    if (na == 3) {
                        G[0] += zbr0 * wr[0]; G[1] += zbr0 * wr[1]; G[2] += zbr0 * wr[2];
                        G[3] += zbr1 * wr[0]; G[4] += zbr1 * wr[1]; G[5] += zbr1 * wr[2];
                        G[6] += zbr2 * wr[0]; G[7] += zbr2 * wr[1]; G[8] += zbr2 * wr[2];
                    } else if (na == 2) {
                        G[0] += zbr0 * wr[0]; G[1] += zbr0 * wr[1];
                        G[2] += zbr1 * wr[0]; G[3] += zbr1 * wr[1];
                    } else {
                        G[0] += zbr0 * wr[0];
                    }
                } else {
                    double ear, eai;
                    if (__builtin_expect(M <= 6, 1)) { ear = p2r[M + sA]; eai = p2i[M + sA]; }
                    else { double complex ep = cpow_int(e2c, sA); ear = creal(ep); eai = cimag(ep); }
                    const double *wi = wr + na;
                    if (na == 3) {
                        double ar0 = ear * wr[0] - eai * wi[0], ai0 = ear * wi[0] + eai * wr[0];
                        double ar1 = ear * wr[1] - eai * wi[1], ai1 = ear * wi[1] + eai * wr[1];
                        double ar2 = ear * wr[2] - eai * wi[2], ai2 = ear * wi[2] + eai * wr[2];
                        G[0] += zbr0 * ar0 - zbi0 * ai0; G[1] += zbr0 * ar1 - zbi0 * ai1; G[2] += zbr0 * ar2 - zbi0 * ai2;
                        G[3] += zbr1 * ar0 - zbi1 * ai0; G[4] += zbr1 * ar1 - zbi1 * ai1; G[5] += zbr1 * ar2 - zbi1 * ai2;
                        G[6] += zbr2 * ar0 - zbi2 * ai0; G[7] += zbr2 * ar1 - zbi2 * ai1; G[8] += zbr2 * ar2 - zbi2 * ai2;
                    } else if (na == 2) {
                        double ar0 = ear * wr[0] - eai * wi[0], ai0 = ear * wi[0] + eai * wr[0];
                        double ar1 = ear * wr[1] - eai * wi[1], ai1 = ear * wi[1] + eai * wr[1];
                        G[0] += zbr0 * ar0 - zbi0 * ai0; G[1] += zbr0 * ar1 - zbi0 * ai1;
                        G[2] += zbr1 * ar0 - zbi1 * ai0; G[3] += zbr1 * ar1 - zbi1 * ai1;
                    } else {
                        double ar0 = ear * wr[0] - eai * wi[0], ai0 = ear * wi[0] + eai * wr[0];
                        G[0] += zbr0 * ar0 - zbi0 * ai0;
                    }
                }
            }
        }
    }

    if (n_bands > MAX_STACK_BANDS) { free(bc1); free(bc2); }
    if (nlegs > MAX_STACK_LEGS) { free(W1); free(W2); }
    return any;
}

static inline int eval_G_teb_geom(const EstDataReal *E, double shift, double edge, double inv_edge,
                                  double l1x, double l1y, double l2x, double l2y,
                                  double *G, double *r1_out, double *r2_out,
                                  double *c1_out, double *s1_out, double *c2_out, double *s2_out) {
    if (E->nterms <= 0 || E->n_ent <= 0) return 0;
    double r1_2 = l1x * l1x + l1y * l1y;
    if (r1_2 < E->rmin2 || r1_2 > E->rmax2) return 0;
    double r2_2 = l2x * l2x + l2y * l2y;
    if (r2_2 < E->rmin2 || r2_2 > E->rmax2) return 0;

    double r1 = sqrt(r1_2), r2 = sqrt(r2_2);
    double c1 = 1.0, s1 = 0.0, c2 = 1.0, s2 = 0.0;
    if (r1 > 0.0) { double inv = 1.0 / r1; c1 = l1x * inv; s1 = l1y * inv; }
    if (r2 > 0.0) { double inv = 1.0 / r2; c2 = l2x * inv; s2 = l2y * inv; }
    if (r1_out) *r1_out = r1;
    if (r2_out) *r2_out = r2;
    if (c1_out) *c1_out = c1;
    if (s1_out) *s1_out = s1;
    if (c2_out) *c2_out = c2;
    if (s2_out) *s2_out = s2;

    return eval_G_teb_core(E, shift, edge, inv_edge, r1, c1, s1, r2, c2, s2, G);
}

/* First-order response f_TEB(v1, v2, field) in real arithmetic (na in {1, 2, 3}). */
static inline void eval_f_teb(const SpecDataReal *S,
                              double v1x, double v1y, double c1, double s1,
                              const double *Cg1, const double *Cp1, const double *Cl1,
                              double v2x, double v2y, double c2, double s2,
                              const double *Cg2, const double *Cp2, const double *Cl2,
                              int field, double *F) {
    int na = S->na;
    if (field == FIELD_SRC) {
        if (na == 3) {
            F[0] = 1.0; F[1] = 0.0; F[2] = 0.0;
            F[3] = 0.0; F[4] = 0.0; F[5] = 0.0;
            F[6] = 0.0; F[7] = 0.0; F[8] = 0.0;
        } else if (na == 1) {
            F[0] = 1.0;
        } else {
            F[0] = 0.0; F[1] = 0.0; F[2] = 0.0; F[3] = 0.0;
        }
        return;
    }

    double dc = c1 * c2 + s1 * s2;
    double ds = s1 * c2 - c1 * s2;
    double c = dc * dc - ds * ds;
    double s = 2.0 * ds * dc;

    if (field == FIELD_LENS || field == FIELD_CURL) {
        double Qx = v1x + v2x, Qy = v1y + v2y;
        if (field == FIELD_CURL) { double tmp = Qx; Qx = -Qy; Qy = tmp; }
        double d1 = Qx * v1x + Qy * v1y;
        double d2 = Qx * v2x + Qy * v2y;
        if (na == 3) {
            double tt1 = d1 * Cg1[0], ee1 = d1 * Cg1[1], bb1 = d1 * Cg1[2], te1 = d1 * Cg1[3];
            double tt2 = d2 * Cg2[0], ee2 = d2 * Cg2[1], bb2 = d2 * Cg2[2], te2 = d2 * Cg2[3];
            F[0] = tt1 + tt2;
            F[1] = c * te1 + te2;
            F[2] = s * te1;
            F[3] = te1 + c * te2;
            F[4] = c * (ee1 + ee2);
            F[5] = s * (ee1 + bb2);
            F[6] = -s * te2;
            F[7] = -s * (bb1 + ee2);
            F[8] = c * (bb1 + bb2);
            if (S->n_cp > 0) {
                double dp1 = Qx * (-v1y) + Qy * v1x;
                double dp2 = Qx * (-v2y) + Qy * v2x;
                double tb1 = dp1 * Cp1[0], eb1 = dp1 * Cp1[1];
                double tb2 = dp2 * Cp2[0], eb2 = dp2 * Cp2[1];
                F[1] += -s * tb1;
                F[2] += c * tb1 + tb2;
                F[3] += s * tb2;
                F[4] += s * (eb2 - eb1);
                F[5] += c * (eb1 + eb2);
                F[6] += tb1 + c * tb2;
                F[7] += c * (eb1 + eb2);
                F[8] += s * (eb1 - eb2);
            }
        } else if (na == 2) {
            double ee1 = d1 * Cg1[1], bb1 = d1 * Cg1[2];
            double ee2 = d2 * Cg2[1], bb2 = d2 * Cg2[2];
            F[0] = c * (ee1 + ee2);
            F[1] = s * (ee1 + bb2);
            F[2] = -s * (bb1 + ee2);
            F[3] = c * (bb1 + bb2);
            if (S->n_cp > 0) {
                double dp1 = Qx * (-v1y) + Qy * v1x;
                double dp2 = Qx * (-v2y) + Qy * v2x;
                double eb1 = dp1 * Cp1[1], eb2 = dp2 * Cp2[1];
                F[0] += s * (eb2 - eb1);
                F[1] += c * (eb1 + eb2);
                F[2] += c * (eb1 + eb2);
                F[3] += s * (eb1 - eb2);
            }
        } else {
            F[0] = d1 * Cg1[0] + d2 * Cg2[0];
        }
        return;
    }

    if (field == FIELD_AMP || field == FIELD_TAU) {
        double sg = (field == FIELD_AMP) ? 1.0 : -1.0;
        if (na == 3) {
            double tt1 = sg * Cl1[0], ee1 = sg * Cl1[1], bb1 = sg * Cl1[2], te1 = sg * Cl1[3];
            double tt2 = sg * Cl2[0], ee2 = sg * Cl2[1], bb2 = sg * Cl2[2], te2 = sg * Cl2[3];
            F[0] = tt1 + tt2;
            F[1] = c * te1 + te2;
            F[2] = s * te1;
            F[3] = te1 + c * te2;
            F[4] = c * (ee1 + ee2);
            F[5] = s * (ee1 + bb2);
            F[6] = -s * te2;
            F[7] = -s * (bb1 + ee2);
            F[8] = c * (bb1 + bb2);
        } else if (na == 2) {
            double ee1 = sg * Cl1[1], bb1 = sg * Cl1[2];
            double ee2 = sg * Cl2[1], bb2 = sg * Cl2[2];
            F[0] = c * (ee1 + ee2);
            F[1] = s * (ee1 + bb2);
            F[2] = -s * (bb1 + ee2);
            F[3] = c * (bb1 + bb2);
        } else {
            F[0] = sg * (Cl1[0] + Cl2[0]);
        }
        return;
    }

    /* FIELD_ROT */
    if (na == 3) {
        double ee1 = Cl1[1], bb1 = Cl1[2], te1 = Cl1[3];
        double ee2 = Cl2[1], bb2 = Cl2[2], te2 = Cl2[3];
        F[0] = 0.0;
        F[1] = -2.0 * s * te1;
        F[2] = 2.0 * c * te1;
        F[3] = 2.0 * s * te2;
        F[4] = -2.0 * s * (ee1 - ee2);
        F[5] = 2.0 * c * (ee1 - bb2);
        F[6] = 2.0 * c * te2;
        F[7] = 2.0 * c * (ee2 - bb1);
        F[8] = 2.0 * s * (bb2 - bb1);
    } else if (na == 2) {
        double ee1 = Cl1[1], bb1 = Cl1[2];
        double ee2 = Cl2[1], bb2 = Cl2[2];
        F[0] = -2.0 * s * (ee1 - ee2);
        F[1] = 2.0 * c * (ee1 - bb2);
        F[2] = 2.0 * c * (ee2 - bb1);
        F[3] = 2.0 * s * (bb2 - bb1);
    } else {
        F[0] = 0.0;
    }
}

/* Rotate na x na real matrix G -> Ge = R(-a1) @ G @ R(a3) and pack 6 symmetric contraction coefficients
   h = [Ge00, Ge11+Ge22, Ge11-Ge22, Ge12+Ge21, Ge01+Ge10, Ge02+Ge20]. */
static inline void pack_rot_ge(int na, const double *G, double c2_1, double s2_1,
                               double c2_3, double s2_3, double *h) {
    if (na == 3) {
        double t00 = G[0], t01 = G[1], t02 = G[2];
        double t10 = c2_1 * G[3] - s2_1 * G[6];
        double t11 = c2_1 * G[4] - s2_1 * G[7];
        double t12 = c2_1 * G[5] - s2_1 * G[8];
        double t20 = s2_1 * G[3] + c2_1 * G[6];
        double t21 = s2_1 * G[4] + c2_1 * G[7];
        double t22 = s2_1 * G[5] + c2_1 * G[8];

        double e01 = t01 * c2_3 - t02 * s2_3;
        double e02 = t01 * s2_3 + t02 * c2_3;
        double e11 = t11 * c2_3 - t12 * s2_3;
        double e12 = t11 * s2_3 + t12 * c2_3;
        double e21 = t21 * c2_3 - t22 * s2_3;
        double e22 = t21 * s2_3 + t22 * c2_3;

        h[0] = t00;
        h[1] = e11 + e22;
        h[2] = e11 - e22;
        h[3] = e12 + e21;
        h[4] = e01 + t10;
        h[5] = e02 + t20;
    } else if (na == 2) {
        double t11 = c2_1 * G[0] - s2_1 * G[2];
        double t12 = c2_1 * G[1] - s2_1 * G[3];
        double t21 = s2_1 * G[0] + c2_1 * G[2];
        double t22 = s2_1 * G[1] + c2_1 * G[3];
        double e11 = t11 * c2_3 - t12 * s2_3;
        double e12 = t11 * s2_3 + t12 * c2_3;
        double e21 = t21 * c2_3 - t22 * s2_3;
        double e22 = t21 * s2_3 + t22 * c2_3;
        h[0] = 0.0;
        h[1] = e11 + e22;
        h[2] = e11 - e22;
        h[3] = e12 + e21;
        h[4] = 0.0;
        h[5] = 0.0;
    } else {
        h[0] = G[0];
        h[1] = 0.0; h[2] = 0.0; h[3] = 0.0; h[4] = 0.0; h[5] = 0.0;
    }
}

/* Evaluate scalar contraction h : (sg * R(-ap) H(p; v1, v2) R(ap)) for a single momentum p. */
static inline double dot_f2_p_grad(const SpecDataReal *S, int na, const double *h,
                                   double px, double py, double max_p2,
                                   double v1x, double v1y, double v2x, double v2y, double sg) {
    double r2 = px * px + py * py;
    if (r2 == 0.0 || r2 > max_p2) return 0.0;
    double fac = sg * (v1x * px + v1y * py) * (v2x * px + v2y * py);
    if (fac == 0.0) return 0.0;
    double rp = sqrt(r2);
    double C[4];
    if (!interp_r4(S->Cg_sd, S->n_cg, rp - S->shift, C)) return 0.0;
    if (na == 1) return fac * h[0] * C[0];
    double inv_r2 = 1.0 / r2;
    double c2 = (px * px - py * py) * inv_r2;
    double s2 = (2.0 * px * py) * inv_r2;
    double c4 = c2 * c2 - s2 * s2;
    double s4 = 2.0 * c2 * s2;
    if (na == 2) return fac * (h[1] * C[1] + (h[2] * c4 + h[3] * s4) * C[2]);
    return fac * (h[0] * C[0] + h[1] * C[1] + (h[2] * c4 + h[3] * s4) * C[2] + (h[4] * c2 + h[5] * s2) * C[3]);
}

static inline double dot_f2_p_exact(const SpecDataReal *S, int na, const double *h,
                                    double px, double py, double max_p2,
                                    double v1x, double v1y, double v2x, double v2y, double sg) {
    double r2 = px * px + py * py;
    if (r2 == 0.0 || r2 > max_p2) return 0.0;
    double rp = sqrt(r2);
    double H[10];
    if (!interp_r10(S->Ht_teb, S->n_ht, rp - S->shift, H)) return 0.0;
    double d1 = px * v1x + py * v1y, x1 = px * v1y - py * v1x;
    double d2 = px * v2x + py * v2y, x2 = px * v2y - py * v2x;
    double a00 = sg * (d1 * d2);
    double a01 = sg * (d1 * x2 + x1 * d2);
    double a11 = sg * (x1 * x2);
    if (na == 1) return h[0] * (a00 * H[0] + a11 * H[4]);
    double inv_r2 = 1.0 / r2;
    double c2 = (px * px - py * py) * inv_r2;
    double s2 = (2.0 * px * py) * inv_r2;
    double c4 = c2 * c2 - s2 * s2;
    double s4 = 2.0 * c2 * s2;
    double m_S  = a00 * H[1] + a11 * H[5];
    double m_D  = a00 * H[2] + a11 * H[6];
    double m_EB = a01 * H[9];
    if (na == 2) return h[1] * m_S + (h[2] * c4 + h[3] * s4) * m_D + (-h[2] * s4 + h[3] * c4) * m_EB;
    double m_TT = a00 * H[0] + a11 * H[4];
    double m_TE = a00 * H[3] + a11 * H[7];
    double m_TB = a01 * H[8];
    return h[0] * m_TT + h[1] * m_S
         + (h[2] * c4 + h[3] * s4) * m_D + (-h[2] * s4 + h[3] * c4) * m_EB
         + (h[4] * c2 + h[5] * s2) * m_TE + (-h[4] * s2 + h[5] * c2) * m_TB;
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

int eval_G_grid_real_c(int nl, const double *lv, const double *w, double Lx, double Ly,
                        double shift, double edge, const EstDataReal *E,
                        double *G_out, int *nz_mask, int nthreads) {
    int status = 0;
    int nn = E->na * E->na;
    double inv_edge = 1.0 / edge;
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nl > 256) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double *Ga = G_out + (size_t)a * nn;
        int ok = eval_G_teb_geom(E, shift, edge, inv_edge, lx, ly, Lx - lx, Ly - ly, Ga,
                                 NULL, NULL, NULL, NULL, NULL, NULL);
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

int r2u_single_real_c(int nl, const double *lv, const double *w, double L1x, double L1y,
                       double q1x, double q1y, double q3x, double q3y, int k1, int k2,
                       const EstDataReal *Ex, const SpecDataReal *S,
                       double *out_re, int nthreads) {
    int status = 0;
    int na = S->na;
    double v1x = (k1 == FIELD_LENS) ? q1x : -q1y;
    double v1y = (k1 == FIELD_LENS) ? q1y : q1x;
    double v2x = (k2 == FIELD_LENS) ? q3x : -q3y;
    double v2y = (k2 == FIELD_LENS) ? q3y : q3x;
    int n_tab = (S->n_ht <= 0) ? S->n_cg : S->n_ht;
    double max_p = (double)n_tab + S->shift + 1e-9;
    double max_p2 = max_p * max_p;
    double sr = 0.0;

    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double lpx = L1x - lx, lpy = L1y - ly;
        double rl, rlp, cl, sl, clp, slp, G[9];
        EVAL_OR_SKIP(eval_G_teb_geom(Ex, S->shift, S->edge, S->inv_edge, lx, ly, lpx, lpy, G, &rl, &rlp, &cl, &sl, &clp, &slp));
        double c2_1 = cl * cl - sl * sl, s2_1 = 2.0 * cl * sl;
        double c2_3 = clp * clp - slp * slp, s2_3 = 2.0 * clp * slp;
        double h[6];
        pack_rot_ge(na, G, c2_1, s2_1, c2_3, s2_3, h);
        double s_;
        if (S->n_ht <= 0) {
            s_ = dot_f2_p_grad(S, na, h, lx, ly, max_p2, v1x, v1y, v2x, v2y, 1.0)
               + dot_f2_p_grad(S, na, h, lx - q1x, ly - q1y, max_p2, v1x, v1y, v2x, v2y, -1.0)
               + dot_f2_p_grad(S, na, h, lx - q3x, ly - q3y, max_p2, v1x, v1y, v2x, v2y, -1.0)
               + dot_f2_p_grad(S, na, h, -lpx, -lpy, max_p2, v1x, v1y, v2x, v2y, 1.0);
        } else {
            s_ = dot_f2_p_exact(S, na, h, lx, ly, max_p2, v1x, v1y, v2x, v2y, 1.0)
               + dot_f2_p_exact(S, na, h, lx - q1x, ly - q1y, max_p2, v1x, v1y, v2x, v2y, -1.0)
               + dot_f2_p_exact(S, na, h, lx - q3x, ly - q3y, max_p2, v1x, v1y, v2x, v2y, -1.0)
               + dot_f2_p_exact(S, na, h, -lpx, -lpy, max_p2, v1x, v1y, v2x, v2y, 1.0);
        }
        sr += s_ * w[a];
    }
    *out_re = sr;
    return status;
}

int r2u_real_c(int nl, const double *lv, const double *Gw, double L1x, double L1y,
                int nq, const double *q1v, const double *q3v, int k1, int k2,
                const SpecDataReal *S, double *out, int nthreads) {
    if (nl <= 0 || nq <= 0) return 0;
    int na = S->na, nn = na * na;
    double M00 = 0.0, M01 = 0.0, M11 = 0.0;
    /* Pack rotated Geff in 6 SoA arrays + lx, ly for cache-friendly inner loop over a */
    double *buf = (double *)malloc((size_t)nl * 8 * sizeof(double));
    if (!buf) return 1;
    double *lx_a = buf;
    double *ly_a = buf + nl;
    double *g0_a = buf + (size_t)2 * nl;
    double *g1_a = buf + (size_t)3 * nl;
    double *g2_a = buf + (size_t)4 * nl;
    double *g3_a = buf + (size_t)5 * nl;
    double *g4_a = buf + (size_t)6 * nl;
    double *g5_a = buf + (size_t)7 * nl;

    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nl > 256) reduction(+:M00,M01,M11)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double l3x = lx - L1x, l3y = ly - L1y;
        lx_a[a] = lx; ly_a[a] = ly;
        double rl2 = lx * lx + ly * ly, r32 = l3x * l3x + l3y * l3y;
        double c2_1 = 1.0, s2_1 = 0.0, c2_3 = 1.0, s2_3 = 0.0;
        if (rl2 > 0.0) { double inv = 1.0 / rl2; c2_1 = (lx * lx - ly * ly) * inv; s2_1 = 2.0 * lx * ly * inv; }
        if (r32 > 0.0) { double inv = 1.0 / r32; c2_3 = (l3x * l3x - l3y * l3y) * inv; s2_3 = 2.0 * l3x * l3y * inv; }
        double h[6];
        pack_rot_ge(na, Gw + (size_t)a * nn, c2_1, s2_1, c2_3, s2_3, h);
        g0_a[a] = h[0]; g1_a[a] = h[1]; g2_a[a] = h[2]; g3_a[a] = h[3]; g4_a[a] = h[4]; g5_a[a] = h[5];

        double ps[2][2] = {{lx, ly}, {l3x, l3y}};
        double r2s[2] = {rl2, r32};
        double c2s[2] = {c2_1, c2_3};
        double s2s[2] = {s2_1, s2_3};
        for (int sidx = 0; sidx < 2; sidx++) {
            double r2 = r2s[sidx];
            if (r2 == 0.0) continue;
            double px = ps[sidx][0], py = ps[sidx][1];
            double rp = sqrt(r2);
            double c2 = c2s[sidx], s2 = s2s[sidx];
            double c4 = c2 * c2 - s2 * s2, s4 = 2.0 * c2 * s2;
            if (S->n_ht <= 0) {
                double C[4];
                if (!interp_r4(S->Cg_sd, S->n_cg, rp - S->shift, C)) continue;
                double sc;
                if (na == 3)
                    sc = h[0] * C[0] + h[1] * C[1] + (h[2] * c4 + h[3] * s4) * C[2] + (h[4] * c2 + h[5] * s2) * C[3];
                else if (na == 2)
                    sc = h[1] * C[1] + (h[2] * c4 + h[3] * s4) * C[2];
                else
                    sc = h[0] * C[0];
                M00 += sc * (px * px);
                M01 += sc * (px * py);
                M11 += sc * (py * py);
            } else {
                double H[10];
                if (!interp_r10(S->Ht_teb, S->n_ht, rp - S->shift, H)) continue;
                double T00, T01, T11;
                if (na == 3) {
                    T00 = h[0] * H[0] + h[1] * H[1] + (h[2] * c4 + h[3] * s4) * H[2] + (h[4] * c2 + h[5] * s2) * H[3];
                    T11 = h[0] * H[4] + h[1] * H[5] + (h[2] * c4 + h[3] * s4) * H[6] + (h[4] * c2 + h[5] * s2) * H[7];
                    T01 = (-h[2] * s4 + h[3] * c4) * H[9] + (-h[4] * s2 + h[5] * c2) * H[8];
                } else if (na == 2) {
                    T00 = h[1] * H[1] + (h[2] * c4 + h[3] * s4) * H[2];
                    T11 = h[1] * H[5] + (h[2] * c4 + h[3] * s4) * H[6];
                    T01 = (-h[2] * s4 + h[3] * c4) * H[9];
                } else {
                    T00 = h[0] * H[0]; T11 = h[0] * H[4]; T01 = 0.0;
                }
                double cc = px * px, ss = py * py, cs = px * py;
                M00 += cc * T00 - 2.0 * cs * T01 + ss * T11;
                M11 += ss * T00 + 2.0 * cs * T01 + cc * T11;
                M01 += cs * (T00 - T11) + (cc - ss) * T01;
            }
        }
    }

    int is_exact = (S->n_ht > 0);

    if (nq >= 4) {
        #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
        for (int q = 0; q < nq; q++) {
            double q1x = q1v[2 * q], q1y = q1v[2 * q + 1];
            double q3x = q3v[2 * q], q3y = q3v[2 * q + 1];
            double v1x = (k1 == FIELD_LENS) ? q1x : -q1y;
            double v1y = (k1 == FIELD_LENS) ? q1y : q1x;
            double v2x = (k2 == FIELD_LENS) ? q3x : -q3y;
            double v2y = (k2 == FIELD_LENS) ? q3y : q3x;
            double tot = (v1x * v2x) * M00 + (v1x * v2y + v1y * v2x) * M01 + (v1y * v2y) * M11;
            if (!is_exact) {
                tot += r2u_sum_p_grad_simd(nl, na, lx_a, ly_a, g0_a, g1_a, g2_a, g3_a, g4_a, g5_a,
                                           q1x, q1y, v1x, v1y, v2x, v2y, S->shift, S->n_cg, S->Cg_sd_soa)
                     + r2u_sum_p_grad_simd(nl, na, lx_a, ly_a, g0_a, g1_a, g2_a, g3_a, g4_a, g5_a,
                                           q3x, q3y, v1x, v1y, v2x, v2y, S->shift, S->n_cg, S->Cg_sd_soa);
            } else {
                tot += r2u_sum_p_exact_simd(nl, na, lx_a, ly_a, g0_a, g1_a, g2_a, g3_a, g4_a, g5_a,
                                            q1x, q1y, v1x, v1y, v2x, v2y, S->shift, S->n_ht, S->Ht_teb_soa)
                     + r2u_sum_p_exact_simd(nl, na, lx_a, ly_a, g0_a, g1_a, g2_a, g3_a, g4_a, g5_a,
                                            q3x, q3y, v1x, v1y, v2x, v2y, S->shift, S->n_ht, S->Ht_teb_soa);
            }
            out[q] = tot;
        }
    } else {
        int n_tab = is_exact ? S->n_ht : S->n_cg;
        double max_p = (double)n_tab + S->shift + 1e-9;
        double max_p2 = max_p * max_p;
        for (int q = 0; q < nq; q++) {
            double q1x = q1v[2 * q], q1y = q1v[2 * q + 1];
            double q3x = q3v[2 * q], q3y = q3v[2 * q + 1];
            double v1x = (k1 == FIELD_LENS) ? q1x : -q1y;
            double v1y = (k1 == FIELD_LENS) ? q1y : q1x;
            double v2x = (k2 == FIELD_LENS) ? q3x : -q3y;
            double v2y = (k2 == FIELD_LENS) ? q3y : q3x;
            double sr = 0.0;
            #pragma omp parallel for schedule(static) num_threads(nthreads) if(nl > 256) reduction(+:sr)
            for (int a = 0; a < nl; a++) {
                double lx = lx_a[a], ly = ly_a[a];
                double h[6] = {g0_a[a], g1_a[a], g2_a[a], g3_a[a], g4_a[a], g5_a[a]};
                if (!is_exact) {
                    sr += dot_f2_p_grad(S, na, h, lx - q1x, ly - q1y, max_p2, v1x, v1y, v2x, v2y, -1.0)
                        + dot_f2_p_grad(S, na, h, lx - q3x, ly - q3y, max_p2, v1x, v1y, v2x, v2y, -1.0);
                } else {
                    sr += dot_f2_p_exact(S, na, h, lx - q1x, ly - q1y, max_p2, v1x, v1y, v2x, v2y, -1.0)
                        + dot_f2_p_exact(S, na, h, lx - q3x, ly - q3y, max_p2, v1x, v1y, v2x, v2y, -1.0);
                }
            }
            out[q] = (v1x * v2x) * M00 + (v1x * v2y + v1y * v2x) * M01 + (v1y * v2y) * M11 + sr;
        }
    }
    free(buf);
    return 0;
}

int su_real_c(int nl, const double *lv, const double *w, double L1x, double L1y, double L2x, double L2y,
               int field, const EstDataReal *Ex, const EstDataReal *Ey, const SpecDataReal *S,
               double *out_re, int nthreads) {
    int status = 0;
    int na = S->na;
    int need_cg = (field == FIELD_LENS || field == FIELD_CURL);
    int need_cl = (field == FIELD_AMP || field == FIELD_TAU || field == FIELD_ROT);
    double sr = 0.0;

    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double l1mx = L1x - lx, l1my = L1y - ly;
        double l2px = L2x + lx, l2py = L2y + ly;
        double l2p2 = l2px * l2px + l2py * l2py;
        if (l2p2 < Ey->rmin2 || l2p2 > Ey->rmax2) continue;
        double rl, r1m, c_l, s_l, c_1m, s_1m;
        double Gx[9], Gy[9];
        EVAL_OR_SKIP(eval_G_teb_geom(Ex, S->shift, S->edge, S->inv_edge, lx, ly, l1mx, l1my, Gx,
                             &rl, &r1m, &c_l, &s_l, &c_1m, &s_1m));
        double r2p = sqrt(l2p2);
        double c_2p = 1.0, s_2p = 0.0;
        if (r2p > 0.0) { double inv = 1.0 / r2p; c_2p = l2px * inv; s_2p = l2py * inv; }
        double c_ml = (rl > 0.0) ? -c_l : 1.0, s_ml = (rl > 0.0) ? -s_l : 0.0;
        if (rl * rl < Ey->rmin2 || rl * rl > Ey->rmax2) continue;
        EVAL_OR_SKIP(eval_G_teb_core(Ey, S->shift, S->edge, S->inv_edge, rl, c_ml, s_ml, r2p, c_2p, s_2p, Gy));

        double Ct[4], Cg1[4], Cg2[4], Cp1[2], Cp2[2], Cl1[4], Cl2[4], F[9];
        interp_r4(S->Ct_teb, S->n_ct, rl - S->shift, Ct);
        if (need_cg) {
            interp_r4(S->Cg_teb, S->n_cg, r1m - S->shift, Cg1);
            interp_r4(S->Cg_teb, S->n_cg, r2p - S->shift, Cg2);
            if (S->n_cp > 0) {
                interp_r2(S->Cp_teb, S->n_cp, r1m - S->shift, Cp1);
                interp_r2(S->Cp_teb, S->n_cp, r2p - S->shift, Cp2);
            }
        } else if (need_cl) {
            interp_r4(S->Cl_teb, S->n_cl, r1m - S->shift, Cl1);
            interp_r4(S->Cl_teb, S->n_cl, r2p - S->shift, Cl2);
        }
        eval_f_teb(S, l1mx, l1my, c_1m, s_1m, Cg1, Cp1, Cl1,
                   l2px, l2py, c_2p, s_2p, Cg2, Cp2, Cl2, field, F);

        double s_ = 0.0;
        if (na == 3) {
            /* T1[j, p] = sum_i Gx[i, j] * C[i, p] where C = [[TT,TE,0],[TE,EE,0],[0,0,BB]] */
            double tt = Ct[0], ee = Ct[1], bb = Ct[2], te = Ct[3];
            for (int j = 0; j < 3; j++) {
                double t0 = Gx[j] * tt + Gx[3 + j] * te;
                double t1 = Gx[j] * te + Gx[3 + j] * ee;
                double t2 = Gx[6 + j] * bb;
                s_ += (t0 * Gy[0] + t1 * Gy[3] + t2 * Gy[6]) * F[j * 3 + 0]
                    + (t0 * Gy[1] + t1 * Gy[4] + t2 * Gy[7]) * F[j * 3 + 1]
                    + (t0 * Gy[2] + t1 * Gy[5] + t2 * Gy[8]) * F[j * 3 + 2];
            }
        } else if (na == 2) {
            double ee = Ct[1], bb = Ct[2];
            for (int j = 0; j < 2; j++) {
                double t0 = Gx[j] * ee, t1 = Gx[2 + j] * bb;
                s_ += (t0 * Gy[0] + t1 * Gy[2]) * F[j * 2 + 0]
                    + (t0 * Gy[1] + t1 * Gy[3]) * F[j * 2 + 1];
            }
        } else {
            s_ = Gx[0] * Ct[0] * Gy[0] * F[0];
        }
        sr += 4.0 * w[a] * s_;
    }
    *out_re = sr;
    return status;
}

int t0u_real_c(int nl, const double *lv, const double *w, double L1x, double L1y, double L2x, double L2y,
                const EstDataReal *Ex, const EstDataReal *Ey, const EstDataReal *Ez, const SpecDataReal *S,
                double *out_re, int nthreads) {
    int status = 0;
    int na = S->na;
    double sr = 0.0;

    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double l1mx = L1x - lx, l1my = L1y - ly;
        double l2px = L2x + lx, l2py = L2y + ly;
        double l2p2 = l2px * l2px + l2py * l2py;
        if (l2p2 < Ey->rmin2 || l2p2 > Ey->rmax2 || l2p2 < Ez->rmin2 || l2p2 > Ez->rmax2) continue;
        double rl, r1m, c_l, s_l, c_1m, s_1m;
        double Gx[9], Gy[9], Gz[9];
        EVAL_OR_SKIP(eval_G_teb_geom(Ex, S->shift, S->edge, S->inv_edge, lx, ly, l1mx, l1my, Gx,
                             &rl, &r1m, &c_l, &s_l, &c_1m, &s_1m));
        double rl2 = rl * rl, r1m2 = r1m * r1m;
        if (rl2 < Ey->rmin2 || rl2 > Ey->rmax2 || r1m2 < Ez->rmin2 || r1m2 > Ez->rmax2) continue;
        double r2p = sqrt(l2p2);
        double c_2p = 1.0, s_2p = 0.0;
        if (r2p > 0.0) { double inv = 1.0 / r2p; c_2p = l2px * inv; s_2p = l2py * inv; }
        double c_ml = (rl > 0.0) ? -c_l : 1.0, s_ml = (rl > 0.0) ? -s_l : 0.0;
        EVAL_OR_SKIP(eval_G_teb_core(Ey, S->shift, S->edge, S->inv_edge, rl, c_ml, s_ml, r2p, c_2p, s_2p, Gy));
        double c_m2p = (r2p > 0.0) ? -c_2p : 1.0, s_m2p = (r2p > 0.0) ? -s_2p : 0.0;
        double c_m1m = (r1m > 0.0) ? -c_1m : 1.0, s_m1m = (r1m > 0.0) ? -s_1m : 0.0;
        EVAL_OR_SKIP(eval_G_teb_core(Ez, S->shift, S->edge, S->inv_edge, r2p, c_m2p, s_m2p, r1m, c_m1m, s_m1m, Gz));

        double C1[4], C2[4], C3[4];
        interp_r4(S->Ct_teb, S->n_ct, rl - S->shift, C1);
        interp_r4(S->Ct_teb, S->n_ct, r2p - S->shift, C2);
        interp_r4(S->Ct_teb, S->n_ct, r1m - S->shift, C3);

        double s_ = 0.0;
        if (na == 3) {
            /* Tr[Gx^T C1 Gy C2 Gz C3] */
            double A[9], B[9];
            double tt1 = C1[0], ee1 = C1[1], bb1 = C1[2], te1 = C1[3];
            for (int j = 0; j < 3; j++) {
                double t0 = Gx[j] * tt1 + Gx[3 + j] * te1;
                double t1 = Gx[j] * te1 + Gx[3 + j] * ee1;
                double t2 = Gx[6 + j] * bb1;
                B[j * 3 + 0] = t0 * Gy[0] + t1 * Gy[3] + t2 * Gy[6];
                B[j * 3 + 1] = t0 * Gy[1] + t1 * Gy[4] + t2 * Gy[7];
                B[j * 3 + 2] = t0 * Gy[2] + t1 * Gy[5] + t2 * Gy[8];
            }
            double tt2 = C2[0], ee2 = C2[1], bb2 = C2[2], te2 = C2[3];
            for (int j = 0; j < 3; j++) {
                double t0 = B[j * 3 + 0] * tt2 + B[j * 3 + 1] * te2;
                double t1 = B[j * 3 + 0] * te2 + B[j * 3 + 1] * ee2;
                double t2 = B[j * 3 + 2] * bb2;
                A[j * 3 + 0] = t0 * Gz[0] + t1 * Gz[3] + t2 * Gz[6];
                A[j * 3 + 1] = t0 * Gz[1] + t1 * Gz[4] + t2 * Gz[7];
                A[j * 3 + 2] = t0 * Gz[2] + t1 * Gz[5] + t2 * Gz[8];
            }
            s_ = A[0] * C3[0] + (A[1] + A[3]) * C3[3] + A[4] * C3[1] + A[8] * C3[2];
        } else if (na == 2) {
            double ee1 = C1[1], bb1 = C1[2], ee2 = C2[1], bb2 = C2[2], ee3 = C3[1], bb3 = C3[2];
            double B00 = Gx[0] * ee1 * Gy[0] + Gx[2] * bb1 * Gy[2];
            double B01 = Gx[0] * ee1 * Gy[1] + Gx[2] * bb1 * Gy[3];
            double B10 = Gx[1] * ee1 * Gy[0] + Gx[3] * bb1 * Gy[2];
            double B11 = Gx[1] * ee1 * Gy[1] + Gx[3] * bb1 * Gy[3];
            double A00 = B00 * ee2 * Gz[0] + B01 * bb2 * Gz[2];
            double A11 = B10 * ee2 * Gz[1] + B11 * bb2 * Gz[3];
            s_ = A00 * ee3 + A11 * bb3;
        } else {
            s_ = Gx[0] * C1[0] * Gy[0] * C2[0] * Gz[0] * C3[0];
        }
        sr += 8.0 * w[a] * s_;
    }
    *out_re = sr;
    return status;
}

int pair_loops_real_c(int nl, const double *lv, const double *Gw, double L1x, double L1y,
                       double L2x, double L2y, int nq, const double *qv,
                       int kind0, int kind1, const EstDataReal *Ey, const SpecDataReal *S,
                       double *K_out, double *S_out, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;
    double L3x = -L1x - L2x, L3y = -L1y - L2y;
    int need_cl_0 = (kind0 == FIELD_AMP || kind0 == FIELD_TAU || kind0 == FIELD_ROT);
    int need_cg_1 = (kind1 == FIELD_LENS || kind1 == FIELD_CURL || S->n_ht <= 0);
    int need_cl_1 = (kind1 == FIELD_AMP || kind1 == FIELD_TAU || kind1 == FIELD_ROT);
    int is_exact = (S->n_ht > 0);
    int n_tab = is_exact ? S->n_ht : S->n_cg;
    double max_p = (double)n_tab + S->shift + 1e-9;
    double max_p2 = max_p * max_p;

    for (int k = 0; k < nq; k++) { K_out[k] = 0.0; S_out[k] = 0.0; }

    #pragma omp parallel num_threads(nthreads) reduction(|:status)
    {
        double *Kt = (double *)calloc((size_t)nq + 1, sizeof(double));
        double *St = (double *)calloc((size_t)nq + 1, sizeof(double));
        if (!Kt || !St) status = 1;

        #pragma omp for schedule(dynamic, 16)
        for (int a = 0; a < nl; a++) {
            if (status) continue;
            double lax = lv[2 * a], lay = lv[2 * a + 1];
            double l1mx = L1x - lax, l1my = L1y - lay;
            const double *Gx = Gw + (size_t)a * nn;

            double r_la = norm2d(lax, lay), r_l1m = norm2d(l1mx, l1my);
            double c_la = 1.0, s_la = 0.0, c_l1m = 1.0, s_l1m = 0.0;
            if (r_la > 0.0) { double inv = 1.0 / r_la; c_la = lax * inv; s_la = lay * inv; }
            if (r_l1m > 0.0) { double inv = 1.0 / r_l1m; c_l1m = l1mx * inv; s_l1m = l1my * inv; }
            double c2_la = c_la * c_la - s_la * s_la, s2_la = 2.0 * c_la * s_la;

            double Cg_la[4], Cp_la[2], Cl_la[4], Cg_l1m[4], Cp_l1m[2], Cl_l1m[4];
            interp_r4(S->Cg_teb, S->n_cg, r_l1m - S->shift, Cg_l1m);
            if (S->n_cp > 0) interp_r2(S->Cp_teb, S->n_cp, r_l1m - S->shift, Cp_l1m);
            if (need_cl_0) interp_r4(S->Cl_teb, S->n_cl, r_l1m - S->shift, Cl_l1m);
            if (need_cg_1) {
                interp_r4(S->Cg_teb, S->n_cg, r_la - S->shift, Cg_la);
                if (S->n_cp > 0) interp_r2(S->Cp_teb, S->n_cp, r_la - S->shift, Cp_la);
            }
            if (need_cl_1) interp_r4(S->Cl_teb, S->n_cl, r_la - S->shift, Cl_la);

            /* Hoist BOTH fixed-p terms of f2 (p_s0 = -L3 - la, p_s01 = -la) combined into Mx_fix, My_fix! */
            double Mx_fix[6] = {0, 0, 0, 0, 0, 0};
            double My_fix[6] = {0, 0, 0, 0, 0, 0};
            accum_fixed_qlinear(S, -L3x - lax, -L3y - lay, L3x, L3y, -1.0, Mx_fix, My_fix);
            accum_fixed_qlinear(S, -lax, -lay, L3x, L3y, 1.0, Mx_fix, My_fix);

            for (int q = 0; q < nq; q++) {
                double qx = qv[2 * q], qy = qv[2 * q + 1];
                double lbx = qx - l1mx, lby = qy - l1my;
                double l2mx = L2x - lbx, l2my = L2y - lby;
                double r_lb, r_l2m, c_lb, s_lb, c_l2m, s_l2m, Gy[9];
                EVAL_OR_SKIP(eval_G_teb_geom(Ey, S->shift, S->edge, S->inv_edge, lbx, lby, l2mx, l2my, Gy,
                                     &r_lb, &r_l2m, &c_lb, &s_lb, &c_l2m, &s_l2m));

                double Cg_lb[4], Cp_lb[2], Cl_lb[4], Cg_l2m[4], Cp_l2m[2], Cl_l2m[4];
                interp_r4(S->Cg_teb, S->n_cg, r_lb - S->shift, Cg_lb);
                if (S->n_cp > 0) interp_r2(S->Cp_teb, S->n_cp, r_lb - S->shift, Cp_lb);
                if (need_cl_0) interp_r4(S->Cl_teb, S->n_cl, r_lb - S->shift, Cl_lb);
                if (need_cg_1) {
                    interp_r4(S->Cg_teb, S->n_cg, r_l2m - S->shift, Cg_l2m);
                    if (S->n_cp > 0) interp_r2(S->Cp_teb, S->n_cp, r_l2m - S->shift, Cp_l2m);
                }
                if (need_cl_1) interp_r4(S->Cl_teb, S->n_cl, r_l2m - S->shift, Cl_l2m);

                double F1[9], H[9], F2[9];
                eval_f_teb(S, l1mx, l1my, c_l1m, s_l1m, Cg_l1m, Cp_l1m, Cl_l1m,
                           lbx, lby, c_lb, s_lb, Cg_lb, Cp_lb, Cl_lb, kind0, F1);
                if (na == 3) {
                    double T[9];
                    for (int i = 0; i < 3; i++) {
                        double g0 = Gx[i * 3 + 0], g1 = Gx[i * 3 + 1], g2 = Gx[i * 3 + 2];
                        T[i * 3 + 0] = g0 * F1[0] + g1 * F1[3] + g2 * F1[6];
                        T[i * 3 + 1] = g0 * F1[1] + g1 * F1[4] + g2 * F1[7];
                        T[i * 3 + 2] = g0 * F1[2] + g1 * F1[5] + g2 * F1[8];
                    }
                    for (int i = 0; i < 3; i++) {
                        double t0 = T[i * 3 + 0], t1 = T[i * 3 + 1], t2 = T[i * 3 + 2];
                        H[0 * 3 + i] = t0 * Gy[0] + t1 * Gy[3] + t2 * Gy[6];
                        H[1 * 3 + i] = t0 * Gy[1] + t1 * Gy[4] + t2 * Gy[7];
                        H[2 * 3 + i] = t0 * Gy[2] + t1 * Gy[5] + t2 * Gy[8];
                    }
                } else if (na == 2) {
                    double t00 = Gx[0] * F1[0] + Gx[1] * F1[2], t01 = Gx[0] * F1[1] + Gx[1] * F1[3];
                    double t10 = Gx[2] * F1[0] + Gx[3] * F1[2], t11 = Gx[2] * F1[1] + Gx[3] * F1[3];
                    H[0] = t00 * Gy[0] + t01 * Gy[2];
                    H[1] = t10 * Gy[0] + t11 * Gy[2];
                    H[2] = t00 * Gy[1] + t01 * Gy[3];
                    H[3] = t10 * Gy[1] + t11 * Gy[3];
                } else {
                    H[0] = Gx[0] * F1[0] * Gy[0];
                }

                eval_f_teb(S, l2mx, l2my, c_l2m, s_l2m, Cg_l2m, Cp_l2m, Cl_l2m,
                           lax, lay, c_la, s_la, Cg_la, Cp_la, Cl_la, kind1, F2);
                double sk = 0.0;
                for (int k = 0; k < nn; k++) sk += H[k] * F2[k];
                Kt[q] += sk;

                const double *Hs = H;
                double Hs_buf[9];
                if (__builtin_expect(kind0 != FIELD_LENS, 0)) {
                    eval_f_teb(S, l1mx, l1my, c_l1m, s_l1m, Cg_l1m, Cp_l1m, Cl_l1m,
                               lbx, lby, c_lb, s_lb, Cg_lb, Cp_lb, Cl_lb, FIELD_LENS, F1);
                    if (na == 3) {
                        double T[9];
                        for (int i = 0; i < 3; i++) {
                            double g0 = Gx[i * 3 + 0], g1 = Gx[i * 3 + 1], g2 = Gx[i * 3 + 2];
                            T[i * 3 + 0] = g0 * F1[0] + g1 * F1[3] + g2 * F1[6];
                            T[i * 3 + 1] = g0 * F1[1] + g1 * F1[4] + g2 * F1[7];
                            T[i * 3 + 2] = g0 * F1[2] + g1 * F1[5] + g2 * F1[8];
                        }
                        for (int i = 0; i < 3; i++) {
                            double t0 = T[i * 3 + 0], t1 = T[i * 3 + 1], t2 = T[i * 3 + 2];
                            Hs_buf[0 * 3 + i] = t0 * Gy[0] + t1 * Gy[3] + t2 * Gy[6];
                            Hs_buf[1 * 3 + i] = t0 * Gy[1] + t1 * Gy[4] + t2 * Gy[7];
                            Hs_buf[2 * 3 + i] = t0 * Gy[2] + t1 * Gy[5] + t2 * Gy[8];
                        }
                    } else if (na == 2) {
                        double t00 = Gx[0] * F1[0] + Gx[1] * F1[2], t01 = Gx[0] * F1[1] + Gx[1] * F1[3];
                        double t10 = Gx[2] * F1[0] + Gx[3] * F1[2], t11 = Gx[2] * F1[1] + Gx[3] * F1[3];
                        Hs_buf[0] = t00 * Gy[0] + t01 * Gy[2];
                        Hs_buf[1] = t10 * Gy[0] + t11 * Gy[2];
                        Hs_buf[2] = t00 * Gy[1] + t01 * Gy[3];
                        Hs_buf[3] = t10 * Gy[1] + t11 * Gy[3];
                    } else {
                        Hs_buf[0] = Gx[0] * F1[0] * Gy[0];
                    }
                    Hs = Hs_buf;
                }

                /* Rotate Hs by R(-a_l2m) on left and R(a_la) on right -> 6 symmetric contraction coeffs */
                double c2_l2m = c_l2m * c_l2m - s_l2m * s_l2m;
                double s2_l2m = 2.0 * c_l2m * s_l2m;
                double h[6];
                pack_rot_ge(na, Hs, c2_l2m, s2_l2m, c2_la, s2_la, h);

                /* Combined hoisted fixed-p terms (p_s0 and p_s01) */
                double sx = h[0] * Mx_fix[0] + h[1] * Mx_fix[1] + h[2] * Mx_fix[2]
                          + h[3] * Mx_fix[3] + h[4] * Mx_fix[4] + h[5] * Mx_fix[5];
                double sy = h[0] * My_fix[0] + h[1] * My_fix[1] + h[2] * My_fix[2]
                          + h[3] * My_fix[3] + h[4] * My_fix[4] + h[5] * My_fix[5];
                double ss = qx * sx + qy * sy;

                /* Dynamic p1 = l2m (sign +1, reuse c2_l2m, s2_l2m, and Cg_l2m for grad!) */
                if (!is_exact) {
                    double fac1 = (qx * l2mx + qy * l2my) * (L3x * l2mx + L3y * l2my);
                    if (fac1 != 0.0) {
                        double S_eb = 0.5 * (Cg_l2m[1] + Cg_l2m[2]);
                        double D_eb = 0.5 * (Cg_l2m[1] - Cg_l2m[2]);
                        double c4 = c2_l2m * c2_l2m - s2_l2m * s2_l2m;
                        double s4 = 2.0 * c2_l2m * s2_l2m;
                        if (na == 3)
                            ss += fac1 * (h[0] * Cg_l2m[0] + h[1] * S_eb
                                          + (h[2] * c4 + h[3] * s4) * D_eb + (h[4] * c2_l2m + h[5] * s2_l2m) * Cg_l2m[3]);
                        else if (na == 2)
                            ss += fac1 * (h[1] * S_eb + (h[2] * c4 + h[3] * s4) * D_eb);
                        else
                            ss += fac1 * h[0] * Cg_l2m[0];
                    }
                    /* Dynamic p2 = -q - la (sign -1) */
                    ss += dot_f2_p_grad(S, na, h, -qx - lax, -qy - lay, max_p2, -qx, -qy, -L3x, -L3y, -1.0);
                } else {
                    if (r_l2m > 0.0) {
                        double H1[10];
                        if (interp_r10(S->Ht_teb, S->n_ht, r_l2m - S->shift, H1)) {
                            double d1 = -(l2mx * qx + l2my * qy), x1 = -(l2mx * qy - l2my * qx);
                            double d2 = -(l2mx * L3x + l2my * L3y), x2 = -(l2mx * L3y - l2my * L3x);
                            double a00 = d1 * d2, a01 = d1 * x2 + x1 * d2, a11 = x1 * x2;
                            if (na == 1) {
                                ss += h[0] * (a00 * H1[0] + a11 * H1[4]);
                            } else {
                                double c4 = c2_l2m * c2_l2m - s2_l2m * s2_l2m;
                                double s4 = 2.0 * c2_l2m * s2_l2m;
                                double m_S = a00 * H1[1] + a11 * H1[5];
                                double m_D = a00 * H1[2] + a11 * H1[6];
                                double m_EB = a01 * H1[9];
                                if (na == 2) {
                                    ss += h[1] * m_S + (h[2] * c4 + h[3] * s4) * m_D + (-h[2] * s4 + h[3] * c4) * m_EB;
                                } else {
                                    double m_TT = a00 * H1[0] + a11 * H1[4];
                                    double m_TE = a00 * H1[3] + a11 * H1[7];
                                    double m_TB = a01 * H1[8];
                                    ss += h[0] * m_TT + h[1] * m_S
                                        + (h[2] * c4 + h[3] * s4) * m_D + (-h[2] * s4 + h[3] * c4) * m_EB
                                        + (h[4] * c2_l2m + h[5] * s2_l2m) * m_TE + (-h[4] * s2_l2m + h[5] * c2_l2m) * m_TB;
                                }
                            }
                        }
                    }
                    ss += dot_f2_p_exact(S, na, h, -qx - lax, -qy - lay, max_p2, -qx, -qy, -L3x, -L3y, -1.0);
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

int ring110_real_c(int nl, const double *lv, const double *G1w,
                    double L1x, double L1y, double L2x, double L2y,
                    int nq, const double *qv, const double *wq_cl,
                    const EstDataReal *E2, const EstDataReal *E3, const SpecDataReal *S,
                    double *out_re, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;
    double sr = 0.0;

    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads) reduction(+:sr) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lax = lv[2 * a], lay = lv[2 * a + 1];
        double l1mx = L1x - lax, l1my = L1y - lay;
        const double *G1 = G1w + (size_t)a * nn;

        double r_la = norm2d(lax, lay), r_l1m = norm2d(l1mx, l1my);
        double c_la = 1.0, s_la = 0.0, c_l1m = 1.0, s_l1m = 0.0;
        if (r_la > 0.0) { double inv = 1.0 / r_la; c_la = lax * inv; s_la = lay * inv; }
        if (r_l1m > 0.0) { double inv = 1.0 / r_l1m; c_l1m = l1mx * inv; s_l1m = l1my * inv; }

        double Cg_la[4], Cg_l1m[4], Cp_la[2], Cp_l1m[2];
        interp_r4(S->Cg_teb, S->n_cg, r_la - S->shift, Cg_la);
        interp_r4(S->Cg_teb, S->n_cg, r_l1m - S->shift, Cg_l1m);
        if (S->n_cp > 0) {
            interp_r2(S->Cp_teb, S->n_cp, r_la - S->shift, Cp_la);
            interp_r2(S->Cp_teb, S->n_cp, r_l1m - S->shift, Cp_l1m);
        }

        double loc = 0.0;
        for (int q = 0; q < nq; q++) {
            double qx = qv[2 * q], qy = qv[2 * q + 1];
            double lbx = qx - lax, lby = qy - lay;
            double m1bx = -L1x - lbx, m1by = -L1y - lby;
            double m1b2 = m1bx * m1bx + m1by * m1by;
            if (m1b2 < E3->rmin2 || m1b2 > E3->rmax2) continue;
            double l2mx = L2x - lbx, l2my = L2y - lby;
            double l2m2 = l2mx * l2mx + l2my * l2my;
            if (l2m2 < E3->rmin2 || l2m2 > E3->rmax2 || l2m2 < E2->rmin2 || l2m2 > E2->rmax2) continue;
            double lb2 = lbx * lbx + lby * lby;
            if (lb2 < E2->rmin2 || lb2 > E2->rmax2) continue;

            double r_lb = sqrt(lb2), r_l2m = sqrt(l2m2), r_m1b = sqrt(m1b2);
            double c_lb = 1.0, s_lb = 0.0, c_l2m = 1.0, s_l2m = 0.0, c_m1b = 1.0, s_m1b = 0.0;
            if (r_lb > 0.0) { double inv = 1.0 / r_lb; c_lb = lbx * inv; s_lb = lby * inv; }
            if (r_l2m > 0.0) { double inv = 1.0 / r_l2m; c_l2m = l2mx * inv; s_l2m = l2my * inv; }
            if (r_m1b > 0.0) { double inv = 1.0 / r_m1b; c_m1b = m1bx * inv; s_m1b = m1by * inv; }

            double G2[9], G3[9];
            EVAL_OR_SKIP(eval_G_teb_core(E2, S->shift, S->edge, S->inv_edge, r_lb, c_lb, s_lb, r_l2m, c_l2m, s_l2m, G2));
            double c_ml2m = (r_l2m > 0.0) ? -c_l2m : 1.0, s_ml2m = (r_l2m > 0.0) ? -s_l2m : 0.0;
            EVAL_OR_SKIP(eval_G_teb_core(E3, S->shift, S->edge, S->inv_edge, r_l2m, c_ml2m, s_ml2m, r_m1b, c_m1b, s_m1b, G3));

            double Ct[4], Cg_lb[4], Cg_m1b[4], Cp_lb[2], Cp_m1b[2];
            interp_r4(S->Ct_teb, S->n_ct, r_l2m - S->shift, Ct);
            interp_r4(S->Cg_teb, S->n_cg, r_lb - S->shift, Cg_lb);
            interp_r4(S->Cg_teb, S->n_cg, r_m1b - S->shift, Cg_m1b);
            if (S->n_cp > 0) {
                interp_r2(S->Cp_teb, S->n_cp, r_lb - S->shift, Cp_lb);
                interp_r2(S->Cp_teb, S->n_cp, r_m1b - S->shift, Cp_m1b);
            }

            double F1[9], F2[9];
            eval_f_teb(S, lax, lay, c_la, s_la, Cg_la, Cp_la, NULL,
                       lbx, lby, c_lb, s_lb, Cg_lb, Cp_lb, NULL, FIELD_LENS, F1);
            eval_f_teb(S, l1mx, l1my, c_l1m, s_l1m, Cg_l1m, Cp_l1m, NULL,
                       m1bx, m1by, c_m1b, s_m1b, Cg_m1b, Cp_m1b, NULL, FIELD_LENS, F2);

            double v_ = 0.0;
            if (na == 3) {
                double H[9];
                double tt = Ct[0], ee = Ct[1], bb = Ct[2], te = Ct[3];
                for (int p = 0; p < 3; p++) {
                    double t0 = G2[p * 3 + 0] * tt + G2[p * 3 + 1] * te;
                    double t1 = G2[p * 3 + 0] * te + G2[p * 3 + 1] * ee;
                    double t2 = G2[p * 3 + 2] * bb;
                    H[p * 3 + 0] = t0 * G3[0] + t1 * G3[3] + t2 * G3[6];
                    H[p * 3 + 1] = t0 * G3[1] + t1 * G3[4] + t2 * G3[7];
                    H[p * 3 + 2] = t0 * G3[2] + t1 * G3[5] + t2 * G3[8];
                }
                for (int j = 0; j < 3; j++) {
                    double a0 = G1[j] * F1[0] + G1[3 + j] * F1[3] + G1[6 + j] * F1[6];
                    double a1 = G1[j] * F1[1] + G1[3 + j] * F1[4] + G1[6 + j] * F1[7];
                    double a2 = G1[j] * F1[2] + G1[3 + j] * F1[5] + G1[6 + j] * F1[8];
                    v_ += (a0 * H[0] + a1 * H[3] + a2 * H[6]) * F2[j * 3 + 0]
                        + (a0 * H[1] + a1 * H[4] + a2 * H[7]) * F2[j * 3 + 1]
                        + (a0 * H[2] + a1 * H[5] + a2 * H[8]) * F2[j * 3 + 2];
                }
            } else if (na == 2) {
                double ee = Ct[1], bb = Ct[2];
                double h00 = G2[0] * ee * G3[0] + G2[1] * bb * G3[2];
                double h01 = G2[0] * ee * G3[1] + G2[1] * bb * G3[3];
                double h10 = G2[2] * ee * G3[0] + G2[3] * bb * G3[2];
                double h11 = G2[2] * ee * G3[1] + G2[3] * bb * G3[3];
                for (int j = 0; j < 2; j++) {
                    double a0 = G1[j] * F1[0] + G1[2 + j] * F1[2];
                    double a1 = G1[j] * F1[1] + G1[2 + j] * F1[3];
                    v_ += (a0 * h00 + a1 * h10) * F2[j * 2 + 0]
                        + (a0 * h01 + a1 * h11) * F2[j * 2 + 1];
                }
            } else {
                v_ = G1[0] * F1[0] * G2[0] * Ct[0] * G3[0] * F2[0];
            }
            loc += v_ * wq_cl[q];
        }
        sr += loc;
    }
    *out_re = 8.0 * sr;
    return status;
}

int response_real_c(int nl, const double *lv, const double *w, double Lx, double Ly, int field,
                     const EstDataReal *E, const SpecDataReal *S, double *out_re, int nthreads) {
    int status = 0;
    int na = S->na, nn = na * na;
    int need_cg = (field == FIELD_LENS || field == FIELD_CURL);
    int need_cl = (field == FIELD_AMP || field == FIELD_TAU || field == FIELD_ROT);
    double sr = 0.0;

    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr) reduction(|:status)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double lmx = Lx - lx, lmy = Ly - ly;
        double r1, r2, c1, s1, c2, s2, G[9], F[9];
        EVAL_OR_SKIP(eval_G_teb_geom(E, S->shift, S->edge, S->inv_edge, lx, ly, lmx, lmy, G, &r1, &r2, &c1, &s1, &c2, &s2));
        double Cg1[4], Cg2[4], Cp1[2], Cp2[2], Cl1[4], Cl2[4];
        if (need_cg) {
            interp_r4(S->Cg_teb, S->n_cg, r1 - S->shift, Cg1);
            interp_r4(S->Cg_teb, S->n_cg, r2 - S->shift, Cg2);
            if (S->n_cp > 0) {
                interp_r2(S->Cp_teb, S->n_cp, r1 - S->shift, Cp1);
                interp_r2(S->Cp_teb, S->n_cp, r2 - S->shift, Cp2);
            }
        } else if (need_cl) {
            interp_r4(S->Cl_teb, S->n_cl, r1 - S->shift, Cl1);
            interp_r4(S->Cl_teb, S->n_cl, r2 - S->shift, Cl2);
        }
        eval_f_teb(S, lx, ly, c1, s1, Cg1, Cp1, Cl1, lmx, lmy, c2, s2, Cg2, Cp2, Cl2, field, F);
        double s_ = 0.0;
        for (int k = 0; k < nn; k++) s_ += G[k] * F[k];
        sr += s_ * w[a];
    }
    *out_re = sr;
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

/* v[b][i][j] += sgn q_a H_ab^{ij}(p) in the spin basis (FlatN2._QH): H is the tensor in the frame of p (columns xx, xy, yy, over
   p^2), linear in |p| - shift between the rows 0..top of the table and zero beyond. */
static void n2_qh(double px, double py, const double *q, double shift, long top, const zc *H, int na, const int *ca,
                  double sgn, zc v[2][N2_MAX][N2_MAX])
{
    const double r = sqrt(px * px + py * py), t = r - shift;
    if (t > top || r == 0) return;
    const double tc = t > 0 ? t : 0;
    long i0 = (long)tc;
    if (i0 > top - 1) i0 = top > 0 ? top - 1 : 0;
    const double f = tc - i0, c = px / r, s = py / r, sc = sgn * r * r;
    const double a = sc * (q[0] * c + q[1] * s), b = sc * (q[1] * c - q[0] * s);        /* q in the frame of p */
    const int nn = na * na;
    const double *h0 = (const double *)(H + 3 * nn * i0), *h1 = (const double *)(H + 3 * nn * (i0 < top ? i0 + 1 : i0));
    double T[6 * N2_MAX * N2_MAX];
    for (int k = 0; k < 6 * nn; k++) T[k] = h0[k] * (1 - f) + h1[k] * f;
    const zc *T0 = (const zc *)T, *T1 = T0 + nn, *T2 = T1 + nn;
    zc u[N2_MAX];
    for (int i = 0; i < na; i++) {
        const zc e = ca[i] >= 0 ? c - I * s : c + I * s;
        u[i] = 1;
        for (int k = abs(ca[i]); k > 0; k--) u[i] *= e;
    }
    for (int i = 0; i < na; i++)
        for (int j = 0; j < na; j++) {
            const int k = i * na + j;
            const zc ph = conj(u[i]) * u[j];
            const zc x = (a * T0[k] + b * T1[k]) * ph, y = (a * T1[k] + b * T2[k]) * ph;
            v[0][i][j] += c * x - s * y;
            v[1][i][j] += s * x + c * y;
        }
}

/* The products of the weight g (na, na, np) and the two links with a common lattice point, at the points l1, l2 (2, np) with
   phases u1, u2 (na, np) and the lens mode q, for the spin pairs (pi, pj): out (7, npair, np), the rows being both links (xx,
   xy + yx, yy), the first (x, y) and the second (x, y).  yside = 0: the functions of l1 (the links F_A and F_B of FlatN2._sides);
   1: those of l3 (H_A and H_B, and the conjugate phases). */
int n2_links_c(long np, int na, const int *ca, const double *l1, const double *l2, const zc *u1, const zc *u2, const zc *g,
               const double *q, double shift, long top, const zc *H, int yside, int npair, const int *pi, const int *pj, zc *out)
{
    const double sg = yside ? -1 : 1;
    const int s2 = yside ? 5 : 3, s3 = yside ? 3 : 5;
    if (na > N2_MAX) return 1;
    for (long n = 0; n < np; n++) {
        zc V[2][2][N2_MAX][N2_MAX], F[2][2][N2_MAX][N2_MAX], G[2][N2_MAX][N2_MAX], K[2][N2_MAX][N2_MAX];
        zc gn[N2_MAX][N2_MAX], w[2][N2_MAX];
        const double x[2] = {l1[n], l2[n]}, y[2] = {l1[np + n], l2[np + n]};
        memset(V, 0, sizeof V);
        for (int s = 0; s < 2; s++) {
            const double d = s ? sg : -sg;                     /* F: l1 - q and l2 + q;  H: l3 + q and l4 - q */
            n2_qh(x[s], y[s], q, shift, top, H, na, ca, 1, V[s]);
            n2_qh(x[s] + d * q[0], y[s] + d * q[1], q, shift, top, H, na, ca, -1, V[s]);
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
        for (int p = 0; p < npair; p++) {
            const int i = pi[p], j = pj[p];
            zc a = 0, b = 0, c = 0;
            for (int k = 0; k < na; k++) {
                a += G[0][i][k] * F[1][0][k][j];
                b += G[0][i][k] * F[1][1][k][j] + G[1][i][k] * F[1][0][k][j];
                c += G[1][i][k] * F[1][1][k][j];
            }
            zc *o = out + p * np + n;
            const long st = (long)npair * np;
            o[0] = a;
            o[st] = b;
            o[2 * st] = c;
            for (int d = 0; d < 2; d++) {
                o[(s2 + d) * st] = G[d][i][j] * w[1][j];
                o[(s3 + d) * st] = K[d][i][j] * w[0][i];
            }
        }
    }
    return 0;
}

/* Sums over the nx * ny lattice of FFT modes: out[0..1] = sum (W0 X0 + W1 X1 + W2 X2) Y0 (ny2 = 1), or
   sum_bd W_bd (X2_b Y2_d + X3_d Y3_b) for X, Y = (X2_x, X2_y, X3_x, X3_y) (ny2 = 4), with conj(Y(-k)) in place of Y(k) if refl.
   Complex arrays as pairs of real numbers. */
#define N2_SUM(name, real)                                                                                             \
int name(long nx, long ny, const real *const *W, const real *const *X, const real *const *Y, int ny2, int refl, double *out) \
{                                                                                                                      \
    double tr = 0, ti = 0;                                                                                             \
    real yb[2 * ny];                                                                                                   \
    for (long r = 0; r < nx; r++) {                                                                                    \
        const long o = 2 * r * ny;                                                                                     \
        const real *w0 = W[0] + o, *w1 = W[1] + o, *w2 = W[2] + o;                                                     \
        for (int m = 0; m < ny2; m++) {                                                                                \
            const int m2 = m & 2;                                                                                      \
            const real *y = Y[m] + o, *x0 = X[m2] + o, *x1 = X[m2 + 1] + o, *x2 = ny2 == 1 ? X[2] + o : x1;            \
            const real *a = m & 1 ? w1 : w0, *b = m & 1 ? w2 : w1;                                                     \
            if (refl) {                                                                                                \
                y = Y[m] + 2 * ((nx - r) % nx) * ny;                                                                   \
                for (long k = 0; k < ny; k++) {                                                                        \
                    const long j = k ? ny - k : 0;                                                                     \
                    yb[2 * k] = y[2 * j];                                                                              \
                    yb[2 * k + 1] = -y[2 * j + 1];                                                                     \
                }                                                                                                      \
                y = yb;                                                                                                \
            }                                                                                                          \
            double sr = 0, si = 0;                                                                                     \
            _Pragma("omp simd reduction(+:sr,si)")                                                                     \
            for (long k = 0; k < 2 * ny; k += 2) {                                                                     \
                real vr = a[k] * x0[k] - a[k + 1] * x0[k + 1] + b[k] * x1[k] - b[k + 1] * x1[k + 1];                   \
                real vi = a[k] * x0[k + 1] + a[k + 1] * x0[k] + b[k] * x1[k + 1] + b[k + 1] * x1[k];                   \
                if (ny2 == 1) {                                                                                        \
                    vr += w2[k] * x2[k] - w2[k + 1] * x2[k + 1];                                                       \
                    vi += w2[k] * x2[k + 1] + w2[k + 1] * x2[k];                                                       \
                }                                                                                                      \
                sr += vr * y[k] - vi * y[k + 1];                                                                       \
                si += vr * y[k + 1] + vi * y[k];                                                                       \
            }                                                                                                          \
            tr += sr;                                                                                                  \
            ti += si;                                                                                                  \
        }                                                                                                              \
    }                                                                                                                  \
    out[0] = tr;                                                                                                       \
    out[1] = ti;                                                                                                       \
    return 0;                                                                                                          \
}

N2_SUM(n2_sum_f, float)
N2_SUM(n2_sum_d, double)

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
