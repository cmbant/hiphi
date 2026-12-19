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
#define MAX_STACK_BANDS 16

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

void eval_G_grid_c(int nl, const double *lv, const double *w, double Lx, double Ly,
                   double shift, double edge, const EstData *E,
                   double complex *G_out, int *nz_mask, int nthreads) {
    int nn = E->na * E->na;
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nl > 256)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double complex *Ga = G_out + (size_t)a * nn;
        int ok = eval_G_one(E, shift, edge, lx, ly, Lx - lx, Ly - ly, Ga);
        if (ok) {
            double wa = w[a];
            for (int k = 0; k < nn; k++) Ga[k] *= wa;
            nz_mask[a] = 1;
        } else {
            for (int k = 0; k < nn; k++) Ga[k] = 0.0;
            nz_mask[a] = 0;
        }
    }
}

void r2u_single_c(int nl, const double *lv, const double *w, double L1x, double L1y,
                  double q1x, double q1y, double q3x, double q3y, int k1, int k2,
                  const EstData *Ex, const SpecData *S,
                  double *out_re, double *out_im, int nthreads) {
    int na = S->na, nn = na * na;
    double v1x = (k1 == FIELD_LENS) ? q1x : -q1y;
    double v1y = (k1 == FIELD_LENS) ? q1y : q1x;
    double v2x = (k2 == FIELD_LENS) ? q3x : -q3y;
    double v2y = (k2 == FIELD_LENS) ? q3y : q3x;
    double sr = 0.0, si = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr,si)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double lpx = L1x - lx, lpy = L1y - ly;
        double rl, rlp;
        double complex el, elp, G[9];
        if (!eval_G_geom(Ex, S->shift, S->edge, lx, ly, lpx, lpy, G, &rl, &rlp, &el, &elp)) continue;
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
}

void r2u_c(int nl, const double *lv, const double complex *Gw, double L1x, double L1y,
           int nq, const double *q1v, const double *q3v, int k1, int k2,
           const SpecData *S, double complex *out, int nthreads) {
    int na = S->na, nn = na * na;
    double M00r = 0.0, M00i = 0.0, M01r = 0.0, M01i = 0.0, M11r = 0.0, M11i = 0.0;
    double complex *Geff_all = (double complex *)malloc((size_t)nl * (size_t)nn * sizeof(double complex));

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
}

void su_c(int nl, const double *lv, const double *w, double L1x, double L1y, double L2x, double L2y,
          int field, const EstData *Ex, const EstData *Ey, const SpecData *S,
          double *out_re, double *out_im, int nthreads) {
    int na = S->na, nn = na * na;
    int need_cg = (field == FIELD_LENS || field == FIELD_CURL);
    int need_cl = (field == FIELD_AMP || field == FIELD_TAU || field == FIELD_ROT);
    double sr = 0.0, si = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr,si)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double l1mx = L1x - lx, l1my = L1y - ly;
        double l2px = L2x + lx, l2py = L2y + ly;
        double l2p2 = l2px * l2px + l2py * l2py;
        if (l2p2 < Ey->rmin2 || l2p2 > Ey->rmax2) continue;
        double rl, r1m, rml, r2p;
        double complex el, e1m, eml, e2p, Gx[9], Gy[9], C[9], F[9];
        if (!eval_G_geom(Ex, S->shift, S->edge, lx, ly, l1mx, l1my, Gx, &rl, &r1m, &el, &e1m)) continue;
        if (!eval_G_geom(Ey, S->shift, S->edge, -lx, -ly, l2px, l2py, Gy, &rml, &r2p, &eml, &e2p)) continue;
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
}

void t0u_c(int nl, const double *lv, const double *w, double L1x, double L1y, double L2x, double L2y,
           const EstData *Ex, const EstData *Ey, const EstData *Ez, const SpecData *S,
           double *out_re, double *out_im, int nthreads) {
    int na = S->na, nn = na * na;
    double sr = 0.0, si = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr,si)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double l1mx = L1x - lx, l1my = L1y - ly;
        double l2px = L2x + lx, l2py = L2y + ly;
        double l2p2 = l2px * l2px + l2py * l2py;
        if (l2p2 < Ey->rmin2 || l2p2 > Ey->rmax2 || l2p2 < Ez->rmin2 || l2p2 > Ez->rmax2) continue;
        double rl, r1m, rml, r2p;
        double complex Gx[9], Gy[9], Gz[9], C1[9], C2[9], C3[9];
        if (!eval_G_geom(Ex, S->shift, S->edge, lx, ly, l1mx, l1my, Gx, &rl, &r1m, NULL, NULL)) continue;
        if (!eval_G_geom(Ey, S->shift, S->edge, -lx, -ly, l2px, l2py, Gy, &rml, &r2p, NULL, NULL)) continue;
        if (!eval_G_one(Ez, S->shift, S->edge, -l2px, -l2py, -l1mx, -l1my, Gz)) continue;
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
}

void pair_loops_c(int nl, const double *lv, const double complex *Gw, double L1x, double L1y,
                  double L2x, double L2y, int nq, const double *qv,
                  int kind0, int kind1, const EstData *Ey, const SpecData *S,
                  double complex *K_out, double complex *S_out, int nthreads) {
    int na = S->na, nn = na * na;
    double L3x = -L1x - L2x, L3y = -L1y - L2y;
    int need_cl_0 = (kind0 == FIELD_AMP || kind0 == FIELD_TAU || kind0 == FIELD_ROT);
    int need_cg_1 = (kind1 == FIELD_LENS || kind1 == FIELD_CURL || S->n_ht <= 0);
    int need_cl_1 = (kind1 == FIELD_AMP || kind1 == FIELD_TAU || kind1 == FIELD_ROT);
    for (int k = 0; k < nq; k++) { K_out[k] = 0.0; S_out[k] = 0.0; }

    #pragma omp parallel num_threads(nthreads)
    {
        double complex *Kt = (double complex *)calloc((size_t)nq, sizeof(double complex));
        double complex *St = (double complex *)calloc((size_t)nq, sizeof(double complex));

        #pragma omp for schedule(dynamic, 16)
        for (int a = 0; a < nl; a++) {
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
                if (!eval_G_geom(Ey, S->shift, S->edge, lbx, lby, l2mx, l2my, Gy,
                                 &r_lb, &r_l2m, &e_lb, &e_l2m)) continue;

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

        #pragma omp critical
        for (int k = 0; k < nq; k++) { K_out[k] += Kt[k]; S_out[k] += St[k]; }

        free(Kt);
        free(St);
    }
}

void ring110_c(int nl, const double *lv, const double complex *G1w,
               double L1x, double L1y, double L2x, double L2y,
               int nq, const double *qv, const double *wq_cl,
               const EstData *E2, const EstData *E3, const SpecData *S,
               double *out_re, double *out_im, int nthreads) {
    int na = S->na, nn = na * na;
    double sr = 0.0, si = 0.0;

    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads) reduction(+:sr,si)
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
            if (!eval_G_geom(E2, S->shift, S->edge, lbx, lby, l2mx, l2my, G2, &r_lb, &r_l2m, &e_lb, NULL)) continue;
            if (!eval_G_geom(E3, S->shift, S->edge, -l2mx, -l2my, m1bx, m1by, G3, &r_ml2m, &r_m1b, NULL, &e_m1b)) continue;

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
}

void response_c(int nl, const double *lv, const double *w, double Lx, double Ly, int field,
                const EstData *E, const SpecData *S, double *out_re, double *out_im, int nthreads) {
    int nn = S->na * S->na;
    int need_cg = (field == FIELD_LENS || field == FIELD_CURL);
    int need_cl = (field == FIELD_AMP || field == FIELD_TAU || field == FIELD_ROT);
    double sr = 0.0, si = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) if(nl > 256) reduction(+:sr,si)
    for (int a = 0; a < nl; a++) {
        double lx = lv[2 * a], ly = lv[2 * a + 1];
        double lmx = Lx - lx, lmy = Ly - ly;
        double r1, r2;
        double complex e1, e2, G[9], F[9];
        if (!eval_G_geom(E, S->shift, S->edge, lx, ly, lmx, lmy, G, &r1, &r2, &e1, &e2)) continue;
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
}
