/* Scalar lensing-response kernels S(y) = delta <A(n) conj(C(n'))> / delta phi(y) on Gauss-Legendre rings, for the
   two-centre N1 calculation (fullsky/biases.py).  n = (tc, pi), n' = (tc, 0); every kernel is a tabulated one-dimensional
   profile of the angle to its centre (6-point Lagrange interpolation) times spin phases.
   Profiles are evaluated for the centre n'; those of the legs at n are taken at the pixel rotated by pi. */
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
              const int *comp, int npair, const int *pa, const int *pc_, double *F) {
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
    #pragma omp parallel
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
