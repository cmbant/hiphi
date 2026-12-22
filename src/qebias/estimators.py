"""
Quadratic estimators as lists of products of spin-weighted, filtered maps ("legs").

Sky fields X^a, a in (T, E, B); spin components _0X = T, _{+-2}X = -(E +- iB) (so that _{+-2}X(n) = Q +- iU).
Filtered fields Xbar = F_l X with F_l any 3x3 matrix per multipole (TEB basis), zero outside the multipole cuts.

  Leg(s, w):      A(n) = sum_a sum_lm w^a_l [_a Xbar]_lm  sY_lm(n)   any integer s; w = {a: w^a_l}, a in (0, 2, -2),
                                                                    w^a_l real or complex
  Term(A, B, h):  the spin S = s_A + s_B product map A(n) B(n), with spin-S coefficients
                  d_LM = int d^2n conj(SY_LM(n)) A(n) B(n), contributes h_L d_LM
  Estimator:      xbar_LM = sum_terms h_L d_LM  (unnormalized);  xhat = xbar / R_L.

All the standard lensing estimators (and anything else with separable weights) are of this form.
"""
from dataclasses import dataclass

import numpy as np

COMPS = (0, 2, -2)
_U = np.array([[1, 0, 0], [0, -1, -1j], [0, -1, 1j]])
_UI = np.array([[1, 0, 0], [0, -0.5, -0.5], [0, 0.5j, -0.5j]])   # inverse of _U, exact


def op_to_spin(M):
    """(nl, 3, 3) operator in the TEB basis -> spin basis (0, +2, -2)."""
    return np.einsum("ab,lbc,cd->lad", _U, M, _UI)


def cov_to_spin(C):
    """(nl, 3, 3) covariance <X X^dagger> in the TEB basis -> spin basis."""
    return np.einsum("ab,lbc,dc->lad", _U, C, _U.conj())


def teb_matrix(lmax, TT=None, EE=None, BB=None, TE=None, TB=None, EB=None):
    """(lmax + 1, 3, 3) symmetric matrix from spectra (missing ones are zero)."""
    M = np.zeros((lmax + 1, 3, 3))
    for (i, j), c in (((0, 0), TT), ((1, 1), EE), ((2, 2), BB), ((0, 1), TE), ((0, 2), TB), ((1, 2), EB)):
        if c is not None:
            M[:, i, j] = M[:, j, i] = np.asarray(c)[:lmax + 1]
    return M


def _used_fields(ests):
    """Boolean arrays (T, E, B) over l = 0..lmax: where any leg of the estimators `ests` uses the field."""
    lmax = ests[0].lmax
    used = [np.zeros(lmax + 1, dtype=bool) for _ in range(3)]
    for est in ests:
        for t in est.terms:
            for leg in (t.A, t.B):
                W = np.zeros((lmax + 1, 3), dtype=complex)
                for b, w in est.cW(leg).items():
                    W[:, COMPS.index(b)] = np.asarray(w)[:lmax + 1]
                V = np.abs(W @ _U)
                tol = 1e-12 * V.max(axis=1)              # round-off of a joint filter is not a used field
                for i in range(3):
                    used[i] |= V[:, i] > tol
    return used


def _required_spectra(ests, C):
    """Spectra keys from {TT, EE, BB, TE, TB, EB} actively used by `ests` where the model covariance C is nonzero."""
    lmax = ests[0].lmax
    C = np.asarray(C)[:lmax + 1]
    used = _used_fields(ests)
    req = set()
    for i, k in ((0, "TT"), (1, "EE"), (2, "BB")):
        if np.any(used[i] & (C[:, i, i] != 0)):
            req.add(k)
    for i, j, k in ((0, 1, "TE"), (0, 2, "TB"), (1, 2, "EB")):
        if np.any(used[i] & used[j] & ((C[:, i, j] != 0) | (C[:, j, i] != 0))):
            req.add(k)
    return req


def _check_fields(ests, sky, names):
    """Raise when a field of the sky (T, E, B) that the estimators use is None, rather than counting it as zero."""
    if any(a is None for a in sky):
        for a, u, n in zip(sky, _used_fields(ests), names):
            if a is None and np.any(u):
                raise ValueError(f"the estimator uses the field {n}, which is None (pass zeros for a vanishing field)")


def _psd_sqrt(M):
    """Symmetric square roots of a stack of covariance matrices, non-negative definite to round-off (_check_psd)."""
    w, v = np.linalg.eigh(M)
    return np.einsum("...ab,...b,...cb->...ac", v, np.sqrt(np.clip(w, 0, None)), v)


def _check_psd(C):
    """Raise unless the covariance matrices are non-negative definite, to round-off of their correlation matrices."""
    if C.ndim < 2 or C.shape[-2:] != (3, 3) or not np.all(np.isfinite(C)):
        raise ValueError("expected finite 3 x 3 covariance matrices")
    d = np.sqrt(np.abs(np.einsum("...ii->...i", C)))
    d = np.where(d > 0, d, 1.0)
    cor = C / d[..., :, None] / d[..., None, :]
    if not np.allclose(cor, np.swapaxes(cor, -1, -2), rtol=1e-12, atol=1e-12):
        raise ValueError("the covariance matrices must be symmetric")
    if C.size and np.linalg.eigvalsh(cor).min() < -1e-6:
        raise ValueError("the covariance matrices are not non-negative definite (e.g. TE^2 > TT EE)")


def _data_cov(cl, lmax, required=None, name="cl_data", ests=None, margin=0):
    """(lmax + 1, 3, 3) TEB matrix of measured spectra: an array of that shape (or longer), or a dict with any of
    TT, EE, BB, TE, TB, EB (missing ones zero; if `required` is given, missing keys in `required` raise ValueError).
    A dict spectrum must reach lmax, or, when the estimators `ests` are given, the largest multipole at which they
    use its fields plus `margin` (e.g. the polarization cut when it is below the temperature one; the flat sky
    interpolates to half a multipole above the cut and needs 1); it is zero beyond its end."""
    if isinstance(cl, dict):
        bad = set(cl) - {"TT", "EE", "BB", "TE", "TB", "EB"}
        if bad:
            raise ValueError(f"unknown spectra {sorted(bad)} (expected TT, EE, BB, TE, TB, EB)")
        if required:
            missing = sorted(set(required) - set(cl))
            if missing:
                raise ValueError(f"{name} is missing required spectra {missing} used by the estimator")
        used = _used_fields(ests) if ests is not None else None
        M = np.zeros((lmax + 1, 3, 3))
        for (i, j), k in (((0, 0), "TT"), ((1, 1), "EE"), ((2, 2), "BB"), ((0, 1), "TE"), ((0, 2), "TB"),
                          ((1, 2), "EB")):
            if k in cl:
                c = np.asarray(cl[k], float)
                need = lmax
                if used is not None:
                    top = int(np.max(np.nonzero(used[i] & used[j])[0], initial=-1))
                    need = min(lmax, top + margin) if top >= 0 else -1
                if c.ndim != 1 or len(c) < need + 1:
                    raise ValueError(f"{name}[{k!r}] must be one-dimensional to at least " + (
                        f"lmax = {lmax}" if need == lmax else f"l = {need}, the estimator's cut for these fields"))
                n = min(len(c), lmax + 1)
                M[:n, i, j] = M[:n, j, i] = c[:n]
        return M
    M = np.asarray(cl)
    if M.ndim != 3 or M.shape[1:] != (3, 3) or len(M) < lmax + 1:
        raise ValueError(f"{name} must be a dict of spectra or an (lmax + 1, 3, 3) TEB matrix to lmax = {lmax}")
    return M[:lmax + 1]


def _output_lmax(lmax, *ests):
    """Default largest multipole of the results for estimators ests: 2 lmax, or the end of their weights h_L (beyond
    which the results are zero) if that is lower."""
    return min([max(len(np.atleast_1d(t.h)) for t in e.terms) - 1 for e in ests if e.terms] + [2 * lmax])


@dataclass
class Leg:
    s: int
    w: dict


@dataclass
class Term:
    A: Leg
    B: Leg
    h: np.ndarray

    @property
    def S(self):
        return self.A.s + self.B.s


class Estimator:
    def __init__(self, terms, F, field=None):
        """terms: list of Term; F: (lmax + 1, 3, 3) filter in the TEB basis; field: what it reconstructs (FIELDS, used
        as the default for responses), or None for a general estimator."""
        self.terms = list(terms)
        self.field = field
        self.F = np.asarray(F)
        self.lmax = len(self.F) - 1
        self.Fs = op_to_spin(self.F)

    def cW(self, leg):
        """Kernel spectra of a leg on the unfiltered sky spin components: dict b -> w_l F^{a b}_l."""
        out = {}
        for ib, b in enumerate(COMPS):
            c = sum(np.asarray(w)[:self.lmax + 1] * self.Fs[:, COMPS.index(a), ib] for a, w in leg.w.items())
            if np.any(c != 0):
                out[b] = c
        return out


def lens_lmax(clpp, Lpmax, lmax):
    """Largest lens multipole L' of an N1 calculation: Lpmax, or by default 2 lmax (every lens mode that couples two
    CMB multipoles <= lmax).  C^phiphi must reach it: a shorter clpp raises rather than silently dropping lens modes."""
    if np.ndim(clpp) != 1 or np.iscomplexobj(clpp):
        raise ValueError("clpp must be a real one-dimensional array")
    n = len(clpp) - 1
    Lp = 2 * lmax if Lpmax is None else int(Lpmax)
    if Lp < 0:
        raise ValueError(f"Lpmax must be >= 0, not {Lpmax}")
    if Lp > n:
        what = f"Lpmax = {Lp}" if Lpmax is not None else f"2 lmax = {Lp}, the largest lens multipole coupling the CMB modes"
        raise ValueError(f"clpp ends at L' = {n} < {what}: give C^phiphi to there (or a smaller Lpmax to truncate "
                         "the lens modes deliberately)")
    return Lp


def conj_leg(s, cW):
    """Kernel spectra of the complex conjugate of a leg map: spin -s, components -c with (-1)^(c+s) conj."""
    return -s, {-c: (-1) ** (c + s) * np.conj(v) for c, v in cW.items()}


# ---- fields an estimator can reconstruct ----------------------------------------------------------------------------
# Lensing ("lens") and curl ("curl"): deflection grad phi (+ curl Omega), response non-perturbative in the lenses
# (lensed gradient and perpendicular spectra).  Modulations: delta _sX(n) = m_s x(n) _sX(n), linear response with the
# lensed spectra ("amp": amplitude modulation, m_s = 1; "tau": patchy screening X -> exp(-tau) X, m_s = -1; "rot":
# polarization rotation Q + iU -> exp(2 i alpha)(Q + iU), m_{+-2} = +-2i).  "src": unresolved point sources (white
# Poisson temperature), delta <T(n) T(n')> = S(n) delta(n, n').
MODULATIONS = {"amp": {0: 1.0, 2: 1.0, -2: 1.0}, "tau": {0: -1.0, 2: -1.0, -2: -1.0}, "rot": {0: 0.0, 2: 2j, -2: -2j}}
FIELDS = ("lens", "curl") + tuple(MODULATIONS) + ("src",)
_TEB = {"T": 0, "E": 1, "B": 2}
_P = [np.diag(np.eye(3)[i]) for i in range(3)]      # projectors on T, E, B (TEB basis)


def field_pairs(fields="TEB", pairs=None):
    """Set of pairs (a, b), a, b in 0, 1, 2 (T, E, B): the field a of the plain filtered leg Xbar_a and the field b
    of the filtered map Xbar_b feeding the weighted leg (Cw Xbar_b).  fields "T", "EB" (polarization) or "TEB" take
    every pair of those fields; pairs (a list, or a comma-separated string, of "TT", "TE", "EE", "EB", "TB", "BB")
    selects Hu-Okamoto pairs instead, each pair XY meaning (X, Y) and (Y, X)."""
    if pairs is None:
        if fields not in ("T", "EB", "TEB"):
            raise ValueError(f"fields must be 'T', 'EB' or 'TEB', not {fields!r}")
        use = [i for i, c in enumerate("TEB") if c in fields]
        return {(a, b) for a in use for b in use}
    if isinstance(pairs, str):
        pairs = [p.strip() for p in pairs.split(",") if p.strip()]
    out = set()
    for p in pairs:
        q = str(p).upper()
        if len(q) != 2 or any(c not in _TEB for c in q):
            raise ValueError(f"pairs must be from TT, TE, EE, EB, TB, BB, not {p!r}")
        a, b = _TEB[q[0]], _TEB[q[1]]
        out |= {(a, b), (b, a)}
    if not out:
        raise ValueError("no pairs given")
    return out


def pairs_fields(pairs_set):
    """The fields ("T", "E", "B" letters) used by a pair set."""
    return "".join(c for i, c in enumerate("TEB") if any(i in p for p in pairs_set))


def _real(v):
    """Real array if v has no imaginary part (keeps the weights of the standard estimators real)."""
    v = np.asarray(v)
    return v.real.copy() if np.iscomplexobj(v) and not np.any(v.imag) else v


def _check_field(field):
    if field not in FIELDS:
        raise ValueError(f"field must be one of {', '.join(FIELDS)}, not {field!r}")


def _sky_top(F, pairs, field, Cw=None, Cp=None):
    """Conservative upper support of a standard spherical auto or symmetrized QE."""
    b = np.array([False, False, True])
    odd = b[:, None] ^ b[None, :]
    parity = ((Cw is None or not np.any(Cw[:, odd])) and
              (Cp is None or not np.any(np.asarray(Cp)[:, ~odd])))
    tops = [np.flatnonzero(np.any(F[:, i] != 0, axis=1)) for i in range(3)]
    top = -1
    for i, j in pairs:
        if len(tops[i]) and len(tops[j]):
            loss = 0
            if parity and ((field in ("curl", "rot")) ^ odd[i, j]):
                # Odd l1+l2+L forbids the triangle edge. Identical legs
                # also exclude l1=l2 by exchange antisymmetry.
                loss = 1 + int(i == j)
            top = max(top, int(tops[i][-1] + tops[j][-1]) - loss)
    return top


def quadratic(lmax, Cw, F, field="lens", fields="TEB", pairs=None, Lmax=None, Cperp=None):
    """Quadratic estimator of `field` (see FIELDS: "lens", "curl", "amp", "tau", "rot", "src") from the pairs of
    fields selected by fields / pairs (field_pairs), with weight spectra Cw ((lmax + 1, 3, 3), TEB basis) and filter F
    ((lmax + 1, 3, 3); the inverse covariance for GMV-type estimators, diagonal for Hu-Okamoto ones):

        lens:  xbar_LM = (a_L / 2) ([_1 V_+]_LM - [_-1 V_-]_LM),  a_L = sqrt(L(L+1)),  V_+- = <Xbar, eth^+- X^w>;
        curl:  xbar_LM = -i (a_L / 2) ([_1 V_+]_LM + [_-1 V_-]_LM);
        modulations:  xbar_LM = [<Xbar, m X^w>]_LM;    src:  xbar_LM = (1/2) [Tbar^2]_LM (Cw is not used),

    with <Xbar, Y> = Tbar Y_T + (1/2)[conj(_2 Pbar) _2 Y + conj(_-2 Pbar) _-2 Y] = Tbar Y_T + Qbar Q_Y + Ubar U_Y and
    X^w = Cw Xbar, both restricted to the selected pairs.  A curl potential Omega deflects by (-d_y Omega, d_x Omega)
    in the flat-sky limit (minus the convention of lensing_bispectrum/code/qe.py, whose curl estimator therefore has
    the opposite sign).  These are the maximum-likelihood (optimal) separable forms
    when Cw is the response spectrum (the lensed gradient spectra for lensing, the lensed spectra otherwise) and F
    the inverse covariance.  Cperp (lensing and curl): perpendicular gradient spectra added to the weights as in
    FullSkyBiases (eth^+ and eth^- act on X^w with Cw + i Cperp and Cw - i Cperp, spin basis)."""
    _check_field(field)
    pr = field_pairs(fields, pairs)
    Lmax = 2 * lmax if Lmax is None else Lmax
    l = np.arange(lmax + 1.0)
    F = np.asarray(F)
    if len(F) < lmax + 1:
        raise ValueError(f"F ends at {len(F) - 1} < lmax = {lmax}")
    F = F[:lmax + 1]
    if field == "src":
        if pr != {(0, 0)}:
            raise ValueError("the point-source estimator is temperature only (fields='T' or pairs='TT')")
        h = 0.5 * np.ones(Lmax + 1)
        est = Estimator([Term(Leg(0, {0: np.ones(lmax + 1)}), Leg(0, {0: np.ones(lmax + 1)}), h)], F, field)
        est.standard = True
        est.sky_top = _sky_top(F, pr, field)
        return est
    if field == "rot" and pr == {(0, 0)}:
        raise ValueError("the polarization rotation estimator requires polarization (not fields='T' or pairs='TT')")
    Cw = np.asarray(Cw)
    if len(Cw) < lmax + 1:
        raise ValueError(f"Cw ends at {len(Cw) - 1} < lmax = {lmax}")
    Cw = Cw[:lmax + 1]
    lens = field in ("lens", "curl")
    if not lens and Cperp is not None and np.any(Cperp):
        raise ValueError("Cperp only enters lensing and curl weights")
    use_perp = lens and Cperp is not None and np.any(Cperp)
    if use_perp:
        Cperp = np.asarray(Cperp)
        if len(Cperp) < lmax + 1:
            raise ValueError(f"Cperp ends at {len(Cperp) - 1} < lmax = {lmax}")
    # group the plain-leg fields a by the set of fields b they pair with: one plain leg per group and spin
    groups = {}
    for a in range(3):
        bs = frozenset(b for (aa, b) in pr if aa == a)
        if bs:
            groups.setdefault(bs, []).append(a)
    aL = np.sqrt(np.arange(Lmax + 1.0) * np.arange(1, Lmax + 2.0))
    terms = []
    for bs, aset in groups.items():
        Pa, Pb = sum(_P[a] for a in aset), sum(_P[b] for b in bs)
        Sa = op_to_spin(Pa[None])[0]                         # plain leg: _sXbar restricted to the fields aset
        # weighted leg X^w_s = sum_c W[l, s, c] Xbar_c from the fields bs (with +-i Cperp for eth^+-)
        W0 = op_to_spin(Cw @ Pb)
        Wsg = {1: W0, -1: W0}
        if use_perp:
            Wp = 1j * op_to_spin(np.asarray(Cperp)[:lmax + 1] @ Pb)
            Wsg = {1: W0 + Wp, -1: W0 - Wp}
        for s in COMPS:
            js = COMPS.index(-s)
            A = {c: _real(Sa[js, COMPS.index(c)] * np.ones(lmax + 1) * (1.0 if s == 0 else 0.5)) for c in COMPS
                 if Sa[js, COMPS.index(c)] != 0}                # conj(_s Xbar^(aset)) = _-s Xbar^(aset)
            if not A:
                continue
            if lens:
                for sgn in (1, -1):
                    h = (0.5 * aL if sgn == 1 else -0.5 * aL) if field == "lens" else -0.5j * aL
                    # eth  sY = sqrt((l-s)(l+s+1)) (s+1)Y;   ethbar sY = -sqrt((l+s)(l-s+1)) (s-1)Y
                    d = (np.sqrt(np.maximum((l - s) * (l + s + 1), 0)) if sgn == 1
                         else -np.sqrt(np.maximum((l + s) * (l - s + 1), 0)))
                    B = {c: _real(Wsg[sgn][:, COMPS.index(s), COMPS.index(c)] * d) for c in COMPS
                         if np.any(Wsg[sgn][:, COMPS.index(s), COMPS.index(c)] != 0)}
                    terms.append(Term(Leg(-s, A), Leg(s + sgn, B), h))     # B may be empty (zero weights)
            else:
                m = MODULATIONS[field][s]          # in h, so that the leg spectra stay real (fast N1 kernels)
                B = {c: _real(W0[:, COMPS.index(s), COMPS.index(c)]) for c in COMPS
                     if m != 0 and np.any(W0[:, COMPS.index(s), COMPS.index(c)] != 0)}
                if m != 0:
                    terms.append(Term(Leg(-s, A), Leg(s, B), _real(m * np.ones(Lmax + 1))))
    est = Estimator(terms, F, field)
    est.sky_top = _sky_top(F, pr, field, Cw, Cperp if use_perp else None)
    est.standard = True             # built here: the M <-> -M symmetry check of FullSkyBiases.N1u_lowL applies
    return est


def lensing(lmax, Cw, F, fields="TEB", Lmax=None, curl=False, Cperp=None, pairs=None):
    """Estimator of the lensing potential (curl=True: of the curl potential) from the fields in `fields`
    ("T", "EB" = polarization, "TEB") or the Hu-Okamoto pairs `pairs`, with weight spectra Cw ((lmax + 1, 3, 3), TEB
    basis; normally the gradient spectra) and filter F (see quadratic):

        xbar_LM = (a_L / 2) ([_1 V_+]_LM - [_-1 V_-]_LM),      a_L = sqrt(L(L+1)),
        V_+- = Tbar eth^+- T^w + (1/2) [conj(_2 Pbar) eth^+- _2 P^w + conj(_-2 Pbar) eth^+- _-2 P^w],   X^w = Cw Xbar,

    i.e. xbar = -div(sum_fields Xbar grad X^w) in harmonic space; with F the inverse covariance this is the GMV
    estimator, with diagonal F and fields restricted it is a Hu-Okamoto one.  For the curl potential the
    combination is -i (a_L / 2) ([_1 V_+]_LM + [_-1 V_-]_LM).

    Cperp: TEB matrix of perpendicular gradient spectra (spectra.matrices) to include in the weights, so that the
    weights match the non-perturbative response of FullSkyBiases(..., Cperp=Cperp): eth^+ and eth^- then act on
    X^w with Cw + i Cperp and Cw - i Cperp respectively (spin basis), for which N0 equals the response."""
    return quadratic(lmax, Cw, F, "curl" if curl else "lens", fields, pairs, Lmax, Cperp)


def inverse_filter(Ctot, lmin, lmax_T, lmax_P, joint=True, lmin_P=None):
    """Inverse-covariance filter (lmax + 1, 3, 3) with multipole cuts, T in lmin..lmax_T and E, B in lmin_P..lmax_P
    (lmin_P defaults to lmin; l < 2 is never used): joint=True inverts the TEB matrix (GMV) where T and E are both
    used, joint=False filters T, E, B separately (Hu-Okamoto)."""
    Ctot = np.asarray(Ctot)
    n = len(Ctot)
    l = np.arange(n)
    lmin_P = lmin if lmin_P is None else lmin_P
    okT, okP = (l >= max(lmin, 2)) & (l <= lmax_T), (l >= max(lmin_P, 2)) & (l <= lmax_P)
    F = np.zeros((n, 3, 3))
    tt, ee, bb, te = Ctot[:, 0, 0], Ctot[:, 1, 1], Ctot[:, 2, 2], Ctot[:, 0, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        both = okT & okP & joint & (tt * ee - te ** 2 > 0)
        det = np.where(both, tt * ee - te ** 2, 1.0)
        F[:, 0, 0] = np.where(both, ee / det, np.where(okT, 1 / tt, 0.0))
        F[:, 1, 1] = np.where(both, tt / det, np.where(okP, 1 / ee, 0.0))
        F[:, 0, 1] = F[:, 1, 0] = np.where(both, -te / det, 0.0)
        F[:, 2, 2] = np.where(okP, 1 / bb, 0.0)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)       # vanishing spectra: mode not used


def pad(est, lmax):
    """The estimator est with its filter and leg weights padded with zeros to a larger lmax (the same estimator), e.g.
    to cross it with an estimator of larger lmax."""
    if lmax < est.lmax:
        raise ValueError(f"cannot pad to lmax = {lmax} < est.lmax = {est.lmax}")
    n = lmax + 1 - (est.lmax + 1)

    def leg(g):
        return Leg(g.s, {c: np.pad(np.asarray(w)[:est.lmax + 1], (0, n)) for c, w in g.w.items()})
    F = np.concatenate([est.F, np.zeros((n, 3, 3))])
    out = Estimator([Term(leg(t.A), leg(t.B), t.h) for t in est.terms], F, est.field)
    for k in ("standard", "real_field"):
        if getattr(est, k, False):
            setattr(out, k, True)
    out.sky_top = getattr(est, "sky_top", 2 * est.lmax)
    return out


def harden(x, sources, coeffs):
    """Bias-hardened estimator xbar - sum_j a^j_L sbar^j (unnormalized), for estimators sources[j] with the same
    filter and lmax as x and coefficient arrays coeffs[j] = a^j_L (Reconstruction.hardened chooses them so that the
    response to each source field vanishes).  A general separable estimator for the field of x."""
    sources, coeffs = list(sources), list(coeffs)
    if len(sources) != len(coeffs):
        raise ValueError("sources and coeffs must have the same length")
    terms = list(x.terms)
    for s, a in zip(sources, coeffs):
        if s.lmax != x.lmax or not np.array_equal(s.F, x.F):
            raise ValueError("the source estimators must have the filter and lmax of x")
        a = np.asarray(a)
        for t in s.terms:
            h = np.asarray(t.h)[:len(a)]
            terms.append(Term(t.A, t.B, -a[:len(h)] * h))
    out = Estimator(terms, x.F, x.field)
    # real a_L: still an estimator of a real field, xbar_L-M = (-1)^M conj(xbar_LM) at every L
    out.real_field = all(getattr(e, "standard", False) for e in [x] + sources) and all(np.isrealobj(a) for a in coeffs)
    out.sky_top = max(getattr(e, "sky_top", 2 * e.lmax) for e in [x] + sources)
    return out
