"""
Quadratic estimators as lists of products of spin-weighted, filtered maps ("legs").

Sky fields X^a, a in (T, E, B); spin components _0X = T, _{+-2}X = -(E +- iB) (so that _{+-2}X(n) = Q +- iU).
Filtered fields Xbar = F_l X with F_l any 3x3 matrix per multipole (TEB basis), zero outside the multipole cuts.

  Leg(s, w):      A(n) = sum_a sum_lm w^a_l [_a Xbar]_lm  sY_lm(n)   any integer s; w = {a: w^a_l}, a in (0, 2, -2),
                                                                    w^a_l real or complex
  Term(A, B, h):  the spin S = s_A + s_B product map A(n) B(n), with spin-S coefficients
                  d_LM = int d^2n conj(SY_LM(n)) A(n) B(n), contributes h_L d_LM
  Estimator:      xbar_LM = sum_terms h_L d_LM  (unnormalized);  xhat = xbar / R_L.

Several data maps (e.g. a foreground-cleaned map for one leg, or data splits): Leg.data is the index of the map that the leg
is made from, and the estimator then has one filter F for each map.  All the maps see the same sky, so the response and
N1 depend on the maps only through the filters; N0 needs the covariance of the maps.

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


# The parity-even spectra varied in the response and N1. TE varies both off-diagonal entries.
_TEB_INDEX = {"TT": (0, 0), "EE": (1, 1), "BB": (2, 2), "TE": (0, 1)}


def _check_spectra_keys(spectra):
    keys = [spectra] if isinstance(spectra, str) else list(spectra)
    if set(keys) - set(_TEB_INDEX):
        raise ValueError(f"spectra must be from {', '.join(_TEB_INDEX)}, not {keys}")
    return keys


def _spin_basis(spectra):
    """Derivatives of the spin covariance matrix with respect to the parity-even TEB spectra."""
    return [cov_to_spin(teb_matrix(0, **{k: [1.0]}))[0].real for k in spectra]


def _used_fields(ests, data=None):
    """Boolean arrays (T, E, B) over l = 0..lmax: where any leg of the estimators `ests` uses the field (data: a data
    map for each estimator, to count only the legs made from it)."""
    lmax = ests[0].lmax
    used = [np.zeros(lmax + 1, dtype=bool) for _ in range(3)]
    for k, est in enumerate(ests):
        for t in est.terms:
            for leg in (t.A, t.B):
                if data is not None and leg.data != data[k]:
                    continue
                W = np.zeros((lmax + 1, 3), dtype=complex)
                for b, w in est.cW(leg).items():
                    W[:, COMPS.index(b)] = np.asarray(w)[:lmax + 1]
                V = np.abs(W @ _U)
                tol = 1e-12 * V.max(axis=1)              # round-off of a joint filter is not a used field
                for i in range(3):
                    used[i] |= V[:, i] > tol
    return used


def _cov_ranges(x, y, C, data=(None, None)):
    """{(a, b): largest l} for the field pairs <X_a Y_b> (a, b in 0..2 for T, E, B) that enter N0 of the estimators x and y: a used by
    x (in its data map data[0], None: any) and b by y (data[1]), where the model covariance C is nonzero."""
    ux, uy = (_used_fields([e], None if d is None else [d]) for e, d in ((x, data[0]), (y, data[1])))
    C = np.asarray(C)[:x.lmax + 1]
    out = {}
    for a in range(3):
        for b in range(3):
            l = np.flatnonzero(ux[a] & uy[b] & (C[:, a, b] != 0))
            if len(l):
                out[a, b] = int(np.flatnonzero(ux[a] & uy[b])[-1])
    return out


def _sky_maps(sky, nmaps, names="TEB", ests=()):
    """[(T, E, B) of each data map] from the fields of a sky, each an array (or None), or a tuple or list of one array per
    data map for an estimator of several maps (a single array or None: the same for all the maps, not allowed if one of ests is a
    Reconstruction of maps with different noise)."""
    out, differ = [], not all(getattr(e, "one_map", True) for e in ests)
    for a, n in zip(sky, names):
        if isinstance(a, (tuple, list)):
            if len(a) != nmaps:
                raise ValueError(f"{n} has {len(a)} maps, and the estimator uses {nmaps}")
            out.append(tuple(a))
        elif differ and a is not None:
            raise ValueError(f"{n} must be a tuple of the {nmaps} data maps, whose noise differs (noise_cross)")
        else:
            out.append((a,) * nmaps)
    return list(zip(*out))


def _check_fields(ests, sky, names, data=None):
    """Raise when a field of the sky (T, E, B) that the estimators use is None, rather than counting it as zero."""
    if any(a is None for a in sky):
        for a, u, n in zip(sky, _used_fields(ests, data), names):
            if a is None and np.any(u):
                raise ValueError(f"the estimator uses the field {n}, which is None (pass zeros for a vanishing field)")


def _psd_sqrt(M):
    """Symmetric square roots of a stack of covariance matrices, non-negative definite to round-off (_check_psd)."""
    w, v = np.linalg.eigh(M)
    return np.einsum("...ab,...b,...cb->...ac", v, np.sqrt(np.clip(w, 0, None)), v)


def _joint_cov(C):
    """(l, 3n, 3n) covariance of the T, E, B of n data maps from the array (n, n, l, 3, 3) of their covariances."""
    if C.ndim != 5 or C.shape[0] != C.shape[1] or C.shape[-2:] != (3, 3):
        raise ValueError("expected the covariances (n, n, lmax + 1, 3, 3) of n data maps")
    n = len(C)
    J = np.moveaxis(C, 2, 0).transpose(0, 1, 3, 2, 4).reshape(C.shape[2], 3 * n, 3 * n)
    if not np.allclose(J, np.swapaxes(J, 1, 2), rtol=1e-10, atol=0):
        raise ValueError("the covariance of the maps j and i must be the transpose of that of i and j")
    return J


def _check_psd(C):
    """Raise unless the covariance matrices are non-negative definite, to round-off of their correlation matrices."""
    if C.ndim < 2 or C.shape[-1] != C.shape[-2] or C.shape[-1] % 3 or not np.all(np.isfinite(C)):
        raise ValueError("expected finite 3 x 3 covariance matrices")
    d = np.sqrt(np.abs(np.einsum("...ii->...i", C)))
    d = np.where(d > 0, d, 1.0)
    cor = C / d[..., :, None] / d[..., None, :]
    if not np.allclose(cor, np.swapaxes(cor, -1, -2), rtol=1e-12, atol=1e-12):
        raise ValueError("the covariance matrices must be symmetric")
    if C.size and np.linalg.eigvalsh(cor).min() < -1e-6:
        raise ValueError("the covariance matrices are not non-negative definite (e.g. TE^2 > TT EE)")


def _cov_blocks(C, x, y, name="Ctot"):
    """The covariances of the data maps of the estimator x with those of y: [i][j] -> (lmax + 1, 3, 3), from an array of
    that shape (all the maps have this covariance: they are one map with different filters) or (nx, ny, lmax + 1, 3, 3)."""
    C = np.asarray(C)
    if C.ndim == 3:
        return [[C] * y.nmaps for _ in range(x.nmaps)]
    if C.ndim != 5 or C.shape[:2] != (x.nmaps, y.nmaps):
        raise ValueError(f"{name} must have the shape (lmax + 1, 3, 3), or ({x.nmaps}, {y.nmaps}, lmax + 1, 3, 3) for "
                         f"the data maps of the two estimators, not {C.shape}")
    return [[C[i, j] for j in range(y.nmaps)] for i in range(x.nmaps)]


def _data_cov_maps(cl, x, y, C0, name="cl_data", margin=0):
    """Measured spectra as an array of the shape of C0, the model covariance of the data maps of x and y: _data_cov for one
    map; for several, an array, or a dict {(i, j): spectra} of the map i of x with the map j of y, in the formats of
    _data_cov (when x is y, (j, i) follows from (i, j))."""
    C0 = np.asarray(C0)
    lmax = x.lmax

    def symmetric(d):
        """One data map with itself: <T E> and <E T> are the same spectrum"""
        for a, b in ("TE", "TB", "EB"):
            if isinstance(d, dict) and a + b in d and b + a in d and not np.allclose(d[a + b], d[b + a], rtol=1e-12, atol=0.0):
                raise ValueError(f"{name}: {a + b} and {b + a} of one data map must be the same")
        return d
    if C0.ndim == 3 and x is y:
        symmetric(cl)
    if C0.ndim == 3 and not (isinstance(cl, dict) and any(isinstance(k, tuple) for k in cl)):
        return _data_cov(cl, lmax, _cov_ranges(x, y, C0), name, margin)
    B0 = _cov_blocks(C0, x, y)
    if x.nmaps == y.nmaps == 1:                       # one pair of maps: also the formats of _data_cov
        if isinstance(cl, dict) and not any(isinstance(k, tuple) for k in cl):
            cl = {(0, 0): cl}
        elif not isinstance(cl, dict) and np.ndim(cl) == 3:
            cl = np.asarray(cl)[None, None]
    if not isinstance(cl, dict):
        cl = np.asarray(cl)
        if cl.ndim != 5 or cl.shape[:2] != (x.nmaps, y.nmaps) or cl.shape[3:] != (3, 3) or cl.shape[2] < lmax + 1:
            raise ValueError(f"{name} must be a dict {{(i, j): spectra}} or an array ({x.nmaps}, {y.nmaps}, lmax + 1, 3, 3)")
        return cl[:, :, :lmax + 1]
    bad = [k for k in cl if not (isinstance(k, tuple) and len(k) == 2 and 0 <= k[0] < x.nmaps and 0 <= k[1] < y.nmaps)]
    if bad:
        raise ValueError(f"{name}: the keys are pairs (map of the first estimator, map of the second), not {bad[0]!r}")
    out = np.zeros((x.nmaps, y.nmaps, lmax + 1, 3, 3))
    for i in range(x.nmaps):
        for j in range(y.nmaps):
            flip = (i, j) not in cl and x is y and (j, i) in cl
            key = (j, i) if flip else (i, j)
            need = _cov_ranges(x, y, B0[key[0]][key[1]], key)
            if key not in cl:
                if need:
                    raise ValueError(f"{name} is missing the spectra of the maps {(i, j)}")
                continue
            if x is y and i == j:
                symmetric(cl[key])
            C = _data_cov(cl[key], lmax, need, f"{name}[{key}]", margin)
            out[i, j] = np.swapaxes(C, 1, 2) if flip else C
    return out


def _data_cov(cl, lmax, need, name="cl_data", margin=0):
    """(lmax + 1, 3, 3) TEB matrix <X_a Y_b> of measured spectra: an array of that shape (or longer), or a dict with any of
    TT, EE, BB, TE, TB, EB, and, when X and Y are different maps, ET, BT, BE: TE is the spectrum of T of the first map
    with E of the second, and ET (default TE) of E of the first with T of the second.  need: _cov_ranges, the largest multipole at
    which the estimators use each pair; those must be given, and reach it plus `margin` (the flat sky interpolates to half
    a multipole above the cut and needs 1).  Other spectra are optional, and all are zero beyond their end."""
    if not isinstance(cl, dict):
        C = np.asarray(cl)
        if C.ndim != 3 or C.shape[1:] != (3, 3) or len(C) < lmax + 1:
            raise ValueError(f"{name} must be a dict of spectra or an (lmax + 1, 3, 3) TEB matrix to lmax = {lmax}")
        return C[:lmax + 1]
    keys = {a + b: (i, j) for i, a in enumerate("TEB") for j, b in enumerate("TEB")}
    bad = set(cl) - set(keys)
    if bad:
        raise ValueError(f"unknown spectra {sorted(bad)} (expected TT, EE, BB, TE, TB, EB, and ET, BT, BE for different maps)")
    C = np.zeros((lmax + 1, 3, 3))
    missing = set()
    for k, (i, j) in keys.items():
        given = k if k in cl else k[::-1]
        if given not in cl:
            if (i, j) in need:
                missing.add(k if i <= j else k[::-1])
            continue
        c = np.asarray(cl[given], float)
        top = min(lmax, need[i, j] + margin) if (i, j) in need else -1
        if c.ndim != 1 or len(c) < top + 1:
            raise ValueError(f"{name}[{given!r}] must be one-dimensional to at least " + (
                f"lmax = {lmax}" if top == lmax else f"l = {top}, the estimator's cut for these fields"))
        n = min(len(c), lmax + 1)
        C[:n, i, j] = c[:n]
    if missing:
        raise ValueError(f"{name} is missing required spectra {sorted(missing)} used by the estimator")
    return C


def _output_lmax(lmax, *ests):
    """Default largest multipole of the results for estimators ests: 2 lmax, or the end of their weights h_L (beyond
    which the results are zero) if that is lower."""
    return min([max(len(np.atleast_1d(t.h)) for t in e.terms) - 1 for e in ests if e.terms] + [2 * lmax])


@dataclass
class Leg:
    s: int
    w: dict
    data: int = 0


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
        """terms: list of Term; F: (lmax + 1, 3, 3) filter in the TEB basis, or (nmaps, lmax + 1, 3, 3) with one filter
        for each data map (Leg.data); field: what it reconstructs (FIELDS, used
        as the default for responses), or None for a general estimator."""
        self.terms = list(terms)
        self.field = field
        self.F = np.array(F)                                      # (its own copy: the spin-basis filters are made from it once)
        self.F.setflags(write=False)
        if self.F.ndim not in (3, 4) or self.F.shape[-2:] != (3, 3):
            raise ValueError("F must have the shape (lmax + 1, 3, 3) or (nmaps, lmax + 1, 3, 3)")
        self.nmaps = len(self.F) if self.F.ndim == 4 else 1
        self.lmax = self.F.shape[-3] - 1
        self.Fs = [op_to_spin(self.filter(i)) for i in range(self.nmaps)]
        if any(not 0 <= leg.data < self.nmaps for t in self.terms for leg in (t.A, t.B)):
            raise ValueError(f"a leg uses a data map without a filter: Leg.data must be below nmaps = {self.nmaps}")

    def filter(self, i=0):
        """The filter (lmax + 1, 3, 3) of data map i."""
        return self.F[i] if self.F.ndim == 4 else self.F

    def cW(self, leg):
        """Kernel spectra of a leg on the unfiltered sky spin components: dict b -> w_l F^{a b}_l."""
        out = {}
        for ib, b in enumerate(COMPS):
            c = sum(np.asarray(w)[:self.lmax + 1] * self.Fs[leg.data][:, COMPS.index(a), ib] for a, w in leg.w.items())
            if np.any(c != 0):
                out[b] = c
        return out


def n1_angles(lmax):
    """Default truncation angles (radians) of the two-centre N1: the largest separation of the two estimator points, and the
    margin of the cap of lens positions around them.  5 and 4 degrees change N1 at L > 30 by less than about 1e-3 of its value (and
    1e-4 of N0) for lmax of 2000 or more; they are scaled up as 1 / lmax below that, as the kernels are wider."""
    f = min(max(1.0, 2000 / max(lmax, 1)), 12.0)
    return np.radians(5.0) * f, np.radians(4.0) * f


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
# A Profile is a source field like "src" with sources of a given shape.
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


class Profile:
    """Sources of a given shape in temperature, a field like "src" (which is u_l = 1): delta <T(n) T(n')> = int dm S(m)
    u(n - m) u(n' - m), with the harmonic profile u_l, l = 0.., so that delta <T_l1 T_l2> is that of point sources times
    u_l1 u_l2.  E.g. for clusters u_l can be the square root of the shape of their power spectrum.  The data are
    deconvolved, so the beam does not enter u_l.  The normalization of u_l sets that of S; hardened estimators do not
    depend on it.  Use it as a field: Reconstruction(exp, "T", field=Profile(u)),
    rec.hardened(Profile(u)), rec.response(field=Profile(u)) (the bispectrum kernels and N2_M are not available for the first)."""

    def __init__(self, u, name="profile"):
        self.u = np.array(u, dtype=float)
        if self.u.ndim != 1 or not np.all(np.isfinite(self.u)) or not np.any(self.u):
            raise ValueError("the profile must be a one-dimensional array of finite values u_l from l = 0, not all zero")
        self.u[self.u == 0] = 0.0                                  # (-0.0 and 0.0: equal, but with different hashes)
        self.u.setflags(write=False)
        self.name = str(name)

    def __repr__(self):
        return f"Profile({self.name!r}, lmax={len(self.u) - 1})"

    # by value, so that two copies of the same profile are the same field
    def __eq__(self, other):
        return isinstance(other, Profile) and np.array_equal(self.u, other.u)

    def __hash__(self):
        return hash(self.u.tobytes())


def _is_source(field):
    return isinstance(field, Profile) or (isinstance(field, str) and field == "src")


def _source_profile(field, lmax):
    """u_l, l = 0..lmax, of a source field."""
    if not _is_source(field):
        raise ValueError("sources must be 'src' or a Profile")
    if not isinstance(field, Profile):
        return np.ones(lmax + 1)
    if len(field.u) < lmax + 1:
        raise ValueError(f"the profile ends at l = {len(field.u) - 1} < lmax = {lmax}")
    return field.u[:lmax + 1]


def _real_if_close(z, scale=0.0):
    """z, as a real array if its imaginary part is round-off: relative to each element, or for elements that nearly cancel
    to the largest one, or to scale (the size of the terms, where all may cancel) (np.real_if_close has an absolute tolerance, and drops the phase of small numbers)."""
    z = np.asarray(z)
    if not np.iscomplexobj(z):
        return z
    a = np.abs(z)
    top = np.max(a, initial=0.0, where=np.isfinite(a))
    return z.real if np.all((np.abs(z.imag) <= 1e-8 * a + 1e-13 * top + 1e-10 * scale) | (z.imag == 0)) else z


def _term_size(est, Lmax):
    """Largest |h_L| of the terms of est at each L = 0..Lmax (1 where all vanish): the scale of its unnormalized results"""
    h = np.max([np.pad(np.abs(t.h)[:Lmax + 1], (0, max(Lmax + 1 - len(t.h), 0))) for t in est.terms], axis=0, initial=0.0)
    return np.where(h > 0, h, 1.0)


def _real_per_L(z, size):
    """_real_if_close of z[L] (or z[L, :]) relative to its scale size[L]: a weight h_L may change by any factor, and phase, with L"""
    if not np.iscomplexobj(z):
        return z
    return z if np.iscomplexobj(_real_if_close((z.T / size).T)) else z.real


def _real(v):
    """Real array if v has no imaginary part (keeps the weights of the standard estimators real)."""
    v = np.asarray(v)
    return v.real.copy() if np.iscomplexobj(v) and not np.any(v.imag) else v


def _check_field(field):
    if not (isinstance(field, Profile) or field in FIELDS):
        raise ValueError(f"field must be one of {', '.join(FIELDS)} or a Profile, not {field!r}")


def _sky_top(F, pairs, field, Cw=None, Cp=None, symmetrize=False):
    """Conservative upper support of a standard spherical auto or symmetrized QE."""
    b = np.array([False, False, True])
    odd = b[:, None] ^ b[None, :]
    parity = ((Cw is None or not np.any(Cw[:, odd])) and
              (Cp is None or not np.any(np.asarray(Cp)[:, ~odd])))
    maps_ = (F, F) if F.ndim == 3 else F                         # two maps: the plain leg from the first
    n0, n1 = ([np.flatnonzero(np.any(f[:, i] != 0, axis=1)) for i in range(3)] for f in maps_)
    # The two legs have the same field, up to the filter function
    same = F.ndim == 3 or symmetrize or not np.any(F * (1 - np.eye(3)))
    top = -1
    for i, j in pairs:
        if len(n0[i]) and len(n1[j]):
            a, b = int(n0[i][-1]), int(n1[j][-1])
            loss = 0
            if parity and ((field in ("curl", "rot")) ^ odd[i, j]):
                # Odd l1 + l2 + L forbids the edge of the triangle; for one field the response also vanishes at l1 = l2 (it is
                # antisymmetric in the legs; not for two different combinations of T and E)
                loss = 1 + int(i == j and a == b and same)
            top = max(top, a + b - loss)
    return top


def quadratic(lmax, Cw, F, field="lens", fields="TEB", pairs=None, Lmax=None, Cperp=None, symmetrize=False):
    """Quadratic estimator of `field` (see FIELDS: "lens", "curl", "amp", "tau", "rot", "src", or a Profile) from the pairs of
    fields selected by fields / pairs (field_pairs), with weight spectra Cw ((lmax + 1, 3, 3), TEB basis) and filter F
    ((lmax + 1, 3, 3); the inverse covariance for GMV-type estimators, diagonal for Hu-Okamoto ones):

        lens:  xbar_LM = (a_L / 2) ([_1 V_+]_LM - [_-1 V_-]_LM),  a_L = sqrt(L(L+1)),  V_+- = <Xbar, eth^+- X^w>;
        curl:  xbar_LM = -i (a_L / 2) ([_1 V_+]_LM + [_-1 V_-]_LM);
        modulations:  xbar_LM = [<Xbar, m X^w>]_LM;    src:  xbar_LM = (1/2) [Tbar^2]_LM (Cw is not used;
        for a Profile, of the filtered map convolved with it, u_l Tbar_lm),

    with <Xbar, Y> = Tbar Y_T + (1/2)[conj(_2 Pbar) _2 Y + conj(_-2 Pbar) _-2 Y] = Tbar Y_T + Qbar Q_Y + Ubar U_Y and
    X^w = Cw Xbar, both restricted to the selected pairs.  These are the maximum-likelihood (optimal) separable forms
    when Cw is the response spectrum (the lensed gradient spectra for lensing, the lensed spectra otherwise) and F
    the inverse covariance.  Cperp (lensing and curl): perpendicular gradient spectra added to the weights as in
    FullSkyBiases (eth^+ and eth^- act on X^w with Cw + i Cperp and Cw - i Cperp, spin basis).

    Sign of the curl: the deflection is grad phi + curl Omega = grad phi + (-d_y Omega, d_x Omega) on the flat and the
    full sky, with (x, y) the directions of (theta, phi) on the sphere, where it is -eth(phi + i Omega).  This is the
    convention of Hirata & Seljak (2003), and of healpy and lenspyx: sqrt(L(L+1)) (phi_LM, Omega_LM) are the gradient and
    curl coefficients of the spin-1 deflection.  Cooray et al. (2005), Pratten & Lewis (2016) and Robertson & Lewis (2023)
    use the opposite sign, so their curl estimator is minus this one.  With norm="kappa" the estimator measures the
    rotation omega = -(1/2) lap Omega = L(L+1) Omega / 2, as kappa = -(1/2) lap phi.

    F of shape (2, lmax + 1, 3, 3): an estimator of two data maps with these filters, Xbar from map 0 and X^w (the
    gradient leg) from map 1; symmetrize=True: the mean of this and of the one with the maps exchanged."""
    _check_field(field)
    pr = field_pairs(fields, pairs)
    Lmax = 2 * lmax if Lmax is None else Lmax
    l = np.arange(lmax + 1.0)
    F = np.asarray(F)
    if F.shape[-3] < lmax + 1:
        raise ValueError(f"F ends at {F.shape[-3] - 1} < lmax = {lmax}")
    F = F[..., :lmax + 1, :, :]
    two = F.ndim == 4
    if F.ndim not in (3, 4) or (two and len(F) != 2):
        raise ValueError("F must be one filter (lmax + 1, 3, 3) or two (2, lmax + 1, 3, 3)")
    if symmetrize and not two:
        raise ValueError("symmetrize is for an estimator of two data maps")

    def build(terms, top):
        if two:                                       # (plain leg A from map 0, weighted leg B from map 1)
            t1 = [Term(t.A, Leg(t.B.s, t.B.w, 1), t.h) for t in terms]
            if symmetrize:
                t1 = [Term(Leg(t.A.s, t.A.w, i), Leg(t.B.s, t.B.w, 1 - i), 0.5 * t.h) for i in (0, 1) for t in terms]
            terms = t1
        est = Estimator(terms, F, field)
        est.sky_top = top
        est.standard = True        # built here: the M <-> -M symmetry check of FullSkyBiases.N1u_lowL applies
        return est
    if _is_source(field):
        if pr != {(0, 0)}:
            raise ValueError("the estimator is temperature only (fields='T' or pairs='TT')")
        h, u = 0.5 * np.ones(Lmax + 1), np.array(_source_profile(field, lmax))
        return build([Term(Leg(0, {0: u}), Leg(0, {0: u}), h)], _sky_top(F, pr, field))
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
    return build(terms, _sky_top(F, pr, field, Cw, Cperp if use_perp else None, symmetrize))


def lensing(lmax, Cw, F, fields="TEB", Lmax=None, curl=False, Cperp=None, pairs=None):
    """Estimator of the lensing potential (curl=True: of the curl potential) from the fields in `fields`
    ("T", "EB" = polarization, "TEB") or the Hu-Okamoto pairs `pairs`, with weight spectra Cw ((lmax + 1, 3, 3), TEB
    basis; normally the gradient spectra) and filter F (see quadratic):

        xbar_LM = (a_L / 2) ([_1 V_+]_LM - [_-1 V_-]_LM),      a_L = sqrt(L(L+1)),
        V_+- = Tbar eth^+- T^w + (1/2) [conj(_2 Pbar) eth^+- _2 P^w + conj(_-2 Pbar) eth^+- _-2 P^w],   X^w = Cw Xbar,

    i.e. xbar = -div(sum_fields Xbar grad X^w) in harmonic space; with F the inverse covariance this is the GMV
    estimator, with diagonal F and fields restricted it is a Hu-Okamoto one.  For the curl potential the
    combination is -i (a_L / 2) ([_1 V_+]_LM + [_-1 V_-]_LM) (see quadratic for its sign convention).

    Cperp: TEB matrix of perpendicular gradient spectra (spectra.matrices) to include in the weights, so that the
    weights match the non-perturbative response of FullSkyBiases(..., Cperp=Cperp): eth^+ and eth^- then act on
    X^w with Cw + i Cperp and Cw - i Cperp respectively (spin basis), for which N0 equals the response."""
    return quadratic(lmax, Cw, F, "curl" if curl else "lens", fields, pairs, Lmax, Cperp)


def squeezed(lmax, Cw, F, kind="shear", Lmax=None, symmetrize=False):
    """Approximate shear and dilation estimators of the lensing potential from the temperature: the flat-sky limit L << l of
    the optimal weights with C_l a continuous function of l (its logarithmic slope enters), split by the dependence on the angle theta
    between L and l (Schaan & Ferraro 2019, arXiv:1804.06403).  To leading order in L / l the lensing response is

        (L.l1) C_l1 + (L.l2) C_l2 -> (L^2 / 2) [2 C_l + dC_l/dln l + dC_l/dln l cos 2 theta],

    and kind="shear" keeps the cos 2 theta part, and "dilation" (or magnification) the rest.  Only this choice of weights is flat-sky: they
    are applied to a full-sky map with spherical transforms, where l is the multipole of one of the two legs (the other has
    no dependence on l apart from the band limits), and L^2 and l^2 are replaced by products of spin factors:

        xbar_LM = (b_L / 8) ([_2 V_+]_LM + [_-2 V_-]_LM),  V_+- = T sum_lm g_l T_lm _+-2 Y_lm,
            g_l = b_l / (l(l+1)) dC_l/dln l F_l^2,  b_l = sqrt((l-1) l (l+1) (l+2))    (shear, as Qu, Challinor & Sherwin
            2023, arXiv:2208.14988);
        xbar_LM = (L(L+1) / 4) [T sum_lm g_l T_lm Y_lm]_LM,  g_l = (dC_l/dln l + 2 C_l) F_l^2    (dilation, by analogy),

    with C_l = Cw[l, 0, 0] and F_l = F[l, 0, 0] (the inverse total spectrum) for the T multipoles that the filter uses.
    The response, N0 and N1 of these weights are computed without the approximation, so the estimates are correctly normalized at every
    L.  What the limit costs is the variance at higher L and, for the shear, the exact orthogonality to isotropic signals, which holds only to
    leading order in L / l.  moments.moment has the exact spherical decomposition.  The
    normalization is that of quadratic(): N0 is close to the response at low L.  At L near l the weights are far from optimal, and
    the response goes through zero, where the noise of the normalized estimate is infinite.  The shear has no L < 2.
    F of shape (2, lmax + 1, 3, 3) and symmetrize: as for quadratic, with g_l applied to map 1, and F_l^2 the
    product of the filters of the two maps (at an l where only map 1 is used, the square of its filter).  This is a good choice
    for L well below l; at higher L, leave out the multipoles where a map is mostly noise (a cut, not a large noise)."""
    if kind not in ("shear", "dilation"):
        raise ValueError(f"kind must be 'shear' or 'dilation', not {kind!r}")
    F, Cw = np.asarray(F), np.asarray(Cw)
    if min(F.shape[-3], len(Cw)) < lmax + 1:
        raise ValueError(f"F and Cw must reach lmax = {lmax}")
    two = F.ndim == 4
    if F.ndim not in (3, 4) or (two and len(F) != 2):
        raise ValueError("F must be one filter (lmax + 1, 3, 3) or two (2, lmax + 1, 3, 3)")
    if not two and symmetrize:
        raise ValueError("symmetrize is for an estimator of two data maps")
    f = [np.array(a[:lmax + 1, 0, 0]) for a in (F if two else [F])]
    Lmax = 2 * lmax if Lmax is None else Lmax
    l, L, C = np.arange(lmax + 1.0), np.arange(Lmax + 1.0), Cw[:lmax + 1, 0, 0]
    dC = l * np.gradient(C)
    b = lambda n: np.sqrt(np.maximum((n - 1) * n * (n + 1) * (n + 2), 0))
    if kind == "shear":
        g, h, spins = b(l) / np.maximum(l * (l + 1), 1) * dC, b(L) / 8, (2, -2)
    else:
        g, h, spins = dC + 2 * C, L * (L + 1) / 4, (0,)
    terms = []
    for i, j in ([(0, 1), (1, 0)] if symmetrize else [(0, len(f) - 1)]):
        # the unfiltered map i, in the range of its filter; F_l^2 is the product of the filters of the two maps, or that of map j
        # alone where map i has no data (they are for the other mode of the pair, which is at a similar l)
        plain = np.divide(1.0, f[i], out=np.zeros(lmax + 1), where=f[i] != 0)
        terms += [Term(Leg(0, {0: plain}, i), Leg(s, {0: g * np.where(f[i] != 0, f[i], f[j])}, j), h * (0.5 if symmetrize else 1.0)) for s in spins]
    FT = [teb_matrix(lmax, TT=a) for a in f]
    est = Estimator(terms, np.array(FT) if two else FT[0], "lens")
    est.sky_top = _sky_top(est.F, {(0, 0)}, "lens")
    est.standard = True
    return est


def inverse_filter(Ctot, lmin, lmax_T, lmax_P, joint=True, lmin_P=None):
    """Inverse-covariance filter (lmax + 1, 3, 3) with multipole cuts, T in lmin..lmax_T and E, B in lmin_P..lmax_P
    (lmin_P defaults to lmin; l < 2 is never used): joint=True inverts the TEB matrix (GMV) of the fields used at each l,
    joint=False filters T, E, B separately (Hu-Okamoto)."""
    Ctot = np.asarray(Ctot)
    n = len(Ctot)
    l = np.arange(n)
    lmin_P = lmin if lmin_P is None else lmin_P
    okT, okP = (l >= max(lmin, 2)) & (l <= lmax_T), (l >= max(lmin_P, 2)) & (l <= lmax_P)
    F = np.zeros((n, 3, 3))
    dg = np.einsum("lii->li", Ctot)
    use = np.stack([okT, okP, okP], 1) & ~np.isposinf(dg)                                      # (infinite noise: not observed)
    both = use[:, :, None] & use[:, None]
    d = np.where(use, np.sqrt(np.abs(dg)), 0.0)
    d2, top = d[:, :, None] * d[:, None], np.max(d, axis=1)[:, None, None] ** 2
    C = np.where(both, Ctot, 0.0)
    bad = (np.isnan(C) | (np.abs(C - np.swapaxes(C, 1, 2)) > 1e-10 * np.where(d2 > 0, d2, top))
           | ((d2 == 0) & (np.abs(C) > 1e-10 * top)))
    bad = bad.any((1, 2))
    if np.any(bad):
        raise ValueError("the covariance is not a symmetric covariance matrix (it is not a number, not symmetric, or has a "
                         f"correlation with a field of zero power) at l = {np.flatnonzero(bad)[0]}")
    tt, ee, bb, te = Ctot[:, 0, 0], Ctot[:, 1, 1], Ctot[:, 2, 2], Ctot[:, 0, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        bad = okT & (tt < 0) | okP & ((ee < 0) | (bb < 0)) | okT & okP & (te ** 2 > tt * ee * (1 + 1e-10))
        if np.any(bad):
            raise ValueError("the covariance is not non-negative definite (a negative power, or TE^2 > TT EE) at l = "
                             f"{np.flatnonzero(bad)[0]}")
        bad = okT & okP & joint & (tt * ee > 0) & (te ** 2 >= tt * ee)
        if np.any(bad):
            raise ValueError(f"T and E are fully correlated at l = {np.flatnonzero(bad)[0]}: the covariance has no inverse")
        both = okT & okP & joint & np.isfinite(tt) & np.isfinite(ee) & (tt * ee - te ** 2 > 0)       # (infinite noise: not observed)
        det = np.where(both, tt * ee - te ** 2, 1.0)
        F[:, 0, 0] = np.where(both, ee / det, np.where(okT, 1 / tt, 0.0))
        F[:, 1, 1] = np.where(both, tt / det, np.where(okP, 1 / ee, 0.0))
        F[:, 0, 1] = F[:, 1, 0] = np.where(both, -te / det, 0.0)
        F[:, 2, 2] = np.where(okP, 1 / bb, 0.0)
    if joint:                                                    # correlations of B (not in a parity-even sky): the general inverse
        for i in np.flatnonzero(okP & np.isfinite(bb) & np.any(Ctot[:, :2, 2] != 0, axis=1)):
            use = np.flatnonzero(np.array([okT[i], True, True]) & np.isfinite(np.diagonal(Ctot[i])) & (np.diagonal(Ctot[i]) > 0))
            if np.linalg.eigvalsh(Ctot[i][np.ix_(use, use)])[0] <= 0:
                raise ValueError(f"the covariance is not positive definite at l = {i}")
            F[i] = 0
            F[i][np.ix_(use, use)] = np.linalg.inv(Ctot[i][np.ix_(use, use)])
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)       # vanishing spectra: mode not used


def _up_to_sign(h):
    """(sign, sign * h) with the first nonzero element of sign * h positive (or positive imaginary), and no negative zeros: the
    same array for h and -h"""
    nz = np.flatnonzero(h)
    first = complex(h[nz[0]]) if len(nz) else 0j
    sign = -1.0 if first.real < 0 or (first.real == 0 and first.imag < 0) else 1.0
    return sign, sign * h + 0.0


def _signed_groups(terms, Lmax, key):
    """The terms grouped by spin and h up to a sign, for one transform of the sum of the products of each group: a list of
    (S, h, signs, terms, name), the sum being h_L times that of sign x product.  name identifies the summed product, from
    key(term), which identifies the product of a term; its overall sign is chosen so that groups with opposite sums agree."""
    groups = {}
    for t in terms:
        sign, h = _up_to_sign(np.asarray(t.h)[:Lmax + 1])
        if not len(h):
            continue
        groups.setdefault((t.S, h.tobytes()), [h, []])[1].append((key(t), sign, t))
    out = []
    for (S, _), (h, g) in groups.items():
        g.sort(key=lambda x: x[:2])
        s0 = g[0][1]
        signs = [s0 * s for _, s, _ in g]
        out.append((S, s0 * h, signs, [t for *_, t in g], (S, tuple(k for k, *_ in g), tuple(signs))))
    return out


def pad(est, lmax):
    """The estimator est with its filter and leg weights padded with zeros to a larger lmax (the same estimator), e.g.
    to cross it with an estimator of larger lmax."""
    if lmax < est.lmax:
        raise ValueError(f"cannot pad to lmax = {lmax} < est.lmax = {est.lmax}")
    n = lmax + 1 - (est.lmax + 1)

    def leg(g):
        return Leg(g.s, {c: np.pad(np.asarray(w)[:est.lmax + 1], (0, n)) for c, w in g.w.items()}, g.data)
    F = np.concatenate([est.F, np.zeros(est.F.shape[:-3] + (n, 3, 3))], axis=-3)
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
