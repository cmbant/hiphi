"""Operations on the n x n Fourier grids of the flat sky that use only the modes inside a band (kernels of _flat.c, or numpy
without a compiler)."""
import itertools

import ducc0
import numpy as np

from . import _clib
from ._threads import _get_ring_pool

NPAR = 400000                             # number of coefficients for which the loops over modes use threads


def run_threads(f, args, nthreads):
    """[f(a) for a in args] on threads that sleep between uses.  f must not use this pool."""
    return list(_get_ring_pool(nthreads, "kernels").map(f, args)) if nthreads > 1 and len(args) > 1 else [f(a) for a in args]


def _p(a):
    return None if a is None else a.ctypes.data


class Band:
    """The modes of a mask on the n x n grid (FFT ordering) that is symmetric in k_y and filled in each row up to a largest |k_y|, as a disc
    without the Nyquist frequency."""

    def __init__(self, mask, nthreads=1):
        self.mask, self.n, self.nthreads = np.asarray(mask, bool), len(mask), int(nthreads)
        k = np.abs(np.fft.fftfreq(self.n, 1.0 / self.n)).astype(int)
        self.h = np.ascontiguousarray(np.max(np.where(self.mask, k, -1), axis=1), np.int32)
        self.kmax = int(np.max(self.h))
        if self.kmax > (self.n - 1) // 2 or not np.array_equal(self.mask, k <= self.h[:, None]):
            raise ValueError("the band must be symmetric, filled, and exclude the Nyquist frequency")
        self._one = np.ones((self.n, self.n))

    def _coef(self, a):
        a = np.ascontiguousarray(a, np.complex128)
        if a.shape != (self.n, self.n):
            raise ValueError(f"need coefficients on the {self.n} x {self.n} grid, not {a.shape}")
        return a

    def _rows(self, f, nf=1, nthreads=None):
        """[f(i0, i1)] for ranges of rows that make up the grid."""
        nt = nthreads or self.nthreads
        nt = 1 if nf * self.n ** 2 < NPAR else min(nt, self.n)
        cut = [self.n * i // nt for i in range(nt + 1)]
        return run_threads(lambda r: f(*r), list(itertools.pairwise(cut)), nt)

    def _weight(self, w):
        return self._one if w is None else np.ascontiguousarray(w, np.float64)

    def _index(self, g):
        """Rows (and columns) of the band in the n x n grid and in a g x g grid."""
        if g < 2 * self.kmax + 1:
            raise ValueError(f"a grid of {g} is too small for the band")
        k = np.arange(-self.kmax, self.kmax + 1)
        return np.ix_(k % self.n, k % self.n), np.ix_(k % g, k % g)

    def scatter(self, g, a, b=None, w=None, e2=None, factor=1.0, single=False, nthreads=None):
        """factor w a on a g x g grid (complex; zero outside the band), or factor w e2 (a + i b) for polarization (e2 given; b=None: 0)."""
        i, o = self._index(g)
        w, e2 = self._weight(w), None if e2 is None else np.ascontiguousarray(e2, np.complex128)
        a, b = self._coef(a), None if b is None else self._coef(b)
        dll, dtype = _clib.flat(), np.complex64 if single else np.complex128
        if dll is not None:
            P, f = np.zeros((g, g), dtype), dll.scatter_s if single else dll.scatter_d
            self._rows(lambda *i: f(self.n, g, _p(self.h), factor, _p(w), _p(e2), _p(a), _p(b), _p(P), *i), 1, nthreads)
            return P
        P = np.zeros((g, g), dtype)
        x = a if b is None else a + 1j * b
        P[o] = (factor * np.where(self.mask, w, 0) * (x if e2 is None else e2 * x))[i]
        return P

    def gather(self, P, w=None, e2=None, factor=1.0, nthreads=None):
        """The coefficients factor w P in the band from a g x g grid (complex64 or complex128), or its g // 2 + 1 first columns for a real field, or for polarization (e2 given) E and B from the
        coefficients P of e2 (E + i B)."""
        g = len(P)
        i, o = self._index(g)
        w, e2 = self._weight(w), None if e2 is None else np.ascontiguousarray(e2, np.complex128)
        if P.shape[1] != g and (e2 is not None or P.shape[1] != g // 2 + 1):
            raise ValueError(f"a grid of shape {P.shape}")
        single = P.dtype == np.complex64
        P = np.ascontiguousarray(P, P.dtype if single else np.complex128)
        dll = _clib.flat()
        if dll is not None:
            out = np.empty((1 if e2 is None else 2, self.n, self.n), np.complex128)
            f, b = dll.gather_s if single else dll.gather_d, None if e2 is None else _p(out[1])
            self._rows(lambda *i: f(self.n, g, P.shape[1], _p(self.h), factor, _p(w), _p(e2), _p(P), _p(out), b, *i), len(out), nthreads)
            return out[0] if e2 is None else out
        if P.shape[1] < g:
            j = np.arange(g)
            P = np.where(j < P.shape[1], P[:, np.minimum(j, g - j)], np.conj(P[-j % g][:, np.minimum(j, g - j)]))
        Q = np.zeros((self.n, self.n), np.complex128)
        Q[i] = P[o]
        w = factor * np.where(self.mask, w, 0)
        if e2 is None:
            return w * Q
        neg = (-np.arange(self.n)) % self.n
        x, y = np.conj(e2) * Q, e2 * np.conj(Q[neg][:, neg])
        return np.stack([0.5 * w * (x + y), -0.5j * w * (x - y)])

    def real(self, m, a, w=None, factor=1.0, nthreads=None):
        """factor sum_l w a(l) exp(i l.n) on m x m points, for the coefficients of a real field."""
        P = self.scatter(m, a, w=w, factor=factor, nthreads=nthreads)
        return ducc0.fft.c2r(P[:, :m // 2 + 1], axes=(0, 1), lastsize=m, forward=False, inorm=0, nthreads=nthreads or self.nthreads)

    def fourier(self, v, w=None, factor=1.0, nthreads=None):
        """factor w sum_n v(n) exp(-i l.n), for a real field on m x m points."""
        P = ducc0.fft.r2c(np.ascontiguousarray(v, np.float64), axes=(0, 1), forward=True, inorm=0, nthreads=nthreads or self.nthreads)
        return self.gather(P, w=w, factor=factor, nthreads=nthreads)

    def real_pol(self, m, e, b, e2, w=None, factor=1.0, nthreads=None):
        """The same for e2 (e + i b): Q + i U."""
        P = self.scatter(m, e, b, w=w, e2=e2, factor=factor, nthreads=nthreads)
        return ducc0.fft.c2c(P, axes=(0, 1), forward=False, inorm=0, nthreads=nthreads or self.nthreads, out=P)

    def fourier_pol(self, v, e2, w=None, factor=1.0, nthreads=None):
        """(E, B) of v = Q + i U (overwritten if it is a contiguous complex array)."""
        v = np.ascontiguousarray(v, np.complex128)
        P = ducc0.fft.c2c(v, axes=(0, 1), forward=True, inorm=0, nthreads=nthreads or self.nthreads, out=v)
        return self.gather(P, w=w, e2=e2, factor=factor, nthreads=nthreads)

    def dot(self, a, b):
        """sum over the band of Re(conj(a) b), for (..., n, n) coefficients."""
        a, b = np.ascontiguousarray(a, np.complex128), np.ascontiguousarray(b, np.complex128)
        if a.shape != b.shape or a.shape[-2:] != (self.n, self.n):
            raise ValueError(f"shapes {a.shape} and {b.shape} on the {self.n} x {self.n} grid")
        dll = _clib.flat()
        if dll is not None:
            nf = a.size // self.n ** 2
            return sum(self._rows(lambda *i: dll.dot_flat(self.n, nf, _p(self.h), _p(a), _p(b), *i), nf))
        return float(np.sum(np.real(np.conj(a) * b)[..., self.mask]))

    def permode(self, entries, x, nf):
        """sum_j c_ij x_j in the band for entries (i, j, c) of nf x nf real matrices per mode, x: (nf, n, n)."""
        x = np.ascontiguousarray(x, np.complex128)
        if x.shape != (nf, self.n, self.n):
            raise ValueError(f"need coefficients of shape {(nf, self.n, self.n)}, not {x.shape}")
        cs = [np.ascontiguousarray(e[2], np.float64) for e in entries]
        if any(a.shape != self.mask.shape for a in cs):
            raise ValueError(f"the matrices must have the shape {self.mask.shape} for each element")
        out = np.empty_like(x)
        dll = _clib.flat()
        if dll is not None:
            ij = np.array([e[:2] for e in entries], np.int32).reshape(-1, 2).T.copy()
            c = np.array([a.ctypes.data for a in cs], np.uintp)
            self._rows(lambda *i: dll.permode_flat(self.n, nf, len(entries), _p(ij[0]), _p(ij[1]), _p(c), _p(self.h), _p(x), _p(out), *i), nf)
            return out
        out[:] = 0
        for (i, j, _), c in zip(entries, cs):
            out[i] += c * x[j]
        return np.where(self.mask, out, 0)
