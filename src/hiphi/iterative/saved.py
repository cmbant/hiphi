"""Files (.npz) of MAP results and mean fields: MAPResult.save, MAPLensing.load_result and MAPLensing.mean_fields."""
import json
import os

import numpy as np


def _moments(a):
    """Two numbers of at most order one, and the norm, for all the elements of an array and their order: to compare arrays, but for
    a few small elements, to round-off"""
    a = np.asarray(a, float)
    a = a[:1] if a.strides == (0,) else a.ravel()                  # (one value for all pixels)
    n = 1 << 20
    c, out = np.cos(0.7 * np.arange(min(n, len(a)))), np.zeros(2)
    for i in range(0, len(a), n):
        x = a[i:i + n]
        out += np.sum(x), np.cos(0.3 * (i // n)) * np.dot(x, c[:len(x)])
    norm = float(np.sqrt(np.sum(a ** 2)))
    return [*(out / (norm * np.sqrt(len(a)) or 1.0)).tolist(), norm]


def _signature(mp):
    """What a file must have in common with the solver that reads it: the layout of the arrays (exactly), and the sky, the
    spectra and the noise (to 1e-6: those of CAMB can differ in the last digits)"""
    if mp._file_signature is None:
        noise = mp.noise
        lay = dict(sky=mp.sky, fields=mp.fields, lmax=int(mp.lmax), lmax_unl=int(mp.lmax_unl), Lmax=int(mp.Lmax), curl=bool(mp.curl),
                   mf=mp.mf, tracers=mp.tracers is not None, shape=list(mp.keep.shape), noise=type(noise).__name__)
        ls = np.arange(mp.lmax_unl + 1.0)[:, None, None]
        pp = np.asarray(mp.spec["pp"], float)[:mp.Lmax + 1] * np.arange(mp.Lmax + 1.0) ** 4
        num = dict(unlensed=_moments(np.real(mp.C) * ls ** 2), lenses=_moments(pp))
        for k in ("len_TT", "len_EE", "len_BB", "len_TE", "grad_TT", "grad_EE", "grad_BB", "grad_TE"):
            if k in mp.spec:                                       # (the filter and response of the quadratic estimate)
                num[k] = _moments(np.asarray(mp.spec[k], float)[:mp.lmax + 1] * np.arange(mp.lmax + 1.0) ** 2)
        if mp.sky == "flat":
            num["box"] = [mp.op.shift, 0.0, mp.op.box]
        if mp.curl:
            num["cloo"] = _moments(np.asarray(mp.cloo) * np.arange(mp.Lmax + 1.0) ** 4)
        if mp.tracers is not None:
            num["tracers"] = _moments(mp.tracers.rho2(np.asarray(mp.spec["pp"], float)[:mp.Lmax + 1]))
        if noise.is_isotropic:
            num["noise"] = _moments(np.real(mp.Ninv))
        else:
            geom = getattr(noise, "geom", None) or {}
            for k, a in (("rings", [geom.get(x) for x in ("theta", "nphi", "phi0")]), ("pixels", getattr(noise, "_loc", None)),
                         ("pixel areas", getattr(noise, "wpix", None))):
                for i, x in enumerate(a if isinstance(a, list) else [a]):
                    if x is not None:
                        num[f"{k} {i}"] = _moments(x)
            for k in ("ninv_T", "ninv_P", "beam_T", "beam_P"):
                a = getattr(noise, k, None)
                for i, x in enumerate(a if isinstance(a, (tuple, list)) else [a]):
                    if x is not None:
                        num[f"{k}{i}"] = _moments(x)
                        lay[f"mask of {k}{i}"] = int(np.count_nonzero(x))
        mp._file_signature = dict(layout=lay, numbers=num)
    return mp._file_signature


def check_signature(f, mp, kind, file):
    """The metadata of an open file, checked to be of this kind and for the solver mp"""
    meta = json.loads(str(f["meta"])) if "meta" in f.files else {}
    if meta.get("kind") != kind:
        raise ValueError(f"{file} is not a file of {kind} written by hiphi")
    a, b = meta["signature"], _signature(mp)
    bad = [k for k in {**a["layout"], **b["layout"]} if a["layout"].get(k) != b["layout"].get(k)]
    na, nb = a["numbers"], b["numbers"]
    bad += [k for k in set(na) | set(nb) if k not in na or k not in nb
            or not (np.allclose(na[k][:2], nb[k][:2], rtol=0, atol=1e-6) and np.isclose(na[k][2], nb[k][2], rtol=1e-6, atol=0))]
    if bad:
        raise ValueError(f"{file} was written for another solver: different {', '.join(sorted(bad))}")
    return meta


def _plain(x):
    """Numbers and containers of numpy as those of Python, for json"""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_plain(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x.tolist() if isinstance(x, np.ndarray) else x


def _flatten(name, a, out):
    """Arrays, and (nested) tuples of arrays as name.0, name.1 ..."""
    if isinstance(a, (tuple, list)):
        for i, x in enumerate(a):
            _flatten(f"{name}.{i}", x, out)
    elif a is not None:
        out[name] = np.asarray(a)


def _stored(f, name):
    """The array, the tuple of arrays or None written under a name by _flatten"""
    if name in f.files:
        return f[name]
    out = []
    while any(k == f"{name}.{len(out)}" or k.startswith(f"{name}.{len(out)}.") for k in f.files):
        out.append(_stored(f, f"{name}.{len(out)}"))
    return tuple(out) if out else None


def _write_npz(file, mp, kind, meta, arrays):
    """Write in one step, so that an interrupted write does not leave a file"""
    out = {}
    for k, a in arrays.items():
        _flatten(k, a, out)
    key = meta.get("mf0_key")
    if key is not None and not isinstance(key[1], (int, np.integer)):
        meta = {**meta, "mf0_key": None}                           # (random numbers that another process cannot repeat)
    out["meta"] = np.array(json.dumps(_plain({**meta, "kind": kind, "signature": _signature(mp)})))
    tmp = f"{file}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as g:
            np.savez(g, **out)
        os.replace(tmp, file)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


class SavedSteps:
    """The estimates of the iterations of a saved result, each read when it is used (None for those that were not kept)"""

    def __init__(self, res, name, n, names):
        self._res, self._name, self._n, self._names = res, name, n, names

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(self._n)[i]]
        name = f"{self._name}_{range(self._n)[i]}"
        return self._res._read(name) if name in self._names else None

    def __iter__(self):
        return (self[i] for i in range(self._n))
