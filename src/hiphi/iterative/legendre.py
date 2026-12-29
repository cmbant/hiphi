"""Associated Legendre functions of spin 0 and 2 on rings, for chunks of orders m, and the Slepian functions of a cap."""
import numpy as np

from ..wigner import gl_unit


def _spin0_leg_chunk(lmax, theta, mvals):
    """Normalized associated Legendre functions Y_{lm}(theta, 0) for spin 0 on rings `theta`
    via stable upward 3-term recurrence, rescaled where sin(theta)^m underflows.  Returns shape
    (lmax + 1 - m0, nring, len(mvals))."""
    x = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    nring = len(theta)
    mvals = np.asarray(mvals, dtype=int)
    m0 = int(mvals[0])
    nm = len(mvals)
    out = np.zeros((lmax + 1 - m0, nring, nm), dtype=np.float64)

    m_all = np.arange(mvals[-1] + 1, dtype=np.float64)
    log_c = np.zeros(len(m_all))
    if len(m_all) > 1:
        k = np.arange(1, len(m_all), dtype=np.float64)
        log_c[1:] = 0.5 * np.cumsum(np.log((2.0 * k - 1.0) / (2.0 * k)))
    log_s = np.log(np.maximum(s, 1e-300))
    mv = mvals[None, :].astype(np.float64)
    pref = np.sqrt((2.0 * mv + 1.0) / (4.0 * np.pi))
    sgn = np.where((mvals % 2) == 1, -1.0, 1.0)[None, :]
    log_scale = log_c[mvals][None, :] + mv * log_s            # the recurrence is for P / exp(log_scale)
    log_scale = np.where(log_scale > -500, 0, log_scale)
    p_mm = sgn * pref * np.exp(log_c[mvals][None, :] + mv * log_s - log_scale)
    scaled = np.any(log_scale < 0)
    big = 200 * np.log(10)

    p_prev2 = np.zeros((nring, nm), dtype=np.float64)
    p_prev1 = np.zeros((nring, nm), dtype=np.float64)
    for l in range(m0, lmax + 1):
        act = mvals <= l
        is_mm = (mvals == l)
        if np.any(is_mm):
            out[l - m0, :, is_mm] = (p_mm * np.exp(log_scale))[:, is_mm].T
            p_prev1[:, is_mm] = p_mm[:, is_mm]
        step = act & (~is_mm)
        if np.any(step):
            ms = mvals[step].astype(np.float64)
            c1 = np.sqrt((4.0 * l * l - 1.0) / (l * l - ms * ms))
            lm1 = l - 1.0
            denom = np.where(lm1 > ms, lm1 * lm1 - ms * ms, 1.0)
            denom_4 = np.where(lm1 > ms, 4.0 * lm1 * lm1 - 1.0, 1.0)
            inv_c_prev = np.where(lm1 > ms, np.sqrt(denom / denom_4), 0.0)
            cur = c1[None, :] * (x * p_prev1[:, step] - inv_c_prev * p_prev2[:, step])
            out[l - m0, :, step] = (cur * np.exp(log_scale[:, step]) if scaled else cur).T
            p_prev2[:, step] = p_prev1[:, step]
            p_prev1[:, step] = cur
            if scaled:
                grown = (log_scale < 0) & (np.abs(p_prev1) > 1e200)
                p_prev1[grown] *= 1e-200
                p_prev2[grown] *= 1e-200
                log_scale[grown] += big
    return out


def _spin2_leg_chunk(lmax, theta, mvals):
    """Spin-0 Y_{lm} and spin-2 Legendre functions (F_+, F_-) on rings `theta` for `mvals`."""
    L0 = _spin0_leg_chunk(lmax, theta, mvals)
    mvals = np.asarray(mvals, dtype=int)
    m0 = int(mvals[0])
    c_th = np.cos(theta)[:, None]
    inv_s2 = 1.0 / np.maximum(np.sin(theta) ** 2, 1e-300)[:, None]
    Fp = np.zeros_like(L0)
    Fm = np.zeros_like(L0)
    for l in range(max(m0, 2), lmax + 1):
        act = mvals <= l
        if not np.any(act):
            continue
        ms = mvals[act].astype(np.float64)[None, :]
        norm = 1.0 / np.sqrt((l - 1.0) * l * (l + 1.0) * (l + 2.0))
        Y_l = L0[l - m0][:, act]
        Y_lm1 = L0[l - 1 - m0][:, act] if l - 1 >= m0 else np.zeros_like(Y_l)
        c_lm1 = np.sqrt(((2.0 * l + 1.0) / (2.0 * l - 1.0)) * np.maximum(l * l - ms * ms, 0.0))
        fp = norm * ((2.0 * (ms * ms - l) * inv_s2 - l * (l - 1.0)) * Y_l + 2.0 * c_lm1 * (c_th * inv_s2) * Y_lm1)
        fm = norm * (2.0 * ms * inv_s2) * ((l - 1.0) * c_th * Y_l - c_lm1 * Y_lm1)
        Fp[l - m0, :, act] = fp.T
        Fm[l - m0, :, act] = fm.T
    # rings at the poles (e.g. Clenshaw-Curtis grids): the 1/sin^2 form is singular there; dropping them only
    # changes the preconditioner, which stays SPD
    pole = np.sin(theta) < 1e-6
    if np.any(pole):
        Fp[:, pole, :] = 0.0
        Fm[:, pole, :] = 0.0
    return L0, Fp, Fm


def _cap_slepian_modes_z(lmax, R_rad, thresh=0.30):
    """Exact spherical-cap Slepian functions (concentrated in theta <= R_rad around +z) via per-m GL quadrature."""
    n_gl = int(lmax) + 10
    xg, wg = gl_unit(n_gl)
    cR = np.cos(R_rad)
    mu = 0.5 * (1.0 - cR) * xg + 0.5 * (1.0 + cR)
    w_mu = 0.5 * (1.0 - cR) * wg * (2.0 * np.pi)
    th = np.arccos(np.clip(mu, -1.0, 1.0))
    m_max = min(int(lmax), int(np.ceil(lmax * np.sin(R_rad))) + 8)
    mvals = np.arange(0, m_max + 1, dtype=int)
    L0 = _spin0_leg_chunk(int(lmax), th, mvals)
    modes = []
    for j, m in enumerate(mvals):
        l_start = max(int(m), 2)
        nl = int(lmax) + 1 - l_start
        if nl <= 0:
            continue
        Y = L0[l_start:int(lmax) + 1, :, j]
        G = (Y * w_mu[None, :]) @ Y.T
        G = 0.5 * (G + G.T)
        ev, V = np.linalg.eigh(G)
        for idx in np.flatnonzero(ev > thresh)[::-1]:
            modes.append((int(m), float(ev[idx]), V[:, idx]))
    return modes
