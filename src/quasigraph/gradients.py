# -*- coding: utf-8 -*-
# file: gradients.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
Analytical spatial gradients ``d(feature_i) / d(R_k)`` for smooth Quasigraph
descriptors (``CN_smooth``, ``GCN_smooth``, ``bond_mean_smooth``,
``bond_strain_smooth``, ``q4_smooth``, ``q6_smooth``).

All kernels are pure vectorized NumPy on directed periodic pair lists and
satisfy exact PBC invariance (periodic self-image terms cancel identically).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from .geometry import _gcn_norm

DIFFERENTIABLE_FEATURES = (
    'CN_smooth',
    'GCN_smooth',
    'bond_mean_smooth',
    'bond_strain_smooth',
    'q4_smooth',
    'q6_smooth',
)


def smooth_weights_and_derivatives(
    distances: np.ndarray,
    threshold: np.ndarray,
    temperature: float,
    *,
    taper_cutoff: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(weights, d_weights / d_distance)`` for Fermi (optionally cosine-tapered) weights."""
    d = np.asarray(distances, dtype=float)
    if temperature <= 0:
        raise ValueError("Analytical gradients require temperature > 0")
    s = 0.5 * (1.0 + np.tanh(0.5 * (threshold - d) / temperature))
    ds = -(1.0 / temperature) * s * (1.0 - s)
    if taper_cutoff is None:
        return s, ds

    r_cut = float(taper_cutoff)
    r_on = max(0.0, r_cut - 5.0 * temperature)
    if r_cut <= r_on:
        mask = (d <= r_cut).astype(float)
        return s * mask, ds * mask
    width = r_cut - r_on
    u = np.clip((d - r_on) / width, 0.0, 1.0)
    fc = 0.5 * (1.0 + np.cos(np.pi * u))
    in_taper = (d > r_on) & (d < r_cut)
    dfc = np.where(in_taper, -(0.5 * np.pi / width) * np.sin(np.pi * u), 0.0)
    return s * fc, ds * fc + s * dfc


def _scatter_pair_gradients(
    n_atoms: int,
    i: np.ndarray,
    j: np.ndarray,
    d_pair: np.ndarray,
) -> np.ndarray:
    """Assemble ``G[i, k, :] = d(f_i) / d(R_k)`` from per-pair derivatives w.r.t. ``r_j - r_i``."""
    grad = np.zeros((n_atoms, n_atoms, 3), dtype=float)
    if len(i) == 0:
        return grad
    np.add.at(grad, (i, j), d_pair)
    np.add.at(grad, (i, i), -d_pair)
    return grad


def _steinhardt_smooth_with_gradients(
    i: np.ndarray,
    j: np.ndarray,
    distances: np.ndarray,
    vectors: np.ndarray,
    weights: np.ndarray,
    w_prime: np.ndarray,
    n_atoms: int,
    l_values: Sequence[int] = (4, 6),
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute smooth Steinhardt ``q4_smooth``/``q6_smooth`` values and exact ``(N, N, 3)`` gradients."""
    vals = {f'q{lv}_smooth': np.zeros(n_atoms, dtype=float) for lv in l_values}
    grads = {f'q{lv}_smooth': np.zeros((n_atoms, n_atoms, 3), dtype=float) for lv in l_values}
    if len(i) == 0:
        return vals, grads

    valid = distances > 1e-15
    if not np.any(valid):
        return vals, grads

    vi = i[valid]
    vj = j[valid]
    d = distances[valid]
    u = vectors[valid] / d[:, np.newaxis]
    w = weights[valid]
    wp = w_prime[valid]

    w_sum = np.bincount(vi, weights=w, minlength=n_atoms)
    has_w = w_sum > 1e-15
    safe_w = np.where(has_w, w_sum, 1.0)

    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    zeta = x + 1j * y
    z2 = z * z
    z4 = z2 * z2

    def _solve_l(lv: int, p_derivs: list[np.ndarray], factors: list[float]) -> tuple[np.ndarray, np.ndarray]:
        zeta_pows = [np.ones_like(zeta)]
        for _ in range(lv):
            zeta_pows.append(zeta_pows[-1] * zeta)

        # Forward pass: compute s_bar[m] and q_l
        s_bars: list[np.ndarray] = []
        y_lms: list[np.ndarray] = []
        q_sq = np.zeros(n_atoms, dtype=float)
        for m in range(lv + 1):
            y_lm = zeta_pows[m] * p_derivs[m]
            y_lms.append(y_lm)
            re = np.bincount(vi, weights=w * y_lm.real, minlength=n_atoms) / safe_w
            im = np.bincount(vi, weights=w * y_lm.imag, minlength=n_atoms) / safe_w
            s_bar = re + 1j * im
            s_bars.append(s_bar)
            q_sq += factors[m] * (re * re + im * im)

        q_val = np.where(has_w, np.sqrt(np.maximum(q_sq, 0.0)), 0.0)
        has_q = has_w & (q_val > 1e-15)
        safe_q = np.where(has_q, q_val, 1.0)

        # Backward pass: accumulate d(q_l[i]) / d(r_ij) per pair
        dq_dr = np.zeros((len(vi), 3), dtype=float)
        inv_w = np.where(has_w[vi], 1.0 / safe_w[vi], 0.0)
        inv_d = 1.0 / d
        for m in range(lv + 1):
            y_lm = y_lms[m]
            sb = s_bars[m][vi]
            # Radial weight derivative term: w' * (y_lm - s_bar) * u / W_i
            rad_coeff = (wp * (y_lm - sb)) * inv_w
            # Angular derivative of y_lm w.r.t. unit vector (x, y, z)
            if m > 0:
                df_dx = m * zeta_pows[m - 1] * p_derivs[m]
                df_dy = 1j * df_dx
            else:
                df_dx = np.zeros_like(y_lm)
                df_dy = np.zeros_like(y_lm)
            df_dz = zeta_pows[m] * p_derivs[m + 1] if m < lv else np.zeros_like(y_lm)

            # Project Euclidean gradient onto sphere tangent plane: (g - (g . u) u) / d
            g_dot_u = df_dx * x + df_dy * y + df_dz * z
            ang_x = (df_dx - g_dot_u * x) * inv_d
            ang_y = (df_dy - g_dot_u * y) * inv_d
            ang_z = (df_dz - g_dot_u * z) * inv_d

            w_over_W = w * inv_w
            ds_x = rad_coeff * x + w_over_W * ang_x
            ds_y = rad_coeff * y + w_over_W * ang_y
            ds_z = rad_coeff * z + w_over_W * ang_z

            sb_conj = np.conj(sb)
            fac = factors[m]
            dq_dr[:, 0] += fac * (sb_conj * ds_x).real
            dq_dr[:, 1] += fac * (sb_conj * ds_y).real
            dq_dr[:, 2] += fac * (sb_conj * ds_z).real

        scale = np.where(has_q[vi], 1.0 / safe_q[vi], 0.0)
        dq_dr *= scale[:, np.newaxis]
        return q_val, _scatter_pair_gradients(n_atoms, vi, vj, dq_dr)

    if 4 in l_values:
        p4 = [
            (35.0 * z4 - 30.0 * z2 + 3.0) / 8.0,
            2.5 * z * (7.0 * z2 - 3.0),
            7.5 * (7.0 * z2 - 1.0),
            105.0 * z,
            np.full_like(z, 105.0),
        ]
        f4 = [1.0, 2.0 / 20.0, 2.0 / 360.0, 2.0 / 5040.0, 2.0 / 40320.0]
        vals['q4_smooth'], grads['q4_smooth'] = _solve_l(4, p4, f4)

    if 6 in l_values:
        z6 = z4 * z2
        p6 = [
            (231.0 * z6 - 315.0 * z4 + 105.0 * z2 - 5.0) / 16.0,
            2.625 * z * (33.0 * z4 - 30.0 * z2 + 5.0),
            13.125 * (33.0 * z4 - 18.0 * z2 + 1.0),
            157.5 * z * (11.0 * z2 - 3.0),
            472.5 * (11.0 * z2 - 1.0),
            10395.0 * z,
            np.full_like(z, 10395.0),
        ]
        f6 = [
            1.0,
            2.0 / 42.0,
            2.0 / 1680.0,
            2.0 / 60480.0,
            2.0 / 1814400.0,
            2.0 / 39916800.0,
            2.0 / 479001600.0,
        ]
        vals['q6_smooth'], grads['q6_smooth'] = _solve_l(6, p6, f6)

    return vals, grads


def compute_smooth_gradients(
    i: np.ndarray,
    j: np.ndarray,
    distances: np.ndarray,
    vectors: np.ndarray,
    threshold: np.ndarray,
    covalent_radii: ArrayLike,
    temperature: float,
    n_atoms: int,
    *,
    features: Sequence[str] = DIFFERENTIABLE_FEATURES,
    normalization: bool = True,
    cn_max: float | None = None,
    taper_cutoff: float | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute exact analytical gradients ``d(feature_a) / d(R_k)`` of shape
    ``(n_atoms, n_atoms, 3)`` for every requested feature in
    ``DIFFERENTIABLE_FEATURES``.
    """
    unknown = [f for f in features if f not in DIFFERENTIABLE_FEATURES]
    if unknown:
        raise ValueError(
            f"Unsupported differentiable features {unknown}; available: {list(DIFFERENTIABLE_FEATURES)}"
        )

    radii = np.asarray(covalent_radii, dtype=float)
    w, wp = smooth_weights_and_derivatives(distances, threshold, temperature, taper_cutoff=taper_cutoff)
    valid = distances > 1e-15
    vi, vj = i[valid], j[valid]
    d = distances[valid]
    u = vectors[valid] / d[:, np.newaxis] if len(d) else np.empty((0, 3), dtype=float)
    wv, wpv = w[valid], wp[valid]

    w_sum = np.bincount(vi, weights=wv, minlength=n_atoms)
    has_w = w_sum > 1e-15
    safe_w = np.where(has_w, w_sum, 1.0)

    out: dict[str, np.ndarray] = {}
    d_cn: np.ndarray | None = None

    if 'CN_smooth' in features or 'GCN_smooth' in features:
        d_cn = _scatter_pair_gradients(n_atoms, vi, vj, wpv[:, np.newaxis] * u)
        if 'CN_smooth' in features:
            out['CN_smooth'] = d_cn

    if 'GCN_smooth' in features:
        assert d_cn is not None
        norm_cn = _gcn_norm(w_sum, normalization, cn_max)
        raw_gcn = np.bincount(vi, weights=wv * w_sum[vj], minlength=n_atoms)
        gcn = raw_gcn / norm_cn
        d_raw = _scatter_pair_gradients(n_atoms, vi, vj, (wpv * w_sum[vj])[:, np.newaxis] * u)
        if len(vi):
            w_mat = np.zeros((n_atoms, n_atoms), dtype=float)
            np.add.at(w_mat, (vi, vj), wv)
            d_raw += np.einsum('ij,jkd->ikd', w_mat, d_cn)
        if not normalization or cn_max is not None or n_atoms == 0 or norm_cn == 0:
            out['GCN_smooth'] = d_raw / norm_cn
        else:
            i_star = int(np.argmax(w_sum))
            out['GCN_smooth'] = d_raw / norm_cn - (gcn[:, np.newaxis, np.newaxis] / norm_cn) * d_cn[i_star]

    if 'bond_mean_smooth' in features:
        mean = np.where(has_w, np.bincount(vi, weights=wv * d, minlength=n_atoms) / safe_w, 0.0)
        coeff = np.where(has_w[vi], (wpv * (d - mean[vi]) + wv) / safe_w[vi], 0.0)
        out['bond_mean_smooth'] = _scatter_pair_gradients(n_atoms, vi, vj, coeff[:, np.newaxis] * u)

    if 'bond_strain_smooth' in features:
        r0 = radii[vi] + radii[vj]
        eps = d / r0 - 1.0
        mean_eps = np.where(has_w, np.bincount(vi, weights=wv * eps, minlength=n_atoms) / safe_w, 0.0)
        coeff = np.where(has_w[vi], (wpv * (eps - mean_eps[vi]) + wv / r0) / safe_w[vi], 0.0)
        out['bond_strain_smooth'] = _scatter_pair_gradients(n_atoms, vi, vj, coeff[:, np.newaxis] * u)

    q_req = [lv for lv in (4, 6) if f'q{lv}_smooth' in features]
    if q_req:
        _, q_grads = _steinhardt_smooth_with_gradients(
            i, j, distances, vectors, w, wp, n_atoms, l_values=q_req
        )
        out.update(q_grads)

    return out
