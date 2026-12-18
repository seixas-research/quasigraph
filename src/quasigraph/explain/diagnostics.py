# -*- coding: utf-8 -*-
# file: explain/diagnostics.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
Complementary model-agnostic explainability diagnostics that remain reliable
under strong descriptor collinearity: Clustered Permutation Importance,
1D Accumulated Local Effects (ALE), and 1D PDP / ICE curves.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd

from ..schema import FeatureSchema
from .collinearity import feature_groups


def _resolve_scorer(
    scoring: str | Callable[[np.ndarray, np.ndarray], float],
) -> Callable[[np.ndarray, np.ndarray], float]:
    if callable(scoring):
        return scoring
    if scoring == 'neg_mean_absolute_error':
        return lambda y_true, y_pred: -float(np.mean(np.abs(y_true - y_pred)))
    if scoring == 'neg_root_mean_squared_error':
        return lambda y_true, y_pred: -float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if scoring == 'r2':
        def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            ss_res = float(np.sum((y_true - y_pred) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return _r2
    raise ValueError(
        f"Unknown scoring {scoring!r}; use 'neg_mean_absolute_error', "
        f"'neg_root_mean_squared_error', 'r2', or a callable"
    )


def clustered_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    schema: FeatureSchema,
    *,
    grouping: Literal['physical', 'empirical'] = 'empirical',
    correlation_threshold: float = 0.85,
    scoring: str | Callable[[np.ndarray, np.ndarray], float] = 'neg_mean_absolute_error',
    n_repeats: int = 10,
    random_state: int | None = 0,
) -> pd.DataFrame:
    """
    Permutation importance computed by permuting collinear physical or
    empirical feature groups jointly, avoiding credit dilution across
    correlated descriptors (e.g. CN, GCN, CN_smooth).
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    scorer = _resolve_scorer(scoring)
    base_score = scorer(y_arr, np.asarray(predict_fn(X_arr), dtype=float).ravel())

    groups = feature_groups(X_arr, schema, grouping=grouping, correlation_threshold=correlation_threshold)
    rng = np.random.default_rng(random_state)
    rows = []
    for group_name, indices in groups.items():
        drops = np.empty(n_repeats, dtype=float)
        for rep in range(n_repeats):
            X_perm = X_arr.copy()
            perm = rng.permutation(len(X_arr))
            X_perm[:, indices] = X_arr[perm][:, indices]
            perm_score = scorer(y_arr, np.asarray(predict_fn(X_perm), dtype=float).ravel())
            drops[rep] = base_score - perm_score
        rows.append({
            'group': group_name,
            'features': [schema.features[int(i)].name for i in indices],
            'n_features': int(len(indices)),
            'importance_mean': float(np.mean(drops)),
            'importance_std': float(np.std(drops)),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values('importance_mean', ascending=False, ignore_index=True)
    return df


def _resolve_feature_index(schema: FeatureSchema, feature: str | int) -> int:
    names = schema.names
    if isinstance(feature, str):
        if feature not in names:
            raise ValueError(f"Feature {feature!r} not in schema")
        return names.index(feature)
    col = int(feature)
    if col < 0 or col >= len(names):
        raise IndexError(f"Feature index {col} out of bounds for {len(names)} features")
    return col


def compute_pdp_ice(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    schema: FeatureSchema,
    feature: str | int | tuple[str | int, str | int],
    *,
    method: Literal['ale', 'pdp'] = 'ale',
    grid_resolution: int = 20,
) -> dict[str, np.ndarray]:
    """
    Compute 1D or 2D Accumulated Local Effects (``method='ale'``, unbiased under
    feature collinearity) or Partial Dependence (+ ICE for 1D, ``method='pdp'``)
    for one feature or a pair ``(feature_x, feature_y)``.
    """
    if method not in ('ale', 'pdp'):
        raise ValueError(f"method must be 'ale' or 'pdp', not {method!r}")
    X_arr = np.asarray(X, dtype=float)

    if isinstance(feature, tuple):
        if len(feature) != 2:
            raise ValueError("2D feature specification must be a 2-tuple (feature_x, feature_y)")
        col_x = _resolve_feature_index(schema, feature[0])
        col_y = _resolve_feature_index(schema, feature[1])
        return _compute_pdp_ale_2d(predict_fn, X_arr, col_x, col_y, method=method, grid_resolution=grid_resolution)

    col = _resolve_feature_index(schema, feature)
    values = X_arr[:, col]
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        raise ValueError(f"Feature {schema.names[col]!r} has no finite values")

    if method == 'pdp':
        grid = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, max(2, grid_resolution))))
        ice = np.empty((len(X_arr), len(grid)), dtype=float)
        X_mod = X_arr.copy()
        for idx, val in enumerate(grid):
            X_mod[:, col] = val
            ice[:, idx] = np.asarray(predict_fn(X_mod), dtype=float).ravel()
        return {'grid': grid, 'average': ice.mean(axis=0), 'ice': ice}

    # 1D Accumulated Local Effects (ALE)
    edges = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, max(2, grid_resolution + 1))))
    if len(edges) < 2:
        return {'grid': edges, 'ale': np.zeros_like(edges)}
    n_bins = len(edges) - 1
    bin_idx = np.clip(np.searchsorted(edges, values, side='right') - 1, 0, n_bins - 1)

    local_effects = np.zeros(n_bins, dtype=float)
    counts = np.zeros(n_bins, dtype=float)
    for b in range(n_bins):
        mask = (bin_idx == b) & np.isfinite(values)
        if not np.any(mask):
            continue
        X_low = X_arr[mask].copy()
        X_high = X_arr[mask].copy()
        X_low[:, col] = edges[b]
        X_high[:, col] = edges[b + 1]
        diffs = np.asarray(predict_fn(X_high), dtype=float).ravel() - np.asarray(predict_fn(X_low), dtype=float).ravel()
        local_effects[b] = float(np.mean(diffs))
        counts[b] = float(np.sum(mask))

    ale_edges = np.concatenate([[0.0], np.cumsum(local_effects)])
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    ale_mid = 0.5 * (ale_edges[:-1] + ale_edges[1:])
    total = float(np.sum(counts))
    center = float(np.sum(counts * ale_mid) / total) if total > 0 else 0.0
    return {'grid': midpoints, 'ale': ale_mid - center, 'edges': edges, 'counts': counts}


def _compute_pdp_ale_2d(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_arr: np.ndarray,
    col_x: int,
    col_y: int,
    *,
    method: Literal['ale', 'pdp'],
    grid_resolution: int,
) -> dict[str, np.ndarray]:
    """2D Partial Dependence or 2D Accumulated Local Effects on ``(col_x, col_y)``."""
    vx, vy = X_arr[:, col_x], X_arr[:, col_y]
    fx, fy = vx[np.isfinite(vx)], vy[np.isfinite(vy)]
    if len(fx) == 0 or len(fy) == 0:
        raise ValueError("Both 2D features must contain finite values")

    if method == 'pdp':
        gx = np.unique(np.quantile(fx, np.linspace(0.0, 1.0, max(2, grid_resolution))))
        gy = np.unique(np.quantile(fy, np.linspace(0.0, 1.0, max(2, grid_resolution))))
        surface = np.empty((len(gx), len(gy)), dtype=float)
        X_mod = X_arr.copy()
        for ix, val_x in enumerate(gx):
            X_mod[:, col_x] = val_x
            for iy, val_y in enumerate(gy):
                X_mod[:, col_y] = val_y
                surface[ix, iy] = float(np.mean(predict_fn(X_mod)))
        return {'grid_x': gx, 'grid_y': gy, 'average': surface}

    ex = np.unique(np.quantile(fx, np.linspace(0.0, 1.0, max(2, grid_resolution + 1))))
    ey = np.unique(np.quantile(fy, np.linspace(0.0, 1.0, max(2, grid_resolution + 1))))
    if len(ex) < 2 or len(ey) < 2:
        return {'grid_x': ex, 'grid_y': ey, 'ale': np.zeros((len(ex), len(ey)), dtype=float)}
    nx, ny = len(ex) - 1, len(ey) - 1
    bx = np.clip(np.searchsorted(ex, vx, side='right') - 1, 0, nx - 1)
    by = np.clip(np.searchsorted(ey, vy, side='right') - 1, 0, ny - 1)

    delta = np.zeros((nx, ny), dtype=float)
    counts = np.zeros((nx, ny), dtype=float)
    for ix in range(nx):
        for iy in range(ny):
            mask = (bx == ix) & (by == iy) & np.isfinite(vx) & np.isfinite(vy)
            if not np.any(mask):
                continue
            sub = X_arr[mask]
            x11, x10, x01, x00 = sub.copy(), sub.copy(), sub.copy(), sub.copy()
            x11[:, col_x], x11[:, col_y] = ex[ix + 1], ey[iy + 1]
            x10[:, col_x], x10[:, col_y] = ex[ix + 1], ey[iy]
            x01[:, col_x], x01[:, col_y] = ex[ix], ey[iy + 1]
            x00[:, col_x], x00[:, col_y] = ex[ix], ey[iy]
            d2 = (
                np.asarray(predict_fn(x11), dtype=float).ravel()
                - np.asarray(predict_fn(x10), dtype=float).ravel()
                - np.asarray(predict_fn(x01), dtype=float).ravel()
                + np.asarray(predict_fn(x00), dtype=float).ravel()
            )
            delta[ix, iy] = float(np.mean(d2))
            counts[ix, iy] = float(np.sum(mask))

    ale_corners = np.zeros((nx + 1, ny + 1), dtype=float)
    ale_corners[1:, 1:] = np.cumsum(np.cumsum(delta, axis=0), axis=1)
    ale_mid = 0.25 * (
        ale_corners[:-1, :-1] + ale_corners[1:, :-1] + ale_corners[:-1, 1:] + ale_corners[1:, 1:]
    )
    total = float(np.sum(counts))
    center = float(np.sum(counts * ale_mid) / total) if total > 0 else 0.0
    return {
        'grid_x': 0.5 * (ex[:-1] + ex[1:]),
        'grid_y': 0.5 * (ey[:-1] + ey[1:]),
        'ale': ale_mid - center,
        'edges_x': ex,
        'edges_y': ey,
        'counts': counts,
    }
