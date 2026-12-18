# -*- coding: utf-8 -*-
# file: explain/collinearity.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
Collinearity diagnostics and physics-informed feature grouping for Shapley
analysis of correlated atomistic descriptors (e.g. CN, GCN, CN_smooth, bond_*).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from ..schema import FeatureSchema


@dataclass(frozen=True)
class CollinearityReport:
    """Summary of Spearman correlations, VIFs, and collinear feature clusters."""

    correlation_matrix: pd.DataFrame
    vif: pd.Series
    clusters: list[list[str]]
    high_vif_features: list[str]
    correlation_threshold: float
    vif_threshold: float


def _spearman_abs_matrix(X: np.ndarray) -> np.ndarray:
    """Safe (P, P) absolute Spearman correlation matrix (constant columns get 0 off-diagonal)."""
    X = np.asarray(X, dtype=float)
    n_samples, n_features = X.shape
    corr = np.eye(n_features, dtype=float)
    if n_samples < 3 or n_features < 2:
        return corr
    std = np.nanstd(X, axis=0)
    active = np.flatnonzero(np.isfinite(std) & (std > 1e-12))
    if len(active) < 2:
        return corr
    sub = X[:, active]
    # Replace NaNs with column medians for rank correlation robustness
    if np.isnan(sub).any():
        sub = sub.copy()
        medians = np.nanmedian(sub, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        nan_rows, nan_cols = np.where(np.isnan(sub))
        sub[nan_rows, nan_cols] = medians[nan_cols]
    raw = spearmanr(sub, axis=0).statistic
    mat = np.atleast_2d(np.asarray(raw, dtype=float))
    if mat.shape == (1, 1):
        mat = np.array([[1.0, float(mat[0, 0])], [float(mat[0, 0]), 1.0]], dtype=float)
    mat = np.nan_to_num(mat, nan=0.0)
    np.fill_diagonal(mat, 1.0)
    corr[np.ix_(active, active)] = mat
    return corr


def _compute_vif(X: np.ndarray) -> np.ndarray:
    """Variance Inflation Factor per column via least-squares (constant columns get 1.0)."""
    X = np.asarray(X, dtype=float)
    n_samples, n_features = X.shape
    vifs = np.ones(n_features, dtype=float)
    if n_samples <= 2 or n_features < 2:
        return vifs
    clean = X.copy()
    if np.isnan(clean).any():
        means = np.nanmean(clean, axis=0)
        means = np.where(np.isnan(means), 0.0, means)
        r, c = np.where(np.isnan(clean))
        clean[r, c] = means[c]
    std = np.std(clean, axis=0)
    active = np.flatnonzero(std > 1e-12)
    if len(active) < 2:
        return vifs
    Z = (clean[:, active] - clean[:, active].mean(axis=0)) / std[active]
    for pos, col in enumerate(active):
        others = np.delete(Z, pos, axis=1)
        y = Z[:, pos]
        coef, *_ = np.linalg.lstsq(others, y, rcond=None)
        ss_res = float(np.sum((y - others @ coef) ** 2))
        ss_tot = float(np.sum(y ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vifs[col] = float('inf') if r2 >= 1.0 - 1e-12 else 1.0 / max(1.0 - r2, 1e-12)
    return vifs


def audit_collinearity(
    X: np.ndarray,
    schema: FeatureSchema,
    *,
    correlation_threshold: float = 0.85,
    vif_threshold: float = 10.0,
) -> CollinearityReport:
    """
    Audit pairwise Spearman correlations and VIFs across features described by
    ``schema``, returning clusters of collinear features (``|rho| >= threshold``).
    """
    names = schema.names
    corr = _spearman_abs_matrix(X)
    abs_corr = np.clip(np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(abs_corr, 1.0)

    clusters: list[list[str]] = []
    if len(names) >= 2:
        dist = np.maximum(0.0, 1.0 - abs_corr)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method='average')
        labels = fcluster(Z, t=1.0 - correlation_threshold, criterion='distance')
        grouped: dict[int, list[str]] = {}
        for name, label in zip(names, labels.tolist()):
            grouped.setdefault(int(label), []).append(name)
        clusters = [members for members in grouped.values() if len(members) > 1]

    vifs = _compute_vif(X)
    vif_series = pd.Series(vifs, index=names, name='VIF')
    high_vif = [name for name, val in zip(names, vifs.tolist()) if val >= vif_threshold]
    return CollinearityReport(
        correlation_matrix=pd.DataFrame(corr, index=names, columns=names),
        vif=vif_series,
        clusters=clusters,
        high_vif_features=high_vif,
        correlation_threshold=correlation_threshold,
        vif_threshold=vif_threshold,
    )


def build_partition_tree(
    X: np.ndarray,
    schema: FeatureSchema,
    grouping: Literal['physical', 'empirical'] = 'physical',
) -> np.ndarray:
    """
    Build a SciPy hierarchical clustering linkage matrix for
    ``shap.maskers.Partition(background, clustering=...)``.
    """
    n_features = len(schema)
    if n_features < 2:
        raise ValueError("Partition clustering requires at least 2 features")
    abs_corr = np.clip(np.abs(_spearman_abs_matrix(X)), 0.0, 1.0)
    emp_dist = np.maximum(0.0, 1.0 - abs_corr)
    np.fill_diagonal(emp_dist, 0.0)

    if grouping == 'empirical':
        dist = emp_dist
    elif grouping == 'physical':
        dist = np.ones((n_features, n_features), dtype=float)
        feats = schema.features
        for a in range(n_features):
            dist[a, a] = 0.0
            fa = feats[a]
            for b in range(a + 1, n_features):
                fb = feats[b]
                if fa.shell == fb.shell and fa.family == fb.family and fa.atom_index == fb.atom_index:
                    d = 0.05 + 0.10 * emp_dist[a, b]
                elif fa.domain == fb.domain and fa.shell == fb.shell:
                    d = 0.30 + 0.15 * emp_dist[a, b]
                elif fa.domain == fb.domain:
                    d = 0.55 + 0.15 * emp_dist[a, b]
                else:
                    d = 0.85 + 0.15 * emp_dist[a, b]
                dist[a, b] = dist[b, a] = d
    else:
        raise ValueError(f"grouping must be 'physical' or 'empirical', not {grouping!r}")

    return linkage(squareform(dist, checks=False), method='average')


def feature_groups(
    X: np.ndarray,
    schema: FeatureSchema,
    grouping: Literal['physical', 'empirical'] = 'physical',
    *,
    correlation_threshold: float = 0.85,
) -> dict[str, np.ndarray]:
    """Partition all feature indices into named groups for clustered importance."""
    if grouping == 'physical':
        groups: dict[str, list[int]] = {}
        for feat in schema.features:
            if feat.shell is not None:
                prefix = 'site' if feat.shell == 0 else f'shell{feat.shell}'
                key = f'{prefix}_{feat.family}'
            else:
                key = feat.family
            groups.setdefault(key, []).append(feat.index)
        return {k: np.asarray(v, dtype=np.int64) for k, v in groups.items()}

    if grouping == 'empirical':
        n_features = len(schema)
        if n_features == 0:
            return {}
        if n_features == 1:
            return {schema.features[0].name: np.array([0], dtype=np.int64)}
        abs_corr = np.clip(np.abs(_spearman_abs_matrix(X)), 0.0, 1.0)
        dist = np.maximum(0.0, 1.0 - abs_corr)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method='average')
        labels = fcluster(Z, t=1.0 - correlation_threshold, criterion='distance')
        by_label: dict[int, list[int]] = {}
        for idx, label in enumerate(labels.tolist()):
            by_label.setdefault(int(label), []).append(idx)
        result: dict[str, np.ndarray] = {}
        for indices in by_label.values():
            key = schema.features[indices[0]].name if len(indices) == 1 else '+'.join(
                schema.features[i].name for i in indices[:3]
            ) + (f'+({len(indices) - 3})' if len(indices) > 3 else '')
            result[key] = np.asarray(indices, dtype=np.int64)
        return result

    raise ValueError(f"grouping must be 'physical' or 'empirical', not {grouping!r}")
