# -*- coding: utf-8 -*-
# file: explain/projection.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
Map feature-level Shapley values back onto 3D ASE ``Atoms`` objects as
per-atom scalar arrays (``shap_value``, ``shap_chemical``, ``shap_geometric``,
``shap_angular``), preserving exact sum conservation.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from ase import Atoms

from .. import geometry
from ..quasigraph import QuasiGraph
from ..schema import FeatureDomain, FeatureMeta, FeatureSchema

PROJECTION_MODES = ('extremal', 'uniform', 'deviation')


def _build_quasigraph_from_featurizer(atoms: Atoms, featurizer: Any) -> QuasiGraph:
    """Reconstruct a ``QuasiGraph`` using the fitted ``QuasiGraphFeaturizer`` settings."""
    kwargs: dict[str, Any] = dict(
        pbc=featurizer.pbc,
        tolerance=featurizer.tolerance,
        temperature=featurizer.temperature,
        normalization=featurizer.normalization,
        cn_max=featurizer.cn_max,
        chemical_features=featurizer.chemical_features,
        geometric_features=featurizer.geometric_features,
        backend=featurizer.backend,
        pair_cutoffs=getattr(featurizer, 'pair_cutoffs', None),
        bond_weights=getattr(featurizer, 'bond_weights', 'hard'),
        atom_features=getattr(featurizer, 'atom_features', None),
    )
    return QuasiGraph(atoms, **kwargs)


def _distribute_weights(
    atom_indices: np.ndarray,
    multiplicities: np.ndarray,
    values: np.ndarray | None,
    aggregation: str | None,
    projection: str,
) -> np.ndarray:
    """Compute normalized non-negative projection weights over ``atom_indices``."""
    n = len(atom_indices)
    if n == 0:
        return np.empty(0, dtype=float)
    mult = np.asarray(multiplicities, dtype=float)
    if projection == 'extremal' and aggregation in ('min', 'max') and values is not None:
        valid = np.isfinite(values)
        if np.any(valid):
            target = float(np.min(values[valid])) if aggregation == 'min' else float(np.max(values[valid]))
            is_ext = valid & np.isclose(values, target, rtol=1e-12, atol=1e-12)
            if np.any(is_ext):
                w = np.where(is_ext, mult, 0.0)
                return w / float(np.sum(w))
    if projection == 'deviation' and values is not None:
        valid = np.isfinite(values)
        if np.any(valid):
            mean_val = float(np.average(values[valid], weights=mult[valid]))
            dev = np.where(valid, mult * np.abs(values - mean_val), 0.0)
            total_dev = float(np.sum(dev))
            if total_dev > 1e-15:
                return dev / total_dev
    total = float(np.sum(mult))
    return mult / total if total > 0 else np.full(n, 1.0 / n, dtype=float)


def _add_to_domain(
    domain_arrays: dict[str, np.ndarray],
    total: np.ndarray,
    atom_indices: np.ndarray,
    amounts: np.ndarray,
    feat: FeatureMeta,
) -> None:
    np.add.at(total, atom_indices, amounts)
    if feat.domain == FeatureDomain.CHEMICAL:
        np.add.at(domain_arrays['shap_chemical'], atom_indices, amounts)
    elif feat.domain == FeatureDomain.GEOMETRIC:
        np.add.at(domain_arrays['shap_geometric'], atom_indices, amounts)
    elif feat.domain == FeatureDomain.ANGULAR:
        np.add.at(domain_arrays['shap_angular'], atom_indices, amounts)
    elif feat.domain == FeatureDomain.ELECTRONIC:
        np.add.at(domain_arrays['shap_electronic'], atom_indices, amounts)


def project_to_atoms(
    atoms: Atoms,
    shap_values: np.ndarray,
    schema: FeatureSchema,
    *,
    base_value: float = 0.0,
    featurizer: Any = None,
    projection: Literal['extremal', 'uniform', 'deviation'] = 'extremal',
) -> Atoms:
    """
    Map a 1D vector of feature Shapley values ``shap_values`` onto a copy of
    ``atoms``, storing:

    - ``atoms.arrays["shap_value"]`` (total per-atom attribution)
    - ``atoms.arrays["shap_chemical"]``
    - ``atoms.arrays["shap_geometric"]``
    - ``atoms.arrays["shap_angular"]``
    - ``atoms.info["quasigraph_shap_global_residual"]`` (global / padded terms)

    Exact conservation holds in all modes:
    ``atoms.arrays["shap_value"].sum() + atoms.info["quasigraph_shap_global_residual"] == shap_values.sum()``.
    """
    if projection not in PROJECTION_MODES:
        raise ValueError(f"projection must be one of {PROJECTION_MODES}, not {projection!r}")
    phi = np.asarray(shap_values, dtype=float).ravel()
    if len(phi) != len(schema):
        raise ValueError(f"shap_values length ({len(phi)}) does not match schema length ({len(schema)})")

    out = atoms.copy()
    n_atoms = len(out)
    total = np.zeros(n_atoms, dtype=float)
    domain_arrays = {
        'shap_chemical': np.zeros(n_atoms, dtype=float),
        'shap_geometric': np.zeros(n_atoms, dtype=float),
        'shap_angular': np.zeros(n_atoms, dtype=float),
        'shap_electronic': np.zeros(n_atoms, dtype=float),
    }
    global_residual = 0.0

    if schema.kind == 'atoms':
        for feat in schema.features:
            val = float(phi[feat.index])
            if feat.atom_index is not None and 0 <= feat.atom_index < n_atoms:
                idx = np.array([feat.atom_index], dtype=np.int64)
                _add_to_domain(domain_arrays, total, idx, np.array([val]), feat)
            else:
                global_residual += val
        method_label = 'exact'
    elif schema.kind == 'site':
        if featurizer is None:
            raise ValueError("featurizer is required to project kind='site' SHAP values onto atoms")
        qgr = _build_quasigraph_from_featurizer(out, featurizer)
        table = qgr._atom_table()
        symbols = np.asarray(qgr.chemical_symbols)
        site_idx = qgr._resolve_site(featurizer.site)
        pair_list = qgr._bonded_pairs()
        image_shells = geometry.pair_neighbor_shells(
            pair_list.i, pair_list.j, pair_list.shifts, n_atoms, site_idx, featurizer.shells
        )
        positions = out.get_positions()
        cell = np.asarray(out.cell, dtype=float) if any(qgr.pbc) else np.zeros((3, 3), dtype=float)

        shell_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for k, (shell_atoms, images) in enumerate(image_shells, start=1):
            dists = np.linalg.norm(positions[shell_atoms] + images @ cell - positions[site_idx], axis=1)
            shell_cache[k] = (shell_atoms, np.ones(len(shell_atoms), dtype=float), dists)

        for feat in schema.features:
            val = float(phi[feat.index])
            if feat.shell == 0:
                _add_to_domain(domain_arrays, total, np.array([site_idx], dtype=np.int64), np.array([val]), feat)
                continue
            if feat.shell is None or feat.shell not in shell_cache:
                global_residual += val
                continue
            shell_atoms, mult, dists = shell_cache[feat.shell]
            if len(shell_atoms) == 0:
                global_residual += val
                continue
            if feat.element is not None:
                el_mask = symbols[shell_atoms] == feat.element
                if not np.any(el_mask):
                    global_residual += val
                    continue
                target_atoms = shell_atoms[el_mask]
                w = np.full(len(target_atoms), 1.0 / len(target_atoms), dtype=float)
                _add_to_domain(domain_arrays, total, target_atoms, val * w, feat)
            elif feat.descriptor == 'dist':
                w = _distribute_weights(shell_atoms, mult, dists, feat.aggregation, projection)
                _add_to_domain(domain_arrays, total, shell_atoms, val * w, feat)
            elif feat.descriptor in table.columns:
                col_vals = table[feat.descriptor].to_numpy(dtype=float)[shell_atoms]
                w = _distribute_weights(shell_atoms, mult, col_vals, feat.aggregation, projection)
                _add_to_domain(domain_arrays, total, shell_atoms, val * w, feat)
            else:
                w = _distribute_weights(shell_atoms, mult, None, feat.aggregation, projection)
                _add_to_domain(domain_arrays, total, shell_atoms, val * w, feat)
        method_label = f'site_shell_{projection}'
    elif schema.kind == 'structure':
        qgr = _build_quasigraph_from_featurizer(out, featurizer) if featurizer is not None else QuasiGraph(out)
        table = qgr._atom_table()
        symbols = np.asarray(qgr.chemical_symbols)
        site_w_spec = getattr(featurizer, 'site_weights', None) if featurizer is not None else None
        base_weights = (
            qgr._resolve_site_weights(site_w_spec) if site_w_spec is not None else np.ones(n_atoms, dtype=float)
        )
        all_idx = np.arange(n_atoms, dtype=np.int64)

        for feat in schema.features:
            val = float(phi[feat.index])
            if n_atoms == 0 or feat.descriptor == 'n_atoms':
                global_residual += val
                continue
            if feat.element is not None:
                el_idx = np.flatnonzero(symbols == feat.element)
                if len(el_idx) == 0:
                    global_residual += val
                    continue
                w = np.full(len(el_idx), 1.0 / len(el_idx), dtype=float)
                _add_to_domain(domain_arrays, total, el_idx, val * w, feat)
            elif feat.descriptor in table.columns:
                col_vals = table[feat.descriptor].to_numpy(dtype=float)
                active = base_weights > 0
                if not np.any(active):
                    global_residual += val
                    continue
                active_idx = all_idx[active]
                w = _distribute_weights(
                    active_idx, base_weights[active], col_vals[active], feat.aggregation, projection
                )
                _add_to_domain(domain_arrays, total, active_idx, val * w, feat)
            else:
                global_residual += val
        method_label = f'structure_{projection}'
    else:
        raise ValueError(f"Unsupported schema kind {schema.kind!r}")

    out.arrays['shap_value'] = total
    for key, arr in domain_arrays.items():
        out.arrays[key] = arr
    out.info['quasigraph_shap_kind'] = schema.kind
    out.info['quasigraph_shap_projection'] = method_label
    out.info['quasigraph_shap_base_value'] = float(base_value)
    out.info['quasigraph_shap_global_residual'] = float(global_residual)
    return out
