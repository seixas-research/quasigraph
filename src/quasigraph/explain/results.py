# -*- coding: utf-8 -*-
# file: explain/results.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
``ExplanationResult`` container exposing exact Shapley aggregations via
``FeatureSchema`` (domain, family, coordination shell, element, interactions)
and 3D attribution mapping/export onto ASE ``Atoms`` objects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from ase import Atoms

from ..schema import FeatureSchema
from .collinearity import CollinearityReport
from .io import export_3d_attributions, export_chemiscope
from .projection import project_to_atoms


@dataclass
class ExplanationResult:
    """
    Result of ``QuasiGraphExplainer.explain(...)`` holding raw Shapley values,
    provenance schema, optional interaction tensors, collinearity diagnostics,
    and physics-aware aggregation helpers.
    """

    values: np.ndarray
    base_values: np.ndarray
    feature_values: np.ndarray
    schema: FeatureSchema
    structures: list[Atoms]
    featurizer: Any
    interactions: np.ndarray | None = None
    collinearity: CollinearityReport | None = None
    explainer_type: str = ''

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def to_dataframe(self) -> pd.DataFrame:
        """Raw per-feature Shapley values as a ``(n_structures, n_features)`` DataFrame."""
        return pd.DataFrame(self.values, columns=self.schema.names)

    def _aggregate_by(self, field: str, *, rename: dict[Any, str] | None = None) -> pd.DataFrame:
        groups = self.schema.group_by(field)
        data = {}
        for key, indices in groups.items():
            col_name = rename[key] if (rename and key in rename) else str(key)
            data[col_name] = self.values[:, indices].sum(axis=1)
        return pd.DataFrame(data)

    def by_domain(self) -> pd.DataFrame:
        """
        Exact Shapley attribution summed by physical domain (``chemical``,
        ``geometric``, ``angular``, ``compositional``, ``topological``).
        """
        return self._aggregate_by('domain')

    def by_family(self) -> pd.DataFrame:
        """
        Exact Shapley attribution summed by descriptor family
        (``electronic``, ``atomic_size``, ``coordination``, ``bond_geometry``,
        ``angular``, ``composition``, ...).
        """
        return self._aggregate_by('family')

    def by_shell(self) -> pd.DataFrame:
        """
        Exact Shapley attribution summed by coordination shell (``site``,
        ``shell1``, ``shell2``, ...; available for ``kind='site'``).
        """
        groups = self.schema.group_by('shell')
        if not groups:
            raise ValueError(f"by_shell() requires shell metadata (kind='site'), got kind={self.schema.kind!r}")
        rename = {k: ('site' if k == 0 else f'shell{k}') for k in sorted(groups)}
        data = {rename[k]: self.values[:, groups[k]].sum(axis=1) for k in sorted(groups)}
        return pd.DataFrame(data)

    def by_element(self) -> pd.DataFrame:
        """
        Exact Shapley attribution summed over element-specific features
        (``frac_<El>`` or ``shell<k>_n_<El>``).
        """
        groups = self.schema.group_by('element')
        if not groups:
            raise ValueError(f"by_element() has no element-specific features for kind={self.schema.kind!r}")
        return pd.DataFrame({str(el): self.values[:, groups[el]].sum(axis=1) for el in sorted(groups)})

    def top_features(self, k: int = 10) -> pd.DataFrame:
        """Top-``k`` features ranked by mean absolute Shapley value."""
        mean_abs = np.mean(np.abs(self.values), axis=0)
        mean_signed = np.mean(self.values, axis=0)
        order = np.argsort(mean_abs)[::-1][:k]
        rows = []
        for idx in order.tolist():
            meta = self.schema.features[idx]
            rows.append({
                'feature': meta.name,
                'domain': str(meta.domain),
                'family': meta.family,
                'mean_abs_shap': float(mean_abs[idx]),
                'mean_shap': float(mean_signed[idx]),
            })
        return pd.DataFrame(rows)

    def interaction(self, feature_a: str, feature_b: str) -> np.ndarray:
        """
        Per-structure total Shapley interaction ``Phi_ab + Phi_ba`` (or main
        effect ``Phi_aa`` when ``feature_a == feature_b``).
        """
        if self.interactions is None:
            raise ValueError("Interaction values were not computed; pass interactions=True to explain()")
        names = self.schema.names
        if feature_a not in names:
            raise ValueError(f"Unknown feature {feature_a!r}")
        if feature_b not in names:
            raise ValueError(f"Unknown feature {feature_b!r}")
        ia, ib = names.index(feature_a), names.index(feature_b)
        if ia == ib:
            return self.interactions[:, ia, ia].copy()
        return (self.interactions[:, ia, ib] + self.interactions[:, ib, ia]).copy()

    def top_interactions(self, k: int = 10) -> pd.DataFrame:
        """Top-``k`` off-diagonal feature interaction pairs ranked by mean ``|Phi_ab + Phi_ba|``."""
        if self.interactions is None:
            raise ValueError("Interaction values were not computed; pass interactions=True to explain()")
        n_features = len(self.schema)
        names = self.schema.names
        pairs = []
        for a in range(n_features):
            for b in range(a + 1, n_features):
                vals = self.interactions[:, a, b] + self.interactions[:, b, a]
                pairs.append({
                    'feature_a': names[a],
                    'feature_b': names[b],
                    'mean_abs_interaction': float(np.mean(np.abs(vals))),
                    'mean_interaction': float(np.mean(vals)),
                })
        df = pd.DataFrame(pairs)
        if not df.empty:
            df = df.sort_values('mean_abs_interaction', ascending=False, ignore_index=True).head(k)
        return df

    def to_atoms(
        self,
        index: int = 0,
        *,
        projection: Literal['extremal', 'uniform', 'deviation'] = 'extremal',
    ) -> Atoms:
        """
        Return a copy of ``structures[index]`` with per-atom Shapley arrays
        (``shap_value``, ``shap_chemical``, ``shap_geometric``, ``shap_angular``).
        """
        return project_to_atoms(
            self.structures[index],
            self.values[index],
            self.schema,
            base_value=float(self.base_values[index]),
            featurizer=self.featurizer,
            projection=projection,
        )

    def export_3d(
        self,
        path: str | Path,
        indices: Sequence[int] | None = None,
        *,
        projection: Literal['extremal', 'uniform', 'deviation'] = 'extremal',
        file_format: str | None = None,
    ) -> Path:
        """Write Shapley-attributed 3D structures to ``.extxyz`` or ``.cif``."""
        selected = range(len(self)) if indices is None else indices
        attributed = [self.to_atoms(int(idx), projection=projection) for idx in selected]
        return export_3d_attributions(attributed, path, file_format=file_format)

    def export_chemiscope(
        self,
        path: str | Path,
        indices: Sequence[int] | None = None,
        *,
        projection: Literal['extremal', 'uniform', 'deviation'] = 'extremal',
        name: str = 'Quasigraph Shapley Explanation',
        description: str = 'Structure-property and per-atom Shapley attributions generated by Quasigraph.',
        authors: Sequence[str] = (),
    ) -> Path:
        """Write a Chemiscope ``.json`` or ``.json.gz`` bundle for interactive 3D exploration."""
        selected = list(range(len(self))) if indices is None else [int(i) for i in indices]
        attributed = [self.to_atoms(idx, projection=projection) for idx in selected]
        preds = (self.base_values + self.values.sum(axis=1))[selected]
        domain_df = self.by_domain().iloc[selected]
        struct_props: dict[str, Sequence[float]] = {
            'prediction': preds.tolist(),
            'base_value': self.base_values[selected].tolist(),
            'shap_total': self.values[selected].sum(axis=1).tolist(),
        }
        for col in domain_df.columns:
            struct_props[f'shap_{col}'] = domain_df[col].to_numpy(dtype=float).tolist()
        return export_chemiscope(
            attributed, path, structure_properties=struct_props, name=name, description=description, authors=authors
        )
