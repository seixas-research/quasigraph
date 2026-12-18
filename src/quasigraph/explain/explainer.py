# -*- coding: utf-8 -*-
# file: explain/explainer.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
``QuasiGraphExplainer``: physics-aware Shapley explainer wrapping tree, linear,
partition, permutation, and kernel SHAP explainers for Quasigraph ML pipelines.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from ..estimators import QuasiGraphFeaturizer
from ..quasigraph import to_atoms
from .collinearity import audit_collinearity, build_partition_tree
from .diagnostics import clustered_permutation_importance, compute_pdp_ice
from .results import ExplanationResult

EXPLAINER_TYPES = ('auto', 'tree', 'linear', 'partition', 'permutation', 'kernel')
PERTURBATION_MODES = ('tree_path_dependent', 'interventional')
GROUPING_MODES = ('none', 'physical', 'empirical')


def _import_shap() -> Any:
    try:
        import shap
    except ImportError as error:
        raise ImportError("quasigraph.explain requires shap: pip install quasigraph[explain]") from error
    return shap


def _is_tree_model(model: Any) -> bool:
    """Detect common tree-based estimators without importing optional ML libraries."""
    mod = type(model).__module__
    name = type(model).__name__
    if any(pkg in mod for pkg in ('xgboost', 'lightgbm', 'catboost')):
        return True
    tree_classes = (
        'DecisionTree', 'ExtraTree', 'RandomForest', 'ExtraTrees',
        'GradientBoosting', 'HistGradientBoosting', 'IsolationForest',
    )
    return any(name.startswith(prefix) for prefix in tree_classes)


def _is_linear_model(model: Any) -> bool:
    """Detect scikit-learn-style linear models."""
    return hasattr(model, 'coef_') and hasattr(model, 'intercept_') and not _is_tree_model(model)


def _unwrap_model_and_featurizer(
    model: Any,
    featurizer: QuasiGraphFeaturizer | None,
) -> tuple[Any, QuasiGraphFeaturizer]:
    """
    Accept either ``(model, featurizer=qg_featurizer)`` or a fitted
    ``sklearn.pipeline.Pipeline`` whose first step is a ``QuasiGraphFeaturizer``.
    """
    if isinstance(model, Pipeline):
        qg_idx = None
        for idx, (_, step) in enumerate(model.steps):
            if isinstance(step, QuasiGraphFeaturizer):
                qg_idx = idx
                break
        if qg_idx is None:
            if featurizer is None:
                raise ValueError("Pipeline does not contain a QuasiGraphFeaturizer; pass featurizer=... explicitly")
            return model, featurizer
        if qg_idx != 0:
            raise ValueError("QuasiGraphFeaturizer must be the first step of the Pipeline")
        qg_step = model.steps[0][1]
        remaining = model.steps[1:]
        if not remaining:
            raise ValueError("Pipeline has no estimator after QuasiGraphFeaturizer")
        predictor: Any = remaining[0][1] if len(remaining) == 1 else Pipeline(remaining)
        return predictor, qg_step

    if featurizer is None:
        raise ValueError("Pass either a fitted sklearn Pipeline containing QuasiGraphFeaturizer, or featurizer=...")
    if not isinstance(featurizer, QuasiGraphFeaturizer):
        raise TypeError(f"Expected a QuasiGraphFeaturizer, got {type(featurizer).__name__}")
    return model, featurizer


def _normalize_shap_arrays(
    values: np.ndarray,
    base_values: Any,
    n_samples: int,
    n_features: int,
    output_index: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize SHAP values to ``(n_samples, n_features)`` and base values to ``(n_samples,)``."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 3:
        idx = -1 if output_index is None else output_index
        arr = arr[:, :, idx]
    elif arr.ndim == 1 and n_samples == 1:
        arr = arr.reshape(1, n_features)
    if arr.shape != (n_samples, n_features):
        raise ValueError(f"Unexpected SHAP values shape {arr.shape}; expected ({n_samples}, {n_features})")

    base = np.asarray(base_values, dtype=float)
    base_arr: np.ndarray
    if base.ndim == 0:
        base_arr = np.full(n_samples, float(base), dtype=float)
    elif base.ndim == 1:
        if len(base) == n_samples:
            base_arr = base.astype(float)
        else:
            idx = -1 if output_index is None else output_index
            base_arr = np.full(n_samples, float(base[idx]), dtype=float)
    elif base.ndim == 2:
        idx = -1 if output_index is None else output_index
        base_arr = base[:, idx].astype(float)
    else:
        base_arr = np.full(n_samples, float(base.ravel()[0]), dtype=float)
    return arr, base_arr


class QuasiGraphExplainer:
    """
    Physically-aware Shapley explainer for models trained on Quasigraph features.

    Accepts either a fitted ``sklearn.pipeline.Pipeline`` starting with
    ``QuasiGraphFeaturizer`` or a ``(model, featurizer=...)`` pair, and uses
    ``featurizer.feature_schema_`` to decompose predictions by physical domain,
    descriptor family, coordination shell, chemical element, and 3D atomic site.
    """

    def __init__(
        self,
        model: Any,
        featurizer: QuasiGraphFeaturizer | None = None,
        background: Sequence[Any] | np.ndarray | None = None,
        *,
        explainer_type: Literal['auto', 'tree', 'linear', 'partition', 'permutation', 'kernel'] = 'auto',
        perturbation: Literal['tree_path_dependent', 'interventional'] = 'tree_path_dependent',
        grouping: Literal['none', 'physical', 'empirical'] = 'none',
        correlation_threshold: float = 0.85,
        output_index: int | None = None,
    ) -> None:
        if explainer_type not in EXPLAINER_TYPES:
            raise ValueError(f"explainer_type must be one of {EXPLAINER_TYPES}, not {explainer_type!r}")
        if perturbation not in PERTURBATION_MODES:
            raise ValueError(f"perturbation must be one of {PERTURBATION_MODES}, not {perturbation!r}")
        if grouping not in GROUPING_MODES:
            raise ValueError(f"grouping must be one of {GROUPING_MODES}, not {grouping!r}")

        predictor, qg_featurizer = _unwrap_model_and_featurizer(model, featurizer)
        check_is_fitted(qg_featurizer, 'feature_schema_')

        self.model = predictor
        self.featurizer = qg_featurizer
        self.schema = qg_featurizer.feature_schema_
        self.explainer_type = explainer_type
        self.perturbation = perturbation
        self.grouping = grouping
        self.correlation_threshold = correlation_threshold
        self.output_index = output_index
        self.background_X_: np.ndarray | None = self._transform_background(background)

    def _transform_background(self, background: Sequence[Any] | np.ndarray | None) -> np.ndarray | None:
        if background is None:
            return None
        if isinstance(background, np.ndarray):
            return np.asarray(background, dtype=float)
        if isinstance(background, pd.DataFrame):
            return background.to_numpy(dtype=float)
        return np.asarray(self.featurizer.transform(background), dtype=float)

    def _predict_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        if hasattr(self.model, 'predict_proba') and self.output_index is not None:
            idx = self.output_index
            return lambda X: np.asarray(self.model.predict_proba(X), dtype=float)[:, idx]
        return lambda X: np.asarray(self.model.predict(X), dtype=float).ravel()

    def _resolve_explainer_kind(self) -> str:
        if self.explainer_type != 'auto':
            return self.explainer_type
        if self.grouping in ('physical', 'empirical'):
            return 'partition'
        if _is_tree_model(self.model):
            return 'tree'
        if _is_linear_model(self.model):
            return 'linear'
        return 'permutation'

    def _build_shap_explainer(self, kind: str, X_eval: np.ndarray) -> Any:
        shap = _import_shap()
        X_bg = self.background_X_ if self.background_X_ is not None else X_eval

        if kind == 'tree':
            if self.perturbation == 'interventional':
                if self.background_X_ is None:
                    raise ValueError("perturbation='interventional' requires a background dataset")
                return shap.TreeExplainer(self.model, data=X_bg, feature_perturbation='interventional')
            return shap.TreeExplainer(self.model, feature_perturbation='tree_path_dependent')

        if kind == 'linear':
            if self.background_X_ is None:
                raise ValueError("LinearExplainer requires a background dataset")
            return shap.LinearExplainer(self.model, X_bg)

        if kind == 'partition':
            if self.background_X_ is None:
                raise ValueError("PartitionExplainer / grouped SHAP requires a background dataset")
            group_mode: Literal['physical', 'empirical'] = (
                'empirical' if self.grouping == 'empirical' else 'physical'
            )
            clustering = build_partition_tree(X_bg, self.schema, grouping=group_mode)
            masker = shap.maskers.Partition(X_bg, clustering=clustering)
            return shap.PartitionExplainer(self._predict_fn(), masker)

        if kind == 'permutation':
            if self.background_X_ is None:
                raise ValueError("PermutationExplainer requires a background dataset")
            return shap.PermutationExplainer(self._predict_fn(), X_bg)

        if kind == 'kernel':
            if self.background_X_ is None:
                raise ValueError("KernelExplainer requires a background dataset")
            return shap.KernelExplainer(self._predict_fn(), X_bg)

        raise ValueError(f"Unsupported explainer kind {kind!r}")

    def explain(
        self,
        structures: Sequence[Any],
        *,
        interactions: bool = False,
        check_collinearity: bool = True,
    ) -> ExplanationResult:
        """
        Compute feature-level Shapley values (and optionally TreeSHAP
        interaction values) for ``structures`` and return an ``ExplanationResult``.
        """
        atoms_list = [to_atoms(s) for s in structures]
        if not atoms_list:
            raise ValueError("structures must not be empty")
        X_eval = np.asarray(self.featurizer.transform(atoms_list), dtype=float)
        kind = self._resolve_explainer_kind()
        shap_explainer = self._build_shap_explainer(kind, X_eval)

        if kind == 'kernel':
            raw_vals = shap_explainer.shap_values(X_eval, silent=True)
            base_vals = shap_explainer.expected_value
        else:
            exp = shap_explainer(X_eval)
            raw_vals = exp.values
            base_vals = exp.base_values

        values, base_values = _normalize_shap_arrays(
            raw_vals, base_vals, len(atoms_list), len(self.schema), self.output_index
        )

        interaction_tensor: np.ndarray | None = None
        if interactions:
            if not hasattr(shap_explainer, 'shap_interaction_values'):
                raise ValueError(
                    f"interactions=True is only supported for tree explainers (got explainer_type={kind!r})"
                )
            raw_inter = np.asarray(shap_explainer.shap_interaction_values(X_eval), dtype=float)
            if raw_inter.ndim == 4:
                idx = -1 if self.output_index is None else self.output_index
                raw_inter = raw_inter[:, :, :, idx]
            interaction_tensor = raw_inter

        collinearity = None
        if check_collinearity:
            X_ref = self.background_X_ if self.background_X_ is not None else X_eval
            collinearity = audit_collinearity(
                X_ref, self.schema, correlation_threshold=self.correlation_threshold
            )

        return ExplanationResult(
            values=values,
            base_values=base_values,
            feature_values=X_eval,
            schema=self.schema,
            structures=atoms_list,
            featurizer=self.featurizer,
            interactions=interaction_tensor,
            collinearity=collinearity,
            explainer_type=kind,
        )

    def clustered_permutation_importance(
        self,
        structures: Sequence[Any],
        y: Sequence[float] | np.ndarray,
        *,
        grouping: Literal['physical', 'empirical'] = 'empirical',
        scoring: str | Callable[[np.ndarray, np.ndarray], float] = 'neg_mean_absolute_error',
        n_repeats: int = 10,
        random_state: int | None = 0,
    ) -> pd.DataFrame:
        """Compute grouped permutation importance by permuting collinear clusters jointly."""
        X_eval = np.asarray(self.featurizer.transform(structures), dtype=float)
        return clustered_permutation_importance(
            self._predict_fn(),
            X_eval,
            np.asarray(y, dtype=float),
            self.schema,
            grouping=grouping,
            correlation_threshold=self.correlation_threshold,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
        )

    def pdp_ice(
        self,
        structures: Sequence[Any],
        feature: str | int | tuple[str | int, str | int],
        *,
        method: Literal['ale', 'pdp'] = 'ale',
        grid_resolution: int = 20,
    ) -> dict[str, np.ndarray]:
        """Compute 1D or 2D ALE (default, collinearity-safe) or PDP/ICE curves for descriptor(s)."""
        X_eval = np.asarray(self.featurizer.transform(structures), dtype=float)
        return compute_pdp_ice(
            self._predict_fn(),
            X_eval,
            self.schema,
            feature,
            method=method,
            grid_resolution=grid_resolution,
        )
