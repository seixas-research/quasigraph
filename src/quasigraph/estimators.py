# -*- coding: utf-8 -*-
# file: estimators.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
scikit-learn transformer that turns a list of structures into a feature
matrix, so that quasigraph can be the first step of a ``Pipeline`` (requires
scikit-learn).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from numbers import Integral, Real
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_is_fitted

from . import elements as elements_module
from .batch import KINDS, PARALLEL_BACKENDS, featurize
from .quasigraph import (BOND_WEIGHT_MODES, DEFAULT_CHEMICAL_FEATURES, DEFAULT_GEOMETRIC_FEATURES,
                         QuasiGraph, STRUCTURE_STATISTICS, to_atoms)
from .schema import build_feature_schema

_UNKNOWN_ELEMENT_POLICIES = ('warn', 'ignore', 'error')


class QuasiGraphFeaturizer(TransformerMixin, BaseEstimator):
    """
    Featurize structures (``ase.Atoms`` or pymatgen objects) with quasigraph.

    ``fit`` fixes the columns from the training structures (the element list
    and, for ``kind='atoms'``, the padding length) and builds
    ``feature_schema_``; ``transform`` returns a float array with one row per
    structure, named by ``get_feature_names_out``.  Use
    ``set_output(transform='pandas')`` to get a DataFrame instead.

    Parameters:
    -----------
    kind : {'structure', 'site', 'atoms'}
        Descriptor of every structure, as in ``quasigraph.featurize``.
    site, shells, statistics :
        As in ``quasigraph.featurize``.
    elements : list of str or None
        Element symbols of the composition / neighbour-count columns; None
        learns the sorted set of symbols of the training structures.
    n_jobs : int
        Number of workers of ``featurize``.
    pbc, tolerance, temperature, normalization, cn_max, chemical_features, geometric_features, backend, pad_value :
        Passed to ``QuasiGraph``.
    handle_unknown_elements : {'warn', 'ignore', 'error'}, optional
        How chemical elements unseen during ``fit`` are handled in ``transform``
        for ``kind`` in ``('structure', 'site')`` (default 'warn').
    parallel_backend : {'auto', 'processes', 'threads'}, optional
        Passed to ``quasigraph.featurize``.
    nan_policy : {'propagate', 'omit'} or None, optional
        Passed to ``quasigraph.featurize``.
    pair_cutoffs : dict of (str, str) -> float or None, optional
        Passed to ``QuasiGraph``.
    bond_weights : {'hard', 'fermi', 'econ'}, optional
        Passed to ``QuasiGraph``.
    site_weights : str, array-like, callable, or None, optional
        Passed to ``quasigraph.featurize`` when ``kind='structure'``.
    cache_dir : str, Path, or None, optional
        Passed to ``quasigraph.featurize``.
    atom_features : sequence of str or None, optional
        Per-atom array names from ``atoms.arrays`` passed to ``QuasiGraph``.
    chunk_size : int or None, optional
        Streaming chunk size passed to ``quasigraph.featurize``.
    """

    _parameter_constraints: dict[str, list[Any]] = {
        'kind': [StrOptions(set(KINDS))],
        'shells': [Interval(Integral, 1, None, closed='left')],
        'tolerance': [Interval(Real, -1.0, None, closed='left')],
        'temperature': [Interval(Real, 0.0, None, closed='left')],
        'normalization': ['boolean'],
        'backend': [StrOptions({'dense', 'vesin'})],
        'bond_weights': [StrOptions(set(BOND_WEIGHT_MODES))],
        'handle_unknown_elements': [StrOptions(set(_UNKNOWN_ELEMENT_POLICIES))],
        'parallel_backend': [StrOptions(set(PARALLEL_BACKENDS))],
        'nan_policy': [StrOptions({'propagate', 'omit'}), None],
        'chunk_size': [Interval(Integral, 1, None, closed='left'), None],
    }

    def __init__(self, kind='structure', site=None, shells=2, statistics=STRUCTURE_STATISTICS, elements=None,
                 n_jobs=1, pbc=None, tolerance=0.4, temperature=0.1, normalization=True, cn_max=None,
                 chemical_features=None, geometric_features=None, backend='dense',
                 pad_value=0.0, handle_unknown_elements='warn', parallel_backend='auto', nan_policy=None,
                 pair_cutoffs=None, bond_weights='hard', site_weights=None, cache_dir=None,
                 atom_features=None, chunk_size=None):
        self.kind = kind
        self.site = site
        self.shells = shells
        self.statistics = statistics
        self.elements = elements
        self.n_jobs = n_jobs
        self.pbc = pbc
        self.tolerance = tolerance
        self.temperature = temperature
        self.normalization = normalization
        self.cn_max = cn_max
        self.chemical_features = chemical_features
        self.geometric_features = geometric_features
        self.backend = backend
        self.pad_value = pad_value
        self.handle_unknown_elements = handle_unknown_elements
        self.parallel_backend = parallel_backend
        self.nan_policy = nan_policy
        self.pair_cutoffs = pair_cutoffs
        self.bond_weights = bond_weights
        self.site_weights = site_weights
        self.cache_dir = cache_dir
        self.atom_features = atom_features
        self.chunk_size = chunk_size

    def _validate_params_config(self) -> tuple[list[str], list[str], list[str]]:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if self.kind == 'site' and self.site is None:
            raise ValueError("kind='site' needs a site (atom index or unique chemical symbol)")
        if self.backend not in ('dense', 'vesin'):
            raise ValueError(f"backend must be 'dense' or 'vesin', not {self.backend!r}")
        if self.bond_weights not in BOND_WEIGHT_MODES:
            raise ValueError(f"bond_weights must be one of {BOND_WEIGHT_MODES}, not {self.bond_weights!r}")
        if self.handle_unknown_elements not in _UNKNOWN_ELEMENT_POLICIES:
            raise ValueError(
                f"handle_unknown_elements must be one of {_UNKNOWN_ELEMENT_POLICIES}, "
                f"not {self.handle_unknown_elements!r}"
            )
        if self.parallel_backend not in PARALLEL_BACKENDS:
            raise ValueError(f"parallel_backend must be one of {PARALLEL_BACKENDS}, not {self.parallel_backend!r}")
        if self.kind == 'structure':
            unknown = [s for s in self.statistics if s not in STRUCTURE_STATISTICS]
            if unknown:
                raise ValueError(f"Unknown statistics {unknown}; available: {list(STRUCTURE_STATISTICS)}")
        chem = list(DEFAULT_CHEMICAL_FEATURES if self.chemical_features is None else self.chemical_features)
        geom = list(DEFAULT_GEOMETRIC_FEATURES if self.geometric_features is None else self.geometric_features)
        atom_feats = list(self.atom_features) if self.atom_features is not None else []
        elements_module.validate_features(chem)
        QuasiGraph.validate_geometric_features(geom)
        return chem, geom, atom_feats

    def _featurize(self, structures, n_jobs):
        options = dict(pbc=self.pbc, tolerance=self.tolerance, temperature=self.temperature,
                       normalization=self.normalization, cn_max=self.cn_max,
                       chemical_features=self.chemical_features, geometric_features=self.geometric_features,
                       backend=self.backend, pad_value=self.pad_value,
                       pair_cutoffs=self.pair_cutoffs, bond_weights=self.bond_weights,
                       atom_features=self.atom_features)
        if self.kind == 'atoms':
            options['nmax'] = self.nmax_
        return featurize(structures, kind=self.kind, n_jobs=n_jobs, elements=self.elements_, site=self.site,
                         shells=self.shells, statistics=self.statistics, parallel_backend=self.parallel_backend,
                         nan_policy=self.nan_policy, site_weights=self.site_weights, cache_dir=self.cache_dir,
                         chunk_size=self.chunk_size, **options)

    def fit(self, X: Iterable[Any], y: Any = None) -> QuasiGraphFeaturizer:
        """Learn the element list (and padding length) and build ``feature_schema_``."""
        chem, geom, atom_feats = self._validate_params_config()
        structures = [to_atoms(structure) for structure in X]
        if not structures:
            raise ValueError("QuasiGraphFeaturizer needs at least one structure to fit")
        if self.elements is None:
            self.elements_ = sorted({s for atoms in structures for s in atoms.get_chemical_symbols()})
        else:
            self.elements_ = list(self.elements)
        self.nmax_ = max(len(atoms) for atoms in structures)
        config = {
            'kind': self.kind,
            'site': self.site,
            'shells': self.shells,
            'statistics': list(self.statistics),
            'tolerance': self.tolerance,
            'temperature': self.temperature,
            'normalization': self.normalization,
            'cn_max': self.cn_max,
            'bond_weights': self.bond_weights,
            'pair_cutoffs': sorted(self.pair_cutoffs.items()) if self.pair_cutoffs else None,
            'chemical_features': chem,
            'geometric_features': geom,
            'atom_features': atom_feats,
        }
        self.feature_schema_ = build_feature_schema(
            kind=self.kind,
            chemical_features=chem,
            geometric_features=geom,
            atom_features=atom_feats,
            elements=self.elements_,
            shells=self.shells,
            statistics=self.statistics,
            n_atoms=self.nmax_,
            config=config,
        )
        self.feature_names_out_ = self.feature_schema_.names
        self.n_features_out_ = len(self.feature_names_out_)
        return self

    def transform(self, X: Iterable[Any]) -> np.ndarray:
        """Feature matrix (n_structures, n_features) of the structures ``X``."""
        check_is_fitted(self, 'feature_names_out_')
        structures = [to_atoms(structure) for structure in X]
        if not structures:
            return np.empty((0, self.n_features_out_), dtype=float)
        if self.kind == 'atoms' and max(len(atoms) for atoms in structures) > self.nmax_:
            raise ValueError(f"A structure has more atoms than the {self.nmax_} seen in fit")
        if self.kind in ('structure', 'site') and self.handle_unknown_elements != 'ignore':
            known = set(self.elements_)
            unseen = sorted({s for atoms in structures for s in atoms.get_chemical_symbols()} - known)
            if unseen:
                message = f"Unseen elements in transform() not present in fit(): {unseen}"
                if self.handle_unknown_elements == 'error':
                    raise ValueError(message)
                warnings.warn(message, UserWarning, stacklevel=2)
        df = self._featurize(structures, n_jobs=self.n_jobs)
        if list(df.columns) != self.feature_names_out_:
            raise ValueError("The structures give other features than in fit")
        return df.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Names of the columns of ``transform``."""
        check_is_fitted(self, 'feature_names_out_')
        return np.asarray(self.feature_names_out_, dtype=object)
