# -*- coding: utf-8 -*-
# file: schema.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
Strongly typed feature provenance metadata (``FeatureMeta`` and ``FeatureSchema``).

Maps every column index of a Quasigraph descriptor vector back to its physical
domain (chemical, geometric, angular, compositional, topological), descriptor
family, atom index, chemical element, coordination shell, and aggregation
operator.  Used by ``QuasiGraph.get_feature_schema``,
``QuasiGraphFeaturizer.feature_schema_``, and downstream explainability tools.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from .version import __version__


class FeatureDomain(StrEnum):
    """Physical domain of a descriptor feature."""

    CHEMICAL = 'chemical'
    GEOMETRIC = 'geometric'
    ANGULAR = 'angular'
    ELECTRONIC = 'electronic'
    COMPOSITIONAL = 'compositional'
    TOPOLOGICAL = 'topological'


_ANGULAR_NAMES = frozenset({'angle_mean', 'angle_std', 'q4', 'q6', 'q4_smooth', 'q6_smooth'})
_COORDINATION_NAMES = frozenset({'CN', 'GCN', 'CN_smooth', 'GCN_smooth'})
_BOND_GEOMETRY_NAMES = frozenset({
    'bond_mean', 'bond_min', 'bond_max', 'bond_std', 'bond_strain',
    'bond_mean_smooth', 'bond_strain_smooth',
})
_SIZE_CHEMICAL_NAMES = frozenset({'covalent_radius', 'atomic_radius', 'vdw_radius', 'atomic_weight'})
_PERIODIC_CHEMICAL_NAMES = frozenset({'group', 'period'})


def _feature_domain_and_family(name: str, is_geometric: bool) -> tuple[FeatureDomain, str]:
    """Classify a per-atom feature name into ``(FeatureDomain, family)``."""
    if is_geometric:
        if name in _ANGULAR_NAMES:
            return FeatureDomain.ANGULAR, 'angular'
        if name in _COORDINATION_NAMES:
            return FeatureDomain.GEOMETRIC, 'coordination'
        if name in _BOND_GEOMETRY_NAMES:
            return FeatureDomain.GEOMETRIC, 'bond_geometry'
        return FeatureDomain.GEOMETRIC, 'geometric'
    if name in _SIZE_CHEMICAL_NAMES:
        return FeatureDomain.CHEMICAL, 'atomic_size'
    if name in _PERIODIC_CHEMICAL_NAMES:
        return FeatureDomain.CHEMICAL, 'periodic_table'
    return FeatureDomain.CHEMICAL, 'electronic'


def compute_config_hash(config: Mapping[str, Any] | None) -> str:
    """Deterministic short SHA-256 fingerprint of a featurization configuration."""
    payload = json.dumps(config or {}, sort_keys=True, default=str).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class FeatureMeta:
    """Provenance metadata for a single column in a flattened Quasigraph feature vector."""

    index: int
    name: str
    domain: FeatureDomain
    family: str
    descriptor: str
    kind: str
    atom_index: int | None = None
    element: str | None = None
    shell: int | None = None
    aggregation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data['domain'] = str(self.domain)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureMeta:
        return cls(
            index=int(data['index']),
            name=str(data['name']),
            domain=FeatureDomain(data['domain']),
            family=str(data['family']),
            descriptor=str(data['descriptor']),
            kind=str(data['kind']),
            atom_index=data.get('atom_index'),
            element=data.get('element'),
            shell=data.get('shell'),
            aggregation=data.get('aggregation'),
        )


@dataclass(frozen=True)
class FeatureSchema:
    """Ordered registry of ``FeatureMeta`` entries describing a Quasigraph output vector."""

    features: tuple[FeatureMeta, ...]
    kind: str
    quasigraph_version: str = __version__
    config_hash: str = ''

    def __len__(self) -> int:
        return len(self.features)

    @property
    def names(self) -> list[str]:
        """Ordered column names matching the descriptor vector."""
        return [feat.name for feat in self.features]

    def indices_by(self, **criteria: Any) -> np.ndarray:
        """
        Return sorted integer indices of features matching all ``field=value``
        criteria (e.g. ``schema.indices_by(domain='geometric', shell=1)``).
        """
        matched = []
        for feat in self.features:
            ok = True
            for key, expected in criteria.items():
                actual = getattr(feat, key)
                if key == 'domain' and isinstance(expected, str):
                    expected = FeatureDomain(expected)
                if actual != expected:
                    ok = False
                    break
            if ok:
                matched.append(feat.index)
        return np.asarray(matched, dtype=np.int64)

    def group_by(self, field: str) -> dict[Any, np.ndarray]:
        """Partition feature indices by a ``FeatureMeta`` attribute (skipping None values)."""
        groups: dict[Any, list[int]] = {}
        for feat in self.features:
            value = getattr(feat, field)
            if value is None:
                continue
            key = str(value) if isinstance(value, FeatureDomain) else value
            groups.setdefault(key, []).append(feat.index)
        return {key: np.asarray(idxs, dtype=np.int64) for key, idxs in groups.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            'kind': self.kind,
            'quasigraph_version': self.quasigraph_version,
            'config_hash': self.config_hash,
            'features': [feat.to_dict() for feat in self.features],
        }

    def to_json(self) -> str:
        """Serialize the schema to a deterministic JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, payload: str) -> FeatureSchema:
        """Reconstruct a ``FeatureSchema`` from JSON produced by ``to_json``."""
        data = json.loads(payload)
        return cls(
            features=tuple(FeatureMeta.from_dict(item) for item in data['features']),
            kind=str(data['kind']),
            quasigraph_version=str(data.get('quasigraph_version', '')),
            config_hash=str(data.get('config_hash', '')),
        )


def build_feature_schema(
    kind: str,
    chemical_features: Sequence[str],
    geometric_features: Sequence[str],
    *,
    atom_features: Sequence[str] = (),
    elements: Sequence[str] = (),
    shells: int = 2,
    statistics: Sequence[str] = ('mean', 'min', 'max', 'std'),
    n_atoms: int = 0,
    config: Mapping[str, Any] | None = None,
) -> FeatureSchema:
    """Analytically build the ``FeatureSchema`` for ``kind`` ('structure', 'site', or 'atoms')."""
    entries: list[FeatureMeta] = []

    def add(name: str, domain: FeatureDomain, family: str, descriptor: str,
            atom_index: int | None = None, element: str | None = None,
            shell: int | None = None, aggregation: str | None = None) -> None:
        entries.append(FeatureMeta(
            index=len(entries),
            name=name,
            domain=domain,
            family=family,
            descriptor=descriptor,
            kind=kind,
            atom_index=atom_index,
            element=element,
            shell=shell,
            aggregation=aggregation,
        ))

    chem_list = list(chemical_features)
    geom_list = list(geometric_features)
    atom_list = list(atom_features)

    if kind == 'structure':
        add('n_atoms', FeatureDomain.TOPOLOGICAL, 'size', 'n_atoms', aggregation='count')
        for el in elements:
            add(f'frac_{el}', FeatureDomain.COMPOSITIONAL, 'composition', 'frac', element=el, aggregation='fraction')
        for feat in chem_list:
            domain, family = _feature_domain_and_family(feat, is_geometric=False)
            for stat in statistics:
                add(f'{feat}_{stat}', domain, family, feat, aggregation=stat)
        for feat in geom_list:
            domain, family = _feature_domain_and_family(feat, is_geometric=True)
            for stat in statistics:
                add(f'{feat}_{stat}', domain, family, feat, aggregation=stat)
        for feat in atom_list:
            for stat in statistics:
                add(f'{feat}_{stat}', FeatureDomain.ELECTRONIC, 'atomic_array', feat, aggregation=stat)
    elif kind == 'site':
        for feat in chem_list:
            domain, family = _feature_domain_and_family(feat, is_geometric=False)
            add(f'site_{feat}', domain, family, feat, shell=0)
        for feat in geom_list:
            domain, family = _feature_domain_and_family(feat, is_geometric=True)
            add(f'site_{feat}', domain, family, feat, shell=0)
        for feat in atom_list:
            add(f'site_{feat}', FeatureDomain.ELECTRONIC, 'atomic_array', feat, shell=0)
        for k in range(1, shells + 1):
            prefix = f'shell{k}_'
            add(prefix + 'n', FeatureDomain.TOPOLOGICAL, 'shell_size', 'n', shell=k, aggregation='count')
            for el in elements:
                add(prefix + f'n_{el}', FeatureDomain.COMPOSITIONAL, 'composition', 'n',
                    element=el, shell=k, aggregation='count')
            for stat in ('mean', 'min', 'max'):
                add(prefix + f'dist_{stat}', FeatureDomain.GEOMETRIC, 'bond_geometry', 'dist',
                    shell=k, aggregation=stat)
            for feat in chem_list:
                domain, family = _feature_domain_and_family(feat, is_geometric=False)
                add(prefix + f'{feat}_mean', domain, family, feat, shell=k, aggregation='mean')
            for feat in geom_list:
                domain, family = _feature_domain_and_family(feat, is_geometric=True)
                for stat in ('mean', 'min', 'max'):
                    add(prefix + f'{feat}_{stat}', domain, family, feat, shell=k, aggregation=stat)
            for feat in atom_list:
                for stat in ('mean', 'min', 'max'):
                    add(prefix + f'{feat}_{stat}', FeatureDomain.ELECTRONIC, 'atomic_array', feat,
                        shell=k, aggregation=stat)
    elif kind == 'atoms':
        for atom_idx in range(n_atoms):
            for feat in chem_list:
                domain, family = _feature_domain_and_family(feat, is_geometric=False)
                add(f'atom{atom_idx}_{feat}', domain, family, feat, atom_index=atom_idx)
            for feat in geom_list:
                domain, family = _feature_domain_and_family(feat, is_geometric=True)
                add(f'atom{atom_idx}_{feat}', domain, family, feat, atom_index=atom_idx)
            for feat in atom_list:
                add(f'atom{atom_idx}_{feat}', FeatureDomain.ELECTRONIC, 'atomic_array', feat, atom_index=atom_idx)
    else:
        raise ValueError(f"kind must be one of ('structure', 'site', 'atoms'), not {kind!r}")

    return FeatureSchema(
        features=tuple(entries),
        kind=kind,
        quasigraph_version=__version__,
        config_hash=compute_config_hash(config),
    )
