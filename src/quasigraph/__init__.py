# -*- coding: utf-8 -*-
# file: __init__.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

from .quasigraph import (
    ALL_GEOMETRIC_FEATURES, ANGULAR_GEOMETRIC_FEATURES, DEFAULT_CHEMICAL_FEATURES,
    DEFAULT_GEOMETRIC_FEATURES, GEOMETRIC_FEATURES, SMOOTH_GEOMETRIC_FEATURES,
    STRUCTURE_STATISTICS, QuasiGraph, to_atoms,
)
from .batch import featurize
from .ptable import VEC, CONFIG
from .elements import (
    AVAILABLE_FEATURES, MissingFeatureWarning, get_element, get_feature,
    register_chemical_feature,
)
from .geometry import CoincidentAtomsWarning
from .gradients import DIFFERENTIABLE_FEATURES
from .schema import FeatureDomain, FeatureMeta, FeatureSchema
from . import geometry, gradients, neighbors

from .version import __version__

__all__ = [
    'QuasiGraph', 'QuasiGraphFeaturizer', 'QuasiGraphExplainer', 'featurize', 'to_atoms',
    'GEOMETRIC_FEATURES', 'SMOOTH_GEOMETRIC_FEATURES', 'ANGULAR_GEOMETRIC_FEATURES', 'ALL_GEOMETRIC_FEATURES',
    'DIFFERENTIABLE_FEATURES', 'DEFAULT_CHEMICAL_FEATURES', 'DEFAULT_GEOMETRIC_FEATURES', 'STRUCTURE_STATISTICS',
    'AVAILABLE_FEATURES', 'MissingFeatureWarning', 'CoincidentAtomsWarning',
    'get_element', 'get_feature', 'register_chemical_feature',
    'FeatureDomain', 'FeatureMeta', 'FeatureSchema',
    'VEC', 'CONFIG', 'geometry', 'gradients', 'neighbors', '__version__',
]


def __getattr__(name):
    # Optional extras are imported lazily so core quasigraph stays lightweight
    if name == 'QuasiGraphFeaturizer':
        from .estimators import QuasiGraphFeaturizer
        return QuasiGraphFeaturizer
    if name == 'QuasiGraphExplainer':
        from .explain import QuasiGraphExplainer
        return QuasiGraphExplainer
    raise AttributeError(f"module 'quasigraph' has no attribute {name!r}")
