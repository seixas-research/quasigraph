# -*- coding: utf-8 -*-
# file: explain/__init__.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
Physically-aware explainability and Shapley analysis for Quasigraph ML models
(optional extra: ``pip install quasigraph[explain]``).
"""

from .collinearity import CollinearityReport, audit_collinearity, build_partition_tree, feature_groups
from .diagnostics import clustered_permutation_importance, compute_pdp_ice
from .explainer import QuasiGraphExplainer
from .io import export_3d_attributions, export_chemiscope
from .projection import project_to_atoms
from .results import ExplanationResult

__all__ = [
    'QuasiGraphExplainer',
    'ExplanationResult',
    'CollinearityReport',
    'audit_collinearity',
    'build_partition_tree',
    'feature_groups',
    'clustered_permutation_importance',
    'compute_pdp_ice',
    'project_to_atoms',
    'export_3d_attributions',
    'export_chemiscope',
]
