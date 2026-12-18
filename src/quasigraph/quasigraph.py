#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# file: quasigraph.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>


from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from ase import Atoms

from . import elements, geometry, gradients, neighbors
from .schema import FeatureSchema, build_feature_schema


GEOMETRIC_FEATURES = ['CN', 'GCN', 'CN_smooth', 'bond_mean', 'bond_min', 'bond_max', 'bond_std', 'bond_strain']
SMOOTH_GEOMETRIC_FEATURES = [
    'CN_smooth', 'GCN_smooth', 'bond_mean_smooth', 'bond_strain_smooth', 'q4_smooth', 'q6_smooth',
]
ANGULAR_GEOMETRIC_FEATURES = ['angle_mean', 'angle_std', 'q4', 'q6']
ALL_GEOMETRIC_FEATURES = [
    *GEOMETRIC_FEATURES,
    'GCN_smooth', 'bond_mean_smooth', 'bond_strain_smooth',
    *ANGULAR_GEOMETRIC_FEATURES,
    'q4_smooth', 'q6_smooth',
]
DEFAULT_CHEMICAL_FEATURES = ('VEC', 'atomic_radius', 'en_pauling', 'electron_affinity')
DEFAULT_GEOMETRIC_FEATURES = ('CN', 'GCN')
STRUCTURE_STATISTICS = ('mean', 'min', 'max', 'std')
BOND_WEIGHT_MODES = ('hard', 'fermi', 'econ')


def to_atoms(structure: Any) -> Atoms:
    """
    ``structure`` as an ``ase.Atoms`` object: Atoms objects are returned as
    they are; pymatgen ``Structure`` and ``Molecule`` objects are converted with
    ``pymatgen.io.ase.AseAtomsAdaptor`` (periodic and non-periodic,
    respectively).  Files of DFT codes (VASP, Quantum ESPRESSO, GPAW, SIESTA,
    ...) are read with ``ase.io.read``.
    """
    if isinstance(structure, Atoms):
        return structure
    if type(structure).__module__.startswith('pymatgen'):
        from pymatgen.io.ase import AseAtomsAdaptor
        return AseAtomsAdaptor.get_atoms(structure)
    raise TypeError(f"Expected an ase.Atoms or a pymatgen Structure/Molecule, got {type(structure).__name__}")


class QuasiGraph:
    """
    Chemical and geometric descriptor of an atomic structure.

    The structure itself is the ``atoms`` attribute.  (QuasiGraph used to be a
    subclass of ``ase.Atoms``; ``ase.Atoms`` attributes and methods are still
    forwarded to ``atoms``, with a ``DeprecationWarning``.)
    """

    def __init__(self,
                 atoms: Any,
                 pbc: bool | Sequence[bool] | None = None,
                 tolerance: float = 0.4,
                 temperature: float = 0.1,
                 normalization: bool = True,
                 show_bonded_atoms: bool = False,
                 nmax: int | None = None,
                 chemical_features: Sequence[str] | None = None,
                 geometric_features: Sequence[str] | None = None,
                 backend: str = 'dense',
                 cn_max: float | None = None,
                 pad_value: float = 0.0,
                 pair_cutoffs: Mapping[tuple[str, str], float] | None = None,
                 bond_weights: Literal['hard', 'fermi', 'econ'] = 'hard',
                 atom_features: Sequence[str] | None = None) -> None:
        """
        Initialize the QuasiGraph object.

        Parameters:
        -----------
        atoms : ase.Atoms or pymatgen Structure/Molecule
            The atomic structure (see ``to_atoms``).
        pbc : bool or list of bool, optional
            Periodic boundary conditions along the three axes.  Default (None)
            takes them from ``atoms.pbc``; pass e.g. ``False`` to treat a
            periodic cell as an isolated cluster.  For a periodic axis, as many
            lattice translations are included as needed to find every bond.
        tolerance : float, optional
            Tolerance value for determining bonded atoms (default is 0.4).
        temperature : float, optional
            Width (in angstrom) of the sigmoid used by the ``CN_smooth`` feature,
            centred on the bond threshold (1 + tolerance) * (r_i + r_j).  0 gives
            a step function and reproduces the standard CN (default is 0.1).
        normalization : bool, optional
            Whether to divide the GCN by a reference coordination number:
            ``cn_max`` if given, otherwise the largest CN in the structure
            (default is True).
        show_bonded_atoms : bool, optional
            Whether to add a ``bonded_atoms`` column to ``get_dataframe`` (default is False).
        nmax : int or None, optional
            Number of rows to which ``get_dataframe`` (and ``get_vector``) is
            zero-padded, so that structures of different sizes give vectors of
            equal length (default is None: no padding).
        chemical_features : list of str, optional
            List of chemical features to consider (default is
            ``DEFAULT_CHEMICAL_FEATURES``: 'VEC', 'atomic_radius', 'en_pauling',
            'electron_affinity'; see ``AVAILABLE_FEATURES``).
        geometric_features : list of str, optional
            List of per-atom geometric features to consider (default is
            ``DEFAULT_GEOMETRIC_FEATURES``: 'CN', 'GCN').
            Available: 'CN', 'GCN', 'CN_smooth', 'bond_mean', 'bond_min', 'bond_max',
            'bond_std', 'bond_strain' (see ``GEOMETRIC_FEATURES``).
        backend : {'dense', 'vesin'}, optional
            How bonded pairs are found.  'dense' (default) builds the full
            distance matrix (a tensor over periodic images for a periodic
            structure), whose memory grows as n_atoms**2.  'vesin' uses the
            sparse neighbour list of the vesin library, linear in n_atoms, and
            does not build ``distances``, ``distances_tensor``, ``bonds`` or
            ``bond_threshold``.  Both give the same descriptor, except for the
            ``CN_smooth``, whose sigmoid sum 'vesin' stops 20 * ``temperature``
            beyond the bond threshold (differences ~1e-8).
        cn_max : float or None, optional
            Reference coordination number by which the GCN is divided, e.g. 12
            for fcc metals as in Calle-Vallejo et al.  A fixed value keeps the
            GCN comparable between structures; the default (None) uses the
            largest CN of each structure.

        Attributes:
        -----------
        atoms : object
            The atomic structure object.
        pbc : (3,) array of bool
            Periodic boundary conditions.
        tolerance : float
            Tolerance value for determining bonded atoms.
        normalization : bool
            Whether the GCN is normalized.
        show_bonded_atoms : bool
            Whether to show bonded atoms.
        nmax : int or None
            Maximum number of neighbors to consider.
        chemical_features : list of str
            List of chemical features to consider.
        offsets : list of int
            Number of lattice translations included along each axis (0 for a
            non-periodic axis; periodic case only).
        distances_list : list
            List of ``[i, j, offset, distance]`` entries considering periodic boundary
            conditions (periodic case only, built on first access).
        distances_tensor : tensor
            Tensor of distances considering periodic boundary conditions (periodic case only).
        distances : array
            Array of distances between atoms (non-periodic case only).
        bonds : array
            Boolean bond matrix (non-periodic) or bond tensor over offsets (periodic).
        pairs : dict of arrays
            Bonds as a pair list (``backend='vesin'`` only): ``i``, ``j``,
            ``shifts`` (lattice translation of atom j) and ``distances``, with
            every bond listed in both directions.
        cn : array
            Coordination numbers of atoms.
        bonded_atoms : list
            List of bonded atoms.
        gcn : array
            Generalized coordination numbers of atoms.
        """
        if backend not in ('dense', 'vesin'):
            raise ValueError(f"backend must be 'dense' or 'vesin', not {backend!r}")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if tolerance < -1:
            raise ValueError("tolerance must be at least -1")
        if bond_weights not in BOND_WEIGHT_MODES:
            raise ValueError(f"bond_weights must be one of {BOND_WEIGHT_MODES}, not {bond_weights!r}")
        self.backend = backend
        atoms = to_atoms(atoms)
        self.atoms = atoms
        self.pbc = np.broadcast_to(np.asarray(atoms.pbc if pbc is None else pbc, dtype=bool), 3).copy()
        self.tolerance: float = tolerance
        self.temperature: float = temperature
        self.normalization: bool = normalization
        self.show_bonded_atoms: bool = show_bonded_atoms
        self.nmax = nmax
        self.cn_max = cn_max
        self.pad_value: float = pad_value
        self.pair_cutoffs: dict[tuple[str, str], float] | None = (
            geometry._normalize_pair_cutoffs(pair_cutoffs) if pair_cutoffs is not None else None
        )
        self.bond_weights: Literal['hard', 'fermi', 'econ'] = bond_weights
        self.chemical_features = list(DEFAULT_CHEMICAL_FEATURES if chemical_features is None else chemical_features)
        self.geometric_features = list(DEFAULT_GEOMETRIC_FEATURES if geometric_features is None else geometric_features)
        self.atom_features: list[str] = list(atom_features) if atom_features is not None else []
        self._geometric_table: dict[str, Any] = {}
        self._offsets: list[int] | None = None
        self._pair_list: neighbors._PairList | None = None
        self._smooth_pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None

        positions = self.atoms.get_positions()
        symbols = self.chemical_symbols
        radii = self.covalent_radii
        cutoff = self._bond_cutoff(radii)

        if any(self.pbc):
            lengths = self.atoms.cell.lengths()
            if (lengths[self.pbc] == 0).any() or abs(np.linalg.det(self.atoms.cell.complete())) < 1e-12:
                raise ValueError(f"pbc={self.pbc.tolist()} needs a non-degenerate cell vector along every "
                                 f"periodic axis (cell lengths {lengths.tolist()}); set the cell or pass pbc=False.")

        if self.backend == 'vesin':
            needs_smooth = any(f in SMOOTH_GEOMETRIC_FEATURES for f in self.geometric_features)
            needs_vectors = (
                any(f in ANGULAR_GEOMETRIC_FEATURES for f in self.geometric_features)
                or 'q4_smooth' in self.geometric_features
                or 'q6_smooth' in self.geometric_features
            )
            search_cutoff = cutoff + 20 * self.temperature if needs_smooth else cutoff
            if needs_vectors:
                i, j, shifts, distances, vectors = neighbors.neighbor_pairs(
                    positions, self.atoms.cell.complete(), self.pbc, search_cutoff, return_vectors=True)
            else:
                i, j, shifts, distances = neighbors.neighbor_pairs(
                    positions, self.atoms.cell.complete(), self.pbc, search_cutoff)
                vectors = None
            if needs_smooth:
                self._smooth_pairs = (i, j, distances, vectors)
            threshold_pairs = neighbors.pair_bond_threshold(
                radii, self.tolerance, i, j, symbols=symbols, pair_cutoffs=self.pair_cutoffs)
            bonded = distances <= threshold_pairs
            self.pairs = {'i': i[bonded], 'j': j[bonded], 'shifts': shifts[bonded], 'distances': distances[bonded]}
            self._pair_list = neighbors._PairList(
                len(self.atoms),
                self.pairs['i'],
                self.pairs['j'],
                self.pairs['shifts'],
                self.pairs['distances'],
                vectors[bonded] if vectors is not None else None,
            )
            self.cn = neighbors.coordination_numbers(self.pairs['i'], len(self.atoms))
            self.bonded_atoms = neighbors.neighbor_lists(self.pairs['i'], self.pairs['j'], len(self.atoms))
        else:
            self.bond_threshold = geometry.bond_threshold(
                radii, self.tolerance, symbols=symbols, pair_cutoffs=self.pair_cutoffs)
            threshold = self.bond_threshold
            if any(self.pbc):
                offsets_list = self.get_offsets()
                self.distances_tensor = geometry.distance_tensor(positions, self.atoms.cell, offsets_list)
                self.bonds = geometry.bonds_from_distance_tensor(self.distances_tensor, threshold, offsets_list)
            else:
                self.distances = geometry.distance_matrix(positions)
                self.bonds = geometry.bonds_from_distance_matrix(self.distances, threshold)
            self.cn = geometry.coordination_numbers(self.bonds)
            self.bonded_atoms = geometry.neighbor_lists(self.adjacency)
        self.gcn = self.get_gcn()

    def _bond_cutoff(self, radii):
        """Longest possible bond length, including any ``pair_cutoffs`` overrides."""
        base = (1 + self.tolerance) * 2 * float(np.max(radii)) if len(radii) else 0.0
        if self.pair_cutoffs:
            return max(base, max(self.pair_cutoffs.values(), default=0.0))
        return base

    @property
    def adjacency(self) -> np.ndarray:
        """Boolean (n_atoms, n_atoms) matrix telling whether atoms i and j share at least one bond."""
        if self.backend == 'vesin':
            return neighbors.adjacency(self.pairs['i'], self.pairs['j'], len(self.atoms))
        return geometry.adjacency(self.bonds)

    @property
    def chemical_symbols(self) -> list[str]:
        """Chemical symbols of the wrapped Atoms object."""
        return self.atoms.get_chemical_symbols()

    @property
    def covalent_radii(self) -> np.ndarray:
        """Covalent radius (angstrom) of every atom."""
        return elements.covalent_radii(self.chemical_symbols)

    @property
    def offsets(self) -> list[int]:
        """Number of lattice translations included along each axis (periodic case only; lazy for vesin)."""
        if not any(self.pbc):
            raise AttributeError("'offsets' is only available for periodic structures")
        if self._offsets is None:
            positions = self.atoms.get_positions()
            cutoff = self._bond_cutoff(self.covalent_radii)
            self._offsets = geometry.periodic_image_range(self.atoms.cell.complete(), positions, self.pbc, cutoff)
        return self._offsets

    def get_offsets(self) -> list[list[int]]:
        return geometry.periodic_offsets(self.offsets)

    def _bonded_pairs(self, *, with_vectors: bool = False) -> neighbors._PairList:
        """Canonical sparse bonded pair list for either backend (built lazily for dense)."""
        if self._pair_list is None:
            offsets_list = self.get_offsets() if any(self.pbc) else None
            positions = self.atoms.get_positions() if with_vectors else None
            cell = np.asarray(self.atoms.cell, dtype=float) if (with_vectors and any(self.pbc)) else None
            self._pair_list = neighbors.pairs_from_dense(
                self.bonds, self._bond_distances, offsets_list, positions=positions, cell=cell)
        elif with_vectors and self._pair_list.vectors is None:
            pos = self.atoms.get_positions()
            cell_arr = np.asarray(self.atoms.cell, dtype=float) if any(self.pbc) else np.zeros((3, 3), dtype=float)
            pl = self._pair_list
            vecs = (pos[pl.j] + pl.shifts @ cell_arr - pos[pl.i]) if len(pl.i) else np.empty((0, 3), dtype=float)
            self._pair_list = neighbors._PairList(pl.n_atoms, pl.i, pl.j, pl.shifts, pl.distances, vecs)
        return self._pair_list

    @property
    def distances_list(self) -> list[list[Any]]:
        """
        Flat list of ``[i, j, offset, distance]`` for every atom pair and periodic
        offset, in the same order as ``distances_tensor``.  Only available for
        periodic structures; built lazily because it is large and rarely needed.
        """
        try:
            tensor = self.distances_tensor
        except AttributeError:
            raise AttributeError("'distances_list' is only available for periodic structures with backend='dense'")
        if not hasattr(self, '_distances_list'):
            offsets_list = self.get_offsets()
            n_atoms = len(self.atoms)
            self._distances_list = [[i, j, offsets_list[n], tensor[n, i, j]]
                                    for n in range(len(offsets_list))
                                    for i in range(n_atoms)
                                    for j in range(n_atoms)]
        return self._distances_list

    def get_gcn(self) -> list[float]:
        if self.backend == 'vesin':
            return list(neighbors.generalized_coordination_numbers(self.pairs['i'], self.pairs['j'], self.cn,
                                                                   self.normalization, self.cn_max))
        multiplicity = geometry.bond_multiplicity(self.bonds)
        gcn = geometry.generalized_coordination_numbers(multiplicity, self.cn, self.normalization, self.cn_max)
        return list(gcn)

    @property
    def pair_distances(self) -> np.ndarray:
        """
        (n_atoms, n_atoms) distance matrix.  For periodic structures this is the
        minimum-image distance (smallest distance over all lattice offsets).
        Built on request with ``backend='vesin'``.
        """
        if self.backend == 'vesin':
            positions = self.atoms.get_positions()
            if any(self.pbc):
                return geometry.distance_tensor(positions, self.atoms.cell, self.get_offsets()).min(axis=0)
            return geometry.distance_matrix(positions)
        if any(self.pbc):
            return self.distances_tensor.min(axis=0)
        return self.distances

    @property
    def _bond_distances(self):
        """Distances with the same shape as ``self.bonds``."""
        return self.distances_tensor if any(self.pbc) else self.distances

    def get_geometric_features(self) -> dict[str, np.ndarray]:
        """
        Per-atom geometric features as a dict of name -> (n_atoms,) array, for
        every name in ``GEOMETRIC_FEATURES`` (computed lazily and cached).
        """
        self._ensure_geometric_features(GEOMETRIC_FEATURES)
        return {name: self._geometric_table[name] for name in GEOMETRIC_FEATURES}

    def _ensure_geometric_features(self, features: Sequence[str]) -> dict[str, Any]:
        """Compute and cache only the requested geometric features."""
        missing = [name for name in features if name not in self._geometric_table]
        if not missing:
            return self._geometric_table

        if 'CN' in missing:
            self._geometric_table['CN'] = self.cn
        if 'GCN' in missing:
            self._geometric_table['GCN'] = self.gcn

        if any(name in SMOOTH_GEOMETRIC_FEATURES for name in missing):
            self._geometric_table.update(self._compute_smooth_features())

        bond_stat_names = {'bond_mean', 'bond_min', 'bond_max', 'bond_std'}
        if any(name in bond_stat_names for name in missing):
            if self.backend == 'vesin':
                stats = neighbors.bond_length_statistics(self.pairs['i'], self.pairs['distances'], len(self.atoms))
            else:
                stats = geometry.bond_length_statistics(self._bond_distances, self.bonds)
            self._geometric_table.update(stats)

        if 'bond_strain' in missing:
            radii = self.covalent_radii
            if self.backend == 'vesin':
                self._geometric_table['bond_strain'] = neighbors.bond_strain(
                    self.pairs['i'], self.pairs['j'], self.pairs['distances'], radii, len(self.atoms))
            else:
                self._geometric_table['bond_strain'] = geometry.bond_strain(
                    self._bond_distances, self.bonds, radii)

        if any(name in ANGULAR_GEOMETRIC_FEATURES for name in missing):
            pair_list = self._bonded_pairs(with_vectors=True)
            assert pair_list.vectors is not None
            if 'angle_mean' in missing or 'angle_std' in missing:
                self._geometric_table.update(
                    neighbors.bond_angle_statistics(pair_list.i, pair_list.vectors, len(self.atoms)))
            requested_l = [lv for lv in (4, 6) if f'q{lv}' in missing]
            if requested_l:
                self._geometric_table.update(
                    neighbors.steinhardt_q(pair_list.i, pair_list.vectors, len(self.atoms), l_values=requested_l))
        return self._geometric_table

    def _smooth_pair_data(
        self, *, with_vectors: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Pairs within ``cutoff + 20 * temperature`` as ``(i, j, distances, vectors)``."""
        radii = self.covalent_radii
        cutoff = self._bond_cutoff(radii) + 20 * self.temperature
        if self.backend == 'vesin':
            if self._smooth_pairs is None or (with_vectors and self._smooth_pairs[3] is None):
                if with_vectors:
                    si, sj, _, sd, sv = neighbors.neighbor_pairs(
                        self.atoms.get_positions(), self.atoms.cell.complete(), self.pbc, cutoff, return_vectors=True)
                else:
                    si, sj, _, sd = neighbors.neighbor_pairs(
                        self.atoms.get_positions(), self.atoms.cell.complete(), self.pbc, cutoff)
                    sv = None
                self._smooth_pairs = (si, sj, sd, sv)
            return self._smooth_pairs
        distances, offsets_list = self._dense_smooth_distances(cutoff)
        positions = self.atoms.get_positions()
        if distances.ndim == 2:
            mask = (distances <= cutoff) & ~np.eye(len(self.atoms), dtype=bool)
            si, sj = np.nonzero(mask)
            si_i, sj_i = si.astype(np.int64), sj.astype(np.int64)
            sv = (positions[sj_i] - positions[si_i]) if with_vectors else None
            return si_i, sj_i, distances[si_i, sj_i], sv
        self_mask = np.zeros(distances.shape, dtype=bool)
        k0 = geometry._home_offset_index(offsets_list)
        if k0 is not None:
            idx = np.arange(len(self.atoms))
            self_mask[k0, idx, idx] = True
        mask = (~self_mask) & (distances <= cutoff)
        sk, si, sj = np.nonzero(mask)
        si_i, sj_i = si.astype(np.int64), sj.astype(np.int64)
        sv = None
        if with_vectors:
            offsets_arr = np.asarray(offsets_list, dtype=np.int64).reshape(-1, 3)
            shifts = offsets_arr[sk]
            cell_arr = np.asarray(self.atoms.cell, dtype=float)
            sv = (positions[sj_i] + shifts @ cell_arr - positions[si_i]) if len(si_i) else np.empty((0, 3), dtype=float)
        return si_i, sj_i, distances[sk, si_i, sj_i], sv

    def _dense_smooth_distances(self, cutoff: float) -> tuple[np.ndarray, list[list[int]] | None]:
        """Dense distance matrix or periodic distance tensor covering ``cutoff``."""
        if not any(self.pbc):
            return self.distances, None
        positions = self.atoms.get_positions()
        offsets_list = geometry.periodic_offsets(
            geometry.periodic_image_range(self.atoms.cell.complete(), positions, self.pbc, cutoff))
        if offsets_list == self.get_offsets():
            return self.distances_tensor, offsets_list
        return geometry.distance_tensor(positions, self.atoms.cell, offsets_list), offsets_list

    def _compute_smooth_features(self) -> dict[str, np.ndarray]:
        """Compute smooth CN, GCN, bond stats, and smooth Steinhardt q4/q6."""
        n_atoms, radii = len(self.atoms), self.covalent_radii
        cutoff = self._bond_cutoff(radii) + 20 * self.temperature
        taper_cutoff = cutoff if self.bond_weights == 'fermi' else None
        needs_smooth_q = ('q4_smooth' in self.geometric_features or 'q6_smooth' in self.geometric_features)

        if self.bond_weights in ('econ', 'fermi') or self.backend == 'vesin' or needs_smooth_q:
            si, sj, sd, sv = self._smooth_pair_data(with_vectors=needs_smooth_q)
            if self.bond_weights == 'econ':
                weights = neighbors.econ_pair_weights(si, sd, n_atoms)
            else:
                threshold = neighbors.pair_bond_threshold(
                    radii, self.tolerance, si, sj, symbols=self.chemical_symbols, pair_cutoffs=self.pair_cutoffs)
                weights = neighbors.smooth_pair_weights(sd, threshold, self.temperature, taper_cutoff=taper_cutoff)
            cn_smooth = neighbors.weighted_coordination_numbers(si, weights, n_atoms)
            out: dict[str, np.ndarray] = {
                'CN_smooth': cn_smooth,
                'GCN_smooth': neighbors.weighted_gcn(
                    si, sj, weights, cn_smooth, self.normalization, self.cn_max),
                'bond_mean_smooth': neighbors.weighted_bond_mean(si, sd, weights, n_atoms),
                'bond_strain_smooth': neighbors.weighted_bond_strain(si, sj, sd, weights, radii, n_atoms),
            }
            if needs_smooth_q:
                assert sv is not None
                qs = neighbors.steinhardt_q(si, sv, n_atoms, l_values=(4, 6), weights=weights)
                out['q4_smooth'] = qs['q4']
                out['q6_smooth'] = qs['q6']
            return out
        distances, offsets_list = self._dense_smooth_distances(cutoff)
        weights = geometry.smooth_weights(
            distances, self.bond_threshold, self.temperature, offsets_list, taper_cutoff=taper_cutoff)
        cn_smooth = weights.sum(axis=geometry._neighbor_axes(weights))
        return {
            'CN_smooth': cn_smooth,
            'GCN_smooth': geometry.smooth_gcn(weights, cn_smooth, self.normalization, self.cn_max),
            'bond_mean_smooth': geometry.smooth_bond_mean(distances, weights),
            'bond_strain_smooth': geometry.smooth_bond_strain(distances, weights, radii),
        }

    def get_geometric_gradients(
        self,
        features: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Analytical spatial gradients ``d(feature_a) / d(R_k)`` of shape
        ``(n_atoms, n_atoms, 3)`` for smooth differentiable geometric features
        (``gradients.DIFFERENTIABLE_FEATURES``).  Requires ``temperature > 0``
        and ``bond_weights`` in ``('hard', 'fermi')``.
        """
        if self.bond_weights == 'econ':
            raise NotImplementedError("Analytical gradients currently support bond_weights='hard' or 'fermi'")
        requested = list(gradients.DIFFERENTIABLE_FEATURES if features is None else features)
        radii = self.covalent_radii
        cutoff = self._bond_cutoff(radii) + 20 * self.temperature
        taper_cutoff = cutoff if self.bond_weights == 'fermi' else None
        si, sj, sd, sv = self._smooth_pair_data(with_vectors=True)
        assert sv is not None
        threshold = neighbors.pair_bond_threshold(
            radii, self.tolerance, si, sj, symbols=self.chemical_symbols, pair_cutoffs=self.pair_cutoffs)
        return gradients.compute_smooth_gradients(
            si, sj, sd, sv, threshold, radii, self.temperature, len(self.atoms),
            features=requested, normalization=self.normalization, cn_max=self.cn_max, taper_cutoff=taper_cutoff,
        )

    @staticmethod
    def validate_geometric_features(features: Sequence[str]) -> None:
        for feature in features:
            if feature not in ALL_GEOMETRIC_FEATURES:
                raise ValueError(f"Geometric feature '{feature}' is not recognized. "
                                 f"Available features: {ALL_GEOMETRIC_FEATURES}")

    def _atom_table(self):
        """One row per atom: the selected chemical features followed by the selected geometric features."""
        elements.validate_features(self.chemical_features)
        self.validate_geometric_features(self.geometric_features)

        # Chemical data: one row per atom, one column per feature (cached per element symbol)
        atoms_data = [{feature: elements.get_feature(symbol, feature) for feature in self.chemical_features}
                      for symbol in self.chemical_symbols]
        df = pd.DataFrame(atoms_data)

        # Geometric data (computed only for the selected features)
        geometric = self._ensure_geometric_features(self.geometric_features)
        for feature in self.geometric_features:
            df[feature] = geometric[feature]

        # Optional per-atom electronic/magnetic channels from atoms.arrays
        for feature in self.atom_features:
            if feature not in self.atoms.arrays:
                raise KeyError(
                    f"Atom feature {feature!r} not found in atoms.arrays "
                    f"(available: {sorted(self.atoms.arrays)})"
                )
            arr = np.asarray(self.atoms.arrays[feature], dtype=float)
            if arr.shape != (len(self.atoms),):
                raise ValueError(
                    f"Atom feature {feature!r} must be 1D with shape ({len(self.atoms)},), got {arr.shape}"
                )
            df[feature] = arr
        return df

    def _resolve_site(self, site):
        """Turn ``site`` (atom index or a chemical symbol occurring exactly once) into an atom index."""
        symbols = self.chemical_symbols
        if isinstance(site, str):
            matches = [i for i, symbol in enumerate(symbols) if symbol == site]
            if len(matches) != 1:
                raise ValueError(f"Site symbol '{site}' occurs {len(matches)} times; pass an atom index instead.")
            return matches[0]
        return range(len(symbols))[site]

    def get_site_environment(self, site: int | str, shells: int = 2,
                             elements: Sequence[str] | None = None,
                             nan_policy: Literal['omit', 'propagate'] = 'omit') -> pd.Series:
        """
        Local-environment descriptor of one atom (e.g. an adsorbate) as a
        pandas Series of named features.

        Parameters:
        -----------
        site : int or str
            Atom index (negative indices allowed) or a chemical symbol that
            occurs exactly once in the structure (e.g. ``'H'``).
        shells : int, optional
            Number of neighbour shells to aggregate (default 2).  Shell k holds
            the atoms k bonds away from the site on the bond graph; in a
            periodic structure every image of an atom is a separate node.
        elements : list of str, optional
            Element symbols for the per-element neighbour counts.  Pass the
            same list for every structure of a dataset to get vectors of equal
            length; default is the sorted set of symbols in this structure.
        nan_policy : {'omit', 'propagate'}, optional
            How missing chemical values (NaN) are aggregated over a shell:
            'omit' (default) ignores NaNs; 'propagate' returns NaN if any atom
            in the shell has a NaN value.

        Returns:
        --------
            pandas.Series with, for the site, ``site_<feature>`` for every
            selected chemical and geometric feature, and for every shell k:
            ``shell<k>_n`` (atom count), ``shell<k>_n_<El>`` (count per element),
            ``shell<k>_dist_mean/min/max`` (distance from the site),
            ``shell<k>_<feature>_mean`` for chemical features and
            ``shell<k>_<feature>_mean/min/max`` for geometric features.
            Statistics of an empty shell are 0.
        """
        if nan_policy not in ('omit', 'propagate'):
            raise ValueError(f"nan_policy must be 'omit' or 'propagate', not {nan_policy!r}")
        index = self._resolve_site(site)
        table = self._atom_table()
        symbols = np.asarray(self.chemical_symbols)
        if elements is None:
            elements = sorted(set(symbols.tolist()))
        positions = self.atoms.get_positions()
        cell = np.asarray(self.atoms.cell) if any(self.pbc) else np.zeros((3, 3))

        features = {f'site_{name}': value for name, value in table.iloc[index].items()}
        pair_list = self._bonded_pairs()
        image_shells = geometry.pair_neighbor_shells(
            pair_list.i, pair_list.j, pair_list.shifts, len(self.atoms), index, shells)
        for k, (shell, images) in enumerate(image_shells, start=1):
            prefix = f'shell{k}_'
            has_atoms = len(shell) > 0
            features[prefix + 'n'] = len(shell)
            for element in elements:
                features[prefix + f'n_{element}'] = int(np.count_nonzero(symbols[shell] == element))
            d = np.linalg.norm(positions[shell] + images @ cell - positions[index], axis=1)
            features[prefix + 'dist_mean'] = d.mean() if has_atoms else 0.0
            features[prefix + 'dist_min'] = d.min() if has_atoms else 0.0
            features[prefix + 'dist_max'] = d.max() if has_atoms else 0.0
            subset = table.iloc[shell]
            for name in self.chemical_features:
                column = pd.to_numeric(subset[name], errors='coerce').to_numpy(dtype=float)
                if not has_atoms:
                    features[prefix + f'{name}_mean'] = 0.0
                elif nan_policy == 'propagate':
                    features[prefix + f'{name}_mean'] = float(np.mean(column))
                else:
                    valid = column[~np.isnan(column)]
                    features[prefix + f'{name}_mean'] = float(np.mean(valid)) if len(valid) else np.nan
            for name in self.geometric_features:
                column = subset[name].to_numpy(dtype=float)
                features[prefix + f'{name}_mean'] = column.mean() if has_atoms else 0.0
                features[prefix + f'{name}_min'] = column.min() if has_atoms else 0.0
                features[prefix + f'{name}_max'] = column.max() if has_atoms else 0.0
            for name in self.atom_features:
                column = subset[name].to_numpy(dtype=float)
                features[prefix + f'{name}_mean'] = column.mean() if has_atoms else 0.0
                features[prefix + f'{name}_min'] = column.min() if has_atoms else 0.0
                features[prefix + f'{name}_max'] = column.max() if has_atoms else 0.0
        return pd.Series(features)

    def get_site_vector(self, site: int | str, shells: int = 2,
                        elements: Sequence[str] | None = None,
                        nan_policy: Literal['omit', 'propagate'] = 'omit') -> np.ndarray:
        """``get_site_environment`` as a flat float vector."""
        return self.get_site_environment(site, shells=shells, elements=elements,
                                         nan_policy=nan_policy).to_numpy(dtype=float)

    def _resolve_site_weights(
        self,
        site_weights: str | Sequence[float] | Callable[[QuasiGraph], Sequence[float]],
    ) -> np.ndarray:
        """Turn ``site_weights`` into a validated non-negative (n_atoms,) float array."""
        n_atoms = len(self.atoms)
        if isinstance(site_weights, str):
            if site_weights not in ('surface', 'undercoordinated'):
                raise ValueError(
                    f"Unknown site_weights preset {site_weights!r}; available: ('surface', 'undercoordinated')"
                )
            if not n_atoms:
                return np.empty(0, dtype=float)
            cn_ref = float(self.cn_max) if self.cn_max is not None else float(max(int(np.max(self.cn)), 1))
            return np.maximum(0.0, 1.0 - np.asarray(self.cn, dtype=float) / cn_ref) ** 2
        raw = site_weights(self) if callable(site_weights) else site_weights
        weights = np.asarray(raw, dtype=float)
        if weights.shape != (n_atoms,):
            raise ValueError(f"site_weights must have length {n_atoms}, got shape {weights.shape}")
        if np.any(weights < 0) or np.any(np.isnan(weights)):
            raise ValueError("site_weights must be finite and non-negative")
        return weights

    def get_structure_features(
        self,
        elements: Sequence[str] | None = None,
        statistics: Sequence[str] = STRUCTURE_STATISTICS,
        nan_policy: Literal['propagate', 'omit'] = 'propagate',
        site_weights: str | Sequence[float] | Callable[[QuasiGraph], Sequence[float]] | None = None,
    ) -> pd.Series:
        """
        Descriptor of the whole structure as a pandas Series of named features
        that depends neither on the order nor on the number of atoms.

        Parameters:
        -----------
        elements : list of str, optional
            Element symbols for the composition fractions.  Pass the same list
            for every structure of a dataset to get vectors of equal length;
            default is the sorted set of symbols in this structure.
        statistics : sequence of str, optional
            Statistics of every per-atom feature over the atoms, among 'mean',
            'min', 'max' and 'std' (population standard deviation; default all).
        nan_policy : {'propagate', 'omit'}, optional
            How missing chemical values (NaN) are handled: 'propagate' (default)
            returns NaN if any atom is NaN; 'omit' ignores NaN entries.
        site_weights : {'surface', 'undercoordinated'}, array-like, callable, or None, optional
            Optional per-atom weights for pooling (default None: uniform).
            When set, 'mean' and 'std' are weighted over atoms and 'min'/'max'
            are restricted to atoms with positive weight.

        Returns:
        --------
            pandas.Series with ``n_atoms``, ``frac_<El>`` (fraction of atoms of
            each element in ``elements``) and ``<feature>_<statistic>`` for
            every selected chemical and geometric feature.
        """
        if nan_policy not in ('propagate', 'omit'):
            raise ValueError(f"nan_policy must be 'propagate' or 'omit', not {nan_policy!r}")
        functions: dict[str, Callable[[np.ndarray], Any]] = {'mean': np.mean, 'min': np.min, 'max': np.max,
                                                             'std': np.std}
        unknown = [name for name in statistics if name not in functions]
        if unknown:
            raise ValueError(f"Unknown statistics {unknown}; available: {list(functions)}")
        table = self._atom_table()
        symbols = np.asarray(self.chemical_symbols)
        if elements is None:
            elements = sorted(set(symbols.tolist()))
        n_atoms = len(symbols)
        weights = self._resolve_site_weights(site_weights) if site_weights is not None else None

        features: dict[str, float] = {'n_atoms': n_atoms}
        for element in elements:
            features[f'frac_{element}'] = np.count_nonzero(symbols == element) / n_atoms if n_atoms else 0.0
        for name in table.columns:
            column = table[name].to_numpy(dtype=float)
            if weights is None:
                values = column[~np.isnan(column)] if nan_policy == 'omit' else column
                for statistic in statistics:
                    if not n_atoms:
                        features[f'{name}_{statistic}'] = 0.0
                    elif len(values) == 0:
                        features[f'{name}_{statistic}'] = np.nan
                    else:
                        features[f'{name}_{statistic}'] = float(functions[statistic](values))
            else:
                valid = (~np.isnan(column)) if nan_policy == 'omit' else np.ones(n_atoms, dtype=bool)
                w = weights[valid]
                v = column[valid]
                w_sum = float(np.sum(w))
                pos_vals = v[w > 0]
                for statistic in statistics:
                    if not n_atoms:
                        features[f'{name}_{statistic}'] = 0.0
                    elif len(v) == 0:
                        features[f'{name}_{statistic}'] = np.nan
                    elif nan_policy == 'propagate' and np.isnan(pos_vals).any():
                        features[f'{name}_{statistic}'] = np.nan
                    elif w_sum <= 1e-15:
                        features[f'{name}_{statistic}'] = 0.0
                    elif statistic == 'mean':
                        features[f'{name}_mean'] = float(np.sum((w / w_sum) * v))
                    elif statistic == 'std':
                        w_norm = w / w_sum
                        w_mean = float(np.sum(w_norm * v))
                        features[f'{name}_std'] = float(np.sqrt(np.sum(w_norm * (v - w_mean) ** 2)))
                    elif statistic == 'min':
                        features[f'{name}_min'] = float(np.min(pos_vals))
                    else:
                        features[f'{name}_max'] = float(np.max(pos_vals))
        return pd.Series(features)

    def get_structure_vector(
        self,
        elements: Sequence[str] | None = None,
        statistics: Sequence[str] = STRUCTURE_STATISTICS,
        nan_policy: Literal['propagate', 'omit'] = 'propagate',
        site_weights: str | Sequence[float] | Callable[[QuasiGraph], Sequence[float]] | None = None,
    ) -> np.ndarray:
        """``get_structure_features`` as a flat float vector."""
        return self.get_structure_features(
            elements=elements, statistics=statistics, nan_policy=nan_policy, site_weights=site_weights,
        ).to_numpy(dtype=float)

    def _padded_numeric_dataframe(self) -> pd.DataFrame:
        """Per-atom numeric descriptor table, padded to ``nmax`` rows with ``pad_value``."""
        df = self._atom_table()
        if self.nmax is None:
            return df
        if len(self.atoms) > self.nmax:
            raise ValueError("The Atoms object has more atoms than the nmax value. Increase the value of nmax.")
        lines_to_fill = self.nmax - len(self.atoms)
        if lines_to_fill == 0:
            return df
        pad_values = np.full((lines_to_fill, len(df.columns)), self.pad_value, dtype=float)
        df_pad = pd.DataFrame(pad_values, columns=df.columns)
        return pd.concat([df, df_pad], ignore_index=True)

    def get_dataframe(self) -> pd.DataFrame:
        """
        Per-atom descriptor as a pandas DataFrame with one row per atom (in the
        order of ``atoms``) and one column for each selected chemical feature
        followed by each selected geometric feature, plus ``bonded_atoms`` if
        ``show_bonded_atoms`` is set.  With ``nmax``, padded rows (filled with
        ``pad_value``, default 0.0) are appended up to ``nmax`` rows.
        """
        df = self._padded_numeric_dataframe()
        if self.show_bonded_atoms:
            pad_len = len(df) - len(self.atoms)
            df = df.copy()
            df['bonded_atoms'] = list(self.bonded_atoms) + [[] for _ in range(pad_len)]
        return df

    def get_vector(self) -> np.ndarray:
        """
        Numeric per-atom descriptor flattened row by row (``bonded_atoms`` is
        excluded even if ``show_bonded_atoms=True``); see ``get_feature_names``
        for the name of every entry.
        """
        return self._padded_numeric_dataframe().to_numpy(dtype=float).ravel()

    def get_feature_names(self) -> list[str]:
        """Names of the entries of ``get_vector``: ``atom<k>_<feature>``, row by row."""
        df = self._padded_numeric_dataframe()
        return [f'atom{k}_{name}' for k in range(len(df)) for name in df.columns]

    def get_feature_schema(
        self,
        kind: str = 'atoms',
        *,
        elements: Sequence[str] | None = None,
        shells: int = 2,
        statistics: Sequence[str] = STRUCTURE_STATISTICS,
    ) -> FeatureSchema:
        """
        Strongly typed ``FeatureSchema`` describing every entry of the chosen
        representation (``'atoms'``, ``'structure'``, or ``'site'``).
        """
        el_list = sorted(set(self.chemical_symbols)) if elements is None else list(elements)
        n_rows = self.nmax if (kind == 'atoms' and self.nmax is not None) else len(self.atoms)
        config = {
            'tolerance': self.tolerance,
            'temperature': self.temperature,
            'normalization': self.normalization,
            'cn_max': self.cn_max,
            'bond_weights': self.bond_weights,
            'pair_cutoffs': sorted(self.pair_cutoffs.items()) if self.pair_cutoffs else None,
            'chemical_features': self.chemical_features,
            'geometric_features': self.geometric_features,
            'atom_features': self.atom_features,
        }
        return build_feature_schema(
            kind=kind,
            chemical_features=self.chemical_features,
            geometric_features=self.geometric_features,
            atom_features=self.atom_features,
            elements=el_list,
            shells=shells,
            statistics=statistics,
            n_atoms=n_rows,
            config=config,
        )

    def to_graph_dict(self, include_edge_vectors: bool = True) -> dict[str, np.ndarray]:
        """
        Framework-agnostic NumPy graph dictionary ready for PyTorch Geometric
        (``Data(**{k: torch.as_tensor(v) for k, v in qgr.to_graph_dict().items()})``)
        without importing PyTorch.

        Keys: ``x`` ``(N, F)``, ``edge_index`` ``(2, E)``, ``edge_attr``
        ``(E, 2)`` (``[distance, relative_strain]``), ``edge_shift`` ``(E, 3)``,
        ``pos`` ``(N, 3)``, ``z`` ``(N,)``, ``cell`` ``(3, 3)``, and optionally
        ``edge_vec`` ``(E, 3)``.
        """
        pair_list = self._bonded_pairs(with_vectors=include_edge_vectors)
        shifts = pair_list.shifts.reshape(-1, 3)
        order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], pair_list.j, pair_list.i))
        src = pair_list.i[order].astype(np.int64)
        dst = pair_list.j[order].astype(np.int64)
        dist = pair_list.distances[order].astype(np.float64)
        radii = self.covalent_radii
        rel_strain = dist / (radii[src] + radii[dst]) - 1.0 if len(src) else np.empty(0, dtype=np.float64)
        edge_attr = np.column_stack([dist, rel_strain]) if len(src) else np.empty((0, 2), dtype=np.float64)
        result: dict[str, np.ndarray] = {
            'x': self._atom_table().to_numpy(dtype=np.float64),
            'edge_index': np.vstack([src, dst]).astype(np.int64),
            'edge_attr': edge_attr,
            'edge_shift': shifts[order].astype(np.int64),
            'pos': np.asarray(self.atoms.get_positions(), dtype=np.float64),
            'z': np.asarray(self.atoms.get_atomic_numbers(), dtype=np.int64),
            'cell': np.asarray(self.atoms.cell, dtype=np.float64),
        }
        if include_edge_vectors:
            assert pair_list.vectors is not None
            result['edge_vec'] = pair_list.vectors[order].astype(np.float64)
        return result

    def get_bonds(self) -> pd.DataFrame:
        """
        Bonds as a pandas DataFrame with columns ``i``, ``j``, ``shift_a``,
        ``shift_b``, ``shift_c`` (lattice translation of atom j) and
        ``distance``, one row per bond and direction, sorted by ``i``, ``j``
        and translation.  The same for both backends; a ready-made edge list
        for graph models.
        """
        pair_list = self._bonded_pairs()
        shifts = pair_list.shifts.reshape(-1, 3)
        order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], pair_list.j, pair_list.i))
        return pd.DataFrame({
            'i': pair_list.i[order].astype(int),
            'j': pair_list.j[order].astype(int),
            'shift_a': shifts[order, 0].astype(int),
            'shift_b': shifts[order, 1].astype(int),
            'shift_c': shifts[order, 2].astype(int),
            'distance': pair_list.distances[order].astype(float),
        })

    def to_networkx(self) -> Any:
        """
        Bond graph as a ``networkx.MultiGraph`` (requires networkx).  Nodes are
        atom indices with the attribute ``symbol`` and the columns of
        ``get_dataframe`` (without padding); edges carry ``distance`` and
        ``shift``.  In a periodic structure, bonds to different images of the
        same atom are parallel edges (or self-loops for the atom's own images).
        """
        import networkx as nx

        graph = nx.MultiGraph()
        table = self._atom_table()
        for index, (symbol, row) in enumerate(zip(self.chemical_symbols, table.to_dict('records'))):
            graph.add_node(index, symbol=symbol, **row)
        for bond in self.get_bonds().itertuples(index=False):
            shift = (bond.shift_a, bond.shift_b, bond.shift_c)
            # every bond is listed in both directions; keep one of them
            if bond.i < bond.j or (bond.i == bond.j and shift > (0, 0, 0)):
                graph.add_edge(bond.i, bond.j, distance=bond.distance, shift=shift)
        return graph

    def __len__(self) -> int:
        return len(self.atoms)

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes QuasiGraph does not have.  Forward the
        # public ase.Atoms API to the wrapped structure (deprecated).
        if hasattr(type(self), name):
            # a QuasiGraph property raised AttributeError: report its own message
            return object.__getattribute__(self, name)
        if name.startswith('_') or name == 'atoms' or not hasattr(Atoms, name):
            raise AttributeError(f"'QuasiGraph' object has no attribute '{name}'")
        warnings.warn(f"QuasiGraph is no longer an ase.Atoms object; use QuasiGraph.atoms.{name} instead of "
                      f"QuasiGraph.{name}.", DeprecationWarning, stacklevel=2)
        return getattr(self.atoms, name)

    def __repr__(self) -> str:
        return (f"QuasiGraph(number_of_atoms={len(self.atoms)}, pbc={self.pbc.tolist()}, nmax={self.nmax}, "
                f"chemical_features={self.chemical_features}, geometric_features={self.geometric_features}, "
                f"backend={self.backend!r})")
