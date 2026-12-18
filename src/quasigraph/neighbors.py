# -*- coding: utf-8 -*-
# file: neighbors.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
Geometric part of the descriptor from a sparse neighbour list.

Instead of the dense (n_offsets, n_atoms, n_atoms) distance tensor used by
``geometry``, the pairs of atoms within a cutoff are found with the vesin
library (https://github.com/Luthaf/vesin), whose cost and memory grow
linearly with the number of atoms.  A pair list holds every pair in both
directions as arrays ``i``, ``j``, ``shifts`` and ``distances``, with
``distances = |r_j + shifts @ cell - r_i|`` as in ``geometry``.  The
functions below compute the same per-atom features as their dense
counterparts in ``geometry`` from such a list.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any, Literal, overload
import warnings

import numpy as np
from numpy.typing import ArrayLike
from vesin import NeighborList

from .geometry import CoincidentAtomsWarning, _cosine_taper, _gcn_norm, _normalize_pair_cutoffs


@dataclass(frozen=True, slots=True)
class _PairList:
    """Canonical internal sparse representation of directed atom pairs."""
    n_atoms: int
    i: np.ndarray
    j: np.ndarray
    shifts: np.ndarray
    distances: np.ndarray
    vectors: np.ndarray | None = None


def pairs_from_dense(
    bonds: np.ndarray,
    distances: np.ndarray,
    offsets_list: Any = None,
    *,
    positions: np.ndarray | None = None,
    cell: np.ndarray | None = None,
) -> _PairList:
    """Extract a canonical ``_PairList`` from a dense bond matrix or periodic bond tensor."""
    n_atoms = bonds.shape[-1]
    shifts: np.ndarray
    if bonds.ndim == 2:
        i, j = np.nonzero(bonds)
        shifts = np.zeros((len(i), 3), dtype=np.int64)
        dist = distances[i, j].astype(float, copy=False)
    else:
        k, i, j = np.nonzero(bonds)
        offsets = np.asarray(offsets_list, dtype=np.int64).reshape(-1, 3)
        shifts = offsets[k]
        dist = distances[k, i, j].astype(float, copy=False)
    vectors: np.ndarray | None = None
    if positions is not None:
        pos = np.asarray(positions, dtype=float).reshape(-1, 3)
        cell_arr = np.zeros((3, 3), dtype=float) if cell is None else np.asarray(cell, dtype=float)
        if len(i):
            vectors = pos[j] + shifts @ cell_arr - pos[i]
        else:
            vectors = np.empty((0, 3), dtype=float)
    return _PairList(
        n_atoms=n_atoms,
        i=i.astype(np.int64),
        j=j.astype(np.int64),
        shifts=shifts,
        distances=dist,
        vectors=vectors,
    )


@overload
def neighbor_pairs(positions: ArrayLike, cell: ArrayLike, pbc: ArrayLike, cutoff: float,
                   *, return_vectors: Literal[False] = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ...


@overload
def neighbor_pairs(
    positions: ArrayLike, cell: ArrayLike, pbc: ArrayLike, cutoff: float, *, return_vectors: Literal[True],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ...


def neighbor_pairs(positions: ArrayLike, cell: ArrayLike, pbc: ArrayLike, cutoff: float,
                   *, return_vectors: bool = False) -> tuple[np.ndarray, ...]:
    """
    All pairs of atoms at most ``cutoff`` apart, periodic images included,
    as ``(i, j, shifts, distances)`` arrays (plus ``vectors`` when
    ``return_vectors=True``) with integer (int64) indices and (n_pairs, 3)
    integer lattice translations.  An atom is never paired with itself, but it
    is with its own periodic images.  ``cell`` must be non-singular (complete
    the vectors of non-periodic axes, e.g. ``atoms.cell.complete()``).
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if len(pos) == 0 or cutoff <= 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_s = np.empty((0, 3), dtype=np.int64)
        empty_d = np.empty(0, dtype=float)
        if return_vectors:
            return empty_i, empty_i, empty_s, empty_d, np.empty((0, 3), dtype=float)
        return empty_i, empty_i, empty_s, empty_d

    # vesin keeps pairs strictly closer than the cutoff; widen it slightly so
    # that a pair exactly at ``cutoff`` is kept, as with the dense d <= threshold
    calculator = NeighborList(cutoff=float(cutoff) * (1 + 1e-9) + 1e-12, full_list=True, sorted=True)
    quantities = "ijSdD" if return_vectors else "ijSd"
    result = calculator.compute(points=pos,
                                box=np.asarray(cell, dtype=float),
                                periodic=[bool(p) for p in np.asarray(pbc)],
                                quantities=quantities)
    i, j, shifts, distances = result[0], result[1], result[2], result[3]
    keep = distances <= cutoff
    i_kept = i[keep].astype(np.int64)
    j_kept = j[keep].astype(np.int64)
    shifts_kept = shifts[keep].astype(np.int64)
    distances_kept = distances[keep]
    if distances_kept.size and np.any(distances_kept < 1e-8):
        warnings.warn(
            "Two distinct atoms (or periodic images) are coincident (distance < 1e-8 A).",
            CoincidentAtomsWarning,
            stacklevel=2,
        )
    if return_vectors:
        return i_kept, j_kept, shifts_kept, distances_kept, result[4][keep]
    return i_kept, j_kept, shifts_kept, distances_kept


def pair_bond_threshold(
    covalent_radii: ArrayLike,
    tolerance: float,
    i: np.ndarray,
    j: np.ndarray,
    symbols: Sequence[str] | None = None,
    pair_cutoffs: Mapping[tuple[str, str], float] | None = None,
) -> np.ndarray:
    """
    Maximum bond length ``(1 + tol) * (r_i + r_j)`` of every pair, with
    optional symmetric element-pair overrides from ``pair_cutoffs``.
    """
    covalent_radii = np.asarray(covalent_radii, dtype=float)
    threshold = (1 + tolerance) * (covalent_radii[i] + covalent_radii[j])
    if pair_cutoffs and symbols is not None and len(i):
        normalized = _normalize_pair_cutoffs(pair_cutoffs)
        sym_arr = np.asarray(symbols)
        si = sym_arr[i]
        sj = sym_arr[j]
        for (el_a, el_b), cutoff in normalized.items():
            mask = ((si == el_a) & (sj == el_b)) | ((si == el_b) & (sj == el_a))
            if mask.any():
                threshold[mask] = cutoff
    return threshold


def coordination_numbers(i: np.ndarray, n_atoms: int) -> np.ndarray:
    """Number of bonds per atom from the ``i`` indices of a list of bonds."""
    return np.bincount(i, minlength=n_atoms)


def generalized_coordination_numbers(i: np.ndarray, j: np.ndarray, cn: ArrayLike, normalization: bool = True,
                                     cn_max: float | None = None) -> np.ndarray:
    """
    GCN from a list of bonds: the sum of the coordination numbers of the
    neighbours of every atom (each periodic image counted), normalized as in
    ``geometry.generalized_coordination_numbers``.
    """
    cn = np.asarray(cn)
    norm_cn = _gcn_norm(cn, normalization, cn_max)
    return np.bincount(i, weights=cn[j], minlength=len(cn)) / norm_cn


def neighbor_lists(i: np.ndarray, j: np.ndarray, n_atoms: int) -> list[list[int]]:
    """List (one entry per atom) of the sorted, distinct indices of the atoms it is bonded to."""
    pairs = np.unique(np.stack([i, j], axis=1), axis=0).reshape(-1, 2)
    splits = np.cumsum(np.bincount(pairs[:, 0], minlength=n_atoms))[:-1]
    return [chunk.tolist() for chunk in np.split(pairs[:, 1], splits)]


def adjacency(i: np.ndarray, j: np.ndarray, n_atoms: int) -> np.ndarray:
    """Boolean (n_atoms, n_atoms) matrix telling whether atoms i and j share at least one bond."""
    matrix = np.zeros((n_atoms, n_atoms), dtype=bool)
    matrix[i, j] = True
    return matrix


def smooth_pair_weights(
    distances: ArrayLike,
    threshold: ArrayLike,
    temperature: float,
    *,
    taper_cutoff: float | None = None,
) -> np.ndarray:
    """Fermi sigmoid bond weights for every pair (with optional cosine taper to 0 at ``taper_cutoff``)."""
    distances = np.asarray(distances, dtype=float)
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if temperature == 0:
        return (distances <= threshold).astype(float)
    weights = 0.5 * (1 + np.tanh(0.5 * (threshold - distances) / temperature))
    if taper_cutoff is not None:
        r_on = max(0.0, float(taper_cutoff) - 5.0 * temperature)
        weights = weights * _cosine_taper(distances, r_on, float(taper_cutoff))
    return weights


def econ_pair_weights(i: np.ndarray, distances: np.ndarray, n_atoms: int,
                      max_iter: int = 50, tol: float = 1e-8) -> np.ndarray:
    """
    Hoppe Effective Coordination Number (ECoN) bond weights:
    ``w_ij = exp(1 - (d_ij / d_av_i)^6)``, solved self-consistently per atom.
    """
    if len(i) == 0:
        return np.empty(0, dtype=float)
    d = np.asarray(distances, dtype=float)
    d_min = np.full(n_atoms, np.inf)
    np.minimum.at(d_min, i, d)
    d_av = np.where(np.isfinite(d_min) & (d_min > 1e-12), d_min, 1.0)
    weights = np.zeros_like(d)
    for _ in range(max_iter):
        ratio6 = np.minimum((d / d_av[i]) ** 6, 100.0)
        weights = np.exp(1.0 - ratio6)
        w_sum = np.bincount(i, weights=weights, minlength=n_atoms)
        wd_sum = np.bincount(i, weights=weights * d, minlength=n_atoms)
        has_w = w_sum > 1e-15
        d_av_new = np.where(has_w, wd_sum / np.where(has_w, w_sum, 1.0), d_av)
        if np.max(np.abs(d_av_new - d_av)) < tol:
            d_av = d_av_new
            break
        d_av = d_av_new
    ratio6 = np.minimum((d / d_av[i]) ** 6, 100.0)
    return np.exp(1.0 - ratio6)


def smooth_coordination_numbers(i: np.ndarray, distances: ArrayLike, threshold: ArrayLike, temperature: float,
                                n_atoms: int) -> np.ndarray:
    """
    Continuous CN from a list of pairs, with the sigmoid weight of
    ``geometry.smooth_coordination_numbers`` for every pair.  The list must
    reach far enough past ``threshold`` for the neglected weights to be
    negligible (e.g. 20 * ``temperature``, weight ~2e-9).
    """
    weights = smooth_pair_weights(distances, threshold, temperature)
    return np.bincount(i, weights=weights, minlength=n_atoms)


def weighted_coordination_numbers(i: np.ndarray, weights: np.ndarray, n_atoms: int) -> np.ndarray:
    """Sum of continuous pair weights per atom."""
    return np.bincount(i, weights=weights, minlength=n_atoms)


def weighted_gcn(i: np.ndarray, j: np.ndarray, weights: np.ndarray, cn_smooth: ArrayLike,
                 normalization: bool = True, cn_max: float | None = None) -> np.ndarray:
    """Smooth generalized coordination number from weighted pairs."""
    cn_arr = np.asarray(cn_smooth, dtype=float)
    norm_cn = _gcn_norm(cn_arr, normalization, cn_max)
    return np.bincount(i, weights=weights * cn_arr[j], minlength=len(cn_arr)) / norm_cn


def weighted_bond_mean(i: np.ndarray, distances: np.ndarray, weights: np.ndarray, n_atoms: int) -> np.ndarray:
    """Weight-averaged bond length per atom (0 when total weight is negligible)."""
    w_sum = np.bincount(i, weights=weights, minlength=n_atoms)
    has_w = w_sum > 1e-15
    safe_w = np.where(has_w, w_sum, 1.0)
    return np.where(has_w, np.bincount(i, weights=weights * distances, minlength=n_atoms) / safe_w, 0.0)


def weighted_bond_strain(i: np.ndarray, j: np.ndarray, distances: np.ndarray, weights: np.ndarray,
                         covalent_radii: ArrayLike, n_atoms: int) -> np.ndarray:
    """Weight-averaged relative bond strain ``d / (r_i + r_j) - 1`` per atom."""
    radii = np.asarray(covalent_radii, dtype=float)
    w_sum = np.bincount(i, weights=weights, minlength=n_atoms)
    has_w = w_sum > 1e-15
    safe_w = np.where(has_w, w_sum, 1.0)
    strain = distances / (radii[i] + radii[j]) - 1.0
    return np.where(has_w, np.bincount(i, weights=weights * strain, minlength=n_atoms) / safe_w, 0.0)


def bond_angle_statistics(i: np.ndarray, vectors: np.ndarray, n_atoms: int) -> dict[str, np.ndarray]:
    """
    Per-atom mean and population standard deviation of all unordered bond
    angles (in degrees) among bonded neighbours.  Atoms with fewer than 2
    valid bonds get 0.
    """
    mean = np.zeros(n_atoms, dtype=float)
    std = np.zeros(n_atoms, dtype=float)
    if len(i) == 0:
        return {'angle_mean': mean, 'angle_std': std}

    norms = np.linalg.norm(vectors, axis=1)
    valid = norms > 1e-15
    if not np.any(valid):
        return {'angle_mean': mean, 'angle_std': std}

    vi = i[valid]
    unit = vectors[valid] / norms[valid, np.newaxis]
    order = np.argsort(vi, kind='mergesort')
    vi = vi[order]
    unit = unit[order]
    counts = np.bincount(vi, minlength=n_atoms)
    ends = np.cumsum(counts)
    starts = ends - counts

    for atom_idx in np.flatnonzero(counts >= 2):
        u = unit[starts[atom_idx]:ends[atom_idx]]
        r, c = np.triu_indices(len(u), k=1)
        # Kahan's 2*atan2(|u - v|, |u + v|) stays accurate to ~1e-14 deg near 0 and 180 deg
        ua, ub = u[r], u[c]
        angles = np.degrees(2.0 * np.arctan2(np.linalg.norm(ua - ub, axis=1), np.linalg.norm(ua + ub, axis=1)))
        mean[atom_idx] = float(angles.mean())
        std[atom_idx] = float(angles.std())
    return {'angle_mean': mean, 'angle_std': std}


def steinhardt_q(
    i: np.ndarray,
    vectors: np.ndarray,
    n_atoms: int,
    l_values: Sequence[int] = (4, 6),
    weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Local Steinhardt bond-orientational order parameters ``q_l`` (for ``l`` in
    ``(4, 6)``) computed purely from unit bond vectors via Cartesian spherical
    harmonics.  Atoms without valid bonds get 0.
    """
    results = {f'q{lv}': np.zeros(n_atoms, dtype=float) for lv in l_values}
    if len(i) == 0:
        return results

    norms = np.linalg.norm(vectors, axis=1)
    valid = norms > 1e-15
    if not np.any(valid):
        return results

    vi = i[valid]
    unit = vectors[valid] / norms[valid, np.newaxis]
    w = np.ones(len(vi), dtype=float) if weights is None else np.asarray(weights, dtype=float)[valid]
    w_sum = np.bincount(vi, weights=w, minlength=n_atoms)
    has_w = w_sum > 1e-15
    safe_w = np.where(has_w, w_sum, 1.0)

    x, y, z = unit[:, 0], unit[:, 1], unit[:, 2]
    zeta = x + 1j * y
    z2 = z * z

    def _accumulate_q(terms: list[tuple[float, np.ndarray]]) -> np.ndarray:
        acc = np.zeros(n_atoms, dtype=float)
        for factor, val in terms:
            if np.iscomplexobj(val):
                re = np.bincount(vi, weights=w * val.real, minlength=n_atoms) / safe_w
                im = np.bincount(vi, weights=w * val.imag, minlength=n_atoms) / safe_w
                acc += factor * (re * re + im * im)
            else:
                re = np.bincount(vi, weights=w * val, minlength=n_atoms) / safe_w
                acc += factor * (re * re)
        return np.where(has_w, np.sqrt(np.maximum(acc, 0.0)), 0.0)

    zeta2 = zeta * zeta
    zeta3 = zeta2 * zeta
    zeta4 = zeta2 * zeta2

    if 4 in l_values:
        z4 = z2 * z2
        terms_4 = [
            (1.0, (35.0 * z4 - 30.0 * z2 + 3.0) / 8.0),
            (2.0 / 20.0, zeta * (2.5 * z * (7.0 * z2 - 3.0))),
            (2.0 / 360.0, zeta2 * (7.5 * (7.0 * z2 - 1.0))),
            (2.0 / 5040.0, zeta3 * (105.0 * z)),
            (2.0 / 40320.0, zeta4 * 105.0),
        ]
        results['q4'] = _accumulate_q(terms_4)

    if 6 in l_values:
        z4 = z2 * z2
        z6 = z4 * z2
        zeta5 = zeta4 * zeta
        zeta6 = zeta3 * zeta3
        terms_6 = [
            (1.0, (231.0 * z6 - 315.0 * z4 + 105.0 * z2 - 5.0) / 16.0),
            (2.0 / 42.0, zeta * (2.625 * z * (33.0 * z4 - 30.0 * z2 + 5.0))),
            (2.0 / 1680.0, zeta2 * (13.125 * (33.0 * z4 - 18.0 * z2 + 1.0))),
            (2.0 / 60480.0, zeta3 * (157.5 * z * (11.0 * z2 - 3.0))),
            (2.0 / 1814400.0, zeta4 * (472.5 * (11.0 * z2 - 1.0))),
            (2.0 / 39916800.0, zeta5 * (10395.0 * z)),
            (2.0 / 479001600.0, zeta6 * 10395.0),
        ]
        results['q6'] = _accumulate_q(terms_6)

    return results


def bond_length_statistics(i: np.ndarray, distances: np.ndarray, n_atoms: int) -> dict[str, np.ndarray]:
    """
    Mean, minimum, maximum and standard deviation of the bond lengths of every
    atom from a list of bonds, as a dict of (n_atoms,) arrays.  Atoms without
    bonds get 0 for all.
    """
    count = np.bincount(i, minlength=n_atoms)
    has_bonds = count > 0
    safe_count = np.where(has_bonds, count, 1)

    mean = np.bincount(i, weights=distances, minlength=n_atoms) / safe_count
    std = np.sqrt(np.bincount(i, weights=(distances - mean[i]) ** 2, minlength=n_atoms) / safe_count)
    minimum = np.full(n_atoms, np.inf)
    np.minimum.at(minimum, i, distances)
    maximum = np.full(n_atoms, -np.inf)
    np.maximum.at(maximum, i, distances)

    zero = np.zeros(n_atoms)
    return {
        'bond_mean': np.where(has_bonds, mean, zero),
        'bond_min': np.where(has_bonds, minimum, zero),
        'bond_max': np.where(has_bonds, maximum, zero),
        'bond_std': np.where(has_bonds, std, zero),
    }


def bond_strain(i: np.ndarray, j: np.ndarray, distances: np.ndarray, covalent_radii: ArrayLike,
                n_atoms: int) -> np.ndarray:
    """
    Mean relative deviation of an atom's bond lengths from the ideal length
    ``r_i + r_j`` from a list of bonds; 0 for atoms without bonds.
    """
    covalent_radii = np.asarray(covalent_radii, dtype=float)
    count = np.bincount(i, minlength=n_atoms)
    ratio = np.bincount(i, weights=distances / (covalent_radii[i] + covalent_radii[j]), minlength=n_atoms)
    return np.where(count > 0, ratio / np.where(count > 0, count, 1) - 1, 0.0)
