# -*- coding: utf-8 -*-
# file: batch.py

# This code is part of quasigraph.
# MIT License
#
# Copyright (c) 2023 Leandro Seixas Rocha <leandro.fisica@gmail.com>

"""
Descriptors of a whole dataset of structures as one pandas DataFrame, with
optional parallelism over processes.
"""

from __future__ import annotations

import hashlib
import itertools
import os
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from ase import Atoms

from .quasigraph import QuasiGraph, STRUCTURE_STATISTICS, to_atoms
from .schema import compute_config_hash

KINDS = ('structure', 'site', 'atoms')
PARALLEL_BACKENDS = ('auto', 'processes', 'threads')

_WORKER_OPTIONS: dict[str, Any] = {}


def _pack_atoms(
    atoms: Atoms, atom_features: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Extract minimal numeric arrays for fast worker IPC (strips calculators and unused metadata)."""
    extras = {name: np.asarray(atoms.arrays[name], dtype=float) for name in atom_features if name in atoms.arrays}
    return (
        atoms.get_atomic_numbers(),
        atoms.get_positions(),
        np.asarray(atoms.cell, dtype=float),
        np.asarray(atoms.pbc, dtype=bool),
        extras,
    )


def _unpack_atoms(
    packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]],
) -> Atoms:
    """Reconstruct an ``ase.Atoms`` instance from a packed numeric tuple."""
    numbers, positions, cell, pbc, extras = packed
    atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=pbc)
    for name, arr in extras.items():
        atoms.arrays[name] = arr
    return atoms


def _init_worker(options: dict[str, Any]) -> None:
    """Pin BLAS/OpenMP threads to 1 in child processes and store shared featurization options."""
    for env_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[env_var] = '1'
    global _WORKER_OPTIONS
    _WORKER_OPTIONS = options


def _structure_cache_key(atoms: Atoms, options_hash: str, atom_features: Sequence[str] = ()) -> str:
    """Deterministic SHA-256 key from featurization options and rounded atomic geometry."""
    hasher = hashlib.sha256(options_hash.encode('utf-8'))
    hasher.update(np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int32).tobytes())
    hasher.update(np.ascontiguousarray(np.round(atoms.get_positions(), 8), dtype=np.float64).tobytes())
    hasher.update(np.ascontiguousarray(np.round(np.asarray(atoms.cell, dtype=float), 8), dtype=np.float64).tobytes())
    hasher.update(np.ascontiguousarray(atoms.pbc, dtype=np.bool_).tobytes())
    for name in atom_features:
        if name in atoms.arrays:
            hasher.update(name.encode('utf-8'))
            hasher.update(np.ascontiguousarray(np.round(atoms.arrays[name], 8), dtype=np.float64).tobytes())
    return hasher.hexdigest()


def _run_chunk(
    atoms_list: list[Atoms],
    options: dict[str, Any],
    *,
    n_jobs: int,
    parallel_backend: str,
    cache_dir: str | Path | None,
) -> tuple[list[str], np.ndarray]:
    """Featurize a single in-memory chunk of ``Atoms`` with optional caching and parallelism."""
    atom_features: Sequence[str] = options['kwargs'].get('atom_features') or ()
    rows: list[tuple[list[str], np.ndarray] | None] = [None] * len(atoms_list)
    pending_indices: list[int] = list(range(len(atoms_list)))
    cache_path: Path | None = None
    cache_keys: list[str] = []

    if cache_dir is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        options_hash = compute_config_hash(options)
        pending_indices = []
        for idx, atoms in enumerate(atoms_list):
            key = _structure_cache_key(atoms, options_hash, atom_features)
            cache_keys.append(key)
            entry_file = cache_path / f'{key}.npz'
            if entry_file.exists():
                with np.load(entry_file, allow_pickle=False) as cached:
                    rows[idx] = (cached['names'].tolist(), cached['values'].astype(float))
            else:
                pending_indices.append(idx)

    if pending_indices:
        pending_atoms = [atoms_list[idx] for idx in pending_indices]
        if n_jobs == 1 or len(pending_atoms) < 2:
            computed = [_featurize_atoms(atoms, options) for atoms in pending_atoms]
        else:
            workers = (os.cpu_count() or 1) if n_jobs == -1 else n_jobs
            use_threads = (parallel_backend == 'threads'
                           or (parallel_backend == 'auto' and options['kwargs'].get('backend') == 'vesin'))
            if use_threads:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    computed = list(pool.map(lambda a: _featurize_atoms(a, options), pending_atoms))
            else:
                packed = [_pack_atoms(atoms, atom_features) for atoms in pending_atoms]
                chunksize = max(1, len(packed) // (4 * workers))
                with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(options,)) as pool:
                    computed = list(pool.map(_featurize_packed, packed, chunksize=chunksize))

        for idx, result in zip(pending_indices, computed):
            rows[idx] = result
            if cache_path is not None:
                entry_file = cache_path / f'{cache_keys[idx]}.npz'
                np.savez_compressed(
                    entry_file,
                    names=np.asarray(result[0], dtype=str),
                    values=np.asarray(result[1], dtype=float),
                )

    completed = [row for row in rows if row is not None]
    names = completed[0][0]
    return names, np.vstack([values for _, values in completed])


def featurize(structures: Iterable[Any], kind: str = 'structure', n_jobs: int = 1,
              elements: Sequence[str] | None = None, site: int | str | None = None, shells: int = 2,
              statistics: Sequence[str] = STRUCTURE_STATISTICS,
              parallel_backend: Literal['auto', 'processes', 'threads'] = 'auto',
              nan_policy: Literal['propagate', 'omit'] | None = None,
              site_weights: Any = None,
              cache_dir: str | Path | None = None,
              chunk_size: int | None = None,
              **kwargs: Any) -> pd.DataFrame:
    """
    Descriptor of every structure in ``structures`` as one row of a DataFrame.

    Parameters:
    -----------
    structures : iterable of ase.Atoms (or pymatgen Structure/Molecule)
        The dataset, e.g. ``ase.io.read('relax.extxyz', index=':')``.
    kind : {'structure', 'site', 'atoms'}, optional
        'structure' (default): ``QuasiGraph.get_structure_features``;
        'site': ``QuasiGraph.get_site_environment`` of ``site``;
        'atoms': the per-atom ``QuasiGraph.get_vector``, padded to the
        largest structure unless ``nmax`` is given.
    n_jobs : int, optional
        Number of workers (default 1: serial; -1: one per CPU).
    elements : list of str, optional
        Element symbols of the composition / neighbour-count columns ('structure'
        and 'site'); default is the sorted set of symbols in the whole
        dataset, so that every row has the same columns.
    site : int or str
        Site of every structure (required for ``kind='site'``).
    shells : int, optional
        Neighbour shells of the site (``kind='site'``, default 2).
    statistics : sequence of str, optional
        Statistics over the atoms (``kind='structure'``).
    parallel_backend : {'auto', 'processes', 'threads'}, optional
        Execution backend when ``n_jobs != 1``.  'auto' (default) uses threads
        with ``backend='vesin'`` (avoiding process spawn overhead) and processes
        otherwise.
    nan_policy : {'propagate', 'omit'} or None, optional
        Passed to ``get_structure_features`` or ``get_site_environment`` when given.
    site_weights : str, array-like, callable, or None, optional
        Passed to ``get_structure_features`` when ``kind='structure'``.
    cache_dir : str, Path, or None, optional
        Optional directory for content-addressed per-structure ``.npz`` caching.
    chunk_size : int or None, optional
        Stream ``structures`` in bounded chunks of ``chunk_size`` without
        materializing the whole iterable in memory (requires explicit
        ``elements`` for ``'structure'``/``'site'`` or ``nmax`` for ``'atoms'``).
    **kwargs
        Passed to ``QuasiGraph`` (e.g. ``geometric_features``, ``backend``,
        ``pbc``, ``cn_max``, ``pad_value``, ``pair_cutoffs``, ``bond_weights``,
        ``atom_features``).

    Returns:
    --------
        pandas.DataFrame with one row per structure, in the order given.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    if kind == 'site' and site is None:
        raise ValueError("kind='site' needs a site (atom index or unique chemical symbol)")
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError(f"n_jobs must be -1 or a positive integer, not {n_jobs!r}")
    if parallel_backend not in PARALLEL_BACKENDS:
        raise ValueError(f"parallel_backend must be one of {PARALLEL_BACKENDS}, not {parallel_backend!r}")

    if chunk_size is not None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be a positive integer, not {chunk_size!r}")
        if kind in ('structure', 'site') and elements is None:
            raise ValueError("chunk_size streaming requires explicit elements=... for kind='structure' or 'site'")
        if kind == 'atoms' and kwargs.get('nmax') is None:
            raise ValueError("chunk_size streaming requires explicit nmax=... for kind='atoms'")
        options = dict(kind=kind, elements=list(elements) if elements is not None else None, site=site,
                       shells=shells, statistics=statistics, nan_policy=nan_policy,
                       site_weights=site_weights, kwargs=kwargs)
        iterator = iter(structures)
        blocks: list[np.ndarray] = []
        col_names: list[str] | None = None
        while True:
            chunk = [to_atoms(s) for s in itertools.islice(iterator, chunk_size)]
            if not chunk:
                break
            names, block = _run_chunk(
                chunk, options, n_jobs=n_jobs, parallel_backend=parallel_backend, cache_dir=cache_dir
            )
            col_names = names
            blocks.append(block)
        if not blocks or col_names is None:
            return pd.DataFrame()
        return pd.DataFrame(np.vstack(blocks), columns=col_names)

    atoms_list = [to_atoms(structure) for structure in structures]
    if not atoms_list:
        return pd.DataFrame()
    if elements is None and kind != 'atoms':
        elements = sorted({symbol for atoms in atoms_list for symbol in atoms.get_chemical_symbols()})
    if kind == 'atoms' and kwargs.get('nmax') is None:
        kwargs['nmax'] = max(len(atoms) for atoms in atoms_list)
    options = dict(kind=kind, elements=elements, site=site, shells=shells, statistics=statistics,
                   nan_policy=nan_policy, site_weights=site_weights, kwargs=kwargs)
    names, values = _run_chunk(
        atoms_list, options, n_jobs=n_jobs, parallel_backend=parallel_backend, cache_dir=cache_dir
    )
    return pd.DataFrame(values, columns=names)


def _featurize_packed(
    packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]],
) -> tuple[list[str], np.ndarray]:
    """Process-pool entry point using module-level ``_WORKER_OPTIONS``."""
    return _featurize_atoms(_unpack_atoms(packed), _WORKER_OPTIONS)


def _featurize_atoms(atoms: Atoms, options: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    """Feature names and values of one structure."""
    descriptor = QuasiGraph(atoms, **options['kwargs'])
    kind = options['kind']
    nan_policy = options['nan_policy']
    if kind == 'structure':
        extra: dict[str, Any] = {}
        if nan_policy is not None:
            extra['nan_policy'] = nan_policy
        if options['site_weights'] is not None:
            extra['site_weights'] = options['site_weights']
        series = descriptor.get_structure_features(elements=options['elements'], statistics=options['statistics'],
                                                   **extra)
    elif kind == 'site':
        extra = {'nan_policy': nan_policy} if nan_policy is not None else {}
        series = descriptor.get_site_environment(options['site'], shells=options['shells'],
                                                 elements=options['elements'], **extra)
    else:
        return descriptor.get_feature_names(), descriptor.get_vector().astype(float)
    return list(series.index), series.to_numpy(dtype=float)
