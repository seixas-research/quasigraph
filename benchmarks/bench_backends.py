#!/usr/bin/env python3
"""
Benchmark Quasigraph backends ('dense' vs 'vesin'), feature sets (default,
extended smooth + 3-body angular/Steinhardt), and analytical gradients across
system sizes.

Usage:
    python benchmarks/bench_backends.py
"""

from __future__ import annotations

import time
from collections.abc import Callable

from ase.build import bulk

from quasigraph import ALL_GEOMETRIC_FEATURES, GEOMETRIC_FEATURES, QuasiGraph


def _time_ms(fn: Callable[[], object], repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return best


def main() -> None:
    sizes = [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (6, 6, 6)]
    print(f"{'N_atoms':>8} | {'dense(def)':>10} | {'vesin(def)':>10} | {'vesin(all)':>10} | {'vesin(grad)':>11}")
    print("-" * 62)

    for rep in sizes:
        atoms = bulk("Pt", cubic=True).repeat(rep)
        n = len(atoms)

        if n <= 256:
            t_dense = f"{_time_ms(lambda: QuasiGraph(atoms, backend='dense').get_dataframe()):8.2f} ms"
        else:
            t_dense = "   skipped"

        t_vesin_def = f"{_time_ms(lambda: QuasiGraph(atoms, backend='vesin').get_dataframe()):8.2f} ms"
        t_all_ms = _time_ms(
            lambda: QuasiGraph(atoms, backend="vesin", geometric_features=ALL_GEOMETRIC_FEATURES).get_dataframe()
        )
        t_vesin_all = f"{t_all_ms:8.2f} ms"
        if n <= 108:
            t_grad_ms = _time_ms(
                lambda: QuasiGraph(
                    atoms, backend="vesin", geometric_features=GEOMETRIC_FEATURES
                ).get_geometric_gradients()
            )
            t_grad = f"{t_grad_ms:9.2f} ms"
        else:
            t_grad = "    skipped"

        print(f"{n:>8} | {t_dense:>10} | {t_vesin_def:>10} | {t_vesin_all:>10} | {t_grad:>11}")


if __name__ == "__main__":
    main()
