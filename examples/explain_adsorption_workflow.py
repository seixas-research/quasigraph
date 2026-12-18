#!/usr/bin/env python3
"""
End-to-end catalytic adsorption workflow with Quasigraph + native Shapley XAI:
  1. Generate a small synthetic dataset of H adsorbed on Ag/Au/Pt nanoparticles.
  2. Fit a scikit-learn Pipeline (QuasiGraphFeaturizer -> RandomForestRegressor)
     using smooth + 3-body angular/Steinhardt descriptors.
  3. Explain predictions with QuasiGraphExplainer:
       - Chemical vs. Geometric vs. Angular domain decomposition
       - Per-coordination-shell and per-element attributions
       - TreeSHAP interaction values & collinearity audit
       - Clustered permutation importance and 1D/2D ALE curves
  4. Export 3D atomic attributions to .extxyz and Chemiscope .json.gz.

Usage:
    python examples/explain_adsorption_workflow.py
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
from ase import Atoms
from ase.io import read
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline

from quasigraph import QuasiGraphExplainer, QuasiGraphFeaturizer

EXAMPLES_DIR = Path(__file__).resolve().parent


def build_synthetic_dataset(n_samples: int = 24) -> tuple[list[Atoms], np.ndarray]:
    rng = np.random.default_rng(7)
    base = read(EXAMPLES_DIR / "M13.xyz")
    structures: list[Atoms] = []
    targets: list[float] = []
    for _ in range(n_samples):
        atoms = base.copy()
        atoms.set_chemical_symbols(rng.choice(["Ag", "Au", "Pt"], len(atoms)))
        atoms.positions += rng.normal(scale=0.04, size=atoms.positions.shape)
        anchor = atoms.positions[rng.integers(1, len(atoms))]
        h_pos = anchor + 1.6 * anchor / max(np.linalg.norm(anchor), 1e-9)
        atoms += Atoms("H", positions=[h_pos])
        structures.append(atoms)
        # Synthetic target driven by Pt count + strain proxy
        pt_frac = atoms.get_chemical_symbols().count("Pt") / len(atoms)
        targets.append(-0.8 * pt_frac + 0.03 * rng.normal())
    return structures, np.asarray(targets, dtype=float)


def main() -> None:
    structures, y = build_synthetic_dataset(24)

    featurizer = QuasiGraphFeaturizer(
        kind="site",
        site="H",
        shells=2,
        chemical_features=("VEC", "d_electrons", "en_pauling", "atomic_radius"),
        geometric_features=("CN_smooth", "GCN_smooth", "bond_strain_smooth", "angle_mean", "q6"),
        bond_weights="fermi",
        backend="vesin",
    )
    pipe = make_pipeline(featurizer, RandomForestRegressor(n_estimators=40, max_depth=5, random_state=0))
    pipe.fit(structures[:20], y[:20])

    explainer = QuasiGraphExplainer(pipe, background=structures[:16], perturbation="tree_path_dependent")
    exp = explainer.explain(structures[20:], interactions=True)

    print("=== Exact Domain Contributions ===")
    print(exp.by_domain().round(4))
    print("\n=== Per-Shell Contributions ===")
    print(exp.by_shell().round(4))
    print("\n=== Top Features ===")
    print(exp.top_features(5))
    print("\n=== Top Pairwise Interactions ===")
    print(exp.top_interactions(5))

    cpi = explainer.clustered_permutation_importance(structures[20:], y[20:], grouping="physical", n_repeats=5)
    print("\n=== Clustered Permutation Importance ===")
    print(cpi[["group", "n_features", "importance_mean"]].head(5))

    with tempfile.TemporaryDirectory() as tmpdir:
        xyz_path = exp.export_3d(Path(tmpdir) / "adsorption_shap.extxyz", projection="extremal")
        cs_path = exp.export_chemiscope(Path(tmpdir) / "adsorption_shap.json.gz", projection="extremal")
        print(f"\nExported 3D extxyz ({xyz_path.stat().st_size} B) and Chemiscope ({cs_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
