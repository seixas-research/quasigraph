from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.io import read

from quasigraph import GEOMETRIC_FEATURES

EXAMPLES = Path(__file__).parent.parent / "examples"


def _adsorption_dataset(n=18):
    """Ag/Au/Pt clusters with one H adsorbate and a synthetic energy tied to local VEC and GCN."""
    rng = np.random.default_rng(42)
    base = read(EXAMPLES / "M13.xyz")
    structures = []
    targets = []
    for _ in range(n):
        atoms = base.copy()
        atoms.set_chemical_symbols(rng.choice(["Ag", "Au", "Pt"], len(atoms)))
        # Small random rattle so bond lengths / CN_smooth vary continuously
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        site_anchor = atoms.positions[rng.integers(1, len(atoms))]
        h_pos = site_anchor + 1.6 * site_anchor / max(np.linalg.norm(site_anchor), 1e-9)
        atoms += Atoms("H", positions=[h_pos])
        structures.append(atoms)
        n_pt = atoms.get_chemical_symbols().count("Pt")
        targets.append(-0.15 * n_pt + 0.05 * rng.normal())
    return structures, np.asarray(targets, dtype=float)


def test_tree_explainer_site_pipeline_additivity_interactions_and_3d_export(tmp_path):
    pytest.importorskip("shap")
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import make_pipeline

    from quasigraph import QuasiGraphExplainer, QuasiGraphFeaturizer

    structures, y = _adsorption_dataset(18)
    featurizer = QuasiGraphFeaturizer(
        kind="site",
        site="H",
        shells=2,
        geometric_features=["CN", "GCN", "CN_smooth", "bond_strain", "q6"],
        backend="vesin",
    )
    pipe = make_pipeline(featurizer, RandomForestRegressor(n_estimators=15, max_depth=4, random_state=0))
    pipe.fit(structures, y)

    explainer = QuasiGraphExplainer(pipe, background=structures[:12], perturbation="tree_path_dependent")
    exp = explainer.explain(structures[-4:], interactions=True)

    assert exp.explainer_type == "tree"
    preds = pipe.predict(structures[-4:])
    # Exact Shapley local accuracy
    np.testing.assert_allclose(exp.base_values + exp.values.sum(axis=1), preds, atol=1e-6)

    # Exact additivity across physical partitions
    by_dom = exp.by_domain()
    by_fam = exp.by_family()
    by_sh = exp.by_shell()
    by_el = exp.by_element()
    np.testing.assert_allclose(by_dom.sum(axis=1), exp.values.sum(axis=1), atol=1e-10)
    np.testing.assert_allclose(by_fam.sum(axis=1), exp.values.sum(axis=1), atol=1e-10)
    np.testing.assert_allclose(by_sh.sum(axis=1), exp.values.sum(axis=1), atol=1e-10)
    assert set(by_sh.columns) == {"site", "shell1", "shell2"}
    assert {"Ag", "Au", "Pt"}.issubset(by_el.columns)
    assert len(exp.top_features(5)) == 5

    # TreeSHAP interaction conservation: sum_{u,v} Phi_uv == sum_u phi_u
    assert exp.interactions is not None
    np.testing.assert_allclose(exp.interactions.sum(axis=(1, 2)), exp.values.sum(axis=1), atol=1e-6)
    top_inter = exp.top_interactions(5)
    assert len(top_inter) == 5
    fa, fb = top_inter.loc[0, "feature_a"], top_inter.loc[0, "feature_b"]
    assert exp.interaction(fa, fb).shape == (4,)

    # Collinearity report populated
    assert exp.collinearity is not None
    assert exp.collinearity.correlation_matrix.shape == (len(exp.schema), len(exp.schema))

    # 3D back-projection conservation across all projection modes
    for mode in ("extremal", "uniform", "deviation"):
        atoms_3d = exp.to_atoms(0, projection=mode)
        total_mapped = atoms_3d.arrays["shap_value"].sum() + atoms_3d.info["quasigraph_shap_global_residual"]
        assert total_mapped == pytest.approx(exp.values[0].sum(), abs=1e-10)
        assert set(["shap_value", "shap_chemical", "shap_geometric", "shap_angular"]).issubset(atoms_3d.arrays)

    # Export to .extxyz and reload
    out_xyz = exp.export_3d(tmp_path / "explained.extxyz", projection="extremal")
    reloaded = read(out_xyz, index=":")
    assert len(reloaded) == 4
    np.testing.assert_allclose(
        reloaded[0].arrays["shap_value"], exp.to_atoms(0, projection="extremal").arrays["shap_value"], atol=1e-6
    )

    # Export single structure to .cif
    out_cif = exp.export_3d(tmp_path / "explained.cif", indices=[0])
    assert out_cif.exists() and out_cif.stat().st_size > 0


def test_linear_partition_and_pipeline_explainers_with_diagnostics():
    pytest.importorskip("shap")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from quasigraph import QuasiGraphFeaturizer
    from quasigraph.explain import QuasiGraphExplainer

    structures, y = _adsorption_dataset(16)
    featurizer = QuasiGraphFeaturizer(
        kind="structure",
        geometric_features=GEOMETRIC_FEATURES,
        backend="vesin",
    )
    X = featurizer.fit_transform(structures)
    ridge = Ridge(alpha=1.0).fit(X, y)

    # Direct LinearExplainer
    lin_exp = QuasiGraphExplainer(ridge, featurizer=featurizer, background=structures).explain(structures[:3])
    assert lin_exp.explainer_type == "linear"
    np.testing.assert_allclose(lin_exp.base_values + lin_exp.values.sum(axis=1), ridge.predict(X[:3]), atol=1e-6)
    atoms_s = lin_exp.to_atoms(0)
    assert (atoms_s.arrays["shap_value"].sum() + atoms_s.info["quasigraph_shap_global_residual"]
            == pytest.approx(lin_exp.values[0].sum(), abs=1e-10))

    # Grouped physical PartitionExplainer
    part_explainer = QuasiGraphExplainer(
        ridge, featurizer=featurizer, background=structures[:10], grouping="physical"
    )
    part_exp = part_explainer.explain(structures[:2])
    assert part_exp.explainer_type == "partition"
    np.testing.assert_allclose(part_exp.base_values + part_exp.values.sum(axis=1), ridge.predict(X[:2]), atol=1e-5)

    # Clustered permutation importance (physical & empirical)
    cpi_phys = part_explainer.clustered_permutation_importance(structures, y, grouping="physical", n_repeats=5)
    cpi_emp = part_explainer.clustered_permutation_importance(structures, y, grouping="empirical", n_repeats=5)
    assert not cpi_phys.empty and not cpi_emp.empty
    assert {"group", "features", "importance_mean", "importance_std"}.issubset(cpi_phys.columns)

    # 1D ALE and PDP/ICE
    ale = part_explainer.pdp_ice(structures, feature="VEC_mean", method="ale", grid_resolution=6)
    pdp = part_explainer.pdp_ice(structures, feature="VEC_mean", method="pdp", grid_resolution=6)
    assert len(ale["grid"]) == len(ale["ale"])
    assert pdp["ice"].shape == (len(structures), len(pdp["grid"]))

    # Pipeline with intermediate StandardScaler -> PermutationExplainer auto-dispatch
    scaled_pipe = make_pipeline(
        QuasiGraphFeaturizer(kind="structure", backend="vesin"),
        StandardScaler(),
        Ridge(alpha=1.0),
    ).fit(structures, y)
    perm_exp = QuasiGraphExplainer(scaled_pipe, background=structures[:8]).explain(structures[:2])
    assert perm_exp.explainer_type == "permutation"
    np.testing.assert_allclose(
        perm_exp.base_values + perm_exp.values.sum(axis=1), scaled_pipe.predict(structures[:2]), atol=1e-5
    )


def test_atoms_kind_exact_projection_and_padding_residual():
    pytest.importorskip("shap")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge

    from quasigraph import QuasiGraphFeaturizer
    from quasigraph.explain import QuasiGraphExplainer

    mols = [molecule("H2O"), molecule("NH3"), molecule("CH4"), molecule("CH3OH")]
    y = np.array([1.0, 2.0, 3.0, 4.0])
    featurizer = QuasiGraphFeaturizer(kind="atoms", backend="vesin")
    X = featurizer.fit_transform(mols)
    model = Ridge(alpha=1.0).fit(X, y)

    explainer = QuasiGraphExplainer(model, featurizer=featurizer, background=mols, explainer_type="linear")
    exp = explainer.explain([mols[0]])  # H2O has 3 atoms, padded to 6
    atoms_3d = exp.to_atoms(0)
    assert atoms_3d.info["quasigraph_shap_projection"] == "exact"
    assert len(atoms_3d.arrays["shap_value"]) == 3
    # Atom 0 SHAP equals exact sum of atom0_* feature SHAPs
    atom0_cols = exp.schema.indices_by(atom_index=0)
    assert atoms_3d.arrays["shap_value"][0] == pytest.approx(exp.values[0, atom0_cols].sum(), abs=1e-12)
    # Exact conservation including padding residual
    assert (atoms_3d.arrays["shap_value"].sum() + atoms_3d.info["quasigraph_shap_global_residual"]
            == pytest.approx(exp.values[0].sum(), abs=1e-12))


def test_kernel_explainer_support():
    pytest.importorskip("shap")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge

    from quasigraph import QuasiGraphFeaturizer
    from quasigraph.explain import QuasiGraphExplainer

    mols = [molecule("H2O"), molecule("NH3"), molecule("CH4"), molecule("CH3OH")]
    y = np.array([1.0, 2.0, 3.0, 4.0])
    featurizer = QuasiGraphFeaturizer(kind="structure", statistics=("mean",), backend="vesin")
    X = featurizer.fit_transform(mols)
    model = Ridge(alpha=1.0).fit(X, y)

    explainer = QuasiGraphExplainer(model, featurizer=featurizer, background=mols, explainer_type="kernel")
    exp = explainer.explain([mols[0]])
    assert exp.explainer_type == "kernel"
    np.testing.assert_allclose(exp.base_values + exp.values.sum(axis=1), model.predict(X[:1]), atol=1e-4)
