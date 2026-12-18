import gzip
import json

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule

from quasigraph import (
    DIFFERENTIABLE_FEATURES,
    FeatureDomain,
    QuasiGraph,
    SMOOTH_GEOMETRIC_FEATURES,
    featurize,
)


def _numerical_gradients(atoms, features, **qg_kwargs):
    """Central finite-difference Jacobian d(feature_a) / d(R_k) of shape (N, N, 3)."""
    eps = 1e-6
    n = len(atoms)
    grads = {f: np.zeros((n, n, 3), dtype=float) for f in features}
    for k in range(n):
        for axis in range(3):
            plus = atoms.copy()
            plus.positions[k, axis] += eps
            minus = atoms.copy()
            minus.positions[k, axis] -= eps
            df_p = QuasiGraph(plus, geometric_features=features, **qg_kwargs).get_dataframe()
            df_m = QuasiGraph(minus, geometric_features=features, **qg_kwargs).get_dataframe()
            for f in features:
                grads[f][:, k, axis] = (df_p[f].to_numpy(dtype=float) - df_m[f].to_numpy(dtype=float)) / (2.0 * eps)
    return grads


@pytest.mark.parametrize("bond_weights", ["hard", "fermi"])
@pytest.mark.parametrize("cn_max", [4.0, None])
def test_analytical_gradients_match_finite_differences_molecule(bond_weights, cn_max):
    atoms = molecule("CH3OH")
    rng = np.random.default_rng(12)
    atoms.positions += rng.normal(scale=0.08, size=atoms.positions.shape)

    kwargs = dict(backend="vesin", bond_weights=bond_weights, temperature=0.15, cn_max=cn_max)
    qgr = QuasiGraph(atoms, geometric_features=DIFFERENTIABLE_FEATURES, **kwargs)
    analytic = qgr.get_geometric_gradients()
    numeric = _numerical_gradients(atoms, DIFFERENTIABLE_FEATURES, **kwargs)

    for feat in DIFFERENTIABLE_FEATURES:
        np.testing.assert_allclose(analytic[feat], numeric[feat], atol=1e-5, rtol=1e-4)

    # Dense backend gives identical analytical gradients
    qgr_dense = QuasiGraph(atoms, geometric_features=DIFFERENTIABLE_FEATURES, backend="dense",
                           bond_weights=bond_weights, temperature=0.15, cn_max=cn_max)
    analytic_dense = qgr_dense.get_geometric_gradients()
    for feat in DIFFERENTIABLE_FEATURES:
        np.testing.assert_allclose(analytic_dense[feat], analytic[feat], atol=1e-11)


def test_analytical_gradients_match_finite_differences_periodic():
    atoms = bulk("Cu", cubic=True)
    rng = np.random.default_rng(3)
    atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)

    kwargs = dict(backend="vesin", bond_weights="fermi", temperature=0.15, cn_max=12.0)
    qgr = QuasiGraph(atoms, geometric_features=DIFFERENTIABLE_FEATURES, **kwargs)
    analytic = qgr.get_geometric_gradients()
    numeric = _numerical_gradients(atoms, DIFFERENTIABLE_FEATURES, **kwargs)

    for feat in DIFFERENTIABLE_FEATURES:
        np.testing.assert_allclose(analytic[feat], numeric[feat], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("atoms", [molecule("CH3OH"), bulk("Au"), fcc111("Cu", size=(2, 2, 3), vacuum=6.0)],
                         ids=["molecule", "primitive", "slab"])
def test_fermi_tapered_weights_match_exactly_between_dense_and_vesin(atoms):
    dense = QuasiGraph(atoms, backend="dense", bond_weights="fermi",
                       geometric_features=SMOOTH_GEOMETRIC_FEATURES).get_dataframe()
    vesin = QuasiGraph(atoms, backend="vesin", bond_weights="fermi",
                       geometric_features=SMOOTH_GEOMETRIC_FEATURES).get_dataframe()
    np.testing.assert_allclose(vesin.to_numpy(), dense.to_numpy(), atol=1e-12, rtol=1e-12)


def test_streaming_chunk_size_featurize_with_generator():
    mols = [molecule("H2O"), molecule("CH3OH"), molecule("NH3"), molecule("CH4"), molecule("C2H6")]

    def gen():
        for m in mols:
            yield m

    eager = featurize(mols, kind="structure", elements=["C", "H", "N", "O"], backend="vesin")
    streamed = featurize(gen(), kind="structure", elements=["C", "H", "N", "O"], backend="vesin", chunk_size=2)
    assert list(streamed.columns) == list(eager.columns)
    np.testing.assert_allclose(streamed.to_numpy(), eager.to_numpy())

    with pytest.raises(ValueError, match="explicit elements"):
        featurize(mols, kind="structure", chunk_size=2)
    with pytest.raises(ValueError, match="explicit nmax"):
        featurize(mols, kind="atoms", chunk_size=2)


def test_atom_features_electronic_channels_end_to_end():
    pytest.importorskip("sklearn")
    from quasigraph import QuasiGraphFeaturizer

    structures = []
    for offset in (0.1, 0.2, 0.3):
        atoms = molecule("H2O")
        atoms.arrays["magmom"] = np.array([1.0 + offset, -0.5, -0.5])
        atoms.arrays["bader"] = np.array([-0.8, 0.4, 0.4])
        structures.append(atoms)

    qgr = QuasiGraph(structures[0], atom_features=["magmom", "bader"])
    df = qgr.get_dataframe()
    assert ["magmom", "bader"] == list(df.columns[-2:])
    np.testing.assert_allclose(df["magmom"].to_numpy(), [1.1, -0.5, -0.5])

    schema = qgr.get_feature_schema("structure", elements=["H", "O"])
    assert len(schema.indices_by(domain=FeatureDomain.ELECTRONIC)) == 2 * 4
    assert schema.names == list(qgr.get_structure_features(elements=["H", "O"]).index)

    # Site environment includes electronic shell stats
    env = qgr.get_site_environment("O", shells=1, elements=["H", "O"])
    assert env["site_magmom"] == pytest.approx(1.1)
    assert env["shell1_magmom_mean"] == pytest.approx(-0.5)
    assert qgr.get_feature_schema("site", shells=1, elements=["H", "O"]).names == list(env.index)

    # Parallel process-pool IPC preserves atom_features arrays
    serial = featurize(structures, kind="structure", atom_features=["magmom", "bader"])
    parallel = featurize(
        structures, kind="structure", atom_features=["magmom", "bader"], n_jobs=2, parallel_backend="processes"
    )
    np.testing.assert_allclose(parallel.to_numpy(), serial.to_numpy())

    # Scikit-learn estimator with atom_features + parameter constraints
    est = QuasiGraphFeaturizer(kind="structure", atom_features=["magmom"]).fit(structures)
    assert est.transform(structures).shape == (3, len(est.feature_schema_))
    assert len(est.feature_schema_.indices_by(domain="electronic")) == 4

    with pytest.raises(KeyError, match="missing_arr"):
        QuasiGraph(structures[0], atom_features=["missing_arr"]).get_dataframe()


def test_2d_ale_pdp_and_chemiscope_export(tmp_path):
    pytest.importorskip("shap")
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import make_pipeline

    from quasigraph import QuasiGraphExplainer, QuasiGraphFeaturizer

    rng = np.random.default_rng(9)
    structures = []
    targets = []
    for _ in range(16):
        atoms = Atoms("Pt2H", positions=[[0, 0, 0], [2.7 + rng.normal(scale=0.1), 0, 0],
                                         [1.35, 1.5 + rng.normal(scale=0.1), 0]])
        atoms.arrays["magmom"] = np.array([0.3 + rng.normal(scale=0.05), 0.3, 0.0])
        structures.append(atoms)
        targets.append(float(atoms.get_distance(0, 1) + atoms.arrays["magmom"][0]))

    pipe = make_pipeline(
        QuasiGraphFeaturizer(kind="site", site="H", shells=1, atom_features=["magmom"], backend="vesin"),
        RandomForestRegressor(n_estimators=15, random_state=0),
    ).fit(structures, np.asarray(targets))

    explainer = QuasiGraphExplainer(pipe, background=structures[:12])
    exp = explainer.explain(structures[:4])
    assert "electronic" in exp.by_domain().columns

    # 2D ALE and 2D PDP
    pdp2 = explainer.pdp_ice(structures, feature=("shell1_dist_mean", "shell1_magmom_mean"),
                             method="pdp", grid_resolution=4)
    ale2 = explainer.pdp_ice(structures, feature=("shell1_dist_mean", "shell1_magmom_mean"),
                             method="ale", grid_resolution=4)
    assert pdp2["average"].shape == (len(pdp2["grid_x"]), len(pdp2["grid_y"]))
    assert ale2["ale"].shape == (len(ale2["grid_x"]), len(ale2["grid_y"]))

    # Chemiscope .json and .json.gz export
    json_path = exp.export_chemiscope(tmp_path / "bundle.json", authors=["Test Author"])
    gz_path = exp.export_chemiscope(tmp_path / "bundle.json.gz", authors=["Test Author"])
    bundle = json.loads(json_path.read_text())
    with gzip.open(gz_path, "rb") as fh:
        bundle_gz = json.loads(fh.read().decode("utf-8"))
    assert bundle == bundle_gz
    assert len(bundle["structures"]) == 4
    assert bundle["properties"]["prediction"]["target"] == "structure"
    assert bundle["properties"]["shap_value"]["target"] == "atom"
    assert len(bundle["properties"]["shap_value"]["values"]) == sum(len(s) for s in structures[:4])
