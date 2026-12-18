import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule

from quasigraph import (
    ALL_GEOMETRIC_FEATURES,
    ANGULAR_GEOMETRIC_FEATURES,
    FeatureDomain,
    FeatureSchema,
    GEOMETRIC_FEATURES,
    QuasiGraph,
    SMOOTH_GEOMETRIC_FEATURES,
    featurize,
    get_feature,
    register_chemical_feature,
)
from quasigraph.elements import AVAILABLE_FEATURES, FEATURE_FUNCTIONS


def test_legacy_geometric_features_constant_is_unchanged():
    assert GEOMETRIC_FEATURES == [
        "CN", "GCN", "CN_smooth", "bond_mean", "bond_min", "bond_max", "bond_std", "bond_strain"
    ]
    assert set(GEOMETRIC_FEATURES).issubset(ALL_GEOMETRIC_FEATURES)
    assert set(SMOOTH_GEOMETRIC_FEATURES).issubset(ALL_GEOMETRIC_FEATURES)
    assert set(ANGULAR_GEOMETRIC_FEATURES).issubset(ALL_GEOMETRIC_FEATURES)


def test_feature_schema_matches_all_representations_and_roundtrips_json():
    atoms = molecule("CH3OH")
    qgr = QuasiGraph(atoms, geometric_features=["CN", "GCN", "q4", "q6"], nmax=8)

    # atoms kind
    schema_atoms = qgr.get_feature_schema("atoms")
    assert schema_atoms.names == qgr.get_feature_names()
    assert len(schema_atoms.indices_by(domain=FeatureDomain.ANGULAR)) == 8 * 2
    assert len(schema_atoms.indices_by(atom_index=0)) == 8

    # structure kind
    struct = qgr.get_structure_features(elements=["C", "H", "O"])
    schema_struct = qgr.get_feature_schema("structure", elements=["C", "H", "O"])
    assert schema_struct.names == list(struct.index)
    assert len(schema_struct.indices_by(domain="compositional")) == 3
    assert set(schema_struct.group_by("domain")) == {
        "topological", "compositional", "chemical", "geometric", "angular"
    }

    # site kind
    env = qgr.get_site_environment("O", shells=2, elements=["C", "H", "O"])
    schema_site = qgr.get_feature_schema("site", shells=2, elements=["C", "H", "O"])
    assert schema_site.names == list(env.index)
    assert set(schema_site.group_by("shell")) == {0, 1, 2}

    # JSON roundtrip
    restored = FeatureSchema.from_json(schema_site.to_json())
    assert restored == schema_site


def test_featurizer_exposes_feature_schema():
    pytest.importorskip("sklearn")
    from quasigraph import QuasiGraphFeaturizer

    featurizer = QuasiGraphFeaturizer(
        kind="site",
        site="O",
        shells=2,
        geometric_features=["CN_smooth", "GCN_smooth", "angle_mean", "q6"],
    ).fit([molecule("H2O"), molecule("CH3OH")])
    assert isinstance(featurizer.feature_schema_, FeatureSchema)
    assert featurizer.feature_schema_.names == list(featurizer.get_feature_names_out())
    X = featurizer.transform([molecule("H2O")])
    assert X.shape == (1, len(featurizer.feature_schema_))


@pytest.mark.parametrize("backend", ["dense", "vesin"])
def test_smooth_features_match_hard_at_zero_temperature(backend):
    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=6.0)
    qgr = QuasiGraph(atoms, backend=backend, temperature=0.0, geometric_features=ALL_GEOMETRIC_FEATURES)
    df = qgr.get_dataframe()
    np.testing.assert_allclose(df["CN_smooth"], df["CN"], atol=1e-12)
    np.testing.assert_allclose(df["GCN_smooth"], df["GCN"], atol=1e-12)
    np.testing.assert_allclose(df["bond_mean_smooth"], df["bond_mean"], atol=1e-12)
    np.testing.assert_allclose(df["bond_strain_smooth"], df["bond_strain"], atol=1e-12)


@pytest.mark.parametrize("atoms", [molecule("CH3OH"), bulk("Au"), fcc111("Cu", size=(2, 2, 3), vacuum=6.0)],
                         ids=["molecule", "primitive", "slab"])
def test_all_extended_features_agree_between_dense_and_vesin(atoms):
    dense = QuasiGraph(atoms, backend="dense", geometric_features=ALL_GEOMETRIC_FEATURES).get_dataframe()
    vesin = QuasiGraph(atoms, backend="vesin", geometric_features=ALL_GEOMETRIC_FEATURES).get_dataframe()
    exact_cols = [c for c in dense.columns if c not in SMOOTH_GEOMETRIC_FEATURES]
    np.testing.assert_allclose(vesin[exact_cols].to_numpy(dtype=float), dense[exact_cols].to_numpy(dtype=float),
                               rtol=1e-12, atol=1e-12)
    for col in SMOOTH_GEOMETRIC_FEATURES:
        np.testing.assert_allclose(vesin[col], dense[col], atol=1e-6)


def test_steinhardt_q4_q6_distinguish_fcc_vs_hcp_and_are_rotation_invariant():
    fcc = bulk("Au")
    hcp = bulk("Ti", "hcp", a=2.95, c=2.95 * np.sqrt(8.0 / 3.0))

    df_fcc = QuasiGraph(fcc, backend="vesin", geometric_features=["CN", "GCN", "q4", "q6"]).get_dataframe()
    df_hcp = QuasiGraph(hcp, backend="vesin", geometric_features=["CN", "GCN", "q4", "q6"]).get_dataframe()

    # Both have CN=12, GCN=12 (degenerate in 2-body)
    assert df_fcc["CN"].iloc[0] == df_hcp["CN"].iloc[0] == 12
    assert df_fcc["GCN"].iloc[0] == pytest.approx(df_hcp["GCN"].iloc[0])

    # Textbook Steinhardt values cleanly separate fcc and hcp
    assert df_fcc["q4"].iloc[0] == pytest.approx(0.19094065, abs=1e-5)
    assert df_fcc["q6"].iloc[0] == pytest.approx(0.57452426, abs=1e-5)
    assert df_hcp["q4"].iloc[0] == pytest.approx(0.09722222, abs=1e-5)
    assert df_hcp["q6"].iloc[0] == pytest.approx(0.48476168, abs=1e-5)

    # Rotation invariance on methane + tetrahedral angle check
    ch4 = molecule("CH4")
    df_orig = QuasiGraph(ch4, backend="vesin", geometric_features=ANGULAR_GEOMETRIC_FEATURES).get_dataframe()
    assert df_orig["angle_mean"].iloc[0] == pytest.approx(109.47122, abs=0.05)
    assert df_orig["angle_std"].iloc[0] == pytest.approx(0.0, abs=0.05)

    ch4_rot = ch4.copy()
    ch4_rot.rotate(37.0, "x")
    ch4_rot.rotate(53.0, "z")
    df_rot = QuasiGraph(ch4_rot, backend="vesin", geometric_features=ANGULAR_GEOMETRIC_FEATURES).get_dataframe()
    np.testing.assert_allclose(df_rot.to_numpy(), df_orig.to_numpy(), atol=1e-12)


def test_angles_and_steinhardt_distinguish_tetrahedral_vs_square_planar():
    tet = Atoms(
        "PtH4",
        positions=[[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
    )
    sq = Atoms(
        "PtH4",
        positions=[[0, 0, 0], [np.sqrt(3), 0, 0], [-np.sqrt(3), 0, 0], [0, np.sqrt(3), 0], [0, -np.sqrt(3), 0]],
    )
    df_tet = QuasiGraph(tet, geometric_features=["CN", "bond_mean", *ANGULAR_GEOMETRIC_FEATURES]).get_dataframe()
    df_sq = QuasiGraph(sq, geometric_features=["CN", "bond_mean", *ANGULAR_GEOMETRIC_FEATURES]).get_dataframe()

    assert df_tet["CN"].iloc[0] == df_sq["CN"].iloc[0] == 4
    assert df_tet["bond_mean"].iloc[0] == pytest.approx(df_sq["bond_mean"].iloc[0])
    assert df_tet["angle_mean"].iloc[0] == pytest.approx(109.47122, abs=1e-4)
    assert df_sq["angle_mean"].iloc[0] == pytest.approx(120.0, abs=1e-4)
    assert df_sq["angle_std"].iloc[0] > 30.0
    assert abs(df_tet["q4"].iloc[0] - df_sq["q4"].iloc[0]) > 0.2


def test_pair_cutoffs_and_econ_bond_weights():
    # Two O atoms 1.5 A apart and one Ti atom 2.0 A from both
    atoms = Atoms("TiO2", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.25, 1.3, 0.0]])
    # Forbid O-O bonding via pair_cutoffs
    for backend in ("dense", "vesin"):
        qgr = QuasiGraph(atoms, backend=backend, pair_cutoffs={("O", "O"): 0.0, ("Ti", "O"): 2.2})
        assert qgr.cn.tolist() == [2, 1, 1]

    # Hoppe ECoN on ideal bulk fcc Au (12 first-NN + small 6 second-NN tail => ~12.0192), dense == vesin
    au = bulk("Au")
    df_d = QuasiGraph(au, backend="dense", bond_weights="econ",
                      geometric_features=SMOOTH_GEOMETRIC_FEATURES).get_dataframe()
    df_v = QuasiGraph(au, backend="vesin", bond_weights="econ",
                      geometric_features=SMOOTH_GEOMETRIC_FEATURES).get_dataframe()
    assert df_v["CN_smooth"].iloc[0] == pytest.approx(12.01922, abs=1e-4)
    assert df_v["GCN_smooth"].iloc[0] == pytest.approx(12.01922, abs=1e-4)
    np.testing.assert_allclose(df_v.to_numpy(), df_d.to_numpy(), atol=1e-10)


def test_d_electrons_and_custom_chemical_feature_registration():
    assert get_feature("Pt", "d_electrons") == 9.0
    assert get_feature("Fe", "d_electrons") == 6.0
    assert get_feature("O", "d_electrons") == 0.0

    qgr = QuasiGraph(molecule("H2O"), chemical_features=["VEC", "d_electrons"])
    assert qgr.get_dataframe()["d_electrons"].tolist() == [0.0, 0.0, 0.0]

    try:
        register_chemical_feature("test_custom_dband", {"H": -1.0, "O": -4.0})
        df = QuasiGraph(molecule("H2O"), chemical_features=["test_custom_dband"]).get_dataframe()
        assert df["test_custom_dband"].tolist() == [-4.0, -1.0, -1.0]
    finally:
        FEATURE_FUNCTIONS.pop("test_custom_dband", None)
        if "test_custom_dband" in AVAILABLE_FEATURES:
            AVAILABLE_FEATURES.remove("test_custom_dband")
        get_feature.cache_clear()


def test_site_weighted_structure_pooling():
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=6.0)
    qgr = QuasiGraph(slab, backend="vesin")
    uniform = qgr.get_structure_features()
    surface = qgr.get_structure_features(site_weights="surface")

    assert uniform["CN_mean"] == pytest.approx(10.0)
    assert surface["CN_mean"] == pytest.approx(9.0)
    assert surface["CN_std"] == pytest.approx(0.0)
    assert surface["CN_min"] == pytest.approx(9.0)
    assert surface["CN_max"] == pytest.approx(9.0)

    # Custom weights selecting only atom 0
    weights = np.zeros(len(slab))
    weights[0] = 1.0
    single = qgr.get_structure_features(site_weights=weights)
    assert single["CN_mean"] == pytest.approx(float(qgr.cn[0]))

    with pytest.raises(ValueError, match="Unknown site_weights"):
        qgr.get_structure_features(site_weights="invalid")


def test_to_graph_dict_matches_across_backends():
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=6.0)
    gd = QuasiGraph(slab, backend="dense").to_graph_dict()
    gv = QuasiGraph(slab, backend="vesin").to_graph_dict()
    assert set(gd) == {"x", "edge_index", "edge_attr", "edge_shift", "edge_vec", "pos", "z", "cell"}
    for key in gd:
        np.testing.assert_allclose(gv[key], gd[key], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(gv["edge_vec"], axis=1), gv["edge_attr"][:, 0], rtol=1e-12)


def test_batch_cache_dir_reuses_cached_entries(tmp_path, monkeypatch):
    structures = [molecule("H2O"), molecule("CH3OH")]
    first = featurize(structures, kind="structure", backend="vesin", cache_dir=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 2

    def fail_if_recomputed(*args, **kwargs):
        raise AssertionError("Should have loaded from cache")

    import quasigraph.batch as batch_mod
    monkeypatch.setattr(batch_mod, "_featurize_atoms", fail_if_recomputed)
    second = featurize(structures, kind="structure", backend="vesin", cache_dir=tmp_path)
    np.testing.assert_allclose(second.to_numpy(), first.to_numpy())
    assert list(second.columns) == list(first.columns)
