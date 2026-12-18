import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from quasigraph import CoincidentAtomsWarning, GEOMETRIC_FEATURES, QuasiGraph, featurize, get_feature, neighbors


def test_vesin_single_pass_for_smooth_cn_and_lazy_features(monkeypatch):
    calls = 0
    real_neighbor_pairs = neighbors.neighbor_pairs

    def counting_neighbor_pairs(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_neighbor_pairs(*args, **kwargs)

    monkeypatch.setattr(neighbors, "neighbor_pairs", counting_neighbor_pairs)
    atoms = bulk("Au", cubic=True).repeat(2)

    # Default geometric_features=('CN', 'GCN'): 1 vesin call, CN_smooth not computed, offsets lazy
    qgr_default = QuasiGraph(atoms, backend="vesin")
    assert qgr_default._offsets is None
    _ = qgr_default.get_dataframe()
    assert calls == 1
    assert "CN_smooth" not in qgr_default._geometric_table
    assert qgr_default.offsets == QuasiGraph(atoms, backend="dense").offsets

    # When CN_smooth IS requested: still only 1 vesin call (wider single pass)
    calls = 0
    qgr_smooth = QuasiGraph(atoms, backend="vesin", geometric_features=GEOMETRIC_FEATURES)
    df = qgr_smooth.get_dataframe()
    assert calls == 1
    assert "CN_smooth" in df.columns


def test_vesin_neighbor_pairs_vectors_and_empty_inputs():
    atoms = molecule("H2O")
    i, j, shifts, distances, vectors = neighbors.neighbor_pairs(
        atoms.get_positions(), atoms.cell.complete(), atoms.pbc, cutoff=2.0, return_vectors=True
    )
    assert vectors.shape == (len(i), 3)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), distances, rtol=1e-12)

    ei, ej, es, ed, ev = neighbors.neighbor_pairs(
        np.empty((0, 3)), np.eye(3), [False, False, False], cutoff=2.0, return_vectors=True
    )
    assert len(ei) == len(ej) == len(ed) == 0 and es.shape == (0, 3) and ev.shape == (0, 3)


@pytest.mark.parametrize("backend", ["dense", "vesin"])
@pytest.mark.parametrize("pbc", [False, True])
def test_coincident_atoms_emit_warning(backend, pbc):
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 0]], cell=[10, 10, 10], pbc=pbc)
    with pytest.warns(CoincidentAtomsWarning, match="coincident"):
        QuasiGraph(atoms, backend=backend)


def test_show_bonded_atoms_does_not_break_vector_or_feature_names():
    atoms = molecule("H2O")
    qgr = QuasiGraph(atoms, show_bonded_atoms=True, nmax=5)
    df = qgr.get_dataframe()
    assert "bonded_atoms" in df.columns
    assert df["bonded_atoms"].iloc[3:].tolist() == [[], []]

    vec = qgr.get_vector()
    names = qgr.get_feature_names()
    assert vec.dtype == float
    assert len(vec) == len(names) == 5 * 6
    assert all("bonded_atoms" not in name for name in names)


def test_pad_value_nan_for_atoms_vectors():
    qgr = QuasiGraph(molecule("H2O"), nmax=5, pad_value=np.nan)
    vec = qgr.get_vector()
    assert np.isnan(vec[3 * 6:]).all()
    assert not np.isnan(vec[:3 * 6]).any()

    df = featurize([molecule("H2O"), molecule("CH3OH")], kind="atoms", pad_value=np.nan)
    assert np.isnan(df.iloc[0, 3 * 6:].to_numpy()).all()
    assert not np.isnan(df.iloc[1].to_numpy()).any()


def test_nan_policy_in_structure_and_site_features():
    # Ar has NaN for en_pauling; Pt has a finite value
    pt_en = get_feature("Pt", "en_pauling")
    atoms = Atoms("ArPt", positions=[[0, 0, 0], [2.5, 0, 0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qgr = QuasiGraph(atoms, tolerance=0.5)
        prop = qgr.get_structure_features(nan_policy="propagate")
        omit = qgr.get_structure_features(nan_policy="omit")
        assert np.isnan(prop["en_pauling_mean"])
        assert omit["en_pauling_mean"] == pytest.approx(pt_en)

        # Site environment around Pt has Ar in shell 1
        env_omit = qgr.get_site_environment("Pt", shells=1, nan_policy="omit")
        env_prop = qgr.get_site_environment("Pt", shells=1, nan_policy="propagate")
        assert np.isnan(env_omit["shell1_en_pauling_mean"])
        assert np.isnan(env_prop["shell1_en_pauling_mean"])

    # Site environment where shell 1 has both a finite atom (Pt) and a NaN atom (Ar)
    atoms3 = Atoms("Pt2Ar", positions=[[0, 0, 0], [2.5, 0, 0], [-2.5, 0, 0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qgr3 = QuasiGraph(atoms3, tolerance=0.5)
        assert qgr3.get_site_environment(0, shells=1, nan_policy="omit")["shell1_en_pauling_mean"] == pytest.approx(pt_en)
        assert np.isnan(qgr3.get_site_environment(0, shells=1, nan_policy="propagate")["shell1_en_pauling_mean"])

    with pytest.raises(ValueError, match="nan_policy"):
        qgr.get_structure_features(nan_policy="drop")  # type: ignore[arg-type]


def test_batch_parallel_backends_and_lightweight_ipc():
    structures = [molecule("H2O"), molecule("CH3OH"), molecule("NH3")]
    for idx, atoms in enumerate(structures):
        atoms.info["unpicklable_or_heavy"] = {"frame": idx, "blob": np.zeros(100)}
    serial = featurize(structures, kind="structure", backend="vesin")
    threaded = featurize(structures, kind="structure", backend="vesin", n_jobs=2, parallel_backend="threads")
    processed = featurize(structures, kind="structure", backend="vesin", n_jobs=2, parallel_backend="processes")

    np.testing.assert_allclose(threaded.to_numpy(), serial.to_numpy())
    np.testing.assert_allclose(processed.to_numpy(), serial.to_numpy())

    with pytest.raises(ValueError, match="n_jobs"):
        featurize(structures, n_jobs=0)
    with pytest.raises(ValueError, match="parallel_backend"):
        featurize(structures, parallel_backend="ray")  # type: ignore[arg-type]


def test_sklearn_featurizer_hardening():
    pytest.importorskip("sklearn")
    from sklearn.exceptions import NotFittedError

    from quasigraph import QuasiGraphFeaturizer

    unfitted = QuasiGraphFeaturizer()
    with pytest.raises(NotFittedError):
        unfitted.transform([molecule("H2O")])
    with pytest.raises(NotFittedError):
        unfitted.get_feature_names_out()

    # Analytical feature_names_out_ matches actual output and handles empty transform
    featurizer = QuasiGraphFeaturizer(kind="structure", handle_unknown_elements="warn").fit([molecule("H2O")])
    assert featurizer.transform([]).shape == (0, featurizer.n_features_out_)

    # Unseen element policies: warn / error / ignore
    with pytest.warns(UserWarning, match="Unseen elements.*'C'"):
        featurizer.transform([molecule("CH3OH")])

    strict = QuasiGraphFeaturizer(kind="structure", handle_unknown_elements="error").fit([molecule("H2O")])
    with pytest.raises(ValueError, match="Unseen elements.*'C'"):
        strict.transform([molecule("CH3OH")])

    quiet = QuasiGraphFeaturizer(kind="structure", handle_unknown_elements="ignore").fit([molecule("H2O")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert quiet.transform([molecule("CH3OH")]).shape == (1, quiet.n_features_out_)

    # pad_value=np.nan works via estimator
    atoms_est = QuasiGraphFeaturizer(kind="atoms", pad_value=np.nan).fit([molecule("H2O"), molecule("CH3OH")])
    X = atoms_est.transform([molecule("H2O")])
    assert np.isnan(X[0, 3 * 6:]).all()
