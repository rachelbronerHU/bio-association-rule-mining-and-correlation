"""Synthetic checks for biopsy scoring and train-only feature learning; no clinical data."""
from copy import deepcopy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import compare_predictions as cp
import run_cellcharter_varrone as cellcharter
import run_cellular_neighborhoods_schurch as neighborhoods
import run_trimnn_yu as triangles


def images():
    return pd.DataFrame({"FOV": ["a", "b", "h"], "biopsy": ["A", "B", "H"], "Biopsy": ["A", "B", "H"],
                         "PatientID": ["A", "B", "H"], "side": [0, 1, 1]})


def comparison_input():
    people = [f"p{i}" for i in range(6)]
    names = [f"{person}_{i}" for person in people for i in range(2)]
    fovs = pd.DataFrame({"FOV": names, "Biopsy": names,
                         "PatientID": np.repeat(people, 2), "Biopsy_ID": range(12),
                         "Outcome": ["Responder"] * 6 + ["Non-responder"] * 6})
    cells = pd.DataFrame({"fov": names, "cell type": ["T"] * 6 + ["B"] * 6})
    prediction = dict(target="Outcome", value=None, positive="Responder", controls=False,
                      only_biopsies_with_muscle_and_epithelium=False, without_muscle=True)
    return cells, fovs, prediction


def test_group_counts_weight_groups_equally():
    actual = pd.Series([1, 1, 0, 0, 0, 0])
    predicted = pd.Series([1, 1, 0, 1, 1, 1])
    score = cp.group_counts(actual, predicted, "Responder", "Non-responder")
    assert (score["positive_correct"], score["positive_total"]) == (2, 2)
    assert (score["negative_correct"], score["negative_total"]) == (1, 4)
    assert score["balanced_accuracy"] == 62.5
    assert cp.balanced_accuracy(actual, predicted) == 62.5


def test_rules_ignore_held_out_only_rules_and_use_training_conviction_cap():
    rules = pd.DataFrame({
        "FOV": ["a", "b", "h", "h"], "Rule": ["shared", "shared", "shared", "held-out-only"],
        "Kind": ["attracts"] * 4, "len_ant": [1] * 4, "len_con": [1] * 4,
        "Conviction": [3.0, np.inf, 1000.0, 2000.0],
    })
    with patch.object(cp.ps, "RULE_FEATURE", "mean conviction"), \
         patch.object(cp.ps, "RULE_MIN_PREVALENCE", 0):
        table = cp.rule_features(rules, images(), ("A", "B"))
    assert list(table.columns) == ["shared"]
    assert table.loc["B", "shared"] == 3
    assert table.loc["H", "shared"] == 1000
    # Both training people have this rule; its training prevalence is 100%, not 2/3.
    with patch.object(cp.ps, "RULE_FEATURE", "share of FOVs"), \
         patch.object(cp.ps, "RULE_MIN_PREVALENCE", 0.9):
        assert "shared" in cp.rule_features(rules, images(), ("A", "B"))


def test_triangle_selection_ignores_a_large_held_out_count():
    found = pd.DataFrame({"FOV": ["a", "a", "b", "b", "h", "h"],
                          "motif": ["A&B&C", "X&Y&Z"] * 3,
                          "occurrence": [10, 0, 20, 0, 0, 1000000]})
    with patch.object(triangles, "TOP_MOTIFS", 1):
        table = triangles.features(found, images(), ("A", "B"))
    assert list(table.columns) == ["A&B&C"]


def test_neighborhood_training_is_unchanged_when_held_out_windows_change():
    prepared = pd.DataFrame({"FOV": np.repeat(["a", "b", "h"], 8),
                             "cell_ID": list(range(8)) * 3,
                             "T": [1, 2, 3, 4, 5, 6, 7, 8] * 3,
                             "B": [9, 8, 7, 6, 5, 4, 3, 2] * 3})
    with patch.object(neighborhoods, "N_NEIGHBORHOODS", 2):
        first = neighborhoods.features(prepared, images(), ("A", "B"))
        prepared.loc[prepared["FOV"] == "h", ["T", "B"]] *= 10000
        second = neighborhoods.features(prepared, images(), ("A", "B"))
    pd.testing.assert_frame_equal(first.loc[["A", "B"]], second.loc[["A", "B"]])


def test_outer_biopsy_outcome_cannot_select_its_own_prediction():
    people = pd.Index([f"p{i}" for i in range(8)])
    side = pd.Series([0, 0, 0, 0, 1, 1, 1, 1], index=people)
    table = pd.DataFrame({"feature": [-4, -3, -2, -1, 1, 2, 3, 4]}, index=people)
    builder = lambda train: table
    groups = pd.Series(people, index=people)
    first, _ = cp.cross_validated_predictions(builder, side, groups)
    changed = side.copy()
    changed["p0"] = 1
    second, _ = cp.cross_validated_predictions(builder, changed, groups)
    assert first["p0"] == second["p0"]


def test_permutation_test_calls_prediction_again_for_every_shuffle():
    actual = pd.Series([0, 0, 1, 1])
    shuffles = [pd.Series([1, 0, 1, 0]), pd.Series([1, 1, 0, 0])]
    seen = []
    def retrain(labels):
        seen.append(labels.copy())
        return labels.copy()
    # A procedure that also predicts every shuffle perfectly must have p=1.
    assert cp.permutation_p_value(actual, actual, shuffles, retrain) == 1
    assert len(seen) == len(shuffles)


def test_fixed_lasso_handles_a_missing_held_out_value():
    people = pd.Index([f"p{i}" for i in range(8)])
    side = pd.Series([0, 0, 0, 0, 1, 1, 1, 1], index=people)
    table = pd.DataFrame({"signal": [-4., -3, -2, -1, 1, 2, 3, 4],
                          "sometimes_missing": [0., 1, 0, 1, 0, 1, 0, np.nan]}, index=people)
    assert cp.predict_biopsies(table, people[:-1], side, people[-1:]).iloc[0] >= 0.5


def test_missing_enrichment_scores_keep_the_biopsy_in_evaluation():
    found = pd.DataFrame({"FOV": ["a", "b", "h"], "center": ["T"] * 3,
                          "neighbor": ["B"] * 3, "zscore": [1., 2., np.nan]})
    with patch.object(cp, "read_output", return_value=found):
        builder = cp.feature_builder("squidpy", None, images(), None)
    table = builder(("A", "B"))
    assert list(table.index) == ["A", "B", "H"]
    assert table.loc["H"].isna().all()
    assert 0 <= cp.predict_biopsies(table, pd.Index(["A", "B"]), cp.common.biopsy_labels(images()),
                                  pd.Index(["H"])).iloc[0] <= 1


def test_synthetic_comparison_writes_group_counts_and_biopsy_names():
    # Two biopsies per person remain two predictions, with their person held out together.
    cells, fovs, prediction = comparison_input()
    saved = {}
    def capture(frame, path, index=False):
        saved[path] = frame.copy()
    with patch.object(cp.ps, "load_fovs", return_value=(cells, fovs)), \
         patch.object(cp.common, "PREDICTIONS", [prediction]), \
         patch.object(cp.common, "output_path", side_effect=lambda name: name), \
         patch.object(pd.DataFrame, "to_csv", capture):
        scores = cp.run(["composition"], permutations=1)
    row = scores.iloc[0]
    assert row["positive_group"] == "Responder"
    assert (row["positive_correct"], row["positive_total"]) == (6, 6)
    assert (row["negative_correct"], row["negative_total"]) == (6, 6)
    assert row["balanced_accuracy"] == 100
    assert 0 < row["balanced_accuracy_p"] <= 1
    prefix = "prediction_composition_outcome_no_muscle"
    found = saved[f"{prefix}_biopsies"]
    assert found["biopsy"].nunique() == 12
    assert found["PatientID"].nunique() == 6
    assert found["correct"].all()
    assert found["actual_group"].equals(found["predicted_group"])
    assert row["auc"] == 100


def test_completed_results_survive_failure_and_separate_method_runs():
    cells, fovs, prediction = comparison_input()
    saved = {}
    def capture(frame, path, index=False):
        saved[path] = frame.copy()
    original_builder = cp.feature_builder
    def fail_second(method, *args):
        if method == "squidpy":
            raise RuntimeError("Synthetic failure after the first method")
        return original_builder(method, *args)
    found = pd.DataFrame({"FOV": fovs["FOV"], "center": "T", "neighbor": "B",
                          "zscore": [1.] * 6 + [-1.] * 6})
    with patch.object(cp.ps, "load_fovs", return_value=(cells, fovs)), \
         patch.object(cp.common, "PREDICTIONS", [prediction]), \
         patch.object(cp.common, "output_path", side_effect=lambda name: name), \
         patch.object(pd.DataFrame, "to_csv", capture):
        with patch.object(cp, "feature_builder", side_effect=fail_second), \
             pytest.raises(RuntimeError, match="Synthetic failure"):
            cp.run(["composition", "squidpy"])
        first_path = "prediction_composition_outcome_no_muscle_scores"
        completed = saved[first_path].copy()
        assert len(saved) == 3
        with patch.object(cp, "read_output", return_value=found):
            cp.run(["squidpy"])
    pd.testing.assert_frame_equal(saved[first_path], completed)
    assert len(saved) == 6
    assert "prediction_squidpy_outcome_no_muscle_scores" in saved


def test_base_results_are_saved_before_optional_permutation_testing():
    cells, fovs, prediction = comparison_input()
    saved = {}
    def capture(frame, path, index=False):
        saved[path] = frame.copy()
    with patch.object(cp.ps, "load_fovs", return_value=(cells, fovs)), \
         patch.object(cp.common, "PREDICTIONS", [prediction]), \
         patch.object(cp.common, "output_path", side_effect=lambda name: name), \
         patch.object(pd.DataFrame, "to_csv", capture), \
         patch.object(cp, "permutation_p_value", side_effect=RuntimeError("Synthetic permutation failure")), \
         pytest.raises(RuntimeError, match="Synthetic permutation failure"):
        cp.run(["composition"], permutations=1)
    score = saved["prediction_composition_outcome_no_muscle_scores"].iloc[0]
    assert score["balanced_accuracy"] == 100
    assert "balanced_accuracy_p" not in score.index


def test_configured_rules_use_both_kinds_mean_lift_and_training_prevalence():
    biopsies = [f"b{i}" for i in range(10)] + ["heldout"]
    fovs = pd.DataFrame({"FOV": biopsies, "Biopsy": biopsies, "biopsy": biopsies})
    rules = pd.DataFrame({
        "FOV": biopsies[:3] * 2 + biopsies[:2] + ["heldout"],
        "Rule": ["attraction"] * 3 + ["high-order avoidance"] * 3 + ["rare"] * 2 + ["heldout-only"],
        "Kind": ["attracts"] * 3 + ["avoids"] * 3 + ["attracts"] * 3,
        "len_ant": [1] * 3 + [2] * 3 + [1] * 3, "len_con": [1] * 9,
        "Lift": [2., 3., 4., 0.2, 0.3, 0.4, 5., 5., 99.],
    })
    builder = cp.feature_builder("rules", None, fovs, rules)
    table = builder(tuple(biopsies[:10]))
    assert set(table.columns) == {"attraction", "high-order avoidance"}
    assert table.loc["b0", "attraction"] == 2
    assert table.loc["b0", "high-order avoidance"] == 0.2
    assert table.loc["b9", "attraction"] == 1
    # A changed method constant is respected without editing the prediction engine.
    with patch.object(cp.ps, "RULE_MIN_PREVALENCE", 0.2):
        assert "rare" in builder(tuple(biopsies[:10]))


def test_squidpy_keeps_distinct_ordered_pair_scores():
    found = pd.DataFrame({"FOV": ["a", "a", "b", "b", "h", "h"],
                          "center": ["T", "B"] * 3, "neighbor": ["B", "T"] * 3,
                          "zscore": [2., 5.] * 3})
    with patch.object(cp, "read_output", return_value=found):
        builder = cp.feature_builder("squidpy", None, images(), None)
    table = builder(("A", "B"))
    assert table.loc["A", "T -> B"] == 2
    assert table.loc["A", "B -> T"] == 5


def repeated_biopsies():
    biopsies = pd.Index([f"p{person}_b{biopsy}" for person in range(6) for biopsy in range(2)])
    people = pd.Series(np.repeat([f"p{i}" for i in range(6)], 2), index=biopsies)
    side = pd.Series([0, 1] * 6, index=biopsies)
    return side, people


def test_comparison_keeps_different_biopsy_outcomes_from_one_person():
    side, people = repeated_biopsies()
    fovs = pd.DataFrame({"FOV": side.index, "Biopsy": side.index, "PatientID": people.to_numpy(),
                         "Biopsy_ID": range(len(side)), "Outcome": np.where(side, "Responder", "Non-responder")})
    cells = pd.DataFrame({"fov": side.index, "cell type": "T"})
    prediction = dict(target="Outcome", value=None, positive="Responder", controls=False,
                      only_biopsies_with_muscle_and_epithelium=False, without_muscle=True)
    _, selected = cp.common.prediction_data(prediction, cells, fovs)
    pd.testing.assert_series_equal(cp.common.biopsy_labels(selected), side, check_names=False)
    pd.testing.assert_series_equal(cp.common.biopsy_people(selected), people, check_names=False)


def test_fixed_lasso_fits_features_once_per_person_without_inner_folds():
    side, people = repeated_biopsies()
    table = side.rename("signal").to_frame()
    seen = []
    def builder(train):
        seen.append(train)
        for person in people.unique():
            members = set(people.index[people == person])
            assert not (members & set(train)) or members <= set(train)
        return table
    chances, _ = cp.cross_validated_predictions(builder, side, people)
    assert len(seen) == people.nunique()
    assert chances.notna().all()


def test_original_prediction_holds_out_people_and_keeps_separate_biopsy_labels():
    side, people = repeated_biopsies()
    fovs = pd.DataFrame({"FOV": range(len(side)), "Biopsy": side.index,
                         "PatientID": people.to_numpy(), "side": side.to_numpy()})
    labels, groups = cp.ps.labels(fovs, "biopsy")
    pd.testing.assert_series_equal(labels, side, check_names=False)
    pd.testing.assert_series_equal(groups, people, check_names=False)
    fov_labels, fov_groups = cp.ps.labels(fovs, "FOV")
    for train, test in cp.ps.person_folds(fov_labels, fov_groups):
        assert set(fov_groups.loc[train]).isdisjoint(fov_groups.loc[test])

    table = pd.DataFrame({"row": np.arange(len(side))}, index=side.index)
    class CheckSplit:
        def fit(self, values, labels):
            self.training_people = set(people.iloc[values[:, 0].astype(int)])
            return self
        def predict_proba(self, values):
            assert self.training_people.isdisjoint(people.iloc[values[:, 0].astype(int)])
            return np.tile([0.4, 0.6], (len(values), 1))
    with patch.object(cp.ps, "new_model", side_effect=lambda model, table: CheckSplit()):
        score = cp.ps.score(table, labels, groups, cp.ps.MODEL)
    assert score["n_positive"] == score["n_negative"] == 6


def test_permutation_preserves_person_blocks_and_group_sizes():
    people = pd.Series(["a", "a", "b", "b", "c", "d"], index=list("ABCDEF"))
    side = pd.Series([0, 0, 1, 1, 0, 1], index=people.index)
    for seed in range(10):
        shuffled = cp.ps.shuffled_labels(side, people, np.random.default_rng(seed))
        assert shuffled["A"] == shuffled["B"]
        assert shuffled["C"] == shuffled["D"]
        assert shuffled.sum() == side.sum()


def test_original_rule_grid_refits_filters_inside_each_person_fold():
    side, people = repeated_biopsies()
    fovs = pd.DataFrame({"FOV": side.index, "Biopsy": side.index,
                         "PatientID": people.to_numpy(), "side": side.to_numpy(), "Biopsy_ID": np.nan})
    cells = pd.DataFrame({"fov": side.index, "cell type": "Paneth", "population": "Epithel"})
    rules = pd.DataFrame({"FOV": side.index, "Rule": "shared", "Kind": "attracts",
                          "len_ant": 1, "len_con": 1, "Conviction": np.arange(len(side)) + 2.0})
    with patch.object(cp.ps, "RULE_SETS", {"Attraction, pairwise": (["attracts"], True)}), \
         patch.object(cp.ps, "RULE_SET", "Attraction, pairwise"), \
         patch.object(cp.ps, "RULE_FEATURE", "mean conviction"), \
         patch.object(cp.ps, "RULE_MIN_PREVALENCE", 0):
        tables = list(cp.ps.all_tables(rules, cells, fovs, "biopsy"))
    assert sum(rule_input is not None for _, _, rule_input in tables) == 1
    _, table, rule_input = tables[-1]
    with patch.object(cp.ps, "rule_table", wraps=cp.ps.rule_table) as rebuilt:
        score, weights = cp.ps.run_one(table, side, people, cp.ps.MODEL, rule_input)
    assert rebuilt.call_count == people.nunique()
    for call in rebuilt.call_args_list:
        train = call.kwargs["train"]
        for person in people.unique():
            members = set(people.index[people == person])
            assert not (members & set(train)) or members <= set(train)
    assert score["n_positive"] == score["n_negative"] == 6


class MarkerData:
    """Small AnnData test double for checking which biopsies reach author APIs."""
    def __init__(self, obs, values):
        self.obs, self.X, self.obsm = obs, values, {}
    def __getitem__(self, mask):
        result = MarkerData(self.obs.loc[np.asarray(mask)].copy(), self.X[np.asarray(mask)])
        result.obsm = {key: value[np.asarray(mask)] for key, value in self.obsm.items()}
        return result
    def copy(self):
        return deepcopy(self)


@pytest.mark.parametrize("cuda_available", [False, True])
def test_cellcharter_encoder_and_niches_fit_only_training_biopsies(cuda_available):
    data = MarkerData(pd.DataFrame({"FOV": ["a", "b", "h"]}), np.array([[1.], [2.], [999.]]))
    fitted = []
    class Encoder:
        def __init__(self, training, **kwargs):
            fitted.append(("encoder", training.obs["FOV"].tolist()))
            self.model = SimpleNamespace(eval=lambda: None)
        def train(self, **kwargs):
            assert kwargs == cellcharter.TRVAE_TRAIN_PARAMS
        def get_latent(self, values, dataset, mean=False):
            assert mean
            return values
    class Niches:
        def __init__(self, **kwargs):
            assert kwargs["n_clusters"] == cellcharter.CLUSTER_COUNTS
            assert kwargs["max_runs"] == cellcharter.CLUSTER_MAX_RUNS
            assert kwargs["convergence_tol"] == cellcharter.CLUSTER_CONVERGENCE_TOL
            assert kwargs["model_params"]["trainer_params"] == {
                "accelerator": "gpu" if cuda_available else "cpu", "devices": 1}
        def fit(self, training):
            fitted.append(("niches", training.obs["FOV"].tolist()))
        def predict(self, all_cells):
            return [0, 1, 1]
    def aggregate(data, **kwargs):
        assert kwargs == {"n_layers": cellcharter.NEIGHBOR_LAYERS,
                          "aggregations": cellcharter.NEIGHBOR_AGGREGATION,
                          "use_rep": "X_trVAE", "sample_key": "FOV"}
        data.obsm["X_cellcharter"] = data.obsm["X_trVAE"]
    api = SimpleNamespace(tl=SimpleNamespace(TRVAE=Encoder, ClusterAutoK=Niches),
                          gr=SimpleNamespace(aggregate_neighbors=aggregate))
    torch = SimpleNamespace(manual_seed=lambda seed: None,
                            cuda=SimpleNamespace(is_available=lambda: cuda_available))
    with patch.dict(sys.modules, {"cellcharter": api, "torch": torch}), \
         patch.object(cellcharter, "CLUSTER_COUNTS", (3, 6)), \
         patch.object(cellcharter, "CLUSTER_MAX_RUNS", 4), \
         patch.object(cellcharter, "CLUSTER_CONVERGENCE_TOL", 0.02), \
         patch.object(cellcharter, "NEIGHBOR_LAYERS", 2), \
         patch.object(cellcharter, "TRVAE_TRAIN_PARAMS", {"n_epochs": 37}):
        result = cellcharter.features(data, images(), ("A", "B"))
    assert fitted == [("encoder", ["a", "b"]), ("niches", ["a", "b"])]
    assert result.loc["A", 0] == 1
    assert result.loc["H", 1] == 1
