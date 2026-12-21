"""Synthetic checks for biopsy scoring and train-only feature learning; no clinical data."""
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import compare_predictions as cp
import permutation_test as original_permutation
import run_predictions as original_prediction
import run_cellcharter_varrone as cellcharter
import run_cellular_neighborhoods_schurch as neighborhoods
import run_trimnn_yu as triangles


@pytest.fixture
def launcher(tmp_path):
    """Exercise the real Bash launcher with mocked Conda/Python; no installs or data runs."""
    bash = shutil.which("bash")
    if os.name == "nt":
        git = shutil.which("git")
        bash = Path(git).parent.parent / "bin" / "bash.exe" if git else None
    if bash is None or not Path(bash).is_file():
        pytest.skip("Bash is needed for launcher checks")
    script = Path(cp.common.HERE) / "run_method.sh"
    conda = tmp_path / "conda.sh"
    conda.write_text("""echo 'Conda initialized'
conda() {
    if [[ "$1" == env ]]; then
        echo 'comparison_env /mock/environment'
    else
        echo "conda $*"
        return "${MOCK_CONDA_EXIT:-0}"
    fi
}
python() {
    echo "python $*"
    echo 'mock stderr' >&2
    if [[ "$1" == -c && "$2" == *'CellCharter import OK'* ]]; then
        return "${MOCK_CELLCHARTER_EXIT:-0}"
    fi
    if [[ "$1" != -c ]]; then return "${MOCK_PYTHON_EXIT:-0}"; fi
}
curl() { return 0; }
""", encoding="utf-8", newline="\n")

    def run(*args, batch=False, **overrides):
        env = {**os.environ, "CONDA_SH": conda.as_posix(), **overrides}
        env.pop("SLURM_JOB_ID", None)
        if batch:
            env["SLURM_JOB_ID"] = "123456"
        if os.name == "nt":
            env["PATH"] = str(Path(bash).parent.parent / "usr" / "bin") + os.pathsep + env["PATH"]
        return subprocess.run([str(bash), script.as_posix(), *args], cwd=tmp_path,
                              env=env, capture_output=True, text=True, timeout=20)
    return run


@pytest.mark.parametrize("args, name", [
    (["setup"], "setup"),
    (["run_squidpy_palla"], "squidpy_palla"),
    (["run_cellcharter_varrone"], "cellcharter_varrone"),
    (["compare_predictions", "--methods", "squidpy"], "prediction_squidpy"),
    (["compare_predictions", "--methods", "rules", "squidpy", "--permutations", "2"],
     "prediction_rules_squidpy"),
    (["compare_predictions"], "prediction_all"),
])
def test_launcher_initializes_conda_and_overwrites_named_log(launcher, tmp_path, args, name):
    log = tmp_path / f"slurm_{name}.out"
    log.write_text("previous run", encoding="utf-8")
    result = launcher(*args, batch=args[0] != "setup")
    assert result.returncode == 0, result.stdout + result.stderr + log.read_text()
    output = log.read_text(encoding="utf-8")
    assert "previous run" not in output
    assert "Conda initialized" in output
    assert "conda activate comparison_env" in output
    assert "mock stderr" in output
    assert list(tmp_path.glob("slurm_*.out")) == [log]
    if args[0] == "setup":
        assert "pip install" in output
        assert "cellcharter[proteomics]==0.3.10 torchgmm==0.1.5" in output
        assert "from scarches.models import TRVAE" in output
        assert "Conda initialized" in result.stdout
    else:
        assert "pip install" not in output
        assert f"result_summary/comparison/{args[0]}.py" in output


def test_launcher_stops_when_conda_activation_fails(launcher, tmp_path):
    result = launcher("run_squidpy_palla", batch=True, MOCK_CONDA_EXIT="7")
    assert result.returncode == 7
    assert "python " not in (tmp_path / "slurm_squidpy_palla.out").read_text()


def test_launcher_setup_stops_when_cellcharter_import_fails(launcher, tmp_path):
    result = launcher("setup", MOCK_CELLCHARTER_EXIT="8")
    assert result.returncode == 8
    output = (tmp_path / "slurm_setup.out").read_text()
    assert "CellCharter import OK" in output
    assert not (tmp_path / "result_summary" / "comparison" / "external").exists()


def test_launcher_preserves_python_failure_in_named_log(launcher, tmp_path):
    result = launcher("run_squidpy_palla", batch=True, MOCK_PYTHON_EXIT="9")
    assert result.returncode == 9
    assert "mock stderr" in (tmp_path / "slurm_squidpy_palla.out").read_text()


def test_launcher_keeps_venv_independent_of_conda(launcher, tmp_path):
    python = tmp_path / "local_env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/bash\necho 'venv python called'\n", encoding="utf-8", newline="\n")
    python.chmod(0o755)
    result = launcher("run_squidpy_palla", "--venv", python.parent.parent.as_posix(),
                      CONDA_SH="/missing/conda.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    output = (tmp_path / "slurm_squidpy_palla.out").read_text()
    assert "venv python called" in output
    assert "Conda initialized" not in output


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


def test_rules_ignore_held_out_only_rules_and_use_bounded_conviction():
    rules = pd.DataFrame({
        "FOV": ["a", "b", "h", "h"], "Rule": ["shared", "shared", "shared", "held-out-only"],
        "Kind": ["attracts"] * 4, "len_ant": [1] * 4, "len_con": [1] * 4,
        "Conviction": [3.0, np.inf, 1000.0, 2000.0],
    })
    with patch.object(cp.rules_ours, "FEATURE", "mean bounded conviction"), \
         patch.object(cp.rules_ours, "MIN_PREVALENCE", 0):
        prepared = cp.rules_ours.prepare(rules, images())
        table = cp.rules_ours.features(prepared, ("A", "B"))
    assert list(table.columns) == ["shared"]
    assert table.loc["A", "shared"] == 0.5
    assert table.loc["B", "shared"] == 1
    assert table.loc["H", "shared"] == pytest.approx(999 / 1001)
    # Both training people have this rule; its training prevalence is 100%, not 2/3.
    with patch.object(cp.rules_ours, "FEATURE", "share of FOVs"), \
         patch.object(cp.rules_ours, "MIN_PREVALENCE", 0.9):
        prepared = cp.rules_ours.prepare(rules, images())
        assert "shared" in cp.rules_ours.features(prepared, ("A", "B"))


@pytest.mark.parametrize("unit", ["FOV", "Biopsy"])
def test_rule_table_supports_fov_and_biopsy_rows(unit):
    fovs = images()
    rules = pd.DataFrame({"FOV": ["a", "b", "h", "h"],
                          "Rule": ["shared", "shared", "shared", "held-out-only"],
                          "Lift": [2.0, 3.0, 4.0, 100.0]})
    train = fovs[unit].iloc[:2]
    table = cp.ps.rule_table(rules, fovs, unit, "mean lift", 0.3, train=train)
    assert table.index.tolist() == fovs[unit].tolist()
    assert table.columns.tolist() == ["shared"]
    assert table["shared"].tolist() == [2.0, 3.0, 4.0]


def test_conviction_is_bounded_per_fov_before_biopsy_averaging():
    fovs = pd.DataFrame({"FOV": ["a1", "a2", "b", "h"], "Biopsy": ["A", "A", "B", "H"]})
    rules = pd.DataFrame({"FOV": ["a1", "a2", "b", "h", "a1"],
                          "Rule": ["shared"] * 4 + ["partial"],
                          "Conviction": [0., np.inf, 1., 3., np.inf]})
    prepared = cp.ps.prepare_rule_table(rules, fovs, "FOV", "mean bounded conviction")
    values = prepared.select(0, ["a1", "a2", "b"])
    assert values["shared"].tolist() == [-1., 1., 0., 0.5]
    assert values["partial"].tolist() == [1., 0., 0., 0.]
    assert np.isfinite(values.to_numpy()).all()
    assert values.ge(-1).all().all() and values.le(1).all().all()
    prepared = cp.ps.prepare_rule_table(rules, fovs, "Biopsy", "mean bounded conviction")
    values = prepared.select(0, ["A", "B"])
    assert values.loc["A", "shared"] == 0  # Mean of transformed 0 and infinity: (-1 + 1) / 2.
    assert values.loc["A", "partial"] == 0.5  # An absent rule contributes neutral zero.
    assert rules["Conviction"].iloc[0] == 0 and np.isposinf(rules["Conviction"].iloc[1])


def test_prepared_prevalence_counts_biopsies_with_multiple_fovs():
    fovs = pd.DataFrame({"FOV": ["a1", "a2", "a3", "b", "h"],
                         "Biopsy": ["A", "A", "A", "B", "H"]})
    rules = pd.DataFrame({"FOV": ["a1", "h"], "Rule": ["shared", "held-out-only"], "Lift": [4., 99.]})
    prepared = cp.ps.prepare_rule_table(rules, fovs, "FOV", "mean lift")
    train = ["a1", "a2", "a3", "b"]
    assert prepared.select(0.5, train).columns.tolist() == ["shared"]
    assert prepared.select(0.51, train).empty


def test_prepared_lift_retains_training_only_infinity_handling():
    fovs = pd.DataFrame({"FOV": ["a1", "a2", "b", "h"], "Biopsy": ["A", "A", "B", "H"]})
    rules = pd.DataFrame({"FOV": fovs["FOV"], "Rule": "shared", "Lift": [2., np.inf, 3., 1000.]})
    prepared = cp.ps.prepare_rule_table(rules, fovs, "Biopsy", "mean lift")
    values = prepared.select(0, ["A", "B"])
    assert values["shared"].tolist() == [2.5, 3., 1000.]
    assert prepared.select(0).loc["A", "shared"] == 501


@pytest.mark.parametrize("feature", ["share of FOVs", "mean lift", "mean bounded conviction"])
def test_prepared_tables_allow_no_rules(feature):
    rules = pd.DataFrame(columns=["FOV", "Rule", "Lift", "Conviction"])
    prepared = cp.ps.prepare_rule_table(rules, images(), "Biopsy", feature)
    table = prepared.select(0.3, ["A", "B"])
    assert table.index.tolist() == ["A", "B", "H"]
    assert table.shape == (3, 0)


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
        first, cells = neighborhoods.features(prepared, images(), ("A", "B"))
        prepared.loc[prepared["FOV"] == "h", ["T", "B"]] *= 10000
        second, _ = neighborhoods.features(prepared, images(), ("A", "B"))
    pd.testing.assert_frame_equal(first.loc[["A", "B"]], second.loc[["A", "B"]])
    assert cells.columns.tolist() == ["FOV", "cell_ID", "biopsy", "niche"]
    assert len(cells) == len(prepared)


def test_outer_biopsy_outcome_cannot_select_its_own_prediction():
    people = pd.Index([f"p{i}" for i in range(8)])
    side = pd.Series([0, 0, 0, 0, 1, 1, 1, 1], index=people)
    table = pd.DataFrame({"feature": [-4, -3, -2, -1, 1, 2, 3, 4]}, index=people)
    builder = lambda train: table
    groups = pd.Series(people, index=people)
    first, *_ = cp.cross_validated_predictions(builder, side, groups)
    changed = side.copy()
    changed["p0"] = 1
    second, *_ = cp.cross_validated_predictions(builder, changed, groups)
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
    with patch.object(cp.rules_ours, "MIN_PREVALENCE", 0.2):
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
    chances, *_ = cp.cross_validated_predictions(builder, side, people)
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
        score = cp.ps.score(table, labels, groups, "Lasso logistic regression")
    assert score["n_positive"] == score["n_negative"] == 6


def test_permutation_preserves_person_blocks_and_group_sizes():
    people = pd.Series(["a", "a", "b", "b", "c", "d"], index=list("ABCDEF"))
    side = pd.Series([0, 0, 1, 1, 0, 1], index=people.index)
    for seed in range(10):
        shuffled = cp.ps.shuffled_labels(side, people, np.random.default_rng(seed))
        assert shuffled["A"] == shuffled["B"]
        assert shuffled["C"] == shuffled["D"]
        assert shuffled.sum() == side.sum()


def test_original_rule_grid_prepares_once_and_filters_each_person_fold():
    side, people = repeated_biopsies()
    fovs = pd.DataFrame({"FOV": side.index, "Biopsy": side.index,
                         "PatientID": people.to_numpy(), "side": side.to_numpy(), "Biopsy_ID": np.nan})
    cells = pd.DataFrame({"fov": side.index, "cell type": "Paneth", "population": "Epithel"})
    rules = pd.DataFrame({"FOV": side.index, "Rule": "shared", "Kind": "attracts",
                          "len_ant": 1, "len_con": 1, "Conviction": np.arange(len(side)) + 2.0})
    with patch.object(cp.ps, "RULE_SETS", {"Attraction, pairwise": (["attracts"], True)}), \
         patch.object(cp.ps, "FEATURES", ["mean bounded conviction"]), \
         patch.object(cp.ps, "MIN_BIOPSIES", [0]), \
         patch.object(cp.ps, "prepare_rule_table", wraps=cp.ps.prepare_rule_table) as build:
        tables = list(cp.ps.all_tables(rules, cells, fovs, "biopsy"))
        assert build.call_count == 1
    assert sum(rule_input is not None for _, _, rule_input in tables) == 1
    _, table, rule_input = tables[-1]
    prepared, _ = rule_input
    with patch.object(prepared, "select", wraps=prepared.select) as selected, \
         patch.object(cp.ps, "prepare_rule_table", side_effect=AssertionError("Rebuilt inside a fold")):
        score, weights = cp.ps.run_one(table, side, people, "Lasso logistic regression", rule_input)
    assert selected.call_count == people.nunique()
    for call in selected.call_args_list:
        train = call.args[1]
        for person in people.unique():
            members = set(people.index[people == person])
            assert not (members & set(train)) or members <= set(train)
    assert score["n_positive"] == score["n_negative"] == 6


def test_original_search_retains_all_models_and_rule_settings():
    side, people = repeated_biopsies()
    fovs = pd.DataFrame({"FOV": side.index, "Biopsy": side.index, "Biopsy_ID": np.nan})
    cells = pd.DataFrame({"fov": side.index, "cell type": "Paneth", "population": "Epithel"})
    rules = pd.DataFrame({"FOV": [side.index[0], side.index[1]], "Rule": ["pair", "high-order"],
                          "Kind": ["attracts", "avoids"], "len_ant": [1, 2], "len_con": 1,
                          "Lift": [2., 0.2], "Conviction": [3., 0.5]})
    with patch.object(cp.ps, "prepare_rule_table", wraps=cp.ps.prepare_rule_table) as build:
        tables = list(cp.ps.all_tables(rules, cells, fovs, "biopsy"))
    assert build.call_count == 4 * 3  # Prevalence cutoffs share the same prepared values.
    settings = {setting for setting, _, rule_input in tables if rule_input is not None}
    assert len(settings) == 4 * 3 * 4
    assert {setting[1] for setting in settings} == {"share of FOVs", "mean lift", "mean bounded conviction"}
    assert {setting[2] for setting in settings} == {0, 0.1, 0.2, 0.3}
    assert set(cp.ps.MODELS) == {"Ridge logistic regression", "Lasso logistic regression",
                                 "Random forest", cp.ps.AZULAY}
    assert len(cp.ps.C_VALUES) == 10
    assert cp.ps.RULE_MAX_ITEMS == 4


def test_original_command_builds_the_full_grid_for_biopsies_and_fovs():
    cells, fovs, prediction = comparison_input()
    cells["cell type"] = "Paneth"
    cells["population"] = "Epithel"
    fovs["Biopsy_ID"] = np.nan
    prediction["controls"] = True
    rules = pd.DataFrame({"FOV": fovs["FOV"], "Rule": "high-order", "Kind": "attracts",
                          "len_ant": 2, "len_con": 1, "Lift": 2., "Conviction": 3.})
    with patch.object(original_prediction, "PREDICTIONS", [prediction]), \
         patch.object(original_prediction, "log"):
        jobs = original_prediction.all_jobs(cells, fovs, rules)
    assert len(jobs) == 2 * (4 * 3 * 4 + 2) * 4
    assert {job[0][1]["unit"] for job in jobs} == {"biopsy", "FOV"}
    assert {job[0][1]["model"] for job in jobs} == set(cp.ps.MODELS)
    prepared = {id(job[1][-1][0]) for job in jobs if job[1][-1] is not None}
    assert len(prepared) == 2 * 4 * 3  # Models and cutoffs reuse each feature table.


@pytest.mark.parametrize("model", ["Ridge logistic regression", "Lasso logistic regression",
                                    "Random forest", "Azulay: 2 PCA + linear SVM"])
def test_original_models_score_biopsies_and_report_counts(model):
    side, people = repeated_biopsies()
    table = side.rename("signal").to_frame()
    models = {**cp.ps.MODELS, "Random forest": lambda: cp.ps.RandomForestClassifier(
        n_estimators=5, class_weight="balanced", random_state=0)}
    with patch.object(cp.ps, "MODELS", models), patch.object(cp.ps, "C_VALUES", [0.1, 1.]):
        score = cp.ps.score(table, side, people, model)
    assert score["positive_correct"] == score["negative_correct"] == 6
    assert score["balanced_accuracy"] == score["auc"] == 100


def test_original_penalty_tuning_keeps_biopsies_from_one_person_together():
    side, people = repeated_biopsies()
    table = side.rename("signal").to_frame()
    with patch.object(cp.ps, "C_VALUES", [0.1, 1.]):
        fitted = cp.ps.fit_model(table, side, people, "Lasso logistic regression")
    assert "simpleimputer" not in fitted.named_steps
    assert len(fitted[-1].cv) == cp.ps.INNER_FOLDS
    for train, test in fitted[-1].cv:
        assert set(people.iloc[train]).isdisjoint(people.iloc[test])


def test_original_permutation_repeats_the_whole_search():
    side, people = repeated_biopsies()
    tables = [(pd.DataFrame(), None)] * 3
    scores = [{"balanced_accuracy": n, "auc": 100 - n} for n in range(12)]
    with patch.object(cp.ps, "score", side_effect=scores) as evaluate:
        result = original_permutation.best_of_search(tables, side, people)
    assert evaluate.call_count == 3 * len(cp.ps.MODELS)
    assert result["balanced_accuracy"] == 11
    assert result["auc"] == 100


def test_comparison_is_independent_of_original_search_configuration():
    cells, fovs, prediction = comparison_input()
    rules = pd.DataFrame({"FOV": fovs["FOV"], "Rule": "signal", "Kind": "attracts",
                          "len_ant": 1, "len_con": 1, "Lift": [2.] * 6 + [1.2] * 6})
    with patch.object(cp.ps, "MODELS", {}), patch.object(cp.ps, "RULE_SETS", {}), \
         patch.object(cp.ps, "FEATURES", ["share of FOVs"]), \
         patch.object(cp.ps, "MIN_BIOPSIES", [0.99]), \
         patch.object(cp.ps, "load_fovs", return_value=(cells, fovs)), \
         patch.object(cp.rules_ours, "load_rules", return_value=rules), \
         patch.object(cp.common, "PREDICTIONS", [prediction]), \
         patch.object(cp.common, "output_path", side_effect=lambda name: name), \
         patch.object(pd.DataFrame, "to_csv"):
        score = cp.run(["rules"]).iloc[0]
    assert score["balanced_accuracy"] == 100
    assert score["positive_correct"] == score["negative_correct"] == 6


def test_comparison_reuses_preparation_across_folds_and_label_shuffles():
    cells, fovs, prediction = comparison_input()
    rules = pd.DataFrame({"FOV": fovs["FOV"], "Rule": "signal", "Kind": "attracts",
                          "len_ant": 1, "len_con": 1, "Lift": [2.] * 6 + [1.2] * 6})
    select = cp.ps.RuleTable.select
    with patch.object(cp.ps, "load_fovs", return_value=(cells, fovs)), \
         patch.object(cp.rules_ours, "load_rules", return_value=rules), \
         patch.object(cp.common, "PREDICTIONS", [prediction]), \
         patch.object(cp.common, "output_path", side_effect=lambda name: name), \
         patch.object(pd.DataFrame, "to_csv"), \
         patch.object(cp.ps, "prepare_rule_table", wraps=cp.ps.prepare_rule_table) as build, \
         patch.object(cp.ps.RuleTable, "select", autospec=True, side_effect=select) as selected:
        scores = cp.run(["rules"], permutations=2)
    assert build.call_count == 1
    assert selected.call_count == 6 * 3  # Six people: real outcomes plus two shuffles.
    assert len({id(call.args[0]) for call in selected.call_args_list}) == 1
    assert scores["balanced_accuracy"].iloc[0] == 100


def test_comparison_rule_loader_uses_its_own_size_and_fdr_constants():
    raw = pd.DataFrame({"Antecedents": ["A"], "Consequents": ["B"], "Kind": ["attracts"]})
    with patch.object(cp.ps, "RULE_MAX_ITEMS", 99), patch.object(cp.ps, "RULE_MAX_FDR", 0.99), \
         patch.object(cp.rules_ours.common.dh, "load_results", return_value=raw) as load:
        found = cp.rules_ours.load_rules()
    load.assert_called_once_with(rule_max_items=3, kind=None, max_fdr=0.05)
    assert found["Rule"].tolist() == ["A -> B attracts"]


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
    data = MarkerData(pd.DataFrame({"FOV": ["a", "b", "h"], "cell_ID": [1, 2, 3]}), np.array([[1.], [2.], [999.]]))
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
    with patch.dict(sys.modules, {"cellcharter": api, "torch": torch,
                                  "anndata": SimpleNamespace(read_h5ad=None)}), \
         patch.object(cellcharter, "CLUSTER_COUNTS", (3, 6)), \
         patch.object(cellcharter, "CLUSTER_MAX_RUNS", 4), \
         patch.object(cellcharter, "CLUSTER_CONVERGENCE_TOL", 0.02), \
         patch.object(cellcharter, "NEIGHBOR_LAYERS", 2), \
         patch.object(cellcharter, "TRVAE_TRAIN_PARAMS", {"n_epochs": 37}):
        result, cells = cellcharter.features(data, images(), ("A", "B"))
    assert fitted == [("encoder", ["a", "b"]), ("niches", ["a", "b"])]
    assert result.loc["A", 0] == 1
    assert result.loc["H", 1] == 1
    assert cells["niche"].tolist() == [0, 1, 1]
