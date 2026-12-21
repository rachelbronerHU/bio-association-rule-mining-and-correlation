"""Compare biopsy predictions, giving each outcome group half the score.

Each fold holds out one person, including all their biopsies. Feature methods use
fixed lasso logistic regression. Our rules use one prespecified feature configuration.
Every learned feature representation is fitted on training people only.

Prepare method inputs with run_method.sh, then run this script. --permutations N is
optional: every shuffle repeats prediction fitting with the same configuration.
Whole person blocks are shuffled among people with matching biopsy counts.
"""
import argparse
from functools import lru_cache
import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common
from common import ps
import rules_ours

METHODS = {
    "rules": "Rules (ours)",
    "composition": "Cell composition",
    "squidpy": "Squidpy neighborhood enrichment",
    "cellcharter": "CellCharter niches",
    "neighborhoods": "Cellular neighborhoods (Schürch)",
    "cytocommunity": "CytoCommunity",
    "triangles": "TrimNN: size-3 motifs, authors' exact enumeration",
}
PERMUTATION_SEED = 0
MODEL = "Lasso logistic regression"
LASSO_C = 1.0
LASSO_MAX_ITER = 5000
LASSO_RANDOM_STATE = 0
PREDICTION_THRESHOLD = 0.5


def lasso():
    """Fixed comparison model; missing-value means and scaling are fitted on training rows."""
    return make_pipeline(
        SimpleImputer(keep_empty_features=True), StandardScaler(),
        LogisticRegression(C=LASSO_C, l1_ratio=1, solver="liblinear", class_weight="balanced",
                           max_iter=LASSO_MAX_ITER, random_state=LASSO_RANDOM_STATE))


def balanced_accuracy(actual, predicted):
    """Each group's correct fraction contributes exactly half the score."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return 50 * sum(np.mean(predicted[actual == group] == group) for group in (0, 1))


def predict_biopsies(table, train, side, test):
    """Fit fixed lasso on training biopsies; return positive-group scores for test biopsies."""
    # A feature seen only in held-out biopsies cannot enter this classifier.
    columns = table.loc[train].notna().any()
    values = table.loc[:, columns]
    fitted = DummyClassifier(strategy="prior") if values.shape[1] == 0 else lasso()
    fitted.fit(values.loc[train].to_numpy(), side.loc[train].to_numpy())
    return pd.Series(fitted.predict_proba(values.loc[test].to_numpy())[:, 1], index=test)


def read_output(name, extension="csv"):
    path = common.output_path(name, extension)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run the corresponding preparation script first.")
    if extension == "h5ad":
        import anndata as ad
        return ad.read_h5ad(path)
    return pd.read_csv(path, dtype={"biopsy": str, "PatientID": str})


def feature_builder(method, cells, fovs, rules):
    """Return a function: training biopsies -> biopsy feature table."""
    if method == "rules":
        prepared = rules_ours.prepare(rules, fovs)
        return lambda train: rules_ours.features(prepared, train)
    if method == "composition":
        counts = pd.crosstab(cells["fov"].map(fovs.set_index("FOV")["biopsy"]), cells["cell type"])
        table = counts.div(counts.sum(axis=1), axis=0)
        return lambda train: table
    if method == "squidpy":
        found = read_output("squidpy_palla")
        found["feature"] = found["center"] + " -> " + found["neighbor"]
        found["zscore"] = found["zscore"].replace([np.inf, -np.inf], np.nan)
        # pivot, rather than pivot_table, retains images whose scores are all missing.
        wide = found.pivot(index="FOV", columns="feature", values="zscore")
        missing = set(fovs["FOV"]) - set(wide.index)
        if missing:
            raise ValueError(f"Squidpy output is missing {len(missing)} eligible images.")
        table = wide.reindex(fovs["FOV"]).groupby(fovs.set_index("FOV")["biopsy"]).mean()
        return lambda train: table

    if method == "cellcharter":
        import run_cellcharter_varrone as loader
        prepared = read_output("cellcharter_varrone", "h5ad")
    elif method == "neighborhoods":
        import run_cellular_neighborhoods_schurch as loader
        prepared = read_output("cellular_neighborhoods_schurch")
    else:
        import run_trimnn_yu as loader
        prepared = read_output("trimnn_yu")

    @lru_cache(maxsize=None)
    def features(train):
        return loader.features(prepared, fovs, train)
    return features


def cross_validated_predictions(features, side, people):
    """Fit the configured method once per held-out person, keeping all their biopsies out."""
    chances = pd.Series(index=side.index, dtype=float)
    held_out_features, held_out_cells = [], []
    for train, test in ps.person_folds(side, people):
        found = features(tuple(train))
        table, cells = found if isinstance(found, tuple) else (found, None)
        chances.loc[test] = predict_biopsies(table, train, side, test)
        for biopsy in test:
            held_out_features.extend({"biopsy": biopsy, "feature": str(feature), "value": value}
                                     for feature, value in table.loc[biopsy].items())
        if cells is not None:
            held_out_cells.append(cells[cells["biopsy"].isin(test)].assign(held_out_person=people[test[0]]))
    return chances, held_out_features, held_out_cells


def group_counts(actual, predicted, positive, negative):
    """Counts are primary; balanced accuracy is the mean of the two group percentages."""
    row = {}
    for group, name, prefix in [(1, positive, "positive"), (0, negative, "negative")]:
        selected = actual == group
        right = int((predicted[selected] == group).sum())
        total = int(selected.sum())
        row.update({f"{prefix}_group": name, f"{prefix}_correct": right,
                    f"{prefix}_total": total, f"{prefix}_percent": 100 * right / total})
    row["balanced_accuracy"] = (row["positive_percent"] + row["negative_percent"]) / 2
    return row


def permutation_p_value(actual, predicted, shuffled_sides, repeat):
    """Re-fit the prediction procedure for each shuffled outcome assignment."""
    observed = balanced_accuracy(actual, predicted)
    null = [balanced_accuracy(labels, repeat(labels)) for labels in shuffled_sides]
    return (1 + sum(value >= observed for value in null)) / (1 + len(null))


def run(methods, permutations=0):
    cells, fovs = ps.load_fovs()
    rules = rules_ours.load_rules() if "rules" in methods else None
    results = []
    rng = np.random.default_rng(PERMUTATION_SEED)
    for prediction in common.PREDICTIONS:
        selected_cells, images = common.prediction_data(prediction, cells, fovs)
        side = common.biopsy_labels(images)
        people = common.biopsy_people(images)
        name = ps.name_of(prediction)
        positive, negative = images["positive"].iloc[0], images["negative"].iloc[0]
        # Identical, person-block outcome shuffles for all methods.
        shuffled_sides = [ps.shuffled_labels(side, people, rng) for _ in range(permutations)]
        for method in methods:
            print(f"{name}: {METHODS[method]}", flush=True)
            if method == "cytocommunity":
                import run_cytocommunity_hu as cyto
                found = read_output("cytocommunity_hu")
                found = found[found["prediction"] == name].set_index("biopsy")
                found.index = found.index.astype(str)
                if set(found.index) != set(side.index) or not found["side"].reindex(side.index).eq(side).all():
                    raise ValueError("CytoCommunity predictions do not match the current biopsies and labels.")
                if not found["PatientID"].astype(str).reindex(side.index).eq(people).all():
                    raise ValueError("CytoCommunity PatientID groups do not match the current data.")
                chances = found["chance"].reindex(side.index)
                choices, values, niches = dict.fromkeys(side.index, "authors' supervised model"), [], []
                def repeat(labels):
                    scores, _ = cyto.run(prediction, labels=labels)
                    scores = scores.set_index("biopsy")["chance"]
                    return scores.reindex(labels.index).ge(PREDICTION_THRESHOLD).astype(int)
            else:
                features = feature_builder(method, selected_cells, images,
                                           ps.rules_for(prediction, rules) if rules is not None else None)
                chances, values, niches = cross_validated_predictions(features, side, people)
                description = MODEL
                if method == "rules":
                    description += f"; {rules_ours.description()}"
                choices = dict.fromkeys(side.index, description)
                def repeat(labels):
                    return cross_validated_predictions(features, labels, people)[0].ge(PREDICTION_THRESHOLD).astype(int)
            predicted = chances.ge(PREDICTION_THRESHOLD).astype(int)
            row = {"prediction": name, "method": METHODS[method],
                   **group_counts(side, predicted, positive, negative),
                   "auc": 100 * roc_auc_score(side, chances)}
            predictions = [{"prediction": name, "method": METHODS[method], "biopsy": biopsy,
                                "PatientID": people[biopsy], "chance": chances[biopsy],
                                "actual": int(side[biopsy]), "predicted": int(predicted[biopsy]),
                                "actual_group": positive if side[biopsy] else negative,
                                "predicted_group": positive if predicted[biopsy] else negative,
                                "correct": bool(side[biopsy] == predicted[biopsy]), "chosen": choices[biopsy]}
                            for biopsy in side.index]
            feature_rows = [dict(prediction=name, method=METHODS[method], **value) for value in values]
            prefix = f"prediction_{method}_{name}"
            pd.DataFrame(predictions).to_csv(common.output_path(f"{prefix}_biopsies"), index=False)
            pd.DataFrame(feature_rows, columns=["prediction", "method", "biopsy", "feature", "value"]).to_csv(
                common.output_path(f"{prefix}_features"), index=False)
            if niches:
                pd.concat(niches).assign(prediction=name).to_csv(common.output_path(f"{prefix}_cells"), index=False)
            score_path = common.output_path(f"{prefix}_scores")
            pd.DataFrame([row]).to_csv(score_path, index=False)
            if permutations:
                row["balanced_accuracy_p"] = permutation_p_value(side, predicted, shuffled_sides, repeat)
                pd.DataFrame([row]).to_csv(score_path, index=False)
            results.append(row)
            print(f"  {positive}: {row['positive_correct']}/{row['positive_total']} "
                  f"({row['positive_percent']:.1f}%); "
                  f"{negative}: {row['negative_correct']}/{row['negative_total']} "
                  f"({row['negative_percent']:.1f}%); "
                  f"balanced accuracy: {row['balanced_accuracy']:.1f}%", flush=True)
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--permutations", type=int, default=0,
                        help="Optional full prediction tests with shuffled outcomes; expensive.")
    args = parser.parse_args()
    if args.permutations < 0:
        parser.error("--permutations must be nonnegative")
    run(args.methods, args.permutations)


if __name__ == "__main__":
    main()
