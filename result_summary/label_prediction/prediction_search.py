"""Can the rules predict a biopsy label, such as steroid response?

The pieces run_predictions.py puts together: the tables (one row per biopsy or per FOV),
the models, one leave-one-out run, and the saved runs and weights. Plots are in
prediction_vis.py.

A prediction is a dict:
    target   : the biopsy column to predict
    value    : None for the column's two values; a value for it vs everything else
    positive : with value None, the "+" side (weights above 0 push toward it)
    negative : optional, with value None; the "-" side, every other value left out
    controls : optional; True keeps the control biopsies
    only_biopsies_with_muscle_and_epithelium : Azulay et al.'s filter for their NRM model
    without_muscle : drop Muscle: every rule that names it, and its cells from cell composition
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import data_helper as dh

ORGAN = "Duodenum"
OUT_DIR = os.path.join(HERE, "output")
MIN_EPITHELIAL_CELLS = 50     # with the muscle filter on, a biopsy needs more than this many
UNIT_COLUMNS = {"biopsy": "Biopsy", "FOV": "FOV"}

# Available rule configurations; RULE_SET below selects one, without a search.
RULE_SETS = {
    "Attraction, pairwise": (["attracts"], True),
    "Attraction, all sizes": (["attracts"], False),
    "Attraction + avoidance, pairwise": (["attracts", "avoids"], True),
    "Attraction + avoidance, all sizes": (["attracts", "avoids"], False),
}
COMPOSITION = "Cell composition"
SEVERITY = ["Pathological score", "Clinical score"]
PANETH = "Paneth share of epithelium"
FEATURES = {"share of FOVs": None, "mean lift": "Lift", "mean conviction": "Conviction"}
RULE_SET = "Attraction + avoidance, all sizes"
RULE_FEATURE = "mean lift"
RULE_MIN_PREVALENCE = 0.30  # Share of training biopsies, across both outcome groups.
RULE_MAX_ITEMS = 3
RULE_MAX_FDR = 0.05

# Shared predictor for every method that returns biopsy features.
LASSO_C = 1.0
LASSO_MAX_ITER = 5000
LASSO_RANDOM_STATE = 0
PREDICTION_THRESHOLD = 0.5

def lasso():
    """Configured L1 penalty; scaling and model weights are learned in each fold."""
    return make_pipeline(
        SimpleImputer(keep_empty_features=True), StandardScaler(),
        LogisticRegression(C=LASSO_C, l1_ratio=1, solver="liblinear", class_weight="balanced",
                           max_iter=LASSO_MAX_ITER, random_state=LASSO_RANDOM_STATE))


MODEL = "Lasso logistic regression"
MODELS = {MODEL: lasso}


# ---------------------------------------------------------------------------
# Data and biopsies
# ---------------------------------------------------------------------------

def load_fovs():
    """Cells, and the FOVs of this organ's biopsies and controls, each with every biopsy column."""
    cells, fovs, biopsies = dh.load_spatial_data()
    fovs = fovs[fovs["Organ"] == ORGAN]
    missing = [column for column in biopsies if column not in fovs]
    return cells, fovs.merge(biopsies[["Biopsy_ID"] + missing], on="Biopsy_ID", how="left")


def load_data():
    """Cells, FOVs (as `load_fovs`) and rules of this organ's transplanted biopsies. The slow
    part: once."""
    cells, fovs = load_fovs()
    rules = dh.load_results(rule_max_items=RULE_MAX_ITEMS, kind=None, max_fdr=RULE_MAX_FDR)
    rules = rules[rules["FOV"].isin(fovs["FOV"])]
    rules["Rule"] = rules["Antecedents"] + " -> " + rules["Consequents"] + " " + rules["Kind"]
    return cells, fovs, rules


def sides(prediction, fovs):
    """The names of the "+" and "-" sides, and each FOV's side: 1, 0, or empty when its
    biopsy has no answer. With a value set, an empty answer counts as "not value"."""
    target, value, positive = prediction["target"], prediction["value"], prediction["positive"]
    column = fovs[target]
    if value is not None:
        return value, f"not {value}", column.eq(value).astype(int)
    if prediction.get("negative") is not None:
        column = column.where(column.isin([positive, prediction["negative"]]))
    values = sorted(column.dropna().unique())
    if len(values) != 2 or positive not in values:
        raise ValueError(f"{target} has the values {values}: set value to one of them, "
                         f"or positive to one of two")
    negative = next(v for v in values if v != positive)
    return positive, negative, column.eq(positive).astype(int).where(column.notna())


def with_muscle_and_epithelium(cells, fovs):
    """The biopsies with muscle in at least one FOV and more than MIN_EPITHELIAL_CELLS
    epithelial cells over all their FOVs."""
    cells = cells[cells["fov"].isin(fovs["FOV"])]
    biopsy = cells["fov"].map(fovs.set_index("FOV")["Biopsy"])
    per_biopsy = (cells.assign(muscle=cells["in_Muscle"].astype(bool),
                                epithelial=cells["population"].eq("Epithel"))
                   .groupby(biopsy).agg(muscle=("muscle", "any"), epithelial=("epithelial", "sum")))
    kept = per_biopsy["muscle"] & (per_biopsy["epithelial"] > MIN_EPITHELIAL_CELLS)
    return per_biopsy.index[kept]


def biopsies_of(prediction, cells, fovs):
    """The FOVs of the biopsies this prediction uses, each with its side."""
    if not prediction.get("controls"):
        fovs = fovs[fovs["Biopsy_ID"].notna()]
    positive, negative, side = sides(prediction, fovs)
    fovs = fovs.assign(side=side, positive=positive, negative=negative).dropna(subset=["side"])
    if prediction["only_biopsies_with_muscle_and_epithelium"]:
        kept = with_muscle_and_epithelium(cells, fovs)
        print(f"{name_of(prediction)}: kept {len(kept)} of {fovs['Biopsy'].nunique()} biopsies "
              f"with muscle and more than {MIN_EPITHELIAL_CELLS} epithelial cells.")
        fovs = fovs[fovs["Biopsy"].isin(kept)]
    return fovs


def rules_for(prediction, rules):
    """The rules this prediction uses: all of them, or none that name Muscle."""
    if not prediction["without_muscle"]:
        return rules
    return rules[~rules["Rule"].str.contains("'Muscle_")]


def cells_for(prediction, cells):
    """The cells this prediction uses: all of them, or none of type Muscle."""
    if not prediction["without_muscle"]:
        return cells
    return cells[cells["cell type"] != "Muscle"]


def labels(fovs, unit):
    """One outcome per biopsy/FOV; PatientID groups every biopsy from the same person."""
    by_unit = fovs.groupby(UNIT_COLUMNS[unit])
    if by_unit["side"].nunique().gt(1).any() or by_unit["PatientID"].nunique().gt(1).any():
        raise ValueError("Each biopsy/FOV must have one outcome and one PatientID.")
    if fovs["PatientID"].isna().any():
        raise ValueError("PatientID is required to keep a person's biopsies together.")
    return by_unit["side"].first().astype(int), by_unit["PatientID"].first().astype(str)


def person_folds(side, people):
    """Leave out one person, including all their biopsies or FOVs."""
    for train, test in LeaveOneGroupOut().split(side, side, groups=people.loc[side.index]):
        if side.iloc[train].nunique() != 2:
            raise ValueError("Every training fold needs both outcome groups after holding out a person.")
        yield side.index[train], side.index[test]


def shuffled_labels(side, people, rng):
    """Shuffle whole person blocks among people with the same number of biopsies."""
    blocks = [pd.Index(rows) for rows in people.loc[side.index].groupby(people).groups.values()]
    shuffled = side.copy()
    for size in sorted({len(block) for block in blocks}):
        matching = [block for block in blocks if len(block) == size]
        for target, source in zip(matching, rng.permutation(len(matching))):
            shuffled.loc[target] = side.loc[matching[source]].to_numpy()
    return shuffled


# ---------------------------------------------------------------------------
# Tables: one row per biopsy (Biopsy) or per FOV
# ---------------------------------------------------------------------------

def rule_table(rules, fovs, unit, feature, min_biopsies, train=None):
    """Biopsy/FOV x rule; prevalence and metric caps use training biopsies only.

    Without train, build the full-cohort table for descriptive weights and feature counts.
    """
    images = fovs.set_index("FOV")
    rows = pd.Index(sorted(fovs[unit].unique()), name=unit)
    rules = rules[rules["FOV"].isin(images.index)]
    if rules.empty:
        return pd.DataFrame(index=rows)
    training = images[unit].isin(train) if train is not None else pd.Series(True, index=images.index)
    presence = pd.crosstab(rules["FOV"], rules["Rule"]).reindex(images.index, fill_value=0).gt(0)
    training_biopsies = images.loc[training, "Biopsy"].unique()
    share = presence.groupby(images["Biopsy"]).max().reindex(training_biopsies).mean()
    columns = share.index[(share > 0) & (share >= min_biopsies)]
    metric = FEATURES[feature]
    if metric is None:
        values = presence.loc[:, columns].astype(float)
    else:
        values = rules.pivot_table(index="FOV", columns="Rule", values=metric, aggfunc="first")
        values = values.reindex(index=images.index, columns=columns).fillna(1)
        ceiling = values.loc[training].where(np.isfinite(values.loc[training])).max().fillna(2).clip(lower=2)
        values = values.mask(np.isinf(values), ceiling, axis=1)
    return values.groupby(images[unit]).mean().reindex(rows)


def composition_table(cells, fovs, unit):
    """Unit x cell type: the share of each cell type among the unit's cells."""
    cells = cells[cells["fov"].isin(fovs["FOV"]) & ~cells["cell type"].isin(dh.DROP_CELLS)]
    counts = pd.crosstab(cells["fov"].map(fovs.set_index("FOV", drop=False)[unit]), cells["cell type"])
    return counts.div(counts.sum(axis=1), axis=0)


def severity_table(fovs, unit, column):
    """Unit x one column: 1 when the biopsy's score is Severe, 0 when Mild."""
    return fovs.groupby(unit)[column].first().eq("Severe").astype(int).to_frame(column)


def paneth_table(cells, fovs, unit):
    """Unit x one column: Paneth cells as a share of epithelial cells, Azulay et al.'s
    simple NRM predictor (0 for a unit with no epithelial cells)."""
    cells = cells[cells["fov"].isin(fovs["FOV"]) & cells["population"].eq("Epithel")]
    by_unit = cells.groupby(cells["fov"].map(fovs.set_index("FOV", drop=False)[unit]))
    share = by_unit["cell type"].apply(lambda types: types.eq("Paneth").mean())
    return share.reindex(fovs[unit].unique(), fill_value=0).to_frame(PANETH)


def all_tables(rules, cells, fovs, unit):
    """The configured rule table and reference tables, with inputs for training-only filtering."""
    unit = UNIT_COLUMNS[unit]
    rules = rules[rules["FOV"].isin(fovs["FOV"])]
    yield (COMPOSITION, "", np.nan), composition_table(cells, fovs, unit), None
    for column in SEVERITY if fovs["Biopsy_ID"].notna().all() else []:
        yield (f"{column} only", "", np.nan), severity_table(fovs, unit, column), None
    yield (PANETH, "", np.nan), paneth_table(cells, fovs, unit), None
    kinds, pairwise = RULE_SETS[RULE_SET]
    chosen = rules["Kind"].isin(kinds) & dh.n_items(rules).le(RULE_MAX_ITEMS)
    if pairwise:
        chosen &= dh.n_items(rules).eq(dh.PAIRWISE_ITEMS)
    rule_input = rules[chosen], fovs, unit, RULE_FEATURE, RULE_MIN_PREVALENCE
    yield (RULE_SET, RULE_FEATURE, RULE_MIN_PREVALENCE), rule_table(*rule_input), rule_input


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def new_model(model, table):
    """A fresh, unfitted model, sized for this table."""
    return DummyClassifier(strategy="prior") if table.shape[1] == 0 else MODELS[model]()


def score(table, is_positive, person_of, model, rule_input=None):
    """Predict biopsies/FOVs from other people, with training-only rule filtering."""
    side = is_positive.loc[table.index]
    chances = pd.Series(index=table.index, dtype=float)
    for train, test in person_folds(side, person_of):
        values = rule_table(*rule_input, train=train) if rule_input is not None else table
        values = values.loc[:, values.loc[train].notna().any()]
        fitted = new_model(model, values).fit(values.loc[train].to_numpy(), side.loc[train])
        chances.loc[test] = fitted.predict_proba(values.loc[test].to_numpy())[:, 1]
    y = side.to_numpy()
    predicted = chances.ge(PREDICTION_THRESHOLD).to_numpy().astype(int)
    return {
        "balanced_accuracy": 100 * balanced_accuracy_score(y, predicted),
        "auc": 100 * roc_auc_score(y, chances),
        "positive_right": 100 * (predicted[y == 1] == 1).mean(),
        "negative_right": 100 * (predicted[y == 0] == 0).mean(),
        "positive_correct": int((predicted[y == 1] == 1).sum()),
        "negative_correct": int((predicted[y == 0] == 0).sum()),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
    }


def weights_of(table, is_positive, model):
    """The model's weight for each rule, fitted once on all rows."""
    if table.shape[1] == 0:
        return pd.Series(dtype=float, name="weight")
    fitted = new_model(model, table).fit(table.to_numpy(), is_positive.loc[table.index].to_numpy())
    return pd.Series(fitted[-1].coef_[0], index=table.columns, name="weight")


def run_one(table, is_positive, person_of, model, rule_input=None):
    """One run: its scores, and for a logistic model its weights (else None)."""
    weights = weights_of(table, is_positive, model) if "logistic" in model else None
    return score(table, is_positive, person_of, model, rule_input), weights


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def name_of(prediction):
    """e.g. cortico_response, or cause_of_death_nrm_muscle with a value and the filter,
    or cortico_response_no_muscle.
    Safe for a file name: '<30' becomes 'under30', '>100' becomes 'over100'."""
    muscle = "muscle" if prediction["only_biopsies_with_muscle_and_epithelium"] else None
    no_muscle = "no_muscle" if prediction["without_muscle"] else None
    parts = (prediction["target"], prediction["value"], muscle, no_muscle)
    name = "_".join(str(part) for part in parts if part is not None).lower()
    name = name.replace("<", "under").replace(">", "over")
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def output_path(prediction, kind, unit, ext="csv"):
    """output/<kind>_<prediction>_<unit>.<ext>, e.g. runs_cortico_response_biopsy.csv."""
    return os.path.join(OUT_DIR, f"{kind}_{name_of(prediction)}_{unit}.{ext}")


def save(prediction, unit, runs, weights):
    """The runs CSV, the best logistic run's weights and the cell composition weights."""
    os.makedirs(OUT_DIR, exist_ok=True)
    runs.to_csv(output_path(prediction, "runs", unit), index=False)
    print(f"saved {output_path(prediction, 'runs', unit)}")
    save_best_weights(prediction, unit, runs, weights)
    save_composition_weights(prediction, unit, runs, weights)


def save_best_weights(prediction, unit, runs, weights):
    """The weights of the best-scoring logistic run on rules (not a reference), biggest
    pull first, zeros left out."""
    logistic = runs.loc[list(weights)]
    best = logistic[logistic["min_biopsies"].notna()]["balanced_accuracy"].idxmax()
    chosen = weights[best]
    chosen = chosen[chosen != 0].sort_values(key=abs, ascending=False)
    path = output_path(prediction, "weights", unit)
    setting = runs.loc[best, ["rule_set", "feature", "min_biopsies", "model", "balanced_accuracy", "auc"]]
    chosen.rename_axis("rule").reset_index().assign(**setting).to_csv(path, index=False)
    print(f"saved {path}  ({', '.join(map(str, setting))})")


def composition_runs(runs):
    """{key: row of runs} of the logistic cell composition runs whose weights are saved: "best", the
    best of them, and "rules' model", the one with the best rule run's model (none when that model
    is not logistic)."""
    rules = runs[runs["min_biopsies"].notna()]
    rules_model = rules.loc[rules["balanced_accuracy"].idxmax(), "model"]
    composition = runs[runs["rule_set"].eq(COMPOSITION) & runs["model"].str.contains("logistic")]
    chosen = {"best": composition["balanced_accuracy"].idxmax()}
    same = composition.index[composition["model"].eq(rules_model)]
    if len(same):
        chosen["rules' model"] = same[0]
    return chosen


def save_composition_weights(prediction, unit, runs, weights):
    """The weights of composition_runs, one table keyed by 'run', biggest pull first, zeros left
    out. weights: {row of runs: its weights}, holding at least those rows."""
    chosen = composition_runs(runs)
    parts = []
    for key, row in chosen.items():
        weight = weights[row][weights[row] != 0].sort_values(key=abs, ascending=False)
        setting = runs.loc[row, ["model", "balanced_accuracy", "auc"]]
        parts.append(weight.rename_axis("cell_type").reset_index().assign(run=key, **setting))
    path = output_path(prediction, "weights_composition", unit)
    pd.concat(parts).to_csv(path, index=False)
    models = ", ".join(f"{key}: {runs.loc[row, 'model']}" for key, row in chosen.items())
    print(f"saved {path}  ({models})")
    if len(chosen) == 1:
        print("  no \"rules' model\" weights: the best rule run's model is not logistic")


def p_value(results, column):
    """Fraction of real and shuffled scores at least as high as the observed score."""
    real = results.loc[results["real"], column].iloc[0]
    return (results[column] >= real).mean()


def saved_runs(predictions, units):
    """Every saved run of these predictions and units in one table, with the prediction's
    name in a column. A prediction missing any unit is left out, and named."""
    saved = [prediction for prediction in predictions
             if all(os.path.exists(output_path(prediction, "runs", unit)) for unit in units)]
    left_out = [name_of(prediction) for prediction in predictions if prediction not in saved]
    if left_out:
        print(f"Not all units saved, left out: {', '.join(left_out)}")
    return pd.concat([pd.read_csv(output_path(prediction, "runs", unit))
                      .assign(prediction=name_of(prediction))
                      for prediction in saved for unit in units], ignore_index=True)
