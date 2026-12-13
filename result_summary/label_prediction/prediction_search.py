"""Can the rules predict a biopsy label, such as steroid response?

The pieces run_predictions.py puts together: the tables (one row per patient or per FOV),
the models, one leave-one-out run, and the saved runs and weights. Plots are in
prediction_vis.py.

A prediction is a dict:
    target   : the biopsy column to predict
    value    : None for the column's two values; a value for it vs everything else
    positive : with value None, the "+" side (weights above 0 push toward it)
    negative : optional, with value None; the "-" side, every other value left out
    controls : optional; True keeps the control patients
    only_patients_with_muscle_and_epithelium : Azulay et al.'s filter for their NRM model
    without_muscle : drop Muscle: every rule that names it, and its cells from cell composition
"""
import os
import re
import sys
import itertools

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import data_helper as dh

ORGAN = "Duodenum"
OUT_DIR = os.path.join(HERE, "output")
MIN_EPITHELIAL_CELLS = 50     # with the muscle filter on, a patient needs more than this many
UNIT_COLUMNS = {"patient": "Biopsy", "FOV": "FOV"}

# name: (kinds of rule, pairwise only)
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
MIN_PATIENTS = [0, 0.1, 0.2, 0.3]

def logistic(l1_ratio):
    """Logistic regression, its penalty strength tuned on the training rows.
    l1_ratio 0 = ridge (every rule, small weights), 1 = lasso (most weights exactly 0)."""
    return lambda: make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=10, cv=StratifiedKFold(5), scoring="balanced_accuracy",
                             l1_ratios=(l1_ratio,), solver="liblinear",
                             class_weight="balanced", max_iter=5000,
                             use_legacy_attributes=False))


def azulay(n_columns):
    """Azulay et al.'s model: z-score, the first 2 principal components (1 when the table
    has a single column), linear SVM."""
    return make_pipeline(StandardScaler(), PCA(n_components=min(2, n_columns)),
                         SVC(kernel="linear", class_weight="balanced"))


AZULAY = "Azulay: 2 PCA + linear SVM"
MODELS = {
    "Ridge logistic regression": logistic(0),
    "Lasso logistic regression": logistic(1),
    "Random forest": lambda: RandomForestClassifier(
        n_estimators=500, class_weight="balanced", random_state=0, n_jobs=1),
    AZULAY: azulay,
}


# ---------------------------------------------------------------------------
# Data and patients
# ---------------------------------------------------------------------------

def load_fovs():
    """Cells, and the FOVs of this organ's patients and controls, each with every biopsy column."""
    cells, fovs, biopsies = dh.load_spatial_data()
    fovs = fovs[fovs["Organ"] == ORGAN]
    missing = [column for column in biopsies if column not in fovs]
    return cells, fovs.merge(biopsies[["Biopsy_ID"] + missing], on="Biopsy_ID", how="left")


def load_data():
    """Cells, FOVs (as `load_fovs`) and rules of this organ's transplanted patients. The slow
    part: once."""
    cells, fovs = load_fovs()
    rules = dh.load_results(rule_max_items=4, kind=None)
    rules = rules[rules["FOV"].isin(fovs["FOV"])]
    rules["Rule"] = rules["Antecedents"] + " -> " + rules["Consequents"] + " " + rules["Kind"]
    finite = rules["Conviction"].replace(np.inf, np.nan)
    rules["Conviction"] = finite.fillna(finite.max())
    return cells, fovs, rules


def sides(prediction, fovs):
    """The names of the "+" and "-" sides, and each FOV's side: 1, 0, or empty when its
    patient has no answer. With a value set, an empty answer counts as "not value"."""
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
    """The patients with muscle in at least one FOV and more than MIN_EPITHELIAL_CELLS
    epithelial cells over all their FOVs."""
    cells = cells[cells["fov"].isin(fovs["FOV"])]
    patient = cells["fov"].map(fovs.set_index("FOV")["Biopsy"])
    per_patient = (cells.assign(muscle=cells["in_Muscle"].astype(bool),
                                epithelial=cells["population"].eq("Epithel"))
                   .groupby(patient).agg(muscle=("muscle", "any"), epithelial=("epithelial", "sum")))
    kept = per_patient["muscle"] & (per_patient["epithelial"] > MIN_EPITHELIAL_CELLS)
    return per_patient.index[kept]


def patients_of(prediction, cells, fovs):
    """The FOVs of the patients this prediction uses, each with its side."""
    if not prediction.get("controls"):
        fovs = fovs[fovs["Biopsy_ID"].notna()]
    positive, negative, side = sides(prediction, fovs)
    fovs = fovs.assign(side=side, positive=positive, negative=negative).dropna(subset=["side"])
    if prediction["only_patients_with_muscle_and_epithelium"]:
        kept = with_muscle_and_epithelium(cells, fovs)
        print(f"{name_of(prediction)}: kept {len(kept)} of {fovs['Biopsy'].nunique()} patients "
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
    """Per row of the unit: its side (1 or 0) and its patient."""
    by_unit = fovs.groupby(UNIT_COLUMNS[unit])
    return by_unit["side"].first().astype(int), by_unit["Biopsy"].first()


# ---------------------------------------------------------------------------
# Tables: one row per patient (Biopsy) or per FOV
# ---------------------------------------------------------------------------

def rule_table(rules, fovs, unit, feature, min_patients):
    """Unit x rule. 'share of FOVs': the share of the unit's FOVs where the rule was
    mined (0 or 1 for a single FOV). 'mean lift' / 'mean conviction': that metric
    averaged over the unit's FOVs, 1 where the rule was not mined. Keeps rules mined
    in at least min_patients of the patients."""
    n_fovs = fovs.groupby(unit)["FOV"].nunique()
    by_fov = fovs.set_index("FOV", drop=False)
    metric = FEATURES[feature]
    rules = rules.assign(unit=rules["FOV"].map(by_fov[unit]),
                         patient=rules["FOV"].map(by_fov["Biopsy"]),
                         value=1.0 if metric is None else rules[metric] - 1)

    patients_with = rules.groupby("Rule")["patient"].nunique() / fovs["Biopsy"].nunique()
    kept = patients_with.index[patients_with >= min_patients]
    rules = rules[rules["Rule"].isin(kept)]

    table = (rules.pivot_table(index="unit", columns="Rule", values="value", aggfunc="sum")
             .reindex(n_fovs.index).fillna(0).div(n_fovs, axis=0))
    return table if metric is None else table + 1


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
    """((rule set, feature, min patients), table) for every setting in the grid. The first
    are references with no rules: cell composition, each severity score alone (not with
    controls, which have no score), and the Paneth share. The "all sizes" rule sets only
    when some rule is bigger than pairwise; otherwise they would repeat the pairwise ones."""
    unit = UNIT_COLUMNS[unit]
    rules = rules[rules["FOV"].isin(fovs["FOV"])]
    sizes = dh.n_items(rules)
    rule_sets = {name: (kinds, pairwise) for name, (kinds, pairwise) in RULE_SETS.items()
                 if pairwise or (sizes > dh.PAIRWISE_ITEMS).any()}
    yield (COMPOSITION, "", np.nan), composition_table(cells, fovs, unit)
    for column in SEVERITY if fovs["Biopsy_ID"].notna().all() else []:
        yield (f"{column} only", "", np.nan), severity_table(fovs, unit, column)
    yield (PANETH, "", np.nan), paneth_table(cells, fovs, unit)
    for (name, (kinds, pairwise)), feature, share in itertools.product(
            rule_sets.items(), FEATURES, MIN_PATIENTS):
        chosen = rules["Kind"].isin(kinds)
        if pairwise:
            chosen &= sizes == dh.PAIRWISE_ITEMS
        yield (name, feature, share), rule_table(rules[chosen], fovs, unit, feature, share)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def new_model(model, table):
    """A fresh, unfitted model, sized for this table."""
    return azulay(table.shape[1]) if model == AZULAY else MODELS[model]()


def score(table, is_positive, patient_of, model):
    """Predict each patient's rows from all the other patients, and count how many were
    right.

    Each row gets a lean: above 0 means "+". It is the chance of "+" minus 0.5, or for
    the SVM its signed distance from the line."""
    y = is_positive.loc[table.index].to_numpy()
    estimator = new_model(model, table)
    method = "predict_proba" if hasattr(estimator, "predict_proba") else "decision_function"
    found = cross_val_predict(estimator, table.to_numpy(), y, cv=LeaveOneGroupOut(),
                              groups=patient_of.loc[table.index].to_numpy(), method=method)
    lean = found[:, 1] - 0.5 if method == "predict_proba" else found
    predicted = (lean > 0).astype(int)
    return {
        "balanced_accuracy": 100 * balanced_accuracy_score(y, predicted),
        "auc": 100 * roc_auc_score(y, lean),
        "positive_right": 100 * (predicted[y == 1] == 1).mean(),
        "negative_right": 100 * (predicted[y == 0] == 0).mean(),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
    }


def weights_of(table, is_positive, model):
    """The model's weight for each rule, fitted once on all rows."""
    fitted = new_model(model, table).fit(table.to_numpy(), is_positive.loc[table.index].to_numpy())
    return pd.Series(fitted[-1].coef_[0], index=table.columns, name="weight")


def run_one(table, is_positive, patient_of, model):
    """One run: its scores, and for a logistic model its weights (else None)."""
    weights = weights_of(table, is_positive, model) if "logistic" in model else None
    return score(table, is_positive, patient_of, model), weights


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def name_of(prediction):
    """e.g. cortico_response, or cause_of_death_nrm_muscle with a value and the filter,
    or cortico_response_no_muscle.
    Safe for a file name: '<30' becomes 'under30', '>100' becomes 'over100'."""
    muscle = "muscle" if prediction["only_patients_with_muscle_and_epithelium"] else None
    no_muscle = "no_muscle" if prediction["without_muscle"] else None
    parts = (prediction["target"], prediction["value"], muscle, no_muscle)
    name = "_".join(str(part) for part in parts if part is not None).lower()
    name = name.replace("<", "under").replace(">", "over")
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def output_path(prediction, kind, unit, ext="csv"):
    """output/<kind>_<prediction>_<unit>.<ext>, e.g. runs_cortico_response_patient.csv."""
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
    best = logistic[logistic["min_patients"].notna()]["balanced_accuracy"].idxmax()
    chosen = weights[best]
    chosen = chosen[chosen != 0].sort_values(key=abs, ascending=False)
    path = output_path(prediction, "weights", unit)
    setting = runs.loc[best, ["rule_set", "feature", "min_patients", "model", "balanced_accuracy", "auc"]]
    chosen.rename_axis("rule").reset_index().assign(**setting).to_csv(path, index=False)
    print(f"saved {path}  ({', '.join(map(str, setting))})")


def composition_runs(runs):
    """{key: row of runs} of the logistic cell composition runs whose weights are saved: "best", the
    best of them, and "rules' model", the one with the best rule run's model (none when that model
    is not logistic)."""
    rules = runs[runs["min_patients"].notna()]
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
    """The share of searches, the real one included, whose best is at least the real best:
    the chance that picking the best run gets this high on labels that mean nothing."""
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
