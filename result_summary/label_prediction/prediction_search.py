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
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import data_helper as dh

ORGAN = "Duodenum"
OUT_DIR = os.path.join(HERE, "output")
MIN_EPITHELIAL_CELLS = 50     # with the muscle filter on, a biopsy needs more than this many
UNIT_COLUMNS = {"biopsy": "Biopsy", "FOV": "FOV"}

# Original search settings. The comparison's fixed settings live in comparison/rules_ours.py.
RULE_SETS = {
    "Attraction, pairwise": (["attracts"], True),
    "Attraction, all sizes": (["attracts"], False),
    "Attraction + avoidance, pairwise": (["attracts", "avoids"], True),
    "Attraction + avoidance, all sizes": (["attracts", "avoids"], False),
}
COMPOSITION = "Cell composition"
SEVERITY = ["Pathological score", "Clinical score"]
PANETH = "Paneth share of epithelium"
FEATURE_METRICS = {"share of FOVs": None, "mean lift": "Lift", "mean bounded conviction": "Conviction"}
FEATURES = list(FEATURE_METRICS)
MIN_BIOPSIES = [0, 0.1, 0.2, 0.3]
RULE_MAX_ITEMS = 4
RULE_MAX_FDR = 0.05
C_VALUES = np.logspace(-4, 4, 10)
INNER_FOLDS = 5


def logistic(l1_ratio):
    """Tune the original ten penalty strengths, keeping each person's biopsies together."""
    return lambda: make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=C_VALUES, cv=INNER_FOLDS, scoring="balanced_accuracy",
                             l1_ratios=(l1_ratio,), solver="liblinear",
                             class_weight="balanced", max_iter=5000))


def azulay(n_columns):
    """Azulay et al.'s model: z-score, up to two principal components, linear SVM."""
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

@dataclass
class RuleTable:
    """Prepared features and biopsy presence, reused across folds and models."""
    values: pd.DataFrame
    presence: pd.DataFrame
    biopsies: pd.Series
    infinity_share: pd.DataFrame | None = None
    finite_max: pd.DataFrame | None = None

    def select(self, min_biopsies, train=None):
        """Select columns by prevalence among training biopsies only."""
        if train is not None:
            train = pd.Index(train)
        biopsies = self.presence.index if train is None else self.biopsies.loc[train].unique()
        share = self.presence.loc[biopsies].mean()
        columns = share.index[(share > 0) & (share >= min_biopsies)]
        values = self.values.loc[:, columns]
        if self.infinity_share is not None:
            # Preserve the old training-only replacement for non-finite lift.
            finite = self.finite_max if train is None else self.finite_max.loc[train]
            ceiling = finite[columns].max().fillna(2).clip(lower=2)
            values = values + self.infinity_share[columns].mul(ceiling, axis=1)
        return values


def prepare_rule_table(rules, fovs, unit, feature):
    """Build feature values and biopsy presence once, without using outcome labels.

    Bounded conviction is (c - 1) / (c + 1), applied per FOV before averaging.
    Zero becomes -1, independence becomes 0, and infinity becomes 1.
    """
    images = fovs.set_index("FOV", drop=False)
    rows = pd.Index(sorted(fovs[unit].unique()), name=unit)
    biopsies = images["Biopsy"].groupby(images[unit]).first().reindex(rows)
    rules = rules[rules["FOV"].isin(images.index)]
    presence = pd.crosstab(rules["FOV"], rules["Rule"]) if not rules.empty else pd.DataFrame()
    presence = presence.reindex(images.index, fill_value=0).gt(0)
    metric = FEATURE_METRICS[feature]
    if metric is None:
        values = presence.astype(float)
    else:
        values = (rules.pivot_table(index="FOV", columns="Rule", values=metric, aggfunc="first")
                  if not rules.empty else pd.DataFrame())
        values = values.reindex(index=images.index, columns=presence.columns).fillna(1)
        if metric == "Conviction":
            values = 1 - 2 / (values + 1)  # Equivalent formula that also handles infinity.
    infinity_share = finite_max = None
    if metric == "Lift" and np.isinf(values.to_numpy()).any():
        infinite = np.isinf(values)
        infinity_share = infinite.groupby(images[unit]).mean().reindex(rows)
        finite_max = values.where(~infinite).groupby(images[unit]).max().reindex(rows)
        values = values.mask(infinite, 0)
    return RuleTable(values.groupby(images[unit]).mean().reindex(rows),
                     presence.groupby(images["Biopsy"]).max(), biopsies,
                     infinity_share, finite_max)


def rule_table(rules, fovs, unit, feature, min_biopsies, train=None):
    """One table for direct use; prediction workflows prepare once and reuse select()."""
    return prepare_rule_table(rules, fovs, unit, feature).select(min_biopsies, train)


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
    """Every original rule setting and reference, with inputs for training-only filtering."""
    unit = UNIT_COLUMNS[unit]
    rules = rules[rules["FOV"].isin(fovs["FOV"])]
    yield (COMPOSITION, "", np.nan), composition_table(cells, fovs, unit), None
    for column in SEVERITY if fovs["Biopsy_ID"].notna().all() else []:
        yield (f"{column} only", "", np.nan), severity_table(fovs, unit, column), None
    yield (PANETH, "", np.nan), paneth_table(cells, fovs, unit), None
    sizes = dh.n_items(rules)
    rule_sets = {name: (kinds, pairwise) for name, (kinds, pairwise) in RULE_SETS.items()
                 if pairwise or sizes.gt(dh.PAIRWISE_ITEMS).any()}
    for (name, (kinds, pairwise)), feature in itertools.product(rule_sets.items(), FEATURES):
        chosen = rules["Kind"].isin(kinds) & sizes.le(RULE_MAX_ITEMS)
        if pairwise:
            chosen &= sizes.eq(dh.PAIRWISE_ITEMS)
        prepared = prepare_rule_table(rules[chosen], fovs, unit, feature)
        for share in MIN_BIOPSIES:
            yield (name, feature, share), prepared.select(share), (prepared, share)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def new_model(model, table):
    """A fresh, unfitted model, sized for this table."""
    if table.shape[1] == 0:
        return DummyClassifier(strategy="prior")
    return azulay(table.shape[1]) if model == AZULAY else MODELS[model]()


def fit_model(table, is_positive, person_of, model):
    """Fit on these rows; logistic penalty tuning also holds whole people out."""
    side, people = is_positive.loc[table.index], person_of.loc[table.index]
    fitted = new_model(model, table)
    classifier = fitted[-1] if isinstance(fitted, Pipeline) else fitted
    if isinstance(classifier, LogisticRegressionCV):
        n_folds = min(INNER_FOLDS, int(people.groupby(side).nunique().min()))
        if n_folds < 2:
            raise ValueError("Penalty tuning needs at least two training people in each outcome group.")
        folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=0)
        classifier.cv = list(folds.split(table, side, groups=people))
    return fitted.fit(table.to_numpy(), side.to_numpy())


def score(table, is_positive, person_of, model, rule_input=None):
    """Predict biopsies/FOVs from other people, with training-only rule filtering."""
    side = is_positive.loc[table.index]
    lean = pd.Series(index=table.index, dtype=float)
    if rule_input is not None:
        prepared, min_biopsies = rule_input
    for train, test in person_folds(side, person_of):
        values = prepared.select(min_biopsies, train) if rule_input is not None else table
        values = values.loc[:, values.loc[train].notna().any()]
        fitted = fit_model(values.loc[train], side, person_of, model)
        test_values = values.loc[test].to_numpy()
        lean.loc[test] = (fitted.predict_proba(test_values)[:, 1] - 0.5
                          if hasattr(fitted, "predict_proba") else fitted.decision_function(test_values))
    y = side.to_numpy()
    predicted = lean.gt(0).to_numpy().astype(int)
    return {
        "balanced_accuracy": 100 * balanced_accuracy_score(y, predicted),
        "auc": 100 * roc_auc_score(y, lean),
        "positive_right": 100 * (predicted[y == 1] == 1).mean(),
        "negative_right": 100 * (predicted[y == 0] == 0).mean(),
        "positive_correct": int((predicted[y == 1] == 1).sum()),
        "negative_correct": int((predicted[y == 0] == 0).sum()),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
    }


def weights_of(table, is_positive, model, person_of):
    """The model's weight for each rule, fitted once on all rows."""
    if table.shape[1] == 0:
        return pd.Series(dtype=float, name="weight")
    fitted = fit_model(table, is_positive, person_of, model)
    return pd.Series(fitted[-1].coef_[0], index=table.columns, name="weight")


def run_one(table, is_positive, person_of, model, rule_input=None):
    """One run: its scores, and for a logistic model its weights (else None)."""
    weights = weights_of(table, is_positive, model, person_of) if "logistic" in model else None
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
