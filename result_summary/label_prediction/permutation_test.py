"""Does the best original rule/model search score beat shuffled outcomes?

Shuffle whole person blocks among people with matching biopsy counts and refit the
entire original search. Each real or shuffled search is one parallel job.

    python permutation_test.py
"""
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed

import prediction_search as ps
import prediction_vis as pv
from run_predictions import CORTICO, log

PREDICTION = {**CORTICO, "without_muscle": True}
UNIT = "biopsy"
N_SHUFFLES = 100


def rule_tables(cells, fovs, rules):
    """Every rule table (no references), biopsy outcomes and person groups."""
    biopsies = ps.biopsies_of(PREDICTION, cells, fovs)
    is_positive, person_of = ps.labels(biopsies, UNIT)
    tables = [(table, rule_input) for (_, _, share), table, rule_input in ps.all_tables(
                  ps.rules_for(PREDICTION, rules), cells, biopsies, UNIT)
              if pd.notna(share)]
    return tables, is_positive, person_of


def best_of_search(tables, is_positive, person_of, seed=None):
    """Best balanced accuracy and AUC over every rule setting and model."""
    if seed is not None:
        is_positive = ps.shuffled_labels(is_positive, person_of, np.random.default_rng(seed))
    scores = pd.DataFrame(ps.score(table, is_positive, person_of, model, rule_input)
                          for table, rule_input in tables for model in ps.MODELS)
    return {"real": seed is None, "seed": seed, **scores[["balanced_accuracy", "auc"]].max()}


if __name__ == "__main__":
    log(f"=== Permutation test: {ps.name_of(PREDICTION)} | {UNIT}, real labels + "
        f"{N_SHUFFLES} shuffles, {cpu_count()} cores ===")
    start = time.time()
    tables, is_positive, person_of = rule_tables(*ps.load_data())
    log(f"data loaded; each search is {len(tables)} rule tables x {len(ps.MODELS)} models")

    seeds = [None, *range(N_SHUFFLES)]
    rows = []
    searches = Parallel(n_jobs=-1, return_as="generator_unordered")(
        delayed(best_of_search)(tables, is_positive, person_of, seed) for seed in seeds)
    for done, row in enumerate(searches, 1):
        rows.append(row)
        labels = "real labels" if row["real"] else f"shuffle {row['seed']}"
        log(f"[{done:>3}/{len(seeds)}] {labels:12} best {row['balanced_accuracy']:5.1f}% right, "
            f"AUC {row['auc']:5.1f}")

    results = pd.DataFrame(rows).sort_values("seed", na_position="first").round(1)
    path = ps.output_path(PREDICTION, "permutation", UNIT)
    os.makedirs(ps.OUT_DIR, exist_ok=True)
    results.to_csv(path, index=False)
    log(f"saved {path}")
    for column in ["balanced_accuracy", "auc"]:
        log(f"p-value for best {column}: {ps.p_value(results, column):.3f}")
    pv.plot_permutation(PREDICTION, UNIT)
    log(f"=== all done in {(time.time() - start) / 60:.0f} min ===")
