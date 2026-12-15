"""Run the original rule-setting and model search for each prediction and unit, in parallel.

Each run predicts biopsies/FOVs from other people, holding out all biopsies per person. Each
prediction and unit gets its own runs, weights and plot files in output/, saved as soon
as its last run finishes.

    python run_predictions.py                        # run, save and plot
    python run_predictions.py --plot                 # plot the saved runs again without rerunning
    python run_predictions.py --composition-weights  # only the cell composition weights, from the saved runs
    python run_predictions.py --only pathological_score  # only these predictions (names as in output/), with any flag above
"""
import os
import sys
import time
from collections import Counter

import pandas as pd
from joblib import Parallel, cpu_count, delayed

import prediction_search as ps
import prediction_vis as pv

CORTICO = dict(target="Cortico Response", value=None, positive="Responder",
               only_biopsies_with_muscle_and_epithelium=False, without_muscle=False)
NRM = dict(target="Cause of death", value="NRM", positive=None,
           only_biopsies_with_muscle_and_epithelium=False, without_muscle=False)
SURVIVAL = dict(target="Survival at follow-up", value=None, positive="Survived",
                only_biopsies_with_muscle_and_epithelium=False, without_muscle=False)
EARLY = dict(target="Days after Transplant grouped", value="<30", positive=None,
             only_biopsies_with_muscle_and_epithelium=False, without_muscle=False)
LATE = dict(target="Days after Transplant grouped", value=">100", positive=None,
            only_biopsies_with_muscle_and_epithelium=False, without_muscle=False)
DIAGNOSIS = dict(target="Diagnosis", value=None, positive="AML",
                 only_biopsies_with_muscle_and_epithelium=False, without_muscle=False)
STAGE = dict(target="Pathological score", value=None, positive="Severe", negative="Control",
             controls=True, only_biopsies_with_muscle_and_epithelium=False, without_muscle=False)
CLINICAL_STAGE = {**STAGE, "target": "Clinical score"}

VERSIONS = [{},
            {"only_biopsies_with_muscle_and_epithelium": True},
            {"without_muscle": True}]
PREDICTIONS = [{**prediction, **version}
               for prediction in (CORTICO, NRM, SURVIVAL, EARLY, LATE, DIAGNOSIS, STAGE, CLINICAL_STAGE)
               for version in VERSIONS]
UNITS = ["biopsy", "FOV"]


def log(message, pid=None):
    """One line: time, the process that did the work, the message."""
    print(f"{time.strftime('%H:%M:%S')}  pid {pid or os.getpid():>6}  {message}", flush=True)


def all_jobs(cells, fovs, rules):
    """Every rule setting and model, plus references, for each prediction and unit."""
    jobs = []
    for prediction in PREDICTIONS:
        biopsies = ps.biopsies_of(prediction, cells, fovs)
        positive, negative = biopsies["positive"].iloc[0], biopsies["negative"].iloc[0]
        sides = biopsies.groupby("Biopsy")["side"].first()
        log(f"--- {ps.name_of(prediction)}: {int(sides.sum())} {positive}, "
            f"{int((sides == 0).sum())} {negative} biopsies ---")
        for unit in UNITS:
            is_positive, person_of = ps.labels(biopsies, unit)
            before = len(jobs)
            for (rule_set, feature, share), table, rule_input in ps.all_tables(
                    ps.rules_for(prediction, rules), ps.cells_for(prediction, cells), biopsies, unit):
                for model in ps.MODELS:
                    about = dict(organ=ps.ORGAN, target=prediction["target"],
                                 positive=positive, negative=negative, unit=unit,
                                 rule_set=rule_set, feature=feature, min_biopsies=share,
                                 model=model, n_features=table.shape[1])
                    jobs.append(((prediction, about), (table, is_positive, person_of, model, rule_input)))
            log(f"[{ps.name_of(prediction)} | {unit}] built {len(jobs) - before} runs")
    return jobs


def group_of(job):
    """The prediction x unit a job belongs to: one set of saved files."""
    (prediction, about), _ = job
    return ps.name_of(prediction), about["unit"]


def run_numbered(i, args):
    """One run, with its place in the job list and the process that ran it."""
    return i, os.getpid(), ps.run_one(*args)


def save_group(jobs, results, group):
    """The runs CSV, weights and plot of one prediction x unit, rows in grid order."""
    rows, weights = [], {}
    for i, job in enumerate(jobs):
        if group_of(job) == group:
            (prediction, about), _ = job
            scores, job_weights = results[i]
            if job_weights is not None:
                weights[len(rows)] = job_weights
            rows.append({**about, **scores})
    runs = pd.DataFrame(rows).round(1)
    ps.save(prediction, about["unit"], runs, weights)
    pv.plot_runs(prediction, about["unit"], runs)


def run_all(jobs):
    """Every job on every core. A line as each run finishes; a prediction x unit is saved
    as soon as its last run is in."""
    left = Counter(group_of(job) for job in jobs)
    results = {}
    finished = Parallel(n_jobs=-1, return_as="generator_unordered")(
        delayed(run_numbered)(i, args) for i, (_, args) in enumerate(jobs))
    for done, (i, pid, result) in enumerate(finished, 1):
        results[i] = result
        group = group_of(jobs[i])
        about, scores = jobs[i][0][1], result[0]
        share = "" if pd.isna(about["min_biopsies"]) else about["min_biopsies"]
        log(f"[{group[0]} | {group[1]}] [{done:>4}/{len(jobs)}]  {about['rule_set']:34} "
            f"{about['feature']:16} {share:>4} {about['model']:26} {about['n_features']:>6} "
            f"features  {scores['balanced_accuracy']:5.1f}%  ({about['positive']} "
            f"{scores['positive_correct']}/{scores['n_positive']}, {about['negative']} "
            f"{scores['negative_correct']}/{scores['n_negative']})  AUC {scores['auc']:3.0f}", pid)
        left[group] -= 1
        if left[group] == 0:
            log(f"[{group[0]} | {group[1]}] all runs done, saving")
            save_group(jobs, results, group)


def save_composition_weights(cells, fovs):
    """The cell composition weights of every prediction and unit, fitted again for the runs
    ps.composition_runs picks from the saved runs CSV."""
    for prediction in PREDICTIONS:
        biopsies = ps.biopsies_of(prediction, cells, fovs)
        for unit in UNITS:
            runs = pd.read_csv(ps.output_path(prediction, "runs", unit))
            is_positive, person_of = ps.labels(biopsies, unit)
            table = ps.composition_table(ps.cells_for(prediction, cells), biopsies, ps.UNIT_COLUMNS[unit])
            weights = {row: ps.weights_of(table, is_positive, runs.loc[row, "model"], person_of)
                       for row in ps.composition_runs(runs).values()}
            ps.save_composition_weights(prediction, unit, runs, weights)


if __name__ == "__main__":
    if "--only" in sys.argv:
        names = sys.argv[sys.argv.index("--only") + 1:]
        PREDICTIONS = [prediction for prediction in PREDICTIONS if ps.name_of(prediction) in names]
    if "--plot" in sys.argv:
        for prediction in PREDICTIONS:
            for unit in UNITS:
                pv.plot_runs(prediction, unit, pd.read_csv(ps.output_path(prediction, "runs", unit)))
    elif "--composition-weights" in sys.argv:
        cells, fovs, _ = ps.load_data()
        save_composition_weights(cells, fovs)
    else:
        log(f"=== Label prediction: {len(PREDICTIONS)} predictions x {len(UNITS)} units "
            f"({', '.join(UNITS)}), {cpu_count()} cores ===")
        log("loading data ...")
        start = time.time()
        data = ps.load_data()
        log(f"data loaded in {time.time() - start:.0f} s")
        jobs = all_jobs(*data)
        log(f"=== {len(jobs)} runs, starting ===")
        run_all(jobs)
        log(f"=== all done in {(time.time() - start) / 60:.0f} min ===")
