"""Rules that change, or stay, across a score's groups, per organ and kind: the tests behind the rule trend figures."""
from pathlib import Path

import pandas as pd

import data_helper as dh
import differential_stats as ds
import rule_metrics as rm

LEVEL = "FOV" # FOV / patient
COVERAGE_UNIT = "Biopsy"  # Biopsy / PatientID; descriptive third column only
MAX_RULES = 4
MIN_SHARE = 0.1
MIN_TESTABLE = {"FOV": 10, "patient": 3}
MAX_FDR = 0.05
STABLE_SHARE = 0.5
MAX_SPREAD = 0.1
INCLUDE_MUSCLE = False
KINDS = (rm.ATTRACTS, rm.AVOIDS)
ORGANS = ("Colon", "Duodenum")
TRENDS = {  # groups in order, and whether all are tested at once rather than the first against the last
    "Pathological score": (["Control", "Mild", "Severe"], False),
    "Clinical score": (["Control", "Mild", "Severe"], False),
    "Pathological stage": (["Control", 0, 1, 2, 3], False),
    "GI stage": (["Control", 0, 1, 2, 3], False),
    "Cortico Response": (["Responder", "Non-responder"], False),
    "Days after Transplant grouped": (["<30", "30-100", ">100"], True),
}
TITLES = {"Days after Transplant grouped": "Days after transplantation"}
SPLIT_BY = "Clinical score"  # None / Clinical score / Pathological score
SPLIT_TREND = "Days after Transplant grouped"
SPLIT_LINES = {"Mild early → Severe late": ("Mild", "Severe"), "Severe early → Mild late": ("Severe", "Mild")}


def load(result_csv_dir=None, dataset="MIBIGutCsv"):
    """Cells, FOVs, the pairwise rules, and per kind a rule x FOV table: 1 has the rule,
    0 testable without it, NaN not testable."""
    cells, fovs, rules = ds.load_rules(INCLUDE_MUSCLE, result_csv_dir, dataset)
    settings = rm.settings_of_run(Path(result_csv_dir).parent) if result_csv_dir else None
    fields = rm.Fields(cells, settings=settings)
    has_rule = {kind: ds.direction_matrix(ds.state_tables(rules, cells, fovs["FOV"], kinds=(kind,), fields=fields)[2],
                                          1 if kind == rm.ATTRACTS else -1)
                for kind in KINDS}
    return cells, fovs, rules, has_rule


def trend_result(fovs, has_rule, organ, trend, level):
    """`ds.trend_test` on the organ's FOVs, or on its patients: one per patient and group,
    with the rule when any of their FOVs has it; with the units per group as 'units', and for SPLIT_TREND
    at FOV level its `split_lines` as 'lines' when SPLIT_BY is set.
    `coverage_found` counts distinct COVERAGE_UNITs with a positive FOV, `coverage_tested` those with a testable one;
    `coverage_units` counts all in the group."""
    order, all_groups = TRENDS[trend]
    fovs = fovs[fovs["Organ"].eq(organ)]
    values, groups = has_rule[fovs["FOV"]], fovs.set_index("FOV")[trend]
    patients, patient_groups = ds.per_patient(values, fovs, trend, "max")
    if level == "patient":
        values, groups = patients, patient_groups
    result = ds.trend_test(values, groups, order, all_groups, MIN_TESTABLE[level], MIN_SHARE)
    if result is None:
        return None
    if result and SPLIT_BY and trend == SPLIT_TREND and level == "FOV":
        result["lines"] = split_lines(fovs, values.loc[result["p"].index], trend, result["found"].columns)
    coverage, coverage_groups = (patients, patient_groups) if COVERAGE_UNIT == "PatientID" else ds.per_unit(
        has_rule[fovs["FOV"]], fovs, trend, COVERAGE_UNIT, "max")
    coverage_found, coverage_tested = ds.counts_by(coverage.loc[result["p"].index], coverage_groups)
    return result | {"units": groups.value_counts(),
                     "coverage_found": coverage_found.reindex(columns=result["found"].columns),
                     "coverage_tested": coverage_tested.reindex(columns=result["found"].columns),
                     "coverage_units": coverage_groups.value_counts(),
                     "coverage_label": {"Biopsy": "Biopsies", "PatientID": "Patients"}[COVERAGE_UNIT]}


def shares(values, groups):
    """Per rule and group, the % of its testable units with the rule; NaN where none is testable."""
    found, tested = ds.counts_by(values, groups)
    return 100 * found / tested.where(tested > 0)


def split_lines(fovs, values, trend, groups):
    """Per line of SPLIT_LINES, its first and last stage and a rule x group table: the % of testable FOVs with the rule
    among its first SPLIT_BY stage in the first of `groups` and its last stage in the last, and among all
    FOVs of each group in between; no row for a rule not testable at either end."""
    fovs = fovs.set_index("FOV")
    by_stage = shares(values, fovs[trend].astype(str) + " " + fovs[SPLIT_BY].astype(str))
    middle = shares(values, fovs[trend]).reindex(columns=groups[1:-1])
    ends = [groups[0], groups[-1]]
    return {label: (first, last, by_stage.reindex(columns=[f"{ends[0]} {first}", f"{ends[1]} {last}"]).set_axis(ends, axis=1)
                    .dropna().join(middle).reindex(columns=groups))
            for label, (first, last) in SPLIT_LINES.items()}


def all_results(fovs, has_rule):
    """`trend_result` at LEVEL per organ, trend and kind, those with a test only."""
    results = {(LEVEL, organ, trend, kind): trend_result(fovs, has_rule[kind], organ, trend, LEVEL)
               for organ in ORGANS for trend in TRENDS for kind in KINDS}
    return {key: result for key, result in results.items() if result is not None}


def summary(results):
    """Rules tested and passing MAX_FDR, per organ, trend and kind, a column pair per level."""
    table = pd.DataFrame({key: {"tested": len(result["p"]), "passed": result["fdr"].le(MAX_FDR).sum()}
                          for key, result in results.items()}).T
    table.index.names = ["level", "organ", "trend", "kind"]
    return table.unstack("level")


def changed(result, level):
    """Every rule that passes MAX_FDR, lowest p first."""
    return result["p"][result["fdr"].le(MAX_FDR)].sort_values().index


def stable(result, level, *, min_testable=None):
    """Rules meeting STABLE_SHARE in every group with spread at most MAX_SPREAD, smallest first.
    Each group needs min_testable units, defaulting to MIN_TESTABLE[level]."""
    if min_testable is None:
        min_testable = MIN_TESTABLE[level]
    share = result["found"] / result["tested"]
    common = share.ge(STABLE_SHARE).all(axis=1) & result["tested"].ge(min_testable).all(axis=1)
    spread = (share.max(axis=1) - share.min(axis=1))[common]
    return spread[spread.le(MAX_SPREAD)].sort_values().index


def picked(results, level, pick):
    """Per organ, trend and kind of `level`: the organ, trend, kind, its result and the rules `pick`
    chooses; only when it chooses any."""
    for (at, organ, trend, kind), result in results.items():
        chosen = pick(result, level) if at == level else []
        if len(chosen):
            yield organ, trend, kind, result, chosen


def end_networks(fovs, has_rule, organ, trend, unit="FOV", min_share=0.2):
    """{group: one row per rule, with 'center', 'neighbor', 'Kind' and 'Share'} for the first and the last group of
    `trend` in `organ`: the share of the group's testable `unit`s ("FOV", or "Biopsy", with the rule when any of
    its FOVs has it) with the rule. Rules under `min_share` in both groups are left out, and in each group those
    not found there or testable in fewer than MIN_TESTABLE units."""
    fovs = fovs[fovs["Organ"].eq(organ)]
    ends = [TRENDS[trend][0][0], TRENDS[trend][0][-1]]
    fewest = MIN_TESTABLE["FOV" if unit == "FOV" else "patient"]
    rows = []
    for kind, table in has_rule.items():
        values, groups = table[fovs["FOV"]], fovs.set_index("FOV")[trend]
        if unit != "FOV":
            values, groups = ds.per_unit(values, fovs, trend, unit, "max")
        found, tested = ds.counts_by(values, groups[groups.isin(ends)])
        share = (found / tested).where(tested.ge(fewest))
        rows.append(share[share.ge(min_share).any(axis=1)].assign(Kind=kind))
    share = pd.concat(rows)
    share[["center", "neighbor"]] = [rule.split(" -> ") for rule in share.index]
    return {group: share.assign(Share=share[group].astype(float))[["center", "neighbor", "Kind", "Share"]].query("Share > 0")
            for group in ends}


def panels_for(results, level, pick, with_fdr, max_rules=None, cells=None):
    """Per organ and trend, titled 'organ | trend' (its TITLES name when it has one), a block per kind with
    the first `max_rules` (all when None) rules `pick` chooses, plus coverage counts and totals;
    with `cells`, each rule's class."""
    panels = {}
    for organ, trend, kind, result, chosen in picked(results, level, pick):
        chosen = chosen[:max_rules]
        block = {"found": result["found"].loc[chosen], "tested": result["tested"].loc[chosen], "kind": kind,
                 "unit": level, "units": result["units"],
                 "coverage_found": result["coverage_found"].loc[chosen],
                 "coverage_tested": result["coverage_tested"].loc[chosen],
                 "coverage_units": result["coverage_units"], "coverage_label": result["coverage_label"]}
        if cells is not None:
            block["classes"] = dh.rule_class(chosen, cells)
        if "lines" in result:
            block["lines"] = result["lines"]
        panels.setdefault(f"{organ} | {TITLES.get(trend, trend)}", []).append(
            block | ({"fdr": result["fdr"].loc[chosen], "p_value": result["p"].loc[chosen]} if with_fdr else {}))
    return panels
