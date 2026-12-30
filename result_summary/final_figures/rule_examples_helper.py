"""Example FOVs for the rule trends, the PCA loadings and the prediction weights: which FOVs to show for a
rule, and how each of their cells counts for it, from the mining's own patches and weights."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from spatial_association_rules import Method, Settings, Weighting
from spatial_association_rules import transactions as tr

import data_helper as dh
import rule_metrics as rm
import rule_trends_helper as rt
import rules_per_fov_helper as rf


def run_settings():
    """The mining settings of the run the results come from, read from its run_config.json."""
    saved = json.loads((Path(dh.RESULT_CSV_PATH).parent / "run_config.json").read_text())["settings"]
    saved.pop("decay_distance")
    return Settings(**saved | {"weighting": Weighting(saved["weighting"]), "method": Method(saved["method"])})


SETTINGS = run_settings()


def rule_scores(cells, rule):
    """For one FOV's `cells` and `rule` (centre, neighbour), with the mining's patches and weights:
    per centre cell, how much of the neighbour type its patch holds (0 to 1, 0 when the mining drops
    its patch); per neighbour cell, its weight in the closest centre cell's patch, 0 when in none;
    NaN for every other cell."""
    center, neighbor = rule
    coords, labels = cells[["x_um", "y_um"]].to_numpy(), cells["cell type"].astype(str).to_numpy()
    patches = [patch for patch in tr.measure_patches(tr.find_patches(coords, SETTINGS), coords, SETTINGS)
               if not tr.is_crowded_by_one_type(labels[patch.members], SETTINGS.max_one_type_share)]
    found, _ = tr.build_transactions(patches, labels, SETTINGS)
    held = np.array([transaction.get(tr.item_of(neighbor, tr.NEIGHBOR), 0.0) for transaction in found])
    centers = np.array([patch.center for patch in patches])
    of_center = labels[centers] == center
    score = np.where(np.isin(labels, rule), 0.0, np.nan)
    score[centers[of_center]] = held[of_center]
    for patch in (patch for patch, mine in zip(patches, of_center) if mine):
        near = labels[patch.neighbors] == neighbor
        score[patch.neighbors[near]] = np.fmax(score[patch.neighbors[near]], patch.weights[near])
    return pd.Series(score, index=cells.index)


def load():
    """Everything the examples need: cells, FOVs, the rule trend results and has-rule tables, every
    pairwise rule with its cell types, those that pass, and the cells per FOV and type."""
    cells, fovs, _, has_rule = rt.load()
    all_rules = rf.with_cells(rf.load(fovs["FOV"]))
    return SimpleNamespace(cells=cells, fovs=fovs, results=rt.all_results(fovs, has_rule), has_rule=has_rule,
                           all_rules=all_rules, passed=rf.passed(all_rules), fields=rm.Fields(cells),
                           counts=pd.crosstab(cells["fov"], cells["cell type"].astype(str)))


def pick_fov(data, has, rule, fovs, found):
    """Of `fovs`, the one where `has` (1 has the rule, 0 testable without it) is `found` and the rarer cell
    type of `rule` has the most cells; None when there is none."""
    fovs = has[fovs].index[has[fovs].eq(found)]
    if not len(fovs):
        return None
    return data.counts.loc[fovs, list(rule)].min(axis=1).idxmax()


def pick_side(data, has, rule, kind, fovs, found):
    """`pick_fov`, a FOV without the rule taken among the `unmined` when any is."""
    fov = pick_fov(data, has, rule, fovs, found)
    if not found:
        fov = pick_fov(data, has, rule, unmined(data, fovs, kind, rule), 0) or fov
    return fov


def picked_row(data, kind, name, rule, group, found, fov):
    """A row of the picks table."""
    return {"kind": kind, "rule": name, "group": group, "has rule": bool(found), "FOV": fov,
            "rarer cell type's cells": data.counts.loc[fov, list(rule)].min() if fov else None}


def example(data, fov, rule, label, found):
    """(FOV, its cells' `rule_scores`, its label, whether it has the rule, the rule's lift there), as
    `fv.plot_rule_examples` takes it."""
    lift = data.fields.lift([tr.item_of(rule[0], tr.CENTER)], [tr.item_of(rule[1], tr.NEIGHBOR)], fov)
    return fov, rule_scores(data.cells[data.cells["fov"].eq(fov)], rule), label, bool(found), lift


def mined(data, rule, fov=None):
    """The mined rows of `rule` (centre, neighbour), of every kind and significance; in `fov` only when given."""
    center, neighbor = rule
    rows = data.all_rules[data.all_rules["center"].eq(center) & data.all_rules["neighbor"].eq(neighbor)]
    return rows if fov is None else rows[rows["FOV"].eq(fov)]


def unmined(data, fovs, kind, rule):
    """Of `fovs`, those where the mining did not keep `rule` of `kind` by its metrics."""
    rows = mined(data, rule)
    return fovs[~fovs.isin(rows.loc[rows["Kind"].eq(kind), "FOV"])]


def metrics(data, fov, rule, columns):
    """`fov` and the mined `columns` of `rule` there; or that it was not mined there."""
    found = mined(data, rule, fov)
    return f"{fov}\n" + (found[columns].round(3).to_string(index=False) if len(found)
                                   else "not mined in this FOV")


def pick_examples(data, organ, trend, stable, only_400, by_hand=None):
    """For each changing rule of the organ by `trend` (each stable one with `stable`), as in the rule
    trends at `rt.LEVEL`, the first `rt.MAX_RULES` per kind, two FOVs from the trend's first and last groups, first group first as in the heatmap, each
    picked by `pick_fov`: for a changing rule, the FOV with it from the end where it is more common and
    the FOV without it from the other, among the `unmined` when any is; for a stable rule, a FOV with it
    from each end; only 400 um FOVs with `only_400`. `by_hand`, {(rule, group): FOV}, names the FOV instead, which
    must have the rule, or be testable without it, as the picked one would. Each scored by `rule_scores`.

    Returns a table of the picks, {name: (rule, kind, [(FOV, score, its organ and group), ...])}
    per rule.
    """
    fovs = data.fovs[data.fovs["Organ"].eq(organ)]
    if only_400:
        fovs = fovs[fovs["Size [um]"].eq(400)]
    groups = fovs.set_index("FOV")[trend]
    picks, examples = [], {}
    for at, by, kind, result, chosen in rt.picked(data.results, rt.LEVEL, rt.stable if stable else rt.changed):
        if (at, by) != (organ, trend):
            continue
        ends = result["found"].columns[[0, -1]]
        share = (result["found"] / result["tested"])[ends]
        for name in chosen[:rt.MAX_RULES]:
            rule, has = tuple(name.split(" -> ")), data.has_rule[kind].loc[name]
            more, sides = share.loc[name].idxmax(), []
            for group in ends:
                found = int(stable or group == more)
                fov = (by_hand or {}).get((name, group))
                if fov is None:
                    fov = pick_side(data, has, rule, kind, groups.index[groups.eq(group)], found)
                elif groups.get(fov) != group or has[fov] != found:
                    raise ValueError(f"{fov} is not a {group} FOV {'with' if found else 'testable without'} {name}")
                picks.append(picked_row(data, kind, name, rule, group, found, fov))
                if fov:
                    sides.append(example(data, fov, rule, f"{organ}, {group}".lower(), found))
            examples[f"{kind}_{'_to_'.join(rule)}"] = (rule, kind, sides)
    return pd.DataFrame(picks), examples


def pull(kind, feature="mean lift"):
    """+1 when having a rule of `kind` raises its value in `feature`, -1 when it lowers it: an avoidance's
    lift and conviction are under 1, while a share of FOVs counts any rule up."""
    return 1 if kind == rm.ATTRACTS or feature == "share of FOVs" else -1


def wanted(row, sign):
    """1 when the FOV on the end `sign` should have the rule of `row` (its weight × pull points there), else 0."""
    return int(sign == np.sign(row.weight) * row.pull)


def cover(met, tie):
    """{rule: FOV}: the FOV of `met` (FOVs × rules, True where it fits) that fits the most rules, the highest
    `tie(met)` among them; then the same for the rules left, until no FOV fits any."""
    picked = {}
    while met.any().any():
        fov = pd.DataFrame({"rules": met.sum(axis=1), "tie": tie(met)}).sort_values(["rules", "tie"], ascending=False).index[0]
        picked |= dict.fromkeys(met.columns[met.loc[fov]], fov)
        met = met.loc[:, ~met.loc[fov]]
    return picked


def pick_shared(data, rows, sign, fovs, place=None):
    """{rule: FOV} for the rules of `rows` on the end `sign`, as few FOVs as can be, by `cover`: FOVs that
    have (or testably lack, as `wanted`) the rules, the furthest toward the end by `place` among equals, or
    without `place` the one with the most cells of the rules' rarer cell types. A FOV without a rule is taken
    among the `unmined` first, among the rest only for the rules none of those fits."""
    has = pd.DataFrame({row.rule: data.has_rule[row.kind].loc[row.rule].reindex(fovs) for row in rows})
    met = has.eq(pd.Series({row.rule: wanted(row, sign) for row in rows}))
    strict = met.copy()
    for row in rows:
        if not wanted(row, sign):
            strict[row.rule] &= met.index.isin(unmined(data, met.index, row.kind, tuple(row.rule.split(" -> "))))
    counts = data.counts.reindex(met.index)
    rarer = pd.DataFrame({row.rule: counts[row.rule.split(" -> ")].min(axis=1) for row in rows})
    tie = (lambda _: (sign * place).reindex(met.index)) if place is not None else           (lambda left: rarer[left.columns].where(left).sum(axis=1))
    picked = cover(strict, tie)
    return picked | cover(met.drop(columns=list(picked)), tie)


def first_known(data, weights, n):
    """The first `n` rows of `weights` that `data.has_rule` has (not of Muscle, and of two cell types); the
    rows skipped before them noted."""
    rows = []
    for row in weights.itertuples():
        if len(rows) == n:
            break
        if row.rule in data.has_rule[row.kind].index:
            rows.append(row)
        else:
            print(f"skipped {row.rule} ({row.kind}): no has-rule table for it")
    return rows


def pick_by_weight(data, weights, ends, n, place=None):
    """For the `n` rules of highest weight and the `n` of lowest, by `first_known`, highest first: two FOVs
    each by `pick_shared`, so the rules share FOVs where they can: one with the rule from the end that having
    it pulls toward (the sign of weight × pull), one without it from the other end.

    weights : rows of 'rule' ('centre -> neighbour'), 'kind', 'weight' and 'pull' (as `pull` gives it).
    ends    : {+1: (name, FOVs), -1: (name, FOVs)}, in the order they are shown.
    place   : each FOV's position, the + end high.

    Returns a table of the picks and the examples as `pick_examples` gives them, each FOV labelled by its end.
    """
    ranked = weights.sort_values("weight", ascending=False)
    rows = first_known(data, ranked[ranked["weight"] > 0], n) + first_known(data, ranked[ranked["weight"] < 0][::-1], n)[::-1]
    shared = {sign: pick_shared(data, rows, sign, fovs, place) for sign, (_, fovs) in ends.items()}
    picks, examples = [], {}
    for row in rows:
        rule, sides = tuple(row.rule.split(" -> ")), []
        for sign, (end, _) in ends.items():
            fov = shared[sign].get(row.rule)
            picks.append(picked_row(data, row.kind, row.rule, rule, end, wanted(row, sign), fov) | {"weight": row.weight})
            if fov:
                sides.append(example(data, fov, rule, end, wanted(row, sign)))
        examples[f"{row.kind}_{'_to_'.join(rule)}"] = (rule, row.kind, sides)
    return pd.DataFrame(picks), examples


def median_kinds(results, fovs):
    """Per pairwise rule ('centre -> neighbour') of `results` in `fovs`, the kind of its median lift there."""
    found = results[results["FOV"].isin(fovs)]
    rule = found["Antecedents"].map(dh.clean_items) + " -> " + found["Consequents"].map(dh.clean_items)
    return found.groupby(rule)["Lift"].median().gt(1).map({True: rm.ATTRACTS, False: rm.AVOIDS})
