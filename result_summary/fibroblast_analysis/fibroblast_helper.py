"""Shared fibroblast selection and figure calls for the MIBI and IBD notebooks."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import compare_rules as cr
import differential_stats as ds
import rule_metrics as rm
import rule_trends_helper as rt
import rule_trends_vis as rv
from vis_helper import STAR_LEVELS, STAR_COLORS


@dataclass
class Analysis:
    cells: pd.DataFrame
    fovs: pd.DataFrame
    rules: pd.DataFrame
    has_rule: dict
    max_rules: int = 10
    max_fdr: float | None = 0.05
    fovs_per_group: int = 1
    example_rank: int = 0
    only_400: bool = False
    save: str | None = None
    result_dir: str | None = None
    filter_by: str | None = "fdr"
    max_p: float | None = 0.05
    star_levels: tuple = STAR_LEVELS
    star_colors: tuple = STAR_COLORS

    @property
    def cutoff(self):
        return {"fdr": self.max_fdr, "p": self.max_p, None: None}[self.filter_by]

    def __post_init__(self):
        self.level, self.trends = rt.LEVEL, dict(rt.TRENDS)
        self.min_share, self.min_testable = rt.MIN_SHARE, rt.MIN_TESTABLE[self.level]
        fibro = self.cells["cell type"].str.contains("fibro", case=False, regex=False, na=False)
        if "lineage" in self.cells:
            fibro &= self.cells["lineage"].eq("stroma")
        # Garrido-Trigo et al., Supplementary Table 5, PDF pp. 107–108: fibroblast subsets.
        self.cell_types = set(self.cells.loc[fibro, "cell type"])
        self.fovs = self.fovs.assign(**{"Cell count": self.fovs["FOV"].map(self.cells["fov"].value_counts())})
        self.results = rt.all_results(self.fovs, self.has_rule)
        self.tables = {key: self.select_rules(result) for key, result in self.results.items()}
        settings = rm.settings_of_run(Path(self.result_dir).parent) if self.result_dir else None
        self.fields = rm.Fields(self.cells, settings=settings)

    def select_rules(self, result):
        table = pd.concat([(result["found"] / result["tested"]).add_prefix("net_"),
                           result["tested"].add_prefix("n_eligible_")], axis=1)
        table = table.assign(p_value=result["p"], fdr=result["fdr"])
        table = table.loc[[bool(self.cell_types.intersection(rule.split(" -> "))) for rule in table.index]]
        evidence = ds.evidence_table(table, stages=result["found"].columns.tolist())
        if self.cutoff is not None:
            column = "fdr" if self.filter_by == "fdr" else "p_value"
            evidence = evidence[evidence[column].le(self.cutoff)]
        chosen = ds.select_candidates(
            evidence, max_statistical=0, max_visual=max(self.max_rules, self.example_rank + 1),
            visual_min_effect=0, visual_min_n=0)  # trend_test already applied the thresholds
        return table.loc[chosen["rule"]].assign(effect=chosen["visual_effect"].to_numpy())

    def subtitle(self, trend):
        groups = self.trends[trend][0]
        metric = "FDR" if self.filter_by == "fdr" else "p"
        selection = "significance filter off" if self.cutoff is None else f"{metric} ≤ {self.cutoff:g}"
        return (f"Comparison: {groups[0]} vs {groups[-1]} · {self.level} · {selection} · "
                f"n ≥ {self.min_testable}/group · pooled present ≥ {100 * self.min_share:g}%")

    def show_trends(self, organ, trend):
        title = f"{organ} | {rt.TITLES.get(trend, trend)}"
        blocks = rt.panels_for(self.results, self.level,
                                lambda result, _: self.select_rules(result).index,
                                True, self.max_rules).get(title)
        if not blocks:
            print(f"{title}: no fibroblast rules pass the filters")
            return
        rv.plot_rule_trends(title, blocks,
                            subtitle=f"Largest fibroblast group differences · top {self.max_rules}/direction\n{self.subtitle(trend)}",
                            star_levels=self.star_levels, star_colors=self.star_colors,
                            save=f"{self.save}_{organ}_{trend.replace(' ', '_')}_trends.pdf" if self.save else None)

    def show_examples(self, organ, trend, kind):
        key = self.level, organ, trend, kind
        chosen = self.tables[key].index if key in self.tables else []
        if len(chosen) <= self.example_rank:
            print(f"{organ} | {rt.TITLES.get(trend, trend)}: no {kind} examples")
            return
        result, name = self.results[key], chosen[self.example_rank]
        groups = result["found"].columns[[0, -1]].tolist()
        more = (result["found"].loc[name] / result["tested"].loc[name])[groups].idxmax()
        metadata = self.fovs[self.fovs["Size [um]"].eq(400)] if self.only_400 else self.fovs
        examples = ds.representative_fovs(
            self.rules[self.rules["Kind"].eq(kind)], self.has_rule[kind].notna(), metadata, name, organ,
            trend, groups, state=1 if kind == "attracts" else -1, n_fovs=self.fovs_per_group)
        examples = examples[examples["stage"].eq(more).eq(examples["state"].ne(0))]
        size = " · 400 µm FOVs" if self.only_400 else ""
        cr.plot_rule_fovs(examples, groups, self.cells, self.fovs, organ, rt.TITLES.get(trend, trend),
                           fields=self.fields, combine_states=True,
                           subtitle=f"{self.fovs_per_group} FOV/end · trend p {result['p'][name]:.3g} · FDR {result['fdr'][name]:.3g}{size}",
                           save=f"{self.save}_{organ}_{trend.replace(' ', '_')}_{kind}.pdf" if self.save else None)
