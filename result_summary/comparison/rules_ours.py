"""Our rules in the comparison: one fixed configuration, separate from the original search.

Reads existing mining results and prepares feature values once. Each fold selects
rules by training-biopsy prevalence. Missing rules have neutral lift 1.
"""
import common

KINDS = ("attracts", "avoids")
MAX_ITEMS = 3
FEATURE = "mean lift"
MIN_PREVALENCE = 0.30  # Share of training biopsies, across both outcome groups.
MAX_FDR = 0.05


def load_rules():
    rules = common.dh.load_results(rule_max_items=MAX_ITEMS, kind=None, max_fdr=MAX_FDR)
    return rules.assign(Rule=rules["Antecedents"] + " -> " + rules["Consequents"] + " " + rules["Kind"])


def prepare(rules, fovs):
    chosen = rules["Kind"].isin(KINDS) & common.dh.n_items(rules).le(MAX_ITEMS)
    return common.ps.prepare_rule_table(rules[chosen], fovs, "biopsy", FEATURE)


def features(prepared, train):
    return prepared.select(MIN_PREVALENCE, train)


def description():
    return (f"{', '.join(KINDS)}; up to {MAX_ITEMS} items; {FEATURE}; "
            f"prevalence >= {MIN_PREVALENCE:.0%}; FDR <= {MAX_FDR:g}")
