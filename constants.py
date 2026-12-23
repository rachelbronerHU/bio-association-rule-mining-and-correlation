import os as _os

from spatial_association_rules import Method, Settings, Weighting


def _parse_list_env(env_var: str, default: list) -> list:
    raw = _os.environ.get(env_var)
    if raw is None:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


# Debugging Configurations
DEBUG = False # Set to True for quick test
DEBUG_FOVS_PER_GROUP = 10

# How much a neighbour counts, and how cells are grouped. Everything else is identical.
# Override per-run via: WEIGHTING=binary METHOD=KNN_R python run_association_mining.py
WEIGHTING = Weighting(_os.environ.get("WEIGHTING", Weighting.WEIGHTED.value))
METHOD = Method(_os.environ.get("METHOD", Method.KNN_R.value))

MAX_ITEMS_PER_RULE = int(_os.environ.get("MAX_ITEMS_PER_RULE", 3))
RADIUS_DEFAULT = 25.0  # the default radius used in the paper, for reference in run names
RADIUS = float(_os.environ.get("RADIUS", RADIUS_DEFAULT))

WORKERS = None if DEBUG else _os.cpu_count()   # None runs in this process

# Cell types whose labels stay put while shuffling, so the tissue keeps its structure.
# An exact name matches that label only. "Epithelial*" matches anything starting with it.
LABELS_KEPT_FIXED = tuple(_parse_list_env("LABELS_KEPT_FIXED", ["Epithelial", "Muscle"]))

# Which data to mine, by its folder in DATA_DIR. Override per run: DATASET=IBD_CosMx
DATASET = _os.environ.get("DATASET", "MIBIGutCsv")

# Path Configuration
DATA_DIR = 'data/'
MIBI_GUT_DIR_PATH = DATA_DIR + 'MIBIGutCsv/'
IBD_COSMX_DIR_PATH = DATA_DIR + 'IBD_CosMx/'
COSMX_UM_PER_PX = 0.18

# CosMx cell types that are the same cells as a MIBI type take the MIBI name.
# Any type not listed keeps its CosMx name.
COSMX_TO_MIBI = {
    "Colonocytes": "Epithelial", "Cycling TA": "Epithelial", "BEST4 OTOP2": "Epithelial",
    "Tuft cells": "Epithelial", "Epithelium Ribhi": "Epithelial", "Secretory progenitor": "Epithelial",
    "Goblet": "Goblet",
    "Enteroendocrine": "Endocrine",
    "PC IgG": "Plasma", "PC IgA": "Plasma", "PC IgA IgM": "Plasma",
    "PC IgA heat shock": "Plasma", "PC  immediate early response": "Plasma",
    "B cell": "Bcell", "Naïve B cell": "Bcell", "Memory B cell": "Bcell", "GC B cell": "Bcell",
    "CD4": "CD4T", "CD8": "CD8T", "Tregs": "Treg", "NK": "NK",
    "M0": "Macrophage", "M1": "Macrophage", "M2": "Macrophage", "Macrophage NRG1": "Macrophage",
    "Inflammatory monocytes": "Monocyte", "DCs": "DC", "Mast": "Mast",
    "N1": "Neutrophil", "N2": "Neutrophil", "N3": "Neutrophil",
    "Endothelium": "Endothelial",
    "Fibroblasts": "Fibroblast",
}

# Readable one-to-one names, applied after COSMX_TO_MIBI; every subtype stays distinct.
# Garrido-Trigo et al., Nat Commun 14, 4506 (2023), doi:10.1038/s41467-023-40156-6.
# Supplement: 41467_2023_40156_MOESM1_ESM.pdf; page numbers below are PDF pages.
COSMX_DISPLAY_NAMES = {
    # Main paper p. 2, Results: S1 (lamina propria); Supplementary Table 5, p. 107: S1 fibroblasts.
    "S1": "Lamina propria fibroblasts (S1)",
    # Supplementary Figure 6c, p. 10, caption: S2a and S2b pericryptal fibroblasts.
    "S2a": "Pericryptal fibroblasts (S2a)",
    # Supplementary Figure 6c, p. 10, caption: S2a and S2b pericryptal fibroblasts.
    "S2b": "Pericryptal fibroblasts (S2b)",
    # Main paper p. 2, Results: S3 (submucosal); Supplementary Table 5, p. 107: S3 fibroblasts.
    "S3": "Submucosal fibroblasts (S3)",
    # Supplementary Table 5, p. 108, stromal subset: Fibroblastic reticular cells (FRCs).
    "FRCs": "Fibroblastic reticular cells",
    # Supplementary Table 5, p. 108, stromal subset: Glial cells.
    "Glia": "Glial cells",
    # Supplementary Table 5, p. 107, epithelial subset: Paneth-like cells.
    "Paneth-like": "Paneth-like epithelial cells",
    # Supplementary Table 5, p. 108, B/plasma subset: Cycling cells (PC and B cells).
    "Cycling cells": "Cycling B/plasma cells",
    # Supplementary Figure 1b, p. 1, Myeloid cells legend: Cycling myeloid.
    "Cycling myeloid": "Cycling myeloid cells",
    # Supplementary Table 5, p. 109, T-cell subset: DN TNF and DN EOMES both have CD8-CD4- markers.
    "DN": "CD4-/CD8- T cells",
    # Supplementary Table 5, p. 109, T-cell subset: MAIT; retain the paper's abbreviation.
    "MAIT": "MAIT T cells",
    # Supplementary Table 5, p. 109, T-cell subset: GD IEL, with TRDC and TRGC1 markers.
    "gd IEL": "Gamma-delta T cells (IEL)",
    # Supplementary Table 5, p. 108, T-cell subset: CCL20 T cells, with CCL20 among their markers.
    "T cells CCL20": "CCL20-expressing T cells",
    # Supplementary Figure 1b, p. 1: Ribhi T cells; Table 5, p. 107 defines Ribhi as ribosomal high.
    "Ribhi T cells": "Ribosomal-high T cells",
    # Supplementary Figure 1b, p. 1: MT T cells; Table 5, p. 107 defines MT by high mitochondrial genes.
    "MT T cells": "Mitochondrial-high T cells",
}
# Keep ILC4: Figure 1b (p. 1) uses ILC4, but Table 5 (p. 109) lists ILC3; no correction is assumed.

RESULTS_BASE_DIR = 'results/'
RESULTS_DIR = RESULTS_BASE_DIR + ('debug_run/' if DEBUG else 'full_run/')

# The method is in the name so a CN run and a KNN_R run do not overwrite each other
if LABELS_KEPT_FIXED and len(LABELS_KEPT_FIXED) > 0:
    run_name = f"{WEIGHTING.value}_{METHOD.value}_{MAX_ITEMS_PER_RULE}_items_fixed_{'-'.join(LABELS_KEPT_FIXED)}"
else:
    run_name = f"{WEIGHTING.value}_{METHOD.value}_{MAX_ITEMS_PER_RULE}_items"
if DATASET != "MIBIGutCsv":
    run_name = f"{DATASET}_{run_name}"
if RADIUS != RADIUS_DEFAULT:
    run_name = f"{run_name}_radius{RADIUS}"

RESULTS_ALGO_DIR = RESULTS_DIR + run_name + '/'
RESULTS_DATA_DIR = RESULTS_ALGO_DIR + 'data/'
RESULTS_PLOTS_DIR = RESULTS_ALGO_DIR + 'plots/'


# --- Mining ---
# One set of numbers for both weightings. Only `weighting` changes the maths.
SETTINGS = Settings(
    weighting=WEIGHTING,
    method=METHOD,
    radius=RADIUS,
    k_neighbors=24,
    min_support=0.01,
    min_lift=1.2,
    max_items_per_rule=MAX_ITEMS_PER_RULE,

    bandwidth=15.0,             # at this distance a neighbour counts ~0.6. Omit to use the radius
    min_cells_per_patch=2,
    max_one_type_share=0.9,     # a patch this dominated by one type says nothing

    # Counted in weight, so this is exactly 10 patches under BINARY and somewhat
    # more than 10 real patches under WEIGHTED, a far neighbour counting as less.
    min_patches=15,
    strong_confidence=0.9,      # above this confidence a lower support is allowed
    min_support_when_strong=0.005,

    min_confidence=0.5,
    min_leverage=0.0005,
    min_conviction=1.3,

    include_avoidance_rules=True,   # search for cell types that keep apart, as well as together
    avoidance_max_lift=0.8,
    avoidance_max_leverage=None,
    avoidance_min_expected_meetings=30,  # expect at least this many meetings before "they don't meet" counts
    avoidance_min_expected_support=0.01,
    avoidance_max_confidence=0.5,

    min_label_count=5,          # ignore rules naming a cell type this rare in the sample
)

# --- Significance ---
# The library returns p-values and FDR values; selection happens in the analysis.
N_SHUFFLES = 5 if DEBUG else int(_os.environ.get("N_SHUFFLES", 10000))
N_CONDITIONAL_SHUFFLES = N_SHUFFLES  # None disables the conditional test of complex rules
# Saves both tests' shuffles (regular p-value and conditional). Off unless a run sets
# SAVE_PERMUTATION_METRICS=true (or 1 / yes).
SAVE_PERMUTATION_METRICS = _os.environ.get("SAVE_PERMUTATION_METRICS", "false").strip().lower() in ("1", "true", "yes")
RANDOM_SEED = 42                     # each FOV derives its own seed from this
MAX_INDIVIDUAL_FDR = 0.05            # warns when too few shuffles can bring individual_fdr this low
