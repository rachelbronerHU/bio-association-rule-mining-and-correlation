import logging
import os
import shutil
import time
import warnings

import numpy as np
import pandas as pd

from constants import (
    COSMX_DISPLAY_NAMES,
    COSMX_TO_MIBI,
    COSMX_UM_PER_PX,
    DATASET,
    DEBUG,
    DEBUG_FOVS_PER_GROUP,
    IBD_COSMX_DIR_PATH,
    LABELS_KEPT_FIXED,
    MAX_INDIVIDUAL_FDR,
    METHOD,
    MIBI_GUT_DIR_PATH,
    N_CONDITIONAL_SHUFFLES,
    N_SHUFFLES,
    RANDOM_SEED,
    RESULTS_ALGO_DIR,
    RESULTS_DATA_DIR,
    SAVE_PERMUTATION_METRICS,
    SETTINGS,
    WEIGHTING,
    WORKERS,
)
from spatial_association_rules import run_samples

logger = logging.getLogger("manager")
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
ID_COL = "fov"

# --- 1. DATA LOADING ---

def _normalize_coordinates(df):
    """
    Normalizes x/y coordinates to microns using fixed resolution standards.
    Standard: 400um = 1024px, 800um = 2048px.
    """
    if "Size [um]" not in df.columns:
        logger.warning("Size [um] column missing. Skipping coordinate normalization.")
        return df

    # Scale factors based on known resolution:
    # 400um / 1024px = 0.390625 um/px
    # 800um / 2048px = 0.390625 um/px
    
    # Default scale (fallback)
    default_scale = 400.0 / 1024.0

    conditions = [
        df["Size [um]"] == 400,
        df["Size [um]"] == 800
    ]
    
    choices = [
        400.0 / 1024.0,
        800.0 / 2048.0
    ]
    
    scale_factors = np.select(conditions, choices, default=default_scale)
    
    df["x"] = df["x"] * scale_factors
    df["y"] = df["y"] * scale_factors
    
    logger.info("Coordinates normalized to microns using Fixed Resolution Standards (1024px/400um, 2048px/800um).")
    return df

def load_data():
    base_path = os.path.join(os.getcwd(), MIBI_GUT_DIR_PATH)
    logger.info(f"Loading data from {base_path}...")

    df_cells = pd.read_csv(f"{base_path}/cell_table.csv")
    df_fovs = pd.read_csv(f"{base_path}/fovs_metadata.csv")
    df_biopsy = pd.read_csv(f"{base_path}/biopsy_metadata.csv")

    # Check pre-merge count
    n_cells_raw = len(df_cells)

    # Merge Cells with FOVs to get Patient ID (but not Biopsy Data yet)
    df_final = pd.merge(df_cells, df_fovs, left_on="fov", right_on="FOV", how="inner")
    
    n_cells_merged = len(df_final)
    if n_cells_merged < n_cells_raw:
        # detailed check
        fovs_cells = set(df_cells["fov"].unique())
        fovs_meta = set(df_fovs["FOV"].unique())
        missing_fovs = fovs_cells - fovs_meta
        logger.warning(f"Lost {n_cells_raw - n_cells_merged} cells during FOV metadata merge!")
        logger.warning(f"The following {len(missing_fovs)} FOVs are in cell_table but missing from fovs_metadata: {sorted(list(missing_fovs))}")
    
    # Assert no data loss (strict check)
    assert n_cells_merged == n_cells_raw, f"Lost {n_cells_raw - n_cells_merged} cells during FOV merge! See log for missing FOVs. Aborting."

    df_final = df_final.rename(columns={"centroid_x": "x", "centroid_y": "y", "cell type": "cell_type"})
    
    df_final = _normalize_coordinates(df_final)

    # We only need basic spatial data for mining
    req_cols = ["fov", "cell_type", "x", "y"]
    df_final = df_final.dropna(subset=req_cols)
    
    logger.info(f"Data loaded: {len(df_final)} cells.")

    return df_final, df_biopsy, df_fovs


def load_mibi_gut():
    """The MIBI gut (GVHD) cells, and a function that adds each FOV's biopsy metadata to rules."""
    df, df_biopsy, df_fovs = load_data()
    return df, lambda rules: _enrich_with_metadata(rules, df_biopsy, df_fovs)


def load_ibd_cosmx():
    """The CosMx IBD cells in microns with MIBI and clearer subtype names, and a function that adds
    each FOV's sample and condition to rules."""
    cells = pd.read_parquet(os.path.join(os.getcwd(), IBD_COSMX_DIR_PATH, "cells.parquet"))
    cells["fov"] = cells["sample"] + "_" + cells["fov"].astype(str)
    cells["cell_type"] = cells["cell_type"].replace(COSMX_TO_MIBI).replace(COSMX_DISPLAY_NAMES)
    cells[["x", "y"]] *= COSMX_UM_PER_PX

    unnamed = cells["cell_type"].isna().sum()
    cells = cells.dropna(subset=["cell_type"])
    logger.info(f"Data loaded: {len(cells)} cells in {cells['fov'].nunique()} FOVs "
                f"({unnamed} cells without a cell type left out).")

    fovs = cells[["fov", "sample", "condition"]].drop_duplicates().rename(columns={"fov": "FOV"})
    return cells[["fov", "cell_type", "x", "y"]], lambda rules: rules.merge(fovs, on="FOV", how="left")


LOADERS = {"MIBIGutCsv": load_mibi_gut, "IBD_CosMx": load_ibd_cosmx}


def get_samples_to_process(df):
    all_samples = df[ID_COL].unique()
    if not DEBUG:
        return all_samples
    
    logger.warning(f"DEBUG MODE ON: Selecting first {DEBUG_FOVS_PER_GROUP} FOVs.")
    return all_samples[:DEBUG_FOVS_PER_GROUP]

# --- 2. OUTPUT UTILS ---

def _enrich_with_metadata(df_flat, df_biopsy, df_fovs):
    # 1. Attach Patient ID and Cohort from df_fovs
    df_flat = pd.merge(df_flat, df_fovs[["FOV", "Patient", "Cohort"]], on="FOV", how="left")
    df_flat = df_flat.rename(columns={"Patient": "Biopsy_ID"})
    
    # 2. Dynamic Metadata Handling
    df_bio_clean = df_biopsy.copy()
    
    meta_cols = [
        "Biopsy_ID", "Cortico Response", "Survival at follow-up", 
        "GI stage", "Grade GVHD", "liver stage", "skin stage", 
        "Pathological stage", "Clinical score", "Pathological score"
    ]
    
    available_meta = [c for c in meta_cols if c in df_bio_clean.columns]
    
    numeric_cols = []
    categorical_cols = []
    
    # Identify Types and Pre-Shift Numerics in Reference Table
    for col in available_meta:
        if col == "Biopsy_ID": continue
        
        if pd.api.types.is_numeric_dtype(df_bio_clean[col]):
            # Shift 0->1, 1->2... so 0 can be Control
            df_bio_clean[col] = df_bio_clean[col] + 1
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
            
    # 3. Merge Biopsy Data
    if "Biopsy_ID" not in available_meta and "Biopsy_ID" in df_bio_clean.columns:
        available_meta.append("Biopsy_ID")
        
    df_merged = pd.merge(df_flat, df_bio_clean[available_meta], on="Biopsy_ID", how="left")

    # --- LOGGING MISSING METADATA (CONTROLS) ---
    check_col = numeric_cols[0] if numeric_cols else (categorical_cols[0] if categorical_cols else None)
    
    if check_col:
        n_missing = df_merged[check_col].isna().sum()
        if n_missing > 0:
            logger.info(f"   -> {n_missing} rules (Control/Unknown) will be imputed (Biopsy mismatch).")
            missing_examples = df_merged[df_merged[check_col].isna()]["FOV"].unique()[:5]
            logger.info(f"      Example Control FOVs: {missing_examples}")
            
            # Assertion: Ensure missing metadata ONLY happens for FOVs/BiopsyIDs/Cohorts containing "control"
            missing_rows = df_merged[df_merged[check_col].isna()]
            is_control = missing_rows["Biopsy_ID"].astype(str).str.contains("control", case=False) | \
                         missing_rows["FOV"].astype(str).str.contains("control", case=False) | \
                         missing_rows["Cohort"].astype(str).str.contains("control", case=False)
            
            if not is_control.all():
                invalid_fovs = missing_rows[~is_control]["FOV"].unique()
                raise AssertionError(f"CRITICAL: Metadata missing for FOVs that do NOT appear to be controls (no 'control' in ID or Cohort): {invalid_fovs[:10]}...")
    
    # 4. Impute Controls (NaNs)
    for col in numeric_cols:
        if col in df_merged.columns:
            df_merged[col] = df_merged[col].fillna(0)
            
    for col in categorical_cols:
        if col in df_merged.columns:
            df_merged[col] = df_merged[col].fillna("Control")
            
    # 5. Restore 'Group' column (Mapped from Pathological stage)
    if "Pathological stage" in df_merged.columns:
        df_merged["Group"] = df_merged["Pathological stage"]
        
    return df_merged

def _as_text(items):
    return str([str(item) for item in items])


def save_results(rules, add_metadata, suffix):
    """Save a library table with all columns and the existing CSV names and metadata."""
    logger.info(f"Saving Results ({suffix})...")
    df_flat = rules.copy()
    for column in ("antecedents", "consequents", "fixed_types"):
        if column in df_flat:
            df_flat[column] = df_flat[column].apply(_as_text)
    df_flat = df_flat.rename(columns={
        "sample_id": "FOV",
        "antecedents": "Antecedents",
        "consequents": "Consequents",
        "kind": "Kind",
        "lift": "Lift",
        "leverage": "Leverage",
        "confidence": "Confidence",
        "conviction": "Conviction",
        "support": "Support",
        "regular_p_value": "Regular_P_Value",
        "individual_fdr": "Individual_FDR",
    })

    # Delegate Metadata Enrichment
    df_merged = add_metadata(df_flat)

    filename = f"{RESULTS_DATA_DIR}/results_{suffix}.csv"
    df_merged.to_csv(filename, index=False)
    logger.info(f"Saved {filename}")

def _clear_previous_run(results_dir):
    """A re-run replaces its own directory rather than mixing old and new results."""
    if os.path.exists(results_dir):
        shutil.rmtree(results_dir)
    os.makedirs(results_dir, exist_ok=True)


def run_pipeline():
    _clear_previous_run(RESULTS_ALGO_DIR)
    # Made once, here: a run that finds no rules still has files to write.
    os.makedirs(RESULTS_DATA_DIR, exist_ok=True)
    # Log to console and to a file in the results directory
    logging.basicConfig(
        level=logging.DEBUG if DEBUG else logging.INFO, 
        format="%(asctime)s %(message)s", 
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(f"{RESULTS_ALGO_DIR}/run.log"),
            logging.StreamHandler()
        ]
    )

    logger.info("===================================================================================")
    logger.info(f"========================= MINING: {WEIGHTING} / {METHOD} =========================")
    logger.info("===================================================================================")

    start_time = time.time()

    df, add_metadata = LOADERS[DATASET]()
    chosen = set(get_samples_to_process(df))
    samples = [
        (fov, sub[["x", "y"]].values, sub["cell_type"].values)
        for fov, sub in df.groupby(ID_COL) if fov in chosen
    ]

    report = run_samples(
        samples, SETTINGS,
        n_shuffles=N_SHUFFLES,
        random_seed=RANDOM_SEED,
        labels_kept_fixed=LABELS_KEPT_FIXED,
        max_individual_fdr=MAX_INDIVIDUAL_FDR,
        n_conditional_shuffles=N_CONDITIONAL_SHUFFLES,
        workers=WORKERS,
        output_path=RESULTS_ALGO_DIR,
        save_permutation_metrics=SAVE_PERMUTATION_METRICS,
    )

    for table, suffix in (
        ("rules", METHOD),
        ("raw_rules", f"{METHOD}_RAW"),
        ("comparisons", f"{METHOD}_comparisons"),
    ):
        # Include empty sample tables so even an empty CSV keeps its column headers.
        frame = pd.concat([
            getattr(result, table).assign(sample_id=result.sample_id)
            for result in report.results
        ], ignore_index=True)
        save_results(frame, add_metadata, suffix=suffix)

    elapsed = time.time() - start_time
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    logger.info(f"Total Suite Time: {h}h {m}m {s}s")

if __name__ == "__main__":
    run_pipeline()
