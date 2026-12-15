"""Squidpy neighborhood enrichment (Palla et al. 2022, Nat Methods)

For every image and cell-type pair: enrichment against shuffled cell labels, on Squidpy's
default graph (each cell to its 6 nearest cells). Undefined scores stay missing and are
imputed from training biopsies during prediction. No Muscle or unannotated cells.

    python result_summary/comparison/run_squidpy_palla.py      # writes output/squidpy_palla.csv
"""
import anndata as ad
import numpy as np
import pandas as pd
import squidpy as sq
from joblib import Parallel, delayed

import common

GRAPH_PARAMS = {"coord_type": "generic", "n_neighs": 6, "delaunay": False}
N_PERMUTATIONS = 10_000
NORMALIZATION = "none"
RANDOM_STATE = 0
WORKERS = -1


def enrichment(fov, cells):
    """One FOV: a z-score per (center, neighbor)."""
    adata = ad.AnnData(obs=pd.DataFrame({"type": pd.Categorical(cells["cell type"])}))
    adata.obsm["spatial"] = cells[["x_um", "y_um"]].to_numpy()
    sq.gr.spatial_neighbors(adata, **GRAPH_PARAMS)
    sq.gr.nhood_enrichment(adata, cluster_key="type", connectivity_key="spatial",
                           n_perms=N_PERMUTATIONS, normalization=NORMALIZATION,
                           rng=RANDOM_STATE, n_jobs=1, show_progress_bar=False)
    types = adata.obs["type"].cat.categories
    z = pd.DataFrame(adata.uns["type_nhood_enrichment"]["zscore"], index=types, columns=types)
    z = z.rename_axis(index="center", columns="neighbor").reset_index().melt(
        id_vars="center", var_name="neighbor", value_name="zscore")
    z["zscore"] = z["zscore"].replace([np.inf, -np.inf], np.nan)
    return z.assign(Organ=cells["Organ"].iloc[0], FOV=fov)


def main():
    cells = common.load_cells()
    results = Parallel(n_jobs=WORKERS)(delayed(enrichment)(fov, group) for fov, group in cells.groupby("fov"))
    path = common.output_path("squidpy_palla")
    pd.concat(results)[["Organ", "FOV", "center", "neighbor", "zscore"]].to_csv(path, index=False)
    print(f"Saved {path}: {len(results)} FOVs")


if __name__ == "__main__":
    main()
