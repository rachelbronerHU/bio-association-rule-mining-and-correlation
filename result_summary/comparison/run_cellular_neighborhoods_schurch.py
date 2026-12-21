"""Schürch: prepare 10-cell windows; learn the 10 neighborhoods inside prediction folds.

The authors provide a notebook, not a package API. This follows its nearest-neighbor
counts and MiniBatchKMeans recipe, including the center among the 10 cells.
Source: github.com/nolanlab/NeighborhoodCoordination, Neighborhood Identification.ipynb.
Output: cellular_neighborhoods_schurch.csv, one row per cell with its window's type counts.
"""
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors

import common

WINDOW = 10
N_NEIGHBORHOODS = 10
N_INIT = 3
RANDOM_STATE = 0


def windows(cells, types):
    nearest = NearestNeighbors(n_neighbors=min(WINDOW, len(cells))).fit(cells[["x_um", "y_um"]])
    members = nearest.kneighbors(cells[["x_um", "y_um"]], return_distance=False)
    encoded = pd.get_dummies(cells["cell type"]).reindex(columns=types, fill_value=0).to_numpy(float)
    counts = pd.DataFrame(encoded[members].sum(axis=1), columns=types)
    return counts.assign(FOV=cells["fov"].to_numpy(), cell_ID=cells["cell_ID"].to_numpy())


def features(prepared, fovs, train):
    """Fit on training biopsies only, then assign both training and held-out cells."""
    cells = prepared[prepared["FOV"].isin(fovs["FOV"])]
    biopsy = cells["FOV"].map(fovs.set_index("FOV")["biopsy"])
    counts = cells.drop(columns=["FOV", "cell_ID"])
    model = MiniBatchKMeans(n_clusters=N_NEIGHBORHOODS, n_init=N_INIT, random_state=RANDOM_STATE)
    model.fit(counts.loc[biopsy.isin(train)])
    return common.neighborhood_table(cells["FOV"], cells["cell_ID"], model.predict(counts), fovs)


def main():
    cells = common.load_cells()
    types = sorted(cells["cell type"].unique())
    prepared = pd.concat(windows(group, types) for _, group in cells.groupby("fov"))
    path = common.output_path("cellular_neighborhoods_schurch")
    prepared.to_csv(path, index=False)
    print(f"Saved {path}; clustering will be fitted inside each prediction fold.")


if __name__ == "__main__":
    main()
