"""Shared data and biopsy summaries. Methods keep their own neighborhood definitions."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "label_prediction"), os.path.join(HERE, ".."),
               os.path.join(HERE, "..", "..")]
import data_helper as dh
import prediction_search as ps
from run_predictions import CORTICO, STAGE

PREDICTIONS = [{**CORTICO, "without_muscle": True}, {**STAGE, "without_muscle": True}]


def clean_cells(cells):
    """Use annotated cells, excluding Muscle, throughout the comparison."""
    return cells[~cells["cell type"].isin(["Muscle", *dh.DROP_CELLS])].copy()


def load_cells():
    """Cells and coordinates for preparation scripts; no outcome labels."""
    cells, fovs, _ = dh.load_spatial_data()
    cells = clean_cells(cells[cells["fov"].isin(fovs["FOV"])])
    return cells.assign(Organ=cells["fov"].map(fovs.set_index("FOV")["Organ"]))


def prediction_data(prediction, cells=None, fovs=None):
    """Eligible images with separate biopsy IDs, person IDs, and binary outcomes."""
    if cells is None:
        cells, fovs = ps.load_fovs()
    fovs = ps.biopsies_of(prediction, cells, fovs).copy()
    ps.labels(fovs, "biopsy")  # Check outcomes within each biopsy, allowing different biopsies to differ.
    fovs["biopsy"] = fovs["Biopsy"].astype(str)
    fovs["PatientID"] = fovs["PatientID"].astype(str)
    return clean_cells(cells[cells["fov"].isin(fovs["FOV"])]), fovs


def biopsy_labels(fovs):
    return fovs.groupby("biopsy")["side"].first().astype(int)


def biopsy_people(fovs):
    return fovs.groupby("biopsy")["PatientID"].first().astype(str)


def neighborhood_table(images, cell_ids, labels, fovs):
    """Biopsy x niche fractions, and each cell's niche."""
    biopsy = pd.Series(images).map(fovs.set_index("FOV")["biopsy"]).to_numpy()
    labels = np.asarray(labels)
    counts = pd.crosstab(biopsy, labels)
    table = counts.div(counts.sum(axis=1), axis=0).reindex(biopsy_labels(fovs).index, fill_value=0)
    cells = pd.DataFrame({"FOV": np.asarray(images), "cell_ID": np.asarray(cell_ids),
                          "biopsy": biopsy, "niche": labels})
    return table, cells


def output_path(name, extension="csv"):
    os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
    return os.path.join(HERE, "output", f"{name}.{extension}")
