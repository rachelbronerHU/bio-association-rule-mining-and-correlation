"""TrimNN size-3 motif features: the authors' exact enumeration, not the full neural model

For every FOV, the authors' csv2gml.py links the cells by Delaunay triangulation, without
the triangles that have an unusually long edge. Their exact counter (vf2_analysis.py) then
counts every 3-cell motif: a triangle of cells and its three cell types. Their wrapper
enumerate_specific_size uses DataFrame._append, gone in pandas 3, so its three steps are
called here directly: patternlist, PatternChecker, process_nested_list_column. Their tools
do not count 2-cell motifs. The output keeps all counts. During prediction, the 29 most
frequent motifs are selected using training biopsies only; image dense ranks are scaled to 0-1.
This is the authors' small-motif enumeration component; it is not a small-cohort mode.

    python result_summary/comparison/run_trimnn_yu.py
    # writes output/trimnn_yu.csv: Organ, FOV, motif, occurrence
"""
import os
import subprocess
import sys
import tempfile

os.environ["TQDM_DISABLE"] = "1"

import pandas as pd
from joblib import Parallel, delayed

import common

EXTERNAL = os.path.join(common.HERE, "external")
sys.path.append(EXTERNAL)
TOP_MOTIFS = 29
PRUNE_EDGES = True
RANK_METHOD = "dense"
WORKERS = -1


def occurrences(fov, cells, types, motifs):
    """One FOV: how many times each 3-cell motif occurs, from the authors' graph and counter."""
    import igraph as ig
    import vf2_analysis
    from vf2 import PatternChecker

    with tempfile.TemporaryDirectory() as work:
        os.mkdir(os.path.join(work, "fov"))
        cells.rename(columns={"x_um": "X", "y_um": "Y", "cell type": "cell_type"})[["X", "Y", "cell_type"]].to_csv(
            os.path.join(work, "fov", "cells.csv"), index=False)
        command = [sys.executable, os.path.join(EXTERNAL, "csv2gml.py"), "-target", "fov/cells.csv",
                   "-out", "fov/graph.gml"]
        if PRUNE_EDGES:
            command += ["-prune", "True"]  # Otherwise omit it: the author's parser defaults to False.
        subprocess.run(command, cwd=work, check=True)
        graph = ig.read(os.path.join(work, "fov", "graph.gml"))
        name_of = pd.read_csv(os.path.join(work, "fov", "cell_type_to_id.csv")).set_index("cell_type_id")["cell_type"]
    graph.vs["label"] = [types.index(name_of[int(label)]) for label in graph.vs["label"]]
    checker = PatternChecker()
    counts = [len(vf2_analysis.process_nested_list_column(checker.get_subisomorphisms(graph, motif))) for motif in motifs]
    names = ["&".join(sorted(types[label] for label in motif.vs["label"])) for motif in motifs]
    return pd.DataFrame({"Organ": cells["Organ"].iloc[0], "FOV": fov, "motif": names, "occurrence": counts})


def features(found, fovs, train):
    """Choose top motifs on training biopsies; rank each image independently."""
    found = found[found["FOV"].isin(fovs["FOV"])]
    counts = found.pivot(index="FOV", columns="motif", values="occurrence").fillna(0)
    missing = set(fovs["FOV"]) - set(counts.index)
    if missing:
        raise ValueError(f"Triangle counts are missing {len(missing)} eligible images.")
    biopsy = fovs.set_index("FOV")["biopsy"]
    training = counts.loc[counts.index.map(biopsy).isin(train)]
    totals = training.sum()
    top = totals[totals > 0].nlargest(TOP_MOTIFS).index
    ranks = counts.rank(axis=1, method=RANK_METHOD)
    scale = ranks.max(axis=1) - ranks.min(axis=1)
    scores = ranks.sub(ranks.min(axis=1), axis=0).div(scale.replace(0, 1), axis=0)
    return scores[top].groupby(biopsy).mean().reindex(common.biopsy_labels(fovs).index)


def main():
    import igraph as ig
    import vf2_analysis

    cells = common.load_cells()
    types = sorted(cells["cell type"].unique())
    triangle = ig.Graph(n=3, edges=[[0, 1], [0, 2], [1, 2]])
    motifs = vf2_analysis.patternlist(triangle, len(types))
    found = pd.concat(Parallel(n_jobs=WORKERS)(delayed(occurrences)(fov, group, types, motifs)
                                          for fov, group in cells.groupby("fov")))
    path = common.output_path("trimnn_yu")
    found[["Organ", "FOV", "motif", "occurrence"]].to_csv(path, index=False)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
