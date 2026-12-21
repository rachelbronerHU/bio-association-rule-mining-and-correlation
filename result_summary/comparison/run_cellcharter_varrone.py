"""CellCharter's proteomics niche pipeline, using the authors' APIs.

Prepare per-image marker scaling and a pruned Delaunay graph in cellcharter_varrone.h5ad.
During prediction, fit trVAE and niche clustering on training biopsies only. Prediction
uses each biopsy's cell fractions in the niches. We use 10 latent dimensions, 3 neighbor
layers, and the authors' stability criterion to choose among 2–15 niches.
Source: cellcharter.readthedocs.io/en/stable/notebooks/codex_mouse_spleen.html
"""
import numpy as np
import pandas as pd

import common

MARKERS = """CD103 CD14 CD15 CD163 CD20 CD206 CD209 CD3 CD31 CD38 CD4 CD45 CD45RA
CD45RO CD56 CD68 CD69 CD8 CHGA Calprotectin Collagen ECAD FOXP3 GZMB HLA1 HLADRDPDQ
IDO1 IgA Keratin Ki67 Lysozyme Mucin NAKATPASE PD1 PDL1 SMA TCF Tryptase VIM""".split()
SCALE_MARKERS = True  # Independently within each FOV, as in the current preparation.
GRAPH_PARAMS = {"coord_type": "generic", "delaunay": True}
LONG_LINK_PERCENTILE = 99
TRVAE_PARAMS = {"recon_loss": "mse", "hidden_layer_sizes": [128, 128],
                "latent_dim": 10, "use_mmd": False}
TRVAE_TRAIN_PARAMS = {"n_epochs": 400, "lr": 1e-3, "eps": 0.01}
NEIGHBOR_LAYERS = 3
NEIGHBOR_AGGREGATION = "mean"
CLUSTER_COUNTS = (2, 15)  # Our candidate range; the authors do not prescribe one universal range.
CLUSTER_MAX_RUNS = 10
CLUSTER_CONVERGENCE_TOL = 0.01
RANDOM_STATE = 0


def prepare(cells):
    import anndata as ad
    import cellcharter as cc
    import scanpy as sc
    import squidpy as sq

    samples = []
    for fov, group in cells.groupby("fov"):
        obs = group[["cell_ID"]].copy()
        obs.index = obs.index.astype(str)
        obs["FOV"] = fov
        sample = ad.AnnData(group[MARKERS].to_numpy(dtype=np.float32, copy=True), obs=obs,
                            var=pd.DataFrame(index=MARKERS))
        sample.obsm["spatial"] = group[["x_um", "y_um"]].to_numpy()
        if not np.isfinite(sample.X).all():
            raise ValueError(f"Non-finite marker values in image {fov}.")
        if SCALE_MARKERS:
            sc.pp.scale(sample)
        sq.gr.spatial_neighbors(sample, **GRAPH_PARAMS)
        cc.gr.remove_long_links(sample, distance_percentile=LONG_LINK_PERCENTILE)
        samples.append(sample)
    return ad.concat(samples, pairwise=True)


def features(prepared, fovs, train):
    import anndata
    anndata.read = anndata.read_h5ad  # scArches 0.6.1 imports this name, removed in newer anndata.
    import cellcharter as cc
    import torch

    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
    data = prepared[prepared.obs["FOV"].isin(fovs["FOV"])].copy()
    data.obs["FOV"] = data.obs["FOV"].astype("category")
    biopsy = data.obs["FOV"].map(fovs.set_index("FOV")["biopsy"])
    training = biopsy.isin(train).to_numpy()
    # One dataset condition, as in the authors' CODEX example; no outcome enters trVAE.
    data.obs["dataset"] = "MIBI"
    encoder = cc.tl.TRVAE(data[training].copy(), condition_key="dataset", **TRVAE_PARAMS)
    encoder.train(**TRVAE_TRAIN_PARAMS)
    encoder.model.eval()
    data.obsm["X_trVAE"] = encoder.get_latent(data.X, data.obs["dataset"], mean=True)
    cc.gr.aggregate_neighbors(data, n_layers=NEIGHBOR_LAYERS, aggregations=NEIGHBOR_AGGREGATION,
                               use_rep="X_trVAE", sample_key="FOV")
    trainer = {"accelerator": "gpu" if torch.cuda.is_available() else "cpu", "devices": 1}
    niches = cc.tl.ClusterAutoK(n_clusters=CLUSTER_COUNTS, max_runs=CLUSTER_MAX_RUNS,
                               convergence_tol=CLUSTER_CONVERGENCE_TOL,
                               model_params={"random_state": RANDOM_STATE, "trainer_params": trainer})
    niches.fit(data[training].copy())
    labels = niches.predict(data)
    return common.neighborhood_table(data.obs["FOV"], data.obs["cell_ID"], labels, fovs)


def main():
    path = common.output_path("cellcharter_varrone", "h5ad")
    prepare(common.load_cells()).write_h5ad(path, compression="gzip")
    print(f"Saved {path}; trVAE and niches will be fitted inside each prediction fold.")


if __name__ == "__main__":
    main()
