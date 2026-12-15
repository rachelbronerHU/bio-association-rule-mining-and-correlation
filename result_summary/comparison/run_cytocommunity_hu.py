"""Supervised CytoCommunity: separate biopsy predictions, with whole people held out.

The authors' tutorial is an executable script, not an importable training API.
We retain its model architecture and loss, import its sparse pooling code, and adapt
the data and biopsy folds. A training-only k-NN graph connects annotated cell types.
Runs on CPU or CUDA. Output: biopsy scores; first-repeat cell regions are fold-specific.
Source: github.com/huBioinfo/CytoCommunity, Tutorial/Supervised.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.neighbors import kneighbors_graph
from torch.nn import Linear
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import DenseGraphConv, GraphConv

import common

sys.path.append(os.path.join(common.HERE, "external"))
from sparse_mincut_pool import sparse_mincut_pool_batch

N_REGIONS = 10
N_REPEATS = 10
N_EPOCHS = 100
EMBEDDING = 512
BETA = 0.9
N_NEIGHBORS = None  # None: authors' square-root-of-mean-training-cell-count rule.
BATCH_SIZE = None   # None: power of two near half the training-image count.
LEARNING_RATE = None  # None: choose the authors' rate from the batch size below.
SMALL_BATCH_MAX = 16
SMALL_BATCH_LR = 1e-4
LARGE_BATCH_LR = 1e-3
RANDOM_STATE = 0
CPU_THREADS = 4


class Net(torch.nn.Module):
    """The authors' graph convolution, pooling, and classification architecture."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = GraphConv(in_channels, EMBEDDING)
        self.pool1 = Linear(EMBEDDING, N_REGIONS)
        self.conv3 = DenseGraphConv(EMBEDDING, EMBEDDING)
        self.lin1 = Linear(EMBEDDING, EMBEDDING)
        self.lin2 = Linear(EMBEDDING, out_channels)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        s = self.pool1(x)
        x, adj, mc_loss, o_loss = sparse_mincut_pool_batch(x, edge_index, s, batch)
        x = self.conv3(x, adj).mean(dim=1)
        return F.log_softmax(self.lin2(F.relu(self.lin1(x))), dim=-1), mc_loss + o_loss, s


def graph(cells, types, k, side):
    knn = kneighbors_graph(cells[["x_um", "y_um"]].to_numpy(),
                          min(k, len(cells) - 1), include_self=False)
    edges = torch.tensor(np.vstack((knn + knn.T).nonzero()), dtype=torch.long)
    x = torch.eye(len(types))[pd.Categorical(cells["cell type"], categories=types).codes]
    return Data(x=x, edge_index=edges, y=torch.tensor([side]))


def train_and_predict(graphs, train, test, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", CPU_THREADS)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = BATCH_SIZE if BATCH_SIZE is not None else max(1, int(2 ** round(np.log2(len(train) / 2))))
    model = Net(graphs[0].num_features, 2).to(device)
    rate = LEARNING_RATE if LEARNING_RATE is not None else (
        SMALL_BATCH_LR if batch_size <= SMALL_BATCH_MAX else LARGE_BATCH_LR)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    loader = DataLoader([graphs[i] for i in train], batch_size=batch_size, shuffle=True)
    for _ in range(N_EPOCHS):
        model.train()
        for data in loader:
            data = data.to(device)
            optimizer.zero_grad()
            out, pool_loss, _ = model(data.x, data.edge_index, data.batch)
            loss = (1 - BETA) * F.nll_loss(out, data.y) + BETA * pool_loss
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        found = []
        for i in test:
            g = graphs[i].to(device)
            batch = torch.zeros(g.num_nodes, dtype=torch.long, device=device)
            out, _, regions = model(g.x, g.edge_index, batch)
            found.append((out.exp()[0, 1].item(), regions.argmax(dim=1).cpu().numpy()))
    return found


def run(prediction, labels=None):
    """Fit again for every held-out person; supplied labels support full permutation tests."""
    cells, fovs = common.prediction_data(prediction)
    side = common.biopsy_labels(fovs) if labels is None else labels
    people = common.biopsy_people(fovs)
    by_fov = dict(tuple(cells.groupby("fov")))
    types = sorted(cells["cell type"].unique())
    image_biopsies = fovs["biopsy"].to_numpy()
    chances, regions = [], []
    for training_biopsies, testing_biopsies in common.ps.person_folds(side, people):
        train = np.flatnonzero(fovs["biopsy"].isin(training_biopsies))
        test = np.flatnonzero(fovs["biopsy"].isin(testing_biopsies))
        # The held-out biopsy's cell count must not choose the training graph's k.
        k = N_NEIGHBORS if N_NEIGHBORS is not None else round(
            np.sqrt(np.mean([len(by_fov[fovs["FOV"].iloc[i]]) for i in train])))
        graphs = [graph(by_fov[fov], types, k, int(side[biopsy]))
                  for fov, biopsy in zip(fovs["FOV"], image_biopsies)]
        repeats = {biopsy: [] for biopsy in testing_biopsies}
        for seed in range(RANDOM_STATE, RANDOM_STATE + N_REPEATS):
            found = train_and_predict(graphs, train, test, seed)
            scores = pd.Series([chance for chance, _ in found], index=image_biopsies[test]).groupby(level=0).mean()
            for biopsy in testing_biopsies:
                repeats[biopsy].append(scores[biopsy])
            if seed == RANDOM_STATE:
                regions.extend(by_fov[fovs["FOV"].iloc[i]][["fov", "cell_ID"]].assign(
                    biopsy=image_biopsies[i], held_out_person=people[image_biopsies[i]], region=assignment)
                    for i, (_, assignment) in zip(test, found))
        chances.extend({"biopsy": biopsy, "PatientID": people[biopsy], "side": int(side[biopsy]),
                        "chance": np.mean(repeats[biopsy])} for biopsy in testing_biopsies)
    name = common.ps.name_of(prediction)
    return (pd.DataFrame(chances).assign(prediction=name),
            pd.concat(regions).rename(columns={"fov": "FOV"}).assign(prediction=name))


def main():
    chances, regions = zip(*(run(prediction) for prediction in common.PREDICTIONS))
    pd.concat(chances).to_csv(common.output_path("cytocommunity_hu"), index=False)
    pd.concat(regions).to_csv(common.output_path("cytocommunity_hu_cells"), index=False)


if __name__ == "__main__":
    main()
