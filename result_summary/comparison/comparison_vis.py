"""Shared loading and plots for the method notebooks in notebooks/."""
import ast
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.collections import LineCollection
from scipy import stats
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors

import common
import vis_helper as vh

NOTEBOOKS = os.path.join(common.HERE, "notebooks")
FIGURES = os.path.join(NOTEBOOKS, "figures")
NAMES = {"cortico_response_no_muscle": "Cortico response",
         "pathological_score_no_muscle": "Severe vs Control"}
GREY = "#d9d9d9"
MISSING = "#bdbdbd"  # color of missing values in tables
SAME_COLORS = {"yes": "#2E7D32", "partly": "#E08E0B", "no": "#C62828"}
SAVE = False  # the notebooks set this; True saves every figure in notebooks/figures


# Data

def load():
    """Cells without Muscle, all images, and the images of each prediction."""
    cells, fovs = common.ps.load_fovs()
    images = {common.ps.name_of(p): common.prediction_data(p, cells, fovs)[1] for p in common.PREDICTIONS}
    cells = common.clean_cells(cells)
    vh.set_cell_colors(cells)
    return cells, fovs, images


def script_settings(script):
    """The settings at the top of a method script, read without running it."""
    source = open(os.path.join(common.HERE, script), encoding="utf-8").read()
    settings = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name, text = node.targets[0].id, ast.get_source_segment(source, node.value)
            if name.isupper() and not text.startswith("os."):
                try:
                    settings[name] = ast.literal_eval(node.value)
                except ValueError:
                    settings[name] = text
    return settings


def show_settings(settings):
    """The settings as a two-column table."""
    display(pd.DataFrame({"value": [str(value) for value in settings.values()]},
                         index=pd.Index(list(settings), name="setting")))


def prediction_file(method, prediction, kind):
    """A file written by compare_predictions, or None before it has run."""
    path = common.output_path(f"prediction_{method}_{prediction}_{kind}")
    if not os.path.exists(path):
        print(f"Not there yet: {os.path.basename(path)} (run compare_predictions first)")
        return None
    return pd.read_csv(path, dtype={"biopsy": str, "PatientID": str})


def group_mix(cells, labels):
    """Share of each cell type inside each group (niche, neighborhood or region)."""
    return pd.crosstab(np.asarray(labels), cells["cell type"].to_numpy(), normalize="index")


def held_out_table(features):
    """Biopsy x feature, each biopsy's values from the fold that held its person out."""
    return features.pivot(index="biopsy", columns="feature", values="value")


def chosen_share(features, images):
    """Share of held-out people whose fold kept each feature."""
    people = common.biopsy_people(images)
    chosen = features.assign(person=features["biopsy"].map(people))
    return chosen.groupby("feature")["person"].nunique() / people.nunique()


def niche_cells(method, prediction, cells):
    """After compare_predictions: each held-out cell with its niche, type and position."""
    found = prediction_file(method, prediction, "cells")
    if found is None:
        return None
    return found.merge(cells[["fov", "cell_ID", "cell type", "x_um", "y_um"]],
                       left_on=["FOV", "cell_ID"], right_on=["fov", "cell_ID"])


# Graphs, drawn with the same rule each method uses

def nearest_edges(cells, k):
    """Each cell joined to its k nearest cells."""
    xy = cells[["x_um", "y_um"]].to_numpy()
    nearest = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy, return_distance=False)
    return np.array([(i, j) for i, row in enumerate(nearest) for j in row[1:]])


def triangle_edges(cells, prune=True):
    """Delaunay triangles, without triangles that have an unusually long edge (TrimNN's csv2gml)."""
    xy = cells[["x_um", "y_um"]].to_numpy()
    triangles = Delaunay(xy).simplices
    sides = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]]), axis=1)
    if prune:
        unique = np.unique(sides, axis=0)
        logs = np.log(np.linalg.norm(xy[unique[:, 0]] - xy[unique[:, 1]], axis=1))
        limit = stats.lognorm.ppf(0.99, loc=logs.mean(), s=logs.std(), scale=np.exp(logs.mean()))
        short = (np.linalg.norm(xy[sides[:, 0]] - xy[sides[:, 1]], axis=1) < limit).reshape(3, -1).all(axis=0)
        sides = np.sort(np.concatenate([triangles[short][:, [0, 1]], triangles[short][:, [1, 2]],
                                        triangles[short][:, [0, 2]]]), axis=1)
    return np.unique(sides, axis=0)


# One image

def draw_types(ax, cells, size, keep=None):
    """Cells colored by type; with `keep`, every other type is grey."""
    colors = [vh._CELL_COLORS.get(t, GREY) if keep is None or t in keep else GREY for t in cells["cell type"]]
    ax.scatter(cells["x_um"], cells["y_um"], s=size, c=colors, linewidths=0, zorder=2)


def draw_groups(ax, cells, labels, size, name):
    """Cells colored by their group (niche, neighborhood or region)."""
    labels = np.asarray(labels)
    groups = sorted(pd.unique(labels))
    palette = plt.get_cmap("tab10" if len(groups) <= 10 else "tab20")
    for i, group in enumerate(groups):
        part = cells[labels == group]
        ax.scatter(part["x_um"], part["y_um"], s=size, color=palette(i % 20), linewidths=0, label=f"{name} {group}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9, markerscale=2)


def draw_edges(ax, cells, edges, size, keep=None):
    """Cells by type, joined by the method's graph."""
    xy = cells[["x_um", "y_um"]].to_numpy()
    ax.add_collection(LineCollection(xy[edges], colors="#555555", linewidths=0.4, zorder=1))
    draw_types(ax, cells, size, keep)


def draw_windows(ax, cells, size, centers, window):
    """Example cells (black ring) and the cells of their window; all others grey."""
    xy = cells[["x_um", "y_um"]].to_numpy()
    members = NearestNeighbors(n_neighbors=window).fit(xy).kneighbors(xy[centers], return_distance=False)
    keep = np.zeros(len(cells), bool)
    keep[members.ravel()] = True
    ax.scatter(xy[~keep, 0], xy[~keep, 1], s=size, c=GREY, linewidths=0)
    draw_types(ax, cells[keep], size * 2)
    ax.scatter(xy[centers, 0], xy[centers, 1], s=size * 6, facecolors="none", edgecolors="black",
               linewidths=1.5, zorder=3)


def _style_map(ax, cells, title, area):
    x0, y0, side = area or (cells["x_um"].min(), cells["y_um"].min(),
                            max(np.ptp(cells["x_um"]), np.ptp(cells["y_um"])))
    ax.set(xlim=(x0, x0 + side), ylim=(y0 + side, y0), aspect="equal", xlabel="x (µm)", ylabel="y (µm)")
    ax.set_facecolor("#f4f4f4")
    ax.set_title(title, fontsize=12)


def _dot_size(cells, area):
    if area:
        x0, y0, side = area
        cells = cells[cells["x_um"].between(x0, x0 + side) & cells["y_um"].between(y0, y0 + side)]
    return float(np.clip(25000 / max(len(cells), 1), 6, 80))


def plot_image(cells, title, right=None, right_title="", area=None, name=None):
    """Left: the cells by type. Right: the same cells as the method sees them.

    `right(ax, cells, size)` draws the right panel; `area` = (x, y, side) in µm zooms in.
    """
    size = _dot_size(cells, area)
    fig, axes = plt.subplots(1, 2 if right else 1, figsize=(15, 7) if right else (8, 7.5), squeeze=False)
    draw_types(axes[0, 0], cells, size)
    _style_map(axes[0, 0], cells, "Cell types", area)
    if right:
        right(axes[0, 1], cells, size)
        _style_map(axes[0, 1], cells, right_title, area)
    types = sorted(cells["cell type"].unique())
    fig.legend(handles=vh._cell_handles(types, vh._CELL_COLORS), loc="lower center", ncol=8,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _finish(fig, name)


# Tables

def plot_heatmap(table, title, label, center=None, rows="", columns="", name=None):
    """A colored table; with `center`, values below it are blue and above it red."""
    values = table.to_numpy(dtype=float)
    if center is None:
        cmap, low, high = "viridis", np.nanmin(values), np.nanmax(values)
    else:
        spread = np.nanpercentile(np.abs(values - center), 98)
        cmap, low, high = "RdBu_r", center - spread, center + spread
    cmap = plt.get_cmap(cmap).with_extremes(bad=MISSING)
    height, width = table.shape
    fig, ax = plt.subplots(figsize=(min(16, max(6, 0.3 * width + 3)), min(12, max(4, 0.3 * height + 2))))
    image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
    _label_axes(ax, table)
    ax.set(ylabel=rows, xlabel=columns)
    fig.colorbar(image, ax=ax, label=label, shrink=0.8)
    ax.set_title(title, fontsize=13)
    fig.tight_layout()
    _finish(fig, name)


def plot_biopsy_tables(tables, images, title, name=None):
    """One row per biopsy, grouped by outcome; one column per feature; one panel per prediction.

    Each column is scaled to mean 0 and spread 1, as the lasso sees it.
    """
    fig, axes = plt.subplots(1, len(tables), figsize=(15, 6.5), squeeze=False)
    for ax, (name, table) in zip(axes[0], tables.items()):
        side = common.biopsy_labels(images[name])
        values = table.reindex(side.sort_values(kind="stable").index)
        values = (values - values.mean()) / values.std()
        image = ax.imshow(values.clip(-3, 3), aspect="auto", cmap=plt.get_cmap("RdBu_r").with_extremes(bad=MISSING),
                          vmin=-3, vmax=3, interpolation="nearest")
        negative, positive = (side == 0).sum(), (side == 1).sum()
        ax.axhline(negative - 0.5, color="black", linewidth=2)
        ax.set_yticks([(negative - 1) / 2, negative + (positive - 1) / 2],
                      [f"{images[name]['negative'].iloc[0]}\n{negative} biopsies",
                       f"{images[name]['positive'].iloc[0]}\n{positive} biopsies"])
        if values.shape[1] <= 60:
            ax.set_xticks(range(values.shape[1]), values.columns.astype(str), rotation=90, fontsize=8)
        else:
            ax.set_xticks([])
        ax.set_xlabel(f"{values.shape[1]} features")
        ax.set_title(NAMES.get(name, name), fontsize=12)
    fig.colorbar(image, ax=axes[0].tolist(), label="value, scaled per feature", shrink=0.8)
    fig.suptitle(title, fontsize=14)
    _finish(fig, name)


def plot_bars(values, title, label, line=None, name=None):
    """Horizontal bars, largest on top; `line` marks a cutoff on the bars."""
    values = values.sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, 0.25 * len(values) + 1)))
    ax.barh(values.index.astype(str), values.to_numpy(), color="#5B7DB1")
    if line is not None:
        ax.axvline(line, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel=label)
    ax.set_title(title, fontsize=13)
    vh.tidy_axes(ax)
    fig.tight_layout()
    _finish(fig, name)


def plot_ranked(values, title, label, cut=None, name=None):
    """Values sorted from largest to smallest on a log scale; `cut` marks how many are kept."""
    values = values[values > 0].sort_values(ascending=False).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(values) + 1), values, color="#5B7DB1")
    if cut is not None:
        ax.axvline(cut, color="black", linestyle="--", linewidth=1)
        ax.text(cut * 1.1, values.max(), f"top {cut}", va="top")
    ax.set(xscale="log", yscale="log", xlabel="rank", ylabel=label)
    ax.set_title(title, fontsize=13)
    vh.tidy_axes(ax)
    fig.tight_layout()
    _finish(fig, name)


def plot_kept_features(method, images, what, rename=None, most=40):
    """After compare_predictions: how often each feature was kept, and the held-out table."""
    tables = {}
    for prediction, images_of in images.items():
        features = prediction_file(method, prediction, "features")
        if features is None:
            continue
        tables[prediction] = held_out_table(features)
        share = chosen_share(features, images_of).nlargest(most)
        if rename:
            share.index = share.index.map(rename)
        plot_bars(share, f"{what} kept: {NAMES[prediction]}", "share of held-out people whose fold kept it",
                  name=f"{method}_kept_{prediction}")
    if tables:
        print("Each biopsy's values come from the fold that held its person out. Grey: not kept in that fold.")
        plot_biopsy_tables(tables, images, "The table prediction used (held-out biopsies)", name=f"{method}_held_out")


def show_steps(method):
    """The authors' pipeline next to ours, one row per step."""
    steps = pd.read_csv(os.path.join(NOTEBOOKS, "method_steps.csv"))
    steps = steps[steps["method"] == method].drop(columns="method").set_index("step")
    color = lambda same: f"color: {SAME_COLORS.get(same, 'black')}; font-weight: bold"
    display(steps.style.map(color, subset=["same"])
            .set_properties(**{"text-align": "left", "white-space": "normal"}))


def _label_axes(ax, table, most=60):
    for axis, labels in ((ax.yaxis, table.index), (ax.xaxis, table.columns)):
        if len(labels) <= most:
            axis.set_ticks(range(len(labels)), [str(label) for label in labels], fontsize=8)
        else:
            axis.set_ticks([])
    plt.setp(ax.get_xticklabels(), rotation=90)


def _finish(fig, name):
    if SAVE and name:
        vh.save_figure(fig, name, figure_dir=FIGURES)
    plt.show()
