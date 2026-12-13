"""Plots for rule lift versus tissue composition; analysis stays in the notebook."""
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from vis_helper import KIND_COLORS, ZERO, _finish, rule_name, tidy_axes, figure_titles


KINDS = {"avoids": "Negative", "attracts": "Positive"}
STATUS_COLORS = {"Not stored by mining": "#b8b7b1", "Below mining thresholds": "#6487B2",
                 "Mining thresholds only": "#C98A1F", "Passed FDR": "#389469"}


def pca_markers(component):
    """Marker shapes and labels for the low, middle and high thirds of a component."""
    if component == "PC1":
        return {"Left third": "<", "Middle third": "o", "Right third": ">"}
    if component == "PC2":
        return {"Bottom third": "v", "Middle third": "o", "Top third": "^"}
    return {"Low third": "v", "Middle third": "o", "High third": "^"}


def stage_markers(stages):
    """Distinct shapes in the trend's stage order: circle, diamond, triangle, then squares."""
    return dict(zip(stages, ("o", "D", "^", "s", "v", "P", "X")))


def plot_lift_shares(table, organ, save=None, subtitle=None, per_fov=False):
    """Lift vs cell shares, with one dot per rule mean or per rule-FOV occurrence."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
    mean = "" if per_fov else "Mean "
    for row_axes, (kind, label) in zip(axes, KINDS.items()):
        shown = table[table["Organ"].eq(organ) & table["Kind"].eq(kind)]
        count = f"{shown['Clean_Rule'].nunique()} rules · {len(shown)} pairs" if per_fov else f"{len(shown)} rules"
        for ax, side in zip(row_axes, ("center", "neighbor")):
            ax.scatter(shown[f"{side}_share"] * 100, shown["Lift"], s=12 if per_fov else 42,
                       color=KIND_COLORS[kind], alpha=0.35 if per_fov else 0.8,
                       edgecolors="none" if per_fov else "white", linewidths=0.5, zorder=3)
            ax.axhline(1, color=ZERO, lw=1, ls="--")
            ax.set(xlim=(0, 100), ylim=(0, None), xticks=[0, 25, 50, 75, 100],
                   xlabel=f"{mean}{side} cell share (%)".capitalize(), ylabel=f"{mean}lift".capitalize())
            ax.set_title(f"{label} ({kind}) · {count}", color=KIND_COLORS[kind], fontsize=11)
            tidy_axes(ax, grid="both")
    title = "Rule lift vs cell shares: one dot per rule × FOV" if per_fov else "Mean rule lift vs mean cell shares"
    fig.tight_layout()
    figure_titles(fig, title, organ, subtitle=subtitle)
    _finish(fig, save)


def plot_correlations(result, organ, top_n=12, save=None, subtitle=None):
    """The strongest correlations per sign, on the same -1 to 1 colour scale."""
    fig, axes = plt.subplots(1, 2, figsize=(13, max(3.5, 0.36 * top_n + 1.6)))
    for ax, (kind, label) in zip(axes, KINDS.items()):
        current = result[result["Organ"].eq(organ) & result["Kind"].eq(kind)]
        shown = current.head(top_n)
        ax.set_title(f"{label} ({kind}) · {len(shown)} of {len(current)} rules",
                     color=KIND_COLORS[kind], fontsize=11)
        if shown.empty:
            ax.text(0.5, 0.5, "No varying rules with enough FOVs", ha="center")
            ax.set_axis_off()
            continue
        rho = shown.set_index("Clean_Rule")[["center rho", "neighbor rho"]]
        rho.columns = ["Center share", "Neighbor share"]
        rho.index = [f"{rule_name(rule, kind)}  (n={n})"
                     for rule, n in zip(shown["Clean_Rule"], shown["n_FOV"])]
        sns.heatmap(rho, ax=ax, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
                    cbar_kws={"label": "Spearman ρ", "shrink": 0.7})
        ax.set(xlabel="", ylabel="")
        ax.tick_params(axis="y", labelrotation=0, labelsize=9)
    fig.tight_layout()
    figure_titles(fig, "Rule lift vs cell shares: Spearman correlations", organ, subtitle=subtitle)
    _finish(fig, save)


def plot_examples(rules, result, organ, save=None, title=None, per_page=4, groups=None, markers=None):
    """Mining/FDR status by colour, optionally FOV groups by shape; statistics use all dots."""
    selected = result[result["Organ"].eq(organ)]
    marker_map = {None: "o"} if groups is None else markers
    footer = 0.45 if groups is None else 1.05
    for start in range(0, len(selected), per_page):
        page = selected.iloc[start:start + per_page]
        fig, axes = plt.subplots(len(page), 2,
                                 figsize=(10, 3 * len(page) + (1 if groups is None else 1.8)),
                                 sharey="row", squeeze=False)
        for row_axes, (_, stat) in zip(axes, page.iterrows()):
            kind = stat["Kind"]
            points = rules[rules["Organ"].eq(organ) & rules["Kind"].eq(kind)
                           & rules["Clean_Rule"].eq(stat["Clean_Rule"])]
            detail = f"loading {stat['loading']:+.3f} · " if "loading" in stat else ""
            if "trend FDR" in stat:
                detail += f"trend FDR {stat['trend FDR']:.3g} · "
            for ax, side in zip(row_axes, ("center", "neighbor")):
                for status, color in STATUS_COLORS.items():
                    colored = points[points["status"].eq(status)]
                    for group, marker in marker_map.items():
                        dots = colored if groups is None else colored[colored["FOV"].map(groups).eq(group)]
                        ax.scatter(dots[f"{side} fraction"] * 100, dots["Lift"], marker=marker,
                                   s=25 if groups is None else 42, color=color, alpha=0.75,
                                   edgecolors="none" if groups is None else "white", linewidths=0.4)
                ax.axhline(1, color=ZERO, lw=1, ls="--")
                ax.set(xlabel=f"{side.capitalize()} share of all cells (%)", ylabel="Lift")
                ax.set_title(f"{KINDS[kind]}: {rule_name(stat['Clean_Rule'], kind)}\n"
                             f"{detail}ρ = {stat[f'{side} rho']:.2f} · n = {stat['n_FOV']} FOVs",
                             fontsize=10)
                tidy_axes(ax)
        handles = [Patch(facecolor=color, label=status) for status, color in STATUS_COLORS.items()]
        fig.legend(handles=handles, loc="lower center", ncol=len(STATUS_COLORS), frameon=False,
                   title="Rule status (color)" if groups is not None else None,
                   fontsize=9, title_fontsize=9, bbox_to_anchor=(0.5, 0.04 / fig.get_figheight()))
        if groups is not None:
            handles = [Line2D([], [], marker=marker, ls="none", markerfacecolor="none",
                              markeredgecolor="0.25", markersize=7, label=group)
                       for group, marker in marker_map.items()]
            fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False,
                       title="FOV group (shape)", fontsize=9, title_fontsize=9,
                       bbox_to_anchor=(0.5, 0.53 / fig.get_figheight()))
        heading = title or f"Rule lift vs cell shares · {organ}"
        page_label = f" · page {start // per_page + 1}" if len(selected) > per_page else ""
        fig.suptitle(heading + page_label, fontsize=14)
        fig.tight_layout(rect=(0, footer / fig.get_figheight(), 1, 1))
        name = f"{save}_{start // per_page + 1}" if save and len(selected) > per_page else save
        _finish(fig, name)
