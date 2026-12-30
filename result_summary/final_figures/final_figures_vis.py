"""Drawing for the final figures. Shared pieces come from `vis_helper.py`."""
import textwrap
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, hsv_to_rgb, to_hex, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox, blended_transform_factory, offset_copy

from vis_helper import (ARROWS, HAS_RULE, NO_RULE, _category_colors, _cell_handles, save_figure, cell_name, rule_name, draw_lift_ends,
                        draw_fired_share, INK, GRID, ZERO, UP_ARROW, DOWN_ARROW, WARM, COOL, CLASS_COLORS, FOV_TAGS,
                        stars)
from rule_trends_vis import draw_trend_block as _trend_block, trend_width as _trend_width

_FIGURE_DIR = Path(__file__).resolve().parent / "summary_downloads"
_KEY_DIR = _FIGURE_DIR / "keys"
PANEL_INCHES = 2.5
FONT_SIZE = 20     # pt while drawing; place every PDF at PRINT_FONT / FONT_SIZE
PRINT_FONT = 7     # pt, body text in the assembled figure
TITLE_FONT = 8     # pt, plot titles, in bold
PANEL_FONT = 11    # pt, uppercase panel letters in the assembled figure
PANEL_TITLE_FONT = 9  # pt, assembly headings above the plot titles
FONT_FAMILY = "Arial"
CELL_COLORING = "structure"   # the cells of the FOV maps: "structure", by STRUCTURE_COLORS, or "full", a colour per type
STRUCTURE_COLORS = {"Epithelial": "#3B7D3A", "Goblet": "#A3D07A", "Stroma": "#E0AE45",
                    "Immune": "#B9AFCB", "Muscle": "#A58A88", "Other": "#DADAD7"}   # greyish: the lineages behind
KIND_COLORS = {"attracts": WARM, "avoids": COOL}
plt.rcParams["pdf.fonttype"] = 42   # saving happens outside the rc_context

EDGE_LAYER = {"avoids": 1, "attracts": 2}
EDGE_HEADS = {"attracts": "-|>,head_length=0.6,head_width=0.4", "avoids": "-[,widthB=0.6,lengthB=0"}
WEAKEST = 0.5      # the |log2 lift| a network line is never drawn thinner than
SHARE_LINE = 5     # pt, the line of a rule found in every unit of its group
LONE = 0.3         # the dot area of a cell type with no rule, as a share of the others'
BAR_COLORS = ["#5c7286", "#e1e4e7"]   # the rules of a FOV: significant, not significant
COUNT_COLORS = ("#dbe4f0", "#1F4E8C")   # few cells to many
PATIENT_COLORS = {"Healthy control": ["#7A4FB5", "#7A4A21", "#E6C229"], "Ulcerative colitis": ["#35B6CC", "#3D3D3D", "#A98B66"],
                  "Crohn's disease": ["#8A8F2A", "#F4B9A7", "#23306B"]}   # apart from the stages and the counts
BACKDROP, BACKDROP_SIZE = "#d3d7db", 0.5
PALE_GREY = "#c9c8c2"
NO_RULE_FILL, NOT_TESTABLE_EDGE = "#cfd4d9", "#9aa0a6"   # testable without the rule; not testable, left white
PAIR_COLORS = {"center": ("#d9660a", "#f4cba3"), "neighbor": ("#1f9482", "#a9dad2")}   # paired, unpaired
PAIR_PAD = 9       # pt, from the middle of a dot of the pair to its box
MAP_FRAME = "#a3a29c"
TESTED_GAP = 0.8
EDGE = 0.35
RULE_SIZE = 2.5
STRIPE = 0.25
CLASS_MARK, CLASS_GAP = 0.6, 0.3   # the class square beside a rule name and its gap to the name, in font sizes


def build_inches(mm, font_size):
    """The width to draw a panel at, in inches, for it to print `mm` wide with its `font_size` text at PRINT_FONT."""
    return mm / 25.4 * font_size / PRINT_FONT


def _fonts(size):
    line = 0.5 * size / PRINT_FONT
    return {"font.size": size, "xtick.labelsize": size, "ytick.labelsize": size,
            "legend.fontsize": size, "legend.title_fontsize": size * TITLE_FONT / PRINT_FONT,
            "axes.titlesize": size * TITLE_FONT / PRINT_FONT, "axes.titleweight": "bold",
            "figure.titlesize": size * TITLE_FONT / PRINT_FONT, "figure.titleweight": "bold",
            "axes.labelsize": size, "font.family": [FONT_FAMILY, "DejaVu Sans"],
            "pdf.fonttype": 42, "axes.linewidth": line, "xtick.major.width": line, "ytick.major.width": line,
            "xtick.major.size": 2.5 * line, "ytick.major.size": 2.5 * line}


def _names_left(ax, aligned=()):
    """The left edge of the rule names of `ax` (and of the `aligned` axes), in `ax`'s axes units."""
    ax.get_figure(root=True).draw_without_rendering()
    left = min(label.get_window_extent().x0 for each in [ax, *aligned]
               for label in each.get_yticklabels() if label.get_text())
    return ax.transAxes.inverted().transform((left, 0))[0]


def _class_squares(ax, centers, classes, aligned=()):
    """A square at each row, CLASS_MARK of the font size wide and CLASS_GAP of it left of the names of `ax` and
    of the `aligned` axes (so they share one column), at `centers` in data units, coloured by its rule's class
    (CLASS_COLORS)."""
    size = plt.rcParams["font.size"]
    per_point = ax.get_figure(root=True).dpi / 72 / ax.bbox.width
    middle = _names_left(ax, aligned) - (CLASS_GAP + CLASS_MARK / 2) * size * per_point
    across = blended_transform_factory(ax.transAxes, ax.transData)
    for center, name in zip(centers, classes):
        if name in CLASS_COLORS:
            ax.plot(middle, center, **_class_square(CLASS_COLORS[name]), transform=across, clip_on=False)


def _class_square(color):
    """The look of a class square in `color`, for the rows and for the keys alike."""
    return dict(marker="s", ms=CLASS_MARK * plt.rcParams["font.size"], mew=0, color=color, linestyle="none")


def _class_handles(colors=CLASS_COLORS):
    return [Line2D([], [], **_class_square(color), label=group) for group, color in colors.items()]


def _class_key(fig):
    """The rule classes in one row under `fig`, as squares; returns it."""
    return fig.legend(handles=_class_handles(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=len(CLASS_COLORS),
                      frameon=False, handletextpad=0.3, columnspacing=1.5)


def save_class_key(font_size, colors=CLASS_COLORS, name="rule_classes", ncol=2):
    """A square per rule class in its `colors` colour, the squares' by default, in `ncol` columns, saved as
    keys/<name>."""
    with plt.rc_context(_fonts(font_size)):
        handles = _class_handles(colors)
    _save_key(handles, font_size, name, ncol=ncol)


def _fresh_folder(save):
    """The folder `save` in summary_downloads, emptied of its PDFs."""
    folder = _FIGURE_DIR / save
    for old in folder.glob("*.pdf"):
        old.unlink()
    return folder


def _save_boxes(fig, boxes, folder):
    """`fig` cut to each box of `boxes` ({name: box in display units}), saved as folder/<name>.pdf,
    saying where."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, box in boxes.items():
        fig.savefig(folder / f"{name}.pdf", bbox_inches=box.transformed(fig.dpi_scale_trans.inverted()))
    print(f"saved {', '.join(boxes)} in {folder}")


def _save_parts(fig, parts, folder, name, piece):
    """`fig` saved as folder/<name>, and each part (axes or subfigure) cut out on its own
    as <piece>_1, <piece>_2 …; the layout then frozen."""
    save_figure(fig, name, figure_dir=folder)
    fig.set_layout_engine("none")
    _save_boxes(fig, {f"{piece}_{n}": part.get_tightbbox().padded(2) for n, part in enumerate(parts, 1)}, folder)


def _save_row(fig, parts, save, piece):
    """Empty the folder `save` of its PDFs, then save the figure and its parts in it."""
    folder = _fresh_folder(save)
    _save_parts(fig, parts, folder, save, piece)
    return folder


def _save_key(handles, font_size, name, folder=_KEY_DIR, ncol=1):
    """A legend of `handles` in `ncol` columns, saved as folder/<name>.pdf, by default in summary_downloads/keys."""
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(figsize=(1, 1))
        ax.legend(handles=handles, loc="center", frameon=False, ncol=ncol, handletextpad=0.2, columnspacing=1,
                  labelspacing=0.3)
        ax.axis("off")
        save_figure(fig, name, figure_dir=folder)
    plt.show()


def pick_fovs(fovs, n, ends=False):
    """`n` FOVs spread evenly along `fovs`, or with `ends` the first `n` and the last `n`."""
    spots = (np.r_[:n, len(fovs) - n:len(fovs)] if ends
             else np.linspace(0, len(fovs) - 1, n).round().astype(int))
    return fovs[spots]


def ruled_types(rules, fovs):
    """The cell types a rule of `fovs` names, by name."""
    return sorted(set(rules.loc[rules["FOV"].isin(fovs), ["center", "neighbor"]].stack()))


def key_cells(cells, fovs, rules, n):
    """The `n` most common cell types of each FOV in `fovs`, together, and any other type a rule
    of those FOVs names ('center', 'neighbor'); most common first."""
    shown = cells.loc[cells["fov"].isin(fovs) & cells["cell type"].notna(), ["fov", "cell type"]].astype(str)
    top = shown.groupby("fov")["cell type"].value_counts().groupby(level=0).head(n)
    named = rules.loc[rules["FOV"].isin(fovs), ["center", "neighbor"]].stack()
    keep = set(top.index.get_level_values("cell type")) | set(named)
    return [cell for cell in shown["cell type"].value_counts().index if cell in keep]


def _structures(cells):
    """Each cell's group in STRUCTURE_COLORS: Goblet and Muscle by type, the rest by population."""
    groups = cells["population"].replace("Epithel", "Epithelial")
    groups = groups.where(groups.isin(STRUCTURE_COLORS), "Other")
    return groups.mask(cells["cell type"].isin(["Goblet", "Muscle"]), cells["cell type"])


def _fov_map(ax, cells, colors, dot, scale_um, scale_font, colored=None, coloring=None):
    """Cells coloured by `coloring` (CELL_COLORING when None), with a `scale_um` bar in the top right corner when given, named just above the map;
    with `colored`, only those types, in their `colors`, RULE_SIZE times the dot, the rest in BACKDROP underneath, BACKDROP_SIZE times the dot."""
    size = cells["x_um"].max()
    types = cells["cell type"].astype(str)
    color, scale = types.map(colors), 1
    if colored is None and (coloring or CELL_COLORING) == "structure":
        color = _structures(cells).map(STRUCTURE_COLORS)
    if colored is not None:
        kept = types.isin(colored)
        order = kept.argsort(kind="stable")
        cells, color = cells.iloc[order], color.where(kept, BACKDROP).iloc[order]
        scale = np.where(kept, RULE_SIZE, BACKDROP_SIZE)[order]
    ax.scatter(cells["x_um"], cells["y_um"], s=dot * (400 / size) ** 2 * scale, linewidths=0, c=color.tolist())
    if scale_um:
        inset = 0.04 * size
        ax.plot([size - inset - scale_um, size - inset], [inset, inset], color=INK, lw=4, solid_capstyle="butt")
    if scale_um and scale_font != 0:
        ax.annotate(f"{scale_um} µm", (size - inset, 1), xycoords=("data", "axes fraction"), xytext=(0, 3),
                    textcoords="offset points", ha="right", va="bottom", color=INK, fontsize=scale_font,
                    annotation_clip=False)
    ax.set(xticks=[], yticks=[], aspect="equal")
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set(color=MAP_FRAME, linewidth=1)


def fov_tags(n):
    """One colour per marked FOV, from the first of FOV_TAGS (dark) for the first to the last (light)."""
    return [to_hex(color) for color in LinearSegmentedColormap.from_list("fovs", FOV_TAGS)(np.linspace(0, 1, n))]


def stage_colors(stages):
    """Each of `stages` (one per FOV) in its stage's PCA colour."""
    colors, _ = _category_colors(stages)
    return [to_hex(colors[stage]) for stage in stages]


def _tag(ax, color, bottom=False):
    """A filled triangle in the top left corner, or the bottom left with `bottom`, in `color`."""
    edge, tip = (0, 0.15) if bottom else (1, 0.85)
    ax.add_patch(Polygon([(0, edge), (0.15, edge), (0, tip)], closed=True, color=color, lw=0,
                         transform=ax.transAxes, clip_on=False, zorder=4))


def _row(n, width, gap_after=None):
    """A figure with a row of `n` square axes `width` long, a blank half-size space after the first
    `gap_after` of them, and how much larger a panel is than PANEL_INCHES."""
    ratios = [1] * n if gap_after is None else [1] * gap_after + [0.5] + [1] * (n - gap_after)
    fig, axes = plt.subplots(1, len(ratios), layout="constrained", squeeze=False,
                             figsize=(width, width / sum(ratios)), width_ratios=ratios)
    axes = list(axes.ravel())
    if gap_after is not None:
        axes.pop(gap_after).set_visible(False)
    return fig, axes, width / sum(ratios) / PANEL_INCHES


def plot_rules_per_fov(counts, marked, width, height, font_size, spans=(), stripes=None, stripe_stages=None,
                       stripe_colors=None, save=None):
    """Stacked bar of rules per FOV, the columns of `counts` in BAR_COLORS, and under each marked FOV
    a dot in its tag colour; no dots when `marked` is empty.

    spans   : (FOVs, colour) pairs; under the bars of each, a line in its colour.
    stripes : {name: group per FOV}; under the bars, a named stripe per entry, each FOV in its group's
              PCA colour, grey when it has none.
    stripe_stages : the groups the stripes colour, the others grey; all of them when None.
    stripe_colors : {name: {group: colour}} for the stripes with colours of their own, all of their groups coloured.
    save  : the figure's name; the bars and the y axis are also cut out on their own beside it,
            as <save>_bars and <save>_y_axis, at the same height.
    """
    with plt.rc_context(_fonts(font_size)):
        stripes = stripes or {}
        fig, axes = plt.subplots(1 + len(stripes), 1, layout="constrained", sharex=True, squeeze=False,
                                 figsize=(width, height + STRIPE * len(stripes)),
                                 height_ratios=[height] + [STRIPE] * len(stripes))
        ax, *strips = axes[:, 0]
        edges, below = np.arange(len(counts) + 1) - 0.5, np.zeros(len(counts))
        for strip, (name, groups) in zip(strips, stripes.items()):
            own = (stripe_colors or {}).get(name)
            shades = own or _category_colors(groups)[0]
            if stripe_stages is not None and not own:
                shades = {group: shades[group] for group in stripe_stages if group in shades}
            strip.bar(edges[:-1], 1, width=1.05, align="edge", linewidth=0,
                      color=groups.reindex(counts.index).map(shades).fillna(PALE_GREY).tolist())
            strip.set_yticks([0.5], [name])
            strip.tick_params(length=0)
            strip.spines[:].set_visible(False)
        for column, color in zip(counts, BAR_COLORS):
            ax.stairs(below + counts[column], edges, baseline=below, fill=True, lw=0, color=color)
            below = below + counts[column].to_numpy()
        ax.set_ylim(0)
        if len(marked):
            ax.scatter([counts.index.get_loc(fov) for fov in marked], [0] * len(marked), s=150,
                       c=fov_tags(len(marked)), clip_on=False, zorder=3, transform=ax.get_xaxis_transform())
        for fovs, color in spans:
            spots = [counts.index.get_loc(fov) for fov in fovs]
            ax.plot([min(spots) - 0.5, max(spots) + 0.5], [-0.02, -0.02], color=color, lw=8,
                    solid_capstyle="butt", clip_on=False, transform=ax.get_xaxis_transform())
        ax.set(xticks=[], xlabel="" if stripes else "FOVs", ylabel="Rules", xlim=(-0.5, len(counts) - 0.5))
        (strips or [ax])[-1].set(xticks=[], xlabel="FOVs")
        for part in [ax, *strips]:
            part.tick_params(axis="x", which="both", length=0)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.spines[["top", "right"]].set_visible(False)
    if save:
        save_figure(fig, save, figure_dir=_FIGURE_DIR)
        whole, left = Bbox.union([part.get_tightbbox() for part in [ax, *strips]]), ax.get_window_extent().x0
        _save_boxes(fig, {f"{save}_bars": Bbox([[left, whole.y0], [whole.x1, whole.y1]]),
                          f"{save}_y_axis": Bbox([[whole.x0, whole.y0], [left, whole.y1]])}, _FIGURE_DIR)
    plt.show()


def save_significance_key(max_fdr, font_size):
    """The bar colours of `plot_rules_per_fov`, saved as keys/significance."""
    labels = [f"significant (FDR ≤ {max_fdr})", "not significant"]
    _save_key([Patch(color=c, label=l) for c, l in zip(BAR_COLORS, labels)], font_size, "significance", ncol=2)


def plot_fov_maps(cells, fovs, cell_colors, key, width, font_size, dot=10, scale_um=100, scale_bars=0,
                  scale_font=None, gap_after=None, tags=None, stages=None, titles=None, key_columns=1, coloring=None,
                  save=None):
    """A row of FOV maps, cells coloured by `coloring` (CELL_COLORING when None), the first `scale_bars` with a `scale_um` bar.

    key  : the cell types named in the cell type key, in its order, in `key_columns` columns; no key when None.
    dot  : cell dot area on a 400 um map of PANEL_INCHES; larger maps get smaller dots.
    scale_font : font size of the scale bar's label; `font_size` when None, no label when 0.
    gap_after : a blank space after this many maps; none when None.
    tags : the corner triangle colours, one per map; `fov_tags` when None, no triangles when empty.
    stages : the stage of each map, shown as a bottom left triangle in its `stage_colors`; none when None.
    titles : a title above each map, one per map; none when None.
    save : a folder in summary_downloads, emptied of its PDFs, then given the row,
           each map on its own (map_1, map_2 …) and the cell type key.
    """
    tags = fov_tags(len(fovs)) if tags is None else tags
    with plt.rc_context(_fonts(font_size)):
        fig, axes, scale = _row(len(fovs), width, gap_after)
        if scale_bars and scale_font != 0:
            fig.set_figheight(fig.get_figheight() + 2 * (scale_font or font_size) / 72)
        for n, (fov, ax) in enumerate(zip(fovs, axes)):
            _fov_map(ax, cells[cells["fov"].eq(fov)], cell_colors, dot * scale ** 2,
                     scale_um if n < scale_bars else None, scale_font, coloring=coloring)
            if tags:
                _tag(ax, tags[n])
            if stages is not None:
                _tag(ax, stage_colors(stages)[n], bottom=True)
            if titles:
                ax.set_title(titles[n])
    if save:
        _save_row(fig, axes, save, "map")
        if key is not None:
            save_cell_key(key, cell_colors, font_size, save, key_columns)
    plt.show()


def save_cell_key(key, cell_colors, font_size, save, ncol=1):
    """The key of the FOV maps in `ncol` columns, saved as <save>/cells.pdf in summary_downloads: the types of
    `key` in its order, or the groups of STRUCTURE_COLORS, by CELL_COLORING."""
    if CELL_COLORING == "structure":
        key, cell_colors = STRUCTURE_COLORS, STRUCTURE_COLORS
    save_types_key(key, cell_colors, font_size, save, ncol)


def save_types_key(types, colors, font_size, save, ncol):
    """A dot in its colour per type of `types`, saved as <save>/cells.pdf in summary_downloads."""
    handles = _cell_handles(types, colors)
    for handle in handles:
        handle.set_markersize(0.8 * font_size)
    _save_key(handles, font_size, "cells", _FIGURE_DIR / save, ncol)


def _crossings(order, pairs):
    """How many lines cross when the nodes sit on a circle in `order`, one line per pair."""
    spot = {node: i for i, node in enumerate(order)}
    a, b = np.sort([[spot[x], spot[y]] for x, y in pairs], axis=1).T
    inside = lambda x: (a[:, None] < x) & (x < b[:, None])
    shared = (a[:, None] == a) | (a[:, None] == b) | (b[:, None] == a) | (b[:, None] == b)
    return np.sum((inside(a) ^ inside(b)) & ~shared) // 2


def _too_close(order, apart):
    """How many places the pairs of `apart` lack to be a quarter of the circle `order` from each other."""
    gaps = [abs(order.index(a) - order.index(b)) for a, b in apart]
    return sum(max(0, len(order) // 4 - min(gap, len(order) - gap)) for gap in gaps)


def _circle_order(nodes, pairs, apart=()):
    """`nodes` reordered, two at a time, while that leaves fewer crossing lines, the pairs of `apart` first of all
    kept away from each other."""
    def cost(order):
        return _too_close(order, apart), _crossings(order, pairs) if pairs else 0

    order = sorted(nodes)
    best = cost(order)
    improved = True
    while improved:
        improved = False
        for i, j in combinations(range(len(order)), 2):
            order[i], order[j] = order[j], order[i]
            count = cost(order)
            if count < best:
                best, improved = count, True
            else:
                order[i], order[j] = order[j], order[i]
    return order


def _network(ax, rules, colors, node, line, strongest, shown=None, types=(), order=None):
    """One FOV's rules on a circle of cell types: centre to neighbour, → attracts, ⊣ avoids, thicker for a
    stronger |log2 lift| (never thinner than WEAKEST). A rule of a type with itself is a small loop. The
    types of its rules sit evenly around the circle, and `types` without a rule in the gaps between them,
    LONE the size. With `shown`, (centre, neighbour, kind) of some rules, the others are grey behind them. With a 'Share'
    column, a line is as thick as its rule's share, `strongest` at 1, instead. `order` : the types around the circle,
    when they are to sit in the same places as in another network."""
    named = set(rules["center"]) | set(rules["neighbor"])
    if order is None:
        pairs = {tuple(sorted(pair)) for pair in zip(rules["center"], rules["neighbor"]) if pair[0] != pair[1]}
        order = _spread(_circle_order(named, list(pairs)), sorted(set(types) - named))
    xy = dict(zip(order, np.c_[_circle(len(order))]))
    strength = (rules["Share"] * strongest if "Share" in rules
                else np.log2(rules["Lift"].clip(lower=2.0 ** -strongest)).abs().clip(WEAKEST, strongest))
    for rule, lw in zip(rules.itertuples(), line * strength):
        color, layer = KIND_COLORS[rule.Kind], EDGE_LAYER[rule.Kind]
        if shown and (rule.center, rule.neighbor, rule.Kind) not in shown:
            color, layer = PALE_GREY, 0
        if rule.center == rule.neighbor:
            ax.add_patch(Circle(1.1 * xy[rule.center], 0.1, fill=False, color=color, lw=lw, zorder=layer))
        else:
            ax.add_patch(FancyArrowPatch(xy[rule.center], xy[rule.neighbor], arrowstyle=EDGE_HEADS[rule.Kind],
                                         connectionstyle="arc3,rad=0.2", mutation_scale=5 * line,
                                         shrinkA=node ** 0.5, shrinkB=node ** 0.5, color=color, lw=lw,
                                         zorder=layer))
    if order:
        ax.scatter(*np.array([xy[cell] for cell in order]).T, linewidths=0, zorder=3,
                   s=[node if cell in named else LONE * node for cell in order], c=[colors[cell] for cell in order])
    ax.set(xticks=[], yticks=[], aspect="equal", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))
    ax.spines[:].set_visible(False)


def _spread(spaced, rest):
    """`spaced` evenly around a circle, `rest` in order in the places between them."""
    total = len(spaced) + len(rest)
    places = {round(i * total / len(spaced)): cell for i, cell in enumerate(spaced)} if spaced else {}
    rest = iter(rest)
    return [places[at] if at in places else next(rest) for at in range(total)]


def save_edge_key(font_size, line=1.5, strongest=3, widths=True):
    """→ attracts and ⊣ avoids in their colours, then with `widths` the line width for each |log2 lift|, as on a
    network of PANEL_INCHES drawn with `line` and `strongest`; saved as keys/edges."""
    rows = [(kind, KIND_COLORS[kind], EDGE_HEADS[kind], line * (strongest if widths else 1)) for kind in KIND_COLORS]
    rows += [(f"|log2 lift| {s}", INK, "-", line * s) for s in (1, 2, strongest) if widths]
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(figsize=(3, 0.4 * len(rows)))
        for y, (label, color, head, lw) in enumerate(rows):
            ax.add_patch(FancyArrowPatch((0, -y), (1, -y), arrowstyle=head, mutation_scale=5 * line,
                                         color=color, lw=lw))
            ax.text(1.3, -y, label, va="center")
        ax.set(xlim=(0, 1.3), ylim=(0.5 - len(rows), 0.5))
        ax.axis("off")
        save_figure(fig, "edges", figure_dir=_KEY_DIR)
    plt.show()


def _fov_types(cells, fov, colors):
    """The cell types of `fov` in `cells` that have a colour in `colors`."""
    types = cells.loc[cells["fov"].eq(fov), "cell type"].dropna().astype(str).unique()
    return [cell for cell in types if cell in colors]


def plot_rule_networks(rules, fovs, cell_colors, width, font_size, cells=None, node=150, line=1.5, strongest=3,
                       gap_after=None, tags=None, stages=None, key=None, key_columns=1, save=None):
    """A row of rule networks, one per FOV, drawn by `_network`, each with every cell type of its FOV in
    `cells` as a node (only those of its rules when None); the nodes of each are ordered on their circle so
    as few lines cross as can be found.

    rules     : one row per rule, with 'FOV', 'center', 'neighbor', 'Kind' and 'Lift'.
    node      : node dot area; line : line width per unit of |log2 lift|, which stops at `strongest`;
                both for a network of PANEL_INCHES.
    gap_after : a blank space after this many networks; none when None.
    tags      : the corner triangle colours, one per network; `fov_tags` when None, no triangles when empty.
    stages    : the stage of each network, shown as a bottom left triangle in its `stage_colors`;
                none when None.
    key       : the cell types named in the networks' own key, always a colour per type, in `key_columns`
                columns; no key when None.
    save      : a folder in summary_downloads, emptied of its PDFs, then given the row, each
                network on its own (network_1 …) and the key.
    """
    tags = fov_tags(len(fovs)) if tags is None else tags
    with plt.rc_context(_fonts(font_size)):
        fig, axes, scale = _row(len(fovs), width, gap_after)
        node, line = node * scale ** 2, line * scale
        for n, (fov, ax) in enumerate(zip(fovs, axes)):
            _network(ax, rules[rules["FOV"].eq(fov)], cell_colors, node, line, strongest,
                     types=() if cells is None else _fov_types(cells, fov, cell_colors))
            if tags:
                _tag(ax, tags[n])
            if stages is not None:
                _tag(ax, stage_colors(stages)[n], bottom=True)
    if save:
        _save_row(fig, axes, save, "network")
        if key is not None:
            save_types_key(key, cell_colors, font_size, save, key_columns)
    plt.show()


def plot_trend_networks(networks, shown, cell_colors, width, font_size, node=110, name="networks", save=None):
    """The rule network of each group of `networks` side by side, every cell type in the same place in all of them:
    a line is as thick as the share of the group's testable units with the rule, the rules of `shown` in
    colour and the others grey.

    networks : {group: one row per rule, with 'center', 'neighbor', 'Kind' and 'Share'}.
    shown    : (centre, neighbour, kind) of the rules to stand out.
    node     : as in `plot_rule_networks`; a share of 1 is a line SHARE_LINE wide.
    save     : a folder in summary_downloads, given the networks as <name>.

    Returns the cell types on them.
    """
    rules = pd.concat(networks.values())
    pairs = {tuple(sorted(pair)) for pair in zip(rules["center"], rules["neighbor"]) if pair[0] != pair[1]}
    named = set(rules["center"]) | set(rules["neighbor"])
    apart = [pair[:2] for pair in shown if pair[0] != pair[1] and named.issuperset(pair[:2])]
    order = _circle_order(named, list(pairs), apart)
    with plt.rc_context(_fonts(font_size) | {"axes.titlesize": font_size, "axes.titleweight": "normal"}):
        fig, axes, scale = _row(len(networks), width)
        fig.set_figheight(fig.get_figheight() + 1.6 * font_size / 72)
        for ax, (group, found) in zip(axes, networks.items()):
            _network(ax, found, cell_colors, node * scale ** 2, SHARE_LINE / 3, 3, shown=shown, order=order)
            ax.scatter(*_circle(len(order)), s=node * scale ** 2, c=[cell_colors[cell] for cell in order], linewidths=0, zorder=3)
            ax.set_title(str(group).lower())
    if save:
        save_figure(fig, name, figure_dir=_FIGURE_DIR / save)
    plt.show()
    return set(order)


def _circle(n):
    """The x and the y of `n` places evenly around the unit circle, clockwise from the top."""
    angles = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return np.cos(angles), np.sin(angles)


def save_share_key(font_size, shares=(0.2, 0.6, 1)):
    """The line widths of `plot_trend_networks` per % of units, saved as keys/network_shares."""
    _save_key([Line2D([], [], color=INK, lw=SHARE_LINE * share, label=f"{share:.0%}") for share in shares], font_size,
              "network_shares", ncol=len(shares))


def _rule_map(ax, cells, score, rule, dot):
    """The FOV in BACKDROP, and the two cell types of `rule` RULE_SIZE times the dot in their PAIR_COLORS, from
    unpaired at a `score` of 0 to paired at 1, the paired on top."""
    _fov_map(ax, cells, {}, dot, None, None, colored=())
    scored = cells.assign(score=score).dropna(subset="score").sort_values("score")
    of_center = scored["cell type"].astype(str).eq(rule[0]).to_numpy()[:, None]
    paired, pale = (np.where(of_center, to_rgb(center), to_rgb(neighbor)) for center, neighbor in zip(*PAIR_COLORS.values()))
    ax.scatter(scored["x_um"], scored["y_um"], s=RULE_SIZE * dot * (400 / cells["x_um"].max()) ** 2,
               linewidths=0, c=pale + (paired - pale) * scored[["score"]].to_numpy())


def save_pair_key(font_size):
    """The PAIR_COLORS of the rule examples in one line, saved as keys/rule_pair."""
    dot = lambda color: Line2D([], [], marker="o", ls="", mec="none", mfc=color, ms=0.8 * font_size)
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(figsize=(1, 1))
        key = ax.legend([tuple(map(dot, pair)) for pair in PAIR_COLORS.values()] + [Line2D([], [], ls="")],
                        [f"{role} type" for role in PAIR_COLORS] + ["pale, unpaired"], loc="center", frameon=False,
                        ncol=3, handler_map={tuple: HandlerTuple(ndivide=None)}, handletextpad=0.4, columnspacing=1)
        key.get_texts()[-1].set_color(ZERO)
        ax.axis("off")
        save_figure(fig, "rule_pair", figure_dir=_KEY_DIR)
    plt.show()


def _found_mark(ax, found):
    """A ✓ in a HAS_RULE ring when `found`, else a ✗ in a NO_RULE ring, over the right end of `ax`."""
    size, color = plt.rcParams["font.size"], HAS_RULE if found else NO_RULE
    at = dict(xy=(1, 1), xycoords="axes fraction", xytext=(-0.75 * size, 0.95 * size), textcoords="offset points",
              ha="center", va="center_baseline", color=color, annotation_clip=False)
    ring = ax.annotate("✓" if found else "✕", fontsize=0.8 * size, fontweight="bold", **at,
                       bbox=dict(boxstyle="circle,pad=0.2", fc="none", ec=color, lw=0.1 * size))
    ring.set_in_layout(False)


def _rule_title(ax, rule, kind, size):
    """The name of `rule` on `ax`: its centre and neighbour in their PAIR_COLORS, the arrow in its kind's colour."""
    ax.axis("off")
    (center, _), (neighbor, _) = PAIR_COLORS.values()
    at = dict(xy=(0, 0.5), xycoords="axes fraction", va="center")
    for text, color in ((cell_name(rule[0]), center), (ARROWS[kind], KIND_COLORS[kind]), (cell_name(rule[1]), neighbor)):
        piece = ax.annotate(text, **at, color=color, fontsize=size, fontweight="bold")
        piece.set_in_layout(False)
        at = dict(xy=(1, 0.5), xycoords=piece, va="center")


def _lift_bars(ax, sides, color):
    """A bar per example of `sides`, from a lift of 1 (chance) to the rule's lift there, on a log axis: in `color`
    when it has the rule, else grey. A lift under 1/16 is drawn at 1/16."""
    lifts = np.array([lift for *_, lift in sides], dtype=float)
    ends, rows = np.log2(np.clip(lifts, 1 / 16, None)), range(len(sides))
    ax.barh(rows, ends, 0.7, color=[color if found else NO_RULE_FILL for *_, found, _ in sides], lw=0)
    ax.axvline(0, color=ZERO, lw=1)
    low, high = min(0, np.floor(ends.min())), max(0, np.ceil(ends.max()))
    for row, lift, end in zip(rows, lifts, ends):
        ax.annotate(f"{lift:.2f}", (end, row), xytext=(-4 if end < 0 else 4, 0), textcoords="offset points",
                    ha="right" if end < 0 else "left", va="center")
    room = 0.15 * (high - low)
    ticks = np.arange(low, high + 1)
    ax.set(xlim=(low - room * (low < 0), high + room * (high > 0)), ylim=(len(sides) - 0.5, -0.5), xlabel="lift")
    ax.set_xticks(ticks, [f"{2 ** tick:g}" for tick in ticks])
    ax.set_yticks(rows, [label.split(", ")[-1] for _, _, label, *_ in sides])
    for name in ax.get_yticklabels():
        name.set_in_layout(False)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "top", "right"]].set_visible(False)


def plot_rule_examples(cells, examples, width, font_size, dot=10, notes=None, save=None):
    """One panel per rule, `width` long, under its `_rule_title`: its example FOVs side by side,
    each a `_rule_map` under its label, with a ✓ when it has the rule and a ✗ when it does not (`_found_mark`),
    and below them the rule's lift in each (`_lift_bars`).

    examples : {name: ((centre, neighbour), kind, [(FOV, score, label, has the rule, lift), ...])}, the score as
               `rule_examples_helper.rule_scores` gives it.
    dot      : as in `plot_fov_maps`.
    notes    : {name: text} printed above each panel; nothing when None.
    save     : a folder in summary_downloads, emptied of its PDFs, then given each panel named after its
               rule and each of its maps on its own (<name>_1 …).
    """
    folder = _fresh_folder(save) if save else None
    for name, (rule, kind, sides) in examples.items():
        if notes:
            print(notes[name])
        with plt.rc_context(_fonts(font_size) | {"axes.titlesize": font_size, "axes.titleweight": "normal"}):
            side, em = width / len(sides), font_size / 72
            rows = [1.7 * em, side + 1.5 * em, (1.5 * len(sides) + 2.6) * em]
            fig = plt.figure(layout="constrained", figsize=(width, sum(rows)))
            grid = fig.add_gridspec(3, len(sides), height_ratios=rows)
            _rule_title(fig.add_subplot(grid[0, :]), rule, kind, font_size * PANEL_TITLE_FONT / PRINT_FONT)
            axes = [fig.add_subplot(grid[1, column]) for column in range(len(sides))]
            named = grid[2, :].subgridspec(1, 2, width_ratios=[7 * em, width - 7 * em])   # the names, then the bars
            _lift_bars(fig.add_subplot(named[1]), sides, KIND_COLORS[kind])
            for ax, (fov, score, label, found, _) in zip(axes, sides):
                shown = cells[cells["fov"].eq(fov)]
                _rule_map(ax, shown, score, rule, dot * (side / PANEL_INCHES) ** 2)
                ax.set_title(label, loc="left")
                _found_mark(ax, found)
        if save:
            _save_parts(fig, axes, folder, name, name)
        plt.show()


def plot_rule_trend(title, blocks, font_size, cell=1.8, trend=3.5, names=4.5, column_titles=False, titled=True,
                    keyed=True, save=None):
    """One figure: blocks of rules across groups, one under the other, drawn by `_trend_block`, the group
    names above the first only and the title at the left, over the rule names, just above the group names.

    blocks : dicts with 'found' and 'tested' (rule x group counts), 'kind', 'unit', 'units' (total per
             group), and optionally 'fdr' (per rule) for stars and arrows, 'classes' (per rule) for squares
              and 'lines' for two lines in place of one, as `_trend_block` takes them.
              'coverage_found', 'coverage_units' and 'coverage_label' add biopsy or patient counts.
    cell, trend : a row's height and a line plot's width, in inches.
    names  : the width kept for the rule names, in inches; with the same sizes, every figure has the same
             width and its columns in the same place. Prints the width needed when a name does not fit.
    column_titles : a title over each line plot of the first block, e.g. 'FOVs with the rule'.
    titled : the title drawn; without it, it only names the files.
    keyed  : the rule class key drawn under it, when a block has classes.
    save   : a folder in summary_downloads, given the whole figure, named after its title, and each of its
             blocks on its own (<name>_1, <name>_2 …), the first with the title.
    """
    longest = max(len(str(group)) for group in blocks[0]["found"].columns) + 8 * ("units" in blocks[0])
    header = (3.3 + 0.4 * longest) * font_size / 72
    headers = [header] + [font_size / 72] * (len(blocks) - 1)
    heights = [len(block["found"]) * cell + h for block, h in zip(blocks, headers)]
    edge = (EDGE - names) / trend
    columns = 3 if "coverage_found" in blocks[0] else 2
    with plt.rc_context(_fonts(font_size)):
        fig = plt.figure(figsize=(names + _trend_width(trend, TESTED_GAP, columns), sum(heights)))
        subs = fig.subfigures(len(heights), 1, height_ratios=heights, squeeze=False)[:, 0]
        named = [_trend_block(sub, block["found"], block["tested"], block.get("fdr"), block["kind"], cell,
                              trend, h, names, names=n == 0, units=block.get("units"),
                              unit=block.get("unit") if column_titles else None, lines=block.get("lines"),
                              gap=TESTED_GAP, colors=KIND_COLORS, line_width=3, marker_size=8, arrow_size=14,
                              coverage=block.get("coverage_found"), coverage_units=block.get("coverage_units"),
                              coverage_label=block.get("coverage_label"), coverage_label_size=0.7 * font_size)
                 for n, (sub, block, h) in enumerate(zip(subs, blocks, headers))]
        if _names_left(named[0], named) < edge:
            print(f"{title}: a rule name is wider than names={names}; use "
                  f"{names + (edge - _names_left(named[0], named)) * trend:.1f}")
        for ax, block in zip(named, blocks):
            if "classes" in block:
                _class_squares(ax, np.arange(len(block["found"])) + 0.5,
                               block["classes"].reindex(block["found"].index), aligned=named)
        labels = max(ax.get_tightbbox().y1 for ax in subs[0].axes) / fig.bbox.height
        heading = named[0].annotate(title, (edge, labels), xycoords=("axes fraction", "figure fraction"),
                                    xytext=(0, 0.5 * font_size), textcoords="offset points", ha="left",
                                    va="bottom", fontsize=plt.rcParams["axes.titlesize"], fontweight="bold",
                                    visible=titled)
        keys = [_class_key(fig)] if keyed and any("classes" in block for block in blocks) else []
        fig.draw_without_rendering()
        top = heading.get_window_extent().y1 if titled else labels * fig.bbox.height + 0.3 * font_size * fig.dpi / 72
        boxes = [Bbox.union([sub.bbox, *[ax.get_tightbbox() for ax in sub.axes]]) for sub in subs]
        right = max(fig.bbox.x1, *[box.x1 for box in boxes])
        bottom = min(0, *[box.y0 for box in boxes])
        whole = Bbox.union([Bbox([[0, bottom], [right, top]]), *[key.get_window_extent() for key in keys]])
    if save:
        name = title.replace(" | ", "_").replace(" ", "_")
        first = Bbox([[0, boxes[0].y0], [right, top]])
        _save_boxes(fig, {name: whole, f"{name}_1": first}
                    | {f"{name}_{n}": box for n, box in enumerate(boxes[1:], 2)}, _FIGURE_DIR / save)
    plt.show()


def plot_rule_shares(title, blocks, width, font_size, most, names=2.2, column_titles=False, titled=True, save=None):
    """One figure: per rule of `blocks` and group, a bar of all its FOVs (with the rule in its kind's colour,
    testable without it, not testable) with how many have it / how many are testable, and beside it a dot per
    biopsy in the same colours, with the same two counts. Under them, the FOVs of each group.

    blocks : as `rule_trends_helper.panels_for` gives them; stars after the rules with an 'fdr'.
    width  : of the whole figure, in inches; `names` of it are kept for the group names.
    most   : the biopsies the dots leave room for; the same in every figure keeps their columns in line.
    column_titles : the names of the columns, over the first rule.
    titled : the title drawn; without it, it only names the file.
    save   : a folder in summary_downloads, given the figure, named after its title.
    """
    line, em = 1.25 * font_size / 72, font_size / 72
    share, percent, pitch = 4.8 * em, 3.4 * em, 0.55 * em
    top = 1.4 * titled + 1.8 * column_titles
    groups = blocks[0]["found"].columns
    height = top + sum(len(block["found"]) for block in blocks) * (len(groups) + 1.4) + 4
    dots = most * pitch + percent
    bars = width - names - share - dots
    with plt.rc_context(_fonts(font_size)):
        fig = plt.figure(figsize=(width, height * line))
        shares, units = (fig.add_axes([left / width, 0, wide / width, 1], ylim=(height, 0), yticks=[])
                         for left, wide in ((names, bars), (names + bars + share, dots)))
        left = -100 * names / bars
        if titled:
            shares.text(left, 0.7, title, va="center", fontweight="bold", fontsize=plt.rcParams["axes.titlesize"])
        if column_titles:
            shares.text(0, top - 0.7, "FOVs", va="center", fontweight="bold")
            shares.text(103, top - 0.9, "found /\ntestable", va="center", linespacing=1)
            units.text(-0.5, top - 0.7, f"{blocks[0]['coverage_label']}, found / testable", va="center", fontweight="bold")
        y = top + 0.5
        for block in blocks:
            color = KIND_COLORS[block["kind"]]
            for rule in block["found"].index:
                mark = f" {stars(block['fdr'][rule])}" if "fdr" in block else ""
                shares.text(left, y, rule_name(rule, block["kind"]) + mark, va="center")
                for group in groups:
                    y += 1
                    shares.text(-1.5 * em * 100 / bars / 3, y, str(group).lower(), ha="right", va="center")
                    found, tested, every = block["found"].at[rule, group], block["tested"].at[rule, group], block["units"][group]
                    for count, fill in ((tested, NO_RULE_FILL), (found, color)):
                        if count:
                            shares.barh(y, 100 * count / every, 0.8, color=fill, lw=0)
                    shares.barh(y, 100, 0.8, color="none", ec=NOT_TESTABLE_EDGE, lw=0.4 * font_size / PRINT_FONT, clip_on=False)
                    shares.text(103, y, f"{found:.0f}/{tested:.0f}", va="center", color=color)
                    found, tested, every = (int(count) for count in (
                        block["coverage_found"].at[rule, group], block["coverage_tested"].at[rule, group],
                        block["coverage_units"][group]))
                    fills = [color] * found + [NO_RULE_FILL] * (tested - found) + ["white"] * (every - tested)
                    units.scatter(range(every), [y] * every, s=(0.45 * font_size) ** 2, c=fills,
                                  linewidths=0.5 * font_size / PRINT_FONT,
                                  edgecolors=[NOT_TESTABLE_EDGE if fill == "white" else fill for fill in fills])
                    units.text(every + 0.2, y, f"{found}/{tested}", va="center", color=color)
                y += 1.4
        shares.text(left, y, "FOVs: " + ", ".join(f"{blocks[0]['units'][group]} {str(group).lower()}" for group in groups),
                    va="center", color=ZERO)
        shares.set(xlim=(0, 100), xticks=[0, 50, 100], xlabel="% of all FOVs in the group")
        shares.spines["bottom"].set_position(("data", y + 0.8))
        units.set(xlim=(-0.5, dots / pitch - 0.5), xticks=[])
        shares.spines[["left", "top", "right"]].set_visible(False)
        units.spines[:].set_visible(False)
    if save:
        save_figure(fig, title.replace(" | ", "_").replace(" ", "_"), figure_dir=_FIGURE_DIR / save)
    plt.show()


def save_shares_key(font_size, ncol=2):
    """The bar and dot colours of `plot_rule_shares`, saved as keys/rule_shares."""
    fills = [(f"rule found ({arrow} {kind})", KIND_COLORS[kind], KIND_COLORS[kind]) for kind, arrow in (("attracts", "→"), ("avoids", "⊣"))]
    fills += [("testable, no rule", NO_RULE_FILL, NO_RULE_FILL), ("not testable (too few cells)", "white", NOT_TESTABLE_EDGE)]
    line = 0.5 * font_size / PRINT_FONT
    handles = [(Patch(fc=fill, ec=edge, lw=line),
                Line2D([], [], ls="", marker="o", mfc=fill, mec=edge, ms=0.55 * font_size, mew=line)) for _, fill, edge in fills]
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(figsize=(1, 1))
        ax.legend(handles, [name for name, *_ in fills], loc="center", frameon=False, ncol=ncol, handlelength=3,
                  handler_map={tuple: HandlerTuple(ndivide=None)}, handletextpad=0.5, columnspacing=1.5)
        ax.axis("off")
        save_figure(fig, "rule_shares", figure_dir=_KEY_DIR)
    plt.show()


def plot_pca(coords, variance, stage, marked, pair, width, font_size, line=None, title=None, pair_color=INK, height=None,
             save=None):
    """FOVs on PC1 and PC2, coloured by their `stage`, a ring in its tag colour around each FOV
    of `marked` ({FOV: colour}), the two FOVs of `pair` outlined, in a box, in `pair_color`; none when empty; a
    dashed `line` between its two (PC1, PC2) ends; and `title` above; half of `width` wide, and as high when `height` is None.

    save : a folder in summary_downloads, emptied of its PDFs, then given the PCA.
    """
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(layout="constrained", figsize=(width / 2, height or width / 2))
        _pca(ax, coords, variance, stage, marked, pair, line, pair_color)
        ax.set_title(title)
    if save:
        save_figure(fig, "pca", figure_dir=_fresh_folder(save))
    plt.show()


def plot_pca_pair(pcas, stage, width, font_size, marked={}, pair=(), line=None, save=None):
    """PCAs of the same FOVs side by side, coloured by their `stage`, each titled by its name; the
    first with `marked`, `pair` and `line` as in `plot_pca`.

    pcas : {name: (coords, variance)}.
    save : a folder in summary_downloads, emptied of its PDFs, then given the PCAs together and
           each on its own (pca_1, pca_2 …).
    """
    with plt.rc_context(_fonts(font_size)):
        fig, axes, _ = _row(len(pcas), width)
        for i, (ax, (name, (coords, variance))) in enumerate(zip(axes, pcas.items())):
            _pca(ax, coords, variance, stage, *((marked, pair, line) if i == 0 else ()))
            ax.set_title(name)
    if save:
        _save_row(fig, axes, save, "pca")
    plt.show()


def patient_colors(coords, stage):
    """{patient: colour}: the patients of each `stage` in its PATIENT_COLORS, stage by stage."""
    _, order = _category_colors(coords[stage])
    return {patient: color for group in order for patient, color in
            zip(sorted(coords.loc[coords[stage].eq(group), "PatientID"].unique()), PATIENT_COLORS[group], strict=True)}


def many_colors(names):
    """{name: colour} for more `names` than can be told apart in a key: shuffled hues, so neighbours differ."""
    names = pd.unique(pd.Series(names).dropna())
    hues = np.random.default_rng(0).permutation(len(names)) / len(names)
    return {name: to_hex(hsv_to_rgb((hue, 0.45, (0.9, 0.7)[at % 2]))) for at, (name, hue) in enumerate(zip(names, hues))}


def plot_small_pcas(pcas, stage, width, font_size, dot=45, save=None):
    """The point clouds only: a row per PCA of `pcas` ({name: coords}) and a column per colouring, by `stage`, by patient
    (`patient_colors`) and by cell count (COUNT_COLORS), its scale beside it. The first PCA by `stage` is left to
    `plot_pca`; the key of the patients takes its place.

    save : a folder in summary_downloads, emptied of its PDFs, then given the grid.
    """
    first = next(iter(pcas.values()))
    patients, stages = patient_colors(first, stage), _category_colors(first[stage])[0]
    cmap, counts = LinearSegmentedColormap.from_list("counts", COUNT_COLORS), first["Cell count"]
    norm = plt.Normalize(counts.min(), counts.max())
    colorings = {"by condition": lambda at: at[stage].map(stages), "by patient": lambda at: at["PatientID"].map(patients),
                 "by cell count": lambda at: [to_hex(cmap(norm(count))) for count in at["Cell count"]]}
    with plt.rc_context(_fonts(font_size) | {"axes.titlesize": font_size, "axes.titleweight": "normal"}):
        scale = 3.2 * font_size / 72
        side = (width - scale) / len(colorings)
        fig = plt.figure(layout="constrained", figsize=(width, len(pcas) * side + 2 * font_size / 72))
        grid = fig.add_gridspec(len(pcas), len(colorings) + 1, width_ratios=[side] * len(colorings) + [scale])
        beside = fig.add_subplot(grid[:, -1])
        axes = [[fig.add_subplot(grid[row, column]) for column in range(len(colorings))] for row in range(len(pcas))]
        for row, (axes_row, (name, coords)) in enumerate(zip(axes, pcas.items())):
            for column, (ax, (title, color)) in enumerate(zip(axes_row, colorings.items())):
                ax.set(xticks=[], yticks=[], box_aspect=1)
                ax.spines[:].set(color=MAP_FRAME, linewidth=1)
                if row or column:
                    ax.scatter(coords["PC1"], coords["PC2"], s=dot, c=list(color(coords)), linewidths=0)
                if row == (column == 0):
                    ax.set_title(title)
            axes_row[0].set_ylabel(name, fontweight="bold")
        key = axes[0][0]
        key.spines[:].set_visible(False)
        key.legend(handles=[Line2D([], [], ls="", marker="o", mec="none", mfc=color, ms=0.6 * font_size, label=str(patient).replace("_", " "))
                            for patient, color in patients.items()], ncol=len(stages), frameon=False, loc="center",
                   handletextpad=0.1, columnspacing=0.8, labelspacing=0.2, borderpad=0)
        beside.axis("off")
        bar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=beside.inset_axes([0.15, 0.3, 0.2, 0.4]),
                           ticks=[counts.min(), counts.max()])
        bar.ax.set_yticklabels([f"{count / 1000:.0f}k" for count in (counts.min(), counts.max())])
        bar.ax.set_title("cells", pad=0.7 * font_size, loc="left")
        bar.outline.set_visible(False)
    if save:
        save_figure(fig, "small_pcas", figure_dir=_fresh_folder(save))
    plt.show()


def plot_explained(variances, width, font_size, save=None):
    """Per PCA, the running total of the % of variance its PCs explain, a dot per PC with PC1 and PC2
    named, side by side, each titled by its name.

    variances : {name: % explained per PC}.
    save      : a folder in summary_downloads, emptied of its PDFs, then given the PCAs together and
                each on its own (explained_1, explained_2 …).
    """
    with plt.rc_context(_fonts(font_size)):
        fig, axes, _ = _row(len(variances), width)
        for ax, (name, variance) in zip(axes, variances.items()):
            pcs, total = np.arange(1, len(variance) + 1), np.cumsum(variance)
            ax.vlines(pcs, 0, total, color=PALE_GREY, lw=1, ls=(0, (4, 2)), zorder=0)
            ax.plot(pcs, total, color=INK, lw=1.5, marker="o", markersize=6, clip_on=False)
            for pc in (1, 2):
                ax.annotate(f"PC{pc} {total[pc - 1]:.0f}%", (pc, total[pc - 1]), xytext=(12, -6),
                            textcoords="offset points", ha="left", va="top")
            ax.set(title=name, xlabel="PC", ylabel="cumulative % of variance explained", ylim=(0, 100),
                   xlim=(0, len(pcs) + 1), xticks=[1, *range(10, len(pcs) + 1, 10)])
            ax.grid(axis="y", color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    if save:
        _save_row(fig, axes, save, "explained")
    plt.show()


def _pca(ax, coords, variance, stage, marked={}, pair=(), line=None, pair_color=INK):
    colors, _ = _category_colors(coords[stage])
    at = coords.set_index("FOV")[["PC1", "PC2"]]
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.scatter(at["PC1"], at["PC2"], s=150, c=coords[stage].map(colors).tolist(), linewidths=0)
    ax.scatter(at.loc[list(marked), "PC1"], at.loc[list(marked), "PC2"], s=320, facecolors="none",
               edgecolors=list(marked.values()), linewidths=2.5)
    if len(pair):
        shown = coords.set_index("FOV").loc[pair]
        ax.scatter(shown["PC1"], shown["PC2"], s=150, c=shown[stage].map(colors).tolist(), edgecolors=pair_color,
                   linewidths=1.5, zorder=3)
    if line is not None:
        ax.plot(*np.transpose(line), color=INK, lw=1.5, ls=(0, (4, 2)), zorder=0)
    ax.set(xlabel=f"PC1 ({variance[0]:.0f}%)", ylabel=f"PC2 ({variance[1]:.0f}%)", xticks=[], yticks=[])
    ax.spines[["top", "right"]].set_visible(False)
    if len(pair):
        ax.figure.canvas.draw()   # settles the layout, for a box PAIR_PAD around the dots at any size
        ends, pad = ax.transData.transform(at.loc[pair]), PAIR_PAD * ax.figure.dpi / 72
        low, high = ax.transData.inverted().transform([ends.min(axis=0) - pad, ends.max(axis=0) + pad])
        ax.set(xlim=ax.get_xlim(), ylim=ax.get_ylim())
        ax.add_patch(Rectangle(low, *(high - low), fill=False, edgecolor=pair_color, lw=1.5, ls=(0, (3, 1.5)), zorder=4))


def save_stage_key(stages, font_size, name="stages", other=None):
    """The PCA colours of `stages`, saved as keys/<name>; with `other`, that name last, in the grey of the rest."""
    colors, order = _category_colors(stages)
    save_group_key({stage: colors[stage] for stage in order} | ({other: PALE_GREY} if other else {}), font_size, name)


def save_group_key(colors, font_size, name, markers={}):
    """A dot per group of `colors` ({group: colour}) with its name, saved as keys/<name>; a group of
    `markers` ({group: marker}) gets that marker instead of a dot."""
    _save_key([Line2D([], [], marker=markers.get(group, "o"), ls="", color=color, markersize=0.8 * font_size,
                      label=group)
               for group, color in colors.items()], font_size, name)


def plot_loadings(weights, rules, n, ends, width, font_size, classes=None, kinds=None, share=False, row=1,
                  sides=None, save=None):
    """Per component, side by side (one under the other with `share`), its `n` rules of lowest and `n` of highest weight in `weights` (over
    `rules`), lowest at the bottom with a hairline between the two, each with its lift in the FOVs at either
    end of the component (`draw_lift_ends`) and, with `share`, the % of FOVs it fired in (`draw_fired_share`).

    ends    : per component, rules x ('low', 'high', 'share') as `rs.lift_ends` gives.
    classes : the class per rule, a square beside its name as in `plot_weights`; none when None.
    kinds   : the kind per rule, its name with its arrow; → when None.
    row     : a rule's height, in inches.
    sides   : {component: what its (low, high) ends stand for}, under their names in the key; none when None.

    save : a folder in summary_downloads, emptied of its PDFs, then given the components together
           and each on its own (pc_1, pc_2 …).
    """
    rules = np.asarray(rules).astype(str)
    kinds = {} if kinds is None else kinds
    names = np.array([rule_name(rule, kinds.get(rule, "attracts")) for rule in rules])
    orders = [np.argsort(weight) for weight in weights]
    picks = [np.r_[order[:n], order[-n:]] if len(order) > 2 * n else order for order in orders]
    with plt.rc_context(_fonts(font_size)):
        shape = (len(weights), 1) if share else (1, len(weights))
        fig = plt.figure(layout="constrained", figsize=(width, (2 * n + 3) * row / 2 * shape[0]))
        parts = fig.subfigures(*shape, wspace=0.04, hspace=0.04, squeeze=False).ravel()
        grids = [part.subplots(1, 1 + share, sharey=True, width_ratios=[1, 0.35][:1 + share], squeeze=False)[0]
                 for part in parts]
        for number, (grid, end, shown) in enumerate(zip(grids, ends, picks), 1):
            low, high = ("left", "right") if number == 1 else ("down", "up")
            stands = (sides or {}).get(f"PC{number}", ("", ""))
            draw_lift_ends(grid[0], end.loc[rules[shown]],
                           *(f"PC{number} {at}\n{side}".strip() for at, side in zip((low, high), stands)))
            grid[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, borderaxespad=0.3,
                           handletextpad=0.1, columnspacing=1)
            grid[0].set_yticks(range(len(shown)), names[shown])
            if len(shown) == 2 * n:
                grid[0].axhline(n - 0.5, color=GRID, lw=1)
            if share:
                draw_fired_share(grid[1], end.loc[rules[shown], "share"])
                grid[1].set_title("FOVs with\nthe rule")
        axes = [grid[0] for grid in grids]
        _names_to_left(fig, axes, classed=classes is not None)
        for ax, shown in zip(axes, picks) if classes is not None else []:
            _class_squares(ax, range(len(shown)), classes.reindex(rules[shown]))
        if classes is not None:
            _class_key(fig)
    if save:
        _save_row(fig, parts, save, "pc")
    plt.show()


def _names_to_left(fig, axes, classed=False):
    """The y labels of each of `axes` moved left of its widest one and aligned on their left, in the room the
    layout kept for them (and, with `classed`, for `_class_squares` left of them); the layout then frozen."""
    for ax in axes:
        ax.tick_params(axis="y", pad=6 + (CLASS_MARK + CLASS_GAP) * plt.rcParams["font.size"] * classed)
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    for ax in axes:
        widest = max(label.get_window_extent().width for label in ax.get_yticklabels()) * 72 / fig.dpi
        ax.tick_params(axis="y", pad=widest + 6)
        plt.setp(ax.get_yticklabels(), ha="left")
    fig.draw_without_rendering()


def plot_both_groups(runs, references, best_color, width, font_size, save=None):
    """A row per predictor in its colour, best first: the best rule run in `best_color` and in bold, and the best
    run of each reference. Left, the % right of each group joined by a line: filled for the first, hollow for the
    other. Right, their average as a bar from 50% (guessing).

    runs       : the runs of one prediction and unit, as saved by run_predictions.py.
    references : {reference rule set: (its name, its colour)}.
    save       : a folder in summary_downloads, emptied of its PDFs, then given the plot, each panel on its own
                 (panel_1, panel_2) and the key of the two groups.
    """
    rules = runs[~runs["rule_set"].isin(references)]
    best = rules.loc[rules["balanced_accuracy"].idxmax()]
    tops = [(name, runs.loc[runs["rule_set"].eq(reference), "balanced_accuracy"].idxmax(), color)
            for reference, (name, color) in references.items()]
    rows = sorted([("Rules", best.name, best_color), *tops],
                  key=lambda row: runs.loc[row[1], "balanced_accuracy"], reverse=True)
    names, picked, colors = zip(*rows)
    shown, y = runs.loc[list(picked)], np.arange(len(rows))
    weights = ["bold" if name == "Rules" else "normal" for name in names]
    with plt.rc_context(_fonts(font_size)):
        fig, (sides, average) = plt.subplots(1, 2, sharey=True, layout="constrained",
                                             figsize=(width, 0.9 * len(rows) + 1.5))
        fig.get_layout_engine().set(wspace=0.08)
        sides.axvline(50, color=INK, lw=1.5, ls=(0, (4, 2)), zorder=0)
        sides.hlines(y, shown[["positive_right", "negative_right"]].min(axis=1),
                     shown[["positive_right", "negative_right"]].max(axis=1), colors=colors, lw=3, zorder=1)
        sides.scatter(shown["positive_right"], y, s=400, color=colors, zorder=2, clip_on=False)
        sides.scatter(shown["negative_right"], y, s=400, facecolors="white", edgecolors=colors, linewidths=3,
                      zorder=2, clip_on=False)
        sides.set(xlim=(-3, 103), xticks=[0, 50, 100], xlabel="Each group right (%)", yticks=y, yticklabels=names)
        sides.invert_yaxis()
        average.barh(y, shown["balanced_accuracy"] - 50, left=50, height=0.4, color=colors)
        for at, value, color, weight in zip(y, shown["balanced_accuracy"], colors, weights):
            average.annotate(f"{value:.0f}", (value, at), xytext=(8, 0), textcoords="offset points", va="center",
                             color=color, fontweight=weight)
        average.set(xlim=(50, 100), xticks=[50, 75, 100], xlabel="% right (average)")
        for label, weight in zip(sides.get_yticklabels(), weights):
            label.set_fontweight(weight)
        for ax in (sides, average):
            ax.grid(axis="x", color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
        _names_to_left(fig, [sides])
    if save:
        folder = _save_row(fig, [sides, average], save, "panel")
    plt.show()
    if save:
        _save_key([Line2D([], [], marker="o", ls="", markersize=0.8 * font_size, color=INK, label=best["positive"]),
                   Line2D([], [], marker="o", ls="", markersize=0.8 * font_size, mfc="white", mec=INK, mew=3,
                          label=best["negative"])], font_size, "groups", folder, ncol=2)


def plot_rule_weights(weights, kinds, sides, width, font_size, classes=None, more=(), row=0.5, save=None,
                      titles=(), keyed=True):
    """`plot_weights` for rules: each rule named with its kind's arrow and in its kind's colour; beside them
    the blocks of `more` ([(name → weight, colour)]), each in its one colour.

    kinds   : the kind per rule.
    classes : the class per rule, a square beside its name as in `plot_rule_trend`; none when None.
    """
    names = {rule: rule_name(rule, kinds[rule]) for rule in weights.index}
    colors = {names[rule]: KIND_COLORS[kind] for rule, kind in kinds.items()}
    for other, color in more:
        colors |= dict.fromkeys(other.index, color)
    plot_weights([weights.rename(names), *(other for other, _ in more)], colors, sides, width, font_size,
                 None if classes is None else classes.rename(names), row, save, titles=titles, keyed=keyed)


def plot_weights(blocks, colors, sides, width, font_size, classes=None, row=0.5, save=None, titles=(), keyed=True):
    """Per block of `blocks` (name → weight), side by side on one weight scale and aligned at the top: a bar
    per name, highest at the top, in its colour of `colors`; to the right pushes toward the second of `sides`
    (the two groups' names), to the left toward the first, named over the first block. `row` is a bar's
    height in inches.

    classes : the class per name, a square beside it as in `plot_rule_trend`; none when None.
    titles  : a heading per block; none by default.
    keyed   : draw the class key below, or save it separately with `save_class_key`.
    save    : a folder in summary_downloads, emptied of its PDFs, then given the bars, and with more than one
              block each on its own (weights_1, weights_2 …).
    """
    blocks = [block.sort_values(ascending=False) for block in blocks]
    rows = max(map(len, blocks))
    with plt.rc_context(_fonts(font_size)):
        fig, axes = plt.subplots(1, len(blocks), sharex=True, squeeze=False, layout="constrained",
                                 figsize=(width / 2 * len(blocks), row * rows + 1))
        axes = list(axes[0])
        for ax, block in zip(axes, blocks):
            ax.barh(range(len(block)), block, color=[colors[name] for name in block.index])
            ax.set_yticks(range(len(block)), block.index)
            ax.set(ylim=(rows - 0.4, -0.6), xlabel="Weight")
            ax.axvline(0, color=INK, lw=1)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(axis="y", length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
        for ax, title in zip(axes, titles):
            ax.set_title(title, loc="left", pad=1.8 * font_size)
        at_zero = blended_transform_factory(axes[0].transData, axes[0].transAxes)
        axes[0].text(0, 1, f"← {sides[0]}  ", transform=at_zero, ha="right", va="bottom")
        axes[0].text(0, 1, f"  {sides[1]} →", transform=at_zero, ha="left", va="bottom")
        _names_to_left(fig, axes, classed=classes is not None)
        for ax, block in zip(axes, blocks) if classes is not None else []:
            classed = block.index.isin(classes.index)
            if classed.any():
                _class_squares(ax, np.flatnonzero(classed), classes.reindex(block.index[classed]))
        if classes is not None and keyed:
            _class_key(fig)
    if save and len(blocks) > 1:
        _save_row(fig, axes, save, "weights")
    elif save:
        save_figure(fig, "weights", figure_dir=_fresh_folder(save))
    plt.show()


def plot_permutation(shuffled, real, p, label, run_color, best_color, width, font_size, save=None):
    """The best score of each search on shuffled labels as a histogram, and a line at the `real` best with
    it and `p` beside it; `label` names the score.

    save : a folder in summary_downloads, emptied of its PDFs, then given the plot.
    """
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(layout="constrained", figsize=(width / 2, width / 3))
        ax.hist(shuffled, bins=np.arange(0, 101, 2.5), color=run_color, edgecolor="white")
        ax.axvline(real, color=best_color, lw=3)
        ax.text(real, 1, f" {real:.0f}\n p = {p:.2f}", transform=ax.get_xaxis_transform(), va="top")
        ax.set(xlim=(30, 100), xlabel=label, ylabel="Searches")
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.spines[["top", "right"]].set_visible(False)
    if save:
        save_figure(fig, "permutation", figure_dir=_fresh_folder(save))
    plt.show()


def plot_methods_table(table, width, font_size, ours="CellRelate", save=None):
    """Draw the grouped comparison, keeping text, symbols and footnotes as printed in Markdown."""
    grid = table.set_index(["section", "method", "question"])["answer"].unstack(sort=False)
    columns = ["Method", *grid.columns]
    widths = {"Method": 12, "Arrangement": 7, "≥3 types": 4, "Beyond simpler patterns": 5,
              "Spatial null": 8, "Test output": 6.5, "Fixed types": 4, "What it adds": 11}
    edges = np.cumsum([0] + [widths.get(name, 6) for name in columns])
    centers = (edges[:-1] + edges[1:]) / 2
    rows = [[name if name == "What it adds" else name.replace(" ", "\n") for name in columns]]
    sections = set()
    previous = None
    for (section, method), answers in grid.iterrows():
        if section != previous:
            sections.add(len(rows))
            rows.append([section])
            previous = section
        cells = answers.to_dict()
        cells["Spatial null"] = textwrap.fill(cells["Spatial null"], 15)
        cells["Test output"] = cells["Test output"].replace(", ", ",\n")
        cells["What it adds"] = textwrap.fill(cells["What it adds"], 22)
        rows.append([method.replace(" (", "\n("), *cells.values()])

    heights = [1.12 * max(len(cell.splitlines()) for cell in row) + 0.75 for row in rows]
    height = sum(heights)
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(figsize=(width, height * font_size / 72))
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        ax.set(xlim=(0, edges[-1]), ylim=(height, 0))
        ax.axis("off")
        top = 0
        for i, (row, h) in enumerate(zip(rows, heights)):
            if i in sections:
                ax.axhspan(top, top + h, color=GRID, lw=0)
            elif row[0] == ours:
                ax.axhspan(top, top + h, color=WARM, alpha=0.08, lw=0)
            else:
                ax.axhline(top, color=GRID, lw=0.5)
            for j, cell in enumerate(row):
                left = j in (0, len(columns) - 1)
                bold = i == 0 or i in sections or (j == 0 and row[0] == ours)
                ax.text(edges[j] + 0.25 if left else centers[j], top + h / 2, cell,
                        ha="left" if left else "center", va="center", color=INK,
                        weight="bold" if bold else "normal")
            top += h
    if save:
        save_figure(fig, save, figure_dir=_FIGURE_DIR)
    plt.show()
