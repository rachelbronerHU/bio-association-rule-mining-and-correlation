"""Drawing for the final figures. Shared pieces come from `vis_helper.py`."""
import textwrap
from itertools import combinations
from pathlib import Path

import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox, blended_transform_factory, offset_copy

from vis_helper import (_category_colors, _cell_handles, save_figure, cell_name, rule_name, draw_lift_ends,
                        draw_fired_share, INK, GRID, ZERO, UP_ARROW, DOWN_ARROW, WARM, COOL, CLASS_COLORS, FOV_TAGS,
                        HAS_RULE, NO_RULE)

_FIGURE_DIR = Path(__file__).resolve().parent / "summary_downloads"
_KEY_DIR = _FIGURE_DIR / "keys"
PANEL_INCHES = 2.5
FONT_SIZE = 20     # pt while drawing; place every PDF at PRINT_FONT / FONT_SIZE
PRINT_FONT = 7     # pt, body text in the assembled figure
TITLE_FONT = 8     # pt, plot titles, in bold
PANEL_FONT = 11    # pt, uppercase panel letters in the assembled figure
PANEL_TITLE_FONT = 9  # pt, assembly headings above the plot titles
FONT_FAMILY = "Arial"
KIND_COLORS = {"attracts": WARM, "avoids": COOL}
plt.rcParams["pdf.fonttype"] = 42   # saving happens outside the rc_context

EDGE_LAYER = {"avoids": 1, "attracts": 2}
EDGE_HEADS = {"attracts": "-|>,head_length=0.6,head_width=0.4", "avoids": "-[,widthB=0.6,lengthB=0"}
FADED = 0.2
WEAKEST = 0.5      # the |log2 lift| a network line is never drawn thinner than
LONE = 0.3         # the dot area of a cell type with no rule, as a share of the others'
BACKDROP, BACKDROP_SIZE = "#f0efeb", 0.5
PALE, PALE_GREY = 0.3, "#c9c8c2"
MAP_FRAME = "#a3a29c"
TESTED_GAP = 0.8
EDGE = 0.35
RULE_SIZE = 2.5
RESPONSE_TAGS = ["#7B5EA7", "#E0A21B"]   # responder, non-responder: apart from the stage tags
TIME_TAGS = ["#8FD3DA", "#1B9AAA"]       # <30, >100 days after transplantation
KEY_ROW = 0.3
MARK_ROW = 0.3
STRIPE = 0.25
CHECK = mpath.Path([(-0.45, 0.02), (-0.12, -0.36), (0.5, 0.45)], [mpath.Path.MOVETO, mpath.Path.LINETO, mpath.Path.LINETO])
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
    _save_boxes(fig, {f"{piece}_{n}": part.get_tightbbox() for n, part in enumerate(parts, 1)}, folder)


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


def key_cells(cells, fovs, rules, n):
    """The `n` most common cell types of each FOV in `fovs`, together, and any other type a rule
    of those FOVs names ('center', 'neighbor'); most common first."""
    shown = cells.loc[cells["fov"].isin(fovs) & cells["cell type"].notna(), ["fov", "cell type"]].astype(str)
    top = shown.groupby("fov")["cell type"].value_counts().groupby(level=0).head(n)
    named = rules.loc[rules["FOV"].isin(fovs), ["center", "neighbor"]].stack()
    keep = set(top.index.get_level_values("cell type")) | set(named)
    return [cell for cell in shown["cell type"].value_counts().index if cell in keep]


def _fov_map(ax, cells, colors, dot, scale_um, scale_font, colored=None):
    """Cells by type, with a `scale_um` bar when given; with `colored`, only those types in colour,
    RULE_SIZE times the dot, the rest in BACKDROP underneath, BACKDROP_SIZE times the dot."""
    size, height = cells["x_um"].max(), cells["y_um"].max()
    types = cells["cell type"].astype(str)
    color, scale = types.map(colors), 1
    if colored is not None:
        kept = types.isin(colored)
        order = kept.argsort(kind="stable")
        cells, color = cells.iloc[order], color.where(kept, BACKDROP).iloc[order]
        scale = np.where(kept, RULE_SIZE, BACKDROP_SIZE)[order]
    ax.scatter(cells["x_um"], cells["y_um"], s=dot * (400 / size) ** 2 * scale, linewidths=0, c=color.tolist())
    if scale_um:
        ax.plot([size - scale_um, size], [height, height], color=INK, lw=4, solid_capstyle="butt")
    if scale_um and scale_font != 0:
        ax.annotate(f"{scale_um} µm", (size, height), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", color=INK, fontsize=scale_font)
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


def stage_tags(stages, n):
    """`n` tag colours moving from the first of `stages`' PCA colour to the last's."""
    colors, order = _category_colors(stages)
    blend = LinearSegmentedColormap.from_list("stages", [colors[order[0]], colors[order[-1]]])
    return [to_hex(color) for color in blend(np.linspace(0, 1, n))]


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
        axes.pop(gap_after).axis("off")
    return fig, axes, width / sum(ratios) / PANEL_INCHES


def plot_rules_per_fov(counts, marked, colors, width, height, font_size, spans=(), stripes=None, save=None):
    """Stacked bar of rules per FOV, one colour per column of `counts`, and under each marked FOV
    a dot in its tag colour; no dots when `marked` is empty.

    spans   : (FOVs, colour) pairs; under the bars of each, a line in its colour.
    stripes : {name: group per FOV}; under the bars, a named stripe per entry, each FOV in its group's
              PCA colour, grey when it has none.
    save  : the figure's name; the bars and the y axis are also cut out on their own beside it,
            as <save>_bars and <save>_y_axis, at the same height.
    """
    with plt.rc_context(_fonts(font_size)):
        stripes = stripes or {}
        fig, axes = plt.subplots(1 + len(stripes), 1, layout="constrained", sharex=True, squeeze=False,
                                 figsize=(width, height + STRIPE * len(stripes)),
                                 height_ratios=[height] + [STRIPE] * len(stripes))
        ax, *strips = axes[:, 0]
        for strip, (name, groups) in zip(strips, stripes.items()):
            shades, _ = _category_colors(groups)
            strip.bar(range(len(counts)), 1, width=1, linewidth=0,
                      color=groups.reindex(counts.index).map(shades).fillna(PALE_GREY).tolist())
            strip.set_yticks([0.5], [name])
            strip.tick_params(length=0)
            strip.spines[:].set_visible(False)
        counts.plot.bar(stacked=True, width=1, linewidth=0, color=colors, legend=False, ax=ax)
        if len(marked):
            ax.scatter([counts.index.get_loc(fov) for fov in marked], [0] * len(marked), s=150,
                       c=fov_tags(len(marked)), clip_on=False, zorder=3, transform=ax.get_xaxis_transform())
        for fovs, color in spans:
            spots = [counts.index.get_loc(fov) for fov in fovs]
            ax.plot([min(spots) - 0.5, max(spots) + 0.5], [-0.02, -0.02], color=color, lw=8,
                    solid_capstyle="butt", clip_on=False, transform=ax.get_xaxis_transform())
        ax.set(xticks=[], xlabel="" if stripes else "FOVs", ylabel="Rules", xlim=(-0.5, len(counts) - 0.5))
        (strips or [ax])[-1].set(xticks=[], xlabel="FOVs")
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.spines[["top", "right"]].set_visible(False)
    if save:
        save_figure(fig, save, figure_dir=_FIGURE_DIR)
        whole, left = Bbox.union([part.get_tightbbox() for part in [ax, *strips]]), ax.get_window_extent().x0
        _save_boxes(fig, {f"{save}_bars": Bbox([[left, whole.y0], [whole.x1, whole.y1]]),
                          f"{save}_y_axis": Bbox([[whole.x0, whole.y0], [left, whole.y1]])}, _FIGURE_DIR)
    plt.show()


def save_significance_key(colors, labels, font_size, ncol=1):
    """The bar colours of `plot_rules_per_fov` with their `labels`, saved as keys/significance."""
    _save_key([Patch(color=c, label=l) for c, l in zip(colors, labels)], font_size, "significance", ncol=ncol)


def plot_fov_maps(cells, fovs, cell_colors, key, width, font_size, dot=10, scale_um=100, scale_bars=0,
                  scale_font=None, gap_after=None, tags=None, stages=None, titles=None, key_columns=1, save=None):
    """A row of FOV maps, cells coloured by type, the first `scale_bars` with a `scale_um` bar.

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
        for n, (fov, ax) in enumerate(zip(fovs, axes)):
            _fov_map(ax, cells[cells["fov"].eq(fov)], cell_colors, dot * scale ** 2,
                     scale_um if n < scale_bars else None, scale_font)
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
    """The cell type key, the types of `key` in its order in `ncol` columns, saved as <save>/cells.pdf in
    summary_downloads."""
    handles = _cell_handles(key, cell_colors)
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


def _circle_order(nodes, pairs):
    """`nodes` reordered, two at a time, while that leaves fewer crossing lines."""
    order = sorted(nodes)
    best = _crossings(order, pairs) if pairs else 0
    improved = best > 0
    while improved:
        improved = False
        for i, j in combinations(range(len(order)), 2):
            order[i], order[j] = order[j], order[i]
            count = _crossings(order, pairs)
            if count < best:
                best, improved = count, True
            else:
                order[i], order[j] = order[j], order[i]
    return order


def _network(ax, rules, colors, node, line, strongest, shown=None, types=()):
    """One FOV's rules on a circle of cell types: centre to neighbour, → attracts, ⊣ avoids, thicker for a
    stronger |log2 lift| (never thinner than WEAKEST). A rule of a type with itself is a small loop. The
    types of its rules sit evenly around the circle, and `types` without a rule in the gaps between them,
    LONE the size. With `shown` (centre, neighbour), the other rules are faded behind it."""
    named = set(rules["center"]) | set(rules["neighbor"])
    pairs = {tuple(sorted(pair)) for pair in zip(rules["center"], rules["neighbor"]) if pair[0] != pair[1]}
    order = _spread(_circle_order(named, list(pairs)), sorted(set(types) - named))
    angles = np.pi / 2 - 2 * np.pi * np.arange(len(order)) / max(len(order), 1)
    xy = dict(zip(order, np.c_[np.cos(angles), np.sin(angles)]))
    strength = np.log2(rules["Lift"].clip(lower=2.0 ** -strongest)).abs().clip(WEAKEST, strongest)
    for rule, lw in zip(rules.itertuples(), line * strength):
        color, layer = KIND_COLORS[rule.Kind], EDGE_LAYER[rule.Kind]
        alpha, layer = (FADED, 0) if shown and (rule.center, rule.neighbor) != shown else (1, layer)
        if rule.center == rule.neighbor:
            ax.add_patch(Circle(1.1 * xy[rule.center], 0.1, fill=False, color=color, lw=lw, alpha=alpha,
                                zorder=layer))
        else:
            ax.add_patch(FancyArrowPatch(xy[rule.center], xy[rule.neighbor], arrowstyle=EDGE_HEADS[rule.Kind],
                                         connectionstyle="arc3,rad=0.2", mutation_scale=5 * line,
                                         shrinkA=node ** 0.5, shrinkB=node ** 0.5, color=color, lw=lw,
                                         alpha=alpha, zorder=layer))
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
                       gap_after=None, tags=None, stages=None, save=None):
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
    save      : a folder in summary_downloads, emptied of its PDFs, then given the row and each
                network on its own (network_1 …).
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
    plt.show()


def _shade(color, score):
    """`color` per score: at 0 pale, PALE of it on PALE_GREY; at 1 the colour itself."""
    color, score = np.array(to_rgb(color)), np.asarray(score, float)[:, None]
    pale = PALE * color + (1 - PALE) * np.array(to_rgb(PALE_GREY))
    return pale + (color - pale) * score


def _rule_map(ax, cells, score, colors, dot, scale_um):
    """The FOV in BACKDROP, and the cells with a `score` RULE_SIZE times the dot in their type's colour,
    pale when not counted for the rule, the counted on top."""
    _fov_map(ax, cells, colors, dot, scale_um, None, colored=())
    scored = cells.assign(score=score).dropna(subset="score").sort_values("score")
    shades = [_shade(colors[cell_type], [value])[0]
              for cell_type, value in zip(scored["cell type"].astype(str), scored["score"])]
    ax.scatter(scored["x_um"], scored["y_um"], s=RULE_SIZE * dot * (400 / cells["x_um"].max()) ** 2,
               linewidths=0, c=shades)


def _rule_key(ax, rule, colors, under=False):
    """Per cell type of `rule`, centre on top, a line: its counted and not counted dot as in `_rule_map`, then
    its name; when `under`, the lines from the left edge, centred on the axes' height."""
    size = plt.rcParams["font.size"]
    if under:
        at = lambda x, line: offset_copy(ax.transAxes, ax.figure, x=x * size,
                                         y=(len(rule) / 2 - line - 0.5) * 1.4 * size, units="points")
        for line, cell_type in enumerate(rule):
            for x, color in zip([0.5, 1.7], _shade(colors[cell_type], [1, 0])):
                ax.scatter([0], [0.5], s=(0.8 * size) ** 2, linewidths=0, c=[color], transform=at(x, line))
            ax.text(0, 0.5, cell_name(cell_type), va="center", transform=at(2.7, line))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        return
    for row, cell_type in enumerate(rule):
        ax.scatter([0, 1], [row, row], s=(0.8 * size) ** 2, linewidths=0, c=_shade(colors[cell_type], [1, 0]))
        ax.text(1.7, row, cell_name(cell_type), va="center")
    ax.set(xlim=(-0.6, 6), ylim=(len(rule) + 0.5, -1.5))
    ax.axis("off")


def _pair_grid(n, sides, width, vertical):
    """A figure with a row of `n` square axes per side, `sides` rows (columns when `vertical`), a mark axes
    per side MARK_ROW of one wide left of its row (MARK_ROW high under its column when `vertical`), and one
    key axes across all sides, after them a square wide, or under the marks KEY_ROW of one high when
    `vertical`; `width` long plus the marks; the rows of axes, the marks, the key, and how much larger a panel
    is than PANEL_INCHES."""
    side = width / (n + 1)
    if vertical:
        fig = plt.figure(layout="constrained", figsize=(sides * side, (n + MARK_ROW + KEY_ROW) * side))
        grid = fig.add_gridspec(n + 2, sides, height_ratios=[1] * n + [MARK_ROW, KEY_ROW])
        key, marks = grid[n + 1, :], [grid[n, row] for row in range(sides)]
    else:
        fig = plt.figure(layout="constrained", figsize=(width + MARK_ROW * side, sides * side))
        grid = fig.add_gridspec(sides, n + 2, width_ratios=[MARK_ROW] + [1] * (n + 1))
        key, marks = grid[:, n + 1], [grid[row, 0] for row in range(sides)]
    rows = [[fig.add_subplot(grid[(at, row) if vertical else (row, at + 1)]) for at in range(n)]
            for row in range(sides)]
    return fig, rows, [fig.add_subplot(mark) for mark in marks], fig.add_subplot(key), side / PANEL_INCHES


def _found_mark(ax, found):
    """A ✓ in a HAS_RULE ring when `found`, else a ✗ in a NO_RULE ring, in the middle of `ax`."""
    size, color = plt.rcParams["font.size"], HAS_RULE if found else NO_RULE
    ax.plot(0, 0, "o", ms=1.7 * size, mfc="none", mec=color, mew=0.12 * size)
    ax.text(0, 0, "✓" if found else "✕", color=color, fontsize=size, fontweight="bold", ha="center",
            va="center_baseline")
    ax.set(xlim=(-1, 1), ylim=(-1, 1))
    ax.axis("off")


def plot_rule_examples(cells, examples, rules, cell_colors, key, width, font_size, network=True, dot=10,
                       node=150, line=1.5, strongest=3, scale_um=None, vertical=False, notes=None, save=None):
    """One panel per rule, titled by the rule in its kind's colour, a row per example FOV: the FOV's map,
    its map with only the rule's two cell types in colour, its rule map by `_rule_map`, with `network` its
    rule network with the rule in front; and one key of the rule map by `_rule_key` beside all rows
    (one line under them when `vertical`); a `scale_um` bar on every map when given;
    drawn as in `plot_fov_maps` and `plot_rule_networks`; left of each row (under each column when
    `vertical`), a ✓ where that FOV has the rule and a ✗ where it does not (`_found_mark`).

    examples : {name: ((centre, neighbour), kind, [(FOV, score, tag colour, has the rule), ...])}, the
               score as `rule_examples_helper.rule_scores` gives it, the tag in the corner of the FOV's maps.
    rules    : as in `plot_rule_networks`.
    key      : the cell types named in the cell type key, in its order.
    vertical : each example as a column, top to bottom, `width` long, instead of a row.
    notes    : {name: text} printed above each panel; nothing when None.
    save     : a folder in summary_downloads, emptied of its PDFs, then given each panel named after its
               rule, each of its squares on its own (<name>_1 …) and the cell type key.
    """
    folder = _fresh_folder(save) if save else None
    for name, (rule, kind, sides) in examples.items():
        if notes:
            print(notes[name])
        with plt.rc_context(_fonts(font_size)):
            fig, rows, marks, key_ax, scale = _pair_grid(3 + network, len(sides), width, vertical)
            for axes, mark, (fov, score, tag, found) in zip(rows, marks, sides):
                _found_mark(mark, found)
                shown = cells[cells["fov"].eq(fov)]
                _fov_map(axes[0], shown, cell_colors, dot * scale ** 2, scale_um, None)
                _fov_map(axes[1], shown, cell_colors, dot * scale ** 2, scale_um, None, colored=rule)
                _rule_map(axes[2], shown, score, cell_colors, dot * scale ** 2, scale_um)
                if network:
                    _network(axes[3], rules[rules["FOV"].eq(fov)], cell_colors, node * scale ** 2,
                             line * scale, strongest, shown=rule, types=_fov_types(cells, fov, cell_colors))
                for ax in axes[:3]:
                    _tag(ax, tag)
            _rule_key(key_ax, rule, cell_colors, under=vertical)
            rows[0][0].set_title(rule_name(rule, kind), loc="left", color=KIND_COLORS[kind])
        if save:
            _save_parts(fig, [ax for axes in rows for ax in axes] + [key_ax, *marks], folder, name, name)
        plt.show()
    if save:
        save_cell_key(key, cell_colors, font_size, save)


def stars(fdr):
    return "***" if fdr <= 0.001 else "**" if fdr <= 0.01 else "*" if fdr <= 0.05 else ""


def _count_rows(ax, counts, color, heights=None, rising=None, unit="", ends=False, top=None, below=False,
                point_colors=None):
    """One line per row across its columns, at `heights` (default `counts`), each point
    labelled with its count and `unit`, only the first and last with `ends`; with `rising` (one bool
    per row), an up or down arrow at the end. A row's highest point is its `top` (one per row) when
    given, else its own highest; labels go under the points with `below`; an empty row is skipped.
    With `point_colors` (one per column), each point and its label take its column's colour."""
    x = np.arange(counts.shape[1])
    gap = 0.6 * plt.rcParams["font.size"]
    heights = counts if heights is None else heights
    for row, (line, height) in enumerate(zip(counts.to_numpy(float), heights.to_numpy(float))):
        shown = ~np.isnan(height)
        if not shown.any():
            continue
        y = row + 0.88 - 0.38 * height / max(np.nanmax(height) if top is None else top[row], 1e-9)
        ax.plot(x[shown], y[shown], color=color, lw=3, marker="o" if point_colors is None else "", markersize=8)
        if point_colors is not None:
            ax.scatter(x[shown], y[shown], s=64, c=[point_colors[at] for at in x[shown]], zorder=3)
        for at in x[shown][[0, -1]] if ends else x[shown]:
            ax.annotate(f"{line[at]:.0f}{unit}", (at, y[at]), xytext=(0, -gap if below else gap),
                        textcoords="offset points", ha="center", va="top" if below else "bottom",
                        color=color if point_colors is None else point_colors[at])
        if rising is not None:
            up = rising.iloc[row]
            ax.plot(x[-1] + 0.5, y[-1], "^" if up else "v", markersize=14,
                    color=UP_ARROW if up else DOWN_ARROW)
    ax.set(xlim=(-0.4, len(x) - 0.4 + 0.5 * (rising is not None)), ylim=(len(counts), 0),
           xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def _trend_width(trend):
    """Width of a trend block in inches: two line plots, TESTED_GAP apart."""
    return 2 * trend + TESTED_GAP


def _trend_block(sub, found, tested, fdr, kind, cell, trend, header, left, names=True, units=None, unit=None,
                 lines=None):
    """The share of testable units with each rule per group as a line, with its first and last values; with
    `fdr`, an up or down arrow from the first group to the last and its stars; beside it, the share of all
    units per group (`units`, the counts when None) that are testable, as a line; with `names`, the slanted
    group names above the first line, and above the second each with its total from `units` when given;
    with `unit` (the unit's name), a title over each line, both as high. `cell` is a row's height, `trend` a line plot's width, `header` the
    space above the rules and `left` the space kept for the rule names, in inches. Returns the axes of the
    rule names.

    lines : {label: (first stage, last stage, rule x group shares)}; drawn in place of the one line and its
            arrow, in the kind's colour on one scale per rule, the first and last point in their stage's
            colour, the second line's labels under its points."""
    rows, groups = found.shape
    width = left + _trend_width(trend)
    box = lambda x: sub.add_axes([(left + x) / width, 0, trend / width, rows * cell / (rows * cell + header)])
    ax_found, ax_tested = box(0), box(trend + TESTED_GAP)
    share = 100 * found / tested
    if lines:
        lines = [(first, last, line.reindex(found.index)) for first, last, line in lines.values()]
        top = np.fmax.reduce([line.to_numpy(float) for *_, line in lines], axis=(0, 2))
        for n, (first, last, line) in enumerate(lines):
            colors, _ = _category_colors([first, last])
            points = [colors[first]] + [KIND_COLORS[kind]] * (groups - 2) + [colors[last]]
            _count_rows(ax_found, line, KIND_COLORS[kind], unit="%", ends=True, top=top, below=n == 1,
                        point_colors=points)
    else:
        rising = None if fdr is None else share.iloc[:, -1] >= share.iloc[:, 0]
        _count_rows(ax_found, share, KIND_COLORS[kind], rising=rising, unit="%", ends=True)
    ax_found.set_yticks(np.arange(rows) + 0.5, [rule_name(rule, kind) for rule in found.index])
    ax_found.tick_params(length=0)
    across = blended_transform_factory(ax_found.transAxes, ax_found.transData)
    for row, mark in enumerate([] if fdr is None else fdr.map(stars)):
        ax_found.annotate(mark, (1, row + 0.5), xycoords=across, xytext=(6, 0), textcoords="offset points",
                          va="center")
    testable = tested if units is None else 100 * tested / [units[column] for column in tested.columns]
    _count_rows(ax_tested, testable, ZERO, unit="" if units is None else "%", ends=units is not None)
    if names:
        labels = list(found.columns.astype(str))
        horizontal = groups <= 3 and max(map(len, labels)) <= 7
        separator = "\n" if horizontal else " "
        totals = labels if units is None else [f"{group}{separator}n = {units[column]}"
                                               for group, column in zip(labels, found.columns)]
        for ax, ticks in ((ax_found, labels), (ax_tested, totals)):
            ax.set_xticks(range(groups), ticks, rotation=0 if horizontal else 45,
                          ha="center" if horizontal else "left", rotation_mode="anchor")
            ax.tick_params(axis="x", length=0, top=True, labeltop=True, bottom=False, labelbottom=False,
                           pad=0.6 * plt.rcParams["font.size"])
    if unit and names:
        _level_titles([ax.set_title(text, loc="left")
                       for ax, text in ((ax_found, f"{unit}s with\nthe rule"), (ax_tested, f"Testable\n{unit}s"))])
    return ax_found


def _level_titles(titles):
    """Each of `titles` (left axes titles) moved up to the height of the highest."""
    titles[0].get_figure(root=True).draw_without_rendering()
    top = max(title.get_window_extent().y0 for title in titles)
    for title in titles:
        rise = (top - title.get_window_extent().y0) / title.axes.bbox.height
        title.axes.set_title(title.get_text(), loc="left", y=title.get_position()[1] + rise)


def plot_rule_trend(title, blocks, font_size, cell=1.8, trend=3.5, names=4.5, column_titles=False, titled=True,
                    keyed=True, save=None):
    """One figure: blocks of rules across groups, one under the other, drawn by `_trend_block`, the group
    names above the first only and the title at the left, over the rule names, just above the group names.

    blocks : dicts with 'found' and 'tested' (rule x group counts), 'kind', 'unit', 'units' (total per
             group), and optionally 'fdr' (per rule) for stars and arrows, 'classes' (per rule) for squares
             and 'lines' for two lines in place of one, as `_trend_block` takes them.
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
    with plt.rc_context(_fonts(font_size)):
        fig = plt.figure(figsize=(names + _trend_width(trend), sum(heights)))
        subs = fig.subfigures(len(heights), 1, height_ratios=heights, squeeze=False)[:, 0]
        named = [_trend_block(sub, block["found"], block["tested"], block.get("fdr"), block["kind"], cell,
                              trend, h, names, names=n == 0, units=block.get("units"),
                              unit=block.get("unit") if column_titles else None, lines=block.get("lines"))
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
        right = max(fig.bbox.x1, *[ax.get_tightbbox().x1 for sub in subs for ax in sub.axes])
        whole = Bbox.union([Bbox([[0, 0], [right, top]]), *[key.get_window_extent() for key in keys]])
    if save:
        name = title.replace(" | ", "_").replace(" ", "_")
        first = Bbox([[0, subs[0].bbox.y0], [right, top]])
        _save_boxes(fig, {name: whole, f"{name}_1": first}
                    | {f"{name}_{n}": sub.bbox for n, sub in enumerate(subs[1:], 2)}, _FIGURE_DIR / save)
    plt.show()


def plot_pca(coords, variance, stage, marked, pair, width, font_size, line=None, title=None, save=None):
    """FOVs on PC1 and PC2, coloured by their `stage`, a ring in its tag colour around each FOV
    of `marked` ({FOV: colour}), a box around the two FOVs of `pair`; none when empty; a
    dashed `line` between its two (PC1, PC2) ends; and `title` above.

    save : a folder in summary_downloads, emptied of its PDFs, then given the PCA.
    """
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(layout="constrained", figsize=(width / 2, width / 2))
        _pca(ax, coords, variance, stage, marked, pair, line)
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


def _pca(ax, coords, variance, stage, marked={}, pair=(), line=None):
    colors, _ = _category_colors(coords[stage])
    at = coords.set_index("FOV")[["PC1", "PC2"]]
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.scatter(at["PC1"], at["PC2"], s=150, c=coords[stage].map(colors).tolist(), linewidths=0)
    ax.scatter(at.loc[list(marked), "PC1"], at.loc[list(marked), "PC2"], s=320, facecolors="none",
               edgecolors=list(marked.values()), linewidths=2.5)
    if len(pair):
        low, high = at.loc[pair].min().to_numpy(), at.loc[pair].max().to_numpy()
        pad = 0.02 * np.ptp(at.to_numpy(), axis=0).max()
        ax.add_patch(Rectangle(low - pad, *(high - low + 2 * pad), fill=False, edgecolor=INK, lw=1.5,
                               ls=(0, (4, 2))))
    if line is not None:
        ax.plot(*np.transpose(line), color=INK, lw=1.5, ls=(0, (4, 2)), zorder=0)
    ax.set(xlabel=f"PC1 ({variance[0]:.0f}%)", ylabel=f"PC2 ({variance[1]:.0f}%)", xticks=[], yticks=[])
    ax.spines[["top", "right"]].set_visible(False)


def save_stage_key(stages, font_size, name="stages"):
    """A dot per stage of `stages` in its PCA colour, saved as keys/<name>."""
    colors, order = _category_colors(stages)
    save_group_key({stage: colors[stage] for stage in order}, font_size, name)


def save_group_key(colors, font_size, name, markers={}):
    """A dot per group of `colors` ({group: colour}) with its name, saved as keys/<name>; a group of
    `markers` ({group: marker}) gets that marker instead of a dot."""
    _save_key([Line2D([], [], marker=markers.get(group, "o"), ls="", color=color, markersize=0.8 * font_size,
                      label=group)
               for group, color in colors.items()], font_size, name)


def plot_loadings(weights, rules, n, ends, width, font_size, classes=None, kinds=None, share=False, row=1,
                  save=None):
    """Per component, side by side (one under the other with `share`), its `n` rules of lowest and `n` of highest weight in `weights` (over
    `rules`), lowest at the bottom with a hairline between the two, each with its lift in the FOVs at either
    end of the component (`draw_lift_ends`) and, with `share`, the % of FOVs it fired in (`draw_fired_share`).

    ends    : per component, rules x ('low', 'high', 'share') as `rs.lift_ends` gives.
    classes : the class per rule, a square beside its name as in `plot_weights`; none when None.
    kinds   : the kind per rule, its name with its arrow; → when None.
    row     : a rule's height, in inches.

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
            draw_lift_ends(grid[0], end.loc[rules[shown]], f"PC{number} {low}", f"PC{number} {high}")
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


def plot_methods_table(table, width, font_size, ours="Rules (ours)", wrap=12, save=None):
    """A grid of methods (rows) by questions (columns) from `methods_table_helper.load`: a tick for yes, a pale
    cross for no, '+FDR' beside a tick whose p-values get an FDR, and the note's number at its top right.
    The `ours` row sits on a light band, its ticks in WARM.

    wrap : the longest a column title's line gets, in characters.
    save : the figure's name, saved in summary_downloads.
    """
    methods, questions = table["method"].unique(), table["question"].unique()
    row = {method: n for n, method in enumerate(methods)}
    column = {question: n for n, question in enumerate(questions)}
    with plt.rc_context(_fonts(font_size)):
        fig, ax = plt.subplots(figsize=(width, 0.22 * font_size / PRINT_FONT * (len(methods) + 2)),
                               layout="constrained")
        ax.axhspan(row[ours] - 0.5, row[ours] + 0.5, color=BACKDROP, lw=0, zorder=0)
        line = 2 * plt.rcParams["axes.linewidth"]
        for _, answer in table.iterrows():
            x, y = column[answer["question"]], row[answer["method"]]
            color = WARM if answer["method"] == ours else INK
            if answer["yes"]:
                ax.plot(x, y, marker=CHECK, ms=0.9 * font_size, mfc="none", mec=color, mew=line)
            else:
                ax.plot(x, y, marker="x", ms=0.5 * font_size, mec=PALE_GREY, mew=line)
            if answer["fdr"]:
                ax.annotate("+FDR", (x, y), xytext=(0.75 * font_size, 0), textcoords="offset points",
                            va="center", color=color)
            if answer["note"]:
                ax.annotate(answer["note"], (x, y), xytext=(0.6 * font_size, 0.2 * font_size),
                            textcoords="offset points", color=INK)
        ax.set_xticks(range(len(questions)), [textwrap.fill(question, wrap) for question in questions])
        ax.set_yticks(range(len(methods)), methods)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, colors=INK)
        ax.set(xlim=(-0.5, len(questions) - 0.5), ylim=(len(methods) - 0.5, -0.5))
        ax.spines[:].set_visible(False)
    if save:
        save_figure(fig, save, figure_dir=_FIGURE_DIR)
    plt.show()
