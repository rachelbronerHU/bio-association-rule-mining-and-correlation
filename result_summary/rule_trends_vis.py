"""Shared rule-prevalence, testability and sample-coverage rows; caller supplies styling."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory

from vis_helper import (KIND_COLORS, PANEL_FONTS, ZERO, UP_ARROW, DOWN_ARROW,
                        STAR_COLORS, _category_colors, rule_name, save_figure, stars,
                        significance_marks, significance_legend)


def draw_count_rows(ax, counts, color, heights=None, rising=None, unit="", ends=False,
                    scale=100, below=False, point_colors=None,
                    line_width=1.3, marker_size=3.5, arrow_size=6, labels=None, label_size=None):
    """One labelled line per row, all on the same zero-to-scale range (100 for percentages)."""
    x = np.arange(counts.shape[1])
    gap = (0.3 if labels is not None else 0.6) * plt.rcParams["font.size"]
    heights = counts if heights is None else heights
    for row, (line, height) in enumerate(zip(counts.to_numpy(float), heights.to_numpy(float))):
        shown = ~np.isnan(height)
        if not shown.any():
            continue
        y = row + 0.88 - 0.38 * height / scale
        ax.plot(x[shown], y[shown], color=color, lw=line_width,
                marker="o" if point_colors is None else "", markersize=marker_size)
        if point_colors is not None:
            ax.scatter(x[shown], y[shown], s=marker_size ** 2,
                       c=[point_colors[at] for at in x[shown]], zorder=3)
        for at in x[shown][[0, -1]] if ends else x[shown]:
            label = f"{line[at]:.0f}{unit}" if labels is None else labels.iloc[row, at]
            ax.annotate(label, (at, y[at]), xytext=(0, -gap if below else gap),
                        textcoords="offset points", ha="center", va="top" if below else "bottom",
                        color=color if point_colors is None else point_colors[at], fontsize=label_size)
        if rising is not None:
            up = rising.iloc[row]
            ax.plot(x[-1] + 0.5, y[-1], "^" if up else "v", markersize=arrow_size,
                    color=UP_ARROW if up else DOWN_ARROW)
    ax.set(xlim=(-0.4, len(x) - 0.4 + 0.5 * (rising is not None)), ylim=(len(counts), 0),
           xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def trend_width(trend, gap=0.8, columns=2):
    """Width of aligned trend columns and their gaps, in inches."""
    return columns * trend + (columns - 1) * gap


def draw_trend_block(sub, found, tested, fdr, kind, cell, trend, header, left,
                     names=True, units=None, unit=None, lines=None, gap=0.8,
                     colors=KIND_COLORS, marks=None, horizontal=None, titles=None,
                     line_width=1.3, marker_size=3.5, arrow_size=6,
                     coverage=None, coverage_units=None, coverage_label=None, coverage_label_size=None):
    """Aligned rule rows: found/testable, testable/total, and optional biopsy or patient coverage.

    Axes inherit the caller's fonts. Geometry and line sizes are explicit parameters.
    `units` supplies total observations per group; without it the right side is counts.
    `marks` optionally supplies colored significance labels, indexed by rule.
    `coverage` counts biopsies or patients with a positive FOV; `coverage_units` supplies all group units.
    """
    rows, groups = found.shape
    columns = 3 if coverage is not None else 2
    width = left + trend_width(trend, gap, columns)
    box = lambda x: sub.add_axes([(left + x) / width, 0, trend / width, rows * cell / (rows * cell + header)])
    ax_found, ax_tested = box(0), box(trend + gap)
    style = dict(line_width=line_width, marker_size=marker_size, arrow_size=arrow_size)
    share = 100 * found / tested
    if lines:
        lines = [(first, last, line.reindex(found.index)) for first, last, line in lines.values()]
        for n, (first, last, line) in enumerate(lines):
            stage_colors, _ = _category_colors([first, last])
            points = [stage_colors[first]] + [colors[kind]] * (groups - 2) + [stage_colors[last]]
            draw_count_rows(ax_found, line, colors[kind], unit="%", ends=True,
                            below=n == 1, point_colors=points, **style)
    else:
        rising = None if fdr is None else share.iloc[:, -1] >= share.iloc[:, 0]
        draw_count_rows(ax_found, share, colors[kind], rising=rising, unit="%", ends=True, **style)
    ax_found.set_yticks(np.arange(rows) + 0.5, [rule_name(rule, kind) for rule in found.index])
    ax_found.tick_params(length=0)
    across = blended_transform_factory(ax_found.transAxes, ax_found.transData)
    if marks is None and fdr is not None:
        marks = pd.DataFrame({"label": fdr.map(stars), "color": plt.rcParams["text.color"]})
    if marks is not None:
        for row, mark in enumerate(marks.reindex(found.index).itertuples()):
            ax_found.annotate(mark.label, (1, row + 0.5), xycoords=across, xytext=(6, 0),
                              textcoords="offset points", va="center", color=mark.color)
    testable = tested if units is None else 100 * tested / [units[column] for column in tested.columns]
    draw_count_rows(ax_tested, testable, ZERO, unit="" if units is None else "%",
                    scale=max(testable.to_numpy().max(), 1) if units is None else 100,
                    ends=units is not None, **style)
    if coverage is not None:
        ax_coverage = box(2 * (trend + gap))
        coverage_share = 100 * coverage / coverage_units.reindex(coverage.columns)
        labels = coverage.copy().astype(object)
        for group in coverage.columns:
            total = int(coverage_units[group])
            labels[group] = [f"{int(count)}/{total}\n({share:.0f}%)"
                             for count, share in zip(coverage[group], coverage_share[group])]
        draw_count_rows(ax_coverage, coverage_share, ZERO, labels=labels,
                        label_size=coverage_label_size, **style)
    if names:
        labels = list(found.columns.astype(str))
        horizontal = (groups <= 3 and max(map(len, labels)) <= 7) if horizontal is None else horizontal
        separator = "\n" if horizontal else " "
        totals = labels if units is None else [f"{group}{separator}n = {units[column]}"
                                               for group, column in zip(labels, found.columns)]
        axes_ticks = [(ax_found, labels), (ax_tested, totals)]
        if coverage is not None:
            axes_ticks.append((ax_coverage, [f"{group}{separator}n = {coverage_units[column]}"
                                             for group, column in zip(labels, found.columns)]))
        for ax, ticks in axes_ticks:
            ax.set_xticks(range(groups), ticks, rotation=0 if horizontal else 45,
                          ha="center" if horizontal else "left", rotation_mode="anchor")
            ax.tick_params(axis="x", length=0, top=True, labeltop=True, bottom=False,
                           labelbottom=False, pad=0.6 * plt.rcParams["font.size"])
    if names and (unit or titles):
        titles = titles or (f"{unit}s with\nthe rule", f"Testable\n{unit}s")
        axes = [ax_found, ax_tested]
        if coverage is not None:
            axes.append(ax_coverage)
            if len(titles) == 2:
                titles = (*titles, f"{coverage_label} with\nthe rule")
        level_titles([ax.set_title(text, loc="left")
                      for ax, text in zip(axes, titles)])
    return ax_found


def level_titles(titles):
    """Align left axes titles to the highest one."""
    titles[0].get_figure(root=True).draw_without_rendering()
    top = max(title.get_window_extent().y0 for title in titles)
    for title in titles:
        rise = (top - title.get_window_extent().y0) / title.axes.bbox.height
        title.axes.set_title(title.get_text(), loc="left", y=title.get_position()[1] + rise)


def plot_rule_trends(title, blocks, subtitle=None, star_levels=None, star_colors=STAR_COLORS,
                     save=None, figure_dir=None):
    """Summary styling for the shared trend columns; one line per rule."""
    with plt.rc_context(PANEL_FONTS):
        longest = max(len(rule_name(rule, block["kind"])) for block in blocks for rule in block["found"].index)
        left = max(2.3, longest * plt.rcParams["ytick.labelsize"] * 0.5 / 72 + 0.35)
        cell, trend, header = 0.6, 2.6, 1.0
        heights = [len(block["found"]) * cell + header for block in blocks]
        head, key = 0.95, 0.55 if star_levels is not None else 0.1
        height = head + sum(heights) + key
        columns = 3 if "coverage_found" in blocks[0] else 2
        fig = plt.figure(figsize=(left + trend_width(trend, columns=columns), height))
        grid = fig.add_gridspec(len(blocks) + 2, 1, height_ratios=[head, *heights, key],
                                left=0, right=1, top=1, bottom=0, hspace=0)
        for n, (block, block_height) in enumerate(zip(blocks, heights)):
            sub = fig.add_subfigure(grid[n + 1])
            coverage_label = block.get("coverage_label", "")
            marks = (significance_marks(pd.DataFrame({"fdr": block["fdr"], "p_value": block["p_value"]}),
                                        star_levels, star_colors) if star_levels is not None else None)
            draw_trend_block(sub, block["found"], block["tested"], block.get("fdr"), block["kind"],
                              cell, trend, header, left, units=block["units"], unit=block["unit"],
                              marks=marks, horizontal=True,
                              coverage=block.get("coverage_found"), coverage_units=block.get("coverage_units"),
                              coverage_label=coverage_label,
                              titles=(f"{block['unit']}s with rule /\ntestable {block['unit']}s (%)",
                                      f"Testable {block['unit']}s /\nall {block['unit']}s (%)",
                                      f"{coverage_label} with rule /\nall group {coverage_label.lower()} (%)"))
            kind = "Attraction" if block["kind"] == "attracts" else "Avoidance"
            sub.text(0.02, 1 - 0.15 / block_height, kind, va="top", fontweight="bold")
        fig.suptitle(title, fontsize=12, y=1 - 0.1 / height)
        if subtitle:
            fig.text(0.02, 1 - 0.4 / height, subtitle, va="top")
        if star_levels is not None:
            significance_legend(fig, star_levels, star_colors)
        save_figure(fig, save, figure_dir=figure_dir or Path.cwd() / "summary_downloads")
        plt.show()
        return fig
