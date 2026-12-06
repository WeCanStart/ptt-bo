"""Draw the schematic that introduces tensor completion in the manuscript."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


INK = '#203343'
MUTED = '#516676'
GRID = '#a4b3bd'
OBSERVED = '#254458'
PREDICTED = '#d5e6f4'
SMOOTH = '#087d71'
OBSERVATIONS = {(0, 0), (0, 3), (1, 4), (2, 1), (2, 5), (3, 2), (4, 0), (4, 4)}


def spectral_grid(ax, x, y, *, predicted=False):
    dx, dy = 22, 18
    for row in range(5):
        for column in range(6):
            observed = (row, column) in OBSERVATIONS
            fill = PREDICTED if predicted and not observed else 'white'
            ax.add_patch(Rectangle((x + dx * column, y + dy * row), dx, dy,
                                   facecolor=fill, edgecolor=GRID, linewidth=0.55))
            if observed:
                ax.plot(x + dx * (column + 0.5), y + dy * (row + 0.5),
                        marker='o', color=OBSERVED, markersize=3.5, linestyle='none')
    ax.add_patch(Rectangle((x, y), 6 * dx, 5 * dy, fill=False, edgecolor=MUTED, linewidth=0.85))


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=10,
                                 linewidth=1.1, color=MUTED, shrinkA=0, shrinkB=0))


def core(ax, x, width, label, ordered):
    color = SMOOTH if ordered else MUTED
    fill = '#e6f3ef' if ordered else '#f1f4f6'
    ax.add_patch(Rectangle((x, 84), width, 43, facecolor=fill, edgecolor=color, linewidth=1.1))
    ax.text(x + width / 2, 105.5, label, ha='center', va='center', fontsize=9, color=INK)


def draw(output):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(7.1, 1.94))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 710), ylim=(0, 194), aspect='equal')
    ax.set_axis_off()

    for x, label in ((104, 'Доступные измерения'), (359, 'Тензорный поезд'), (618, 'Прогноз в пропусках')):
        ax.text(x, 179, label, ha='center', va='center', fontsize=10, fontweight='bold', color=INK)

    for offset in (17, 8):
        ax.add_patch(Rectangle((32 + offset, 53 + offset), 132, 90, facecolor='#f1f4f6',
                               edgecolor=GRID, linewidth=0.85))
    spectral_grid(ax, 32, 53)
    ax.text(98, 36, 'Длина волны', ha='center', va='center', fontsize=9, color=MUTED)
    ax.text(13, 98, 'Время', rotation=90, ha='center', va='center', fontsize=9, color=MUTED)
    ax.text(175, 151, 'Серии', ha='right', va='center', fontsize=8.5, color=MUTED)

    arrow(ax, (190, 105.5), (221, 105.5))
    ax.plot((227, 491), (105.5, 105.5), color=MUTED, linewidth=1.1, zorder=0)
    for x, width, label, ordered in (
            (232, 67, 'Серия', False), (316, 95, 'Длина волны', True), (428, 62, 'Время', True)):
        core(ax, x, width, label, ordered)
    ax.plot((316, 316, 490, 490), (76, 68, 68, 76), color=SMOOTH, linewidth=1.0)
    ax.text(403, 51, 'Штраф на разности\nсоседних срезов', ha='center', va='center',
            fontsize=8.5, color=SMOOTH, linespacing=1.05)

    arrow(ax, (502, 105.5), (540, 105.5))
    spectral_grid(ax, 552, 53, predicted=True)
    ax.text(618, 36, 'Средние прогнозы', ha='center', va='center', fontsize=9, color=MUTED)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    draw(parser.parse_args().output)


if __name__ == '__main__':
    main()
