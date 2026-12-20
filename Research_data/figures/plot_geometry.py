"""Schematic of translations of weight matrices and intersections of column spaces."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from plot_results import STYLE, BLUE, ORANGE, INK, SLATE, panel, save


def arrow(ax, a, b, color, width=1.0, dashed=False):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(
        arrowstyle="-|>", mutation_scale=8, lw=width, color=color,
        shrinkA=2.1, shrinkB=2.3, ls=(0, (3, 2)) if dashed else "-"))


def label(ax, p, s, color=INK, size=10):
    ax.text(*p, s, fontsize=size, ha="center", va="center", color=color)


def point(ax, p, c, filled=False):
    ax.plot(*p, 'o', mfc=c if filled else 'white', mec=c, mew=1.1,
            ms=4.1, zorder=5)


def checkpoints(ax, translated):
    base, alt = (26, 60), (79, 45)
    tasks = [(123, 108), (147, 68), (113, 26)]
    for j, (p, lab) in enumerate(zip(tasks, [(132, 112), (158, 69), (124, 25)]), 1):
        point(ax, p, INK, True)
        label(ax, lab, rf'$W_{j}$')
        arrow(ax, base, p, SLATE if translated else BLUE, .9, translated)
        if translated:
            arrow(ax, alt, p, ORANGE, 1.05)
    point(ax, base, BLUE)
    label(ax, (16, 60), r'$W_0$', BLUE)
    if translated:
        arrow(ax, base, alt, BLUE, 1.6)
        label(ax, (65, 55.2), r'$H$', BLUE)
        point(ax, alt, ORANGE)
        label(ax, (63, 28), r'$W_0+H$', ORANGE)
        label(ax, (84, 8), r'$\Delta_i \ \mapsto\ \Delta_i-H$', ORANGE, 11)
    else:
        arrow(ax, tasks[1], tasks[0], ORANGE, 1.25)
        label(ax, (149, 95), r'$D_{12}$', ORANGE)
        for i, p in enumerate([(67, 89), (89, 72), (62, 37)], 1):
            label(ax, p, rf'$\Delta_{i}$', BLUE)
        label(ax, (84, 8), r'$D_{12}=W_1-W_2=\Delta_1-\Delta_2$', INK, 10.5)


def intersection(ax):
    # Axonometric projection of two distinct planes sharing the same line.
    for dx, dy, c in [(49, 16, BLUE), (25, -31, ORANGE)]:
        vertices = [(85+s*dx, 68+t*21+s*dy) for s,t in [(-1,-1), (1,-1), (1,1), (-1,1)]]
        ax.add_patch(Polygon(vertices, facecolor=matplotlib.colors.to_rgba(c, .15),
                             edgecolor=c, lw=.85, joinstyle='round'))
    ax.plot([85, 85], [25, 112], '-', color=INK, lw=1.9, zorder=4)
    label(ax, (97, 108), r'$U_1$')
    label(ax, (34, 91), r'$\mathrm{col}(D_{13})$', ORANGE)
    label(ax, (147, 53), r'$\mathrm{col}(D_{12})$', BLUE)
    label(ax, (85, 8), r'$U_1=\mathrm{col}(D_{12})\cap\mathrm{col}(D_{13})$', INK, 10.5)


if __name__ == '__main__':
    with plt.rc_context({**STYLE, "mathtext.fontset": "stix"}):
        fig = plt.figure(figsize=(522/72, 124/72))
        for index, tag in enumerate(["(a)", "(b)", "(c)"]):
            ax = panel(fig, 3 + 174*index, 0, 168, 124)
            ax.set(xlim=(0,168), ylim=(0,124))
            ax.axis('off')
            ax.text(2, 116, tag, ha="left", va="center", weight="bold", fontsize=8.6)
            if index == 1:
                intersection(ax)
            else:
                checkpoints(ax, index == 2)
        save(fig, 'overview.pdf', 'Pairwise differences and the ambiguity of a shared shift')
