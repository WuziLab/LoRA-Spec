"""Information flow for three tasks, drawn in points for a two-column figure."""
from matplotlib.patches import Rectangle, FancyArrowPatch
from plot_results import BLUE, ORANGE, INK, SLATE, STYLE, panel, plt, save


def method():
    fig = plt.figure(figsize=(522/72, 104/72))
    ax = panel(fig, 0, 0, 522, 104)
    ax.set(xlim=(0, 522), ylim=(11, 115))
    ax.axis("off")

    def label(x, y, s, size=10, colour=INK, weight="normal"):
        ax.text(x, y, s, color=colour, fontsize=size, weight=weight, ha="center", va="center")

    def rect(x, y, w, h, colour, fill):
        ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, linewidth=.7,
                               edgecolor=colour, facecolor=fill, zorder=1))

    def arrow(a, b, colour=SLATE, bend=0, dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7,
                                     connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0,
                                     lw=.85, ls=(0, (3, 2)) if dashed else "-", color=colour))

    # Each pair of releases contributes to two tasks. Order both columns so
    # that the highlighted paths for task 1 never cross an unrelated edge.
    heights = [86, 56, 26]
    pairs = [(1, 2), (1, 3), (2, 3)]
    for x, title in [(65, r"Pair SVD ($2r$)"), (197, r"Task bases ($r$)"),
                     (319, "Joint fit"), (455, "Base estimate")]:
        label(x, 108, title, 8.6, weight="bold")
    for i, y in enumerate(heights, 1):
        rect(13, y, 21, 21, SLATE, "#F4F7F9")
        label(13, y, rf"$\widetilde W_{i}$", 10.8)
    for (i, j), y in zip(pairs, heights):
        for task in (i, j):
            ax.plot([24, 57], [heights[task-1], y], color="#93AAB5", lw=.8, zorder=0)
        label(69, y, rf"$\widetilde D_{{{i}{j}}}$", 11.0)
        arrow((83, y), (99, y))
        rect(115, y, 25, 19, BLUE, "#E9F3F7")
        label(115, y, rf"$Q_{{{i}{j}}}^S$", 10.6, BLUE)
        for task in (i, j):
            ax.plot([128, 163], [y, heights[task-1]], color=BLUE if task == 1 else "#93AAB5",
                    lw=1.1 if task == 1 else .75, zorder=0)

    for i, y in enumerate(heights, 1):
        incident = [f"{a}{b}" for a, b in pairs if i in (a, b)]
        label(187, y, rf"$[Q_{{{incident[0]}}}^S\;\; Q_{{{incident[1]}}}^S]$", 10.5, BLUE)
        arrow((213, y), (226, y))
        label(240, y, rf"$\widehat S_{i}$", 11, BLUE)
        arrow((254, y), (268, y))
        label(282, y, rf"$\widehat\Delta_{i}=$", 10.7)
        rect(306, y, 14, 22, BLUE, "#E9F3F7")
        label(306, y, rf"$\widehat U_{i}$", 9.5, BLUE)
        rect(324, y, 14, 14, ORANGE, "#FCF0E9")
        label(324, y, rf"$\Theta_{i}$", 9.5, ORANGE)
        rect(347, y, 24, 18, BLUE, "#E9F3F7")
        label(347, y-.6, rf"$\widehat V_{i}^\top$", 9.5, BLUE)
        ax.plot([363, 373], [y, y], lw=.8, color=SLATE)
    ax.plot([373, 373], [26, 86], color=SLATE, lw=.8)
    arrow((373, 86), (395, 86))
    label(457, 86, r"$\widehat W_0=\frac{1}{3}\sum_i(\widetilde W_i-\widehat\Delta_i)$", 11.6)
    arrow((434, 73), (434, 43), ORANGE)
    arrow((480, 43), (480, 73), ORANGE, dashed=True)
    label(457, 58, "ALS", 8.3, ORANGE, "bold")
    label(457, 28, r"$\widehat\Delta_i\approx\widetilde W_i-\widehat W_0$", 11.6)
    save(fig, "method.pdf", "Pairwise spectral recovery on three checkpoints")


if __name__ == "__main__":
    with plt.rc_context({**STYLE, "mathtext.fontset": "stix"}):
        method()
