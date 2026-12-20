from plot_inputs import ANGLES, controlled_curves, intervention_points
from plot_results import BLUE, ORANGE, SLATE, STYLE, panel, plt, save


def angle_axis(ax):
    ax.set(xscale="log", yscale="log", xlim=(1.34, 132), xlabel="Row-space angle")
    ax.set_xticks(ANGLES, [f"{a}°" for a in ANGLES])
    ax.minorticks_off()
    ax.grid(axis="y")


def recovery(ax, curves):
    angle_axis(ax)
    ax.set(ylabel="Relative update error (%)", ylim=(0.21, 12))
    ax.set_yticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    errors = [100 * err for err in curves["relative_update_error"]]
    ax.plot(ANGLES, errors, color=BLUE, marker="o", lw=1.4, ms=4)
    for x, y, dx, dy in zip(ANGLES, errors, (2, 5, 5, -2, 1), (7, 7, 7, 10, 7)):
        ax.annotate(f"{y:.2f}", (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="center", fontsize=8, color=BLUE,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .3})


def stability(ax, curves):
    angle_axis(ax)
    ax.set(ylabel="Frobenius norm", ylim=(.003, 85))
    ax.set_yticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.axhline(8 ** .5, color=SLATE, linewidth=.95, ls=(0, (1.2, 1.8)), zorder=1)
    for side, label, color, marker, size in (("U", "Column", BLUE, "o", 4.6),
                                              ("V", "Row", ORANGE, "s", 2.8)):
        ax.plot(ANGLES, curves[f"projector_error_{side}"], color=color,
                marker=marker, lw=1.25, ms=size, label=label)
        ax.plot(ANGLES, curves[f"projector_bound_{side}"], color=color,
                marker=marker, lw=1.05, ms=size, ls="--", markerfacecolor="white")
    ax.legend(loc="upper right", frameon=False, handlelength=1.35, handletextpad=.45,
              fontsize=8, borderaxespad=.05, labelspacing=.3)


def intervention(ax, points):
    ax.set(xlim=(0, 10), ylim=(0, 10), xlabel="Original error (%)",
           ylabel="Resampled error (%)")
    ax.set_xticks(range(0, 11, 2))
    ax.set_yticks(range(0, 11, 2))
    ax.grid(axis="y")
    ax.plot([0, 10], [0, 10], color=SLATE, lw=.95, ls=(0, (3, 2.4)))
    for kind, label, color, marker in (("q", "Query", BLUE, "o"), ("v", "Value", ORANGE, "s")):
        series = [pair for name, pair in points.items() if name.endswith(f".{kind}.weight")]
        assert len(series) == 36
        ax.scatter(*zip(*series), s=14, color=color, marker=marker, alpha=.80,
                   edgecolors="white", linewidths=.4, label=label)
    ax.legend(loc="upper left", frameon=False, handlelength=1.1, handletextpad=.3,
              fontsize=8, borderaxespad=0, labelspacing=.3)


def main():
    curves = controlled_curves()
    points = intervention_points()
    fig = plt.figure(figsize=(522 / 72, 155 / 72))
    for left, title in ((2, "(a)  Update recovery"),
                        (180, "(b)  Projector stability"),
                        (366, "(c)  FLAN-T5-base at FP16")):
        fig.text(left / 522, 147 / 155, title, weight="bold", fontsize=8.7, va="center")
    recovery(panel(fig, 37, 30, 126, 106), curves)
    stability(panel(fig, 217, 30, 130, 106), curves)
    intervention(panel(fig, 402, 30, 106, 106), points)
    save(fig, "angles.pdf", "Recovery under changes to the row spaces of low-rank updates")


if __name__ == "__main__":
    with plt.rc_context(STYLE):
        main()
