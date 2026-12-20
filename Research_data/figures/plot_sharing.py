from statistics import mean, median
from matplotlib.patches import Patch
from plot_results import BLUE, ORANGE, STYLE, SLATE, plt, panel, save
from plot_inputs import frozen_results, accuracy_losses


def grouped(ax, names, groups, ticks, ymax, width, offset):
    ax.set(ylim=(-.042*ymax, ymax), xlim=(-.5, len(names)-.5))
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(ticks)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.grid(axis="y")
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, lw=.65, color=SLATE)
    for i, group in enumerate(groups):
        for sign, color, val in zip((-1, 1), (BLUE, ORANGE), group):
            x = i + sign*offset
            ax.bar(x, val, width, color=color, zorder=2)
            ax.annotate(f"{val:.2f}".replace("-", "−"), (x, max(val, 0)),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8, weight="bold", color=color)


def draw():
    (pairs, scores) = frozen_results()
    errors = [median(col) for col in zip(*pairs["bf16"])]
    disagreement = [[100-mean(scores[regime, endpoint])
                     for regime in ("frozen_independent_A", "frozen_shared_A")]
                    for endpoint in ("reconstruction", "adapter_transfer")]
    fig = plt.figure(figsize=(522/72, 153/72))
    for x, title in [(2, "(a)  Update error (%)"), (146, "(b)  Disagreement (%)"),
                     (326, "(c)  Transfer accuracy loss (pp)")]:
        fig.text(x/522, 145/153, title, weight="bold", fontsize=8.7, va="center")
    grouped(panel(fig, 18, 31, 104, 99), ["All tasks"], [errors], [0, 20, 40, 60], 67, .30, .195)
    grouped(panel(fig, 160, 31, 143, 99), ["Reconstruction", "Transfer"],
            disagreement, [0, 2, 4, 6], 6.8, .33, .20)
    grouped(panel(fig, 342, 31, 178, 99), ["CoLA", "MRPC", "QNLI"], accuracy_losses(),
            [0, 1, 2, 3], 3.83, .34, .216)
    keys = [Patch(facecolor=c, label=t) for c,t in [(BLUE, "Independent frozen factors"),
                                                      (ORANGE, "Shared frozen factor")]]
    fig.legend(handles=keys, loc="lower center", ncol=2, frameon=False, handlelength=1.3,
               fontsize=8.2, borderaxespad=0, bbox_to_anchor=(.5,-.010))
    save(fig, "sharing.pdf", "Effects of sharing a frozen input projection over five seeds")


if __name__ == "__main__":
    with plt.rc_context(STYLE):
        draw()
