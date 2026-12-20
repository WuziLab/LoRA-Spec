"""Build the FLAN-T5-base figures from archived results (Python and Matplotlib)."""

from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


BLUE = "#17658A"
ORANGE = "#BE532B"
INK = "#1D2C36"
SLATE = "#506A7B"
GRID = "#DBE3E7"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#627783",
    "axes.linewidth": 0.65,
    "axes.axisbelow": True,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.pad": 3,
    "ytick.major.pad": 3,
    "grid.color": GRID,
    "grid.linewidth": 0.55,
    "pdf.fonttype": 42,
}


def panel(fig, left, bottom, width, height):
    """All layout distances use PDF points at the intended printed size."""
    w, h = fig.get_size_inches() * 72
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def save(fig, name, title):
    fig.savefig(HERE / name, metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


from plot_inputs import block_errors, read, screening_points


def solver_changes(ax, early, late, maximum):
    rows = {r["task"]: r for r in read("public/paired_changes.csv")
            if (r["quant"], r["first"], r["second"]) == ("int8_row", early, late)}
    assert len(rows) == 7 and int(rows["cola"]["first_only_agrees"]) == int(rows["cola"]["second_only_agrees"]) == 0
    names = {"qqp":"QQP", "mnli":"MNLI", "qnli":"QNLI", "mrpc":"MRPC", "rte":"RTE", "sst2":"SST-2"}
    ax.set(xlim=(-maximum*.51, maximum*1.15), ylim=(5.58, -1.25), xlabel="Number of answers")
    ax.set_yticks(range(6), names.values())
    ax.tick_params(axis="y", length=0)
    ticks = ([-20, 0, 20, 40, 60] if maximum > 40 else [-10, 0, 10, 20, 30])
    ax.set_xticks(ticks, [str(abs(n)) for n in ticks])
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=SLATE, lw=.6)
    for col, colour, sign, label, align in (("first_only_agrees", ORANGE, -1, "Lost", "right"),
                                             ("second_only_agrees", BLUE, 1, "Gained", "left")):
        vals = [sign*int(rows[name][col]) for name in names]
        ax.barh(range(len(vals)), vals, height=.49, color=colour)
        ax.annotate(label, (0,-.91), ha=align, va="center", xytext=(sign*4, 0),
                    textcoords="offset points", color=colour, fontsize=8, weight="bold")
        for pos, val in enumerate(vals):
            if val:
                ax.annotate(str(abs(val)), (val,pos), xytext=(sign*3,0), ha=align, va="center",
                            textcoords="offset points", color=colour, fontsize=7.6)
    print(early, late, sum(int(r["net_gain"]) for r in rows.values()), "net matches gained")


def public_figure():
    blocks = block_errors()
    fig = plt.figure(figsize=(522/72, 157/72))
    for left, title in [(2, "(a)  Update error by block"), (178, "(b)  SDT to 300 steps"),
                        (356, "(c)  Spec to Spec+ALS")]:
        fig.text(left/522, 148/157, title, weight="bold", fontsize=8.7, va="center")
    ax = panel(fig, 32, 30, 126, 106)
    ax.set(xlim=(15, 100), ylim=(15, 100), xlabel="Earlier error (%)", ylabel="Later error (%)")
    ax.set_xticks([20,40,60,80,100])
    ax.set_yticks([20,40,60,80,100])
    ax.grid(axis="y")
    ax.plot([15,100],[15,100], ls="--", color=SLATE, lw=.8)
    for early, late, marker, color, name in [("sdt_at_spec", "sdt", "o", BLUE, "SDT"),
                                            ("spec", "spec_als", "s", ORANGE, "Spec")]:
        assert blocks[early].keys()==blocks[late].keys()
        x, y = zip(*[(v, blocks[late][k]) for k, v in blocks[early].items()])
        assert all(a < b for a, b in zip(x, y))
        ax.scatter(x, y, s=15, color=color, marker=marker, edgecolors="white", linewidths=.4,
                   label=name, alpha=.88)
    ax.legend(loc="lower right", frameon=False, handlelength=1.1, handletextpad=.25,
              fontsize=8, borderaxespad=.05, labelspacing=.35)
    solver_changes(panel(fig, 209, 30, 126, 106), "sdt_at_spec","sdt",75)
    solver_changes(panel(fig, 388, 30, 126, 106), "spec","spec_als",32)
    save(fig, "public.pdf", "INT8 transfer at two stages of spectral recovery and SDT")


def screening_figure():
    rows, cutoffs = screening_points()
    fig = plt.figure(figsize=(252/72, 184/72))
    ax = panel(fig, 38, 30, 209, 137)
    ax.set(xscale="log", yscale="log", xlim=(2.32, 38), ylim=(.049, 2.05),
           xlabel="Relative spectral residual (%)", ylabel="Transfer disagreement (%)")
    ax.set_xticks([3,4,6,8,12,18,30], ["3","4","6","8","12","18","30"])
    ax.set_yticks([.05,.1,.2,.5,1,2], ["0.05","0.1","0.2","0.5","1","2"])
    ax.minorticks_off()
    ax.grid(axis="y")
    from matplotlib.patches import ConnectionPatch, Rectangle
    band = ax.axvspan(min(cutoffs), max(cutoffs), facecolor="#D7DFE4",
                     label="Cutoff range", zorder=1)
    def point(row):
        return 100*float(row["relative_residual"]), 100*float(row["disagreement"])
    for accepted, marker, colour, label in [(1,"o",BLUE,"Retained"),(0,"s",ORANGE,"Excluded")]:
        values = [point(r) for r in rows if int(r["retained"])==accepted]
        ax.scatter(*zip(*values), s=16 if accepted else 12, color=colour, marker=marker,
                   edgecolor="white", lw=.55, label=label, zorder=4)
    retained, excluded = ax.collections
    ax.legend(handles=[retained, band, excluded], loc="lower center",
              bbox_to_anchor=(.46,1.01), frameon=False, ncol=3, columnspacing=1.4,
              handlelength=1, handletextpad=.4, fontsize=7.8, borderaxespad=0)
    for x,y,label,align in [(2.49,.78,"Independent","left"),(2.49,.61,"or k = 0","left"),
                            (5.8,.077,"k = 2","center"),(8.1,.605,"k = 4","center"),
                            (11.1,.238,"k = 8","center"),(17,.342,"k = 12","center"),
                            (28.1,1.31,"k = 16","right")]:
        ax.text(x,y,label,ha=align,va="center",fontsize=7.4)

    # Enclose all three seeds, independently of their screening outcomes.
    def group_box(setting, pad):
        points = [point(r) for r in rows if r["setting"] == setting]
        assert len(points) == 3
        xs, ys = zip(*points)
        left, right = min(xs)/pad, max(xs)*pad
        bottom, top = min(ys)/1.105, max(ys)*1.105
        ax.add_patch(Rectangle((left, bottom), right-left, top-bottom, fill=False,
                               edgecolor="#738997", linewidth=.55, zorder=3))
        return points, ((left*right)**.5, bottom)

    group_box("k4", 1.054)
    # Show the three measured observations at k=16 without jittering coordinates.
    detail, anchor = group_box("k16", 1.05)
    assert len(detail)==3 and all(32.358<x<32.392 and 1.15<y<1.47 for x,y in detail)
    zoom = panel(fig, 178, 48, 60, 39)
    zoom.set(xlim=(32.358,32.392), ylim=(1.15,1.47), xticks=[32.36,32.39],
             xticklabels=["32.36","32.39"], yticks=[1.2,1.3,1.4])
    zoom.tick_params(labelsize=6.6, length=1.7, pad=1.8)
    for tick in zoom.get_yticklabels():
        tick.set_bbox(dict(facecolor="white", edgecolor="none", pad=.28))
    zoom.spines[["top","right"]].set_visible(True)
    for spine in zoom.spines.values():
        spine.set_color("#9BADB6")
        spine.set_linewidth(.48)
    fig.add_artist(ConnectionPatch(anchor, (.95, 1), coordsA=ax.transData,
                                   coordsB=zoom.transAxes, color="#738997",
                                   linestyle=(0, (2.4, 2)), linewidth=.55))
    zoom.scatter(*zip(*detail), marker="s", s=13, color=ORANGE, lw=.35, edgecolor="white")
    zoom.text(.07, .11, "k = 16", transform=zoom.transAxes, ha="left", va="bottom", fontsize=7.2)
    save(fig, "screening.pdf", "Residuals and disagreement for four-task collections at BF16")


if __name__ == "__main__":
    with plt.rc_context(STYLE):
        public_figure()
        screening_figure()
