"""Figure 1: composition index against training-split lift, from the sweep CSVs."""
import glob
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PREREG = {"cardiomegaly+effusion", "effusion+edema"}
INK = "#1a1a1a"
MUTED = "#8a8a8a"
MARK = "#2f5d8a"
AB = {"cardiomegaly": "cardio", "effusion": "eff", "edema": "edema",
      "pneumothorax": "ptx", "emphysema": "emph", "hernia": "hern"}

# which pairs to label, and where: (ha, dx, dy, anchor) anchor in hi / lo / mean
PLACE = {
    "hernia+emphysema": ("left", 8, 0, "mean"),
    "pneumothorax+emphysema": ("center", 0, 8, "hi"),
    "effusion+edema": ("right", -8, 6, "hi"),
    "cardiomegaly+effusion": ("center", 0, 8, "hi"),
    "hernia+pneumothorax": ("left", 8, 0, "mean"),
    "edema+hernia": ("center", 0, -15, "lo"),
    "edema+pneumothorax": ("right", -8, 0, "mean"),
}


def short(name):
    return "+".join(AB.get(p, p) for p in name.split("+"))


def main():
    files = sorted(glob.glob(str(ROOT / "results/independence_sweep_s*.csv")))
    if not files:
        raise SystemExit("no results/independence_sweep_s*.csv")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(len(files), "file(s),", len(df), "rows")
    g = df.groupby("pair").agg(lift=("real_lift", "first"),
                               mean=("C_gen", "mean"),
                               lo=("C_gen", "min"),
                               hi=("C_gen", "max")).reset_index()

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for _, r in g.iterrows():
        ax.plot([r.lift, r.lift], [r.lo, r.hi], color=MUTED, lw=1.0, zorder=1,
                solid_capstyle="round")
    pre = g[g.pair.isin(PREREG)]
    oth = g[~g.pair.isin(PREREG)]
    ax.scatter(oth.lift, oth["mean"], s=34, facecolor=MARK, edgecolor="white",
               linewidth=0.8, zorder=3, label="exploratory pairs")
    ax.scatter(pre.lift, pre["mean"], s=60, marker="D", facecolor="white",
               edgecolor=MARK, linewidth=1.6, zorder=4, label="preregistered pairs")
    ax.axhline(1.0, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.annotate("independence", xy=(6.8, 1.0), xytext=(0, 4),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=7.5, color=MUTED)
    for _, r in g.iterrows():
        if r.pair in PLACE:
            ha, dx, dy, anc = PLACE[r.pair]
            y = {"hi": r.hi, "lo": r.lo, "mean": r["mean"]}[anc]
            ax.annotate(short(r.pair), xy=(r.lift, y), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center",
                        fontsize=7.5, color=INK)
    ax.set_xlabel("Training-split lift,  $P(A,B)\\,/\\,[P(A)P(B)]$", fontsize=9, color=INK)
    ax.set_ylabel("Composition index  $C_{\\mathrm{gen}}$", fontsize=9, color=INK)
    ax.set_xlim(-0.45, 7.0)
    ax.set_ylim(-0.3, 3.45)
    ax.tick_params(labelsize=8, colors=INK, length=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.8)
    leg = ax.legend(fontsize=8, frameon=False, loc="upper left", handletextpad=0.4)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = ROOT / ("results/fig1_composition_vs_lift." + ext)
        fig.savefig(out, dpi=600, bbox_inches="tight")
        print("wrote", out)


main()
