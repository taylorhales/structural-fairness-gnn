"""Draw the report's figures from the committed aggregate results (no data, no GPU, seconds).

Usage (from the repo root):
    python report/make_figures.py                       # reads results/final, writes report/figures/
    python report/make_figures.py --root results/final --out report/figures

Inputs (all aggregate, written by scripts/make_report_results.sh):
    <root>/seeds/per_run.csv           Fig. 2a (harm, 15 runs) and Fig. 3a (gate before/after)
    <root>/mechanism/groupfree.csv     Fig. 2b (Delta by mismatch tertile)
    <root>/mechanism/tradeoff.csv      Fig. 3b (trade-off over q)
    <root>/harm/clinical_knn10.md      Fig. 1 (the 0.48 -> 0.32 example scores)

Figures:
    teaser.pdf    Fig. 1     harm.pdf      Fig. 2a    tertiles.pdf   Fig. 2b
    gate.pdf      Fig. 3a    tradeoff.pdf  Fig. 3b
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.linewidth": 0.6,
})
TEASER_W = 3.33   # inches; shown at 0.6 of the text width in the ACM acmsmall layout
HALF = 2.65       # two charts side by side
ORANGE, BLUE, GRAY, LIGHT, MID = "#a8461a", "#2f5d8a", "#8a93a3", "#cfe0ef", "#7fa6cc"
NAME = {"logreg": "Log. reg.", "mlp": "MLP", "xgb": "XGBoost", "gcn": "GCN",
        "sage": "GraphSAGE", "gat": "GAT", "degfair": "DegFairGNN", "fairgnn": "FairGNN",
        "nifty": "NIFTY"}
GNNS = ["gcn", "sage", "gat", "degfair", "fairgnn", "nifty"]
BASELINE = "clinical_knn10"


def teaser(root, out):
    """Fig. 1: schematic. Scores come from the harm analysis; neighbor scores are illustrative."""
    mlp_s, gnn_s = 0.48, 0.32
    f = root / "harm" / f"{BASELINE}.md"
    if f.exists():
        txt = f.read_text()
        gat = txt.split("## GAT", 1)[-1]
        m1 = re.search(r"MLP risk score \| ([0-9.]+)", gat)
        m2 = re.search(r"GNN risk score \| ([0-9.]+)", gat)
        if m1 and m2:
            mlp_s, gnn_s = round(float(m1.group(1)), 2), round(float(m2.group(1)), 2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEASER_W, 1.45),
                               gridspec_kw={"width_ratios": [1.1, 1]})
    nb = [(-0.9, 0.55, 0.12), (-0.95, -0.5, 0.18), (0.0, -0.95, 0.10), (0.0, 0.95, 0.20)]
    for x, y, r in nb:
        a.plot([0.35, x], [0, y], color=GRAY, lw=0.8, zorder=1)
        a.scatter(x, y, s=170, color=LIGHT, edgecolor=BLUE, lw=0.7, zorder=2)
        a.text(x, y, f"{r:.2f}", ha="center", va="center", fontsize=5.5, zorder=3)
    a.scatter(0.35, 0, s=260, color=ORANGE, zorder=2)
    a.text(0.35, 0, f"{mlp_s:.2f}", ha="center", va="center", fontsize=6, color="white", zorder=3)
    a.text(0.35, -0.38, "readmitted", ha="left", va="top", fontsize=6, color=ORANGE)
    a.set_xlim(-1.3, 1.4); a.set_ylim(-1.3, 1.3); a.axis("off")
    a.set_title("(a) sicker than its neighbors", fontsize=7)
    cut = (mlp_s + gnn_s) / 2
    b.bar([0, 1], [mlp_s, gnn_s], color=[GRAY, BLUE], width=0.6)
    b.axhline(cut, color=ORANGE, ls="--", lw=0.8)
    b.text(1.45, cut + 0.005, "cutoff", color=ORANGE, fontsize=6, va="bottom", ha="right")
    for i, v in enumerate([mlp_s, gnn_s]):
        b.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5)
    b.set_xticks([0, 1]); b.set_xticklabels(["no graph\n(MLP)", "GNN"])
    b.set_ylim(0, 0.6); b.set_ylabel("risk score")
    b.set_title("(b) flagged, then missed", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "teaser.pdf"); plt.close(fig)


def harm(runs, out):
    """Fig. 2a: low-degree Delta_g, mean +- s.d. over all runs, with runs > 0."""
    order = ["logreg", "xgb", "gcn", "sage", "gat", "degfair", "fairgnn", "nifty"]
    color = {"logreg": GRAY, "xgb": GRAY, "gcn": BLUE, "sage": BLUE, "gat": BLUE,
             "degfair": ORANGE, "fairgnn": ORANGE, "nifty": ORANGE}
    g = runs.groupby("model")["dg_low"]
    mean, sd = g.mean(), g.std(ddof=1)
    pos = runs.assign(p=runs["dg_low"] > 0).groupby("model")["p"].sum()
    n = g.size()
    fig, ax = plt.subplots(figsize=(HALF, 1.9))
    y = np.arange(len(order))[::-1]
    ax.barh(y, [mean[m] for m in order], xerr=[sd[m] for m in order],
            color=[color[m] for m in order], height=0.62,
            error_kw={"lw": 0.7, "capsize": 1.5, "ecolor": "#1d2433"})
    for yi, m in zip(y, order):
        ax.text(max(mean[m] + sd[m], 0) + 0.003, yi,
                f"{mean[m]:+.3f} ({int(pos[m])}/{int(n[m])})", va="center", fontsize=5.3)
    ax.axvline(0, color="#1d2433", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([NAME[m] for m in order])
    ax.set_xlim(-0.012, 0.125)
    ax.set_xlabel(r"Low-degree $\Delta_g$ (mean $\pm$ s.d.)")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "harm.pdf"); plt.close(fig)


def tertiles(gf, out):
    """Fig. 2b: Delta vs. the MLP by mismatch tertile on the baseline graph."""
    d = gf[gf["graph"] == BASELINE].set_index("model")
    models = ["GCN", "GraphSAGE", "GAT", "DegFairGNN", "FairGNN", "NIFTY"]
    labels = ["GCN", "Graph-\nSAGE", "GAT", "DegFair-\nGNN", "FairGNN", "NIFTY"]
    fig, ax = plt.subplots(figsize=(HALF, 1.9))
    x = np.arange(len(models)); w = 0.26
    ax.bar(x - w, d.loc[models, "low_mean"], w, color=BLUE, label="low mismatch")
    ax.bar(x, d.loc[models, "mid_mean"], w, color=GRAY, label="mid")
    ax.bar(x + w, d.loc[models, "high_mean"], w, color=ORANGE, label="high mismatch")
    ax.axhline(0, color="#1d2433", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=5.3)
    ax.set_ylabel(r"$\Delta$ vs. MLP")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              fontsize=6, handlelength=1, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "tertiles.pdf"); plt.close(fig)


def gate(runs, out):
    """Fig. 3a: low-degree Delta_g and AUROC before vs. after the gate (mean over runs)."""
    m = runs.groupby("model")[["dg_low", "auroc"]].mean()
    y = np.arange(len(GNNS))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(HALF, 1.9), sharey=True,
                               gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, col, lim, lab in [(a, "dg_low", (-0.003, 0.052), r"Low-degree $\Delta_g$"),
                              (b, "auroc", (0.665, 0.732), "AUROC")]:
        before = [m.loc[k, col] for k in GNNS]
        after = [m.loc[f"{k}+gate", col] for k in GNNS]
        for yi, u, v in zip(y, before, after):
            ax.annotate("", xy=(v, yi), xytext=(u, yi),
                        arrowprops={"arrowstyle": "-|>", "color": GRAY, "lw": 0.8,
                                    "shrinkA": 3, "shrinkB": 3, "mutation_scale": 6})
        ax.scatter(before, y, color=ORANGE, s=14, zorder=3, label="GNN alone")
        ax.scatter(after, y, color=BLUE, s=14, zorder=3, label="with gate")
        ax.set_xlim(*lim); ax.set_xlabel(lab)
    a.axvline(0, color="#1d2433", lw=0.6)
    for key, ls, ha, dx in [("mlp", ":", "right", -0.0005), ("xgb", "--", "left", 0.0005)]:
        v = m.loc[key, "auroc"]
        b.axvline(v, color=GRAY, lw=0.6, ls=ls)
        b.text(v + dx, len(GNNS) - 0.25, "MLP" if key == "mlp" else "XGB", fontsize=5.5,
               color=GRAY, ha=ha)
    a.set_yticks(y); a.set_yticklabels([NAME[k] for k in GNNS], fontsize=5.5)
    a.set_ylim(-0.6, len(GNNS) - 0.1)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               fontsize=6, handletextpad=0.2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.92))
    fig.savefig(out / "gate.pdf"); plt.close(fig)


def tradeoff(tr, out):
    """Fig. 3b: high-mismatch Delta and AUROC as the switched share q grows."""
    d = tr[tr["graph"] == BASELINE]
    colors = {"GCN": GRAY, "GraphSAGE": MID, "GAT": ORANGE, "DegFairGNN": BLUE}
    fig, (a, b) = plt.subplots(1, 2, figsize=(HALF, 1.9))
    for mname, c in colors.items():
        s = d[d["model"] == mname].sort_values("q")
        a.plot(s["q"], s["dmis_high_mean"], marker="o", ms=2.2, lw=1, color=c, label=mname)
        b.plot(s["q"], s["auroc_mean"], marker="o", ms=2.2, lw=1, color=c)
    xgb = d["xgb_auroc"].dropna()
    if len(xgb):
        b.axhline(xgb.iloc[0], color=GRAY, ls="--", lw=0.6)
        b.text(0.02, xgb.iloc[0] + 0.0003, "XGBoost", fontsize=5.5, color=GRAY)
    a.set_xlabel("q (share switched)"); a.set_ylabel(r"high-mismatch $\Delta$")
    b.set_xlabel("q (share switched)"); b.set_ylabel("AUROC")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               fontsize=5.5, handlelength=1.2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.9))
    fig.savefig(out / "tradeoff.pdf"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/final")
    ap.add_argument("--out", default="report/figures")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(root / "seeds" / "per_run.csv")
    gf = pd.read_csv(root / "mechanism" / "groupfree.csv")
    tr = pd.read_csv(root / "mechanism" / "tradeoff.csv")
    teaser(root, out); harm(runs, out); tertiles(gf, out); gate(runs, out); tradeoff(tr, out)
    print(f"Wrote teaser, harm, tertiles, gate and tradeoff (.pdf) to {out}/")
    m = runs.groupby("model")["dg_low"].mean()
    print("Check against Table 2: low-degree Delta_g "
          + ", ".join(f"{NAME[k]} {m[k]:+.3f}" for k in ["gat", "degfair", "fairgnn", "nifty"]))


if __name__ == "__main__":
    main()
