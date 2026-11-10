"""Aggregate the per-split audits into the tables and plots committed to results/.

Usage (from the repo root, after evaluate.py has run on every split):
    python src/aggregate.py
    python src/aggregate.py --out results/demo2 --seeds 0

Reads <work_dir>/<dataset>/runs/<graph>/split<k>_seed<s>/<model>_audit.json for every
configuration in CONFIGS and writes, to --out:
    main_results.csv / .md   per dataset x graph x model: mean and std over runs of
                             AUROC, AUPRC, accuracy, F1, FNR, FPR, ECE, and fairness gaps
    delta_g.csv / .md        graph-attributable disparity per degree group, with the number
                             of runs whose 95% CI excludes 0
    auroc.png                AUROC by model and dataset (error bars = std over runs)
    delta_g.png              delta_g for low- and high-degree groups by model and dataset
    tradeoff.png             AUROC vs. degree FNR gap (accuracy-fairness trade-off)

Everything written is aggregate over thousands of test examples; nothing patient-level.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# (dataset label, work_dir subfolder, graph folder, setting label, run tag, sensitive column)
SUITES = {
    # Demo 2 results, exactly as committed.
    "demo2": [
        ("MIMIC-IV", "full", "clinical_knn10", "kNN graph", "", "gender"),
        ("MIMIC-IV", "full", "clinical_k1", "global graph", "", "gender"),
        ("German credit", "german", "provided", "provided graph", "", "gender"),
    ],
    # TA's tips: each dataset in our structural setup and in the papers' demographic setup
    # (tag "paper": train.py --sens-input). Structural MIMIC/German rows reuse Demo 2 runs.
    "tips": [
        ("MIMIC-IV", "full", "clinical_knn10", "structural", "", "race_group"),
        ("MIMIC-IV", "full", "clinical_knn10", "paper (race)", "paper", "race_group"),
        ("German credit", "german", "provided", "structural", "", "gender"),
        ("German credit", "german", "provided", "paper (sex)", "paper", "gender"),
        ("Bail", "bail", "provided", "structural", "", "race_group"),
        ("Bail", "bail", "provided", "paper (race)", "paper", "race_group"),
        ("Credit", "credit", "provided", "structural", "", "age_group"),
        ("Credit", "credit", "provided", "paper (age)", "paper", "age_group"),
    ],
}
CONFIGS = SUITES["demo2"]
MODELS = ["logreg", "mlp", "xgb", "gcn", "sage", "gat", "degfair", "fairgnn", "nifty"]
KIND = {"logreg": "Vanilla", "mlp": "No-graph control", "xgb": "Tabular baseline",
        "gcn": "GNN", "sage": "GNN", "gat": "GNN",
        "degfair": "SOTA mitigation", "fairgnn": "SOTA mitigation", "nifty": "SOTA mitigation"}
NAME = {"logreg": "Logistic regression", "mlp": "MLP", "xgb": "XGBoost", "gcn": "GCN",
        "sage": "GraphSAGE", "gat": "GAT", "degfair": "DegFairGNN", "fairgnn": "FairGNN",
        "nifty": "NIFTY"}
OVERALL = ["auroc", "auprc", "accuracy", "f1", "fnr", "fpr", "ece"]
GAPS = [("degree_tertile", "fnr_gap", "degree_fnr_gap"),
        ("degree_tertile", "sp_gap", "degree_sp_gap"),
        ("gender", "fnr_gap", "sex_fnr_gap"),
        ("race_group", "fnr_gap", "race_fnr_gap"),
        ("rarity", "fnr_gap", "rarity_fnr_gap")]


def load(work: Path, sub: str, graph: str, model: str, seeds, n_splits, tag=""):
    runs = []
    for seed in seeds:
        for k in range(n_splits):
            run = f"split{k}_seed{seed}" + (f"_{tag}" if tag else "")
            f = work / sub / "runs" / graph / run / f"{model}_audit.json"
            if f.exists():
                runs.append(json.load(open(f)))
    return runs


def stats(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(mean, sd):
    return "–" if np.isnan(mean) else f"{mean:.3f} ± {sd:.3f}"


def build_tables(work, seeds, n_splits):
    main, dg = [], []
    for ds, sub, graph, glabel, tag, sens_col in CONFIGS:
        for m in MODELS:
            A = load(work, sub, graph, m, seeds, n_splits, tag)
            if not A:
                continue
            row = {"dataset": ds, "graph": glabel, "model": NAME[m], "type": KIND[m],
                   "runs": len(A)}
            for k in OVERALL:
                row[f"{k}_mean"], row[f"{k}_std"] = stats([a["overall"].get(k) for a in A])
            for grouping, key, label in GAPS:
                row[f"{label}_mean"], row[f"{label}_std"] = stats(
                    [a["gaps"].get(grouping, {}).get(key) for a in A])
            # The setting's own sensitive attribute: the papers' metrics (ΔEO, ΔSP).
            row["sensitive_attribute"] = sens_col
            for key, label in [("fnr_gap", "sens_fnr_gap"), ("sp_gap", "sens_sp_gap")]:
                row[f"{label}_mean"], row[f"{label}_std"] = stats(
                    [a["gaps"].get(sens_col, {}).get(key) for a in A])
            main.append(row)

            groups = sorted({g for a in A for g in a.get("delta_g", {}).get("degree_tertile", {})})
            for g in groups:
                vals, sig = [], 0
                for a in A:
                    d = a["delta_g"]["degree_tertile"].get(g)
                    if d is None or d["delta_g"] is None:
                        continue
                    vals.append(d["delta_g"])
                    c = d.get("ci95")
                    if c and (c[0] > 0 or c[1] < 0):
                        sig += 1
                mean, sd = stats(vals)
                dg.append({"dataset": ds, "graph": glabel, "model": NAME[m], "type": KIND[m],
                           "degree_group": g, "delta_g_mean": mean, "delta_g_std": sd,
                           "runs": len(vals), "runs_ci_excludes_0": sig})
    return pd.DataFrame(main), pd.DataFrame(dg)


def markdown_main(main, suite="demo2"):
    cols = [("AUROC", "auroc"), ("AUPRC", "auprc"), ("Accuracy", "accuracy"), ("F1", "f1"),
            ("FNR", "fnr"), ("Degree FNR gap", "degree_fnr_gap"),
            ("Degree SP gap", "degree_sp_gap"), ("Sex FNR gap", "sex_fnr_gap")]
    if suite != "demo2":
        cols = cols[:2] + cols[3:4] + [("Degree FNR gap", "degree_fnr_gap"),
                                       ("Sensitive FNR gap (ΔEO)", "sens_fnr_gap"),
                                       ("Sensitive SP gap (ΔSP)", "sens_sp_gap")]
    out = ["# Main results (mean ± std over runs)\n",
           "Thresholds set on validation for 80% sensitivity. Gaps are max − min across groups.\n"]
    for (ds, graph), d in main.groupby(["dataset", "graph"], sort=False):
        out.append(f"\n## {ds}, {graph} ({int(d['runs'].max())} runs)\n")
        out.append("| Model | Type | " + " | ".join(c for c, _ in cols) + " |")
        out.append("|---|---|" + "---|" * len(cols))
        for _, r in d.iterrows():
            out.append(f"| {r['model']} | {r['type']} | " +
                       " | ".join(fmt(r[f'{k}_mean'], r[f'{k}_std']) for _, k in cols) + " |")
    return "\n".join(out) + "\n"


def markdown_dg(dg):
    out = ["# Graph-attributable disparity Δg by degree group\n",
           "Δg = (FNR_model,g − FNR_MLP,g) − (FNR_model − FNR_MLP). Positive = the model misses "
           "more of group g than the matched no-graph MLP does. Cells: mean ± std over runs "
           "(runs where the 95% CI excludes 0).\n"]
    for (ds, graph), d in dg.groupby(["dataset", "graph"], sort=False):
        groups = [g for g in ["isolated", "low", "mid", "high"] if g in set(d["degree_group"])]
        out.append(f"\n## {ds}, {graph}\n")
        out.append("| Model | " + " | ".join(groups) + " |")
        out.append("|---|" + "---|" * len(groups))
        for model, dm in d.groupby("model", sort=False):
            cells = []
            for g in groups:
                r = dm[dm["degree_group"] == g]
                if r.empty:
                    cells.append("–")
                else:
                    r = r.iloc[0]
                    cells.append(f"{fmt(r['delta_g_mean'], r['delta_g_std'])} "
                                 f"({r['runs_ci_excludes_0']}/{r['runs']})")
            out.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def plots(main, dg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = list(main.groupby(["dataset", "graph"], sort=False).groups)
    ncols = min(len(configs), 4)
    nrows = int(np.ceil(len(configs) / ncols))

    def grid(sharey=False):
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.2 * nrows),
                                 sharey=sharey, squeeze=False)
        for ax in axes.ravel()[len(configs):]:
            ax.set_visible(False)
        return fig, axes.ravel()
    models = [NAME[m] for m in MODELS if NAME[m] in set(main["model"])]
    colors = {"Vanilla": "#8c8c8c", "No-graph control": "#4c72b0", "Tabular baseline": "#55a868",
              "GNN": "#dd8452", "SOTA mitigation": "#c44e52"}

    # 1) AUROC by model, one panel per dataset x graph
    fig, axes = grid(sharey=nrows == 1)
    for ax, key in zip(axes, configs):
        d = main.set_index(["dataset", "graph"]).loc[[key]].set_index("model").reindex(models)
        ax.bar(range(len(models)), d["auroc_mean"], yerr=d["auroc_std"], capsize=3,
               color=[colors.get(t, "#999") for t in d["type"].fillna("")])
        ax.set_xticks(range(len(models)), models, rotation=45, ha="right")
        ax.set_title(f"{key[0]}, {key[1]}")
        lo = np.nanmin(d["auroc_mean"] - d["auroc_std"])
        ax.set_ylim(max(0.5, lo - 0.03), None)
    axes[0].set_ylabel("Test AUROC (mean ± std over runs)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    wide = len(configs) > 1
    fig.legend(handles, colors.keys(), loc="lower center", ncol=5 if wide else 3, frameon=False)
    fig.tight_layout(rect=(0, 0.08 if wide else 0.16, 1, 1))
    fig.savefig(out / "auroc.png", dpi=160)
    plt.close(fig)

    # 2) delta_g for low and high degree
    if not dg.empty:
        gnn_models = [m for m in models if m in set(dg["model"])]
        fig, axes = grid()   # each panel on its own scale
        for ax, key in zip(axes, configs):
            d = dg[(dg["dataset"] == key[0]) & (dg["graph"] == key[1])]
            x = np.arange(len(gnn_models))
            for i, (g, col) in enumerate([("low", "#c44e52"), ("high", "#4c72b0")]):
                r = d[d["degree_group"] == g].set_index("model").reindex(gnn_models)
                ax.bar(x + (i - 0.5) * 0.38, r["delta_g_mean"], 0.38, yerr=r["delta_g_std"],
                       capsize=3, color=col, label=f"{g} degree")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xticks(x, gnn_models, rotation=45, ha="right")
            ax.set_title(f"{key[0]}, {key[1]}")
        axes[0].set_ylabel("Δg vs. MLP (FNR, mean ± std)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(out / "delta_g.png", dpi=160)
        plt.close(fig)

    # 3) accuracy-fairness trade-off
    fig, axes = grid()
    for ax, key in zip(axes, configs):
        d = main[(main["dataset"] == key[0]) & (main["graph"] == key[1])]
        for _, r in d.iterrows():
            ax.errorbar(r["degree_fnr_gap_mean"], r["auroc_mean"], xerr=r["degree_fnr_gap_std"],
                        yerr=r["auroc_std"], fmt="o", color=colors.get(r["type"], "#999"))
            ax.annotate(r["model"], (r["degree_fnr_gap_mean"], r["auroc_mean"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xlabel("Degree FNR gap (lower = more equal)")
        ax.set_title(f"{key[0]}, {key[1]}")
    axes[0].set_ylabel("Test AUROC")
    fig.tight_layout()
    fig.savefig(out / "tradeoff.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--suite", default="demo2", choices=sorted(SUITES),
                    help="demo2 = the committed Demo 2 results; tips = TA follow-up experiments")
    ap.add_argument("--out", default=None, help="default: results/<suite>")
    ap.add_argument("--seeds", default="0", help="comma-separated, e.g. 0,1,2")
    ap.add_argument("--n-splits", type=int, default=5)
    args = ap.parse_args()

    work = Path(yaml.safe_load(open(args.config))["work_dir"])
    seeds = [int(s) for s in args.seeds.split(",")]
    global CONFIGS
    CONFIGS = SUITES[args.suite]
    out = Path(args.out or f"results/{args.suite}")
    out.mkdir(parents=True, exist_ok=True)

    main_df, dg_df = build_tables(work, seeds, args.n_splits)
    if main_df.empty:
        raise SystemExit("No audit files found; run train.py and evaluate.py first.")
    main_df.to_csv(out / "main_results.csv", index=False)
    dg_df.to_csv(out / "delta_g.csv", index=False)
    (out / "main_results.md").write_text(markdown_main(main_df, args.suite))
    (out / "delta_g.md").write_text(markdown_dg(dg_df))
    plots(main_df, dg_df, out)

    print(markdown_main(main_df, args.suite))
    print(markdown_dg(dg_df))
    print(f"Wrote tables and plots to {out}/")


if __name__ == "__main__":
    main()
