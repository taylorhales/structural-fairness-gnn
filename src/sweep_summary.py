"""Graph-construction sweep: does the way we build the graph change structural fairness?

Usage (from the repo root, after scripts/submit_sweep.sh's jobs have finished):
    python src/sweep_summary.py
    python src/sweep_summary.py --models gcn,gat,degfair --out results/sweep

For every graph in SETTINGS (MIMIC-IV), reads the graph summary, the degree groups, and the
5-split audits, and writes to --out:
    structure.md/.csv   per graph: edges, median/max degree, isolated nodes, label homophily,
                        and how many of the BASELINE graph's low-degree admissions are still
                        low-degree here (overlap). Low overlap = who counts as "low-degree"
                        is decided by the construction, not by the patient.
    fairness.md/.csv    per graph x model: AUROC, AUROC minus the matched MLP (paired by
                        split), degree FNR gap, and delta_g for the least-connected groups
                        (isolated, low) with the number of splits whose 95% CI excludes 0
    delta_g_low.png     low-degree delta_g by construction setting, one panel per factor
    overlap.png         share of baseline low-degree admissions that stay low-degree

Everything written is aggregate; nothing patient-level.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BASELINE = "clinical_knn10"
# (graph folder, factor, setting label). The baseline appears in every factor so each
# panel compares one change against the same reference.
SETTINGS = [
    ("clinical_knn5", "Neighbors (k)", "k = 5"),
    ("clinical_knn10", "Neighbors (k)", "k = 10 (baseline)"),
    ("clinical_knn20", "Neighbors (k)", "k = 20"),
    ("clinical_knn50", "Neighbors (k)", "k = 50"),
    ("clinical_knn10", "Edge formation", "kNN union (baseline)"),
    ("clinical_knn10_mutual", "Edge formation", "mutual kNN"),
    ("clinical_k1", "Edge formation", "global top 1%"),
    ("clinical_knn10", "Edge weighting", "Gaussian (baseline)"),
    ("clinical_knn10_unw", "Edge weighting", "unweighted"),
    ("clinical_knn10", "Similarity features", "all clinical (baseline)"),
    ("labs_knn10", "Similarity features", "labs only"),
    ("diagnoses_knn10", "Similarity features", "diagnoses only"),
    ("medications_knn10", "Similarity features", "medications only"),
]
GNNS = ["gcn", "sage", "gat", "degfair", "fairgnn", "nifty"]
NAME = {"gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT", "degfair": "DegFairGNN",
        "fairgnn": "FairGNN", "nifty": "NIFTY", "mlp": "MLP"}


def ms(v):
    v = np.array([x for x in v if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan, 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def fmt(m, s, digits=3):
    return "–" if np.isnan(m) else f"{m:.{digits}f} ± {s:.{digits}f}"


def low_set(nodes):
    return set(nodes.loc[nodes["degree_tertile"].isin(["isolated", "low"]), "hadm_id"])


def load_audits(run_root, model, n_splits, seed):
    out = []
    for k in range(n_splits):
        f = run_root / f"split{k}_seed{seed}" / f"{model}_audit.json"
        if f.exists():
            out.append(json.load(open(f)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--models", default=",".join(GNNS))
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/sweep")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    data = Path(yaml.safe_load(open(args.config))["work_dir"]) / "full"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base_nodes = pd.read_parquet(data / "graphs" / BASELINE / "nodes.parquet")
    base_low = low_set(base_nodes)

    struct_rows, fair_rows = [], []
    for graph in dict.fromkeys(g for g, _, _ in SETTINGS):        # unique, in order
        gdir = data / "graphs" / graph
        if not (gdir / "summary.json").exists():
            print(f"skipping {graph}: graph not built")
            continue
        s = json.load(open(gdir / "summary.json"))
        nodes = pd.read_parquet(gdir / "nodes.parquet")
        low = low_set(nodes)
        struct_rows.append({
            "graph": graph, "edges": s["edges_undirected"],
            "median_degree": s["degree"]["median"], "max_degree": s["degree"]["max"],
            "isolated": s["degree"]["isolated_nodes"],
            "label_homophily": s.get("edge_label_homophily"),
            "random_homophily": s.get("random_baseline_homophily"),
            "same_body_system": s.get("edge_same_body_system"),
            "low_degree_n": len(low),
            "baseline_low_still_low": len(low & base_low) / max(len(base_low), 1),
            "jaccard_with_baseline_low": len(low & base_low) / max(len(low | base_low), 1),
        })

        runs = data / "runs" / graph
        mlp = {a["split"]: a for a in load_audits(runs, "mlp", args.splits, args.seed)}
        for m in ["mlp", *models]:
            A = load_audits(runs, m, args.splits, args.seed)
            if not A:
                continue
            row = {"graph": graph, "model": NAME.get(m, m), "runs": len(A)}
            row["auroc_mean"], row["auroc_std"], _ = ms([a["overall"]["auroc"] for a in A])
            gaps = [a["overall"]["auroc"] - mlp[a["split"]]["overall"]["auroc"]
                    for a in A if a["split"] in mlp]
            row["auroc_vs_mlp_mean"], row["auroc_vs_mlp_std"], _ = ms(gaps)
            row["degree_fnr_gap_mean"], row["degree_fnr_gap_std"], _ = ms(
                [a["gaps"]["degree_tertile"]["fnr_gap"] for a in A])
            for grp in ["isolated", "low", "high"]:
                vals, sig = [], 0
                for a in A:
                    d = a.get("delta_g", {}).get("degree_tertile", {}).get(grp)
                    if d is None or d["delta_g"] is None:
                        continue
                    vals.append(d["delta_g"])
                    c = d.get("ci95")
                    if c and (c[0] > 0 or c[1] < 0):
                        sig += 1
                mean, sd, n = ms(vals)
                row[f"dg_{grp}_mean"], row[f"dg_{grp}_std"] = mean, sd
                row[f"dg_{grp}_sig"] = f"{sig}/{n}" if n else ""
            fair_rows.append(row)

    st = pd.DataFrame(struct_rows)
    fr = pd.DataFrame(fair_rows)
    if st.empty:
        raise SystemExit("No sweep graphs found; build them first.")
    st.to_csv(out / "structure.csv", index=False)
    fr.to_csv(out / "fairness.csv", index=False)

    # ---------------------------------------------------------------- markdown
    md = ["# Graph-construction sweep (MIMIC-IV)\n",
          f"Baseline: `{BASELINE}`. Each factor changes one construction choice. Low-degree = "
          "isolated or bottom tertile of weighted degree among connected admissions.\n",
          "\n## Structure: who counts as low-degree?\n",
          "| Graph | Edges | Median deg. | Max deg. | Isolated | Label homophily (random) "
          "| Baseline low-degree still low |",
          "|---|---|---|---|---|---|---|"]
    for _, r in st.iterrows():
        hom = (f"{r['label_homophily']:.3f} ({r['random_homophily']:.3f})"
               if pd.notna(r["label_homophily"]) else "–")
        md.append(f"| {r['graph']} | {int(r['edges']):,} | {r['median_degree']:.0f} | "
                  f"{int(r['max_degree'])} | {int(r['isolated']):,} | {hom} | "
                  f"{100 * r['baseline_low_still_low']:.0f}% |")
    (out / "structure.md").write_text("\n".join(md) + "\n")

    md2 = ["# Graph-construction sweep: fairness and accuracy (MIMIC-IV)\n",
           "Mean ± std over splits. AUROC vs. MLP is paired by split. Δg columns: (splits "
           "where the 95% CI excludes 0). Positive Δg = the GNN misses more of that group "
           "than the matched MLP.\n"]
    for factor in dict.fromkeys(f for _, f, _ in SETTINGS):
        md2 += [f"\n## {factor}\n",
                "| Setting | Model | AUROC | vs. MLP | Degree FNR gap | Δg isolated | Δg low "
                "| Δg high |", "|---|---|---|---|---|---|---|---|"]
        for graph, f, label in SETTINGS:
            if f != factor:
                continue
            for _, r in fr[(fr["graph"] == graph) & (fr["model"] != "MLP")].iterrows():
                cells = []
                for grp in ["isolated", "low", "high"]:
                    m = r[f"dg_{grp}_mean"]
                    cells.append("–" if np.isnan(m) else
                                 f"{fmt(m, r[f'dg_{grp}_std'])} ({r[f'dg_{grp}_sig']})")
                md2.append(f"| {label} | {r['model']} | {fmt(r['auroc_mean'], r['auroc_std'])} | "
                           f"{r['auroc_vs_mlp_mean']:+.3f} | "
                           f"{fmt(r['degree_fnr_gap_mean'], r['degree_fnr_gap_std'])} | "
                           + " | ".join(cells) + " |")
    (out / "fairness.md").write_text("\n".join(md2) + "\n")

    # ---------------------------------------------------------------- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    factors = list(dict.fromkeys(f for _, f, _ in SETTINGS))
    colors = plt.cm.tab10(np.arange(len(models)))
    fig, axes = plt.subplots(1, len(factors), figsize=(5.2 * len(factors), 4.4), squeeze=False)
    for ax, factor in zip(axes[0], factors):
        sets = [(g, lab) for g, f, lab in SETTINGS if f == factor and g in set(fr["graph"])]
        x = np.arange(len(sets))
        width = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            vals = [fr[(fr.graph == g) & (fr.model == NAME[m])] for g, _ in sets]
            mean = [v["dg_low_mean"].iloc[0] if len(v) else np.nan for v in vals]
            sd = [v["dg_low_std"].iloc[0] if len(v) else np.nan for v in vals]
            ax.bar(x + (i - (len(models) - 1) / 2) * width, mean, width, yerr=sd, capsize=2,
                   color=colors[i], label=NAME[m])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, [lab for _, lab in sets], rotation=30, ha="right")
        ax.set_title(factor)
    axes[0][0].set_ylabel("Low-degree Δg vs. MLP (mean ± std)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(models), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "delta_g_low.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(st["graph"], 100 * st["baseline_low_still_low"], color="#4c72b0")
    ax.set_xlabel("Baseline low-degree admissions that are still low-degree (%)")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "overlap.png", dpi=160)
    plt.close(fig)

    print((out / "structure.md").read_text())
    print((out / "fairness.md").read_text())
    print(f"Wrote tables and plots to {out}/")


if __name__ == "__main__":
    main()
