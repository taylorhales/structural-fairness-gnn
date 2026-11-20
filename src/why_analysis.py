"""Why do the models behave as they do? (MIMIC-IV, German credit, Credit; saved results only.)

Usage (from the repo root):
    python src/why_analysis.py

Three questions, each answered on every dataset with the structural-setup runs:
  Q1  Are the no-graph models fair across degree groups?  Miss rate (FNR) per degree group,
      degree FNR gap, and degree statistical-parity gap for every model, next to each group's
      readmission/positive rate. Answers whether GNNs are worse on accuracy AND fairness, or
      only on accuracy.
  Q2  Why don't the fairness methods reduce the disparity?  For each mitigation vs. its GCN
      backbone: change in the gap between degree groups' mean predicted scores (score parity,
      roughly what DegFairGNN and FairGNN optimize), in the statistical-parity gap, in the
      FNR gap, and in low-degree delta_g, next to the groups' base-rate gap.
  Q3  Why doesn't the graph improve accuracy?  How much the graph says about the label:
      edge label homophily vs. random, and how well the neighbors' average TRAINING label
      predicts a test admission's own label (AUROC); then MLP vs. GNN AUROC and the mean
      GNN-minus-MLP score shift by degree group.

Writes results/why/why.md and CSVs. Everything written is aggregate; nothing patient-level.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common import (GNNS, NAME, auroc, fmt, load_audits, load_graph, load_preds, md_table, ms,
                    neighbor_mean)

DATASETS = [("MIMIC-IV", "full", "clinical_knn10"),
            ("German credit", "german", "provided"),
            ("Credit", "credit", "provided")]
MODELS = ["logreg", "mlp", "xgb", "gcn", "sage", "gat", "degfair", "fairgnn", "nifty"]
GROUPS = ["isolated", "low", "mid", "high"]
OBJECTIVE = {
    "degfair": "Debiases representations so low- and high-degree nodes are treated alike "
               "(degree-specific modulation plus a fairness loss on the two groups)",
    "fairgnn": "An adversary tries to predict the sensitive group (here: low degree) from the "
               "representation; a covariance penalty decouples predictions from the group",
    "nifty": "Stability: predictions should not change under perturbed graph/feature views "
             "(no group targeted in our adaptation)",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/why")
    args = ap.parse_args()
    work = Path(yaml.safe_load(open(args.config))["work_dir"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    q1, q2, q3, q3b = [], [], [], []
    for ds, sub, graph in DATASETS:
        data = work / sub
        runs = data / "runs" / graph
        if not (data / "graphs" / graph / "nodes.parquet").exists():
            print(f"skipping {ds}: graph not found")
            continue

        # ---------------- Q1: from the audits
        for m in MODELS:
            A = load_audits(runs, m, args.splits, args.seed)
            if not A:
                continue
            row = {"dataset": ds, "model": NAME[m], "runs": len(A)}
            for g in GROUPS:
                row[f"fnr_{g}"], _ = ms([a["groups"]["degree_tertile"].get(g, {}).get("fnr")
                                         for a in A])
                row[f"posrate_{g}"], _ = ms(
                    [a["groups"]["degree_tertile"][g]["positives"] /
                     max(a["groups"]["degree_tertile"][g]["n"], 1)
                     for a in A if g in a["groups"]["degree_tertile"]])
            row["auroc"], row["auroc_std"] = ms([a["overall"]["auroc"] for a in A])
            row["fnr_gap"], row["fnr_gap_std"] = ms(
                [a["gaps"]["degree_tertile"]["fnr_gap"] for a in A])
            row["sp_gap"], row["sp_gap_std"] = ms(
                [a["gaps"]["degree_tertile"].get("sp_gap") for a in A])
            row["dg_low"], _ = ms([a.get("delta_g", {}).get("degree_tertile", {})
                                   .get("low", {}).get("delta_g") for a in A])
            q1.append(row)

        # ---------------- Q2 and Q3: from predictions and the graph
        meta, splits, nodes, ei, w = load_graph(data, graph)
        ids, n = meta["hadm_id"].to_numpy(), len(meta)
        y = meta["label"].to_numpy()
        src, dst = ei
        grp = nodes["degree_tertile"].fillna("isolated").to_numpy()

        upper = src < dst
        p = y.mean()
        homophily = float((y[src[upper]] == y[dst[upper]]).mean())
        random_h = float(p ** 2 + (1 - p) ** 2)

        score_gap = {m: [] for m in ["gcn", "degfair", "fairgnn", "nifty"]}
        low_mean = {m: [] for m in score_gap}
        nbr_auc, shift = [], {m: {g: [] for g in GROUPS} for m in GNNS}
        for k in range(args.splits):
            split = splits[f"split_{k}"].to_numpy()
            test, train = split == "test", split == "train"
            yt = np.where(train, y, np.nan).astype(float)
            nb = neighbor_mean(yt, src, dst, w, n)
            ok = test & ~np.isnan(nb)
            nbr_auc.append(auroc(y[ok], nb[ok]))

            run = runs / f"split{k}_seed{args.seed}"
            mlp = load_preds(run, "mlp", ids)
            for m in score_gap:
                d = load_preds(run, m, ids)
                if d is None:
                    continue
                s = d["score"].to_numpy(float)
                means = [s[test & (grp == g)].mean() for g in GROUPS
                         if (test & (grp == g)).sum() > 0]
                score_gap[m].append(max(means) - min(means))
                low_mean[m].append(s[test & np.isin(grp, ["low", "isolated"])].mean())
            for m in GNNS:
                d = load_preds(run, m, ids)
                if d is None or mlp is None:
                    continue
                diff = d["score"].to_numpy(float) - mlp["score"].to_numpy(float)
                for g in GROUPS:
                    sel = test & (grp == g)
                    if sel.sum():
                        shift[m][g].append(diff[sel].mean())

        Q1 = pd.DataFrame([r for r in q1 if r["dataset"] == ds]).set_index("model")
        base_low = Q1["posrate_low"].iloc[0] if "posrate_low" in Q1 else np.nan
        base_high = Q1["posrate_high"].iloc[0] if "posrate_high" in Q1 else np.nan
        g0 = ms(score_gap["gcn"])[0]
        l0 = ms(low_mean["gcn"])[0]
        for m in ["degfair", "fairgnn", "nifty"]:
            if NAME[m] not in Q1.index or "GCN" not in Q1.index or not score_gap[m]:
                continue
            q2.append({
                "dataset": ds, "model": NAME[m], "objective": OBJECTIVE[m],
                "base_rate_low": base_low, "base_rate_high": base_high,
                "score_gap_gcn": g0, "score_gap": ms(score_gap[m])[0],
                "low_mean_score_change": ms(low_mean[m])[0] - l0,
                "sp_gap_change": Q1.loc[NAME[m], "sp_gap"] - Q1.loc["GCN", "sp_gap"],
                "fnr_gap_change": Q1.loc[NAME[m], "fnr_gap"] - Q1.loc["GCN", "fnr_gap"],
                "dg_low_gcn": Q1.loc["GCN", "dg_low"], "dg_low": Q1.loc[NAME[m], "dg_low"],
                "auroc_change": Q1.loc[NAME[m], "auroc"] - Q1.loc["GCN", "auroc"]})

        gnn_auc = {NAME[m]: Q1.loc[NAME[m], "auroc"] for m in GNNS if NAME[m] in Q1.index}
        best = max(gnn_auc, key=gnn_auc.get) if gnn_auc else None
        q3.append({"dataset": ds, "homophily": homophily, "random_homophily": random_h,
                   "nbr_label_auroc": ms(nbr_auc)[0], "nbr_label_auroc_std": ms(nbr_auc)[1],
                   "mlp_auroc": Q1.loc["MLP", "auroc"] if "MLP" in Q1.index else np.nan,
                   "xgb_auroc": Q1.loc["XGBoost", "auroc"] if "XGBoost" in Q1.index else np.nan,
                   "best_gnn": best, "best_gnn_auroc": gnn_auc.get(best, np.nan)})
        for m in GNNS:
            row = {"dataset": ds, "model": NAME[m]}
            for g in GROUPS:
                row[g] = ms(shift[m][g])[0]
            q3b.append(row)

    Q1, Q2, Q3, Q3b = map(pd.DataFrame, (q1, q2, q3, q3b))
    for name, df in [("q1_fairness_by_degree", Q1), ("q2_mitigations", Q2),
                     ("q3_graph_signal", Q3), ("q3_score_shift", Q3b)]:
        df.to_csv(out / f"{name}.csv", index=False)

    # ---------------------------------------------------------------- markdown
    md = ["# Why the models behave as they do\n",
          "Structural setup (no demographic inputs), test sets, mean over 5 splits.\n",
          "\n## Q1. Are the no-graph models fair across degree groups?\n",
          "Miss rate (FNR) per degree group. The positive-rate row shows each group's base rate. "
          "Gaps are max − min across groups. Logistic regression, MLP and XGBoost use no graph.\n"]
    for ds in Q1["dataset"].unique():
        d = Q1[Q1.dataset == ds]
        gs = [g for g in GROUPS if d[f"fnr_{g}"].notna().any()]
        rows = [["Positive rate", "", *[fmt(d.iloc[0][f"posrate_{g}"]) for g in gs], "", "", ""]]
        rows += [[r.model, fmt(r.auroc), *[fmt(r[f"fnr_{g}"]) for g in gs],
                  fmt(r.fnr_gap, r.fnr_gap_std), fmt(r.sp_gap, r.sp_gap_std),
                  fmt(r.dg_low, sign=True)] for _, r in d.iterrows()]
        md += [f"\n### {ds}\n",
               md_table(["Model", "AUROC", *[f"FNR {g}" for g in gs], "Degree FNR gap",
                         "Degree SP gap", "Δg low"], rows)]

    md += ["\n## Q2. Why don't the fairness methods reduce the disparity?\n",
           "Each mitigation vs. its GCN backbone. Score gap = max − min of the degree groups' "
           "mean predicted risk. Changes are mitigation minus GCN.\n"]
    md.append(md_table(
        ["Dataset", "Method", "Base rate low / high", "Score gap: GCN → method",
         "Low-degree mean score Δ", "SP gap Δ", "FNR gap Δ", "Δg low: GCN → method",
         "AUROC Δ"],
        [[r.dataset, r.model, f"{fmt(r.base_rate_low)} / {fmt(r.base_rate_high)}",
          f"{fmt(r.score_gap_gcn)} → {fmt(r.score_gap)}", fmt(r.low_mean_score_change, sign=True),
          fmt(r.sp_gap_change, sign=True), fmt(r.fnr_gap_change, sign=True),
          f"{fmt(r.dg_low_gcn, sign=True)} → {fmt(r.dg_low, sign=True)}",
          fmt(r.auroc_change, sign=True)] for _, r in Q2.iterrows()]))
    md.append("\n**What each method optimizes (our adaptation):**\n\n" + "\n".join(
        f"- **{NAME[m]}:** {OBJECTIVE[m]}" for m in ["degfair", "fairgnn", "nifty"]) + "\n")

    md += ["\n## Q3. Why doesn't the graph improve accuracy?\n",
           "Homophily: share of edges joining two admissions with the same label (random = "
           "expected by chance). Neighbor-label AUROC: how well the neighbors' average "
           "training label alone predicts a test admission's label (0.5 = no information).\n"]
    md.append(md_table(
        ["Dataset", "Label homophily (random)", "Neighbor-label AUROC", "MLP AUROC",
         "XGBoost AUROC", "Best GNN (AUROC)"],
        [[r.dataset, f"{fmt(r.homophily)} ({fmt(r.random_homophily)})",
          fmt(r.nbr_label_auroc, r.nbr_label_auroc_std), fmt(r.mlp_auroc), fmt(r.xgb_auroc),
          f"{r.best_gnn} ({fmt(r.best_gnn_auroc)})"] for _, r in Q3.iterrows()]))
    md.append("\n**Mean GNN − MLP predicted score by degree group** (negative = the graph pulls "
              "that group's risk down):\n\n")
    md.append(md_table(["Dataset", "Model", *GROUPS],
                       [[r.dataset, r.model, *[fmt(r[g], sign=True) for g in GROUPS]]
                        for _, r in Q3b.iterrows()]))
    (out / "why.md").write_text("\n".join(md))
    print((out / "why.md").read_text())
    print(f"Wrote {out}/why.md and CSVs")


if __name__ == "__main__":
    main()
