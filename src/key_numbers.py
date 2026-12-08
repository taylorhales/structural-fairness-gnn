"""Collect every headline number the report cites into one file, each with its source.

Usage (run by scripts/make_report_results.sh after everything else; can be rerun alone):
    python src/key_numbers.py --root results/final

Reads only the aggregate CSVs written under --root and writes <root>/KEY_NUMBERS.md.
If a source file is missing, that section says so instead of failing, so a partial rerun
still shows what's there.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GNN_KEYS = ["gcn", "sage", "gat", "degfair", "fairgnn", "nifty"]
NAME = {"logreg": "Logistic regression", "mlp": "MLP", "xgb": "XGBoost", "gcn": "GCN",
        "sage": "GraphSAGE", "gat": "GAT", "degfair": "DegFairGNN", "fairgnn": "FairGNN",
        "nifty": "NIFTY"}
BASELINE = "clinical_knn10"


def read(path):
    return pd.read_csv(path) if path.exists() else None


def pm(v, d=3, sign=False):
    v = pd.Series(v).dropna()
    if not len(v):
        return "–"
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{f.format(v.mean())} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f.format(v.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/final")
    args = ap.parse_args()
    root = Path(args.root)
    md = ["# Key numbers for the report\n",
          "Every number here is read from an aggregate CSV under this folder; the source is "
          "named under each heading. Unless noted, MIMIC-IV, baseline graph (kNN, k = 10), "
          "test sets. 'Runs' = seed x split runs (3 seeds x 5 splits = 15). Δ values are "
          "extra missed readmissions vs. the matched MLP (positive = worse).\n"]

    # ---------------------------------------------------------------- seeds (headline)
    R = read(root / "seeds" / "per_run.csv")
    md.append("## 1. Harm to low-degree patients (source: seeds/per_run.csv)\n")
    if R is None:
        md.append("_missing: run seeds_summary.py_\n")
    else:
        md.append(f"Runs: {R.groupby(['seed', 'split']).ngroups}.\n")
        md.append("| Model | Low-degree Δg | Runs > 0 | High-degree Δg | High-mismatch Δ |")
        md.append("|---|---|---|---|---|")
        for m in ["logreg", "xgb"] + GNN_KEYS:
            d = R[R.model == m]
            if len(d):
                md.append(f"| {NAME[m]} | {pm(d.dg_low, sign=True)} | "
                          f"{int((d.dg_low > 0).sum())}/{int(d.dg_low.notna().sum())} | "
                          f"{pm(d.dg_high, sign=True)} | {pm(d.dmis_high, sign=True)} |")
        md.append("\nLogistic regression and XGBoost use no graph: their Δg shows how much two "
                  "unmatched no-graph models can differ, so harm is attributed to the graph "
                  "only together with the mechanism evidence (section 4).\n")

        md.append("## 2. Accuracy (source: seeds/per_run.csv)\n")
        md.append("| Model | AUROC | AUPRC | Specificity @ 80% sens. | Brier |")
        md.append("|---|---|---|---|---|")
        for m in ["logreg", "mlp", "xgb"] + GNN_KEYS:
            d = R[R.model == m]
            if len(d):
                md.append(f"| {NAME[m]} | {pm(d.auroc)} | {pm(d.auprc)} | {pm(d.spec80)} | "
                          f"{pm(d.brier)} |")

        def diff(a, b, col):
            A = R[R.model == a].set_index(["seed", "split"])[col]
            B = R[R.model == b].set_index(["seed", "split"])[col]
            return (A - B).dropna()

        md.append("\n| Comparison | Mean difference | Runs > 0 |")
        md.append("|---|---|---|")
        for m in GNN_KEYS:
            for name, a, b, col in [(f"{NAME[m]} − MLP, AUROC", m, "mlp", "auroc"),
                                    (f"XGBoost − {NAME[m]}, AUPRC", "xgb", m, "auprc")]:
                d = diff(a, b, col)
                if len(d):
                    md.append(f"| {name} | {d.mean():+.3f} | {int((d > 0).sum())}/{len(d)} |")

        md.append("\n## 3. The mismatch-gated fallback (source: seeds/per_run.csv)\n")
        md.append("| Model | Low-degree Δg: GNN → gated | Δg removed (runs > 0) | "
                  "AUROC: GNN → gated | Specificity @ 80%: GNN → gated | Gated lower spec. "
                  "(runs) | q = 1 (runs) |")
        md.append("|---|---|---|---|---|---|---|")
        for m in GNN_KEYS:
            g, d = R[R.model == f"{m}+gate"], R[R.model == m]
            if not len(g):
                continue
            removed = diff(m, f"{m}+gate", "dg_low")
            spec = diff(f"{m}+gate", m, "spec80")
            md.append(f"| {NAME[m]} | {d.dg_low.mean():+.3f} → {g.dg_low.mean():+.3f} | "
                      f"{removed.mean():+.3f} ({int((removed > 0).sum())}/{len(removed)}) | "
                      f"{d.auroc.mean():.3f} → {g.auroc.mean():.3f} | "
                      f"{d.spec80.mean():.3f} → {g.spec80.mean():.3f} | "
                      f"{int((spec < 0).sum())}/{len(spec)} | "
                      f"{int((g.q == 1).sum())}/{int(g.q.notna().sum())} |")
        md.append("\nq = 1 means the gate used the MLP for everyone in that run.\n")

    # ---------------------------------------------------------------- mechanism
    md.append("## 4. Mechanism (sources: mechanism/mechanism.csv, mechanism/groupfree.csv, "
              "robustness/*/groupfree.csv; seed 0)\n")
    Mc = read(root / "mechanism" / "mechanism.csv")
    GF = read(root / "mechanism" / "groupfree.csv")
    if Mc is None or GF is None:
        md.append("_missing: run mechanism.py_\n")
    else:
        b, g = Mc[Mc.graph == BASELINE], GF[GF.graph == BASELINE]
        md.append("| Model | Harmed / helped | Neighbors' readmission rate: harmed vs. caught | "
                  "High-mismatch Δ (splits > 0) | Harmed in high-mismatch third |")
        md.append("|---|---|---|---|---|")
        for _, r in b.iterrows():
            q = g[g.model == r.model]
            hm = (f"{q.high_mean.iloc[0]:+.3f} ({int(q.high_pos.iloc[0])}/{int(q.high_n.iloc[0])})"
                  if len(q) else "–")
            sh = f"{q.harmed_in_high_share.iloc[0]:.0%}" if len(q) else "–"
            md.append(f"| {r.model} | {int(r.harmed_n)} / {int(r.helped_n)} | "
                      f"{r.nbr_rate_harmed:.3f} vs. {r.nbr_rate_caught:.3f} | {hm} | {sh} |")
        other = GF[GF.graph != "clinical_k1"]
        allpos = int((other.high_pos == other.high_n).sum())
        neg = int((Mc.spearman_mismatch_shift < 0).sum())
        md.append(f"\nAcross graphs: high-mismatch third harmed in every split for {allpos} of "
                  f"{len(other)} graph x model pairs (all graphs except the global top-1% graph); "
                  f"correlation of mismatch with score shift negative in {neg} of {len(Mc)} "
                  "pairs.\n")
        rows = []
        for label, sub in [("XGBoost, calibrated (main)", "mechanism"),
                           ("MLP, calibrated", "robustness/mismatch_mlp"),
                           ("Logistic regression, calibrated", "robustness/mismatch_logreg"),
                           ("XGBoost, uncalibrated", "robustness/uncalibrated")]:
            G2 = read(root / sub / "groupfree.csv")
            if G2 is None:
                continue
            G2 = G2[G2.graph == BASELINE].set_index("model")
            rows.append((label, G2))
        if rows:
            models = list(rows[0][1].index)
            md.append("High-mismatch Δ on the baseline graph by how mismatch is measured "
                      "(MLP-based mismatch double-uses the reference model and overstates it):\n")
            md.append("| Model | " + " | ".join(l for l, _ in rows) + " |")
            md.append("|---|" + "---|" * len(rows))
            for m in models:
                md.append(f"| {m} | " + " | ".join(
                    f"{G2.loc[m, 'high_mean']:+.3f}" if m in G2.index else "–"
                    for _, G2 in rows) + " |")
            md.append("")

    # ---------------------------------------------------------------- fairness methods
    md.append("## 5. Why the fairness methods don't help (source: why/q2_mitigations.csv; "
              "seed 0)\n")
    Q2 = read(root / "why" / "q2_mitigations.csv")
    if Q2 is None:
        md.append("_missing: run why_analysis.py_\n")
    else:
        md.append("| Dataset | Method | SP gap change | FNR gap change | Low-degree mean score "
                  "change | Low-degree Δg: GCN → method | AUROC change |")
        md.append("|---|---|---|---|---|---|---|")
        for _, r in Q2.iterrows():
            md.append(f"| {r.dataset} | {r.model} | {r.sp_gap_change:+.3f} | "
                      f"{r.fnr_gap_change:+.3f} | {r.low_mean_score_change:+.3f} | "
                      f"{r.dg_low_gcn:+.3f} → {r.dg_low:+.3f} | {r.auroc_change:+.3f} |")
        md.append("")

    Q1 = read(root / "why" / "q1_fairness_by_degree.csv")
    Q3 = read(root / "why" / "q3_graph_signal.csv")
    if Q1 is not None:
        md.append("## No-graph models across degree groups (source: why/q1_fairness_by_degree.csv; "
                  "seed 0)\n")
        md.append("| Dataset | Model | FNR low / mid / high | Base rate low / mid / high |")
        md.append("|---|---|---|---|")
        for _, r in Q1[Q1.model.isin(["Logistic regression", "MLP", "XGBoost"])].iterrows():
            md.append(f"| {r.dataset} | {r.model} | {r.fnr_low:.3f} / {r.fnr_mid:.3f} / "
                      f"{r.fnr_high:.3f} | {r.posrate_low:.3f} / {r.posrate_mid:.3f} / "
                      f"{r.posrate_high:.3f} |")
        md.append("")
    if Q3 is not None:
        md.append("## Graph signal (source: why/q3_graph_signal.csv; seed 0)\n")
        md.append("| Dataset | Same-label edges (chance) | Neighbor-label AUROC | MLP | XGBoost | "
                  "Best GNN |")
        md.append("|---|---|---|---|---|---|")
        for _, r in Q3.iterrows():
            md.append(f"| {r.dataset} | {r.homophily:.3f} ({r.random_homophily:.3f}) | "
                      f"{r.nbr_label_auroc:.3f} | {r.mlp_auroc:.3f} | {r.xgb_auroc:.3f} | "
                      f"{r.best_gnn} ({r.best_gnn_auroc:.3f}) |")
        md.append("")

    # ---------------------------------------------------------------- calibration + CIs
    Mt = read(root / "metrics" / "metrics.csv")
    Mu = read(root / "robustness" / "metrics_uncalibrated" / "metrics.csv")
    if Mt is not None and Mu is not None:
        md.append("## Calibration (sources: robustness/metrics_uncalibrated/metrics.csv, "
                  "metrics/metrics.csv; seed 0)\n")
        md.append("Class-weighted training inflates risk scores; Platt scaling on validation "
                  "fixes calibration without changing rankings.\n")
        md.append("| Model | ECE: raw → Platt | Brier: raw → Platt |")
        md.append("|---|---|---|")
        for m in ["logreg", "mlp", "xgb"] + GNN_KEYS:
            a, c = Mu[Mu.model == m], Mt[Mt.model == m]
            if len(a) and len(c):
                md.append(f"| {NAME[m]} | {a.ece.mean():.3f} → {c.ece.mean():.3f} | "
                          f"{a.brier.mean():.3f} → {c.brier.mean():.3f} |")
        md.append("")
    D = read(root / "metrics" / "differences.csv")
    if D is not None:
        md.append("## Bootstrap 95% CIs for key differences (source: metrics/differences.csv; "
                  "seed 0, patient-clustered)\n")
        md.append("| Comparison | AUROC | AUPRC | Specificity @ 80% |")
        md.append("|---|---|---|---|")
        for _, r in D.iterrows():
            def ci(k):
                star = "*" if (r[f"{k}_lo"] > 0 or r[f"{k}_hi"] < 0) else ""
                return f"{r[f'{k}_diff']:+.3f} [{r[f'{k}_lo']:+.3f}, {r[f'{k}_hi']:+.3f}]{star}"
            md.append(f"| {r.comparison} | {ci('auroc')} | {ci('auprc')} | {ci('spec80')} |")
        md.append("\n* = interval excludes 0.\n")

    md.append("## Other results (see their own files)\n")
    md.append("- Baselines with bootstrap CIs over 3 seeds: baselines/main_results.md, "
              "baselines/delta_g.md")
    md.append("- Papers' original demographic setup, German credit, Credit: tips/")
    md.append("- Graph-construction sweep (structure, overlap, Δg by construction): sweep/")
    md.append("- Who is harmed (neighbors, body systems, diagnoses): harm/")
    md.append("- Full mechanism, group-free and trade-off tables for all 10 graphs: mechanism/")
    (root / "KEY_NUMBERS.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {root}/KEY_NUMBERS.md")


if __name__ == "__main__":
    main()
