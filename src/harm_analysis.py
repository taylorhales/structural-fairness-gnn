"""Who does the graph hurt? Diagnoses and neighborhoods of graph-harmed patients (MIMIC-IV).

Usage (from the repo root, after the Demo 2 runs on the kNN graph exist):
    python src/harm_analysis.py
    python src/harm_analysis.py --models gat,degfair,nifty --group low --min-count 10

For each GNN in --models and each split, takes the test-set admissions in --group (default:
low degree) that were readmitted (label 1), and sorts them by what the matched MLP and the
GNN did:
    harmed       MLP flagged, GNN missed   <- the cases behind a positive delta_g
    helped       MLP missed, GNN flagged
    both caught / both missed
Then, pooling the 5 splits, compares the HARMED patients with all readmitted patients in the
group:
    1. principal diagnosis body system (CCSR chapter): share and enrichment
    2. principal diagnosis CCSR category: the most enriched categories
    3. other diagnoses on the admission (the model's diagnosis features)
    4. mechanism: neighbors' readmission rate, share of neighbors in the same body system,
       and the MLP vs. GNN risk scores

Writes results/harm_analysis/<graph>.md and CSVs. Everything is aggregate; categories with
fewer than --min-count harmed admissions are suppressed, so no small cells are reported.
An admission can be in the test set of more than one split, so counts are admission-splits.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CHAPTERS = {
    "BLD": "Blood", "CIR": "Circulatory", "DEN": "Dental", "DIG": "Digestive",
    "EAR": "Ear", "END": "Endocrine/metabolic", "EXT": "External causes", "EYE": "Eye",
    "FAC": "Health-status factors", "GEN": "Genitourinary", "INF": "Infectious",
    "INJ": "Injury/poisoning", "MAL": "Congenital", "MBD": "Mental/behavioral",
    "MUS": "Musculoskeletal", "NEO": "Neoplasms", "NVS": "Nervous system",
    "PNL": "Perinatal", "PRG": "Pregnancy", "RSP": "Respiratory", "SKN": "Skin",
    "SYM": "Symptoms/signs",
}


def ccsr_names(path):
    """CCSR category -> description, from the HCUP mapping file (quotes stripped)."""
    try:
        c = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        return {}
    c.columns = [x.strip().strip("'").strip() for x in c.columns]
    clean = lambda s: s.str.strip().str.strip("'").str.strip()
    return dict(zip(clean(c["Default CCSR CATEGORY IP"]),
                    clean(c["Default CCSR CATEGORY DESCRIPTION IP"])))


def neighbor_stats(edges, meta):
    """Per admission: neighbors' readmission rate and share in the same body system."""
    src, dst = edges["edge_index"]
    n = len(meta)
    y = meta["label"].to_numpy(float)
    bs = meta["ccsr_body_system"].fillna("NA").to_numpy()
    deg = np.bincount(src, minlength=n)
    nbr_rate = np.bincount(src, weights=y[dst], minlength=n) / np.maximum(deg, 1)
    same = np.bincount(src, weights=(bs[src] == bs[dst]).astype(float), minlength=n)
    return pd.DataFrame({"hadm_id": meta["hadm_id"].values, "n_neighbors": deg,
                         "nbr_readmit_rate": np.where(deg > 0, nbr_rate, np.nan),
                         "nbr_same_system": np.where(deg > 0, same / np.maximum(deg, 1), np.nan)})


def enrichment(harmed, reference, col, min_count, names=None):
    h = harmed[col].fillna("Unmapped").value_counts()
    r = reference[col].fillna("Unmapped").value_counts()
    t = pd.DataFrame({"harmed_n": h, "reference_n": r}).fillna(0)
    t = t[t["harmed_n"] >= min_count]                      # small-cell suppression
    t["harmed_share"] = t["harmed_n"] / len(harmed)
    t["reference_share"] = t["reference_n"] / len(reference)
    t["enrichment"] = t["harmed_share"] / t["reference_share"].replace(0, np.nan)
    if names is not None:
        t.insert(0, "name", [names.get(k, "") for k in t.index])
    return t.sort_values("enrichment", ascending=False)


def fmt_table(t, cols, pct=("harmed_share", "reference_share")):
    t = t.copy()
    for c in pct:
        t[c] = (100 * t[c]).map(lambda v: f"{v:.1f}%")
    t["enrichment"] = t["enrichment"].map(lambda v: f"{v:.2f}×")
    for c in ("harmed_n", "reference_n"):
        t[c] = t[c].astype(int)
    t.index.name = "code"
    t = t.reset_index()
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(str(r[c]) for c in cols) + " |"
                            for _, r in t.iterrows()) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--graph", default="clinical_knn10")
    ap.add_argument("--models", default="gat,degfair,nifty")
    ap.add_argument("--reference", default="mlp")
    ap.add_argument("--group", default="low", help="degree group to analyze")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-count", type=int, default=10, help="suppress smaller cells")
    ap.add_argument("--top", type=int, default=12, help="CCSR categories to list")
    ap.add_argument("--out", default="results/harm_analysis")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data = Path(cfg["work_dir"]) / "full"
    meta = pd.read_parquet(data / "meta.parquet")
    nodes = pd.read_parquet(data / "graphs" / args.graph / "nodes.parquet")
    feats = pd.read_parquet(data / "features.parquet")
    dx_cols = [c for c in feats.columns if c.startswith("dx_")]
    edges = np.load(data / "graphs" / args.graph / "edges.npz")
    names = ccsr_names(cfg.get("ccsr_file", ""))

    info = (meta[["hadm_id", "ccsr_category", "ccsr_body_system"]]
            .merge(nodes[["hadm_id", "degree_tertile"]], on="hadm_id")
            .merge(neighbor_stats(edges, meta), on="hadm_id")
            .merge(feats[["hadm_id", *dx_cols]], on="hadm_id"))
    info["body_system"] = info["ccsr_body_system"].map(lambda c: CHAPTERS.get(c, c))
    info["patient_readmitted"] = 1.0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = [f"# Who does the graph hurt? ({args.graph}, {args.group}-degree readmitted patients)\n",
          f"Harmed = readmitted, flagged by the {args.reference.upper()}, missed by the GNN. "
          f"Reference = all readmitted {args.group}-degree test patients. Pooled over "
          f"{args.splits} splits (counts are admission-splits). Enrichment = share among "
          f"harmed / share in reference; categories with fewer than {args.min_count} harmed "
          "cases are suppressed.\n"]

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        rows = []
        for k in range(args.splits):
            run = data / "runs" / args.graph / f"split{k}_seed{args.seed}"
            ref = pd.read_parquet(run / f"{args.reference}_preds.parquet")
            gnn = pd.read_parquet(run / f"{model}_preds.parquet")
            d = (ref[["hadm_id", "split", "label", "score", "pred"]]
                 .merge(gnn[["hadm_id", "score", "pred"]], on="hadm_id",
                        suffixes=("_ref", "_gnn")))
            rows.append(d[d["split"] == "test"])
        d = pd.concat(rows).merge(info, on="hadm_id")
        pos = d[(d["degree_tertile"] == args.group) & (d["label"] == 1)].copy()
        pos["outcome"] = np.select(
            [(pos.pred_ref == 1) & (pos.pred_gnn == 0), (pos.pred_ref == 0) & (pos.pred_gnn == 1),
             (pos.pred_ref == 1) & (pos.pred_gnn == 1)],
            ["harmed", "helped", "both caught"], "both missed")
        harmed = pos[pos["outcome"] == "harmed"]
        counts = pos["outcome"].value_counts()

        md.append(f"\n## {model.upper()}\n")
        md.append("Outcomes among readmitted " + f"{args.group}-degree patients: " + ", ".join(
            f"{k} {int(counts.get(k, 0))}" for k in ["harmed", "helped", "both caught", "both missed"]))
        md.append(f" (net harm: {int(counts.get('harmed', 0)) - int(counts.get('helped', 0))}).\n")
        if len(harmed) < args.min_count:
            md.append("\nToo few harmed cases to report diagnoses.\n")
            continue

        # Mechanism: neighbors and scores, harmed vs. patients both models caught
        both = pos[pos["outcome"] == "both caught"]
        mech = pd.DataFrame({
            "harmed": [harmed["nbr_readmit_rate"].mean(), harmed["nbr_same_system"].mean(),
                       harmed["score_ref"].mean(), harmed["score_gnn"].mean(),
                       harmed["n_neighbors"].mean()],
            "both caught": [both["nbr_readmit_rate"].mean(), both["nbr_same_system"].mean(),
                            both["score_ref"].mean(), both["score_gnn"].mean(),
                            both["n_neighbors"].mean()]},
            index=["neighbors' readmission rate", "neighbors in same body system",
                   "MLP risk score", "GNN risk score", "number of neighbors"])
        mech.to_csv(out / f"{args.graph}_{model}_mechanism.csv")
        md.append("\n**Mechanism check** (all of these patients were readmitted):\n\n"
                  "| | harmed | both caught |\n|---|---|---|\n" + "\n".join(
                      f"| {i} | {r['harmed']:.3f} | {r['both caught']:.3f} |"
                      for i, r in mech.iterrows()) + "\n")

        sys_t = enrichment(harmed, pos, "body_system", args.min_count)
        sys_t.to_csv(out / f"{args.graph}_{model}_body_system.csv")
        md.append("\n**Principal diagnosis body system:**\n\n" + fmt_table(
            sys_t, ["code", "harmed_n", "harmed_share", "reference_share", "enrichment"]))

        cat_t = enrichment(harmed, pos, "ccsr_category", args.min_count, names)
        cat_t.to_csv(out / f"{args.graph}_{model}_ccsr.csv")
        md.append(f"\n**Most enriched principal-diagnosis categories (top {args.top}):**\n\n" +
                  fmt_table(cat_t.head(args.top),
                            ["code", "name", "harmed_n", "harmed_share", "reference_share",
                             "enrichment"]))

        # Other diagnoses on the admission (any position), by 3-character ICD-10 category
        h_n = harmed[dx_cols].sum()
        r_n = pos[dx_cols].sum()
        dx = pd.DataFrame({"harmed_n": h_n, "reference_n": r_n})
        dx = dx[dx["harmed_n"] >= args.min_count]
        dx["harmed_share"] = dx["harmed_n"] / len(harmed)
        dx["reference_share"] = dx["reference_n"] / len(pos)
        dx["enrichment"] = dx["harmed_share"] / dx["reference_share"].replace(0, np.nan)
        dx = dx.sort_values("enrichment", ascending=False)
        dx.index = [c.replace("dx_", "") for c in dx.index]
        dx.to_csv(out / f"{args.graph}_{model}_all_diagnoses.csv")
        md.append(f"\n**Any diagnosis on the admission, most enriched (top {args.top}, "
                  "ICD-10 3-character categories):**\n\n" + fmt_table(
                      dx.head(args.top),
                      ["code", "harmed_n", "harmed_share", "reference_share", "enrichment"]))

    (out / f"{args.graph}.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nWrote {out}/{args.graph}.md and CSVs")


if __name__ == "__main__":
    main()
