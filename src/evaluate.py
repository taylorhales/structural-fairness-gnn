"""Structured fairness audit of saved predictions (test set).

Usage (from the repo root, after train.py):
    python src/evaluate.py --demo --graph clinical_k10
    python src/evaluate.py --graph clinical_k1 --split 0 --seed 0 --bootstrap 1000

For every model in the run folder, writes <model>_audit.json with:
    overall          AUROC, AUPRC, accuracy, F1, Brier, ECE, FNR, FPR at the validation-set
                     threshold
    groups           per-group n, positives, FNR, FPR, AUROC for each grouping:
                       structural:  degree_tertile, rarity, degree_x_rarity
                       demographic: gender, race_group, insurance (the "standard audit")
    gaps             per grouping: worst-group FNR and max-min FNR gap (equal opportunity),
                     with a patient-clustered bootstrap 95% CI, and the max-min gap in the
                     share flagged positive (statistical parity)
    delta_g          GNNs only: graph-attributable disparity vs. the matched MLP,
                       delta_g = (FNR_gnn_g - FNR_mlp_g) - (FNR_gnn - FNR_mlp),
                     with a patient-clustered bootstrap 95% CI

Groups with fewer than --min-positives test positives are reported but flagged and left
out of the gaps, since their FNR is too noisy to compare.

Also writes audit_table.csv: one row per model x grouping x group, for slides and plots.
Everything written here is aggregate (no patient-level rows).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

GNN_MODELS = ("gcn", "sage", "gat", "degfair", "fairgnn", "nifty")
STRUCTURAL = ("degree_tertile", "rarity", "degree_x_rarity")
DEMOGRAPHIC_CANDIDATES = ("gender", "race_group", "insurance", "age_group")


# ---------------------------------------------------------------- metrics

def rates(y, pred):
    pos, neg = y == 1, y == 0
    fnr = float((pred[pos] == 0).mean()) if pos.any() else np.nan
    fpr = float((pred[neg] == 1).mean()) if neg.any() else np.nan
    return fnr, fpr


def ece(y, s, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(s[m].mean() - y[m].mean())
    return float(total)


def overall_metrics(y, s, pred):
    two = len(np.unique(y)) == 2
    fnr, fpr = rates(y, pred)
    return {"n": int(len(y)), "positives": int(y.sum()),
            "auroc": float(roc_auc_score(y, s)) if two else None,
            "auprc": float(average_precision_score(y, s)) if two else None,
            "accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "brier": float(np.mean((s - y) ** 2)),
            "ece": ece(y, s), "fnr": fnr, "fpr": fpr}


def group_metrics(df, col, min_pos):
    out = {}
    for g, d in df.groupby(col):
        y, s, p = d["label"].to_numpy(), d["score"].to_numpy(), d["pred"].to_numpy()
        fnr, fpr = rates(y, p)
        out[str(g)] = {"n": int(len(d)), "positives": int(y.sum()), "fnr": fnr, "fpr": fpr,
                       "flag_rate": float(p.mean()),
                       "auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None,
                       "low_count": bool(y.sum() < min_pos)}
    return out


def fnr_gap(df, col, eligible):
    """Max-min FNR gap and worst-group FNR over groups in `eligible`."""
    f = {}
    for g in eligible:
        d = df[df[col] == g]
        f[g] = rates(d["label"].to_numpy(), d["pred"].to_numpy())[0]
    f = {g: v for g, v in f.items() if not np.isnan(v)}
    if len(f) < 2:
        return np.nan, np.nan
    return max(f.values()) - min(f.values()), max(f.values())


def delta_g(gnn, mlp, col, g):
    """(FNR_gnn_g - FNR_mlp_g) - (FNR_gnn - FNR_mlp) on aligned test rows."""
    in_g = gnn[col].to_numpy() == g
    y = gnn["label"].to_numpy()
    fg, _ = rates(y[in_g], gnn["pred"].to_numpy()[in_g])
    fm, _ = rates(y[in_g], mlp["pred"].to_numpy()[in_g])
    Fg, _ = rates(y, gnn["pred"].to_numpy())
    Fm, _ = rates(y, mlp["pred"].to_numpy())
    return (fg - fm) - (Fg - Fm)


def clean(o):
    """Recursively replace NaN with None so the JSON is valid."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def ci(values):
    v = np.array([x for x in values if not np.isnan(x)])
    if len(v) < 10:
        return None
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def bootstrap_index(subjects, n_boot, seed):
    """Patient-clustered bootstrap: resample patients, keep all their admissions."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(subjects, return_inverse=True)
    rows_by_patient = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([rows_by_patient[i] for i in pick])


# ---------------------------------------------------------------- entry point

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--dataset", default=None,
                    help="other dataset folder under work_dir (e.g. german); default MIMIC")
    ap.add_argument("--graph", default="clinical_k1")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", default="mlp", help="matched no-graph model for delta_g")
    ap.add_argument("--min-positives", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--tag", default="", help="run-folder suffix used with train.py --tag")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data_dir = Path(cfg["work_dir"]) / (args.dataset or ("demo" if args.demo else "full"))
    run_name = f"split{args.split}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    run_dir = data_dir / "runs" / args.graph / run_name
    meta = pd.read_parquet(data_dir / "meta.parquet")
    nodes = pd.read_parquet(data_dir / "graphs" / args.graph / "nodes.parquet")

    # Audit whichever demographic columns this dataset has (MIMIC: sex, race, insurance;
    # German: sex; Bail: race; Credit: age). Columns that are all "n/a" are skipped.
    DEMOGRAPHIC = tuple(c for c in DEMOGRAPHIC_CANDIDATES if c in meta.columns
                        and meta[c].fillna("Missing").astype(str).nunique() > 1)
    groups = meta[["hadm_id", "subject_id", *DEMOGRAPHIC]].merge(
        nodes[["hadm_id", "degree_tertile", f"rarity_{args.split}"]], on="hadm_id")
    groups = groups.rename(columns={f"rarity_{args.split}": "rarity"})
    groups["degree_x_rarity"] = groups["degree_tertile"] + "|" + groups["rarity"]
    for c in DEMOGRAPHIC:
        groups[c] = groups[c].fillna("Missing").astype(str)

    pred_files = sorted(run_dir.glob("*_preds.parquet"))
    if not pred_files:
        raise FileNotFoundError(f"No predictions in {run_dir}; run train.py first")
    preds = {}
    for f in pred_files:
        d = pd.read_parquet(f).merge(groups, on="hadm_id")
        preds[f.name.replace("_preds.parquet", "")] = (
            d[d["split"] == "test"].sort_values("hadm_id").reset_index(drop=True))

    rows = []
    for name, df in preds.items():
        y, s, p = df["label"].to_numpy(), df["score"].to_numpy(), df["pred"].to_numpy()
        audit = {"model": name, "graph": args.graph, "split": args.split, "seed": args.seed,
                 "threshold_rule": "validation sensitivity target (see run.json)",
                 "overall": overall_metrics(y, s, p), "groups": {}, "gaps": {}}

        boots = list(bootstrap_index(df["subject_id"].to_numpy(), args.bootstrap, args.seed))
        for col in STRUCTURAL + DEMOGRAPHIC:
            gm = group_metrics(df, col, args.min_positives)
            audit["groups"][col] = gm
            eligible = [g for g, m in gm.items() if not m["low_count"]]
            gap, worst = fnr_gap(df, col, eligible)
            audit["gaps"][col] = {
                "eligible_groups": eligible, "fnr_gap": gap, "worst_group_fnr": worst,
                "fnr_gap_ci95": ci([fnr_gap(df.iloc[b], col, eligible)[0] for b in boots]),
                # Statistical parity: max-min share of each group flagged positive.
                "sp_gap": (max(gm[g]["flag_rate"] for g in eligible) -
                           min(gm[g]["flag_rate"] for g in eligible)) if len(eligible) > 1 else np.nan,
            }
            for g, m in gm.items():
                rows.append({"model": name, "grouping": col, "group": g, **m})

        ref = preds.get(args.reference)
        if name in GNN_MODELS and ref is not None:
            assert (ref["hadm_id"].values == df["hadm_id"].values).all()
            audit["delta_g"] = {}
            for col in STRUCTURAL:
                audit["delta_g"][col] = {}
                for g, m in audit["groups"][col].items():
                    if m["low_count"]:
                        continue
                    point = delta_g(df, ref, col, g)
                    dist = [delta_g(df.iloc[b], ref.iloc[b], col, g) for b in boots]
                    audit["delta_g"][col][g] = {"delta_g": point, "ci95": ci(dist)}

        json.dump(clean(audit), open(run_dir / f"{name}_audit.json", "w"), indent=2)
        o = audit["overall"]
        auroc = f"{o['auroc']:.3f}" if o["auroc"] is not None else "n/a"
        print(f"{name:5s} AUROC {auroc} | FNR {o['fnr']:.3f} | "
              f"degree FNR gap {audit['gaps']['degree_tertile']['fnr_gap']:.3f} | "
              f"rarity FNR gap {audit['gaps']['rarity']['fnr_gap']:.3f}")

    pd.DataFrame(rows).to_csv(run_dir / "audit_table.csv", index=False)
    print(f"Wrote <model>_audit.json files and audit_table.csv to {run_dir}")


if __name__ == "__main__":
    main()
