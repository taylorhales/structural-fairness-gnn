"""Accuracy metrics beyond AUROC, for every model and the mismatch-gated fallback, with
patient-clustered bootstrap CIs on the differences between models (saved predictions only).

Usage (from the repo root, after mechanism.py's runs exist):
    python src/metrics.py
    python src/metrics.py --graph clinical_knn20 --boot 500

Why: AUROC scores the whole ranking, but every fairness result in this project is measured
at one operating point (the threshold giving 80% sensitivity on validation). With a 23%
positive rate, AUROC can also look fine while precision is low. And the AUROC differences
between our models are small (0.716-0.726), so we need intervals to say whether they're real.

Every model uses its own saved threshold (the `pred` column, set on validation by train.py).
The gated fallback is rebuilt exactly as in mechanism.py (mismatch from --mismatch-model,
q = smallest grid value whose VALIDATION high-mismatch delta <= --tolerance, threshold reset
on validation for 80% sensitivity).

Metrics on each split's test set (plus specificity and precision at exactly 80% test
sensitivity, the like-for-like comparison):
  AUROC, AUPRC (average precision), Brier score, ECE (10 equal-width bins, as evaluate.py),
  sensitivity, specificity, precision (PPV), flagged per readmission caught (1 / PPV),
  flag rate, F1, accuracy; and per degree group: AUROC, precision, sensitivity, specificity.

Bootstrap: patients (subject_id) are resampled with replacement inside each split's test
set, keeping all their admissions; each replicate averages the difference over the 5 splits,
so the 95% CI is for the 5-split mean difference shown in the tables. Thresholds stay fixed.

--calibrate platt (default none) recalibrates every model's scores on the validation
set first, then resets each threshold on validation for 80% sensitivity. Brier and ECE then
show calibrated values. Platt keeps each single model's AUROC, AUPRC and flagged set the
same (isotonic is left out: its ties shift the 80%-sensitivity threshold), and only the gated models (which mix two models' scores) can change. Writes to
results/metrics_<method>/ unless --out is given.

Writes to --out (default results/metrics/):
  metrics.md          the three tables below, ready to paste
  metrics.csv         per model x split, all metrics
  differences.csv     mean difference and 95% CI for each comparison and metric
  by_group.csv        per model x degree group (mean over splits)
Group cells with fewer than 10 positives or 10 negatives in a split are left out (blank).
Everything written is aggregate; nothing patient-level.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (GNNS, NAME, calibrate, delta, fmt, load_graph, load_preds, md_table, ms,
                    neighbor_mean, threshold_for_sensitivity)
from mechanism import Q_GRID, gate, tertile_groups

BASE = ["logreg", "mlp", "xgb"]
GROUPS = ["isolated", "low", "mid", "high"]
DIFF_METRICS = [("auroc", "AUROC"), ("auprc", "AUPRC"), ("spec80", "Specificity @ 80% sens."),
                ("ppv80", "Precision @ 80% sens."), ("brier", "Brier")]
MIN_CELL = 10


def ece(y, s, w=None, bins=10):
    w = np.ones(len(y)) if w is None else w
    idx = np.clip(np.digitize(s, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    tot, W = 0.0, w.sum()
    for b in range(bins):
        m = idx == b
        if w[m].sum() > 0:
            tot += w[m].sum() / W * abs(np.average(s[m], weights=w[m]) -
                                        np.average(y[m], weights=w[m]))
    return float(tot)


def at_sensitivity(y, s, w, target=0.8):
    """Specificity and precision at the threshold giving `target` sensitivity on THIS set
    (weighted). Same sensitivity for every model, so the comparison is like for like."""
    pos = y == 1
    o = np.argsort(-s[pos])
    cum = np.cumsum(w[pos][o]) / w[pos].sum()
    i = int(np.searchsorted(cum, target))
    t = s[pos][o][min(i, len(o) - 1)]
    flag = s >= t
    tn, fp = w[~pos & ~flag].sum(), w[~pos & flag].sum()
    tp = w[pos & flag].sum()
    return (tn / (tn + fp) if tn + fp else np.nan), (tp / (tp + fp) if tp + fp else np.nan)


def metrics(y, s, p, w=None, full=True):
    """Weighted metrics (w = bootstrap counts; None = plain)."""
    w = np.ones(len(y)) if w is None else w
    pos, neg = y == 1, y == 0
    tp, fn = w[pos & (p == 1)].sum(), w[pos & (p == 0)].sum()
    fp, tn = w[neg & (p == 1)].sum(), w[neg & (p == 0)].sum()
    two = w[pos].sum() > 0 and w[neg].sum() > 0
    out = {"auroc": float(roc_auc_score(y, s, sample_weight=w)) if two else np.nan,
           "auprc": float(average_precision_score(y, s, sample_weight=w)) if two else np.nan,
           "brier": float(np.average((s - y) ** 2, weights=w)),
           "specificity": tn / (tn + fp) if tn + fp else np.nan,
           "ppv": tp / (tp + fp) if tp + fp else np.nan}
    out["spec80"], out["ppv80"] = at_sensitivity(y, s, w) if two else (np.nan, np.nan)
    if full:
        out.update({
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "flagged_per_caught": (tp + fp) / tp if tp else np.nan,
            "flag_rate": (tp + fp) / w.sum(),
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "accuracy": (tp + tn) / w.sum(),
            "ece": ece(y, s, w)})
    return out


def choose_gate(mismatch, s_mlp, s_gnn, y, val, p_mlp, tol):
    """Same rule as mechanism.py: smallest q with validation high-mismatch delta <= tol."""
    mg_val = tertile_groups(mismatch, val)
    chosen = 1.0
    for q in Q_GRID:
        sc, _ = gate(mismatch, s_mlp, s_gnn, q, val)
        thr = threshold_for_sensitivity(y[val], sc[val])
        pv = (sc >= thr).astype(int)
        d = delta(mg_val[val], y[val], pv[val], p_mlp[val], "high")
        if not np.isnan(d) and d <= tol:
            chosen = q
            break
    sc, _ = gate(mismatch, s_mlp, s_gnn, chosen, val)
    thr = threshold_for_sensitivity(y[val], sc[val])
    return sc, (sc >= thr).astype(int), chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--graph", default="clinical_knn10")
    ap.add_argument("--models", default=",".join(GNNS), help="graph models to report")
    ap.add_argument("--gated", default="gcn,sage,gat,degfair",
                    help="graph models to also report with the gate")
    ap.add_argument("--mismatch-model", default="xgb", choices=["mlp", "logreg", "xgb"])
    ap.add_argument("--tolerance", type=float, default=0.005)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=200, help="bootstrap replicates")
    ap.add_argument("--calibrate", default="none", choices=["none", "platt"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = Path(yaml.safe_load(open(args.config))["work_dir"]) / "full"
    cal = args.calibrate
    out = Path(args.out or ("results/metrics" if cal == "none" else f"results/metrics_{cal}"))
    out.mkdir(parents=True, exist_ok=True)
    gnns = [m.strip() for m in args.models.split(",") if m.strip()]
    gated = [m.strip() for m in args.gated.split(",") if m.strip()]
    meta, splits, nodes, ei, w_e = load_graph(data, args.graph)
    ids, n = meta["hadm_id"].to_numpy(), len(meta)
    y_all = meta["label"].to_numpy()
    subj = meta["subject_id"].to_numpy()
    deg = nodes["degree_tertile"].fillna("isolated").to_numpy()
    src, dst = ei
    base_run = data / "runs" / "clinical_knn10"
    rng = np.random.default_rng(args.seed)

    rows, grp_rows, per_split = [], [], []   # per_split: (test mask, {model: (s, p)})
    q_used = {m: [] for m in gated}
    for k in range(args.splits):
        run = data / "runs" / args.graph / f"split{k}_seed{args.seed}"
        split = splits[f"split_{k}"].to_numpy()
        test, val = split == "test", split == "val"
        P = {}
        for m in BASE + gnns:
            d = load_preds(run, m, ids)
            if d is None and m in BASE:      # no-graph models: same in every graph folder
                d = load_preds(base_run / f"split{k}_seed{args.seed}", m, ids)
            if d is None or d["score"].isna().any():
                print(f"split {k}: no {m} predictions, skipped")
                continue
            sc_m, pr_m = d["score"].to_numpy(float), d["pred"].to_numpy().astype(int)
            if cal != "none":
                sc_m = calibrate(sc_m, y_all, val, cal)
                pr_m = (sc_m >= threshold_for_sensitivity(y_all[val], sc_m[val])).astype(int)
            P[m] = (sc_m, pr_m)
        if "mlp" not in P:
            continue
        mm = args.mismatch_model
        if mm in P:
            s_ref = P[mm][0]
            mismatch = s_ref - neighbor_mean(s_ref, src, dst, w_e, n)
            for m in gated:
                if m in P:
                    sc, pg, q = choose_gate(mismatch, P["mlp"][0], P[m][0], y_all, val,
                                            P["mlp"][1], args.tolerance)
                    P[f"{m}+gate"] = (sc, pg)
                    q_used[m].append(q)
        else:
            print(f"split {k}: no {mm} predictions, gate skipped")

        yt = y_all[test]
        for m, (s, p) in P.items():
            rows.append({"model": m, "split": k, **metrics(yt, s[test], p[test])})
            for g in GROUPS:
                gm = deg[test] == g
                npos, nneg = int(yt[gm].sum()), int((yt[gm] == 0).sum())
                if npos < MIN_CELL or nneg < MIN_CELL:
                    continue
                mg = metrics(yt[gm], s[test][gm], p[test][gm], full=False)
                grp_rows.append({"model": m, "split": k, "group": g,
                                 "auroc": mg["auroc"], "ppv": mg["ppv"],
                                 "specificity": mg["specificity"],
                                 "sensitivity": float((p[test][gm][yt[gm] == 1] == 1).mean())})
        per_split.append((test, P))

    if not rows:
        raise SystemExit("no predictions found; check configs/paths.yaml and --graph")
    M = pd.DataFrame(rows)
    M.to_csv(out / "metrics.csv", index=False)
    G = pd.DataFrame(grp_rows)
    if len(G):
        G.groupby(["model", "group"], sort=False).mean(numeric_only=True).drop(
            columns="split").reset_index().to_csv(out / "by_group.csv", index=False)

    # ---- comparisons and patient-clustered bootstrap of the 5-split mean difference
    present = set(M.model)
    comps = []
    for m in gnns:
        if m in present:
            comps += [(m, "mlp"), (m, "xgb")]
        if f"{m}+gate" in present:
            comps += [(f"{m}+gate", m), (f"{m}+gate", "mlp"), (f"{m}+gate", "xgb")]
    comps = [(a, b) for a, b in comps if a in present and b in present]
    need = sorted({x for c in comps for x in c})
    boot = {m: {key: np.zeros((args.boot, len(per_split))) for key, _ in DIFF_METRICS}
            for m in need}
    for j, (test, P) in enumerate(per_split):
        yt, st = y_all[test], subj[test]
        uniq, inv = np.unique(st, return_inverse=True)
        for b in range(args.boot):
            wt = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))[inv].astype(float)
            for m in need:
                if m not in P:
                    for key, _ in DIFF_METRICS:
                        boot[m][key][b, j] = np.nan
                    continue
                s, p = P[m]
                r = metrics(yt, s[test], p[test], wt, full=False)
                for key, _ in DIFF_METRICS:
                    boot[m][key][b, j] = r[key]
    point = M.groupby("model").mean(numeric_only=True)
    diffs = []
    for a, b in comps:
        row = {"comparison": f"{a} vs {b}", "a": a, "b": b}
        for key, _ in DIFF_METRICS:
            dist = np.nanmean(boot[a][key] - boot[b][key], axis=1)
            row[f"{key}_diff"] = point.loc[a, key] - point.loc[b, key]
            row[f"{key}_lo"], row[f"{key}_hi"] = np.nanpercentile(dist, [2.5, 97.5])
        diffs.append(row)
    D = pd.DataFrame(diffs)
    D.to_csv(out / "differences.csv", index=False)

    # ---- markdown
    def label(m):
        return f"{NAME[m.split('+')[0]]} + gate" if m.endswith("+gate") else NAME[m]

    order = [m for m in BASE + [x for g in gnns for x in (g, f"{g}+gate")] if m in present]
    md = [f"# Accuracy beyond AUROC ({args.graph}, MIMIC-IV, test sets, mean ± std over "
          f"{len(per_split)} splits)\n",
          "Every model at its own validation threshold for 80% sensitivity. Precision = share "
          "of flagged admissions that were readmitted; 'flagged per caught' = admissions flagged "
          "for each readmission caught. Brier and ECE: lower is better. Gate: mismatch from "
          f"{NAME[args.mismatch_model]} scores; q per split shown below. Calibration: "
          f"{cal}{' (fitted on validation)' if cal != 'none' else ''}.\n",
          "Test sensitivity isn't exactly 80% (the threshold comes from validation), so "
          "specificity and precision at each model's own threshold partly reflect different "
          "sensitivities. The last two columns fix sensitivity at 80% on the test set itself, "
          "so every model is compared at the same catch rate; the CIs below use those.\n"]
    rows_md = []
    for m in order:
        d = M[M.model == m]
        rows_md.append([label(m)] + [fmt(*ms(d[c])) for c in
                        ["auroc", "auprc", "sensitivity", "specificity", "ppv",
                         "flagged_per_caught", "f1", "accuracy", "brier", "ece",
                         "spec80", "ppv80"]])
    md.append(md_table(["Model", "AUROC", "AUPRC", "Sensitivity", "Specificity", "Precision",
                        "Flagged per caught", "F1", "Accuracy", "Brier", "ECE",
                        "Specificity @ 80%", "Precision @ 80%"], rows_md))
    md.append("Gate q per split: " + "; ".join(
        f"{NAME[m]} {'/'.join(f'{q:g}' for q in qs)}" for m, qs in q_used.items() if qs) + "\n")

    md.append("\n## Are the differences real? (5-split mean difference, 95% bootstrap CI)\n")
    md.append(f"Patient-clustered bootstrap, {args.boot} replicates. * = CI excludes 0. "
              "Positive = first model higher (for Brier, higher is worse).\n")
    rows_md = []
    for _, r in D.iterrows():
        cells = [f"{label(r.a)} vs. {label(r.b)}"]
        for key, _ in DIFF_METRICS:
            star = "*" if (r[f"{key}_lo"] > 0 or r[f"{key}_hi"] < 0) else ""
            cells.append(f"{r[f'{key}_diff']:+.3f} [{r[f'{key}_lo']:+.3f}, "
                         f"{r[f'{key}_hi']:+.3f}]{star}")
        rows_md.append(cells)
    md.append(md_table(["Comparison"] + [n for _, n in DIFF_METRICS], rows_md))

    if len(G):
        md.append("\n## By degree group (mean over splits)\n")
        md.append(f"Cells with fewer than {MIN_CELL} positives or negatives in a split are "
                  "left out. Sensitivity differs across groups because one threshold is used "
                  "for everyone.\n")
        GM = G.groupby(["model", "group"]).mean(numeric_only=True)
        gs = [g for g in GROUPS if g in set(G.group)]
        rows_md = []
        for m in order:
            cells = [label(m)]
            for g in gs:
                if (m, g) in GM.index:
                    r = GM.loc[(m, g)]
                    cells.append(f"{r.auroc:.3f} / {r.ppv:.3f} / {r.sensitivity:.3f}")
                else:
                    cells.append("–")
            rows_md.append(cells)
        md.append(md_table(["Model"] + [f"{g}: AUROC / precision / sensitivity" for g in gs],
                           rows_md))
    (out / "metrics.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"Wrote tables to {out}/")


if __name__ == "__main__":
    main()
