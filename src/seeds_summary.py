"""Seed robustness: the headline numbers on the baseline graph, recomputed for every training
seed x split and summarized (saved predictions only, no GPU).

Usage (from the repo root, after slurm/seeds_run.sh has finished for seeds 1 and 2):
    python src/seeds_summary.py
    python src/seeds_summary.py --seeds 0,1,2 --calibrate none

The 5 splits capture variation in the data; extra training seeds capture variation from
training itself (initialization, dropout, batch order). For each seed s and split k this
reads runs/<graph>/split{k}_seed{s}/ and computes, on the test set:
  AUROC, AUPRC, specificity and precision at exactly 80% test sensitivity, Brier;
  low- and high-degree delta_g and the high-mismatch delta, each vs. the MLP of the SAME
  seed and split; and the same for each GNN with the mismatch-gated fallback.
Every setting matches the final analysis: mismatch from XGBoost scores (same seed), Platt
calibration on validation (default), q chosen on validation, threshold at 80% validation
sensitivity. The seed-0 numbers should therefore match results/metrics_platt/ and
results/mechanism_xgb_platt/ for this graph; check that first.

Writes to --out (default results/seeds/):
  summary.md      headline table (mean ± std over all seed x split runs), per-seed table,
                  and the key comparisons per seed
  per_run.csv     one row per seed x split x model
Everything written is aggregate; nothing patient-level.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common import (GNNS, NAME, calibrate, delta, fmt, load_graph, load_preds, md_table, ms,
                    neighbor_mean, threshold_for_sensitivity)
from mechanism import tertile_groups
from metrics import choose_gate, metrics

BASE = ["logreg", "mlp", "xgb"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--graph", default="clinical_knn10")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--calibrate", default="platt", choices=["none", "platt"])
    ap.add_argument("--tolerance", type=float, default=0.005)
    ap.add_argument("--out", default="results/seeds")
    args = ap.parse_args()

    data = Path(yaml.safe_load(open(args.config))["work_dir"]) / "full"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    cal = args.calibrate
    meta, splits, nodes, ei, w_e = load_graph(data, args.graph)
    ids, n = meta["hadm_id"].to_numpy(), len(meta)
    y_all = meta["label"].to_numpy()
    deg = nodes["degree_tertile"].fillna("isolated").to_numpy()
    src, dst = ei

    rows = []
    for s in seeds:
        for k in range(args.splits):
            run = data / "runs" / args.graph / f"split{k}_seed{s}"
            split = splits[f"split_{k}"].to_numpy()
            test, val = split == "test", split == "val"
            P = {}
            for m in BASE + GNNS:
                d = load_preds(run, m, ids)
                if d is None or d["score"].isna().any():
                    continue
                sc = d["score"].to_numpy(float)
                pr = d["pred"].to_numpy().astype(int)
                if cal != "none":
                    sc = calibrate(sc, y_all, val, cal)
                    pr = (sc >= threshold_for_sensitivity(y_all[val], sc[val])).astype(int)
                P[m] = (sc, pr)
            if "mlp" not in P or "xgb" not in P:
                print(f"seed {s} split {k}: missing MLP or XGBoost predictions, skipped")
                continue
            missing = [m for m in BASE + GNNS if m not in P]
            if missing:
                print(f"seed {s} split {k}: no predictions for {', '.join(missing)}")
            s_ref = P["xgb"][0]
            mismatch = s_ref - neighbor_mean(s_ref, src, dst, w_e, n)
            for m in GNNS:
                if m in P:
                    sc, pg, q = choose_gate(mismatch, P["mlp"][0], P[m][0], y_all, val,
                                            P["mlp"][1], args.tolerance)
                    P[f"{m}+gate"] = (sc, pg, q)
            yt, gt, p_ref = y_all[test], deg[test], P["mlp"][1][test]
            mgt = tertile_groups(mismatch, test)[test]
            for m, v in P.items():
                sc, pr = v[0], v[1]
                r = metrics(yt, sc[test], pr[test], full=False)
                ok = {g: ((gt == g) & (yt == 1)).sum() >= 10 for g in ["low", "high"]}
                rows.append({
                    "seed": s, "split": k, "model": m,
                    "q": v[2] if len(v) > 2 else np.nan,
                    "auroc": r["auroc"], "auprc": r["auprc"], "spec80": r["spec80"],
                    "ppv80": r["ppv80"], "brier": r["brier"],
                    "dg_low": delta(gt, yt, pr[test], p_ref, "low") if ok["low"] else np.nan,
                    "dg_high": delta(gt, yt, pr[test], p_ref, "high") if ok["high"] else np.nan,
                    "dmis_high": delta(mgt, yt, pr[test], p_ref, "high")})

    if not rows:
        raise SystemExit("no runs found; check --seeds and that seeds_run.sh finished")
    R = pd.DataFrame(rows)
    R.to_csv(out / "per_run.csv", index=False)

    def label(m):
        return f"{NAME[m.split('+')[0]]} + gate" if m.endswith("+gate") else NAME[m]

    order = [m for m in BASE + [x for g in GNNS for x in (g, f"{g}+gate")] if m in set(R.model)]
    runs = R.groupby(["seed", "split"]).ngroups
    md = [f"# Seed robustness ({args.graph}, MIMIC-IV, test sets)\n",
          f"Seeds {', '.join(map(str, sorted(R.seed.unique())))} x {args.splits} splits = "
          f"{runs} runs. Calibration: {cal}. Mismatch from XGBoost scores of the same seed. "
          "Δ columns are vs. the MLP of the same seed and split (positive = more missed "
          "readmissions than the MLP). 'Runs > 0' counts runs where low-degree Δg is positive.\n"]

    # ---- 1. headline: mean ± std over every seed x split run
    t = []
    for m in order:
        d = R[R.model == m]
        t.append([label(m)] + [fmt(*ms(d[c])) for c in ["auroc", "auprc", "spec80"]] +
                 [fmt(*ms(d[c]), sign=True) for c in ["dg_low", "dg_high", "dmis_high"]] +
                 ([f"{int((d.dg_low > 0).sum())}/{int(d.dg_low.notna().sum())}"]
                  if m != "mlp" else ["–"]))
    md.append("## All runs (mean ± std over seeds x splits)\n")
    md.append(md_table(["Model", "AUROC", "AUPRC", "Specificity @ 80%", "Low-degree Δg",
                        "High-degree Δg", "High-mismatch Δ", "Runs > 0"], t))

    # ---- 2. per seed: is seed 0 typical?
    S = R.groupby(["model", "seed"]).mean(numeric_only=True).reset_index()
    ss = sorted(R.seed.unique())
    t = []
    for m in order:
        if m in BASE and m != "xgb":
            continue
        d = S[S.model == m].set_index("seed")
        t.append([label(m)] +
                 [fmt(d.loc[x, "auroc"]) if x in d.index else "–" for x in ss] +
                 [fmt(d.loc[x, "dg_low"], sign=True) if x in d.index else "–" for x in ss])
    md.append("\n## Per seed (mean over splits)\n")
    md.append("If seed 0 is typical, its column should sit inside the range of the others.\n")
    md.append(md_table(["Model"] + [f"AUROC seed {x}" for x in ss] +
                       [f"Low-degree Δg seed {x}" for x in ss], t))

    # ---- 3. key comparisons, per seed
    def seed_diff(a, b, col):
        A = R[R.model == a].set_index(["seed", "split"])[col]
        B = R[R.model == b].set_index(["seed", "split"])[col]
        d = (A - B).dropna()
        return d.groupby(level=0).mean(), d

    comps = []
    for m in GNNS:
        comps += [(f"{label(m)} − MLP, AUROC", m, "mlp", "auroc"),
                  (f"XGBoost − {label(m)}, AUPRC", "xgb", m, "auprc"),
                  (f"{label(m)} + gate − {label(m)}, AUROC", f"{m}+gate", m, "auroc"),
                  (f"{label(m)} + gate − {label(m)}, specificity @ 80%", f"{m}+gate", m,
                   "spec80"),
                  (f"Low-degree Δg removed by the gate ({label(m)} − gated)", m, f"{m}+gate",
                   "dg_low")]
    t = []
    present = set(R.model)
    for name, a, b, col in comps:
        if a not in present or b not in present:
            continue
        per_seed, d = seed_diff(a, b, col)
        t.append([name] + [f"{per_seed.get(x, np.nan):+.3f}" for x in ss] +
                 [f"{d.mean():+.3f}", f"{int((d > 0).sum())}/{len(d)}"])
    md.append("\n## Key comparisons (difference, mean over splits for each seed)\n")
    md.append("'Runs > 0' counts seed x split runs where the difference is positive. "
              "For 'Δg removed by the gate', positive = the gate reduced low-degree harm.\n")
    md.append(md_table(["Comparison"] + [f"Seed {x}" for x in ss] + ["All runs", "Runs > 0"],
                       t))
    qs = R[R.model.str.endswith("+gate")].groupby("model")["q"].apply(
        lambda v: ", ".join(f"{x:g}" for x in v))
    md.append("\nGate q per run (seed-major): " +
              "; ".join(f"{label(m)}: {v}" for m, v in qs.items()) + "\n")
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"Wrote {out}/summary.md and per_run.csv")


if __name__ == "__main__":
    main()
