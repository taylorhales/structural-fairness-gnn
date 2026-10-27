"""Combine per-split fairness audits into tables and plots.

Usage (from the repo root, after evaluate.py on each split):
    python src/report.py --demo --graph clinical_k10
    python src/report.py --graph clinical_knn10 --seed 0

Looks under <work_dir>/<demo|full>/runs/<graph>/split*_seed<s>/ for *_audit.json
files. A split is used if it has at least one audit. Models that are missing from
some splits are averaged over the splits that have them.

Writes <work_dir>/<demo|full>/runs/<graph>/report_seed<s>/:
    overall.csv      mean ± std AUROC, AUPRC, Brier, ECE, FNR, FPR
    groups.csv       per-group FNR/FPR/AUROC, averaged over splits
    gaps.csv         max-min FNR gap and worst-group FNR per grouping
    delta_g.csv      graph-attributable disparity vs. the matched MLP
    consistency.csv  how many splits have delta_g > 0 / < 0 / = 0
    run_health.csv   best_epoch and epochs_run (flags DegFairGNN stopping at epoch 1-2)
    summary.json     the same numbers, for sharing (aggregate only)
    *.png            AUROC, FNR gaps, and delta_g by degree and by rarity
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

MODEL_ORDER = ("mlp", "xgb", "gcn", "sage", "gat", "degfair", "fairgnn", "nifty")
GNN_MODELS = ("gcn", "sage", "gat", "degfair", "fairgnn", "nifty")
STRUCTURAL = ("degree_tertile", "rarity", "degree_x_rarity")
DEGREE_ORDER = ("isolated", "low", "mid", "high")
RARITY_ORDER = ("common", "rare", "unmapped")


# ---------------------------------------------------------------- loading

def split_num(path):
    return int(re.match(r"split(\d+)_", path.name).group(1))


def load_audits(run_root, seed):
    """[(split, model, audit_dict), ...] from every split*_seed<s> folder."""
    rows = []
    health = []
    dirs = sorted((p for p in run_root.glob(f"split*_seed{seed}") if p.is_dir()),
                  key=split_num)
    for d in dirs:
        audits = sorted(d.glob("*_audit.json"))
        if not audits:
            print(f"  skip {d.name}: no *_audit.json")
            continue
        k = split_num(d)
        run = d / "run.json"
        if run.exists():
            info = json.load(open(run))
            for name, m in info.get("models", {}).items():
                health.append({"split": k, "model": name,
                               "best_epoch": m.get("best_epoch"),
                               "epochs_run": m.get("epochs_run"),
                               "val_auroc": m.get("val_auroc"),
                               "seconds": m.get("seconds")})
        for f in audits:
            a = json.load(open(f))
            rows.append((k, a.get("model") or f.name.replace("_audit.json", ""), a))
    return rows, pd.DataFrame(health)


def overall_rows(audits):
    out = []
    for k, name, a in audits:
        o = a.get("overall") or {}
        out.append({"split": k, "model": name, **{m: o.get(m) for m in
                    ("n", "positives", "auroc", "auprc", "brier", "ece", "fnr", "fpr")}})
    return pd.DataFrame(out)


def group_rows(audits):
    out = []
    for k, name, a in audits:
        for col, groups in (a.get("groups") or {}).items():
            for g, m in groups.items():
                out.append({"split": k, "model": name, "grouping": col, "group": g, **m})
    return pd.DataFrame(out)


def gap_rows(audits):
    out = []
    for k, name, a in audits:
        for col, g in (a.get("gaps") or {}).items():
            out.append({"split": k, "model": name, "grouping": col,
                        "n_eligible": len(g.get("eligible_groups") or []),
                        "fnr_gap": g.get("fnr_gap"),
                        "worst_group_fnr": g.get("worst_group_fnr")})
    return pd.DataFrame(out)


def delta_rows(audits):
    out = []
    for k, name, a in audits:
        for col, groups in (a.get("delta_g") or {}).items():
            for g, m in groups.items():
                out.append({"split": k, "model": name, "grouping": col, "group": g,
                            "delta_g": m.get("delta_g")})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- summaries

def summarize(df, keys, metrics):
    """Mean, std, and count of non-null values for `metrics`, grouped by `keys`."""
    rows = []
    for key, d in df.groupby(list(keys), dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(keys, key))
        rec["n_splits"] = int(d["split"].nunique())
        for m in metrics:
            v = pd.to_numeric(d[m], errors="coerce").dropna()
            rec[f"{m}_n"] = int(len(v))
            rec[f"{m}_mean"] = float(v.mean()) if len(v) else None
            rec[f"{m}_std"] = float(v.std(ddof=1)) if len(v) > 1 else None
        rows.append(rec)
    return pd.DataFrame(rows)


def consistency(delta):
    """How often delta_g is positive (GNN worse than MLP in that group, after
    subtracting the overall GNN-MLP difference), negative, or zero."""
    rows = []
    for key, d in delta.groupby(["model", "grouping", "group"]):
        v = pd.to_numeric(d["delta_g"], errors="coerce").dropna()
        rows.append({"model": key[0], "grouping": key[1], "group": key[2],
                     "n_splits": int(len(v)),
                     "n_positive": int((v > 0).sum()),
                     "n_negative": int((v < 0).sum()),
                     "n_zero": int((v == 0).sum())})
    return pd.DataFrame(rows)


def order_models(df):
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    if "model" in df.columns:
        df = df.assign(_r=df["model"].map(lambda m: rank.get(m, 99))).sort_values("_r")
        return df.drop(columns="_r").reset_index(drop=True)
    return df


# ---------------------------------------------------------------- plots

def _err(std):
    return 0.0 if std is None or (isinstance(std, float) and np.isnan(std)) else std


def plot_auroc(overall, path):
    d = order_models(overall.dropna(subset=["auroc_mean"]))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(d))
    ax.bar(x, d["auroc_mean"], yerr=[_err(s) for s in d["auroc_std"]], capsize=3,
           color="#4C78A8")
    ax.set_xticks(x)
    ax.set_xticklabels(d["model"], rotation=30, ha="right")
    ax.set_ylabel("test AUROC")
    ax.set_ylim(0.5, 1.0)
    ax.set_title(f"Test AUROC (mean ± std, {int(d['n_splits'].max())} splits)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gaps(gaps, path):
    want = gaps[gaps["grouping"].isin(["degree_tertile", "rarity"])].copy()
    models = [m for m in MODEL_ORDER if m in set(want["model"])]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(models))
    width = 0.35
    for i, (col, label, color) in enumerate(
            (("degree_tertile", "degree", "#4C78A8"), ("rarity", "rarity", "#F58518"))):
        sub = want[want["grouping"] == col].set_index("model")
        means = [sub.loc[m, "fnr_gap_mean"] if m in sub.index else np.nan for m in models]
        stds = [_err(sub.loc[m, "fnr_gap_std"]) if m in sub.index else 0 for m in models]
        ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, capsize=3,
               label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("FNR gap (worst − best group)")
    ax.legend(frameon=False)
    n = int(want["n_splits"].max()) if len(want) else 0
    ax.set_title(f"Equal-opportunity FNR gap (mean ± std, {n} splits)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_delta(delta, grouping, group_order, path, title):
    d = delta[delta["grouping"] == grouping].copy()
    if d.empty:
        return
    models = [m for m in GNN_MODELS if m in set(d["model"])]
    groups = [g for g in group_order if g in set(d["group"])]
    if not models or not groups:
        return
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(models))
    width = 0.8 / len(groups)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    for i, g in enumerate(groups):
        sub = d[d["group"] == g].set_index("model")
        means = [sub.loc[m, "delta_g_mean"] if m in sub.index else np.nan for m in models]
        stds = [_err(sub.loc[m, "delta_g_std"]) if m in sub.index else 0 for m in models]
        ax.bar(x + (i - (len(groups) - 1) / 2) * width, means, width, yerr=stds,
               capsize=3, label=g, color=colors[i % len(colors)])
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Δg  (graph-attributable FNR)")
    ax.legend(frameon=False, title=grouping.replace("_", " "))
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- entry point

def fmt(mean, std):
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "n/a"
    if std is None or (isinstance(std, float) and np.isnan(std)):
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {std:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--graph", default="clinical_knn10")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    run_root = Path(cfg["work_dir"]) / ("demo" if args.demo else "full") / "runs" / args.graph
    if not run_root.exists():
        raise FileNotFoundError(f"No runs at {run_root}; train and evaluate first")

    print(f"Reading audits under {run_root}")
    audits, health = load_audits(run_root, args.seed)
    if not audits:
        raise FileNotFoundError(f"No *_audit.json files for seed {args.seed} under {run_root}")
    splits = sorted({k for k, _, _ in audits})
    models = sorted({n for _, n, _ in audits})
    print(f"  {len(splits)} split(s): {splits} | models: {', '.join(models)}")

    overall = summarize(overall_rows(audits), ["model"],
                        ["auroc", "auprc", "brier", "ece", "fnr", "fpr"])
    groups = summarize(group_rows(audits), ["model", "grouping", "group"],
                       ["n", "positives", "fnr", "fpr", "auroc"])
    gaps = summarize(gap_rows(audits), ["model", "grouping"],
                     ["fnr_gap", "worst_group_fnr"])
    raw_delta = delta_rows(audits)
    delta = summarize(raw_delta, ["model", "grouping", "group"], ["delta_g"]) if len(raw_delta) \
        else pd.DataFrame()
    cons = consistency(raw_delta) if len(raw_delta) else pd.DataFrame()

    if len(health):
        early = health[(health["model"] == "degfair") & (health["best_epoch"].fillna(99) <= 2)]
        if len(early):
            print(f"  WARNING: degfair best_epoch is 1 or 2 on splits "
                  f"{sorted(int(s) for s in early['split'])}; lower --lr and rerun those splits")

    out = run_root / f"report_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    order_models(overall).to_csv(out / "overall.csv", index=False)
    groups.to_csv(out / "groups.csv", index=False)
    order_models(gaps).to_csv(out / "gaps.csv", index=False)
    if len(delta):
        order_models(delta).to_csv(out / "delta_g.csv", index=False)
        order_models(cons).to_csv(out / "consistency.csv", index=False)
    if len(health):
        health.sort_values(["split", "model"]).to_csv(out / "run_health.csv", index=False)

    plot_auroc(overall, out / "auroc.png")
    plot_gaps(gaps, out / "fnr_gaps.png")
    if len(delta):
        n = int(delta["n_splits"].max())
        plot_delta(delta, "degree_tertile", DEGREE_ORDER, out / "delta_g_degree.png",
                   f"Δg by degree group (mean ± std, {n} splits; 0 = no extra disparity vs. MLP)")
        plot_delta(delta, "rarity", RARITY_ORDER, out / "delta_g_rarity.png",
                   f"Δg by diagnosis rarity (mean ± std, {n} splits; 0 = no extra disparity vs. MLP)")

    summary = {
        "graph": args.graph, "seed": args.seed, "demo": args.demo,
        "splits": splits, "models": models,
        "overall": order_models(overall).to_dict(orient="records"),
        "gaps": order_models(gaps).to_dict(orient="records"),
        "delta_g": order_models(delta).to_dict(orient="records") if len(delta) else [],
        "consistency": order_models(cons).to_dict(orient="records") if len(cons) else [],
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)

    print()
    ov = order_models(overall).set_index("model")
    gp = gaps.set_index(["model", "grouping"])
    for name in [m for m in MODEL_ORDER if m in ov.index]:
        dgap = gp.loc[(name, "degree_tertile")] if (name, "degree_tertile") in gp.index else None
        rgap = gp.loc[(name, "rarity")] if (name, "rarity") in gp.index else None
        auroc = fmt(ov.loc[name, "auroc_mean"], ov.loc[name, "auroc_std"])
        dtxt = fmt(*((None, None) if dgap is None else (dgap["fnr_gap_mean"], dgap["fnr_gap_std"])))
        rtxt = fmt(*((None, None) if rgap is None else (rgap["fnr_gap_mean"], rgap["fnr_gap_std"])))
        print(f"{name:8s} AUROC {auroc} | degree FNR gap {dtxt} | rarity FNR gap {rtxt}")
    print(f"Wrote tables and plots to {out}")


if __name__ == "__main__":
    main()
