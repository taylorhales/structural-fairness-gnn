"""Shared helpers for mechanism.py and why_analysis.py (no PyTorch needed)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

NAME = {"logreg": "Logistic regression", "mlp": "MLP", "xgb": "XGBoost", "gcn": "GCN",
        "sage": "GraphSAGE", "gat": "GAT", "degfair": "DegFairGNN", "fairgnn": "FairGNN",
        "nifty": "NIFTY", "gated": "Gated fallback"}
GNNS = ["gcn", "sage", "gat", "degfair", "fairgnn", "nifty"]


def load_graph(data: Path, graph: str):
    """Meta, splits, degree groups, and edges, all aligned to meta's row order."""
    meta = pd.read_parquet(data / "meta.parquet")
    splits = pd.read_parquet(data / "splits.parquet")
    nodes = pd.read_parquet(data / "graphs" / graph / "nodes.parquet")
    assert (meta["hadm_id"].values == splits["hadm_id"].values).all()
    nodes = nodes.set_index("hadm_id").reindex(meta["hadm_id"]).reset_index()
    e = np.load(data / "graphs" / graph / "edges.npz")
    return meta, splits, nodes, e["edge_index"], e["edge_weight"].astype(float)


def load_preds(run_dir: Path, model: str, ids: np.ndarray):
    """A model's saved predictions, aligned to meta's row order, or None if missing."""
    f = run_dir / f"{model}_preds.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f).set_index("hadm_id").reindex(ids)
    return d


def neighbor_mean(values, src, dst, w, n):
    """Edge-weighted mean of `values` over each node's neighbors (NaN values skipped)."""
    v = values[dst]
    ok = ~np.isnan(v)
    num = np.bincount(src[ok], weights=(w[ok] * v[ok]), minlength=n)
    den = np.bincount(src[ok], weights=w[ok], minlength=n)
    return np.divide(num, den, out=np.full(n, np.nan), where=den > 0)


def fnr(y, pred):
    pos = y == 1
    return float((pred[pos] == 0).mean()) if pos.any() else np.nan


def delta(groups, y, pred_model, pred_ref, g):
    """Graph-attributable disparity for group g: (FNR_m,g - FNR_ref,g) - (FNR_m - FNR_ref)."""
    in_g = groups == g
    return ((fnr(y[in_g], pred_model[in_g]) - fnr(y[in_g], pred_ref[in_g]))
            - (fnr(y, pred_model) - fnr(y, pred_ref)))


def threshold_for_sensitivity(y, s, sensitivity=0.8):
    """Same rule as train.py: highest threshold reaching the target sensitivity."""
    pos = np.sort(s[y == 1])
    if len(pos) == 0:
        return 0.5
    return float(pos[int(np.floor((1 - sensitivity) * len(pos)))])


def auroc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def ms(values):
    v = np.array([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(m, s=None, d=3, sign=False):
    if m is None or np.isnan(m):
        return "–"
    f = f"{m:+.{d}f}" if sign else f"{m:.{d}f}"
    return f if s is None or np.isnan(s) else f"{f} ± {s:.{d}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def load_audits(run_root: Path, model: str, n_splits=5, seed=0):
    out = []
    for k in range(n_splits):
        f = run_root / f"split{k}_seed{seed}" / f"{model}_audit.json"
        if f.exists():
            out.append(json.load(open(f)))
    return out


def calibrate(scores, y, fit_mask, method="none"):
    """Recalibrate risk scores, fitted on `fit_mask` rows (validation) and applied to all.

    platt: logistic regression on logit(score); strictly increasing, so rankings and the
           set flagged at a sensitivity-based threshold are unchanged.
    isotonic: monotone step function; can create ties, so the flagged set can shift a little.
    """
    if method == "none":
        return scores
    s = np.clip(scores.astype(float), 1e-6, 1 - 1e-6)
    if method == "platt":
        from sklearn.linear_model import LogisticRegression
        z = np.log(s / (1 - s)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[fit_mask], y[fit_mask])
        return lr.predict_proba(z)[:, 1]
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(s[fit_mask], y[fit_mask])
        return iso.predict(s)
    raise ValueError(method)
