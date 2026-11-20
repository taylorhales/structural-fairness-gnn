"""Build the admission-similarity graph and the structural groups used in the audit.

Usage (from the repo root, after cohort.py):
    python src/graph.py --demo
    python src/graph.py --source clinical --kappa 1.0              # global threshold
    python src/graph.py --source clinical --construction knn --k 10
    python src/graph.py --source labs --construction knn --k 10 --mutual --unweighted

Graph: each admission is a node. Edge weight w_ij = exp(-d(x_i, x_j)^2 / sigma^2),
Gaussian kernel over Euclidean distance. Two sparsification rules (--construction):
    global  keep the top kappa% of all possible pairs (Tang et al., MM-STGNN). On MIMIC-IV
            this leaves most admissions isolated and a few with thousands of neighbors.
    knn     each admission links to its k nearest neighbors, then edges are made
            undirected. Nobody is isolated; degree still varies (popular nodes are
            chosen by many others). sigma defaults to the median pairwise distance
(the "median heuristic"), which keeps weights in a usable range; --sigma std is the
alternative. Keeping the top kappa% of pairs is unaffected by sigma (it's monotone),
but the weights the GNN sees are.

Edge-feature sources (--source):
    clinical      diagnoses + labs + medications + length of stay (default)
    labs          abnormal-lab flags only
    demographics  age, sex, race group (RQ3 comparison condition only)

Outputs go to <work_dir>/<demo|full>/graphs/<name>/, where <name> is <source>_k<kappa>
(global) or <source>_knn<k> (knn):
    edges.npz       edge_index (2 x E, both directions) and edge_weight
    nodes.parquet   per admission: degree, weighted degree, degree group
                    ('isolated', then low/mid/high tertiles among connected nodes),
                    neighbor homophily, and per split k: n_train_neighbors_k, rarity_k
    summary.json    graph statistics and the stratum counts for the dataset card
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------- edge features

def edge_features(source: str, features: pd.DataFrame, meta: pd.DataFrame) -> np.ndarray:
    if source in ("labs", "diagnoses", "medications"):
        prefix = {"labs": "lab_", "diagnoses": "dx_", "medications": "med_"}[source]
        cols = [c for c in features.columns if c.startswith(prefix)]
        X = features[cols].to_numpy(dtype=np.float32)
    elif source == "clinical":
        cols = [c for c in features.columns if c.startswith(("dx_", "lab_", "med_"))]
        X = features[cols].to_numpy(dtype=np.float32)
        # Length of stay scaled to [0, 1] (capped at 30 days) so it doesn't swamp binaries.
        los = np.clip(features["los_days"].to_numpy(dtype=np.float32) / 30.0, 0, 1)
        X = np.hstack([X, los[:, None]])
    elif source == "demographics":
        age = (meta["age"].to_numpy(dtype=np.float32) - 18) / (91 - 18)
        cats = pd.get_dummies(meta[["gender", "race_group"]].fillna("Missing"), dtype=np.float32)
        X = np.hstack([age[:, None], cats.to_numpy()])
    else:
        raise ValueError(f"Unknown source: {source}")
    return np.ascontiguousarray(X)


# ---------------------------------------------------------------- graph building

def sq_dists(Xa, X, sq_a, sq):
    d = sq_a[:, None] + sq[None, :] - 2.0 * (Xa @ X.T)
    return np.maximum(d, 0.0)


def build_graph(X: np.ndarray, kappa: float, n_sample_pairs: int, block: int, seed: int,
                sigma_rule: str = "median"):
    """Gaussian-kernel graph keeping the top kappa% of all node pairs."""
    n = X.shape[0]
    sq = (X ** 2).sum(1)
    rng = np.random.default_rng(seed)

    # 1) Estimate sigma and the weight threshold from a random sample of pairs.
    m = min(n_sample_pairs, n * (n - 1) // 2)
    i = rng.integers(0, n, m)
    j = rng.integers(0, n, m)
    ok = i != j
    i, j = i[ok], j[ok]
    d_sample = np.sqrt(np.maximum(sq[i] + sq[j] - 2.0 * (X[i] * X[j]).sum(1), 0))
    sigma = float(np.median(d_sample) if sigma_rule == "median" else d_sample.std()) or 1.0
    w_sample = np.exp(-(d_sample ** 2) / sigma ** 2)
    threshold = float(np.quantile(w_sample, 1 - kappa / 100.0))

    # 2) Blockwise pass over the upper triangle, keeping pairs above the threshold.
    rows, cols, wts = [], [], []
    for start in range(0, n, block):
        stop = min(start + block, n)
        w = np.exp(-sq_dists(X[start:stop], X, sq[start:stop], sq) / sigma ** 2)
        r, c = np.nonzero(w >= threshold)
        keep = c > (r + start)                      # upper triangle only, no self-loops
        rows.append(r[keep] + start)
        cols.append(c[keep])
        wts.append(w[r[keep], c[keep]])
    rows, cols, wts = (np.concatenate(a) for a in (rows, cols, wts))

    edge_index = np.vstack([np.concatenate([rows, cols]), np.concatenate([cols, rows])])
    edge_weight = np.concatenate([wts, wts]).astype(np.float32)
    info = {
        "construction": "global",
        "sigma_rule": sigma_rule,
        "sigma": sigma,
        "weight_threshold": threshold,
        "target_density_pct": kappa,
        "actual_density_pct": round(100.0 * len(rows) / max(n * (n - 1) / 2, 1), 4),
    }
    return edge_index, edge_weight, info


def estimate_sigma(X, sq, n_sample_pairs, seed, sigma_rule):
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    m = min(n_sample_pairs, n * (n - 1) // 2)
    i, j = rng.integers(0, n, m), rng.integers(0, n, m)
    ok = i != j
    d = np.sqrt(np.maximum(sq[i[ok]] + sq[j[ok]] - 2.0 * (X[i[ok]] * X[j[ok]]).sum(1), 0))
    return float(np.median(d) if sigma_rule == "median" else d.std()) or 1.0


def build_knn_graph(X: np.ndarray, k: int, n_sample_pairs: int, block: int, seed: int,
                    sigma_rule: str = "median", mutual: bool = False):
    """k-nearest-neighbor graph with Gaussian weights.

    mutual=False: symmetrize by union (i-j kept if either picks the other); nobody is
                  isolated and popular nodes become hubs.
    mutual=True:  keep i-j only if BOTH pick each other; no hubs, but atypical nodes that
                  nobody picks back can end up isolated.
    """
    n = X.shape[0]
    k = min(k, n - 1)
    sq = (X ** 2).sum(1)
    sigma = estimate_sigma(X, sq, n_sample_pairs, seed, sigma_rule)

    src, dst, wts = [], [], []
    for start in range(0, n, block):
        stop = min(start + block, n)
        d2 = sq_dists(X[start:stop], X, sq[start:stop], sq)
        d2[np.arange(stop - start), np.arange(start, stop)] = np.inf     # no self-loops
        nbr = np.argpartition(d2, k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(start, stop), k)
        cols = nbr.ravel()
        src.append(rows)
        dst.append(cols)
        wts.append(np.exp(-d2[rows - start, cols] / sigma ** 2))
    src, dst, wts = (np.concatenate(a) for a in (src, dst, wts))

    # Undirected: keep each pair once (i < j), then mirror. A pair chosen in both
    # directions appears twice; mutual kNN keeps only those.
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    key = lo.astype(np.int64) * n + hi
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    if mutual:
        first = first[count == 2]
    lo, hi, w = lo[first], hi[first], wts[first].astype(np.float32)
    edge_index = np.vstack([np.concatenate([lo, hi]), np.concatenate([hi, lo])])
    edge_weight = np.concatenate([w, w])
    info = {"construction": "mutual_knn" if mutual else "knn", "k": k,
            "sigma_rule": sigma_rule, "sigma": sigma,
            "actual_density_pct": round(100.0 * len(lo) / max(n * (n - 1) / 2, 1), 4)}
    return edge_index, edge_weight, info


# ---------------------------------------------------------------- node-level groups

def rarity_for_split(meta: pd.DataFrame, split: pd.Series, cover: float) -> pd.Series:
    """'rare' = least frequent CCSR categories covering ~`cover` of TRAIN admissions.

    Computed from training admissions only, so test data never shapes the groups.
    Categories that never appear in train are rare. Unmapped principal dx -> 'unmapped'.
    """
    train_cats = meta.loc[split == "train", "ccsr_category"].dropna()
    counts = train_cats.value_counts()
    counts = counts.sort_index().sort_values(kind="stable")      # deterministic tie order
    cum = counts.cumsum() / len(train_cats)
    rare = set(counts.index[cum <= cover])
    cat = meta["ccsr_category"]
    out = np.where(cat.isna(), "unmapped",
                   np.where(cat.isin(rare) | ~cat.isin(counts.index), "rare", "common"))
    return pd.Series(out, index=meta.index)


def node_table(meta, splits, edge_index, edge_weight, cover):
    n = len(meta)
    src, dst = edge_index
    nodes = pd.DataFrame({"hadm_id": meta["hadm_id"].values})
    nodes["degree"] = np.bincount(src, minlength=n)
    nodes["weighted_degree"] = np.bincount(src, weights=edge_weight, minlength=n)
    # Degree groups: isolated nodes form their own group; tertiles of weighted degree are
    # computed among connected nodes only (otherwise a mass of degree-0 nodes would be
    # split arbitrarily across "low" and "mid"). Column keeps the name degree_tertile.
    group = pd.Series("isolated", index=nodes.index, dtype=object)
    connected = nodes["degree"] > 0
    if connected.sum() >= 3:
        wd = nodes.loc[connected, "weighted_degree"]
        group[connected] = pd.qcut(wd.rank(method="first"), 3,
                                   labels=["low", "mid", "high"]).astype(str)
    nodes["degree_tertile"] = group.values

    # Label homophily per node: weighted share of neighbors with the same label.
    # Diagnostic only (uses labels); never a model input.
    y = meta["label"].to_numpy()
    same = (y[src] == y[dst]).astype(float) * edge_weight
    nodes["neighbor_label_homophily"] = np.divide(
        np.bincount(src, weights=same, minlength=n), nodes["weighted_degree"].to_numpy(),
        out=np.full(n, np.nan), where=nodes["weighted_degree"].to_numpy() > 0)

    for col in [c for c in splits.columns if c.startswith("split_")]:
        k = col.split("_")[1]
        is_train = (splits[col].to_numpy() == "train")
        nodes[f"n_train_neighbors_{k}"] = np.bincount(src, weights=is_train[dst].astype(float),
                                                      minlength=n).astype(int)
        nodes[f"rarity_{k}"] = rarity_for_split(meta, splits[col], cover).values
    return nodes


# ---------------------------------------------------------------- summary

def summarize(meta, splits, nodes, edge_index, edge_weight, X, info, args):
    n = len(meta)
    src, dst = edge_index
    upper = src < dst
    y = meta["label"].to_numpy()
    p = y.mean()
    bs = meta["ccsr_body_system"].to_numpy()
    both_mapped = pd.notna(bs[src[upper]]) & pd.notna(bs[dst[upper]])

    # Largest group of admissions with identical edge-feature vectors. These form
    # cliques at weight 1.0 and can absorb much of the edge budget.
    _, dup_counts = np.unique(X, axis=0, return_counts=True)

    # Power check: admissions and positives per degree tertile x rarity cell, split_0 test.
    df = nodes.assign(label=y, split=splits["split_0"].values)
    test = df[df["split"] == "test"]
    cells = (test.groupby(["degree_tertile", "rarity_0"])["label"]
                 .agg(admissions="size", positives="sum").reset_index())

    deg = nodes["degree"]
    return {
        "source": args.source, **info,
        "nodes": int(n), "edges_undirected": int(upper.sum()),
        "degree": {"mean": round(float(deg.mean()), 2), "median": float(deg.median()),
                   "p10": float(deg.quantile(0.1)), "p90": float(deg.quantile(0.9)),
                   "max": int(deg.max()), "isolated_nodes": int((deg == 0).sum())},
        "largest_identical_feature_group": int(dup_counts.max()),
        "edge_label_homophily": round(float((y[src[upper]] == y[dst[upper]]).mean()), 4)
                                 if upper.any() else None,
        "random_baseline_homophily": round(float(p ** 2 + (1 - p) ** 2), 4),
        "edge_same_body_system": round(float((bs[src[upper]][both_mapped] ==
                                              bs[dst[upper]][both_mapped]).mean()), 4)
                                 if both_mapped.any() else None,
        "degree_groups": nodes["degree_tertile"].value_counts().to_dict(),
        "rarity_split_0_all": nodes["rarity_0"].value_counts().to_dict(),
        "split_0_test_cells": cells.to_dict(orient="records"),
    }


# ---------------------------------------------------------------- entry point

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--source", default="clinical",
                    choices=["clinical", "labs", "diagnoses", "medications", "demographics"],
                    help="features that define patient similarity")
    ap.add_argument("--construction", default="global", choices=["global", "knn"])
    ap.add_argument("--kappa", type=float, default=1.0, help="global: keep top kappa%% of pairs")
    ap.add_argument("--k", type=int, default=10, help="knn: neighbors per admission")
    ap.add_argument("--mutual", action="store_true",
                    help="knn: keep an edge only if both admissions pick each other")
    ap.add_argument("--unweighted", action="store_true",
                    help="set every edge weight to 1 instead of the Gaussian similarity")
    ap.add_argument("--sigma", default="median", choices=["median", "std"])
    ap.add_argument("--rare-cover", type=float, default=0.10)
    ap.add_argument("--sample-pairs", type=int, default=200_000)
    ap.add_argument("--block", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data_dir = Path(cfg["work_dir"]) / ("demo" if args.demo else "full")
    meta = pd.read_parquet(data_dir / "meta.parquet")
    features = pd.read_parquet(data_dir / "features.parquet")
    splits = pd.read_parquet(data_dir / "splits.parquet")
    assert (meta["hadm_id"].values == features["hadm_id"].values).all()
    assert (meta["hadm_id"].values == splits["hadm_id"].values).all()

    if args.construction == "knn":
        name, desc = f"{args.source}_knn{args.k}", f"{args.k}-nearest-neighbor"
        if args.mutual:
            name, desc = name + "_mutual", "mutual " + desc
    else:
        if args.mutual:
            raise SystemExit("--mutual only applies to --construction knn")
        name, desc = f"{args.source}_k{args.kappa:g}", f"top {args.kappa:g}% of pairs"
    if args.unweighted:
        name, desc = name + "_unw", desc + ", unweighted"
    # Default names are unchanged, so existing graphs (clinical_knn10, clinical_k1) keep
    # their folders and are never overwritten by the sweep.
    out_dir = data_dir / "graphs" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Building {args.source} graph ({desc}), {len(meta):,} nodes")
    X = edge_features(args.source, features, meta)
    if args.construction == "knn":
        edge_index, edge_weight, info = build_knn_graph(X, args.k, args.sample_pairs,
                                                        args.block, args.seed, args.sigma,
                                                        mutual=args.mutual)
    else:
        edge_index, edge_weight, info = build_graph(X, args.kappa, args.sample_pairs,
                                                    args.block, args.seed, args.sigma)
    if args.unweighted:
        edge_weight = np.ones_like(edge_weight)
    info["weighting"] = "unweighted" if args.unweighted else "gaussian"
    info["graph_name"] = name

    print("[2/3] Computing degree, rarity, and homophily per node")
    nodes = node_table(meta, splits, edge_index, edge_weight, args.rare_cover)

    print(f"[3/3] Writing outputs to {out_dir}")
    np.savez_compressed(out_dir / "edges.npz", edge_index=edge_index, edge_weight=edge_weight)
    nodes.to_parquet(out_dir / "nodes.parquet", index=False)
    summary = summarize(meta, splits, nodes, edge_index, edge_weight, X, info, args)
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
