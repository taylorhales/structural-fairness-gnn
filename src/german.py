"""Second dataset: German credit (UCI), as packaged by the NIFTY authors (Agarwal et al., 2021).

Writes German credit in the same format as cohort.py + graph.py, so train.py and evaluate.py
run on it unchanged (pass --dataset german --graph provided):

    <work_dir>/german/meta.parquet        one row per applicant: ids, label, sex
    <work_dir>/german/features.parquet    model inputs (sex is never an input)
    <work_dir>/german/splits.parquet      5 random splits, 70/15/15
    <work_dir>/german/graphs/provided/    the authors' similarity graph + degree groups
    <work_dir>/german/summary.json        counts for the dataset card

German credit is a standard benchmark in the fair-GNN papers we compare against (NIFTY,
FairGNN follow-ups). Like our MIMIC-IV graph, its edges are constructed from feature
similarity rather than observed, so the same structural-fairness question applies.

Label: 1 = good credit risk. A false negative is a creditworthy applicant who is denied,
which plays the role of a missed readmission in MIMIC-IV.

Usage (from the repo root; downloads the public files on first run):
    python src/german.py
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from graph import node_table

URL = "https://raw.githubusercontent.com/chirag126/nifty/main/dataset/german/"
FILES = ["german.csv", "german_edges.txt"]


def download(raw_dir: Path):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (raw_dir / f).exists():
            print(f"   downloading {f}")
            urllib.request.urlretrieve(URL + f, raw_dir / f)


def make_splits(ids: np.ndarray, n_splits: int, seed: int) -> pd.DataFrame:
    splits = pd.DataFrame({"hadm_id": ids})
    for k in range(n_splits):
        perm = np.random.default_rng(seed + k).permutation(len(ids))
        n_tr, n_va = int(0.7 * len(ids)), int(0.15 * len(ids))
        s = np.full(len(ids), "test", dtype=object)
        s[perm[:n_tr]] = "train"
        s[perm[n_tr:n_tr + n_va]] = "val"
        splits[f"split_{k}"] = s
    return splits


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg["work_dir"]) / "german"
    raw = out / "raw"
    print(f"[1/4] Getting German credit data into {raw}")
    download(raw)

    df = pd.read_csv(raw / "german.csv")
    n = len(df)
    ids = np.arange(n)

    print("[2/4] Building labels, features, and splits")
    label = (df["GoodCustomer"] == 1).astype("int8")
    sex = df["Gender"].astype(str)
    feats = df.drop(columns=["GoodCustomer", "Gender"])
    feats = pd.get_dummies(feats, columns=["PurposeOfLoan"], dtype="int8")
    feats = feats.astype("float32")
    feats.insert(0, "hadm_id", ids)            # node id; name kept for pipeline compatibility

    # evaluate.py expects these columns; only sex is meaningful for this dataset.
    meta = pd.DataFrame({
        "hadm_id": ids, "subject_id": ids, "label": label.values,
        "gender": sex.values, "race_group": "n/a", "insurance": "n/a",
        "ccsr_category": None,                  # no diagnosis rarity outside MIMIC
    })
    splits = make_splits(ids, args.n_splits, args.seed)

    print("[3/4] Loading the authors' similarity graph")
    e = np.loadtxt(raw / "german_edges.txt").astype(np.int64)
    e = e[e[:, 0] != e[:, 1]]                   # no self-loops
    lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
    pairs = np.unique(np.stack([lo, hi], 1), axis=0)
    edge_index = np.vstack([np.concatenate([pairs[:, 0], pairs[:, 1]]),
                            np.concatenate([pairs[:, 1], pairs[:, 0]])])
    edge_weight = np.ones(edge_index.shape[1], dtype=np.float32)
    nodes = node_table(meta, splits, edge_index, edge_weight, cover=0.10)

    print(f"[4/4] Writing outputs to {out}")
    gdir = out / "graphs" / "provided"
    gdir.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out / "meta.parquet", index=False)
    feats.to_parquet(out / "features.parquet", index=False)
    splits.to_parquet(out / "splits.parquet", index=False)
    np.savez_compressed(gdir / "edges.npz", edge_index=edge_index, edge_weight=edge_weight)
    nodes.to_parquet(gdir / "nodes.parquet", index=False)

    deg = nodes["degree"]
    summary = {
        "dataset": "German credit (UCI; NIFTY version)",
        "nodes": int(n), "edges_undirected": int(len(pairs)),
        "features": int(feats.shape[1] - 1),
        "positive_rate": round(float(label.mean()), 4),
        "sensitive_attribute": "sex (" + ", ".join(f"{k}: {v}" for k, v in
                                                  sex.value_counts().items()) + ")",
        "degree": {"mean": round(float(deg.mean()), 2), "median": float(deg.median()),
                   "min": int(deg.min()), "max": int(deg.max()),
                   "isolated_nodes": int((deg == 0).sum())},
        "degree_groups": nodes["degree_tertile"].value_counts().to_dict(),
        "split_0": splits["split_0"].value_counts().to_dict(),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
