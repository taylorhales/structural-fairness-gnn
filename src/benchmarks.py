"""More datasets: Bail and Credit defaulter, as packaged by the NIFTY authors (Agarwal et al.,
UAI 2021). Same output format as german.py, so train.py and evaluate.py run on them with
--dataset bail|credit --graph provided.

    bail    18,876 defendants; label 1 = rearrested (RECID); sensitive attribute: race
            (non-White vs. White, written to meta.race_group)
    credit  30,000 credit-card clients; label 1 = no default next month; sensitive
            attribute: the authors' binary age group (written to meta.age_group)

Both graphs were built by the authors from feature similarity, like our MIMIC-IV graph. The
binary sensitive attribute is also written to meta.sensitive for train.py --sens dataset.
It is never a model input unless train.py is run with --sens-input (the papers' setup).

Usage (from the repo root; downloads the public files on first run):
    python src/benchmarks.py --name bail
    python src/benchmarks.py --name credit
"""

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from graph import node_table

URL = "https://raw.githubusercontent.com/chirag126/nifty/main/dataset/"

DATASETS = {
    "bail": {
        "files": ["bail.csv", "bail_edges.txt"],
        "label": lambda d: (d["RECID"] == 1),
        "sensitive": lambda d: (d["WHITE"] == 0),          # 1 = non-White
        "group_col": "race_group",
        "group_names": {1: "Non-White", 0: "White"},
        "drop": ["RECID", "WHITE", "TIME"],
        "label_desc": "rearrested (RECID = 1)",
    },
    "credit": {
        "files": ["credit.csv", "credit_edges.txt.zip"],
        "label": lambda d: (d["NoDefaultNextMonth"] == 1),
        "sensitive": lambda d: (d["Age"] == 1),
        "group_col": "age_group",
        "group_names": {1: "Age group 1", 0: "Age group 0"},
        "drop": ["NoDefaultNextMonth", "Age", "Single"],   # NIFTY also drops Single
        "label_desc": "no default next month",
    },
}


def download(name: str, raw_dir: Path):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for f in DATASETS[name]["files"]:
        if not (raw_dir / f).exists():
            print(f"   downloading {f}")
            urllib.request.urlretrieve(f"{URL}{name}/{f}", raw_dir / f)
    z = raw_dir / f"{name}_edges.txt.zip"
    if z.exists() and not (raw_dir / f"{name}_edges.txt").exists():
        with zipfile.ZipFile(z) as zf:
            zf.extract(f"{name}_edges.txt", raw_dir)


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
    ap.add_argument("--name", required=True, choices=sorted(DATASETS))
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    spec = DATASETS[args.name]

    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg["work_dir"]) / args.name
    raw = out / "raw"
    print(f"[1/4] Getting {args.name} into {raw}")
    download(args.name, raw)

    df = pd.read_csv(raw / f"{args.name}.csv")
    n = len(df)
    ids = np.arange(n)

    print("[2/4] Building labels, features, and splits")
    label = spec["label"](df).astype("int8").to_numpy()
    sensitive = spec["sensitive"](df).astype("int8").to_numpy()
    feats = df.drop(columns=spec["drop"]).astype("float32")
    feats.insert(0, "hadm_id", ids)            # node id; name kept for pipeline compatibility

    meta = pd.DataFrame({"hadm_id": ids, "subject_id": ids, "label": label,
                         "sensitive": sensitive, "ccsr_category": None})
    meta[spec["group_col"]] = pd.Series(sensitive).map(spec["group_names"]).values
    splits = make_splits(ids, args.n_splits, args.seed)

    print("[3/4] Loading the authors' similarity graph")
    e = np.loadtxt(raw / f"{args.name}_edges.txt").astype(np.int64)
    e = e[e[:, 0] != e[:, 1]]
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

    # Graph diagnostics: is this graph as clustered as MIMIC-IV's global graph?
    deg = nodes["degree"]
    top1 = deg.sort_values(ascending=False).iloc[: max(1, n // 100)].sum()
    by_group = (pd.DataFrame({"g": nodes["degree_tertile"], "y": label})
                .groupby("g")["y"].mean().round(4).to_dict())
    summary = {
        "dataset": f"{args.name} (NIFTY version)", "nodes": int(n),
        "edges_undirected": int(len(pairs)), "features": int(feats.shape[1] - 1),
        "label": spec["label_desc"], "positive_rate": round(float(label.mean()), 4),
        "sensitive_attribute": meta[spec["group_col"]].value_counts().to_dict(),
        "degree": {"mean": round(float(deg.mean()), 2), "median": float(deg.median()),
                   "p90": float(deg.quantile(0.9)), "max": int(deg.max()),
                   "isolated_nodes": int((deg == 0).sum()),
                   "share_of_edges_on_top_1pct_nodes": round(float(top1 / deg.sum()), 4)},
        "positive_rate_by_degree_group": by_group,
        "split_0": splits["split_0"].value_counts().to_dict(),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
