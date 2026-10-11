"""Train baseline models on one split and save test-set predictions.

Usage (from the repo root, after cohort.py and graph.py):
    python src/train.py --demo --graph clinical_k10
    python src/train.py --graph clinical_k1 --split 0 --seed 0 --models mlp,xgb,gcn,sage,gat

Models (all see the same input features; demographics are never inputs):
    mlp   2-layer MLP, the matched no-graph control for the GNNs
    xgb   XGBoost, the tabular baseline used by Tang et al.
    gcn   2-layer GCN (uses edge weights)
    sage  2-layer GraphSAGE, mean aggregation (PyG's SAGEConv ignores edge weights)
    gat   2-layer GAT, 4 heads
The GNNs and the MLP share hidden size, depth, dropout, and the output head, so the
only difference between them is message passing.

Training is full-batch and transductive: all admissions are in the graph, the loss uses
training admissions only, early stopping uses validation AUROC. The decision threshold is
set on validation to reach the target sensitivity (default 80%, as in Tang et al.).

Outputs go to <work_dir>/<demo|full>/runs/<graph>/split<k>_seed<s>/:
    <model>_preds.parquet   hadm_id, split, label, score, pred  (patient-level: keep private)
    run.json                settings, threshold, and validation AUROC per model
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

GNN_MODELS = {"gcn", "sage", "gat"}


# ---------------------------------------------------------------- models

class Net(nn.Module):
    """Two hidden layers plus a linear head. kind='mlp' uses Linear layers;
    otherwise graph convolutions. Everything else is identical."""

    def __init__(self, kind: str, in_dim: int, hidden: int, dropout: float, heads: int = 4):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        if kind == "mlp":
            self.l1, self.l2 = nn.Linear(in_dim, hidden), nn.Linear(hidden, hidden)
        elif kind == "gcn":
            self.l1, self.l2 = GCNConv(in_dim, hidden), GCNConv(hidden, hidden)
        elif kind == "sage":
            self.l1, self.l2 = SAGEConv(in_dim, hidden), SAGEConv(hidden, hidden)
        elif kind == "gat":
            assert hidden % heads == 0
            self.l1 = GATConv(in_dim, hidden // heads, heads=heads)
            self.l2 = GATConv(hidden, hidden // heads, heads=heads)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, 1)

    def _layer(self, layer, x, edge_index, edge_weight):
        if self.kind == "mlp":
            return layer(x)
        if self.kind == "gcn":
            return layer(x, edge_index, edge_weight)
        return layer(x, edge_index)

    def forward(self, x, edge_index=None, edge_weight=None):
        for layer in (self.l1, self.l2):
            x = F.relu(self._layer(layer, x, edge_index, edge_weight))
            x = F.dropout(x, self.dropout, self.training)
        return self.head(x).squeeze(-1)


def safe_auroc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def train_torch(kind, X, y, edge_index, edge_weight, masks, args, device):
    torch.manual_seed(args.seed)
    model = Net(kind, X.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    x_t = torch.tensor(X, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    ei = torch.tensor(edge_index, dtype=torch.long, device=device)
    ew = torch.tensor(edge_weight, device=device)
    tr = torch.tensor(masks["train"], device=device)
    n_pos = y[masks["train"]].sum()
    pos_weight = torch.tensor((masks["train"].sum() - n_pos) / max(n_pos, 1), device=device)

    best = (-1.0, None, 0)                       # (val AUROC, state, epoch)
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x_t, ei, ew)
        loss = F.binary_cross_entropy_with_logits(logits[tr], y_t[tr], pos_weight=pos_weight)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            s = torch.sigmoid(model(x_t, ei, ew)).cpu().numpy()
        val_auc = safe_auroc(y[masks["val"]], s[masks["val"]])
        val_auc = -0.0 if np.isnan(val_auc) else val_auc
        if val_auc > best[0]:
            best = (val_auc, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
        elif epoch - best[2] >= args.patience:
            break

    model.load_state_dict(best[1])
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(x_t, ei, ew)).cpu().numpy()
    return scores, {"best_epoch": best[2], "epochs_run": epoch}


def train_xgb(X, y, masks, args):
    from xgboost import XGBClassifier
    tr, va = masks["train"], masks["val"]
    n_pos = y[tr].sum()
    clf = XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=(tr.sum() - n_pos) / max(n_pos, 1),
                        eval_metric="auc", early_stopping_rounds=30,
                        random_state=args.seed, n_jobs=args.threads)
    clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return clf.predict_proba(X)[:, 1], {"best_iteration": int(clf.best_iteration)}


def threshold_for_sensitivity(y_val, s_val, sensitivity):
    """Highest threshold whose validation sensitivity is at least `sensitivity`."""
    pos = np.sort(s_val[y_val == 1])
    if len(pos) == 0:
        return 0.5
    k = int(np.floor((1 - sensitivity) * len(pos)))   # may leave out at most this many positives
    return float(pos[k])


# ---------------------------------------------------------------- entry point

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--graph", default="clinical_k1", help="folder name under graphs/")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="mlp,xgb,gcn,sage,gat")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--sensitivity", type=float, default=0.8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))

    cfg = yaml.safe_load(open(args.config))
    data_dir = Path(cfg["work_dir"]) / ("demo" if args.demo else "full")
    meta = pd.read_parquet(data_dir / "meta.parquet")
    features = pd.read_parquet(data_dir / "features.parquet")
    splits = pd.read_parquet(data_dir / "splits.parquet")
    edges = np.load(data_dir / "graphs" / args.graph / "edges.npz")
    assert (meta["hadm_id"].values == features["hadm_id"].values).all()
    assert (meta["hadm_id"].values == splits["hadm_id"].values).all()

    split = splits[f"split_{args.split}"].to_numpy()
    masks = {s: split == s for s in ("train", "val", "test")}
    y = meta["label"].to_numpy().astype(np.float32)

    # Inputs: binary features as-is; length of stay log-transformed and standardized
    # with TRAINING statistics only.
    X = features.drop(columns="hadm_id").copy()
    los = np.log1p(X["los_days"].to_numpy())
    mu, sd = los[masks["train"]].mean(), los[masks["train"]].std() or 1.0
    X["los_days"] = (los - mu) / sd
    X = X.to_numpy(dtype=np.float32)

    run_dir = data_dir / "runs" / args.graph / f"split{args.split}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | nodes: {len(y):,} | features: {X.shape[1]} | "
          f"edges: {edges['edge_index'].shape[1] // 2:,} | "
          f"train/val/test: {masks['train'].sum()}/{masks['val'].sum()}/{masks['test'].sum()}")

    run = {"graph": args.graph, "split": args.split, "seed": args.seed,
           "settings": {k: v for k, v in vars(args).items() if k not in ("config",)},
           "device": str(device), "models": {}}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        t0 = time.time()
        if name == "xgb":
            scores, info = train_xgb(X, y, masks, args)
        else:
            scores, info = train_torch(name, X, y, edges["edge_index"], edges["edge_weight"],
                                       masks, args, device)
        thr = threshold_for_sensitivity(y[masks["val"]], scores[masks["val"]], args.sensitivity)
        preds = pd.DataFrame({"hadm_id": meta["hadm_id"].values, "split": split,
                              "label": y.astype(int), "score": scores,
                              "pred": (scores >= thr).astype(int)})
        preds.to_parquet(run_dir / f"{name}_preds.parquet", index=False)
        run["models"][name] = {"threshold": thr,
                               "val_auroc": safe_auroc(y[masks["val"]], scores[masks["val"]]),
                               "test_auroc": safe_auroc(y[masks["test"]], scores[masks["test"]]),
                               "seconds": round(time.time() - t0, 1), **info}
        m = run["models"][name]
        print(f"  {name:5s} val AUROC {m['val_auroc']:.3f} | test AUROC {m['test_auroc']:.3f} "
              f"| threshold {thr:.3f} | {m['seconds']}s")

    json.dump(run, open(run_dir / "run.json", "w"), indent=2, default=str)
    print(f"Saved predictions to {run_dir}")


if __name__ == "__main__":
    main()
