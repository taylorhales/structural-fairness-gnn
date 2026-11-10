"""Train baseline and mitigation models on one split and save test-set predictions.

Usage (from the repo root, after cohort.py and graph.py):
    python src/train.py --demo --graph clinical_k10
    python src/train.py --graph clinical_k1 --split 0 --seed 0 --models mlp,xgb,gcn,sage,gat
    python src/train.py --graph clinical_knn10 --models mlp,gcn,fairgnn --sens rarity

Models (all see the same input features; demographics are never inputs):
    logreg  vanilla baseline: scikit-learn LogisticRegression, default settings
    mlp   2-layer MLP, the matched no-graph control for the GNNs
    xgb   XGBoost, the tabular baseline used by Tang et al.
    gcn   2-layer GCN (uses edge weights)
    sage  2-layer GraphSAGE, mean aggregation (PyG's SAGEConv ignores edge weights)
    gat   2-layer GAT, 4 heads
The GNNs and the MLP share hidden size, depth, dropout, and the output head, so the
only difference between them is message passing.

Mitigations (ported from the authors' public code to this PyG setup, same width/depth/head):
    degfair  DegFairGNN (Liu et al., AAAI 2023; github.com/ntkien1904/DegFairGNN), GCN base.
             Degree-conditioned debiasing term in each layer, plus a loss that pulls the
             mean output of low- and high-degree training nodes together.
    fairgnn  FairGNN (Dai & Wang, WSDM 2021; github.com/EnyanDai/FairGNN) on the gcn
             backbone. An adversary tries to recover the sensitive group from the embedding,
             plus a covariance penalty between group and predicted risk. The group is
             structural (--sens degree: isolated/low-degree vs. rest; --sens rarity: rare
             principal diagnosis vs. rest). It is known for every node, so the original
             sensitive-attribute estimator is not needed. The group is only used in the loss,
             never as an input.
    nifty    NIFTY (Agarwal et al., UAI 2021; github.com/chirag126/nifty), adapted, on the
             gcn backbone. Spectrally normalized layers; each epoch builds two perturbed
             views (edges dropped, noise on a random subset of features) and trains with a
             siamese similarity loss between views plus the classification loss on both.
             Adaptation: the original flips the sensitive attribute in one view, but no
             sensitive attribute is an input here, so both views are perturbations only.
             With --sens-input (the papers' setup) the counterfactual view is restored.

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
from torch_geometric.utils import dropout_edge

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

    def embed(self, x, edge_index=None, edge_weight=None):
        for layer in (self.l1, self.l2):
            x = F.relu(self._layer(layer, x, edge_index, edge_weight))
            x = F.dropout(x, self.dropout, self.training)
        return x

    def forward(self, x, edge_index=None, edge_weight=None):
        return self.head(self.embed(x, edge_index, edge_weight)).squeeze(-1)


class DegFairLayer(nn.Module):
    """DegFairGNN layer, GCN base: mean aggregation over neighbors and self, plus a
    debiasing term conditioned on node degree. Low-degree nodes (degree < k * mean degree)
    get a learned neighborhood supplement; high-degree nodes get a learned removal.
    Returns the layer output and the two regularizers (L_b, L_film) on `idx` nodes."""

    def __init__(self, in_dim, out_dim, max_degree, dim_d, omega, k):
        super().__init__()
        self.omega, self.k, self.scale = omega, k, dim_d ** 0.5
        self.weight = nn.Linear(in_dim, out_dim)
        self.W_gamma = nn.Parameter(torch.rand(dim_d, out_dim))
        self.W_beta = nn.Parameter(torch.rand(dim_d, out_dim))
        self.b_gamma = nn.Parameter(torch.rand(1, out_dim))
        self.b_beta = nn.Parameter(torch.rand(1, out_dim))
        self.W_add = nn.Linear(out_dim, out_dim, bias=False)
        self.W_rev = nn.Linear(out_dim, out_dim, bias=False)
        # Sinusoidal encoding of the integer degree, 0..max_degree.
        pos = np.arange(max_degree + 1)[:, None]
        pe = pos / np.power(10000, (np.arange(dim_d) - np.arange(dim_d) % 2) / dim_d)
        pe[:, 0::2], pe[:, 1::2] = np.sin(pe[:, 0::2]), np.cos(pe[:, 1::2])
        self.register_buffer("pe", torch.tensor(pe, dtype=torch.float32))

    def forward(self, x, adj, degree, idx):
        h = self.weight(x) * self.scale
        m = self.pe[degree]
        gamma = F.leaky_relu(m @ self.W_gamma + self.b_gamma)
        beta = F.leaky_relu(m @ self.W_beta + self.b_beta)

        d = degree.float().unsqueeze(-1)
        nbr = torch.sparse.mm(adj, h)
        nbr_mean = nbr / d.clamp(min=1)
        b_add = (gamma + 1) * self.W_add(nbr_mean) + beta
        b_rev = (gamma + 1) * self.W_rev(nbr_mean) + beta
        low = (d < self.k * d.mean()).float()

        L_b = ((low * b_add)[idx].norm(dim=1).sum()
               + ((1 - low) * b_rev)[idx].norm(dim=1).sum()) / len(idx)
        L_film = (gamma[idx].norm(dim=1).sum() + beta[idx].norm(dim=1).sum()) / len(idx)

        bias = self.omega * (low * b_add - (1 - low) * b_rev)
        out = (nbr + h + bias) / (d + 1)
        return F.leaky_relu(out), L_b, L_film


class DegFairNet(nn.Module):
    def __init__(self, in_dim, hidden, dropout, max_degree, dim_d, omega, k):
        super().__init__()
        self.dropout = dropout
        self.l1 = DegFairLayer(in_dim, hidden, max_degree, dim_d, omega, k)
        self.l2 = DegFairLayer(hidden, hidden, max_degree, dim_d, omega, k)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, adj, degree, idx):
        reg = 0.0
        for layer in (self.l1, self.l2):
            x, L_b, L_film = layer(x, adj, degree, idx)
            x = F.dropout(x, self.dropout, self.training)
            reg = reg + L_b + L_film
        return self.head(x).squeeze(-1), reg


class FairGNN(nn.Module):
    """gcn backbone (identical to the baseline) plus an adversary on its embedding."""

    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        self.gnn = Net("gcn", in_dim, hidden, dropout)
        self.adv = nn.Linear(hidden, 1)


class Nifty(nn.Module):
    """gcn backbone with spectrally normalized (Lipschitz-bounded) layers and head, plus
    the projector and predictor used for the siamese similarity loss."""

    def __init__(self, in_dim, hidden, dropout, proj_hidden):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.gnn = Net("gcn", in_dim, hidden, dropout)
        # PyG's Linear has its own state_dict handling that breaks spectral_norm's hooks.
        for conv in (self.gnn.l1, self.gnn.l2):
            lin = nn.Linear(conv.lin.in_channels, conv.lin.out_channels, bias=False)
            nn.init.xavier_uniform_(lin.weight)
            conv.lin = sn(lin)
        sn(self.gnn.head)
        self.projection = nn.Sequential(
            sn(nn.Linear(hidden, proj_hidden)), nn.BatchNorm1d(proj_hidden), nn.ReLU(),
            sn(nn.Linear(proj_hidden, hidden)), nn.BatchNorm1d(hidden))
        self.prediction = nn.Sequential(
            sn(nn.Linear(hidden, hidden)), nn.BatchNorm1d(hidden), nn.ReLU(),
            sn(nn.Linear(hidden, hidden)))


def perturb_features(x, p):
    """Add one N(0, 1) draw to a random p-fraction of feature columns."""
    cols = torch.rand(x.shape[1], device=x.device) < p
    x = x.clone()
    x[:, cols] += torch.randn(1, device=x.device)
    return x


def safe_auroc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def fit(model, step, predict, y, masks, args):
    """Run `step()` once per epoch and keep the epoch with the best validation AUROC.
    `predict()` returns logits for every node."""
    best = (-1.0, None, 0)                       # (val AUROC, state, epoch)
    for epoch in range(1, args.epochs + 1):
        model.train()
        step()

        model.eval()
        with torch.no_grad():
            s = torch.sigmoid(predict()).cpu().numpy()
        val_auc = safe_auroc(y[masks["val"]], s[masks["val"]])
        val_auc = -0.0 if np.isnan(val_auc) else val_auc
        if val_auc > best[0]:
            best = (val_auc, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
        elif epoch - best[2] >= args.patience:
            break

    model.load_state_dict(best[1])
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(predict()).cpu().numpy()
    return scores, {"best_epoch": best[2], "epochs_run": epoch}


def train_torch(kind, X, y, edge_index, edge_weight, sens, masks, args, device):
    torch.manual_seed(args.seed)
    x_t = torch.tensor(X, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    ei = torch.tensor(edge_index, dtype=torch.long, device=device)
    ew = torch.tensor(edge_weight, device=device)
    tr = torch.tensor(masks["train"], device=device)
    n_pos = y[masks["train"]].sum()
    pos_weight = torch.tensor((masks["train"].sum() - n_pos) / max(n_pos, 1), device=device)

    def cls_loss(logits):
        return F.binary_cross_entropy_with_logits(logits[tr], y_t[tr], pos_weight=pos_weight)

    if kind == "degfair":
        n = len(y)
        degree = torch.bincount(ei[0], minlength=n)
        adj = torch.sparse_coo_tensor(ei, torch.ones(ei.shape[1], device=device), (n, n))
        idx = torch.nonzero(tr).squeeze(-1)
        train_low = degree[idx] < degree[idx].float().mean()
        model = DegFairNet(X.shape[1], args.hidden, args.dropout, int(degree.max()),
                           args.degfair_dim_d, args.degfair_omega, args.degfair_k).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        def step():
            opt.zero_grad()
            logits, reg = model(x_t, adj, degree, idx)
            # Mean class log-probabilities of low- vs. high-degree training nodes.
            logp = torch.stack([F.logsigmoid(-logits), F.logsigmoid(logits)], 1)[idx]
            sp_loss = (F.mse_loss(logp[train_low].mean(0), logp[~train_low].mean(0))
                       if train_low.any() and (~train_low).any() else 0.0)
            loss = cls_loss(logits) + args.degfair_wf * sp_loss + args.degfair_wb * reg
            loss.backward()
            opt.step()

        predict = lambda: model(x_t, adj, degree, idx)[0]
        return fit(model, step, predict, y, masks, args)

    if kind == "fairgnn":
        s_t = torch.tensor(sens, dtype=torch.float32, device=device)
        model = FairGNN(X.shape[1], args.hidden, args.dropout).to(device)
        opt_g = torch.optim.Adam(model.gnn.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
        opt_a = torch.optim.Adam(model.adv.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)

        def step():
            model.adv.requires_grad_(False)
            opt_g.zero_grad()
            h = model.gnn.embed(x_t, ei, ew)
            logits = model.gnn.head(h).squeeze(-1)
            p = torch.sigmoid(logits)
            cov = torch.abs(torch.mean((s_t - s_t.mean()) * (p - p.mean())))
            adv_loss = F.binary_cross_entropy_with_logits(model.adv(h).squeeze(-1), s_t)
            loss = cls_loss(logits) + args.fairgnn_alpha * cov - args.fairgnn_beta * adv_loss
            loss.backward()
            opt_g.step()

            model.adv.requires_grad_(True)
            opt_a.zero_grad()
            a_loss = F.binary_cross_entropy_with_logits(model.adv(h.detach()).squeeze(-1), s_t)
            a_loss.backward()
            opt_a.step()

        predict = lambda: model.gnn(x_t, ei, ew)
        return fit(model, step, predict, y, masks, args)

    if kind == "nifty":
        model = Nifty(X.shape[1], args.hidden, args.dropout, args.nifty_proj_hidden).to(device)
        g = model.gnn
        opt_sim = torch.optim.Adam(
            [*g.l1.parameters(), *g.l2.parameters(), *model.projection.parameters(),
             *model.prediction.parameters()], lr=args.lr, weight_decay=args.weight_decay)
        opt_cls = torch.optim.Adam(
            [*g.l1.parameters(), *g.l2.parameters(), *g.head.parameters()],
            lr=args.lr, weight_decay=args.weight_decay)
        sim = args.nifty_sim_coeff

        def view(counterfactual=False):
            e, keep = dropout_edge(ei, p=args.nifty_drop_edge)
            x = perturb_features(x_t, args.nifty_drop_feature)
            if counterfactual:
                # NIFTY's counterfactual view: flip the sensitive attribute (last column).
                # perturb_features may have shifted that column, so rebuild it from x_t.
                x = x.clone()
                x[:, -1] = 1.0 - x_t[:, -1]
            return x, e, ew[keep]

        def neg_cos(a, b):
            return -F.cosine_similarity(a[tr], b[tr].detach(), dim=-1).mean()

        def step():
            # Original NIFTY (sensitive attribute is an input): one perturbed view and one
            # counterfactual view. Our adaptation (no sensitive input): two perturbed views.
            v1, v2 = view(), view(counterfactual=args.sens_input)
            opt_sim.zero_grad()
            z1, z2 = g.embed(*v1), g.embed(*v2)
            p1, p2 = model.projection(z1), model.projection(z2)
            h1, h2 = model.prediction(p1), model.prediction(p2)
            (sim * (neg_cos(h1, p2) + neg_cos(h2, p1)) / 2).backward()
            opt_sim.step()

            opt_cls.zero_grad()
            c1, c2 = g(*v1), g(*v2)
            ((1 - sim) * (cls_loss(c1) + cls_loss(c2)) / 2).backward()
            opt_cls.step()

        predict = lambda: g(x_t, ei, ew)
        return fit(model, step, predict, y, masks, args)

    model = Net(kind, X.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def step():
        opt.zero_grad()
        cls_loss(model(x_t, ei, ew)).backward()
        opt.step()

    predict = lambda: model(x_t, ei, ew)
    return fit(model, step, predict, y, masks, args)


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


def train_logreg(X, y, masks, args):
    """Vanilla baseline: scikit-learn LogisticRegression with default settings.

    Only max_iter is raised (default 100 can stop before converging on these features);
    no class weights, no tuning, no early stopping.
    """
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000, random_state=args.seed)
    clf.fit(X[masks["train"]], y[masks["train"]])
    return clf.predict_proba(X)[:, 1], {"n_iter": int(clf.n_iter_[0])}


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
    ap.add_argument("--dataset", default=None,
                    help="other dataset folder under work_dir (e.g. german); default MIMIC")
    ap.add_argument("--graph", default="clinical_k1", help="folder name under graphs/")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="logreg,mlp,xgb,gcn,sage,gat,degfair,fairgnn,nifty")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--sensitivity", type=float, default=0.8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    mit = ap.add_argument_group("mitigations (defaults follow the authors' code)")
    mit.add_argument("--degfair-dim-d", type=int, default=32, help="degree encoding size")
    mit.add_argument("--degfair-omega", type=float, default=0.1, help="debiasing strength")
    mit.add_argument("--degfair-k", type=float, default=1.0,
                     help="low degree = degree < k * mean degree")
    mit.add_argument("--degfair-wf", type=float, default=1e-4, help="fairness loss weight")
    mit.add_argument("--degfair-wb", type=float, default=1e-4, help="regularizer weight")
    mit.add_argument("--sens", default="degree",
                     choices=["degree", "rarity", "gender", "race", "dataset"],
                     help="sensitive group for fairgnn (and nifty's counterfactual with "
                          "--sens-input): degree = isolated/low-degree vs. rest; rarity = rare "
                          "vs. rest; gender = female vs. male; race = non-White vs. White; "
                          "dataset = the benchmark's own sensitive column")
    mit.add_argument("--sens-input", action="store_true",
                     help="paper setup: add the sensitive attribute as an input feature for "
                          "EVERY model, and restore NIFTY's counterfactual view (flips it)")
    ap.add_argument("--tag", default="",
                    help="suffix for the run folder (split<k>_seed<s>_<tag>) so experimental "
                         "runs never overwrite the main results")
    mit.add_argument("--fairgnn-alpha", type=float, default=10.0, help="covariance weight")
    mit.add_argument("--fairgnn-beta", type=float, default=1.0, help="adversary weight")
    mit.add_argument("--nifty-sim-coeff", type=float, default=0.5,
                     help="weight of the similarity loss vs. the classification loss")
    mit.add_argument("--nifty-proj-hidden", type=int, default=16)
    mit.add_argument("--nifty-drop-edge", type=float, default=0.1)
    mit.add_argument("--nifty-drop-feature", type=float, default=0.1)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))

    cfg = yaml.safe_load(open(args.config))
    data_dir = Path(cfg["work_dir"]) / (args.dataset or ("demo" if args.demo else "full"))
    meta = pd.read_parquet(data_dir / "meta.parquet")
    features = pd.read_parquet(data_dir / "features.parquet")
    splits = pd.read_parquet(data_dir / "splits.parquet")
    edges = np.load(data_dir / "graphs" / args.graph / "edges.npz")
    assert (meta["hadm_id"].values == features["hadm_id"].values).all()
    assert (meta["hadm_id"].values == splits["hadm_id"].values).all()

    split = splits[f"split_{args.split}"].to_numpy()
    masks = {s: split == s for s in ("train", "val", "test")}
    y = meta["label"].to_numpy().astype(np.float32)

    nodes = pd.read_parquet(data_dir / "graphs" / args.graph / "nodes.parquet")
    assert (meta["hadm_id"].values == nodes["hadm_id"].values).all()
    if args.sens == "degree":
        sens = nodes["degree_tertile"].isin(["isolated", "low"]).to_numpy()
    elif args.sens == "rarity":
        sens = (nodes[f"rarity_{args.split}"] == "rare").to_numpy()
    elif args.sens == "gender":
        sens = meta["gender"].astype(str).str.upper().isin(["F", "FEMALE"]).to_numpy()
    elif args.sens == "race":
        sens = (meta["race_group"].astype(str) != "White").to_numpy()
    else:  # dataset: the benchmark loader's own binary sensitive column
        if "sensitive" not in meta.columns:
            raise SystemExit("--sens dataset needs a 'sensitive' column (benchmarks.py writes it)")
        sens = meta["sensitive"].to_numpy() == 1
    sens = sens.astype(np.float32)

    # Inputs: binary features as-is; non-binary features (length of stay in MIMIC; age,
    # loan amount, etc. in German credit) are standardized with TRAINING statistics only.
    # Length of stay is log-transformed first. On MIMIC this is identical to before.
    X = features.drop(columns="hadm_id").copy()
    if "los_days" in X.columns:
        X["los_days"] = np.log1p(X["los_days"].to_numpy())
    for c in X.columns:
        v = X[c].to_numpy()
        if not np.isin(np.unique(v), [0.0, 1.0]).all():
            mu, sd = v[masks["train"]].mean(), v[masks["train"]].std() or 1.0
            X[c] = (v - mu) / sd
    X = X.to_numpy(dtype=np.float32)
    if args.sens_input:
        # Paper setup: the sensitive attribute is an input (always the LAST column, which
        # NIFTY's counterfactual view flips).
        X = np.hstack([X, sens[:, None]]).astype(np.float32)

    run_name = f"split{args.split}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    run_dir = data_dir / "runs" / args.graph / run_name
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
        elif name == "logreg":
            scores, info = train_logreg(X, y, masks, args)
        else:
            scores, info = train_torch(name, X, y, edges["edge_index"], edges["edge_weight"],
                                       sens, masks, args, device)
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

    # Training a subset of models (e.g. --models logreg) keeps the other models' entries.
    if (run_dir / "run.json").exists():
        previous = json.load(open(run_dir / "run.json")).get("models", {})
        run["models"] = {**previous, **run["models"]}
    json.dump(run, open(run_dir / "run.json", "w"), indent=2, default=str)
    print(f"Saved predictions to {run_dir}")


if __name__ == "__main__":
    main()
