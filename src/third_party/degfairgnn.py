"""DegFairGNN, ported to PyTorch Geometric tensors (GCN base).

Original paper: Z. Liu, T.-K. Nguyen and Y. Fang. "On Generalized Degree Fairness in Graph
Neural Networks." AAAI 2023.
Original code:  https://github.com/ntkien1904/DegFairGNN

What is ported: the degree-conditioned debiasing layer (sinusoidal degree encoding, FiLM
scaling/shifting, neighborhood supplement for low-degree nodes and removal for high-degree
nodes), its two regularizers (L_b, L_film), and the loss that pulls the mean output of low- and
high-degree training nodes together. Authors' default hyperparameters (train.py --degfair-*).

Changes from the original: rewritten for current PyTorch (the original pins PyTorch 1.x);
binary readmission head with our class-weighted loss instead of multi-class cross-entropy;
same width (64), depth (2) and early stopping as every other model in this project.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def build(ctx):
    """Model, one-epoch training step, and full-graph predictor for train.py's fit()."""
    args, device, ei, tr, x_t = ctx.args, ctx.device, ctx.ei, ctx.tr, ctx.x_t
    n = len(ctx.y)
    degree = torch.bincount(ei[0], minlength=n)
    adj = torch.sparse_coo_tensor(ei, torch.ones(ei.shape[1], device=device), (n, n))
    idx = torch.nonzero(tr).squeeze(-1)
    train_low = degree[idx] < degree[idx].float().mean()
    model = DegFairNet(ctx.X.shape[1], args.hidden, args.dropout, int(degree.max()),
                       args.degfair_dim_d, args.degfair_omega, args.degfair_k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def step():
        opt.zero_grad()
        logits, reg = model(x_t, adj, degree, idx)
        # Mean class log-probabilities of low- vs. high-degree training nodes.
        logp = torch.stack([F.logsigmoid(-logits), F.logsigmoid(logits)], 1)[idx]
        sp_loss = (F.mse_loss(logp[train_low].mean(0), logp[~train_low].mean(0))
                   if train_low.any() and (~train_low).any() else 0.0)
        loss = ctx.cls_loss(logits) + args.degfair_wf * sp_loss + args.degfair_wb * reg
        loss.backward()
        opt.step()

    predict = lambda: model(x_t, adj, degree, idx)[0]
    return model, step, predict
