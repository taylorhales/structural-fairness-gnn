"""FairGNN, ported to this project's GCN backbone.

Original paper: E. Dai and S. Wang. "Say No to the Discrimination: Learning Fair Graph Neural
Networks with Limited Sensitive Attribute Information." WSDM 2021.
Original code:  https://github.com/EnyanDai/FairGNN

What is ported: an adversary that tries to recover the sensitive group from the GNN embedding,
trained in alternation with the GNN, plus the covariance penalty between group membership and
predicted risk (authors' default alpha = 10, beta = 1; train.py --fairgnn-*).

Changes from the original: the sensitive group is known for every node here (a structural
group such as low degree, or a demographic attribute with --sens), so the original
sensitive-attribute estimator is not needed; the group enters only the loss, never the inputs.
Backbone is the same 2-layer GCN as our vanilla GCN (width 64), with our class-weighted loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FairGNN(nn.Module):
    """gcn backbone (identical to the baseline) plus an adversary on its embedding."""

    def __init__(self, Net, in_dim, hidden, dropout):
        super().__init__()
        self.gnn = Net("gcn", in_dim, hidden, dropout)
        self.adv = nn.Linear(hidden, 1)


def build(ctx):
    """Model, one-epoch training step, and full-graph predictor for train.py's fit()."""
    args, device, x_t, ei, ew = ctx.args, ctx.device, ctx.x_t, ctx.ei, ctx.ew
    s_t = torch.tensor(ctx.sens, dtype=torch.float32, device=device)
    model = FairGNN(ctx.Net, ctx.X.shape[1], args.hidden, args.dropout).to(device)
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
        loss = ctx.cls_loss(logits) + args.fairgnn_alpha * cov - args.fairgnn_beta * adv_loss
        loss.backward()
        opt_g.step()

        model.adv.requires_grad_(True)
        opt_a.zero_grad()
        a_loss = F.binary_cross_entropy_with_logits(model.adv(h.detach()).squeeze(-1), s_t)
        a_loss.backward()
        opt_a.step()

    predict = lambda: model.gnn(x_t, ei, ew)
    return model, step, predict
