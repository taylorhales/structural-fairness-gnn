"""NIFTY, ported (and adapted) to this project's GCN backbone.

Original paper: C. Agarwal, H. Lakkaraju and M. Zitnik. "Towards a Unified Framework for Fair
and Stable Graph Representation Learning." UAI 2021.
Original code:  https://github.com/chirag126/nifty

What is ported: spectrally normalized (Lipschitz-bounded) layers and head; each epoch builds
two perturbed views of the graph (edges dropped, noise on a random subset of features) and
trains with a siamese similarity loss between the views plus the classification loss on both
(authors' defaults; train.py --nifty-*).

Adaptation: the original makes one view counterfactual by flipping the sensitive attribute in
the inputs. No model here takes a sensitive attribute as input, so both views are
perturbations only (stability component). With train.py --sens-input (the papers' original
setup) the counterfactual view is restored. Backbone is the same 2-layer GCN as our vanilla
GCN, with our class-weighted loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import dropout_edge


class Nifty(nn.Module):
    """gcn backbone with spectrally normalized (Lipschitz-bounded) layers and head, plus
    the projector and predictor used for the siamese similarity loss."""

    def __init__(self, Net, in_dim, hidden, dropout, proj_hidden):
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


def build(ctx):
    """Model, one-epoch training step, and full-graph predictor for train.py's fit()."""
    args, device, x_t, ei, ew, tr = ctx.args, ctx.device, ctx.x_t, ctx.ei, ctx.ew, ctx.tr
    model = Nifty(ctx.Net, ctx.X.shape[1], args.hidden, args.dropout,
                  args.nifty_proj_hidden).to(device)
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
        ((1 - sim) * (ctx.cls_loss(c1) + ctx.cls_loss(c2)) / 2).backward()
        opt_cls.step()

    predict = lambda: g(x_t, ei, ew)
    return model, step, predict
