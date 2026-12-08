"""Fairness-aware GNN baselines ported from the authors' public code (see README.md here).

Each module exposes build(ctx) -> (model, step, predict), which train.py passes to its shared
training loop (fit). ctx carries the tensors and settings train.py already prepared, so the
baselines train under exactly the same data, splits, features, width, depth and early stopping
as our own models.
"""

from .degfairgnn import build as build_degfair
from .fairgnn import build as build_fairgnn
from .nifty import build as build_nifty

BUILDERS = {"degfair": build_degfair, "fairgnn": build_fairgnn, "nifty": build_nifty}
