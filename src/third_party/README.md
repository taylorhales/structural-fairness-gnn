# External baselines (not our method)

This folder holds the three published fairness-aware GNNs that we compare against. They are
**ports**: we re-implemented each method from the authors' public code in current
PyTorch / PyTorch Geometric. The original repositories pin PyTorch 1.6/1.7 and DGL 0.4, which
don't run in our environment. No file was copied verbatim. Our own code (cohort, graph
construction, Δg audit, mismatch mechanism, gated fallback, analysis) is in `src/` outside
this folder.

| Method | Paper | Original code | Ported in |
|---|---|---|---|
| DegFairGNN | Z. Liu, T.-K. Nguyen, Y. Fang. *On Generalized Degree Fairness in Graph Neural Networks.* AAAI 2023. | https://github.com/ntkien1904/DegFairGNN | `degfairgnn.py` |
| FairGNN | E. Dai, S. Wang. *Say No to the Discrimination: Learning Fair Graph Neural Networks with Limited Sensitive Attribute Information.* WSDM 2021. | https://github.com/EnyanDai/FairGNN | `fairgnn.py` |
| NIFTY | C. Agarwal, H. Lakkaraju, M. Zitnik. *Towards a Unified Framework for Fair and Stable Graph Representation Learning.* UAI 2021. | https://github.com/chirag126/nifty | `nifty.py` |

**What is shared with our models.** Every baseline uses the same features, splits,
width (64), depth (2), class-weighted loss, optimizer and early stopping as our MLP and GNNs.
`src/train.py` builds the shared tensors and calls `BUILDERS[name](ctx)` from `__init__.py`.

**Changes from the originals**, also described at the top of each file:
- **DegFairGNN:** binary readmission head with our class-weighted loss, instead of
  multi-class cross-entropy. GCN base.
- **FairGNN:** the sensitive group is known for every node, so the original
  sensitive-attribute estimator is dropped. The group enters only the loss.
- **NIFTY:** no model here takes a sensitive attribute as input, so both views are
  perturbations (the stability component). With `train.py --sens-input`, which is the
  papers' original setup, the counterfactual view is restored.

Hyperparameters are the authors' defaults, set in `train.py` (`--degfair-*`, `--fairgnn-*`,
`--nifty-*`).

**Licenses.** Before redistributing these ports beyond this course project, check the license
of each original repository.
