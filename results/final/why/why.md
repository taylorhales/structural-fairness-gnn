# Why the models behave as they do

Structural setup (no demographic inputs), test sets, mean over 5 splits.


## Q1. Are the no-graph models fair across degree groups?

Miss rate (FNR) per degree group. The positive-rate row shows each group's base rate. Gaps are max − min across groups. Logistic regression, MLP and XGBoost use no graph.


### MIMIC-IV

| Model | AUROC | FNR low | FNR mid | FNR high | Degree FNR gap | Degree SP gap | Δg low |
|---|---|---|---|---|---|---|---|
| Positive rate |  | 0.301 | 0.223 | 0.180 |  |  |  |
| Logistic regression | 0.713 | 0.117 | 0.231 | 0.283 | 0.166 ± 0.045 | 0.272 ± 0.026 | – |
| MLP | 0.716 | 0.100 | 0.245 | 0.317 | 0.217 ± 0.044 | 0.359 ± 0.034 | – |
| XGBoost | 0.726 | 0.087 | 0.229 | 0.314 | 0.227 ± 0.054 | 0.369 ± 0.043 | – |
| GCN | 0.725 | 0.113 | 0.233 | 0.317 | 0.204 ± 0.047 | 0.335 ± 0.029 | +0.011 |
| GraphSAGE | 0.725 | 0.108 | 0.253 | 0.290 | 0.182 ± 0.019 | 0.290 ± 0.029 | +0.009 |
| GAT | 0.722 | 0.127 | 0.242 | 0.268 | 0.144 ± 0.046 | 0.244 ± 0.029 | +0.028 |
| DegFairGNN | 0.723 | 0.127 | 0.245 | 0.264 | 0.137 ± 0.039 | 0.239 ± 0.040 | +0.029 |
| FairGNN | 0.683 | 0.105 | 0.212 | 0.273 | 0.168 ± 0.072 | 0.256 ± 0.067 | +0.024 |
| NIFTY | 0.684 | 0.126 | 0.212 | 0.251 | 0.130 ± 0.040 | 0.199 ± 0.019 | +0.042 |


### German credit

| Model | AUROC | FNR low | FNR mid | FNR high | Degree FNR gap | Degree SP gap | Δg low |
|---|---|---|---|---|---|---|---|
| Positive rate |  | 0.696 | 0.698 | 0.658 |  |  |  |
| Logistic regression | 0.710 | 0.216 | 0.181 | 0.222 | 0.069 ± 0.027 | 0.115 ± 0.073 | – |
| MLP | 0.717 | 0.215 | 0.212 | 0.224 | 0.082 ± 0.052 | 0.119 ± 0.063 | – |
| XGBoost | 0.717 | 0.221 | 0.193 | 0.274 | 0.118 ± 0.050 | 0.112 ± 0.042 | – |
| GCN | 0.671 | 0.170 | 0.174 | 0.304 | 0.169 ± 0.102 | 0.154 ± 0.074 | -0.044 |
| GraphSAGE | 0.712 | 0.222 | 0.167 | 0.246 | 0.134 ± 0.081 | 0.162 ± 0.075 | +0.008 |
| GAT | 0.673 | 0.230 | 0.197 | 0.217 | 0.099 ± 0.017 | 0.134 ± 0.065 | +0.011 |
| DegFairGNN | 0.662 | 0.220 | 0.209 | 0.256 | 0.103 ± 0.024 | 0.145 ± 0.039 | -0.008 |
| FairGNN | 0.589 | 0.146 | 0.237 | 0.378 | 0.250 ± 0.107 | 0.211 ± 0.130 | -0.102 |
| NIFTY | 0.609 | 0.114 | 0.187 | 0.357 | 0.270 ± 0.067 | 0.259 ± 0.048 | -0.100 |


### Credit

| Model | AUROC | FNR low | FNR mid | FNR high | Degree FNR gap | Degree SP gap | Δg low |
|---|---|---|---|---|---|---|---|
| Positive rate |  | 0.741 | 0.770 | 0.834 |  |  |  |
| Logistic regression | 0.745 | 0.256 | 0.245 | 0.112 | 0.148 ± 0.014 | 0.214 ± 0.012 | – |
| MLP | 0.765 | 0.264 | 0.247 | 0.111 | 0.155 ± 0.014 | 0.224 ± 0.010 | – |
| XGBoost | 0.770 | 0.261 | 0.234 | 0.124 | 0.136 ± 0.015 | 0.204 ± 0.011 | – |
| GCN | 0.758 | 0.274 | 0.244 | 0.105 | 0.169 ± 0.020 | 0.240 ± 0.014 | +0.010 |
| GraphSAGE | 0.764 | 0.269 | 0.242 | 0.108 | 0.161 ± 0.019 | 0.233 ± 0.014 | +0.006 |
| GAT | 0.757 | 0.269 | 0.244 | 0.109 | 0.160 ± 0.014 | 0.231 ± 0.006 | +0.005 |
| DegFairGNN | 0.757 | 0.263 | 0.246 | 0.108 | 0.156 ± 0.015 | 0.226 ± 0.014 | +0.001 |
| FairGNN | 0.734 | 0.247 | 0.256 | 0.113 | 0.146 ± 0.011 | 0.202 ± 0.008 | -0.015 |
| NIFTY | 0.747 | 0.244 | 0.250 | 0.118 | 0.137 ± 0.015 | 0.196 ± 0.019 | -0.017 |


## Q2. Why don't the fairness methods reduce the disparity?

Each mitigation vs. its GCN backbone. Score gap = max − min of the degree groups' mean predicted risk. Changes are mitigation minus GCN.

| Dataset | Method | Base rate low / high | Score gap: GCN → method | Low-degree mean score Δ | SP gap Δ | FNR gap Δ | Δg low: GCN → method | AUROC Δ |
|---|---|---|---|---|---|---|---|---|
| MIMIC-IV | DegFairGNN | 0.301 / 0.180 | 0.130 → 0.108 | -0.018 | -0.095 | -0.067 | +0.011 → +0.029 | -0.002 |
| MIMIC-IV | FairGNN | 0.301 / 0.180 | 0.130 → 0.008 | -0.029 | -0.079 | -0.036 | +0.011 → +0.024 | -0.042 |
| MIMIC-IV | NIFTY | 0.301 / 0.180 | 0.130 → 0.066 | -0.033 | -0.136 | -0.074 | +0.011 → +0.042 | -0.041 |
| German credit | DegFairGNN | 0.696 / 0.658 | 0.058 → 0.068 | +0.034 | -0.008 | -0.065 | -0.044 → -0.008 | -0.009 |
| German credit | FairGNN | 0.696 / 0.658 | 0.058 → 0.009 | -0.023 | +0.058 | +0.082 | -0.044 → -0.102 | -0.081 |
| German credit | NIFTY | 0.696 / 0.658 | 0.058 → 0.009 | -0.001 | +0.106 | +0.101 | -0.044 → -0.100 | -0.061 |
| Credit | DegFairGNN | 0.741 / 0.834 | 0.104 → 0.095 | +0.009 | -0.014 | -0.013 | +0.010 → +0.001 | -0.001 |
| Credit | FairGNN | 0.741 / 0.834 | 0.104 → 0.067 | -0.041 | -0.038 | -0.023 | +0.010 → -0.015 | -0.024 |
| Credit | NIFTY | 0.741 / 0.834 | 0.104 → 0.086 | -0.006 | -0.044 | -0.032 | +0.010 → -0.017 | -0.011 |


**What each method optimizes (our adaptation):**

- **DegFairGNN:** Debiases representations so low- and high-degree nodes are treated alike (degree-specific modulation plus a fairness loss on the two groups)
- **FairGNN:** An adversary tries to predict the sensitive group (here: low degree) from the representation; a covariance penalty decouples predictions from the group
- **NIFTY:** Stability: predictions should not change under perturbed graph/feature views (no group targeted in our adaptation)


## Q3. Why doesn't the graph improve accuracy?

Homophily: share of edges joining two admissions with the same label (random = expected by chance). Neighbor-label AUROC: how well the neighbors' average training label alone predicts a test admission's label (0.5 = no information).

| Dataset | Label homophily (random) | Neighbor-label AUROC | MLP AUROC | XGBoost AUROC | Best GNN (AUROC) |
|---|---|---|---|---|---|
| MIMIC-IV | 0.714 (0.641) | 0.644 ± 0.010 | 0.716 | 0.726 | GCN (0.725) |
| German credit | 0.587 (0.580) | 0.642 ± 0.014 | 0.717 | 0.717 | GraphSAGE (0.712) |
| Credit | 0.740 (0.655) | 0.744 ± 0.004 | 0.765 | 0.770 | GraphSAGE (0.764) |


**Mean GNN − MLP predicted score by degree group** (negative = the graph pulls that group's risk down):


| Dataset | Model | isolated | low | mid | high |
|---|---|---|---|---|---|
| MIMIC-IV | GCN | – | -0.011 | +0.017 | +0.018 |
| MIMIC-IV | GraphSAGE | – | -0.004 | +0.004 | +0.021 |
| MIMIC-IV | GAT | – | -0.026 | -0.005 | +0.021 |
| MIMIC-IV | DegFairGNN | – | -0.029 | -0.003 | +0.023 |
| MIMIC-IV | FairGNN | – | -0.040 | +0.068 | +0.111 |
| MIMIC-IV | NIFTY | – | -0.044 | +0.025 | +0.049 |
| German credit | GCN | – | -0.030 | -0.077 | -0.059 |
| German credit | GraphSAGE | – | +0.033 | +0.011 | -0.006 |
| German credit | GAT | – | +0.021 | -0.022 | +0.006 |
| German credit | DegFairGNN | – | +0.004 | -0.061 | -0.035 |
| German credit | FairGNN | – | -0.053 | -0.088 | -0.040 |
| German credit | NIFTY | – | -0.031 | -0.066 | -0.019 |
| Credit | GCN | – | -0.009 | -0.001 | -0.002 |
| Credit | GraphSAGE | – | -0.003 | +0.002 | +0.003 |
| Credit | GAT | – | +0.001 | -0.003 | -0.004 |
| Credit | DegFairGNN | – | -0.000 | -0.004 | -0.001 |
| Credit | FairGNN | – | -0.051 | -0.093 | -0.090 |
| Credit | NIFTY | – | -0.016 | -0.038 | -0.026 |
