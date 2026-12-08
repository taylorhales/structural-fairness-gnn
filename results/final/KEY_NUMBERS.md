# Key numbers for the report

Every number here is read from an aggregate CSV under this folder; the source is named under each heading. Unless noted, MIMIC-IV, baseline graph (kNN, k = 10), test sets. 'Runs' = seed x split runs (3 seeds x 5 splits = 15). Δ values are extra missed readmissions vs. the matched MLP (positive = worse).

## 1. Harm to low-degree patients (source: seeds/per_run.csv)

Runs: 15.

| Model | Low-degree Δg | Runs > 0 | High-degree Δg | High-mismatch Δ |
|---|---|---|---|---|
| Logistic regression | +0.026 ± 0.012 | 15/15 | -0.033 ± 0.016 | -0.005 ± 0.009 |
| XGBoost | +0.003 ± 0.012 | 9/15 | +0.002 ± 0.022 | -0.026 ± 0.013 |
| GCN | +0.009 ± 0.014 | 13/15 | -0.007 ± 0.023 | +0.036 ± 0.015 |
| GraphSAGE | +0.009 ± 0.012 | 11/15 | -0.027 ± 0.022 | +0.025 ± 0.011 |
| GAT | +0.030 ± 0.020 | 13/15 | -0.053 ± 0.019 | +0.050 ± 0.013 |
| DegFairGNN | +0.031 ± 0.017 | 15/15 | -0.056 ± 0.022 | +0.048 ± 0.011 |
| FairGNN | +0.045 ± 0.036 | 14/15 | -0.094 ± 0.071 | +0.095 ± 0.031 |
| NIFTY | +0.037 ± 0.013 | 15/15 | -0.038 ± 0.025 | +0.068 ± 0.015 |

Logistic regression and XGBoost use no graph: their Δg shows how much two unmatched no-graph models can differ, so harm is attributed to the graph only together with the mechanism evidence (section 4).

## 2. Accuracy (source: seeds/per_run.csv)

| Model | AUROC | AUPRC | Specificity @ 80% sens. | Brier |
|---|---|---|---|---|
| Logistic regression | 0.713 ± 0.007 | 0.503 ± 0.016 | 0.444 ± 0.015 | 0.154 ± 0.004 |
| MLP | 0.715 ± 0.009 | 0.497 ± 0.011 | 0.451 ± 0.019 | 0.155 ± 0.004 |
| XGBoost | 0.726 ± 0.008 | 0.522 ± 0.013 | 0.479 ± 0.022 | 0.151 ± 0.005 |
| GCN | 0.725 ± 0.005 | 0.503 ± 0.011 | 0.481 ± 0.010 | 0.153 ± 0.004 |
| GraphSAGE | 0.726 ± 0.006 | 0.513 ± 0.012 | 0.477 ± 0.010 | 0.152 ± 0.004 |
| GAT | 0.722 ± 0.006 | 0.502 ± 0.015 | 0.473 ± 0.010 | 0.153 ± 0.004 |
| DegFairGNN | 0.721 ± 0.007 | 0.500 ± 0.020 | 0.473 ± 0.017 | 0.154 ± 0.004 |
| FairGNN | 0.671 ± 0.019 | 0.392 ± 0.027 | 0.407 ± 0.029 | 0.168 ± 0.007 |
| NIFTY | 0.685 ± 0.011 | 0.406 ± 0.012 | 0.413 ± 0.021 | 0.165 ± 0.005 |

| Comparison | Mean difference | Runs > 0 |
|---|---|---|
| GCN − MLP, AUROC | +0.011 | 15/15 |
| XGBoost − GCN, AUPRC | +0.019 | 15/15 |
| GraphSAGE − MLP, AUROC | +0.011 | 15/15 |
| XGBoost − GraphSAGE, AUPRC | +0.009 | 11/15 |
| GAT − MLP, AUROC | +0.007 | 14/15 |
| XGBoost − GAT, AUPRC | +0.020 | 15/15 |
| DegFairGNN − MLP, AUROC | +0.006 | 13/15 |
| XGBoost − DegFairGNN, AUPRC | +0.022 | 15/15 |
| FairGNN − MLP, AUROC | -0.044 | 0/15 |
| XGBoost − FairGNN, AUPRC | +0.130 | 15/15 |
| NIFTY − MLP, AUROC | -0.030 | 0/15 |
| XGBoost − NIFTY, AUPRC | +0.116 | 15/15 |

## 3. The mismatch-gated fallback (source: seeds/per_run.csv)

| Model | Low-degree Δg: GNN → gated | Δg removed (runs > 0) | AUROC: GNN → gated | Specificity @ 80%: GNN → gated | Gated lower spec. (runs) | q = 1 (runs) |
|---|---|---|---|---|---|---|
| GCN | +0.009 → +0.002 | +0.006 (10/15) | 0.725 → 0.719 | 0.481 → 0.463 | 10/15 | 6/15 |
| GraphSAGE | +0.009 → +0.001 | +0.008 (11/15) | 0.726 → 0.720 | 0.477 → 0.464 | 11/15 | 3/15 |
| GAT | +0.030 → +0.006 | +0.024 (13/15) | 0.722 → 0.717 | 0.473 → 0.456 | 10/15 | 6/15 |
| DegFairGNN | +0.031 → +0.009 | +0.022 (15/15) | 0.721 → 0.716 | 0.473 → 0.456 | 11/15 | 9/15 |
| FairGNN | +0.045 → +0.001 | +0.044 (14/15) | 0.671 → 0.714 | 0.407 → 0.449 | 2/15 | 14/15 |
| NIFTY | +0.037 → +0.001 | +0.036 (15/15) | 0.685 → 0.714 | 0.413 → 0.449 | 1/15 | 14/15 |

q = 1 means the gate used the MLP for everyone in that run.

## 4. Mechanism (sources: mechanism/mechanism.csv, mechanism/groupfree.csv, robustness/*/groupfree.csv; seed 0)

| Model | Harmed / helped | Neighbors' readmission rate: harmed vs. caught | High-mismatch Δ (splits > 0) | Harmed in high-mismatch third |
|---|---|---|---|---|
| GCN | 244 / 232 | 0.137 vs. 0.355 | +0.033 (5/5) | 47% |
| GraphSAGE | 201 / 201 | 0.135 vs. 0.353 | +0.024 (5/5) | 42% |
| GAT | 254 / 257 | 0.131 vs. 0.357 | +0.046 (5/5) | 50% |
| DegFairGNN | 237 / 241 | 0.132 vs. 0.355 | +0.045 (5/5) | 53% |
| FairGNN | 295 / 376 | 0.178 vs. 0.355 | +0.072 (5/5) | 57% |
| NIFTY | 275 / 342 | 0.150 vs. 0.356 | +0.067 (5/5) | 58% |

Across graphs: high-mismatch third harmed in every split for 50 of 54 graph x model pairs (all graphs except the global top-1% graph); correlation of mismatch with score shift negative in 60 of 60 pairs.

High-mismatch Δ on the baseline graph by how mismatch is measured (MLP-based mismatch double-uses the reference model and overstates it):

| Model | XGBoost, calibrated (main) | MLP, calibrated | Logistic regression, calibrated | XGBoost, uncalibrated |
|---|---|---|---|---|
| GCN | +0.033 | +0.065 | +0.040 | +0.033 |
| GraphSAGE | +0.024 | +0.049 | +0.023 | +0.021 |
| GAT | +0.046 | +0.085 | +0.052 | +0.046 |
| DegFairGNN | +0.045 | +0.075 | +0.046 | +0.044 |
| FairGNN | +0.072 | +0.110 | +0.086 | +0.076 |
| NIFTY | +0.067 | +0.102 | +0.081 | +0.072 |

## 5. Why the fairness methods don't help (source: why/q2_mitigations.csv; seed 0)

| Dataset | Method | SP gap change | FNR gap change | Low-degree mean score change | Low-degree Δg: GCN → method | AUROC change |
|---|---|---|---|---|---|---|
| MIMIC-IV | DegFairGNN | -0.095 | -0.067 | -0.018 | +0.011 → +0.029 | -0.002 |
| MIMIC-IV | FairGNN | -0.079 | -0.036 | -0.029 | +0.011 → +0.024 | -0.042 |
| MIMIC-IV | NIFTY | -0.136 | -0.074 | -0.033 | +0.011 → +0.042 | -0.041 |
| German credit | DegFairGNN | -0.008 | -0.065 | +0.034 | -0.044 → -0.008 | -0.009 |
| German credit | FairGNN | +0.058 | +0.082 | -0.023 | -0.044 → -0.102 | -0.081 |
| German credit | NIFTY | +0.106 | +0.101 | -0.001 | -0.044 → -0.100 | -0.061 |
| Credit | DegFairGNN | -0.014 | -0.013 | +0.009 | +0.010 → +0.001 | -0.001 |
| Credit | FairGNN | -0.038 | -0.023 | -0.041 | +0.010 → -0.015 | -0.024 |
| Credit | NIFTY | -0.044 | -0.032 | -0.006 | +0.010 → -0.017 | -0.011 |

## No-graph models across degree groups (source: why/q1_fairness_by_degree.csv; seed 0)

| Dataset | Model | FNR low / mid / high | Base rate low / mid / high |
|---|---|---|---|
| MIMIC-IV | Logistic regression | 0.117 / 0.231 / 0.283 | 0.301 / 0.223 / 0.180 |
| MIMIC-IV | MLP | 0.100 / 0.245 / 0.317 | 0.301 / 0.223 / 0.180 |
| MIMIC-IV | XGBoost | 0.087 / 0.229 / 0.314 | 0.301 / 0.223 / 0.180 |
| German credit | Logistic regression | 0.216 / 0.181 / 0.222 | 0.696 / 0.698 / 0.658 |
| German credit | MLP | 0.215 / 0.212 / 0.224 | 0.696 / 0.698 / 0.658 |
| German credit | XGBoost | 0.221 / 0.193 / 0.274 | 0.696 / 0.698 / 0.658 |
| Credit | Logistic regression | 0.256 / 0.245 / 0.112 | 0.741 / 0.770 / 0.834 |
| Credit | MLP | 0.264 / 0.247 / 0.111 | 0.741 / 0.770 / 0.834 |
| Credit | XGBoost | 0.261 / 0.234 / 0.124 | 0.741 / 0.770 / 0.834 |

## Graph signal (source: why/q3_graph_signal.csv; seed 0)

| Dataset | Same-label edges (chance) | Neighbor-label AUROC | MLP | XGBoost | Best GNN |
|---|---|---|---|---|---|
| MIMIC-IV | 0.714 (0.641) | 0.644 | 0.716 | 0.726 | GCN (0.725) |
| German credit | 0.587 (0.580) | 0.642 | 0.717 | 0.717 | GraphSAGE (0.712) |
| Credit | 0.740 (0.655) | 0.744 | 0.765 | 0.770 | GraphSAGE (0.764) |

## Calibration (sources: robustness/metrics_uncalibrated/metrics.csv, metrics/metrics.csv; seed 0)

Class-weighted training inflates risk scores; Platt scaling on validation fixes calibration without changing rankings.

| Model | ECE: raw → Platt | Brier: raw → Platt |
|---|---|---|
| Logistic regression | 0.017 → 0.021 | 0.154 → 0.154 |
| MLP | 0.224 → 0.019 | 0.210 → 0.155 |
| XGBoost | 0.216 → 0.021 | 0.200 → 0.151 |
| GCN | 0.232 → 0.019 | 0.211 → 0.153 |
| GraphSAGE | 0.231 → 0.018 | 0.211 → 0.152 |
| GAT | 0.220 → 0.019 | 0.207 → 0.154 |
| DegFairGNN | 0.221 → 0.020 | 0.206 → 0.154 |
| FairGNN | 0.270 → 0.026 | 0.249 → 0.166 |
| NIFTY | 0.233 → 0.023 | 0.220 → 0.165 |

## Bootstrap 95% CIs for key differences (source: metrics/differences.csv; seed 0, patient-clustered)

| Comparison | AUROC | AUPRC | Specificity @ 80% |
|---|---|---|---|
| gcn vs mlp | +0.009 [+0.004, +0.013]* | +0.007 [-0.001, +0.016] | +0.027 [+0.003, +0.040]* |
| gcn vs xgb | -0.001 [-0.007, +0.005] | -0.020 [-0.029, -0.010]* | -0.008 [-0.026, +0.011] |
| gcn+gate vs gcn | -0.005 [-0.008, -0.001]* | +0.002 [-0.004, +0.008] | -0.008 [-0.019, +0.007] |
| gcn+gate vs mlp | +0.004 [+0.000, +0.007]* | +0.009 [+0.003, +0.016]* | +0.018 [-0.000, +0.030] |
| gcn+gate vs xgb | -0.006 [-0.011, -0.000]* | -0.018 [-0.026, -0.009]* | -0.017 [-0.034, +0.003] |
| sage vs mlp | +0.008 [+0.004, +0.012]* | +0.020 [+0.013, +0.026]* | +0.021 [+0.000, +0.036]* |
| sage vs xgb | -0.002 [-0.007, +0.005] | -0.007 [-0.016, +0.000] | -0.015 [-0.035, +0.011] |
| sage+gate vs sage | -0.004 [-0.006, -0.001]* | -0.005 [-0.008, -0.000]* | -0.002 [-0.014, +0.006] |
| sage+gate vs mlp | +0.005 [+0.001, +0.008]* | +0.016 [+0.010, +0.021]* | +0.018 [-0.002, +0.027] |
| sage+gate vs xgb | -0.005 [-0.010, -0.000]* | -0.012 [-0.019, -0.004]* | -0.017 [-0.040, +0.006] |
| gat vs mlp | +0.006 [+0.001, +0.010]* | +0.006 [-0.003, +0.015] | +0.025 [-0.003, +0.038] |
| gat vs xgb | -0.004 [-0.010, +0.001] | -0.021 [-0.030, -0.010]* | -0.010 [-0.034, +0.009] |
| gat+gate vs gat | -0.005 [-0.008, -0.001]* | -0.006 [-0.014, +0.001] | -0.014 [-0.024, +0.004] |
| gat+gate vs mlp | +0.001 [-0.002, +0.004] | -0.000 [-0.005, +0.005] | +0.012 [-0.008, +0.022] |
| gat+gate vs xgb | -0.009 [-0.015, -0.004]* | -0.028 [-0.035, -0.020]* | -0.024 [-0.040, -0.003]* |
| degfair vs mlp | +0.006 [+0.002, +0.011]* | +0.007 [-0.002, +0.017] | +0.023 [-0.003, +0.040] |
| degfair vs xgb | -0.004 [-0.010, +0.002] | -0.020 [-0.030, -0.009]* | -0.012 [-0.033, +0.015] |
| degfair+gate vs degfair | -0.003 [-0.006, +0.001] | -0.004 [-0.011, +0.003] | -0.004 [-0.017, +0.010] |
| degfair+gate vs mlp | +0.004 [+0.000, +0.007]* | +0.002 [-0.002, +0.008] | +0.019 [+0.002, +0.030]* |
| degfair+gate vs xgb | -0.006 [-0.012, -0.002]* | -0.025 [-0.033, -0.017]* | -0.016 [-0.031, +0.006] |
| fairgnn vs mlp | -0.033 [-0.041, -0.025]* | -0.088 [-0.099, -0.077]* | -0.022 [-0.051, -0.005]* |
| fairgnn vs xgb | -0.043 [-0.050, -0.036]* | -0.116 [-0.127, -0.104]* | -0.057 [-0.082, -0.033]* |
| nifty vs mlp | -0.032 [-0.039, -0.023]* | -0.088 [-0.099, -0.075]* | -0.040 [-0.069, -0.021]* |
| nifty vs xgb | -0.042 [-0.048, -0.035]* | -0.115 [-0.126, -0.102]* | -0.075 [-0.099, -0.052]* |

* = interval excludes 0.

## Other results (see their own files)

- Baselines with bootstrap CIs over 3 seeds: baselines/main_results.md, baselines/delta_g.md
- Papers' original demographic setup, German credit, Credit: tips/
- Graph-construction sweep (structure, overlap, Δg by construction): sweep/
- Who is harmed (neighbors, body systems, diagnoses): harm/
- Full mechanism, group-free and trade-off tables for all 10 graphs: mechanism/
