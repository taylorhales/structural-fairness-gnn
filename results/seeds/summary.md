# Seed robustness (clinical_knn10, MIMIC-IV, test sets)

Seeds 0, 1, 2 x 5 splits = 15 runs. Calibration: platt. Mismatch from XGBoost scores of the same seed. Δ columns are vs. the MLP of the same seed and split (positive = more missed readmissions than the MLP). 'Runs > 0' counts runs where low-degree Δg is positive.

## All runs (mean ± std over seeds x splits)

| Model | AUROC | AUPRC | Specificity @ 80% | Low-degree Δg | High-degree Δg | High-mismatch Δ | Runs > 0 |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.713 ± 0.007 | 0.503 ± 0.016 | 0.444 ± 0.015 | +0.026 ± 0.012 | -0.033 ± 0.016 | -0.005 ± 0.009 | 15/15 |
| MLP | 0.715 ± 0.009 | 0.497 ± 0.011 | 0.451 ± 0.019 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | – |
| XGBoost | 0.726 ± 0.008 | 0.522 ± 0.013 | 0.479 ± 0.022 | +0.003 ± 0.012 | +0.002 ± 0.022 | -0.026 ± 0.013 | 9/15 |
| GCN | 0.725 ± 0.005 | 0.503 ± 0.011 | 0.481 ± 0.010 | +0.009 ± 0.014 | -0.007 ± 0.023 | +0.036 ± 0.015 | 13/15 |
| GCN + gate | 0.719 ± 0.011 | 0.502 ± 0.010 | 0.463 ± 0.028 | +0.002 ± 0.011 | -0.003 ± 0.016 | +0.013 ± 0.013 | 6/15 |
| GraphSAGE | 0.726 ± 0.006 | 0.513 ± 0.012 | 0.477 ± 0.010 | +0.009 ± 0.012 | -0.027 ± 0.022 | +0.025 ± 0.011 | 11/15 |
| GraphSAGE + gate | 0.720 ± 0.011 | 0.504 ± 0.012 | 0.464 ± 0.023 | +0.001 ± 0.008 | -0.010 ± 0.016 | +0.012 ± 0.010 | 7/15 |
| GAT | 0.722 ± 0.006 | 0.502 ± 0.015 | 0.473 ± 0.010 | +0.030 ± 0.020 | -0.053 ± 0.019 | +0.050 ± 0.013 | 13/15 |
| GAT + gate | 0.717 ± 0.010 | 0.498 ± 0.012 | 0.456 ± 0.024 | +0.006 ± 0.011 | -0.015 ± 0.018 | +0.012 ± 0.013 | 6/15 |
| DegFairGNN | 0.721 ± 0.007 | 0.500 ± 0.020 | 0.473 ± 0.017 | +0.031 ± 0.017 | -0.056 ± 0.022 | +0.048 ± 0.011 | 15/15 |
| DegFairGNN + gate | 0.716 ± 0.010 | 0.498 ± 0.011 | 0.456 ± 0.026 | +0.009 ± 0.012 | -0.015 ± 0.019 | +0.012 ± 0.017 | 6/15 |
| FairGNN | 0.671 ± 0.019 | 0.392 ± 0.027 | 0.407 ± 0.029 | +0.045 ± 0.036 | -0.094 ± 0.071 | +0.095 ± 0.031 | 14/15 |
| FairGNN + gate | 0.714 ± 0.009 | 0.497 ± 0.012 | 0.449 ± 0.019 | +0.001 ± 0.005 | -0.001 ± 0.004 | +0.001 ± 0.005 | 1/15 |
| NIFTY | 0.685 ± 0.011 | 0.406 ± 0.012 | 0.413 ± 0.021 | +0.037 ± 0.013 | -0.038 ± 0.025 | +0.068 ± 0.015 | 15/15 |
| NIFTY + gate | 0.714 ± 0.009 | 0.497 ± 0.011 | 0.449 ± 0.019 | +0.001 ± 0.004 | +0.000 ± 0.000 | +0.001 ± 0.004 | 1/15 |


## Per seed (mean over splits)

If seed 0 is typical, its column should sit inside the range of the others.

| Model | AUROC seed 0 | AUROC seed 1 | AUROC seed 2 | Low-degree Δg seed 0 | Low-degree Δg seed 1 | Low-degree Δg seed 2 |
|---|---|---|---|---|---|---|
| XGBoost | 0.726 | 0.726 | 0.725 | -0.001 | +0.001 | +0.010 |
| GCN | 0.725 | 0.725 | 0.726 | +0.011 | +0.006 | +0.009 |
| GCN + gate | 0.720 | 0.720 | 0.717 | +0.004 | -0.001 | +0.003 |
| GraphSAGE | 0.725 | 0.727 | 0.726 | +0.009 | +0.007 | +0.011 |
| GraphSAGE + gate | 0.721 | 0.719 | 0.718 | +0.001 | -0.001 | +0.002 |
| GAT | 0.722 | 0.723 | 0.721 | +0.028 | +0.024 | +0.037 |
| GAT + gate | 0.718 | 0.717 | 0.717 | +0.006 | +0.006 | +0.005 |
| DegFairGNN | 0.723 | 0.718 | 0.722 | +0.029 | +0.033 | +0.031 |
| DegFairGNN + gate | 0.720 | 0.714 | 0.713 | +0.012 | +0.010 | +0.004 |
| FairGNN | 0.683 | 0.674 | 0.655 | +0.024 | +0.046 | +0.065 |
| FairGNN + gate | 0.716 | 0.714 | 0.712 | +0.000 | +0.004 | +0.000 |
| NIFTY | 0.684 | 0.685 | 0.686 | +0.042 | +0.036 | +0.033 |
| NIFTY + gate | 0.716 | 0.714 | 0.712 | +0.000 | +0.003 | +0.000 |


## Key comparisons (difference, mean over splits for each seed)

'Runs > 0' counts seed x split runs where the difference is positive. For 'Δg removed by the gate', positive = the gate reduced low-degree harm.

| Comparison | Seed 0 | Seed 1 | Seed 2 | All runs | Runs > 0 |
|---|---|---|---|---|---|
| GCN − MLP, AUROC | +0.009 | +0.010 | +0.013 | +0.011 | 15/15 |
| XGBoost − GCN, AUPRC | +0.020 | +0.020 | +0.016 | +0.019 | 15/15 |
| GCN + gate − GCN, AUROC | -0.005 | -0.005 | -0.009 | -0.006 | 3/15 |
| GCN + gate − GCN, specificity @ 80% | -0.008 | -0.023 | -0.023 | -0.018 | 3/15 |
| Low-degree Δg removed by the gate (GCN − gated) | +0.007 | +0.007 | +0.006 | +0.006 | 10/15 |
| GraphSAGE − MLP, AUROC | +0.008 | +0.011 | +0.014 | +0.011 | 15/15 |
| XGBoost − GraphSAGE, AUPRC | +0.007 | +0.011 | +0.008 | +0.009 | 11/15 |
| GraphSAGE + gate − GraphSAGE, AUROC | -0.004 | -0.007 | -0.008 | -0.006 | 0/15 |
| GraphSAGE + gate − GraphSAGE, specificity @ 80% | -0.002 | -0.013 | -0.022 | -0.013 | 2/15 |
| Low-degree Δg removed by the gate (GraphSAGE − gated) | +0.008 | +0.008 | +0.009 | +0.008 | 11/15 |
| GAT − MLP, AUROC | +0.006 | +0.008 | +0.009 | +0.007 | 14/15 |
| XGBoost − GAT, AUPRC | +0.021 | +0.018 | +0.020 | +0.020 | 15/15 |
| GAT + gate − GAT, AUROC | -0.005 | -0.006 | -0.005 | -0.005 | 4/15 |
| GAT + gate − GAT, specificity @ 80% | -0.014 | -0.017 | -0.018 | -0.016 | 4/15 |
| Low-degree Δg removed by the gate (GAT − gated) | +0.022 | +0.017 | +0.032 | +0.024 | 13/15 |
| DegFairGNN − MLP, AUROC | +0.006 | +0.003 | +0.010 | +0.006 | 13/15 |
| XGBoost − DegFairGNN, AUPRC | +0.020 | +0.029 | +0.018 | +0.022 | 15/15 |
| DegFairGNN + gate − DegFairGNN, AUROC | -0.003 | -0.004 | -0.009 | -0.005 | 4/15 |
| DegFairGNN + gate − DegFairGNN, specificity @ 80% | -0.004 | -0.021 | -0.027 | -0.017 | 3/15 |
| Low-degree Δg removed by the gate (DegFairGNN − gated) | +0.017 | +0.023 | +0.026 | +0.022 | 15/15 |
| FairGNN − MLP, AUROC | -0.033 | -0.041 | -0.057 | -0.044 | 0/15 |
| XGBoost − FairGNN, AUPRC | +0.116 | +0.128 | +0.148 | +0.130 | 15/15 |
| FairGNN + gate − FairGNN, AUROC | +0.033 | +0.040 | +0.057 | +0.043 | 15/15 |
| FairGNN + gate − FairGNN, specificity @ 80% | +0.022 | +0.038 | +0.066 | +0.042 | 13/15 |
| Low-degree Δg removed by the gate (FairGNN − gated) | +0.024 | +0.042 | +0.065 | +0.044 | 14/15 |
| NIFTY − MLP, AUROC | -0.032 | -0.031 | -0.026 | -0.030 | 0/15 |
| XGBoost − NIFTY, AUPRC | +0.115 | +0.120 | +0.113 | +0.116 | 15/15 |
| NIFTY + gate − NIFTY, AUROC | +0.032 | +0.029 | +0.026 | +0.029 | 15/15 |
| NIFTY + gate − NIFTY, specificity @ 80% | +0.040 | +0.039 | +0.030 | +0.036 | 14/15 |
| Low-degree Δg removed by the gate (NIFTY − gated) | +0.042 | +0.033 | +0.033 | +0.036 | 15/15 |


Gate q per run (seed-major): DegFairGNN + gate: 0.15, 1, 0.3, 0.05, 1, 0.3, 1, 0.8, 1, 1, 0.3, 1, 1, 1, 1; FairGNN + gate: 1, 1, 1, 1, 1, 1, 1, 0.8, 1, 1, 1, 1, 1, 1, 1; GAT + gate: 0.15, 1, 0.3, 0.2, 1, 0.3, 1, 0.3, 1, 1, 0.3, 0.4, 0.8, 0.4, 1; GCN + gate: 0, 1, 0.3, 0, 1, 0.2, 1, 0.3, 0.3, 1, 0.2, 0.4, 0.8, 1, 1; NIFTY + gate: 1, 1, 1, 1, 1, 1, 1, 0.8, 1, 1, 1, 1, 1, 1, 1; GraphSAGE + gate: 0, 0.3, 0.3, 0, 1, 0.3, 1, 0.3, 0.4, 0.4, 0.15, 0.3, 0.8, 0.3, 1
