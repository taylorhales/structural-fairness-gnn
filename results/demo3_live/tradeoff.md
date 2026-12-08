# Accuracy-harm trade-off of the gate (MIMIC-IV, test set, mean over splits)

Mismatch from XGBoost scores. Each cell: AUROC / high-mismatch Δ vs. the MLP (positive = more misses than the MLP) when the top-q share by mismatch, plus isolated admissions, go to the MLP. q = 1 is the MLP alone. This is descriptive: q is not chosen on the test set.

| Graph | Model | q = 0 | q = 0.1 | q = 0.2 | q = 0.3 | q = 0.5 | q = 1 | XGBoost AUROC |
|---|---|---|---|---|---|---|---|---|
| clinical_knn10 | GAT | 0.722 / +0.046 | 0.722 / +0.038 | 0.721 / +0.025 | 0.721 / +0.013 | 0.718 / +0.014 | 0.716 / +0.000 | 0.726 |
