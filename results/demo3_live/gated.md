# Mismatch-gated fallback (MIMIC-IV, test set, mean ± std over splits)

The gate sends isolated admissions and the top-q share by mismatch to the MLP; q is the smallest value on the grid whose VALIDATION high-mismatch Δ ≤ 0.005. Δ columns are relative to the MLP (positive = more misses than the MLP). XGBoost needs no graph and is the bar to beat.

| Graph | Model | q per split | AUROC: GNN → gated (MLP, XGBoost) | Low-degree Δg: GNN → gated | High-degree Δg: GNN → gated | High-mismatch Δ: GNN → gated |
|---|---|---|---|---|---|---|
| clinical_knn10 | GAT | 0.15/0.4/1/0.15/1 | 0.722 → 0.719 (0.716, 0.726) | +0.028 → +0.006 | -0.048 → -0.016 | +0.046 → +0.009 |
