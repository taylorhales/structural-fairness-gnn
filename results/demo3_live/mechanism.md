# Mechanism: neighborhood mismatch (MIMIC-IV, test sets pooled over splits)

Mismatch = own XGBoost score − neighbors' mean XGBoost score. Shift = GNN score − MLP score. Harmed = readmitted, caught by the MLP, missed by the GNN; helped = the reverse. A negative correlation means admissions that look riskier than their neighbors get pulled down.

| Graph | Model | ρ(mismatch, shift) | Harmed / helped | Mismatch: harmed vs. helped | Nbr readmit rate: harmed vs. caught | Harmed by degree group (iso/low/mid/high) |
|---|---|---|---|---|---|---|
| clinical_knn10 | GAT | -0.400 | 254 / 257 | 0.043 vs. -0.021 | 0.131 vs. 0.357 | 0% / 47% / 36% / 17% |
