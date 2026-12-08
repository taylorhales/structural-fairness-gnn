# Group-free comparison: Δ by mismatch tertile (MIMIC-IV)

Same formula as Δg, but groups are mismatch tertiles (cut on each split's test set), which mean the same thing in every graph. Cells: mean ± std over splits (splits where Δ > 0). 'Harmed in high' = share of harmed patients in the high-mismatch tertile (one third would be chance).

| Graph | Model | Δ isolated | Δ low mismatch | Δ mid | Δ high mismatch | Harmed / helped | Harmed in high |
|---|---|---|---|---|---|---|---|
| clinical_knn10 | GAT | – | -0.097 ± 0.030 (0/5) | 0.006 ± 0.005 (5/5) | 0.046 ± 0.016 (5/5) | 254 / 257 | 52% |
