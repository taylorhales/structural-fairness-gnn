# Graph-construction sweep (MIMIC-IV)

Baseline: `clinical_knn10`. Each factor changes one construction choice. Low-degree = isolated or bottom tertile of weighted degree among connected admissions.


## Structure: who counts as low-degree?

| Graph | Edges | Median deg. | Max deg. | Isolated | Label homophily (random) | Baseline low-degree still low |
|---|---|---|---|---|---|---|
| clinical_knn5 | 111,067 | 7 | 263 | 0 | 0.717 (0.641) | 90% |
| clinical_knn10 | 222,728 | 13 | 416 | 0 | 0.714 (0.641) | 100% |
| clinical_knn20 | 446,606 | 26 | 691 | 0 | 0.710 (0.641) | 92% |
| clinical_knn50 | 1,118,744 | 66 | 1480 | 0 | 0.706 (0.641) | 90% |
| clinical_knn10_mutual | 24,182 | 1 | 10 | 8,612 | 0.694 (0.641) | 75% |
| clinical_k1 | 3,056,085 | 0 | 3214 | 18,743 | 0.675 (0.641) | 100% |
| clinical_knn10_unw | 222,728 | 13 | 416 | 0 | 0.714 (0.641) | 75% |
| labs_knn10 | 207,893 | 13 | 1792 | 0 | 0.660 (0.641) | 49% |
| diagnoses_knn10 | 227,430 | 14 | 323 | 0 | 0.701 (0.641) | 76% |
| medications_knn10 | 214,070 | 13 | 1138 | 0 | 0.678 (0.641) | 68% |
