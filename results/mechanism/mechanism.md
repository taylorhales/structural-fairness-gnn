# Mechanism: neighborhood mismatch (MIMIC-IV, test sets pooled over splits)

Mismatch = own MLP score − neighbors' mean MLP score. Shift = GNN score − MLP score. Harmed = readmitted, caught by the MLP, missed by the GNN; helped = the reverse. A negative correlation means admissions that look riskier than their neighbors get pulled down.

| Graph | Model | ρ(mismatch, shift) | Harmed / helped | Mismatch: harmed vs. helped | Nbr readmit rate: harmed vs. caught | Harmed by degree group (iso/low/mid/high) |
|---|---|---|---|---|---|---|
| clinical_knn10 | GCN | -0.610 | 244 / 232 | 0.082 vs. -0.073 | 0.137 vs. 0.355 | 0% / 40% / 32% / 29% |
| clinical_knn10 | GraphSAGE | -0.425 | 201 / 201 | 0.062 vs. -0.065 | 0.135 vs. 0.353 | 0% / 38% / 39% / 23% |
| clinical_knn10 | GAT | -0.629 | 254 / 257 | 0.092 vs. -0.077 | 0.131 vs. 0.357 | 0% / 47% / 36% / 17% |
| clinical_knn10 | DegFairGNN | -0.662 | 237 / 241 | 0.094 vs. -0.076 | 0.132 vs. 0.355 | 0% / 48% / 35% / 16% |
| clinical_knn10 | FairGNN | -0.659 | 295 / 376 | 0.129 vs. -0.062 | 0.178 vs. 0.355 | 0% / 39% / 34% / 27% |
| clinical_knn10 | NIFTY | -0.789 | 275 / 342 | 0.127 vs. -0.064 | 0.150 vs. 0.356 | 0% / 46% / 33% / 21% |
| clinical_knn5 | GCN | -0.626 | 249 / 216 | 0.082 vs. -0.082 | 0.116 vs. 0.354 | 0% / 40% / 32% / 28% |
| clinical_knn5 | GraphSAGE | -0.491 | 213 / 213 | 0.062 vs. -0.073 | 0.114 vs. 0.352 | 0% / 41% / 33% / 26% |
| clinical_knn5 | GAT | -0.585 | 261 / 269 | 0.093 vs. -0.078 | 0.113 vs. 0.356 | 0% / 46% / 33% / 20% |
| clinical_knn5 | DegFairGNN | -0.649 | 266 / 279 | 0.105 vs. -0.073 | 0.122 vs. 0.355 | 0% / 43% / 35% / 22% |
| clinical_knn5 | FairGNN | -0.609 | 293 / 370 | 0.110 vs. -0.060 | 0.157 vs. 0.353 | 0% / 41% / 34% / 25% |
| clinical_knn5 | NIFTY | -0.712 | 294 / 343 | 0.108 vs. -0.062 | 0.160 vs. 0.354 | 0% / 43% / 32% / 25% |
| clinical_knn20 | GCN | -0.567 | 240 / 252 | 0.084 vs. -0.070 | 0.142 vs. 0.350 | 0% / 35% / 36% / 28% |
| clinical_knn20 | GraphSAGE | -0.476 | 164 / 193 | 0.061 vs. -0.070 | 0.141 vs. 0.345 | 0% / 38% / 38% / 23% |
| clinical_knn20 | GAT | -0.627 | 298 / 256 | 0.099 vs. -0.075 | 0.136 vs. 0.355 | 0% / 44% / 39% / 17% |
| clinical_knn20 | DegFairGNN | -0.680 | 273 / 249 | 0.115 vs. -0.076 | 0.138 vs. 0.353 | 0% / 47% / 39% / 14% |
| clinical_knn20 | FairGNN | -0.710 | 336 / 426 | 0.138 vs. -0.059 | 0.194 vs. 0.351 | 0% / 32% / 39% / 29% |
| clinical_knn20 | NIFTY | -0.779 | 281 / 357 | 0.122 vs. -0.062 | 0.149 vs. 0.352 | 0% / 38% / 36% / 26% |
| clinical_knn50 | GCN | -0.618 | 242 / 299 | 0.118 vs. -0.084 | 0.135 vs. 0.338 | 0% / 36% / 40% / 24% |
| clinical_knn50 | GraphSAGE | -0.545 | 153 / 251 | 0.079 vs. -0.074 | 0.147 vs. 0.332 | 0% / 36% / 43% / 21% |
| clinical_knn50 | GAT | -0.691 | 262 / 306 | 0.133 vs. -0.086 | 0.129 vs. 0.340 | 0% / 51% / 37% / 12% |
| clinical_knn50 | DegFairGNN | -0.758 | 264 / 298 | 0.129 vs. -0.089 | 0.136 vs. 0.340 | 0% / 49% / 35% / 16% |
| clinical_knn50 | FairGNN | -0.770 | 291 / 446 | 0.173 vs. -0.077 | 0.171 vs. 0.338 | 0% / 37% / 40% / 23% |
| clinical_knn50 | NIFTY | -0.842 | 275 / 411 | 0.143 vs. -0.079 | 0.160 vs. 0.338 | 0% / 32% / 37% / 31% |
| clinical_knn10_mutual | GCN | -0.648 | 175 / 240 | 0.073 vs. -0.122 | 0.112 vs. 0.437 | 46% / 14% / 24% / 17% |
| clinical_knn10_mutual | GraphSAGE | -0.534 | 225 / 249 | 0.054 vs. -0.110 | 0.188 vs. 0.434 | 56% / 17% / 15% / 12% |
| clinical_knn10_mutual | GAT | -0.598 | 210 / 277 | 0.080 vs. -0.115 | 0.112 vs. 0.437 | 49% / 21% / 17% / 13% |
| clinical_knn10_mutual | DegFairGNN | -0.643 | 219 / 284 | 0.092 vs. -0.105 | 0.221 vs. 0.431 | 59% / 16% / 16% / 8% |
| clinical_knn10_mutual | FairGNN | -0.424 | 341 / 447 | 0.044 vs. -0.084 | 0.247 vs. 0.443 | 38% / 17% / 21% / 25% |
| clinical_knn10_mutual | NIFTY | -0.504 | 267 / 357 | 0.065 vs. -0.092 | 0.275 vs. 0.436 | 36% / 26% / 23% / 15% |
| clinical_k1 | GCN | -0.812 | 198 / 252 | 0.097 vs. -0.109 | 0.368 vs. 0.270 | 90% / 10% / 1% / 0% |
| clinical_k1 | GraphSAGE | -0.385 | 165 / 229 | 0.038 vs. -0.085 | 0.191 vs. 0.283 | 70% / 10% / 12% / 9% |
| clinical_k1 | GAT | -0.881 | 219 / 272 | 0.152 vs. -0.114 | 0.323 vs. 0.271 | 92% / 8% / 0% / 0% |
| clinical_k1 | DegFairGNN | -0.824 | 237 / 306 | 0.117 vs. -0.111 | 0.343 vs. 0.271 | 92% / 7% / 0% / 0% |
| clinical_k1 | FairGNN | -0.632 | 332 / 481 | 0.087 vs. -0.113 | 0.240 vs. 0.296 | 41% / 15% / 17% / 26% |
| clinical_k1 | NIFTY | -0.695 | 272 / 364 | 0.089 vs. -0.097 | 0.275 vs. 0.273 | 83% / 8% / 4% / 4% |
| clinical_knn10_unw | GCN | -0.683 | 235 / 275 | 0.105 vs. -0.088 | 0.136 vs. 0.358 | 0% / 46% / 31% / 23% |
| clinical_knn10_unw | GraphSAGE | -0.544 | 180 / 237 | 0.079 vs. -0.083 | 0.147 vs. 0.354 | 0% / 49% / 31% / 19% |
| clinical_knn10_unw | GAT | -0.723 | 259 / 286 | 0.109 vs. -0.090 | 0.144 vs. 0.359 | 0% / 54% / 31% / 15% |
| clinical_knn10_unw | DegFairGNN | -0.812 | 266 / 280 | 0.114 vs. -0.091 | 0.145 vs. 0.360 | 0% / 56% / 30% / 14% |
| clinical_knn10_unw | FairGNN | -0.682 | 329 / 437 | 0.114 vs. -0.073 | 0.201 vs. 0.358 | 0% / 40% / 32% / 29% |
| clinical_knn10_unw | NIFTY | -0.785 | 305 / 399 | 0.138 vs. -0.076 | 0.174 vs. 0.360 | 0% / 45% / 30% / 25% |
| labs_knn10 | GCN | -0.888 | 394 / 437 | 0.160 vs. -0.155 | 0.134 vs. 0.342 | 0% / 28% / 29% / 44% |
| labs_knn10 | GraphSAGE | -0.429 | 145 / 229 | 0.049 vs. -0.122 | 0.183 vs. 0.324 | 0% / 36% / 32% / 32% |
| labs_knn10 | GAT | -0.800 | 374 / 413 | 0.150 vs. -0.148 | 0.148 vs. 0.339 | 0% / 32% / 30% / 38% |
| labs_knn10 | DegFairGNN | -0.907 | 396 / 421 | 0.173 vs. -0.158 | 0.138 vs. 0.342 | 0% / 32% / 28% / 40% |
| labs_knn10 | FairGNN | -0.765 | 493 / 550 | 0.216 vs. -0.115 | 0.206 vs. 0.337 | 0% / 20% / 54% / 26% |
| labs_knn10 | NIFTY | -0.899 | 391 / 471 | 0.196 vs. -0.152 | 0.144 vs. 0.341 | 0% / 26% / 24% / 50% |
| diagnoses_knn10 | GCN | -0.759 | 305 / 369 | 0.110 vs. -0.110 | 0.150 vs. 0.309 | 0% / 21% / 36% / 44% |
| diagnoses_knn10 | GraphSAGE | -0.318 | 171 / 244 | 0.056 vs. -0.086 | 0.154 vs. 0.302 | 0% / 36% / 36% / 29% |
| diagnoses_knn10 | GAT | -0.796 | 330 / 393 | 0.127 vs. -0.114 | 0.136 vs. 0.312 | 0% / 35% / 38% / 26% |
| diagnoses_knn10 | DegFairGNN | -0.826 | 367 / 393 | 0.129 vs. -0.116 | 0.143 vs. 0.313 | 0% / 38% / 38% / 23% |
| diagnoses_knn10 | FairGNN | -0.819 | 435 / 519 | 0.101 vs. -0.091 | 0.225 vs. 0.305 | 0% / 13% / 30% / 57% |
| diagnoses_knn10 | NIFTY | -0.864 | 345 / 451 | 0.107 vs. -0.099 | 0.173 vs. 0.309 | 0% / 19% / 34% / 47% |
| medications_knn10 | GCN | -0.837 | 341 / 384 | 0.138 vs. -0.151 | 0.135 vs. 0.352 | 0% / 33% / 26% / 41% |
| medications_knn10 | GraphSAGE | -0.369 | 197 / 227 | 0.024 vs. -0.103 | 0.209 vs. 0.338 | 0% / 28% / 48% / 24% |
| medications_knn10 | GAT | -0.872 | 346 / 397 | 0.143 vs. -0.149 | 0.134 vs. 0.352 | 0% / 38% / 28% / 34% |
| medications_knn10 | DegFairGNN | -0.836 | 372 / 384 | 0.138 vs. -0.147 | 0.146 vs. 0.353 | 0% / 41% / 27% / 32% |
| medications_knn10 | FairGNN | -0.767 | 435 / 524 | 0.151 vs. -0.116 | 0.206 vs. 0.349 | 0% / 21% / 57% / 22% |
| medications_knn10 | NIFTY | -0.868 | 408 / 456 | 0.166 vs. -0.138 | 0.167 vs. 0.352 | 0% / 38% / 24% / 39% |
