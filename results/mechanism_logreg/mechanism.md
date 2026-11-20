# Mechanism: neighborhood mismatch (MIMIC-IV, test sets pooled over splits)

Mismatch = own logistic regression score − neighbors' mean logistic regression score. Shift = GNN score − MLP score. Harmed = readmitted, caught by the MLP, missed by the GNN; helped = the reverse. A negative correlation means admissions that look riskier than their neighbors get pulled down.

| Graph | Model | ρ(mismatch, shift) | Harmed / helped | Mismatch: harmed vs. helped | Nbr readmit rate: harmed vs. caught | Harmed by degree group (iso/low/mid/high) |
|---|---|---|---|---|---|---|
| clinical_knn10 | GCN | -0.445 | 244 / 232 | 0.039 vs. -0.036 | 0.137 vs. 0.355 | 0% / 40% / 32% / 29% |
| clinical_knn10 | GraphSAGE | -0.249 | 201 / 201 | 0.015 vs. -0.032 | 0.135 vs. 0.353 | 0% / 38% / 39% / 23% |
| clinical_knn10 | GAT | -0.448 | 254 / 257 | 0.040 vs. -0.038 | 0.131 vs. 0.357 | 0% / 47% / 36% / 17% |
| clinical_knn10 | DegFairGNN | -0.463 | 237 / 241 | 0.042 vs. -0.038 | 0.132 vs. 0.355 | 0% / 48% / 35% / 16% |
| clinical_knn10 | FairGNN | -0.470 | 295 / 376 | 0.076 vs. -0.033 | 0.178 vs. 0.355 | 0% / 39% / 34% / 27% |
| clinical_knn10 | NIFTY | -0.598 | 275 / 342 | 0.081 vs. -0.031 | 0.150 vs. 0.356 | 0% / 46% / 33% / 21% |
| clinical_knn5 | GCN | -0.449 | 249 / 216 | 0.036 vs. -0.041 | 0.116 vs. 0.354 | 0% / 40% / 32% / 28% |
| clinical_knn5 | GraphSAGE | -0.310 | 213 / 213 | 0.016 vs. -0.037 | 0.114 vs. 0.352 | 0% / 41% / 33% / 26% |
| clinical_knn5 | GAT | -0.410 | 261 / 269 | 0.044 vs. -0.038 | 0.113 vs. 0.356 | 0% / 46% / 33% / 20% |
| clinical_knn5 | DegFairGNN | -0.453 | 266 / 279 | 0.052 vs. -0.037 | 0.122 vs. 0.355 | 0% / 43% / 35% / 22% |
| clinical_knn5 | FairGNN | -0.430 | 293 / 370 | 0.062 vs. -0.032 | 0.157 vs. 0.353 | 0% / 41% / 34% / 25% |
| clinical_knn5 | NIFTY | -0.535 | 294 / 343 | 0.067 vs. -0.032 | 0.160 vs. 0.354 | 0% / 43% / 32% / 25% |
| clinical_knn20 | GCN | -0.398 | 240 / 252 | 0.035 vs. -0.033 | 0.142 vs. 0.350 | 0% / 35% / 36% / 28% |
| clinical_knn20 | GraphSAGE | -0.264 | 164 / 193 | 0.012 vs. -0.035 | 0.141 vs. 0.345 | 0% / 38% / 38% / 23% |
| clinical_knn20 | GAT | -0.438 | 298 / 256 | 0.043 vs. -0.041 | 0.136 vs. 0.355 | 0% / 44% / 39% / 17% |
| clinical_knn20 | DegFairGNN | -0.472 | 273 / 249 | 0.055 vs. -0.038 | 0.138 vs. 0.353 | 0% / 47% / 39% / 14% |
| clinical_knn20 | FairGNN | -0.510 | 336 / 426 | 0.091 vs. -0.031 | 0.194 vs. 0.351 | 0% / 32% / 39% / 29% |
| clinical_knn20 | NIFTY | -0.591 | 281 / 357 | 0.077 vs. -0.031 | 0.149 vs. 0.352 | 0% / 38% / 36% / 26% |
| clinical_knn50 | GCN | -0.416 | 242 / 299 | 0.050 vs. -0.040 | 0.135 vs. 0.338 | 0% / 36% / 40% / 24% |
| clinical_knn50 | GraphSAGE | -0.310 | 153 / 251 | 0.013 vs. -0.034 | 0.147 vs. 0.332 | 0% / 36% / 43% / 21% |
| clinical_knn50 | GAT | -0.485 | 262 / 306 | 0.057 vs. -0.039 | 0.129 vs. 0.340 | 0% / 51% / 37% / 12% |
| clinical_knn50 | DegFairGNN | -0.545 | 264 / 298 | 0.054 vs. -0.040 | 0.136 vs. 0.340 | 0% / 49% / 35% / 16% |
| clinical_knn50 | FairGNN | -0.560 | 291 / 446 | 0.097 vs. -0.034 | 0.171 vs. 0.338 | 0% / 37% / 40% / 23% |
| clinical_knn50 | NIFTY | -0.634 | 275 / 411 | 0.082 vs. -0.033 | 0.160 vs. 0.338 | 0% / 32% / 37% / 31% |
| clinical_knn10_mutual | GCN | -0.483 | 175 / 240 | 0.031 vs. -0.063 | 0.112 vs. 0.437 | 46% / 14% / 24% / 17% |
| clinical_knn10_mutual | GraphSAGE | -0.374 | 225 / 249 | 0.014 vs. -0.056 | 0.188 vs. 0.434 | 56% / 17% / 15% / 12% |
| clinical_knn10_mutual | GAT | -0.449 | 210 / 277 | 0.027 vs. -0.060 | 0.112 vs. 0.437 | 49% / 21% / 17% / 13% |
| clinical_knn10_mutual | DegFairGNN | -0.481 | 219 / 284 | 0.029 vs. -0.053 | 0.221 vs. 0.431 | 59% / 16% / 16% / 8% |
| clinical_knn10_mutual | FairGNN | -0.304 | 341 / 447 | 0.017 vs. -0.045 | 0.247 vs. 0.443 | 38% / 17% / 21% / 25% |
| clinical_knn10_mutual | NIFTY | -0.376 | 267 / 357 | 0.028 vs. -0.048 | 0.275 vs. 0.436 | 36% / 26% / 23% / 15% |
| clinical_k1 | GCN | -0.594 | 198 / 252 | 0.030 vs. -0.023 | 0.368 vs. 0.270 | 90% / 10% / 1% / 0% |
| clinical_k1 | GraphSAGE | -0.126 | 165 / 229 | -0.001 vs. 0.003 | 0.191 vs. 0.283 | 70% / 10% / 12% / 9% |
| clinical_k1 | GAT | -0.648 | 219 / 272 | 0.045 vs. -0.025 | 0.323 vs. 0.271 | 92% / 8% / 0% / 0% |
| clinical_k1 | DegFairGNN | -0.587 | 237 / 306 | 0.044 vs. -0.023 | 0.343 vs. 0.271 | 92% / 7% / 0% / 0% |
| clinical_k1 | FairGNN | -0.437 | 332 / 481 | 0.048 vs. -0.025 | 0.240 vs. 0.296 | 41% / 15% / 17% / 26% |
| clinical_k1 | NIFTY | -0.481 | 272 / 364 | 0.024 vs. -0.019 | 0.275 vs. 0.273 | 83% / 8% / 4% / 4% |
| clinical_knn10_unw | GCN | -0.503 | 235 / 275 | 0.040 vs. -0.040 | 0.136 vs. 0.358 | 0% / 46% / 31% / 23% |
| clinical_knn10_unw | GraphSAGE | -0.332 | 180 / 237 | 0.018 vs. -0.039 | 0.147 vs. 0.354 | 0% / 49% / 31% / 19% |
| clinical_knn10_unw | GAT | -0.533 | 259 / 286 | 0.044 vs. -0.044 | 0.144 vs. 0.359 | 0% / 54% / 31% / 15% |
| clinical_knn10_unw | DegFairGNN | -0.568 | 266 / 280 | 0.043 vs. -0.042 | 0.145 vs. 0.360 | 0% / 56% / 30% / 14% |
| clinical_knn10_unw | FairGNN | -0.483 | 329 / 437 | 0.063 vs. -0.035 | 0.201 vs. 0.358 | 0% / 40% / 32% / 29% |
| clinical_knn10_unw | NIFTY | -0.586 | 305 / 399 | 0.081 vs. -0.036 | 0.174 vs. 0.360 | 0% / 45% / 30% / 25% |
| labs_knn10 | GCN | -0.707 | 394 / 437 | 0.094 vs. -0.087 | 0.134 vs. 0.342 | 0% / 28% / 29% / 44% |
| labs_knn10 | GraphSAGE | -0.227 | 145 / 229 | -0.006 vs. -0.072 | 0.183 vs. 0.324 | 0% / 36% / 32% / 32% |
| labs_knn10 | GAT | -0.622 | 374 / 413 | 0.073 vs. -0.083 | 0.148 vs. 0.339 | 0% / 32% / 30% / 38% |
| labs_knn10 | DegFairGNN | -0.703 | 396 / 421 | 0.101 vs. -0.090 | 0.138 vs. 0.342 | 0% / 32% / 28% / 40% |
| labs_knn10 | FairGNN | -0.500 | 493 / 550 | 0.133 vs. -0.064 | 0.206 vs. 0.337 | 0% / 20% / 54% / 26% |
| labs_knn10 | NIFTY | -0.665 | 391 / 471 | 0.134 vs. -0.086 | 0.144 vs. 0.341 | 0% / 26% / 24% / 50% |
| diagnoses_knn10 | GCN | -0.577 | 305 / 369 | 0.035 vs. -0.050 | 0.150 vs. 0.309 | 0% / 21% / 36% / 44% |
| diagnoses_knn10 | GraphSAGE | -0.073 | 171 / 244 | -0.004 vs. -0.029 | 0.154 vs. 0.302 | 0% / 36% / 36% / 29% |
| diagnoses_knn10 | GAT | -0.611 | 330 / 393 | 0.047 vs. -0.053 | 0.136 vs. 0.312 | 0% / 35% / 38% / 26% |
| diagnoses_knn10 | DegFairGNN | -0.640 | 367 / 393 | 0.049 vs. -0.053 | 0.143 vs. 0.313 | 0% / 38% / 38% / 23% |
| diagnoses_knn10 | FairGNN | -0.658 | 435 / 519 | 0.051 vs. -0.042 | 0.225 vs. 0.305 | 0% / 13% / 30% / 57% |
| diagnoses_knn10 | NIFTY | -0.702 | 345 / 451 | 0.038 vs. -0.045 | 0.173 vs. 0.309 | 0% / 19% / 34% / 47% |
| medications_knn10 | GCN | -0.646 | 341 / 384 | 0.069 vs. -0.070 | 0.135 vs. 0.352 | 0% / 33% / 26% / 41% |
| medications_knn10 | GraphSAGE | -0.173 | 197 / 227 | -0.017 vs. -0.047 | 0.209 vs. 0.338 | 0% / 28% / 48% / 24% |
| medications_knn10 | GAT | -0.670 | 346 / 397 | 0.071 vs. -0.070 | 0.134 vs. 0.352 | 0% / 38% / 28% / 34% |
| medications_knn10 | DegFairGNN | -0.632 | 372 / 384 | 0.066 vs. -0.068 | 0.146 vs. 0.353 | 0% / 41% / 27% / 32% |
| medications_knn10 | FairGNN | -0.530 | 435 / 524 | 0.080 vs. -0.058 | 0.206 vs. 0.349 | 0% / 21% / 57% / 22% |
| medications_knn10 | NIFTY | -0.653 | 408 / 456 | 0.104 vs. -0.064 | 0.167 vs. 0.352 | 0% / 38% / 24% / 39% |
