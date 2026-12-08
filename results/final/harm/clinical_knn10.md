# Who does the graph hurt? (clinical_knn10, low-degree readmitted patients)

Harmed = readmitted, flagged by the MLP, missed by the GNN. Reference = all readmitted low-degree test patients. Pooled over 5 splits (counts are admission-splits). Enrichment = share among harmed / share in reference; categories with fewer than 10 harmed cases are suppressed.


## GAT

Outcomes among readmitted low-degree patients: harmed 120, helped 69, both caught 1567, both missed 116
 (net harm: 51).


**Mechanism check** (all of these patients were readmitted):

| | harmed | both caught |
|---|---|---|
| neighbors' readmission rate | 0.150 | 0.403 |
| neighbors in same body system | 0.346 | 0.285 |
| MLP risk score | 0.482 | 0.701 |
| GNN risk score | 0.322 | 0.678 |
| number of neighbors | 10.425 | 10.904 |


**Principal diagnosis body system:**

| code | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|
| Respiratory | 12 | 10.0% | 6.2% | 1.61× |
| Circulatory | 36 | 30.0% | 19.2% | 1.56× |
| Injury/poisoning | 19 | 15.8% | 10.7% | 1.47× |


**Most enriched principal-diagnosis categories (top 12):**

| code | name | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|---|



**Any diagnosis on the admission, most enriched (top 12, ICD-10 3-character categories):**

| code | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|
| Z23 | 10 | 8.3% | 4.1% | 2.03× |
| M54 | 21 | 17.5% | 9.5% | 1.84× |
| M19 | 12 | 10.0% | 6.0% | 1.66× |
| J45 | 19 | 15.8% | 9.7% | 1.64× |
| F43 | 10 | 8.3% | 5.4% | 1.53× |
| M81 | 11 | 9.2% | 6.1% | 1.49× |
| N40 | 18 | 15.0% | 10.4% | 1.44× |
| F17 | 19 | 15.8% | 11.1% | 1.43× |
| I10 | 57 | 47.5% | 34.4% | 1.38× |
| I25 | 45 | 37.5% | 28.4% | 1.32× |
| Z90 | 10 | 8.3% | 6.4% | 1.30× |
| J98 | 10 | 8.3% | 6.5% | 1.28× |


## DEGFAIR

Outcomes among readmitted low-degree patients: harmed 114, helped 63, both caught 1573, both missed 122
 (net harm: 51).


**Mechanism check** (all of these patients were readmitted):

| | harmed | both caught |
|---|---|---|
| neighbors' readmission rate | 0.150 | 0.402 |
| neighbors in same body system | 0.355 | 0.284 |
| MLP risk score | 0.484 | 0.700 |
| GNN risk score | 0.344 | 0.668 |
| number of neighbors | 10.395 | 10.904 |


**Principal diagnosis body system:**

| code | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|
| Circulatory | 33 | 28.9% | 19.2% | 1.51× |
| Injury/poisoning | 18 | 15.8% | 10.7% | 1.47× |
| Respiratory | 10 | 8.8% | 6.2% | 1.42× |
| Digestive | 10 | 8.8% | 16.5% | 0.53× |


**Most enriched principal-diagnosis categories (top 12):**

| code | name | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|---|



**Any diagnosis on the admission, most enriched (top 12, ICD-10 3-character categories):**

| code | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|
| M54 | 18 | 15.8% | 9.5% | 1.66× |
| Z90 | 12 | 10.5% | 6.4% | 1.64× |
| J45 | 18 | 15.8% | 9.7% | 1.63× |
| I21 | 12 | 10.5% | 6.7% | 1.56× |
| F17 | 17 | 14.9% | 11.1% | 1.35× |
| N40 | 16 | 14.0% | 10.4% | 1.35× |
| I12 | 19 | 16.7% | 13.1% | 1.27× |
| Z91 | 16 | 14.0% | 11.3% | 1.25× |
| I10 | 47 | 41.2% | 34.4% | 1.20× |
| E66 | 20 | 17.5% | 15.2% | 1.16× |
| Z87 | 48 | 42.1% | 37.4% | 1.13× |
| R33 | 12 | 10.5% | 9.6% | 1.09× |


## NIFTY

Outcomes among readmitted low-degree patients: harmed 127, helped 78, both caught 1560, both missed 107
 (net harm: 49).


**Mechanism check** (all of these patients were readmitted):

| | harmed | both caught |
|---|---|---|
| neighbors' readmission rate | 0.185 | 0.401 |
| neighbors in same body system | 0.304 | 0.288 |
| MLP risk score | 0.535 | 0.697 |
| GNN risk score | 0.397 | 0.572 |
| number of neighbors | 10.480 | 10.901 |


**Principal diagnosis body system:**

| code | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|
| Injury/poisoning | 22 | 17.3% | 10.7% | 1.61× |
| Neoplasms | 16 | 12.6% | 10.4% | 1.21× |
| Circulatory | 25 | 19.7% | 19.2% | 1.02× |
| Digestive | 15 | 11.8% | 16.5% | 0.72× |


**Most enriched principal-diagnosis categories (top 12):**

| code | name | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|---|



**Any diagnosis on the admission, most enriched (top 12, ICD-10 3-character categories):**

| code | harmed_n | harmed_share | reference_share | enrichment |
|---|---|---|---|---|
| M54 | 32 | 25.2% | 9.5% | 2.65× |
| R10 | 10 | 7.9% | 3.2% | 2.50× |
| I10 | 76 | 59.8% | 34.4% | 1.74× |
| F43 | 12 | 9.4% | 5.4% | 1.73× |
| Z90 | 14 | 11.0% | 6.4% | 1.72× |
| Z98 | 12 | 9.4% | 5.8% | 1.64× |
| N40 | 20 | 15.7% | 10.4% | 1.51× |
| G89 | 30 | 23.6% | 16.6% | 1.42× |
| Z85 | 38 | 29.9% | 21.3% | 1.41× |
| E66 | 27 | 21.3% | 15.2% | 1.40× |
| C79 | 16 | 12.6% | 9.4% | 1.34× |
| I25 | 48 | 37.8% | 28.4% | 1.33× |
