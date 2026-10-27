# Structural Fairness in Graph-Based Clinical Risk Prediction

CSDS 447 Responsible AI Engineering, Case Western Reserve University.

GNNs that connect patients in a similarity graph make each prediction depend on a patient's
neighbors, which demographic fairness audits never examine. We audit 30-day readmission
prediction on MIMIC-IV across several GNN backbones for two graph-specific failure modes:
patients with few neighbors (**degree**) and patients with rare principal diagnoses
(**rarity**), comparing each GNN with a matched no-graph MLP to isolate the effect of
message passing.

## Installation

Requirements: CWRU Markov cluster (account `csds447`), Python 3.11, PyTorch 2.5.1 (CUDA 12.1),
PyTorch Geometric 2.6.1 (full list in `requirements.txt`). A GPU is optional; the demo runs on CPU.

```bash
ssh markov.case.edu
git clone git@github.com:YOUR_GITHUB_USERNAME/structural-fairness-gnn.git
cd structural-fairness-gnn
bash scripts/setup.sh            # --full for MIMIC-IV, --help for options
```

## Data

| Dataset | Version | Access |
|---|---|---|
| MIMIC-IV (`hosp` module) | 3.1 | PhysioNet credentialed; each team member needs their own |
| MIMIC-IV Demo | 2.2 | Open access (used by the one-step demo) |
| AHRQ CCSR for ICD-10-CM | v2026.1 | Public |

- **Cohort:** adult admissions with an ICD-10 principal diagnosis; full data sampled to
  12,000 patients to keep the graph tractable.
- **Label:** readmission within 30 days, in-hospital death, or death within 30 days of discharge.
- **Features:** 100 diagnosis categories, 36 abnormal-lab flags, 50 medications, length of stay.
  Demographics are never model inputs.
- **Splits:** 5 patient-level splits, 70/15/15.

| | Demo | Full |
|---|---|---|
| Admissions / patients | 123 / 44 | 24,691 / 12,000 |
| Positive rate | 31.7% | 23.4% |

**Fairness attributes:** degree group (isolated, or low/mid/high tertile among connected
admissions in the similarity graph) and diagnosis rarity
(CCSR category; "rare" = least frequent categories covering ~10% of training admissions) are
the structural groups. Sex, race group, and insurance are used only for the comparison audit.

## Models

| Model | Role |
|---|---|
| MLP | Matched no-graph control (same depth, width, and head as the GNNs) |
| XGBoost | Tabular baseline from Tang et al. (2023) |
| GCN, GraphSAGE, GAT | GNN backbones (PyTorch Geometric) |
| DegFairGNN, FairGNN, NIFTY | Mitigations, ported from the authors' public code (same width, depth, head as GCN) |

The authors' code pins old library versions (PyTorch 1.6/1.7, DGL 0.4), so the mitigations
are ported into `src/train.py` with the authors' default hyperparameters
([DegFairGNN](https://github.com/ntkien1904/DegFairGNN), [FairGNN](https://github.com/EnyanDai/FairGNN),
[NIFTY](https://github.com/chirag126/nifty)).
FairGNN's sensitive group is structural: low-degree (`--sens degree`, default) or rare
diagnosis (`--sens rarity`). It enters only the training loss, never the inputs.
NIFTY is adapted: the original flips the sensitive attribute in the inputs, but no model
here has one, so only its stability component is used (perturbed views, similarity loss,
Lipschitz-normalized layers).

Graphs: Gaussian kernel over feature distance. The primary graph links each admission to its
10 nearest neighbors (`--construction knn --k 10`). The comparison graph keeps the top κ% of
all pairs, following Tang et al. (MM-STGNN); on MIMIC-IV this leaves 76% of admissions isolated.
Thresholds are set on validation for 80% sensitivity.

## Running

```bash
python src/cohort.py --demo                    # cohort, labels, features, splits
python src/graph.py --demo --kappa 10          # graph, degree and rarity groups
python src/train.py --demo --graph clinical_k10
python src/evaluate.py --demo --graph clinical_k10 --min-positives 2
python src/report.py --demo --graph clinical_k10   # combine splits into tables and plots
```

Run these on a compute node (`srun`), or let `setup.sh` do it. For full MIMIC-IV (requires
your own PhysioNet credentials):

```bash
sbatch slurm/cohort_full.sh                                  # cohort and features (CPU)
python src/graph.py --source clinical --construction knn --k 10   # in an srun CPU session
sbatch slurm/train_full.sh clinical_knn10                    # train + audit (GPU)
# after all 5 splits finish:
python src/report.py --graph clinical_knn10                  # combine splits into tables and plots
```

**Outputs** (in `work_dir` from `configs/paths.yaml`): `summary.json` for the cohort,
`graphs/<graph>/summary.json` for graph statistics, `runs/<graph>/split<k>_seed<s>/`
with `<model>_audit.json` and `audit_table.csv`, and `runs/<graph>/report_seed<s>/`
with mean ± std tables, `summary.json`, and plots across splits.

## Data governance

MIMIC data and all patient-level files stay in each user's private folder (`chmod 700`), are
never committed, and will be deleted at semester's end.
Only aggregate results are shared.
