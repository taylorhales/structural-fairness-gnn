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

The environment, data, and outputs go in your private course folder
(`/mnt/vstor/courses/csds447/$USER`), not your 25 GB home. If `git` is missing on your login
node, run `module load git/2.50.1-GCCcore-14.3.0`.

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
| Admissions / patients | 123 / 44 | TODO |
| Positive rate | 31.7% | TODO |

**Fairness attributes:** degree tertile (from the similarity graph) and diagnosis rarity
(CCSR category; "rare" = least frequent categories covering ~10% of training admissions) are
the structural groups. Sex, race group, and insurance are used only for the comparison audit.

## Models

| Model | Role |
|---|---|
| MLP | Matched no-graph control (same depth, width, and head as the GNNs) |
| XGBoost | Tabular baseline from Tang et al. (2023) |
| GCN, GraphSAGE, GAT | GNN backbones (PyTorch Geometric) |
| DegFairGNN, FairGNN, NIFTY | Planned mitigations (authors' public code) |

Graph: Gaussian kernel over feature distance, top κ% of pairs kept (Tang et al., MM-STGNN).
Thresholds are set on validation for 80% sensitivity.

## Running

```bash
python src/cohort.py --demo                    # cohort, labels, features, splits
python src/graph.py --demo --kappa 10          # graph, degree and rarity groups
python src/train.py --demo --graph clinical_k10
python src/evaluate.py --demo --graph clinical_k10 --min-positives 2
```

Run these on a compute node (`srun`), or let `setup.sh` do it. For full MIMIC-IV, start with
`sbatch slurm/cohort_full.sh`, then run the same steps without `--demo` (`--kappa 1`).

**Outputs** (in `work_dir` from `configs/paths.yaml`): `summary.json` for the cohort,
`graphs/<graph>/summary.json` for graph statistics, and `runs/<graph>/split<k>_seed<s>/`
with `<model>_audit.json` and `audit_table.csv`.

## Data governance

MIMIC data and all patient-level files stay in each user's private folder (`chmod 700`), are
never committed or sent to third-party AI services, and will be deleted at semester's end.
Only aggregate results are shared.
