# Structural Fairness in Graph-Based Clinical Risk Prediction

CSDS 447 Responsible AI Engineering, Case Western Reserve University, Fall 2026.
Final report: [`report/`](report/) (LaTeX source and figures). Team contributions: [`CONTRIBUTIONS.txt`](CONTRIBUTIONS.txt).

Graph neural networks (GNNs) that link each hospital admission to similar admissions make every
risk score depend on the patient's neighbors. We ask whether **the graph itself** makes some
patients more likely to be missed by a 30-day readmission model:

- **Audit.** Δg compares each GNN's miss rate in a group with that of a *matched no-graph
  model* (an MLP with the same features, width, depth and training).
- **Finding.** On MIMIC-IV, GAT and three published fair-GNN methods (DegFairGNN, FairGNN,
  NIFTY) miss 3.0–4.5 more of every 100 readmitted low-degree patients than their no-graph
  twin. Meanwhile the standard degree FNR gap *shrinks*, so a conventional audit would call
  them fairer.
- **Cause.** Patients who look riskier than their neighbors (high **neighborhood mismatch**)
  are pulled below the cutoff. This holds across 10 graph constructions.
- **Fix (ours).** A label-free, post-hoc **mismatch-gated fallback** sends isolated and
  high-mismatch patients to the no-graph model. It removes about 80% of GAT's low-degree harm
  for 0.005 AUROC, with no retraining.

---

## Contents
1. [Repository layout](#repository-layout)
2. [Setup](#setup)
3. [Data and models](#data-and-models)
4. [Quick reproduction (≈3 minutes, CPU)](#quick-reproduction)
5. [Report tables and figures: one command each](#report-tables-and-figures)
6. [Full pipeline on MIMIC-IV](#full-pipeline-on-mimic-iv)
7. [Runtime and hardware](#runtime-and-hardware)
8. [External baselines and citations](#external-baselines-and-citations)
9. [Data governance](#data-governance)

---

## Repository layout

```
src/                     OUR CODE
  cohort.py              cohort, 30-day label, features, patient-level splits
  graph.py               patient-similarity graphs (kNN / global top-κ, sweep options), degree groups
  train.py               trains all models on one split (vanilla baselines, GNNs, external baselines)
  evaluate.py            fairness audit per split: FNR gaps and Δg vs. the matched MLP, bootstrap CIs
  mechanism.py           neighborhood mismatch, group-free Δ, the mismatch-gated fallback, trade-off
  metrics.py             AUROC, AUPRC, specificity/PPV @ 80% sensitivity, Brier, ECE, bootstrap CIs
  seeds_summary.py       15-run (5 splits × 3 seeds) summary: main results table
  aggregate.py           combines audits across splits/seeds (gap metrics, other datasets)
  sweep_summary.py       10-graph construction sweep
  why_analysis.py        why fair GNNs fail; graph signal on 3 datasets
  harm_analysis.py       who is harmed (small cells suppressed)
  german.py, benchmarks.py   German credit / Credit / Bail graphs (from the NIFTY repository)
  key_numbers.py         every headline number in the report, with its source file
  common.py              shared helpers (Δg, FNR, calibration, loading)
  third_party/           EXTERNAL BASELINES (ported): DegFairGNN, FairGNN, NIFTY. See its README
scripts/
  quick_demo.sh          quick reproduction on any machine (below)
  get_demo_data.py       downloads the open MIMIC-IV Demo + CCSR mapping
  make_report_results.sh regenerates results/final/ and report/figures/ from saved predictions
  setup.sh               one-step setup on the CWRU Markov cluster
  submit_*.sh            SLURM job chains (sweep, seeds, TA follow-ups)
slurm/                   SLURM job scripts
configs/                 paths.example.yaml (copy to paths.yaml)
results/final/           RESULTS USED IN THE REPORT (aggregate only); start at KEY_NUMBERS.md
results/*/               earlier and intermediate results (demo 2, sweep, robustness, ...)
report/                  report LaTeX, figures, make_figures.py
CONTRIBUTIONS.txt        who did what
```

## Setup

You need Python **3.11 or 3.12** and about 3 GB of disk for PyTorch. No GPU is needed for the
quick reproduction.

**Any machine (Linux, macOS, Windows/WSL), CPU:**
```bash
git clone https://github.com/<your-github-username>/structural-fairness-gnn.git
cd structural-fairness-gnn
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt        # pinned versions, CPU build of PyTorch 2.5.1
```

**CWRU Markov cluster (GPU, full data):**
```bash
git clone https://github.com/<your-github-username>/structural-fairness-gnn.git
cd structural-fairness-gnn
bash scripts/setup.sh            # conda env (Python 3.11, CUDA 12.1 wheels from requirements.txt),
                                 # private data folder, config, demo data; --full for MIMIC-IV
```
On the cluster, run compute on a compute node (`srun` / `sbatch`), not the login node.

## Data and models

| What | Version | Access | Used for |
|---|---|---|---|
| MIMIC-IV Clinical Database **Demo** (`hosp`) | 2.2 | **Open**, no credentials: [physionet.org/content/mimic-iv-demo/2.2](https://physionet.org/content/mimic-iv-demo/2.2/) | quick reproduction |
| MIMIC-IV (`hosp`) | 3.1 | PhysioNet **credentialed** access + DUA, each user their own: [physionet.org/content/mimiciv/3.1](https://physionet.org/content/mimiciv/3.1/) | all report results |
| AHRQ CCSR for ICD-10-CM | v2026.1 | Public: [hcup-us.ahrq.gov/…/ccs_refined.jsp](https://hcup-us.ahrq.gov/toolssoftware/ccsr/ccs_refined.jsp) | diagnosis categories |
| German credit, Credit, Bail graphs | – | Public, from the [NIFTY repository](https://github.com/chirag126/nifty) | generality check |

`scripts/get_demo_data.py` downloads the Demo tables and the CCSR file, then writes
`configs/paths.demo.yaml`. For full MIMIC-IV, `bash scripts/setup.sh --full` asks for your own
PhysioNet username.

**Cohort.** Adult admissions with an ICD-10 principal diagnosis. Full data are sampled to 12,000
patients (24,691 admissions; the Demo has 123 admissions).
**Label.** Readmission within 30 days, in-hospital death, or death within 30 days of discharge
(23.4% positive).
**Features.** 187 per admission: 100 diagnosis categories, 36 abnormal-lab flags, 50
medications, and length of stay. Demographics are never model inputs.
**Splits.** 5 patient-level splits (70/15/15).

**Models.** No pretrained models are needed. Every model trains from scratch in minutes
(`src/train.py`):

| Model | Role |
|---|---|
| Logistic regression, **MLP**, XGBoost | vanilla no-graph baselines; the MLP is the matched reference for every GNN |
| GCN, GraphSAGE, GAT | vanilla GNNs (PyTorch Geometric) |
| DegFairGNN, FairGNN, NIFTY | state-of-the-art fair GNNs, **external** (ported, `src/third_party/`) |
| **Mismatch-gated fallback** | **ours**, post hoc on any trained GNN (`src/mechanism.py`, `src/metrics.py`) |

<a id="quick-reproduction"></a>
## Quick reproduction (≈3 minutes, CPU)

```bash
bash scripts/quick_demo.sh                 # with the environment from "Setup" active
```

It runs in three parts:
1. **Report results from committed files (seconds, no data).** Redraws report Figures 1–3
   from `results/final/` into `results/quick_demo/figures/`. Then it regenerates every
   headline number (`KEY_NUMBERS.md`) from the CSVs and checks that the result matches the
   committed file. Run only this part with `bash scripts/quick_demo.sh --figures`.
2. **Open data.** Downloads the MIMIC-IV Demo tables and the CCSR file (~20 MB) into
   `demo_data/`.
3. **The whole pipeline on the Demo.** Builds the cohort and the kNN graph (k = 10), trains all
   9 models on 5 splits, runs the Δg audit, then the mismatch mechanism and the gate. It
   writes the same tables as the full run to `results/quick_demo/mechanism/`. The Demo has
   about 120 admissions, so **its numbers are not the report's**: several groups have too
   few positives for Δg and show "–". Part 3 shows that the full code path runs end to end.

It takes about 2.5 minutes on a recent laptop CPU (measured: 150 s), plus the download.

<a id="report-tables-and-figures"></a>
## Report tables and figures: one command each

All report numbers come from `results/final/`. These commands rebuild each table or figure.

- **Commands marked ◆** need the saved predictions of the full MIMIC-IV runs, so they need
  credentialed access and the [full pipeline](#full-pipeline-on-mimic-iv).
- **Commands marked ●** need only the committed CSVs.
- **One command rebuilds everything ◆:** `bash scripts/make_report_results.sh --overwrite`
  (about 7 minutes, CPU). It also writes `results/final/run_log.txt` and a privacy check.

| Report | Command | Output |
|---|---|---|
| Fig. 1, 2, 3 ● | `python report/make_figures.py` | `report/figures/*.pdf` |
| Headline numbers ● | `python src/key_numbers.py --root results/final` | `results/final/KEY_NUMBERS.md` |
| Table 2 (main results, 15 runs), Table 4 (per seed) ◆ | `python src/seeds_summary.py --seeds 0,1,2 --calibrate platt --out results/final/seeds` | `seeds/summary.md`, `per_run.csv` |
| Table 3 (standard gaps vs. Δg) ◆ | `python src/aggregate.py --suite demo2 --seeds 0,1,2 --out results/final/baselines` | `baselines/main_results.md` |
| Fig. 2b, 3b, Table 5 (mechanism, gate, trade-off; 10 graphs) ◆ | `python src/mechanism.py --mismatch-model xgb --calibrate platt --out results/final/mechanism` | `mechanism/*.md` |
| Table 5 (graph structure) ◆ | `python src/sweep_summary.py --out results/final/sweep` | `sweep/*.md` |
| Table 6 (how mismatch is measured) ◆ | `python src/mechanism.py --mismatch-model mlp --calibrate platt --out results/final/robustness/mismatch_mlp` (and `logreg`; and `xgb` without `--calibrate`) | `robustness/*/groupfree.md` |
| Table 7 (bootstrap CIs) ◆ | `python src/metrics.py --calibrate platt --out results/final/metrics` | `metrics/differences.csv` |
| Table 11 (calibration) ◆ | above, plus `python src/metrics.py --calibrate none --out results/final/robustness/metrics_uncalibrated` | `metrics*/metrics.md` |
| Tables 8, 9 (why fair GNNs fail; other datasets) ◆ | `python src/why_analysis.py --out results/final/why` | `why/why.md` |
| Table 10 (papers' original setups) ◆ | `python src/aggregate.py --suite tips --out results/final/tips` | `tips/*.md` |
| Table 13, Fig. 1 scores (who is harmed) ◆ | `python src/harm_analysis.py --out results/final/harm` | `harm/clinical_knn10.md` |

Tables 1 and 12 (related work; threat analysis) are qualitative.

## Full pipeline on MIMIC-IV

This requires your own PhysioNet credentials. On Markov, run it in the order below. Every job
writes only to `work_dir` in `configs/paths.yaml`, outside the repository.

```bash
bash scripts/setup.sh --full                       # data, env, config
sbatch slurm/cohort_full.sh                        # cohort + features (CPU)
srun -A csds447 -p markov_cpu -c 4 --mem=16G -t 1:00:00 --pty bash   # then, on the node:
  python src/graph.py --construction knn --k 10    #   main graph: clinical_knn10
  python src/graph.py --construction global --kappa 1   # global top-1% graph (Tang et al.): clinical_k1
  python src/german.py && python src/benchmarks.py #   German credit, Bail, Credit (NIFTY repo graphs)
  exit
sbatch slurm/train_splits.sh clinical_knn10 0      # 9 models x 5 splits + audits (GPU)
sbatch slurm/train_splits.sh clinical_k1 0
bash scripts/submit_seeds.sh                       # seeds 1-2 on the main graph
bash scripts/submit_sweep.sh                       # the 8 other graph constructions
sbatch slurm/german_splits.sh                       # German credit, structural setup
bash scripts/submit_tips.sh                        # papers' original setups; Bail, Credit
srun -A csds447 -p markov_cpu -c 4 --mem=16G -t 1:00:00 \
     bash scripts/make_report_results.sh --overwrite   # every table and figure
```

The SLURM scripts expect the repository at `~/structural-fairness-gnn` and the environment that
`setup.sh` creates. The job chains run one at a time, so we hold only one of the class's
shared GPUs.

Here is what each step writes:
- `train.py` writes `<model>_preds.parquet` per run. These files are patient-level and stay
  private.
- `evaluate.py` writes `<model>_audit.json` and `audit_table.csv`. These are aggregate.
- All summaries go to `results/`.

## Runtime and hardware

| Step | Hardware | Time |
|---|---|---|
| Quick reproduction (`quick_demo.sh`) | laptop CPU, 4 GB RAM | ≈2.5 min + ~20 MB download |
| Report figures + key numbers from CSVs | any CPU | seconds |
| `make_report_results.sh` (from saved predictions) | 1 CPU node, 16 GB RAM | ≈7 min (measured) |
| Cohort and features, full MIMIC-IV (`cohort_full.sh`) | CPU node, 4 cores, 16 GB RAM | ≈2 min |
| Train + audit, 9 models × 5 splits, one graph and seed (`train_splits.sh`, `sweep_run.sh`, `seeds_run.sh`) | 1 GPU, 4 cores, 24 GB RAM | 17–45 min per job (median ≈21 min) |
| German credit, structural setup (`german_splits.sh`) | CPU node, 4 cores, 8 GB RAM | ≈14 min |
| Papers' setups, Bail, Credit (`tips_run.sh`, 8 jobs) | 1 GPU, 4 cores, 24 GB RAM | 15–44 min per job |
| **All runs behind the report** (20 GPU jobs, chained one at a time) | as above | **≈9 GPU-hours**, plus under 1 CPU-hour |

Times are measured with `sacct` on the CWRU Markov cluster. GPU jobs ask for an NVIDIA
RTX 2080 Ti, RTX 4090 or L40S, whichever the scheduler assigns.

The `k = 50` and Credit graphs need a 24 GB GPU for GAT. Every other run fits on an 11 GB GPU.

## External baselines and citations

DegFairGNN, FairGNN and NIFTY are **not our code**. They are ports of the authors' public
implementations into `src/third_party/`, kept separate from our method. The folder's README lists
the changes we made.

- Z. Liu, T.-K. Nguyen, Y. Fang. *On Generalized Degree Fairness in Graph Neural Networks.* AAAI 2023. [github.com/ntkien1904/DegFairGNN](https://github.com/ntkien1904/DegFairGNN)
- E. Dai, S. Wang. *Say No to the Discrimination: Learning Fair Graph Neural Networks with Limited Sensitive Attribute Information.* WSDM 2021. [github.com/EnyanDai/FairGNN](https://github.com/EnyanDai/FairGNN)
- C. Agarwal, H. Lakkaraju, M. Zitnik. *Towards a Unified Framework for Fair and Stable Graph Representation Learning.* UAI 2021. [github.com/chirag126/nifty](https://github.com/chirag126/nifty)

Other work we build on:
- S. Tang et al. *Predicting 30-Day All-Cause Hospital Readmission Using Multimodal
  Spatiotemporal Graph Neural Networks.* IEEE JBHI 27(4), 2023. This is the source of the
  task, the 80%-sensitivity operating point, the global top-κ graph and the XGBoost baseline.
- A. E. W. Johnson et al. *MIMIC-IV, a freely accessible electronic health record dataset.*
  Scientific Data 10, 2023.
- Libraries: PyTorch, PyTorch Geometric (GCN, GraphSAGE, GAT layers), XGBoost, scikit-learn,
  DuckDB.

## Data governance

MIMIC data and every patient-level file (cohort tables, graphs, predictions) stay in each
user's private folder (`chmod 700`, outside the repository) and are never committed.
`.gitignore` blocks them. Everything under `results/` is aggregate, with cells of fewer than
10 patients suppressed. `make_report_results.sh` refuses to finish if an output has a patient
or admission ID column. The quick reproduction uses only the open-access Demo.
