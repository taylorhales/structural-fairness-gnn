#!/bin/bash
# Regenerate every number, table and figure used in the final report into results/final/
# (figures into report/figures/),
# with one fixed set of settings:
#   baseline graph clinical_knn10, 5 splits; seeds 0-2 where available (seed 0 elsewhere);
#   mismatch from XGBoost scores; Platt calibration fitted on validation; gate q chosen on
#   validation (tolerance 0.005); threshold at 80% validation sensitivity.
# Reads only saved predictions and audits: no training, no GPU. Run it on a compute node
# (srun), not a login node. Takes about 7 minutes on the Markov cluster (measured), most of it
# the bootstrap and the 10-graph mechanism runs.
#
# Usage (from the repo root, environment active):
#   bash scripts/make_report_results.sh               # refuses if results/final exists
#   bash scripts/make_report_results.sh --overwrite   # replaces results/final
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/final
if [ -d "$OUT" ]; then
  if [ "${1:-}" = "--overwrite" ]; then rm -rf "$OUT"; else
    echo "$OUT already exists. Rerun with --overwrite to replace it."; exit 1; fi
fi
mkdir -p "$OUT/robustness"
exec > >(tee "$OUT/run_log.txt") 2>&1
step() { echo; echo "===== [$(date +%H:%M:%S)] $*"; }

step "1/12 Baseline tables, 3 seeds (aggregate.py, demo2 suite)"
python src/aggregate.py --suite demo2 --seeds 0,1,2 --out "$OUT/baselines"
step "2/12 TA follow-ups: papers' setup, German credit, Credit (aggregate.py, tips suite)"
python src/aggregate.py --suite tips --out "$OUT/tips"
step "3/12 Seed robustness, 3 seeds (seeds_summary.py)"
python src/seeds_summary.py --seeds 0,1,2 --calibrate platt --out "$OUT/seeds"
step "4/12 Accuracy beyond AUROC with bootstrap CIs, calibrated (metrics.py)"
python src/metrics.py --calibrate platt --out "$OUT/metrics"
step "5/12 Accuracy metrics without calibration, for the calibration comparison"
python src/metrics.py --calibrate none --out "$OUT/robustness/metrics_uncalibrated"
step "6/12 Mechanism, group-free comparison, gate, trade-off; all 10 graphs (main settings)"
python src/mechanism.py --mismatch-model xgb --calibrate platt --out "$OUT/mechanism"
step "7/12 Robustness: mismatch from the MLP and from logistic regression"
python src/mechanism.py --mismatch-model mlp --calibrate platt --out "$OUT/robustness/mismatch_mlp"
python src/mechanism.py --mismatch-model logreg --calibrate platt --out "$OUT/robustness/mismatch_logreg"
step "8/12 Robustness: main settings without calibration"
python src/mechanism.py --mismatch-model xgb --out "$OUT/robustness/uncalibrated"
step "9/12 Graph-construction sweep summary (sweep_summary.py)"
python src/sweep_summary.py --out "$OUT/sweep"
step "10/12 Why analysis: no-graph fairness, mitigations, graph signal (why_analysis.py)"
python src/why_analysis.py --out "$OUT/why"
python src/harm_analysis.py --out "$OUT/harm"
step "11/12 Key numbers (key_numbers.py)"
python src/key_numbers.py --root "$OUT"
step "12/12 Report figures (report/make_figures.py)"
python report/make_figures.py --root "$OUT" --out report/figures

step "Privacy check"
BAD=$(find "$OUT" -type f ! -name '*.md' ! -name '*.csv' ! -name '*.png' ! -name '*.txt' | head)
IDS=$(grep -rlE 'hadm_id|subject_id' "$OUT" --include='*.csv' || true)
if [ -n "$BAD$IDS" ]; then
  echo "STOP: possible patient-level output. Do not commit until checked:"; echo "$BAD"; echo "$IDS"
  exit 1
fi
echo "OK: only .md, .csv, .png and .txt files, and no admission or patient ID columns."

COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown (load the git module)")
DIRTY=$(git status --porcelain src scripts slurm 2>/dev/null | head -5 || true)
cat > "$OUT/README.md" <<MANIFEST
# Final report results

Generated $(date '+%Y-%m-%d %H:%M') by scripts/make_report_results.sh from commit $COMMIT.
$( [ -n "$DIRTY" ] && echo "WARNING: uncommitted code changes when this ran:" && echo '```' && echo "$DIRTY" && echo '```' )

Settings: MIMIC-IV baseline graph clinical_knn10 (kNN, k = 10), 5 patient-level splits;
3 training seeds (0-2) for baselines/ and seeds/, seed 0 elsewhere; mismatch from XGBoost
scores; Platt calibration on validation; gate q chosen on validation (tolerance 0.005);
threshold at 80% validation sensitivity.

| Folder | What it supports |
|---|---|
| KEY_NUMBERS.md | Every headline number, each with its source file |
| baselines/ | Main model comparison and Δg with bootstrap CIs, 3 seeds |
| seeds/ | Seed robustness: harm, accuracy, gate, all 15 runs |
| metrics/ | AUROC, AUPRC, specificity/precision at 80% sensitivity, Brier, ECE; CIs (seed 0) |
| mechanism/ | Mismatch mechanism, group-free Δ, gated fallback, trade-off, all 10 graphs |
| robustness/ | Mismatch from MLP / logistic regression; uncalibrated runs |
| sweep/ | Graph-construction sweep: structure, degree-group overlap, Δg |
| why/ | No-graph fairness, why mitigations fail, graph signal (3 datasets) |
| harm/ | Who is harmed: neighbors, body systems, diagnoses (small cells suppressed) |
| tips/ | Papers' original setup; German credit and Credit |
| run_log.txt | Full console output of this run |

All files are aggregate. No patient-level data.
MANIFEST
step "Done. Start with $OUT/KEY_NUMBERS.md"
