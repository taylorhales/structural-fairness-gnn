#!/usr/bin/env bash
# Quick reproduction, any machine with Python 3.11/3.12 (no GPU, no credentials).
#
#   bash scripts/quick_demo.sh              # all three parts (~3-5 minutes on a laptop CPU)
#   bash scripts/quick_demo.sh --figures    # part 1 only (seconds, no download)
#
# Part 1  Rebuild the report's figures and every headline number from the committed aggregate
#         results in results/final/, and check KEY_NUMBERS.md comes out identical.
# Part 2  Download the open-access MIMIC-IV Demo + CCSR mapping (~20 MB), see get_demo_data.py.
# Part 3  Run the whole pipeline on the demo: cohort -> kNN graph (k = 10) -> train all 9
#         models on 5 splits -> fairness audit (Delta_g) -> mismatch mechanism and the gate.
#         The demo has ~120 admissions, so its numbers are NOT the report's numbers; this part
#         shows the full code path runs end to end and produces the same tables.
#
# Install dependencies first (README, "Setup"). Set PYTHON=/path/to/python to pick one.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
OUT=results/quick_demo
CFG=configs/paths.demo.yaml
FIGURES_ONLY=0
[[ "${1:-}" == "--figures" ]] && FIGURES_ONLY=1
step() { echo; echo "==> [$(date +%H:%M:%S)] $*"; }
START=$(date +%s)

"$PY" -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11+ needed'" || exit 1
mkdir -p "$OUT"

# ------------------------------------------------------------------------- part 1
step "1/3 Report figures and key numbers from results/final (no data needed)"
if [[ -f results/final/seeds/per_run.csv ]]; then
  "$PY" report/make_figures.py --root results/final --out "$OUT/figures"
  TMP="$(mktemp -d)"
  cp -r results/final "$TMP/final"
  "$PY" src/key_numbers.py --root "$TMP/final" > /dev/null
  if diff -q "$TMP/final/KEY_NUMBERS.md" results/final/KEY_NUMBERS.md > /dev/null; then
    echo "   KEY_NUMBERS.md regenerated from the CSVs: identical to the committed file."
  else
    echo "   WARNING: regenerated KEY_NUMBERS.md differs from the committed one:"
    diff "$TMP/final/KEY_NUMBERS.md" results/final/KEY_NUMBERS.md | head -20 || true
  fi
  cp "$TMP/final/KEY_NUMBERS.md" "$OUT/KEY_NUMBERS.md"
  rm -rf "$TMP"
  echo "   figures: $OUT/figures/  (compare with report Figures 1-3)"
else
  echo "   results/final/ not found; skipping."
fi
[[ "$FIGURES_ONLY" -eq 1 ]] && exit 0

# ------------------------------------------------------------------------- part 2
step "2/3 Open-access demo data"
"$PY" scripts/get_demo_data.py --config "$CFG"

# ------------------------------------------------------------------------- part 3
step "3/3 Full pipeline on the MIMIC-IV Demo (CPU)"
C=(--config "$CFG")
"$PY" src/cohort.py --demo "${C[@]}" > "$OUT/cohort.log"
"$PY" src/graph.py --demo --construction knn --k 10 "${C[@]}" > "$OUT/graph.log"
for SPLIT in 0 1 2 3 4; do
  echo "   split $SPLIT: train 9 models, audit"
  "$PY" src/train.py --demo --graph clinical_knn10 --split "$SPLIT" --seed 0 \
      --device cpu "${C[@]}" > "$OUT/train_split$SPLIT.log"
  "$PY" src/evaluate.py --demo --graph clinical_knn10 --split "$SPLIT" --seed 0 \
      --min-positives 2 --bootstrap 200 "${C[@]}" > "$OUT/evaluate_split$SPLIT.log"
done
"$PY" src/mechanism.py --demo --graphs clinical_knn10 --mismatch-model xgb --calibrate platt \
    "${C[@]}" --out "$OUT/mechanism" > "$OUT/mechanism.log"

echo
echo "Gate before/after on the demo (same table as results/final/mechanism/gated.md):"
sed -n '/^| /p' "$OUT/mechanism/gated.md" | head -9
echo
echo "Done in $(( $(date +%s) - START )) s. Outputs (all aggregate) in $OUT/:"
echo "   figures/            report Figures 1-3 rebuilt from results/final"
echo "   KEY_NUMBERS.md      every headline number in the report, rebuilt"
echo "   mechanism/          mismatch mechanism, group-free Delta, gate, trade-off (demo data)"
echo "   *.log               console output of each step"
echo "Per-split audits (Delta_g by degree group) are in demo_data/work/demo/runs/clinical_knn10/."
