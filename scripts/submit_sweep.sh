#!/bin/bash
# Submit the graph-construction sweep as a chain: each job starts after the previous one
# ends, so we hold at most one of the class's shared GPUs. The baseline (clinical_knn10)
# and the global graph (clinical_k1) already have results and are not rerun.
# Usage (from the repo root, on a login node): bash scripts/submit_sweep.sh
set -e
PREV=""
submit() {   # submit <extra sbatch flags...> -- <sweep_run.sh args...>
  local extra=()
  while [ "$1" != "--" ]; do extra+=("$1"); shift; done
  shift
  local dep=()
  [ -n "$PREV" ] && dep=(--dependency=afterany:$PREV)
  PREV=$(sbatch --parsable "${dep[@]}" "${extra[@]}" slurm/sweep_run.sh "$@")
  echo "  $PREV  $1"
}
echo "Submitting graph-construction sweep:"
submit -- clinical_knn5         --construction knn --k 5
submit -- clinical_knn20        --construction knn --k 20
# k = 50 has ~2.5x the edges of k = 20: ask for a 24-48 GB GPU so GAT fits in memory.
submit -C "gpu4090|gpul40s" -- clinical_knn50 --construction knn --k 50
submit -- clinical_knn10_mutual --construction knn --k 10 --mutual
submit -- clinical_knn10_unw    --construction knn --k 10 --unweighted
submit -- labs_knn10            --source labs --construction knn --k 10
submit -- diagnoses_knn10       --source diagnoses --construction knn --k 10
submit -- medications_knn10     --source medications --construction knn --k 10
echo "Check progress with: squeue -u \$USER"
