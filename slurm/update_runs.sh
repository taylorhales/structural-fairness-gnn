#!/bin/bash
#SBATCH -A csds447
#SBATCH -p markov_cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o slurm/%x-%j.out
# Demo 2 update for runs that already exist: train the vanilla logistic regression
# baseline, then rerun the audit for every model (adds accuracy, F1, statistical parity).
# The other models are NOT retrained, so their predictions stay exactly as they were.
# CPU only. Usage:
#   sbatch slurm/update_runs.sh full clinical_knn10
#   sbatch slurm/update_runs.sh full clinical_k1
#   sbatch slurm/update_runs.sh german provided
DATASET=${1:-full}
GRAPH=${2:-clinical_knn10}
FLAG=""
if [ "$DATASET" != "full" ]; then FLAG="--dataset $DATASET"; fi
module load Miniconda3/25.7.0-2
eval "$(conda shell.bash hook)"
conda activate /mnt/vstor/courses/csds447/$USER/envs/sfgnn
cd ~/structural-fairness-gnn
for SPLIT in 0 1 2 3 4; do
  echo "===== $DATASET $GRAPH split $SPLIT ====="
  python src/train.py $FLAG --graph "$GRAPH" --split "$SPLIT" --seed 0 --models logreg --device cpu --threads 4 || exit 1
  python src/evaluate.py $FLAG --graph "$GRAPH" --split "$SPLIT" --seed 0 || exit 1
done
