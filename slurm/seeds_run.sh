#!/bin/bash
#SBATCH -A csds447
#SBATCH -p markov_gpu
#SBATCH -C "gpu2080|gpu4090|gpul40s"
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 08:00:00
#SBATCH -o slurm/%x-%j.out
# Seed robustness: retrain all 9 models (logreg, MLP, XGBoost and the six graph models) on
# the baseline graph for one extra training seed, on all 5 splits, one after another on ONE
# GPU. Writes to runs/clinical_knn10/split<k>_seed<seed>/, so seed-0 results are untouched.
# Usage: sbatch slurm/seeds_run.sh <seed>      (seed must be 1 or higher)
SEED=$1
GRAPH=clinical_knn10
if [ -z "$SEED" ] || [ "$SEED" -lt 1 ]; then
  echo "Give a seed of 1 or higher (seed 0 already exists)."; exit 1
fi
module load Miniconda3/25.7.0-2
eval "$(conda shell.bash hook)"
conda activate /mnt/vstor/courses/csds447/$USER/envs/sfgnn
cd ~/structural-fairness-gnn
nvidia-smi -L
for SPLIT in 0 1 2 3 4; do
  echo "===== $GRAPH split $SPLIT seed $SEED ====="
  python src/train.py --graph "$GRAPH" --split "$SPLIT" --seed "$SEED" \
    --models logreg,mlp,xgb,gcn,sage,gat,degfair,fairgnn,nifty || exit 1
  python src/evaluate.py --graph "$GRAPH" --split "$SPLIT" --seed "$SEED" || exit 1
done
