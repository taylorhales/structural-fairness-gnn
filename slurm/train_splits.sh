#!/bin/bash
#SBATCH -A csds447
#SBATCH -p markov_gpu
#SBATCH -C "gpu2080|gpu4090"
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 06:00:00
#SBATCH -o slurm/%x-%j.out
# Train every model and run the audit on all 5 splits, one after another on ONE GPU
# (keeps us inside the class's shared 6-GPU limit).
# Usage: sbatch slurm/train_splits.sh [graph_name] [seed]
GRAPH=${1:-clinical_knn10}
SEED=${2:-0}
module load Miniconda3/25.7.0-2
eval "$(conda shell.bash hook)"
conda activate /mnt/vstor/courses/csds447/$USER/envs/sfgnn
cd ~/structural-fairness-gnn
nvidia-smi -L
for SPLIT in 0 1 2 3 4; do
  echo "===== $GRAPH split $SPLIT seed $SEED ====="
  python src/train.py --graph "$GRAPH" --split "$SPLIT" --seed "$SEED" || exit 1
  python src/evaluate.py --graph "$GRAPH" --split "$SPLIT" --seed "$SEED" || exit 1
done
