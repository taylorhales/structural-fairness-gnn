#!/bin/bash
#SBATCH -A csds447
#SBATCH -p markov_gpu
#SBATCH -C "gpu2080|gpu4090"
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH -o slurm/%x-%j.out
# Train all baselines and run the fairness audit on full MIMIC-IV.
# Usage: sbatch slurm/train_full.sh [graph_name] [split] [seed]
GRAPH=${1:-clinical_knn10}
SPLIT=${2:-0}
SEED=${3:-0}
module load Miniconda3/25.7.0-2
eval "$(conda shell.bash hook)"
conda activate /mnt/vstor/courses/csds447/$USER/envs/sfgnn
cd ~/structural-fairness-gnn
nvidia-smi -L
python src/train.py --graph "$GRAPH" --split "$SPLIT" --seed "$SEED"
python src/evaluate.py --graph "$GRAPH" --split "$SPLIT" --seed "$SEED"
