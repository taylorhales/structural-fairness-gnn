#!/bin/bash
#SBATCH -A csds447
#SBATCH -p markov_gpu
#SBATCH -C "gpu2080|gpu4090"
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 06:00:00
#SBATCH -o slurm/%x-%j.out
# TA follow-up experiments: all 9 models + audit on 5 splits, in one setting.
#   structural = our setup (sensitive group = low degree, no demographic inputs)
#   paper      = the papers' setup (demographic sensitive attribute, also a model input,
#                NIFTY's counterfactual view restored); runs saved with tag "paper"
# Usage: sbatch slurm/tips_run.sh <full|german|bail|credit> <graph> <structural|paper> [sens]
#   sens for paper mode: race (MIMIC), gender (German), dataset (Bail, Credit)
DATASET=$1
GRAPH=$2
MODE=$3
SENS=$4
DATA_FLAG=""
if [ "$DATASET" != "full" ]; then DATA_FLAG="--dataset $DATASET"; fi
TRAIN_EXTRA=""
EVAL_EXTRA=""
if [ "$MODE" = "paper" ]; then
  TRAIN_EXTRA="--sens $SENS --sens-input --tag paper"
  EVAL_EXTRA="--tag paper"
fi
module load Miniconda3/25.7.0-2
eval "$(conda shell.bash hook)"
conda activate /mnt/vstor/courses/csds447/$USER/envs/sfgnn
cd ~/structural-fairness-gnn
nvidia-smi -L
for SPLIT in 0 1 2 3 4; do
  echo "===== $DATASET $GRAPH $MODE split $SPLIT ====="
  python src/train.py $DATA_FLAG --graph "$GRAPH" --split "$SPLIT" --seed 0 $TRAIN_EXTRA || exit 1
  python src/evaluate.py $DATA_FLAG --graph "$GRAPH" --split "$SPLIT" --seed 0 $EVAL_EXTRA || exit 1
done
