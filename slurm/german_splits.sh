#!/bin/bash
#SBATCH -A csds447
#SBATCH -p markov_cpu
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 02:00:00
#SBATCH -o slurm/%x-%j.out
# Second dataset: German credit. Builds it, then trains every model and runs the
# audit on all 5 splits. Small (1,000 nodes), so a CPU node is enough.
# Usage: sbatch slurm/german_splits.sh
module load Miniconda3/25.7.0-2
eval "$(conda shell.bash hook)"
conda activate /mnt/vstor/courses/csds447/$USER/envs/sfgnn
cd ~/structural-fairness-gnn
python src/german.py || exit 1
for SPLIT in 0 1 2 3 4; do
  echo "===== german split $SPLIT seed 0 ====="
  python src/train.py --dataset german --graph provided --split "$SPLIT" --seed 0 --threads 4 || exit 1
  python src/evaluate.py --dataset german --graph provided --split "$SPLIT" --seed 0 || exit 1
done
