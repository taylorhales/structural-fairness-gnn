#!/bin/bash
#SBATCH -A csds447
#SBATCH -p markov_gpu
#SBATCH -C "gpu2080|gpu4090|gpul40s"
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -o slurm/%x-%j.out
# Graph-construction sweep, one graph per job: build the graph (seconds; skipped if it
# already exists), then train the MLP and the six graph models on 5 splits and audit them.
# Logistic regression and XGBoost are skipped: they don't use the graph, so their results
# would be identical for every construction.
# Usage: sbatch slurm/sweep_run.sh <graph_name> <graph.py flags...>
#   e.g. sbatch slurm/sweep_run.sh clinical_knn5 --construction knn --k 5
GRAPH=$1
shift
MODELS="mlp,gcn,sage,gat,degfair,fairgnn,nifty"
module load Miniconda3/25.7.0-2
eval "$(conda shell.bash hook)"
conda activate /mnt/vstor/courses/csds447/$USER/envs/sfgnn
cd ~/structural-fairness-gnn
nvidia-smi -L
NODES=/mnt/vstor/courses/csds447/$USER/work/full/graphs/$GRAPH/nodes.parquet
if [ ! -f "$NODES" ]; then
  echo "===== building $GRAPH ====="
  python src/graph.py "$@" || exit 1
fi
for SPLIT in 0 1 2 3 4; do
  echo "===== $GRAPH split $SPLIT ====="
  python src/train.py --graph "$GRAPH" --split "$SPLIT" --seed 0 --models "$MODELS" || exit 1
  python src/evaluate.py --graph "$GRAPH" --split "$SPLIT" --seed 0 || exit 1
done
