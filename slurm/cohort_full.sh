
#!/bin/bash

#SBATCH -A csds447

#SBATCH -p markov_cpu

#SBATCH -c 4

#SBATCH --mem=16G

#SBATCH -t 02:00:00

#SBATCH -o slurm/%x-%j.out

module load Miniconda3/25.7.0-2

eval "$(conda shell.bash hook)"

conda activate /mnt/vstor/courses/csds447/$USER/envs/sfgnn

cd ~/structural-fairness-gnn

python src/cohort.py --sample-patients 12000 --threads 4 --memory-limit 12GB

