#!/bin/bash
# Submit the extra-seed runs as a chain: seed 2 starts only after seed 1 ends, so we hold
# at most one of the class's shared GPUs.
# Usage (from the repo root, on a login node): bash scripts/submit_seeds.sh
set -e
J1=$(sbatch --parsable slurm/seeds_run.sh 1)
J2=$(sbatch --parsable --dependency=afterany:$J1 slurm/seeds_run.sh 2)
echo "Submitted: seed 1 job $J1, seed 2 job $J2 (starts after $J1)"
echo "Check progress with: squeue -u \$USER"
