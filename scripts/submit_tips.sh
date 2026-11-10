#!/bin/bash
# Submit all TA follow-up runs as a chain: each job starts after the previous one ends,
# so we only ever hold one of the class's shared GPUs.
# Usage (from the repo root, after benchmarks.py has built bail and credit):
#   bash scripts/submit_tips.sh
set -e
J1=$(sbatch --parsable slurm/tips_run.sh full clinical_knn10 paper race)
J2=$(sbatch --parsable --dependency=afterany:$J1 slurm/tips_run.sh german provided paper gender)
J3=$(sbatch --parsable --dependency=afterany:$J2 slurm/tips_run.sh bail provided structural)
J4=$(sbatch --parsable --dependency=afterany:$J3 slurm/tips_run.sh bail provided paper dataset)
# Credit's graph has 1.4M edges: ask for a 24 GB GPU so GAT fits in memory.
J5=$(sbatch --parsable --dependency=afterany:$J4 -C gpu4090 slurm/tips_run.sh credit provided structural)
J6=$(sbatch --parsable --dependency=afterany:$J5 -C gpu4090 slurm/tips_run.sh credit provided paper dataset)
echo "Submitted: MIMIC paper $J1 | German paper $J2 | Bail $J3, $J4 | Credit $J5, $J6"
echo "Check progress with: squeue -u \$USER"
