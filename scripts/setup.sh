#!/usr/bin/env bash
# One-step setup for the structural-fairness project on the Markov cluster.
#
#   bash scripts/setup.sh                  # demo mode: open-access MIMIC-IV Demo, full pipeline
#   bash scripts/setup.sh --full           # full MIMIC-IV v3.1 (PhysioNet credentials required)
#   bash scripts/setup.sh --skip-download  # environment and config only
#   bash scripts/setup.sh --no-run         # set everything up but don't run the pipeline
#
# Steps: private course folder -> conda -> Python environment -> config ->
#        data and CCSR mapping -> pipeline (cohort, graph, train, evaluate).
# Safe to re-run: every step skips work that is already done.
#
# Overridable settings (environment variables):
#   COURSE_DIR    default /mnt/vstor/courses/csds447/$USER
#   ENV_PREFIX    default $COURSE_DIR/envs/sfgnn
#   CONDA_MODULE  default Miniconda3/25.7.0-2

set -euo pipefail

MODE="demo"; DOWNLOAD=1; RUN=1
usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --demo) MODE="demo" ;;
    --full) MODE="full" ;;
    --skip-download) DOWNLOAD=0 ;;
    --no-run) RUN=0 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
  shift
done

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COURSE_DIR="${COURSE_DIR:-/mnt/vstor/courses/csds447/$USER}"
ENV_PREFIX="${ENV_PREFIX:-$COURSE_DIR/envs/sfgnn}"
CONDA_MODULE="${CONDA_MODULE:-Miniconda3/25.7.0-2}"
CCSR_VERSION="v2026-1"
CFG="$REPO_DIR/configs/paths.yaml"

step() { echo; echo "==> $*"; }
cfg_get() { awk -v k="$1:" '$1 == k { print $2 }' "$CFG"; }

# ------------------------------------------------------------------------------
step "[1/6] Private course folder: $COURSE_DIR"
mkdir -p "$COURSE_DIR"
chmod 700 "$COURSE_DIR"                         # MIMIC data use agreement: only you
mkdir -p "$COURSE_DIR"/{envs,conda_pkgs,pip_cache,ref,work}
ls -ld "$COURSE_DIR"

# ------------------------------------------------------------------------------
step "[2/6] Conda ($CONDA_MODULE)"
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
    if [[ -f "$f" ]]; then set +u; source "$f"; set -u; break; fi
  done
fi
if type module >/dev/null 2>&1; then
  set +u; module load "$CONDA_MODULE" || echo "   (could not load $CONDA_MODULE; trying conda on PATH)"; set -u
fi
command -v conda >/dev/null 2>&1 || { echo "ERROR: conda not found. Run 'module spider Miniconda3'."; exit 1; }
set +u; eval "$(conda shell.bash hook)"; set -u
# Keep package caches out of the 25 GB home quota.
export CONDA_PKGS_DIRS="$COURSE_DIR/conda_pkgs"
export PIP_CACHE_DIR="$COURSE_DIR/pip_cache"
conda --version

# ------------------------------------------------------------------------------
step "[3/6] Python environment: $ENV_PREFIX"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  conda create -y -p "$ENV_PREFIX" -c conda-forge --override-channels python=3.11 pip
else
  echo "   environment exists, reusing it"
fi
set +u; conda activate "$ENV_PREFIX"; set -u
pip install -q -r "$REPO_DIR/requirements.txt"
python -c "import torch, torch_geometric, xgboost, duckdb; \
print('   python OK | torch', torch.__version__, '| pyg', torch_geometric.__version__, \
'| cuda available:', torch.cuda.is_available())"

# ------------------------------------------------------------------------------
step "[4/6] Config: $CFG"
if [[ ! -f "$CFG" ]]; then
  sed "s/YOUR_CASE_ID/$USER/g" "$REPO_DIR/configs/paths.example.yaml" > "$CFG"
  echo "   created from paths.example.yaml"
else
  echo "   exists, leaving it as is"
fi
grep -q '^ccsr_file:' "$CFG" || \
  echo "ccsr_file: $COURSE_DIR/ref/DXCCSR-$CCSR_VERSION/DXCCSR_$CCSR_VERSION.csv" >> "$CFG"
cat "$CFG"
MIMIC_DIR="$(cfg_get mimic_dir)"
DEMO_DIR="$(cfg_get mimic_demo_dir)"
CCSR_FILE="$(cfg_get ccsr_file)"

# ------------------------------------------------------------------------------
step "[5/6] Data"
if [[ "$DOWNLOAD" -eq 1 ]]; then
  # CCSR mapping (public, AHRQ HCUP)
  if [[ ! -f "$CCSR_FILE" ]]; then
    wget -q -N -P "$COURSE_DIR/ref" "https://hcup-us.ahrq.gov/toolssoftware/ccsr/DXCCSR-$CCSR_VERSION.zip"
    unzip -q -o "$COURSE_DIR/ref/DXCCSR-$CCSR_VERSION.zip" -d "$COURSE_DIR/ref"
  fi
  echo "   CCSR: $CCSR_FILE"

  if [[ "$MODE" == "demo" ]]; then
    if [[ ! -f "$DEMO_DIR/admissions.csv.gz" ]]; then
      echo "   downloading MIMIC-IV Demo v2.2 (open access, no credentials)"
      wget -q -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P "$(dirname "$DEMO_DIR")" \
        https://physionet.org/files/mimic-iv-demo/2.2/hosp/
    fi
    echo "   demo data: $DEMO_DIR"
  else
    NEEDED=(admissions patients diagnoses_icd d_labitems labevents prescriptions)
    MISSING=0
    for t in "${NEEDED[@]}"; do [[ -f "$MIMIC_DIR/$t.csv.gz" ]] || MISSING=1; done
    if [[ "$MISSING" -eq 1 ]]; then
      echo "   MIMIC-IV v3.1 requires PhysioNet credentialed access."
      echo "   This download is several GB; keep this terminal open until it finishes."
      read -rp "   PhysioNet username: " PN_USER
      wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P "$(dirname "$MIMIC_DIR")" \
        --user "$PN_USER" --ask-password https://physionet.org/files/mimiciv/3.1/hosp/
      wget -q -N -P "$(dirname "$MIMIC_DIR")" --user "$PN_USER" --ask-password \
        https://physionet.org/files/mimiciv/3.1/SHA256SUMS.txt
    fi
    SUMS="$(dirname "$MIMIC_DIR")/SHA256SUMS.txt"
    if [[ -f "$SUMS" ]]; then
      PATTERN="hosp/($(IFS='|'; echo "${NEEDED[*]}"))\.csv\.gz$"
      LINES="$(grep -E "$PATTERN" "$SUMS" || true)"
      if [[ -n "$LINES" ]]; then
        echo "   verifying checksums for the tables this project uses"
        ( cd "$(dirname "$MIMIC_DIR")" && echo "$LINES" | sha256sum -c - )
      else
        echo "   WARNING: no matching lines in $SUMS; check its format and verify by hand"
      fi
    fi
    echo "   MIMIC-IV data: $MIMIC_DIR"
  fi
else
  echo "   skipped (--skip-download)"
fi

# ------------------------------------------------------------------------------
step "[6/6] Pipeline"
cd "$REPO_DIR"
if [[ "$RUN" -eq 0 ]]; then
  echo "   skipped (--no-run)"
elif [[ "$MODE" == "demo" ]]; then
  PIPE="python src/cohort.py --demo \
     && python src/graph.py --demo --kappa 10 \
     && python src/train.py --demo --graph clinical_k10 \
     && python src/evaluate.py --demo --graph clinical_k10 --min-positives 2 --bootstrap 200"
  # Run on a compute node, not the login node (cluster policy).
  if command -v srun >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "   requesting a small CPU node (may wait in the queue briefly)"
    srun -A csds447 -p markov_cpu -c 2 --mem=4G -t 00:30:00 bash -c "$PIPE"
  else
    bash -c "$PIPE"
  fi
  WORK="$(cfg_get work_dir)/demo"
  echo
  echo "Done. Outputs:"
  echo "   dataset summary : $WORK/summary.json"
  echo "   graph summary   : $WORK/graphs/clinical_k10/summary.json"
  echo "   fairness audits : $WORK/runs/clinical_k10/split0_seed0/*_audit.json"
  echo "   audit table     : $WORK/runs/clinical_k10/split0_seed0/audit_table.csv"
else
  echo "   Full data is too large for an interactive run. Submit the batch jobs:"
  echo "     sbatch slurm/cohort_full.sh"
  echo "   then graph, train, and evaluate (see README, 'Running on full MIMIC-IV')."
fi
