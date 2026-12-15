#!/bin/bash

#SBATCH --job-name=dynamate
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=l40s
#SBATCH --time=00:15:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
# Submit from the repo root (one array task per CSV row; %1 = one at a time, or more):
#   mkdir -p slurm_logs
#   N=$(($(wc -l < plinder/batch_systems.csv) - 1))
#   sbatch --array=1-${N}%1 plinder/run_batch_kuma.sh plinder/batch_systems.csv

CSV="${1:-plinder/batch_systems.csv}"
DURATION_NS=0.1
TEMP_K=300
PH=7.4
RUNS_DIR=/work/liac/cassandra/dynamate_runs
SIF=/scratch/$USER/dynamate.sif

# this task's CSV row (+1 skips the header)
IFS=, read -r pdb_id ligand_id model < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CSV" | tr -d '\r')
ligand_args=()
[ -n "$ligand_id" ] && ligand_args=(--ligand "$ligand_id")

# the image is read-only, so give the agent's /app/.venv a writable folder per job
VENV_DIR=/scratch/$USER/dynamate_venvs/${SLURM_JOB_ID}
mkdir -p "$VENV_DIR"

echo "[$SLURM_ARRAY_TASK_ID] $(date '+%F %T') pdb_id=$pdb_id ligand_id=${ligand_id:-none} model=$model on $(hostname)"

apptainer run --nv \
    --env-file .env \
    --env PYTHONNOUSERSITE=1 \
    --bind "$RUNS_DIR/sandbox:/app/sandbox" \
    --bind "$RUNS_DIR/agent_logs:/app/agent_logs" \
    --bind "$(pwd)/my_papers:/app/my_papers" \
    --bind "$VENV_DIR:/app/.venv" \
    "$SIF" \
    --model "$model" --pdb-id "$pdb_id" "${ligand_args[@]}" \
    --duration "$DURATION_NS" --temp "$TEMP_K" --ph "$PH" --no-prompt --test