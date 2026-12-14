#!/bin/bash
# Builds the dynamate Docker image, then runs one unattended (--no-prompt) DynaMate job per row of a
# pdb_id,ligand_id,model CSV, one after the other. Run it from anywhere, e.g. in tmux:
#     bash plinder/run_batch.sh [plinder/batch_systems.csv]
#     bash plinder/run_batch.sh plinder/batch_systems_protein_only.csv     (empty ligand_id: protein-only run)
# Logs and outputs go to agent_logs/ and sandbox/ (mounted into the container), as for a single run.

cd "$(dirname "$0")/.." || exit 1
CSV="${1:-plinder/batch_systems.csv}"
DURATION_NS=0.1
TEMP_K=300
PH=7.4

docker build -t dynamate -f ./docker/Dockerfile . || { echo "docker build failed"; exit 1; }

N=$(($(wc -l < "$CSV") - 1))
i=0
# the CSV is read on fd 3: docker run -i would otherwise consume the remaining rows from stdin
while IFS=, read -r pdb_id ligand_id model <&3; do
    i=$((i + 1))
    # empty ligand_id (protein-only systems): no --ligand, DynaMate then simulates the protein alone
    ligand_args=()
    [ -n "$ligand_id" ] && ligand_args=(--ligand "$ligand_id")
    echo "[$i/$N] $(date '+%Y-%m-%d %H:%M:%S') launched: pdb_id=$pdb_id ligand_id=${ligand_id:-none} model=$model duration=${DURATION_NS}ns temp=${TEMP_K}K ph=${PH}"
    # --gpus all: the default Docker runtime here (runc) does not expose the GPU, and the CUDA GROMACS needs it
    docker run -it --rm --gpus all --env-file .env \
        -v "$(pwd)/sandbox:/app/sandbox" \
        -v "$(pwd)/agent_logs:/app/agent_logs" \
        -v "$(pwd)/my_papers:/app/my_papers" \
        dynamate --model "$model" --pdb-id "$pdb_id" "${ligand_args[@]}" --duration "$DURATION_NS" --temp "$TEMP_K" --ph "$PH" --no-prompt --test
done 3< <(tail -n +2 "$CSV" | tr -d '\r')

echo "$(date '+%Y-%m-%d %H:%M:%S') all $N systems done"
