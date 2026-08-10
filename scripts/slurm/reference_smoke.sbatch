#!/bin/bash
#SBATCH --job-name=arcas-ref-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000a:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/test_DB/simulation_results/reference_smoke_v1/logs/%x_%A_%a.out
#SBATCH --error=/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/test_DB/simulation_results/reference_smoke_v1/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=/home/users/sihyun/03_GEN/18_ARCAS_package
PYTHON_BIN=/home/users/sihyun/.conda/envs/multi/bin/python
CAMPAIGN_CONFIG=${ARCAS_CAMPAIGN_CONFIG:-${PROJECT_ROOT}/configs/campaigns/reference_smoke.yaml}
MODE=${ARCAS_CAMPAIGN_MODE:?ARCAS_CAMPAIGN_MODE must be energy, relax, adsorb, or pbc-audit}

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export ARCAS_CONFIG_ROOT="${PROJECT_ROOT}/configs"

if [[ "${MODE}" == "adsorb" ]]; then
    SHARD=${SLURM_ARRAY_TASK_ID:?adsorb mode requires a Slurm array task ID}
    exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/validation_with_legacy/compare_reference_campaign.py" \
        --campaign "${CAMPAIGN_CONFIG}" adsorb --shard "${SHARD}"
fi

exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/validation_with_legacy/compare_reference_campaign.py" \
    --campaign "${CAMPAIGN_CONFIG}" "${MODE}"
