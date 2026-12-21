#!/bin/bash
# Train the PPO agent on one A100 of Narval (Digital Research Alliance of Canada).
#
# Submit from a login node, after the fetch steps (README, "On Narval"):
#   export SBATCH_ACCOUNT=def-<pi>  BBE_ROOT=$SCRATCH/brittle-brain-encoding
#   sbatch --output=$BBE_ROOT/logs/%x-%j.out slurm/train_ppo.sbatch
#
# Environment variables (all optional except the account):
#   BBE_ROOT      folder holding training/ (this clone) and wheels/
#                 (default: $SCRATCH/brittle-brain-encoding)
#   BBE_RUN_DIR   where work/ and output_data/ of this run go, so a test run never
#                 touches the real one (default: $BBE_ROOT/runs/ppo)
#   PPO_OVERRIDE  ';'-separated conf/ppo.yaml overrides, e.g. a short profiling run:
#                 PPO_OVERRIDE='max_episode=30;save_interval=10'
#   PPO_DEVICE    torch device, cuda (default) or cpu; slurm/train_ppo_cpu.sbatch
#                 runs this script on a CPU node with PPO_DEVICE=cpu
#
# The environment is rebuilt in $SLURM_TMPDIR at each job, from the Alliance
# wheelhouse and requirements-narval.txt (the Alliance asks not to keep virtual
# environments on scratch). GPU use is logged every 10 s next to the run (cuda only).
# 24 cores: the 20 emulator processes plus the trainer. Each episode's time split
# (rollout, policy, emulator wait, update) goes to work/models/ppo/timing_log.csv,
# with its steps, emulator frames and resets; env_log.csv has them per environment.
# A stopped job (time limit, scancel) continues from its last checkpoint when the
# same command is submitted again with the same BBE_RUN_DIR (README, "On Narval");
# a full run: sbatch --time=16:00:00.
#SBATCH --job-name=bbe-ppo
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=1:00:00

set -euo pipefail

BBE_ROOT=${BBE_ROOT:-$SCRATCH/brittle-brain-encoding}
BBE_RUN_DIR=${BBE_RUN_DIR:-$BBE_ROOT/runs/ppo}
PPO_DEVICE=${PPO_DEVICE:-cuda}
REPO=$BBE_ROOT/training
mkdir -p "$BBE_RUN_DIR"
cd "$REPO"
echo "job $SLURM_JOB_ID on $(hostname), training at $(git rev-parse HEAD)" \
     "$(git diff --quiet HEAD || echo '(uncommitted changes)')"
echo "run dir: $BBE_RUN_DIR; device: $PPO_DEVICE; overrides: ${PPO_OVERRIDE:-none}"

module load StdEnv/2023 gcc/12.3 opencv/4.14.0 python/3.12.4  # opencv before python
virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index --find-links "$BBE_ROOT/wheels" -r requirements-narval.txt
pip freeze > "$BBE_RUN_DIR/pip-freeze-$SLURM_JOB_ID.txt"

if [ "$PPO_DEVICE" = cuda ]; then
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total \
               --format=csv -l 10 > "$BBE_RUN_DIR/gpu-$SLURM_JOB_ID.csv" &
    GPU_LOG=$!
    trap 'kill $GPU_LOG 2>/dev/null || true' EXIT
fi

export INVOKE_WORK_DIR=$BBE_RUN_DIR/work INVOKE_OUTPUT_DATA_DIR=$BBE_RUN_DIR/output_data
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::DeprecationWarning
python slurm/check_env.py $([ "$PPO_DEVICE" = cuda ] && echo --cuda)
invoke run-spawns
# Each output line gets a Unix timestamp, to time the episodes.
invoke run-train-ppo --device "$PPO_DEVICE" ${PPO_OVERRIDE:+--override "$PPO_OVERRIDE"} 2>&1 \
    | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done
echo "done at $(date -Is)"
