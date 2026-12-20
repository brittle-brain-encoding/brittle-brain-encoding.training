#!/bin/bash
# Train the PPO agent on a CPU node of Narval, without a GPU: slurm/train_ppo.sbatch
# with PPO_DEVICE=cpu, and torch using the job's cores. Same environment variables;
# submit the same way (README, "On Narval"):
#   sbatch --output=$BBE_ROOT/logs/%x-%j.out slurm/train_ppo_cpu.sbatch
# 24 cores: the 20 emulator processes, plus room for torch's update.
#SBATCH --job-name=bbe-ppo-cpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=2:00:00

set -euo pipefail
export PPO_DEVICE=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
exec bash "${BBE_ROOT:-$SCRATCH/brittle-brain-encoding}/training/slurm/train_ppo.sbatch"
