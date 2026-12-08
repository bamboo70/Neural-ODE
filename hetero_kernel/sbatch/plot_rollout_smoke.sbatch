#!/bin/bash
#SBATCH -J hetero-plot-smoke
#SBATCH -p IAI_SLURM_3090
#SBATCH -q debug
#SBATCH -t 00:40:00
#SBATCH -c 8
#SBATCH -o hetero_kernel/results/logs/plot_rollout_smoke-%j.out
#SBATCH -e hetero_kernel/results/logs/plot_rollout_smoke-%j.err

set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p hetero_kernel/results/logs

echo "host=$(hostname) date=$(date '+%F %T')"
sha256sum hetero_kernel/scripts/plot_rollout.py
ls data/processed/centroid/flight_*.npz | wc -l

python -u hetero_kernel/scripts/plot_rollout.py \
  --run hetero_kernel/results/run_b_v2 \
  --modes F R --flights 11 --anchor-stride 80 --max-frames 40 \
  --no-gif --no-baseline \
  --out hetero_kernel/results/run_b_v2/rollout_smoke
echo "HETERO_PLOT_SMOKE_DONE"
