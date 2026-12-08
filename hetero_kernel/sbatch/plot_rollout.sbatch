#!/bin/bash
#SBATCH -J hetero-plot
#SBATCH -p IAI_SLURM_3090
#SBATCH -q singlegpu
#SBATCH -t 03:00:00
#SBATCH -c 8
#SBATCH -o hetero_kernel/results/logs/plot_rollout_%x-%j.out
#SBATCH -e hetero_kernel/results/logs/plot_rollout_%x-%j.err

# 用法：TAG=b_v0|b_v1|b_v2 [MODES="F R"] sbatch --export=ALL,TAG=b_v0 ...
set -euo pipefail
TAG="${TAG:?set TAG=b_v0|b_v1|b_v2}"
MODES="${MODES:-F R}"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p hetero_kernel/results/logs

echo "host=$(hostname) date=$(date '+%F %T') tag=${TAG} modes=${MODES}"
sha256sum hetero_kernel/scripts/plot_rollout.py hetero_kernel/src/model.py \
  hetero_kernel/src/kernel.py
ls data/processed/centroid/flight_*.npz | wc -l
python -c "import numpy, scipy, matplotlib; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"

python -u hetero_kernel/scripts/plot_rollout.py \
  --run "hetero_kernel/results/run_${TAG}" \
  --modes ${MODES} --flights 11 21 43 46
echo "HETERO_PLOT_DONE ${TAG}"
