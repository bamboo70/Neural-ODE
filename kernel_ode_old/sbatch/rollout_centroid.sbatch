#!/bin/bash
#SBATCH -J kode-rollout-centroid
#SBATCH -p IAI_SLURM_3090
#SBATCH -w node010
#SBATCH -q singlegpu
#SBATCH -t 03:00:00
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -o kernel_ode/results/rollout_centroid-%j.out
#SBATCH -e kernel_ode/results/rollout_centroid-%j.err

set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
mkdir -p kernel_ode/results

echo "host=$(hostname) date=$(date '+%F %T')"
sha256sum kernel_ode/scripts/plot_rollout_centroid.py \
  kernel_ode/scripts/plot_rollout_stages.py \
  kernel_ode/src/rollout.py kernel_ode/src/data.py
ls data/processed/centroid/flight_*.npz | wc -l
python -c "import torch; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0))"
python -u kernel_ode/scripts/plot_rollout_centroid.py \
  --run kernel_ode/results/run_demo4 \
  --stages 0a 0b 1 2 --flights 11 21 43 46 \
  --out kernel_ode/results/run_demo4/rollout_centroid \
  --device cuda
echo "KODE_ROLLOUT_CENTROID_DONE"
