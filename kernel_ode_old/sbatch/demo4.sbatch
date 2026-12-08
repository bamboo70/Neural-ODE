#!/bin/bash
#SBATCH -J kode-demo4
#SBATCH -p IAI_SLURM_3090
#SBATCH -w node010
#SBATCH -q debug
#SBATCH -t 01:00:00
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -o kernel_ode/results/demo4-%j.out
#SBATCH -e kernel_ode/results/demo4-%j.err

set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
mkdir -p kernel_ode/results

echo "host=$(hostname) date=$(date '+%F %T')"
sha256sum kernel_ode/scripts/train_demo4.py kernel_ode/src/engine.py
python -c "import torch; print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0))"
python -u kernel_ode/scripts/train_demo4.py --flights 11 21 43 46 --tag demo4 --device cuda
python -u kernel_ode/scripts/eval.py --run kernel_ode/results/run_demo4 --device cuda
python -u kernel_ode/scripts/plot.py --run kernel_ode/results/run_demo4
echo "KODE_DEMO4_DONE"
