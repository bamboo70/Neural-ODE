#!/bin/bash
#SBATCH -J kode-stage2
#SBATCH -p IAI_SLURM_3090
#SBATCH -w node003
#SBATCH --gres=gpu:1
#SBATCH -q singlegpu
#SBATCH -t 1-00:00:00
#SBATCH -o kernel_ode/results/stage2_slurm-%j.out
#SBATCH -e kernel_ode/results/stage2_slurm-%j.err

set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
mkdir -p kernel_ode/results

echo "host=$(hostname) date=$(date '+%F %T')"
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -u kernel_ode/scripts/train.py --stage 2 --tag base
python -u kernel_ode/scripts/eval.py --run kernel_ode/results/run_base
python -u kernel_ode/scripts/plot.py --run kernel_ode/results/run_base
echo "KODE_STAGE2_DONE"
