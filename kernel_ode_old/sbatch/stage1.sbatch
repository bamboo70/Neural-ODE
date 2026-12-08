#!/bin/bash
#SBATCH -J kode-stage1
#SBATCH -p IAI_SLURM_3090
#SBATCH -w node003
#SBATCH --gres=gpu:1
#SBATCH -q singlegpu
#SBATCH -t 1-00:00:00
#SBATCH -o kernel_ode/results/stage1_slurm-%j.out
#SBATCH -e kernel_ode/results/stage1_slurm-%j.err

set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
mkdir -p kernel_ode/results

echo "host=$(hostname) date=$(date '+%F %T')"
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -u kernel_ode/scripts/train.py --stage 1 --tag base
echo "KODE_STAGE1_DONE"
