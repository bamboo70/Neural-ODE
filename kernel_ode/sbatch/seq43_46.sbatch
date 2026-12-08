#!/bin/bash
#SBATCH -J kode-seq43-46
#SBATCH -p IAI_SLURM_3090
#SBATCH -w node010
#SBATCH -q singlegpu
#SBATCH -t 06:00:00
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -o kernel_ode/results/seq43_46-%j.out
#SBATCH -e kernel_ode/results/seq43_46-%j.err

set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
mkdir -p kernel_ode/results

echo "host=$(hostname) date=$(date '+%F %T')"
sha256sum kernel_ode/scripts/train_seq43_46.py kernel_ode/src/engine.py \
  kernel_ode/src/kernels.py kernel_ode/src/config.py
python -c "import torch; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0))"
python -u kernel_ode/scripts/train_seq43_46.py \
  --tag seq_f3_43_46 \
  --out kernel_ode/results/run_seq_f3_43_46 \
  --device cuda
echo "KODE_SEQ43_46_DONE"
