#!/bin/bash
#SBATCH -J kode-smoke-gpu
#SBATCH -p IAI_SLURM_3090
#SBATCH -w node010
#SBATCH -q debug
#SBATCH -t 00:40:00
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -o kernel_ode/results/smoke_gpu-%j.out
#SBATCH -e kernel_ode/results/smoke_gpu-%j.err

set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
mkdir -p kernel_ode/results

echo "host=$(hostname) date=$(date '+%F %T')"
sha256sum kernel_ode/src/engine.py
python -c "import torch; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0))"
python -u kernel_ode/scripts/train.py --stage all --tag smoke_gpu \
  --out kernel_ode/results/run_smoke_gpu --device cuda \
  --width 8 --depth 1 --window 8 \
  --stage0a-steps 5 --stage0b-steps 5 --stage1-steps 3 --stage2-steps 3 \
  --stage2-window 24 --stage2-batch 2 --stage2-chunk 8 \
  --val-per-flight 1 --eval-every 1 --patience 2
python -u kernel_ode/scripts/eval.py --run kernel_ode/results/run_smoke_gpu --device cuda
python -u kernel_ode/scripts/eval.py --run kernel_ode/results/run_smoke_gpu --device cuda --no-falcon
python -u kernel_ode/scripts/plot.py --run kernel_ode/results/run_smoke_gpu
python -u kernel_ode/scripts/plot.py --run kernel_ode/results/run_smoke_gpu --suffix _nofalcon
echo "KODE_SMOKE_GPU_DONE"
