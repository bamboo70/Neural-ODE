#!/bin/bash
#SBATCH -J kode-smoke-debug
#SBATCH -p IAI_SLURM_3090
#SBATCH -w node014
#SBATCH -q debug
#SBATCH -t 01:00:00
#SBATCH -o kernel_ode/results/smoke_slurm-%j.out
#SBATCH -e kernel_ode/results/smoke_slurm-%j.err

# 3090/5090 cuInit 故障期间用 CPU 验证代码路径
set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=""
mkdir -p kernel_ode/results

echo "host=$(hostname) date=$(date '+%F %T')"
python -c "import torch; print('cuda available:', torch.cuda.is_available())"
python -u kernel_ode/scripts/train.py --stage all --tag smoke --device cpu \
  --width 8 --depth 1 --window 8 \
  --stage0a-steps 5 --stage0b-steps 5 --stage1-steps 3 --stage2-steps 3 \
  --stage2-window 24 --stage2-batch 2 --stage2-chunk 8 \
  --val-per-flight 1 --eval-every 1 --patience 2
python -u kernel_ode/scripts/eval.py --run kernel_ode/results/run_smoke
python -u kernel_ode/scripts/eval.py --run kernel_ode/results/run_smoke --no-falcon
python -u kernel_ode/scripts/plot.py --run kernel_ode/results/run_smoke
python -u kernel_ode/scripts/plot.py --run kernel_ode/results/run_smoke --suffix _nofalcon
echo "KODE_SMOKE_DONE"
